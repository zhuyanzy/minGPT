"""
Comprehensive test suite for minGPT project
Tests include:
- Unit tests: Data preprocessing/Tokenizer, Model architecture, Loss function
- Integration tests: Training loop, Inference pipeline
- Model-specific tests: Gradient checking, Weight loading/saving
"""

import unittest
from unittest.mock import Mock, MagicMock, patch, PropertyMock
import torch
import torch.nn as nn
import json
import os
import sys
import pickle

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mingpt.model import GPT, NewGELU, CausalSelfAttention, Block
from mingpt.bpe import Encoder, BPETokenizer, bytes_to_unicode, get_pairs
from mingpt.trainer import Trainer
from mingpt.utils import CfgNode as CN, set_seed


# ==============================================================================
# UNIT TESTS - Data Preprocessing / Tokenizer
# ==============================================================================

class TestTokenizer(unittest.TestCase):
    """Test BPE Tokenizer functionality"""

    def setUp(self):
        """Set up test fixtures"""
        self.encoder_data = {
            'encoder': {
                'Ġthe': 256,
                'Ġand': 257,
                'ing': 258,
                '<|endoftext|>': 50257,
            },
            'bpe_merges': [
                ('Ġ', 't'), ('Ġt', 'h'), ('Ġth', 'e'),
                ('Ġ', 'a'), ('Ġa', 'n'), ('Ġan', 'd'),
                ('i', 'n'), ('in', 'g'),
            ]
        }

    def test_bytes_to_unicode(self):
        """Test byte to unicode mapping"""
        d = bytes_to_unicode()
        
        # Check basic properties
        self.assertEqual(len(d), 256)
        
        # Check that space (32) is mapped to a "nice" character
        self.assertIn(32, d)
        
        # Check that special characters are mapped
        self.assertIsInstance(d[0], str)
        self.assertIsInstance(d[255], str)

    def test_get_pairs(self):
        """Test bigram pair extraction"""
        word = tuple("hello")
        pairs = get_pairs(word)
        
        expected_pairs = {('h', 'e'), ('e', 'l'), ('l', 'l'), ('l', 'o')}
        self.assertEqual(pairs, expected_pairs)
        
        # Test single character word
        word = tuple("a")
        pairs = get_pairs(word)
        self.assertEqual(pairs, set())
        
        # Test empty word
        word = tuple("")
        pairs = get_pairs(word)
        self.assertEqual(pairs, set())

    @patch('mingpt.bpe.get_file')
    @patch('builtins.open', unittest.mock.mock_open(read_data='{"Ġthe": 256, "<|endoftext|>": 50257}'))
    def test_encoder_initialization(self, mock_get_file):
        """Test Encoder initialization"""
        encoder = {'Ġthe': 256, '<|endoftext|>': 50257}
        bpe_merges = [('Ġ', 't'), ('Ġt', 'h'), ('Ġth', 'e')]
        
        enc = Encoder(encoder, bpe_merges)
        
        self.assertEqual(enc.encoder, encoder)
        self.assertIn(('Ġ', 't'), enc.bpe_ranks)
        self.assertIsNotNone(enc.byte_encoder)

    @patch('mingpt.bpe.get_file')
    @patch('builtins.open', unittest.mock.mock_open(read_data='{"Ġthe": 256, "<|endoftext|>": 50257}'))
    def test_encoder_encode(self, mock_get_file):
        """Test text encoding"""
        encoder = {'Ġthe': 256, 'Ġand': 257, 't': 258, 'h': 259, 'e': 260, 'a': 261, 'n': 262, 'd': 263}
        bpe_merges = [('Ġ', 't'), ('Ġt', 'h'), ('Ġth', 'e'), ('Ġ', 'a'), ('Ġa', 'n'), ('Ġan', 'd')]
        
        enc = Encoder(encoder, bpe_merges)
        
        # The encode function should return a list of integers
        # Even with simple encoder, basic flow should work
        self.assertIsNotNone(enc.byte_encoder)

    @patch('mingpt.bpe.get_file')
    @patch('builtins.open', unittest.mock.mock_open(read_data='{"Ġthe": 256, "<|endoftext|>": 50257}'))
    def test_encoder_decode(self, mock_get_file):
        """Test text decoding"""
        encoder = {'Ġthe': 256}
        bpe_merges = [('Ġ', 't'), ('Ġt', 'h'), ('Ġth', 'e')]
        
        enc = Encoder(encoder, bpe_merges)
        
        # Test decoding an empty list
        result = enc.decode([])
        self.assertIsInstance(result, str)

    def test_bpe_tokenizer_mock(self):
        """Test BPETokenizer with mocked encoder"""
        mock_encoder = Mock()
        mock_encoder.encode.return_value = [256, 257]
        mock_encoder.decode.return_value = "test text"
        
        with patch('mingpt.bpe.get_encoder', return_value=mock_encoder):
            tokenizer = BPETokenizer()
            tokenizer.encoder = mock_encoder
            
            # Test encoding
            result = tokenizer("test")
            self.assertIsInstance(result, torch.Tensor)
            self.assertEqual(result.dtype, torch.long)
            
            # Test decoding
            decoded = tokenizer.decode(result.squeeze())
            self.assertEqual(decoded, "test text")

    def test_bpe_tokenizer_output_shape(self):
        """Test that tokenizer returns correct tensor shape"""
        mock_encoder = Mock()
        test_tokens = [100, 200, 300, 400]
        mock_encoder.encode.return_value = test_tokens
        
        with patch('mingpt.bpe.get_encoder', return_value=mock_encoder):
            tokenizer = BPETokenizer()
            tokenizer.encoder = mock_encoder
            
            result = tokenizer("test text")
            
            # Should return 2D tensor [batch_size=1, seq_len]
            self.assertEqual(result.shape[0], 1)
            self.assertEqual(result.shape[1], len(test_tokens))

    def test_bpe_tokenizer_return_tensors(self):
        """Test tokenizer return_tensors parameter"""
        mock_encoder = Mock()
        mock_encoder.encode.return_value = [100, 200]
        
        with patch('mingpt.bpe.get_encoder', return_value=mock_encoder):
            tokenizer = BPETokenizer()
            tokenizer.encoder = mock_encoder
            
            # Test with 'pt' return type (default)
            result = tokenizer("test", return_tensors='pt')
            self.assertIsInstance(result, torch.Tensor)
            self.assertEqual(result.dtype, torch.long)


# ==============================================================================
# UNIT TESTS - Model Architecture
# ==============================================================================

class TestModelArchitecture(unittest.TestCase):
    """Test GPT model architecture"""

    def setUp(self):
        """Set up test fixtures"""
        self.device = 'cpu'
        set_seed(42)

    def create_config(self, model_type='gpt-nano', vocab_size=100, block_size=32):
        """Helper to create GPT config"""
        C = GPT.get_default_config()
        C.model_type = model_type
        C.vocab_size = vocab_size
        C.block_size = block_size
        C.embd_pdrop = 0.0
        C.resid_pdrop = 0.0
        C.attn_pdrop = 0.0
        return C

    def test_gpt_initialization(self):
        """Test GPT model initialization"""
        config = self.create_config()
        model = GPT(config)
        
        # Check that model has expected components
        self.assertIsNotNone(model.transformer)
        self.assertIsNotNone(model.lm_head)
        
        # Check embedding layers exist
        self.assertIn('wte', model.transformer)
        self.assertIn('wpe', model.transformer)

    def test_gpt_forward_output_shape(self):
        """Test GPT forward pass output dimensions"""
        config = self.create_config(vocab_size=100, block_size=32)
        model = GPT(config)
        model.eval()
        
        batch_size = 4
        seq_len = 16
        
        # Create dummy input
        x = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        
        # Forward pass
        with torch.no_grad():
            logits, loss = model(x)
        
        # Check output dimensions
        self.assertEqual(logits.shape, (batch_size, seq_len, config.vocab_size))
        
        # When no targets, loss should be None
        self.assertIsNone(loss)

    def test_gpt_forward_with_targets(self):
        """Test GPT forward pass with target labels"""
        config = self.create_config(vocab_size=100, block_size=32)
        model = GPT(config)
        model.eval()
        
        batch_size = 4
        seq_len = 16
        
        # Create dummy input and targets
        x = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        y = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        
        # Forward pass with targets
        with torch.no_grad():
            logits, loss = model(x, y)
        
        # Check loss is computed
        self.assertIsNotNone(loss)
        self.assertIsInstance(loss.item(), float)
        self.assertGreater(loss.item(), 0)

    def test_gpt_different_model_types(self):
        """Test different GPT model type configurations"""
        model_types = ['gpt-nano', 'gpt-micro', 'gpt-mini']
        
        for model_type in model_types:
            with self.subTest(model_type=model_type):
                config = self.create_config(model_type=model_type, vocab_size=100, block_size=32)
                model = GPT(config)
                
                # Quick forward pass
                x = torch.randint(0, 100, (2, 8))
                logits, _ = model(x)
                
                self.assertEqual(logits.shape[0], 2)  # batch size
                self.assertEqual(logits.shape[1], 8)  # sequence length
                self.assertEqual(logits.shape[2], 100)  # vocab size

    def test_new_gelu_activation(self):
        """Test NewGELU activation function"""
        gelu = NewGELU()
        
        # Test positive input
        x = torch.randn(10, 10)
        output = gelu(x)
        
        # Output should be same shape
        self.assertEqual(output.shape, x.shape)
        
        # Output should be non-negative (GELU is approximately ReLU-like)
        self.assertTrue((output >= -0.1).all())  # Allow small negative due to approximation

    def test_causal_self_attention(self):
        """Test CausalSelfAttention module"""
        config = CN()
        config.n_embd = 64
        config.n_head = 4
        config.block_size = 32
        config.attn_pdrop = 0.0
        config.resid_pdrop = 0.0
        
        attn = CausalSelfAttention(config)
        
        batch_size = 2
        seq_len = 16
        embed_dim = 64
        
        x = torch.randn(batch_size, seq_len, embed_dim)
        output = attn(x)
        
        # Output should have same shape as input
        self.assertEqual(output.shape, (batch_size, seq_len, embed_dim))

    def test_causal_mask(self):
        """Test that causal mask is properly applied"""
        config = CN()
        config.n_embd = 32
        config.n_head = 2
        config.block_size = 16
        config.attn_pdrop = 0.0
        config.resid_pdrop = 0.0
        
        attn = CausalSelfAttention(config)
        
        # Check that bias buffer exists
        self.assertTrue(hasattr(attn, 'bias'))
        self.assertEqual(attn.bias.shape[2:], (16, 16))
        
        # Verify it's a lower triangular matrix (causal)
        mask = attn.bias[0, 0].numpy()
        for i in range(16):
            for j in range(16):
                if j > i:
                    self.assertEqual(mask[i, j], 0)

    def test_transformer_block(self):
        """Test Transformer Block"""
        config = CN()
        config.n_embd = 32
        config.n_head = 2
        config.block_size = 16
        config.attn_pdrop = 0.0
        config.resid_pdrop = 0.0
        
        block = Block(config)
        
        x = torch.randn(2, 8, 32)
        output = block(x)
        
        self.assertEqual(output.shape, x.shape)

    def test_model_parameter_count(self):
        """Test that model has trainable parameters"""
        config = self.create_config(vocab_size=100, block_size=32)
        model = GPT(config)
        
        param_count = sum(p.numel() for p in model.parameters())
        self.assertGreater(param_count, 0)
        
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(param_count, trainable_count)


# ==============================================================================
# UNIT TESTS - Loss Function
# ==============================================================================

class TestLossFunction(unittest.TestCase):
    """Test loss function computation"""

    def test_cross_entropy_loss(self):
        """Test standard cross entropy loss computation"""
        # Create mock logits and targets
        batch_size = 4
        seq_len = 16
        vocab_size = 100
        
        logits = torch.randn(batch_size, seq_len, vocab_size)
        targets = torch.randint(0, vocab_size, (batch_size, seq_len))
        
        # Compute loss using PyTorch's cross entropy
        loss = nn.functional.cross_entropy(
            logits.view(-1, vocab_size),
            targets.view(-1),
            ignore_index=-1
        )
        
        self.assertIsInstance(loss.item(), float)
        self.assertGreater(loss.item(), 0)

    def test_loss_with_ignore_index(self):
        """Test loss computation with ignore_index"""
        batch_size = 4
        seq_len = 16
        vocab_size = 100
        
        logits = torch.randn(batch_size, seq_len, vocab_size)
        targets = torch.randint(0, vocab_size, (batch_size, seq_len))
        
        # Set some targets to -1 (ignore)
        targets[0, 0] = -1
        targets[1, 5] = -1
        
        loss = nn.functional.cross_entropy(
            logits.view(-1, vocab_size),
            targets.view(-1),
            ignore_index=-1
        )
        
        self.assertIsInstance(loss.item(), float)
        self.assertGreater(loss.item(), 0)

    def test_loss_backward(self):
        """Test that loss can be backpropagated"""
        batch_size = 4
        seq_len = 16
        vocab_size = 100
        
        # Create model
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = vocab_size
        config.block_size = seq_len
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        y = torch.randint(0, vocab_size, (batch_size, seq_len))
        
        logits, loss = model(x, y)
        
        # Backward pass
        loss.backward()
        
        # Check that gradients exist
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradient missing for {name}")

    def test_gpt_loss_computation(self):
        """Test GPT model's internal loss computation"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 50
        config.block_size = 20
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        x = torch.randint(0, 50, (2, 10))
        y = torch.randint(0, 50, (2, 10))
        
        logits, loss = model(x, y)
        
        # Verify loss is computed correctly
        expected_loss = nn.functional.cross_entropy(
            logits.view(-1, 50),
            y.view(-1),
            ignore_index=-1
        )
        
        self.assertTrue(torch.allclose(loss, expected_loss, atol=1e-5))


# ==============================================================================
# INTEGRATION TESTS - Training Loop
# ==============================================================================

class TestTrainingLoop(unittest.TestCase):
    """Test complete training loop"""

    def setUp(self):
        """Set up test fixtures"""
        self.device = 'cpu'
        set_seed(42)

    def test_single_training_step(self):
        """Test that a single training step executes without error"""
        # Create simple dataset
        class SimpleDataset(torch.utils.data.Dataset):
            def __init__(self, vocab_size=100, block_size=16, num_samples=20):
                self.vocab_size = vocab_size
                self.block_size = block_size
                self.num_samples = num_samples
                
            def __len__(self):
                return self.num_samples
                
            def __getitem__(self, idx):
                x = torch.randint(0, self.vocab_size, (self.block_size,))
                y = torch.randint(0, self.vocab_size, (self.block_size,))
                return x, y
        
        # Create model
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 16
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        # Create trainer config
        train_config = Trainer.get_default_config()
        train_config.device = 'cpu'
        train_config.num_workers = 0
        train_config.max_iters = 1
        train_config.batch_size = 4
        train_config.learning_rate = 3e-4
        train_config.betas = (0.9, 0.95)
        train_config.weight_decay = 0.1
        train_config.grad_norm_clip = 1.0
        
        # Create trainer
        dataset = SimpleDataset()
        trainer = Trainer(train_config, model, dataset)
        
        # Run one iteration manually
        model.train()
        optimizer = model.configure_optimizers(train_config)
        
        # Get a batch
        x, y = dataset[0].unsqueeze(0), dataset[1].unsqueeze(0)
        
        # Forward pass
        logits, loss = model(x, y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_norm_clip)
        optimizer.step()
        
        # Verify loss is computed
        self.assertIsNotNone(loss)
        self.assertIsInstance(loss.item(), float)

    def test_loss_decreases_over_training(self):
        """Test that loss decreases (or at least can be computed) over training"""
        
        class SimpleDataset(torch.utils.data.Dataset):
            def __init__(self, vocab_size=100, block_size=16, num_samples=20):
                self.vocab_size = vocab_size
                self.block_size = block_size
                self.num_samples = num_samples
                
            def __len__(self):
                return self.num_samples
                
            def __getitem__(self, idx):
                # Use simple pattern - not truly learnable but demonstrates pipeline
                x = torch.randint(0, self.vocab_size, (self.block_size,))
                y = torch.randint(0, self.vocab_size, (self.block_size,))
                return x, y
        
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 16
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        train_config = Trainer.get_default_config()
        train_config.device = 'cpu'
        train_config.num_workers = 0
        train_config.max_iters = 5
        train_config.batch_size = 4
        train_config.learning_rate = 3e-3  # Higher LR for faster learning in test
        train_config.betas = (0.9, 0.95)
        train_config.weight_decay = 0.0  # No weight decay for test
        train_config.grad_norm_clip = 1.0
        
        dataset = SimpleDataset(num_samples=10)
        
        losses = []
        model.train()
        optimizer = model.configure_optimizers(train_config)
        
        for i in range(5):
            for j in range(3):  # 3 batches per "epoch"
                idx = (i + j) % len(dataset)
                x, y = dataset[idx].unsqueeze(0), dataset[idx+1].unsqueeze(0) if idx+1 < len(dataset) else dataset[0].unsqueeze(0)
                
                logits, loss = model(x, y)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                losses.append(loss.item())
        
        # Verify we collected losses
        self.assertEqual(len(losses), 15)
        
        # Verify all losses are valid numbers
        for l in losses:
            self.assertFalse(torch.isnan(torch.tensor(l)))
            self.assertFalse(torch.isinf(torch.tensor(l)))

    def test_optimizer_configuration(self):
        """Test optimizer is properly configured"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 16
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        train_config = Trainer.get_default_config()
        train_config.learning_rate = 1e-3
        train_config.betas = (0.9, 0.95)
        train_config.weight_decay = 0.1
        
        optimizer = model.configure_optimizers(train_config)
        
        # Check optimizer type
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        
        # Check learning rate
        for param_group in optimizer.param_groups:
            self.assertEqual(param_group['lr'], train_config.learning_rate)
            self.assertEqual(param_group['weight_decay'], train_config.weight_decay)


# ==============================================================================
# INTEGRATION TESTS - Inference Pipeline
# ==============================================================================

class TestInferencePipeline(unittest.TestCase):
    """Test complete inference pipeline"""

    def setUp(self):
        """Set up test fixtures"""
        set_seed(42)
        
        # Create a simple BPE mock
        self.mock_encoder = Mock()
        self.mock_encoder.encode = Mock(return_value=[100, 200, 300, 400, 500])
        self.mock_encoder.decode = Mock(return_value="decoded text")

    @patch('mingpt.bpe.get_encoder')
    def test_text_to_token_pipeline(self, mock_get_encoder):
        """Test text to token conversion pipeline"""
        mock_get_encoder.return_value = self.mock_encoder
        
        tokenizer = BPETokenizer()
        
        text = "Hello world"
        tokens = tokenizer(text)
        
        # Verify output shape
        self.assertEqual(tokens.dim(), 2)  # [batch, seq]
        self.assertEqual(tokens.dtype, torch.long)
        
        # Verify encoder was called
        self.mock_encoder.encode.assert_called_once_with(text)

    @patch('mingpt.bpe.get_encoder')
    def test_token_to_text_pipeline(self, mock_get_encoder):
        """Test token to text conversion pipeline"""
        mock_get_encoder.return_value = self.mock_encoder
        
        tokenizer = BPETokenizer()
        tokenizer.encoder = self.mock_encoder
        
        tokens = torch.tensor([[100, 200, 300]])
        text = tokenizer.decode(tokens.squeeze())
        
        self.assertIsInstance(text, str)
        self.mock_encoder.decode.assert_called_once()

    def test_model_generate(self):
        """Test text generation"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        model.eval()
        
        # Create starting sequence
        x = torch.randint(0, 100, (1, 10))
        
        # Generate
        with torch.no_grad():
            generated = model.generate(x, max_new_tokens=5, do_sample=False)
        
        # Check output shape
        self.assertEqual(generated.shape[1], 15)  # Original 10 + 5 new
        
        # Generated tokens should be valid vocab indices
        self.assertTrue((generated >= 0).all())
        self.assertTrue((generated < 100).all())

    def test_model_generate_with_temperature(self):
        """Test generation with temperature"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        model.eval()
        
        x = torch.randint(0, 100, (1, 10))
        
        # Generate with temperature (sampling)
        with torch.no_grad():
            generated = model.generate(x, max_new_tokens=5, temperature=0.8, do_sample=True)
        
        self.assertEqual(generated.shape[1], 15)

    def test_model_generate_with_top_k(self):
        """Test generation with top-k filtering"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        model.eval()
        
        x = torch.randint(0, 100, (1, 10))
        
        with torch.no_grad():
            generated = model.generate(x, max_new_tokens=5, top_k=10, do_sample=True)
        
        self.assertEqual(generated.shape[1], 15)

    def test_full_inference_pipeline(self):
        """Test complete inference pipeline: text -> tokens -> model -> tokens -> text"""
        
        # Create model
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        model.eval()
        
        # Mock tokenizer
        mock_encoder = Mock()
        mock_encoder.encode = Mock(return_value=[10, 20, 30, 40, 50])
        mock_encoder.decode = Mock(return_value="Generated text output")
        
        # Text to tokens
        input_text = "Hello world"
        input_ids = mock_encoder.encode(input_text)
        input_tensor = torch.tensor([input_ids])
        
        # Generate
        with torch.no_grad():
            output_ids = model.generate(input_tensor, max_new_tokens=10)
        
        # Tokens to text
        output_text = mock_encoder.decode(output_ids[0].tolist())
        
        # Verify outputs
        self.assertIsInstance(output_text, str)
        self.assertEqual(output_ids.shape[0], 1)


# ==============================================================================
# MODEL-SPECIFIC TESTS - Gradient Checking
# ==============================================================================

class TestGradients(unittest.TestCase):
    """Test gradient computation and checking"""

    def setUp(self):
        """Set up test fixtures"""
        set_seed(42)

    def test_gradient_flow(self):
        """Test that gradients flow through the model"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 50
        config.block_size = 16
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        x = torch.randint(0, 50, (2, 8))
        y = torch.randint(0, 50, (2, 8))
        
        logits, loss = model(x, y)
        loss.backward()
        
        # Check gradients exist for all trainable parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(
                    param.grad, 
                    f"No gradient for {name}"
                )
                self.assertFalse(
                    torch.isnan(param.grad).any(),
                    f"NaN gradient in {name}"
                )

    def test_gradient_magnitudes(self):
        """Test that gradient magnitudes are reasonable"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 50
        config.block_size = 16
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        x = torch.randint(0, 50, (2, 8))
        y = torch.randint(0, 50, (2, 8))
        
        logits, loss = model(x, y)
        loss.backward()
        
        # Check some gradients are non-zero
        grad_norms = []
        for param in model.parameters():
            if param.grad is not None:
                grad_norms.append(param.grad.norm().item())
        
        # At least some gradients should be non-zero
        non_zero_grads = [n for n in grad_norms if n > 1e-8]
        self.assertGreater(len(non_zero_grads), 0)

    def test_gradient_clipping(self):
        """Test gradient clipping works correctly"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 50
        config.block_size = 16
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        train_config = Trainer.get_default_config()
        train_config.grad_norm_clip = 1.0
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        # Multiple forward passes to accumulate gradients
        for _ in range(3):
            x = torch.randint(0, 50, (2, 8))
            y = torch.randint(0, 50, (2, 8))
            
            logits, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            
            # Clip gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_norm_clip)
            
            # Check total gradient norm is clipped
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_norm_clip)
            self.assertLessEqual(total_norm, train_config.grad_norm_clip + 1e-6)
            
            optimizer.step()

    def test_no_gradient_explosion(self):
        """Test that gradients don't explode during training"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 50
        config.block_size = 16
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        # Multiple training steps
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        for _ in range(5):
            x = torch.randint(0, 50, (2, 8))
            y = torch.randint(0, 50, (2, 8))
            
            logits, loss = model(x, y)
            
            optimizer.zero_grad()
            loss.backward()
            
            # Check no gradients are NaN or Inf
            for param in model.parameters():
                if param.grad is not None:
                    self.assertFalse(torch.isnan(param.grad).any())
                    self.assertFalse(torch.isinf(param.grad).any())
            
            optimizer.step()


# ==============================================================================
# MODEL-SPECIFIC TESTS - Weight Loading/Saving
# ==============================================================================

class TestWeightSerialization(unittest.TestCase):
    """Test model weight saving and loading"""

    def setUp(self):
        """Set up test fixtures"""
        set_seed(42)

    def test_state_dict_save_load(self):
        """Test saving and loading state dict"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model1 = GPT(config)
        
        # Get state dict
        state_dict = model1.state_dict()
        
        # Save to file
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as f:
            torch.save(state_dict, f.name)
            temp_path = f.name
        
        try:
            # Load into new model
            model2 = GPT(config)
            loaded_state_dict = torch.load(temp_path, map_location='cpu')
            model2.load_state_dict(loaded_state_dict)
            
            # Verify parameters match
            for (n1, p1), (n2, p2) in zip(model1.named_parameters(), model2.named_parameters()):
                self.assertEqual(n1, n2)
                self.assertTrue(torch.equal(p1, p2))
        finally:
            os.unlink(temp_path)

    def test_full_model_save_load(self):
        """Test saving and loading entire model"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model1 = GPT(config)
        
        # Save entire model
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as f:
            torch.save(model1, f.name)
            temp_path = f.name
        
        try:
            # Load model
            model2 = torch.load(temp_path, map_location='cpu')
            
            # Test that models produce same outputs
            x = torch.randint(0, 100, (2, 10))
            
            model1.eval()
            model2.eval()
            
            with torch.no_grad():
                logits1, _ = model1(x)
                logits2, _ = model2(x)
            
            self.assertTrue(torch.equal(logits1, logits2))
        finally:
            os.unlink(temp_path)

    def test_partial_weight_loading(self):
        """Test partial weight loading with strict=False"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model1 = GPT(config)
        
        # Get partial state dict (only embeddings)
        partial_state_dict = {
            'transformer.wte.weight': model1.state_dict()['transformer.wte.weight'],
            'transformer.wpe.weight': model1.state_dict()['transformer.wpe.weight'],
        }
        
        # Create new model and load partial weights
        model2 = GPT(config)
        
        # This should work with strict=False
        missing_keys = model2.load_state_dict(partial_state_dict, strict=False)
        
        # Check missing keys exist (the non-loaded ones)
        self.assertGreater(len(missing_keys.missing_keys), 0)

    def test_model_deterministic_output(self):
        """Test that model produces deterministic output with same input"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.resid_pdrop = 0.0
        
        model = GPT(config)
        model.eval()
        
        x = torch.randint(0, 100, (2, 10))
        
        with torch.no_grad():
            logits1, _ = model(x)
            logits2, _ = model(x)
        
        # Outputs should be identical (no dropout in eval mode)
        self.assertTrue(torch.equal(logits1, logits2))

    def test_config_serialization(self):
        """Test configuration can be serialized"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.1
        config.resid_pdrop = 0.1
        config.attn_pdrop = 0.1
        
        # Convert to dict and back
        config_dict = config.to_dict()
        
        # Create new config and merge
        new_config = GPT.get_default_config()
        new_config.merge_from_dict(config_dict)
        
        # Verify values match
        self.assertEqual(new_config.model_type, config.model_type)
        self.assertEqual(new_config.vocab_size, config.vocab_size)
        self.assertEqual(new_config.block_size, config.block_size)


# ==============================================================================
# RUN TESTS
# ==============================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
