"""
pytest configuration and shared fixtures for minGPT tests
"""

import pytest
import torch
import json
import os
from unittest.mock import Mock, MagicMock, patch

# Add parent directory to path for imports
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


@pytest.fixture
def device():
    """Returns the appropriate device for testing"""
    return 'cuda' if torch.cuda.is_available() else 'cpu'


@pytest.fixture
def sample_config():
    """Returns a minimal GPT configuration for testing"""
    from mingpt.utils import CfgNode as CN
    C = CN()
    C.model_type = 'gpt-nano'
    C.n_layer = 2
    C.n_head = 2
    C.n_embd = 64
    C.vocab_size = 100
    C.block_size = 32
    C.embd_pdrop = 0.0
    C.resid_pdrop = 0.0
    C.attn_pdrop = 0.0
    return C


@pytest.fixture
def sample_train_config():
    """Returns a minimal training configuration for testing"""
    from mingpt.utils import CfgNode as CN
    C = CN()
    C.device = 'cpu'
    C.num_workers = 0
    C.max_iters = 10
    C.batch_size = 4
    C.learning_rate = 3e-4
    C.betas = (0.9, 0.95)
    C.weight_decay = 0.1
    C.grad_norm_clip = 1.0
    return C


@pytest.fixture
def mock_encoder_data():
    """Returns mock encoder data for BPE tokenizer tests"""
    # Create a minimal encoder dictionary
    encoder = {}
    # Add byte tokens (0-255)
    for i in range(256):
        encoder[chr(i + 256) if i < 128 else chr(i)] = i
    # Add some merged tokens
    encoder['Ġthe'] = 256
    encoder['Ġand'] = 257
    encoder['ing'] = 258
    encoder['Ġto'] = 259
    encoder['Ġof'] = 260
    encoder['Ġa'] = 261
    encoder['Ġin'] = 262
    encoder['Ġis'] = 263
    encoder['Ġfor'] = 264
    encoder['Ġthat'] = 265
    encoder['Ġit'] = 266
    encoder['Ġwith'] = 267
    encoder['Ġas'] = 268
    encoder['Ġon'] = 269
    encoder['Ġby'] = 270
    encoder['Ġthis'] = 271
    encoder['Ġfrom'] = 272
    encoder['Ġat'] = 273
    encoder['Ġor'] = 274
    encoder['Ġan'] = 275
    encoder['Ġbe'] = 276
    encoder['Ġare'] = 277
    encoder['Ġnot'] = 278
    encoder['Ġwas'] = 279
    encoder['Ġbut'] = 280
    encoder['Ġhave'] = 281
    encoder['Ġhad'] = 282
    encoder['Ġhas'] = 283
    encoder['Ġthey'] = 284
    encoder['Ġwill'] = 285
    encoder['Ġcan'] = 286
    encoder['Ġyou'] = 287
    encoder['Ġyour'] = 288
    encoder['Ġwe'] = 289
    encoder['Ġall'] = 290
    encoder['Ġtheir'] = 291
    encoder['Ġmore'] = 292
    encoder['Ġone'] = 293
    encoder['Ġout'] = 294
    encoder['Ġwho'] = 295
    encoder['Ġwhen'] = 296
    encoder['Ġwhere'] = 297
    encoder['Ġwhat'] = 298
    encoder['Ġhow'] = 299
    encoder['<|endoftext|>'] = 300
    
    # Create BPE merges
    bpe_merges = [
        ('Ġ', 't'), ('Ġt', 'h'), ('Ġth', 'e'),
        ('Ġ', 'a'), ('Ġa', 'n'), ('Ġan', 'd'),
        ('i', 'n'), ('in', 'g'),
        ('Ġ', 'o'), ('Ġo', 'f'),
        ('Ġ', 'i'), ('Ġi', 'n'),
        ('Ġ', 'i'), ('Ġi', 's'),
        ('Ġ', 'f'), ('Ġf', 'o'), ('Ġfo', 'r'),
        ('Ġ', 't'), ('Ġt', 'h'), ('Ġth', 'a'), ('Ġtha', 't'),
        ('Ġ', 'i'), ('Ġi', 't'),
        ('Ġ', 'w'), ('Ġw', 'i'), ('Ġwi', 't'), ('Ġwit', 'h'),
        ('Ġ', 'a'), ('Ġa', 's'),
        ('Ġ', 'o'), ('Ġo', 'n'),
        ('Ġ', 'b'), ('Ġb', 'y'),
        ('Ġ', 't'), ('Ġt', 'h'), ('Ġth', 'i'), ('Ġthi', 's'),
        ('Ġ', 'f'), ('Ġf', 'r'), ('Ġfr', 'o'), ('Ġfro', 'm'),
        ('Ġ', 'a'), ('Ġa', 't'),
        ('Ġ', 'o'), ('Ġo', 'r'),
        ('Ġ', 'a'), ('Ġa', 'n'),
        ('Ġ', 'b'), ('Ġb', 'e'),
        ('Ġ', 'a'), ('Ġa', 'r'), ('Ġar', 'e'),
        ('Ġ', 'n'), ('Ġn', 'o'), ('Ġno', 't'),
        ('Ġ', 'w'), ('Ġw', 'a'), ('Ġwa', 's'),
        ('Ġ', 'b'), ('Ġb', 'u'), ('Ġbu', 't'),
        ('Ġ', 'h'), ('Ġh', 'a'), ('Ġha', 'v'), ('Ġhav', 'e'),
        ('Ġ', 'h'), ('Ġh', 'a'), ('Ġha', 'd'),
        ('Ġ', 'h'), ('Ġh', 'a'), ('Ġha', 's'),
        ('Ġ', 't'), ('Ġt', 'h'), ('Ġth', 'e'), ('Ġthe', 'y'),
        ('Ġ', 'w'), ('Ġw', 'i'), ('Ġwi', 'l'), ('Ġwil', 'l'),
        ('Ġ', 'c'), ('Ġc', 'a'), ('Ġca', 'n'),
        ('Ġ', 'y'), ('Ġy', 'o'), ('Ġyo', 'u'),
        ('Ġ', 'y'), ('Ġy', 'o'), ('Ġyo', 'u'), ('Ġyour', 'r'),
        ('Ġ', 'w'), ('Ġw', 'e'),
        ('Ġ', 'a'), ('Ġa', 'l'), ('Ġal', 'l'),
        ('Ġ', 't'), ('Ġt', 'h'), ('Ġth', 'e'), ('Ġthe', 'i'), ('Ġthei', 'r'),
        ('Ġ', 'm'), ('Ġm', 'o'), ('Ġmo', 'r'), ('Ġmor', 'e'),
        ('Ġ', 'o'), ('Ġo', 'n'), ('Ġone', 'e'),
        ('Ġ', 'o'), ('Ġo', 'u'), ('Ġout', 't'),
        ('Ġ', 'w'), ('Ġw', 'h'), ('Ġwh', 'o'),
        ('Ġ', 'w'), ('Ġw', 'h'), ('Ġwh', 'e'), ('Ġwhe', 'n'),
        ('Ġ', 'w'), ('Ġw', 'h'), ('Ġwh', 'e'), ('Ġwhe', 'r'), ('Ġwher', 'e'),
        ('Ġ', 'w'), ('Ġw', 'h'), ('Ġwh', 'a'), ('Ġwha', 't'),
        ('Ġ', 'h'), ('Ġh', 'o'), ('Ġho', 'w'),
    ]
    
    return {
        'encoder': encoder,
        'bpe_merges': bpe_merges
    }


@pytest.fixture
def mock_gpt2_state_dict():
    """Returns a mock state dict for GPT2 model"""
    state_dict = {}
    # Add typical GPT2 parameters
    prefix = 'transformer.'
    state_dict[f'{prefix}wte.weight'] = torch.randn(50257, 768)
    state_dict[f'{prefix}wpe.weight'] = torch.randn(1024, 768)
    
    # Add transformer blocks
    for i in range(12):
        state_dict[f'{prefix}h.{i}.ln_1.weight'] = torch.randn(768)
        state_dict[f'{prefix}h.{i}.ln_1.bias'] = torch.randn(768)
        state_dict[f'{prefix}h.{i}.attn.c_attn.weight'] = torch.randn(768, 2304)
        state_dict[f'{prefix}h.{i}.attn.c_attn.bias'] = torch.randn(2304)
        state_dict[f'{prefix}h.{i}.attn.c_proj.weight'] = torch.randn(768, 768)
        state_dict[f'{prefix}h.{i}.attn.c_proj.bias'] = torch.randn(768)
        state_dict[f'{prefix}h.{i}.ln_2.weight'] = torch.randn(768)
        state_dict[f'{prefix}h.{i}.ln_2.bias'] = torch.randn(768)
        state_dict[f'{prefix}h.{i}.mlp.c_fc.weight'] = torch.randn(768, 3072)
        state_dict[f'{prefix}h.{i}.mlp.c_fc.bias'] = torch.randn(3072)
        state_dict[f'{prefix}h.{i}.mlp.c_proj.weight'] = torch.randn(3072, 768)
        state_dict[f'{prefix}h.{i}.mlp.c_proj.bias'] = torch.randn(768)
    
    state_dict[f'{prefix}ln_f.weight'] = torch.randn(768)
    state_dict[f'{prefix}ln_f.bias'] = torch.randn(768)
    state_dict['lm_head.weight'] = torch.randn(50257, 768)
    
    return state_dict


@pytest.fixture
def sample_batch():
    """Returns a sample batch of data for testing"""
    batch_size = 4
    seq_len = 16
    vocab_size = 100
    
    # Create random input and target tensors
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    y = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    return x, y
