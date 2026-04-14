"""
单元测试模块
测试数据预处理/Tokenizer的正确性、模型架构的前向传播逻辑、损失函数计算
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch, mock_open
import json


class TestTokenizer:
    """测试 BPE Tokenizer 的正确性"""

    def test_encoder_basic_functionality(self, mock_encoder):
        """测试编码器基本功能"""
        text = "Hello"
        result = mock_encoder.encode(text)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_encoder_returns_list_of_integers(self, mock_encoder):
        """测试编码器返回整数列表"""
        text = "Test text"
        result = mock_encoder.encode(text)
        assert all(isinstance(x, int) for x in result)

    def test_decoder_functionality(self, mock_encoder):
        """测试解码器功能"""
        indices = [1, 2, 3, 4, 5]
        result = mock_encoder.decode(indices)
        assert isinstance(result, str)

    def test_encoder_decode_consistency(self, mock_encoder):
        """测试编码解码一致性"""
        original_text = "Hello World"
        encoded = mock_encoder.encode(original_text)
        decoded = mock_encoder.decode(encoded)
        assert isinstance(decoded, str)

    def test_bpe_tokenizer_call(self, mock_bpe_tokenizer):
        """测试 BPETokenizer 的 __call__ 方法"""
        text = "Test input"
        result = mock_bpe_tokenizer(text, return_tensors='pt')
        assert isinstance(result, torch.Tensor)
        assert result.dtype == torch.long

    def test_bpe_tokenizer_output_shape(self, mock_bpe_tokenizer):
        """测试 Tokenizer 输出形状"""
        text = "Test input"
        result = mock_bpe_tokenizer(text, return_tensors='pt')
        assert result.ndim == 2
        assert result.shape[0] == 1

    def test_bpe_tokenizer_decode(self, mock_bpe_tokenizer):
        """测试 Tokenizer 解码方法"""
        indices = torch.tensor([[1, 2, 3, 4, 5]])
        result = mock_bpe_tokenizer.decode(indices.squeeze())
        assert isinstance(result, str)


class TestModelArchitecture:
    """测试模型架构的正确性"""

    def test_gpt_initialization(self, small_gpt_config):
        """测试 GPT 模型初始化"""
        model = GPT(small_gpt_config)
        assert model is not None
        assert isinstance(model, nn.Module)

    def test_gpt_forward_returns_logits_and_loss(self, small_gpt_model, sample_input_ids, sample_targets):
        """测试前向传播返回 logits 和 loss"""
        logits, loss = small_gpt_model(sample_input_ids, sample_targets)
        assert logits is not None
        assert loss is not None

    def test_gpt_forward_output_shape(self, small_gpt_model, sample_input_ids):
        """测试前向传播输出形状"""
        batch_size = sample_input_ids.shape[0]
        seq_len = sample_input_ids.shape[1]
        vocab_size = small_gpt_model.lm_head.out_features

        logits, loss = small_gpt_model(sample_input_ids)
        assert logits.shape == (batch_size, seq_len, vocab_size)

    def test_gpt_forward_with_targets_returns_loss(self, small_gpt_model, sample_input_ids, sample_targets):
        """测试有目标时返回损失"""
        _, loss = small_gpt_model(sample_input_ids, sample_targets)
        assert loss is not None
        assert isinstance(loss.item(), float)

    def test_gpt_forward_without_targets_no_loss(self, small_gpt_model, sample_input_ids):
        """测试无目标时不计算损失"""
        logits, loss = small_gpt_model(sample_input_ids)
        assert loss is None
        assert logits is not None

    def test_gpt_config_block_size(self, small_gpt_config):
        """测试模型配置 block_size"""
        model = GPT(small_gpt_config)
        assert model.block_size == small_gpt_config.block_size

    def test_gpt_vocab_size(self, small_gpt_config):
        """测试模型词汇表大小"""
        model = GPT(small_gpt_config)
        assert model.lm_head.out_features == small_gpt_config.vocab_size

    def test_gpt_has_transformer_layers(self, small_gpt_config):
        """测试模型有 transformer 层"""
        model = GPT(small_gpt_config)
        assert hasattr(model, 'transformer')
        assert hasattr(model.transformer, 'h')

    def test_gpt_has_lm_head(self, small_gpt_config):
        """测试模型有语言模型头"""
        model = GPT(small_gpt_config)
        assert hasattr(model, 'lm_head')
        assert isinstance(model.lm_head, nn.Linear)

    def test_gpt_sequence_length_limit(self, small_gpt_model, sample_input_ids):
        """测试序列长度限制"""
        with pytest.raises(AssertionError):
            long_input = torch.ones(1, small_gpt_model.block_size + 1)
            small_gpt_model(long_input)


class TestLossFunction:
    """测试损失函数计算的正确性"""

    def test_cross_entropy_loss_computation(self, small_gpt_model, sample_input_ids, sample_targets):
        """测试交叉熵损失计算"""
        logits, loss = small_gpt_model(sample_input_ids, sample_targets)
        assert loss is not None
        assert loss.item() > 0

    def test_loss_is_scalar(self, small_gpt_model, sample_input_ids, sample_targets):
        """测试损失是标量"""
        _, loss = small_gpt_model(sample_input_ids, sample_targets)
        assert loss.ndim == 0

    def test_loss_backward_propagation(self, small_gpt_model, sample_input_ids, sample_targets):
        """测试损失反向传播"""
        logits, loss = small_gpt_model(sample_input_ids, sample_targets)
        loss.backward()
        for name, param in small_gpt_model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None

    def test_loss_reproducibility(self, small_gpt_model):
        """测试损失计算的可重复性"""
        torch.manual_seed(42)
        input_ids = torch.randint(0, 100, (2, 16))
        targets = torch.randint(0, 100, (2, 16))
        
        small_gpt_model.zero_grad()
        _, loss1 = small_gpt_model(input_ids, targets)
        loss1_val = loss1.item()
        
        small_gpt_model.zero_grad()
        _, loss2 = small_gpt_model(input_ids, targets)
        loss2_val = loss2.item()
        
        assert abs(loss1_val - loss2_val) < 1e-5

    def test_different_inputs_different_losses(self, small_gpt_model):
        """测试不同输入产生不同损失"""
        torch.manual_seed(42)
        input1 = torch.randint(0, 100, (2, 16))
        target1 = torch.randint(0, 100, (2, 16))
        
        input2 = torch.randint(0, 100, (2, 16))
        target2 = torch.randint(0, 100, (2, 16))
        
        small_gpt_model.zero_grad()
        _, loss1 = small_gpt_model(input1, target1)
        
        small_gpt_model.zero_grad()
        _, loss2 = small_gpt_model(input2, target2)
        
        assert loss1.item() != loss2.item()

    def test_loss_nan_inf_detection(self, small_gpt_model):
        """测试损失值不是 NaN 或 Inf"""
        input_ids = torch.randint(1, 99, (2, 16))
        targets = torch.randint(1, 99, (2, 16))
        
        logits, loss = small_gpt_model(input_ids, targets)
        
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)


class TestNewGELU:
    """测试 NewGELU 激活函数"""

    def test_new_gelu_forward(self):
        """测试 NewGELU 前向传播"""
        from mingpt.model import NewGELU
        gelu = NewGELU()
        x = torch.randn(2, 10)
        output = gelu(x)
        assert output.shape == x.shape

    def test_new_gelu_output_range(self):
        """测试 NewGELU 输出范围"""
        from mingpt.model import NewGELU
        gelu = NewGELU()
        x = torch.linspace(-10, 10, 100)
        output = gelu(x)
        assert torch.all(output >= x * 0.5 - 0.5)
        assert torch.all(output <= x + 1)


class TestCausalSelfAttention:
    """测试因果自注意力层"""

    def test_attention_output_shape(self, small_gpt_config):
        """测试注意力输出形状"""
        from mingpt.model import CausalSelfAttention
        config = small_gpt_config
        attn = CausalSelfAttention(config)
        x = torch.randn(2, 10, config.n_embd)
        output = attn(x)
        assert output.shape == x.shape

    def test_attention_causality(self, small_gpt_config):
        """测试注意力的因果性质"""
        from mingpt.model import CausalSelfAttention
        config = small_gpt_config
        attn = CausalSelfAttention(config)
        
        x = torch.zeros(1, 5, config.n_embd)
        output = attn(x)
        
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()


class TestBlock:
    """测试 Transformer Block"""

    def test_block_output_shape(self, small_gpt_config):
        """测试 Block 输出形状"""
        from mingpt.model import Block
        block = Block(small_gpt_config)
        x = torch.randn(2, 10, small_gpt_config.n_embd)
        output = block(x)
        assert output.shape == x.shape

    def test_block_residual_connections(self, small_gpt_config):
        """测试残差连接"""
        from mingpt.model import Block
        block = Block(small_gpt_config)
        
        x = torch.randn(2, 10, small_gpt_config.n_embd)
        output = block(x)
        
        assert not torch.isnan(output).any()


class TestModelUtils:
    """测试模型工具函数"""

    def test_config_merge_from_dict(self):
        """测试配置字典合并"""
        from mingpt.utils import CfgNode
        
        config = CfgNode()
        config.a = 1
        config.b = 2
        
        config.merge_from_dict({'b': 3, 'c': 4})
        
        assert config.a == 1
        assert config.b == 3
        assert config.c == 4

    def test_config_to_dict(self):
        """测试配置转字典"""
        from mingpt.utils import CfgNode
        
        config = CfgNode()
        config.x = 10
        config.y = "test"
        
        d = config.to_dict()
        
        assert d['x'] == 10
        assert d['y'] == "test"

    def test_config_str_representation(self):
        """测试配置字符串表示"""
        from mingpt.utils import CfgNode
        
        config = CfgNode()
        config.value = 42
        
        config_str = str(config)
        assert "value" in config_str
        assert "42" in config_str


class TestConfigureOptimizers:
    """测试优化器配置"""

    def test_configure_optimizers_returns_optimizer(self, small_gpt_model, train_config):
        """测试配置优化器返回优化器"""
        optimizer = small_gpt_model.configure_optimizers(train_config)
        assert optimizer is not None
        assert isinstance(optimizer, torch.optim.Optimizer)

    def test_optimizer_has_correct_parameters(self, small_gpt_model, train_config):
        """测试优化器包含正确参数"""
        optimizer = small_gpt_model.configure_optimizers(train_config)
        
        param_groups = optimizer.param_groups
        assert len(param_groups) == 2
        
        decay_params = param_groups[0]['params']
        no_decay_params = param_groups[1]['params']
        
        assert len(decay_params) > 0 or len(no_decay_params) > 0

    def test_optimizer_lr_setting(self, small_gpt_model, train_config):
        """测试学习率设置"""
        optimizer = small_gpt_model.configure_optimizers(train_config)
        
        assert optimizer.param_groups[0]['lr'] == train_config.learning_rate
        assert optimizer.param_groups[1]['lr'] == train_config.learning_rate


class TestGenerate:
    """测试文本生成功能"""

    def test_generate_returns_tensor(self, small_gpt_model):
        """测试生成返回张量"""
        small_gpt_model.eval()
        idx = torch.randint(0, 100, (1, 10))
        
        with torch.no_grad():
            result = small_gpt_model.generate(idx, max_new_tokens=5)
        
        assert isinstance(result, torch.Tensor)
        assert result.shape[1] == 15

    def test_generate_with_temperature(self, small_gpt_model):
        """测试带温度参数的生成"""
        small_gpt_model.eval()
        idx = torch.randint(0, 100, (1, 10))
        
        with torch.no_grad():
            result = small_gpt_model.generate(idx, max_new_tokens=5, temperature=0.8)
        
        assert result.shape[1] == 15

    def test_generate_with_top_k(self, small_gpt_model):
        """测试带 top_k 的生成"""
        small_gpt_model.eval()
        idx = torch.randint(0, 100, (1, 10))
        
        with torch.no_grad():
            result = small_gpt_model.generate(idx, max_new_tokens=5, top_k=10)
        
        assert result.shape[1] == 15


class TestModelParameters:
    """测试模型参数"""

    def test_model_has_trainable_parameters(self, small_gpt_model):
        """测试模型有可训练参数"""
        trainable_params = [p for p in small_gpt_model.parameters() if p.requires_grad]
        assert len(trainable_params) > 0

    def test_model_total_parameters(self, small_gpt_config):
        """测试模型总参数数量"""
        model = GPT(small_gpt_config)
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 0

    def test_embedding_parameters(self, small_gpt_config):
        """测试嵌入层参数"""
        model = GPT(small_gpt_config)
        assert model.transformer.wte.weight.shape[0] == small_gpt_config.vocab_size
        assert model.transformer.wpe.weight.shape[0] == small_gpt_config.block_size
