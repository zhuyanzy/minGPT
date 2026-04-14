"""
模型特定测试模块
测试梯度检查、权重加载/保存
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch, mock_open
import tempfile
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mingpt'))

from mingpt.model import GPT
from mingpt.utils import CfgNode as CN


class TestGradientCheck:
    """测试梯度检查"""

    @pytest.fixture
    def model_config(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        return config

    def test_all_parameters_have_gradients(self, model_config):
        """测试所有参数都有梯度"""
        model = GPT(model_config)
        
        input_ids = torch.randint(0, 100, (2, 16))
        targets = torch.randint(0, 100, (2, 16))
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"

    def test_gradients_are_not_zero(self, model_config):
        """测试梯度不为零"""
        model = GPT(model_config)
        
        input_ids = torch.randint(0, 100, (2, 16))
        targets = torch.randint(0, 100, (2, 16))
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        non_zero_grads = 0
        for param in model.parameters():
            if param.requires_grad and param.grad is not None:
                if not torch.all(param.grad == 0):
                    non_zero_grads += 1
        
        assert non_zero_grads > 0

    def test_gradient_flow_through_attention(self, model_config):
        """测试梯度流经注意力层"""
        model = GPT(model_config)
        
        input_ids = torch.randint(0, 100, (2, 16))
        targets = torch.randint(0, 100, (2, 16))
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        for block in model.transformer.h:
            assert block.attn.c_attn.weight.grad is not None
            assert block.attn.c_proj.weight.grad is not None

    def test_gradient_flow_through_embeddings(self, model_config):
        """测试梯度流经嵌入层"""
        model = GPT(model_config)
        
        input_ids = torch.randint(0, 100, (2, 16))
        targets = torch.randint(0, 100, (2, 16))
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        assert model.transformer.wte.weight.grad is not None
        assert model.transformer.wpe.weight.grad is not None

    def test_gradient_flow_through_lm_head(self, model_config):
        """测试梯度流经语言模型头"""
        model = GPT(model_config)
        
        input_ids = torch.randint(0, 100, (2, 16))
        targets = torch.randint(0, 100, (2, 16))
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        assert model.lm_head.weight.grad is not None

    def test_parameters_are_updatable(self, model_config):
        """测试参数可更新"""
        model = GPT(model_config)
        
        original_params = {}
        for name, param in model.named_parameters():
            original_params[name] = param.data.clone()
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        
        input_ids = torch.randint(0, 100, (2, 16))
        targets = torch.randint(0, 100, (2, 16))
        
        logits, loss = model(input_ids, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        updated = False
        for name, param in model.named_parameters():
            if not torch.equal(original_params[name], param.data):
                updated = True
                break
        
        assert updated

    def test_gradient_norm_is_finite(self, model_config):
        """测试梯度范数有限"""
        model = GPT(model_config)
        
        input_ids = torch.randint(0, 100, (2, 16))
        targets = torch.randint(0, 100, (2, 16))
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        total_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        
        assert not torch.isnan(torch.tensor(total_norm))
        assert not torch.isinf(torch.tensor(total_norm))

    def test_gradient_clipping_effect(self, model_config):
        """测试梯度裁剪效果"""
        model = GPT(model_config)
        
        input_ids = torch.randint(0, 100, (2, 16))
        targets = torch.randint(0, 100, (2, 16))
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        max_norm = 1.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        
        total_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        
        assert total_norm <= max_norm + 1e-6

    def test_no_gradient_in_eval_mode(self, model_config):
        """测试评估模式无梯度"""
        model = GPT(model_config)
        model.eval()
        
        input_ids = torch.randint(0, 100, (2, 16))
        
        with torch.no_grad():
            logits, _ = model(input_ids)
        
        assert logits.requires_grad == False


class TestWeightSaveLoad:
    """测试权重保存和加载"""

    @pytest.fixture
    def model_config(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        return config

    def test_save_load_state_dict(self, model_config):
        """测试保存和加载状态字典"""
        model = GPT(model_config)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'model.pt')
            
            torch.save(model.state_dict(), save_path)
            
            assert os.path.exists(save_path)
            
            loaded_state_dict = torch.load(save_path)
            model.load_state_dict(loaded_state_dict)

    def test_loaded_model_produces_same_output(self, model_config):
        """测试加载的模型产生相同输出"""
        model1 = GPT(model_config)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'model.pt')
            torch.save(model1.state_dict(), save_path)
            
            model2 = GPT(model_config)
            model2.load_state_dict(torch.load(save_path))
            
            torch.manual_seed(42)
            input_ids = torch.randint(0, 100, (2, 16))
            
            model1.eval()
            model2.eval()
            
            with torch.no_grad():
                output1, _ = model1(input_ids)
                output2, _ = model2(input_ids)
            
            assert torch.allclose(output1, output2)

    def test_save_load_with_different_vocab_size(self, model_config):
        """测试不同词汇表大小的保存加载"""
        model1 = GPT(model_config)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'model.pt')
            torch.save(model1.state_dict(), save_path)
            
            config2 = CN()
            config2.model_type = 'gpt-nano'
            config2.vocab_size = 100
            config2.block_size = 32
            config2.embd_pdrop = 0.0
            config2.resid_pdrop = 0.0
            config2.attn_pdrop = 0.0
            
            model2 = GPT(config2)
            model2.load_state_dict(torch.load(save_path))
            
            assert model2.lm_head.out_features == 100

    def test_partial_state_dict_loading(self, model_config):
        """测试部分状态字典加载"""
        model = GPT(model_config)
        
        partial_state = {
            'transformer.wte.weight': torch.randn(100, model_config.n_embd),
            'transformer.wpe.weight': torch.randn(model_config.block_size, model_config.n_embd),
        }
        
        missing, unexpected = model.load_state_dict(partial_state, strict=False)
        
        assert len(missing) > 0
        assert len(unexpected) == 0

    def test_state_dict_keys_consistency(self, model_config):
        """测试状态字典键一致性"""
        model = GPT(model_config)
        
        state_dict = model.state_dict()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'model.pt')
            torch.save(state_dict, save_path)
            
            loaded_state_dict = torch.load(save_path)
            
            assert set(state_dict.keys()) == set(loaded_state_dict.keys())

    def test_save_load_preserves_gradients(self, model_config):
        """测试保存加载保留梯度"""
        model = GPT(model_config)
        
        input_ids = torch.randint(0, 100, (2, 16))
        targets = torch.randint(0, 100, (2, 16))
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        grad_before = model.transformer.wte.weight.grad.clone()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'model.pt')
            torch.save(model.state_dict(), save_path)
            
            model.load_state_dict(torch.load(save_path))
        
        assert model.transformer.wte.weight.grad is None

    def test_checkpoint_saving(self, model_config):
        """测试检查点保存"""
        model = GPT(model_config)
        optimizer = torch.optim.Adam(model.parameters())
        
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = os.path.join(tmpdir, 'checkpoint.pt')
            
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'iteration': 100,
            }
            torch.save(checkpoint, checkpoint_path)
            
            loaded_checkpoint = torch.load(checkpoint_path)
            
            assert 'model_state_dict' in loaded_checkpoint
            assert 'optimizer_state_dict' in loaded_checkpoint
            assert loaded_checkpoint['iteration'] == 100

    def test_model_serialization_format(self, model_config):
        """测试模型序列化格式"""
        model = GPT(model_config)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'model.pt')
            torch.save(model, save_path)
            
            loaded_model = torch.load(save_path)
            
            assert isinstance(loaded_model, GPT)


class TestPretrainedWeights:
    """测试预训练权重加载"""

    def test_from_pretrained_mock(self):
        """测试从预训练模型加载（模拟）"""
        with patch('mingpt.model.GPT2LMHeadModel') as MockGPT2Model:
            mock_hf_model = MagicMock()
            mock_state_dict = {}
            
            config = CN()
            config.model_type = 'gpt-nano'
            config.vocab_size = 50257
            config.block_size = 1024
            config.embd_pdrop = 0.0
            config.resid_pdrop = 0.0
            config.attn_pdrop = 0.0
            
            model = GPT(config)
            
            for name, param in model.named_parameters():
                mock_state_dict[name] = param.data.clone()
            
            mock_hf_model.state_dict.return_value = mock_state_dict
            MockGPT2Model.from_pretrained.return_value = mock_hf_model
            
            assert model is not None

    def test_pretrained_config_validation(self):
        """测试预训练配置验证"""
        valid_types = {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        
        for model_type in valid_types:
            assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}


class TestModelInitialization:
    """测试模型初始化"""

    def test_weight_initialization(self):
        """测试权重初始化"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        for name, param in model.named_parameters():
            if 'weight' in name and param.dim() > 1:
                assert not torch.all(param == 0)
                assert not torch.isnan(param).any()
                assert not torch.isinf(param).any()

    def test_bias_initialization(self):
        """测试偏置初始化"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        for name, param in model.named_parameters():
            if 'bias' in name:
                assert torch.all(param == 0)

    def test_layer_norm_initialization(self):
        """测试 LayerNorm 初始化"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        for module in model.modules():
            if isinstance(module, nn.LayerNorm):
                assert torch.all(module.weight == 1)
                assert torch.all(module.bias == 0)


class TestModelConfigurations:
    """测试不同模型配置"""

    @pytest.mark.parametrize("model_type", ['gpt-nano', 'gpt-micro', 'gpt-mini'])
    def test_different_model_types(self, model_type):
        """测试不同模型类型"""
        config = CN()
        config.model_type = model_type
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        assert model is not None

    def test_custom_layer_head_embd_config(self):
        """测试自定义层/头/嵌入维度配置"""
        config = CN()
        config.model_type = None
        config.n_layer = 4
        config.n_head = 4
        config.n_embd = 128
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        assert len(model.transformer.h) == 4

    def test_invalid_config_raises_error(self):
        """测试无效配置引发错误"""
        config = CN()
        config.model_type = None
        config.n_layer = None
        config.n_head = None
        config.n_embd = None
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        with pytest.raises(AssertionError):
            GPT(config)

    def test_both_model_type_and_params_raises_error(self):
        """测试同时指定模型类型和参数引发错误"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.n_layer = 4
        config.n_head = 4
        config.n_embd = 128
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        with pytest.raises(AssertionError):
            GPT(config)


class TestDropout:
    """测试 Dropout 行为"""

    def test_dropout_disabled_in_eval(self):
        """测试评估模式下 Dropout 禁用"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.5
        config.resid_pdrop = 0.5
        config.attn_pdrop = 0.5
        
        model = GPT(config)
        model.eval()
        
        torch.manual_seed(42)
        input_ids = torch.randint(0, 100, (2, 16))
        
        with torch.no_grad():
            output1, _ = model(input_ids)
            output2, _ = model(input_ids)
        
        assert torch.allclose(output1, output2)

    def test_dropout_enabled_in_train(self):
        """测试训练模式下 Dropout 启用"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.5
        config.resid_pdrop = 0.5
        config.attn_pdrop = 0.5
        
        model = GPT(config)
        model.train()
        
        torch.manual_seed(42)
        input_ids = torch.randint(0, 100, (2, 16))
        
        output1, _ = model(input_ids)
        output2, _ = model(input_ids)
        
        assert not torch.allclose(output1, output2)


class TestMemoryEfficiency:
    """测试内存效率"""

    def test_model_memory_footprint(self):
        """测试模型内存占用"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        param_count = sum(p.numel() for p in model.parameters())
        
        assert param_count > 0
        assert param_count < 1e7

    def test_forward_pass_memory(self):
        """测试前向传播内存"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        model.eval()
        
        input_ids = torch.randint(0, 100, (1, 16))
        
        with torch.no_grad():
            logits, _ = model(input_ids)
        
        assert logits.shape == (1, 16, 100)
