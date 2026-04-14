"""
增强测试模块 - 严格的数学逻辑验证
包含更精确的断言和数值验证
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mingpt'))

from mingpt.model import GPT, NewGELU, CausalSelfAttention, Block
from mingpt.utils import CfgNode as CN


class TestLossFunctionStrict:
    """严格验证损失函数的数学正确性"""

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

    def test_cross_entropy_matches_manual_calculation(self, model_config):
        """验证模型损失与手动计算的交叉熵完全匹配"""
        model = GPT(model_config)
        model.eval()
        
        torch.manual_seed(42)
        input_ids = torch.randint(0, 100, (2, 8))
        targets = torch.randint(0, 100, (2, 8))
        
        with torch.no_grad():
            logits, model_loss = model(input_ids, targets)
        
        manual_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=-1
        )
        
        assert torch.allclose(model_loss, manual_loss, atol=1e-6), \
            f"模型损失 {model_loss.item()} 与手动计算 {manual_loss.item()} 不匹配"

    def test_loss_value_range_for_known_distribution(self, model_config):
        """验证已知分布的损失值在理论范围内"""
        model = GPT(model_config)
        model.eval()
        
        vocab_size = model_config.vocab_size
        theoretical_random_loss = -math.log(1.0 / vocab_size)
        
        torch.manual_seed(123)
        input_ids = torch.randint(0, vocab_size, (1, 16))
        targets = torch.randint(0, vocab_size, (1, 16))
        
        with torch.no_grad():
            logits, loss = model(input_ids, targets)
        
        max_possible_loss = math.log(vocab_size)
        
        assert loss.item() > 0, "损失必须为正"
        assert loss.item() < max_possible_loss * 2, f"损失 {loss.item()} 超出理论上限 {max_possible_loss * 2}"

    def test_loss_decreases_with_correct_targets(self, model_config):
        """验证正确目标比随机目标产生更低的损失"""
        model = GPT(model_config)
        model.eval()
        
        torch.manual_seed(42)
        input_ids = torch.randint(0, 100, (1, 16))
        
        with torch.no_grad():
            logits, _ = model(input_ids)
            predicted = torch.argmax(logits, dim=-1)
            
            _, correct_loss = model(input_ids, predicted)
            
            random_targets = torch.randint(0, 100, (1, 16))
            _, random_loss = model(input_ids, random_targets)
        
        assert correct_loss.item() <= random_loss.item(), \
            f"正确目标损失 {correct_loss.item()} 应该 <= 随机目标损失 {random_loss.item()}"

    def test_loss_gradient_magnitude(self, model_config):
        """验证损失梯度幅值在合理范围内"""
        model = GPT(model_config)
        
        torch.manual_seed(42)
        input_ids = torch.randint(0, 100, (2, 8))
        targets = torch.randint(0, 100, (2, 8))
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        grad_norms = []
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                grad_norms.append(grad_norm)
                assert grad_norm < 1e6, f"参数 {name} 梯度范数 {grad_norm} 过大"
                assert grad_norm > 1e-10, f"参数 {name} 梯度范数 {grad_norm} 过小"
        
        avg_grad_norm = sum(grad_norms) / len(grad_norms)
        assert 1e-5 < avg_grad_norm < 1e3, f"平均梯度范数 {avg_grad_norm} 异常"

    def test_loss_batch_size_invariance(self, model_config):
        """验证损失对批次大小的不变性（平均性质）"""
        model = GPT(model_config)
        model.eval()
        
        torch.manual_seed(42)
        single_input = torch.randint(0, 100, (1, 8))
        single_target = torch.randint(0, 100, (1, 8))
        
        with torch.no_grad():
            _, single_loss = model(single_input, single_target)
        
        batch_input = single_input.repeat(4, 1)
        batch_target = single_target.repeat(4, 1)
        
        with torch.no_grad():
            _, batch_loss = model(batch_input, batch_target)
        
        assert torch.allclose(single_loss, batch_loss, atol=1e-5), \
            f"单样本损失 {single_loss.item()} 与批次损失 {batch_loss.item()} 不一致"

    def test_loss_ignore_index_effect(self, model_config):
        """验证 ignore_index 正确忽略特定目标"""
        model = GPT(model_config)
        model.eval()
        
        torch.manual_seed(42)
        input_ids = torch.randint(0, 100, (1, 8))
        targets = torch.randint(0, 100, (1, 8))
        
        with torch.no_grad():
            logits, full_loss = model(input_ids, targets)
        
        targets_with_ignore = targets.clone()
        targets_with_ignore[0, :4] = -1
        
        with torch.no_grad():
            _, partial_loss = model(input_ids, targets_with_ignore)
        
        assert partial_loss.item() != full_loss.item(), \
            "ignore_index 应该影响损失计算"


class TestAttentionMechanismStrict:
    """严格验证注意力机制的数学正确性"""

    @pytest.fixture
    def config(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        return config

    def test_attention_weights_sum_to_one(self, config):
        """验证注意力权重和为1"""
        attn = CausalSelfAttention(config)
        attn.eval()
        
        x = torch.randn(1, 8, config.n_embd)
        
        with torch.no_grad():
            q, k, v = attn.c_attn(x).split(attn.n_embd, dim=2)
            B, T, C = x.size()
            q = q.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)
            k = k.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)
            
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(attn.bias[:, :, :T, :T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
        
        att_sums = att.sum(dim=-1)
        
        assert torch.allclose(att_sums, torch.ones_like(att_sums), atol=1e-5), \
            f"注意力权重和 {att_sums} 不等于1"

    def test_causal_mask_prevents_future_attention(self, config):
        """验证因果掩码正确阻止未来位置的关注"""
        attn = CausalSelfAttention(config)
        attn.eval()
        
        x = torch.randn(1, 4, config.n_embd)
        
        with torch.no_grad():
            q, k, v = attn.c_attn(x).split(attn.n_embd, dim=2)
            B, T, C = x.size()
            q = q.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)
            k = k.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)
            
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            
            mask = attn.bias[:, :, :T, :T]
            att_masked = att.masked_fill(mask == 0, float('-inf'))
        
        for i in range(T):
            for j in range(T):
                if j > i:
                    assert att_masked[0, 0, i, j] == float('-inf'), \
                        f"位置 ({i},{j}) 应该被掩码"

    def test_attention_output_dimension(self, config):
        """验证注意力输出维度精确匹配"""
        attn = CausalSelfAttention(config)
        
        batch_size = 3
        seq_len = 12
        x = torch.randn(batch_size, seq_len, config.n_embd)
        
        output = attn(x)
        
        assert output.shape == (batch_size, seq_len, config.n_embd), \
            f"输出形状 {output.shape} 与预期 {(batch_size, seq_len, config.n_embd)} 不匹配"

    def test_attention_head_split_correctness(self, config):
        """验证多头注意力的头分割正确性"""
        attn = CausalSelfAttention(config)
        
        n_head = config.n_head
        n_embd = config.n_embd
        head_dim = n_embd // n_head
        
        assert n_embd % n_head == 0, "嵌入维度必须能被头数整除"
        assert head_dim > 0, "头维度必须为正"
        
        x = torch.randn(1, 8, n_embd)
        qkv = attn.c_attn(x)
        
        assert qkv.shape == (1, 8, 3 * n_embd), \
            f"QKV 形状 {qkv.shape} 与预期 {(1, 8, 3 * n_embd)} 不匹配"


class TestNewGELUStrict:
    """严格验证 GELU 激活函数"""

    def test_gelu_approximation_accuracy(self):
        """验证 GELU 近似精度"""
        gelu = NewGELU()
        
        x = torch.linspace(-5, 5, 1000)
        output = gelu(x)
        
        def exact_gelu(x):
            return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))
        
        exact = exact_gelu(x)
        
        max_diff = (output - exact).abs().max().item()
        
        assert max_diff < 0.02, f"GELU 近似误差 {max_diff} 过大"

    def test_gelu_monotonicity(self):
        """验证 GELU 单调性"""
        gelu = NewGELU()
        
        x = torch.linspace(-10, 10, 1000)
        output = gelu(x)
        
        diff = output[1:] - output[:-1]
        
        assert torch.all(diff >= -1e-6), "GELU 应该是单调递增的"

    def test_gelu_symmetry_properties(self):
        """验证 GELU 对称性质"""
        gelu = NewGELU()
        
        x = torch.tensor([1.0, 2.0, 3.0])
        pos_output = gelu(x)
        neg_output = gelu(-x)
        
        for i, (p, n) in enumerate(zip(pos_output, neg_output)):
            expected_neg = -gelu(x[i:i+1]).item() + 2 * x[i].item() * (1 - gelu(x[i:i+1]).item() / x[i].item() if x[i] != 0 else 0)
            
        assert torch.all(pos_output > 0), "正输入应该产生正输出"
        assert torch.all(neg_output < 0), "负输入应该产生负输出"

    def test_gelu_boundary_behavior(self):
        """验证 GELU 边界行为"""
        gelu = NewGELU()
        
        near_zero = torch.tensor([0.0])
        assert torch.allclose(gelu(near_zero), torch.tensor([0.0]), atol=1e-6)
        
        large_pos = torch.tensor([100.0])
        assert torch.allclose(gelu(large_pos), large_pos, atol=1e-3)
        
        large_neg = torch.tensor([-100.0])
        assert torch.allclose(gelu(large_neg), torch.tensor([0.0]), atol=1e-3)


class TestEmbeddingStrict:
    """严格验证嵌入层"""

    @pytest.fixture
    def config(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        return config

    def test_token_embedding_lookup_correctness(self, config):
        """验证 token 嵌入查找正确性"""
        model = GPT(config)
        
        token_id = 42
        input_ids = torch.tensor([[token_id]])
        
        with torch.no_grad():
            tok_emb = model.transformer.wte(input_ids)
            expected = model.transformer.wte.weight[token_id]
        
        assert torch.allclose(tok_emb[0, 0], expected), \
            "Token 嵌入查找结果与权重不匹配"

    def test_position_embedding_range(self, config):
        """验证位置嵌入范围"""
        model = GPT(config)
        
        pos_emb_weight = model.transformer.wpe.weight
        
        assert pos_emb_weight.shape[0] == config.block_size
        assert pos_emb_weight.shape[1] == config.n_embd
        
        assert not torch.all(pos_emb_weight == 0), "位置嵌入不应全为零"
        
        std = pos_emb_weight.std().item()
        assert 0.01 < std < 1.0, f"位置嵌入标准差 {std} 异常"

    def test_embedding_gradient_flow(self, config):
        """验证嵌入层梯度流"""
        model = GPT(config)
        
        input_ids = torch.randint(0, config.vocab_size, (2, 8))
        targets = torch.randint(0, config.vocab_size, (2, 8))
        
        _, loss = model(input_ids, targets)
        loss.backward()
        
        assert model.transformer.wte.weight.grad is not None
        assert model.transformer.wpe.weight.grad is not None
        
        wte_grad_norm = model.transformer.wte.weight.grad.norm().item()
        wpe_grad_norm = model.transformer.wpe.weight.grad.norm().item()
        
        assert wte_grad_norm > 0, "Token 嵌入梯度应为非零"
        assert wpe_grad_norm > 0, "位置嵌入梯度应为非零"


class TestLayerNormStrict:
    """严格验证 LayerNorm"""

    @pytest.fixture
    def config(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        return config

    def test_layer_norm_statistics(self, config):
        """验证 LayerNorm 输出统计特性"""
        model = GPT(config)
        
        ln = model.transformer.ln_f
        
        torch.manual_seed(42)
        x = torch.randn(2, 8, config.n_embd) * 10 + 5
        
        with torch.no_grad():
            output = ln(x)
        
        mean = output.mean(dim=-1)
        var = output.var(dim=-1, unbiased=False)
        
        assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-5), \
            f"LayerNorm 输出均值 {mean} 不为0"
        assert torch.allclose(var, torch.ones_like(var), atol=1e-4), \
            f"LayerNorm 输出方差 {var} 不为1"

    def test_layer_norm_affine_parameters(self, config):
        """验证 LayerNorm 仿射参数"""
        model = GPT(config)
        
        ln = model.transformer.ln_f
        
        assert ln.weight.shape == (config.n_embd,)
        assert ln.bias.shape == (config.n_embd,)
        
        assert torch.allclose(ln.weight, torch.ones_like(ln.weight))
        assert torch.allclose(ln.bias, torch.zeros_like(ln.bias))


class TestForwardPassStrict:
    """严格验证前向传播"""

    @pytest.fixture
    def config(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        return config

    def test_logits_probability_distribution(self, config):
        """验证 logits 可以转换为有效概率分布"""
        model = GPT(config)
        model.eval()
        
        input_ids = torch.randint(0, config.vocab_size, (1, 8))
        
        with torch.no_grad():
            logits, _ = model(input_ids)
        
        probs = F.softmax(logits, dim=-1)
        
        assert torch.all(probs >= 0), "概率应该非负"
        assert torch.all(probs <= 1), "概率应该 <= 1"
        
        prob_sums = probs.sum(dim=-1)
        assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5), \
            f"概率和 {prob_sums} 不等于1"

    def test_output_determinism_with_seed(self, config):
        """验证固定种子下输出的确定性"""
        model = GPT(config)
        model.eval()
        
        torch.manual_seed(42)
        input_ids = torch.randint(0, config.vocab_size, (1, 8))
        
        with torch.no_grad():
            output1, _ = model(input_ids)
            output2, _ = model(input_ids)
        
        assert torch.equal(output1, output2), "相同输入应该产生相同输出"

    def test_residual_connection_preservation(self, config):
        """验证残差连接正确保留信息"""
        block = Block(config)
        block.eval()
        
        x = torch.randn(1, 4, config.n_embd)
        
        with torch.no_grad():
            output = block(x)
        
        assert output.shape == x.shape
        
        assert not torch.equal(output, x), "输出应该与输入不同（经过变换）"

    def test_sequence_length_independence(self, config):
        """验证不同序列长度的独立处理"""
        model = GPT(config)
        model.eval()
        
        torch.manual_seed(42)
        
        with torch.no_grad():
            for seq_len in [4, 8, 16]:
                input_ids = torch.randint(0, config.vocab_size, (1, seq_len))
                logits, _ = model(input_ids)
                
                assert logits.shape == (1, seq_len, config.vocab_size)


class TestGradientNumericsStrict:
    """严格验证梯度数值"""

    @pytest.fixture
    def config(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        return config

    def test_gradient_numerical_stability(self, config):
        """验证梯度数值稳定性"""
        model = GPT(config)
        
        for scale in [1e-3, 1.0, 1e3]:
            input_ids = torch.randint(0, config.vocab_size, (2, 8))
            targets = torch.randint(0, config.vocab_size, (2, 8))
            
            model.zero_grad()
            logits, loss = model(input_ids, targets)
            loss.backward()
            
            for name, param in model.named_parameters():
                if param.grad is not None:
                    assert not torch.isnan(param.grad).any(), \
                        f"参数 {name} 梯度包含 NaN"
                    assert not torch.isinf(param.grad).any(), \
                        f"参数 {name} 梯度包含 Inf"

    def test_gradient_direction_consistency(self, config):
        """验证梯度方向一致性"""
        model = GPT(config)
        
        input_ids = torch.randint(0, config.vocab_size, (2, 8))
        targets = torch.randint(0, config.vocab_size, (2, 8))
        
        model.zero_grad()
        _, loss = model(input_ids, targets)
        loss.backward()
        
        grads1 = {name: param.grad.clone() for name, param in model.named_parameters() 
                  if param.grad is not None}
        
        model.zero_grad()
        _, loss = model(input_ids, targets)
        loss.backward()
        
        grads2 = {name: param.grad.clone() for name, param in model.named_parameters() 
                  if param.grad is not None}
        
        for name in grads1:
            assert torch.equal(grads1[name], grads2[name]), \
                f"参数 {name} 梯度方向不一致"

    def test_gradient_scale_with_loss_scale(self, config):
        """验证梯度与损失缩放的关系"""
        model = GPT(config)
        
        input_ids = torch.randint(0, config.vocab_size, (2, 8))
        targets = torch.randint(0, config.vocab_size, (2, 8))
        
        model.zero_grad()
        _, loss = model(input_ids, targets)
        loss.backward()
        
        original_grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() 
                                  if p.grad is not None) ** 0.5
        
        model.zero_grad()
        scaled_loss = loss * 2.0
        scaled_loss.backward()
        
        scaled_grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() 
                                if p.grad is not None) ** 0.5
        
        ratio = scaled_grad_norm / original_grad_norm
        assert abs(ratio - 2.0) < 0.1, \
            f"梯度缩放比例 {ratio} 与预期 2.0 不匹配"


class TestWeightInitializationStrict:
    """严格验证权重初始化"""

    def test_weight_distribution_statistics(self):
        """验证权重分布统计特性"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 1000
        config.block_size = 128
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        wte_weight = model.transformer.wte.weight
        
        mean = wte_weight.mean().item()
        std = wte_weight.std().item()
        
        assert abs(mean) < 0.1, f"Token 嵌入均值 {mean} 偏离0"
        assert 0.01 < std < 0.1, f"Token 嵌入标准差 {std} 异常"

    def test_residual_projection_initialization(self):
        """验证残差投影的特殊初始化"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        for i, block in enumerate(model.transformer.h):
            c_proj_weight = block.attn.c_proj.weight
            std = c_proj_weight.std().item()
            
            expected_std = 0.02 / math.sqrt(2 * config.n_layer)
            
            assert abs(std - expected_std) < expected_std * 0.5, \
                f"Block {i} c_proj 标准差 {std} 与预期 {expected_std} 差异过大"


class TestGenerationStrict:
    """严格验证生成功能"""

    @pytest.fixture
    def config(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        return config

    def test_generate_output_validity(self, config):
        """验证生成输出在有效范围内"""
        model = GPT(config)
        model.eval()
        
        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        
        with torch.no_grad():
            output = model.generate(input_ids, max_new_tokens=10)
        
        assert torch.all(output >= 0), "生成的 token ID 应该非负"
        assert torch.all(output < config.vocab_size), \
            f"生成的 token ID 应该小于词汇表大小 {config.vocab_size}"

    def test_generate_temperature_effect(self, config):
        """验证温度参数对生成的影响"""
        model = GPT(config)
        model.eval()
        
        torch.manual_seed(42)
        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        
        outputs = []
        for temp in [0.1, 1.0, 10.0]:
            torch.manual_seed(42)
            with torch.no_grad():
                output = model.generate(input_ids, max_new_tokens=5, 
                                        temperature=temp, do_sample=True)
            outputs.append(output)
        
        assert not all(torch.equal(outputs[0], o) for o in outputs[1:]), \
            "不同温度应该产生不同输出"

    def test_generate_sequence_length(self, config):
        """验证生成序列长度正确"""
        model = GPT(config)
        model.eval()
        
        input_len = 5
        new_tokens = 10
        
        input_ids = torch.randint(0, config.vocab_size, (1, input_len))
        
        with torch.no_grad():
            output = model.generate(input_ids, max_new_tokens=new_tokens)
        
        assert output.shape[1] == input_len + new_tokens, \
            f"输出长度 {output.shape[1]} 与预期 {input_len + new_tokens} 不匹配"
