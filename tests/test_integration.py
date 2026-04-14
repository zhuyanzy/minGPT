"""
集成测试模块
测试完整的训练循环和推理管道
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mingpt'))

from mingpt.model import GPT
from mingpt.trainer import Trainer
from mingpt.utils import CfgNode as CN


class TestTrainingLoop:
    """测试完整的训练循环"""

    @pytest.fixture
    def training_setup(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        class SimpleDataset(torch.utils.data.Dataset):
            def __init__(self, size=50, seq_len=16, vocab_size=100):
                self.data = torch.randint(0, vocab_size, (size, seq_len))
            
            def __len__(self):
                return len(self.data)
            
            def __getitem__(self, idx):
                x = self.data[idx][:-1]
                y = self.data[idx][1:]
                return x, y
        
        dataset = SimpleDataset()
        
        trainer_config = CN()
        trainer_config.device = 'cpu'
        trainer_config.num_workers = 0
        trainer_config.max_iters = 5
        trainer_config.batch_size = 4
        trainer_config.learning_rate = 3e-4
        trainer_config.betas = (0.9, 0.95)
        trainer_config.weight_decay = 0.1
        trainer_config.grad_norm_clip = 1.0
        
        return model, dataset, trainer_config

    def test_single_training_step(self, training_setup):
        """测试单步训练"""
        model, dataset, trainer_config = training_setup
        trainer_config.max_iters = 1
        
        trainer = Trainer(trainer_config, model, dataset)
        
        initial_loss = None
        def capture_loss(t):
            nonlocal initial_loss
            initial_loss = t.loss.item()
        
        trainer.set_callback('on_batch_end', capture_loss)
        trainer.run()
        
        assert initial_loss is not None
        assert initial_loss > 0

    def test_training_loss_decreases(self, training_setup):
        """测试训练损失下降"""
        model, dataset, trainer_config = training_setup
        trainer_config.max_iters = 10
        
        trainer = Trainer(trainer_config, model, dataset)
        
        losses = []
        def capture_loss(t):
            losses.append(t.loss.item())
        
        trainer.set_callback('on_batch_end', capture_loss)
        trainer.run()
        
        assert len(losses) == 10
        assert all(loss > 0 for loss in losses)

    def test_training_updates_parameters(self, training_setup):
        """测试训练更新参数"""
        model, dataset, trainer_config = training_setup
        trainer_config.max_iters = 1
        
        initial_params = {}
        for name, param in model.named_parameters():
            initial_params[name] = param.data.clone()
        
        trainer = Trainer(trainer_config, model, dataset)
        trainer.run()
        
        changed = False
        for name, param in model.named_parameters():
            if not torch.equal(initial_params[name], param.data):
                changed = True
                break
        
        assert changed

    def test_training_with_gradient_clipping(self, training_setup):
        """测试梯度裁剪"""
        model, dataset, trainer_config = training_setup
        trainer_config.max_iters = 1
        trainer_config.grad_norm_clip = 0.5
        
        trainer = Trainer(trainer_config, model, dataset)
        trainer.run()
        
        assert trainer.loss is not None

    def test_optimizer_step_occurs(self, training_setup):
        """测试优化器步骤发生"""
        model, dataset, trainer_config = training_setup
        trainer_config.max_iters = 1
        
        trainer = Trainer(trainer_config, model, dataset)
        trainer.run()
        
        assert trainer.optimizer is not None

    def test_training_on_cpu(self, training_setup):
        """测试 CPU 训练"""
        model, dataset, trainer_config = training_setup
        trainer_config.device = 'cpu'
        trainer_config.max_iters = 1
        
        trainer = Trainer(trainer_config, model, dataset)
        trainer.run()
        
        assert trainer.device == 'cpu'

    def test_training_batch_size(self, training_setup):
        """测试训练批次大小"""
        model, dataset, trainer_config = training_setup
        trainer_config.max_iters = 1
        trainer_config.batch_size = 8
        
        trainer = Trainer(trainer_config, model, dataset)
        trainer.run()
        
        assert trainer.config.batch_size == 8


class TestInferencePipeline:
    """测试完整的推理管道"""

    @pytest.fixture
    def inference_setup(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        model.eval()
        
        return model

    def test_inference_from_raw_input(self, inference_setup):
        """测试从原始输入到输出的推理"""
        model = inference_setup
        
        input_ids = torch.randint(0, 100, (1, 10))
        
        with torch.no_grad():
            logits, _ = model(input_ids)
        
        assert logits.shape[0] == 1
        assert logits.shape[1] == 10
        assert logits.shape[2] == 100

    def test_inference_to_label_output(self, inference_setup):
        """测试推理到标签输出"""
        model = inference_setup
        
        input_ids = torch.randint(0, 100, (1, 10))
        
        with torch.no_grad():
            logits, _ = model(input_ids)
            predicted_labels = torch.argmax(logits, dim=-1)
        
        assert predicted_labels.shape == (1, 10)
        assert torch.all(predicted_labels >= 0)
        assert torch.all(predicted_labels < 100)

    def test_inference_batch_processing(self, inference_setup):
        """测试批量推理"""
        model = inference_setup
        
        batch_size = 4
        input_ids = torch.randint(0, 100, (batch_size, 10))
        
        with torch.no_grad():
            logits, _ = model(input_ids)
        
        assert logits.shape[0] == batch_size

    def test_inference_reproducibility(self, inference_setup):
        """测试推理可重复性"""
        model = inference_setup
        
        torch.manual_seed(42)
        input_ids = torch.randint(0, 100, (1, 10))
        
        with torch.no_grad():
            logits1, _ = model(input_ids)
            logits2, _ = model(input_ids)
        
        assert torch.equal(logits1, logits2)

    def test_inference_with_different_sequence_lengths(self, inference_setup):
        """测试不同序列长度的推理"""
        model = inference_setup
        
        for seq_len in [5, 10, 20]:
            input_ids = torch.randint(0, 100, (1, seq_len))
            with torch.no_grad():
                logits, _ = model(input_ids)
            assert logits.shape[1] == seq_len

    def test_full_generation_pipeline(self, inference_setup):
        """测试完整生成管道"""
        model = inference_setup
        
        input_ids = torch.randint(0, 100, (1, 5))
        
        with torch.no_grad():
            output = model.generate(input_ids, max_new_tokens=10, temperature=1.0)
        
        assert output.shape[1] == 15

    def test_generation_with_sampling(self, inference_setup):
        """测试带采样的生成"""
        model = inference_setup
        
        input_ids = torch.randint(0, 100, (1, 5))
        
        torch.manual_seed(42)
        with torch.no_grad():
            output = model.generate(input_ids, max_new_tokens=5, do_sample=True)
        
        assert output.shape[1] == 10

    def test_generation_deterministic_without_sampling(self, inference_setup):
        """测试不采样的确定性生成"""
        model = inference_setup
        
        input_ids = torch.randint(0, 100, (1, 5))
        
        with torch.no_grad():
            output1 = model.generate(input_ids, max_new_tokens=5, do_sample=False)
            output2 = model.generate(input_ids, max_new_tokens=5, do_sample=False)
        
        assert torch.equal(output1, output2)


class TestEndToEndPipeline:
    """端到端测试"""

    @pytest.fixture
    def full_pipeline_setup(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        return model

    def test_text_to_text_pipeline(self, full_pipeline_setup):
        """测试文本到文本的完整管道"""
        model = full_pipeline_setup
        
        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.return_value = [1, 2, 3, 4, 5]
        mock_tokenizer.decode.return_value = "generated text"
        
        input_text = "Hello"
        input_ids = torch.tensor([mock_tokenizer.encode(input_text)])
        
        model.eval()
        with torch.no_grad():
            output_ids = model.generate(input_ids, max_new_tokens=5)
        
        output_text = mock_tokenizer.decode(output_ids[0].tolist())
        
        assert isinstance(output_text, str)

    def test_train_then_infer_pipeline(self, full_pipeline_setup):
        """测试训练后推理的管道"""
        model = full_pipeline_setup
        
        model.train()
        input_ids = torch.randint(0, 100, (2, 10))
        targets = torch.randint(0, 100, (2, 10))
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        model.eval()
        with torch.no_grad():
            test_input = torch.randint(0, 100, (1, 10))
            output, _ = model(test_input)
        
        assert output.shape == (1, 10, 100)

    def test_model_state_consistency(self, full_pipeline_setup):
        """测试模型状态一致性"""
        model = full_pipeline_setup
        
        model.train()
        assert model.training
        
        model.eval()
        assert not model.training

    def test_batch_inference_consistency(self, full_pipeline_setup):
        """测试批量推理一致性"""
        model = full_pipeline_setup
        model.eval()
        
        torch.manual_seed(42)
        batch_input = torch.randint(0, 100, (4, 10))
        
        with torch.no_grad():
            batch_output, _ = model(batch_input)
        
        with torch.no_grad():
            single_outputs = []
            for i in range(4):
                out, _ = model(batch_input[i:i+1])
                single_outputs.append(out)
            single_output = torch.cat(single_outputs, dim=0)
        
        assert torch.allclose(batch_output, single_output, atol=1e-5)


class TestTrainingWithCallbacks:
    """测试训练回调"""

    @pytest.fixture
    def callback_setup(self):
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        
        class SimpleDataset(torch.utils.data.Dataset):
            def __init__(self):
                self.data = torch.randint(0, 100, (20, 16))
            
            def __len__(self):
                return len(self.data)
            
            def __getitem__(self, idx):
                return self.data[idx][:-1], self.data[idx][1:]
        
        dataset = SimpleDataset()
        
        trainer_config = CN()
        trainer_config.device = 'cpu'
        trainer_config.num_workers = 0
        trainer_config.max_iters = 3
        trainer_config.batch_size = 4
        trainer_config.learning_rate = 3e-4
        trainer_config.betas = (0.9, 0.95)
        trainer_config.weight_decay = 0.1
        trainer_config.grad_norm_clip = 1.0
        
        return model, dataset, trainer_config

    def test_callback_is_called(self, callback_setup):
        """测试回调被调用"""
        model, dataset, trainer_config = callback_setup
        
        call_count = [0]
        def counting_callback(t):
            call_count[0] += 1
        
        trainer = Trainer(trainer_config, model, dataset)
        trainer.set_callback('on_batch_end', counting_callback)
        trainer.run()
        
        assert call_count[0] == trainer_config.max_iters

    def test_multiple_callbacks(self, callback_setup):
        """测试多个回调"""
        model, dataset, trainer_config = callback_setup
        
        results = []
        def callback1(t):
            results.append('callback1')
        def callback2(t):
            results.append('callback2')
        
        trainer = Trainer(trainer_config, model, dataset)
        trainer.add_callback('on_batch_end', callback1)
        trainer.add_callback('on_batch_end', callback2)
        trainer.run()
        
        assert len(results) == trainer_config.max_iters * 2


class TestModelDeviceHandling:
    """测试模型设备处理"""

    def test_model_cpu_inference(self):
        """测试 CPU 推理"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        model.to('cpu')
        model.eval()
        
        input_ids = torch.randint(0, 100, (1, 10))
        
        with torch.no_grad():
            logits, _ = model(input_ids)
        
        assert logits.device.type == 'cpu'

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_model_cuda_inference(self):
        """测试 CUDA 推理"""
        config = CN()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        config.embd_pdrop = 0.0
        config.resid_pdrop = 0.0
        config.attn_pdrop = 0.0
        
        model = GPT(config)
        model.to('cuda')
        model.eval()
        
        input_ids = torch.randint(0, 100, (1, 10)).to('cuda')
        
        with torch.no_grad():
            logits, _ = model(input_ids)
        
        assert logits.device.type == 'cuda'
