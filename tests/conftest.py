import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mingpt'))

from mingpt.model import GPT
from mingpt.utils import CfgNode as CN


@pytest.fixture
def small_gpt_config():
    config = CN()
    config.model_type = 'gpt-nano'
    config.vocab_size = 100
    config.block_size = 32
    config.embd_pdrop = 0.0
    config.resid_pdrop = 0.0
    config.attn_pdrop = 0.0
    return config


@pytest.fixture
def small_gpt_model(small_gpt_config):
    return GPT(small_gpt_config)


@pytest.fixture
def sample_input_ids():
    return torch.randint(0, 100, (2, 16))


@pytest.fixture
def sample_targets():
    return torch.randint(0, 100, (2, 16))


@pytest.fixture
def train_config():
    config = CN()
    config.learning_rate = 3e-4
    config.betas = (0.9, 0.95)
    config.weight_decay = 0.1
    return config


@pytest.fixture
def mock_encoder():
    mock_enc = MagicMock()
    mock_enc.encode.return_value = [1, 2, 3, 4, 5]
    mock_enc.decode.return_value = "Hello World"
    return mock_enc


@pytest.fixture
def mock_bpe_tokenizer(mock_encoder):
    with patch('mingpt.bpe.get_encoder') as mock_get_encoder:
        mock_get_encoder.return_value = mock_encoder
        from mingpt.bpe import BPETokenizer
        tokenizer = BPETokenizer()
        tokenizer.encoder = mock_encoder
        return tokenizer


@pytest.fixture
def simple_dataset():
    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, size=100, seq_len=16, vocab_size=100):
            self.data = torch.randint(0, vocab_size, (size, seq_len))
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            x = self.data[idx][:-1]
            y = self.data[idx][1:]
            return x, y
    
    return SimpleDataset()
