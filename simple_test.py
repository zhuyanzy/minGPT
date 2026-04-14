import sys
sys.path.insert(0, '.')

import torch
print("PyTorch version:", torch.__version__)

from mingpt.model import GPT
print("\n=== Testing Model Creation ===")
config = GPT.get_default_config()
config.model_type = None
config.n_layer = 2
config.n_head = 2
config.n_embd = 64
config.vocab_size = 1000
config.block_size = 32

model = GPT(config)
print("Model created successfully!")

print("\n=== Testing Forward Pass ===")
idx = torch.randint(0, 1000, (2, 16))
targets = torch.randint(0, 1000, (2, 16))
logits, loss = model(idx, targets)
print(f"Logits shape: {logits.shape}")
print(f"Loss value: {loss.item():.4f}")
print("Forward pass OK!")

print("\n=== Testing Gradients ===")
loss.backward()
grads_ok = all(p.grad is not None for p in model.parameters() if p.requires_grad)
print(f"All parameters have gradients: {grads_ok}")

print("\n=== Testing Generation ===")
result = model.generate(idx, max_new_tokens=5)
print(f"Generated sequence shape: {result.shape}")
print("Generation OK!")

print("\n=== Testing Save/Load ===")
state_dict = model.state_dict()
model2 = GPT(config)
model2.load_state_dict(state_dict)
print("Save/Load OK!")

print("\n" + "="*50)
print("ALL BASIC TESTS PASSED!")
print("="*50)
