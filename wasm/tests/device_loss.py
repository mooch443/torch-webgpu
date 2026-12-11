import time
import torch

assert torch.webgpu.is_available()
torch.webgpu._destroy_test_device()
deadline = time.monotonic() + 5.0
while torch.webgpu.is_available() and time.monotonic() < deadline:
    time.sleep(0.02)
assert not torch.webgpu.is_available()
assert torch.webgpu.device_count() == 0
assert torch.ones(3).sum().item() == 3
