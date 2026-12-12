"""Compare WebGPU training with CPU inside a Wasm CPython host."""

import copy

import torch
from torch import nn
import _torch_webgpu_wasm


def train_step(model, optimizer, images, targets):
    optimizer.zero_grad()
    prediction = model(images)
    loss = nn.functional.cross_entropy(prediction, targets)
    loss.backward()
    optimizer.step()
    return prediction.detach().cpu(), loss.detach().cpu()


def check_optimizer(optimizer_type):
    torch.manual_seed(321)
    cpu_model = nn.Sequential(
        # BatchNorm removes the convolution bias in training mode.
        nn.Conv2d(1, 4, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(4),
        nn.ReLU(),
        nn.AvgPool2d(2),
        nn.Flatten(),
        nn.Linear(64, 3),
    )
    gpu_model = copy.deepcopy(cpu_model).to("webgpu:0")
    cpu_optimizer = optimizer_type(cpu_model.parameters(), lr=0.01)
    gpu_optimizer = optimizer_type(gpu_model.parameters(), lr=0.01)
    images = torch.linspace(-1, 1, 4 * 8 * 8).reshape(4, 1, 8, 8)
    targets = torch.tensor([0, 1, 2, 1])
    gpu_images = images.to("webgpu:0")
    gpu_targets = targets.to("webgpu:0")

    for iteration in range(3):
        cpu_prediction, cpu_loss = train_step(cpu_model, cpu_optimizer, images, targets)
        gpu_prediction, gpu_loss = train_step(gpu_model, gpu_optimizer, gpu_images, gpu_targets)
        torch.testing.assert_close(gpu_prediction, cpu_prediction, rtol=2e-3, atol=2e-4)
        torch.testing.assert_close(gpu_loss, cpu_loss, rtol=2e-3, atol=2e-4)
        for (name, cpu_param), (_, gpu_param) in zip(cpu_model.named_parameters(), gpu_model.named_parameters(), strict=True):
            torch.testing.assert_close(gpu_param.grad.cpu(), cpu_param.grad, rtol=3e-3, atol=3e-4,
                                       msg=lambda error: f"{optimizer_type.__name__}, iteration {iteration}, {name} gradient\n{error}")
            torch.testing.assert_close(gpu_param.detach().cpu(), cpu_param.detach(), rtol=3e-3, atol=3e-4,
                                       msg=lambda error: f"{optimizer_type.__name__}, iteration {iteration}, {name} parameter\n{error}")


def check_scatter_add(dtype):
    initial = torch.tensor([4, 9, 12, 3], dtype=dtype)
    values = torch.tensor([5, -2, 6, 8, 1, -3], dtype=dtype)
    indices = torch.tensor([1, 0, 1, 2, 0, 1])
    gpu_values = values.to("webgpu:0")
    gpu_indices = indices.to("webgpu:0")
    result = initial.to("webgpu:0")

    before = torch.webgpu.runtime_stats()["dispatches"]
    result.scatter_add_(0, gpu_indices, gpu_values)
    assert torch.webgpu.runtime_stats()["dispatches"] > before
    torch.testing.assert_close(result.cpu(), torch.tensor([3, 17, 20, 3], dtype=dtype))


def check_same_buffer_copy():
    values = torch.tensor([2., 4., 8., 16., 0., 0., 0., 0.], device="webgpu:0")
    values[4:].copy_(values[:4])
    torch.testing.assert_close(values.cpu(), torch.tensor([2., 4., 8., 16., 2., 4., 8., 16.]))


def check_concatenation():
    left = torch.arange(24, dtype=torch.float16).reshape(4, 6).T
    right = left[:, :2]
    expected = torch.cat((left, right), dim=1)
    gpu_left, gpu_right = left.to("webgpu"), right.to("webgpu")
    before = torch.webgpu.runtime_stats()["dispatches"]
    result = torch.cat((gpu_left, gpu_right), dim=1)
    assert torch.webgpu.runtime_stats()["dispatches"] - before == 1
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    output_storage = torch.zeros(6, 12, dtype=torch.float16, device="webgpu")
    torch.cat((gpu_left, gpu_right), dim=1, out=output_storage[:, ::2])
    torch.testing.assert_close(output_storage[:, ::2].cpu(), expected, rtol=0, atol=0)
    assert not output_storage[:, 1::2].cpu().any()


def check_attention_and_half_matmul():
    torch.manual_seed(127)
    query = torch.randn(1, 2, 33, 32)
    key = torch.randn(1, 2, 47, 32)
    value = torch.randn(1, 2, 47, 16)
    attention = nn.functional.scaled_dot_product_attention
    expected = attention(query, key, value, is_causal=True)
    result = attention(query.to("webgpu"), key.to("webgpu"), value.to("webgpu"), is_causal=True)
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-4, atol=2e-5)

    inputs = torch.randn(2, 32).half()
    weights = torch.randn(32, 48).half()
    result = inputs.to("webgpu") @ weights.to("webgpu")
    torch.testing.assert_close(result.cpu(), (inputs.float() @ weights.float()).half(), rtol=1e-3, atol=1e-3)


def check_long_rows():
    values = torch.zeros(9000, dtype=torch.float16)
    values[:1024] = 128
    values[1024:2048] = -128
    gpu = values.to("webgpu")
    torch.testing.assert_close(gpu.cumsum(0).cpu(), values.cumsum(0), atol=0, rtol=0)
    assert gpu.cumsum(0)[2047].cpu() == 0

    logits = torch.linspace(-10, 10, 20000)
    gpu = logits.to("webgpu")
    torch.testing.assert_close(gpu.log_softmax(0).cpu(), logits.log_softmax(0), rtol=1e-5, atol=1e-5)
    selected, indices = gpu.topk(16)
    expected, expected_indices = logits.topk(16)
    torch.testing.assert_close(selected.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(indices.cpu(), expected_indices)


def check_buffer_reuse():
    before = torch.webgpu.memory_stats()["allocated_bytes"]
    for _ in range(2):
        cpu = torch.full((4096, 2048), 3., dtype=torch.float32)
        first = cpu.to("webgpu:0")
        second = first + 2.
        used = torch.webgpu.memory_stats()["allocated_bytes"]
        assert used - before >= 2 * cpu.numel() * cpu.element_size()
        torch.testing.assert_close(second[-1, -4:].cpu(), torch.tensor([5., 5., 5., 5.]))
        del second, first
        torch.webgpu.synchronize()
        assert torch.webgpu.memory_stats()["allocated_bytes"] == before


assert torch.webgpu is _torch_webgpu_wasm
assert torch.webgpu.is_available(), "Could not initialize the WebGPU device"
assert torch.webgpu.device_count() == 1
with torch.webgpu.device("webgpu:0"):
    left = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    right = left.T.contiguous()
    before = torch.webgpu.runtime_stats()["dispatches"]
    result = left.to("webgpu:0") @ right.to("webgpu:0")
    assert result.device == torch.device("webgpu:0")
    torch.testing.assert_close(result.cpu(), left @ right)
    assert torch.webgpu.runtime_stats()["dispatches"] > before
check_same_buffer_copy()
check_scatter_add(torch.float32)
check_scatter_add(torch.int16)
print("WebGPU scatter-add passed for FP32 and packed int16", flush=True)
check_concatenation()
check_attention_and_half_matmul()
check_long_rows()
print("WebGPU concatenation, attention, half matmul and long-row operations passed", flush=True)
before = torch.webgpu.runtime_stats()["dispatches"]
check_optimizer(torch.optim.Adam)
check_optimizer(torch.optim.AdamW)
torch.webgpu.synchronize()
dispatches = torch.webgpu.runtime_stats()["dispatches"] - before
assert dispatches > 0, "Training did not dispatch any WebGPU kernels"
check_buffer_reuse()
fallbacks = torch.webgpu.fallback_stats()
assert not fallbacks, f"WebGPU training and storage operations used CPU fallback {fallbacks}"
print(f"WebGPU training test passed for Adam and AdamW ({dispatches} GPU dispatches)", flush=True)
print(f"WebGPU training CPU fallbacks {fallbacks}", flush=True)
