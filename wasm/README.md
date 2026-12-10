# Static browser build

The `browser-wasm` branch adds a CMake target for embedding the WebGPU device
in a wasm32 Emscripten executable. It uses Emdawnwebgpu and links to the host's
existing Torch and CPython. The native package still uses the upstream Python
build and native Dawn.

The port targets PyTorch 2.7.1
(`e2d141dbde55c2a4370fac5165b0561b6af4798b`), CPython 3.11.14, Emscripten 7.0.4,
and the Emdawnwebgpu port pinned by that SDK. Build PyTorch for Wasm using the
host's portability patch. TRex's browser distribution supplies that patch and
the dependency build recipe. The device sources are compiled against the same
Torch headers, generated ATen headers, and libraries that the host links.

## Link the device

Define the host's Torch and CPython targets before including this checkout.
By default the backend uses `torch_python` and `Python3::Python`. Set
`TORCH_WEBGPU_TORCH_TARGET` or `TORCH_WEBGPU_PYTHON_TARGET` to use host targets
under different names. The Torch target should provide the include directories
and link inputs for the host's static Torch build, including torch_python.

```cmake
add_subdirectory(torch-webgpu)
target_link_libraries(my_browser_app PRIVATE torch_webgpu::wasm)
```

The target builds a static archive, keeps its operator registration objects
at the final link, and supplies the Emdawnwebgpu and symbol wrapping options.
Use the same pthread and C++ exception settings as Torch. The executable
needs an available browser worker for WebGPU and a separate pthread for
synchronous Torch calls. Serve the page in a secure, cross-origin-isolated
context to enable WebGPU and shared Wasm memory.

Start the GPU owner worker with `torch_webgpu::wasm::start_worker()` from
browser startup. Register the built-in module with
`torch_webgpu::wasm::register_python_module()` before initializing CPython.
Both hooks are declared in `<torch_webgpu/wasm.h>` and return success or
failure. On the Python worker, import the backend after importing Torch:

```python
import torch
import _torch_webgpu_wasm

if torch.webgpu.is_available():
    result = torch.ones(4, device="webgpu")
```

The import installs `torch.webgpu` and claims the process's `PrivateUse1`
device slot. Adapter initialization is lazy. Browsers that reject growable
upload views receive a fixed-size copy of those views. On WebKit versions
that cannot compile storage compare-exchange, indexed reductions use two GPU
passes that group writes by destination word and then apply them. Set
`TORCH_WEBGPU_DISABLE_CPU_FALLBACK=1` before using the device to require a
native kernel for every operation.

## Standalone browser test

Set `TORCH_WEBGPU_BUILD_BROWSER_TEST=ON` to build
`torch_webgpu_browser_test.html` in the same CMake project. Set
`TORCH_WEBGPU_TEST_PYTHON_ROOT` to the staged Wasm CPython tree containing its
standard library, the Torch Python package, and its Python dependencies.
The host Torch link inputs must also supply `PyInit__C` from PyTorch's
`torch/csrc/stub.c`. For a static embed, use the same symbol-localized
torch_python archive as the host if the Torch and CPython opcode tables
otherwise collide. The test registers `torch._C` and the WebGPU module
before starting CPython.

Serve the generated files over localhost with COOP and COEP headers. Open
the HTML page in a WebGPU browser and check the page's output for
`WebGPU browser test passed`. The test checks device registration,
matmul and readback, repeated-index scatter-add for FP32 and packed int16,
Adam and AdamW parity, and buffer reuse with CPU fallback disabled. Set
`-sGROWABLE_ARRAYBUFFERS=2` at link time to exercise uploads from growable
Wasm memory on browsers that provide that API.
