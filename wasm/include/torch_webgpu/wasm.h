#pragma once

namespace torch_webgpu::wasm
{
    // Start the thread that owns the browser GPU handles. Calls that wait for
    // WebGPU results must run on another pthread.
    bool start_worker(bool reject_adapter = false);

    // Call before initializing CPython. Import _torch_webgpu_wasm after Torch
    // is loaded to register torch.webgpu with the dispatcher.
    bool register_python_module();
}
