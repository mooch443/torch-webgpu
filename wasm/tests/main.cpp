#include <Python.h>
#include <torch_webgpu/wasm.h>

#include <emscripten/emscripten.h>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>

extern "C" PyObject *PyInit__C();

namespace
{
    void *run_test(void *)
    {
        Py_Initialize();
        auto *script = std::fopen("/training.py", "r");
        const int result = script ? PyRun_SimpleFileEx(script, "/training.py", 1) : -1;
        if (!script)
            std::perror("/training.py");
        const int finalized = Py_FinalizeEx();
        std::puts(result == 0 && finalized == 0 ? "WebGPU browser test passed" : "WebGPU browser test failed");
        return nullptr;
    }
}

int main()
{
    if (setenv("PYTHONHOME", "/python", 1) != 0 ||
        setenv("TORCH_WEBGPU_DISABLE_CPU_FALLBACK", "1", 1) != 0 ||
        PyImport_AppendInittab("torch._C", PyInit__C) != 0 ||
        !torch_webgpu::wasm::register_python_module() ||
        !torch_webgpu::wasm::start_worker())
    {
        std::fputs("Could not initialize the WebGPU browser test\n", stderr);
        return 1;
    }

    pthread_t runner;
    if (pthread_create(&runner, nullptr, run_test, nullptr) != 0)
    {
        std::fputs("Could not start the Python worker\n", stderr);
        return 1;
    }
    pthread_detach(runner);
    emscripten_exit_with_live_runtime();
}
