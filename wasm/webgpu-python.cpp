#include <torch_webgpu/wasm.h>

#include <Python.h>
#include <emscripten/heap.h>
#include <torch/csrc/Generator.h>
#include <core/allocator.h>
#include <core/context.h>
#include <core/generator.h>
#include <core/kernel.h>
#include <exception>
#include <mutex>
#include <string>
#include <core/stream.h>
#include <ops/fallback.h>

namespace {

class ReleaseGIL {
public:
    ReleaseGIL() : _state(PyEval_SaveThread()) {}
    ~ReleaseGIL() { PyEval_RestoreThread(_state); }

    ReleaseGIL(const ReleaseGIL&) = delete;
    ReleaseGIL& operator=(const ReleaseGIL&) = delete;

private:
    PyThreadState* _state;
};

bool available() {
    ReleaseGIL release;
    return torch_webgpu::core::is_available();
}

PyObject* is_available(PyObject*, PyObject*) {
    return PyBool_FromLong(available());
}

PyObject* device_count(PyObject*, PyObject*) {
    return PyLong_FromLong(available() ? 1 : 0);
}

PyObject* current_device(PyObject*, PyObject*) {
    return PyLong_FromLong(0);
}

PyObject* get_device_name(PyObject*, PyObject*) {
    std::string name;
    try {
        ReleaseGIL release;
        const auto& adapter = torch_webgpu::core::Context::get().info();
        name = adapter.description.empty() ? adapter.architecture : adapter.description;
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    return PyUnicode_FromString(name.empty() ? "WebGPU" : name.c_str());
}

PyObject* lazy_init(PyObject*, PyObject*) {
    try {
        ReleaseGIL release;
        torch_webgpu::core::Context::get().check_errors();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* synchronize(PyObject*, PyObject*) {
    try {
        ReleaseGIL release;
        torch_webgpu::core::Stream::get().synchronize();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* runtime_stats(PyObject*, PyObject*) {
    uint64_t dispatches;
    uint64_t submits;
    uint64_t waits;
    size_t pipelines;
    double initialization_ms;
    double pipeline_build_ms;
    torch_webgpu::core::StreamTransfers transfers;
    try {
        ReleaseGIL release;
        auto& context = torch_webgpu::core::Context::get();
        std::lock_guard lock(context.mutex());
        auto& stream = torch_webgpu::core::Stream::get();
        dispatches = stream.total_dispatches();
        submits = stream.total_submits();
        waits = context.completed_waits();
        pipelines = torch_webgpu::core::pipeline_cache_size();
        initialization_ms = context.initialization_ms();
        pipeline_build_ms = torch_webgpu::core::pipeline_build_time_ms();
        transfers = stream.total_transfers();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    return Py_BuildValue("{s:K,s:K,s:K,s:K,s:K,s:K,s:d,s:d,s:d,s:d}",
                         "dispatches", static_cast<unsigned long long>(dispatches),
                         "submits", static_cast<unsigned long long>(submits),
                         "completed_waits", static_cast<unsigned long long>(waits),
                         "pipelines", static_cast<unsigned long long>(pipelines),
                         "uploaded_bytes", static_cast<unsigned long long>(transfers.bytes.uploaded),
                         "downloaded_bytes", static_cast<unsigned long long>(transfers.bytes.downloaded),
                         "initialization_ms", initialization_ms, "pipeline_build_ms", pipeline_build_ms,
                         "upload_recording_ms", transfers.upload_ms, "readback_ms", transfers.download_ms);
}

PyObject* memory_stats(PyObject*, PyObject*) {
    const auto stats = torch_webgpu::core::memory_stats();
    return Py_BuildValue("{s:L,s:L,s:L,s:K}",
                         "allocated_bytes", static_cast<long long>(stats.allocated_bytes),
                         "reserved_bytes", static_cast<long long>(stats.reserved_bytes),
                         "peak_allocated_bytes", static_cast<long long>(stats.peak_allocated_bytes),
                         "wasm_heap_capacity_bytes", static_cast<unsigned long long>(emscripten_get_heap_size()));
}

PyObject* fallback_stats(PyObject*, PyObject*) {
    auto* result = PyDict_New();
    if (not result)
        return nullptr;
    try {
        for (const auto& [name, stats] : torch_webgpu::ops::fallback_stats()) {
            auto* entry = Py_BuildValue("{s:K,s:K,s:K,s:d}",
                "calls", static_cast<unsigned long long>(stats.calls),
                "uploaded_bytes", static_cast<unsigned long long>(stats.uploaded),
                "downloaded_bytes", static_cast<unsigned long long>(stats.downloaded),
                "milliseconds", stats.milliseconds);
            if (not entry) {
                Py_DECREF(result);
                return nullptr;
            }
            const auto inserted = PyDict_SetItemString(result, name.c_str(), entry);
            Py_DECREF(entry);
            if (inserted < 0) {
                Py_DECREF(result);
                return nullptr;
            }
        }
    } catch (const std::exception& error) {
        Py_DECREF(result);
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    return result;
}

PyObject* is_in_bad_fork(PyObject*, PyObject*) { Py_RETURN_FALSE; }
PyObject* get_amp_supported_dtype(PyObject*, PyObject*) { return PyList_New(0); }

PyObject* call_generator(const char* method, PyObject* arg = nullptr) {
    try {
        auto* generator = THPGenerator_Wrap(torch_webgpu::core::default_generator());
        if (not generator)
            return nullptr;
        auto* result = arg ? PyObject_CallMethod(generator, method, "O", arg)
                           : PyObject_CallMethod(generator, method, nullptr);
        Py_DECREF(generator);
        return result;
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyObject* manual_seed_all(PyObject*, PyObject* seed) {
    auto* result = call_generator("manual_seed", seed);
    if (not result)
        return nullptr;
    Py_DECREF(result);
    Py_RETURN_NONE;
}

PyObject* get_rng_state(PyObject*, PyObject* args) {
    int index = 0;
    if (not PyArg_ParseTuple(args, "|i", &index))
        return nullptr;
    if (index != 0) {
        PyErr_SetString(PyExc_ValueError, "Only WebGPU device index 0 is available");
        return nullptr;
    }
    return call_generator("get_state");
}

PyObject* set_rng_state(PyObject*, PyObject* args) {
    PyObject* state;
    int index = 0;
    if (not PyArg_ParseTuple(args, "O|i", &state, &index))
        return nullptr;
    if (index != 0) {
        PyErr_SetString(PyExc_ValueError, "Only WebGPU device index 0 is available");
        return nullptr;
    }
    auto* result = call_generator("set_state", state);
    if (not result)
        return nullptr;
    Py_DECREF(result);
    Py_RETURN_NONE;
}

#ifdef TORCH_WEBGPU_DIAGNOSTICS
PyObject* destroy_test_device(PyObject*, PyObject*) {
    try {
        ReleaseGIL release;
        torch_webgpu::core::Context::get().device().Destroy();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    Py_RETURN_NONE;
}
#endif

PyMethodDef methods[] = {
#ifdef TORCH_WEBGPU_DIAGNOSTICS
    {"_destroy_test_device", destroy_test_device, METH_NOARGS, "Destroy the current browser device for a device-loss regression."},
#endif
    {"is_available", is_available, METH_NOARGS, "Return whether a WebGPU device is available."},
    {"device_count", device_count, METH_NOARGS, "Return the number of WebGPU devices exposed to PyTorch."},
    {"current_device", current_device, METH_NOARGS, "Return the WebGPU device index."},
    {"get_device_name", get_device_name, METH_NOARGS, "Return the name or architecture reported by the browser."},
    {"synchronize", synchronize, METH_NOARGS, "Wait for submitted WebGPU work to complete."},
    {"runtime_stats", runtime_stats, METH_NOARGS, "Return WebGPU operation counts, tensor transfer bytes, and host timings."},
    {"memory_stats", memory_stats, METH_NOARGS, "Return WebGPU tensor pool usage and Wasm heap capacity."},
    {"fallback_stats", fallback_stats, METH_NOARGS, "Return per-operator CPU fallback counts, transfer bytes and timing."},
    {"_lazy_init", lazy_init, METH_NOARGS, nullptr},
    {"_is_in_bad_fork", is_in_bad_fork, METH_NOARGS, nullptr},
    {"get_amp_supported_dtype", get_amp_supported_dtype, METH_NOARGS, nullptr},
    {"manual_seed_all", manual_seed_all, METH_O, nullptr},
    {"get_rng_state", get_rng_state, METH_VARARGS, nullptr},
    {"set_rng_state", set_rng_state, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_torch_webgpu_wasm", "Browser WebGPU runtime for PyTorch.", -1, methods
};

} // namespace

PyMODINIT_FUNC PyInit__torch_webgpu_wasm() {
    auto* device_module = PyModule_Create(&module);
    if (not device_module)
        return nullptr;

    // Keep the Python device context manager in the built-in module so hosts
    // can load the entire backend without injecting code into the Torch package.
    constexpr auto initialization = R"python(
from contextlib import contextmanager as _contextmanager
import torch as _torch

@_contextmanager
def device(device=None):
    if isinstance(device, str):
        device = _torch.device(device)
    if isinstance(device, _torch.device):
        if device.type != "webgpu":
            raise ValueError(f"Expected a WebGPU device, got {device}")
        device = device.index
    if device not in (None, -1, 0):
        raise ValueError(f"Invalid WebGPU device index {device}. Only index 0 is available.")
    yield

if _torch._C._get_privateuse1_backend_name() != "webgpu":
    _torch.utils.rename_privateuse1_backend("webgpu")
)python";
    auto* globals = PyModule_GetDict(device_module);
    auto* initialized = PyRun_String(initialization, Py_file_input, globals, globals);
    if (not initialized) {
        Py_DECREF(device_module);
        return nullptr;
    }
    Py_DECREF(initialized);

    auto* torch = PyDict_GetItemString(globals, "_torch");
    auto* registered = PyObject_CallMethod(torch, "_register_device_module", "sO", "webgpu", device_module);
    if (not registered) {
        Py_DECREF(device_module);
        return nullptr;
    }
    Py_DECREF(registered);
    return device_module;
}

bool torch_webgpu::wasm::register_python_module() {
    return PyImport_AppendInittab("_torch_webgpu_wasm", PyInit__torch_webgpu_wasm) == 0;
}
