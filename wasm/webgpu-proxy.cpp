#include <torch_webgpu/wasm.h>

#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <pthread.h>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <emscripten/emscripten.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#include <webgpu/webgpu.h>

namespace {

std::atomic<pthread_t> gpu_thread{};
std::mutex start_mutex;

emscripten::ProxyingQueue& gpu_queue() {
    static emscripten::ProxyingQueue queue;
    return queue;
}

template<class Call>
auto on_browser(Call call) {
    // The standalone smoke test owns a separate device on the browser main thread.
    if (emscripten_is_main_runtime_thread())
        return call();

    const auto owner = gpu_thread.load();
    if (not owner)
        throw std::runtime_error("Could not start the browser WebGPU worker");
    if (pthread_equal(pthread_self(), owner))
        return call();

    if constexpr (std::is_void_v<decltype(call())>) {
        if (not gpu_queue().proxySync(owner, call))
            throw std::runtime_error("Could not proxy a call to the browser WebGPU worker");
    } else {
        decltype(call()) result{};
        if (not gpu_queue().proxySync(owner, [&] { result = call(); }))
            throw std::runtime_error("Could not proxy a call to the browser WebGPU worker");
        return result;
    }
}

constexpr uint64_t completed_future = UINT64_MAX;

template<class Info>
struct PendingCallback {
    Info original;
    emscripten::ProxyingQueue::ProxyingCtx completion;
    std::exception_ptr error;
    bool submitted = false;
    bool delivered = false;

    template<class Tuple, size_t... Indices>
    void deliver(const Tuple& args, std::index_sequence<Indices...>) {
        try {
            original.callback(std::get<Indices>(args)..., original.userdata1, original.userdata2);
        } catch (...) {
            error = std::current_exception();
        }
        delivered = true;
        if (submitted)
            completion.finish();
    }
};

template<class Info, class Call>
WGPUFuture on_browser(Info& info, Call call) {
    if (info.mode != WGPUCallbackMode_WaitAnyOnly)
        return on_browser(call);

    const auto owner = gpu_thread.load();
    if (not owner)
        throw std::runtime_error("Could not start the browser WebGPU worker");
    if (emscripten_is_main_runtime_thread() || pthread_equal(pthread_self(), owner))
        throw std::runtime_error("Synchronous PyTorch WebGPU calls require a separate Wasm pthread");

    // The calling pthread can wait without suspending WASM or blocking the
    // browser event loop. Browser callbacks may run during submission itself.
    PendingCallback<Info> pending{.original = info};
    if (not gpu_queue().proxySyncWithCtx(owner, [&](auto completion) {
        pending.completion = completion;
        info.mode = WGPUCallbackMode_AllowSpontaneous;
        info.userdata1 = &pending;
        info.userdata2 = nullptr;
        info.callback = []<class... Args>(Args... args) {
            constexpr auto payload_count = sizeof...(Args) - 2;
            auto values = std::make_tuple(args...);
            auto* state = static_cast<PendingCallback<Info>*>(std::get<payload_count>(values));
            state->deliver(values, std::make_index_sequence<payload_count>());
        };
        call();
        pending.submitted = true;
        if (pending.delivered)
            completion.finish();
    }))
        throw std::runtime_error("Could not proxy a request to the browser WebGPU worker");

    if (pending.error)
        std::rethrow_exception(pending.error);
    // The port's original callback has already executed before the pthread wakes.
    return WGPUFuture{completed_future};
}

} // namespace

extern "C" void torch_webgpu_bound_requests();

bool torch_webgpu::wasm::start_worker(bool reject_adapter) {
    std::lock_guard lock(start_mutex);
    if (gpu_thread.load())
        return true;
    // A dedicated event loop can deliver browser callbacks while the host or an
    // autograd caller waits. It also owns handles released by allocator threads.
    pthread_t owner;
    static int adapter_fixture = 1;
    if (pthread_create(&owner, nullptr, [](void* fixture) -> void* {
            torch_webgpu_bound_requests();
            if (fixture)
                EM_ASM({
                    if (navigator['gpu'])
                        navigator['gpu']['requestAdapter'] = () => Promise.resolve(null);
                });
            emscripten_exit_with_live_runtime();
            return nullptr;
        }, reject_adapter ? &adapter_fixture : nullptr) == 0)
    {
        gpu_thread.store(owner);
        pthread_detach(owner);
        return true;
    }
    return false;
}

#define TORCH_WEBGPU_PROXY(result, name, params, args) \
    extern "C" result __real_##name params; \
    extern "C" result __wrap_##name params { \
        return on_browser([&] { return __real_##name args; }); \
    }

#define TORCH_WEBGPU_PROXY_FUTURE(result, name, params, args) \
    extern "C" result __real_##name params; \
    extern "C" result __wrap_##name params { \
        return on_browser(callbackInfo, [&] { return __real_##name args; }); \
    }

#include "webgpu-proxy.inc"

#undef TORCH_WEBGPU_PROXY
#undef TORCH_WEBGPU_PROXY_FUTURE

extern "C" void torch_webgpu_write_buffer(WGPUQueue, WGPUBuffer, uint64_t, const void*, size_t);

extern "C" void __wrap_wgpuQueueWriteBuffer(WGPUQueue queue, WGPUBuffer buffer, uint64_t offset,
                                            const void* data, size_t size) {
    on_browser([&] { torch_webgpu_write_buffer(queue, buffer, offset, data, size); });
}

extern "C" WGPUWaitStatus __wrap_wgpuInstanceWaitAny(WGPUInstance, size_t count,
                                                   WGPUFutureWaitInfo* futures, uint64_t) {
    // torch-webgpu waits on futures from the blocking requests above.
    for (size_t i = 0; i < count; ++i) {
        if (futures[i].future.id != completed_future)
            return WGPUWaitStatus_Error;
        futures[i].completed = true;
    }
    return WGPUWaitStatus_Success;
}
