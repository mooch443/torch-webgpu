#include <array>
#include <atomic>
#include <cstdio>
#include <exception>
#include <memory>
#include <thread>
#include <utility>
#include <emscripten/emscripten.h>
#include <emscripten/eventloop.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#include <webgpu/webgpu_cpp.h>

namespace {

enum class Status : int { idle, running, passed, failed };
std::atomic<Status> status{Status::idle};

constexpr std::array<float, 4> input{2.f, -3.f, 0.f, 9.f};
constexpr std::array<float, 4> expected{5.f, -5.f, 1.f, 19.f};
constexpr auto byte_count = input.size() * sizeof(float);
constexpr auto spontaneous = wgpu::CallbackMode::AllowSpontaneous;

struct Readback {
    std::array<float, input.size()> values{};
    bool copied = false;
};

// GPU handles stay on the browser thread. Only the result and the proxy
// completion cross to the worker, which may block while the browser runs promises.
class WebGPUCompute : public std::enable_shared_from_this<WebGPUCompute> {
public:
    WebGPUCompute(emscripten::ProxyingQueue::ProxyingCtx completion, Readback& result)
        : _completion(completion), _result(&result)
    {}

    void start() {
        _pending = shared_from_this();
        _instance = wgpu::CreateInstance();
        if (not _instance) {
            finish("could not create the WebGPU instance");
            return;
        }

        _timeout = emscripten_set_timeout([](void* data) {
            static_cast<WebGPUCompute*>(data)->finish("browser WebGPU operation timed out");
        }, 30000, this);

        wgpu::RequestAdapterOptions options{};
        options.powerPreference = wgpu::PowerPreference::HighPerformance;
        _instance.RequestAdapter(&options, spontaneous,
            [pending = weak_from_this()](wgpu::RequestAdapterStatus result, wgpu::Adapter adapter, wgpu::StringView message) {
                auto self = pending.lock();
                if (not self)
                    return;
                if (result != wgpu::RequestAdapterStatus::Success || not adapter) {
                    self->finish("could not acquire a WebGPU adapter", message);
                    return;
                }
                self->_adapter = std::move(adapter);
                self->request_device();
            });
    }

private:
    void request_device() {
        wgpu::DeviceDescriptor descriptor{};
        descriptor.label = "WebGPU smoke test";
        _adapter.RequestDevice(&descriptor, spontaneous,
            [pending = weak_from_this()](wgpu::RequestDeviceStatus result, wgpu::Device device, wgpu::StringView message) {
                auto self = pending.lock();
                if (not self)
                    return;
                if (result != wgpu::RequestDeviceStatus::Success || not device) {
                    self->finish("could not acquire a WebGPU device", message);
                    return;
                }
                self->_device = std::move(device);
                self->dispatch();
            });
    }

    void dispatch() {
        _device.PushErrorScope(wgpu::ErrorFilter::Validation);
        wgpu::BufferDescriptor buffer{};
        buffer.size = byte_count;
        buffer.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
        auto storage = _device.CreateBuffer(&buffer);
        buffer.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        _readback = _device.CreateBuffer(&buffer);

        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = R"wgsl(
            @group(0) @binding(0) var<storage, read_write> values: array<f32>;

            @compute @workgroup_size(4)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                values[id.x] = 2.0 * values[id.x] + 1.0;
            }
        )wgsl";
        wgpu::ShaderModuleDescriptor shader_desc{};
        shader_desc.nextInChain = &wgsl;
        wgpu::ComputePipelineDescriptor pipeline_desc{};
        pipeline_desc.compute.module = _device.CreateShaderModule(&shader_desc);
        pipeline_desc.compute.entryPoint = "main";
        auto pipeline = _device.CreateComputePipeline(&pipeline_desc);

        wgpu::BindGroupEntry entry{};
        entry.buffer = storage;
        entry.size = byte_count;
        wgpu::BindGroupDescriptor bind_group{};
        bind_group.layout = pipeline.GetBindGroupLayout(0);
        bind_group.entryCount = 1;
        bind_group.entries = &entry;
        auto group = _device.CreateBindGroup(&bind_group);

        auto queue = _device.GetQueue();
        queue.WriteBuffer(storage, 0, input.data(), byte_count);
        auto encoder = _device.CreateCommandEncoder();
        auto pass = encoder.BeginComputePass();
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, group);
        pass.DispatchWorkgroups(1);
        pass.End();
        encoder.CopyBufferToBuffer(storage, 0, _readback, 0, byte_count);
        auto commands = encoder.Finish();
        queue.Submit(1, &commands);

        _device.PopErrorScope(spontaneous,
            [pending = weak_from_this()](wgpu::PopErrorScopeStatus result, wgpu::ErrorType type, wgpu::StringView message) {
                auto self = pending.lock();
                if (not self)
                    return;
                if (result != wgpu::PopErrorScopeStatus::Success || type != wgpu::ErrorType::NoError) {
                    self->finish("GPU command validation failed", message);
                    return;
                }
                self->read_back();
            });
    }

    void read_back() {
        _readback.MapAsync(wgpu::MapMode::Read, 0, byte_count, spontaneous,
            [pending = weak_from_this()](wgpu::MapAsyncStatus result, wgpu::StringView message) {
                auto self = pending.lock();
                if (not self)
                    return;
                if (result != wgpu::MapAsyncStatus::Success) {
                    self->finish("could not map the GPU readback buffer", message);
                    return;
                }
                auto copied = self->_readback.ReadMappedRange(0, self->_result->values.data(), byte_count);
                self->_readback.Unmap();
                self->_result->copied = copied == wgpu::Status::Success;
                self->finish(self->_result->copied ? nullptr : "could not read the mapped GPU buffer");
            });
    }

    void finish(const char* error, wgpu::StringView message = {}) {
        // Keep GPU handles alive through completion, including on timeout.
        auto keep_alive = std::move(_pending);
        if (_timeout)
            emscripten_clear_timeout(_timeout);
        if (error) {
            if (message.data && message.length == WGPU_STRLEN)
                std::fprintf(stderr, "WebGPU smoke test: %s (%s)\n", error, message.data);
            else if (message.data && message.length)
                std::fprintf(stderr, "WebGPU smoke test: %s (%.*s)\n", error,
                             static_cast<int>(message.length), message.data);
            else
                std::fprintf(stderr, "WebGPU smoke test: %s\n", error);
        }
        _completion.finish();
    }

    emscripten::ProxyingQueue::ProxyingCtx _completion;
    Readback* _result;
    int _timeout = 0;
    std::shared_ptr<WebGPUCompute> _pending;
    wgpu::Instance _instance;
    wgpu::Adapter _adapter;
    wgpu::Device _device;
    wgpu::Buffer _readback;
};

} // namespace

extern "C" EMSCRIPTEN_KEEPALIVE int torch_webgpu_smoke_status() {
    return static_cast<int>(status.load());
}

extern "C" EMSCRIPTEN_KEEPALIVE int torch_webgpu_smoke_test() {
    if (not emscripten_is_main_runtime_thread() || status.load() == Status::running)
        return 0;

    static emscripten::ProxyingQueue browser_queue;
    status.store(Status::running);
    try {
        std::thread([] {
            Readback result;
            const bool completed = browser_queue.proxySyncWithCtx(emscripten_main_runtime_thread_id(),
                [&result](emscripten::ProxyingQueue::ProxyingCtx completion) {
                    std::make_shared<WebGPUCompute>(completion, result)->start();
                });

            if (completed && result.copied && result.values == expected) {
                std::fprintf(stdout, "WebGPU smoke test: passed\n");
                status.store(Status::passed);
            } else {
                if (not completed)
                    std::fprintf(stderr, "WebGPU smoke test: browser thread proxy failed\n");
                else if (result.copied)
                    std::fprintf(stderr, "WebGPU smoke test: readback values differ from the expected results\n");
                status.store(Status::failed);
            }
        }).detach();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "WebGPU smoke test: %s\n", error.what());
        status.store(Status::failed);
        return 0;
    }
    return 1;
}
