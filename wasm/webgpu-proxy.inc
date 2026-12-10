// The WebGPU functions used by torch-webgpu that touch browser-owned handles.
// AddRef and AdapterInfoFreeMembers only touch the port's C++ objects.
TORCH_WEBGPU_PROXY(WGPUInstance, wgpuCreateInstance,
    (WGPUInstanceDescriptor const * descriptor),
    (descriptor))
TORCH_WEBGPU_PROXY(WGPUStatus, wgpuAdapterGetInfo,
    (WGPUAdapter adapter, WGPUAdapterInfo * info),
    (adapter, info))
TORCH_WEBGPU_PROXY(WGPUStatus, wgpuAdapterGetLimits,
    (WGPUAdapter adapter, WGPULimits * limits),
    (adapter, limits))
TORCH_WEBGPU_PROXY(WGPUBool, wgpuAdapterHasFeature,
    (WGPUAdapter adapter, WGPUFeatureName feature),
    (adapter, feature))
TORCH_WEBGPU_PROXY(void const *, wgpuBufferGetConstMappedRange,
    (WGPUBuffer buffer, size_t offset, size_t size),
    (buffer, offset, size))
TORCH_WEBGPU_PROXY(void *, wgpuBufferGetMappedRange,
    (WGPUBuffer buffer, size_t offset, size_t size),
    (buffer, offset, size))
TORCH_WEBGPU_PROXY(uint64_t, wgpuBufferGetSize,
    (WGPUBuffer buffer),
    (buffer))
TORCH_WEBGPU_PROXY(void, wgpuBufferUnmap,
    (WGPUBuffer buffer),
    (buffer))
TORCH_WEBGPU_PROXY(WGPUComputePassEncoder, wgpuCommandEncoderBeginComputePass,
    (WGPUCommandEncoder commandEncoder, WGPUComputePassDescriptor const * descriptor),
    (commandEncoder, descriptor))
TORCH_WEBGPU_PROXY(void, wgpuCommandEncoderCopyBufferToBuffer,
    (WGPUCommandEncoder commandEncoder, WGPUBuffer source, uint64_t sourceOffset, WGPUBuffer destination, uint64_t destinationOffset, uint64_t size),
    (commandEncoder, source, sourceOffset, destination, destinationOffset, size))
TORCH_WEBGPU_PROXY(WGPUCommandBuffer, wgpuCommandEncoderFinish,
    (WGPUCommandEncoder commandEncoder, WGPUCommandBufferDescriptor const * descriptor),
    (commandEncoder, descriptor))
TORCH_WEBGPU_PROXY(void, wgpuCommandEncoderResolveQuerySet,
    (WGPUCommandEncoder commandEncoder, WGPUQuerySet querySet, uint32_t firstQuery, uint32_t queryCount, WGPUBuffer destination, uint64_t destinationOffset),
    (commandEncoder, querySet, firstQuery, queryCount, destination, destinationOffset))
TORCH_WEBGPU_PROXY(void, wgpuComputePassEncoderDispatchWorkgroups,
    (WGPUComputePassEncoder computePassEncoder, uint32_t workgroupCountX, uint32_t workgroupCountY, uint32_t workgroupCountZ),
    (computePassEncoder, workgroupCountX, workgroupCountY, workgroupCountZ))
TORCH_WEBGPU_PROXY(void, wgpuComputePassEncoderEnd,
    (WGPUComputePassEncoder computePassEncoder),
    (computePassEncoder))
TORCH_WEBGPU_PROXY(void, wgpuComputePassEncoderSetBindGroup,
    (WGPUComputePassEncoder computePassEncoder, uint32_t groupIndex, WGPUBindGroup group, size_t dynamicOffsetCount, uint32_t const * dynamicOffsets),
    (computePassEncoder, groupIndex, group, dynamicOffsetCount, dynamicOffsets))
TORCH_WEBGPU_PROXY(void, wgpuComputePassEncoderSetPipeline,
    (WGPUComputePassEncoder computePassEncoder, WGPUComputePipeline pipeline),
    (computePassEncoder, pipeline))
TORCH_WEBGPU_PROXY(WGPUBindGroupLayout, wgpuComputePipelineGetBindGroupLayout,
    (WGPUComputePipeline computePipeline, uint32_t groupIndex),
    (computePipeline, groupIndex))
TORCH_WEBGPU_PROXY(WGPUBindGroup, wgpuDeviceCreateBindGroup,
    (WGPUDevice device, WGPUBindGroupDescriptor const * descriptor),
    (device, descriptor))
TORCH_WEBGPU_PROXY(WGPUBuffer, wgpuDeviceCreateBuffer,
    (WGPUDevice device, WGPUBufferDescriptor const * descriptor),
    (device, descriptor))
TORCH_WEBGPU_PROXY(WGPUCommandEncoder, wgpuDeviceCreateCommandEncoder,
    (WGPUDevice device, WGPUCommandEncoderDescriptor const * descriptor),
    (device, descriptor))
TORCH_WEBGPU_PROXY(WGPUComputePipeline, wgpuDeviceCreateComputePipeline,
    (WGPUDevice device, WGPUComputePipelineDescriptor const * descriptor),
    (device, descriptor))
TORCH_WEBGPU_PROXY(WGPUQuerySet, wgpuDeviceCreateQuerySet,
    (WGPUDevice device, WGPUQuerySetDescriptor const * descriptor),
    (device, descriptor))
TORCH_WEBGPU_PROXY(WGPUShaderModule, wgpuDeviceCreateShaderModule,
    (WGPUDevice device, WGPUShaderModuleDescriptor const * descriptor),
    (device, descriptor))
TORCH_WEBGPU_PROXY(WGPUStatus, wgpuDeviceGetLimits,
    (WGPUDevice device, WGPULimits * limits),
    (device, limits))
TORCH_WEBGPU_PROXY(WGPUQueue, wgpuDeviceGetQueue,
    (WGPUDevice device),
    (device))
TORCH_WEBGPU_PROXY(void, wgpuDeviceDestroy,
    (WGPUDevice device),
    (device))
TORCH_WEBGPU_PROXY(void, wgpuDevicePushErrorScope,
    (WGPUDevice device, WGPUErrorFilter filter),
    (device, filter))
TORCH_WEBGPU_PROXY(void, wgpuQueueSubmit,
    (WGPUQueue queue, size_t commandCount, WGPUCommandBuffer const * commands),
    (queue, commandCount, commands))
TORCH_WEBGPU_PROXY(void, wgpuQueueWriteBuffer,
    (WGPUQueue queue, WGPUBuffer buffer, uint64_t bufferOffset, void const * data, size_t size),
    (queue, buffer, bufferOffset, data, size))
TORCH_WEBGPU_PROXY(void, wgpuAdapterRelease,
    (WGPUAdapter adapter),
    (adapter))
TORCH_WEBGPU_PROXY(void, wgpuBindGroupRelease,
    (WGPUBindGroup bindGroup),
    (bindGroup))
TORCH_WEBGPU_PROXY(void, wgpuBindGroupLayoutRelease,
    (WGPUBindGroupLayout bindGroupLayout),
    (bindGroupLayout))
TORCH_WEBGPU_PROXY(void, wgpuBufferRelease,
    (WGPUBuffer buffer),
    (buffer))
TORCH_WEBGPU_PROXY(void, wgpuCommandBufferRelease,
    (WGPUCommandBuffer commandBuffer),
    (commandBuffer))
TORCH_WEBGPU_PROXY(void, wgpuCommandEncoderRelease,
    (WGPUCommandEncoder commandEncoder),
    (commandEncoder))
TORCH_WEBGPU_PROXY(void, wgpuComputePassEncoderRelease,
    (WGPUComputePassEncoder computePassEncoder),
    (computePassEncoder))
TORCH_WEBGPU_PROXY(void, wgpuComputePipelineRelease,
    (WGPUComputePipeline computePipeline),
    (computePipeline))
TORCH_WEBGPU_PROXY(void, wgpuDeviceRelease,
    (WGPUDevice device),
    (device))
TORCH_WEBGPU_PROXY(void, wgpuInstanceRelease,
    (WGPUInstance instance),
    (instance))
TORCH_WEBGPU_PROXY(void, wgpuPipelineLayoutRelease,
    (WGPUPipelineLayout pipelineLayout),
    (pipelineLayout))
TORCH_WEBGPU_PROXY(void, wgpuQuerySetRelease,
    (WGPUQuerySet querySet),
    (querySet))
TORCH_WEBGPU_PROXY(void, wgpuQueueRelease,
    (WGPUQueue queue),
    (queue))
TORCH_WEBGPU_PROXY(void, wgpuSamplerRelease,
    (WGPUSampler sampler),
    (sampler))
TORCH_WEBGPU_PROXY(void, wgpuShaderModuleRelease,
    (WGPUShaderModule shaderModule),
    (shaderModule))
TORCH_WEBGPU_PROXY(void, wgpuSurfaceRelease,
    (WGPUSurface surface),
    (surface))
TORCH_WEBGPU_PROXY(void, wgpuTextureViewRelease,
    (WGPUTextureView textureView),
    (textureView))
TORCH_WEBGPU_PROXY_FUTURE(WGPUFuture, wgpuAdapterRequestDevice,
    (WGPUAdapter adapter, WGPUDeviceDescriptor const * descriptor, WGPURequestDeviceCallbackInfo callbackInfo),
    (adapter, descriptor, callbackInfo))
TORCH_WEBGPU_PROXY_FUTURE(WGPUFuture, wgpuBufferMapAsync,
    (WGPUBuffer buffer, WGPUMapMode mode, size_t offset, size_t size, WGPUBufferMapCallbackInfo callbackInfo),
    (buffer, mode, offset, size, callbackInfo))
TORCH_WEBGPU_PROXY_FUTURE(WGPUFuture, wgpuDevicePopErrorScope,
    (WGPUDevice device, WGPUPopErrorScopeCallbackInfo callbackInfo),
    (device, callbackInfo))
TORCH_WEBGPU_PROXY_FUTURE(WGPUFuture, wgpuInstanceRequestAdapter,
    (WGPUInstance instance, WGPURequestAdapterOptions const * options, WGPURequestAdapterCallbackInfo callbackInfo),
    (instance, options, callbackInfo))
TORCH_WEBGPU_PROXY_FUTURE(WGPUFuture, wgpuQueueOnSubmittedWorkDone,
    (WGPUQueue queue, WGPUQueueWorkDoneCallbackInfo callbackInfo),
    (queue, callbackInfo))
