addToLibrary({
    torch_webgpu_write_buffer__deps: ['$WebGPU', '$bigintToI53Checked'],
    torch_webgpu_write_buffer__sig: 'vppjpp',
    torch_webgpu_write_buffer: (queuePtr, bufferPtr, offset, data, size) => {
        const queue = WebGPU.getJsObject(queuePtr);
        const buffer = WebGPU.getJsObject(bufferPtr);
        const bufferOffset = bigintToI53Checked(offset);
        const bytes = HEAPU8.subarray(data, data + size);
        const variableSize = bytes.buffer.growable || bytes.buffer.resizable;

        // WebKit can reject views of growable Wasm memory even though it accepts
        // fixed-size uploads. Remember the rejection per worker and copy only
        // the offending views.
        if (!variableSize || !WebGPU.torchRequiresFixedUpload) {
            try {
                queue.writeBuffer(buffer, bufferOffset, bytes, 0, size);
                return;
            } catch (error) {
                if (!variableSize || !(error instanceof TypeError))
                    throw error;
            }
        }
        queue.writeBuffer(buffer, bufferOffset, bytes.slice(), 0, size);
        WebGPU.torchRequiresFixedUpload = true;
    },
});
