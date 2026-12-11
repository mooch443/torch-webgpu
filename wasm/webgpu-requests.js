addToLibrary({
    torch_webgpu_bound_requests: () => {
        async function requestWebGPU(name, request) {
            const timeoutMs = 10000;
            const start = performance.now();
            let timer;
            let timedOut = false;
            console.info(`[webgpu] ${name} started`);

            try {
                // The calling pthread is waiting for Dawn to deliver the browser result.
                const deadline = new Promise((_, reject) => {
                    timer = setTimeout(() => {
                        timedOut = true;
                        reject(new Error(`${name} timed out after ${timeoutMs} ms`));
                    }, timeoutMs);
                });
                const operation = (async () => {
                    const result = await request();
                    if (timedOut && name === 'requestDevice') result.destroy();
                    return result;
                })();
                const result = await Promise.race([operation, deadline]);
                const elapsed = Math.round(performance.now() - start);
                console.info(`[webgpu] ${name} ${result ? 'succeeded' : 'returned no adapter'} (${elapsed} ms)`);
                return result;
            } catch (error) {
                const message = error?.message ?? String(error);
                console.warn(`[webgpu] ${name} failed: ${message}`);
                throw new Error(message);
            } finally {
                clearTimeout(timer);
            }
        }
        const gpu = globalThis.navigator?.gpu;
        if (!gpu) return;
        const requestAdapter = gpu['requestAdapter'].bind(gpu);
        gpu['requestAdapter'] = async options => {
            const adapter = await requestWebGPU('requestAdapter', () => requestAdapter(options));
            if (adapter) {
                const requestDevice = adapter['requestDevice'].bind(adapter);
                adapter['requestDevice'] = descriptor => requestWebGPU('requestDevice', () => requestDevice(descriptor));
            }
            return adapter;
        };
    }
});
