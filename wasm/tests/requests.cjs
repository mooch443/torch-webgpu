const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function webgpuWorker(gpu) {
    const script = fs.readFileSync(path.join(__dirname, '../webgpu-requests.js'), 'utf8');
    const timers = new Set();
    vm.runInNewContext(script, {
        addToLibrary: lib => lib.torch_webgpu_bound_requests(), navigator: {gpu},
        performance: {now: () => 0}, console: {info() {}, warn() {}},
        setTimeout(fn, delay) {
            assert.ok(delay > 0);
            timers.add(fn);
            return fn;
        },
        clearTimeout: id => timers.delete(id)
    });
    return () => {
        assert.equal(timers.size, 1, 'The browser request should have one deadline');
        for (const expire of [...timers]) expire();
    };
}

test('a WebGPU worker returns no adapter when Chrome reports WebGPU is unavailable', async () => {
    const gpu = {requestAdapter: async () => null};
    webgpuWorker(gpu);

    assert.equal(await gpu.requestAdapter(), null);
});

test('a WebGPU worker reports a browser adapter request that never settles', async () => {
    const gpu = {requestAdapter: () => new Promise(() => {})};
    const expire = webgpuWorker(gpu);

    const adapter = gpu.requestAdapter();
    expire();

    await assert.rejects(adapter, /requestAdapter timed out/);
});

test('a WebGPU worker reports a device timeout and destroys a device that arrives late', async () => {
    let returnDevice;
    const adapter = {requestDevice: () => new Promise(resolve => { returnDevice = resolve; })};
    const gpu = {requestAdapter: async () => adapter};
    const expire = webgpuWorker(gpu);
    let destroyed = false;

    const selected = await gpu.requestAdapter();
    assert.equal(selected, adapter);
    const device = selected.requestDevice();
    expire();

    await assert.rejects(device, /requestDevice timed out/);
    returnDevice({destroy() { destroyed = true; }});
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(destroyed, true);
});
