'use strict';
const el = (id) => document.getElementById(id);
let session,
  delivered = 0;
function pause(message = 'Paused') {
  const prior = session;
  session = null;
  prior?.abort();
  prior?.device?.destroy();
  el('engine').textContent = '';
  prior?.lock?.release().catch(() => {});
  el('state').textContent = message;
  el('setup').hidden = el('start').hidden = false;
  el('stop').hidden = true;
  document.body.classList.remove('working');
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden && session) pause('Paused while hidden');
});
window.addEventListener('pagehide', () => pause());
el('stop').onclick = () => pause();
async function prepareGPU(controller) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw Error('No compatible adapter');
  const device = await adapter.requestDevice();
  if (controller.signal.aborted) {
    device.destroy();
    return;
  }
  controller.device = device;
  const module = device.createShaderModule({
    code: `
 @group(0) @binding(0) var<storage,read> packet: array<u32>;
 @group(0) @binding(1) var<storage,read_write> result: array<f32>;
 @compute @workgroup_size(64)
 fn main(@builtin(global_invocation_id) gid: vec3<u32>){
    let n=packet[0];
    let rank=packet[1];
    let a=gid.y;
    let b=gid.x;
    var total=0.0f;
    for(var t=0u; t<n; t++){
      let z=bitcast<f32>(packet[3u+t*rank+a]);
      let dy=bitcast<f32>(packet[3u+n*rank+t*64u+b]);
      total=fma(z,dy,total);
    }
    result[a*64u+b]=total;
 }`,
  });
  const pipeline = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  });
  const bytes = 32 * 64 * 4;
  const input = device.createBuffer({
    size: 12 + 512 * (32 + 64) * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const output = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const bindings = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: output } },
    ],
  });
  return async (data) => {
    const [, rank] = dimensions(data);
    const length = rank * 64 * 4;
    device.queue.writeBuffer(input, 0, data, 16);
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.dispatchWorkgroups(1, rank);
    pass.end();
    cmd.copyBufferToBuffer(output, 0, readback, 0, length);
    device.queue.submit([cmd.finish()]);
    await readback.mapAsync(GPUMapMode.READ, 0, length);
    try {
      const answer = new Float32Array(readback.getMappedRange(0, length).slice(0));
      if (!answer.every(Number.isFinite)) throw Error('Invalid result');
      return answer;
    } finally {
      readback.unmap();
    }
  };
}

function dimensions(data) {
  const [n, r, c] = new Uint32Array(data, 16, 3);
  if (!n || n > 512 || !r || r > 32 || c !== 64 || data.byteLength !== 28 + 4 * n * (r + c))
    throw Error('Invalid tile');
  return [n, r, c];
}
function multiply(data) {
  const [n, r, c] = dimensions(data);
  const z = new Float32Array(data, 28, n * r),
    dy = new Float32Array(data, 28 + 4 * n * r, n * c);
  const result = new Float32Array(r * c);
  for (let a = 0; a < r; a++)
    for (let b = 0; b < c; b++) {
      let v = 0;
      for (let t = 0; t < n; t++) v += z[t * r + a] * dy[t * c + b];
      if (!Number.isFinite(v)) throw Error('Non-finite gradient');
      result[a * c + b] = v;
    }
  return result;
}
el('start').onclick = async () => {
  if (session || document.hidden) return;
  const headers = { Authorization: 'Bearer ' + el('token').value.trim() };
  const controller = (session = new AbortController());
  const options = { headers, signal: controller.signal, redirect: 'error', cache: 'no-store' };
  el('setup').hidden = el('start').hidden = true;
  el('stop').hidden = false;
  document.body.classList.add('working');
  el('state').textContent = 'Waiting for trainer';
  el('wake').textContent = 'Keep the screen awake manually';
  try {
    const lock = await navigator.wakeLock?.request('screen');
    if (lock) {
      if (controller !== session) {
        await lock.release();
        return;
      }
      controller.lock = lock;
      el('wake').textContent = 'Screen awake · keep this page visible';
      lock.onrelease = () => {
        if (session === controller)
          el('wake').textContent = 'Screen lock released. Keep the screen awake manually';
      };
    }
  } catch {}
  let compute = multiply;
  if (el('gpu').checked && session === controller) {
    try {
      compute = await prepareGPU(controller);
    } catch {
      controller.device?.destroy();
    }
  }
  if (session !== controller) return;
  el('engine').textContent =
    compute === multiply
      ? el('gpu').checked
        ? 'WebGPU unavailable · CPU fallback'
        : 'CPU · JavaScript'
      : 'GPU · WebGPU experimental';
  try {
    while (session === controller && !document.hidden) {
      const response = await fetch('/next', options);
      if (response.status === 204) continue;
      if (!response.ok)
        throw Error(response.status === 401 ? 'Check the pairing token' : 'Connection failed');
      const data = await response.arrayBuffer();
      const id = Array.from(new Uint8Array(data, 0, 16), (x) => x.toString(16).padStart(2, '0')).join('');
      let answer;
      try {
        answer = await compute(data);
      } catch (err) {
        if (session !== controller) return;
        if (compute === multiply) throw err;
        compute = multiply;
        controller.device?.destroy();
        el('engine').textContent = 'WebGPU interrupted · CPU fallback';
        answer = compute(data);
      }
      const sent = await fetch('/result/' + id, { ...options, method: 'POST', body: answer });
      if (sent.status === 409) {
        el('state').textContent = 'Late tile · trainer continued locally';
        continue;
      }
      if (!sent.ok) throw Error('Delivery failed');
      el('state').textContent = 'Connected · waiting for another tile';
      el('count').textContent = String(++delivered);
    }
  } catch (e) {
    if (controller === session) pause(e.message);
  }
};
