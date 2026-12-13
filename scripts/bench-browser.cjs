'use strict';
// Run via bench-phone.py. The companion owns the URL, token and isolated Broker.
// This file can also target an already running copy of the companion HTTP handler
// with PHONE_TOKEN=... node scripts/bench-browser.cjs http://127.0.0.1:PORT.
const { chromium } = require('playwright');
const token = process.env.PHONE_TOKEN;
delete process.env.PHONE_TOKEN;
const base = new URL(process.argv[2]);
if (
  !token ||
  base.protocol !== 'http:' ||
  !['127.0.0.1', 'localhost'].includes(base.hostname) ||
  base.href !== base.origin + '/'
)
  throw Error('Expected a loopback URL and PHONE_TOKEN');
const opts = {
  shapes: [
    [160, 4],
    [512, 32],
  ],
  warmups: 4,
  samples: 15,
};

function deadline(promise, ms) {
  let timer;
  const expiry = new Promise((_, reject) => {
    timer = setTimeout(() => reject(Error('Browser arithmetic timed out')), ms);
  });
  return Promise.race([promise, expiry]).finally(() => clearTimeout(timer));
}

// This function runs inside the actual phone page, using its unmodified tile functions.
async function arithmetic({ shapes, warmups, samples }) {
  function tensor(rows, cols, seed, scale) {
    return Float32Array.from({ length: rows * cols }, (_, i) => {
      let v = seed + i;
      v = Math.imul(v ^ (v >>> 16), 0x7feb352d);
      v = Math.imul(v ^ (v >>> 15), 0x846ca68b);
      return (((v ^ (v >>> 16)) >>> 0) / 2 ** 31 - 1) * scale;
    });
  }
  function check(got, ref, tile = false) {
    if (got.length !== ref.length) throw Error('Wrong result shape');
    let max_abs_error = 0,
      accepted = true;
    for (let i = 0; i < ref.length; i++) {
      const err = Math.abs(got[i] - ref[i]),
        scale = Math.abs(ref[i]);
      if (!Number.isFinite(err) || err > (tile ? 1e-8 + 1e-4 * scale : 5e-5 + 5e-4 * scale))
        throw Error('FP64 parity check failed at ' + i + ' (error ' + err + ')');
      if (tile && err > 1e-9 + 1e-5 * scale) accepted = false;
      max_abs_error = Math.max(err, max_abs_error);
    }
    return tile ? { max_abs_error, trainer_would_accept: accepted } : { max_abs_error };
  }
  async function measure(fn, ref, batch, tile = false) {
    let got;
    for (let i = 0; i < warmups; i++) got = await fn();
    check(got, ref, tile);
    const times = [];
    for (let i = 0; i < samples; i++) {
      const t = performance.now();
      for (let j = 0; j < batch; j++) got = await fn();
      times.push((performance.now() - t) / batch);
    }
    times.sort((a, b) => a - b);
    const quantile = (p) => {
      const idx = (samples - 1) * p,
        lo = Math.floor(idx);
      return times[lo] + (idx - lo) * (times[Math.ceil(idx)] - times[lo]);
    };
    return {
      batch,
      samples,
      mean_ms: times.reduce((a, b) => a + b) / samples,
      median_ms: quantile(0.5),
      p95_ms: quantile(0.95),
      ...check(got, ref, tile),
    };
  }
  // Independent JS FP64 reference for A @ B with optional transposes.
  function mm(a, b, m, n, k, ta = false, tb = false) {
    const out = new Float64Array(m * n);
    for (let i = 0; i < m; i++)
      for (let t = 0; t < k; t++) {
        const v = a[ta ? t * m + i : i * k + t];
        for (let j = 0; j < n; j++) out[i * n + j] += v * b[tb ? j * k + t : t * n + j];
      }
    return out;
  }
  // Standalone experimental projection. This is NOT part of phone.js.
  // Same five matrix products and host readback as the MLX baseline, scale=1.
  async function dense(device) {
    const values = [
      tensor(160, 2048, 1, 1),
      tensor(2048, 4, 401001, 1 / 32),
      tensor(4, 2048, 501003, 1 / 32),
      tensor(160, 2048, 631007, 1 / 1024),
    ];
    const [x, a, b, dy] = values;
    const dz = mm(dy, b, 160, 4, 2048, false, true),
      z = mm(x, a, 160, 4, 2048);
    const ref = new Float64Array(2 * a.length + x.length);
    ref.set(mm(x, dz, 2048, 4, 160, true));
    ref.set(mm(z, dy, 4, 2048, 160, true), a.length);
    ref.set(mm(dz, a, 160, 2048, 4, false, true), 2 * a.length);
    const U = GPUBufferUsage;
    const buffers = [...values.map((v) => v.length), z.length, dz.length, a.length, b.length, x.length].map(
      (size) => device.createBuffer({ size: size * 4, usage: U.STORAGE | U.COPY_SRC | U.COPY_DST }),
    );
    const read = device.createBuffer({ size: ref.length * 4, usage: U.MAP_READ | U.COPY_DST });
    // Cap each tile axis at 16. The rank-4 dimension can be a row, column, or reduction.
    async function job(lhs, rhs, dest, m, n, k, ta = false, tb = false) {
      const width = Math.min(n, 16),
        height = Math.min(m, 16),
        depth = Math.min(k, 16);
      const code = `
        @group(0) @binding(0) var<storage,read> l: array<f32>;
        @group(0) @binding(1) var<storage,read> r: array<f32>;
        @group(0) @binding(2) var<storage,read_write> product: array<f32>;
        var<workgroup> lt: array<f32,256>;
        var<workgroup> rt: array<f32,256>;
        @compute @workgroup_size(${width},${height})
        fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) h: vec3<u32>) {
          var acc = 0.0f;
          for (var t=0u; t<${k}u; t+=${depth}u) {
            for (var q=h.x; q<${depth}u; q+=${width}u) {
              lt[h.y*16u+q] = l[${ta ? '(t+q)*' + m + 'u+g.y' : 'g.y*' + k + 'u+t+q'}];
            }
            for (var q=h.y; q<${depth}u; q+=${height}u) {
              rt[q*16u+h.x] = r[${tb ? 'g.x*' + k + 'u+t+q' : '(t+q)*' + n + 'u+g.x'}];
            }
            workgroupBarrier();
            for (var u=0u; u<${depth}u; u++) {
              acc = fma(lt[h.y*16u+u],rt[u*16u+h.x],acc);
            }
            workgroupBarrier();
          }
          product[g.y*${n}u+g.x] = acc;
        }`;
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
      });
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [lhs, rhs, dest].map((idx, binding) => ({ binding, resource: { buffer: buffers[idx] } })),
      });
      return (pass) => {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(n / width, m / height);
      };
    }
    const jobs = await Promise.all([
      job(0, 1, 4, 160, 4, 2048),
      job(3, 2, 5, 160, 4, 2048, false, true),
      job(0, 5, 6, 2048, 4, 160, true),
      job(4, 3, 7, 4, 2048, 160, true),
      job(5, 1, 8, 160, 2048, 4, false, true),
    ]);
    return measure(
      async () => {
        values.forEach((v, i) => device.queue.writeBuffer(buffers[i], 0, v));
        const cmd = device.createCommandEncoder(),
          pass = cmd.beginComputePass();
        jobs.forEach((run) => run(pass));
        pass.end();
        let offset = 0;
        for (const buf of buffers.slice(6)) {
          cmd.copyBufferToBuffer(buf, 0, read, offset, buf.size);
          offset += buf.size;
        }
        device.queue.submit([cmd.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        try {
          return new Float32Array(read.getMappedRange().slice(0));
        } finally {
          read.unmap();
        }
      },
      ref,
      1,
    );
  }

  const out = { tiles: [] };
  const controller = new AbortController();
  let gpu;
  try {
    try {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw Error('No WebGPU adapter');
      const info = adapter.info || (await adapter.requestAdapterInfo());
      const { vendor, architecture, device, description } = info;
      const fallback = info.isFallbackAdapter ?? adapter.isFallbackAdapter;
      const name = [vendor, architecture, device, description].filter(Boolean).join(' ');
      const software = fallback || /swiftshader|software|llvmpipe|lavapipe|warp\b/i.test(name);
      const hardware = fallback === false || /^(apple|amd|intel|nvidia|qualcomm|arm)$/i.test(vendor);
      out.adapter = {
        vendor,
        architecture,
        device,
        description,
        fallback,
        classification: software ? 'software' : hardware && name ? 'hardware' : 'unknown',
      };
      if (out.adapter.classification === 'hardware') gpu = await prepareGPU(controller);
      else out.webgpu_skipped = 'Hardware acceleration unconfirmed';
    } catch (e) {
      out.webgpu_skipped = e.message;
    }
    for (const [n, rank] of shapes) {
      const z = tensor(n, rank, 1, 1 / 8),
        dy = tensor(n, 64, 29833, 1 / 8192);
      const packet = new ArrayBuffer(28 + 4 * (z.length + dy.length));
      new Uint32Array(packet, 16, 3).set([n, rank, 64]);
      const data = new Float32Array(packet, 28);
      data.set(z);
      data.set(dy, z.length);
      const ref = mm(z, dy, rank, 64, n, true);
      const batch = n === 160 ? 16 : 4;
      const cpu = await measure(() => multiply(packet), ref, batch, true);
      const webgpu = gpu && (await measure(() => gpu(packet), ref, batch, true));
      out.tiles.push({ n, rank, cpu, webgpu });
    }
    if (gpu) out.dense = await dense(controller.device);
    return out;
  } finally {
    controller.device?.destroy();
  }
}

async function put(path) {
  const response = await fetch(base.origin + '/bench/' + path, {
    method: 'PUT',
    headers: { Authorization: 'Bearer ' + token },
    redirect: 'error',
    signal: AbortSignal.timeout(25000),
  });
  if (!response.ok) throw Error('Broker ' + response.status + ': ' + (await response.text()));
  if (response.status === 200) return response.json();
}

async function phone(browser, gpu) {
  await put('reset');
  const page = await browser.newPage();
  page.setDefaultTimeout(10000);
  try {
    await page.goto(base.href);
    if (page.url() !== base.href) throw Error('Unexpected phone redirect');
    await page.locator('#token').fill(token);
    await page.locator('#gpu').setChecked(gpu);
    await page.locator('#start').click();
    await page.waitForFunction(() => document.querySelector('#engine').textContent.length > 0);
    const initial = await page.locator('#engine').innerText();
    const tiles = await put('series');
    await page.waitForFunction(() =>
      /^(Connected|Late tile)/.test(document.querySelector('#state').textContent),
    );
    const final = await page.locator('#engine').innerText();
    await page.locator('#stop').click();
    return { requested: gpu ? 'webgpu' : 'cpu', initial, final, tiles };
  } finally {
    await page.close();
  }
}

async function main() {
  const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-gpu'] });
  try {
    const page = await browser.newPage();
    await page.goto(base.href, { timeout: 10000 });
    const direct = await deadline(page.evaluate(arithmetic, opts), 45000);
    await page.close();
    const http = [await phone(browser, false), await phone(browser, true)];
    for (const item of http) {
      item.engine =
        item.final.startsWith('GPU') && item.initial === item.final
          ? 'WebGPU (' + (direct.adapter?.classification || 'unknown') + ')'
          : item.initial === item.final
            ? 'CPU'
            : 'Mixed; WebGPU interrupted';
    }
    console.log(
      JSON.stringify({
        chrome: browser.version(),
        ...opts,
        direct,
        http,
        dense_shape: { n: 160, rank: 4, input: 2048, output: 2048, scale: 1 },
        scope:
          'Synthetic FP32. Direct GPU and MLX include host input and readback. Dense is experimental, outside phone.js. HTTP is loopback Broker.submit, excluding poll wait and local verification.',
      }),
    );
  } finally {
    await browser.close();
  }
}
main().catch((error) => {
  console.error(String(error.stack || error).replaceAll(token, '[redacted]'));
  process.exitCode = 1;
});
