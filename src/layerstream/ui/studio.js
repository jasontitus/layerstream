'use strict';
const $ = (id) => document.getElementById(id),
  form = $('config'),
  field = (k) => form.elements.namedItem(k);
const esc = (value) =>
  String(value ?? '').replace(
    /[&<>"']/g,
    (x) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[x],
  );
const fmt = (v, n = 2) => (Number.isFinite(v) ? v.toFixed(n) : '—');
const integer = (n) => (Number.isFinite(n) ? n.toLocaleString() : '—');
const pct = (n) => (Number.isFinite(n) ? Math.max(0, Math.min(100, 100 * n)) : 0);
const time = (t) =>
  t
    ? new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    : '—';
const date = (t) =>
  t
    ? new Date(t * 1000).toLocaleString([], {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      })
    : '—';
const duration = (t) =>
  Number.isFinite(t)
    ? [
        t >= 3600 ? Math.floor(t / 3600) + 'h' : '',
        t >= 60 ? Math.floor((t / 60) % 60) + 'm' : '',
        Math.floor(t % 60) + 's',
      ]
        .filter(Boolean)
        .join(' ')
    : '—';
const short = (p) => p?.split('/').pop() || '—';
const icons = {
  'Auto-tune': 'M12 2l2.3 7.7L22 12l-7.7 2.3L12 22l-2.3-7.7L2 12l7.7-2.3z',
  Dashboard: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  Data: 'M4 4h16v16H4z M4 10h16 M4 15h16 M10 10v10',
  Training: 'M4 7h7m4 0h5M4 17h3m4 0h9 M11 5h4v4h-4zM7 15h4v4H7z',
  Experiments: 'M9 3h6 M10 3v7L4 20h16L14 10V3 M7 15h10',
  Lab: 'M4 4h16v13H9l-5 4z M8 9h8 M8 13h4',
  Performance: 'M2 12h5l3-9 4 18 3-9h5',
  Evaluations: 'M9 5H5v16h14V5h-4M9 3h6v4H9z M8 14l3 3 5-6',
  Cluster: 'M8 3h8v6H8z M12 9v4M5 16v-3h14v3M2 16h6v5H2zM16 16h6v5h-6z',
  clock: 'M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0M12 7v5l3 2',
  chip: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3',
  progress: 'M4 18v-5m5 5V9m5 9V6m5 12V3',
  loss: 'M3 6l6 6 4-4 8 10h-6m6 0v-6',
};
const icon = (k) =>
  `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[k]}"/></svg>`;
const pages = [
  'Dashboard',
  'Auto-tune',
  'Data',
  'Training',
  'Experiments',
  'Performance',
  'Evaluations',
  'Lab',
  'Cluster',
];
const navGroups = [
  ['Problem tuning', ['Auto-tune', 'Data', 'Training', 'Experiments', 'Evaluations', 'Lab']],
  ['System', ['Dashboard', 'Performance', 'Cluster']],
];
let page = 'Dashboard',
  selected = '',
  snap = null,
  runs = [],
  nodes = [],
  hw = {},
  workspace = '',
  stream,
  toastTimer,
  planVersion = 0,
  priorEval = '',
  draft = false,
  comparison = null,
  requestedComparison = '',
  bankFilter = 'all';
const entry = new URLSearchParams(location.search);
let initialView = true;
const live = (st) => ['running', 'initializing', 'queued'].includes(st);
const busy = (s) => s?.evaluations?.some((j) => live(j.state));
const opts = (items) =>
  items
    .map((x) => {
      const [k, v] = Array.isArray(x) ? x : [x, x];
      return `<option value="${esc(k)}">${esc(v)}</option>`;
    })
    .join('');
const badge = (x) => `<span class="pill ${esc(x)}">${esc(x)}</span>`;
const meter = (x, c = 'mint') =>
  `<div class="meter"><i style="width:${pct(x)}%;background:var(--${esc(c)})"></i></div>`;
const metric = (label, v, unit, sub, ic = 'progress') =>
  `<div class="metric"><div class="row between muted">${esc(label)}${icon(ic)}</div><div class="big">${esc(v)} <span class="unit">${esc(unit)}</span></div><div class="sub">${esc(sub)}</div></div>`;
const panel = (title, body) => `<div class="panel"><h2>${esc(title)}</h2>${body}</div>`;
const table = (headers, rows) =>
  `<div class="scroll"><table><thead><tr>${headers.map((x) => '<th>' + esc(x) + '</th>').join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
const tr = (items, cls = '') =>
  `<tr class="${esc(cls)}">${items.map((x) => '<td>' + x + '</td>').join('')}</tr>`;
const line = (a, b) =>
  `<div class="row between line"><span class="muted">${esc(a)}</span><strong>${esc(b)}</strong></div>`;
const alertBox = (s) => `<div class="alert">${esc(s)}</div>`;
function toast(text, error = false) {
  clearTimeout(toastTimer);
  $('toast').textContent = text;
  $('toast').className = error ? 'bad' : '';
  $('toast').hidden = false;
  toastTimer = setTimeout(() => ($('toast').hidden = true), 5500);
}
async function api(path, data) {
  const tokenMeta = document.querySelector('meta[name=layerstream-token]');
  const r = await fetch(
    '/api/' + path,
    data
      ? {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-LayerStream-Token': tokenMeta ? tokenMeta.content : '',
          },
          body: JSON.stringify(data),
        }
      : {},
  );
  const raw = await r.text();
  let value = {};
  if (raw) {
    try {
      value = JSON.parse(raw);
    } catch {
      if (r.ok) throw Error('Invalid JSON response from Studio server');
    }
  }
  if (!r.ok) throw Error(value?.error || r.statusText || 'Request failed');
  return value;
}
function modal(title, html, action, accept = 'Confirm', wide = false) {
  $('dialog').classList.toggle('wide', Boolean(wide));
  $('promptTitle').textContent = title;
  $('promptBody').innerHTML = html;
  $('promptBody').scrollTop = 0;
  $('accept').textContent = accept;
  $('modal').onsubmit = async (e) => {
    e.preventDefault();
    $('accept').disabled = true;
    try {
      await action();
      $('dialog').close();
    } catch (e) {
      toast(e.message, true);
      $('dialog').close();
    } finally {
      $('accept').disabled = false;
    }
  };
  $('dialog').showModal();
}
$('cancel').onclick = () => $('dialog').close();
function nodeStateKey(node, counts) {
  const parent = node.closest('[data-item-key]')?.dataset.itemKey || '';
  const summary = node.tagName === 'DETAILS' ? node.querySelector(':scope > summary')?.textContent.trim() : '';
  const base = [parent, node.tagName, node.id, node.dataset.key, summary].filter(Boolean).join('|');
  const n = (counts.get(base) || 0) + 1;
  counts.set(base, n);
  return base + '#' + n;
}
function change(id, html) {
  const el = $(id);
  if (el._html === html) return;
  const dCounts = new Map(),
    expanded = new Map();
  el.querySelectorAll('details').forEach((x) => expanded.set(nodeStateKey(x, dCounts), x.open));
  const sCounts = new Map(),
    scrolls = new Map();
  el.querySelectorAll('.scroll, pre').forEach((x) => {
    if (x.scrollTop || x.scrollLeft) scrolls.set(nodeStateKey(x, sCounts), [x.scrollTop, x.scrollLeft]);
  });
  const cursors = new Map();
  el.querySelectorAll('svg[data-plot]').forEach((svg) => {
    const cur = svg.querySelector('.cursor')?.getAttribute('transform');
    if (cur) cursors.set(svg.dataset.plot, cur);
  });
  el.innerHTML = html;
  el._html = html;
  const dCountsNew = new Map();
  el.querySelectorAll('details').forEach((x) => {
    const k = nodeStateKey(x, dCountsNew);
    if (expanded.has(k)) x.open = expanded.get(k);
  });
  const sCountsNew = new Map();
  el.querySelectorAll('.scroll, pre').forEach((x) => {
    const pos = scrolls.get(nodeStateKey(x, sCountsNew));
    if (pos) x.scrollTo(pos[1], pos[0]);
  });
  cursors.forEach((transform, plotId) => {
    el.querySelector(`svg[data-plot="${CSS.escape(plotId)}"] .cursor`)?.setAttribute('transform', transform);
  });
}
function updateSelect(el, options, desired) {
  if (el.dataset.options !== options) {
    const v = el.value;
    el.innerHTML = options;
    el.dataset.options = options;
    if ([...el.options].some((o) => o.value === v)) el.value = v;
  }
  if (desired != null && [...el.options].some((o) => o.value === desired)) el.value = desired;
}
function show(name) {
  page = pages.includes(name) ? name : 'Dashboard';
  for (const p of pages) $(p.toLowerCase()).hidden = page !== p;
  $('title').textContent = page;
  $('nav')
    .querySelectorAll('button')
    .forEach((b) => b.classList.toggle('selected', b.dataset.page === page));
  $('tip').hidden = true;
  if (page === 'Data') {
    loadDataPage();
    window.showRecipes();
  }
  if (page === 'Auto-tune') window.showTuning?.();
  if (page === 'Experiments') window.showExperiments();
  if (page === 'Lab') window.showLab();
  window.nativePage?.(page === 'Cluster');
  if (page === 'Training') {
    syncModel();
    refreshCaches();
    plan();
  }
  render();
  window.scrollTo(0, 0);
}
$('nav').innerHTML = navGroups
  .map(
    ([group, items]) =>
      `<div class="nav-group">${esc(group)}</div>` +
      items.map((p) => `<button data-page="${esc(p)}">${icon(p)}${esc(p)}</button>`).join(''),
  )
  .join('');
$('nav').onclick = (e) => {
  const b = e.target.closest('button');
  if (b) {
    initialView = false;
    show(b.dataset.page);
  }
};
function selectRun(dir) {
  if (!dir || dir === selected) return;
  selected = dir;
  snap = null;
  priorEval = '';
  comparison = null;
  requestedComparison = '';
  bankFilter = 'all';
  $('bankStep').value = '';
  $('bankBox').hidden = true;
  $('evaluate').reset();
  engineFields();
  $('tip').hidden = true;
  if (page === 'Lab') window.showLab?.();
  render();
  connect();
}
$('run').onchange = (e) => selectRun(e.target.value);
window.addEventListener('pagehide', () => stream?.close());
function connect() {
  stream?.close();
  const current = selected;
  stream = new EventSource('/api/events' + (current ? '?run_dir=' + encodeURIComponent(current) : ''));
  stream.onerror = () => {
    $('conn').textContent = 'Reconnecting';
    $('conn').className = 'warn';
  };
  stream.onmessage = (ev) => {
    if (selected !== current) return;
    const data = JSON.parse(ev.data);
    hw = data.hardware;
    if (watchRuns)
      for (const run of data.runs) {
        const old = runs.find((r) => r.run_dir === run.run_dir);
        if (old && live(old.state) && !live(run.state)) {
          try {
            new Notification('LayerStream · ' + run.state, { body: run.name });
          } catch {
            watchRuns = false;
          }
        }
      }
    runs = data.runs;
    nodes = data.nodes;
    $('conn').className = 'good';
    $('conn').textContent = 'Live';
    $('run').disabled = !runs.length;
    updateSelect(
      $('run'),
      runs.length ? opts(runs.map((r) => [r.run_dir, r.name])) : opts([['', 'No runs yet']]),
      current,
    );
    updateSelect(
      field('node'),
      opts(
        nodes.map((n) => [
          n.name,
          n.name === 'local' ? 'Local machine' : n.name + (n.online ? '' : ' · offline'),
        ]),
      ),
    );
    if (!current && runs.length) {
      selectRun(
        (runs.find((r) => r.name === entry.get('run')) || runs.find((r) => live(r.state)) || runs[0]).run_dir,
      );
      return;
    }
    const changedRun = !snap && data.active_run;
    snap = data.active_run || null;
    if (changedRun && page === 'Experiments') window.syncExperimentTemplate?.();
    if (changedRun && page === 'Lab') window.showLab?.();
    if (initialView) {
      initialView = false;
      if (entry.has('view')) show(entry.get('view'));
      const other = runs.find((r) => r.name === entry.get('compare'));
      if (
        other &&
        page === 'Evaluations' &&
        snap?.bank &&
        other.bank_id === snap.bank.id &&
        other.model === snap.config.model
      ) {
        $('compareRun').value = other.run_dir;
        $('compareRun').dispatchEvent(new Event('change'));
      }
    }
    render();
  };
}
const series = (list, x, y, label, color) => ({
  label,
  color,
  data: list.filter((d) => Number.isFinite(d[x]) && Number.isFinite(d[y])).map((d) => [d[x], d[y]]),
});
const plots = new Map();
function chart(id, title, sets, type = 'step', unit = '') {
  sets = sets.filter((s) => s.data.length);
  const all = sets.flatMap((s) => s.data);
  if (!all.length) return panel(title, '<div class="empty">No samples recorded</div>');
  const w = 500,
    h = 196,
    l = 50,
    r = 12,
    t = 13,
    b = 29;
  const xs = all.map((d) => d[0]),
    ys = all.map((d) => d[1]);
  const x0 = type === 'step' ? 0 : Math.min(...xs),
    x1 = Math.max(x0 + 1, ...xs),
    min = Math.min(0, ...ys),
    max = Math.max(0.001, ...ys) * 1.06;
  const X = (x) => l + ((w - l - r) * (x - x0)) / (x1 - x0),
    Y = (y) => t + ((h - b - t) * (max - y)) / (max - min);
  let svg = '';
  for (let i = 0; i <= 4; i++) {
    const y = min + ((max - min) * i) / 4,
      x = x0 + ((x1 - x0) * i) / 4;
    svg += `<path class="grid" d="M${l} ${Y(y)}H${w - r}"/><text text-anchor="end" x="${l - 9}" y="${Y(y) + 4}">${fmt(y, max >= 100 ? 0 : max < 1 ? 3 : 1)}</text><text x="${X(x)}" y="${h - 5}" text-anchor="${i === 4 ? 'end' : i === 0 ? 'start' : 'middle'}">${type === 'step' ? Math.round(x) : duration(Math.round(x - x0))}</text>`;
  }
  sets.forEach(({ color, data }, idx) => {
    const d = data.map(([x, y], j) => (j ? 'L' : 'M') + X(x).toFixed(1) + ' ' + Y(y).toFixed(1)).join('');
    const c = `var(--${color})`;
    if (!idx)
      svg += `<defs><linearGradient id="g${id}" x2="0%" y2="100%"><stop stop-color="${c}" stop-opacity=".19"/><stop offset="1" stop-color="${c}" stop-opacity=".01"/></linearGradient></defs><path fill="url(#g${id})" d="${d}V${h - b}H${X(data[0][0])}Z"/>`;
    svg += `<path d="${d}" stroke="${c}" stroke-linejoin="round" stroke-width="2" fill="none"/>`;
    for (const [x, y] of data.length < 15 ? data : data.slice(-1))
      svg += `<circle cx="${X(x)}" cy="${Y(y)}" r="3.3" fill="${c}" stroke="var(--card)"/>`;
  });
  plots.set(id, { sets, l, w, r, x0, x1, type, unit });
  return panel(
    title,
    `<div class="legend">${sets.map((s) => `<span class="key" style="--series:var(--${s.color})">${esc(s.label)}</span>`).join('')}</div><svg class="graph" data-plot="${id}" aria-label="${esc(title)}" viewBox="0 0 ${w} ${h}">${svg}<path class="cursor" d="M0 ${t}V${h - b}"/></svg>`,
  );
}
document.addEventListener('pointermove', (e) => {
  const svg = e.target.closest('[data-plot]'),
    tip = $('tip');
  if (!svg) {
    tip.hidden = true;
    return;
  }
  const plot = plots.get(svg.dataset.plot),
    ctm = svg.getScreenCTM?.();
  if (!plot || !ctm) {
    tip.hidden = true;
    return;
  }
  const { sets, l, w, r, x0, x1, type, unit } = plot;
  const x = Math.max(
    l,
    Math.min(w - r, new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse()).x),
  );
  const pos = x0 + ((x - l) * (x1 - x0)) / (w - l - r);
  svg.querySelector('.cursor')?.setAttribute('transform', `translate(${x},0)`);
  tip.innerHTML =
    (type === 'step' ? 'Step ' + Math.round(pos) : time(pos)) +
    sets
      .map((s) => {
        const [at, v] = s.data.reduce((a, p) => (Math.abs(p[0] - pos) < Math.abs(a[0] - pos) ? p : a));
        return `<div style="color:var(--${esc(s.color)})">${esc(s.label)} · ${fmt(v, 3)} ${esc(unit)} <small>${type === 'step' ? '@ ' + at : time(at)}</small></div>`;
      })
      .join('');
  tip.hidden = false;
  tip.style.left = Math.max(4, Math.min(innerWidth - tip.offsetWidth - 10, e.clientX + 14)) + 'px';
  tip.style.top = Math.max(4, Math.min(innerHeight - tip.offsetHeight - 10, e.clientY + 14)) + 'px';
});
function cachedAnswers(s) {
  const backend = s?.status?.suffix?.backend || s?.config?.backend;
  const family = s?.plan?.model_type || '';
  return (
    backend === 'mlx' &&
    (family.startsWith('qwen4') || family.startsWith('inkling2_loop') || ['qwen2', 'llama'].includes(family))
  );
}

function deepSeekRun(s) {
  return Boolean(
    s?.plan?.model_type?.startsWith('deepseek_v41') ||
      s?.status?.exports?.deepseek ||
      s?.status?.exports?.deepseek_cache ||
      ['stq_175', 'stq_270'].includes(s?.config?.quant_mode),
  );
}

function standardRun(c) {
  return c.objective === 'sft' && !c.train_full_suffix && !['stq_175', 'stq_270'].includes(c.quant_mode);
}

const exportReports = new Map();
function nextSteps(s) {
  const c = s.config;
  const exports = s.status.exports || s.eval_report?.exports || {};
  const deepseek = deepSeekRun(s);
  if (s.status.state !== 'completed') return '';
  if (c.cache_only) {
    return `<div class="panel row between"><div><h2>Cache ready</h2>
      <p>The frozen layers are prepared. Start a new run using these rows and the same model.</p></div>
      <button class="primary" data-action="cached">Train from cache</button></div>`;
  }
  const paths = [
    ['MLX', exports.mlx_adapter_dir],
    ['PEFT', exports.peft_dir],
    ['Sushi', exports.sushi_adapter_dir],
    ['DeepSeek', exports.deepseek],
  ].filter(([, path]) => typeof path === 'string' && path);
  const compare = standardRun(c) && cachedAnswers(s) && !c.cache?.purge_prefix_shards;
  const savedExportReport = exportReports.get(s.run_dir) || '';
  return `<div class="panel">
    <div class="row between">
      <h2>${paths.length ? 'Adapter exported' : 'Training complete'}</h2>
      <div class="row">
        ${paths.length && standardRun(c) && ['auto', 'stq_4', 'mlx_affine4', 'nvfp4'].includes(c.quant_mode) && /qwen4|inkling.*mini/i.test(c.model) ? '<button data-action="local">Run locally</button>' : ''}
        ${!deepseek && standardRun(c) && c.cache?.cache_dir ? '<button data-action="experiment">Try different data</button>' : ''}
        <button class="primary" data-action="${compare ? 'answers' : 'bank'}">${compare ? 'Compare answers' : 'View evaluations'}</button>
      </div>
    </div>
    ${
      paths.length
        ? `<details class="export" data-key="export-verify"><summary>Adapter files and verification</summary>
      ${paths.map(([name, path]) => line(name, path)).join('')}
      ${standardRun(c) || deepseek ? `<button type="button" data-action="inspect">Check adapter files</button><div id="exportReport" role="status">${savedExportReport}</div>` : ''}
      ${
        deepseek
          ? '<p>DeepSeek checks reload during export. Built-in evaluation scores reference answers. Generation requires the full model and a compatible external runner.</p>'
          : standardRun(c)
            ? `<p>Check this export against the run’s original data, model and cache from the workspace.</p><pre>layerstream verify ${esc(shellQuote(s.run_dir))}</pre>`
            : ''
      }
      <p>Before serving, check that the runner applies the exported weights to the same base model.</p>
    </details>`
        : ''
    }
  </div>`;
}

async function inspectExport(button) {
  const runDir = selected;
  if (!runDir) return;
  button.disabled = true;
  const pendingHtml = '<p class="muted">Checking exported tensors and metadata…</p>';
  exportReports.set(runDir, pendingHtml);
  if ($('exportReport')) $('exportReport').innerHTML = pendingHtml;
  try {
    const r = await api('inspect-export', { run_dir: runDir });
    const outHtml =
      line(
        'Integrity',
        r.integrity === 'legacy_unsealed' ? 'Copies agree · no original checksum' : 'Checksums match',
      ) +
      line('LoRA rank', r.rank) +
      line('Layers', r.layers.join(', ')) +
      line('Tensors', r.tensors) +
      '<p>' +
      esc(r.deployment) +
      '</p>' +
      r.warnings.map(alertBox).join('');
    exportReports.set(runDir, outHtml);
    if (selected === runDir && $('exportReport')) $('exportReport').innerHTML = outHtml;
  } catch (e) {
    const errHtml = alertBox(e.message);
    exportReports.set(runDir, errHtml);
    if (selected === runDir && $('exportReport')) $('exportReport').innerHTML = errHtml;
  } finally {
    button.disabled = false;
  }
}

function render() {
  const n = nodes[0];
  if (n)
    change(
      'rail',
      `<div class="eyebrow">Local machine</div><strong>${esc(hw.device_name)}</strong><p>${esc(hw.accelerator?.toUpperCase())} · ${fmt(hw.accelerator_total_gb, 0)} GiB ${hw.unified_memory ? 'unified' : 'device'}</p>${meter(n.host_used / n.host_total)}${fmt(n.host_free, 1)} GiB RAM available<br>${fmt(hw.disk_free_gb, 1)} GiB disk free`,
    );
  $('copy').disabled = !snap;
  $('welcome').hidden = Boolean(selected || runs.length || !workspace);
  $('summary').hidden =
    ['Auto-tune', 'Training', 'Cluster', 'Data', 'Experiments', 'Lab'].includes(page) ||
    (page === 'Dashboard' && !$('welcome').hidden);
  if (['Auto-tune', 'Training', 'Data', 'Experiments', 'Lab'].includes(page)) return;
  if (page === 'Cluster') {
    renderCluster();
    return;
  }
  if (page === 'Dashboard') renderRuns();
  if (!snap) {
    change(
      'summary',
      `<h1>${selected ? 'Loading run…' : 'No run selected'}</h1><p>Select an existing run or create a new one.</p>`,
    );
    for (const id of ['overview', 'perf', 'results', 'history', 'choices']) change(id, '');
    $('score').disabled = true;
    $('log').textContent = '';
    return;
  }
  const s = snap,
    st = s.status,
    c = s.config,
    m = s.telemetry,
    last = s.train_curve.at(-1) || {},
    step = st.step ?? 0,
    total = st.total_steps || c.steps;
  const pc = st.precache_progress,
    pre = st.phase === 'precaching_frozen_layers',
    eta = m.eta;
  const active = live(st.state),
    ratio = pre ? pc?.completed_stages / pc?.total_stages : step / total;
  const node = st.node || 'local';
  change(
    'summary',
    `<div class="row between"><div><div class="row"><h1>${esc(s.name)}</h1>${badge(st.state)}</div><div class="sub">${esc(short(c.model))} &nbsp; / &nbsp; ${esc(c.objective?.toUpperCase())} · ${esc(c.backend)} · ${esc(node)} · ${esc(c.quant_mode)} · K=${esc(c.boundary_layer)}</div></div>
 <div class="row">${active ? `<button class="danger" data-action="stop" ${s.stopping || !['training', 'validating', 'checkpointing'].includes(st.phase) ? 'disabled' : ''}>${s.stopping ? 'Stop requested' : 'Safe stop'}</button>` : `<button data-action="copy">Duplicate</button>${s.checkpoints.length ? '<button data-action="resume">Resume</button>' : ''}`}</div></div>
 ${active ? `<div class="panel"><div class="row between"><strong>${esc(st.phase?.replaceAll('_', ' '))} · ${pre ? esc(pc?.stage || 'starting') : integer(step) + ' / ' + integer(total)}</strong><span>${eta ? esc(eta.scope) + ' in ' + duration(eta.seconds) + ' · ' + time(eta.finish) + ' · ' + eta.confidence + ' confidence' : 'Estimating…'}</span></div>${meter(ratio)}<div class="muted">${pre ? 'Cache progress only. Training ETA starts after two updates.' : 'Based on recent step times and observed evaluation and checkpoint overhead.'}</div></div>` : ''}
 ${[st.error, st.early_stopped ? 'Validation stopped improving. The exported adapter uses the final step.' : '', ...m.alerts].filter(Boolean).map(alertBox).join('')}`,
  );
  if (page === 'Evaluations') {
    renderEval(s);
    return;
  }
  const lastMem = (key) => m.points.findLast((p) => Number.isFinite(p[key]))?.[key];
  const memory = chart(
    'mem',
    'Device memory · GiB',
    [
      series(m.points, 'ts', 'active_memory_gb', 'Active', 'mint'),
      series(m.points, 'ts', 'peak_memory_gb', 'Phase peak', 'purple'),
      series(m.points, 'ts', 'process_rss_gb', 'Process RSS', 'blue'),
    ],
    'time',
    'GiB',
  );
  const loss = chart('loss', 'Loss by step', [
    series(s.train_curve, 'step', 'loss', 'Training', 'mint'),
    series(s.val_curve, 'step', 'nll', 'Validation NLL', 'amber'),
  ]);
  if (page === 'Dashboard') {
    const p = st.precache || {},
      final = s.val_curve.at(-1);
    change(
      'overview',
      nextSteps(s) +
        `<div class="kpis">
 ${metric('Progress', pre ? fmt(pct(ratio), 0) + '%' : integer(step), pre ? 'cached' : '/ ' + integer(total), pre ? 'Building boundary cache' : c.cache_only ? 'Cache only' : integer(st.suffix?.trainable_params) + ' trainable params')}
 ${metric('Elapsed time', duration(m.elapsed), '', eta ? eta.scope + ' · ' + time(eta.finish) : p.elapsed_sec != null ? 'Cache · ' + duration(p.elapsed_sec) : st.phase, 'clock')}
 ${metric('Measured peak', fmt(m.peak), 'GiB', m.limit ? 'of ' + fmt(m.limit, 1) + ' GiB limit' : 'Device allocation', 'chip')}
 ${metric('Best validation', fmt(st.best_val_nll, 4), 'NLL', st.best_step ? 'Step ' + integer(st.best_step) + ' · Latest ' + fmt(final?.nll, 4) : 'Lower is better', 'loss')}</div>${trialTiming(st.timings)}${bankSummary(s)}<div class="charts">${loss}${memory}</div>`,
    );
  } else {
    const used = lastMem('active_memory_gb'),
      limit = m.limit;
    const hist = (id, title, keys, unit) =>
      chart(
        id,
        title,
        keys.map(([k, name, color]) => series(m.points, 'ts', k, name, color)),
        'time',
        unit,
      );
    const cache = st.cache || {};
    const row = st.precache || {};
    change(
      'perf',
      `<div class="kpis">
 ${metric(active ? 'Active device' : 'Last device sample', fmt(used), 'GiB', m.points.length ? 'Sampled ' + time(m.points.at(-1).ts) : 'Waiting for data', 'chip')}
 ${metric('Measured peak', fmt(m.peak), 'GiB', 'Plan · ' + fmt(s.plan?.training_peak_gb) + ' GiB', 'Performance')}
 ${metric('Headroom at peak', fmt(limit && m.peak ? limit - m.peak : null), 'GiB', 'Limit · ' + fmt(limit) + ' GiB', 'chip')}
 ${metric('Last throughput', fmt(last.tok_per_sec, 1), 'tok/s', 'Supervised tokens', 'progress')}</div>
 <div class="charts">${memory}${hist(
   'host',
   'System memory · GiB',
   [
     ['host_used', 'Used', 'blue'],
     ['host_free', 'Available', 'mint'],
     ['swap', 'Swap', 'amber'],
   ],
   'GiB',
 )}
 ${chart('speed', 'Supervised tokens per second', [series(s.train_curve, 'step', 'tok_per_sec', 'Tokens/s', 'blue')])}
 ${chart('grad', 'Gradient norm', [series(s.train_curve, 'step', 'grad_norm', 'Gradient', 'purple')])}
 ${hist(
   'disk',
   'Host disk activity · MiB/s',
   [
     ['read_bytes', 'Read', 'blue'],
     ['write_bytes', 'Write', 'amber'],
   ],
   'MiB/s',
 )}
 ${panel('Cache efficiency', phoneSummary(s) + (st.suffix?.resident_reuse != null ? line('Reused suffix', st.suffix.resident_reuse ? 'Yes' : 'No') : '') + line('Frozen prefix', duration(row.elapsed_sec)) + line('Rows built / reused', integer(row.newly_cached) + ' / ' + integer(row.reused)) + line('Boundary cache', fmt(cache.disk_mb, 1) + ' MiB') + line('Last RAM hit rate', last.stem_cache ? fmt(last.stem_cache.hit_rate * 100, 1) + '%' : '—') + line('Prefix share of elapsed', row.elapsed_sec && m.elapsed ? fmt((100 * row.elapsed_sec) / m.elapsed, 1) + '%' : '—'))}</div>
 <p>Host counters cover all processes. Device allocation and RSS may overlap on unified memory. Samples are bounded to recent history. Older runs may lack host telemetry.</p>`,
    );
    $('log').textContent = s.log_tail || 'No worker output';
  }
}
function renderRuns() {
  const q = $('search').value.toLowerCase(),
    filter = $('filter').value;
  const list = runs.filter(
    (r) => (!filter || r.state === filter) && [r.name, r.model].join(' ').toLowerCase().includes(q),
  );
  $('count').textContent = list.length;
  change(
    'runs',
    list.length
      ? table(
          ['Run', 'Status', 'Progress', 'Best NLL', 'Worker', 'Updated'],
          list.map((r) =>
            tr(
              [
                `<button class="link" data-dir="${esc(r.run_dir)}">${esc(r.name)}</button><div class="muted">${esc(short(r.model))}</div>`,
                badge(r.state),
                integer(r.step) + ' / ' + integer(r.total_steps),
                fmt(r.best_val_nll, 4),
                esc(r.node),
                date(r.updated_at),
              ],
              r.run_dir === selected ? 'chosen' : '',
            ),
          ),
        )
      : '<div class="empty">No matching runs</div>',
  );
}
$('search').oninput = $('filter').onchange = renderRuns;

function fields(id, specs) {
  $(id).innerHTML = specs
    .map(([name, label, value = '', options = 'text', wide = false]) => {
      const a = 'name="' + esc(name) + '"';
      const input = Array.isArray(options)
        ? `<select ${a}>${opts(options)}</select>`
        : `<input ${a} type="${esc(options)}" value="${esc(value)}" ${options === 'number' ? 'step="any"' : ''} autocomplete="off">`;
      const text = esc(label);
      return `<label class="${wide ? 'wide ' : ''}${options === 'checkbox' ? 'check' : ''}">${options === 'checkbox' ? input + text : text + input}</label>`;
    })
    .join('');
}
const newName = () => 'runs/tune-' + new Date().toISOString().replace(/\D/g, '').slice(0, 14);
function buildFields() {
  fields('modelFields', [
    ['model', 'Model path or Hugging Face ID', '', 'text', true],
    ['target_memory_gb', 'Memory target · GiB', 24, 'number'],
    [
      'objective',
      'Objective',
      '',
      [
        ['sft', 'Supervised answers'],
        ['looped_sft', 'Looped supervision'],
        ['dpo', 'Preference pairs'],
      ],
    ],
  ]);
  fields('dataFields', [
    ['data', 'Training dataset', '', 'text', true],
    ['val_data', 'Validation dataset · optional', '', 'text', true],
  ]);
  fields('cacheFields', [
    ['node', 'Worker', '', [['local', 'Local machine']]],
    ['backend', 'Backend', '', ['auto', 'mlx', 'torch']],
    ['cache.cache_dir', 'Boundary cache directory · optional', '', 'text', true],
    ['cache.cache_dtype', 'Cache precision', '', ['bf16', 'fp8', 'int4']],
  ]);
  field('model').insertAdjacentHTML('afterend', '<datalist id="models"></datalist>');
  field('model').setAttribute('list', 'models');
  field('data').placeholder = 'Path to training file or folder';
  field('val_data').placeholder = 'Path to held-out questions and answers';
  fields('params', [
    ['steps', 'Optimizer steps', 100, 'number'],
    ['max_seq_len', 'Max sequence length', 512, 'number'],
    [
      'mode',
      'Cache and training',
      '',
      [
        ['train', 'Prepare and train'],
        ['produce', 'Prepare cache only'],
        ['consume', 'Train from cache'],
      ],
    ],
    ['boundary_layer', 'First trainable layer', '', 'number'],
    ['output_dir', 'New run directory', '', 'text', true],
  ]);
  field('boundary_layer').placeholder = 'Automatic';
  fields('tuning', [
    [
      'quant_mode',
      'Weight format',
      '',
      [
        'auto',
        'stq_4',
        'mlx_affine4',
        'fp8',
        'nvfp4',
        'stq_175',
        'stq_270',
        'gsq_rco',
        'exl3',
        'mxfp4',
        'nf4',
        'bf16',
        'int8',
      ],
    ],
    ['lora_rank', 'LoRA rank', 4, 'number'],
    ['lora_alpha', 'LoRA alpha', 8, 'number'],
    ['learning_rate', 'Learning rate', 0.0001, 'number'],
    ['batch_size', 'Batch size', 1, 'number'],
    ['grad_accum_steps', 'Gradient accumulation', 2, 'number'],
    ['ce_chunk_tokens', 'Loss chunk · tokens', 32, 'number'],
  ]);
  fields('schedule', [
    ['eval.eval_every_steps', 'Validate every N steps', 25, 'number'],
    ['eval.max_eval_samples', 'Validation row limit', 32, 'number'],
    ['save_every_steps', 'Save every N steps', 25, 'number'],
    ['early_stopping_patience', 'Stop after N validations without improvement · 0 disables', 0, 'number'],
    ['save_total_limit', 'Recent checkpoints to keep', 3, 'number'],
    ['warmstart_from', 'Warm-start adapter or checkpoint', '', 'text', true],
    ['eval.compare_generations', 'Generate after training', '', 'checkbox', true],
  ]);
  fields('advanced', [
    ['seed', 'Seed', 42, 'number'],
    ['reserve_memory_gb', 'System reserve · GiB', '', 'number'],
    ['rco_target_bpw', 'RCO bits per weight', 2.25, 'number'],
    ['pin_suffix_layers', 'Pinned suffix layers', '', 'number'],
    ['cache.stem_ram_cache_gb', 'RAM cache · GiB', 0, 'number'],
    ['cache.disk_quota_gb', 'Disk quota · GiB', 256, 'number'],
    [
      'target_modules',
      'Target modules · comma separated',
      'q_proj,k_proj,v_proj,o_proj,up_proj,down_proj',
      'text',
      true,
    ],
    [
      'phone_gradient',
      'Share a LoRA gradient tile with paired browsers · experimental',
      '',
      'checkbox',
      true,
    ],
    ['native_workspace', 'Native LAN sharing · broker workspace, blank disables', '', 'text', true],
    ['native_model', 'Native model alias', '', 'text'],
    ['native_target', 'Native operation · MLX head or Torch LoRA site', '', 'text'],
    ['native_timeout', 'Native job deadline · seconds', 300, 'number'],
    ['phone_target', 'Browser projection · blank rotates, or use q_proj etc.', '', 'text', true],
    ['cache.purge_prefix_shards', 'Purge disposable staged shards', '', 'checkbox', true],
  ]);
  for (const k of [
    'model',
    'data',
    'output_dir',
    'max_seq_len',
    'steps',
    'batch_size',
    'grad_accum_steps',
    'lora_rank',
  ])
    field(k).required = true;
  for (const k of ['boundary_layer', 'max_seq_len', 'steps', 'batch_size', 'grad_accum_steps', 'lora_rank']) {
    field(k).step = '1';
    field(k).min = k === 'boundary_layer' || k === 'lora_rank' ? '0' : k === 'max_seq_len' ? '2' : '1';
  }
  field('output_dir').value = newName();
}
function populate(config) {
  const extra = structuredClone(config);
  extra.native_verify = true;
  config = { ...config, phone_gradient: false, native_workspace: null, native_verify: true };
  form.reset();
  if (extra.eval) {
    extra.eval.engine = 'builtin';
    extra.eval.custom_command = null;
    extra.eval.server_url = null;
    extra.eval.server_model = null;
    extra.eval.prompt_file = null;
  }
  for (const el of form.elements) {
    if (!el.name || ['more', 'mode', 'node'].includes(el.name)) continue;
    const v = el.name.split('.').reduce((a, k) => a?.[k], config);
    if (el.type === 'checkbox') el.checked = !!v;
    else if (v != null) el.value = Array.isArray(v) ? v.join(',') : v;
    const parts = el.name.split('.');
    const parent = parts.length > 1 ? extra[parts[0]] : extra;
    if (parent) delete parent[parts.at(-1)];
  }
  $('cacheSettings').open = Boolean(config.cache_only || config.require_cache);
  field('mode').value = config.cache_only ? 'produce' : config.require_cache ? 'consume' : 'train';
  delete extra.require_cache;
  delete extra.cache_only;
  field('more').value = JSON.stringify(extra, null, 2);
  field('output_dir').value = newName();
  field('node').value = 'local';
  $('previewBox').textContent = '';
  draft = true;
}
function collect() {
  const data = JSON.parse(field('more').value || '{}');
  if (!data || typeof data !== 'object' || Array.isArray(data))
    throw Error('Advanced settings must be a JSON object');
  data.cache ??= {};
  data.eval ??= {};
  for (const el of form.elements) {
    if (!el.name || ['more', 'mode', 'node'].includes(el.name)) continue;
    const keys = el.name.split('.'),
      parent = keys.length === 2 ? data[keys[0]] : data;
    const val = el.value.trim();
    parent[keys.at(-1)] =
      el.type === 'checkbox'
        ? el.checked
        : el.type === 'number'
          ? val === ''
            ? null
            : Number(val)
          : el.name === 'target_modules'
            ? val
                .split(',')
                .map((x) => x.trim())
                .filter(Boolean)
            : val || null;
  }
  data.phone_target ??= '';
  data.native_timeout ??= 300;
  data.native_target ??= '';
  data.native_model ??= '';
  data.cache_only = field('mode').value === 'produce';
  data.require_cache = field('mode').value === 'consume';
  return data;
}
let localInputs = { models: [], samples: {} },
  starterModel = '',
  starterBudget = 24,
  plannedModel = '';
function syncModel() {
  const model = field('model');
  if (model.value.trim()) plannedModel = model.value.trim();
  const known = localInputs.models.some(([path]) => path === model.value);
  $('localLabel').hidden = !localInputs.models.length;
  $('localModel').value = known ? model.value : '';
  model.closest('label').hidden = known;
  $('localModel').title = known ? model.value : '';
}

async function discover(initial = false) {
  const button = $('rescan');
  button.disabled = true;
  try {
    localInputs = await api('local-inputs', {});
    const choices = localInputs.models;
    const qwen4 = choices.find(([path]) => /Qwen4-35B-A3B-Sushi-STQ-4bpw$/i.test(path));
    starterModel = qwen4?.[0] || (choices.length === 1 ? choices[0][0] : '');
    $('localModel').innerHTML = opts([['', 'Enter a path or model ID…'], ...choices]);
    if (!draft && !field('model').value) field('model').value = starterModel;
    if (!$('dsModel').value && (starterModel || choices[0]?.[0])) {
      $('dsModel').value = starterModel || choices[0][0];
    }
    syncModel();
    if (page === 'Training') plan();
    if (!initial) toast(integer(choices.length) + ' local model folders found');
  } catch (e) {
    toast('Local model scan failed. Enter a path manually. ' + e.message, true);
  } finally {
    button.disabled = false;
  }
}

$('rescan').onclick = () => discover();
function resetModelSettings() {
  const model = field('model').value.trim();
  if (plannedModel && model && model !== plannedModel && field('mode').value !== 'consume') {
    const reset = ['boundary_layer', 'pin_suffix_layers', 'cache.cache_dir', 'warmstart_from'];
    const prior = reset.some((key) => field(key).value) || field('quant_mode').value !== 'auto';
    for (const key of reset) field(key).value = '';
    field('quant_mode').value = 'auto';
    if (prior) toast('Model changed. Reset layer, weight format, cache path and warm start.');
  }
  if (model) plannedModel = model;
}
$('localModel').oninput = () => {
  field('model').value = $('localModel').value;
  resetModelSettings();
  syncModel();
  if (!field('model').value) field('model').focus();
};

function startFresh() {
  form.reset();
  field('model').value = starterModel;
  field('target_memory_gb').value = starterBudget;
  field('output_dir').value = newName();
  field('node').value = 'local';
  $('previewBox').textContent = '';
  estimateData = null;
  for (const details of form.querySelectorAll('details')) details.open = false;
  draft = false;
  show('Training');
}
$('new').onclick = () => {
  initialView = false;
  if (draft) {
    modal(
      'Start a new run?',
      '<p>Replace the current configuration draft with defaults? Saved runs and data stay available.</p>',
      startFresh,
      'Start fresh',
    );
  } else startFresh();
};

function cacheMode() {
  const mode = field('mode').value;
  const directory = field('cache.cache_dir');
  directory.required = mode === 'consume';
  if (directory.required) $('cacheSettings').open = true;
  $('launch').textContent =
    mode === 'produce' ? 'Prepare cache' : mode === 'consume' ? 'Train from cache' : 'Launch training';
  $('cacheHint').textContent = {
    train: 'Compute missing rows before training. Matching rows in the shared cache can be reused.',
    produce: 'Prepare frozen layers for this dataset. Start training later from the dashboard.',
    consume: 'Only use saved rows. Training stops if the model, data or boundary do not match the cache.',
  }[mode];
}

let timer, estimateData, currentPlan;
const failedChecks = new Set();
const inputKey = (cfg) =>
  JSON.stringify([cfg.model, cfg.data, cfg.val_data, cfg.objective, cfg.max_seq_len, cfg.seed]);
function invalidatePlan() {
  clearTimeout(timer);
  planVersion++;
  currentPlan = null;
  $('sample').hidden = true;
  $('launch').disabled = $('trial').disabled = true;
  $('planNote').textContent = '';
  cacheMode();
}
form.oninput = (e) => {
  if (e.target === field('model')) resetModelSettings();
  if (
    ['model', 'data', 'val_data', 'objective', 'max_seq_len', 'seed'].includes(e.target.name) ||
    e.target.id === 'localModel'
  )
    $('previewBox').textContent = '';
  draft = true;
  invalidatePlan();
  timer = setTimeout(() => plan(), 350);
};

function planSummary(p, cfg, estimates, checked) {
  const c = p.compatibility;
  const status = {
    tested: 'Tested family',
    experimental: 'Experimental',
    estimate_only: 'Estimate only',
    blocked: 'Needs attention',
  }[c.status];
  const layers = p.layer_options
    .map(
      (o) =>
        '<button type="button" data-layer="' +
        esc(o.boundary_layer) +
        '" aria-pressed="' +
        (o.boundary_layer === p.boundary_layer) +
        '" title="Start at layer ' +
        o.boundary_layer +
        '">' +
        (o.trainable_layers === 1 ? 'Last layer' : 'Last ' + integer(o.trainable_layers)) +
        '<small class="' +
        (o.fits_in_memory ? '' : 'warn') +
        '">' +
        fmt(o.training_peak_gb, 1) +
        ' GiB' +
        (o.fits_in_memory ? '' : ' · over') +
        '</small></button>',
    )
    .join('');
  const n = p.num_layers;
  const budget = p.fits_in_memory ? 'Within budget' : 'Over budget';
  const cacheSize =
    p.cache_disk_gb < 0.1 ? fmt(p.cache_disk_gb * 1024, 1) + ' MiB' : fmt(p.cache_disk_gb) + ' GiB';
  return `<div class="row plan-heading"><strong>${esc(p.model_type)}</strong><span class="${c.status === 'tested' ? 'good' : c.status === 'blocked' ? 'bad' : 'warn'}">${esc(status)}</span></div>
    <p>${esc(c.summary)}</p>${c.issues.map(alertBox).join('')}
    ${checked && !c.issues.length ? '<p class="good">File checks completed. Review any limits below.</p>' : ''}
    <div class="row between"><h3>Training memory</h3><span class="${p.fits_in_memory ? 'good' : 'warn'}">${budget}</span></div>
    ${line('Peak / usable budget', fmt(p.training_peak_gb, 1) + ' / ' + fmt(p.usable_compute_gb, 1) + ' GiB')}
    ${meter(p.training_peak_gb / p.usable_compute_gb, p.fits_in_memory ? 'mint' : 'amber')}
    ${cfg.require_cache ? '' : line('Pre-cache peak', fmt(p.precache_peak_gb, 1) + ' GiB')}
    ${line('Backend and weights', (cfg.backend === 'auto' ? p.recommended_backend : cfg.backend) + ' · ' + p.quant_mode)}
    ${line(estimates ? 'Cache for inspected rows' : 'Cache per 1,000 rows', cacheSize)}
    ${line('Workspace free', fmt(p.disk_free_gb, 1) + ' GiB')}
    ${estimates && !cfg.require_cache && p.cache_disk_gb > p.disk_free_gb ? alertBox('The estimated cache exceeds the free space on this volume. Check the cache location before starting.') : ''}
    <div class="layers" aria-hidden="true">${Array.from({ length: Math.min(n, 512) }, (_, i) => '<i class="' + (i < p.boundary_layer ? '' : 'trained') + '"></i>').join('')}</div>
    <div class="row between"><h3>${integer(p.boundary_layer)} frozen · ${integer(p.trainable_layers)} trainable</h3>
      ${!cfg.require_cache && cfg.boundary_layer != null ? '<button type="button" data-layer="">Auto</button>' : ''}</div>
    ${cfg.require_cache ? '<p>Use the same first trainable layer as the cache producer.</p>' : layers && p.layer_options.length > 1 ? '<p>Choose how many final layers to adapt. Changing this rebuilds the cache.</p><div class="layer-options">' + layers + '</div>' : ''}
    <details><summary>Evaluation, export and limits</summary>
      <p>${esc(c.generation)}</p><p>${esc(c.export)}</p>
      ${[...c.cautions, ...p.notes].map((note) => '<p>' + esc(note) + '</p>').join('')}
    </details>`;
}

async function plan(checkFiles = false) {
  invalidatePlan();
  const version = planVersion;
  try {
    const cfg = collect();
    if (!cfg.model) {
      $('plan').innerHTML =
        '<p>Select a local model or enter its path to see supported training options, memory estimates and adapter formats.</p>';
      return;
    }
    $('plan').textContent = 'Checking model…';
    const modelKey = JSON.stringify([field('node').value, cfg.model, cfg.require_cache]);
    // Keep a failed checkpoint check active as the user edits unrelated settings.
    checkFiles ||= failedChecks.has(modelKey);
    const estimates = estimateData?.key === inputKey(cfg) ? estimateData : null;
    const { plan: p } = await api('plan', {
      ...cfg,
      est_num_examples: estimates?.count,
      avg_tokens_per_example: estimates?.avg || Math.min(1024, cfg.max_seq_len),
      node: field('node').value,
      check_files: checkFiles,
      cache_dtype: cfg.cache.cache_dtype,
      purge_prefix_shards: cfg.cache.purge_prefix_shards,
    });
    if (version !== planVersion) return;
    if (checkFiles) {
      if (p.compatibility.status === 'blocked') failedChecks.add(modelKey);
      else failedChecks.delete(modelKey);
    }
    $('plan').innerHTML = planSummary(p, cfg, estimates, checkFiles);
    currentPlan = p;
    const deepseek = p.model_type.startsWith('deepseek_v41');
    const blocked = p.compatibility.status === 'blocked';
    const simple = standardRun(cfg) && !deepseek;
    $('trial').hidden = !simple || cfg.cache_only || !cfg.val_data || !!cfg.native_workspace;
    $('trial').disabled = $('launch').disabled = blocked;
    $('sample').hidden =
      cfg.objective !== 'sft' || cfg.require_cache || !localInputs.samples[deepseek ? 'deepseek' : 'sft'];
    if (deepseek && !cfg.require_cache)
      $('cacheHint').textContent =
        'DeepSeek saves the prepared states in this run. Choose Train from cache with a producer run directory for subsequent trials.';
    $('planNote').textContent = blocked
      ? 'Resolve the model issues above to continue.'
      : 'Estimates exclude other apps. Start with a short trial using representative rows.';
  } catch (e) {
    if (version === planVersion) $('plan').innerHTML = alertBox(e.message);
  }
}
$('planBtn').onclick = () => plan();
$('checkFiles').onclick = () => plan(true);
$('plan').onclick = (e) => {
  const button = e.target.closest('[data-layer]');
  if (!button) return;
  field('boundary_layer').value = button.dataset.layer;
  draft = true;
  plan();
};
$('sample').onclick = () => {
  if (!currentPlan) return;
  const sample = localInputs.samples[currentPlan.model_type.startsWith('deepseek_v41') ? 'deepseek' : 'sft'];
  if (!sample) return;
  const apply = () => {
    field('data').value = sample[0];
    field('val_data').value = sample[1] || '';
    field('steps').value = 4;
    field('grad_accum_steps').value = 1;
    $('previewBox').textContent =
      'Sample selected · 4 single-batch updates. Inspect the rows before training.';
    draft = true;
    plan();
  };
  if (field('data').value || field('val_data').value)
    modal(
      'Use sample data?',
      '<p>Switch to the example files and four single-batch updates. Your data files stay unchanged.</p>',
      apply,
      'Use sample',
    );
  else apply();
};
function copy() {
  if (snap) {
    populate(snap.config);
    show('Training');
    toast('Settings copied to a new run');
  }
}
$('copy').onclick = copy;
$('preview').onclick = async () => {
  try {
    const cfg = collect();
    if (!cfg.model || !cfg.data) throw Error('Choose a model and training file first.');
    $('preview').disabled = true;
    $('previewBox').textContent = 'Reading examples…';
    const { dataset: d } = await api('preview-data', cfg);
    if (inputKey(collect()) !== inputKey(cfg)) return;
    const count = d.train_count + d.val_count;
    estimateData = { key: inputKey(cfg), count, avg: Math.ceil(d.total_tokens / count) };
    plan();
    $('previewBox').innerHTML =
      `<p>${integer(d.train_count)} training · ${integer(d.val_count)} validation · longest kept example ${integer(d.max_observed_tokens)} tokens</p>
      ${d.dropped_overlong ? alertBox(integer(d.dropped_overlong) + ' overlong examples dropped. Shorten them or raise the sequence length and check memory again.') : ''}
      ${d.previews.map((x) => `<details><summary>${esc(x.split)} · ${integer(x.total_tokens)} tokens</summary><pre>${esc(x.context_preview)}<br><span class="good">${esc(x.supervised_preview)}</span></pre></details>`).join('')}`;
  } catch (e) {
    $('previewBox').innerHTML = alertBox(e.message);
  } finally {
    $('preview').disabled = false;
  }
};
form.onsubmit = async (e) => {
  e.preventDefault();
  try {
    const config = collect(),
      node = field('node').value;
    if (!currentPlan || currentPlan.compatibility.status === 'blocked')
      throw Error('Wait for a valid model check before starting.');
    const trial = e.submitter?.id === 'trial';
    if (trial) {
      if (config.native_workspace) throw Error('Use Launch training to share native gradients.');
      if (
        config.objective !== 'sft' ||
        config.train_full_suffix ||
        config.cache_only ||
        currentPlan.model_type.startsWith('deepseek_v41') ||
        !config.val_data
      )
        throw Error('Quick comparison requires LoRA SFT with a separate validation file.');
      Object.assign(config, {
        steps: 4,
        batch_size: 1,
        grad_accum_steps: 1,
        save_every_steps: 4,
        warmstart_from: null,
        tracker: 'jsonl',
      });
      Object.assign(config.eval, {
        engine: 'builtin',
        compare_generations: false,
        generate_bank: false,
        eval_every_steps: 2,
        max_eval_samples: 8,
      });
      config.cache.purge_prefix_shards = false;
      config.early_stopping_patience = 0;
    }
    modal(
      trial ? 'Start a quick comparison?' : config.cache_only ? 'Prepare frozen layers?' : 'Launch training?',
      `<p>${esc(config.output_dir)} on ${esc(node)}</p>${line('Model', short(config.model))}${line('Dataset', config.data)}
      ${line('First trainable layer', config.boundary_layer ?? 'Auto · estimated ' + currentPlan.boundary_layer)}
      ${line('Steps', config.cache_only ? 'Cache only' : config.steps)}
      ${!currentPlan.fits_in_memory ? alertBox('The estimated peak exceeds the memory budget. This run may fail.') : ''}
      ${currentPlan.compatibility.status === 'estimate_only' ? alertBox('No local model was verified. This may download weights and require additional disk space.') : ''}
      ${trial ? '<p>Fresh adapter · 4 single-row updates · first 8 validation questions at steps 0, 2 and 4. Larger datasets are sampled. No free generation.</p>' + line('Cache', config.require_cache ? 'Require existing rows' : 'Build missing rows first') : externalWarning(config)}${config.phone_gradient ? alertBox('This trial shares private LoRA activations and gradients with paired devices. Use trusted devices only.') : ''}${config.cache.purge_prefix_shards ? alertBox('Disposable prefix shards will be deleted.') : ''}`,
      async () => {
        const result = await api('train', { config, node });
        draft = false;
        selectRun(result.run_dir);
        show(trial ? 'Evaluations' : 'Dashboard');
        toast(result.queued ? 'Assigned to ' + node : 'Training worker launched');
      },
      config.cache_only ? 'Prepare cache' : 'Launch',
    );
  } catch (e) {
    toast(e.message, true);
  }
};
async function refreshCaches() {
  try {
    const { caches } = await api('caches');
    change(
      'caches',
      caches.length
        ? table(
            ['Location', 'Format', 'Rows', 'Size', ''],
            caches.map((c) =>
              tr([
                `<div class="break">${esc(c.cache_dir)}</div>`,
                esc(c.cache_dtype),
                integer(c.num_entries),
                fmt(c.disk_mb, 1) + ' MiB',
                `<button data-cache="${esc(c.cache_dir)}">Use</button> ${c.cache_dir.startsWith(workspace + '/caches/') ? `<button class="danger" data-purge="${esc(c.cache_dir)}">Purge</button>` : ''}`,
              ]),
            ),
          )
        : '<p>No boundary caches found.</p>',
    );
  } catch (e) {
    toast(e.message, true);
  }
}
$('refreshCaches').onclick = refreshCaches;

function engineFields() {
  const engine = $('engine').value;
  $('internal').hidden = engine !== 'builtin';
  $('runnerPrompts').hidden = $('runnerModel').hidden = ['builtin', 'custom_cmd', 'lm_eval'].includes(engine);
  $('runnerLimit').hidden = $('evaluate').elements.answer_tokens.disabled = $('runnerModel').hidden;
  $('runnerDirect').hidden = $('evaluate').elements.direct.disabled = $('runnerModel').hidden;
  $('extraLabel').hidden = engine === 'builtin';
  $('extraTitle').textContent =
    engine === 'custom_cmd'
      ? 'Local command template · executes on this host'
      : engine === 'lm_eval'
        ? 'Tasks · comma separated'
        : 'Running server URL · sends evaluation prompts';
  $('evaluate').elements.extra.value = '';
  generationFields();
}
let generationRun;
function generationFields() {
  const inputs = $('evaluate').elements;
  const family = snap?.plan?.model_type || '';
  const builtin = $('engine').value === 'builtin';
  const cached = cachedAnswers(snap);
  const blocked = deepSeekRun(snap) || (family.startsWith('inkling2') && !cached);
  const mode = $('generate');
  if (cached && !blocked && generationRun !== selected) {
    mode.value = 'answers';
    generationRun = selected;
  }
  mode.disabled = Boolean(blocked || !builtin);
  mode.querySelector('option[value="answers"]').disabled = !cached;
  if (blocked || (!cached && mode.value === 'answers')) mode.value = '0';
  const generate = !mode.disabled && mode.value !== '0';
  $('generationTokens').hidden = inputs.tokens.disabled = !generate;
  $('generationScope').hidden = inputs.scope.disabled = !generate || !cached;
  $('generationCount').hidden = inputs.count.disabled =
    !generate || (cached && inputs.scope.value !== 'first');
  inputs.count.max = cached ? 10000 : 3;
  $('generationHint').hidden = !builtin || (!blocked && !generate);
  $('generationHint').textContent = blocked
    ? 'This model supports scores only here. Use an external runner for answers.'
    : cached
      ? (mode.value === 'answers'
          ? 'Use validation or JSONL with a prompt and optional answer. ' +
            (family.startsWith('qwen4') ? 'Qwen4 closes a trailing empty <think> block. ' : '')
          : 'Uses the original prompt. ') +
        'First answers may be slow. New tokens can require repeated reads of frozen layers. Compatible histories and answers are cached on disk. Maximum rows still applies.'
      : 'Generating up to three answers per model can be slow and requires the frozen layers.';
}
$('generate').onchange = generationFields;
$('evaluate').elements.scope.onchange = generationFields;
$('engine').onchange = () => {
  engineFields();
  if (snap) renderEval(snap);
};
function scores(entries) {
  const base = entries[0][1];
  return table(
    ['Weights', 'NLL', 'Answer NLL', 'Exact responses', 'Change vs base'],
    entries.map(([k, v], i) => {
      const delta = v.nll - base.nll;
      return tr([
        esc(k),
        fmt(v.nll, 4),
        fmt(v.answer_nll, 4),
        v.count ? `${integer(v.exact)} / ${integer(v.count)} · ${fmt((100 * v.exact) / v.count, 1)}%` : '—',
        i
          ? `<span class="${delta > 0 ? 'bad' : 'good'}">${delta > 0 ? '+' : ''}${fmt(delta, 4)} ${delta > 0 ? 'regression' : delta < 0 ? 'improvement' : 'unchanged'}</span>`
          : '—',
      ]);
    }),
  );
}
const answerPages = new Map(),
  answerFilters = new Map(),
  comparisonCache = new Map();
function pageAnswers(e) {
  const filterBtn = e.target.closest('button[data-answer-filter]');
  if (filterBtn && snap) {
    answerFilters.set(filterBtn.dataset.job, filterBtn.dataset.answerFilter);
    answerPages.set(filterBtn.dataset.job, 0);
    renderEval(snap);
    return;
  }
  const corrBtn = e.target.closest('button[data-correct-job]');
  if (corrBtn) {
    const item = comparisonCache.get(corrBtn.dataset.correctJob)?.[Number(corrBtn.dataset.correctIdx)];
    if (item) window.openFeedbackCorrection?.(item);
    return;
  }
  const button = e.target.closest('button[data-answer-page]');
  if (!button || !snap) return;
  answerPages.set(button.dataset.job, Number(button.dataset.answerPage));
  renderEval(snap);
}
$('history').addEventListener('click', pageAnswers);
$('results').addEventListener('click', pageAnswers);
function questionText(prompt) {
  const raw = String(prompt ?? '');
  if (!raw) return '';
  if (raw.includes('<|im_start|>user\n')) {
    const body = raw.split('<|im_start|>user\n').at(-1).split('<|im_end|>')[0];
    if (body) return body;
  }
  if (raw.includes('<|message_user|><|content_text|>')) {
    const body = raw.split('<|message_user|><|content_text|>').at(-1).split('<|end_message|>')[0];
    if (body) return body;
  }
  if (raw.includes('<｜User｜>')) {
    const body = raw.split('<｜User｜>').at(-1).split('<｜Assistant｜>')[0];
    if (body) return body;
  }
  if (raw.includes('<|start_header_id|>user<|end_header_id|>')) {
    const body = raw.split('<|start_header_id|>user<|end_header_id|>').at(-1).split('<|eot_id|>')[0].trim();
    if (body) return body;
  }
  return raw;
}
function cleanAnswerText(value, prompt = '') {
  const s = String(value ?? '').trim();
  return prompt.includes('<think>') ? s.replace(/^<\/think>/, '').trim() : s;
}
function canonicalJson(v) {
  if (Array.isArray(v)) return '[' + v.map(canonicalJson).join(',') + ']';
  if (v && typeof v === 'object') {
    return (
      '{' +
      Object.keys(v)
        .sort()
        .map((k) => JSON.stringify(k) + ':' + canonicalJson(v[k]))
        .join(',') +
      '}'
    );
  }
  return JSON.stringify(v);
}
function classifyFailure(expected, output, truncated = false, prompt = '') {
  if (truncated) return { code: 'truncated', label: 'Truncated at token limit', tone: 'warn' };
  const out = cleanAnswerText(output, prompt);
  if (!out) return { code: 'empty', label: 'Empty output', tone: 'bad' };
  if (expected == null || String(expected).trim() === '') return null;
  const exp = cleanAnswerText(expected, prompt);
  if (!exp) return null;
  if (out === exp) return { code: 'match', label: 'Matched', tone: 'good' };
  if (out.toLowerCase().replace(/\s+/g, ' ') === exp.toLowerCase().replace(/\s+/g, ' ')) {
    return { code: 'case_ws', label: 'Case / whitespace only', tone: 'warn' };
  }
  if ((exp.startsWith('{') && exp.endsWith('}')) || (exp.startsWith('[') && exp.endsWith(']'))) {
    let expObj,
      expValid = false;
    try {
      expObj = JSON.parse(exp);
      expValid = true;
    } catch {}
    if (expValid) {
      if (out.includes('```')) return { code: 'wrapper', label: 'Markdown fence around JSON', tone: 'warn' };
      try {
        const outObj = JSON.parse(out);
        if (canonicalJson(outObj) === canonicalJson(expObj)) {
          return { code: 'case_ws', label: 'JSON key order / formatting', tone: 'warn' };
        }
        if (
          expObj &&
          typeof expObj === 'object' &&
          !Array.isArray(expObj) &&
          outObj &&
          typeof outObj === 'object' &&
          !Array.isArray(outObj) &&
          Object.keys(expObj).some((k) => !(k in outObj))
        ) {
          return { code: 'missing_keys', label: 'Missing JSON keys', tone: 'bad' };
        }
        return { code: 'json_value', label: 'Wrong JSON value', tone: 'bad' };
      } catch {
        return { code: 'invalid_json', label: 'Invalid JSON syntax', tone: 'bad' };
      }
    }
  }
  if (out.includes(exp) && out.length > exp.length) {
    return { code: 'wrapper', label: 'Extra wrapper text', tone: 'warn' };
  }
  return { code: 'mismatch', label: 'Wrong value / label', tone: 'bad' };
}
function diagBadge(diag) {
  return diag ? `<span class="diag-tag ${esc(diag.tone)}">${esc(diag.label)}</span>` : '';
}
function filterBarHtml(items, active, attrName, extraAttrs = '') {
  return (
    '<div class="filter-bar" role="group" aria-label="Filter results">' +
    items
      .map(
        ([key, label, count]) =>
          `<button type="button" class="filter-pill" ${attrName}="${esc(key)}" ${extraAttrs} aria-pressed="${active === key}">${esc(label)}${count == null ? '' : ' · ' + integer(count)}</button>`,
      )
      .join('') +
    '</div>'
  );
}
window.questionText = questionText;
window.classifyFailure = classifyFailure;
window.diagBadge = diagBadge;
window.filterBarHtml = filterBarHtml;
window.openFeedbackCorrection = (item) => {
  show('Lab');
  window.prefillLabFeedback?.(item);
};
function answerSummary(pairs) {
  const measured = pairs
    .map(([label, base, trial]) => [label, pairedStats(base, trial)])
    .filter(([, r]) => r);
  if (!measured.length) return '';
  const labeled = measured.some(([, r]) => r.references);
  const change = (n, denominator, cls) =>
    denominator
      ? '<span class="' + (n ? cls : 'muted') + '">' + integer(n) + ' / ' + integer(denominator) + '</span>'
      : '—';
  return (
    table(
      [
        'Adapter',
        'Changed',
        ...(labeled ? ['Exact · base → adapter', 'Gained', 'Lost'] : []),
        'Capped · base → adapter',
      ],
      measured.map(([label, r]) =>
        tr([
          esc(label),
          integer(r.changed) + ' / ' + integer(r.questions),
          ...(labeled
            ? [
                r.references
                  ? integer(r.base) + ' → ' + integer(r.trial) + ' of ' + integer(r.references)
                  : '—',
                change(r.gained, r.references, 'good'),
                change(r.lost, r.references, 'bad'),
              ]
            : []),
          integer(r.baseCapped) + ' → ' + integer(r.trialCapped) + ' of ' + integer(r.questions),
        ]),
      ),
    ) +
    '<p>Changed compares both outputs on the same questions, including partial answers. ' +
    (labeled
      ? 'Only completed text can match a reference. Counts ignore outer whitespace and an initial Qwen4 closing think tag. Capped answers count as misses.'
      : 'No references supplied. A change alone does not establish improvement.') +
    '</p>'
  );
}

function answerPair(rows, expected) {
  return ['base', 'adapter'].map((source) =>
    rows.map((row, i) => ({
      prompt: row.prompt,
      output: row[source + '_output'],
      truncated: row[source + '_truncated'],
      expected: row.expected ?? expected?.(row, i),
    })),
  );
}

function comparisons(entries, id) {
  const first = entries[0]?.[1]?.comparisons || [];
  if (!first.length) return '';
  const hasBase = entries[0][0] === 'base' && entries.length > 1;
  const primary = entries.at(-1)?.[1]?.comparisons || first;
  const primaryKey = entries.at(-1)?.[0] || entries[0][0];
  const classified = first.map((r, idx) => {
    const cand = primary[idx] || {};
    const hasRef = typeof r.expected === 'string' && cleanAnswerText(r.expected, r.prompt) !== '';
    const baseMatch =
      hasBase &&
      hasRef &&
      !r.truncated &&
      typeof r.output === 'string' &&
      cleanAnswerText(r.output, r.prompt) === cleanAnswerText(r.expected, r.prompt);
    const candMatch =
      hasRef &&
      !cand.truncated &&
      typeof cand.output === 'string' &&
      cleanAnswerText(cand.output, r.prompt) === cleanAnswerText(r.expected, r.prompt);
    const outcome = !hasRef
      ? cand.truncated
        ? 'capped'
        : 'unlabeled'
      : hasBase
        ? candMatch && !baseMatch
          ? 'fixed'
          : !candMatch && baseMatch
            ? 'lost'
            : candMatch
              ? 'correct'
              : 'missed'
        : candMatch
          ? 'correct'
          : 'missed';
    const diag =
      !cand.pending && typeof cand.output === 'string' && outcome !== 'correct' && outcome !== 'fixed'
        ? classifyFailure(r.expected, cand.output, Boolean(cand.truncated), r.prompt)
        : null;
    return { idx, row: r, cand, outcome, diag, capped: Boolean(cand.truncated || r.truncated) };
  });
  comparisonCache.set(
    id,
    classified.map((c) => ({
      source: (snap?.name || 'run') + ' · ' + primaryKey,
      prompt: questionText(c.row.prompt),
      expected: c.row.expected ? cleanAnswerText(c.row.expected, c.row.prompt) : '',
      rejected: typeof c.cand.output === 'string' ? cleanAnswerText(c.cand.output, c.row.prompt) : '',
    })),
  );
  const activeFilter = answerFilters.get(id) || 'all';
  const matchesFilter = (c) =>
    activeFilter === 'all' ||
    (activeFilter === 'lost' && c.outcome === 'lost') ||
    (activeFilter === 'missed' && (c.outcome === 'missed' || c.outcome === 'lost')) ||
    (activeFilter === 'fixed' && c.outcome === 'fixed') ||
    (activeFilter === 'capped' && c.capped);
  const filtered = classified.filter(matchesFilter);
  const clusterCounts = new Map();
  for (const c of classified) {
    if (c.diag && c.diag.code !== 'match') {
      clusterCounts.set(c.diag.label, [c.diag.tone, (clusterCounts.get(c.diag.label)?.[1] || 0) + 1]);
    }
  }
  const clusterHtml = clusterCounts.size
    ? '<div class="row">' +
      [...clusterCounts.entries()]
        .map(([label, [tone, n]]) => `<span class="diag-tag ${esc(tone)}">${esc(label)} · ${integer(n)}</span>`)
        .join('') +
      '</div>'
    : '';
  const pills = filterBarHtml(
    [
      ['all', 'All', classified.length],
      ...(hasBase
        ? [
            ['lost', 'Lost', classified.filter((c) => c.outcome === 'lost').length],
            ['fixed', 'Fixed', classified.filter((c) => c.outcome === 'fixed').length],
          ]
        : []),
      ['missed', 'Missed', classified.filter((c) => c.outcome === 'missed' || c.outcome === 'lost').length],
      ['capped', 'Token cap', classified.filter((c) => c.capped).length],
    ],
    activeFilter,
    'data-answer-filter',
    `data-job="${esc(id)}"`,
  );
  const size = 4;
  const start = Math.max(0, Math.min(answerPages.get(id) || 0, Math.max(0, filtered.length - 1)));
  const end = Math.min(start + size, filtered.length);
  const answer = ([key, result], index) => {
    const label = key === 'base' ? 'Frozen base' : key === 'final' ? 'Final adapter' : key;
    const row = result.comparisons?.[index];
    const note = row?.pending
      ? '<span>Generating…</span>'
      : row?.truncated
        ? '<span class="warn">Token limit reached</span>'
        : '';
    const output = row?.output === '' ? 'No text generated' : (row?.output ?? 'Waiting…');
    const grade = {
      passed: 'Passed public and private tests',
      passed_public: 'Passed public tests only',
      failed_public: 'Failed a public test',
      failed_private: 'Failed a private test',
      unfinished: 'Incomplete answer',
      empty: 'Empty answer',
    }[row?.grade];
    return `<div><strong>${esc(label)}</strong>${typeof grade === 'string' ? ' · ' + esc(grade) : ''}<pre>${esc(output)}</pre>${note}</div>`;
  };
  const button = (label, index, off) =>
    `<button type="button" data-job="${esc(id)}" data-answer-page="${index}" ${off ? 'disabled' : ''}>${esc(label)}</button>`;
  const nav =
    filtered.length > size
      ? `<div class="row">${button('Previous', Math.max(0, start - size), !start)}${integer(start + 1)}–${integer(end)} of ${integer(filtered.length)}${button('Next', end, end >= filtered.length)}</div>`
      : '';
  const outcomeTag = (o) =>
    ({
      fixed: '<span class="diag-tag good">Fixed</span>',
      lost: '<span class="diag-tag bad">Lost</span>',
      correct: '<span class="diag-tag good">Correct</span>',
      missed: '<span class="diag-tag bad">Missed</span>',
      capped: '<span class="diag-tag warn">Token cap</span>',
    })[o] || '';
  return (
    '<div class="row between"><h3>Generated answers</h3>' +
    nav +
    '</div>' +
    (entries[0][0] === 'base'
      ? answerSummary(
          entries
            .slice(1)
            .map(([key, result]) => [key === 'final' ? 'Final' : key, first, result.comparisons]),
        )
      : '') +
    pills +
    clusterHtml +
    (filtered.length
      ? filtered
          .slice(start, end)
          .map(
            ({ idx, row: r, outcome, diag }) =>
              `<div class="answer-pair" data-item-key="${esc(id + '-q-' + idx)}"><div class="row between"><div class="row"><strong>Question ${integer(idx + 1)}${r.question_id ? ' · ' + esc(String(r.question_id)) : ''}</strong>${outcomeTag(outcome)}${diagBadge(diag)}</div>${outcome === 'lost' || outcome === 'missed' ? `<button type="button" data-correct-job="${esc(id)}" data-correct-idx="${idx}">Add correction</button>` : ''}</div><pre>${esc(questionText(r.prompt))}</pre>
        <div class="fields">${entries.map((entry) => answer(entry, idx)).join('')}</div>
        ${r.expected == null ? '' : `<details><summary>Reference answer</summary><pre>${esc(String(r.expected).replace(/^<\/think>/, ''))}</pre></details>`}</div>`,
          )
          .join('')
      : '<p class="muted">No answers match this filter.</p>')
  );
}
function savedAnswers(b, run) {
  const rows = b.comparisons || [];
  if (!b.generation)
    return rows
      .map(
        (c) =>
          `<details><summary>Saved generation</summary><pre>${esc(c.prompt)}</pre><p>Base</p><pre>${esc(c.base_output)}</pre><p>Adapter</p><pre>${esc(c.adapter_output)}</pre></details>`,
      )
      .join('');
  const pair = answerPair(rows, (row, i) => {
    const question = run.bank?.rows?.[i];
    // The display bank can truncate long answers. Do not grade a clipped reference.
    return question?.prompt === row.prompt && question.answer?.length < 600 ? question.answer : null;
  });
  const entries = pair.map((comparisons, i) => [i ? 'final' : 'base', { comparisons }]);
  return comparisons(entries, 'saved-' + run.name) + generationStats(b.generation);
}
function trialTiming(timing) {
  if (!timing?.phases_sec || !Number.isFinite(timing.wall_sec)) return '';
  const p = timing.phases_sec;
  const parts = [
    ['Prepare examples', (p.loading_tokenizer_and_data || 0) + (p.precaching_frozen_layers || 0)],
    ['Train', p.training || 0],
    ['Validate', p.validating || 0],
    ['Save and export', (p.checkpointing || 0) + (p.exporting || 0)],
    ['Evaluate', (p.evaluating || 0) + (p.generating || 0) + (p.external_evaluation || 0)],
  ];
  parts.push(['Setup and other work', Math.max(0, timing.wall_sec - parts.reduce((n, item) => n + item[1], 0))]);
  return (
    '<details class="panel"><summary>Run time · ' + duration(timing.wall_sec) + '</summary>' +
    parts.filter(([, t]) => t > 0).map(([name, t]) => line(name, fmt(t, 2) + ' s')).join('') +
    '<p class="muted">Latest training session. Separate evaluation jobs have their own times.</p></details>'
  );
}

function generationStats(stats) {
  if (!stats || !stats.questions) return '';
  return (
    line('Answers requested', integer(stats.questions)) +
    line('Answers reused', integer(stats.answer_hits)) +
    Object.entries(stats.seconds || {}).map(([label, t]) => line(label + ' generation', fmt(t, 2) + ' s')).join('') +
    '<details><summary>Generation cache</summary>' +
    line('Frozen layer passes', integer(stats.prefix_passes)) +
    line('Histories reused', integer(stats.hits)) +
    line('Histories computed', integer(stats.misses)) +
    line('Bytes written', integer(stats.bytes_written)) +
    '</details>'
  );
}
function externalResults(r, earlier = []) {
  const raw = '<pre>' + esc(JSON.stringify(r, null, 2)) + '</pre>';
  if (!r.bank_digest || !Array.isArray(r.samples)) return raw;
  const previous = earlier.find((j) => {
    const p = j.report?.external;
    return (
      p?.bank_digest === r.bank_digest &&
      p.max_new_tokens === r.max_new_tokens &&
      p.temperature === r.temperature &&
      Boolean(p.direct_requested) === Boolean(r.direct_requested) &&
      p.samples?.length === r.samples.length
    );
  });
  const before = previous?.report.external;
  const answer = (x) =>
    esc(x.response.text) + (x.response.finish_reason === 'stop' ? '' : ' · ' + esc(x.response.finish_reason));
  const grade = (x) => (x.exact === undefined ? '—' : x.exact ? 'Pass' : 'Miss');
  const reported = [...new Set(r.samples.map((x) => x.response.reported_model || 'Unknown'))].join(', ');
  const label = (x) =>
    x.managed_launch
      ? x.requested_model + ' · ' + x.managed_launch.source + ' · ' + x.managed_launch.fingerprint.slice(0, 8)
      : x.requested_model;
  return (
    line('Requested model', label(r)) +
    line('Reported model', reported) +
    (reported !== r.requested_model
      ? alertBox('Model IDs differ. Check server aliases and loaded weights.')
      : '') +
    '<p>The server response cannot verify the loaded adapter.</p>' +
    (r.graded ? line('Exact answers', r.exact + ' / ' + r.graded) : '') +
    (before ? line('Previous matching bank', label(before) + ' · ' + date(previous.created)) : '') +
    table(
      ['Question', ...(before ? ['Previous answer'] : []), 'Answer', 'Exact'],
      r.samples.map((x, i) =>
        tr([
          esc(x.prompt),
          ...(before ? [answer(before.samples[i])] : []),
          answer(x),
          (before ? grade(before.samples[i]) + ' → ' : '') + grade(x),
        ]),
      ),
    ) +
    '<details><summary>Report</summary>' +
    raw +
    '</details>'
  );
}
function renderEval(s) {
  renderBank(s);
  generationFields();
  const st = s.status,
    ev = s.eval_report,
    b = ev?.builtin,
    rep = s.reports,
    best = st.best_step,
    check = s.checkpoints;
  const key = JSON.stringify([s.name, check.map((x) => x.name), best, s.test_path]);
  if (key !== priorEval) {
    priorEval = key;
    $('choices').innerHTML = [
      ['final', 'Final export'],
      ...check.map((k) => [k.name, 'Step ' + k.step + (best === k.step ? ' · best' : '')]),
    ]
      .map(
        ([id, v]) =>
          `<label class="check"><input type="checkbox" name="checkpoint" value="${esc(id)}" ${id === 'final' || id === 'step-' + String(best).padStart(6, '0') ? 'checked' : ''}>${esc(v)}</label>`,
      )
      .join('');
    $('useTest').hidden = !s.test_path;
  }
  let html = '';
  if (b?.base && b.adapter) {
    const ckRows = s.val_curve.map((v) =>
      tr([
        v.step === 0 ? 'Frozen base' : integer(v.step),
        fmt(v.nll, 5),
        fmt(v.perplexity, 3),
        check.some((k) => k.step === v.step)
          ? `<button data-warm="${integer(v.step).replaceAll(',', '')}">Warm start</button> ${best === v.step ? '<span class="good">Best</span>' : ''}`
          : '—',
      ]),
    );
    html = panel(
      'Recorded validation',
      `<p>Saved at step ${integer(ev.step || st.step)} · ${integer(b.num_evaluated)} rows · Lower NLL is better</p>
 ${table(['Step', 'Validation NLL', 'Perplexity', 'Checkpoint'], ckRows)}
 ${line('Base → final NLL', fmt(b.base.nll, 5) + ' → ' + fmt(b.adapter.nll, 5))}
 ${savedAnswers(b, s)}
 ${b.generations_skipped_reason ? alertBox(b.generations_skipped_reason) : ''}
 ${ev.exports?.launch_commands ? `<details><summary>Export commands</summary><pre>${esc(Object.values(ev.exports.launch_commands).join('\n'))}</pre></details>` : ''}`,
    );
  }
  if (rep.test_report?.base?.summary && rep.test_report?.adapter?.summary) {
    const entries = [['Base', rep.test_report.base.summary]];
    if (rep.best_test_report?.adapter?.summary)
      entries.push(['Best validation', rep.best_test_report.adapter.summary]);
    entries.push(['Final', rep.test_report.adapter.summary]);
    html =
      panel(
        'Recorded test results',
        scores(entries) +
          '<p>Exact requires all response tokens to match. Answer NLL excludes the chat delimiters. A loss reduction alone does not establish improved accuracy.</p>',
      ) + html;
  }
  if (ev?.external) html += panel('Recorded external results', externalResults(ev.external));
  change('results', html || '<p>No saved evaluation report yet.</p>');
  const unsupported =
    $('engine').value === 'builtin' &&
    (s.config.objective !== 'sft' ||
      s.config.train_full_suffix ||
      s.config.cache_only ||
      (deepSeekRun(s) && !st.exports?.deepseek));
  $('score').disabled = unsupported || busy(s) || !['completed', 'stopped'].includes(st.state);
  $('evalNote').textContent = unsupported
    ? 'Fresh scoring requires a standard LoRA SFT run. See the saved report above.'
    : busy(s)
      ? 'Evaluation in progress'
      : $('score').disabled
        ? 'Available after training'
        : st.exports?.deepseek && $('engine').value === 'builtin'
          ? 'DeepSeek · final export only. Cached validation needs the last block. New rows need the complete pack.'
          : 'Runs locally in a separate process';
  change(
    'history',
    s.evaluations
      .map((j, index) => {
        const results = j.report?.scores,
          entries = results ? Object.entries(results) : [],
          r = j.report;
        let content = live(j.state)
          ? line('Current phase', j.phase || 'Starting') +
            (j.variant ? line('Weights', j.variant) : '') +
            (j.total > 0
              ? meter(j.done / j.total) + line('Progress', integer(j.done || 0) + ' / ' + integer(j.total))
              : '') +
            (j.peak ? line('Measured peak', fmt(j.peak) + ' GiB') : '') +
            generationStats(j.generation) +
            (j.answer_preview ? comparisons(Object.entries(j.answer_preview), j.id) : '')
          : '';
        if (j.error) content += alertBox(j.error);
        if (r?.deepseek)
          content +=
            line('Rows', r.rows) +
            line('Supervised tokens', r.scores.base.supervised_tokens) +
            line('Base NLL', fmt(r.scores.base.nll, 5)) +
            line('Adapter NLL', fmt(r.scores.final.nll, 5)) +
            line('NLL change · lower is better', fmt(r.scores.final.nll - r.scores.base.nll, 5)) +
            line('Rows reused', r.reused) +
            table(
              ['Question', 'Base NLL', 'Adapter NLL', 'Change'],
              r.questions.map((q) =>
                tr([esc(q.id), fmt(q.base, 4), fmt(q.final, 4), fmt(q.final - q.base, 4)]),
              ),
            );
        else if (results) {
          content += `<p>${esc(r.dataset)} · ${integer(r.rows)} rows · ${integer(r.dropped)} dropped${r.answers_only ? ' · Direct answers only' : ''}</p>`;
          if (r.overlap) content += alertBox('These results include prompts from training.');
          content += comparisons(entries, j.id) + generationStats(r.generation);
          if (Number.isFinite(results.base?.nll))
            content +=
              scores(entries) +
              '<p>Exact compares every predicted token along the reference response, including its end token. Answer NLL excludes the ending token and any initial closing think tag.</p>';
        }
        if (r?.external) content += externalResults(r.external, s.evaluations.slice(index + 1));
        if (!j.report && j.state === 'completed')
          content += '<p>Archived on disk in evaluations/' + esc(j.id) + '</p>';
        return `<div class="panel" data-item-key="${esc(j.id)}"><div class="row between"><h2>${esc(j.request?.engine)} · ${date(j.created)}</h2>${badge(j.state)}</div>${content}</div>`;
      })
      .join(''),
  );
}

$('evaluate').onsubmit = async (e) => {
  e.preventDefault();
  const d = new FormData(e.target),
    engine = d.get('engine'),
    extra = d.get('extra').trim();
  const request = { run_dir: selected, engine };
  if (engine === 'builtin') {
    const genMode = d.get('generate');
    Object.assign(request, {
      checkpoints: d.getAll('checkpoint'),
      dataset: d.get('dataset').trim() || null,
      limit: Number(d.get('limit')),
      generate: !genMode || genMode === '0' ? 0 : Number(d.get('count') ?? d.get('scope') ?? 0),
      answers_only: genMode === 'answers',
      tokens: Number(d.get('tokens') ?? 16),
    });
    if (!request.checkpoints.length) return toast('Choose a checkpoint or the final export', true);
  } else {
    if (!extra) return toast('Fill in the engine settings first', true);
    if (engine === 'custom_cmd') request.custom_command = extra;
    else if (engine === 'lm_eval')
      request.tasks = extra
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
    else {
      request.server_url = extra;
      request.server_model = d.get('server_model').trim();
      request.prompt_file = d.get('prompt_file').trim();
      if (d.get('answer_tokens')) request.answer_tokens = Number(d.get('answer_tokens'));
      if (d.has('direct')) request.direct = true;
      if (!request.prompt_file && !snap.config.eval?.compare_prompts?.length)
        return toast('Select a JSONL question bank', true);
      if (!request.server_model) return toast('Enter the served model ID from /v1/models', true);
    }
  }
  async function start() {
    await api('eval', request);
    toast('Evaluation started');
  }
  if (engine !== 'builtin')
    modal(
      'Run external evaluation?',
      alertBox(
        engine === 'custom_cmd'
          ? 'This executes a local command. Inspect the template first.'
          : 'External engines may send data to a server or download tasks.',
      ) +
        '<pre>' +
        esc(extra) +
        '</pre>',
      start,
      'Run evaluation',
    );
  else
    try {
      await start();
    } catch (e) {
      toast(e.message, true);
    }
};
let watchRuns = false;
if ('Notification' in window) {
  const button = $('notifyRuns');
  button.hidden = false;
  button.onclick = async () => {
    if (watchRuns) watchRuns = false;
    else if ((await Notification.requestPermission()) === 'granted') watchRuns = true;
    else toast('Notifications are disabled in this browser', true);
    button.textContent = watchRuns ? 'Notifications on · this tab' : 'Notify on completion';
  };
}
const shellQuote = (s) => "'" + String(s).replaceAll("'", "'\\''") + "'";
function phoneSummary(s) {
  if (!s?.config?.phone_gradient) return '';
  const stats = s.train_curve.map((e) => e.phone).filter(Boolean);
  const total = (k) => stats.reduce((a, b) => a + b[k], 0);
  return (
    line('Browser tiles verified / attempted · recent steps', total('accepted') + ' / ' + total('attempts')) +
    line('Latest projection', stats.findLast((e) => e.site)?.site || 'No eligible projection reported')
  );
}
const networkInputs = [
  'netSpeed',
  'netDelay',
  'minutes',
  'netWeights',
  'netLocal',
  'netEdits',
  'netBusy',
  'helperRate',
  'netStep',
  'netHead',
  'netRows',
  'netParams',
  'netWidth',
  'netVocab',
  'netSupervised',
  'netRank',
  'netTokens',
].map($);
function networkPlan() {
  if (networkInputs.some((el) => !el.validity.valid || !Number.isFinite(el.valueAsNumber))) {
    change('stepEstimate', '');
    return change('networkPlan', 'Check the input values.');
  }
  const [
    mbps,
    ms,
    mins,
    weights,
    local,
    edits,
    busy,
    rate,
    step,
    headBW,
    batch,
    params,
    width,
    vocab,
    labels,
    rank,
    tokens,
  ] = networkInputs.map((el) => el.valueAsNumber);
  const cache = snap?.status?.cache,
    has = cache?.disk_bytes > 0 && cache.num_entries > 0;
  const bytes = has ? cache.disk_bytes : 300.53 * 1048576,
    rows = has ? cache.num_entries : 120;
  const transfer = (n) => (n * 8) / (mbps * 1e6);
  const seconds = (t) => (t >= 60 ? duration(t) : t < 1 ? fmt(t * 1000, 1) + ' ms' : fmt(t, 2) + ' s');
  const session = mins * 60,
    first = transfer(weights * 2 ** 30 + bytes * (1 - local / 100));
  const sync = transfer(2 * 4 * params) + ms / 1000;
  const split = Math.max(step * (1 - 1 / batch), (step * 100) / (rate * batch) + sync);
  const head = (2 * 2 * width * vocab) / (headBW * 1e9) + transfer(2 * 4 * width * labels) + ms / 1000;
  change(
    'stepEstimate',
    line('One row to helper · idealized step', seconds(split)) +
      line(
        'Helper speed needed to beat one Mac',
        sync >= step ? 'Link too slow' : '> ' + fmt((step * 100) / (batch * (step - sync)), 1) + '% of Mac',
      ) +
      line('Alternative · remote output head per row', seconds(head)),
  );
  const extra = (((rate / 100) * busy) / 100) * Math.max(0, session - first);
  change(
    'networkPlan',
    line(
      has ? snap.name + ' · entire cache' : 'Sample Qwen4 cache',
      integer(rows) + ' rows · ' + fmt(bytes / 1048576, 1) + ' MiB',
    ) +
      line(
        'First copy · minimum',
        seconds(first) + ' · ' + fmt((100 * first) / session, 1) + '% of session',
      ) +
      line('New cached rows per edit · transfer only', seconds(transfer((bytes / rows) * edits))) +
      line(
        'Extra native capacity in session',
        fmt(extra / 60, 1) + ' Mac minutes · +' + fmt((100 * extra) / session, 1) + '%',
      ) +
      line(
        'Browser tile · wire time only',
        rank > 32
          ? 'Rank above browser limit'
          : seconds(transfer(4 * (Math.min(512, tokens) * (rank + 64) + rank * 64)) + ms / 1000),
      ) +
      '<p>Assumes symmetric bandwidth and Mac training throughout. Independent work is a fraction of the remaining time after the initial copy. Excludes cache construction, subsequent edits, setup, verification and synchronization. Capacity gains apply to a queue of independent jobs.</p>',
  );
}
for (const input of networkInputs) input.oninput = networkPlan;
$('loadGeometry').onclick = () => {
  if (!snap) return toast('Select a run first', true);
  const st = snap.status,
    c = snap.config,
    d = st.dataset;
  const missing = [];
  const fill = (id, k, v) => {
    if (v > 0 && Number.isFinite(v)) $(id).value = v;
    else missing.push(k);
  };
  fill('netRows', 'rows', c.batch_size * c.grad_accum_steps);
  fill('netParams', 'parameters', st.suffix?.trainable_params);
  fill('netRank', 'rank', c.lora_rank);
  fill('netTokens', 'input tokens', Math.round(d?.total_tokens / (d?.train_count + d?.val_count)));
  fill('netWidth', 'width', st.hidden_size || st.cache?.binding?.hidden_size);
  fill('netVocab', 'vocabulary', st.vocab_size);
  fill('netSupervised', 'labels', d?.supervised_tokens / (d?.train_count + d?.val_count));
  fill('netStep', 'step time', snap.train_curve.at(-1)?.step_sec);
  $('geometrySource').textContent =
    'From ' +
    snap.name +
    ' · configured rows and last reported step.' +
    (missing.length ? ' Check unchanged inputs for ' + missing.join(', ') + '.' : '');
  networkPlan();
};
function renderCluster() {
  networkPlan();
  const join = 'layerstream node --name worker-1 --workspace ' + shellQuote(workspace);
  $('join').textContent = join;
  const cache = snap?.config?.cache?.cache_dir;
  $('replicaHelp').textContent = cache
    ? [
        'layerstream share-cache ' +
          shellQuote(cache) +
          ' --host producer.local --cert cert.pem --key key.pem --token-file ~/.layerstream-cache',
        'layerstream pull-cache https://producer.local:8790 ~/local-boundaries --token-file ~/.layerstream-cache',
        join + ' --keep-warm 180 --replica ' + shellQuote(cache) + ' ~/local-boundaries',
      ].join('\n\n')
    : 'Select a run with a saved cache path.';
  change('phoneStats', phoneSummary(snap) || 'Phone sharing is off for the selected run.');

  change(
    'nodes',
    '<div class="node-grid">' +
      nodes
        .map((n) => {
          const h = n.hardware,
            active = runs.filter((r) => r.node === n.name && live(r.state)).map((r) => r.name);
          const occupied = n.current || n.queued || active.length;
          return (
            '<div class="panel"><div class="row between"><h2>' +
            esc(n.name) +
            '</h2>' +
            badge(!n.online ? 'offline' : occupied ? 'busy' : 'online') +
            '</div><p>' +
            esc(n.host) +
            ' · ' +
            esc(h.device_name) +
            '</p>' +
            line('Available backends', n.backends.join(' · ')) +
            line(
              'Compute memory free',
              fmt(h.accelerator_free_gb, 1) + ' / ' + fmt(h.accelerator_total_gb, 1) + ' GiB',
            ) +
            meter(h.accelerator_total_gb > 0 ? 1 - h.accelerator_free_gb / h.accelerator_total_gb : 0) +
            line('RAM available', fmt(n.host_free, 1) + ' GiB') +
            line('Disk available', fmt(h.disk_free_gb, 1) + ' GiB') +
            line('Assignment', active.join(', ') || n.current || (n.queued ? 'Queued' : 'Idle')) +
            (n.keep_warm
              ? line('Resident suffix', n.resident ? 'Process active' : 'On demand · ' + n.keep_warm + 's')
              : '') +
            (n.replica ? line('Replica configured', short(n.replica)) : '') +
            line('Last heartbeat', time(n.ts)) +
            '<button data-node="' +
            esc(n.name) +
            '" ' +
            (!n.online || occupied ? 'disabled' : '') +
            '>Configure training</button></div>'
          );
        })
        .join('') +
      '</div>',
  );
}
document.addEventListener('click', (e) => {
  const d = e.target.closest('button')?.dataset;
  if (!d) return;
  const run = selected;
  if (d.action === 'bank') show('Evaluations');
  if (d.action === 'local') window.runLocal(selected);
  if (d.action === 'inspect') inspectExport(e.target.closest('button'));
  if (d.action === 'start') show('Training');
  if (d.action === 'examples') show('Data');
  if (d.action === 'tune') show('Auto-tune');
  if (d.action === 'experiment') show('Experiments');
  if (d.action === 'answers' && snap) {
    $('engine').value = 'builtin';
    engineFields();
    $('generate').value = 'answers';
    show('Evaluations');
    $('evaluate').scrollIntoView({ block: 'center' });
  }
  if (d.action === 'cached' && snap?.config.cache_only && snap.status.state === 'completed') {
    const cfg = snap.config;
    const cache = deepSeekRun(snap) ? snap.run_dir : snap.status.cache?.cache_dir || cfg.cache?.cache_dir;
    if (!cache) return toast('The selected run has no saved cache location.', true);
    populate({
      ...cfg,
      cache_only: false,
      require_cache: true,
      cache: { ...cfg.cache, cache_dir: cache, purge_prefix_shards: false },
    });
    show('Training');
  }
  if (d.dir) {
    selectRun(d.dir);
    window.scrollTo(0, 0);
  }
  if (d.action === 'copy') copy();
  if (d.cache) {
    $('cacheSettings').open = true;
    field('cache.cache_dir').value = d.cache;
    draft = true;
    plan();
    toast('Cache selected');
  }
  if (d.purge)
    modal(
      'Permanently delete shared cache?',
      alertBox(d.purge),
      async () => {
        await api('cache/purge', { cache_dir: d.purge });
        await refreshCaches();
      },
      'Purge cache',
    );
  if (d.node) {
    if (!draft && snap) populate(snap.config);
    field('node').value = d.node;
    draft = true;
    show('Training');
  }
  if (d.warm) {
    const ck = snap?.checkpoints.find((x) => x.step === Number(d.warm));
    if (ck) {
      copy();
      field('warmstart_from').value = ck.path;
      field('warmstart_from').closest('details').open = true;
    }
  }
  if (d.action === 'stop')
    modal(
      'Stop after a safe checkpoint?',
      line('Run', run),
      () => api('stop', { run_dir: run }),
      'Request stop',
    );
  if (d.action === 'resume') {
    const step = snap.checkpoints.at(-1).step,
      node = snap.status.node || 'local';
    modal(
      'Resume from checkpoint?',
      line('Run', run) +
        line('Worker', node) +
        line('Last checkpoint', integer(step)) +
        externalWarning(snap.config) +
        (snap.config.phone_gradient
          ? alertBox('Resuming shares LoRA activations and gradients with paired devices on this worker.')
          : '') +
        '<label>Target total steps<input type="number" required id="target" min="' +
        (step + 1) +
        '" value="' +
        Math.max(step + 1, snap.config.steps) +
        '"></label>',
      () => api('resume', { run_dir: run, steps: Number($('target').value), node }),
      'Resume',
    );
  }
});
(async () => {
  try {
    // A slow hardware probe must not reset navigation or overwrite a draft.
    buildFields();
    show('Dashboard');
    const data = await api('hardware');
    workspace = data.workspace;
    $('models').innerHTML = opts(data.presets.map((p) => [p.model_id, p.key]));
    starterBudget = Math.max(1, Math.floor(Math.min(24, data.hardware.accelerator_total_gb || 24)));
    if (!draft) field('target_memory_gb').value = starterBudget;
    discover(true);
    connect();
  } catch (e) {
    toast(e.message, true);
  }
})();

function externalWarning(c) {
  const nativeNotice = c.native_workspace
    ? alertBox(
        'Native LAN devices can receive private training states, gradients and weights. ' +
          (c.native_verify === false
            ? 'Local verification is disabled.'
            : 'Gradient verification is enabled.'),
      )
    : '';

  const engine = c.eval?.engine;
  return (
    nativeNotice +
    (!engine || engine === 'builtin'
      ? ''
      : alertBox(
          engine === 'custom_cmd'
            ? 'This run executes a shell command on this machine. Check the template and all substituted paths. ' +
                c.eval.custom_command
            : 'This run uses ' +
                engine +
                ' and can send prompts to ' +
                (c.eval.server_url || 'an external process'),
        ))
  );
}
$('useTest').onclick = () => {
  if (snap?.test_path) $('evaluate').elements.dataset.value = snap.test_path;
};
const traced = (s) =>
  s?.val_curve.filter((v) => v.questions?.length === s.bank?.rows.length && v.questions?.length) || [];
const exact = (v) => v.questions.filter((q) => q.exact).length;
function bankSummary(s) {
  const list = traced(s),
    last = list.at(-1);
  if (!last) return '';
  return (
    '<div class="panel row between"><strong>Question bank · ' +
    exact(last) +
    ' of ' +
    last.questions.length +
    ' exact at step ' +
    integer(last.step) +
    '</strong><button data-action="bank">Review questions</button></div>'
  );
}
$('questionScores').addEventListener('click', (e) => {
  const fBtn = e.target.closest('button[data-bank-filter]');
  if (fBtn && snap) {
    bankFilter = fBtn.dataset.bankFilter;
    renderBank(snap);
    return;
  }
  const traceBtn = e.target.closest('button[data-trace-q]');
  if (traceBtn && snap) {
    const qIdx = traceBtn.dataset.traceQ === '' ? null : Number(traceBtn.dataset.traceQ);
    show('Lab');
    window.traceAttribution?.(selected, requestedComparison || '', qIdx);
  }
});
$('bankStep').onchange = () => renderBank(snap);
$('compareRun').onchange = async (e) => {
  const id = e.target.value,
    dir = selected;
  comparison = null;
  requestedComparison = id;
  try {
    if (id) {
      const data = await api('run?run_dir=' + encodeURIComponent(id));
      if (dir !== selected || requestedComparison !== id) return;
      if (!traced(data).length || data.bank.id !== snap.bank.id)
        throw Error('No matching question bank for this run');
      comparison = data;
    }
    renderBank(snap);
  } catch (error) {
    if (dir !== selected || requestedComparison !== id) return;
    requestedComparison = '';
    $('compareRun').value = '';
    renderBank(snap);
    toast(error.message, true);
  }
};
function renderBank(s) {
  const list = traced(s);
  $('bankBox').hidden = !list.length;
  if (!list.length) return;
  const others = runs.filter(
    (r) => r.run_dir !== selected && r.bank_id === s.bank.id && r.model === s.config.model && !live(r.state),
  );
  updateSelect(
    $('compareRun'),
    opts([['', 'Frozen base'], ...others.map((r) => [r.run_dir, r.name])]),
    requestedComparison,
  );
  updateSelect(
    $('bankStep'),
    opts([['', 'Latest'], ...list.filter((v) => v.step > 0).map((v) => [String(v.step), 'Step ' + v.step])]),
  );
  const current = list.find((v) => String(v.step) === $('bankStep').value) || list.at(-1);
  const reference = comparison
    ? traced(comparison).find((v) => v.step === current.step) || traced(comparison).at(-1)
    : list.find((v) => v.step === 0);
  if (!reference) {
    change('questionScores', '<p>No matching baseline recorded.</p>');
    return;
  }
  const left = comparison ? comparison.name + ' · step ' + reference.step : 'Frozen base';
  let summary = '';
  if (comparison) {
    const a = comparison.bank,
      b = s.bank;
    const diff = (x, y) => {
      const counts = new Map();
      for (const id of y) counts.set(id, (counts.get(id) || 0) + 1);
      let n = 0;
      for (const id of x) {
        if (counts.get(id)) counts.set(id, counts.get(id) - 1);
        else n++;
      }
      return n;
    };
    summary =
      '<p>' +
      integer(a.train_count) +
      ' → ' +
      integer(b.train_count) +
      ' training rows' +
      (a.train_ids && b.train_ids
        ? ' · ' + diff(b.train_ids, a.train_ids) + ' added · ' + diff(a.train_ids, b.train_ids) + ' removed'
        : '') +
      '</p>';
    const skip = new Set([
      'data',
      'output_dir',
      'val_data',
      'tracker',
      'save_every_steps',
      'save_total_limit',
      'eval',
    ]);
    const changes = Object.keys(s.config).filter(
      (k) => !skip.has(k) && JSON.stringify(s.config[k]) !== JSON.stringify(comparison.config[k]),
    );
    if (reference.step !== current.step) changes.push('comparison step');
    if (changes.length)
      summary += alertBox('Other differences can affect these scores. Check ' + changes.join(', '));
  }
  const gains = current.questions.filter((q, i) => q.nll < reference.questions[i].nll).length;
  const losses = current.questions.filter((q, i) => q.nll > reference.questions[i].nll).length;
  const canTrace = s.config.objective === 'sft' && ['completed', 'stopped'].includes(s.status.state);
  const items = s.bank.rows.map((r, i) => {
    const a = reference.questions[i],
      b = current.questions[i];
    const outcome =
      a.exact === b.exact
        ? b.exact
          ? 'correct'
          : 'missed'
        : b.exact
          ? 'gained'
          : 'lost';
    const label = {
      correct: 'Still correct',
      missed: 'Still missed',
      gained: 'New match',
      lost: 'Lost match',
    }[outcome];
    const prompt = questionText(r.prompt) || 'Text completion';
    const delta = b.nll - a.nll;
    return { i, r, a, b, outcome, label, prompt, delta };
  });
  const counts = {
    lost: items.filter((x) => x.outcome === 'lost').length,
    missed: items.filter((x) => x.outcome === 'missed' || x.outcome === 'lost').length,
    gained: items.filter((x) => x.outcome === 'gained').length,
    worse: items.filter((x) => x.delta > 0).length,
  };
  summary +=
    '<p><span class="good">' +
    integer(counts.gained) +
    ' new match</span> · <span class="' +
    (counts.lost ? 'bad' : 'muted') +
    '">' +
    integer(counts.lost) +
    ' lost match</span> · <span class="good">' +
    integer(gains) +
    ' lower loss</span> · <span class="warn">' +
    integer(losses) +
    ' higher loss</span></p>';
  const pills = filterBarHtml(
    [
      ['all', 'All', items.length],
      ['lost', 'Lost match', counts.lost],
      ['missed', 'Missed', counts.missed],
      ['gained', 'New match', counts.gained],
      ['worse', 'Higher loss', counts.worse],
    ],
    bankFilter,
    'data-bank-filter',
  );
  const visible = items.filter(
    (x) =>
      bankFilter === 'all' ||
      (bankFilter === 'lost' && x.outcome === 'lost') ||
      (bankFilter === 'missed' && (x.outcome === 'missed' || x.outcome === 'lost')) ||
      (bankFilter === 'gained' && x.outcome === 'gained') ||
      (bankFilter === 'worse' && x.delta > 0),
  );
  const rows = visible.map(({ i, r, a, b, label, prompt, delta }) =>
    tr([
      `<div data-item-key="bank-q-${i}"><details><summary>` +
        (i + 1) +
        '. ' +
        esc(prompt.slice(0, 72)) +
        (prompt.length > 72 ? '…' : '') +
        '</summary><pre>' +
        esc(r.prompt) +
        '</pre><p>Reference</p><pre>' +
        esc(r.answer) +
        '</pre></details></div>',
      '<span class="' + (b.exact ? 'good' : a.exact ? 'bad' : 'muted') + '">' + label + '</span>',
      fmt(a.nll, 3),
      fmt(b.nll, 3),
      '<span class="' +
        (delta > 0 ? 'bad' : delta < 0 ? 'good' : 'muted') +
        '">' +
        (delta > 0 ? '+' : '') +
        fmt(delta, 3) +
        '</span>',
      canTrace ? `<button type="button" data-trace-q="${i}">Attribution</button>` : '—',
    ]),
  );
  if (s.bank.rows.some((r) => r.overlap) || comparison?.bank.rows.some((r) => r.overlap))
    summary += alertBox(
      'Some questions also appear in training. Use separate examples to assess generalization.',
    );
  change(
    'questionScores',
    '<div class="row between"><p>' +
      esc(left) +
      ' → ' +
      esc(s.name) +
      ' · step ' +
      integer(current.step) +
      '</p>' +
      (canTrace ? '<button type="button" data-trace-q="">Trace in Attribution</button>' : '') +
      '</div><h2>' +
      exact(reference) +
      ' → ' +
      exact(current) +
      ' exact matches out of ' +
      items.length +
      '</h2>' +
      summary +
      pills +
      '<p>Lower loss means the reference answer became more likely. An exact match requires every next token, including the ending, to match. Expand a question to see its reference.</p>' +
      (rows.length
        ? table(['Question', 'Result', 'Prior loss', 'Now', 'Change', 'Diagnose'], rows)
        : '<p class="muted">No questions match this filter.</p>') +
      '<p>Tracks up to 32 validation questions. Use New evaluation below to generate free-form answers. Compare runs with identical questions and settings to isolate data changes.</p>',
  );
}

let examples = [],
  offset = 0,
  focusedRow = -1,
  revision = 0,
  reviewed,
  edited = false;
const inputs = {
  name: 'dsName',
  model: 'dsModel',
  objective: 'dsObjective',
  limit: 'dsLimit',
  seed: 'dsSeed',
  val: 'dsVal',
  test: 'dsTest',
  notes: 'notes',
};
function datasetDraft() {
  return {
    ...Object.fromEntries(Object.entries(inputs).map(([key, id]) => [key, $(id).value])),
    rows: examples,
  };
}
function editedData() {
  revision++;
  reviewed = null;
  focusedRow = -1;
  edited = true;
  $('audit').textContent = '';
  $('saveData').disabled = true;
  drawExamples();
}
function drawExamples() {
  const q = $('rowSearch').value.trim().toLowerCase();
  const hits = examples
    .map((r, i) => i)
    .filter((i) => !q || JSON.stringify(examples[i]).toLowerCase().includes(q));
  if (offset < 0 || offset >= hits.length) offset = 0;
  $('numRows').textContent = integer(hits.length) + ' examples';
  const tags = new Map();
  // datasets.py emits 1-indexed row numbers in reviewed.bank, reviewed.test, and reviewed.issues[].row.
  for (const k of ['test', 'bank']) {
    for (const rowNum of reviewed?.[k] || []) tags.set(rowNum - 1, k);
  }
  for (const x of reviewed?.issues || []) tags.set(x.row - 1, 'review');
  $('rowList').innerHTML =
    hits
      .slice(offset, offset + 8)
      .map((i) => {
        const r = examples[i] || {},
          preview =
            r.messages?.find?.((m) => m?.role === 'user')?.content ||
            r.prompt ||
            r.instruction ||
            r.text ||
            r.question ||
            r.input ||
            JSON.stringify(r);
        const rawTag = tags.get(i) || (reviewed?.counts ? 'train' : r.split || 'draft');
        const normalizedTag = rawTag === 'val' ? 'bank' : rawTag;
        return (
          '<button data-index="' +
          i +
          '" class="' +
          (focusedRow === i ? 'row-focus' : '') +
          '"><span class="muted">' +
          (i + 1) +
          '</span> &nbsp; <span class="split-tag ' +
          esc(normalizedTag) +
          '">' +
          esc(rawTag) +
          '</span> &nbsp; ' +
          esc(String(preview).slice(0, 150)) +
          '</button>'
        );
      })
      .join('') ||
    '<p>' +
      (examples.length
        ? 'No matching rows'
        : 'Add examples here or import a dataset. Start with at least three independent prompts.') +
      '</p>';
  $('paging').hidden = hits.length <= 8;
  $('prevRows').disabled = offset <= 0;
  $('nextRows').disabled = offset + 8 >= hits.length;
  $('rowPage').textContent = offset + 1 + '–' + Math.min(hits.length, offset + 8) + ' of ' + hits.length;
}
window.focusDataRow = (i) => {
  focusedRow = i;
  offset = Math.max(0, Math.floor(i / 8) * 8);
  drawExamples();
  $('rowList').querySelector(`button[data-index="${i}"]`)?.focus();
};
$('rowSearch').oninput = () => {
  offset = 0;
  drawExamples();
};
$('prevRows').onclick = () => {
  offset = Math.max(0, offset - 8);
  drawExamples();
};
$('nextRows').onclick = () => {
  offset += 8;
  drawExamples();
};
for (const id of Object.values(inputs)) $(id).oninput = editedData;
function formatExample() {
  const kind = $('dsFormat').value;
  $('askLabel').hidden = kind === 'text';
  $('rejectedLabel').hidden = kind !== 'dpo';
  $('targetLabel').textContent =
    kind === 'text' ? 'Text' : kind === 'dpo' ? 'Preferred reply' : 'Ideal reply';
}
$('dsFormat').onchange = () => {
  if ($('dsFormat').value === 'dpo') $('dsObjective').value = 'dpo';
  else if ($('dsObjective').value === 'dpo') $('dsObjective').value = 'sft';
  formatExample();
  editedData();
};
$('dsObjective').onchange = () => {
  $('dsFormat').value = $('dsObjective').value === 'dpo' ? 'dpo' : 'chat';
  formatExample();
};
$('appendExample').onclick = () => {
  const prompt = $('ask').value,
    completion = $('reply').value,
    kind = $('dsFormat').value;
  if (
    !completion.trim() ||
    (kind !== 'text' && !prompt.trim()) ||
    (kind === 'dpo' && !$('rejected').value.trim())
  )
    return toast('Complete all example fields first', true);
  const item = {
    pair: { prompt, completion },
    chat: {
      messages: [
        { role: 'user', content: prompt },
        { role: 'assistant', content: completion },
      ],
    },
    dpo: { prompt, chosen: completion, rejected: $('rejected').value },
    instruction: { instruction: prompt, output: completion },
    text: { text: completion },
  }[kind];
  if ($('dsPurpose').value) item.split = $('dsPurpose').value;
  examples.push(item);
  for (const id of ['ask', 'reply', 'rejected', 'rowSearch']) $(id).value = '';
  offset = Math.floor((examples.length - 1) / 8) * 8;
  editedData();
  $('askLabel').hidden ? $('reply').focus() : $('ask').focus();
};
function editRow(i) {
  const r = examples[i];
  const chat = r?.messages,
    simple = chat?.length === 2 && chat[0]?.role === 'user' && chat[1]?.role === 'assistant';
  const pair = typeof r?.prompt === 'string' && typeof r?.completion === 'string';
  const pretty = simple || pair;
  const html = pretty
    ? '<label>Question<textarea id="editQuestion" rows="4">' +
      esc(simple ? chat[0].content : r.prompt) +
      '</textarea></label><label>Ideal reply<textarea id="editAnswer" rows="5">' +
      esc(simple ? chat[1].content : r.completion) +
      '</textarea></label>'
    : '<label>Record · JSON<textarea id="editRecord" rows="12" spellcheck="false">' +
      esc(JSON.stringify(r, null, 2)) +
      '</textarea></label>';
  modal(
    'Example ' + (i + 1),
    html + '<label class="check"><input type="checkbox" id="exclude">Remove this row from the draft</label>',
    () => {
      if ($('exclude').checked) examples.splice(i, 1);
      else if (simple) {
        chat[0].content = $('editQuestion').value;
        chat[1].content = $('editAnswer').value;
      } else if (pair) {
        r.prompt = $('editQuestion').value;
        r.completion = $('editAnswer').value;
      } else examples[i] = JSON.parse($('editRecord').value);
      editedData();
    },
    'Apply',
  );
}
$('rowList').onclick = (e) => {
  const b = e.target.closest('button');
  if (b) editRow(Number(b.dataset.index));
};
$('importData').onclick = async () => {
  try {
    const ticket = revision;
    const r = await api('datasets/import', { path: $('source').value.trim() });
    if (ticket !== revision) throw Error('Draft changed while importing. Import again.');
    examples = examples.concat(r.rows);
    $('source').value = '';
    $('rowSearch').value = '';
    editedData();
    toast(integer(r.rows.length) + ' examples imported');
  } catch (e) {
    toast(e.message, true);
  }
};
function resetData(rows = [], info = {}) {
  const defaults = {
    name: 'my-examples',
    model: field('model').value || snap?.config.model || starterModel || '',
    limit: Number(field('max_seq_len').value) || snap?.config.max_seq_len || 512,
    objective: 'sft',
    seed: 42,
    val: 10,
    test: 10,
    notes: '',
  };
  const values = { ...defaults, ...info, ...info.recipe };
  for (const [k, id] of Object.entries(inputs)) $(id).value = values[k] ?? '';
  for (const id of ['ask', 'reply', 'rejected', 'source', 'rowSearch', 'dsPurpose']) $(id).value = '';
  $('dsObjective').onchange();
  examples = rows;
  offset = 0;
  focusedRow = -1;
  editedData();
  edited = false;
}
function replaceDraft(fn) {
  if (edited && examples.length)
    modal(
      'Replace the current draft?',
      '<p>Unsaved edits will be discarded. Saved versions remain available.</p>',
      fn,
      'Replace',
    );
  else
    Promise.resolve()
      .then(fn)
      .catch((e) => toast(e.message, true));
}
$('freshDraft').onclick = () => replaceDraft(() => resetData());
$('practiceDraft').onclick = () =>
  replaceDraft(async () => {
    const skill = $('practiceSkill').value;
    const ticket = revision;
    const { rows } = await api('datasets/practice', { skill });
    if (ticket !== revision) throw Error('Draft changed. Load the sample again.');
    resetData(rows, { name: 'practice-' + skill, model: field('model').value || $('dsModel').value || starterModel });
    edited = true;
    $('audit').textContent = 'Review the sample, then check the data to save a version for training.';
  });
async function versions() {
  try {
    const v = await api('datasets');
    change(
      'versions',
      v.length
        ? table(
            ['Dataset', 'Version', 'Train / Bank / Test', 'Changes', ''],
            v.map((x) =>
              tr([
                esc(x.name),
                '<span title="' +
                  esc(x.version) +
                  '">' +
                  esc(x.version.slice(0, 7)) +
                  '</span> · ' +
                  date(x.created),
                [x.counts.train, x.counts.val, x.counts.test].map(integer).join(' / '),
                '<div class="break">' + esc(x.notes) + '</div>',
                '<button data-open="' +
                  esc(x.version) +
                  '">Edit copy</button> <button data-train="' +
                  esc(x.version) +
                  '">Train</button>' +
                  (x.objective === 'sft' ? ' <button data-tune-version="' + esc(x.version) + '">Auto-tune</button>' : ''),
              ]),
            ),
          )
        : '<p>Save a checked dataset to reuse it in training.</p>',
    );
  } catch (e) {
    toast(e.message, true);
  }
}
let dataReady = false;
function loadDataPage() {
  if (!dataReady) {
    resetData();
    dataReady = true;
  }
  versions();
}
$('versionsBtn').onclick = versions;
$('versions').onclick = async (e) => {
  const d = e.target.closest('button')?.dataset;
  if (!d) return;
  if (d.tuneVersion) return window.tuneVersion(d.tuneVersion);
  const get = () => api('datasets/open', { version: d.open || d.train });
  if (d.open)
    return replaceDraft(async () => {
      const r = await get();
      resetData(r.rows, r.info);
      await checkData();
    });
  try {
    const { info } = await get();
    if (!draft && snap && snap.config.model === info.model) populate(snap.config);
    if (info.model) field('model').value = info.model;
    field('data').value = info.paths.train;
    field('val_data').value = info.paths.val;
    field('objective').value = info.objective;
    field('mode').value = 'train';
    field('seed').value = info.recipe.seed;
    field('max_seq_len').value = info.limit;
    field('output_dir').value = newName();
    field('cache.cache_dir').value = '';
    field('warmstart_from').value = '';
    draft = true;
    $('previewBox').textContent =
      info.name + ' · ' + info.version.slice(0, 7) + ' · ' + info.counts.val + ' validation rows';
    show('Training');
  } catch (err) {
    toast(err.message, true);
  }
};
async function checkData() {
  const ticket = revision;
  $('audit').textContent = 'Checking examples…';
  $('saveData').disabled = true;
  try {
    const a = await api('datasets/review', datasetDraft());
    if (ticket !== revision) return;
    reviewed = a;
    if ((a.approximate || a.overlong > 0) && $('dsSplitSettings')) $('dsSplitSettings').open = true;
    drawExamples();
    $('audit').innerHTML =
      (a.approximate
        ? alertBox('Using byte estimates. Choose the local model for accurate token counts.')
        : '') +
      (a.counts
        ? line('Training rows', integer(a.counts.train)) +
          line('Question bank', integer(a.counts.val)) +
          line('Final test', integer(a.counts.test))
        : a.groups < 3
          ? alertBox(
              'At least three independent groups are needed. Read the issues below or add more examples.',
            )
          : '') +
      line('Longest example', integer(a.longest) + ' tokens') +
      line('Supervised targets', integer(a.targets) + ' / ' + integer(a.tokens) + ' tokens') +
      (a.duplicates.length
        ? '<button id="dedupe">Remove ' + integer(a.duplicates.length) + ' duplicate rows</button>'
        : '') +
      (a.issue_count
        ? '<p class="warn">' +
          integer(a.issue_count) +
          ' issues · select a row to edit</p>' +
          a.issues
            .map(
              (x) => '<button data-fix="' + x.row + '">Row ' + x.row + ' · ' + esc(x.message) + '</button>',
            )
            .join('')
        : '') +
      a.previews
        .map(
          (x) =>
            '<details><summary>Row ' +
            integer(x.row) +
            ' · ' +
            integer(x.length) +
            ' tokens</summary><p>Context</p><pre>' +
            esc(x.context || '(empty)') +
            '</pre><p>Supervised text</p>' +
            x.targets.map((t) => '<pre class="good">' + esc(t) + '</pre>').join('') +
            '</details>',
        )
        .join('');
    $('saveData').disabled = !a.counts;
    if ($('dedupe'))
      $('dedupe').onclick = () => {
        const ids = new Set(a.duplicates);
        examples = examples.filter((_, i) => !ids.has(i));
        editedData();
        checkData();
      };
  } catch (e) {
    if (ticket === revision) $('audit').textContent = e.message;
  }
}
$('audit').onclick = (e) => {
  if (e.target.dataset.fix) editRow(Number(e.target.dataset.fix) - 1);
};
$('reviewData').onclick = checkData;
$('saveData').onclick = async () => {
  const ticket = revision;
  try {
    const info = await api('datasets/save', datasetDraft());
    if (ticket === revision) edited = false;
    toast('Saved ' + info.name + ' · ' + info.version.slice(0, 7));
    await versions();
    $('versions').scrollIntoView({ block: 'center' });
  } catch (e) {
    toast(e.message, true);
  }
};
