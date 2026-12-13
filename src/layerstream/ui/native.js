'use strict';
(() => {
  const call = (action, data = {}) => api('native_service/' + action, data);
  const root = $('native');
  const field = (k) => $('nv' + k);
  let timer,
    pairingVersion = 0,
    loaded = false;
  const gib = (x) => fmt(x / 1073741824, 2) + ' GiB';
  const userList = (id) =>
    field(id)
      .value.split(',')
      .map((x) => x.trim())
      .filter(Boolean);
  const action = (label, key, id) =>
    '<button data-native="' + key + '" data-key="' + esc(id) + '">' + esc(label) + '</button>';
  const controls = () => {
    root.innerHTML =
      '<div class="row between"><h2>Native workers</h2><button id="nvRefresh">Refresh</button></div><p>Paired devices pull work over HTTPS. For internet workers choose whole trials so a slow connection won’t hold up each step.</p>' +
      '<div id="nvService"></div><div id="nvWorkers"></div>' +
      '<details id="nvJoin"><summary>Pair a device</summary><p>Start the separate worker service on your coordinator. Use a hostname and certificate trusted by the client. Keep Studio local.</p><pre>layerstream native-hub --host trainer.local --cert cert.pem --key key.pem</pre>' +
      '<div class="fields"><label>Service URL<input type="url" id="nvUrl" placeholder="https://trainer.local:8794"></label><label>Worker name<input id="nvName" placeholder="studio-mac"></label>' +
      '<label>Connection<select id="nvPool"><option value="lan">Local network</option><option value="wan">Internet</option></select></label>' +
      '<label>Allowed work<select id="nvKinds"><option value="head,lora">Head and LoRA gradients</option><option value="trial">Whole cached trials</option><option value="head,lora,trial">Both</option></select></label>' +
      '<label>Allowed models · aliases, comma separated<input id="nvModels" placeholder="Required for trials"></label></div>' +
      '<p>Only pair trusted devices. Gradient jobs can share activations, adapter weights and the decoded head. An empty alias list allows every model for gradient jobs.</p><button id="nvPair">Create pairing</button>' +
      '<div id="nvSecret" hidden><p>Paste this credential into the worker or scan the QR if shown. Keep it private.</p><canvas id="nvQR" hidden></canvas><textarea id="nvToken" readonly></textarea><button id="nvHide">Hide credential</button></div></details>' +
      '<details><summary>Send a trial or evaluation</summary><p id="nvTaskInfo"></p>' +
      '<div class="fields"><label>Task<select id="nvTask"><option value="train">Train and score</option><option value="eval">Score final adapter</option></select></label><label>Template run<select id="nvRun"></select></label><label>Model alias<input id="nvAlias" placeholder="e.g. qwen4"></label>' +
      '<label>Backend<select id="nvBackend"><option value="mlx">MLX</option><option value="cuda">CUDA</option></select></label>' +
      '<label>Required memory · GiB<input id="nvMemory" type="number" value="16" min="1"></label><label>Pool<select id="nvLocation"><option value="lan">Local only</option><option value="wan">Internet only</option><option value="any">Either</option></select></label>' +
      '<label>Worker name<input id="nvWorker" placeholder="Automatic"></label><label>Updates<input id="nvSteps" type="number" min="1" max="128" value="4"></label><label>Rank<input id="nvRank" type="number" min="1" placeholder="From template"></label><label>LoRA targets<input id="nvTargets" placeholder="Use template targets"></label></div>' +
      '<label class="check"><input id="nvWeights" type="checkbox"> Send required weight shards to opted-in workers</label><button id="nvSend">Review trial</button></details>' +
      '<div id="nvJobs"></div><div id="nvDetail"></div>';
    field('Pool').onchange = () =>
      (field('Kinds').value = field('Pool').value === 'wan' ? 'trial' : 'head,lora');
    field('Hide').onclick = hide;
    field('Join').ontoggle = () => {
      if (!field('Join').open) hide();
    };
    field('Refresh').onclick = () => refresh(true);
    field('Pair').onclick = async () => {
      field('Pair').disabled = true;
      try {
        hide();
        const version = pairingVersion;
        const data = await call('pair', {
          name: field('Name').value.trim(),
          url: field('Url').value.trim(),
          pool: field('Pool').value,
          kinds: userList('Kinds'),
          models: userList('Models'),
          qr: true,
        });
        if (version !== pairingVersion || !field('Join').open || page !== 'Cluster') {
          refresh();
          toast('Pairing created with credentials hidden. Revoke the worker before pairing again.');
          return;
        }
        field('Token').value = JSON.stringify(data.pairing);
        field('Secret').hidden = false;
        if (data.qr) {
          const canvas = field('QR');
          canvas.width = canvas.height = data.qr.length * 4;
          const ctx = canvas.getContext('2d');
          data.qr.forEach((row, i) =>
            row.forEach((dot, j) => {
              ctx.fillStyle = dot ? '#000' : '#fff';
              ctx.fillRect(j * 4, i * 4, 4, 4);
            }),
          );
          canvas.hidden = false;
        }
        refresh(true);
      } catch (e) {
        toast(e.message, true);
      } finally {
        field('Pair').disabled = false;
      }
    };
    field('Task').onchange = () => {
      const evaluating = field('Task').value === 'eval';
      field('TaskInfo').textContent = evaluating
        ? 'Score the final adapter and the frozen base on cached validation questions. No training rows are sent.'
        : 'Train a fresh adapter from the selected run’s cache. One row per update. Results stay separate from the source run.';
      field('Send').textContent = evaluating ? 'Review evaluation' : 'Review trial';
      for (const k of ['Steps', 'Targets', 'Rank']) field(k).parentElement.hidden = evaluating;
    };
    field('Task').onchange();
    field('Send').onclick = () => {
      const evaluating = field('Task').value === 'eval';
      const body = {
        run_dir: field('Run').value,
        model: field('Alias').value.trim(),
        backend: field('Backend').value,
        memory_gb: Number(field('Memory').value),
        pool: field('Location').value,
        worker: field('Worker').value.trim(),
        evaluate_only: evaluating,
        steps: evaluating ? null : Number(field('Steps').value),
        lora_rank: !evaluating && field('Rank').value ? Number(field('Rank').value) : null,
        targets: evaluating ? '' : field('Targets').value.trim(),
        include_weights: field('Weights').checked,
      };
      if (!body.model || !body.run_dir) return toast('Choose a template and a model alias', true);
      modal(
        evaluating ? 'Share a validation evaluation?' : 'Share a training trial?',
        line('Template', short(body.run_dir)) +
          line('Recipient', body.worker || body.pool + ' · any eligible worker') +
          line('Model', body.model) +
          (evaluating ? '' : line('Steps', body.steps)) +
          alertBox(
            (evaluating
              ? 'Shares final adapter and private validation rows, answers and cached states.'
              : 'Shares private examples, validation answers and cached states.') +
              (body.include_weights
                ? ' Also sends weight shards, which can be many GiB.'
                : ' The worker needs matching local weights.'),
          ),
        async () => {
          await call('trial', body);
          await refresh(true);
        },
        evaluating ? 'Queue evaluation' : 'Queue trial',
      );
    };
    root.onclick = async (e) => {
      const button = e.target.closest('button[data-native]');
      if (!button) return;
      const { native: op, key } = button.dataset;
      if (op === 'inspect') {
        try {
          const r = await call('inspect', { id: key });
          field('Detail').innerHTML =
            '<h3>Job details</h3>' +
            line('Model', r.job.model) +
            line('Worker', r.worker || 'Waiting') +
            (Array.isArray(r.report?.questions)
              ? table(
                  ['Question', 'Base loss', 'Tuned loss', 'Exact'],
                  r.report.questions.map((q, i) =>
                    tr([
                      esc(q.id?.slice(0, 10) || String(i + 1)),
                      fmt(q.base_nll, 5),
                      fmt(q.tuned_nll ?? q.nll, 5),
                      (q.tuned_exact ?? q.exact) ? 'Yes' : 'No',
                    ]),
                  ),
                )
              : '') +
            '<details><summary>Request and result files</summary><pre>' +
            esc(JSON.stringify(r, null, 2)) +
            '</pre></details><button id="nvClose">Close</button>';
          field('Close').onclick = () => field('Detail').replaceChildren();
        } catch (err) {
          toast(err.message, true);
        }
        return;
      }
      modal(op === 'revoke' ? 'Revoke this worker?' : 'Cancel this job?', line('Selected', key), async () => {
        await call(op, op === 'revoke' ? { name: key } : { id: key });
        hide();
        await refresh(true);
      });
    };
  };
  function hide() {
    pairingVersion++;
    field('Token').value = '';
    field('QR').width = 0;
    field('QR').hidden = field('Secret').hidden = true;
  }
  async function refresh(manual = false) {
    clearTimeout(timer);
    if (page !== 'Cluster') return;
    const old = field('Run').value;
    const list = runs
      .filter((r) => ['completed', 'stopped'].includes(r.state))
      .map((r) => [r.run_dir, r.name]);
    change('nvRun', opts(list));
    if (list.some((x) => x[0] === (old || selected))) field('Run').value = old || selected;
    try {
      const data = await call('status');
      change(
        'nvService',
        data.service
          ? line('Worker service', (data.service.tls ? 'HTTPS' : 'Loopback') + ' · port ' + data.service.port)
          : '<p>Worker service offline. Expand <strong>Pair a device</strong> for the start command. Queued jobs wait for the service.</p>',
      );
      change(
        'nvWorkers',
        data.workers.length
          ? table(
              ['Device', 'Connection', 'Allowed', 'Available memory', 'Cached files', ''],
              data.workers.map((p) =>
                tr([
                  esc(p.name) + ' ' + badge(p.online ? 'online' : 'offline'),
                  esc([p.pool, p.caps.backend].filter(Boolean).join(' · ')),
                  esc(p.kinds.join(', ')),
                  p.online ? gib(p.caps.memory_bytes) : '—',
                  integer(p.cached),
                  action('Revoke', 'revoke', p.name),
                ]),
              ),
            )
          : '<p>No native devices paired yet.</p>',
      );
      change(
        'nvJobs',
        data.jobs.length
          ? '<h3>Recent work</h3>' +
              table(
                ['Job', 'Worker', 'State', 'Inputs', 'Loss', ''],
                data.jobs
                  .slice(0, 12)
                  .map((j) =>
                    tr([
                      esc(j.kind + ' · ' + j.model),
                      esc(j.worker || j.pool),
                      badge(j.state) +
                        (j.placement ? '<br>' + esc(j.placement) : '') +
                        (j.error ? '<br>' + esc(j.error) : ''),
                      gib(j.inputs_bytes),
                      fmt(j.metrics.tuned_nll ?? j.metrics.loss, 5),
                      action('View', 'inspect', j.id) +
                        (['queued', 'running'].includes(j.state) ? action('Cancel', 'cancel', j.id) : ''),
                    ]),
                  ),
              )
          : '',
      );
    } catch (e) {
      if (manual) toast(e.message, true);
    }
    clearTimeout(timer);
    if (page === 'Cluster') timer = setTimeout(refresh, 5000);
  }
  window.nativePage = (active) => {
    clearTimeout(timer);
    if (!active) {
      if (loaded) hide();
      return;
    }
    if (!loaded) {
      controls();
      loaded = true;
    }
    refresh(true);
  };
})();
