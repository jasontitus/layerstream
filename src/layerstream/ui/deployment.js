'use strict';
(() => {
  const call = (action, body = {}) => api('deployment/' + action, body);
  let refreshTimer;
  window.showDeployment = () => {
    clearTimeout(refreshTimer);
    const root = $('deployment');
    if (!root) return;
    root.innerHTML =
      '<summary>Serve on this computer</summary><p>One local process at a time. Switching releases the old model first. Studio checks the runner’s flags and adapter format. Confirm the loaded weights independently.</p>' +
      '<div class="fields"><label>From run<select id="dpRun">' +
      opts(runs.filter((r) => ['completed', 'stopped'].includes(r.state)).map((r) => [r.run_dir, r.name])) +
      '</select></label>' +
      '<label>Runner<select id="dpRunner">' +
      opts(['sushi', 'mlx-serve', 'mlx_lm', 'llamacpp']) +
      '</select></label>' +
      '<label>Weights<select id="dpSource">' +
      opts([
        ['final', 'Final export'],
        ['active', 'Active registry release'],
        ['base', 'Frozen base only'],
      ]) +
      '</select></label></div>' +
      '<div id="dpGG" hidden><p>Choose the corresponding converted GGUF files. You must verify the conversion and checkpoint match.</p><label>Model GGUF<input id="dpModel"></label><label>Adapter GGUF<input id="dpAdapter"></label><label><input type="checkbox" id="dpLazy"> Read supported GGUF rows from disk on demand (mmap)</label><label>MoE expert cache · MiB<input id="dpMoE" type="number" min="0" placeholder="Off"></label><p>A positive size puts experts on the host and caches selected experts on the GPU. This uses shared RAM on a Mac. Direct SSD reads depend on the runner and available memory.</p></div>' +
      '<details><summary>Server settings</summary><div class="fields"><label>Port<input id="dpPort" type="number" value="12345"></label><label>Context · except MLX-LM<input type="number" id="dpCtx" value="2048"></label><label>Sushi memory budget · GiB<input id="dpMem" type="number" placeholder="Auto"></label><label>Legacy Sushi weights only · GiB<input id="dpLegacy" type="number" placeholder="Older builds only"></label></div></details>' +
      '<p id="dpNote"></p><div class="row"><button id="dpPreview">Review launch</button><button id="dpRefresh">Refresh</button></div><div id="dpState"></div>';
    const state = $('dpState'),
      runner = $('dpRunner');
    function note() {
      $('dpGG').hidden = runner.value !== 'llamacpp';
      $('dpLegacy').disabled = $('dpMem').disabled = runner.value !== 'sushi';
      $('dpCtx').disabled = runner.value === 'mlx_lm';
      $('dpNote').textContent =
        runner.value === 'sushi'
          ? 'Sushi needs a compatible Qwen4 or DeepSeek --lora export and a build advertising --lora. Older builds may only support loop adapters.'
          : 'Runner-specific adapter support varies. For STQ weights use a compatible native runner.';
    }
    runner.onchange = note;
    note();
    if ([...$('dpRun').options].some((o) => o.value === selected)) $('dpRun').value = selected;
    async function refresh() {
      clearTimeout(refreshTimer);
      if (!root.open || !state.isConnected) return;
      try {
        const current = await call('status');
        if (!state.isConnected) return;
        const busy = ['starting', 'serving'].includes(current.state);
        $('dpPreview').textContent = busy ? 'Review switch' : 'Review launch';
        state.innerHTML =
          line('Managed server', current.state) +
          (current.command ? '<pre>' + esc(current.command) + '</pre>' : '') +
          (current.tail ? '<pre>' + esc(current.tail) + '</pre>' : '') +
          (current.models && !current.alias
            ? '<label>Served model<select id="dpID">' +
              opts(current.models) +
              '</select></label><button id="dpUse">Use in Evaluations</button>'
            : '') +
          (busy ? '<button class="danger" id="dpStop">Stop managed server</button>' : '');
        if (busy)
          $('dpStop').onclick = async () => {
            try {
              await call('stop', { id: current.id });
              await refresh();
            } catch (e) {
              toast(e.message, true);
            }
          };
        if (current.models && !current.alias)
          $('dpUse').onclick = () => {
            const id = $('dpID').value;
            selectRun(current.run_dir);
            show('Evaluations');
            $('engine').value = current.runner;
            engineFields();
            if (snap) renderEval(snap);
            $('evaluate').elements.extra.value = 'http://127.0.0.1:' + current.port + '/v1';
            $('evaluate').elements.server_model.value = id;
          };
        if (current.state === 'starting') refreshTimer = setTimeout(refresh, 3000);
      } catch (e) {
        toast(e.message, true);
      }
    }
    $('dpPreview').onclick = async () => {
      const args = {
        run_dir: $('dpRun').value,
        source: $('dpSource').value,
        runner: runner.value,
        port: Number($('dpPort').value),
        context: Number($('dpCtx').value),
        legacy: runner.value === 'sushi' ? Number($('dpLegacy').value) : 0,
        memory: runner.value === 'sushi' ? Number($('dpMem').value) : 0,
        moe_mib: runner.value === 'llamacpp' ? Number($('dpMoE').value) : 0,
        lazy: runner.value === 'llamacpp' && $('dpLazy').checked,
        gguf: $('dpModel').value,
        gguf_adapter: $('dpAdapter').value,
      };
      try {
        const p = await call('preview', args);
        modal(
          p.replace ? 'Replace the managed server?' : 'Start local runner?',
          (p.replace
            ? alertBox(
                'This stops the current managed process and interrupts its requests. If the new server fails, start the previous release again.',
              )
            : '') +
            '<pre>' +
            esc(p.command) +
            '</pre>' +
            alertBox(
              'Loading weights may use most of this computer’s memory and SSD. The server accepts local requests.',
            ),
          async () => {
            await call('start', { ...args, fingerprint: p.fingerprint, replace: p.replace });
            await refresh();
          },
          'Start server',
        );
      } catch (e) {
        toast(e.message, true);
      }
    };
    root.ontoggle = refresh;
    $('dpRefresh').onclick = refresh;
  };
})();

(() => {
  const panel = $('localServing');
  if (!panel) return;
  const select = $('localChoice'), start = $('localStart'), stop = $('localStop');
  const call = (action, body = {}) => api('deployment/' + action, body);
  let choices = [], timer, current = {}, pending = false;

  function controls() {
    const choice = choices.find((x) => x.path === select.value);
    const active = ['starting', 'serving'].includes(current.state);
    start.disabled = pending || active || !choice;
    select.disabled = $('localPort').disabled = pending || active;
    stop.hidden = !active;
    stop.disabled = $('localRefresh').disabled = pending;
    start.textContent = choice?.decision === 'keep_stock' ? 'Preview adapter' : 'Run locally';
    const notes = {
      keep_stock: 'The adapter missed its test target. Keep stock for normal use.',
      meets_target: 'The selected adapter met the test target.',
      development_only: 'Selected on development answers only.',
    };
    $('localHint').textContent = active ? '' : choice
      ? choice.model + ' · ' + (notes[choice.decision] || 'Check the tuned answers before relying on this run.')
      : 'Complete a supported LoRA run or search to use it here.';
  }

  function renderLocal(value) {
    clearTimeout(timer);
    if (current.id !== value.id) $('localAnswer').textContent = '';
    current = value;
    $('localTry').hidden = !(value.state === 'serving' && value.alias);
    controls();
    const active = ['starting', 'serving'].includes(value.state);
    const state = $('localStatus');
    state.innerHTML = value.state === 'idle' ? '' : line('Managed server', value.state);
    if (active && value.alias) {
      state.innerHTML += line('Model', value.alias);
      if (value.state === 'serving') {
        state.innerHTML += line('API', 'http://127.0.0.1:' + value.port + '/v1') +
          '<p>Use this model ID in a local chat client. For text chat in OMP, run</p><pre>' +
          esc(shellQuote(value.bundle + '/Open OMP.command')) + '</pre>';
      }
    } else if (value.tail) state.innerHTML += '<pre>' + esc(value.tail) + '</pre>';
    if (panel.open && active) timer = setTimeout(() => update('status'), value.state === 'starting' ? 2000 : 10000);
  }

  async function update(action, path) {
    if (pending) return;
    clearTimeout(timer);
    pending = true;
    controls();
    try {
      if (action === 'choices' || path) {
        const result = await call('choices');
        choices = result.choices;
        const selectedPath = path || result.deployment.run_dir || select.value;
        select.innerHTML = opts(choices.map((x) => [x.path, x.name]));
        if (choices.some((x) => x.path === selectedPath)) select.value = selectedPath;
        else if (path) throw Error('This adapter is unavailable. Check its original weights and export.');
        renderLocal(result.deployment);
      }
      if (action === 'local') {
        renderLocal(await call('local', { run_dir: select.value, port: Number($('localPort').value) }));
      } else if (action !== 'choices') renderLocal(await call(action, { id: current.id }));
    } catch (e) {
      toast(e.message, true);
    } finally {
      pending = false;
      controls();
    }
  }
  window.runLocal = (path) => {
    show('Dashboard');
    panel.open = true;
    panel.scrollIntoView();
    update('local', path);
  };
  panel.ontoggle = () => panel.open ? update('choices') : clearTimeout(timer);
  select.onchange = controls;
  $('localAsk').onclick = async () => {
    const id = current.id;
    const reply = $('localAnswer');
    reply.textContent = 'Generating…';
    $('localAsk').disabled = true;
    clearTimeout(timer);
    try {
      const result = await call('ask', { id, prompt: $('localPrompt').value });
      if (current.id === id) reply.textContent = (result.answer || 'No text returned.') + (result.capped ? '\nReached the 128-token preview limit.' : '');
    } catch (e) {
      if (current.id === id) reply.textContent = e.message;
    } finally {
      $('localAsk').disabled = false;
      if (panel.open && current.id === id) update('status');
    }
  };
  $('localRefresh').onclick = () => update('choices');
  start.onclick = () => update('local');
  stop.onclick = () => update('stop');
})();
