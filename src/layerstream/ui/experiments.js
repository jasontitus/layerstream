'use strict';

// All launch requests repeat the exact fingerprinted preview input. A settings
// change, different cache index or modified draw invalidates the preview.
(() => {
  const post = (action, body = {}) => api('experiments/' + action, body);
  const input = (id, label, value, min = 1, max = 10000) =>
    '<label>' +
    esc(label) +
    '<input id="xp-' +
    id +
    '" type="number" required min="' +
    min +
    '" max="' +
    max +
    '" value="' +
    value +
    '"></label>';
  const xp = (key) => $('xp-' + key);
  let plan,
    timer,
    revision = 0,
    template,
    answerReport,
    answerIndex = 0;
  const list = (key) =>
    xp(key)
      .value.split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .map(Number);
  const param = (t) => 'r' + t.rank + ' · ' + t.rate + ' · seed ' + t.seed;
  const shortId = (id) => esc(id.slice(0, 7));
  const title = (d) => d.name + ' · ' + d.version.slice(0, 7);

  function invalidate() {
    revision++;
    plan = null;
    xp('launch').hidden = true;
    xp('prepare').hidden = true;
    xp('preview').textContent = '';
  }

  function weights() {
    const split = Object.fromEntries(
      [...xp('form').querySelectorAll('[data-collection]:checked')].map((box) => [
        box.value,
        xp('comparison').value === 'versions' ? 1 : Number(xp(box.value).value),
      ]),
    );
    const total = Object.values(split).reduce((s, v) => s + v, 0);
    for (const item of xp('form').querySelectorAll('[data-share]')) {
      const v = item.dataset.share;
      item.textContent = split[v] ? fmt((100 * split[v]) / total, 1) + '%' : '—';
      xp(v).disabled = xp('comparison').value === 'versions' || !(v in split);
    }
    xp('steps').disabled = xp('mode').value === 'full';
    if (xp('generate')) {
      xp('answer-options').hidden = xp('answer-tokens').disabled = !xp('generate').checked;
    }
    return split;
  }

  function settings() {
    return {
      template,
      weights: weights(),
      bank: xp('bank').value,
      mode: xp('mode').value,
      comparison: xp('comparison').value,
      steps: Number(xp('steps').value),
      questions: Number(xp('questions').value),
      interval: Number(xp('interval').value),
      patience: Number(xp('patience').value),
      budget: Number(xp('budget').value),
      parallel: Number(xp('parallel').value),
      ranks: list('ranks'),
      rates: list('rates'),
      seeds: list('seeds'),
      ...(xp('generate')?.checked
        ? { generate_bank: true, answer_tokens: Number(xp('answer-tokens').value) }
        : {}),
      nodes: [...xp('form').querySelectorAll('[data-worker]:checked')].map((n) => n.value),
    };
  }

  const generationSummary = (s) =>
    s.generate_bank
      ? line('After each trial', 'Direct answers · up to ' + s.answer_tokens + ' tokens each')
      : '';

  function planSummary(p, request) {
    const ready = p.cached === p.needed;
    return (
      line('Planned work', p.count + ' trials × ' + p.steps + ' updates') +
      line('Validation bank', p.questions + ' questions') +
      generationSummary(request) +
      line(
        'Indexed rows incl. validation',
        p.cached + ' / ' + p.needed + ' · ' + fmt(p.bytes / 1048576, 1) + ' MiB',
      ) +
      meter(p.cached / p.needed) +
      (ready
        ? ''
        : alertBox(
            'Build missing rows on the local host, then preview again after cache production finishes.',
          )) +
      '<details><summary>Sampling plan</summary>' +
      table(
        ['Variant', 'Seed', 'Draws per version', 'Unique rows', 'Changed rows'],
        p.draws.map((d) =>
          tr([
            esc(d.label),
            integer(d.seed),
            Object.entries(d.counts)
              .map(([id, n]) => shortId(id) + ' × ' + integer(n))
              .join('<br>'),
            integer(d.unique),
            integer(d.changed),
          ]),
        ),
      ) +
      '</details>'
    );
  }

  async function preview(e) {
    e.preventDefault();
    invalidate();
    const ticket = revision,
      request = settings();
    xp('preview').textContent = 'Checking datasets and cache inventory…';
    try {
      const p = await post('preview', request);
      if (ticket !== revision) return;
      xp('preview').innerHTML = planSummary(p, request);
      plan = { ...request, signature: p.signature };
      xp('launch').hidden = p.cached !== p.needed;
      xp('prepare').hidden = p.cached === p.needed;
    } catch (error) {
      if (ticket === revision) xp('preview').textContent = error.message;
    }
  }

  function prepare() {
    const payload = plan;
    modal(
      'Build missing cache rows?',
      '<p>Run on the local machine and append missing examples to the template cache. No trial will start automatically.</p>',
      async () => {
        if (payload !== plan) throw Error('Preview the experiment again');
        const result = await post('prepare', payload);
        invalidate();
        toast('Cache production started · ' + short(result.run_dir) + ' · Preview again after completion');
      },
      'Build cache',
    );
  }
  function launch() {
    const payload = plan;
    if (!payload) return;
    modal(
      'Queue these training trials?',
      line('Template', short(template)) +
        line('Workers', payload.nodes.join(', ')) +
        line('Maximum concurrent trials', payload.parallel) +
        generationSummary(payload) +
        '<p>Fresh adapters. One example per update. All runs use the selected question bank and require existing cache rows.</p>',
      async () => {
        if (payload !== plan) throw Error('Preview the experiment again');
        const result = await post('launch', payload);
        invalidate();
        await history(result.id);
      },
      'Queue trials',
    );
  }

  function buildForm(data) {
    if (!snap || !['completed', 'stopped'].includes(snap.status.state)) {
      return '<p>Select a completed supervised training run above to use its model and cache.</p>';
    }
    if (deepSeekRun(snap) || !standardRun(snap.config) || !snap.config.cache?.cache_dir)
      return '<p>Choose a local supervised LoRA run with a shared boundary cache. DeepSeek uses a separate state cache and cannot use this mixer.</p>';
    if (!data.length)
      return '<p>Save supervised examples and an independent question bank to compare variants.</p><button data-action="examples">Create a dataset</button>';
    const canGenerate = cachedAnswers(snap);
    const rows = data.map((d, i) =>
      tr([
        '<label class="check"><input data-collection type="checkbox" value="' +
          esc(d.version) +
          '" ' +
          (i === 0 ? 'checked' : '') +
          '>' +
          esc(title(d)) +
          '</label>',
        integer(d.counts.train),
        '<input style="width:74px" id="xp-' +
          esc(d.version) +
          '" aria-label="Weight for ' +
          esc(title(d)) +
          '" type="number" min="1" max="1000" value="1" required>',
        '<span data-share="' + esc(d.version) + '"></span>',
        '<div class="break">' + esc(d.notes) + '</div>',
      ]),
    );
    return (
      '<form id="xp-form"><p>Copy settings from <strong>' +
      esc(snap.name) +
      '</strong> · ' +
      esc(short(snap.config.model)) +
      ' · K=' +
      integer(snap.config.boundary_layer) +
      '. Select collections and give each a relative weight.</p>' +
      table(['Collection', 'Training rows', 'Weight', 'Share', 'Note'], rows) +
      '<div class="fields"><label>Compare<select id="xp-comparison">' +
      opts([
        ['mix', 'One weighted mix'],
        ['versions', 'Each version separately'],
        ['ablation', 'Leave out each collection in turn'],
      ]) +
      '</select></label><label>Fixed question bank<select id="xp-bank">' +
      opts(data.map((d) => [d.version, title(d)])) +
      '</select></label><label>Sampling<select id="xp-mode">' +
      opts([
        ['representative', 'Representative sample'],
        ['changed', 'Prioritize changed rows'],
        ['full', 'Cover every example'],
      ]) +
      '</select></label>' +
      input('steps', 'Updates per trial', 4) +
      '</div>' +
      '<p>Include the bank’s collection in the selection. Use separate versions to prioritize edits. The bank’s version is then the control. Full coverage sets the same update count for every variant.</p>' +
      (canGenerate
        ? '<label class="check"><input id="xp-generate" type="checkbox">Compare generated answers after each trial</label>' +
          '<div id="xp-answer-options" hidden><p>Ask the base and each adapter the same questions. Direct answers on Qwen4 close an empty thinking block. New answers can be slow and require the frozen layers. Compatible results are cached on disk.</p>' +
          input('answer-tokens', 'Max tokens per answer', 16, 1, 128) +
          '</div>'
        : '') +
      '<details><summary>Parameter sweep and limits</summary><p>Comma-separated lists create every combination. Leave blank to use the template. Adapter scaling stays constant across ranks.</p>' +
      '<div class="fields"><label>Learning rates<input id="xp-rates" placeholder="0.0001, 0.0002"></label>' +
      '<label>LoRA ranks<input id="xp-ranks" placeholder="4, 8"></label><label>Seeds<input id="xp-seeds" placeholder="42, 43"></label>' +
      input('budget', 'Total update budget', 256, 1, 640000) +
      input('questions', 'Bank size', 8, 1, 32) +
      input('interval', 'Validate every N steps', 4) +
      input('patience', 'Early stop after N checks without improvement · 0 off', 0, 0, 1000) +
      '</div></details><details><summary>Worker placement</summary><p>Choose eligible hosts. Each must see the same absolute paths and compatible backend.</p><fieldset>' +
      nodes
        .map(
          (n) =>
            '<label class="check"><input type="checkbox" data-worker value="' +
            esc(n.name) +
            '" ' +
            (n.name === 'local' ? 'checked' : '') +
            '>' +
            esc(n.name) +
            (n.online ? '' : ' · offline') +
            '</label>',
        )
        .join('') +
      '</fieldset>' +
      input('parallel', 'Concurrent trials', 1, 1, Math.max(1, nodes.length)) +
      '</details>' +
      '<div id="xp-preview" aria-live="polite"></div><div class="row actions"><button>Preview experiment</button>' +
      '<button id="xp-launch" type="button" class="primary" hidden>Queue trials</button><button id="xp-prepare" type="button" hidden>Build missing cache</button></div></form>'
    );
  }

  function recommendationControls(r) {
    if (
      r.trials.some((t) => ['assigned', 'pending'].includes(t.state)) ||
      !r.trials.some((t) => t.state === 'completed' && !t.early_stopped)
    )
      return '';
    return (
      '<details><summary>What should I train next?</summary>' +
      '<p>Search nearby learning rates and ranks using completed validation results. Each suggestion includes a matched control.</p>' +
      '<div class="row">' +
      input('next-budget', 'Additional update budget', 256, 1, 640000) +
      '<button data-suggest>Suggest next experiment</button></div>' +
      '<div id="xp-suggestion" aria-live="polite"></div></details>'
    );
  }

  const setting = (t) => 'Rank ' + t.rank + ' · learning rate ' + t.rate;
  let proposal;
  function suggestionHtml(p) {
    const s = p.settings;
    return (
      '<p>' +
      esc(p.reason) +
      '</p>' +
      line('Next control', setting(p.leader)) +
      line('Compare with', setting(p.challenger)) +
      line('New seeds', s.seeds.join(', ')) +
      line('Additional updates', p.updates + ' / ' + s.budget) +
      line('Workers', s.nodes.join(', ')) +
      '<p>Experiments reviewed · ' +
      integer(p.sources.length) +
      ' · Validation questions · ' +
      integer(p.questions) +
      '</p><p>Each seed averages loss equally across ' +
      integer(p.variants) +
      ' data variants. Early stopping is off for paired trials.</p>' +
      (p.comparisons.length
        ? '<details><summary>Evidence against ' +
          esc(setting(p.reference)) +
          '</summary>' +
          table(
            ['Setting', 'Shared seeds', 'Mean loss change', 'Standard error', 'Decision'],
            p.comparisons.map((c) =>
              tr([
                esc(setting(c)),
                integer(c.paired),
                fmt(c.difference, 6),
                fmt(c.stderr, 6),
                esc(c.decision),
              ]),
            ),
          ) +
          '<p>Lower loss is better. Advance after at least three paired seeds and an improvement larger than twice its standard error. Retain the reference after six inconclusive pairs. These thresholds guide exploration only.</p></details>'
        : '<p>No matched comparison yet. The next trial establishes one.</p>') +
      '<p>Repeated tuning can overfit this bank. Check the final choice on unseen data.</p>' +
      '<button data-next-preview>Preview recommended experiment</button>'
    );
  }

  async function recommend(id) {
    const box = xp('suggestion');
    const budget = xp('next-budget');
    if (!budget.reportValidity()) return;
    const ticket = {};
    proposal = ticket;
    box.textContent = 'Reading compatible experiment history…';
    budget.oninput = () => {
      proposal = null;
      box.textContent = '';
    };
    try {
      const p = await post('recommend', { id, budget: Number(budget.value) });
      if (proposal !== ticket || !box.isConnected || id !== xp('history').value) return;
      proposal = p;
      box.innerHTML = suggestionHtml(p);
    } catch (e) {
      if (proposal === ticket) box.textContent = e.message;
    }
  }

  async function previewRecommendation(id) {
    const p = proposal;
    if (!p || p.settings.recommendation_of !== id) throw Error('Request a new suggestion');
    const s = p.settings;
    const preview = await post('preview', s);
    if (p !== proposal || id !== xp('history')?.value || page !== 'Experiments') return;
    const ready = preview.cached === preview.needed;
    if (!ready && !s.nodes.includes('local'))
      throw Error('Build missing cache rows on the local host before using a remote-only queue.');
    modal(
      ready ? 'Queue the recommended comparison?' : 'Build missing cache rows locally?',
      line('Template', short(s.template)) +
        line('Question bank', s.bank) +
        line('Control', setting(p.leader)) +
        line('Candidate', setting(p.challenger)) +
        line('New seeds', s.seeds.join(', ')) +
        line('Workers', s.nodes.join(', ')) +
        line('Concurrent trials', s.parallel) +
        planSummary(preview, s) +
        (ready
          ? '<p>All trials start fresh adapters with one training row per update.</p>'
          : '<p>Only cache production starts. Preview the suggestion again when it finishes.</p>'),
      async () => {
        if (p !== proposal || id !== xp('history')?.value) throw Error('Request a new suggestion');
        const result = await post(ready ? 'launch' : 'prepare', { ...s, signature: preview.signature });
        if (ready) {
          proposal = null;
          await history(result.id);
        } else toast('Building cache · ' + short(result.run_dir));
      },
      ready ? 'Queue trials' : 'Build cache',
      true,
    );
  }

  function answerPanel(r) {
    const variants = r.trials.filter((t) => t.answers?.length);
    if (!variants.length) return '';
    const bank = variants[0].answers;
    if (answerIndex >= bank.length) answerIndex = 0;
    const current = bank[answerIndex];
    const prompt = (row) => questionText(row.prompt);
    const options = bank.map((row, i) => [i, 'Q' + (i + 1) + ' · ' + prompt(row).slice(0, 72)]);
    const card = (name, output, truncated) =>
      '<div><strong>' +
      esc(name) +
      '</strong><pre>' +
      esc(output || 'No text generated') +
      '</pre>' +
      (truncated ? '<span class="warn">Token limit reached</span>' : '') +
      '</div>';
    const shared = variants.every((t) => {
      const a = t.answers[answerIndex];
      return (
        a?.prompt === current.prompt &&
        a.base_output === current.base_output &&
        a.base_truncated === current.base_truncated
      );
    });
    const outputs = variants.map((t) => {
      const row = t.answers[answerIndex];
      const label = t.label + ' · ' + param(t);
      if (row?.prompt !== current.prompt) return alertBox(label + ' · No matching question');
      return (
        (shared ? '' : card(label + ' · base', row.base_output, row.base_truncated)) +
        card(label, row.adapter_output, row.adapter_truncated)
      );
    });
    return (
      '<h2>Generated answers</h2>' +
      answerSummary(variants.map((t) => [t.label + ' · ' + param(t), ...answerPair(t.answers)])) +
      '<label>Fixed question<select id="xp-answer-index">' +
      opts(options) +
      '</select></label><div class="answer-pair"><pre>' +
      esc(prompt(current)) +
      '</pre><div class="fields">' +
      (shared ? card('Frozen base', current.base_output, current.base_truncated) : '') +
      outputs.join('') +
      '</div></div>'
    );
  }

  function reportHtml(r) {
    const current = r.trials.some((t) => t.state === 'pending');
    const completed = r.trials.filter((t) => t.state === 'completed');
    const best = completed
      .filter((t) => !t.early_stopped && Number.isFinite(t.nll) && t.evaluated === r.steps)
      .sort((a, b) => a.nll - b.nll)[0];
    const rows = r.trials.map((t, i) => {
      const a = t.attempts.at(-1);
      return tr([
        esc(t.label),
        esc(param(t)),
        esc(a?.node || '—'),
        badge(t.early_stopped ? 'early stop' : t.state) +
          (a?.error ? '<div class="break">' + esc(a.error) + '</div>' : ''),
        integer(t.step || 0) + ' / ' + integer(r.steps),
        fmt(t.nll, 4),
        Number.isInteger(t.exact) ? integer(t.exact) + ' / ' + integer(r.questions) : '—',
        Number.isInteger(t.used)
          ? '<button data-coverage="' + i + '">' + integer(t.used) + ' / ' + integer(t.coverage) + '</button>'
          : '—',
        (a ? '<button data-inspect="' + esc(a.path) + '">Open</button> ' : '') +
          (['failed', 'interrupted'].includes(t.state)
            ? '<button data-retry="' + i + '">Retry</button>'
            : ''),
      ]);
    });
    const diffs = r.comparisons.map((t) =>
      tr([
        esc(t.label),
        esc(param(t)),
        fmt(t.difference, 5),
        integer(t.exact),
        integer(t.better) + ' / ' + integer(t.worse),
        '<details><summary>Question deltas</summary>' +
          t.delta.map((v, i) => line('Q' + (i + 1) + ' · ' + (r.prompts?.[i] || ''), fmt(v, 5))).join('') +
          '</details>',
      ]),
    );
    return (
      '<div class="row between"><p>' +
      integer(completed.length) +
      ' / ' +
      integer(r.trials.length) +
      ' completed · ' +
      esc(short(r.template)) +
      '</p>' +
      (current
        ? '<div class="row"><button data-queue="' +
          (r.paused ? 'resume' : 'pause') +
          '">' +
          (r.paused ? 'Resume queue' : 'Pause queue') +
          '</button><button data-queue="cancel">Cancel pending</button></div>'
        : '') +
      '</div>' +
      (r.waiting && current ? alertBox(r.waiting) : '') +
      (best
        ? line(
            'Lowest completed validation loss',
            best.label + ' · ' + param(best) + ' · ' + fmt(best.nll, 4),
          )
        : '') +
      table(['Variant', 'Parameters', 'Worker', 'State', 'Steps', 'Loss', 'Exact', 'Rows used', ''], rows) +
      '<p>Exact counts reference answers with every token predicted correctly given the preceding reference tokens. Select Rows used to check each example. Pause and cancel affect pending work only.</p>' +
      '<div id="xp-answer-view">' +
      answerPanel(r) +
      '</div>' +
      recommendationControls(r) +
      (diffs.length
        ? '<h2>Impact relative to ' +
          esc(r.trials[0].label) +
          '</h2><p>Matched seed, rank, learning rate, question bank and final step. Negative loss changes favor the candidate. Repeat with other seeds before deciding.</p>' +
          table(
            ['Variant', 'Parameters', 'Loss change', 'Exact change', 'Lower / higher loss', 'By question'],
            diffs,
          )
        : '')
    );
  }

  async function refresh() {
    clearTimeout(timer);
    const id = xp('history')?.value;
    if (page !== 'Experiments' || !id) return;
    try {
      const r = await post('report', { id });
      if (page !== 'Experiments' || id !== xp('history')?.value) return;
      if (answerReport?.id !== r.id) answerIndex = 0;
      answerReport = r;
      change('xp-report', reportHtml(r));
      if (xp('answer-index')) xp('answer-index').value = answerIndex;
      if (r.trials.some((t) => t.state === 'assigned' || (t.state === 'pending' && !r.paused)))
        timer = setTimeout(refresh, 3000);
    } catch (e) {
      toast(e.message, true);
    }
  }

  async function history(preferred) {
    const recent = await post('list');
    xp('history').innerHTML = opts(
      recent.map((r) => [r.id, date(r.created) + ' · ' + r.template + ' · ' + r.count + ' trials']),
    );
    xp('history').onchange = refresh;
    if (preferred) xp('history').value = preferred;
    if (!recent.length) change('xp-report', '<p>No queued experiments yet.</p>');
    else await refresh();
  }

  async function inspect(e) {
    const d = e.target.closest('button')?.dataset;
    if (!d) return;
    const id = xp('history').value;
    if (d.suggest !== undefined) return recommend(id);
    if (d.nextPreview !== undefined) return previewRecommendation(id);
    if (d.inspect) {
      selectRun(d.inspect);
      show('Evaluations');
      return;
    }
    if (d.coverage !== undefined) {
      const r = await post('coverage', { id, index: Number(d.coverage) });
      modal(
        'Training example counts',
        '<p>Planned and actual training exposures by token sequence</p>' +
          table(
            ['Example', 'Planned', 'Used'],
            r.rows.map((row) =>
              tr([
                '<details><summary>' +
                  esc(row.key.slice(0, 10)) +
                  '</summary><pre>' +
                  esc(row.example) +
                  '</pre></details>',
                integer(row.planned),
                integer(row.used),
              ]),
            ),
          ),
        () => {},
        'Done',
        true,
      );
      return;
    }
    const action = d.queue || (d.retry !== undefined ? 'retry' : null);
    if (!action) return;
    const go = async () => {
      await post(action, { id, index: Number(d.retry) });
      await refresh();
    };
    if (action === 'pause') return go();
    modal(
      action === 'retry'
        ? 'Retry in a fresh run and resume queue?'
        : action === 'cancel'
          ? 'Cancel all pending trials?'
          : 'Resume dispatch?',
      '<p>Running jobs continue independently. Retrying authorizes another full trial beyond the original budget.</p>',
      go,
    );
  }

  async function renderEditor(ticket) {
    const data = await api('datasets');
    if (ticket !== revision || page !== 'Experiments') return false;
    template = selected;
    xp('editor').innerHTML = buildForm(data.filter((d) => d.objective === 'sft'));
    if (xp('form')) {
      xp('form').oninput = () => {
        invalidate();
        weights();
      };
      xp('form').onsubmit = preview;
      xp('launch').onclick = launch;
      xp('prepare').onclick = prepare;
      weights();
    }
    return true;
  }

  window.syncExperimentTemplate = async function syncExperimentTemplate() {
    if (!xp('editor') || template === selected) return;
    plan = null;
    const ticket = ++revision;
    try {
      await renderEditor(ticket);
    } catch (e) {
      toast(e.message, true);
    }
  };

  window.showExperiments = async function showExperiments() {
    invalidateIfPresent();
    template = selected;
    $('experiments').innerHTML =
      '<div class="row between"><h1>Experiments</h1><button id="xp-refresh">Refresh</button></div>' +
      '<div class="panel"><h2>Compare training data</h2><div id="xp-editor">Loading…</div></div>' +
      '<div class="panel"><div class="row between"><h2>Experiment history</h2><select id="xp-history" aria-label="Experiment history"></select></div><div id="xp-report"></div></div>';
    xp('refresh').onclick = showExperiments;
    xp('report').onclick = (e) => inspect(e).catch((error) => toast(error.message, true));
    xp('report').onchange = (e) => {
      if (e.target.id !== 'xp-answer-index' || !answerReport) return;
      answerIndex = Number(e.target.value);
      xp('answer-view').innerHTML = answerPanel(answerReport);
      xp('answer-index').value = answerIndex;
      xp('answer-index').focus({ preventScroll: true });
    };
    const ticket = revision;
    try {
      if (await renderEditor(ticket)) await history();
    } catch (e) {
      toast(e.message, true);
    }
  };

  function invalidateIfPresent() {
    revision++;
    clearTimeout(timer);
    plan = null;
  }
})();
