'use strict';
(() => {
  const call = (op, body = {}) => api('autotune/' + op, body);
  const id = (key) => $('tune' + key);
  let files = [],
    excluded = [],
    draftPlan = null,
    stage = 0,
    current = null,
    lastStatus = null,
    timer,
    view = 0;
  const stages = ['Pick', 'Prepare', 'Review', 'Results'];
  const score = (a, b, n) =>
    `<div class="tune-score">${integer(a)} → <span>${integer(b)}</span> / ${integer(n)} correct</div>`;
  const notice = (text = '') => {
    id('Notice').textContent = text;
    id('Notice').hidden = !text;
  };
  async function attempt(fn, button) {
    if (button) button.disabled = true;
    notice();
    try {
      await fn();
    } catch (e) {
      notice(e.message);
      id('Notice').scrollIntoView({ block: 'center' });
    } finally {
      if (button) button.disabled = false;
    }
  }
  function step(n) {
    clearTimeout(timer);
    view++;
    stage = n;
    stages.forEach((key, i) => {
      id(key).hidden = i !== n;
      const li = id('Steps').children[i];
      if (i === n) li.setAttribute('aria-current', 'step');
      else li.removeAttribute('aria-current');
    });
    notice();
    window.scrollTo(0, 0);
  }
  async function history() {
    const list = await call('list');
    id('History').innerHTML = opts([
      ['', 'Previous searches'],
      ...list.map((p) => [p.id, p.name + ' · ' + p.state + ' · ' + date(p.created)]),
    ]);
    id('History').hidden = !list.length;
    return list;
  }
  async function options() {
    const o = await call('options');
    const before = id('Model').value;
    id('Model').innerHTML = opts([
      ...o.models.map((m) => [m.path, m.name]),
      ['', 'Choose another local model…'],
    ]);
    if (before && o.models.some((m) => m.path === before)) id('Model').value = before;
    if (!o.models.length) id('Model').innerHTML = opts([['', 'Add a local Qwen4 or Inkling Mini folder']]);
    id('Saved').innerHTML = opts(
      o.versions.map((v) => [
        v.version,
        v.name + ' · ' + v.counts.train + ' training rows · ' + v.version.slice(0, 7),
      ]),
    );
    id('SavedRow').hidden = !o.versions.length;
  }
  function sources() {
    id('Next').disabled = !files.length;
    id('Sources').innerHTML = files
      .map(
        (f, i) => `<div class="row between line"><strong>${esc(f.name)}</strong>
      <div class="row">${integer(f.rows.length)} rows <button data-remove="${i}">Remove</button></div></div>`,
      )
      .join('');
  }
  async function importFiles(items) {
    if (!items.length) return;
    if (items.reduce((s, f) => s + f.size, 0) > 4194304) throw Error('Choose up to 4 MiB of examples.');
    const parsed = [];
    for (const item of items) {
      const text = new TextDecoder('utf-8', { fatal: true }).decode(await item.arrayBuffer());
      parsed.push(await call('parse', { name: item.name, text }));
    }
    files.push(...parsed);
    sources();
  }
  const drop = id('Drop');
  id('Browse').onclick = () => id('Files').click();
  id('Files').onchange = () => {
    const items = Array.from(id('Files').files);
    id('Files').value = '';
    attempt(() => importFiles(items));
  };
  drop.ondragover = (e) => {
    e.preventDefault();
    drop.classList.add('over');
  };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    attempt(() => importFiles(Array.from(e.dataTransfer.files)));
  };
  id('Sample').onclick = () =>
    attempt(async () => {
      files.push(...(await call('sample')));
      if (files.length === 1) id('Name').value = 'Support routing';
      sources();
    }, id('Sample'));
  id('Docs').onclick = () => {
    show('Data');
    $('recipes').open = true;
    const docs = $('recipes').querySelector('details');
    if (docs) docs.open = true;
    $('recipes').scrollIntoView();
  };
  id('Sources').onclick = (e) => {
    if (e.target.dataset.remove !== undefined) {
      files.splice(Number(e.target.dataset.remove), 1);
      excluded = [];
      sources();
    }
  };
  id('Load').onclick = () =>
    attempt(async () => {
      files.push(await call('saved', { version: id('Saved').value }));
      sources();
    }, id('Load'));
  function map() {
    id('Map').innerHTML = files
      .map((f, i) => {
        const chat = !f.question && (f.fields.includes('messages') || f.fields.includes('conversations'));
        const choices = opts([['', 'Select a column'], ...f.fields]);
        const first = f.rows.find((r) => !['test', 'holdout'].includes(String(r.split).trim().toLowerCase()));
        return `<div class="tune-box" data-file="${i}"><strong>${esc(f.name)}</strong> · ${f.rows.length} examples
        ${
          chat
            ? '<p>Use the user message and the assistant reply.</p>'
            : `<div class="fields">
          <label>Question column<select data-field="question">${choices}</select></label>
          <label>Answer column<select data-field="answer">${choices}</select></label></div>`
        }
        <label>Use these examples for<select data-field="role">
          <option value="">Automatic split · respect existing assignments</option>
          <option value="train">Training only</option><option value="val">Comparing settings only</option>
          <option value="test">Final test only</option></select></label>
        ${first ? '<details><summary>View first row</summary><pre>' + esc(JSON.stringify(first, null, 2).slice(0, 1200)) + '</pre></details>' : '<p>Final test rows hidden.</p>'}</div>`;
      })
      .join('');
    id('Map')
      .querySelectorAll('select')
      .forEach((el) => {
        const f = files[Number(el.closest('[data-file]').dataset.file)];
        el.value = f[el.dataset.field] || '';
        el.onchange = () => {
          f[el.dataset.field] = el.value;
        };
      });
  }
  id('Next').onclick = () => {
    map();
    step(1);
  };
  id('Back').onclick = () => step(0);
  id('Model').onchange = () => {
    id('PathLabel').hidden = !!id('Model').value;
  };
  function settings() {
    return {
      files,
      exclude: excluded,
      name: id('Name').value,
      model: id('Model').value || id('Path').value.trim(),
      format: id('Format').value,
      depth: id('Depth').value,
      tokens: id('Tokens').value,
      instruction: id('Instruction').value,
      final: id('Final').checked,
    };
  }
  function review(p) {
    current = p;
    excluded = p.exclude;
    step(2);
    const groups = Object.entries(p.groups);
    id('Review').innerHTML = `<div class="panel">
      <div class="row between"><h2>${esc(p.name)}</h2><span class="muted">${esc(short(p.model))}</span></div>
      <p>${p.counts.train} examples for training · ${p.counts.val} questions to compare settings · ${p.counts.test} set aside for a final test</p>
      ${p.duplicates ? alertBox(p.duplicates + ' repeated examples removed from this copy.') : ''}
      ${p.flags.length ? alertBox('Review possible issues in the training rows — ' + p.flags.map(([f, n]) => f + ' (' + n + ')').join(', ')) : ''}
      ${p.counts.val < 10 ? alertBox('Small comparison set. Each answer has a large effect on the score.') : ''}
      <h2>What the model will see</h2>
      ${p.preview
        .map(
          (x, i) => `<details ${!i ? 'open' : ''}><summary>Example ${i + 1} · ${esc(x.source)}</summary>
        <div class="tune-example"><p>${esc(x.formatted)}</p><strong>Desired answer</strong><pre>${esc(x.answer)}</pre></div></details>`,
        )
        .join('')}
      <div class="row"><button id="tuneFix">Edit individual examples</button></div>
      <h2>What we’ll compare</h2>
      <p>Up to ${p.max_trials} trials. Each starts from the original model. Both models get ${p.tokens} tokens per answer. Unfinished answers count as misses. Answers must match the supplied text after trimming spaces.</p>
      <p>${groups.length > 1 ? 'Try leaving out one group at a time.' : 'One group available.'} ${groups.map(([k, n]) => esc(k) + ' (' + n + ')').join(' · ')}</p>
      ${
        Object.keys(p.sources).length > 1
          ? `<details><summary>Choose which sources to train on</summary>
        <p>The comparison and final questions stay fixed.</p>
        ${Object.keys(p.sources)
          .map(
            (k) =>
              `<label class="check"><input type="checkbox" data-include value="${esc(k)}" ${p.exclude.includes(k) ? '' : 'checked'} />${esc(k)} · ${p.sources[k]} training examples</label>`,
          )
          .join('')}
        <button id="tuneApply">Update plan</button></details>`
          : ''
      }
      <p>${p.final ? 'A better candidate will use the final questions once. Bring fresh questions for future final checks.' : 'Final questions will stay unused. You can keep experimenting.'}</p>
      <details><summary>Settings and estimated resources</summary>
        ${line('Learning rates', p.rates.join(', '))}${line('Layers and rank', p.adapters.map((a) => a.layers.join(', ') + ' (rank ' + a.rank + ')').join(' · '))}
        ${line('Confirmation updates', p.steps)}${line('Training memory estimate', p.peak_gb + ' GiB of ' + p.memory + ' GiB budget')}
        ${line('Training cache estimate', p.cache_gb + ' GiB · ' + p.disk_free_gb + ' GiB free')}
        <p>Generated answers and snapshots use additional disk space. Existing compatible caches are reused.</p>
      </details>
      <div class="row between"><button id="tuneEdit">← Edit examples</button><button id="tuneStart" class="primary">Start auto-tune</button></div>
    </div>`;
    id('Fix').onclick = () =>
      replaceDraft(async () => {
        const data = await api('datasets/open', { version: p.version });
        show('Data');
        resetData(data.rows, data.info);
        await checkData();
        $('rowSearch').scrollIntoView({ block: 'center' });
        toast('Save your changes, then choose Auto-tune beside the saved version.');
      });
    if (id('Apply')) {
      id('Review')
        .querySelectorAll('[data-include]')
        .forEach(
          (el) =>
            (el.onchange = () => {
              id('Start').disabled = true;
            }),
        );
      id('Apply').onclick = () =>
        attempt(async () => {
          const exclude = Array.from(
            id('Review').querySelectorAll('[data-include]:not(:checked)'),
            (el) => el.value,
          );
          const file = await call('saved', { version: p.version });
          const body = {
            files: [file],
            exclude,
            name: p.name,
            model: p.model,
            format: p.format,
            instruction: p.original_instruction || '',
            depth: p.depth,
            tokens: p.tokens,
            final: p.final,
            goal: p.goal,
            memory: p.memory,
          };
          review(await call('plan', body));
          await history();
        }, id('Apply'));
    }
    id('Edit').onclick = () => editPlan(p);
    id('Start').onclick = () =>
      attempt(async () => {
        const s = await call('start', { id: p.id });
        results(s);
        history();
      }, id('Start'));
  }
  async function plan() {
    const body = settings();
    if (!body.model) throw Error('Choose a local model first.');
    const ticket = JSON.stringify(body);
    notice('Checking examples, model files and available memory…');
    const p = await call('plan', body);
    if (ticket !== JSON.stringify(settings()) || stage !== 1)
      throw Error('The draft changed during review. Check it again.');
    draftPlan = p.id;
    review(p);
    await history();
  }
  id('Plan').onclick = () => attempt(plan, id('Plan'));
  function restore(p) {
    id('Name').value = p.name;
    id('Depth').value = p.depth;
    id('Tokens').value = p.tokens;
    id('Format').value = p.format;
    id('Final').checked = false;
    id('Instruction').value =
      p.original_instruction ??
      p.instruction.replace(/(?:^|\n)(?:Reply with just the label\.|Return only compact JSON\.)$/, '');
    id('Model').value = [...id('Model').options].some((o) => o.value === p.model) ? p.model : '';
    id('Path').value = p.model;
    id('Model').onchange();
  }
  function editPlan(p) {
    attempt(async () => {
      if (!files.length || draftPlan !== p.id) {
        files = [await call('saved', { version: p.version })];
        restore(p);
      }
      excluded = p.exclude;
      sources();
      map();
      step(1);
    });
  }
  function diagnosisPanel(s) {
    const d = s.diagnosis || s.diagnose_answers;
    const actions = d?.next_actions || s.next_actions;
    const buckets = d?.buckets || d?.failures || d?.failure_counts;
    const regSlices = d?.regressed_slices;
    const weakSlices = d?.weakest_slices;
    const bias = d?.dominant_label_bias;
    if (!buckets && !actions?.length && !regSlices?.length && !weakSlices?.length && !bias) return '';
    let content = '';
    if (buckets && typeof buckets === 'object') {
      const entries = Array.isArray(buckets) ? buckets : Object.entries(buckets).filter(([, n]) => n > 0);
      if (entries.length) {
        content +=
          '<div class="row">' +
          entries
            .map(([k, v]) => {
              const label = typeof k === 'string' ? k.replaceAll('_', ' ') : String(v?.kind || '');
              const count = typeof v === 'number' ? v : v?.count;
              return `<span class="diag-tag warn">${esc(label)}${Number.isFinite(count) ? ' · ' + integer(count) : ''}</span>`;
            })
            .join('') +
          '</div>';
      }
    }
    if (Array.isArray(regSlices) && regSlices.length) {
      content +=
        '<p class="bad">Regressed slices: ' +
        regSlices.map((sl) => esc(typeof sl === 'string' ? sl : sl?.slice || JSON.stringify(sl))).join(' · ') +
        '</p>';
    }
    if (Array.isArray(weakSlices) && weakSlices.length) {
      content +=
        '<p class="warn">Weakest slices: ' +
        weakSlices.map((sl) => esc(typeof sl === 'string' ? sl : sl?.slice || JSON.stringify(sl))).join(' · ') +
        '</p>';
    }
    if (bias) {
      const biasText =
        typeof bias === 'string'
          ? bias
          : bias.label
            ? `Predicted "${bias.label}" on ${bias.predicted ?? '?'} rows vs ${bias.expected ?? '?'} expected`
            : JSON.stringify(bias);
      content += '<p class="warn">Label bias: ' + esc(biasText) + '</p>';
    }
    if (Array.isArray(actions) && actions.length) {
      content += actions
        .map((item) => '<p>• ' + esc(typeof item === 'string' ? item : item?.summary || item?.reason || JSON.stringify(item)) + '</p>')
        .join('');
    }
    return content ? panel('Failure diagnosis & recommended next steps', content) : '';
  }
  function comparison(s) {
    const t = s.test,
      p = s.plan;
    const trial =
      s.trials.find((r) => r.name === s.winner) || s.trials.find((r) => r.name === s.screen_leader);
    const improved = s.decision === 'meets_target',
      preview = s.decision === 'development_only';
    const headline = improved
      ? 'The tuned model met your target'
      : preview
        ? 'Better on the comparison questions'
        : 'Keep the original model';
    const message = s.stop_reason
      ? 'The original model already scores too high to measure the requested gain. Try harder questions.'
      : t
        ? `On ${t.questions} final questions the adapter fixed ${t.wins} and lost ${t.regressions}. Answers cut short at ${p.tokens} tokens — original ${t.capped_before}, tuned ${t.capped_after}.`
        : preview
          ? s.can_check
            ? 'Check the selected adapter once on the reserved questions when ready.'
            : 'These final questions were previously used. Bring a fresh test set for a new independent check.'
          : 'No confirmed setting improved enough. The final set was left unused.';
    const recipe = s.development_recipe;
    return `<div class="panel"><h2>${esc(headline)}</h2>
      ${t ? score(t.before, t.after, t.questions) : trial ? score(trial.stock, trial.correct, p.counts.val) : ''}
      <p>${esc(message)}</p>
      ${recipe ? line('Selected training groups', recipe.sources.join(' · ')) + line('Settings', 'Layers ' + recipe.layers.join(', ') + ' · rank ' + recipe.rank + ' · learning rate ' + recipe.rate) : ''}
      ${s.winner && p.instruction ? '<details><summary>How to ask a new question</summary><p>Use this instruction before your question, just as in training. External chat clients need the same wording.</p><pre>' + esc(p.instruction) + '</pre></details>' : ''}
      <div class="row tune-actions">${s.winner ? `<button class="${improved ? 'primary' : ''}" id="tuneServe">${improved ? 'Run locally' : 'Preview adapter'}</button>` : ''}
        ${s.can_check ? '<button class="primary" id="tuneCheck">Run final test</button>' : ''}
        <button id="tuneRevise">Adjust examples and retry</button></div></div>`;
  }
  function results(s, refresh = false) {
    if (!refresh) step(3);
    lastStatus = s;
    const p = (current = s.plan);
    const complete = s.state === 'Complete';
    const state = s.state.startsWith('Running ') ? 'Comparing settings' : s.state;
    const progress = s.progress || {},
      cache = progress.precache_progress;
    const stepInfo =
      progress.step && progress.total_steps
        ? ' · step ' + integer(progress.step) + ' / ' + integer(progress.total_steps)
        : progress.done && progress.total
          ? ' · ' + integer(progress.done) + ' / ' + integer(progress.total)
          : '';
    const detail = progress.variant
      ? (progress.variant === 'base' ? 'Original' : 'Tuned') +
        ' · ' +
        (progress.phase || 'Generating answers').replaceAll('_', ' ') +
        stepInfo
      : cache && progress.phase === 'precaching_frozen_layers'
        ? 'Preparing reusable training data · ' +
          integer(cache.completed_stages) +
          ' / ' +
          integer(cache.total_stages)
        : progress.phase && progress.phase !== 'idle'
          ? progress.phase.replaceAll('_', ' ') + stepInfo
          : '';
    const rows = s.trials.map((t) =>
      tr(
        [
          esc(t.omit ? 'Without ' + t.omit : 'All groups'),
          esc((t.adapter?.layers || []).join(', ')),
          esc(t.adapter?.rank),
          esc(t.lr),
          integer(t.stock) + ' → ' + integer(t.correct) + ' / ' + integer(p.counts.val),
          '+' + integer(t.gained) + ' / −' + integer(t.lost),
          (t.stock_capped == null ? '–' : integer(t.stock_capped)) + ' → ' + integer(t.capped),
          duration(t.seconds),
          `<button data-trial="${esc(t.name)}">Answers</button>`,
        ],
        t.name === s.winner ? 'tune-positive' : '',
      ),
    );
    const effects = (s.contrasts || []).map((c) =>
      tr([
        esc(c.group),
        integer(c.steps),
        integer(c.gained?.length ?? 0),
        integer(c.lost?.length ?? 0),
        c.net > 0 ? 'Helped by ' + integer(c.net) : c.net < 0 ? 'Hurt by ' + integer(-c.net) : 'No net change',
      ]),
    );
    const body = `<div class="panel">
      <div class="row between"><h2>${esc(p.name)} · ${esc(state)}</h2>${s.active ? '<button id="tuneStop">Stop search</button>' : ''}</div>
      <p>${integer(s.trials.length)} trials complete${complete ? '' : ' of up to ' + integer(p.max_trials)} · ${duration(s.elapsed)} elapsed · ${esc(short(p.model))}</p>
      ${s.active ? meter(p.max_trials ? s.trials.length / p.max_trials : 0) + '<p>' + esc(detail) + '</p>' : ''}
      ${s.error ? alertBox(s.error) : ''}
      ${!s.active && !complete ? '<button id="tuneRevise">Review and retry</button>' : ''}
      ${complete ? line('Cache preparation', duration(s.cache_s)) + (s.test ? line('Final check', duration(s['test-answers_s'])) : '') : ''}
    </div>`;
    change(
      'tuneResults',
      (complete ? comparison(s) : '') +
        diagnosisPanel(s) +
        body +
        (effects.length
          ? panel(
              'Which examples helped?',
              '<p>Changes on the same comparison questions when each group is included. Other examples replace it at the same training budget. Small differences can be noise.</p>' +
                table(['Group', 'Updates', 'Fixed', 'Lost', 'Impact'], effects),
            )
          : '') +
        (rows.length
          ? panel(
              'Comparison questions',
              table(
                ['Data', 'Layers', 'Rank', 'Rate', 'Correct', 'Fixed / lost', 'Cut short', 'Time', ''],
                rows,
              ),
            )
          : ''),
    );
    if (id('Stop'))
      id('Stop').onclick = () =>
        modal(
          'Stop this search?',
          '<p>Completed comparisons and reusable cache entries stay on this machine.</p>',
          async () => {
            await call('stop', { id: p.id });
          },
          'Stop search',
        );
    if (id('Check'))
      id('Check').onclick = () =>
        modal(
          'Run the final test?',
          '<p>Compare this adapter against the original model on ' +
            integer(p.counts.test) +
            ' reserved questions. No additional training. The questions can only be used once.</p>',
          async () => {
            results(await call('final', { id: p.id }));
            await history();
          },
          'Run final test',
        );
    if (id('Serve'))
      id('Serve').onclick = () => {
        if (p.instruction && !$('localPrompt').value) $('localPrompt').value = p.instruction + '\n';
        window.runLocal(s.run_dir);
      };
    if (id('Revise'))
      id('Revise').onclick = () => {
        id('Final').checked = false;
        editPlan(p);
      };
    if (s.active) timer = setTimeout(() => poll(p.id, view), 2000);
  }
  async function poll(key, ticket) {
    if (page !== 'Auto-tune' || ticket !== view) return;
    try {
      const s = await call('status', { id: key });
      if (ticket !== view) return;
      results(s, true);
      if (!s.active) await history();
    } catch (e) {
      notice(e.message);
      if (ticket === view) timer = setTimeout(() => poll(key, ticket), 5000);
    }
  }
  function trialDisplay(t) {
    return (
      t.name +
      ' · ' +
      (t.omit ? 'Without ' + t.omit : 'All groups') +
      ' · r' +
      (t.adapter?.rank ?? '?') +
      ' · lr ' +
      t.lr +
      ' (' +
      t.correct +
      ' correct)'
    );
  }
  async function openAnswersModal(initialTrial) {
    const searchId = current.id;
    const trialList = lastStatus?.trials || [];
    const answerBank = new Map();
    answerBank.set(initialTrial, await call('answers', { id: searchId, trial: initialTrial }));
    let primaryTrial = initialTrial,
      peerTrial = '',
      filter = 'all';

    function outcomeOf(r) {
      if (r.before_match === r.after_match) return r.after_match ? 'correct' : 'missed';
      return r.after_match ? 'fixed' : 'lost';
    }
    const labelMap = {
      correct: 'Still correct',
      missed: 'Still missed',
      fixed: 'Fixed',
      lost: 'Lost',
    };
    const toneMap = {
      correct: 'good',
      fixed: 'good',
      missed: 'bad',
      lost: 'bad',
    };
    const extractQ = (r) => (window.questionText ? window.questionText(r.prompt) : r.prompt);

    function renderModalBody() {
      const answers = answerBank.get(primaryTrial) || [];
      const peerAnswers = peerTrial ? answerBank.get(peerTrial) || [] : null;
      const items = answers.map((r, i) => {
        const peer = peerAnswers?.[i] || null;
        const outcome = outcomeOf(r);
        const diag =
          !r.after_match && window.classifyFailure
            ? window.classifyFailure(r.expected, r.after, Boolean(r.after_capped), r.prompt)
            : null;
        const differs = Boolean(peer && (peer.after !== r.after || peer.after_capped !== r.after_capped));
        return { i, r, peer, outcome, diag, differs, capped: Boolean(r.after_capped || r.before_capped || peer?.after_capped) };
      });
      const clusters = new Map();
      for (const x of items) {
        if (x.diag && x.diag.code !== 'match') {
          clusters.set(x.diag.label, [x.diag.tone, (clusters.get(x.diag.label)?.[1] || 0) + 1]);
        }
      }
      const clusterRow = clusters.size
        ? '<div class="row">' +
          [...clusters.entries()]
            .map(([lbl, [tone, n]]) => `<span class="diag-tag ${esc(tone)}">${esc(lbl)} · ${integer(n)}</span>`)
            .join('') +
          '</div>'
        : '';
      const filterDefs = [
        ['all', 'All', items.length],
        ['lost', 'Lost', items.filter((x) => x.outcome === 'lost').length],
        ['missed', 'Still missed', items.filter((x) => x.outcome === 'missed').length],
        ['fixed', 'Fixed', items.filter((x) => x.outcome === 'fixed').length],
        ['capped', 'Cut short', items.filter((x) => x.capped).length],
        ...(peerAnswers ? [['diff', 'Trials differ', items.filter((x) => x.differs).length]] : []),
      ];
      const pills = window.filterBarHtml
        ? window.filterBarHtml(filterDefs, filter, 'data-tune-filter')
        : '';
      const visible = items.filter(
        (x) =>
          filter === 'all' ||
          (filter === 'lost' && x.outcome === 'lost') ||
          (filter === 'missed' && x.outcome === 'missed') ||
          (filter === 'fixed' && x.outcome === 'fixed') ||
          (filter === 'capped' && x.capped) ||
          (filter === 'diff' && x.differs),
      );
      const otherTrials = trialList.filter((t) => t.name !== primaryTrial);
      const peerSelect =
        otherTrials.length > 0
          ? '<div class="fields"><label>Inspecting trial<select id="tunePrimaryTrial">' +
            opts(trialList.map((t) => [t.name, trialDisplay(t)])) +
            '</select></label><label>Compare against trial<select id="tunePeerTrial">' +
            opts([['', 'Original model only'], ...otherTrials.map((t) => [t.name, trialDisplay(t)])]) +
            '</select></label></div>'
          : '';
      const listHtml = visible.length
        ? visible
            .map(({ i, r, peer, outcome, diag }) => {
              const qText = extractQ(r);
              const peerOutcome = peer ? outcomeOf(peer) : '';
              return `<details ${visible.length <= 6 || outcome === 'lost' ? 'open' : ''}><summary><span class="diag-tag ${toneMap[outcome]}">${labelMap[outcome]}</span> ${diag ? window.diagBadge(diag) + ' ' : ''}${peer ? `<span class="diag-tag ${toneMap[peerOutcome]}">Peer: ${labelMap[peerOutcome]}</span> ` : ''}Q${i + 1} · ${esc(qText.slice(0, 110))}</summary>
                <pre>${esc(qText)}</pre>
                <div class="trial-compare-grid">
                  <div><strong>Expected</strong><pre>${esc(r.expected)}</pre></div>
                  <div><strong>Original</strong>${r.before_capped ? ' <span class="warn">(cut short)</span>' : ''}<pre>${esc(r.before || '(empty)')}</pre></div>
                  <div><strong>${esc(primaryTrial)}</strong>${r.after_capped ? ' <span class="warn">(cut short)</span>' : ''}<pre>${esc(r.after || '(empty)')}</pre></div>
                  ${peer ? `<div><strong>${esc(peerTrial)}</strong>${peer.after_capped ? ' <span class="warn">(cut short)</span>' : ''}<pre>${esc(peer.after || '(empty)')}</pre></div>` : ''}
                </div>
                ${!r.after_match ? `<div class="row"><button type="button" data-tune-correct="${i}">Add correction in Lab</button></div>` : ''}</details>`;
            })
            .join('')
        : '<p class="muted">No answers match this filter.</p>';

      $('promptTitle').textContent = 'Generated answers · ' + primaryTrial;
      $('promptBody').innerHTML = peerSelect + pills + clusterRow + listHtml;
      if ($('tunePrimaryTrial')) {
        $('tunePrimaryTrial').value = primaryTrial;
        $('tunePrimaryTrial').onchange = async (ev) => {
          const next = ev.target.value;
          if (!answerBank.has(next)) answerBank.set(next, await call('answers', { id: searchId, trial: next }));
          primaryTrial = next;
          if (peerTrial === primaryTrial) peerTrial = '';
          renderModalBody();
        };
      }
      if ($('tunePeerTrial')) {
        $('tunePeerTrial').value = peerTrial;
        $('tunePeerTrial').onchange = async (ev) => {
          const next = ev.target.value;
          if (next && !answerBank.has(next)) {
            answerBank.set(next, await call('answers', { id: searchId, trial: next }));
          }
          peerTrial = next;
          if (!peerTrial && filter === 'diff') filter = 'all';
          renderModalBody();
        };
      }
      $('promptBody').onclick = (ev) => {
        const fBtn = ev.target.closest('button[data-tune-filter]');
        if (fBtn) {
          filter = fBtn.dataset.tuneFilter;
          renderModalBody();
          return;
        }
        const cBtn = ev.target.closest('button[data-tune-correct]');
        if (cBtn) {
          const row = (answerBank.get(primaryTrial) || [])[Number(cBtn.dataset.tuneCorrect)];
          if (row) {
            $('dialog').close();
            window.openFeedbackCorrection?.({
              source: (current?.name || 'Auto-tune') + ' · ' + primaryTrial,
              prompt: extractQ(row),
              expected: row.expected,
              rejected: row.after,
            });
          }
        }
      };
    }

    modal('Generated answers · ' + primaryTrial, '<p class="muted">Loading…</p>', async () => {}, 'Done', true);
    renderModalBody();
  }
  id('Results').onclick = (e) => {
    const trial = e.target.closest('button')?.dataset.trial;
    if (!trial) return;
    attempt(() => openAnswersModal(trial));
  };
  function fresh() {
    files = [];
    excluded = [];
    current = null;
    lastStatus = null;
    draftPlan = null;
    id('Name').value = 'My examples';
    id('Instruction').value = '';
    id('Format').value = 'plain';
    id('Depth').value = 'balanced';
    id('Tokens').value = '';
    id('Final').checked = false;
    sources();
    step(0);
  }
  id('History').onchange = () =>
    attempt(async () => {
      const key = id('History').value;
      if (!key) return;
      const s = await call('status', { id: key });
      if (s.state === 'Ready') review(s.plan);
      else results(s);
    });
  id('New').onclick = () => {
    if (files.length)
      modal(
        'Start a new search?',
        '<p>Replace this draft. Saved versions and searches stay available.</p>',
        fresh,
        'New search',
      );
    else fresh();
  };
  window.tuneVersion = (version) =>
    attempt(async () => {
      const saved = await call('saved', { version });
      const useVersion = () => {
        show('Auto-tune');
        fresh();
        files = [saved];
        id('Name').value = saved.name.replace(/^tune-/, '');
        id('Final').checked = false;
        sources();
        map();
        step(1);
      };
      if (files.length && stage < 2)
        modal(
          'Use these examples?',
          '<p>This replaces your current Auto-tune draft.</p>',
          useVersion,
          'Use examples',
        );
      else useVersion();
    });
  window.showTuning = () =>
    attempt(async () => {
      clearTimeout(timer);
      const [, list] = await Promise.all([options(), history()]);
      id('Model').onchange();
      if (stage === 0 && !files.length && !current) {
        const activeSearch = (list || []).find((p) => p.state === 'Running');
        if (activeSearch) {
          id('History').value = activeSearch.id;
          results(await call('status', { id: activeSearch.id }));
          return;
        }
      }
      if (stage === 3 && current) await poll(current.id, view);
    });
  step(0);
})();
