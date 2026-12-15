'use strict';
(() => {
  const call = (op, body = {}) => api('autotune/' + op, body);
  const id = (key) => $('tune' + key);
  let files = [],
    excluded = [],
    draftPlan = null,
    stage = 0,
    current = null,
    timer,
    view = 0;
  const stages = ['Pick', 'Prepare', 'Review', 'Results'];
  const score = (a, b, n) => `<div class="tune-score">${a} → <span>${b}</span> / ${n} correct</div>`;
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
    id('Model').value = p.model;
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
    return `<div class="panel"><h2>${headline}</h2>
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
    const p = (current = s.plan);
    const complete = s.state === 'Complete';
    const state = s.state.startsWith('Running ') ? 'Comparing settings' : s.state;
    const progress = s.progress,
      cache = progress.precache_progress;
    const detail = progress.variant
      ? (progress.variant === 'base' ? 'Original' : 'Tuned') +
        ' · ' +
        (progress.phase || 'Generating answers').replaceAll('_', ' ')
      : cache && progress.phase === 'precaching_frozen_layers'
        ? 'Preparing reusable training data · ' + cache.completed_stages + ' / ' + cache.total_stages
        : progress.phase && progress.phase !== 'idle'
          ? progress.phase.replaceAll('_', ' ')
          : '';
    const rows = s.trials.map((t) =>
      tr(
        [
          esc(t.omit ? 'Without ' + t.omit : 'All groups'),
          esc(t.adapter.layers.join(', ')),
          t.adapter.rank,
          t.lr,
          t.stock + ' → ' + t.correct + ' / ' + p.counts.val,
          '+' + t.gained + ' / −' + t.lost,
          (t.stock_capped ?? '–') + ' → ' + t.capped,
          duration(t.seconds),
          `<button data-trial="${esc(t.name)}">Answers</button>`,
        ],
        t.name === s.winner ? 'tune-positive' : '',
      ),
    );
    const effects = (s.contrasts || []).map((c) =>
      tr([
        esc(c.group),
        c.steps,
        c.gained.length,
        c.lost.length,
        c.net > 0 ? 'Helped by ' + c.net : c.net < 0 ? 'Hurt by ' + -c.net : 'No net change',
      ]),
    );
    const body = `<div class="panel">
      <div class="row between"><h2>${esc(p.name)} · ${esc(state)}</h2>${s.active ? '<button id="tuneStop">Stop search</button>' : ''}</div>
      <p>${s.trials.length} trials complete${complete ? '' : ' of up to ' + p.max_trials} · ${duration(s.elapsed)} elapsed · ${esc(short(p.model))}</p>
      ${s.active ? meter((100 * s.trials.length) / p.max_trials) + '<p>' + esc(detail) + '</p>' : ''}
      ${s.error ? alertBox(s.error) : ''}
      ${!s.active && !complete ? '<button id="tuneRevise">Review and retry</button>' : ''}
      ${complete ? line('Cache preparation', duration(s.cache_s)) + (s.test ? line('Final check', duration(s['test-answers_s'])) : '') : ''}
    </div>`;
    change(
      'tuneResults',
      (complete ? comparison(s) : '') +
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
          '<p>Completed comparisons and reusable cache entries stay on this Mac.</p>',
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
            p.counts.test +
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
  id('Results').onclick = (e) => {
    const trial = e.target.closest('button')?.dataset.trial;
    if (!trial) return;
    attempt(async () => {
      const answers = await call('answers', { id: current.id, trial });
      const label = (r) =>
        r.before_match === r.after_match
          ? r.after_match
            ? 'Still correct'
            : 'Still missed'
          : r.after_match
            ? 'Fixed'
            : 'Lost';
      const question = (r) =>
        r.prompt
          .split('<|im_start|>user\n')
          .pop()
          .split('<|message_user|><|content_text|>')
          .pop()
          .split(/<\|im_end\|>|<\|end_message\|>/)[0];
      const html = answers
        .map(
          (r) => `<details><summary>${label(r)} · ${esc(question(r).slice(0, 150))}</summary>
        <pre>${esc(question(r))}</pre>${line('Expected', r.expected)}${line('Original', r.before + (r.before_capped ? ' (cut short)' : ''))}${line('Tuned', r.after + (r.after_capped ? ' (cut short)' : ''))}</details>`,
        )
        .join('');
      modal('Generated answers', html, async () => {}, 'Done');
    });
  };
  function fresh() {
    files = [];
    excluded = [];
    current = null;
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
      await Promise.all([options(), history()]);
      id('Model').onchange();
      if (stage === 3 && current) await poll(current.id, view);
    });
  step(0);
})();
