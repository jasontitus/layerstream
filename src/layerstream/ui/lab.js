'use strict';

// Shared helpers come from the Observatory shell. No inference or grading on page load.
(() => {
  const call = (path, body = {}) => api('lab/' + path, body);
  let catalog,
    result,
    compareFilter = 'all',
    activePane = 'Compare',
    review,
    pendingFeedback = null,
    revision = 0;
  const protectedIds = new Set();
  const panes = ['Compare', 'Attribution', 'Playground', 'Feedback', 'Adapters'];
  const val = (id) => $(id).value.trim();
  const html = (id, content) => {
    $(id).innerHTML = content;
  };
  const shortID = (value) => String(value ?? '').slice(0, 8);
  const modelName = (path) => esc(String(path ?? '').split('/').pop());
  const button = (label, key, value, cls = '') =>
    '<button class="' + esc(cls) + '" data-' + key + '="' + esc(value) + '">' + esc(label) + '</button>';
  const details = (label, value) =>
    '<details><summary>' + esc(label) + '</summary><pre>' + esc(value) + '</pre></details>';
  const json = (value) => JSON.stringify(value, null, 2);
  function guarded(fn) {
    return async (e) => {
      const b = e?.target?.closest('button');
      if (b) b.disabled = true;
      try {
        await fn(e);
      } catch (error) {
        toast(error.message, true);
      } finally {
        if (b) b.disabled = false;
      }
    };
  }

  function selectPane(name) {
    activePane = name;
    for (const key of panes) $('lab' + key).hidden = key !== name;
    if (name === 'Attribution' && catalog) window.showAttribution?.(catalog.candidates);
    $('labNav')
      .querySelectorAll('button')
      .forEach((b) => b.classList.toggle('primary', b.dataset.pane === name));
  }

  const endpoint = (key, label, name, port) =>
    '<div class="fields"><label>' +
    esc(label) +
    ' · model ID<input id="' +
    esc(key) +
    'Model" placeholder="Model loaded by server" value="' +
    esc(name) +
    '"></label>' +
    '<label>Local API<input id="' +
    esc(key) +
    'URL" value="http://127.0.0.1:' +
    Number(port) +
    '/v1"></label></div>';
  const target = (key) => ({ url: val(key + 'URL'), model: val(key + 'Model') });
  const grading =
    '<details><summary>Grade the answers</summary>' +
    '<div class="fields"><label>Rule<select id="labRule">' +
    opts([
      ['none', 'Human review only'],
      ['exact', 'Exact text'],
      ['contains', 'Contains text'],
      ['number', 'Numeric tolerance'],
      ['json', 'JSON object'],
      ['judge', 'Local rubric judge'],
    ]) +
    '</select></label><label id="labToleranceBox" hidden>Absolute tolerance<input type="number" value="0" min="0" step="any" id="labTolerance"></label></div>' +
    '<label id="labReferenceBox" hidden><span id="labReferenceLabel"></span><textarea id="labReference" rows="2"></textarea></label>' +
    '<div id="labJudgeBox" hidden><label>Scoring rubric<textarea id="labRubric" rows="2"></textarea></label>' +
    endpoint('labJudge', 'Judge', '', 8001) +
    '<p>This sends the prompt, reference, rubric and both answers to the local judge. Review its recommendations before acting.</p></div></details>';
  const playground =
    panel(
      'Ask two models',
      '<p>Use models already loaded by a local OpenAI-compatible server, such as Sushi. The server’s model IDs determine which weights answer.</p>' +
        '<details open><summary>Models</summary>' +
        endpoint('labA', 'A', 'base', 8000) +
        endpoint('labB', 'B', 'tuned', 8000) +
        '<label>Maximum reply tokens<input type="number" min="1" max="1024" value="128" id="labTokens"></label></details>' +
        '<div class="fields"><label class="wide">Question<textarea id="labPrompt" rows="3"></textarea></label></div>' +
        grading +
        '<button class="primary full" id="labGenerate">Send to local models</button>',
    ) + '<div id="labAnswers"></div>';

  function init() {
    html(
      'lab',
      '<div class="row between"><h1>Lab</h1><button id="labReload">Refresh</button></div>' +
        '<div class="row" id="labNav">' +
        panes.map((p) => button(p, 'pane', p)).join('') +
        '</div><p></p>' +
        '<div id="labCompare">' +
        panel(
          'Compare final adapters',
          '<label>Reference run<select id="labSource"></select></label>' +
            '<p>Choose up to eight runs sharing a model and validation questions.</p><div class="fields" id="labRuns"></div>' +
            '<details><summary>Acceptance rules</summary><div class="fields">' +
            '<label>Minimum exact matches (%)<input id="labMin" type="number" min="0" max="100" value="50" step="any"></label>' +
            '<label>Maximum mean loss change<input id="labDelta" type="number" value="0" step="any"></label></div>' +
            '<label class="check"><input id="labRequireTest" type="checkbox">Also require the latest independent score to meet the minimum</label>' +
            '<p>Loss change compares each adapter with its frozen base. Mark questions to protect correct base answers.</p></details>' +
            '<button id="labCompareBtn" class="primary full">Compare</button>',
        ) +
        '<div id="labScores"></div></div><div id="labAttribution" hidden></div><div id="labPlayground" hidden>' +
        playground +
        '</div>' +
        '<div id="labFeedback" hidden>' +
        '<details id="production"></details>' +
        panel(
          'Record feedback',
          '<p>Review a real response or bring a result from Playground. Only save material you are allowed to use.</p>' +
            '<div class="fields"><label>Source or model<input id="labSourceLabel" maxlength="256"></label>' +
            '<label>Reviewer<input id="labReviewer" maxlength="100"></label>' +
            '<label class="wide">Question<textarea id="labReviewPrompt" rows="2"></textarea></label>' +
            '<label class="wide">Use as<select id="labUse">' +
            opts([
              ['annotation', 'Review note only'],
              ['sft', 'Training correction'],
              ['dpo', 'Preference pair'],
              ['regression', 'Regression question'],
            ]) +
            '</select></label>' +
            '<label class="wide">Preferred or corrected answer<textarea id="labCorrect" rows="3"></textarea></label>' +
            '<label class="wide" id="labRejectedBox" hidden>Rejected answer<textarea id="labRejected" rows="3"></textarea></label>' +
            '<label class="wide">Review note<input id="labNote" maxlength="1000"></label></div>' +
            '<button id="labSave" class="primary">Save review</button>',
        ) +
        panel(
          'Reviewed collections',
          '<p>Export a separate JSONL file, then import the path in Data. Combine it with your other examples before saving the dataset.</p><div class="row">' +
            button('Corrections', 'export', 'sft') +
            button('Preferences', 'export', 'dpo') +
            button('Regressions', 'export', 'regression') +
            '</div><div id="labExportPath"></div>',
        ) +
        '<div id="labReviews"></div></div>' +
        '<div id="labAdapters" hidden></div>',
    );

    window.showProduction?.();
    $('labNav').onclick = (e) => {
      if (e.target.dataset.pane) selectPane(e.target.dataset.pane);
    };
    $('labReload').onclick = guarded(refresh);
    $('labSource').onchange = resetRuns;
    $('labRuns').onchange = invalidate;
    $('labRequireTest').onchange = $('labMin').oninput = $('labDelta').oninput = () => invalidate(true);
    $('labCompareBtn').onclick = guarded(() => compare(false));
    $('labScores').onchange = guarded(async (e) => {
      const pid = e.target.dataset.protect;
      if (pid) {
        if (e.target.checked) protectedIds.add(pid);
        else protectedIds.delete(pid);
        await compare(true);
      }
    });
    $('labScores').onclick = guarded(async (e) => {
      const d = e.target.closest('button')?.dataset;
      if (!d) return;
      if (d.labFilter) {
        compareFilter = d.labFilter;
        if (result) renderComparisonMatrix(result);
        return;
      }
      if (d.evalRun) {
        selectRun(d.evalRun);
        show('Evaluations');
        return;
      }
      if (d.publish) publish(Number(d.publish));
      if (d.report) download(result);
    });
    $('labRule').onchange = () => {
      const rule = val('labRule');
      $('labReferenceBox').hidden = rule === 'none';
      $('labReferenceLabel').textContent =
        rule === 'json' ? 'Required top-level keys · comma separated' : 'Reference answer';
      $('labJudgeBox').hidden = rule !== 'judge';
      $('labToleranceBox').hidden = rule !== 'number';
    };
    $('labGenerate').onclick = guarded(generate);
    $('labUse').onchange = () => {
      $('labRejectedBox').hidden = val('labUse') !== 'dpo';
    };
    $('labAnswers').onclick = (e) => {
      if (e.target.dataset.prefer) prefer(e.target.dataset.prefer);
    };
    $('labSave').onclick = guarded(saveFeedback);
    const exportFeedback = guarded(async (e) => {
      const data = await call('export', { kind: e.target.dataset.export });
      html(
        'labExportPath',
        '<p>' +
          integer(data.count) +
          ' rows</p><pre>' +
          esc(data.path) +
          '</pre>' +
          button('Use path in Data', 'loadpath', data.path),
      );
    });
    $('labFeedback').onclick = (e) => {
      if (e.target.dataset.export) return exportFeedback(e);
    };
    $('labExportPath').onclick = (e) => {
      if (!e.target.dataset.loadpath) return;
      show('Data');
      $('source').value = e.target.dataset.loadpath;
      $('source').focus();
    };
    $('labAdapters').onclick = (e) => {
      const d = e.target.dataset;
      if (d.rollback)
        modal(
          'Restore previous adapter?',
          '<p>This changes the local active pointer for the same base model.</p>',
          async () => {
            await call('rollback', { active: d.rollback });
            await refresh();
            toast('Previous release restored');
          },
          'Restore',
        );
      if (d.record) download(catalog.releases.find((item) => item.id === d.record));
    };
  }

  function download(data) {
    if (!data) return;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([json(data)], { type: 'application/json' }));
    a.download = 'layerstream-' + (data.id || 'comparison') + '.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function invalidate(keep = false) {
    revision++;
    result = null;
    if (keep && $('labScores').querySelector('[data-protect]')) {
      $('labScores')
        .querySelectorAll('button')
        .forEach((b) => (b.disabled = true));
      $('labPending').textContent = 'Rules changed. Compare again to apply.';
    } else html('labScores', '');
  }

  function resetRuns() {
    protectedIds.clear();
    invalidate();
    const item = catalog.candidates.find((x) => x.run_dir === val('labSource'));
    $('labCompareBtn').disabled = !item;
    if (!item) {
      html(
        'labRuns',
        '<p class="wide">Finish a supervised run with a question bank to compare adapters.</p>',
      );
      return;
    }
    const rows = [
      item,
      ...catalog.candidates.filter(
        (r) => r.run_dir !== item.run_dir && r.bank_id === item.bank_id && r.model === item.model,
      ),
    ];
    html(
      'labRuns',
      rows
        .map(
          (r, i) =>
            '<label class="check"><input type="checkbox" data-path="' +
            esc(r.run_dir) +
            '" ' +
            (i < 8 ? 'checked ' : '') +
            (i === 0 ? 'disabled ' : '') +
            '>' +
            esc(r.name) +
            '</label>',
        )
        .join(''),
    );
  }

  function renderComparisonMatrix(value) {
    const items = value.runs,
      qs = value.questions,
      runs = value.paths;
    const preserved = new Set([...protectedIds, ...(value.rules?.preserve || [])]);
    const summary = table(
      [
        'Adapter',
        'Step',
        'Training rows',
        'Exact',
        'Independent',
        'Mean loss Δ',
        'Peak GiB',
        'Elapsed',
        'Acceptance',
      ],
      items.map((r, i) => {
        const candidate = catalog?.candidates.find((x) => x.run_dir === runs[i]);
        const formats = candidate?.formats || [];
        return tr([
          esc(r.name) + ' ' + button('Evaluate', 'eval-run', runs[i]),
          integer(r.step),
          integer(r.training),
          integer(r.exact) + ' / ' + integer(qs.length),
          r.heldout ? integer(r.heldout.exact) + ' / ' + integer(r.heldout.count) : '—',
          fmt(r.delta, 4),
          fmt(r.peak),
          duration(r.elapsed),
          r.blocked.length
            ? '<div class="warn break">' + esc(r.blocked.join(' · ')) + '</div>'
            : '<span class="good">Pass</span> ' +
              (formats.length ? button('Promote', 'publish', String(i)) : 'No local export'),
        ]);
      }),
    );
    const annotated = qs.map((q, i) => {
      const lost = items.some((r) => r.baseline[i].exact && !r.scores[i].exact);
      const allMissed = items.every((r) => !r.scores[i].exact);
      const differ = items.length > 1 && new Set(items.map((r) => r.scores[i].exact)).size > 1;
      return { q, i, lost, allMissed, differ };
    });
    const filterDefs = [
      ['all', 'All', annotated.length],
      ['lost', 'Lost match', annotated.filter((x) => x.lost).length],
      ['missed', 'Missed by all', annotated.filter((x) => x.allMissed).length],
      ...(items.length > 1
        ? [['differ', 'Candidates differ', annotated.filter((x) => x.differ).length]]
        : []),
    ];
    const pills = window.filterBarHtml
      ? window.filterBarHtml(filterDefs, compareFilter, 'data-lab-filter')
      : '';
    const visible = annotated.filter(
      (x) =>
        compareFilter === 'all' ||
        (compareFilter === 'lost' && x.lost) ||
        (compareFilter === 'missed' && x.allMissed) ||
        (compareFilter === 'differ' && x.differ),
    );
    const questionRows = visible.map(({ q, i }) => {
      const clean = window.questionText
        ? window.questionText(q.prompt)
        : q.prompt.split('<|im_start|>user\n').at(-1).split('<|im_end|>')[0];
      return tr([
        '<input type="checkbox" aria-label="Protect question ' +
          (i + 1) +
          '" data-protect="' +
          esc(q.id) +
          '" ' +
          (preserved.has(q.id) ? 'checked' : '') +
          '>',
        '<div class="break">' +
          details(
            i + 1 + '. ' + (clean.slice(0, 68) || 'Text sample'),
            q.prompt + '\n\nReference\n' + q.answer,
          ) +
          '</div>',
        ...items.map((r) => {
          const s = r.scores[i],
            was = r.baseline[i].exact;
          const status = s.exact ? (was ? 'Correct' : 'New match') : was ? 'Lost match' : 'Missed';
          return (
            '<span class="' +
            (s.exact ? 'good' : was ? 'bad' : 'muted') +
            '">' +
            status +
            '</span><br>' +
            fmt(r.baseline[i].nll, 3) +
            ' → ' +
            fmt(s.nll, 3)
          );
        }),
      ]);
    });
    const question = visible.length
      ? table(['Protect', 'Question', ...items.map((r) => r.name)], questionRows)
      : '<p class="muted">No questions match this filter.</p>';
    html(
      'labScores',
      panel(
        'Acceptance report',
        '<p id="labPending" class="warn"></p>' +
          summary +
          '<p>Each question has equal weight. Lower loss is better. Exact measures all next tokens along the reference answer, including the ending. Check separate test results before promotion.</p>' +
          button('Download report', 'report', 'yes'),
      ) +
        panel(
          'Question by question',
          '<p>Loss runs from each frozen base to its adapter. Protect a question to reject adapters that lose a correct match.</p>' +
            pills +
            question,
        ),
    );
  }

  async function compare(keepFilter = false) {
    const runs = [...$('labRuns').querySelectorAll('input:checked')].map((el) => el.dataset.path);
    const rules = {
      require_test: $('labRequireTest').checked,
      minimum: val('labMin'),
      loss_change: val('labDelta'),
      preserve: [...protectedIds],
    };
    invalidate(true);
    const current = revision;
    if (!rules.minimum || !rules.loss_change) throw Error('Set both acceptance thresholds');
    const value = await call('matrix', { runs, rules });
    if (revision !== current) return;
    const validQuestionIds = new Set((value.questions || []).map((q) => q.id));
    for (const id of [...protectedIds]) {
      if (!validQuestionIds.has(id)) protectedIds.delete(id);
    }
    value.paths = runs;
    result = value;
    if (!keepFilter) compareFilter = 'all';
    renderComparisonMatrix(value);
  }

  function publish(i) {
    if (!result) return;
    const report = result,
      row = report.runs[i],
      run = report.paths[i];
    const formats = row.heldout
      ? [row.heldout.format]
      : catalog?.candidates.find((x) => x.run_dir === run)?.formats || [];
    if (!formats.length) throw Error('No local adapter export found for this run');
    const previous = catalog.active[row.model] || null;
    modal(
      'Promote ' + row.name + '?',
      '<p>Copy this export into the local library and change its active version. Your inference server will continue to use whichever weights it has loaded.</p>' +
        '<label>Format<select id="labFormat">' +
        opts(formats) +
        '</select></label><label>Release notes<textarea maxlength="500" rows="3" id="labNotes"></textarea></label>',
      async () => {
        await call('promote', {
          run,
          format: val('labFormat'),
          notes: val('labNotes'),
          step: row.step,
          bank: row.bank,
          updated: row.updated,
          heldout: row.heldout,
          previous,
          rules: report.rules,
        });
        await refresh();
        selectPane('Adapters');
        toast('New adapter registered');
      },
      'Promote',
    );
  }

  async function generate() {
    const prompt = val('labPrompt'),
      tokens = Number(val('labTokens'));
    const targets = [target('labA'), target('labB')];
    if (!prompt || targets.some((x) => !x.model || !x.url))
      throw Error('Enter a question, model IDs and both server addresses');
    const rule = {
      kind: val('labRule'),
      reference: val('labReference'),
      tolerance: val('labTolerance'),
      prompt,
      judge: target('labJudge'),
      rubric: val('labRubric'),
    };
    if (rule.kind === 'judge' && (!rule.rubric || !rule.judge.model))
      throw Error('Enter a judge model and scoring rubric');
    review = null;
    $('labAnswers').textContent = 'Waiting for the two local services…';
    const answers = await Promise.all(
      targets.map(async (target) => {
        const item = { model: target.model };
        try {
          item.output = (await call('chat', { prompt, target, tokens })).output;
          if (rule.kind !== 'none') item.grade = (await call('grade', { output: item.output, rule })).result;
        } catch (e) {
          item.error = e.message;
        }
        return item;
      }),
    );
    review = { prompt, answers };
    html(
      'labAnswers',
      details('Question sent', prompt) +
        '<div class="charts">' +
        answers
          .map((a, i) =>
            panel(
              (i ? 'B · ' : 'A · ') + a.model,
              (a.output ? '<pre>' + esc(a.output) + '</pre>' : '') +
                (a.grade
                  ? line('Grade', a.grade.passed ? 'Pass' : 'Fail') +
                    (a.grade.reason ? '<p>' + esc(a.grade.reason) + '</p>' : '')
                  : '') +
                (a.error ? alertBox(a.error) : '') +
                (a.output ? button('Review this answer', 'prefer', i ? 'B' : 'A') : ''),
            ),
          )
          .join('') +
        '</div>',
    );
  }

  function prefer(id) {
    if (!review) return;
    const index = id === 'B' ? 1 : 0;
    const winner = review.answers[index],
      other = review.answers[1 - index];
    $('labSourceLabel').value = winner.model;
    $('labReviewPrompt').value = review.prompt;
    $('labCorrect').value = winner.output;
    $('labRejected').value = other.output || '';
    $('labUse').value = 'annotation';
    $('labUse').onchange();
    $('labNote').value = other.output ? 'Preferred ' + id + ' over ' + other.model : '';
    selectPane('Feedback');
    $('labCorrect').focus();
  }

  async function saveFeedback() {
    const item = {
      source: val('labSourceLabel'),
      reviewer: val('labReviewer'),
      kind: val('labUse'),
      prompt: val('labReviewPrompt'),
      answer: val('labCorrect'),
      rejected: val('labUse') === 'dpo' ? val('labRejected') : '',
      note: val('labNote'),
    };
    await call('feedback', item);
    for (const id of ['labReviewPrompt', 'labCorrect', 'labRejected', 'labNote']) $(id).value = '';
    $('labUse').value = 'annotation';
    $('labUse').onchange();
    await refresh();
    toast('Review saved');
  }

  function drawReviews() {
    html(
      'labReviews',
      panel(
        'Latest reviews',
        line('Total', integer(catalog.reviewed)) +
          catalog.feedback
            .map((x) =>
              details(
                [date(x.created), x.kind, x.reviewer, x.prompt.slice(0, 64)].filter(Boolean).join(' · '),
                [x.source, x.prompt, x.answer, x.rejected ? 'Rejected\n' + x.rejected : '', x.note]
                  .filter(Boolean)
                  .join('\n\n'),
              ),
            )
            .join(''),
      ),
    );
  }

  function drawRegistry() {
    const history = catalog.history;
    html(
      'labAdapters',
      panel(
        'Active adapters',
        '<p>Promote a candidate that passes Compare. This library stores a copy of its adapter files and an active pointer per base model. Use Serve on this computer below, or load this folder in a compatible server.</p>' +
          (catalog.releases
            .filter((r) => r.id === catalog.active[r.model])
            .map((r) => {
              const previous = history.findLast((h) => h.model === r.model)?.previous;
              return (
                line(r.run + ' · ' + r.format, shortID(r.id)) +
                '<p>' +
                modelName(r.model) +
                '</p><pre>' +
                esc(r.path) +
                '</pre>' +
                (previous ? button('Restore ' + previous.slice(0, 8), 'rollback', r.id) : '')
              );
            })
            .join('') || '<p>No active adapters yet.</p>'),
      ) +
        panel(
          'Release history',
          catalog.releases
            .map(
              (r) =>
                '<div class="row between line"><div>' +
                details(r.run + ' · ' + shortID(r.id) + ' · ' + date(r.created), json(r)) +
                '</div>' +
                button('Manifest', 'record', r.id) +
                '</div>',
            )
            .join('') + details('Activity log', json(history)),
        ) +
        '<details id="deployment"></details>',
    );
    window.showDeployment?.();
  }

  async function refresh() {
    const data = await call('catalog');
    catalog = data;
    if (activePane === 'Attribution') window.showAttribution?.(catalog.candidates);
    const choices = data.candidates.map((r) => [r.run_dir, r.name]);
    updateSelect($('labSource'), opts(choices), choices.some(([id]) => id === selected) ? selected : null);
    resetRuns();
    drawReviews();
    drawRegistry();
  }

  function applyPendingFeedback() {
    if (!pendingFeedback || !$('labNav')) return;
    const item = pendingFeedback;
    pendingFeedback = null;
    $('labSourceLabel').value = item.source || '';
    $('labReviewPrompt').value = item.prompt || '';
    $('labCorrect').value = item.expected || '';
    $('labRejected').value = item.rejected || '';
    $('labUse').value = item.expected ? 'sft' : 'annotation';
    $('labUse').onchange();
    $('labNote').value = item.rejected ? 'Model output: ' + String(item.rejected).slice(0, 320) : '';
    selectPane('Feedback');
    $('labCorrect').focus();
  }

  window.prefillLabFeedback = (item) => {
    pendingFeedback = item;
    if ($('labNav')) applyPendingFeedback();
  };

  window.traceAttribution = async (runDir, peerDir = '', questionIndex = null) => {
    window.requestAttributionTrace?.(runDir, peerDir, questionIndex);
    activePane = 'Attribution';
    await window.showLab();
  };

  window.showLab = guarded(async () => {
    if (!$('labNav')) init();
    selectPane(activePane);
    await refresh();
    applyPendingFeedback();
  });
})();
