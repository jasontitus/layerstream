'use strict';
(() => {
  let data,
    ticket = 0;
  const put = (id, text) => {
    $(id).innerHTML = text;
  };
  const delta = (v) => (v > 0 ? '+' : '') + fmt(v, 6);
  const question = (s) =>
    window.questionText ? window.questionText(s) : String(s ?? '').split('<|im_start|>user\n').at(-1).split('<|im_end|>')[0];
  let pendingTrace = null;
  function preview(key, row, count = 1) {
    let label = key.slice(0, 12);
    if (row) {
      const pos = /^row_(\d+)$/.exec(row.ids[0]);
      if (pos) label = 'Training row ' + (Number(pos[1]) + 1);
      label += ' · ' + (question(row.prompt) || row.answer).slice(0, 90);
    }
    return (
      '<details><summary>' +
      esc(label) +
      (count > 1 ? ' × ' + integer(count) : '') +
      '</summary><pre>' +
      esc([row?.prompt, row?.answer, row?.ids.join(', '), key].filter(Boolean).join('\n')) +
      '</pre>' +
      (row?.version
        ? '<button data-version="' +
          esc(row.version) +
          '" data-index="' +
          integerRaw(row.index) +
          '">Find in Data</button>'
        : '') +
      '</details>'
    );
  }
  const integerRaw = (n) => (Number.isSafeInteger(n) ? String(n) : '');
  function evidence(title, groups) {
    if (!groups.length) return '';
    return panel(
      title,
      table(
        ['Examples seen together', 'Mean loss change', 'Intervals', 'Exact matches'],
        groups.map((g) =>
          tr([
            '<div class="break">' +
              (g.unique > 1 ? '<strong>Group of ' + integer(g.unique) + '</strong>' : '') +
              g.examples.map(([k, n]) => preview(k, data.previews[k], n)).join('') +
              (g.unique > g.examples.length ? 'Showing the first 12 keys' : '') +
              '</div>',
            delta(g.delta),
            '<details><summary>' +
              integer(g.better) +
              ' better · ' +
              integer(g.worse) +
              ' worse · ' +
              integer(g.intervals) +
              ' total</summary>' +
              g.steps.map(([a, b]) => 'Step ' + integer(a) + ' → ' + integer(b)).join('<br>') +
              (g.intervals > 8 ? '<br>First 8 shown' : '') +
              '</details>',
            integer(g.gains) + ' gained · ' + integer(g.losses) + ' lost',
          ]),
        ),
      ),
    );
  }
  function rankingPanel(rawRanking, recs = []) {
    const rows = Array.isArray(rawRanking)
      ? rawRanking
      : rawRanking && typeof rawRanking === 'object'
        ? [...(rawRanking.harmful || []), ...(rawRanking.helpful || [])]
        : [];
    const recHtml =
      Array.isArray(recs) && recs.length
        ? recs.map((r) => '<p>• ' + esc(typeof r === 'string' ? r : r?.reason || JSON.stringify(r)) + '</p>').join('')
        : '';
    if (!rows.length && !recHtml) return '';
    return panel(
      'Individual training rows · exposure-weighted association',
      recHtml +
        (rows.length
          ? '<p>Marginal loss change across all measured intervals containing each row.</p>' +
            table(
              ['Training example', 'Exposures', 'Marginal loss Δ', 'Regression rate'],
              rows.slice(0, 12).map((item) =>
                tr([
                  '<div class="break">' + preview(item.key, data.previews?.[item.key], item.exposures || 1) + '</div>',
                  integer(item.exposures ?? item.count ?? 1),
                  delta(item.marginal_nll_delta ?? item.delta ?? item.mean_delta ?? 0),
                  item.regression_rate != null
                    ? fmt(100 * item.regression_rate, 0) + '%'
                    : item.worse != null && item.intervals != null
                      ? integer(item.worse) + ' / ' + integer(item.intervals)
                      : '—',
                ]),
              ),
            )
          : ''),
    );
  }
  function render() {
    const index = Number($('attrQuestion').value),
      q = data.items[index],
      swap = data.swap;
    let summary =
      '<details><summary>Question and reference</summary><pre>' +
      esc(q.question.prompt + '\n' + q.question.answer) +
      '</pre></details>' +
      line('Loss · frozen base to step ' + data.last, fmt(q.start.nll, 6) + ' → ' + fmt(q.end.nll, 6)) +
      line('Exact match', (q.start.exact ? 'Yes' : 'No') + ' → ' + (q.end.exact ? 'Yes' : 'No')) +
      '<p>' +
      integer(data.intervals) +
      ' measured intervals · ' +
      integer(data.groups) +
      ' groups · ' +
      integer(q.unchanged) +
      ' unchanged</p>';
    if (data.unscored) summary += alertBox(integer(data.unscored) + ' later updates have no validation.');
    let comparison = '';
    if (swap) {
      const after = swap.scores[index],
        diff = after.nll - q.end.nll;
      comparison = panel(
        'Matched substitution · ' + swap.run,
        '<p>The same recorded schedule and settings, with one example replaced ' +
          integer(swap.count) +
          ' time(s).</p>' +
          '<div class="charts"><div>Original' +
          preview(swap.old, data.previews[swap.old]) +
          '</div><div>Replacement' +
          preview(swap.new, swap.example) +
          '</div></div>' +
          line('Replacement minus original loss', delta(diff)) +
          line('Exact match after replacement', after.exact ? 'Yes' : 'No') +
          '<p>Lower loss favors the replacement. Repeat across seeds before relying on it.</p>',
      );
    }
    put(
      'attrEvidence',
      summary +
        comparison +
        '<p>These are associations. Earlier updates and the learning rate also affect the result. A mixed group has one shared score. Showing up to five groups in each direction.</p>' +
        evidence('Loss fell after these examples', q.improved) +
        evidence('Loss rose after these examples', q.regressed) +
        rankingPanel(q.example_ranking || data.example_ranking, data.recommendations) +
        panel(
          'Check one change',
          '<p>Review the row in Data, save a copy with one replacement and keep the same questions, seed and settings. For clearer signals use one row per update and validate every step. Compare the two runs above. Keep the final test set separate.</p>',
        ),
    );
  }
  async function analyze(desiredQuestion = null) {
    const current = ++ticket;
    put('attrOutput', 'Reading recorded steps…');
    try {
      const result = await api('attribution/analyze', { run: $('attrRun').value, peer: $('attrPeer').value });
      if (current !== ticket) return;
      data = result;
      put(
        'attrOutput',
        '<label>Evaluation question<select id="attrQuestion">' +
          opts(
            data.items.map((item, i) => [
              i,
              i + 1 + '. ' + (question(item.question.prompt).slice(0, 100) || 'Text sample'),
            ]),
          ) +
          '</select></label><div id="attrEvidence"></div>',
      );
      if (Number.isInteger(desiredQuestion) && desiredQuestion >= 0 && desiredQuestion < data.items.length) {
        $('attrQuestion').value = String(desiredQuestion);
      }
      $('attrQuestion').onchange = render;
      render();
    } catch (e) {
      if (current === ticket) put('attrOutput', alertBox(e.message));
    }
  }
  window.requestAttributionTrace = (runDir, peerDir = '', questionIndex = null) => {
    pendingTrace = { runDir, peerDir, questionIndex };
  };
  window.showAttribution = (candidates) => {
    ticket++;
    const runs = candidates.filter((r) => r.objective === 'sft');
    const traceReq = pendingTrace;
    pendingTrace = null;
    const old = traceReq?.runDir || $('attrRun')?.value || $('labSource').value;
    if (!runs.length) {
      put(
        'labAttribution',
        panel('Training data attribution', 'Finish a supervised run with validation questions first.'),
      );
      return;
    }
    put(
      'labAttribution',
      panel(
        'Which examples preceded a change?',
        '<p>Follow a validation question through recorded optimizer updates. No new training is started.</p><div class="fields">' +
          '<label>Run<select id="attrRun">' +
          opts(runs.map((r) => [r.run_dir, r.name])) +
          '</select></label>' +
          '<label>Check a replacement · optional<select id="attrPeer"></select></label></div>' +
          '<button class="primary" id="attrAnalyze">Analyze recorded steps</button><div id="attrOutput"></div>',
      ),
    );
    if (runs.some((r) => r.run_dir === old)) $('attrRun').value = old;
    function reset() {
      ticket++;
      put('attrOutput', '');
    }
    function pick() {
      reset();
      const r = runs.find((x) => x.run_dir === $('attrRun').value);
      put(
        'attrPeer',
        opts([
          ['', 'One run only'],
          ...runs
            .filter((p) => p !== r && p.model === r.model && p.bank_id === r.bank_id && p.step === r.step)
            .map((p) => [p.run_dir, p.name]),
        ]),
      );
    }
    pick();
    if (traceReq?.peerDir && [...$('attrPeer').options].some((o) => o.value === traceReq.peerDir)) {
      $('attrPeer').value = traceReq.peerDir;
    }
    $('attrRun').onchange = pick;
    $('attrPeer').onchange = reset;
    $('attrAnalyze').onclick = () => analyze();
    $('attrOutput').onclick = (e) => {
      const d = e.target.dataset;
      if (!d.version) return;
      replaceDraft(async () => {
        const result = await api('datasets/open', { version: d.version });
        const i = Number(d.index);
        if (!Number.isSafeInteger(i) || i < 0 || i >= result.info.counts.train)
          throw Error('Row no longer available');
        show('Data');
        resetData(result.rows, result.info);
        if (window.focusDataRow) window.focusDataRow(i);
        else {
          offset = Math.max(0, Math.floor(i / 8) * 8);
          drawExamples();
          $('rowList').querySelector(`button[data-index="${i}"]`)?.focus();
        }
        toast('Focused row ' + (i + 1) + ' in Data');
      });
    };
    if (traceReq) analyze(traceReq.questionIndex);
  };
})();
