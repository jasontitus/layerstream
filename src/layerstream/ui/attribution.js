'use strict';
(() => {
  let data,
    ticket = 0;
  const put = (id, text) => {
    $(id).innerHTML = text;
  };
  const delta = (v) => (v > 0 ? '+' : '') + fmt(v, 6);
  const question = (s) => s.split('<|im_start|>user\n').at(-1).split('<|im_end|>')[0];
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
              g.steps.map(([a, b]) => 'Step ' + a + ' → ' + b).join('<br>') +
              (g.intervals > 8 ? '<br>First 8 shown' : '') +
              '</details>',
            integer(g.gains) + ' gained · ' + integer(g.losses) + ' lost',
          ]),
        ),
      ),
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
        panel(
          'Check one change',
          '<p>Review the row in Data, save a copy with one replacement and keep the same questions, seed and settings. For clearer signals use one row per update and validate every step. Compare the two runs above. Keep the final test set separate.</p>',
        ),
    );
  }
  async function analyze() {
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
      $('attrQuestion').onchange = render;
      render();
    } catch (e) {
      if (current === ticket) put('attrOutput', alertBox(e.message));
    }
  }
  window.showAttribution = (candidates) => {
    ticket++;
    const runs = candidates.filter((r) => r.objective === 'sft');
    const old = $('attrRun')?.value || $('labSource').value;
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
    $('attrRun').onchange = pick;
    $('attrPeer').onchange = reset;
    $('attrAnalyze').onclick = analyze;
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
        offset = i;
        drawExamples();
        $('rowList').querySelector('button')?.focus();
        toast('Select the first visible row to edit this copy');
      });
    };
  };
})();
