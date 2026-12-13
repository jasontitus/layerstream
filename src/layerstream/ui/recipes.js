/* global $, api, esc, alertBox, examples, revision, editedData, reviewed,
          edited, resetData, replaceDraft, line, opts, toast, integer, date, editRow */
(() => {
  'use strict';
  const request = (action, body = {}) => api('recipes/' + action, body);
  const statusText = (s) => {
    $('recipeStatus').textContent = s;
  };
  const describe = (pairs) => pairs.map(([k, n]) => esc(k) + ' ' + integer(n)).join(' · ');
  let source = [],
    candidates = [],
    queue = null,
    index = 0,
    scan = null,
    busy = false;
  const activePassage = () => source[Number($('sourceIndex').value)];
  const selectedRows = () => (candidates.length ? candidates : examples);

  // An inspected draft can contain holdouts assigned by the previous split. Keep
  // those labels when another reviewer copies rows into a different dataset.
  function reviewRows() {
    if (candidates.length || !reviewed?.counts) return selectedRows();
    const test = new Set(reviewed.test);
    const bank = new Set(reviewed.bank);
    return examples.map((r, i) => ({
      ...r,
      split: test.has(i + 1) ? 'test' : bank.has(i + 1) ? 'val' : 'train',
    }));
  }
  function add(rows) {
    const combined = [...examples, ...rows];
    if (combined.length > 10000 || new Blob([JSON.stringify(combined)]).size > 4 * 1024 * 1024)
      throw Error('These rows would exceed the editor limit. Start a smaller dataset.');
    const mode = $('dsObjective');
    const preference = rows.some((r) => Object.hasOwn(r, 'chosen'));
    if (rows.some((r) => Object.hasOwn(r, 'chosen') !== preference))
      throw Error('Keep preference pairs in a separate review.');
    if (preference !== (mode.value === 'dpo')) {
      if (examples.length) throw Error('Use a separate dataset for preference pairs.');
      mode.value = preference ? 'dpo' : 'sft';
      mode.onchange();
    }
    examples = combined;
    $('rowSearch').value = '';
    editedData();
    statusText(integer(rows.length) + ' examples added to your draft. Check data before saving.');
  }
  function displayPassage() {
    $('passageText').textContent = activePassage()?.text || '';
  }
  function evidence(row) {
    const r = row?.recipe;
    if (!r) return '';
    return (
      '<p class="break">' +
      esc(r.source) +
      ' · passage ' +
      esc(r.passage) +
      (r.model ? ' · ' + esc(r.model) : '') +
      '</p>' +
      (r.quote ? '<strong>Supporting quote</strong><pre>' + esc(r.quote) + '</pre>' : '')
    );
  }
  function draftHeader() {
    $('scanWhich').textContent = candidates.length ? 'Generated candidates' : 'Current draft';
    $('scanWhich').className = candidates.length ? 'good' : 'muted';
    $('cancelCandidates').hidden = !candidates.length;
    $('scanReport').replaceChildren();
    scan = null;
  }
  function report(result, rows, ticket) {
    if (!candidates.length && ticket !== revision) throw Error('Draft changed. Inspect again.');
    scan = { ticket, rows, result };
    $('scanReport').innerHTML =
      line('Flagged examples', integer(result.flagged) + ' of ' + integer(rows.length)) +
      '<p>Topics · ' +
      describe(result.topics) +
      '</p>' +
      '<p>Estimated effort by word count · ' +
      describe(Object.entries(result.difficulty)) +
      '</p>' +
      (result.flags.length ? alertBox(result.flags.map(([k, v]) => k + ' × ' + v).join(' · ')) : '') +
      '<p>Scores start at 100. Each quality warning deducts 25 and a privacy warning deducts 50. These checks can miss sensitive data and factual errors.</p>' +
      '<div class="row"><select id="scoreFilter" aria-label="Show examples"><option value="all">All examples</option><option value="flags">Warnings only</option></select>' +
      '<select id="scoreIndex" class="grow" aria-label="Example"></select></div><div id="scoredRow"></div>';
    $('scoreFilter').value = result.flagged ? 'flags' : 'all';
    $('scoreFilter').onchange = () => {
      $('scoreIndex').innerHTML = opts(
        result.rows
          .filter((x) => $('scoreFilter').value === 'all' || x.flags.length)
          .map((x) => [
            x.index,
            'Row ' + (x.index + 1) + ' · ' + x.score + '/100 · ' + x.topic + ' · ' + x.level,
          ]),
      );
      $('scoreIndex').onchange();
    };
    $('scoreIndex').onchange = () => {
      const n = Number($('scoreIndex').value),
        r = result.rows[n];
      if (!$('scoreIndex').options.length) {
        $('scoredRow').replaceChildren();
        return;
      }
      $('scoredRow').innerHTML =
        (r.flags.length ? alertBox(r.flags.join(' · ')) : '') +
        evidence(rows[n]) +
        '<details><summary>View example</summary><pre>' +
        esc(JSON.stringify(rows[n], null, 2)) +
        '</pre></details>' +
        (candidates.length ? '' : '<button data-recipe="edit">Edit in draft</button>');
    };
    $('scoreFilter').onchange();
  }
  async function analyze() {
    const rows = selectedRows();
    if (!rows.length) throw Error('Add examples or generate a candidate first.');
    const ticket = revision;
    const result = await request('inspect', { rows });
    report(result, rows, ticket);
    statusText('Inspection complete. Review flagged examples before saving.');
  }
  async function refresh(select) {
    const entries = await request('list');
    const old = select || $('reviewList').value;
    $('reviewList').innerHTML = opts(
      entries.map((q) => [
        q.id,
        q.title + ' · ' + (q.counts.approved || 0) + '/' + q.size + ' approved · ' + date(q.created),
      ]),
    );
    if (entries.some((q) => q.id === old)) $('reviewList').value = old;
    $('reviewOpen').disabled = !entries.length;
    $('inboxHint').hidden = !!entries.length;
  }
  function showItem() {
    const item = queue.items[index],
      r = item.row;
    $('reviewEditor').hidden = false;
    $('queueTitle').textContent = queue.title;
    $('reviewIndex').innerHTML = opts(
      queue.items.map((x, i) => [i, i + 1 + ' of ' + queue.items.length + ' · ' + x.status]),
    );
    $('reviewIndex').value = String(index);
    $('reviewNote').value = '';
    $('reviewEvidence').innerHTML = evidence(r);
    const keys = ['recipe', 'source_id', 'document_id', 'group_id', 'split'];
    const allowed = Object.entries(r).filter(([k]) => !keys.includes(k));
    $('reviewBody').value = JSON.stringify(Object.fromEntries(allowed), null, 2);
    $('reviewLog').textContent =
      item.history
        .map((h) => date(h.at) + ' · ' + h.reviewer + ' · ' + h.status + '\n' + h.note)
        .join('\n\n') || 'No previous decisions.';
    $('reviewInitial').textContent = JSON.stringify(item.original, null, 2);
    const n = queue.items.filter((x) => x.status === 'approved').length;
    $('copyApproved').disabled = !n;
    $('copyApproved').textContent = 'Copy ' + integer(n) + ' approved to draft';
  }
  async function perform(action) {
    if (action === 'preview') {
      if ($('recipePath').value.trim() && $('recipeText').value.trim())
        throw Error('Choose a file or pasted text.');
      const data = await request('document', {
        path: $('recipePath').value.trim(),
        name: $('recipeName').value,
        text: $('recipeText').value,
        size: Number($('passageSize').value),
      });
      source = data.rows;
      $('sourceIndex').innerHTML = opts(
        source.map((x, i) => [i, 'Passage ' + (i + 1) + ' of ' + source.length + ' · ' + x.recipe.source]),
      );
      displayPassage();
      $('passagePane').hidden = false;
      $('sourceWarning').textContent = data.privacy.join(' · ');
      statusText('Passages from the same source stay in one split. Use at least three independent sources.');
    }
    if (action === 'addText') add(source);
    if (action === 'generate') {
      if (candidates.length) throw Error('Save or discard the current candidates first.');
      const port = $('teacherPort').value,
        model = $('teacherModel').value.trim();
      if (!model) throw Error('Enter the name of the local teacher model.');
      statusText('Requesting candidates from your local teacher…');
      const passage = activePassage();
      const data = await request('generate', {
        port,
        model,
        passage,
        style: $('recipeStyle').value,
        count: Number($('recipeCount').value),
      });
      candidates = data.rows;
      draftHeader();
      $('reviewTitle').value = (passage.recipe.source + ' · ' + model).slice(0, 120);
      await analyze();
      statusText(
        integer(candidates.length) +
          ' candidates ready. ' +
          integer(data.skipped) +
          ' invalid or unsupported outputs skipped. Save for review to edit and approve.',
      );
    }
    if (action === 'inspect') await analyze();
    if (action === 'drop') {
      candidates = [];
      draftHeader();
      statusText('Back to the current draft.');
    }
    if (action === 'edit') {
      if (!scan || scan.ticket !== revision) throw Error('Draft changed. Inspect again.');
      editRow(Number($('scoreIndex').value));
    }
    if (action === 'create') {
      const rows = reviewRows();
      if (!rows.length) throw Error('Add examples to the draft or generate candidates first.');
      const unassigned = !candidates.length && !reviewed?.counts;
      if (
        unassigned &&
        !window.confirm(
          'Save for review before splitting? To preserve the question bank and test set from an existing dataset, cancel and run Check data first.',
        )
      )
        return;
      const title = $('reviewTitle').value.trim() || $('dsName').value;
      const ticket = revision;
      const data = await request('create', { title, rows });
      queue = data;
      index = 0;
      candidates = [];
      draftHeader();
      showItem();
      $('reviewInbox').open = true;
      await refresh(queue.id);
      statusText(
        ticket === revision
          ? 'Review saved to this workspace.'
          : 'Review saved with an earlier copy of the draft.',
      );
    }
    if (action === 'refresh') await refresh();
    if (action === 'open') {
      queue = await request('open', { id: $('reviewList').value });
      index = Math.max(
        0,
        queue.items.findIndex((x) => x.status === 'pending'),
      );
      showItem();
    }
    if (['approved', 'rejected', 'revise'].includes(action)) {
      const item = queue.items[index];
      const values = JSON.parse($('reviewBody').value);
      if (!values || typeof values !== 'object' || Array.isArray(values))
        throw Error('Expected one JSON object.');
      const row = { ...values };
      for (const k of ['source_id', 'document_id', 'group_id', 'recipe', 'split'])
        if (Object.hasOwn(item.original, k)) row[k] = item.original[k];
      const change = {
        id: queue.id,
        index,
        revision: item.history.length,
        status: action,
        reviewer: $('reviewerName').value,
        note: $('reviewNote').value,
        row,
      };
      queue = await request('mark', change);
      const next = queue.items.findIndex((x, i) => i > index && x.status === 'pending');
      if (next >= 0) index = next;
      showItem();
      await refresh(queue.id);
      statusText('Decision saved for example ' + (change.index + 1) + '.');
    }
    if (action === 'copy') {
      const current = await request('open', { id: queue.id });
      const approved = current.items.flatMap((i, n) =>
        i.status === 'approved'
          ? [
              {
                ...i.row,
                review: {
                  id: current.id,
                  index: n,
                  revision: i.history.length,
                  sha256: i.history.at(-1).sha256,
                },
              },
            ]
          : [],
      );
      if (!approved.length) throw Error('No approvals remain. Refresh the review.');
      const isPref = approved.some((x) => Object.hasOwn(x, 'chosen'));
      if (approved.some((x) => Object.hasOwn(x, 'chosen') !== isPref))
        throw Error('Keep preference pairs in a separate review.');
      const replace = $('reviewCopyMode').value === 'replace';
      if (replace) {
        const name = $('dsName').value,
          objective = isPref ? 'dpo' : 'sft';
        replaceDraft(() => {
          resetData(approved, {
            name,
            objective,
            model: $('dsModel').value,
            limit: $('dsLimit').value,
            seed: $('dsSeed').value,
            val: $('dsVal').value,
            test: $('dsTest').value,
          });
          edited = true;
          statusText('Approved examples copied into a fresh draft. Check data before saving.');
        });
      } else add(approved);
    }
  }

  window.showRecipes = () => {
    const root = $('recipes');
    if (!root || root.dataset.ready) return;
    root.dataset.ready = 'yes';
    root.classList.add('panel');
    root.innerHTML = `
      <summary>Documents, quality checks and team review</summary>
      <details><summary>Make examples from a document</summary>
      <p>Choose a local PDF, Word file, saved web page, text or source code file. To use pasted text, leave the path blank.</p>
      <div class="fields">
      <label class="wide">Document path<input id="recipePath" placeholder="Path on this machine"></label>
      <label class="wide">Pasted text<textarea id="recipeText" rows="3"></textarea></label>
      <label>Source name for pasted text<input id="recipeName"></label>
      <label>Characters per passage<input type="number" min="256" max="8192" id="passageSize" value="1200"></label>
      </div>
      <button data-recipe="preview">Preview passages</button>
      <div id="passagePane" hidden>
      <p class="warn" id="sourceWarning"></p><label>Passage<select id="sourceIndex"></select></label>
      <pre id="passageText"></pre><button data-recipe="addText">Add all passages as text</button>
      <details><summary>Generate examples with a local teacher</summary>
      <p>Generate sends only the selected passage to a model server on 127.0.0.1. Use a trusted server that keeps your data local. Candidates must quote the document. Review the claims yourself.</p>
      <div class="fields">
      <label>Model name<input id="teacherModel"></label>
      <label>Local server port<input type="number" id="teacherPort" min="1" max="65535" value="8000"></label>
      <label>Format<select id="recipeStyle"><option value="qa">Questions and answers</option><option value="variant">Question paraphrases</option><option value="preference">Preference pairs</option></select></label>
      <label>Examples<input id="recipeCount" type="number" min="1" max="6" value="3"></label></div>
      <button data-recipe="generate">Generate from selected passage</button></details>
      </div></details>
      <div class="row between"><strong id="scanWhich" class="muted">Current draft</strong>
      <div class="row"><button id="cancelCandidates" data-recipe="drop" hidden>Discard candidates</button>
      <button data-recipe="inspect">Inspect quality</button></div></div>
      <div id="scanReport"></div>
      <p>Saving for review stores a copy and reviewer notes in the shared workspace. Check for sensitive data first.</p>
      <div class="row"><input class="grow" id="reviewTitle" placeholder="Review name" aria-label="Review name"><button data-recipe="create">Save for review</button></div>
      <p class="muted" role="status" id="recipeStatus"></p>
      <details id="reviewInbox"><summary>Review inbox</summary>
      <p id="inboxHint" hidden>There are no reviews in this workspace yet.</p>
      <div class="row"><select class="grow" id="reviewList" aria-label="Review"></select><button data-recipe="open" id="reviewOpen" disabled>Open</button><button data-recipe="refresh">Refresh</button></div>
      <div id="reviewEditor" hidden>
      <h2 id="queueTitle"></h2>
      <div class="fields"><label>Your name<input id="reviewerName" maxlength="64"></label><label>Example<select id="reviewIndex"></select></label></div>
      <div id="reviewEvidence"></div>
      <label>Example · JSON<textarea id="reviewBody" rows="8" spellcheck="false"></textarea></label>
      <label>Reviewer note<textarea id="reviewNote" rows="2" maxlength="1000"></textarea></label>
      <div class="row actions"><button class="primary" data-recipe="approved">Approve</button><button data-recipe="revise">Request edits</button><button data-recipe="rejected">Reject</button></div>
      <details><summary>Original and review history</summary><pre id="reviewInitial"></pre><pre id="reviewLog"></pre></details>
      <div class="row"><select aria-label="Copy mode" id="reviewCopyMode"><option value="append">Append to draft</option><option value="replace">Replace draft</option></select><button data-recipe="copy" id="copyApproved"></button></div>
      </div></details>`;
    $('sourceIndex').onchange = displayPassage;
    for (const id of ['recipePath', 'recipeName', 'recipeText', 'passageSize'])
      $(id).oninput = () => {
        $('passagePane').hidden = true;
        source = [];
      };
    $('reviewIndex').onchange = () => {
      index = Number($('reviewIndex').value);
      showItem();
    };
    $('reviewInbox').ontoggle = () => {
      if ($('reviewInbox').open) refresh().catch((e) => statusText(e.message));
    };
    root.addEventListener('click', async (e) => {
      const button = e.target.closest('button[data-recipe]');
      if (!button || busy) return;
      busy = true;
      button.disabled = true;
      statusText('');
      const inputs = [...root.querySelectorAll('input:enabled,select:enabled,textarea:enabled')];
      inputs.forEach((el) => (el.disabled = true));
      try {
        await perform(button.dataset.recipe);
      } catch (error) {
        statusText(error.message);
        toast(error.message, true);
      } finally {
        busy = false;
        button.disabled = false;
        inputs.forEach((el) => (el.disabled = false));
      }
    });
  };
})();
