/* global $, api, table, tr, opts, date, integer, esc */
(() => {
  'use strict';
  const request = (action, body = {}) => api('feedback/' + action, body);
  function change(a, b, unit) {
    if (!b) return '—';
    const delta = a[unit] - b[unit];
    return (delta > 0 ? '+' : '') + delta.toFixed(1) + (unit === 'pass_pct' ? ' pp' : ' ms');
  }
  window.showProduction = () => {
    const root = $('production');
    if (!root || root.dataset.ready) return;
    root.dataset.ready = '1';
    root.classList.add('panel');
    root.innerHTML = `
      <summary>Production feedback</summary>
      <div class="row between"><p>Compare reported pass rates and response times across deployments.</p>
      <button id="prodRefresh">Refresh</button></div>
      <div id="prodStats"></div>
      <p role="status" id="prodStatus"></p>
      <div id="prodPending" hidden>
        <div class="row"><select aria-label="Failed response" class="grow" id="prodSelect"></select>
        <button id="prodOpen">Review failure</button></div>
      </div>
      <div id="prodForm" hidden>
        <h3 id="prodTitle"></h3>
        <strong>Question</strong><pre id="prodPrompt"></pre>
        <strong>Failed response</strong><pre id="prodResponse"></pre>
        <div class="fields">
        <label>Reviewer<input id="prodReviewer" maxlength="100"></label>
        <label>Save as<select id="prodKind"><option value="sft">Training correction</option>
        <option value="dpo">Preference pair</option><option value="regression">Regression question</option></select></label>
        <label class="wide">Correct answer<textarea rows="3" maxlength="16000" id="prodAnswer"></textarea></label>
        </div>
        <p>Only approve examples cleared for reuse. Dismiss sensitive or irrelevant material. Dismissing removes both texts.</p>
        <div class="row"><button class="primary" id="prodSave">Save to reviewed collections</button>
        <button id="prodDismiss">Dismiss</button><button id="prodClose">Cancel</button></div>
      </div>`;
    let current,
      busy = false;
    const status = (text) => {
      $('prodStatus').textContent = text;
    };
    function guard(fn) {
      return async () => {
        if (busy) return;
        busy = true;
        root.querySelectorAll('button,input,textarea,select').forEach((el) => (el.disabled = true));
        try {
          status('');
          await fn();
        } catch (e) {
          status(e.message);
        } finally {
          busy = false;
          root.querySelectorAll('button,input,textarea,select').forEach((el) => (el.disabled = false));
        }
      };
    }
    function close() {
      current = null;
      for (const id of ['prodPrompt', 'prodTitle', 'prodResponse']) $(id).textContent = '';
      $('prodAnswer').value = '';
      $('prodForm').hidden = true;
      $('prodPending').hidden = !$('prodSelect').options.length;
      $('prodRefresh').hidden = false;
    }
    async function refresh() {
      const { sites, pending } = await request('list');
      $('prodStats').innerHTML = sites.length
        ? table(
            ['Deployment', 'Latest n', 'Pass', 'Change', 'P95', 'Change', 'Pending', 'Redacted'],
            sites.map(({ deployment, recent: r, prior: p, pending, redacted }) =>
              tr([
                esc(deployment),
                integer(r.n),
                r.pass_pct.toFixed(1) + '%',
                change(r, p, 'pass_pct'),
                r.p95_ms.toFixed(1) + ' ms',
                change(r, p, 'p95_ms'),
                integer(pending),
                integer(redacted),
              ]),
            ),
          ) +
          '<p>Change compares the latest ratings with the preceding equal-sized group, up to 100 each. Pass rate changes use percentage points (pp). P95 is the 95th percentile of reported latency. Small samples can fluctuate.</p>'
        : '<p>No ratings yet. Start the optional layerstream collect-feedback service to accept ratings. Text sharing is off by default.</p>';
      $('prodSelect').innerHTML = opts(
        pending.map((x) => [x.id, x.deployment + ' · ' + date(x.created) + ' · #' + x.id]),
      );
      $('prodPending').hidden = !pending.length;
    }
    async function save(dismiss) {
      if (dismiss && !window.confirm('Remove this question and response from the feedback queue?')) return;
      await request('review', {
        id: current.id,
        kind: dismiss ? 'dismiss' : $('prodKind').value,
        reviewer: $('prodReviewer').value,
        answer: dismiss ? '' : $('prodAnswer').value,
      });
      close();
      $('prodPending').hidden = true;
      await refresh();
      status(
        dismiss
          ? 'Removed from the queue.'
          : 'Saved. Export the reviewed collection below to use it in Data.',
      );
      if (!dismiss) await window.showLab();
    }
    $('prodRefresh').onclick = guard(refresh);
    $('prodOpen').onclick = guard(async () => {
      current = await request('open', { id: Number($('prodSelect').value) });
      $('prodTitle').textContent = current.deployment + ' · #' + current.id;
      $('prodPrompt').textContent = current.prompt;
      $('prodResponse').textContent = current.response || 'Empty response';
      $('prodKind').value = 'sft';
      $('prodKind').querySelector('[value=dpo]').disabled = !current.response;
      $('prodPending').hidden = true;
      $('prodForm').hidden = false;
      $('prodRefresh').hidden = true;
    });
    $('prodSave').onclick = guard(() => save(false));
    $('prodDismiss').onclick = guard(() => save(true));
    $('prodClose').onclick = close;
    root.ontoggle = () => {
      if (root.open && !current) $('prodRefresh').onclick();
    };
  };
})();
