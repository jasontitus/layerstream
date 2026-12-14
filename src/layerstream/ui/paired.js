'use strict';

// Use generated text and explicit stop metadata only. Historical reports without
// completion flags and unfinished previews cannot establish a matched result.
function pairedStats(base, trial) {
  if (!base?.length || base.length !== trial?.length) return null;
  const result = {
    questions: base.length,
    changed: 0,
    references: 0,
    base: 0,
    trial: 0,
    gained: 0,
    lost: 0,
    baseCapped: 0,
    trialCapped: 0,
  };
  for (let i = 0; i < base.length; i++) {
    const a = base[i],
      b = trial[i];
    if (
      typeof a?.prompt !== 'string' ||
      a.prompt !== b?.prompt ||
      a.expected !== b.expected ||
      a.question_id !== b.question_id ||
      [a, b].some(
        (r) => r.pending || r.grade || typeof r.output !== 'string' || typeof r.truncated !== 'boolean',
      )
    )
      return null;

    // Direct Qwen4 decoding may have supplied the closing think tag as input.
    const text = (value) => {
      const s = value.trim();
      return a.prompt.endsWith('<|im_start|>assistant\n<think>') ? s.replace(/^<\/think>/, '').trim() : s;
    };
    const before = text(a.output),
      after = text(b.output);
    result.changed += Number(before !== after);
    result.baseCapped += Number(a.truncated);
    result.trialCapped += Number(b.truncated);
    if (typeof a.expected !== 'string' || !text(a.expected)) continue;
    result.references++;
    const original = !a.truncated && before === text(a.expected);
    const tuned = !b.truncated && after === text(a.expected);
    result.base += Number(original);
    result.trial += Number(tuned);
    result.gained += Number(tuned && !original);
    result.lost += Number(original && !tuned);
  }
  return result;
}

if (typeof module !== 'undefined') module.exports = { pairedStats };
