#!/usr/bin/env python3
"""PreToolUse hook guarding `layerstream train` invocations against blind/unattributed runs.

Follows the Antigravity hooks.json camelCase JSON contract:
  stdin:  {"toolCall": {"name": "run_command", "args": {"CommandLine": "..."}}, ...}
  stdout: {"decision": "allow"} OR {"decision": "deny", "reason": "..."}
"""
from __future__ import annotations

import json
import re
import shlex
import sys


# Match direct shell execution of `layerstream train` or `layerstream.cli train`
# (at start of command or after shell separators && || ; | ( newline).
_TRAIN_CMD_RE = re.compile(
    r"(?:^|&&|\|\||;|\||\(|\n)\s*"
    r"(?:(?:[A-Za-z_][A-Za-z0-9_]*=\S+|env|(?:\S*/)?caffeinate(?:\s+-[A-Za-z]+)*|nohup|uv\s+run)\s+)*"
    r"(?:(?:\S*/)?layerstream(?:\s+train)\b|(?:\S*/)?python(?:3(?:\.\d+)?)?\s+(?:-\S+\s+)*-m\s+layerstream(?:\.cli)?\s+train\b)"
)


def _allow() -> int:
    print(json.dumps({"decision": "allow"}))
    return 0


def _deny(reason: str) -> int:
    print(json.dumps({"decision": "deny", "reason": reason}))
    return 0


def _split_shell_segments(cmd: str) -> list[str]:
    """Split on top-level shell separators while ignoring inspection commands."""
    return re.split(r"(?:&&|\|\||;|\n)", cmd)


def _extract_flag_value(tokens: list[str], flag: str) -> str | None:
    for i, tok in enumerate(tokens):
        if tok == flag and i + 1 < len(tokens):
            return tokens[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            return _allow()
        payload = json.loads(raw)
    except Exception:
        return _allow()

    tc = payload.get("toolCall") or {}
    if tc.get("name") != "run_command":
        return _allow()
    args = tc.get("args") or {}
    cmd = str(args.get("CommandLine") or "")
    if not cmd.strip():
        return _allow()

    # Explicit opt-out or harmless help/cache-only invocations.
    if "LAYERSTREAM_ALLOW_COARSE_EVAL=1" in cmd:
        return _allow()

    for seg in _split_shell_segments(cmd):
        seg_s = seg.strip()
        if not seg_s:
            continue
        # Skip inspection commands (grep, echo, cat, printf, etc.).
        first_tok = seg_s.split(None, 1)[0]
        if first_tok in ("grep", "rg", "egrep", "echo", "printf", "cat", "head", "tail", "sed", "awk", "git"):
            continue
        if not _TRAIN_CMD_RE.search(seg_s):
            continue
        if "--help" in seg_s or " -h" in seg_s or "--cache-only" in seg_s:
            continue
        # Skip python -c inline scripts that happen to contain strings like "layerstream.cli train".
        if re.search(r"\bpython(?:3(?:\.\d+)?)?\s+-c\b", seg_s):
            continue

        try:
            tokens = shlex.split(seg_s)
        except ValueError:
            tokens = seg_s.split()

        val_data = _extract_flag_value(tokens, "--val-data")
        eval_every_raw = _extract_flag_value(tokens, "--eval-every")

        if not val_data:
            return _deny(
                "Blocked `layerstream train` without `--val-data`. "
                "Use `--val-data <multi_pillar_canary.jsonl>` and `--eval-every 2..8` so "
                "`layerstream attribution` can isolate per-row/per-pillar regressions; "
                "pass `LAYERSTREAM_ALLOW_COARSE_EVAL=1` only if intentionally overriding."
            )

        if eval_every_raw is None:
            return _deny(
                "Blocked `layerstream train` without `--eval-every`. "
                "Use `--val-data` with a multi-pillar unsealed canary bank and `--eval-every 2..8` so "
                "`layerstream attribution` can isolate per-row/per-pillar regressions; "
                "pass `LAYERSTREAM_ALLOW_COARSE_EVAL=1` only if intentionally overriding."
            )

        try:
            eval_every = int(eval_every_raw)
        except ValueError:
            # Allow variable expansions like "$EVAL_EVERY" or "{eval_every}" only if explicitly overridden;
            # reject non-numeric literals cleanly.
            if eval_every_raw.startswith(("$", "{")):
                continue
            return _deny(
                f"Blocked `layerstream train` with non-integer `--eval-every {eval_every_raw!r}`. "
                "Use `--eval-every 2..8` so `layerstream attribution` has high-resolution intervals; "
                "pass `LAYERSTREAM_ALLOW_COARSE_EVAL=1` only if intentionally overriding."
            )

        if eval_every > 8 or eval_every <= 0:
            return _deny(
                f"Blocked `layerstream train` with `--eval-every {eval_every}` (must be 1..8). "
                "Use `--val-data` with a multi-pillar unsealed canary bank and `--eval-every 2..8` so "
                "`layerstream attribution` can isolate per-row/per-pillar regressions; "
                "pass `LAYERSTREAM_ALLOW_COARSE_EVAL=1` only if intentionally overriding."
            )

    return _allow()


if __name__ == "__main__":
    raise SystemExit(main())
