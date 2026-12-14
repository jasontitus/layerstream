"""Matched, fixed-depth evaluations for one locked DeepSeek curriculum."""

import hashlib
import json
import math
import time
from pathlib import Path

from .livecodebench import grade_one, prompt
from .loop_panel import grade_public


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def validate_split(p, bank):
    ids = p["dev"] + p["holdout"]
    if not p["dev"] or not p["holdout"] or set(ids) & set(p["excluded"]):
        raise ValueError("Empty or retired panel")
    if len({bank[x]["contest_id"] for x in ids}) != len(ids):
        raise ValueError("Contests must be independent")
    if any(bank[x]["difficulty"] != "hard" for x in ids):
        raise ValueError("Only hard tasks are eligible")


def payload(p, q):
    return dict(
        model=Path(p["model"]).resolve().name,
        messages=[dict(role="user", content=prompt(q))],
        enable_thinking=True,
        reasoning_effort=p["effort"],
        reasoning_budget_tokens=p["reasoning_budget_tokens"],
        max_tokens=p["max_tokens"],
        temperature=p["temperature"],
        seed=p["seed"],
        top_p=1.0,
        stream=False,
    )


def finish_cause(choice):
    """Sushi can end repetitive output with finish_reason=stop."""
    details = choice.get("finish_details") or {}
    return details.get("type") if isinstance(details, dict) else None


def completion(response, body):
    choice = response["choices"][0]
    message = choice["message"]
    reason = choice["finish_reason"]
    if reason not in ("length", "stop"):
        raise RuntimeError("Unexpected Sushi finish reason")
    text = message.get("content") or ""
    usage = response["usage"]
    if not isinstance(text, str) or not 0 < usage["completion_tokens"] <= body["max_tokens"]:
        raise RuntimeError("Invalid generation or token count")
    if not message.get("reasoning_content") and not message.get("reasoning"):
        raise RuntimeError("Sushi did not return a separate thinking channel")
    return dict(
        text=text,
        finish_reason=reason,
        finish_cause=finish_cause(choice),
        tokens=usage["completion_tokens"],
        prompt_tokens=usage["prompt_tokens"],
        request_sha=digest(body),
    )


def score(q, answer, held):
    start = time.monotonic()
    if held:
        result = grade_one(q, answer, public_only=False)
    else:
        result = grade_public(q, answer)
    return dict(grade=result, grade_s=time.monotonic() - start)


def elimination_bound(ids, stock, tuned):
    """Return a certificate only when no possible remaining outcome can qualify."""
    keys = set(ids)
    if not keys or len(keys) != len(ids) or (stock.keys() | tuned.keys()) - keys:
        raise ValueError("Invalid partial panel")
    for key in stock.keys() & tuned.keys():
        if stock[key]["request_sha"] != tuned[key]["request_sha"]:
            raise ValueError("Unmatched generation settings")
    if any(not row.get("grade") for rows in (stock, tuned) for row in rows.values()):
        raise ValueError("Ungraded response")
    minimum_stock = sum(a["grade"] == "passed_public" for a in stock.values())
    maximum_tuned = len(ids) - sum(a["grade"] != "passed_public" for a in tuned.values())
    incomplete = {"unfinished", "empty"}
    minimum_incomplete = sum(a["grade"] in incomplete for a in tuned.values())
    maximum_incomplete = len(ids) - sum(a["grade"] not in incomplete for a in stock.values())
    if maximum_tuned > minimum_stock and minimum_incomplete <= maximum_incomplete:
        return None
    return dict(
        reason="cannot_win" if maximum_tuned <= minimum_stock else "too_many_incomplete",
        stock_min=minimum_stock,
        t6_max=maximum_tuned,
        t6_incomplete_min=minimum_incomplete,
        stock_incomplete_max=maximum_incomplete,
        remaining=2 * len(ids) - len(stock) - len(tuned),
        completed_pairs=len(stock.keys() & tuned.keys()),
        n=len(ids),
    )


def compare(ids, stock, tuned, held=False):
    if not ids or set(stock) != set(ids) or set(tuned) != set(ids):
        raise ValueError("Incomplete comparison")
    success = "passed" if held else "passed_public"
    gains = []
    losses = []
    counts = []
    for arm in (stock, tuned):
        counts.append(
            dict(
                passed=sum(a["grade"] == success for a in arm.values()),
                incomplete=sum(a["grade"] in ("empty", "unfinished") for a in arm.values()),
                tokens=sum(a["tokens"] for a in arm.values()),
                generation_s=sum(a["seconds"] for a in arm.values()),
                grading_s=sum(a["grade_s"] for a in arm.values()),
            )
        )
    for key in ids:
        a, b = stock[key], tuned[key]
        if a["request_sha"] != b["request_sha"]:
            raise ValueError("Unmatched generation settings")
        if (a["grade"] == success) != (b["grade"] == success):
            (gains if b["grade"] == success else losses).append(key)
    n = len(gains) + len(losses)
    tail = sum(math.comb(n, i) for i in range(min(len(gains), len(losses)) + 1))
    return dict(
        n=len(ids),
        stock=counts[0],
        t6=counts[1],
        gains=gains,
        losses=losses,
        paired_two_sided_p=min(1.0, 2 * tail / 2**n),
        improved=len(gains) > len(losses) and counts[1]["incomplete"] <= counts[0]["incomplete"],
    )


def pack_stamp(model, *, before_ns=None):
    """Local change detector for a pinned pack, not a full weight checksum."""
    root = Path(model)
    parts = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            stat = path.stat()
            if before_ns is not None and stat.st_mtime_ns > before_ns:
                raise ValueError("Pack modified after reference was started")
            parts.append([str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns, stat.st_ino])
    if not parts:
        raise ValueError("Empty model pack")
    return digest(parts)


def stock_reference(root, p, bank):
    """Pin a completed development baseline. Never import tuned answers or grades."""
    from .deepseek_eval import sha

    root = Path(root).resolve()
    settings = root / "generation-settings.json"
    old = json.loads(settings.read_text())
    for key, default in (("context", 20480), ("dspark", False), ("metallib_sha", None)):
        if old.get(key, default) != p.get(key, default):
            raise ValueError("Different reference " + key)
    if (root / "plan.sha256").read_text() != sha(root / "plan.json"):
        raise ValueError("Changed reference plan")
    if not (root / "results.json").is_file() or (root / "selection.json").exists():
        raise ValueError("Reference unfinished or holdout already allocated")
    for field in ("dev", "holdout", "model", "binary", "binary_sha", "memory_gib", "bank_sha"):
        if p[field] != old[field]:
            raise ValueError("Different reference " + field)
    weights = json.loads((root / "fit-6" / "done.json").read_text())["weights"]
    files = {}
    capped = {}
    for i, key in enumerate(p["dev"], 1):
        body = payload(p, bank[key])
        name = f"dev-{i}-stock.json"
        path = root / name
        a = json.loads(path.read_text())
        if (
            payload(old, bank[key]) != body
            or a["id"] != key
            or a["arm"] != "stock"
            or a["request_sha"] != digest(body)
            or a["fingerprint"] != digest([old, "stock", key, weights, body])
            or (
                ("previous_plan" in old or "receipt_sha" in a)
                and a.get("receipt_sha") != receipt_digest(a)
            )
            or not isinstance(a["text"], str)
            or a["finish_reason"] not in ("length", "stop")
            or not 0 < a["tokens"] <= body["max_tokens"]
        ):
            raise ValueError("Invalid stock reference")
        files[name] = sha(path)
        logs = list(root.glob(f"dev-{i}-stock-*.log"))
        if len(logs) == 1:
            capped[name] = "[think-bound] reasoning budget" in logs[0].read_text(errors="replace")
    return dict(
        root=str(root),
        files=files,
        capped=capped,
        stamp=pack_stamp(p["model"], before_ns=settings.stat().st_mtime_ns),
        settings=sha(settings),
        protocol="sushi-20480-greedy-no-loop-v1",
    )


def cached_stock(p, tag, key, body):
    from .deepseek_eval import sha

    ref = p["stock_reference"]
    name = tag + ".json"
    path = Path(ref["root"]) / name
    if (
        not tag.startswith("dev-")
        or not tag.endswith("-stock")
        or sha(path) != ref["files"].get(name)
    ):
        raise ValueError("Invalid stock receipt")
    old = json.loads(path.read_text())
    if old["id"] != key or old["arm"] != "stock" or old["request_sha"] != digest(body):
        raise ValueError("Unmatched stock answer")
    keep = ("text", "tokens", "prompt_tokens", "finish_reason", "request_sha", "id", "arm")
    return dict(
        {k: old[k] for k in keep},
        finish_cause=old.get("finish_cause"),
        reasoning_repetition=old.get("reasoning_repetition"),
        seconds=0.0,
        cached_generation_s=old["seconds"],
        reasoning_capped=ref.get("capped", {}).get(name),
    )


def receipt_digest(answer):
    return digest({k: v for k, v in answer.items() if k != "receipt_sha"})
