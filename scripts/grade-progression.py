"""Generate matched high-effort programs in Sushi, then run isolated checks."""

import argparse
import http.client
import json
import re
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from layerstream.deepseek_eval import sha
from layerstream.livecodebench import load
from layerstream.progression import (
    cached_stock,
    compare,
    completion,
    digest,
    elimination_bound,
    pack_stamp,
    payload,
    receipt_digest,
    score,
    stock_reference,
    validate_split,
)


def write(path, obj):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def call(port, path, body=None, *, timeout=28800):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout if body else 3)
    try:
        conn.request(
            "POST" if body else "GET",
            path,
            json.dumps(body).encode() if body else None,
            {"Content-Type": "application/json"},
        )
        res = conn.getresponse()
        data = res.read()
        if res.status != 200:
            raise RuntimeError((res.status, data[:400]))
        return json.loads(data)
    finally:
        conn.close()


@contextmanager
def sushi(root, p, tuned, tag, *, depth=6):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        p["binary"],
        "--serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        p["model"],
        "--no-update-check",
        "--no-vision",
        "--mtp" if p.get("dspark") else "--no-mtp",
        "--prefix-cache-disk",
        "off",
        "--ctx-size",
        str(p.get("context", 20480)),
        "--max-concurrent",
        "1",
        "--memory-budget-gb",
        str(p["memory_gib"]),
    ]
    if tuned:
        cmd += [
            "--loop",
            str(root / "fit-6" / "adapter"),
            "--loop-depth",
            str(depth),
            "--loop-exit-cos",
            "1",
            "--loopcd-ref",
            "prev",
            "--loopcd-omega",
            str(p["omega"]),
        ]
    else:
        cmd += ["--no-loop"]
    logfile = root / f"{tag}-{time.time_ns()}.log"
    with logfile.open("x") as log:
        print(json.dumps(cmd), file=log, flush=True)
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        started = time.monotonic()
        try:
            while proc.poll() is None and time.monotonic() - started < 300:
                try:
                    models = call(port, "/v1/models")["data"]
                    if models:
                        if models[0]["id"] != Path(p["model"]).resolve().name:
                            raise RuntimeError("Sushi model mismatch")
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("Sushi startup failed. See " + str(logfile))
            yield port, logfile
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def generate(root, p, depth, tag, body):
    with sushi(root, p, depth > 1, tag, depth=depth) as (port, log):
        result = call(port, "/v1/chat/completions", body)
        text = log.read_text(errors="replace")
        if f"reasoning budget {p['reasoning_budget_tokens']}: enforced in-stream" not in text:
            raise RuntimeError("Reasoning budget was not enforced")
        if depth > 1 and (
            f"active at depth {depth} (6 trained" not in text
            or f"cd_omega={p['omega']:.2f}" not in text
        ):
            raise RuntimeError("Unexpected Sushi recurrence settings")
        if depth == 1 and "loop: active at depth" in text:
            raise RuntimeError("Unexpected loop in stock")
        answer = completion(result, body)
        answer["reasoning_capped"] = "[think-bound] reasoning budget" in text
        answer["reasoning_repetition"] = "[loop-recover]" in text
        if "[loop-stop]" in text and "details=repetition_loop" in text:
            answer["finish_cause"] = "repetition_loop"
        answer["speculation"] = speculation(text)
        if p.get("dspark") and answer["speculation"] is None:
            raise RuntimeError("Missing DSpark counters")
    return answer


def speculation(text):
    lines = re.findall(r"\[spec-stats\] mode=dspark attempts=.*", text)
    if not lines:
        return None
    return {
        k: int(v) for k, v in re.findall(r"\b(attempts|accepts|drafted|plain)=(\d+)", lines[-1])
    }


def schedule(ids, stock, *, misses_first):
    if misses_first:
        # Consume each reference through the same integrity checks and grader
        # as a fresh answer. Only then is it safe to prioritize possible gains.
        for i in range(len(ids)):
            yield i, "stock"
        for i in sorted(range(len(ids)), key=lambda i: stock[ids[i]]["grade"] == "passed_public"):
            yield i, "t6"
    else:
        for i in range(len(ids)):
            for arm in ("stock", "t6") if i % 2 == 0 else ("t6", "stock"):
                yield i, arm


def evaluate(root, p, bank, split, weights, *, early_stop=False):
    held = split == "holdout"
    ids = p[split]
    rows = {"stock": {}, "t6": {}}
    misses_first = early_stop and not held and "stock_reference" in p
    for i, arm in schedule(ids, rows["stock"], misses_first=misses_first):
        key = ids[i]
        q = bank[key]
        body = payload(p, q)
        if (root / "PAUSE").exists():
            raise SystemExit(75)
        tag = f"{split}-{i + 1}-{arm}"
        path = root / (tag + ".json")
        fingerprint = digest([p, arm, key, weights, body])
        if path.exists():
            answer = json.loads(path.read_text())
            if (
                answer["fingerprint"] != fingerprint
                or answer["id"] != key
                or answer["arm"] != arm
                or answer["request_sha"] != digest(body)
                or (
                    ("receipt_sha" in answer or "previous_plan" in p)
                    and answer.get("receipt_sha") != receipt_digest(answer)
                )
            ):
                raise ValueError("Unmatched prior answer")
        elif not held and arm == "stock" and "stock_reference" in p:
            answer = cached_stock(p, tag, key, body)
            answer["fingerprint"] = fingerprint
            answer["receipt_sha"] = receipt_digest(answer)
            write(path, answer)
        else:
            print(time.ctime(), tag, "generating", flush=True)
            write(root / "current.json", dict(tag=tag, started=time.time(), phase="generating"))
            start = time.monotonic()
            answer = generate(root, p, 6 if arm == "t6" else 1, tag, body)
            answer.update(
                id=key, arm=arm, seconds=time.monotonic() - start, fingerprint=fingerprint
            )
            answer["receipt_sha"] = receipt_digest(answer)
            write(path, answer)
        if "grade" not in answer:
            write(root / "current.json", dict(tag=tag, phase="grading", started=time.time()))
            answer.update(score(q, answer, held))
            answer["receipt_sha"] = receipt_digest(answer)
            write(path, answer)
        print(
            time.ctime(),
            tag,
            answer["tokens"],
            round(answer["seconds"], 1),
            answer["grade"],
            flush=True,
        )
        rows[arm][key] = answer
        if early_stop and not held:
            bound = elimination_bound(ids, rows["stock"], rows["t6"])
            if bound and bound["remaining"]:
                write(root / "screen.json", bound)
                write(root / "current.json", dict(phase="eliminated", **bound))
                print("Screen ended", json.dumps(bound), flush=True)
                return None
    summary = compare(ids, rows["stock"], rows["t6"], held)
    write(root / (split + ".json"), summary)
    return summary


def run(root, *, early_stop=False):
    plan = root / "plan.json"
    if sha(plan) != (root / "plan.sha256").read_text():
        raise ValueError("Plan changed")
    p = json.loads(plan.read_text())
    runtime = root / "runtime.json"
    if runtime.exists():
        options = json.loads(runtime.read_text())
        budget = options["memory_gib"]
        if options["plan"] != sha(plan) or type(budget) is not int or not 20 <= budget <= 48:
            raise ValueError("Invalid hardware settings")
        p["memory_gib"] = budget
    matched = root / "generation-settings.json"
    if matched.exists() and json.loads(matched.read_text()) != p:
        raise ValueError("The two arms require identical locked settings")
    if not matched.exists():
        write(matched, p)
    print("Matched Sushi memory budget (GiB)", p["memory_gib"], flush=True)
    if sha(Path(p["binary"])) != p["binary_sha"]:
        raise ValueError("Sushi binary changed")
    if "metallib" in p and (
        sha(Path(p["metallib"])) != p["metallib_sha"] or pack_stamp(p["model"]) != p["pack_stamp"]
    ):
        raise ValueError("Changed Metal library or model pack")
    bank = {r["question_id"]: r for r in load(p["bank"], entire=True)}
    validate_split(p, bank)
    if "stock_reference" in p:
        ref = p["stock_reference"]
        if stock_reference(ref["root"], p, bank) != ref:
            raise ValueError("Changed reference outputs or pack")
    weights = json.loads((root / "fit-6" / "done.json").read_text())["weights"]
    if any(sha(root / "fit-6" / "adapter" / k) != v for k, v in weights.items()):
        raise ValueError("Checkpoint changed")
    dev = evaluate(
        root, p, bank, "dev", weights, early_stop=early_stop and not (root / "dev.json").exists()
    )
    if dev is None:
        return
    result = dict(dev=dev, holdout=None)
    if dev["improved"]:
        pin = root / "selection.json"
        selection = dict(plan=sha(plan), dev=sha(root / "dev.json"), weights=weights)
        if pin.exists() and json.loads(pin.read_text()) != selection:
            raise ValueError("Holdout already allocated to another candidate")
        if not pin.exists():
            write(pin, selection)
        result["holdout"] = evaluate(root, p, bank, "holdout", weights)
    write(root / "results.json", result)
    write(root / "current.json", dict(phase="complete"))
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stop-if-eliminated", action="store_true")
    args = parser.parse_args()
    run(args.root.resolve(), early_stop=args.stop_if_eliminated)
