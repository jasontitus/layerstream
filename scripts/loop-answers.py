"""Run one local Sushi depth on a fixed public LiveCodeBench development panel."""

import argparse
import hashlib
import http.client
import json
import socket
import subprocess
import time
from pathlib import Path

from layerstream.livecodebench import load
from layerstream.loop_panel import HARD, grade_public, prompt_ids, verify_prompt_usage
from layerstream.progression import finish_cause


def request(port, path, payload=None, timeout=900):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(
            "POST" if payload else "GET",
            path,
            json.dumps(payload).encode() if payload else None,
            {"Content-Type": "application/json"},
        )
        res = conn.getresponse()
        data = res.read()
        if res.status != 200:
            raise RuntimeError((res.status, data[:350]))
        return json.loads(data)
    finally:
        conn.close()


def run(args):
    bank = {q["question_id"]: q for q in load(args.bank, entire=True)}
    if not all(bank[q]["difficulty"] == "hard" for q in HARD):
        raise ValueError("Unexpected development question difficulty")
    if args.family == "qwen" and args.depth > 3:
        raise ValueError("This panel supports Qwen4 depths 1–3")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        str(args.binary.resolve()),
        "--serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        str(args.model.resolve()),
        "--no-update-check",
        "--no-vision",
        "--no-mtp",
        "--prefix-cache-disk",
        "off",
        "--ctx-size",
        "4096",
        "--max-concurrent",
        "1",
    ]
    if args.family == "deepseek":
        cmd += ["--memory-budget-gb", "28"]
        if args.depth >= 3:
            cmd += ["--loop-exit-cos", "1"]
    if args.depth == 1 and args.adapter is None:
        cmd += ["--no-loop"]
    else:
        cmd += [
            "--loop",
            str(args.adapter.resolve()),
            "--loop-depth",
            str(args.depth),
            "--loopcd-omega",
            str(args.omega),
            "--loopcd-ref",
            "first" if args.family == "qwen" else "prev",
        ]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "command.json").write_text(json.dumps(cmd))
    start = time.monotonic()
    with (out / "sushi.log").open("x") as log, (out / "answers.jsonl").open("x") as stream:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            while True:
                if proc.poll() is not None or time.monotonic() - start > 220:
                    raise RuntimeError((out / "sushi.log").read_text()[-700:])
                try:
                    models = request(port, "/v1/models", timeout=2)["data"]
                    if models:
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(0.35)
            model = models[0]["id"]
            if model != args.model.resolve().name:
                raise RuntimeError(f"Unexpected Sushi model {model}")
            print(model, "server listening", round(time.monotonic() - start, 2), flush=True)
            for qid in HARD:
                q = bank[qid]
                payload = dict(
                    model=model,
                    prompt=prompt_ids(args.model, args.family, q),
                    max_tokens=512,
                    temperature=0.0,
                    stop=["```"],
                )
                tick = time.monotonic()
                response = request(port, "/v1/completions", payload)
                verify_prompt_usage(response, payload["prompt"])
                elapsed = time.monotonic() - tick
                if args.depth > 1:
                    span = "12..27" if args.family == "qwen" else "24..35"
                    expected = f"loop: layers {span} run {args.depth} pass(es)"
                    if expected not in (out / "sushi.log").read_text():
                        raise RuntimeError("Sushi did not confirm the requested loop depth")
                choice = response["choices"][0]
                item = dict(
                    id=qid,
                    depth=args.depth,
                    family=args.family,
                    omega=args.omega,
                    prompt_sha256=hashlib.sha256(
                        json.dumps(payload["prompt"]).encode()
                    ).hexdigest(),
                    prompt_tokens=len(payload["prompt"]),
                    text=choice["text"],
                    finish_reason=choice["finish_reason"],
                    finish_cause=finish_cause(choice),
                    tokens=response["usage"]["completion_tokens"],
                    seconds=elapsed,
                )
                (out / (qid + ".json")).write_text(json.dumps(item))
                grade = time.monotonic()
                item["grade"] = grade_public(q, item)
                item["grade_s"] = time.monotonic() - grade
                print(json.dumps(item), file=stream, flush=True)
                print(qid, item["grade"], item["tokens"], round(elapsed, 2), flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    wall = round(time.monotonic() - start, 2)
    (out / "wall.json").write_text(json.dumps({"seconds": wall}))
    print("wall", wall, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "bank", "model", "out", "adapter"):
        p.add_argument("--" + name, type=Path, required=name != "adapter")
    p.add_argument("--family", choices=["qwen", "deepseek"], required=True)
    p.add_argument("--depth", type=int, choices=range(1, 9), required=True)
    p.add_argument("--omega", type=float, default=0)
    args = p.parse_args()
    if args.depth > 1 and args.adapter is None:
        p.error("Depths above one require --adapter")
    if args.depth == 1 and args.adapter is not None and args.omega != 0:
        p.error("LoopCD omega requires --depth > 1")
    run(args)
