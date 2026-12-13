"""One process, multiple frozen DeepSeek answer paths, one adapter per request."""

import json
import os
import select
import socket
import subprocess
import time
from pathlib import Path


def command(binary, model, budget):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return [
        str(Path(binary).resolve()),
        "--serve",
        "--no-vision",
        "--prefix-cache-disk",
        "off",
        "--no-update-check",
        "--model",
        str(Path(model).resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        "3072",
        "--max-concurrent",
        "1",
        "--no-mtp",
        "--ssd-budget-gb",
        str(budget),
    ]


class Session:
    def __init__(self, cmd, log, encoder):
        self.cmd, self.log, self.encoder = cmd, log, encoder
        self.records = {}

    def __enter__(self):
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            env=dict(os.environ, SUSHI_DSV41_REPLAY_STDIN="1"),
        )
        try:
            if self._read(180) != {"ready": True}:
                raise RuntimeError("Expected native Sushi verification worker")
            return self
        except BaseException:
            self.close()
            raise

    def _read(self, seconds):
        if not select.select([self.proc.stdout], [], [], seconds)[0]:
            raise TimeoutError("Sushi timed out. Check the build and GPU log")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Check {self.log.name} for Sushi failure")
        return json.loads(line)

    def ask(self, mode, ids, limit, adapter, slot=0):
        if mode not in ("record", "verify", "fresh") or not 0 <= slot < 8:
            raise ValueError("Invalid request mode or slot")
        if not 1 <= limit <= 1536 or not 2 <= len(ids) <= 2048 or len(ids) + limit > 3072:
            raise ValueError("Replay context exceeded")
        if mode == "verify" and tuple(ids) != self.records.get(slot):
            raise ValueError("Prompt changed or not cached")
        start = time.monotonic()
        payload = dict(mode=mode, prompt=ids, limit=limit, **adapter)
        if slot:
            payload["slot"] = slot
        print(json.dumps(payload), file=self.proc.stdin, flush=True)
        row = self._read(1800)
        row["wall"] = time.monotonic() - start
        tokens = row["ids"]
        if (
            row["mode"] != mode
            or not tokens
            or len(tokens) > limit
            or (not row["stop"] and len(tokens) != limit)
            or row["stop"] != (tokens[-1] == self.encoder.eos)
            or self.encoder.eos in tokens[:-1]
        ):
            raise ValueError("Invalid native generation")
        if mode == "record":
            self.records[slot] = tuple(ids)
        row["text"] = self.encoder.tok.decode(
            tokens[:-1] if row["stop"] else tokens, skip_special_tokens=False
        )
        return row

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=15)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        finally:
            self.proc.stdout.close()

    def __exit__(self, exc_type, *_):
        self.close()
        if exc_type is None and self.proc.returncode:
            raise RuntimeError("Sushi exited abnormally")
