"""Pair a local throwaway Chrome session with a real, isolated cached Qwen4 run."""

import importlib.util
import json
import os
import secrets
import socketserver
import subprocess
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "head", Path(__file__).with_name("bench-native-head.py")
)
head = importlib.util.module_from_spec(spec)
spec.loader.exec_module(head)
from layerstream import phone  # noqa: E402

SCRIPT = """
const {chromium}=require('playwright');
(async()=>{
 const token=process.env.PHONE_TOKEN;
 delete process.env.PHONE_TOKEN;
 const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-gpu']});
 try {
  const page=await browser.newPage();
  await page.goto('http://127.0.0.1:'+process.argv[1]);
  await page.fill('#token',token);
  await page.locator('#gpu').setChecked(process.argv[2]==='webgpu');
  await page.click('#start');
  await page.waitForFunction(()=>document.querySelector('#engine').textContent.length>0);
  await new Promise(resolve=>process.stdin.once('data',resolve));
  console.log(await page.innerText('#engine'));
  await page.click('#stop');
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
"""


def run(root, mode):
    token = secrets.token_urlsafe(32)
    path = root / (mode + ".sock")
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), phone.Mobile) as server,
        socketserver.ThreadingUnixStreamServer(str(path), phone.Local) as local,
    ):
        server.auth = ("Bearer " + token).encode()
        server.broker = local.broker = phone.Broker()
        for listener in (local, server):
            threading.Thread(target=listener.serve_forever, daemon=True).start()
        proc = subprocess.Popen(
            ["node", "-e", SCRIPT, str(server.server_port), mode],
            env={**os.environ, "PHONE_TOKEN": token},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 30
            while not server.broker.waiters:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Browser failed to join")
                time.sleep(0.05)
            result = head.train(
                head.ROOT / "runs/question-bank-distance", root, mode, 4, phone_socket=path
            )
            result["engine"] = proc.communicate("done", timeout=15)[0].strip()
            if proc.returncode:
                raise RuntimeError("Browser exited with an error")
            return result
        finally:
            if proc.poll() is None:
                head.trial.stop_group(proc)
            server.shutdown()
            local.shutdown()


def validate(result):
    for label, engine in [("cpu", "CPU"), ("webgpu", "WebGPU")]:
        row = result[label]
        if engine not in row["engine"] or not all(s["accepted"] == 1 for s in row["browser"]):
            raise RuntimeError(f"{label} did not complete every step on the expected engine")


if __name__ == "__main__":
    os.environ.update(
        PYTHONPATH=str(head.ROOT / "src"), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ls-browser-") as tmp:
        result = {mode: run(Path(tmp), mode) for mode in ("cpu", "webgpu")}
        print(json.dumps(result, indent=2))
        validate(result)
