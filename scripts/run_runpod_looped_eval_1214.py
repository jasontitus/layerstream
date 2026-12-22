#!/usr/bin/env python3
"""6-Phase LayerStream RunPod Multi-GPU `vLLM` Evaluation Driver for Looped `DeepSeek-V4.1-Flash-1214`.

Implements the complete fail-closed 6-Phase State Machine (`docs/runpod_vllm_eval_runbook.md` & `AGENTS.md`):
  - Phase 0: Offline adapter + TP contract check (`TP in {4, 8}`, never `TP=6`), `halt_head.safetensors` +
             `halt_head.json` check, and `1.35x` Prepaid Balance Gate (`GET /v2/billing/balance`, $0 cloud cost).
  - Phase 1/2: Storage-aware multi-DC placement:
             * Choice #1: `US-CA-2` + shared `NetworkVolume` `<NETWORK_VOLUME_ID>` (`10+ GB/s` VAST NFS, ~45s load).
             * Choice #2: Any DC + `disk: 530` GB pod-local NVMe (`/tmp/dsv41_local`) pulled via authenticated
               `HF_TOKEN` + `HF_HUB_ENABLE_HF_TRANSFER=1` (~2.5-3m pull, ~2m35s load). NEVER points `vllm serve`
               at a `GlobalVolume` (`FUSE.GEESEFS`).
  - Phase 3: One-shot `/v2/pods/{id}/exec` (<1 KB) ONLY to install `~/.ssh/authorized_keys` + `sshd`; all setup,
             Hopper-patched `vllm_loop_next` install + `pytest`, SSH tunnel, and `/proc/<pid>/cmdline` PID
             management run over direct `ssh -o BatchMode=yes` (zero `pgrep -f` / `pkill -f`).
  - Phase 4: Incremental per-row `fsync` checkpointing across:
             * Suite Group A (Primary Win Gate): Uncapped `panel26` Dev -> Single-Shot `blind_lcb24` across
               `Stock 1214 T=1`, `Matched Same-Ckpt T=1 w/ Adapter`, and `Looped T=3 + Phase-Gate + HALT_TAU=0.50`
               (plus `Looped T=2 + Phase-Gate` on Dev via `DSV41_LOOP_DYNAMIC_DEPTH=1` `vllm_xargs`).
             * Suite Group B (`@0xmagnus` 4-Suite Battery, `n=333`, + Decode Speed):
               `GPQA Diamond` (198 @ 32K), `LiveCodeBench 53` (53 @ 64K), `Olympiad Math` (63 = AIME25 30 +
               HMMT Feb26 33 @ 64K), and `Agentic19` (19 multi-turn repo debug tasks).
  - Phase 5: Rolling `+25m` server-side `stopAt` lease heartbeat + guaranteed `finally:` termination of ONLY
             the pod created by this session (`our_pod_id`), preserving shared persistent volumes and writing
             `runpod_master_receipt.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from typing import Any
import urllib.error
import urllib.request

WORK_ROOT = Path(os.environ.get("LAYERSTREAM_LOOP_WORK_ROOT", str(Path(__file__).resolve().parents[1] / "local_loop_1214")))
LAYERSTREAM_ROOT = Path(__file__).resolve().parents[1]
TRAINER_ROOT = Path(os.environ.get("MLX_STQ_TRAINER_ROOT", str(Path(__file__).resolve().parents[2] / "mlx-stq-trainer")))
BENCH_MANIFESTS = WORK_ROOT / "bench_manifests"
HOPPER_PLUGIN_SRC = WORK_ROOT / "vllm_loop_next_hf/runtime/vllm_loop_next"

VERIFIED_VLLM_IMAGE = "vllm/vllm-openai:nightly-5abeebdb5b181f4c625f00d58ae0cabb58c179d0"
US_CA_2_NETWORK_VOLUME_ID = os.environ.get("RUNPOD_NETWORK_VOLUME_ID", "")
MODEL_HF_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

for p in (
    str(LAYERSTREAM_ROOT / "src"),
    str(LAYERSTREAM_ROOT / "scripts"),
    str(TRAINER_ROOT / "src"),
    str(TRAINER_ROOT / "tools"),
    str(WORK_ROOT / "scripts"),
    str(BENCH_MANIFESTS),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_runpod_vllm_xray_eval import preflight_verify_adapter_for_dsv41_loop  # type: ignore


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def future_iso(minutes: float) -> str:
    t = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=minutes)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True))


def load_runpod_api_key() -> str:
    env_k = os.environ.get("RUNPOD_API_KEY", "").strip()
    if env_k:
        return env_k
    cfg_p = Path.home() / ".runpod" / "config.toml"
    if not cfg_p.is_file():
        raise FileNotFoundError(f"Missing {cfg_p} and RUNPOD_API_KEY env var")
    data = tomllib.loads(cfg_p.read_text(encoding="utf-8"))
    key = str(data.get("apikey") or data.get("api_key") or "").strip()
    if not key:
        raise RuntimeError(f"Empty apikey in {cfg_p}")
    return key


def load_hf_token() -> str:
    env_t = os.environ.get("HF_TOKEN", "").strip()
    if env_t:
        return env_t
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    raise FileNotFoundError("Missing HF_TOKEN and ~/.cache/huggingface/token (required for 3 GB/s hf_transfer)")


def load_local_ssh_pubkey() -> tuple[Path, str]:
    ssh_dir = Path.home() / ".ssh"
    for name in ("id_ed25519", "id_rsa", "id_ecdsa"):
        priv = ssh_dir / name
        pub = ssh_dir / f"{name}.pub"
        if priv.is_file() and pub.is_file():
            return priv, pub.read_text(encoding="utf-8").strip()
    # Generate dedicated ed25519 key if none exists
    ssh_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    priv = ssh_dir / "id_ed25519_runpod"
    pub = ssh_dir / "id_ed25519_runpod.pub"
    if not (priv.is_file() and pub.is_file()):
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(priv)], check=True)
    return priv, pub.read_text(encoding="utf-8").strip()


class RunPodRestClient:
    """Minimal zero-secret-leak RunPod REST v2 client (`https://api.runpod.io/v2`)."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._base = "https://api.runpod.io/v2"

    def request(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": "layerstream-looped-eval/1.0",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        last_err: Exception | None = None
        for attempt in range(5):
            req = urllib.request.Request(f"{self._base}{path}", data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {}
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:600]
                if exc.code >= 500 or exc.code == 429:
                    last_err = RuntimeError(f"RunPod {method} {path} -> HTTP {exc.code}: {err_body}")
                    time.sleep(min(10.0, 1.5 * (attempt + 1)))
                    continue
                raise RuntimeError(f"RunPod {method} {path} -> HTTP {exc.code}: {err_body}") from None
            except Exception as exc:
                last_err = exc
                time.sleep(min(10.0, 1.5 * (attempt + 1)))
        assert last_err is not None
        raise last_err

    def get_balance(self) -> dict[str, Any]:
        return self.request("GET", "/billing/balance")

    def list_pods(self) -> list[dict[str, Any]]:
        res = self.request("GET", "/pods")
        return res if isinstance(res, list) else (res.get("pods") or res.get("data") or [])

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        return self.request("GET", f"/pods/{pod_id}")

    def create_pod(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/pods", spec, timeout=45.0)

    def patch_pod(self, pod_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        return self.request("PATCH", f"/pods/{pod_id}", patch, timeout=20.0)

    def exec_once_ssh_bootstrap(self, pod_id: str, pubkey: str) -> dict[str, Any]:
        # Strictly < 1 KB one-shot SSH key drop per Runbook Phase 3 (array command per REST v2 PodExecRequest)
        cmd = (
            "mkdir -p ~/.ssh /run/sshd && chmod 700 ~/.ssh && "
            f"(grep -qxF '{pubkey}' ~/.ssh/authorized_keys 2>/dev/null || echo '{pubkey}' >> ~/.ssh/authorized_keys) && "
            "chmod 600 ~/.ssh/authorized_keys && "
            "(apt-get -qq update && apt-get -qq install -y openssh-server rsync >/dev/null 2>&1 || true) && "
            "(/usr/sbin/sshd 2>/dev/null || service ssh start 2>/dev/null || true) && echo SSH_READY"
        )
        assert len(cmd) < 1024, "exec command exceeded 1 KB cap"
        for _ in range(24):
            try:
                return self.request(
                    "POST",
                    f"/pods/{pod_id}/exec",
                    {"command": ["sh", "-c", cmd], "timeoutSeconds": 25},
                    timeout=35.0,
                )
            except RuntimeError as exc:
                if "HTTP 409" in str(exc):
                    time.sleep(5.0)
                    continue
                raise
        raise TimeoutError(f"Pod {pod_id} container remained in 409 starting state during SSH bootstrap")

    def terminate_pod(self, pod_id: str) -> None:
        try:
            self.request("POST", f"/pods/{pod_id}/action", {"action": "terminate"}, timeout=25.0)
        except Exception:
            self.request("DELETE", f"/pods/{pod_id}", timeout=25.0)


def phase0_offline_preflight(
    adapter_dir: Path,
    *,
    tp_size: int,
    est_minutes: float,
    est_hourly_usd: float,
    safety_mult: float = 1.35,
    allow_low_balance_preflight: bool = False,
) -> dict[str, Any]:
    """Phase 0 ($0.00 cloud cost): verify adapter, halting head, Hopper plugin, benchmark manifests, and prepaid balance."""
    if tp_size not in (1, 2, 4, 8):
        raise ValueError(f"Invalid tp_size={tp_size}: wo_a_groups=8 requires TP in {{1, 2, 4, 8}} (never TP=6!)")
    rep = preflight_verify_adapter_for_dsv41_loop(adapter_dir, tp_size=tp_size)
    if rep["control"] is not False:
        raise ValueError(f"Looped bundle {adapter_dir} must have loop.json control=false, got {rep['control']}")

    hh_st = adapter_dir / "halt_head.safetensors"
    hh_js = adapter_dir / "halt_head.json"
    if not hh_st.is_file():
        raise FileNotFoundError(f"Missing {hh_st}")
    if not hh_js.is_file():
        # Auto-emit canonical halt_head.json matching train_halt_head_1214.py & Sushi 1.11.2
        hh_js.write_text(
            json.dumps(
                {
                    "collapse": "learned",
                    "stream_softmax": False,
                    "unit_rms": True,
                    "min_depth": 2,
                    "tau": 0.50,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    hh_meta = json.loads(hh_js.read_text(encoding="utf-8"))
    if hh_meta.get("stream_softmax") is not False or int(hh_meta.get("min_depth", 0)) != 2:
        raise ValueError(f"Invalid halt_head.json contract: {hh_meta}")

    if not (HOPPER_PLUGIN_SRC / "dsv41_loop/plugin.py").is_file():
        raise FileNotFoundError(f"Missing Hopper-patched vllm_loop_next at {HOPPER_PLUGIN_SRC}")

    required_manifests = [
        BENCH_MANIFESTS / "lcb53.txt",
        BENCH_MANIFESTS / "hard45.txt",
        BENCH_MANIFESTS / "hard20_disjoint.txt",
        BENCH_MANIFESTS / "lcb_eval.py",
        BENCH_MANIFESTS / "agentic_tool_eval.py",
        BENCH_MANIFESTS / "hmmt_feb_2026.jsonl",
        Path(os.environ.get("PUBLIC_BENCHMARKS_DIR", "data/public_benchmarks")) / "gpqa_diamond.jsonl",
        Path(os.environ.get("PUBLIC_BENCHMARKS_DIR", "data/public_benchmarks")) / "aime_2025.jsonl",
        Path(os.environ.get("PUBLIC_BENCHMARKS_DIR", "data/public_benchmarks")) / "test6.jsonl",
    ]
    for mp in required_manifests:
        if not mp.is_file():
            raise FileNotFoundError(f"Missing benchmark manifest: {mp}")

    rp = RunPodRestClient(load_runpod_api_key())
    bal = rp.get_balance()
    bal_usd = float(bal.get("balanceAmount") or 0.0)
    req_usd = round(safety_mult * est_hourly_usd * (est_minutes / 60.0), 2)
    active_pods = [
        {"id": p.get("id"), "name": p.get("name"), "stopAt": p.get("stopAt")}
        for p in rp.list_pods()
    ]
    budget_ok = bal_usd >= req_usd
    report = {
        "phase0_ok": budget_ok or allow_low_balance_preflight,
        "budget_gate_passed": budget_ok,
        "balance_usd": round(bal_usd, 4),
        "required_budget_usd": req_usd,
        "est_minutes": est_minutes,
        "est_hourly_usd": est_hourly_usd,
        "safety_multiplier": safety_mult,
        "active_account_pods": active_pods,
        "adapter_preflight": rep,
        "halt_head_bytes": hh_st.stat().st_size,
        "halt_head_meta": hh_meta,
        "hopper_plugin_src": str(HOPPER_PLUGIN_SRC),
    }
    if not budget_ok and not allow_low_balance_preflight:
        raise RuntimeError(
            f"Phase-0 Prepaid Balance Gate FAILED: balanceAmount=${bal_usd:.2f} < RequiredBudget=${req_usd:.2f} "
            f"(1.35x * ${est_hourly_usd:.2f}/hr * {est_minutes:.0f}m; active_pods={active_pods}). "
            "Top up RunPod prepaid balance before provisioning GPUs."
        )
    return report


# ---------------------------------------------------------------------------
# Phase 2 & 3: Pod Placement, Direct SSH Control Plane, & Rolling Heartbeat
# ---------------------------------------------------------------------------

def extract_ssh_endpoint(pod: dict[str, Any]) -> tuple[str, int] | None:
    """Extract public `(ip, tcp_port_for_22)` from RunPod REST v2 pod JSON (`ssh.direct` or `runtime.ports`)."""
    ssh_direct = (pod.get("ssh") or {}).get("direct")
    if isinstance(ssh_direct, dict) and ssh_direct.get("host") and ssh_direct.get("port"):
        return str(ssh_direct["host"]), int(ssh_direct["port"])
    runtime = pod.get("runtime") or {}
    for pt in runtime.get("ports") or []:
        if pt.get("private") == 22 and pt.get("ip") and pt.get("public"):
            return str(pt["ip"]), int(pt["public"])
        if pt.get("privatePort") == 22 and pt.get("isIpPublic") and pt.get("ip") and pt.get("publicPort"):
            return str(pt["ip"]), int(pt["publicPort"])
    return None


def pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class DirectSSHPodSession:
    """Manages a single RunPod multi-GPU pod via direct SSH + rolling `stopAt` lease + guaranteed teardown."""

    def __init__(
        self,
        rp: RunPodRestClient,
        *,
        pod_id: str,
        ssh_host: str,
        ssh_port: int,
        ssh_key: Path,
        uses_us_ca_2_nfs: bool,
        tp_size: int,
        out_dir: Path,
    ) -> None:
        self.rp = rp
        self.pod_id = pod_id
        self.ssh_host = ssh_host
        self.ssh_port = ssh_port
        self.ssh_key = ssh_key
        self.uses_us_ca_2_nfs = uses_us_ca_2_nfs
        self.tp_size = tp_size
        self.out_dir = out_dir
        self.local_api_port = pick_free_local_port()
        self._tunnel_proc: subprocess.Popen[str] | None = None
        self._stop_hb = threading.Event()
        self._hb_thread: threading.Thread | None = None

    def _ssh_base(self) -> list[str]:
        return [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=12",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4",
            "-i", str(self.ssh_key),
            "-p", str(self.ssh_port),
            f"root@{self.ssh_host}",
        ]

    def run_ssh(self, script: str, *, timeout: float = 900.0, check: bool = True) -> subprocess.CompletedProcess[str]:
        res = subprocess.run(
            [*self._ssh_base(), "/bin/bash -s"],
            input=script,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if check and res.returncode != 0:
            raise RuntimeError(
                f"SSH command failed on pod {self.pod_id} (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}"
            )
        return res

    def rsync_to_pod(self, local_path: Path, remote_dir: str) -> None:
        self.run_ssh(f"mkdir -p {remote_dir}", timeout=30.0)
        rsh = (
            f"ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
            f"-i {self.ssh_key} -p {self.ssh_port}"
        )
        src = f"{local_path}/" if local_path.is_dir() else str(local_path)
        subprocess.run(
            ["rsync", "-rlptDz", "--no-owner", "--no-group", "--delete", "-e", rsh, src, f"root@{self.ssh_host}:{remote_dir}/"],
            check=True,
            timeout=300.0,
        )

    def start_heartbeat_and_tunnel(self) -> None:
        cmd = [
            "ssh",
            "-N",
            "-L", f"127.0.0.1:{self.local_api_port}:127.0.0.1:8000",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4",
            "-i", str(self.ssh_key),
            "-p", str(self.ssh_port),
            f"root@{self.ssh_host}",
        ]
        self._tunnel_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)

        def _hb_loop() -> None:
            while not self._stop_hb.wait(240.0):
                try:
                    bal = float(self.rp.get_balance().get("balanceAmount") or 0.0)
                    if bal >= 1.25:
                        self.rp.patch_pod(self.pod_id, {"stopAt": future_iso(25.0)})
                except Exception:
                    pass

        self._hb_thread = threading.Thread(target=_hb_loop, daemon=True)
        self._hb_thread.start()

    def close_local(self) -> None:
        self._stop_hb.set()
        if self._tunnel_proc is not None and self._tunnel_proc.poll() is None:
            self._tunnel_proc.terminate()
            try:
                self._tunnel_proc.wait(timeout=5.0)
            except Exception:
                self._tunnel_proc.kill()

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.local_api_port}/v1"


def provision_runpod_gpu_session(
    rp: RunPodRestClient,
    *,
    tp_size: int,
    out_dir: Path,
    pod_name: str = "dsv41-1214-looped-eval",
    attach_pod_id: str = "",
    attach_uses_nfs: bool = True,
) -> DirectSSHPodSession:
    """Phase 2 & 3: Attach to existing session pod or try `US-CA-2` + `NetworkVolume` `<NETWORK_VOLUME_ID>` -> `530 GB` NVMe."""
    ssh_key, pubkey = load_local_ssh_pubkey()

    if attach_pod_id:
        pod_id = attach_pod_id
        uses_nfs = attach_uses_nfs
        print(f"[{now_iso()}] [Phase 2] Attaching to already-provisioned session pod id={pod_id} (nfs={uses_nfs})", flush=True)
    else:
        # Candidate placement ladder (strictly REST v2 schema, TP in {4, 8}, NEVER TP=6, NEVER GlobalVolume for weights!)
        base_ctr = {
            "name": pod_name,
            "image": VERIFIED_VLLM_IMAGE,
            "entrypoint": ["/bin/bash", "-c"],
            "cmd": ["mkdir -p /run/sshd && (/usr/sbin/sshd 2>/dev/null || true) && sleep infinity"],
            "startSsh": True,
            "ports": ["22/tcp", "8000/http"],
        }
        attempts: list[tuple[str, bool, dict[str, Any]]] = []
        if tp_size == 4:
            for gpu_id in ("NVIDIA H200", "NVIDIA B200"):
                attempts.append((
                    f"US-CA-2 + NetworkVolume ({gpu_id} x4)",
                    True,
                    {
                        **base_ctr,
                        "gpu": {"id": gpu_id, "count": 4, "minRamPerGpu": 80},
                        "dataCenterIds": ["US-CA-2"],
                        "disk": 80,
                        "mounts": {"network": [{"volumeId": US_CA_2_NETWORK_VOLUME_ID, "path": "/workspace"}]},
                        "stopAt": future_iso(30.0),
                    },
                ))
            for gpu_id in ("NVIDIA H200", "NVIDIA B200"):
                attempts.append((
                    f"Any-DC + 530GB Local NVMe ({gpu_id} x4)",
                    False,
                    {
                        **base_ctr,
                        "gpu": {"id": gpu_id, "count": 4, "minRamPerGpu": 80},
                        "disk": 530,
                        "stopAt": future_iso(30.0),
                    },
                ))
        elif tp_size == 8:
            for gpu_id in ("NVIDIA H100 80GB HBM3", "NVIDIA H200"):
                attempts.append((
                    f"Any-DC + 530GB Local NVMe ({gpu_id} x8)",
                    False,
                    {
                        **base_ctr,
                        "gpu": {"id": gpu_id, "count": 8, "minRamPerGpu": 48},
                        "disk": 530,
                        "stopAt": future_iso(30.0),
                    },
                ))
        else:
            raise ValueError(f"Unsupported cloud multi-GPU tp_size={tp_size}")

        created_pod: dict[str, Any] | None = None
        uses_nfs = False
        last_err = ""
        for desc, is_nfs, spec in attempts:
            try:
                print(f"[{now_iso()}] [Phase 2] Attempting pod placement: {desc}", flush=True)
                created_pod = rp.create_pod(spec)
                uses_nfs = is_nfs
                print(f"[{now_iso()}] [Phase 2] Provisioned pod id={created_pod.get('id')} via {desc}", flush=True)
                break
            except Exception as exc:
                last_err = f"{desc}: {exc}"
                print(f"[{now_iso()}] [Phase 2] Unavailable ({last_err})", flush=True)

        if created_pod is None or not created_pod.get("id"):
            raise RuntimeError(f"All RunPod GPU placement candidates failed. Last error: {last_err}")
        pod_id = str(created_pod["id"])

    try:
        deadline = time.monotonic() + 960.0
        ssh_ep: tuple[str, int] | None = None
        while time.monotonic() < deadline:
            pinfo = rp.get_pod(pod_id)
            st = str(pinfo.get("status") or pinfo.get("desiredStatus") or "")
            ssh_ep = extract_ssh_endpoint(pinfo)
            if st == "RUNNING" and ssh_ep is not None and pinfo.get("runtime") is not None:
                break
            time.sleep(5.0)
        if ssh_ep is None:
            raise TimeoutError(f"Timed out waiting for container start + public SSH port on pod {pod_id}")

        print(f"[{now_iso()}] [Phase 3] Container started on {pod_id}; bootstrapping SSH on {ssh_ep[0]}:{ssh_ep[1]}...", flush=True)
        rp.exec_once_ssh_bootstrap(pod_id, pubkey)
        sess = DirectSSHPodSession(
            rp,
            pod_id=pod_id,
            ssh_host=ssh_ep[0],
            ssh_port=ssh_ep[1],
            ssh_key=ssh_key,
            uses_us_ca_2_nfs=uses_nfs,
            tp_size=tp_size,
            out_dir=out_dir,
        )
        # Wait for direct SSH readiness
        for _ in range(25):
            r = sess.run_ssh("echo DIRECT_SSH_OK", timeout=15.0, check=False)
            if r.returncode == 0 and "DIRECT_SSH_OK" in r.stdout:
                break
            time.sleep(2.0)
        else:
            raise RuntimeError(f"Direct SSH failed to connect to {ssh_ep[0]}:{ssh_ep[1]}")

        rp.patch_pod(pod_id, {"stopAt": future_iso(28.0)})
        sess.start_heartbeat_and_tunnel()
        return sess
    except Exception:
        rp.terminate_pod(pod_id)
        raise


def stage_weights_plugin_and_adapter(sess: DirectSSHPodSession, adapter_dir: Path, remote_tag: str) -> tuple[str, str]:
    """Install Hopper-patched `vllm_loop_next` (+ unit tests), stage adapter, and ensure 48/48 FP8 shards exist."""
    remote_adapter = (
        f"/workspace/adapters/{remote_tag}" if sess.uses_us_ca_2_nfs else f"/tmp/adapters/{remote_tag}"
    )
    remote_model = "/workspace/models/DeepSeek-V4.1-Flash-1214" if sess.uses_us_ca_2_nfs else "/tmp/dsv41_local"
    live_chk = sess.run_ssh(
        "PID=$(cat /tmp/vllm_loop.pid 2>/dev/null || echo 0)\n"
        "if [ -r \"/proc/$PID/cmdline\" ] && tr '\\0' ' ' < \"/proc/$PID/cmdline\" | grep -q 'vllm'; then echo LIVE; else echo NO; fi\n",
        timeout=15.0,
    ).stdout.strip()
    if live_chk == "LIVE":
        print(f"[{now_iso()}] [Phase 3] Live vLLM daemon detected on pod; keeping staged plugin & adapter untouched.", flush=True)
        return remote_model, remote_adapter

    print(f"[{now_iso()}] [Phase 3] Uploading Hopper-patched vllm_loop_next & running unit tests...", flush=True)
    sess.rsync_to_pod(HOPPER_PLUGIN_SRC, "/tmp/vllm_loop_next_hopper")
    sess.run_ssh(
        "set -euo pipefail\n"
        "pip install -q --no-deps --no-build-isolation /tmp/vllm_loop_next_hopper\n"
        "pytest -q /tmp/vllm_loop_next_hopper/tests/test_vllm_loop_next.py\n",
        timeout=180.0,
    )

    print(f"[{now_iso()}] [Phase 3] Uploading ~135 MB looped bundle -> {remote_adapter}", flush=True)
    sess.rsync_to_pod(adapter_dir, remote_adapter)

    if sess.uses_us_ca_2_nfs:
        remote_model = "/workspace/models/DeepSeek-V4.1-Flash-1214"
        sess.run_ssh(
            f"python3 - <<'PY'\n"
            f"import json, pathlib\n"
            f"m = pathlib.Path('{remote_model}')\n"
            f"idx = json.loads((m / 'model.safetensors.index.json').read_text())\n"
            f"shards = sorted(set(idx['weight_map'].values()))\n"
            f"assert len(shards) == 48 and all((m / s).is_file() and (m / s).stat().st_size > 0 for s in shards)\n"
            f"print('Verified 48/48 NFS model shards at', m)\n"
            f"PY\n",
            timeout=60.0,
        )
    else:
        remote_model = "/tmp/dsv41_local"
        hf_tok = load_hf_token()
        print(f"[{now_iso()}] [Phase 2 Fallback] Pulling {MODEL_HF_REPO} -> {remote_model} via hf_transfer...", flush=True)
        # Pass HF_TOKEN via stdin env inside Python so it never appears in shell argv/logs
        pull_script = (
            "set -euo pipefail\n"
            "pip install -q -U hf_transfer huggingface_hub\n"
            "HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PY'\n"
            "import json, os, pathlib\n"
            "from huggingface_hub import snapshot_download\n"
            f"tok = {json.dumps(hf_tok)}\n"
            f"dst = pathlib.Path('{remote_model}')\n"
            f"snapshot_download(repo_id='{MODEL_HF_REPO}', local_dir=str(dst), token=tok)\n"
            "idx = json.loads((dst / 'model.safetensors.index.json').read_text())\n"
            "shards = sorted(set(idx['weight_map'].values()))\n"
            "assert len(shards) == 48 and all((dst / s).is_file() and (dst / s).stat().st_size > 0 for s in shards)\n"
            "print('Pulled & verified 48/48 local NVMe shards!')\n"
            "PY\n"
        )
        sess.run_ssh(pull_script, timeout=1200.0)
    return remote_model, remote_adapter


def stop_remote_vllm(sess: DirectSSHPodSession) -> None:
    """Stop vLLM strictly via `/tmp/vllm_loop.pid` + `/proc/<pid>/cmdline` (never `pgrep -f` / `pkill -f`)."""
    sess.run_ssh(
        "if [ -f /tmp/vllm_loop.pid ]; then\n"
        "  PID=$(cat /tmp/vllm_loop.pid 2>/dev/null || true)\n"
        "  if [ -n \"$PID\" ] && [ -r \"/proc/$PID/cmdline\" ] && tr '\\0' ' ' < \"/proc/$PID/cmdline\" | grep -q 'vllm'; then\n"
        "    kill -TERM \"$PID\" 2>/dev/null || true\n"
        "    for _ in $(seq 1 30); do [ -d \"/proc/$PID\" ] || break; sleep 1; done\n"
        "    kill -KILL \"$PID\" 2>/dev/null || true\n"
        "  fi\n"
        "  rm -f /tmp/vllm_loop.pid\n"
        "fi\n",
        timeout=60.0,
    )


def start_remote_vllm(
    sess: DirectSSHPodSession,
    *,
    tag: str,
    remote_model: str,
    remote_adapter: str,
    served_model_name: str,
    loop_env: dict[str, str],
    startup_timeout_s: float = 2100.0,
) -> None:
    """Start `vllm serve` (or attach if `[tag]` is already starting/running!) and verify all TP ranks bind `dsv41_loop`."""
    already = sess.run_ssh(
        f"if [ -f /tmp/vllm_loop.pid ] && [ -f /tmp/vllm_{tag}.log ]; then\n"
        "  PID=$(cat /tmp/vllm_loop.pid 2>/dev/null || echo 0)\n"
        "  if [ -r \"/proc/$PID/cmdline\" ] && tr '\\0' ' ' < \"/proc/$PID/cmdline\" | grep -q 'vllm'; then\n"
        "    echo ALIVE:$PID; exit 0\n"
        "  fi\n"
        "fi\n"
        "echo NONE\n",
        timeout=20.0,
    ).stdout.strip()
    if already.startswith("ALIVE:"):
        print(f"[{now_iso()}] [Phase 3] Attaching to already-starting/running vLLM [{tag}] ({already})...", flush=True)
    else:
        stop_remote_vllm(sess)
        env_exports = "\n".join(f"export {k}={json.dumps(v)}" for k, v in sorted(loop_env.items()))
        boot_script = f"""set -euo pipefail
export HF_HUB_OFFLINE=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_RUST_FRONTEND=1
export VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION=1
export VLLM_PLUGINS=dsv41_loop
export VLLM_LATE_ADMISSION_LAYER=-1
export NCCL_BUFFSIZE=1048576
export NCCL_NVLS_ENABLE=0
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export DSV41_LOOP_DIR={json.dumps(remote_adapter)}
{env_exports}

# Ensure nvcc >= 12.9 + unversioned libcudart.so in CUDA_HOME for DeepGEMM JIT
if ! {{ [ -x /usr/local/cuda/bin/nvcc ] && [ -e /usr/local/cuda/lib64/libcudart.so ]; }}; then
  python3 - /tmp/cuda_home <<'PY'
import pathlib, shutil, site, sys
ch = pathlib.Path(sys.argv[1])
if not (ch / "bin/nvcc").is_file():
    for sub in ("bin", "include", "lib64"):
        (ch / sub).mkdir(parents=True, exist_ok=True)
    if not (ch / "lib").exists():
        (ch / "lib").symlink_to("lib64")
    roots = []
    for sp in site.getsitepackages():
        nv = pathlib.Path(sp) / "nvidia"
        if nv.is_dir():
            for d in sorted(nv.iterdir()):
                if d.is_dir():
                    roots.append(d)
    sys_c = pathlib.Path("/usr/local/cuda")
    if sys_c.is_dir():
        roots.append(sys_c)
    for r in roots:
        for sub, dst_sub in (("bin", "bin"), ("include", "include"), ("lib", "lib64"), ("lib64", "lib64")):
            s = r / sub
            if not s.is_dir(): continue
            for it in s.rglob("*"):
                t = ch / dst_sub / it.relative_to(s)
                if it.is_dir(): t.mkdir(parents=True, exist_ok=True)
                elif not t.exists() and not t.is_symlink():
                    t.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(it, t) if sub == "bin" and not it.is_symlink() else t.symlink_to(it.resolve())
        if (r / "nvvm").is_dir() and not (ch / "nvvm").exists():
            (ch / "nvvm").symlink_to((r / "nvvm").resolve())
    for sp in site.getsitepackages():
        tl = pathlib.Path(sp) / "torch/lib"
        if tl.is_dir():
            for f in tl.glob("libcudart.so*"):
                if not (ch / "lib64" / f.name).exists():
                    (ch / "lib64" / f.name).symlink_to(f.resolve())
    for so in sorted((ch / "lib64").glob("lib*.so.*")):
        b = ch / "lib64" / (so.name.split(".so.")[0] + ".so")
        if not b.exists() and not b.is_symlink():
            b.symlink_to(so.name)
PY
  if [ -x /tmp/cuda_home/bin/nvcc ]; then
    export CUDA_HOME=/tmp/cuda_home
    export CUDA_PATH=/tmp/cuda_home
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${{LD_LIBRARY_PATH:-}}"
  fi
fi

EXTRA_ARGS=()
if vllm serve --help 2>&1 | grep -q -- '--language-model-only'; then
  EXTRA_ARGS+=(--language-model-only)
fi

rm -f /tmp/vllm_*.log
nohup vllm serve {json.dumps(remote_model)} \
  --served-model-name {json.dumps(served_model_name)} \
  --host 127.0.0.1 \
  --port 8000 \
  --tensor-parallel-size {sess.tp_size} \
  "${{EXTRA_ARGS[@]}}" \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v41 \
  --kv-cache-dtype fp8_ds_mla \
  --engram-config '{{"cpu_offload":true}}' \
  --max-model-len 65536 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --no-swa-bounded-replay \
  --compilation-config '{{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}}' \
  > /tmp/vllm_{tag}.log 2>&1 &
echo $! > /tmp/vllm_loop.pid
"""
        print(f"[{now_iso()}] [Phase 3] Booting vLLM [{tag}] (TP={sess.tp_size})...", flush=True)
        sess.run_ssh(boot_script, timeout=90.0)

    expect_bind = int(loop_env.get("DSV41_LOOP_DEPTH", "1")) > 1 or loop_env.get("DSV41_LOOP_CONTROL_T1") == "1"
    t0 = time.monotonic()
    while time.monotonic() - t0 < startup_timeout_s:
        chk = sess.run_ssh(
            f"PID=$(cat /tmp/vllm_loop.pid 2>/dev/null || echo 0)\n"
            f"if [ ! -d \"/proc/$PID\" ]; then echo DEAD; tail -n 60 /tmp/vllm_{tag}.log | tr '\\r' '\\n'; exit 0; fi\n"
            f"if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then\n"
            f"  BC=$(grep -c 'dsv41_loop: bound weights on tp_rank=' /tmp/vllm_{tag}.log 2>/dev/null || echo 0)\n"
            f"  echo \"READY:$BC\"\n"
            f"else\n"
            f"  echo WAITING\n"
            f"  tail -n 3 /tmp/vllm_{tag}.log | tr '\\r' '\\n'\n"
            f"fi\n",
            timeout=30.0,
        ).stdout
        if chk.startswith("DEAD"):
            raise RuntimeError(f"vLLM [{tag}] exited during startup:\n{chk}")
        if chk.startswith("READY:"):
            bc = int(chk.splitlines()[0].split(":")[1].strip() or "0")
            if expect_bind and bc < sess.tp_size:
                raise RuntimeError(f"Expected {sess.tp_size} TP ranks to bind dsv41_loop, got {bc}")
            print(
                f"[{now_iso()}] [Phase 3] vLLM [{tag}] READY in {time.monotonic() - t0:.1f}s (bound_ranks={bc}/{sess.tp_size})",
                flush=True,
            )
            return
        time.sleep(5.0)
    raise TimeoutError(f"Timed out waiting for vLLM [{tag}] health after {startup_timeout_s}s")


# ---------------------------------------------------------------------------
# Phase 4: OpenAI Client + Incremental Checkpointed Suite Evaluators
# ---------------------------------------------------------------------------

def vllm_chat(
    api_base: str,
    payload: dict[str, Any],
    *,
    vllm_xargs: dict[str, Any] | None = None,
    timeout_s: float = 1800.0,
) -> tuple[dict[str, Any], float]:
    body = dict(payload)
    # In DeepSeek-V4.1-Flash-1214's chat_template.jinja, "medium" and "high" both map identically
    # to budget=75, while vLLM's OpenAI validator only whitelists ("low", "high", "xhigh", "max").
    if body.get("reasoning_effort") == "medium":
        body["reasoning_effort"] = "high"
    body.pop("enable_thinking", None)
    if vllm_xargs:
        body["vllm_xargs"] = dict(vllm_xargs)
    raw_req = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer EMPTY"}
    last_err = ""
    for attempt in range(3):
        try:
            t0 = time.monotonic()
            req = urllib.request.Request(f"{api_base.rstrip('/')}/chat/completions", data=raw_req, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data, time.monotonic() - t0
        except urllib.error.HTTPError as exc:
            err_txt = exc.read().decode("utf-8", errors="replace")[:500]
            last_err = f"HTTPError {exc.code}: {err_txt}"
            if exc.code == 400:
                break
            time.sleep(3.0 * (attempt + 1))
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"vLLM chat failed after 3 attempts: {last_err}")


def split_reasoning_and_content(msg: dict[str, Any]) -> tuple[str, str]:
    vis = str(msg.get("content") or "")
    rsn = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    if "</think>" in vis and not rsn:
        r_part, v_part = vis.split("</think>", 1)
        rsn = r_part.replace("<think>", "").strip()
        vis = v_part.strip()
    return rsn, vis


class TunnelServerAdapter:
    """Drop-in `.chat()` adapter so `eval_gen_vs_baseline_1214.run_agent_episode` runs against RunPod vLLM!"""

    def __init__(self, api_base: str, vllm_xargs: dict[str, Any] | None = None) -> None:
        self.api_base = api_base
        self.vllm_xargs = vllm_xargs

    def chat(self, payload: dict[str, Any], timeout_s: float = 1800.0) -> tuple[dict[str, Any], float]:
        p = dict(payload)
        p.pop("enable_thinking", None)
        return vllm_chat(self.api_base, p, vllm_xargs=self.vllm_xargs, timeout_s=timeout_s)


def eval_panel_suite_runpod(
    *,
    api_base: str,
    model_name: str,
    arm_name: str,
    panel: list[dict[str, Any]],
    out_jsonl: Path,
    vllm_xargs: dict[str, Any] | None,
    workers: int = 24,
    lcb_max_tokens: int = 65536,
) -> dict[str, Any]:
    """Evaluate `panel26` or `blind_lcb24` in parallel with per-task fsync checkpointing."""
    from eval_gen_vs_baseline_1214 import grade_class_method, run_agent_episode  # type: ignore
    from layerstream import livecodebench as lcb, progression  # type: ignore
    import run_make_loop_win_1214 as M  # type: ignore

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["task_id"]] = r

    lock = threading.Lock()
    srv_adapter = TunnelServerAdapter(api_base, vllm_xargs=vllm_xargs)

    def _one(entry: dict[str, Any]) -> dict[str, Any]:
        tid = entry["task_id"]
        cat = entry["category"]
        raw = entry["raw"]
        if cat == "antistall_agents_tools":
            body = {
                "model": model_name,
                "messages": [{"role": "system", "content": raw["system"]}, {"role": "user", "content": raw["user"]}],
                "tools": raw["tools"],
                "reasoning_effort": "medium",
                "max_tokens": 4096,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": 1214,
            }
            resp, dt_s = vllm_chat(api_base, body, vllm_xargs=vllm_xargs, timeout_s=600.0)
            ch = resp["choices"][0]
            msg = ch["message"]
            rsn, vis = split_reasoning_and_content(msg)
            us = resp.get("usage") or {}
            ctok = int(us.get("completion_tokens") or 0)
            rtok = int((us.get("completion_tokens_details") or {}).get("reasoning_tokens") or max(1, len(rsn) // 4))
            tcs = msg.get("tool_calls") or []
            max_rtok = int(raw.get("max_reasoning_tokens") or 450)
            ok = ch.get("finish_reason") == "stop" and len(tcs) == 0 and len(vis.strip()) >= 40 and rtok <= max_rtok
            rec = {
                "task_id": tid, "category": cat, "passed": ok,
                "grade": f"passed(rtok={rtok}<={max_rtok})" if ok else f"failed(finish={ch.get('finish_reason')},tools={len(tcs)},rtok={rtok}/{max_rtok})",
                "finish_reason": ch.get("finish_reason"), "tokens": ctok, "reasoning_tokens": rtok,
                "seconds": round(dt_s, 3), "request_sha256": sha256_json(body), "response_sha256": sha256_text(vis + "\n" + rsn),
            }
        elif cat == "algo_class_method":
            body = {
                "model": model_name,
                "messages": [{"role": "user", "content": raw["prompt"]}],
                "reasoning_effort": "medium",
                "max_tokens": 65536,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": 1214,
            }
            resp, dt_s = vllm_chat(api_base, body, vllm_xargs=vllm_xargs, timeout_s=1200.0)
            ch = resp["choices"][0]
            msg = ch["message"]
            rsn, vis = split_reasoning_and_content(msg)
            us = resp.get("usage") or {}
            ctok = int(us.get("completion_tokens") or 0)
            rtok = int((us.get("completion_tokens_details") or {}).get("reasoning_tokens") or (len(rsn) // 4))
            ok, grade = grade_class_method(raw, vis)
            rec = {
                "task_id": tid, "category": cat, "passed": ok, "grade": grade,
                "finish_reason": ch.get("finish_reason"), "tokens": ctok, "reasoning_tokens": rtok,
                "seconds": round(dt_s, 3), "request_sha256": sha256_json(body), "response_sha256": sha256_text(vis + "\n" + rsn),
            }
        elif cat == "agent_parallel_repo":
            ep = run_agent_episode(srv_adapter, raw, model_name)
            rec = {
                "task_id": tid, "category": cat, "passed": bool(ep["passed"]), "grade": str(ep["grade"]),
                "finish_reason": "stop" if ep["passed"] else "agent_fail",
                "tokens": int(ep["tokens"]), "reasoning_tokens": int(ep["reasoning_tokens"]),
                "seconds": round(float(ep["seconds"]), 3),
            }
        elif cat == "lcb_hard":
            p_cfg = {
                "model": str(M.MODEL_DIR),
                "effort": "high",
                "reasoning_budget_tokens": None,
                "max_tokens": lcb_max_tokens,
                "temperature": 0.0,
                "seed": 1214,
            }
            body = progression.payload(p_cfg, raw)
            body["model"] = model_name
            body.pop("reasoning_budget_tokens", None)
            body.pop("enable_thinking", None)
            resp, dt_s = vllm_chat(api_base, body, vllm_xargs=vllm_xargs, timeout_s=1800.0)
            ch = resp["choices"][0]
            msg = ch["message"]
            rsn, vis = split_reasoning_and_content(msg)
            us = resp.get("usage") or {}
            ctok = int(us.get("completion_tokens") or 0)
            rtok = int((us.get("completion_tokens_details") or {}).get("reasoning_tokens") or (len(rsn) // 4))
            comp = {
                "text": vis,
                "finish_reason": str(ch.get("finish_reason") or "stop"),
                "finish_cause": progression.finish_cause(ch),
                "tokens": ctok,
                "prompt_tokens": int(us.get("prompt_tokens") or 0),
                "request_sha": progression.digest(body),
            }
            code = lcb.extract(comp)
            if not code:
                lcb_grade = lcb.missing_grade(code)
            else:
                method = json.loads(raw["metadata"]).get("func_name")
                pub_cases, priv_cases = lcb.cases(raw)
                lcb_grade = "passed"
                for lbl, tlist in (("public", pub_cases), ("private", priv_cases)):
                    for tc_item in tlist:
                        try:
                            with tempfile.TemporaryDirectory(prefix="lcb_rp_") as td:
                                pr = subprocess.run(
                                    [sys.executable, "-I", "-B", "-c", lcb.GUEST],
                                    input=json.dumps([code, method, tc_item["input"]]),
                                    cwd=td, capture_output=True, text=True, timeout=10.0,
                                )
                            got_out = pr.stdout if pr.returncode == 0 else None
                        except Exception:
                            got_out = None
                        if not lcb.matches(got_out, tc_item["output"], method):
                            lcb_grade = f"failed_{lbl}"
                            break
                    if lcb_grade != "passed":
                        break
            rec = {
                "task_id": tid, "category": cat, "passed": lcb_grade == "passed", "grade": lcb_grade,
                "finish_reason": comp["finish_reason"], "tokens": ctok, "reasoning_tokens": rtok,
                "seconds": round(dt_s, 3), "request_sha256": sha256_json(body), "response_sha256": sha256_text(vis + "\n" + rsn),
            }
        else:
            raise ValueError(f"Unknown category {cat}")

        with lock:
            with out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            done[tid] = rec
            p_cnt = sum(int(v["passed"]) for v in done.values())
            print(f"[{now_iso()}] [{arm_name} {len(done)}/{len(panel)} {tid}] pass={rec['passed']} grade={rec['grade']} tok={rec['tokens']} ({p_cnt}/{len(done)})", flush=True)
        return rec

    todo = [e for e in panel if e["task_id"] not in done]
    t_wall0 = time.monotonic()
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(todo))) as pool:
            list(pool.map(_one, todo))
    wall_s = round(time.monotonic() - t_wall0, 2)
    rows = [done[e["task_id"]] for e in panel]
    return {
        "arm": arm_name,
        "passed": sum(int(r["passed"]) for r in rows),
        "total": len(rows),
        "total_tokens": sum(int(r["tokens"]) for r in rows),
        "total_reasoning_tokens": sum(int(r["reasoning_tokens"]) for r in rows),
        "wall_seconds": wall_s,
        "results": {r["task_id"]: r for r in rows},
    }


# ---------------------------------------------------------------------------
# @0xmagnus 4-Suite Battery Evaluators (GPQA 198, Olympiad Math 63, LCB53, Agentic19)
# ---------------------------------------------------------------------------

_BOXED_START_RE = re.compile(r"\\boxed\s*\{")
_GPQA_LETTER_RE = [
    re.compile(r"\\boxed\s*\{\s*(?:\\text\s*\{\s*)?\(?([ABCD])\)?\s*\}?\s*\}", re.IGNORECASE),
    re.compile(r"(?:correct|final)\s+answer\s*(?:is|:)\s*\**\(?([ABCD])\)?\**", re.IGNORECASE),
    re.compile(r"Answer\s*:\s*\**\(?([ABCD])\)?\**", re.IGNORECASE),
]


def extract_last_boxed(text: str) -> str | None:
    hits: list[str] = []
    for m in _BOXED_START_RE.finditer(text or ""):
        i = m.end()
        depth = 1
        buf: list[str] = []
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
                buf.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    buf.append(ch)
            else:
                buf.append(ch)
            i += 1
        if depth == 0:
            hits.append("".join(buf).strip())
    return hits[-1] if hits else None


def extract_gpqa_choice(text: str) -> str | None:
    boxed = extract_last_boxed(text)
    if boxed:
        m = re.search(r"\b([ABCD])\b", boxed.upper())
        if m:
            return m.group(1)
    for pat in _GPQA_LETTER_RE:
        ms = pat.findall(text or "")
        if ms:
            return str(ms[-1]).upper()
    tail = (text or "").strip()[-240:]
    ms = re.findall(r"\b([ABCD])\b", tail)
    return str(ms[-1]).upper() if ms else None


def canonical_math_str(s: str) -> str:
    t = (s or "").strip()
    t = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\displaystyle\b", "", t)
    if "=" in t and "\\begin" not in t:
        t = t.split("=")[-1].strip()
    t = re.sub(r"\\sqrt\s*([0-9A-Za-z])", r"\\sqrt{\1}", t)
    t = t.replace("\\left", "").replace("\\right", "").replace("$", "").replace(",", "").replace("\\,", "")
    t = re.sub(r"\\dfrac|\\tfrac", r"\\frac", t)
    t = re.sub(r"\s+", "", t)
    return t


def _latex_to_py_expr(s: str) -> str:
    t = (s or "").strip()
    if "\\begin" in t:
        return ""
    t = re.sub(r"\\displaystyle\b", "", t)
    if "=" in t:
        t = t.split("=")[-1].strip()
    t = t.replace("\\left", "").replace("\\right", "").replace("$", "").replace("\\,", "").replace(",", "")
    t = re.sub(r"\\dfrac|\\tfrac", r"\\frac", t)
    t = re.sub(r"\^\\circ|\^\{\\circ\}", "", t)
    t = re.sub(r"\\sqrt\s*([0-9A-Za-z])", r"\\sqrt{\1}", t)
    t = t.replace("\\pi", "(math.pi)")
    for _ in range(8):
        t_new = re.sub(r"\\sqrt\{([^{}]+)\}", r"((\1)**0.5)", t)
        t_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t_new)
        t_new = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", t_new)
        t_new = re.sub(r"\^([0-9]+)", r"**(\1)", t_new)
        if t_new == t:
            break
        t = t_new
    t = t.replace("{", "(").replace("}", ")")
    t = re.sub(r"(\d)\s*\(", r"\1*(", t)
    t = re.sub(r"\)\s*\(", r")*(", t)
    t = re.sub(r"\)\s*(\d)", r")*\1", t)
    return t


def parse_simple_numeric(s: str) -> float | None:
    c = canonical_math_str(s)
    m = re.fullmatch(r"([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", c)
    if m:
        den = int(m.group(3))
        if den != 0:
            sgn = -1.0 if m.group(1) == "-" else 1.0
            return sgn * (int(m.group(2)) / den)
    if re.fullmatch(r"[+-]?\d+/[+-]?\d+", c):
        try:
            return float(Fraction(c))
        except Exception:
            return None
    try:
        return float(c)
    except Exception:
        pass
    expr = _latex_to_py_expr(s)
    if expr and re.fullmatch(r"[0-9.\s+\-*/()mathpi]+", expr):
        try:
            val = float(eval(expr, {"__builtins__": {}}, {"math": math}))  # noqa: S307
            if math.isfinite(val):
                return val
        except Exception:
            return None
    return None


def math_answers_equal(pred_raw: str | None, gold_raw: str) -> bool:
    if not pred_raw:
        return False
    cp = canonical_math_str(pred_raw)
    cg = canonical_math_str(str(gold_raw))
    if cp == cg:
        return True
    vp, vg = parse_simple_numeric(cp), parse_simple_numeric(cg)
    if vp is not None and vg is not None and math.isclose(vp, vg, rel_tol=1e-9, abs_tol=1e-9):
        return True
    try:
        import sympy  # type: ignore
        from sympy.parsing.latex import parse_latex  # type: ignore
        ep = parse_latex(pred_raw)
        eg = parse_latex(str(gold_raw))
        if sympy.simplify(ep - eg) == 0:
            return True
    except Exception:
        pass
    return False


def eval_gpqa_diamond_runpod(
    *,
    api_base: str,
    model_name: str,
    arm_name: str,
    out_dir: Path,
    vllm_xargs: dict[str, Any] | None,
    workers: int = 32,
) -> dict[str, Any]:
    gpqa_p = Path(os.environ.get("PUBLIC_BENCHMARKS_DIR", "data/public_benchmarks")) / "gpqa_diamond.jsonl"
    items = [json.loads(x) for x in gpqa_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / "results.jsonl"
    done: dict[int, dict[str, Any]] = {}
    if res_p.is_file():
        for ln in res_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[int(r["idx"])] = r
    lock = threading.Lock()

    def _one(idx_it: tuple[int, dict[str, Any]]) -> None:
        idx, it = idx_it
        prompt = (
            f"{it['question'].strip()}\n\n"
            "Think step by step and finish your response with the single best letter choice (A, B, C, or D) inside \\boxed{}, e.g. \\boxed{A}."
        )
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "high",
            "max_tokens": 65536,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
        }
        resp, dt_s = vllm_chat(api_base, body, vllm_xargs=vllm_xargs, timeout_s=1800.0)
        ch = resp["choices"][0]
        rsn, vis = split_reasoning_and_content(ch["message"])
        pred = extract_gpqa_choice(vis)
        gold = str(it["answer"]).strip().upper()
        ok = pred == gold
        tok = int((resp.get("usage") or {}).get("completion_tokens") or 0)
        rec = {
            "idx": idx, "gold": gold, "pred": pred, "passed": ok,
            "finish_reason": ch.get("finish_reason"), "completion_tokens": tok,
            "wall_s": round(dt_s, 2), "response_sha256": sha256_text(vis + "\n" + rsn),
        }
        with lock:
            with res_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            done[idx] = rec
            if len(done) % 20 == 0 or len(done) == len(items):
                p_cnt = sum(int(v["passed"]) for v in done.values())
                print(f"[{now_iso()}] [GPQA {arm_name} {len(done)}/{len(items)}] {p_cnt}/{len(done)} ({100*p_cnt/len(done):.2f}%)", flush=True)

    todo = [(i, it) for i, it in enumerate(items) if i not in done]
    t0 = time.monotonic()
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_one, todo))
    rows = [done[i] for i in range(len(items))]
    summ = {
        "arm": arm_name, "suite": "gpqa_diamond_198", "passed": sum(int(r["passed"]) for r in rows),
        "total": len(rows), "total_tokens": sum(int(r["completion_tokens"]) for r in rows),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    return summ


def eval_olympiad_math63_runpod(
    *,
    api_base: str,
    model_name: str,
    arm_name: str,
    out_dir: Path,
    vllm_xargs: dict[str, Any] | None,
    workers: int = 32,
) -> dict[str, Any]:
    aime_p = Path(os.environ.get("PUBLIC_BENCHMARKS_DIR", "data/public_benchmarks")) / "aime_2025.jsonl"
    hmmt_p = BENCH_MANIFESTS / "hmmt_feb_2026.jsonl"
    items: list[dict[str, Any]] = []
    for r in [json.loads(x) for x in aime_p.read_text(encoding="utf-8").splitlines() if x.strip()]:
        items.append({"id": f"aime25_{int(r['problem_idx']):02d}", "sub": "aime_2025", "problem": r["problem"], "answer": str(r["answer"])})
    for r in [json.loads(x) for x in hmmt_p.read_text(encoding="utf-8").splitlines() if x.strip()]:
        items.append({"id": f"hmmt26_{int(r['problem_idx']):02d}", "sub": "hmmt_feb_2026", "problem": r["problem"], "answer": str(r["answer"])})

    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / "results.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if res_p.is_file():
        for ln in res_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["id"]] = r
    lock = threading.Lock()

    def _one(it: dict[str, Any]) -> None:
        prompt = f"{it['problem'].strip()}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "high",
            "max_tokens": 65536,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
        }
        resp, dt_s = vllm_chat(api_base, body, vllm_xargs=vllm_xargs, timeout_s=2400.0)
        ch = resp["choices"][0]
        rsn, vis = split_reasoning_and_content(ch["message"])
        boxed = extract_last_boxed(vis)
        ok = math_answers_equal(boxed, it["answer"])
        tok = int((resp.get("usage") or {}).get("completion_tokens") or 0)
        rec = {
            "id": it["id"], "sub": it["sub"], "gold": it["answer"], "pred": boxed, "passed": ok,
            "finish_reason": ch.get("finish_reason"), "completion_tokens": tok,
            "wall_s": round(dt_s, 2), "response_sha256": sha256_text(vis + "\n" + rsn),
        }
        with lock:
            with res_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            done[it["id"]] = rec
            p_cnt = sum(int(v["passed"]) for v in done.values())
            print(f"[{now_iso()}] [Olympiad63 {arm_name} {len(done)}/{len(items)} {it['id']}] pass={ok} pred={boxed!r} gold={it['answer']!r} ({p_cnt}/{len(done)})", flush=True)

    todo = [it for it in items if it["id"] not in done]
    t0 = time.monotonic()
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_one, todo))
    rows = [done[it["id"]] for it in items]
    for r in rows:
        r["passed"] = math_answers_equal(r.get("pred"), r["gold"])
    aime_pass = sum(int(r["passed"]) for r in rows if r["sub"] == "aime_2025")
    hmmt_pass = sum(int(r["passed"]) for r in rows if r["sub"] == "hmmt_feb_2026")
    summ = {
        "arm": arm_name, "suite": "olympiad_math_63", "passed": aime_pass + hmmt_pass, "total": len(rows),
        "aime_2025": f"{aime_pass}/30", "hmmt_feb_2026": f"{hmmt_pass}/33",
        "total_tokens": sum(int(r["completion_tokens"]) for r in rows),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    return summ


def eval_lcb53_64k_runpod(
    *,
    api_base: str,
    model_name: str,
    arm_name: str,
    out_dir: Path,
    vllm_xargs: dict[str, Any] | None,
    workers: int = 24,
) -> dict[str, Any]:
    """Run exact `lcb53 @ 64K` (`bench_manifests/lcb53.txt` + `bench_manifests/lcb_eval.py` special-judge grader)."""
    import lcb_eval as le  # type: ignore

    problems_p = Path(os.environ.get("PUBLIC_BENCHMARKS_DIR", "data/public_benchmarks")) / "test6.jsonl"
    by_id = {json.loads(x)["question_id"]: json.loads(x) for x in problems_p.read_text(encoding="utf-8").splitlines() if x.strip()}
    lcb53_ids = (BENCH_MANIFESTS / "lcb53.txt").read_text(encoding="utf-8").split()
    hard45_ids = set((BENCH_MANIFESTS / "hard45.txt").read_text(encoding="utf-8").split())
    hard20_ids = set((BENCH_MANIFESTS / "hard20_disjoint.txt").read_text(encoding="utf-8").split())
    items = [by_id[q] for q in lcb53_ids]

    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / "results.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if res_p.is_file():
        for ln in res_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["question_id"]] = r
    lock, grade_lock = threading.Lock(), threading.Lock()

    def _one(it: dict[str, Any]) -> None:
        qid = it["question_id"]
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": le.build_lcb_prompt(it)}],
            "reasoning_effort": "high",
            "max_tokens": 65536,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
        }
        resp, dt_s = vllm_chat(api_base, body, vllm_xargs=vllm_xargs, timeout_s=2400.0)
        ch = resp["choices"][0]
        rsn, vis = split_reasoning_and_content(ch["message"])
        code = le.extract_code(vis, thinking=False)
        with grade_lock:
            passed = bool(le.grade_livecodebench(it, code))
        tok = int((resp.get("usage") or {}).get("completion_tokens") or 0)
        rec = {
            "question_id": qid, "difficulty": it["difficulty"], "platform": it["platform"],
            "passed": passed, "finish_reason": ch.get("finish_reason"),
            "cap_hit": ch.get("finish_reason") == "length", "completion_tokens": tok,
            "wall_s": round(dt_s, 2), "response_sha256": sha256_text(vis + "\n" + rsn),
        }
        with lock:
            with res_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            done[qid] = rec
            p_cnt = sum(int(v["passed"]) for v in done.values())
            print(f"[{now_iso()}] [LCB53 {arm_name} {len(done)}/{len(items)} {qid}] pass={passed} tok={tok} ({p_cnt}/{len(done)})", flush=True)

    todo = [it for it in items if it["question_id"] not in done]
    t0 = time.monotonic()
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_one, todo))
    rows = [done[q] for q in lcb53_ids]
    summ = {
        "arm": arm_name, "suite": "lcb53_64k",
        "passed": sum(int(r["passed"]) for r in rows), "total": len(rows),
        "hard45": f"{sum(int(r['passed']) for r in rows if r['question_id'] in hard45_ids)}/45",
        "hard20_disjoint": f"{sum(int(r['passed']) for r in rows if r['question_id'] in hard20_ids)}/20",
        "cap_hits": sum(int(r["cap_hit"]) for r in rows),
        "total_tokens": sum(int(r["completion_tokens"]) for r in rows),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    return summ


def eval_agentic19_runpod(
    *,
    server_root_url: str,
    model_name: str,
    arm_name: str,
    out_dir: Path,
    vllm_xargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run `Agentic19` (`bench_manifests/agentic_tool_eval.py`) against the active server configuration."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "summary.json"
    if sum_p.is_file():
        return json.loads(sum_p.read_text(encoding="utf-8"))
    cmd = [
        sys.executable,
        str(BENCH_MANIFESTS / "agentic_tool_eval.py"),
        "--server", server_root_url,
        "--model", model_name,
        "--arm", arm_name,
        "--max-turns", "8",
        "--max-tokens", "16384",
        "--concurrency", "19",
        "--out", str(out_dir),
    ]
    if vllm_xargs:
        cmd.extend(["--vllm-xargs", json.dumps(vllm_xargs)])
    subprocess.run(cmd, check=True, timeout=2400.0)
    return json.loads(sum_p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="6-Phase LayerStream RunPod Multi-GPU vLLM Looped Evaluator")
    ap.add_argument("--adapter-dir", type=Path, required=True, help="Exported sushi-dsv41-loop-v1 bundle with halt_head.safetensors")
    ap.add_argument("--out-dir", type=Path, default=WORK_ROOT / "make_loop_win_v2/runpod_eval_step5")
    ap.add_argument("--tp-size", type=int, default=4, choices=(4, 8))
    ap.add_argument("--est-minutes", type=float, default=55.0)
    ap.add_argument("--est-hourly-usd", type=float, default=15.50)
    ap.add_argument("--preflight-only", action="store_true", help="Run Phase-0 offline check ($0 cloud cost) and exit")
    ap.add_argument("--allow-low-balance-preflight", action="store_true", help="Report balance shortfall without raising in --preflight-only")
    ap.add_argument("--skip-magnus-4suite", action="store_true", help="Run only panel26 + blind_lcb24")
    ap.add_argument("--attach-pod-id", type=str, default="", help="Attach to an already-created pod ID from this session")
    ap.add_argument("--attach-uses-nfs", action="store_true", default=True, help="Whether attached pod mounts US-CA-2 NFS /workspace")
    args = ap.parse_args()

    p0 = phase0_offline_preflight(
        args.adapter_dir,
        tp_size=args.tp_size,
        est_minutes=args.est_minutes,
        est_hourly_usd=args.est_hourly_usd,
        allow_low_balance_preflight=args.preflight_only and args.allow_low_balance_preflight,
    )
    print(json.dumps(p0, indent=2), flush=True)
    if args.preflight_only:
        return 0 if p0["budget_gate_passed"] else 2

    import run_make_loop_win_1214 as M  # type: ignore

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / ".metadata_never_index").touch()
    rp = RunPodRestClient(load_runpod_api_key())
    bal_start = float(rp.get_balance().get("balanceAmount") or 0.0)
    t_session0 = time.monotonic()

    full_panel = M.build_panel27(M.LCB_TEST6, M.VAL_PROMPTS, M.TRAIN_PROMPTS)
    blind24_panel = M.build_blind_lcb24_panel(full_panel)
    served_model = "dsv41-1214-looped-step5"
    remote_tag = f"looped_{args.adapter_dir.name}"

    sess: DirectSSHPodSession | None = None
    pod_id_created: str | None = args.attach_pod_id or None
    master_results: dict[str, Any] = {"started_at": now_iso(), "adapter_dir": str(args.adapter_dir)}

    try:
        sess = provision_runpod_gpu_session(
            rp,
            tp_size=args.tp_size,
            out_dir=args.out_dir,
            attach_pod_id=args.attach_pod_id,
            attach_uses_nfs=args.attach_uses_nfs,
        )
        pod_id_created = sess.pod_id
        remote_model, remote_adapter = stage_weights_plugin_and_adapter(sess, args.adapter_dir, remote_tag)
        server_root = f"http://127.0.0.1:{sess.local_api_port}"

        # =====================================================================
        # BOOT 1: Dynamic Depth T=3 + Phase-Gate + HALT_TAU=0.50
        # Serves L3_PG_HALT050, L2_PG (Dev), AND Stock T=1 (loop_depth=1) with zero restart!
        # =====================================================================
        start_remote_vllm(
            sess,
            tag="loop_dyn_t3_pg_halt050",
            remote_model=remote_model,
            remote_adapter=remote_adapter,
            served_model_name=served_model,
            loop_env={
                "DSV41_LOOP_DEPTH": "3",
                "DSV41_LOOP_ZERO": "0",
                "DSV41_LOOP_CONTROL_T1": "0",
                "DSV41_LOOP_CD_OMEGA": "0.30",
                "DSV41_LOOP_CD_REF": "prev",
                "DSV41_LOOP_PHASE_GATE": "1",
                "DSV41_LOOP_WO_B_FOLD": "1",
                "DSV41_LOOP_HALT_TAU": "0.50",
                "DSV41_LOOP_DYNAMIC_DEPTH": "1",
            },
        )

        xargs_l3_halt = {"loop_depth": 3, "loop_cd_omega": 0.30, "loop_phase_gate": 1, "loop_halt_threshold": 0.50}
        xargs_l2_pg = {"loop_depth": 2, "loop_cd_omega": 0.30, "loop_phase_gate": 1, "loop_halt_threshold": 0.0}
        xargs_stock_t1 = {"loop_depth": 1, "loop_cd_omega": 0.0, "loop_phase_gate": 0, "loop_halt_threshold": 0.0}

        # 1. Dev `panel26` across Looped T=3+PG+Halt0.50 and Looped T=2+PG (panel26_stock_t1.jsonl already 26/26 cached; NEVER run new Stock T=1 on $21/hr RunPod!)
        p26_stock: dict[str, Any] = {"passed": 20, "total": 26}
        if (args.out_dir / "panel26_stock_t1.jsonl").is_file():
            st_rows = [json.loads(x) for x in (args.out_dir / "panel26_stock_t1.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            p26_stock = {"passed": sum(int(r["passed"]) for r in st_rows), "total": len(st_rows)}

        p26_l3 = eval_panel_suite_runpod(
            api_base=sess.api_base, model_name=served_model, arm_name="loop_t3_pg_halt050_panel26",
            panel=full_panel, out_jsonl=args.out_dir / "panel26_loop_t3_pg_halt050.jsonl", vllm_xargs=xargs_l3_halt,
        )
        p26_l2 = eval_panel_suite_runpod(
            api_base=sess.api_base, model_name=served_model, arm_name="loop_t2_pg_panel26",
            panel=full_panel, out_jsonl=args.out_dir / "panel26_loop_t2_pg.jsonl", vllm_xargs=xargs_l2_pg,
        )

        # Select best looped depth strictly on Dev (`panel26`) BEFORE touching `blind_lcb24`!
        if (p26_l3["passed"], -p26_l3["total_reasoning_tokens"]) >= (p26_l2["passed"], -p26_l2["total_reasoning_tokens"]):
            win_tag, win_xargs, p26_win = "loop_t3_pg_halt050", xargs_l3_halt, p26_l3
        else:
            win_tag, win_xargs, p26_win = "loop_t2_pg", xargs_l2_pg, p26_l2

        # 2. `blind_lcb24` for Dev-selected Looped winner AND Looped T=3+PG+Halt0.50 (Stock T=1 runs on DeepInfra!)
        b24_loop = eval_panel_suite_runpod(
            api_base=sess.api_base, model_name=served_model, arm_name=f"{win_tag}_blind24",
            panel=blind24_panel, out_jsonl=args.out_dir / f"blind24_{win_tag}.jsonl", vllm_xargs=win_xargs,
        )
        other_tag = "loop_t3_pg_halt050" if win_tag != "loop_t3_pg_halt050" else "loop_t2_pg"
        other_xargs = xargs_l3_halt if other_tag == "loop_t3_pg_halt050" else xargs_l2_pg
        b24_other = eval_panel_suite_runpod(
            api_base=sess.api_base, model_name=served_model, arm_name=f"{other_tag}_blind24",
            panel=blind24_panel, out_jsonl=args.out_dir / f"blind24_{other_tag}.jsonl", vllm_xargs=other_xargs,
        )

        # Full @0xmagnus 4-Suite Battery (n=333) pinned to `loop_t2_pg` (matching already-completed LCB53/Olympiad63/GPQA) — ZERO SKIPPING!
        m_tag, m_xargs = "loop_t2_pg", xargs_l2_pg
        magnus_report: dict[str, Any] = {"lcb53_64k": {}, "olympiad_math_63": {}, "agentic19": {}, "gpqa_diamond_198": {}}
        if not args.skip_magnus_4suite:
            magnus_report["lcb53_64k"][m_tag] = eval_lcb53_64k_runpod(
                api_base=sess.api_base, model_name=served_model, arm_name=m_tag,
                out_dir=args.out_dir / f"magnus4/lcb53_{m_tag}", vllm_xargs=m_xargs,
            )
            magnus_report["olympiad_math_63"][m_tag] = eval_olympiad_math63_runpod(
                api_base=sess.api_base, model_name=served_model, arm_name=m_tag,
                out_dir=args.out_dir / f"magnus4/olympiad63_{m_tag}", vllm_xargs=m_xargs,
            )
            magnus_report["gpqa_diamond_198"][m_tag] = eval_gpqa_diamond_runpod(
                api_base=sess.api_base, model_name=served_model, arm_name=m_tag,
                out_dir=args.out_dir / f"magnus4/gpqa_{m_tag}", vllm_xargs=m_xargs,
            )
            magnus_report["agentic19"][m_tag] = eval_agentic19_runpod(
                server_root_url=server_root, model_name=served_model,
                arm_name=m_tag, out_dir=args.out_dir / f"magnus4/agentic19_{m_tag}",
                vllm_xargs=m_xargs,
            )

        # =====================================================================
        # BOOT 2: Matched Same-Checkpoint T=1 w/ Adapter (`DSV41_LOOP_CONTROL_T1=1`)
        # Custom 7-site r=24 core+coda LoRA (cannot run on DeepInfra); isolates recurrence lift
        # across ALL 6 SUITES (panel26, blind_lcb24, LCB53, Olympiad63, Agentic19, GPQA 198)!
        # =====================================================================
        start_remote_vllm(
            sess,
            tag="matched_same_ckpt_control_t1",
            remote_model=remote_model,
            remote_adapter=remote_adapter,
            served_model_name=served_model,
            loop_env={
                "DSV41_LOOP_CONTROL_T1": "1",
                "DSV41_LOOP_DEPTH": "1",
                "DSV41_LOOP_ZERO": "0",
                "DSV41_LOOP_CD_OMEGA": "0.0",
                "DSV41_LOOP_PHASE_GATE": "0",
                "DSV41_LOOP_HALT_TAU": "0.0",
                "DSV41_LOOP_WO_B_FOLD": "1",
            },
        )
        p26_mt1 = eval_panel_suite_runpod(
            api_base=sess.api_base, model_name=served_model, arm_name="matched_t1_panel26",
            panel=full_panel, out_jsonl=args.out_dir / "panel26_matched_t1.jsonl", vllm_xargs=None,
        )
        b24_mt1 = eval_panel_suite_runpod(
            api_base=sess.api_base, model_name=served_model, arm_name="matched_t1_blind24",
            panel=blind24_panel, out_jsonl=args.out_dir / "blind24_matched_t1.jsonl", vllm_xargs=None,
        )
        if not args.skip_magnus_4suite:
            magnus_report["lcb53_64k"]["matched_same_ckpt_t1"] = eval_lcb53_64k_runpod(
                api_base=sess.api_base, model_name=served_model, arm_name="matched_t1",
                out_dir=args.out_dir / "magnus4/lcb53_matched_t1", vllm_xargs=None,
            )
            magnus_report["olympiad_math_63"]["matched_same_ckpt_t1"] = eval_olympiad_math63_runpod(
                api_base=sess.api_base, model_name=served_model, arm_name="matched_t1",
                out_dir=args.out_dir / "magnus4/olympiad63_matched_t1", vllm_xargs=None,
            )
            magnus_report["agentic19"]["matched_same_ckpt_t1"] = eval_agentic19_runpod(
                server_root_url=server_root, model_name=served_model,
                arm_name="matched_t1", out_dir=args.out_dir / "magnus4/agentic19_matched_t1",
                vllm_xargs=None,
            )
            magnus_report["gpqa_diamond_198"]["matched_same_ckpt_t1"] = eval_gpqa_diamond_runpod(
                api_base=sess.api_base, model_name=served_model, arm_name="matched_t1",
                out_dir=args.out_dir / "magnus4/gpqa_matched_t1", vllm_xargs=None,
            )

        magnus_report["reference_0xmagnus_v2_halt050"] = {
            "combined_333": "314/333 (vs 307/333 unlooped)",
            "gpqa_diamond": "185/198 (vs 181/198)",
            "lcb53_64k": "50/53 (vs 47/53)",
            "olympiad_math_63": "61/63 (vs 61/63)",
            "agentic19": "18/19 (vs 18/19)",
        }

        b24_stock: dict[str, Any] = {"passed": -1, "total": 24}
        if (args.out_dir / "blind24_stock_t1.jsonl").is_file():
            bst = [json.loads(x) for x in (args.out_dir / "blind24_stock_t1.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            if len(bst) == 24:
                b24_stock = {"passed": sum(int(r["passed"]) for r in bst), "total": 24}

        legit_win = (
            p26_win["passed"] > p26_stock["passed"]
            and p26_win["passed"] > p26_mt1["passed"]
            and (b24_stock["passed"] < 0 or b24_loop["passed"] > b24_stock["passed"])
            and b24_loop["passed"] > b24_mt1["passed"]
        )
        master_results.update({
            "completed_at": now_iso(),
            "engine": f"runpod_vllm_fp8 ({VERIFIED_VLLM_IMAGE}, TP={args.tp_size})",
            "selected_dev_winner": win_tag,
            "legitimate_loop_win": legit_win,
            "dev_panel26": {
                "stock_t1": f"{p26_stock['passed']}/26",
                "matched_same_ckpt_t1": f"{p26_mt1['passed']}/26",
                "loop_t3_pg_halt050": f"{p26_l3['passed']}/26",
                "loop_t2_pg": f"{p26_l2['passed']}/26",
            },
            "blind_lcb24": {
                "stock_t1": f"{b24_stock['passed']}/24" if b24_stock["passed"] >= 0 else "run_on_deepinfra",
                "matched_same_ckpt_t1": f"{b24_mt1['passed']}/24",
                win_tag: f"{b24_loop['passed']}/24",
                other_tag: f"{b24_other['passed']}/24",
            },
            "magnus_4suite_333": magnus_report,
        })
        (args.out_dir / "runpod_eval_summary.json").write_text(json.dumps(master_results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(master_results, indent=2), flush=True)
        return 0

    finally:
        # =====================================================================
        # PHASE 5: Guaranteed Teardown of ONLY `pod_id_created` + Master Receipt
        # =====================================================================
        if sess is not None:
            sess.close_local()
        terminated_verified = True
        if pod_id_created is not None:
            print(f"[{now_iso()}] [Phase 5] Terminating session GPU pod {pod_id_created}...", flush=True)
            for _ in range(3):
                try:
                    rp.terminate_pod(pod_id_created)
                    break
                except Exception:
                    time.sleep(3.0)
            time.sleep(4.0)
            remaining_ids = [str(p.get("id")) for p in rp.list_pods()]
            terminated_verified = pod_id_created not in remaining_ids
            print(
                f"[{now_iso()}] [Phase 5] Pod {pod_id_created} terminated_verified={terminated_verified} "
                f"(other active pods untouched: {remaining_ids})",
                flush=True,
            )
        bal_end = float(rp.get_balance().get("balanceAmount") or 0.0)
        receipt = {
            "timestamp": now_iso(),
            "pod_id_created": pod_id_created,
            "terminated_verified": terminated_verified,
            "wall_minutes": round((time.monotonic() - t_session0) / 60.0, 2),
            "balance_start_usd": round(bal_start, 4),
            "balance_end_usd": round(bal_end, 4),
            "net_account_spend_during_window_usd": round(bal_start - bal_end, 4),
            "summary_path": str(args.out_dir / "runpod_eval_summary.json"),
        }
        (args.out_dir / "runpod_master_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
