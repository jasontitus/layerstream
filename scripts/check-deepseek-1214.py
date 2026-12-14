"""One public release check. Schedule externally. Weights require explicit --download."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "DeepSeek-V4.1-Flash-1214"
REPO = f"beamster/{NAME}-Sushi-STQ-1.75bpw"
HF = "https://huggingface.co"
RESERVE = 20 * 2**30
META = {"config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"}
CORE = (
    META
    | {
        "model-globals.safetensors",
        "engram-model-00047-of-00048.safetensors",
        "engram-model-00048-of-00048.safetensors",
    }
    | {f"model-{kind}-{i:02d}.safetensors" for kind in ("layer", "trunk") for i in range(40)}
)


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise ValueError("Refusing non-HTTPS redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, offset=0):
    headers = {"User-Agent": "layerstream-release-check/1", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return urllib.request.build_opener(SecureRedirect).open(
        urllib.request.Request(url, headers=headers), timeout=90
    )


def small(url):
    with fetch(url) as response:
        data = response.read((32 << 20) + 1)
        if len(data) > 32 << 20:
            raise ValueError("Oversized release metadata")
        return data


def discover():
    public = {}
    for query in (f"search={NAME}", "search=1214&filter=stq"):
        for item in json.loads(small(f"{HF}/api/models?{query}&limit=1000")):
            repo = item["id"]
            if not item.get("private") and not item.get("disabled") and not item.get("gated"):
                words = re.sub("[^a-z0-9]", "", repo.lower())
                if (
                    "deepseek" in words
                    and re.search(r"(?<!\d)1214(?!\d)", repo)
                    and "gguf" not in words
                    and ("stq" in words or "stq" in item.get("tags", []))
                ):
                    public[repo] = item.get("sha")
    return public


def entries(manifest, revision):
    if (
        not re.fullmatch("[a-f0-9]{40}", revision)
        or manifest["sha"] != revision
        or manifest["id"] != REPO
        or manifest.get("author") != "beamster"
        or manifest.get("private") is not False
        or manifest.get("gated")
        or manifest.get("disabled")
    ):
        raise ValueError("Release identity or visibility mismatch")
    base = (manifest.get("cardData") or {}).get("base_model")
    expected = f"deepseek-ai/{NAME}"
    tags = [
        tag.rsplit(":", 1)[-1] for tag in manifest.get("tags", []) if tag.startswith("base_model:")
    ]
    if (base and base not in (expected, [expected])) or any(t != expected for t in tags):
        raise ValueError("Incompatible base_model tag")
    files = {}
    seen = set()
    for item in manifest["siblings"]:
        name = item["rfilename"]
        if not re.fullmatch(
            r"(?:loop/(?:core/|coda/)?)?[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:safetensors|json)|LICENSE|README\.md",
            name,
        ):
            if name.lower().endswith((".safetensors", ".gguf", ".json")):
                raise ValueError("Unexpected model path or format")
            continue
        if name.casefold() in seen or type(item["size"]) is not int or item["size"] <= 0:
            raise ValueError("Invalid manifest file record")
        seen.add(name.casefold())
        if "lfs" in item:
            if item["lfs"]["size"] != item["size"] or not re.fullmatch(
                "[a-f0-9]{64}", item["lfs"]["sha256"]
            ):
                raise ValueError("Invalid LFS checksum")
        elif not re.fullmatch("[a-f0-9]{40}", item["blobId"]):
            raise ValueError("Invalid Git blob checksum")
        files[name] = item
    if not CORE.issubset(files):
        raise ValueError("Incomplete Sushi core, tokenizer or Engram pair")
    return files


def digest(item):
    if "lfs" in item:
        return hashlib.sha256(), item["lfs"]["sha256"]
    return hashlib.sha1(f"blob {item['size']}\0".encode()), item["blobId"]


def layout(config, index, files):
    text = config.get("text_config", {})
    expected = dict(
        num_hidden_layers=40,
        hidden_size=5120,
        q_lora_rank=1280,
        o_groups=8,
        o_lora_rank=1024,
        engram_layer_ids=[1, 14],
        n_routed_experts=384,
    )
    if (
        config.get("model_type") != "deepseek_v41"
        or any(text.get(k) != v for k, v in expected.items())
        or any(config.get(k, {}).get("format") != "stq" for k in ("expert_quant", "trunk_quant"))
    ):
        raise ValueError("Incompatible DeepSeek STQ architecture")
    mapping = index["weight_map"]
    if set(mapping.values()) - files.keys():
        raise ValueError("Incomplete indexed weights")
    for layer, shard in ((1, 47), (14, 48)):
        if (
            mapping.get(f"layers.{layer}.engram.embed.weight")
            != f"engram-model-{shard:05d}-of-00048.safetensors"
        ):
            raise ValueError("Incompatible Engram mapping")
    for proj in ("wq_a", "wo_b"):
        for part in ("suh", "svh", "trellis"):
            if mapping.get(f"layers.39.attn.{proj}.{part}") != "model-trunk-39.safetensors":
                raise ValueError("Incompatible STQ attention layout")


def output(path, data):
    temp = path.with_suffix(".pending")
    current(temp)
    with os.fdopen(
        os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600), "w"
    ) as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def current(path):
    if path.is_symlink():
        raise ValueError("Refusing a linked file")
    if not path.exists():
        return None
    s = path.stat()
    if not path.is_file() or s.st_nlink != 1:
        raise ValueError("Expected a regular unlinked file")
    return [s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def transfer(target, url, item):
    part = target.with_name(target.name + ".partial")
    size = item["size"]
    hasher, expected = digest(item)
    source = target if current(target) else part
    offset = 0
    if current(source):
        offset = source.stat().st_size
        if offset > size or (source == target and offset != size):
            raise ValueError(f"Unexpected size of {source.name}")
        with source.open("rb") as stream:
            hashlib.file_digest(stream, lambda: hasher)
    if offset < size:
        with fetch(url, offset) as r:
            if offset and (
                r.status != 206
                or r.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}"
            ):
                raise ValueError("Server did not honor the requested resume offset")
            flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW
            with os.fdopen(os.open(part, flags, 0o600), "ab") as f:
                while chunk := r.read(8 << 20):
                    offset += len(chunk)
                    if offset > size or shutil.disk_usage(target.parent).free < RESERVE + len(
                        chunk
                    ):
                        raise OSError("Unexpected response length or low free space")
                    f.write(chunk)
                    hasher.update(chunk)
                f.flush()
                os.fsync(f.fileno())
    if offset != size or hasher.hexdigest() != expected:
        raise ValueError(f"Missing data or checksum mismatch for {target.name}")
    if source == part:
        if current(target):
            raise ValueError("Target appeared during download")
        part.rename(target)


def run(root, state, report, download):
    public = discover()
    report["other_stq"] = sorted(set(public) - {REPO})
    pin = state / "pin.json"
    saved = json.loads(pin.read_text()) if current(pin) else None
    if REPO not in public and not saved:
        report["state"] = "waiting"
        return
    if saved:
        if saved["repo"] != REPO:
            raise ValueError("Wrong repository in pin")
        rev = saved["sha"]
        if public.get(REPO) and rev != public[REPO]:
            report["newer_revision"] = public[REPO]
    else:
        rev = public[REPO] or json.loads(small(f"{HF}/api/models/{REPO}"))["sha"]
    if not re.fullmatch("[a-f0-9]{40}", rev):
        raise ValueError("Expected immutable revision")
    report["revision"] = rev
    files = entries(json.loads(small(f"{HF}/api/models/{REPO}/revision/{rev}?blobs=true")), rev)
    prefix = f"{HF}/{REPO}/resolve/{rev}/"
    meta = []
    for name in ("config.json", "model.safetensors.index.json"):
        data = small(prefix + name)
        h, checksum = digest(files[name])
        h.update(data)
        if len(data) != files[name]["size"] or h.hexdigest() != checksum:
            raise ValueError(f"Metadata checksum mismatch for {name}")
        meta.append(json.loads(data))
    layout(*meta, files)
    binding = {
        "repo": REPO,
        "sha": rev,
        "manifest_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
    }
    if saved and saved != binding:
        raise ValueError("Pinned manifest changed")
    dest = root / "models" / REPO.split("/")[-1]
    if dest.resolve() != dest:
        raise ValueError("Refusing a linked model directory")
    pending = []
    size = 0
    receipt = state / "verified.json"
    old = json.loads(receipt.read_text()) if current(receipt) else {}
    verified = old["files"] if old.get("binding") == binding else {}
    for name, item in files.items():
        target = dest / name
        if target.resolve() != target:
            raise ValueError("Refusing a linked model file")
        stamp = current(target)
        if stamp and stamp == verified.get(name):
            continue
        part = current(target.with_name(target.name + ".partial"))
        have = (stamp or part or [0, 0])[1]
        if have > item["size"] or (stamp and have != item["size"]):
            raise ValueError("Unexpected existing file size")
        size += item["size"] - have
        pending.append(name)
    volume = next(p for p in (dest, root / "models", root) if p.exists())
    free = shutil.disk_usage(volume).free
    report.update(
        remaining_bytes=size,
        free_bytes=free,
        reserve_bytes=RESERVE,
        files=len(files),
        pending_files=len(pending),
        destination=str(dest),
    )
    if not pending:
        report["state"] = "verified"
        return
    if size and free < size + RESERVE:
        report["state"] = "insufficient_space"
        return
    if not download:
        report["state"] = "available"
        return
    if not saved:
        output(pin, binding)
    report["state"] = "downloading"
    for name in sorted(pending, key=lambda n: files[n]["size"]):
        report["file"] = name
        output(state / "status.json", report)
        path = dest / name
        path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
        transfer(path, prefix + name, files[name])
        verified[name] = current(path)
        output(receipt, {"binding": binding, "files": verified})
        report["pending_files"] -= 1
    if any(current(dest / name) != verified[name] for name in files):
        raise ValueError("A verified file changed during download")
    report.pop("file", None)
    report.update(state="verified", remaining_bytes=0, free_bytes=shutil.disk_usage(dest).free)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Download the exact allowlisted pack when it fits"
    )
    args = parser.parse_args()
    os.umask(0o077)
    state = ROOT / "runs" / "deepseek-1214-watch"
    if state.resolve() != state:
        raise ValueError("Refusing a linked watch directory")
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    report = dict(repo=REPO, started_at=time.time(), download=args.download)
    with os.fdopen(
        os.open(state / "watch.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+"
    ) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({"state": "busy"}))
            return 0
        try:
            run(ROOT, state, report, args.download)
        except Exception as exc:
            report.update(state="error", error=f"{type(exc).__name__}: {str(exc)[:240]}")
        report["finished_at"] = time.time()
        output(state / "status.json", report)
        print(json.dumps(report, indent=2))
        return int(report["state"] == "error")


if __name__ == "__main__":
    raise SystemExit(main())
