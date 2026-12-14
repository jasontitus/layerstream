"""No live network calls. Mock release objects are byte-sized and local to tmp_path."""

import fcntl
import hashlib
import io
import json
import os
import runpy
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def release(tmp_path, monkeypatch):
    watch = runpy.run_path("scripts/check-deepseek-1214.py")["run"].__globals__
    root = tmp_path.resolve()
    state = root / "runs/deepseek-1214-watch"
    state.mkdir(parents=True)
    rev = "a" * 40
    repo = watch["REPO"]
    tree = {name: b"abc" for name in watch["CORE"]}
    tree["unsafe.py"] = b"raise RuntimeError"
    config = dict(
        model_type="deepseek_v41",
        expert_quant=dict(format="stq"),
        trunk_quant=dict(format="stq"),
        text_config=dict(
            num_hidden_layers=40,
            hidden_size=5120,
            q_lora_rank=1280,
            o_groups=8,
            o_lora_rank=1024,
            engram_layer_ids=[1, 14],
            n_routed_experts=384,
        ),
    )
    idx = {
        f"layers.39.attn.{proj}.{part}": "model-trunk-39.safetensors"
        for proj in ["wo_b", "wq_a"]
        for part in ("suh", "svh", "trellis")
    }
    idx.update(
        {
            f"layers.{i}.engram.embed.weight": f"engram-model-{n:05d}-of-00048.safetensors"
            for i, n in [(1, 47), (14, 48)]
        }
    )
    tree["model.safetensors.index.json"] = json.dumps(dict(weight_map=idx)).encode()
    tree["config.json"] = json.dumps(config).encode()
    manifest = dict(
        id=repo,
        author="beamster",
        sha=rev,
        private=False,
        gated=False,
        siblings=[
            dict(
                rfilename=k,
                size=len(v),
                **(
                    dict(lfs=dict(size=len(v), sha256=hashlib.sha256(v).hexdigest()))
                    if k.endswith(".safetensors")
                    else dict(blobId=hashlib.sha1(f"blob {len(v)}\0".encode() + v).hexdigest())
                ),
            )
            for k, v in tree.items()
        ],
    )
    found = [
        dict(id=repo, sha=rev),
        dict(id=repo.replace("beamster/", "alternate/")),
        dict(id=repo + "-GGUF"),
        dict(id=repo.replace("1214", "1017")),
        dict(id=repo + "-private", private=True),
    ]
    requested = []

    def get(url, offset=0):
        if "/api/models?" in url:
            return io.BytesIO(json.dumps(found).encode())
        if f"/revision/{rev}?blobs=true" in url:
            return io.BytesIO(json.dumps(manifest).encode())
        assert f"/{repo}/resolve/{rev}/" in url
        key = url.split(f"/{rev}/")[1]
        requested.append((key, offset))
        r = io.BytesIO(tree[key][offset:])
        r.status = 206 if offset else 200
        r.headers = {"Content-Range": f"bytes {offset}-{len(tree[key]) - 1}/{len(tree[key])}"}
        return r

    monkeypatch.setitem(watch, "fetch", get)
    monkeypatch.setitem(watch, "ROOT", root)
    space = SimpleNamespace(free=watch["RESERVE"] + 999999)
    monkeypatch.setattr(watch["shutil"], "disk_usage", lambda _: space)

    def run(download=True):
        result = {}
        watch["run"](root, state, result, download)
        return result

    return SimpleNamespace(
        run=run,
        watch=watch,
        manifest=manifest,
        state=state,
        found=found,
        root=root,
        repo=repo,
        requested=requested,
        space=space,
        tree=tree,
        dest=root / "models" / repo.split("/")[-1],
    )


def test_reports_only_public_1214_stq(release):
    release.found.pop(0)
    assert release.run() == dict(state="waiting", other_stq=[release.found[0]["id"]])
    assert not release.requested


def test_no_weights_without_consent_or_disk(release):
    assert release.run(False)["state"] == "available"
    release.space.free = release.watch["RESERVE"]
    assert release.run()["state"] == "insufficient_space"
    assert not release.dest.exists()
    assert set(k for k, _ in release.requested) == {"config.json", "model.safetensors.index.json"}


def test_resumes_verifies_and_pins(release):
    release.dest.mkdir(parents=True)
    (release.dest / "model-trunk-39.safetensors.partial").write_bytes(b"a")
    assert release.run()["state"] == "verified"
    assert ("model-trunk-39.safetensors", 1) in release.requested
    assert not (release.dest / "unsafe.py").exists()
    assert (release.state / "pin.json").stat().st_mode & 0o777 == 0o600
    release.found[0]["sha"] = "b" * 40
    release.requested.clear()
    assert release.run()["state"] == "verified"
    assert len(release.requested) == 2
    target = release.dest / "model-trunk-39.safetensors"
    target.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        release.run()
    assert target.read_bytes() == b"bad"


@pytest.mark.parametrize(
    "values",
    [
        {"id": "other/model"},
        {"author": "other"},
        {"sha": "main"},
        {"sha": "b" * 40},
        {"cardData": {"base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1017"}},
        {"private": True},
    ],
)
def test_rejects_wrong_identity(release, values):
    release.manifest.update(values)
    with pytest.raises(ValueError):
        release.run()
    assert not release.dest.exists()


def test_rejects_unsafe_paths_or_missing_core(release):
    file = release.manifest["siblings"].pop(0)
    with pytest.raises(ValueError, match="Incomplete"):
        release.run()
    release.manifest["siblings"].append(dict(file, rfilename="../model.safetensors"))
    with pytest.raises(ValueError, match="path"):
        release.run()


def test_rejects_links(release):
    release.dest.mkdir(parents=True)
    (release.dest / "model-layer-39.safetensors.partial").symlink_to(release.root / "outside")
    with pytest.raises(ValueError, match="linked"):
        release.run()
    assert not (release.root / "outside").exists()


def test_bad_config_or_weights(release):
    release.tree["config.json"] += b" "
    with pytest.raises(ValueError, match="Metadata checksum"):
        release.run()
    release.tree["config.json"] = release.tree["config.json"][:-1]
    config = json.loads(release.tree["config.json"])
    config["expert_quant"]["format"] = "gguf"
    with pytest.raises(ValueError, match="architecture"):
        release.watch["layout"](config, {}, release.tree)
    release.tree["model-globals.safetensors"] = b"bad"
    with pytest.raises(ValueError, match="checksum"):
        release.run()
    assert not (release.dest / "model-globals.safetensors").exists()
    assert (release.dest / "model-globals.safetensors.partial").read_bytes() == b"bad"


def test_lock_and_private_status(release, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["check-deepseek-1214.py"])
    mode = os.umask(0o077)
    try:
        with (release.state / "watch.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert release.watch["main"]() == 0
            assert json.loads(capsys.readouterr().out)["state"] == "busy"
            assert not (release.state / "status.json").exists()
        assert release.watch["main"]() == 0
        assert (release.state / "status.json").stat().st_mode & 0o777 == 0o600
    finally:
        os.umask(mode)
