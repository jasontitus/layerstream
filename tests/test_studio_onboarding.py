"""Model selection, fit feedback and export inspection on a CPU-only fixture."""

import json
import threading
from http.client import HTTPConnection
from pathlib import Path

import pytest

from layerstream import server, verify
from layerstream.config import RunConfig
from layerstream.hardware import HardwareProfile


@pytest.fixture
def studio(tmp_path, monkeypatch):
    hw = HardwareProfile(
        os_name="linux",
        arch="x86_64",
        accelerator="cpu",
        device_name="test",
        unified_memory=False,
        accelerator_total_gb=24,
        accelerator_free_gb=18,
        host_ram_total_gb=32,
        host_ram_usable_gb=28,
        cgroup_limit_gb=None,
        disk_free_gb=19,
    )
    monkeypatch.setattr(server, "detect_hardware", lambda _: hw)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    with server.StudioHTTPServer(("127.0.0.1", 0), tmp_path) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()

        def post(endpoint, payload=None, *, token=True):
            client = HTTPConnection(*http.server_address, timeout=5)
            try:
                headers = {"Content-Type": "application/json"}
                if token:
                    headers["X-LayerStream-Token"] = http.csrf_token
                client.request("POST", f"/api/{endpoint}", json.dumps(payload or {}), headers)
                response = client.getresponse()
                return response.status, json.loads(response.read())
            finally:
                client.close()

        try:
            yield post
        finally:
            http.shutdown()
            thread.join(timeout=3)


def checkpoint(root: Path):
    root.mkdir(parents=True)
    (root / "config.json").write_text(
        json.dumps(dict(model_type="llama", num_hidden_layers=8, hidden_size=128, vocab_size=512))
    )
    (root / "model.safetensors").write_bytes(b"not a header")


def test_catalog_scoped_to_known_model_and_example_folders(studio, tmp_path):
    assert studio("local-inputs", token=False)[0] == 403
    paths = [
        "models/project",
        ".sushi/models/user/Qwen4",
        "hub/models--org--repo/snapshots/123456789",
    ]
    for path in [*paths, "runs/draft", "models/too/many/levels"]:
        checkpoint(tmp_path / path)
    config = tmp_path / "models/configOnly"
    config.mkdir()
    (config / "config.json").write_text("{}")
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "sft_sample.jsonl").touch()
    (examples / "deepseek-python-train.jsonl").touch()
    status, result = studio("local-inputs")
    assert status == 200
    models = dict(result["models"])
    assert set(models) == {str(tmp_path / path) for path in paths}
    assert models[str(tmp_path / paths[-1])] == "org/repo · 12345678 · Hugging Face"
    assert result["samples"] == {"sft": ["examples/sft_sample.jsonl"]}


def test_fit_endpoint_distinguishes_estimate_and_invalid_files(studio, tmp_path):
    status, value = studio("plan", dict(model="org/unknown"))
    assert status == 200
    assert value["plan"]["compatibility"]["status"] == "estimate_only"
    checkpoint(tmp_path / "models/test")
    status, value = studio(
        "plan",
        dict(
            model="models/test",
            check_files=True,
            boundary_layer=6,
            lora_rank=0,
            max_seq_len=128,
            backend="torch",
        ),
    )
    assert status == 200
    plan = value["plan"]
    assert plan["disk_free_gb"] == 19
    assert plan["compatibility"]["status"] == "blocked"
    issues = " ".join(plan["compatibility"]["issues"])
    assert "tokenizer" in issues and "rank" in issues and "invalid shard" in issues.lower()
    assert {v["boundary_layer"] for v in plan["layer_options"]} >= {6, 7}


def test_inspect_export_bound_to_completed_run(studio, tmp_path, monkeypatch):
    run = tmp_path / "runs/my-run"
    run.mkdir()
    cfg = RunConfig(model="models/test", output_dir="runs/my-run", data="train.jsonl")
    cfg.save(run / "run_config.json")
    requests = []

    def inspect(directory, *, model_dir):
        requests.append((directory, model_dir))
        return {"tensors": 4}

    monkeypatch.setattr(verify, "inspect_export", inspect)
    params = dict(run_dir="runs/my-run", model_dir="/ignored")
    assert studio("inspect-export", params, token=False)[0] == 403
    assert studio("inspect-export", params)[0] == 400
    assert studio("inspect-export", dict(run_dir="outside"))[0] == 400
    assert not requests
    (run / "status.json").write_text('{"state":"completed"}')
    assert studio("inspect-export", params) == (200, {"tensors": 4})
    assert requests == [(run, tmp_path / "models/test")]


def test_practice_uses_same_unmixed_splits_as_cli(studio, tmp_path):
    from layerstream.practice import examples

    for skill in ("routing", "extract", "json", "tools", "style", "code"):
        status, payload = studio("datasets/practice", dict(skill=skill))
        assert status == 200
        for split, label in (("train", "train"), ("validation", "val"), ("test", "test")):
            rows = [r for r in payload["rows"] if r["split"] == label]
            assert rows == [dict(r, split=label) for r in examples(skill, split)]
        assert len({r["prompt"] for r in payload["rows"]}) == len(payload["rows"])
    assert studio("datasets/practice", dict(skill="unknown"))[0] == 400
    assert not (tmp_path / "datasets").exists()


def test_generated_pair_summary_counts_only_completed_matches():
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js not available for Studio's text comparison helper")
    script = """
      const {pairedStats} = require('./src/layerstream/ui/paired.js');
      const assert = require('node:assert/strict');
      const row = (output, expected='yes', truncated=false) =>
        ({prompt:'same question', output, expected, truncated});
      const base=[row('yes'),row('no'),row('yes'),row('x',null),row('no','yes',true)];
      const tuned=[row('yes','yes',true),row('yes'),row('yes '),row('y',null),row('no')];
      assert.deepEqual(pairedStats(base,tuned), {questions:5,changed:2,references:4,
        base:2,trial:2,gained:1,lost:1,baseCapped:1,trialCapped:1});
      assert.equal(pairedStats(base,[]),null);
      for(const mismatch of [{expected:'different'}, {prompt:'different'}, {pending:true}, {truncated:undefined}]) {
        assert.equal(pairedStats([row('yes')],[{...row('yes'),...mismatch}]),null);
      }
      const chat = {...row('yes','</think>yes'), prompt:'<|im_start|>assistant\\n<think>'};
      assert.equal(pairedStats([chat],[chat]).trial,1);
      const plain = row('yes','</think>yes');
      assert.equal(pairedStats([plain],[plain]).trial,0);
    """
    subprocess.run([node, "-e", script], check=True, cwd=Path(__file__).parents[1])
