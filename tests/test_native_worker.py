"""Offline transport, permission, and trial assembly checks. No backend or worker launched."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from layerstream import native_worker as worker
from layerstream.config import CacheConfig, RunConfig
from layerstream.quant_cache import CACHE_FORMAT_VERSION


def ref(data):
    return dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())


def test_private_origin_and_paths():
    for invalid in (
        "http://worker.example",
        "https://user:pass@host",
        "https://host/a",
        "https://host?query",
        "file:///path",
        "http://localhost",
    ):
        with pytest.raises(ValueError):
            worker._origin(invalid)
    assert worker._origin("http://127.0.0.1:8000").port == 8000
    for path in ("..", "a/b", "a\\b", "q?x", "foo#bar", ".", ""):
        with pytest.raises(ValueError):
            worker._name(path)
    with pytest.raises(ValueError, match="token"):
        worker._pairing(worker._json(dict(url="https://trusted", name="peer", token="x")))


def test_content_addressed_range_resume_and_tampering(tmp_path):
    store = worker.Store(tmp_path.resolve() / "cache", 128)
    blob = ref(b"1234")
    store.reserve({"weight": blob})
    partial = store.root / (blob["sha256"] + ".part")
    partial.write_bytes(b"12")
    requests = []

    @contextlib.contextmanager
    def request(method, route, headers):
        assert method == "GET" and route.endswith(blob["sha256"])
        requests.append(headers)
        res = io.BytesIO(b"34" if headers else b"bad!")
        res.status = 206 if headers else 200
        res.length = 2 if headers else 4
        yield res

    client = SimpleNamespace(request=request)
    cached = store.fetch(client, "job/lease", blob, lambda: None)
    assert cached.read_bytes() == b"1234" and not partial.exists()
    assert store.fetch(client, "job/lease", blob, lambda: None) == cached
    assert requests == [{"Range": "bytes=2-"}]
    cached.write_bytes(b"oops")
    with pytest.raises(ValueError, match="integrity"):
        store.fetch(client, "job/lease", blob, lambda: None)
    assert store.cached() == []
    with pytest.raises(ValueError):
        store.reserve({"x": dict(size=1, sha256="../other")})
    with pytest.raises(ValueError):
        store.reserve({"x": ref(b"x" * 90), "y": ref(b"y" * 80)})


def test_job_admission_rejects_malformed_and_oversized_tensors():
    job = dict(
        memory_bytes=1,
        kind="lora",
        model="q",
        spec=dict(rows=1, width=2, out=3, rank=1, layer=2, target="v_proj", scale=2),
        inputs={k: ref(bytes(n)) for k, n in dict(x=8, dy=12, a=8, b=12).items()},
    )
    args = SimpleNamespace(backend="cpu")
    assert worker._preflight(job, args, worker.GIB) == dict(da=8, db=12, dx=8)
    with pytest.raises(ValueError):
        worker._preflight(job, args, 1024)
    job["inputs"]["x"] = ref(b"x")
    with pytest.raises(ValueError):
        worker._preflight(job, args, worker.GIB)


def test_suffix_selected_from_local_index(tmp_path):
    for name in ("config.json", "tokenizer.json"):
        (tmp_path / name).write_text("{}")
    idx = tmp_path / "model.safetensors.index.json"
    weights = {
        "model.layers.0.q_proj.weight": "prefix.safetensors",
        "model.layers.2.q_proj.weight": "suffix.safetensors",
        "lm_head.weight": "out.safetensors",
    }
    idx.write_text(json.dumps({"weight_map": weights}))
    names, _ = worker._suffix(tmp_path, {"boundary_layer": 2})
    assert names == ["out.safetensors", "suffix.safetensors"]
    weights["lm_head.weight"] = "../escape.safetensors"
    idx.write_text(json.dumps({"weight_map": weights}))
    with pytest.raises(ValueError, match="Unsafe"):
        worker._suffix(tmp_path, {"boundary_layer": 2})


def test_trial_roundtrip_is_strict_and_uses_only_local_config(tmp_path, monkeypatch):
    from layerstream import trainer

    root = tmp_path.resolve()
    run = root / "runs" / "sample"
    cache = run / "cache"
    cache.mkdir(parents=True)
    train, val = root / "a.jsonl", root / "b.jsonl"
    train.write_text('{"text":"train"}\n')
    val.write_text('{"text":"val"}\n')
    cfg = RunConfig(
        model="local",
        data=str(train),
        val_data=str(val),
        output_dir=str(run),
        boundary_layer=1,
        backend="mlx",
        phone_gradient=True,
        tracker="wandb",
        cache=CacheConfig(cache_dir=str(cache), cache_dtype="bf16"),
    )
    cfg.eval.engine = "custom_cmd"
    cfg.eval.custom_command = "never execute"
    cfg.save(run / "run_config.json")
    (root / "local").mkdir()
    config_path = root / "local/config.json"
    config_path.write_text('{"hidden_size":1,"hc_count":2}')
    files = {"local.safetensors": "c" * 64}
    identity = dict(
        format=CACHE_FORMAT_VERSION,
        binding=dict(hidden_size=1, boundary_layer=1, source_sha256=trainer._sha(files)),
    )
    (cache / ".writer.lock").touch()
    (cache / "source_files.json").write_bytes(worker._json(files))
    (cache / "binding.json").write_bytes(worker._json(identity))
    keys = ["a" * 64, "b" * 64]
    entries = {}
    for i, key in enumerate(keys):
        row = bytes([i] * 8)
        name = f"pack_{i}.bin"
        (cache / name).write_bytes(row)
        entries[key] = dict(
            key=key,
            length=8,
            offset=0,
            sha256=ref(row)["sha256"],
            pack_file=name,
            quant_meta=dict(mode="bf16", shape=[2, 2]),
        )
    (cache / "index.json").write_bytes(
        worker._json(dict(format=CACHE_FORMAT_VERSION, cache_dtype="bf16", entries=entries))
    )
    ds = SimpleNamespace(
        train=[SimpleNamespace(example_id="row_0")], val=[SimpleNamespace(example_id="val_0")]
    )
    monkeypatch.setattr(
        worker, "_dataset", lambda *args: (ds, dict.fromkeys(keys, 2), identity, "mask")
    )

    def stage(data):
        if isinstance(data, Path):
            data = data.read_bytes()
        rec = ref(data)
        (root / rec["sha256"]).write_bytes(data)
        return rec

    broker = SimpleNamespace(workspace=root, stage=stage, submit=lambda **kwargs: kwargs)
    job = worker.submit_trial(
        broker,
        "runs/sample",
        "alias",
        backend="mlx",
        memory_bytes=worker.GIB,
        target_modules="v_proj,q_proj",
        lora_rank=4,
        steps=3,
        seed=9,
    )
    assert str(root) not in json.dumps(job["spec"])
    assert job["spec"]["target_modules"] == ["v_proj", "q_proj"]
    assert job["spec"]["seed"] == 9
    assert job["spec"]["lora_alpha"] == 4 * cfg.lora_alpha / cfg.lora_rank
    with pytest.raises(ValueError):
        worker._trial_spec(dict(job["spec"], warmstart_from="/tmp/pickle"))
    inputs = {
        k: root / (v if isinstance(v, dict) else stage(v))["sha256"]
        for k, v in job["inputs"].items()
    }

    class StubTrainer:
        def __init__(self, c):
            c.validate()
            assert c.require_cache and not c.phone_gradient and not c.cache.purge_prefix_shards
            assert (
                c.tracker == "jsonl"
                and c.eval.engine == "builtin"
                and c.eval.custom_command is None
            )
            assert c.target_memory_gb == 1 and c.steps == 3 and c.seed == 9
            assert c.max_seq_len == 2  # longest verified input, not the template ceiling
            self.hardware = SimpleNamespace(accelerator_free_gb=5)
            self.out_dir = Path(c.output_dir)
            self.export_root = self.out_dir / "export"

        def compute_plan(self, data):
            return SimpleNamespace(usable_compute_gb=1, training_peak_gb=0.5)

        def run(self):
            peft = self.export_root / "peft"
            peft.mkdir(parents=True)
            (peft / "adapter_model.safetensors").write_bytes(b"stub")
            (peft / "adapter_config.json").write_text('{"base_model_name_or_path":"local"}')
            (self.out_dir / "questions.json").write_text('{"id":"bank"}')
            return dict(state="completed", step=3, latest_val=dict(nll=1, questions=[]))

    monkeypatch.setattr(trainer, "LayerStreamTrainer", StubTrainer)
    scratch = root / "scratch"
    scratch.mkdir()
    result = worker._replay(job, inputs, scratch, root / "local", "mlx", worker.GIB)
    assert result == {"steps": 3, "loss": 1}
    config_path.write_text('{"hidden_size":1,"hc_count":4}')
    (root / "bad").mkdir()
    with pytest.raises(ValueError, match="boundary width"):
        worker._replay(job, inputs, root / "bad", root / "local", "mlx", worker.GIB)
    report = json.loads((scratch / "report").read_bytes())
    assert report["adapter_config"]["base_model_name_or_path"] == "alias"
    assert (scratch / "adapter").read_bytes() == b"stub"
    with pytest.raises(ValueError, match="original adapter settings"):
        worker.submit_trial(
            broker,
            "runs/sample",
            "alias",
            backend="mlx",
            memory_bytes=worker.GIB,
            evaluate_only=True,
            seed=9,
        )
    ds.val[0].seq_len = 2
    ds.val[0].labels = [-100, 1]
    ds.val[0].cache_key = keys[1]
    monkeypatch.setattr(worker, "_candidate", lambda *args: b"adapter")
    eval_job = worker.submit_trial(
        broker, "runs/sample", "alias", backend="mlx", memory_bytes=worker.GIB, evaluate_only=True
    )
    assert set(eval_job["inputs"]) == {"candidate", "val", "manifest", "r0"}
    assert json.loads(eval_job["inputs"]["val"]) == {"text": "val"}
    assert set(json.loads(eval_job["inputs"]["manifest"])["entries"]) == {keys[1]}


def test_evaluation_only_uses_exact_candidate_and_heldout_rows(tmp_path, monkeypatch):
    import numpy as np
    from safetensors.numpy import save_file

    from layerstream import backends, datasets, quant_cache

    run = tmp_path.resolve()
    folder = run / "exported_adapters" / "mlx_adapter"
    folder.mkdir(parents=True)
    adapter = folder / "adapters.safetensors"
    prefix = "model.layers.2.self_attn.q_proj."
    save_file(
        {
            prefix + "lora_a": np.zeros((3, 2), dtype=np.float32),
            prefix + "lora_b": np.ones((2, 4), dtype=np.float32),
        },
        str(adapter),
    )
    cfg = RunConfig(
        model="local",
        data="unused",
        output_dir=str(run),
        backend="mlx",
        lora_rank=2,
        boundary_layer=1,
        target_memory_gb=1,
    )
    row = SimpleNamespace(
        cache_key="a" * 64, labels=[-100, 1], prompt_text="Secret question", response_text="answer"
    )
    (run / "status.json").write_bytes(
        worker._json(dict(state="completed", suffix=dict(backend="mlx")))
    )
    (run / "questions.json").write_bytes(worker._json(datasets.question_bank([], [row])))
    with pytest.raises(ValueError, match="original backend"):
        worker._candidate(run, "cuda", cfg, [row])
    with pytest.raises(ValueError, match="dimensions"):
        worker._adapter_count(adapter, "mlx", 4)
    raw = worker._candidate(run, "mlx", cfg, [row])
    blob = run / ref(raw)["sha256"]
    blob.write_bytes(raw)
    checked = []
    cache = SimpleNamespace(
        get_bf16_u16=lambda key, verify_checksum: checked.append((key, verify_checksum))
    )
    monkeypatch.setattr(quant_cache, "PackedBoundaryCache", lambda *a, **k: cache)
    calls = []

    class Engine:
        container = SimpleNamespace(eval=lambda: None)

        def setup_suffix(self, k, c):
            assert k == 1 and c is cfg

        def warmstart_weights(self, path):
            assert path.suffix == ".safetensors" and path.read_bytes() == raw
            return {"copied": 2, "skipped_missing": 0}

        def evaluate_nll(
            self, questions, source, *, adapter_enabled, track_questions, chunk_tokens
        ):
            assert source is cache and track_questions
            calls.append(adapter_enabled)
            loss = 1 if adapter_enabled else 2
            return dict(
                nll=loss, supervised_tokens=1, questions=[dict(nll=loss, exact=adapter_enabled)]
            )

    monkeypatch.setattr(backends, "create_backend", lambda *a, **k: Engine())
    metrics = worker._evaluate(cfg, "mlx", blob, {"binding": {}}, [row], run)
    assert calls == [False, True] and checked == [(row.cache_key, True)]
    assert metrics == dict(base_nll=2, tuned_nll=1, delta_nll=-1)
    assert "Secret" not in (run / "report").read_text()
    assert not (run / "adapter").exists()
    assert json.loads((run / "report").read_text())["questions"][0]["tuned_exact"]


def test_small_mlx_trial_budget():
    gib = worker.GIB
    for available in (4, 4.75, 5, 6, 7.99):
        reserve = worker._trial_reserve("mlx", int(available * gib), 8 * gib)
        assert reserve >= 1 and available - reserve <= 4.000001
    assert worker._trial_reserve("mlx", 5 * gib, 6 * gib) is None
    assert worker._trial_reserve("cuda", 5 * gib, 8 * gib) is None
    assert worker._trial_reserve("mlx", 8 * gib, 8 * gib) is None
