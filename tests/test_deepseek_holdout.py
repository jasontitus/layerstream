"""Exercise the DeepSeek evaluation cache without MLX, Metal or a real model."""

import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from layerstream import deepseek_eval as ev
from layerstream.backends import deepseek_stq
from layerstream.quant_cache import token_row_key

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="DeepSeek MLX writer uses flock")

C = dict(hc_mult=2, hidden_size=3, head_dim=4, index_head_dim=2, index_topk=4)
META = dict(base_identity={"config": "a"}, engine_semantics="semantics", adapter_sha256="b")
RECORD = dict(prefix={"layer": [1, "hash"]}, suffix={"file": "f"}, encoding=ev.ENCODING)
IDS = [1, 2, 3, 4]
EX = NS(
    input_ids=IDS,
    labels=[-100, -100, 3, 4],
    cache_key=token_row_key(IDS),
    example_id="row",
    identities=("test",),
)


def arrays():
    return dict(
        h=np.zeros((1, 3, 2, 3), np.uint16),
        pre=np.zeros((1, 3, 2), np.float32),
        kv0=np.zeros((1, 3, 4), np.uint16),
        kv1=np.zeros((1, 3, 2), np.uint16),
        kv2=np.full((1, 3, 3), -1, np.int32),
        kv3=np.ones((1, 3, 1), np.uint8),
    )


def save_safetensors(path, values):
    types = dict(uint16="BF16", float32="F32", int32="I32", uint8="U8")
    header = {}
    body = bytearray()
    for name, array in values.items():
        start = len(body)
        body.extend(array.tobytes())
        header[name] = dict(
            dtype=types[array.dtype.name], shape=array.shape, data_offsets=[start, len(body)]
        )
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + body)


WRITER = NS(save_safetensors=save_safetensors)


def test_persistent_binding_and_damaged_payload(tmp_path):
    store = ev._EvaluationStates(tmp_path, C, RECORD, META, 1)
    assert store.lookup(EX) is None
    path = store.publish(EX, arrays(), WRITER)
    assert ev._EvaluationStates(tmp_path, C, RECORD, META, 1).lookup(EX) == path
    assert store.publish(EX, arrays(), None) == path
    assert store.lookup(NS(**{**vars(EX), "labels": [-100, 2, 3, 4]})) is None
    for key in ("prefix", "suffix"):
        assert (
            ev._EvaluationStates(tmp_path, C, dict(RECORD, **{key: "new"}), META, 1).lookup(EX)
            is None
        )
    for key in ("engine_semantics", "base_identity"):
        assert (
            ev._EvaluationStates(tmp_path, C, RECORD, dict(META, **{key: "new"}), 1).lookup(EX)
            is None
        )
    file = path / "state.safetensors"
    file.write_bytes(file.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        store.lookup(EX)


def test_quota_and_validation_precede_publication(tmp_path):
    store = ev._EvaluationStates(tmp_path, C, RECORD, META, 1)
    for bad in (
        dict(h=np.zeros((1, 3, 1, 3), np.uint16)),
        dict(kv2=np.full((1, 3, 3), 2, np.int32)),
        dict(kv3=np.ones((1, 3, 1), np.int32)),
    ):
        with pytest.raises(ValueError):
            store.publish(EX, dict(arrays(), **bad), WRITER)
        assert store.lookup(EX) is None
    saved = tmp_path / "states" / "row"
    saved.mkdir(parents=True)
    (saved / "state.safetensors").write_bytes(bytes(1024))
    small = ev._EvaluationStates(tmp_path, C, RECORD, META, 1024 / 2**30)
    with pytest.raises(OSError, match="quota"):
        small.publish(EX, arrays(), WRITER)
    assert small.lookup(EX) is None
    assert not list(store.root.glob("*/state.safetensors"))


def test_holdout_rescores_without_second_prefix_pass(tmp_path, monkeypatch):
    views, produced, scored = [], [], []
    (tmp_path / "config.json").write_text(json.dumps(C))
    (tmp_path / "deepseek_states.json").write_text(json.dumps(RECORD))
    monkeypatch.setattr(ev, "Encoder", lambda root: None)
    monkeypatch.setattr(ev, "checked_adapter", lambda *args: META)
    monkeypatch.setattr(ev, "verify_receipt", lambda *args: None)
    monkeypatch.setattr(ev, "suffix_identity", lambda root: RECORD["suffix"])
    monkeypatch.setattr(ev, "prefix_identity", lambda root: RECORD["prefix"])
    monkeypatch.setattr(ev, "tables", lambda *args: (None, None, None))
    monkeypatch.setattr(
        ev,
        "prepare_dataset",
        lambda path, *args, **kwargs: NS(
            train=[EX] if path == "test" else [], val=[], dropped_overlong=0
        ),
    )
    monkeypatch.setattr(
        deepseek_stq, "_view", lambda root, view, last_only: views.append(last_only)
    )

    class Prefix:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, tokens, **kwargs):
            produced.append(tokens)
            return [None], [None], [None]

        def entry_state(self, *args):
            return arrays()

    class Model:
        weights = None
        layers = (39,)

        def __init__(self, *args, **kwargs):
            pass

        def logprob(self, sample, adapter, scale):
            assert (sample["entry"] / "state.safetensors").is_file()
            scored.append(adapter)
            return [-adapter, -adapter]

    def noop(*args, **kwargs):
        return None

    mx = NS(
        set_memory_limit=noop,
        set_cache_limit=noop,
        reset_peak_memory=noop,
        clear_cache=noop,
        get_peak_memory=lambda: 0,
        get_active_memory=lambda: 0,
    )
    engine = NS(
        Model=Model,
        ENGINE_SEMANTICS=META["engine_semantics"],
        load_tensors=noop,
        init_lora=lambda *args: 2,
        tensors_to_lora=lambda *args: 1,
    )
    for key, val in {
        "mlx": NS(core=mx),
        "mlx.core": mx,
        "exl3_mlx": NS(stqtrain=engine),
        "exl3_mlx.precision": NS(require_tier_a=noop),
        "exl3_mlx.prefix": NS(
            engram_rows=None, producer=NS(MlxPrefixProducer=Prefix), writer=WRITER
        ),
    }.items():
        monkeypatch.setitem(sys.modules, key, val)
    cfg = NS(
        model=tmp_path,
        data="train",
        val_data=None,
        max_seq_len=80,
        seed=42,
        cache=NS(disk_quota_gb=1),
        reserve_memory_gb=None,
        target_memory_gb=24,
        lora_rank=4,
        lora_alpha=8,
    )
    for i in range(2):
        result = ev.evaluate(tmp_path, tmp_path, cfg, dict(dataset="test"), noop, NS())
        assert result["reused"] == i and result["newly_cached"] == 1 - i
        assert result["scores"]["final"]["nll"] == 1
    assert views == [False, True] and produced == [[IDS[:-1]]]
    assert scored == [2, 1, 2, 1]
    with pytest.raises(ValueError, match="generation off"):
        ev.evaluate(tmp_path, tmp_path, cfg, dict(generate=1), noop, NS())


def test_deepseek_cache_producer_handoff(tmp_path):
    from layerstream.deepseek_handoff import stage_states

    binding = dict(
        suffix=RECORD["suffix"],
        base_identity=META["base_identity"],
        engine_semantics=META["engine_semantics"],
    )
    source = tmp_path / "producers"
    other = NS(
        **{
            **vars(EX),
            "cache_key": token_row_key([2, 3, 4, 5]),
            "input_ids": [2, 3, 4, 5],
            "labels": [-100, -100, 4, 5],
        }
    )
    ds = NS(train=[EX, EX], val=[other])
    for i, ex in enumerate([EX, other]):
        folder = source / str(i)
        state = folder / "states" / ex.cache_key / "state.safetensors"
        state.parent.mkdir(parents=True)
        save_safetensors(state, arrays())
        receipt = dict(
            binding,
            encoding=ev.ENCODING,
            prefix=RECORD["prefix"],
            states={ex.cache_key: ev.sha(state)},
            train=[ev.row_key(ex)] if i == 0 else [],
            validation=[ev.row_key(ex)] if i else [],
        )
        (folder / "deepseek_states.json").write_text(json.dumps(receipt))

    def stage(name, dataset=ds, quota=1, bind=binding):
        out = tmp_path / name
        out.mkdir()
        return stage_states(source, out, dataset, C, bind, quota, lambda *_: None)

    assert stage("ok") == RECORD["prefix"]
    assert len(list((tmp_path / "ok/states").glob("*/*.safetensors"))) == 2
    with pytest.raises(ValueError, match="reassigned"):
        stage("bad", NS(train=[other], val=[EX]))
    with pytest.raises(ValueError, match="Incompatible"):
        stage("swap", bind=dict(binding, engine_semantics="other"))
    with pytest.raises(OSError, match="quota"):
        stage("small", quota=0)
    state.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        stage("broken")
