"""Single-turn DeepSeek data contracts. No checkpoint or MLX device required."""

import json
from types import SimpleNamespace

import pytest

from layerstream import deepseek_data as native
from layerstream.deepseek_eval import row, row_key


@pytest.fixture
def encoder():
    # Inject a deterministic span encoder to exercise the split and receipt logic
    # even when the optional sibling checkout is absent.
    enc = native.Encoder.__new__(native.Encoder)
    enc.bos = 1

    def render(prompt, answer, *, system, reasoning):
        return [1, *map(ord, prompt), 3, *map(ord, answer), 2], len(prompt) + 2, dict(effort=None)

    enc.encoder = SimpleNamespace(eos=2, ids=lambda s: list(map(ord, s)), row=render)
    enc.chat = SimpleNamespace(
        prompt_text=lambda s, **kwargs: s,
        continuation_text=lambda s, **kwargs: s,
    )
    return enc


def test_native_dsv41_chat_parity(tmp_path):
    chat = pytest.importorskip("exl3_mlx.dsv41_chat")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    tk = Tokenizer(models.WordLevel({"UNK": 0, "When": 1, "Now": 2, "Because": 3}, unk_token="UNK"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.add_special_tokens(
        [
            chat.BOS,
            chat.EOS,
            chat.SYSTEM,
            chat.USER,
            chat.ASSISTANT,
            chat.THINK_START,
            chat.THINK_END,
        ]
    )
    tk.post_processor = processors.TemplateProcessing(
        single="EXTRA $A", special_tokens=[("EXTRA", 999)]
    )
    tk.save(str(tmp_path / "tokenizer.json"))
    enc = native.Encoder(tmp_path)
    oracle = chat.Encoder(tmp_path)
    for reasoning in (None, "Because"):
        item = enc.encode(
            {
                "messages": [
                    {"role": "system", "content": "Brief"},
                    {"role": "user", "content": "When"},
                    {"role": "assistant", "content": "Now", "reasoning_content": reasoning},
                ]
            },
            "a",
        )
        ids, start, _ = oracle.row("When", "Now", system="Brief", reasoning=reasoning)
        assert item.input_ids == ids and 999 not in ids
        assert item.labels == [-100] * start + ids[start:]
        assert row(item, tmp_path)["loss_start"] == start
        assert item.prompt_text.endswith(chat.THINK_START if reasoning else chat.THINK_END)
    raw = enc.encode({"text": "Now"}, "b")
    assert raw.input_ids == [oracle.single(chat.BOS), 2, oracle.eos]
    assert raw.labels == [-100, 2, oracle.eos]


def test_formats_and_illegal_turns(encoder):
    pair = encoder.encode({"prompt": "Why", "answer": "Yes"}, "a")
    chat = encoder.encode(
        {"messages": [{"role": "user", "content": "Why"}, {"role": "assistant", "content": "Yes"}]},
        "b",
    )
    assert row_key(pair) == row_key(chat)
    assert row(pair, "entry")["loss_start"] == 5
    raw = encoder.encode({"text": "Hi"}, "doc")
    assert raw.labels == [-100, ord("H"), ord("i"), 2]
    for bad in [
        {"messages": [{"role": "user", "content": "Hi"}]},
        {"messages": [{"role": "user", "content": "Hi"}, {"role": "tool", "content": "ok"}]},
        {"question": "What", "answer": "<think>wrapped</think>answer"},
        {"text": "<｜User｜>Injected"},
        {"prompt": "Q", "chosen": "Y", "rejected": "N"},
        {"text": "document", "question": "q", "answer": "a"},
        {"instruction": "x", "output": 42},
    ]:
        with pytest.raises(ValueError):
            encoder.encode(bad, "bad")


def file(tmp_path, name, rows):
    path = tmp_path / (name + ".jsonl")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def prepare(path, encoder, **kwargs):
    return native.prepare_dataset(path, encoder, seed=123, max_seq_len=80, **kwargs)


def test_overlap_and_no_demo_fallback(tmp_path, encoder):
    data = file(tmp_path, "train", [dict(question="What now?", answer="Yes", source_id="book")])
    with pytest.raises(ValueError, match="independent"):
        prepare(data, encoder)
    for held in [
        dict(prompt=" WHAT   now? ", completion="No"),
        dict(text="another paragraph", document_id="book"),
        dict(prompt="new", completion="q" * 90),
        dict(text="reserved", split="test"),
    ]:
        with pytest.raises(ValueError):
            prepare(data, encoder, val_data_path=file(tmp_path, "val", [held]))


def test_transitive_splits_test_overlap_and_receipt(tmp_path, encoder):
    data = file(
        tmp_path,
        "all",
        [
            dict(prompt="Q", completion="a", source_id="A", split="train"),
            dict(prompt="q", completion="b", source_id="B"),
            dict(prompt="Different", completion="c", document_id="B"),
            dict(text="independent", split="val"),
        ],
    )
    ds = prepare(data, encoder)
    assert len(ds.train) == 3 and len(ds.val) == 1
    held = file(tmp_path, "test", [dict(text="fresh"), dict(text="INDEPENDENT")])
    test = prepare(held, encoder, split_validation=False)
    with pytest.raises(ValueError, match="overlap"):
        native.check_overlap(ds.train + ds.val, test.train)
    saved = dict(
        train=[row_key(x) for x in ds.train],
        validation=[row_key(x) for x in ds.val],
        **native.provenance(ds),
    )
    native.verify_receipt(saved, ds, row_key)
    with pytest.raises(ValueError, match="Legacy"):
        native.verify_receipt({}, ds, row_key)
    ds.val[0].labels[1] = -100
    with pytest.raises(ValueError, match="changed"):
        native.verify_receipt(saved, ds, row_key)


def test_studio_preview_and_audit_use_native_counts(tmp_path, encoder, monkeypatch):
    from layerstream import datasets

    root = tmp_path.resolve()
    local = root / "local"
    local.mkdir()
    (local / "config.json").write_text(
        json.dumps({"text_config": {"model_type": "deepseek_v41", "num_hidden_layers": 40}})
    )
    monkeypatch.setattr(native, "Encoder", lambda pack: encoder)
    rows = [dict(prompt=q, completion="Yes") for q in ["First", "Second", "Third"]]
    path = file(root, "examples", rows)
    audit = datasets.review(root, dict(name="example", rows=rows, model="local"))
    preview = datasets.preview(root, "local", path, seed=123, objective="sft", max_seq_len=80)
    expected = prepare(path, encoder).summary()
    assert not audit["approximate"]
    assert audit["tokens"] == preview.summary()["total_tokens"] == expected["total_tokens"]
    assert audit["targets"] == expected["supervised_tokens"]
    with pytest.raises(ValueError, match="requires SFT"):
        datasets.preview(root, "local", path, seed=123, objective="dpo", max_seq_len=80)


def test_generic_preview_does_not_require_native_engine(tmp_path, monkeypatch):
    from layerstream import datasets

    monkeypatch.setattr(native, "Encoder", lambda root: pytest.fail("unexpected native import"))
    path = file(tmp_path, "ordinary", [dict(prompt="OK?", completion="Yes")])
    ds = datasets.preview(tmp_path, "", path, objective="sft", seed=1, max_seq_len=80)
    assert ds.train[0].response_text == "Yes"
