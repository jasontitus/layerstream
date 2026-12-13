from __future__ import annotations

import pytest

from layerstream.qwen_bridges import MIXERS, bridge, bridge_keys, pass_loss


def test_full_bridge_vjp_matches_whole_graph():
    mx = pytest.importorskip("mlx.core")
    mx.random.seed(7)
    anchor = mx.random.normal((1, 4, 8))
    previous = mx.random.normal((1, 4, 8))
    params = {}
    for slot in (1, 2):
        for i in (12, *MIXERS):
            keys = bridge_keys(i, slot)
            for k in keys:
                shape = (2, 4)
                if k.endswith("_a_t"):
                    shape = (16 if i == 12 else 8, 3)
                if k.endswith("_b_t"):
                    shape = (3, 8)
                params[k] = mx.random.normal(shape) * 0.1
                if k.endswith("dkappa"):
                    params[k] += 1
    assert len(params) == 36
    blocks = {i: lambda x: x + mx.sin(x) * 0.005 for i in range(12, 40)}

    def loss(state):
        return mx.mean(state * state)

    def direct(w):
        prev = previous
        for slot in (1, 2):
            state = anchor
            for i in range(12, 28):
                if i == 12 or i in MIXERS:
                    state = bridge(state, prev, *(w[k] for k in bridge_keys(i, slot)))
                state = blocks[i](state)
            prev = state
        for i in range(28, 40):
            state = blocks[i](state)
        return loss(state)

    expected, dw = mx.value_and_grad(direct)(params)
    got, grad = pass_loss(blocks, anchor, previous, params, 3, loss, train=True)
    assert got == pytest.approx(expected.item(), rel=1e-5)
    assert set(dw) == set(grad)
    for k in dw:
        assert mx.allclose(grad[k], dw[k], rtol=1e-4, atol=2e-5).item(), k


def test_trial_guards_and_sweep(tmp_path, monkeypatch):
    import json

    from layerstream.loop_lab import Study, trial_args

    config = tmp_path / "study.json"
    config.write_text(
        json.dumps({"models": {"deepseek": {}, "qwen": {}}, "datasets": {"tiny": "train.jsonl"}})
    )
    study = Study(config)
    request = dict(
        family="deepseek", mode="both", depth=6, lr=0.0001, gate=5, data=["tiny"], steps=3
    )
    trial_args(study.spec, request)
    for changes in (
        dict(family="qwen"),
        dict(steps=0),
        dict(data=["../secrets"]),
        dict(data=["tiny", "tiny"]),
        dict(depth=True),
        dict(depth=9),
        dict(depth=1),
        dict(lr=float("nan")),
        dict(gate=-1),
        dict(resident=25),
        dict(omega=-1),
        dict(omega=0.3, mode="fit"),
        dict(omega=0.3, family="qwen", depth=3),
        dict(also=[2, 6]),
        dict(also=[10]),
        dict(checkpoint="../other"),
    ):
        with pytest.raises(ValueError):
            study.submit({**request, **changes})
    seen = []

    def fake_work(r, model):
        seen.append(r["depth"])
        return r["depth"] != 3

    monkeypatch.setattr(study, "work", fake_work)
    study.submit({**request, "also": [3, 4]})
    assert study.lock.acquire(timeout=3)
    assert seen == [6, 3]
    with pytest.raises(ValueError, match="already running"):
        study.submit(request)
    study.lock.release()


def test_local_report_keeps_code_inert_and_checks_question_order(tmp_path):
    import json

    from layerstream.loop_lab import Study
    from layerstream.loop_panel import HARD

    config = tmp_path / "study.json"
    config.write_text(
        json.dumps(
            dict(
                models={"deepseek": {}},
                datasets={},
                history={"a": dict(title="stock", eval="base")},
            )
        )
    )
    study = Study(config)
    folder = tmp_path / "base"
    folder.mkdir()
    example = dict(
        family="deepseek",
        depth=1,
        seconds=5,
        grade_s=0.4,
        grade="passed_public",
        text="</script><script>alert(1)",
    )
    path = folder / "answers.jsonl"
    path.write_text(json.dumps(dict(example, id=HARD[0])) + "\n" + '{"id":')
    page = study.page()
    assert study.token not in page and example["text"] not in page
    assert study.report()["trials"][0]["passed"] == 1
    path.write_text(json.dumps(dict(example, id=HARD[1])) + "\n")
    with pytest.raises(ValueError, match="order"):
        study.report()


def test_public_only_accepts_alternative_witness_and_rejects_incomplete():
    from layerstream.loop_panel import grade_public, public_match

    # 12^3 - 10^3 = 9^3 - 1^3 = 728
    assert public_match("abc397_d", "728", "9 1", "12 10", None)
    for bad in (None, "-1", "9 1 extra", "10 1", "9 -1", "9_ 1"):
        assert not public_match("abc397_d", "728", bad, "12 10", None)
    assert public_match("abc397_d", "1", "-1\n", "-1", None)
    assert grade_public({}, {"text": "print(42)", "finish_reason": "length"}) == "unfinished"


def test_ds_frozen_stem_cache_round_trip(tmp_path):
    mx = pytest.importorskip("mlx.core")
    loop = pytest.importorskip("exl3_mlx.loop")
    from layerstream.deepseek_loops import persistent_stems

    key = ("pack-id/row-digest", 24)
    original = dict(
        anchor_h=loop._mx_to_host(mx.arange(5).astype(mx.bfloat16)),
        sel0=loop._mx_to_host(mx.array([[1, 5, 7]], dtype=mx.int32)),
        teacher_h=None,
        teacher_pre=None,
    )
    cache = persistent_stems(tmp_path)
    assert cache.put(key, original)
    assert cache.disk_writes == 1
    second = persistent_stems(tmp_path)
    assert second.get(("other/row-digest", 24)) is None
    restored = second.get(key)
    assert second.disk_hits == 1
    for k in ("anchor_h", "sel0"):
        left, right = map(loop._host_to_mx, (original[k], restored[k]))
        assert left.dtype == right.dtype and mx.array_equal(left, right).item()
    assert restored["teacher_h"] is restored["teacher_pre"] is None
    (cache.path(key) / "receipt").write_text("tampered")
    with pytest.raises(ValueError, match="Corrupt"):
        persistent_stems(tmp_path).get(key)


def test_workbench_routes_fit_to_eval_and_reuses_saved_export(tmp_path, monkeypatch):
    import json

    from layerstream import loop_lab

    train = tmp_path / "data.jsonl"
    train.write_text('{"prompt":"question","completion":"reply"}\n')
    config = tmp_path / "study.json"
    config.write_text(
        json.dumps(
            dict(
                bank="bank",
                binary="sushi",
                validation="val",
                models=dict(deepseek=dict(model="1017", adapter="initial")),
                datasets={"set": str(train)},
            )
        )
    )
    commands = []

    def fake_run(cmd, **kwargs):
        assert not kwargs.get("shell")
        commands.append(cmd)
        if "loop-fit.py" in cmd[2]:
            path = loop_lab.Path(cmd[cmd.index("--out") + 1])
            (path / "adapter").mkdir(parents=True)
            assert loop_lab.Path(cmd[cmd.index("--data") + 1]).read_text().strip()
            args = dict(depth=6, steps=3, family="deepseek", gate_mult=5, lr=0.0001)
            (path / "events.jsonl").write_text(
                json.dumps(dict(event="start", args=args, elapsed_s=0, train_sha="hash"))
                + "\n"
                + json.dumps(dict(event="complete", elapsed_s=30))
                + "\n"
            )

    monkeypatch.setattr(loop_lab.subprocess, "run", fake_run)
    study = loop_lab.Study(config)
    request = dict(
        family="deepseek", mode="both", steps=3, lr=0.0001, gate=5, depth=6, data=["set"]
    )
    study.submit(request)
    assert study.lock.acquire(timeout=3)
    study.lock.release()
    [trial] = study.report()["trials"]
    assert len(commands) == 2, study.status
    assert commands[0][commands[0].index("--adapter") + 1] == "initial"
    export = str(tmp_path / trial["name"] / "fit" / "adapter")
    assert commands[1][commands[1].index("--adapter") + 1] == export
    study.submit(dict(request, mode="eval", checkpoint=trial["name"], depth=3, omega=0.3))
    assert study.lock.acquire(timeout=3)
    study.lock.release()
    assert len(commands) == 3
    assert commands[2][commands[2].index("--adapter") + 1] == export
    assert commands[2][commands[2].index("--depth") + 1] == "3"
    assert commands[2][commands[2].index("--omega") + 1] == "0.3"


def test_deepseek_decoder_is_scoped_and_rejects_unknown_mode():
    from types import SimpleNamespace

    from layerstream.deepseek_loops import _block_decoder

    block = SimpleNamespace(stq=object())
    original = block.stq
    with _block_decoder(block, "trainer"):
        assert block.stq is original
    with pytest.raises(ValueError, match="LAYERSTREAM_DEEPSEEK_DECODE"):
        with _block_decoder(block, "unknown"):
            pytest.fail("unsupported mode")
    assert block.stq is original


@pytest.mark.parametrize("mode", ["metal", "metal-f32"])
def test_deepseek_decoder_keeps_reader_and_exact_weights_on_resume(mode):
    from types import SimpleNamespace

    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Apple GPU")
    from layerstream.deepseek_loops import _block_decoder
    from layerstream.models.stq.decode import StqDecode, decode_ops

    reader = object()
    original = SimpleNamespace(decode_backend=lambda: "metal", reader=reader)
    block = SimpleNamespace(stq=original)
    with pytest.raises(SystemExit):
        with _block_decoder(block, mode):
            assert block.stq.reader is reader
            for dec, rate in [
                (StqDecode("pair1", 16, "pair1-w16-v1"), 26),
                (StqDecode("spec1", 15, "spec1-w15"), 64),
            ]:
                x = mx.arange(15 * rate).reshape(3, 5, rate).astype(mx.int16)
                actual = block.stq.decode(x, dec)
                wide = dec.is_pair and mode == "metal-f32"
                assert actual.dtype == (mx.float32 if wide else mx.float16)
                assert mx.array_equal(actual, decode_ops(x, dec).astype(actual.dtype)).item()
            raise SystemExit(75)
    assert block.stq is original
