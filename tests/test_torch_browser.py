"""Exercise the browser contribution on CPU with no sockets or model downloads."""

from types import SimpleNamespace

import numpy as np
import pytest

from layerstream import phone

torch = pytest.importorskip("torch")
from layerstream.backends import torch_backend as backend  # noqa: E402


def test_projection_selection():
    def site(rank=4, width=64):
        return backend.TorchLoRALinear(torch.nn.Linear(8, width), rank=rank)

    modules = {
        "model.layers.0.self_attn.q_proj": site(),
        "model.layers.0.mlp.experts.1.up_proj": site(),
        "model.layers.0.self_attn.k_proj": site(width=63),
        "model.layers.0.self_attn.v_proj": site(rank=33),
        "model.layers.1.self_attn.q_proj": site(),
        "model.layers.1.self_attn.o_proj": site(),
    }
    names = list(modules)
    assert [backend._browser_site(modules, "", i)[0] for i in range(1, 5)] == [
        names[0],
        names[4],
        names[5],
        names[0],
    ]
    assert backend._browser_site(modules, "q_proj", 2)[0] == names[4]
    assert backend._browser_site(modules, "self_attn.o_proj", 1)[0] == names[5]
    assert backend._browser_site(modules, "proj", 2) == ("", None)


@pytest.mark.parametrize("mode", ["direct", "checkpoint", "stream"])
@pytest.mark.parametrize("rows,width,accept", [(7, 64, True), (531, 91, True), (23, 128, False)])
def test_browser_contribution_matches_dense_gradients(monkeypatch, mode, rows, width, accept):
    layer = backend.TorchLoRALinear(torch.nn.Linear(8, width), rank=4, alpha=6.0)
    with torch.no_grad():
        layer.lora_B.normal_()
    x = torch.randn(1, rows, 8, requires_grad=True)
    dy = torch.randn(1, rows, width)
    variables = (x, layer.lora_A, layer.lora_B)
    expected = torch.autograd.grad(layer(x), variables, dy)
    stats = {"attempts": 0, "accepted": 0, "site": "q_proj"}

    def request(z, output_grad):
        assert z.dtype == output_grad.dtype == np.float32
        assert z.shape == (min(rows, 512), 4)
        assert output_grad.shape == (min(rows, 512), 64)
        np.testing.assert_allclose(output_grad, dy[0, -512:, :64].numpy() * layer.scaling)
        if not accept:
            raise TimeoutError
        return z.T @ output_grad

    monkeypatch.setattr(phone, "request_tile", request)
    layer._phone_stats = stats
    if mode == "stream":
        stream = SimpleNamespace(
            _layers_list=lambda: [layer],
            _materialize_unpinned_layer=lambda idx: None,
            _evict_unpinned_layer=lambda idx: None,
            _run_decoder_layer=lambda mod, h, **kwargs: mod(h),
        )
        out = backend._StreamedLayerAutogradFn.apply(x, stream, 0, layer.lora_A, layer.lora_B)
    elif mode == "checkpoint":
        out = backend.torch_ckpt(layer, x, use_reentrant=False)
    else:
        out = layer(x)
    assert stats["attempts"] == 0
    actual = torch.autograd.grad(out, variables, dy)
    for grad, reference in zip(actual, expected):
        torch.testing.assert_close(grad, reference, atol=5e-5, rtol=1e-4)
    # A repeated invocation with the same stats cannot dispatch a second tile.
    repeated = torch.autograd.grad(layer(x), variables, dy)
    for grad, reference in zip(repeated, expected):
        torch.testing.assert_close(grad, reference)
    assert stats == {"attempts": 1, "accepted": int(accept), "site": "q_proj"}
