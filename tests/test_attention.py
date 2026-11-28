from types import SimpleNamespace

import pytest
import torch

from inference_engine.attention import flash


@pytest.mark.parametrize(("keys", "queries"), [(17, 4), (256, 1), (257, 3)])
def test_flash_bias_sink_and_masked_padding(keys, queries):
    heads, width = 4, 128
    q = torch.zeros(1, heads, queries, width)
    kv = torch.ones(1, 2, keys, width).half()
    bias = (
        torch.arange(heads * queries * keys, dtype=torch.float32).reshape(
            1, heads, queries, keys
        )
        / 1000
    )
    sinks = torch.arange(heads, dtype=torch.float32).view(1, heads, 1, 1) / 7
    causal = torch.zeros(1, 1, queries, keys)
    causal[..., :3] = -torch.inf
    for i in range(queries):
        causal[..., i, keys - queries + i + 1 :] = -torch.inf
    expected = (bias + causal - sinks).half()

    def inspect(query, k, v, mask, zero_sinks, scaling):
        assert k.shape == v.shape == (1, 2, ((keys + 255) // 256) * 256, width)
        assert query.shape == q.shape and scaling == width**-0.5
        assert torch.equal(k[..., :keys, :], kv)
        assert torch.equal(v[..., :keys, :], kv)
        assert torch.equal(mask[..., :keys], expected)
        assert torch.isneginf(mask[..., keys:]).all()
        assert torch.count_nonzero(zero_sinks) == 0
        return query.transpose(1, 2)

    module = SimpleNamespace(
        packed_store=SimpleNamespace(attention=inspect), zero_sinks=torch.zeros(heads)
    )
    out, _ = flash(
        module, q, kv, kv, causal, scaling=width**-0.5, position_bias=bias, sinks=sinks
    )
    assert out.shape == (1, queries, heads, width)
