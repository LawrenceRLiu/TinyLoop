import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location

import pytest

from inference_engine.checkpoint import ROOT


def test_decode_slots_preserve_chronological_kv(pytestconfig):
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("CUDA cache test, enable with --gpu-parity")

    # Keep the pytest parent free of CUDA workspaces before the large model runs.
    subprocess.run([sys.executable, __file__], cwd=ROOT, check=True)


def check_kv_slots():
    import torch
    from transformers import Inkling2LoopTextConfig

    from inference_engine.decode_kv import DecodeKV
    from inference_engine.transformers_forward import HalfKV

    spec = spec_from_file_location("_inkling", ROOT / "build/_inkling.so")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    config = Inkling2LoopTextConfig()
    generator = torch.Generator(device="cuda").manual_seed(0)
    for layer in (0, 5):  # Sliding and full attention.
        original = HalfKV(config, fp16_output=True)
        static = DecodeKV(config, module._write_kv)
        for tokens in (1022, 1, 1, 1, 1, 3, 1):
            key = torch.randn((1, 2, tokens, 128), device="cuda", generator=generator)
            value = torch.randn(key.shape, device="cuda", generator=generator)
            expected = original.update(key, value, layer)
            actual = static.update(key, value, layer)
            for a, b in zip(actual, expected, strict=True):
                assert torch.equal(a, b)
            slot = static.slots.get(layer)
            if slot is not None:
                for padded, logical in zip(slot.padded(), expected, strict=True):
                    assert padded.shape[-2] % 256 == 0
                    assert torch.equal(padded[..., : logical.shape[-2], :], logical)
                    assert torch.count_nonzero(padded[..., logical.shape[-2] :, :]) == 0
            static.enabled = True

        # Exercise device positions near the serving context limit without a
        # full-checkpoint prefill. The sliding ring has wrapped several times.
        original = HalfKV(config, fp16_output=True)
        static = DecodeKV(config, module._write_kv, gather=module._gather_kv)
        prefix = torch.randn((1, 2, 12283, 128), device="cuda", generator=generator)
        original.update(prefix, prefix, layer)
        static.update(prefix, prefix, layer)
        static.enabled = True
        key = torch.empty_like(prefix[..., :1, :])
        value = torch.empty_like(key)
        key.zero_()
        value.zero_()
        original.update(key, value, layer)
        static.update(key, value, layer)

        position = torch.zeros(1, dtype=torch.int64, device="cuda")
        graph = torch.cuda.CUDAGraph()
        static.graph_position = position
        with torch.cuda.graph(graph):
            padded = static.update(key, value, layer)
        static.graph_position = None
        for seen in range(12284, 12288):
            key.normal_(generator=generator)
            value.normal_(generator=generator)
            position.fill_(seen)
            graph.replay()
            static.advance_slot(layer, seen)
            logical = original.update(key, value, layer)
            for a, b in zip(padded, logical, strict=True):
                assert torch.equal(a[..., : b.shape[-2], :], b)


if __name__ == "__main__":
    check_kv_slots()
