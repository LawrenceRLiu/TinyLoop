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


if __name__ == "__main__":
    check_kv_slots()
