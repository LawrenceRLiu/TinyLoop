"""Lossless hybrid prefix caching (KV + ShortConv + DSpark) unit and GPU parity tests."""

import gc
import json
from pathlib import Path

import pytest
import torch

from inference_engine.prefix_cache import PrefixCache, PrefixSnapshot

ROOT = Path(__file__).resolve().parents[1]


def _dummy_snap(tokens, nbytes=1024, with_logits=True):
    return PrefixSnapshot(
        tokens=tuple(tokens),
        n_tokens=len(tokens),
        fp16_slab=torch.empty((1,), dtype=torch.float16),
        fp32_slab=torch.empty((1,), dtype=torch.float32),
        kv_meta=[],
        conv_meta=[],
        dspark_meta=None,
        logits_meta=(0, (1,)) if with_logits else None,
        nbytes=nbytes,
    )


def test_prefix_cache_lru_and_longest_match():
    pc = PrefixCache(budget_mib=1)  # 1 MiB
    s1 = _dummy_snap([1, 2, 3], nbytes=400_000, with_logits=False)
    s2 = _dummy_snap([1, 2, 3, 4, 5], nbytes=400_000, with_logits=True)
    pc.entries[s1.tokens] = s1
    pc.entries[s2.tokens] = s2
    pc.used_bytes = 800_000

    # Longest strict prefix match
    assert pc.match([1, 2, 3, 4, 5, 6]) is s2
    # Exact match allowed when logits are present
    assert pc.match([1, 2, 3, 4, 5], allow_exact=True) is s2
    # Exact match skipped when logits are absent
    assert pc.match([1, 2, 3], allow_exact=True) is None
    assert pc.match([1, 2, 3, 99]) is s1

    # Touch s1 so s2 becomes LRU; evicting 400KB drops s2 first
    assert pc._evict_for(400_000) is True
    assert s1.tokens in pc.entries
    assert s2.tokens not in pc.entries
    assert pc.evictions == 1


def test_prefix_cache_gpu_parity_across_swa_wrap_and_multiturn(pytestconfig):
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("Pass --gpu-parity to run full-checkpoint GPU prefix cache parity")

    from inference_engine.runtime import Runtime

    rt = Runtime(
        expert_cache_mib=6500,
        spec_draft=3,
        prefix_cache_mib=4096,
    )
    try:
        # 1. Long-context SWA-wrap parity (L = 1536, crossing sliding_window = 1024).
        # Build a deterministic 1536-token sequence from SWE-agent or LongBench if present,
        # else synthetic text tokenized cleanly.
        lb_path = ROOT / "data/prefill/longbench_v2_prefill.jsonl"
        if lb_path.is_file():
            recs = [json.loads(line) for line in lb_path.read_text().splitlines()]
            rec = next(r for r in recs if r.get("target_tokens", 0) >= 2048)
            tokens = rt.prompt_tokens(rec["context"])[:1536]
        else:
            tokens = rt.prompt_tokens(
                "The quick brown fox jumps over the lazy dog. " * 200
            )[:1536]
        assert len(tokens) == 1536

        # Cold reference prefill of all 1536 tokens (prefix cache cleared).
        rt.prefix_cache.clear()
        rt.forward.reset()
        rt.prefill(tokens, chat=False)
        cold_logits = rt.forward.last.float().clone()
        cold_top1 = int(cold_logits.argmax().item())
        cold_f_rnn = rt.drafter.last_f_rnn.float().clone()

        # Verify Level-2 Host-RAM restore across pre-wrap (512), exact-wrap (1024), post-wrap (1280).
        for split_p in (512, 1024, 1280):
            # Reference cold prefill with matching chunk split at `split_p` (controls for
            # batch-size-dependent MMQ/FlashAttn tile rounding while testing bit-exact state restore).
            rt.prefix_cache.clear()
            rt._live_tokens = []
            rt.forward.reset()
            rt.drafter.reset()
            if split_p in (512, 1024):
                ref_logits = cold_logits
                ref_f_rnn = cold_f_rnn
            else:
                rt.forward.decode(tokens[:512], False)
                rt.drafter.inject(rt.forward.last_feats, 0)
                rt.forward.decode(tokens[512:1024], False)
                rt.drafter.inject(rt.forward.last_feats, 512)
                rt.forward.decode(tokens[1024:split_p], False)
                rt.drafter.inject(rt.forward.last_feats, 1024)
                rt.forward.decode(tokens[split_p:], True)
                rt.drafter.inject(rt.forward.last_feats, split_p)
                ref_logits = rt.forward.last.float().clone()
                ref_f_rnn = rt.drafter.last_f_rnn.float().clone()

            rt.prefix_cache.clear()
            rt.forward.reset()
            rt.prefill(tokens[:split_p], chat=False)
            assert rt.prefix_cache.has(tokens[:split_p])

            # Force full VRAM reset so restore MUST come from Level-2 pinned Host-RAM snapshot!
            rt._live_tokens = []
            rt.forward.reset()
            rt.prefill(tokens, chat=False, manage_reset=True)
            assert rt._last_prefill_info["source"] == "ram"
            assert rt._last_prefill_info["reused_tokens"] == split_p
            assert rt._last_prefill_info["computed_tokens"] == 1536 - split_p

            warm_logits = rt.forward.last.float()
            warm_top1 = int(warm_logits.argmax().item())
            exact_diff = float((warm_logits - ref_logits).abs().max().item())
            rnn_diff = float((rt.drafter.last_f_rnn.float() - ref_f_rnn).abs().max().item())
            assert warm_top1 == cold_top1, (
                f"Top-1 mismatch at split P={split_p}: warm={warm_top1} vs cold={cold_top1}"
            )
            assert exact_diff == 0.0, (
                f"Expected bitwise-exact logits after Host-RAM restore at P={split_p}, got {exact_diff}"
            )
            assert rnn_diff == 0.0, (
                f"Expected bitwise-exact DSpark f_rnn after Host-RAM restore at P={split_p}, got {rnn_diff}"
            )

        # 2. Level-1 In-Place VRAM Continuation across speculative decode -> Turn 2 prefill!
        rt.prefix_cache.clear()
        rt._live_tokens = []
        msgs_t1 = [
            {"role": "system", "content": "You are a precise coding assistant. Answer concisely."},
            {"role": "user", "content": "What is 17 * 23? Show only the final number."},
        ]
        toks_t1 = rt.prompt_messages(msgs_t1, effort="low")
        # Run 12 greedy speculative decode tokens on Turn 1.
        for _ in rt.stream_tokens(toks_t1, max_tokens=12, temperature=0.0):
            pass
        assert len(rt._live_tokens) > len(toks_t1)
        live_after_t1 = list(rt._live_tokens)

        # Turn 2 strictly extends Turn 1's committed live KV + ShortConv + DSpark state!
        suffix_t2 = rt.forward.tokenize(
            "<|end_message|><|content_model_end_sampling|>"
            "<|message_user|><|content_text|>Now add 9 to that number.<|end_message|>",
            True,
        )
        toks_t2 = live_after_t1 + suffix_t2

        # Run Turn 2 with Level-1 VRAM continuation (0 ms host transfer!)
        rt.prefill(toks_t2, chat=False, manage_reset=True)
        assert rt._last_prefill_info["source"] == "vram"
        assert rt._last_prefill_info["reused_tokens"] == len(live_after_t1)
        assert rt._last_prefill_info["computed_tokens"] == len(suffix_t2)
        vram_t2_logits = rt.forward.last.float().clone()
        vram_t2_top1 = int(vram_t2_logits.argmax().item())

        # Compare against a completely cold prefill of `toks_t2`!
        rt.prefix_cache.clear()
        rt._live_tokens = []
        rt.forward.reset()
        rt.prefill(toks_t2, chat=False)
        cold_t2_logits = rt.forward.last.float()
        cold_t2_top1 = int(cold_t2_logits.argmax().item())
        cos_sim = float(
            torch.nn.functional.cosine_similarity(
                vram_t2_logits.unsqueeze(0), cold_t2_logits.unsqueeze(0)
            ).item()
        )
        assert vram_t2_top1 == cold_t2_top1, (
            f"Level-1 VRAM continuation top-1 mismatch: {vram_t2_top1} vs {cold_t2_top1}"
        )
        assert cos_sim > 0.999, f"Level-1 VRAM continuation cosine sim too low: {cos_sim}"

        # 3. Cross-session switching (Session A -> Session B -> back to Session A via Host-RAM LRU)
        rt.prefix_cache.clear()
        rt._live_tokens = []
        sys_msg = {"role": "system", "content": "You are a helpful software engineering agent. " * 20}
        toks_a = rt.prompt_messages([sys_msg, {"role": "user", "content": "Explain Python generators in detail."}], effort="low")
        toks_b = rt.prompt_messages([sys_msg, {"role": "user", "content": "Explain Rust lifetimes in detail."}], effort="low")

        rt.prefill(toks_a, chat=True, manage_reset=True)
        assert rt._last_prefill_info["source"] == "cold"
        logits_a_cold = rt.forward.last.float().clone()

        # Session B should immediately hit the shared system prompt checkpoint in Host RAM!
        rt.prefill(toks_b, chat=True, manage_reset=True)
        assert rt._last_prefill_info["source"] == "ram"
        assert rt._last_prefill_info["reused_tokens"] == toks_b.index(rt.user_header)

        # Returning to Session A should get a 100% exact Host-RAM hit (0 computed tokens!)
        rt.prefill(toks_a, chat=True, manage_reset=True)
        assert rt._last_prefill_info["source"] == "ram"
        assert rt._last_prefill_info["reused_tokens"] == len(toks_a)
        assert rt._last_prefill_info["computed_tokens"] == 0
        assert torch.equal(rt.forward.last.float(), logits_a_cold)
    finally:
        del rt
        gc.collect()
        torch.cuda.empty_cache()
