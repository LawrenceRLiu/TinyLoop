import runpy

from inference_engine.checkpoint import ROOT

bench = runpy.run_path(str(ROOT / "scripts/benchmark_single_turn.py"))


def test_steady_window_uses_server_steps_and_subtracts_the_cutoff():
    window = bench["steady_window"]({"predicted_n": 21, "predicted_ms": 600}, (16, 500))
    assert window == {
        "skipped_decode_steps": 16,
        "steady_decode_tokens": 4,
        "steady_decode_ms": 100,
        "steady_decode_tok_s": 40,
    }


def test_short_completions_have_no_steady_rate():
    for n in (1, 15, 17):
        row = bench["steady_window"]({"predicted_n": n, "predicted_ms": 500}, None)
        assert row["skipped_decode_steps"] == n - 1
        assert row["steady_decode_tokens"] == 0
        assert row["steady_decode_tok_s"] is None
