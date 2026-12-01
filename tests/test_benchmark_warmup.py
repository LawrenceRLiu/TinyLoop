import runpy
import sys

from inference_engine.checkpoint import ROOT

bench = runpy.run_path(str(ROOT / "scripts/benchmark_single_turn.py"))


def test_single_turn_benchmark_defaults_to_the_custom_graph_preset(monkeypatch):
    parse_args = bench["parse_args"]
    monkeypatch.setitem(parse_args.__globals__, "git", lambda *_: "test-revision")
    monkeypatch.setattr(sys, "argv", ["benchmark_single_turn.py"])
    args = parse_args()
    assert args.engine == "inkling"
    assert args.graph_scope == "all-loops-attention"
    assert args.spec_draft == 3
    assert args.expert_cache_mib == 6000
    assert args.kv_cache_type == "q8_0"
    assert args.cluster_kv is True
    assert "graph scope all-loops-attention" in args.server_config
    assert "DSpark spec_draft 3" in args.server_config
    assert "dynamic expert cache 6000 MiB" in args.server_config
    assert "ClusterKV" in args.server_config

    monkeypatch.setattr(
        sys, "argv", ["benchmark_single_turn.py", "--spec-draft", "0"]
    )
    args = parse_args()
    assert args.spec_draft == 0
    assert "DSpark" not in args.server_config

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_single_turn.py",
            "--engine",
            "llama.cpp",
            "--server-config",
            "tuned test server",
        ],
    )
    args = parse_args()
    assert args.engine == "llama.cpp"
    assert args.graph_scope is None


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


def test_llama_stream_with_buffered_tokens_starts_at_actual_boundary():
    from types import SimpleNamespace

    engine = bench["ChatEngine"](
        SimpleNamespace(
            engine="llama.cpp",
            model=None,
            temperature=1,
            top_p=1,
            top_k=0,
            min_p=0,
            reasoning_effort="medium",
            steady_after=16,
        )
    )

    def events(payload):
        assert payload["timings_per_token"] and not payload["cache_prompt"]
        for n, ms in [(1, 0), (15, 450), (19, 550), (25, 700)]:
            event = {
                "choices": [{"delta": {"content": "x"}}],
                "timings": {"prompt_ms": 100, "predicted_n": n, "predicted_ms": ms},
            }
            if n == 25:
                event["usage"] = {"prompt_tokens": 4, "completion_tokens": 25}
                event["choices"][0]["finish_reason"] = "length"
            yield event

    engine.events = events
    row = engine.generate("test", 25, None)
    assert row["skipped_decode_steps"] == 18
    assert row["steady_decode_tokens"] == 6
    assert row["steady_decode_tok_s"] == 40
