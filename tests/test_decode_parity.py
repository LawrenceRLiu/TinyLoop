import json
import subprocess
import sys

import numpy as np
import pytest

from inference_engine.checkpoint import ROOT


def log_probs(logits):
    shifted = logits.astype(np.float64) - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def compare(reference, actual):
    assert reference.shape == actual.shape
    ref, local = log_probs(reference), log_probs(actual)
    ids = np.argpartition(ref, -8, axis=-1)[:, -8:]
    delta = np.abs(np.take_along_axis(local - ref, ids, axis=-1))
    pdiff = np.abs(np.exp(ref) - np.exp(local))
    return {
        "max_abs_probability": float(pdiff.max()),
        "mean_total_variation": float(pdiff.sum(-1).mean() / 2),
        "mean_abs_top8_logprob": float(delta.mean()),
        "max_abs_top8_logprob": float(delta.max()),
    }


def test_probability_check_detects_drift_with_matching_greedy_token():
    a = np.array([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]])
    b = a.copy()
    b[0, 1] += 0.8
    assert a.argmax() == b.argmax()
    assert compare(a, b)["max_abs_probability"] > 0.1
    assert compare(a, a + 10)["max_abs_top8_logprob"] == 0


def test_default_decode_settings_and_explicit_controls():
    from inference_engine.runtime import resolve_decode_settings

    assert resolve_decode_settings() == {
        "execution": "async-graphs",
        "attention": "flash",
        "short_conv": "fused",
        "rms_norm": "fused",
        "graph_scope": "all-loops-attention",
        "decode_path": "native-moe",
    }
    assert resolve_decode_settings(decode_path="packed")["execution"] == "async-graphs"
    assert resolve_decode_settings(decode_path="packed")["graph_scope"] == "experts"
    assert resolve_decode_settings(short_conv="torch")["graph_scope"] == "experts"
    assert resolve_decode_settings(execution="async-graphs")["decode_path"] == "torch"
    assert resolve_decode_settings(attention="eager")["execution"] == "eager"
    assert resolve_decode_settings(backend="ggml")["graph_scope"] is None
    assert (
        resolve_decode_settings(graph_scope="first-loop")["decode_path"] == "native-moe"
    )
    assert (
        resolve_decode_settings(graph_scope="all-loops")["decode_path"] == "native-moe"
    )
    assert (
        resolve_decode_settings(graph_scope="all-loops-attention")["decode_path"]
        == "native-moe"
    )
    with pytest.raises(ValueError, match="Loop graphs require"):
        resolve_decode_settings(graph_scope="all-loops", short_conv="torch")


@pytest.fixture(scope="module")
def traces(pytestconfig, tmp_path_factory):
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("full-checkpoint test on RTX 3080, enable with --gpu-parity")
    folder = tmp_path_factory.mktemp("parity")
    results = {}
    for name in (
        "reference",
        "eager",
        "optimized",
        "restart",
        "fused_short_conv",
        "expanded",
        "native_decode",
        "first_loop_graph",
        "all_loops_graph",
        "outer_attention_graphs",
    ):
        path = folder / f"{name}.npz"
        args = [
            sys.executable,
            str(ROOT / "scripts/parity_trace.py"),
            "ggml" if name == "reference" else "transformers",
            str(path),
            "--aime-steps",
            "37",
        ]
        if name != "reference":
            args.extend(["--reference", str(folder / "reference.npz")])
        if name == "eager":
            args.extend(["--execution", "eager"])
        if name in ("optimized", "restart", "fused_short_conv", "expanded"):
            args.extend(["--execution", "async-graphs"])
        if name in ("fused_short_conv", "expanded"):
            args.extend(["--short-conv", "fused"])
        if name == "expanded":
            args.extend(["--rms-norm", "fused", "--graph-scope", "experts"])
        if name in (
            "native_decode",
            "first_loop_graph",
            "all_loops_graph",
            "outer_attention_graphs",
        ):
            args.append("--loop-boundary")
        if name == "first_loop_graph":
            args.extend(["--graph-scope", "first-loop"])
        if name == "all_loops_graph":
            args.extend(["--graph-scope", "all-loops"])
        if name == "native_decode":
            args.extend(["--graph-scope", "experts"])
        subprocess.run(args, cwd=ROOT, check=True)
        results[name] = np.load(path)
    yield results
    for data in results.values():
        data.close()


@pytest.mark.parametrize("case", ["arithmetic", "aime"])
def test_greedy_repeats_and_execution_modes(traces, case):
    eager = traces["eager"]
    for name in (
        "optimized",
        "restart",
        "fused_short_conv",
        "expanded",
        "native_decode",
    ):
        np.testing.assert_array_equal(
            traces[name][case].view("u4"), eager[case].view("u4")
        )
        np.testing.assert_array_equal(
            traces[name][case + "_greedy"], eager[case + "_greedy"]
        )


def test_reference_matches_recorded_server(traces):
    golden = json.loads(
        (
            ROOT / "experiment_results/profiling/arithmetic-forward-reference.json"
        ).read_text()
    )
    reference = traces["reference"]
    np.testing.assert_array_equal(reference["arithmetic_greedy"], golden["output_ids"])
    for row, step in zip(
        log_probs(reference["arithmetic"]), golden["steps"], strict=True
    ):
        top = step["top_logprobs"]
        np.testing.assert_allclose(
            row[[c["id"] for c in top]], [c["logprob"] for c in top], atol=2e-4, rtol=0
        )


@pytest.mark.parametrize(
    "mode", ["first_loop_graph", "all_loops_graph", "outer_attention_graphs"]
)
def test_loop_graph_preserves_logits_and_cache_across_buckets(traces, mode):
    native, graph = traces["native_decode"], traces[mode]
    for case in ("arithmetic", "aime"):
        np.testing.assert_array_equal(graph[case].view("u4"), native[case].view("u4"))
    expected_attention = (
        [0, 0, 12, 24, 36, 36, 48, 60] if mode == "outer_attention_graphs" else [0] * 8
    )
    for boundary in (256, 1024):
        name = f"boundary_logits_{boundary}"
        np.testing.assert_array_equal(graph[name].view("u4"), native[name].view("u4"))
        name = f"boundary_states_{boundary}"
        np.testing.assert_array_equal(graph[name], native[name])
        np.testing.assert_array_equal(
            graph[f"boundary_replays_{boundary}"], [0, 0, 1, 2, 3, 3, 4, 5]
        )
        np.testing.assert_array_equal(
            graph[f"boundary_attention_replays_{boundary}"], expected_attention
        )


@pytest.mark.parametrize("case", ["arithmetic", "aime"])
def test_llama_parity(traces, case, pytestconfig):
    ref, custom = traces["reference"], traces["native_decode"]
    steps = 12 if case == "arithmetic" else 37
    assert len(custom[case]) == len(ref[case]) == steps
    np.testing.assert_array_equal(custom[case + "_greedy"], ref[case + "_greedy"])
    report = compare(ref[case], custom[case])
    print(case, json.dumps(report))
    if pytestconfig.getoption("--strict-llama-parity"):
        assert report["max_abs_top8_logprob"] <= 2e-4, report
    # Short fixed paths. Catch distribution regressions even when argmax agrees.
    max_prob, mean_tv = {"arithmetic": (0.036, 0.0065), "aime": (0.040, 0.0085)}[case]
    assert report["max_abs_probability"] <= max_prob, report
    assert report["mean_total_variation"] <= mean_tv, report


def test_aime_fixture_has_clear_greedy_winners(traces):
    for name in ("reference", "native_decode"):
        probs = np.exp(log_probs(traces[name]["aime"]))
        top = np.partition(probs, -2, axis=-1)[:, -2:]
        assert np.ptp(top, axis=-1).min() >= 0.02, name
