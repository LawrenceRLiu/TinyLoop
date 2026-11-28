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


@pytest.fixture(scope="module")
def traces(pytestconfig, tmp_path_factory):
    if not (
        pytestconfig.getoption("--gpu-parity")
        or pytestconfig.getoption("--strict-llama-parity")
    ):
        pytest.skip("full-checkpoint test on RTX 3080, enable with --gpu-parity")
    folder = tmp_path_factory.mktemp("parity")
    results = {}
    for name in ("reference", "eager", "optimized", "restart"):
        path = folder / f"{name}.npz"
        args = [
            sys.executable,
            str(ROOT / "scripts/parity_trace.py"),
            "ggml" if name == "reference" else "transformers",
            str(path),
        ]
        if name != "reference":
            args.extend(["--reference", str(folder / "reference.npz")])
        if name in ("optimized", "restart"):
            args.extend(["--execution", "async-graphs"])
        subprocess.run(args, cwd=ROOT, check=True)
        results[name] = np.load(path)
    yield results
    for data in results.values():
        data.close()


@pytest.mark.parametrize("case", ["arithmetic", "aime"])
def test_greedy_repeats_and_execution_modes(traces, case):
    eager = traces["eager"]
    for name in ("optimized", "restart"):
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


@pytest.mark.parametrize("case", ["arithmetic", "aime"])
def test_llama_parity(traces, case, pytestconfig):
    ref, custom = traces["reference"], traces["optimized"]
    np.testing.assert_array_equal(custom[case + "_greedy"], ref[case + "_greedy"])
    report = compare(ref[case], custom[case])
    print(case, json.dumps(report))
    if pytestconfig.getoption("--strict-llama-parity"):
        assert report["max_abs_top8_logprob"] <= 2e-4, report
    # Short fixed paths. Catch distribution regressions even when argmax agrees.
    max_prob, mean_tv = {"arithmetic": (0.036, 0.0065), "aime": (0.040, 0.0085)}[case]
    assert report["max_abs_probability"] <= max_prob, report
    assert report["mean_total_variation"] <= mean_tv, report
