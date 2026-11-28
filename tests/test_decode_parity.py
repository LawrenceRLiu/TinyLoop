import hashlib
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
    for name in (
        "reference",
        "eager",
        "optimized",
        "restart",
        "fused_short_conv",
        "expanded",
        "native_decode",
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
        if name in (
            "optimized",
            "restart",
            "fused_short_conv",
            "expanded",
            "native_decode",
        ):
            args.extend(["--execution", "async-graphs"])
        if name in ("fused_short_conv", "expanded", "native_decode"):
            args.extend(["--short-conv", "fused"])
        if name in ("expanded", "native_decode"):
            args.extend(["--rms-norm", "fused", "--graph-scope", "experts"])
        if name == "native_decode":
            args.extend(["--decode-path", "native-moe"])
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


@pytest.mark.parametrize("case", ["arithmetic", "aime"])
def test_llama_parity(traces, case, pytestconfig):
    ref, custom = traces["reference"], traces["optimized"]
    steps = 12 if case == "arithmetic" else 32
    np.testing.assert_array_equal(
        custom[case + "_greedy"][:steps], ref[case + "_greedy"][:steps]
    )
    report = compare(ref[case][:steps], custom[case][:steps])
    print(case, json.dumps(report))
    if pytestconfig.getoption("--strict-llama-parity"):
        assert report["max_abs_top8_logprob"] <= 2e-4, report
    # Short fixed paths. Catch distribution regressions even when argmax agrees.
    max_prob, mean_tv = {"arithmetic": (0.036, 0.0065), "aime": (0.040, 0.0085)}[case]
    assert report["max_abs_probability"] <= max_prob, report
    assert report["mean_total_variation"] <= mean_tv, report


def test_first_aime_close_choice(traces, pytestconfig):
    ref, custom = traces["reference"], traces["optimized"]
    ids = ref["aime_greedy"]
    prefix_digest = hashlib.sha256(ids[:36].astype("<i4").tobytes()).hexdigest()
    assert (
        prefix_digest
        == "92c6ff9f02ddeed2cde67e4c38cefaac5884d169d88592e13b7aa12691192a49"
    )
    assert ids[36] == 150914
    np.testing.assert_array_equal(custom["aime_greedy"][:36], ids[:36])
    expected, actual = int(ids[36]), int(custom["aime_greedy"][36])
    if actual == expected:
        return
    # Recognize only this documented near-tie. Any other reversal fails.
    assert (expected, actual) == (150914, 6)
    pair = [expected, actual]
    for trace in (ref, custom):
        probs = np.exp(log_probs(trace["aime"][36:37]))[0]
        assert set(np.argpartition(probs, -2)[-2:]) == set(pair)
        assert abs(probs[expected] - probs[actual]) < 0.02
    if pytestconfig.getoption("--strict-llama-parity"):
        pytest.fail(f"AIME token 37: llama.cpp chose {expected}, custom chose {actual}")
    pytest.xfail("Known AIME token 37 reversal with the identical first 36 tokens")
