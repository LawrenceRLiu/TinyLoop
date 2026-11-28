def pytest_addoption(parser):
    parser.addoption(
        "--gpu-parity",
        action="store_true",
        help="Run full-checkpoint parity on the local GPU",
    )
    parser.addoption(
        "--strict-llama-parity",
        action="store_true",
        help="Run GPU parity and require upstream top-eight log probabilities within 2e-4",
    )
