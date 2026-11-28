def main():
    import argparse

    from .runtime import EXECUTION_MODES, Runtime

    parser = argparse.ArgumentParser(
        description="Generate with the pinned Inkling Q4 baseline"
    )
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--execution", choices=EXECUTION_MODES, default="eager")
    args = parser.parse_args()
    for event in Runtime(execution=args.execution).stream(
        args.prompt, args.max_tokens, args.reasoning_effort
    ):
        delta = event["choices"][0]["delta"]
        print("".join(delta.values()), end="", flush=True)
    print()
