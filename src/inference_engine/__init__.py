def main():
    import argparse

    from .runtime import ATTENTION_MODES, EXECUTION_MODES, Runtime

    parser = argparse.ArgumentParser(
        description="Generate with the pinned Inkling Q4 baseline"
    )
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--execution", choices=EXECUTION_MODES, default="eager")
    parser.add_argument("--attention", choices=ATTENTION_MODES, default="flash")
    args = parser.parse_args()
    for event in Runtime(execution=args.execution, attention=args.attention).stream(
        args.prompt, args.max_tokens, args.reasoning_effort
    ):
        delta = event["choices"][0]["delta"]
        print("".join(delta.values()), end="", flush=True)
    print()
