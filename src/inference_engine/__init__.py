def main():
    import argparse

    from .runtime import ATTENTION_MODES, EXECUTION_MODES, SHORT_CONV_MODES, Runtime

    parser = argparse.ArgumentParser(
        description="Generate with the pinned Inkling Q4 baseline"
    )
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--execution", choices=EXECUTION_MODES, default="eager")
    parser.add_argument("--attention", choices=ATTENTION_MODES, default="flash")
    parser.add_argument("--short-conv", choices=SHORT_CONV_MODES)
    args = parser.parse_args()
    runtime = Runtime(
        execution=args.execution, attention=args.attention, short_conv=args.short_conv
    )
    for event in runtime.stream(args.prompt, args.max_tokens, args.reasoning_effort):
        delta = event["choices"][0]["delta"]
        print("".join(delta.values()), end="", flush=True)
    print()
