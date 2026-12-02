def main():
    import argparse
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "serve":
        from .server import main as serve_main

        serve_main(sys.argv[2:])
        return

    from .runtime import (
        ATTENTION_MODES,
        DECODE_PATHS,
        EXECUTION_MODES,
        GRAPH_SCOPES,
        KV_CACHE_TYPES,
        RMS_NORM_MODES,
        SHORT_CONV_MODES,
        Runtime,
    )

    parser = argparse.ArgumentParser(
        prog="tinyloop",
        description="TinyLoop: batch-size-1 local inference engine for Inkling 2 Mini",
    )
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--execution", choices=EXECUTION_MODES)
    parser.add_argument("--attention", choices=ATTENTION_MODES, default="flash")
    parser.add_argument("--short-conv", choices=SHORT_CONV_MODES)
    parser.add_argument("--rms-norm", choices=RMS_NORM_MODES)
    parser.add_argument("--graph-scope", choices=GRAPH_SCOPES)
    parser.add_argument("--decode-path", choices=DECODE_PATHS)
    parser.add_argument(
        "--spec-draft",
        type=int,
        default=None,
        help="DSpark speculative draft tokens per step (default: 3 on optimized path, 0 disables)",
    )
    parser.add_argument(
        "--spec-conf",
        type=float,
        default=0.0,
        help="Lossless DSpark cumulative confidence gate for dynamic {4,8} verify bucketing (0 disables)",
    )
    parser.add_argument(
        "--expert-cache-mib",
        type=int,
        default=6000,
        help="Dynamic 2-slab GPU expert cache budget in MiB across all 24 layers (default: 6000, 0 uses static 12-loop placement)",
    )
    parser.add_argument(
        "--prefetch-k",
        type=int,
        default=0,
        help="Predicted uncached experts to prefetch per layer into ping-pong staging (requires --expert-cache-mib > 0)",
    )
    parser.add_argument(
        "--prefix-cache-mib",
        type=int,
        default=None,
        help="Pinned host-RAM prefix cache budget in MiB (default: 4096 when --expert-cache-mib > 0, 0 disables)",
    )
    parser.add_argument(
        "--kv-cache-type",
        choices=KV_CACHE_TYPES,
        default="q8_0",
        help="KV cache precision/quantization type (default: q8_0)",
    )
    parser.add_argument(
        "--cluster-kv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable ClusterKV + 256K host-streamed prefill (default: enabled)",
    )
    parser.add_argument(
        "--cluster-top-k",
        type=int,
        default=1024,
        help="Target active far tokens per head in ClusterKV (default: 1024)",
    )
    args = parser.parse_args()
    spec_draft = args.spec_draft
    if spec_draft is None:
        spec_draft = 3 if args.execution is None and args.attention == "flash" else 0
    cluster_kv_cfg = None
    if args.cluster_kv and args.execution is None and args.kv_cache_type == "q8_0":
        from .cluster_kv import ClusterKVConfig

        cluster_kv_cfg = ClusterKVConfig(top_k_tokens=args.cluster_top_k)
    runtime = Runtime(
        execution=args.execution,
        attention=args.attention,
        short_conv=args.short_conv,
        rms_norm=args.rms_norm,
        graph_scope=args.graph_scope,
        decode_path=args.decode_path,
        spec_draft=spec_draft,
        spec_conf=args.spec_conf,
        expert_cache_mib=args.expert_cache_mib,
        prefetch_k=args.prefetch_k,
        prefix_cache_mib=args.prefix_cache_mib,
        kv_cache_type=args.kv_cache_type,
        cluster_kv_cfg=cluster_kv_cfg,
    )
    for event in runtime.stream(args.prompt, args.max_tokens, args.reasoning_effort):
        delta = event["choices"][0]["delta"]
        print("".join(delta.values()), end="", flush=True)
    print()
