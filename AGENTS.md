# Inference Engine

- Build a custom local inference engine for `thinkingmachines/Inkling-2-Mini`. Focus on inference runtime optimizations at batch size 1. Defer higher batch sizes.
- The custom engine defaults to the native decode preset with ggml Flash Attention, fused short convolution and RMSNorm, and async graph execution. Use `--execution eager` for the Torch control. Keep libllama as an independent reference. Verify changes with `uv run --locked pytest --gpu-parity` on identical token paths.
- `--graph-scope all-loops` captures the GPU loop. `all-loops-attention` adds attention graphs for the CPU-expert layers. Check bitwise logits and every cache across KV bucket changes and the sliding-window wrap.
- Use `uv` and the existing lockfile for Python development. The native scaffold uses C++17, CUDA, CMake, and Ninja. Run the existing CUDA smoke test with `ctest --test-dir build --output-on-failure` after configuring and building.
- Local target is an RTX 3080 with 10 GiB VRAM (SM 8.6), a Ryzen 7 5800X, and 30 GiB of reported system RAM. Host CUDA toolkit is 13.1. PyTorch 2.15.0+cu132 uses CUDA 13.2. GPU device files may be hidden in the sandbox.
- Use only the Unsloth Inkling-2-Mini-UD-Q4_K_M.gguf pinned in src/inference_engine/checkpoint.py. Verify SHA-256 before loading. Preserve weight values, activation and KV precision, and generation semantics. Requantization is out of scope.
- Benchmark at concurrency 1. Record and discard warm-up before timing. Report steady-state decode alongside full-request decode, TTFT, prefill and end-to-end throughput. Reuse the pinned stock-engine baseline when its settings match.
- Use three natural-stop repetitions of AIME 2026 for decode. Use recorded agentic trajectories for later KV prefix reuse experiments. Record each experiment's configuration, source commit, and results in `experiment_results/`.
- Keep project and agent instructions concise. Add a dedicated agent or skill file when a recurring workflow needs one.
