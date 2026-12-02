# TinyLoop

A custom local, batch-size-one inference engine for `thinkingmachines/Inkling-2-Mini` on an RTX 3080 (70+ tok/s, up to 256K context with Q8_0 KV, ClusterKV, dynamic 6 GiB 2-slab expert caching, and ringed DSpark speculative decoding).

Read the write-up: **[TinyLoop: A Custom Inference Engine for Inkling 2 Mini](https://lawrencerliu.github.io/blog/2026/inkling-2-mini-inference-engine/)**

## OpenAI-Compatible Server (OpenWebUI / OpenCode)

Spin up the local OpenAI-compatible endpoint at the standardized 256K profile with a single command:

```sh
uv run --locked tinyloop-serve
# (or: uv run --locked tinyloop serve)
```

- Exposes `http://0.0.0.0:8000/v1` (`GET /v1/models`, `POST /v1/chat/completions`, `GET /health`) with native tool calling, streaming `reasoning_content`, BS=1 request queueing, and mid-stream disconnect cancellation.
- Performs fail-fast GPU VRAM / Host RAM / Disk checks for `--ctx-len` and warms up / reserves GPU pools at startup.
- Offloads inactive sessions to a bounded 100 GiB on-disk LRU Radix Tree (`./prev_convos`, toggle with `--no-disk-cache`).
- See [docs/SERVER.md](docs/SERVER.md) for all CLI arguments, defaults, OpenWebUI setup, and OpenCode configuration.

## Set up the baseline

Run from the repository root. The clone, dataset, and weights are local downloads and are ignored by Git.

```sh
uv sync --locked

git clone --depth 1 --branch b12651 https://github.com/ggml-org/llama.cpp.git baselines/llama.cpp
git -C baselines/llama.cpp rev-parse HEAD
# Expected f5e6915c28f10330885fcb9243a93ae98d3115ab

HF_HUB_DISABLE_XET=1 uv run --locked hf download MathArena/aime_2026 \
  --repo-type dataset --revision d61f486805306e6e6b5913504c07763a99e1b112 \
  --local-dir data/aime2026

HF_HUB_DISABLE_XET=1 uv run --locked hf download unsloth/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-Q4_K_M.gguf \
  --revision 8078d149286eec7193795413b9e0643da6d11fa1 --local-dir baselines/models

cmake -S baselines/llama.cpp -B baselines/llama.cpp/build -G Ninja \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build baselines/llama.cpp/build --target llama-server -j 8
```

The default dataset path is `data/aime2026/data/train-00000-of-00001.parquet`. Use `--dataset PATH` to benchmark another Parquet or JSONL dataset with a `problem` field and an optional unique `id` or `problem_idx`. The AIME problems are distributed by [MathArena](https://huggingface.co/datasets/MathArena/aime_2026).

## Run the local engines

Build the upstream libraries above, then build the Python extension and run a short generation on the GPU host.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
uv run --locked tinyloop 'What is 2 + 2?' --max-tokens 128
uv run --locked python scripts/benchmark_single_turn.py --limit 1 --reps 1 --max-tokens 64
```

The CLI and `--engine inkling` use the locked Transformers Inkling2LoopForCausalLM implementation. PyTorch schedules the decoder and owns sampling. The loader binds the packed GGUF matrices on their assigned devices. The optimized decode path shares Torch buffers with Q8_0 matvecs and GPU routed experts and uses FP16 key/value storage and FP32 short-convolution state.

The custom engine defaults to `--attention flash` for sliding and full token self-attention in prefill and decode. It calls the pinned ggml CUDA Flash Attention kernel on Torch tensors. Transformers' stock Inkling adapter disables Flash Attention because the learned per-query sink needs special handling. Our adapter subtracts the sink from the learned relative bias, applies the attention mask, rounds to FP16 and uses a zero sink in the fused softmax. Prefill uses up to 64 tokens per call. Depth mixing still uses Transformers. Use `--attention eager --execution eager` for the original baseline, or `--attention eager-fp16-mask` to isolate mask rounding.

Use `--engine inkling-ggml` for the in-process libllama reference. Python owns prompt formatting, prefill chunking, KV reset, the single-token decode loop, stream parsing, and termination. The C++ binding calls the pinned libllama forward graph and categorical sampler directly. It uses three loop passes and the placement below. Each process verifies the entire GGUF against SHA-256 `78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae` before loading. The external benchmark adapter verifies the local artifact too. The external server operator must launch the recorded file.

The single-turn benchmark defaults to `--engine inkling`. The CLI and benchmark both use `--attention flash --execution async-graphs --short-conv fused --rms-norm fused --graph-scope all-loops-attention --decode-path native-moe`. Small stateless graphs survive request resets. CPU experts execute synchronously. Set `--graph-scope experts` for the earlier native decode preset.

Use `--graph-scope first-loop` for one replay of layers 6–17 on their first visit, or `--graph-scope all-loops` for one replay of all three visits and their message gates. Each request warms with two ordinary forwards and captures for its own KV and convolution buffers. The graphs use the same 256-key increments as the ordinary Flash Attention path. The first step that needs a new shape warms that shape, and graph replay resumes on the following step. After the 1,024-token sliding window wraps, the graph gathers the live keys and values in chronological order into fixed-address buffers.

The default `all-loops-attention` scope also replays GPU attention in layers 0–5 and 18–23. Each attention gets its own graph between CPU expert calls and recaptures when its KV view changes shape or first wraps.

With no explicit `--execution`, individual flags override the preset. Use `--decode-path torch|packed|shared|attention|native-moe` to compare the original dispatch, grouped Q8_0 rows, shared Q8_0 buffers, in-place FP16 KV with fused mask preparation, and native GPU experts. An explicit execution mode keeps its original ablation defaults for the remaining flags. Use `--execution eager` for the Torch control with Flash Attention, or append `--short-conv fused --rms-norm fused --graph-scope experts` to `--execution async-graphs` for the pre-native control. The `experts` graph scope adds expert activation and reduction graphs on the Torch MoE path. Native experts use their fused kernels.

```sh
uv run --locked python scripts/check_execution.py /tmp/inkling-eager.npy
uv run --locked python scripts/check_execution.py /tmp/inkling-eager.npy --execution async-graphs
uv run --locked python scripts/profile_decode.py --execution async-graphs
LD_PRELOAD=./build/libcpu_splits.so uv run --locked python scripts/profile_decode.py --trace experiment_results/profiling/aime1-decode-trace.json --warmup-steps 16 --component-times
LD_PRELOAD=./build/libcpu_splits.so uv run --locked python scripts/profile_decode.py --trace experiment_results/profiling/aime1-decode-trace.json --warmup-steps 16 --graph-scope all-loops
LD_PRELOAD=./build/libcpu_splits.so uv run --locked python scripts/profile_decode.py --trace experiment_results/profiling/aime1-decode-trace.json --warmup-steps 16 --graph-scope all-loops-attention
LD_PRELOAD=./build/libcpu_splits.so uv run --locked python scripts/profile_decode.py --trace experiment_results/profiling/aime1-decode-trace.json --warmup-steps 16 --prefill-tokens 1273 --graph-scope all-loops-attention
uv run --locked python scripts/benchmark_single_turn.py --engine inkling --limit 1 --reps 1 --max-tokens 64
```

Run the following checks sequentially. Collect the trace while the tuned server below is running, then stop that server to release VRAM before running the two local checks.

```sh
uv run --locked python scripts/check_forward.py /tmp/inkling-trace.json --collect-from http://127.0.0.1:8080
# After stopping the reference server
uv run --locked python scripts/check_forward.py /tmp/inkling-trace.json
uv run --locked python scripts/check_forward.py /tmp/inkling-trace.json --backend transformers
uv run --locked python scripts/check_cpu_experts.py
```

The Transformers check matched 12/12 top tokens on this trace and failed the strict reference log-probability tolerance. A lossless speedup needs a same-backend numerical comparison on shared token paths. The forward check uses a deterministic token path for numerical validation. Timed runs use fresh, unseeded sampling. The CPU check captures one block-0 decode activation and independently runs the router, packed expert projections, softcapped activation and weighted sum. Its diagnostic callback introduces synchronization and is disabled in benchmarks. The in-process prefill and decode timers cover synchronized forward calls. Client latency excludes model loading and includes formatting, cache reset, sampling and stream handling. The external adapter also includes loopback HTTP.

## Run parity regressions

```sh
uv run --locked pytest -q
uv run --locked pytest -q --gpu-parity
uv run --locked pytest -q --strict-llama-parity
```

The GPU tests need the built extension, checkpoint and AIME dataset. They check repeatability after cache reset and across processes, and compare every logit between the default path and the custom Torch control. Cross-engine cases check greedy IDs and full-vocabulary probabilities for 12 arithmetic positions and 37 positions on AIME problem 5. The AIME fixture checks for a minimum two-percentage-point top-two probability margin. The optional strict check applies a 0.0002 absolute top-eight log-probability tolerance and exposes the residual cross-engine numerical differences. Serving benchmarks use unseeded sampling.

## Run the baseline

Start the server in a separate terminal with access to the GPU. Use one inference slot and FP16 KV. The example keeps the looped blocks’ experts and all attention weights on GPU. It moves the experts in non-looped blocks 0–5 and 18–23 to CPU. The 64-token prefill microbatch and `--no-op-offload` kept CUDA scratch space under control on the RTX 3080.

```sh
baselines/llama.cpp/build/bin/llama-server \
  -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 --parallel 1 --ctx-size 12288 \
  --batch-size 512 --ubatch-size 64 --n-gpu-layers 99 --fit off \
  --no-op-offload --flash-attn on \
  --override-tensor '^blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU' \
  --cache-type-k f16 --cache-type-v f16 --cache-ram 0 \
  --no-cache-prompt --no-context-shift --threads 8 --threads-batch 8
```

Then run the benchmark from a clean commit. It defaults to three repetitions of all 30 questions with sampling, a warm-up request, and natural stopping subject to the output cap.

```sh
uv run --locked python scripts/benchmark_single_turn.py \
  --engine llama.cpp \
  --checkpoint 'unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1' \
  --checkpoint-file baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --server-config "llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 8080 --parallel 1 --ctx-size 12288 --batch-size 512 --ubatch-size 64 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --override-tensor '^blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU' --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --threads 8 --threads-batch 8" \
  --notes 'Stock upstream CUDA baseline'
```

Use `--limit 1 --reps 1 --max-tokens 32` for a smoke run and describe it in `--notes`. For another server, use `--engine openai-compatible --base-url URL --engine-revision REV --model MODEL_ID`. The endpoint must stream chat completions and report usage. Accurate TTFAT requires reasoning deltas in `reasoning_content` and answer deltas in `content`. Servers without structured reasoning cannot provide comparable TTFAT. Engine-specific settings, including prefix cache behavior, belong in `--server-config`.

The default sampling settings are temperature 1.0, top-p 1.0, top-k 0, and min-p 0.0. Each request uses a server-selected seed by default. The OpenAI-compatible adapter sends temperature and top-p, plus a seed if explicitly requested. Set top-k and min-p on that server when needed for parity. [Unsloth sampling settings](https://unsloth.ai/docs/models/inkling-2-mini#recommended-settings)

## Read and compare results

- **TTFT** measures milliseconds to the first streamed text delta, including reasoning. **TTFAT** measures milliseconds to the first non-whitespace answer delta. Missing answer deltas produce a null TTFAT. Stream buffering and channel parsing can affect both.
- **Prefill** and **server decode** come from llama.cpp's final timing event. OpenAI-compatible servers may omit these fields.
- **Client decode tok/s** uses completion tokens after the first over the interval from first to last text delta. **Overall tok/s** divides completion tokens by request-to-stream-completion time. **Aggregate output tok/s** divides all output tokens by repetition wall time. Completion token counts include reasoning.
- Each repetition reports mean, p50, p90, p99, and valid sample count. The final summary averages the corresponding statistics across repetitions. Per-request output hashes cover the reasoning and answer text and help identify divergent runs. Use token parity and logits for numerical validation.
- **Pass@1** averages one-attempt success across problems. **Pass@3** measures the chance that at least one of three attempts is correct. With three reps it is the share of problems answered correctly at least once. Scoring uses the last boxed integer in the answer channel, and reports the number of eligible problems.
- A normal run writes `experiment_results/<run-id>/stats.json`, appends to `experiment_results/log.md`, and commits both. The JSON records the measured source commit, and the script prints the separate results commit. Use `git log -- experiment_results/<run-id>/stats.json` to recover it later. `--no-commit` saves the results and log for manual review.

## Loop-depth ablations

The shipped Inkling 2 Mini checkpoint runs three passes through its looped core. Benchmark that configuration first. For an architectural ablation, start a separate server with `--override-kv inkling2_loop.loop.count=int:2` appended to the same launch command, then pass `--loop-passes 2` and record the override in `--server-config`. The harness records the pass count. The server launch option sets it. Keep the reasoning effort and all other settings fixed. Report AIME accuracy (last boxed integer) and generated length alongside the timing metrics, since loop depth can change both the answer and how many tokens the model generates. Compare engine speedups at the same depth.

llama.cpp rejects fewer than two passes on the fixed-loop model.

## CPU placement ablations

Start a fresh server for each profile. Replace the placement argument in the launch command with one of the following.

```sh
# Full blocks 12–23 on CPU
--override-tensor '^blk\.(1[2-9]|2[0-3])\.=CPU'

# Full blocks 0–4 and 18–23 on CPU. All looped blocks plus block 5 stay on GPU.
--override-tensor '^blk\.([0-4]|1[89]|2[0-3])\.=CPU'

# Extra VRAM headroom for expert-only placement. Also offload the experts of looped block 6.
--override-tensor '^blk\.([0-6]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'
```

Keep the checkpoint, loop depth, context, microbatch, and KV dtype fixed when comparing placement. Record the exact flags in `--server-config`. Check the allocation logs when tuning for another machine or a different context budget. The flags override weight buffers. The runtime schedules operations and KV buffers independently. See [the experiment log](experiment_results/log.md) for the measured fits and smoke timings.

For CPU attribution, prefix the in-process benchmark command with `LD_PRELOAD="$PWD/build/libcpu_splits.so"`. The additional timing fields sum elapsed time inside synchronous ggml CPU graph calls during prefill and decode. Expert splits contain at least one routed matrix multiply and can contain neighboring operations. The timed benchmark uses the ordinary kernel scheduler with this optional probe.

For a short, reproducible drift diagnosis use the recorded llama.cpp trace at `experiment_results/profiling/arithmetic-forward-reference.json`. Adding `--finish` to the forward check reports the decoded answer and a SHA-256 of the greedy token IDs when the first 12 choices match. The strict numerical check runs after reporting these measurements. To inspect step 11, run the following commands sequentially on the GPU host.

```sh
uv run --locked python scripts/diagnose_forward.py capture experiment_results/profiling/arithmetic-forward-reference.json /tmp/inkling-activations.npz
uv run --locked python scripts/diagnose_forward.py compare experiment_results/profiling/arithmetic-forward-reference.json /tmp/inkling-activations.npz
```

### Warm-up and steady-state decode

The single-turn harness defaults to one discarded request with an independent 32-token output cap. Configure it with `--warmup-requests` and `--warmup-tokens`. Zero requests is useful for cold-start comparisons. Warm-up timings are saved under `warmup` in `stats.json` and excluded from every repetition, percentile and accuracy calculation. Model load and warm-up are outside the repetition wall clock.

`--steady-after 16` also excludes the first 16 decode steps of every measured request from `steady_decode_tok_s`. The first output token comes from prefill. For llama.cpp the harness subtracts cumulative server timestamps starting at the first reported boundary at or after the cutoff. For the local engines it times synchronized forward calls. Each row records the actual skipped steps, included tokens and milliseconds. A request ending before the cutoff has no steady rate. `pooled_steady_decode_tok_s` divides total included tokens by total included decode time in a repetition. TTFT, full-request decode rate and end-to-end latency retain their usual definitions. Generic OpenAI-compatible servers lack the required step counters. The fixed-token microbenchmark separately discards four decode steps after prefill in every repetition.
