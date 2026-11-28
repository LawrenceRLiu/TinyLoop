# Inkling 2 Mini inference engine

Local, batch-size-one inference on an RTX 3080. The first comparison is stock llama.cpp against the custom runtime on the same published checkpoint.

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

llama.cpp rejects fewer than two passes on the fixed-loop model. For a native variable-depth sweep, Thinking Machines publishes a separate [variable-loop research checkpoint](https://huggingface.co/thinkingmachines/TML-d24-varloop-research). Treat results with that checkpoint as a separate experiment series.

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
