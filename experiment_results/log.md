# Inference experiments

Each entry records the code revision measured, engine and checkpoint pins, run settings, and a link to the per-request results. Find the corresponding result commit with `git log -- experiment_results/<run-id>/stats.json`. Use the notes field to name the comparison run and state the hypothesis or ablation.



## Startup depth sweep

The placement comparison uses the same pinned GGUF, 12,288-token context, FP16 KV, medium reasoning, recommended sampling, and fresh prompt state. Stock uses upstream automatic fit. Tuned uses the loop-first expert placement documented in the README. This compares two complete configurations.

Stock automatic fit started at three passes with 559 MiB of free VRAM. The CUDA memory breakdown assigned 0 MiB to model weights and KV, and 8,448 MiB to compute scratch.

The fixed-loop loader requires at least two passes. Each extra pass adds 12 logical layers to its 24 physical layers, so its 512-slot cap admits at most 41 passes. Startup probes attempted each depth with the tuned launch flags and context held fixed.

| Passes | Startup result |
| --- | --- |
| 2 | Healthy, 543 MiB free |
| 3 | Healthy, 397 MiB free |
| 4 | Healthy, 235 MiB free |
| 5 | Healthy, 89 MiB free |
| 6 | CUDA out of memory reserving the compute buffer |
| 7–41 | GGML allocation assertion while reserving the model graph |

For quick development, run the first three AIME 2026 problems once per configuration at the shipped three-pass depth with a 2,048 generated-token cap. Each request can stop naturally.

## Placement fit and smoke summary

All smoke runs used AIME 2026 problem 1, a 128-token cap, medium reasoning, greedy decoding, a 12,288-token context, and FP16 KV. All reached the cap before an answer, so TTFAT is absent. These are single-request measurements. Three full AIME repetitions per configuration are the baseline protocol.

| Placement | Passes | Startup free VRAM | Server decode tok/s | E2E | Result commit |
| --- | ---: | ---: | ---: | ---: | --- |
| All physical blocks’ weights on CPU, default host op offload | 3 | 709 MiB | 6.51 | 25.33 s | `2dfc2d9` |
| Last 12 full blocks on CPU | 3 | 727 MiB | 10.91 | 15.32 s | `f56166c` |
| Loop-first expert placement, 13 CPU expert blocks | 3 | 901 MiB | 26.00 | 6.65 s | `c5f6bf0` |
| Same 13 CPU expert blocks | 2 | 1,065 MiB | 31.68 | 5.57 s | `5a4b935` |
| Loop-first expert placement, all 12 looped expert blocks on GPU | 3 | 337 MiB | 28.29 | 6.00 s | `10f0da7` |
| Loop-first full-block placement, 13 full blocks on GPU | 3 | 433 MiB | 20.41 | 7.97 s | `9da3964` |

- With the default 512-token physical prefill batch and host op offload enabled, probes with 12, 18, 21, 23, and 24 full CPU blocks failed CUDA scratch allocation. At a 64-token microbatch, expert-only probes with 18–24 CPU expert blocks peaked at a 329 MiB startup margin against the initial 384 MiB target.
- Disabling host op offload with the 64-token microbatch reduced the measured CUDA scratch buffer to about 172 MiB for the selected placements. Moving one more full block to GPU in the contiguous profile left 142 MiB free at startup. Moving one more expert block to GPU in the tight-fit profile left 132 MiB, even with more VRAM already free before launch. The documented profiles leave additional operating headroom.
- Same-depth full-block and expert-only runs produced different output hashes on this smoke prompt. Use the results to choose a baseline placement and verify numerical parity before attributing a lossless speedup to an engine change.

## 20261128T002803Z-llama.cpp-00537dc3

- Status: completed
- Source commit: `d256e7745802564d3f4228ca7125b8795974e1ee`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 128 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18080 --parallel 1 --ctx-size 12288 --batch-size 512 --ubatch-size 64 --log-verbosity 4 --n-gpu-layers 99 --fit off --flash-attn on --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-webui --threads 8 --threads-batch 8 --override-tensor '^blk\.(0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23)\.=CPU'
- Experiment notes: Placement smoke, last-blocks, CPU block IDs [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]. Startup free VRAM 709 MiB (before launch 9217 MiB). Minimum 384 MiB headroom. Fit trials (CPU block count to free MiB): {12: 'OOM', 18: 'OOM', 21: 'OOM', 23: 145, 24: 709}. Buffers: 0.00.529.653 I load_tensors:   CPU_Mapped model buffer size =   469.31 MiB | 0.00.529.654 I load_tensors:   CPU_Mapped model buffer size = 14890.98 MiB | 0.00.529.654 I load_tensors:        CUDA0 model buffer size =   469.34 MiB | 0.00.585.823 I llama_kv_cache:      CUDA0 KV buffer size =   384.00 MiB | 0.00.586.263 I llama_kv_cache:      CUDA0 KV buffer size =   200.00 MiB | 0.00.642.518 I sched_reserve:      CUDA0 compute buffer size =  7182.98 MiB | 0.00.642.523 I sched_reserve:  CUDA_Host compute buffer size =    50.77 MiB
- [Detailed stats](20261128T002803Z-llama.cpp-00537dc3/stats.json)
- Mean throughput: 5.05 output tok/s

## 20261128T002916Z-llama.cpp-4a61ddb8

- Status: completed
- Source commit: `2dfc2d9188745a2f2e22f24840b9e88e7d0940a9`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 128 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18080 --parallel 1 --ctx-size 12288 --batch-size 512 --ubatch-size 64 --log-verbosity 4 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-webui --threads 8 --threads-batch 8 --override-tensor '^blk\.(12|13|14|15|16|17|18|19|20|21|22|23)\.=CPU'
- Experiment notes: Placement smoke, last-blocks, CPU block IDs [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]. Startup free VRAM 727 MiB (before launch 9184 MiB). With --no-op-offload, minimum 384 MiB headroom. Fit trials (CPU block count to free MiB): {12: 735, 6: 'OOM', 9: 'OOM', 11: 142}. Buffers: 0.00.553.113 I load_tensors:   CPU_Mapped model buffer size =   469.31 MiB | 0.00.553.114 I load_tensors:   CPU_Mapped model buffer size =  7931.28 MiB | 0.00.553.114 I load_tensors:   CPU_Mapped model buffer size =     0.21 MiB | 0.00.553.115 I load_tensors:        CUDA0 model buffer size =  7428.85 MiB | 0.01.293.841 I llama_kv_cache:      CUDA0 KV buffer size =   384.00 MiB | 0.01.294.298 I llama_kv_cache:      CUDA0 KV buffer size =   200.00 MiB | 0.01.424.536 I sched_reserve:      CUDA0 compute buffer size =   172.50 MiB | 0.01.424.540 I sched_reserve:  CUDA_Host compute buffer size =   218.06 MiB
- [Detailed stats](20261128T002916Z-llama.cpp-4a61ddb8/stats.json)
- Mean throughput: 8.36 output tok/s

## 20261128T002957Z-llama.cpp-826036de

- Status: completed
- Source commit: `f56166caecc79bb9f8553c08529a3aa190d0e8fd`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 128 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18080 --parallel 1 --ctx-size 12288 --batch-size 512 --ubatch-size 64 --log-verbosity 4 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-webui --threads 8 --threads-batch 8 --override-tensor '^blk\.(0|1|2|3|4|5|6|18|19|20|21|22|23)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'
- Experiment notes: Placement smoke, loop-first-experts, CPU block IDs [0, 1, 2, 3, 4, 5, 6, 18, 19, 20, 21, 22, 23]. Startup free VRAM 901 MiB (before launch 9209 MiB). With --no-op-offload, minimum 384 MiB headroom. Fit trials (CPU block count to free MiB): {12: 347, 18: 3627, 15: 1993, 14: 1449, 13: 901}. Buffers: 0.00.551.623 I load_tensors:   CPU_Mapped model buffer size =   469.31 MiB | 0.00.551.624 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.551.625 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.551.625 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.551.626 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.551.626 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.551.626 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.551.627 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.551.627 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.551.627 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.551.628 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.551.628 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.551.628 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.551.628 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.551.629 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.551.629 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.551.629 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.551.630 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.551.630 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.551.630 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.551.631 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.551.631 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.551.632 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.551.632 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.551.632 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.551.632 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.551.633 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.551.633 I load_tensors:        CUDA0 model buffer size =  7280.61 MiB | 0.01.268.213 I llama_kv_cache:      CUDA0 KV buffer size =   384.00 MiB | 0.01.268.645 I llama_kv_cache:      CUDA0 KV buffer size =   200.00 MiB | 0.01.301.826 I sched_reserve:      CUDA0 compute buffer size =   171.88 MiB | 0.01.301.833 I sched_reserve:  CUDA_Host compute buffer size =    15.10 MiB
- [Detailed stats](20261128T002957Z-llama.cpp-826036de/stats.json)
- Mean throughput: 19.24 output tok/s

## 20261128T003016Z-llama.cpp-ba01501a

- Status: completed
- Source commit: `c5f6bf004f17d3c4da59c59290383b2f508edf65`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 2 loop passes, reasoning medium, cap 128 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18080 --parallel 1 --ctx-size 12288 --batch-size 512 --ubatch-size 64 --log-verbosity 4 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-webui --threads 8 --threads-batch 8 --override-tensor '^blk\.(0|1|2|3|4|5|6|18|19|20|21|22|23)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU' --override-kv inkling2_loop.loop.count=int:2
- Experiment notes: Placement smoke, loop-first-experts, CPU block IDs [0, 1, 2, 3, 4, 5, 6, 18, 19, 20, 21, 22, 23]. Startup free VRAM 1065 MiB (before launch 9227 MiB). Same expert placement as the 3-pass smoke, with an architectural depth override. Buffers: 0.00.562.463 I load_tensors:   CPU_Mapped model buffer size =   469.31 MiB | 0.00.562.464 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.562.465 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.562.466 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.562.466 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.562.466 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.562.467 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.562.467 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.562.467 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.562.467 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.562.468 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.562.468 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.562.468 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.562.468 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.562.469 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.562.469 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.562.469 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.562.470 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.562.470 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.562.470 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.562.471 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.562.471 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.562.471 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.562.472 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.562.472 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.562.472 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.562.472 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.562.473 I load_tensors:        CUDA0 model buffer size =  7280.61 MiB | 0.01.287.666 I llama_kv_cache:      CUDA0 KV buffer size =   288.00 MiB | 0.01.288.012 I llama_kv_cache:      CUDA0 KV buffer size =   150.00 MiB | 0.01.314.188 I sched_reserve:      CUDA0 compute buffer size =   171.31 MiB | 0.01.314.192 I sched_reserve:  CUDA_Host compute buffer size =    15.10 MiB
- [Detailed stats](20261128T003016Z-llama.cpp-ba01501a/stats.json)
- Mean throughput: 22.97 output tok/s

## 20261128T003045Z-llama.cpp-6120d758

- Status: completed
- Source commit: `5a4b9353fbdb5e7356b1a970cc7b38ff831d7b92`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 128 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18080 --parallel 1 --ctx-size 12288 --batch-size 512 --ubatch-size 64 --log-verbosity 4 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-webui --threads 8 --threads-batch 8 --override-tensor '^blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'
- Experiment notes: Placement smoke, loop-first-experts, CPU block IDs [0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23]. Startup free VRAM 337 MiB (before launch 9191 MiB). Tighter fit with all 12 looped blocks’ experts on GPU. The placement probe left 347 MiB free. Buffers: 0.00.642.784 I load_tensors:   CPU_Mapped model buffer size =   469.31 MiB | 0.00.642.785 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.642.785 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.642.786 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.642.787 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.642.788 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.642.788 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.642.788 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.642.788 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.642.789 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.642.789 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.642.789 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.642.789 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.642.790 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.642.790 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.642.790 I load_tensors:   CPU_Mapped model buffer size =   182.25 MiB | 0.00.642.790 I load_tensors:   CPU_Mapped model buffer size =   364.50 MiB | 0.00.642.791 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.642.791 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.642.791 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.642.792 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.642.792 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.642.792 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.642.792 I load_tensors:   CPU_Mapped model buffer size =   344.25 MiB | 0.00.642.793 I load_tensors:   CPU_Mapped model buffer size =   445.50 MiB | 0.00.642.793 I load_tensors:        CUDA0 model buffer size =  7827.36 MiB | 0.01.406.296 I llama_kv_cache:      CUDA0 KV buffer size =   384.00 MiB | 0.01.406.730 I llama_kv_cache:      CUDA0 KV buffer size =   200.00 MiB | 0.01.446.779 I sched_reserve:      CUDA0 compute buffer size =   171.88 MiB | 0.01.446.782 I sched_reserve:  CUDA_Host compute buffer size =    15.10 MiB
- [Detailed stats](20261128T003045Z-llama.cpp-6120d758/stats.json)
- Mean throughput: 21.34 output tok/s

## 20261128T003113Z-llama.cpp-937df199

- Status: completed
- Source commit: `10f0da7d316540c3f0e94f72f3f829f0bb787f1a`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 128 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18080 --parallel 1 --ctx-size 12288 --batch-size 512 --ubatch-size 64 --log-verbosity 4 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-webui --threads 8 --threads-batch 8 --override-tensor '^blk\.(0|1|2|3|4|18|19|20|21|22|23)\.=CPU'
- Experiment notes: Placement smoke, loop-first-blocks, CPU block IDs [0, 1, 2, 3, 4, 18, 19, 20, 21, 22, 23]. Startup free VRAM 433 MiB (before launch 9519 MiB). With --no-op-offload, minimum 256 MiB headroom. Fit trials (CPU block count to free MiB): {12: 1007, 6: 'OOM', 9: 'OOM', 11: 433, 10: 'OOM'}. Buffers: 0.00.534.117 I load_tensors:   CPU_Mapped model buffer size =   469.31 MiB | 0.00.534.118 I load_tensors:   CPU_Mapped model buffer size =  2876.93 MiB | 0.00.534.118 I load_tensors:   CPU_Mapped model buffer size =  4424.64 MiB | 0.00.534.119 I load_tensors:        CUDA0 model buffer size =  8058.78 MiB | 0.01.320.087 I llama_kv_cache:      CUDA0 KV buffer size =   384.00 MiB | 0.01.320.520 I llama_kv_cache:      CUDA0 KV buffer size =   200.00 MiB | 0.01.454.880 I sched_reserve:      CUDA0 compute buffer size =   171.78 MiB | 0.01.454.884 I sched_reserve:  CUDA_Host compute buffer size =   215.38 MiB
- [Detailed stats](20261128T003113Z-llama.cpp-937df199/stats.json)
- Mean throughput: 16.07 output tok/s

## 20261128T004847Z-llama.cpp-58cf0db5

- Status: completed
- Source commit: `dd9c8b8fb1768751b62af6251518cbd9e8414cb9`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18081 --parallel 1 --ctx-size 12288 --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-ui --log-verbosity 4 --batch-size 512 --ubatch-size 64 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --threads 8 --threads-batch 8 --override-tensor '^blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'
- Experiment notes: quick-tuned, 3 architectural passes, 663 MiB free VRAM at startup.
- [Detailed stats](20261128T004847Z-llama.cpp-58cf0db5/stats.json)
- Mean throughput: 27.04 output tok/s
- pass@1: 100.0% (1 problems)

## 20261128T004950Z-llama.cpp-e7eadd0f

- Status: completed
- Source commit: `ecc7ee7368316943076c687820617c521951047c`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18081 --parallel 1 --ctx-size 12288 --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-ui --log-verbosity 4
- Experiment notes: quick-stock-auto, 3 architectural passes, 840 MiB free VRAM at startup.
- [Detailed stats](20261128T004950Z-llama.cpp-e7eadd0f/stats.json)
- Mean throughput: 6.25 output tok/s
- pass@1: 100.0% (1 problems)

## 20261128T005308Z-llama.cpp-4044d4c2

- Status: completed
- Source commit: `135d26387cee247dd5463ef3e152c29c9d10bed1`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 2 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18081 --parallel 1 --ctx-size 12288 --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-ui --log-verbosity 4 --batch-size 512 --ubatch-size 64 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --threads 8 --threads-batch 8 --override-tensor '^blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'
- Experiment notes: quick-tuned-questions-2-3, 3 architectural passes, 422 MiB free VRAM at startup.
- [Detailed stats](20261128T005308Z-llama.cpp-4044d4c2/stats.json)
- Mean throughput: 27.21 output tok/s
- pass@1: 50.0% (2 problems)

## Runtime profiling and reference feasibility

- During stock decode, five one-second `nvidia-smi dmon -s u` samples reported 2–4% SM activity and 1% GPU memory-controller activity. Stock automatic placement reported 0 MiB of GPU model weights. This describes the stock run; it cannot attribute tuned decode time to CPU expert arithmetic.
- CPU counter collection with `perf stat` failed because the host has `perf_event_paranoid=4`. The first tuned trace instead times synchronous ggml CPU graph calls and marks splits containing routed matrix multiplies (`GGML_OP_MUL_MAT_ID`). Follow up with a CUDA timeline for launches, copies, and synchronization.
- Transformers 5.24.1 recognizes `inkling2_loop`. Its generic quantizer registry warns about the official config’s `modelopt` tag, but the standard loader skips that registry entry and runs `Inkling2LoopDequantizeExperts` through the architecture-specific conversion mapping for NVFP4 and MXFP8. Source inspection verifies the path. A full model load was not attempted. Dense BF16 experts alone require roughly 49 GB before activations and runtime overhead. The GGUF reader lacks `inkling2_loop` support, and Accelerate’s ordinary mixed GPU/CPU map stages weights to the execution device. A reference matching the measured placement needs a packed expert loader and explicit CPU expert execution.

## 20261128T005520Z-llama.cpp-5c3bc375

- Status: completed
- Source commit: `499f443708af81b56ddd756d69bc4dbd9157c7b5`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 2 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18081 --parallel 1 --ctx-size 12288 --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-ui --log-verbosity 4
- Experiment notes: quick-stock-auto-questions-2-3, 3 architectural passes, 544 MiB free VRAM at startup.
- [Detailed stats](20261128T005520Z-llama.cpp-5c3bc375/stats.json)
- Mean throughput: 6.23 output tok/s
- pass@1: 50.0% (2 problems)
- Tuned three-pass trace on AIME question 1, 128 generated tokens, after a 16-token warm-up. On pinned llama.cpp `f5e6915`, a temporary `LD_PRELOAD` wrapper measured the wall time of synchronous `ggml_graph_compute` calls and classified the graph nodes by operation. CPU splits containing routed matmuls took 1.115 s before the first token (71% of 1.579 s TTFT) and 1.987 s after it (45% of the 4.446 s remaining request time). Other CPU graph splits took under 1 ms. The second figure covers 1,500 expert-containing CPU splits. These splits can include work alongside the routed multiplications. The remaining decode time has yet to be attributed to GPU kernels, transfers, synchronization, or host overhead. [Trace summary](profiling/tuned-cpu-splits-aime1.json)
- The tuned reference should use explicit CPU expert execution. Test the largest measured cost first by collecting expert IDs over representative tokens, estimating reuse under the available VRAM budget, and comparing a small expert cache against CPU execution. Keep the checkpoint and three-pass depth fixed and check logits on a shared token sequence.

## Quick AIME comparison

One unseeded sampled request per question and configuration at three passes, capped separately at 2,048 generated tokens. Decode rates are server-side. Question 2 hit the cap in both configurations. Questions 1 and 3 were answered correctly by both. The three-question pass@1 sanity check was 2/3 for each configuration.

| Problem | Tuned tokens | Tuned decode tok/s | Tuned E2E | Stock tokens | Stock decode tok/s | Stock E2E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,073 | 28.08 | 39.69 s | 1,106 | 6.34 | 176.87 s |
| 2 | 2,048 | 27.71 | 74.79 s | 2,048 | 6.32 | 326.27 s |
| 3 | 878 | 27.90 | 32.75 s | 1,774 | 6.23 | 286.79 s |

## 20261128T012330Z-inkling-ggml-d970385a

- Status: completed
- Source commit: `34a3508a110233843e551f4ce94836268cf3c00f`
- Engine: inkling-ggml · 34a3508a110233843e551f4ce94836268cf3c00f / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 64 tokens
- Configuration: in-process packed forward, loop experts + attention on GPU, ctx 12288, batch 512, ubatch 64, threads 8, FP16 KV
- Experiment notes: Instrumented packed libllama reference, short development run on AIME question 1.
- [Detailed stats](20261128T012330Z-inkling-ggml-d970385a/stats.json)
- Mean throughput: 17.34 output tok/s
- pass@1: 0.0% (1 problems)

## 20261128T012747Z-inkling-160b926e

- Status: completed
- Source commit: `8b976151ff9885fbeb79ae741e8e7e6dcfc1f990`
- Engine: inkling · 8b976151ff9885fbeb79ae741e8e7e6dcfc1f990 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 64 tokens
- Configuration: Transformers eager Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8
- Experiment notes: Instrumented Transformers eager baseline, short development run on AIME question 1, same cap and placement as the libllama reference.
- [Detailed stats](20261128T012747Z-inkling-160b926e/stats.json)
- Mean throughput: 4.77 output tok/s
- pass@1: 0.0% (1 problems)

## Transformers baseline and forward parity

Both engines loaded the same 16.61 GB GGUF with SHA-256 `78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae`. The GGUF stores fused gate/up and down matrices in NVFP4 for physical blocks 0–19. Blocks 20–23 use Q5_K for gate/up and Q8_0 for down. The comparison used no weight conversion to another checkpoint. Unsloth reports 97.9% top-token agreement for M and 98.0% for XL against its UD-Q8_K_XL reference over seven domains. These are token-level measurements. [Unsloth evaluation](https://unsloth.ai/docs/models/inkling-2-mini#quantization-analysis)

One AIME question, 183 prompt tokens, three core passes, unseeded sampling and a 64-token development cap. Both runs used the CPU split profiler. Each reached the cap during reasoning. Model load and warm-up are excluded.

| Runtime | Prefill | TTFT | Decode forward tok/s | E2E | CPU routed splits during decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [In-process libllama](20261128T012330Z-inkling-ggml-d970385a/stats.json) | 1.462 s | 1.558 s | 29.59 | 3.690 s | 0.998 s / 2.129 s |
| [Transformers eager](20261128T012747Z-inkling-160b926e/stats.json) | 2.097 s | 2.455 s | 5.58 | 13.406 s | 0.997 s / 11.294 s |

The measured CPU routed graphs took about 16 ms per decode step in both runs. They accounted for 8.8% of Transformers forward-decode wall time and 46.9% of libllama's. This timer excludes Torch routing, expert activations and embedding lookup outside ggml, GPU kernels, copies and synchronization. CPU expert matmuls alone cannot explain the 9.16 s difference. The custom eager code synchronizes and allocates temporary buffers per packed projection. Their individual costs have yet to be measured.

On the 23-token arithmetic prompt the in-process libllama wrapper matched the server on 12/12 next tokens with maximum absolute log-probability error 3.55e-6 over 96 scores. Using one prefill chunk initially gave a 0.265 discrepancy on a checked score. Matching the server's prefill boundaries restored numerical agreement. Independently replaying the first offloaded expert block at the next token matched all eight routed IDs and gave maximum absolute output error 4.77e-7.

Transformers matched the same 12 top tokens. Over the 96 upstream top-eight scores it differed by 0.2473 natural-log units on average, maximum 1.5826. Unconstrained greedy continuation of both engines produced the same 53 token IDs, answer 4, and natural stop. At step 11, the second-choice token rose from 23.44% to 27.00%. The single greedy example cannot establish AIME accuracy or sampled trajectory equivalence. [Upstream trace](profiling/arithmetic-forward-reference.json) · [Greedy comparison](profiling/greedy-impact.json)

### Where the probability difference enters

At step 11, block 0's query projection and normalized Q and K matched exactly. With the same captured block input, the PyTorch/ggml CPU expert block matched the reference to 4.77e-7 maximum absolute error. Feeding the same Q, K and V into eager attention exposed a precision difference. Transformers adds its learned relative-position bias and includes the attention sink in FP32. The pinned llama.cpp implementation subtracts the per-head sink from the bias and casts that additive mask to FP16 for Flash Attention. On the same Q/K/V, FP32 mask replay differed from the reference by 7.75e-5 RMS. Rounding that mask to FP16 matched every finite reference mask element and reduced the attention output difference to 1.06e-7 RMS. The actual first attention output differed by 7.87e-5 RMS.

On that decode step, 8 of 48 layer visits disagreed on at least one of eight selected experts. Replaying the step with the reference IDs and order, preserving the Transformers prefix history and local router scores, reduced mean absolute error over the eight reported log probabilities from 0.216 to 0.113 and full-vocabulary RMS logit error from 0.131 to 0.0755. Checking the instrumented reference against the ordinary server gave 2.0e-7 mean absolute log-probability error at this step. [Layer measurements and interventions](profiling/step11-routing-and-attention.json)

Applying the FP16 combined mask only in a diagnostic Transformers run, throughout prefill and all 12 teacher-forced positions, reduced mean absolute log-probability error from 0.2473 to 0.1687 and the largest absolute probability change from 3.56 to 1.50 percentage points. All 12 top tokens still matched. This establishes a material contribution from mask representation and leaves a residual difference. Reproduce with `scripts/diagnose_forward.py mask-ablation experiment_results/profiling/arithmetic-forward-reference.json` at `9dd607e`.

## Joint parity and warmed decode attribution

Source `c869002`. Both engines used the pinned Q4 GGUF and the recorded arithmetic continuation. Capturing the reference's expert IDs throughout prefill and generation covered all 1,632 token/layer visits. All four Transformers runs matched 12/12 next-token choices. The mean absolute error across the server's 96 top-eight log-probabilities was 0.2473 for eager, 0.1687 with the FP16 combined attention mask, 0.0505 with reference routes, and 0.0511 with both. The maximum probability error fell from 3.56 to 0.27 percentage points with both. Reference routing is an intervention that needs another engine's answers. It measures sensitivity to router differences and cannot serve as an independent router.

At batch size one, three repetitions of eight identical warmed decode steps averaged 177.73 ms/token for Transformers and 33.54 ms/token for libllama. With lightweight timing, Transformers spent 26.46 ms in 353 dense GPU projections, 7.54 ms in 72 GPU expert projections, 16.22 ms in 24 CPU expert projections, and 127.92 ms outside those native calls. The calls include waits for prior work. Nsight recorded 9,972 GPU kernel launches per eager token, including 6,351 elementwise kernels. GPU kernels or transfers occupied 26.4 ms of a 237.0 ms/token traced span. The trace adds overhead. libllama issued 32 CUDA graph launches per token; Nsight recorded whole graphs for that run. These results point to CPU-side dispatch of many small operations as the main eager decode bottleneck. The measurements apply to warmed decode at short context. [Timing, CUDA trace summaries, host call profile and parity](profiling/eager-decode-and-joint-parity.json)

## 20261128T015534Z-inkling-8b755e72

- Status: completed
- Source commit: `5ffea3abbc14475c6e25c73741766dd90f505eb3`
- Engine: inkling · 5ffea3abbc14475c6e25c73741766dd90f505eb3 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 64 tokens
- Configuration: Transformers eager Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs
- Experiment notes: Async packed projections and partial CUDA graph replay, AIME question 1, CPU split probe, same 64-token cap as eager.
- [Detailed stats](20261128T015534Z-inkling-8b755e72/stats.json)
- Mean throughput: 6.32 output tok/s
- pass@1: 0.0% (1 problems)

## Asynchronous packed projections and CUDA graph replay

Source `5ffea3a` on the RTX 3080. The four runs used the same GGUF, three loop passes, CPU placement, FP16 KV and arithmetic token IDs. Each repetition prefills the prompt, feeds four warm-up tokens, then times the same eight decode steps. The table reports mean forward wall time across three repetitions. Sampling and first-use capture are outside this interval.

| Execution | ms/token | Decode tok/s | Speedup over eager |
| --- | ---: | ---: | ---: |
| Eager | 179.43 | 5.57 | 1.00× |
| Reused GPU projection workspaces and CUDA stream events | 161.05 | 6.21 | 1.11× |
| PyTorch CUDA graph replay | 141.10 | 7.09 | 1.27× |
| Both | 125.52 | 7.97 | 1.43× |

The async path queues GPU packed projections with event dependencies between PyTorch and ggml. The graph path captures fixed-shape Torch submodules. Separate graph pools exhausted VRAM during development. A shared pool fit all 132 captured plans on this card, with each result copied out before the next replay. CPU experts, dynamic KV attention and multi-token prefill still execute outside these graphs. Across two prompts with a KV reset and alternating CUDA streams, all three modes reproduced all 200,058 eager logit values at each of 26 positions, including first use and replay. These checks compare each optimization to the custom eager engine.

On the first AIME question, the combined path increased forward decode from 5.58 to 7.98 tok/s. E2E fell from 13.41 s to 10.12 s and TTFT was 2.46 s eager versus 2.47 s combined. Both used unseeded sampling and reached the 64-token cap during reasoning. The CPU expert split timer recorded 0.992 s across 63 optimized decode steps, about 15.7 ms per step. [AIME stats](20261128T015534Z-inkling-8b755e72/stats.json) · [Fixed-token timings, parity and CUDA trace](profiling/async-decode-graphs.json)

Nsight counted 5,450 ordinary kernel launches and 689 CUDA graph launches per combined decode step. Of the ordinary kernels, 4,167 were elementwise. Device-wide synchronizations fell from 1,276 to one per token. The union of GPU kernels, complete graph replays and transfers occupied 26.4 ms of a 175.4 ms/token traced span. This leaves host dispatch of small operations as the main optimization target. The trace adds overhead, so use the uninstrumented table for throughput.

## 20261128T021847Z-inkling-fa186b9b

- Status: completed
- Source commit: `58f5c73368a660f02af638d35a840e1b22d08824`
- Engine: inkling · 58f5c73368a660f02af638d35a840e1b22d08824 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 64 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash
- Experiment notes: Sink-aware ggml CUDA Flash Attention on the Transformers forward. Same first AIME question, async graph mode, cap and CPU split profiler as the earlier eager-attention run.
- [Detailed stats](20261128T021847Z-inkling-fa186b9b/stats.json)
- Mean throughput: 5.89 output tok/s
- pass@1: 0.0% (1 problems)

## Flash Attention and greedy repeatability

Implementation `58f5c73`, numerical ablations `e62ae6c`. The custom forward now supports the same CUDA Flash Attention implementation as the pinned llama.cpp reference for full and sliding token attention. It retains the learned relative bias, handles each query's sink, passes FP16 KV directly and masks padded keys. The fixed-shape CUDA graphs still cover the eligible Torch submodules. Depth and message mixing are separate operations.

On the 19-token first arithmetic prefill, the first query input differed by 6.59e-8 RMS using Torch normalization. Its packed Q projection differed by 4.90e-5 RMS. An experimental kernel matching ggml's RMS reduction order eliminated both differences. With native Flash Attention too, all elements of block 0 Q, K, V and the fused attention output matched. At that point block 0 router-logit RMS error was 9.60e-5 and the layer output RMS error was 1.97e-4. Extending the experiment to sorted experts, a native router projection and native depth mixing still missed strict end-to-end parity. The executable ablations at `e62ae6c` preserve those experiments. The serving engine ships the flash adapter and the independent router.

Under the short greedy pytest on the 3080, the reference and custom forward chose the same 12 arithmetic and 32 AIME tokens. The largest full-vocabulary probability change was 3.33 percentage points on arithmetic and 3.70 on AIME. Mean total variation was 0.00566 and 0.00786 respectively. The largest absolute top-eight log-probability differences were 1.62 and 6.41. Each engine reproduced every logit after resetting the cache. The optimized custom process also reproduced every logit after restart and matched the custom eager-dispatch Flash Attention path exactly. Sampling benchmarks still use the recommended unseeded settings.

At the same short arithmetic prefix and fixed continuation, three repeats of eight steps gave 127.60 ms/token with eager attention and 122.90 ms/token with Flash Attention, both with async projections and CUDA graphs. On the unseeded 64-token AIME smoke, Flash Attention gave 7.71 forward tok/s, 2.68 s prefill and 10.87 s E2E. The prior eager-attention smoke gave 7.98 tok/s, 2.22 s and 10.12 s. Flash prefill also caps each call at the reference's 64-token microbatch size. These single sampled requests measure the complete configurations. [Flash AIME stats](20261128T021847Z-inkling-fa186b9b/stats.json) · [Prior AIME stats](20261128T015534Z-inkling-8b755e72/stats.json)

Extending AIME problem 1 to 128 greedy positions revealed a real trajectory split at token 37. After the same first 36 tokens, libllama favored ID 150914 over ID 6 at 30.19% versus 29.42%. The custom engine put them at 29.43% and 30.13%. With the reference prefix restored at every step, the two engines agreed on 127/128 argmax choices. Mean full-vocabulary total variation was 1.11% and the largest single-token probability difference was 11.81 percentage points. These runs stopped at the development cap. There is no final-answer accuracy measurement from this trace.

Pytest pins the reference prefix and marks only this specific close reversal as an expected failure. An earlier divergence, different pair of top tokens or larger margin fails the regular regression. With `--strict-llama-parity`, the reversal and the existing 2e-4 log-probability target are hard failures. The ordinary serving benchmarks continue to use sampling. [Per-ablation measurements, repeatability and extended trace](profiling/flash-attention-parity.json)

## Is llama.cpp decode slower before warm-up?

Both earlier three-question runs already discarded a capped 32-token warm-up request. To resolve the within-request effect, three greedy 65-token completions of the first AIME prompt were sent to each freshly launched server. Prompt caching was disabled and token IDs repeated exactly within each placement. The first output is sampled from prefill. Differences between the server's cumulative decode timestamps give individual decode intervals.

With tuned placement the first four decode steps averaged 44.29 ms/step on the first request, then 38.57 and 38.19 on repeats. Steps 17–64 ran at 29.30, 28.87 and 29.13 tok/s. Stock placement showed little consistent early penalty. Its first four steps averaged 151.90, 154.64 and 147.23 ms/step and the respective tails ran at 6.70, 6.69 and 6.67 tok/s. This short-context probe isolates first-use and per-request effects. The longer historical AIME runs cover different context lengths and sampled trajectories. [Raw timestamps and exact commands](profiling/llama-server-warmup.json)

The harness at `5b6828c` records discarded warm-up requests separately and excludes an additional 16 decode steps from the new per-request and pooled steady-state rates. The original decode, TTFT and E2E metrics remain available for direct historical comparisons.

## 20261128T023129Z-inkling-8d33d2a7

- Status: completed
- Source commit: `5b6828cce8b89a649218eee59d57148e635d9e4c`
- Engine: inkling · 5b6828cce8b89a649218eee59d57148e635d9e4c / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash
- Experiment notes: Three-question AIME comparison against the existing tuned and stock llama.cpp runs. Async projections, CUDA graph replay, Flash Attention, FP16 KV, unseeded sampling. One discarded 32-token warm-up, first 16 decode steps excluded from the steady-state metric.
- [Detailed stats](20261128T023129Z-inkling-8d33d2a7/stats.json)
- Mean throughput: 7.96 output tok/s
- pass@1: 66.7% (3 problems)

## Three warmed AIME requests on the custom engine

One unseeded repetition of the same first three AIME problems, three loop passes and a 2,048-token cap per problem. The custom run used Flash Attention, async packed projections and CUDA graphs. A separate 32-token warm-up took 5.39 s before the timed repetition. The table pools decode tokens and elapsed decode time across requests. The original llama.cpp runs used a discarded warm-up, the same checkpoint and sampling settings, and recorded the whole-request server decode metric. Their three-question times sum the measured request durations.

| Runtime | Generated tokens | Pooled full decode tok/s | Measured request time | Correct |
| --- | ---: | ---: | ---: | ---: |
| Custom | 4,971 | 8.06 | 10m 24s | 2/3 |
| Tuned llama.cpp | 3,999 | 27.85 | 2m 27s | 2/3 |
| Stock automatic llama.cpp | 4,928 | 6.29 | 13m 10s | 2/3 |

The custom steady window included 4,920 decode steps after discarding 16 steps per question. This changed its pooled rate from 8.0576 to 8.0600 tok/s. Per-question steady rates were 7.95, 8.05 and 8.18 tok/s. Question 2 reached the cap on all three engines. Unseeded output lengths differed on the other questions. [Custom request timings](20261128T023129Z-inkling-8d33d2a7/stats.json)

The short arithmetic test holds both prompt and continuation constant and times eight warmed forward steps. It went from 7.84 to 8.14 tok/s with Flash Attention. The single 64-token AIME smoke used unseeded sampling and timed a full request. Its forward rate went from 7.98 to 7.71 tok/s, while its end-to-end rate went from 6.32 to 5.89 tok/s. Of the 0.75 s additional request time, 0.46 s was in prefill and 0.28 s in decode. The exact cause of the single sampled decode difference is unresolved. Holding the 183-token AIME prompt and continuation fixed, eager attention took 128.48 ms/step at a maximum prefill chunk of 512 and 125.84 ms/step at 64. Flash Attention took 123.55 ms/step at 64. Mean prefill over the last two repetitions was 2.21, 2.46 and 2.47 s respectively. Chunk size explains most of the observed prefill difference on this prompt.

### Where one AIME decode step spends its time

Forward profiling used the same 183-token first question and recorded token IDs on both engines, with 16 discarded decode steps followed by eight measured steps per repetition, three repetitions and three model loop passes. The custom engine averaged 123.55 ms/step and tuned in-process libllama averaged 33.40 ms/step. Synchronous routed ggml CPU graph calls took 15.71 and 15.50 ms/step respectively. These counters include any neighboring operations inside the same CPU graph.

The component pass at `d186717` measured host wall time around named regions in the custom forward and deducted timed children from their parents. The regions sum to the separately instrumented total of 127.44 ms/step, 3.89 ms above the control. The timers preserve asynchronous execution. A region includes submission and any waiting it performs, and a GPU kernel it launches can finish later. Sampling and prefill fall outside the forward interval.

| Exclusive forward region | Calls/step | ms/step |
| --- | ---: | ---: |
| Attention Q, K, V and output projections outside separately timed regions | 192 | 24.85 |
| Short convolutions, including K/V and post-layer convolutions | 192 | 20.36 |
| CPU-placed experts, including transfers, waits and combining expert outputs | 12 | 18.97 |
| GPU-placed experts | 36 | 12.15 |
| Learned relative-position bias | 48 | 11.66 |
| Remaining attention body, including sinks, mask preparation and the Flash Attention adapter | 48 | 11.40 |
| RMSNorm module calls | 154 | 8.35 |
| Block residual and loop message mixing graphs | 216 | 7.49 |
| Remaining decoder-layer work | 48 | 4.66 |
| KV-cache update | 48 | 2.17 |
| Expert routing | 48 | 1.96 |
| Outer forward work outside measured regions | — | 1.73 |
| Remaining MoE block work | 48 | 0.82 |
| Final device synchronization | 1 | 0.62 |
| Embedding and output head | 2 | 0.25 |
| **Total** | | **127.44** |

The native routed CPU graph counter inside this component pass averaged 15.76 ms/step. The CPU expert module took 18.97 ms/step including that work. The remaining 3.21 ms includes transfers, activation, reductions, dispatch and waits. On the GPU trace, the 48 Flash Attention forward kernels plus their 48 combine kernels accumulated 0.40 ms/step. The custom engine issued 5,450 ordinary kernel launches, 689 graph launches and 1,877 async copies per step. Of the device copy records, 1,826 were device-to-device, totaling 21.70 MiB and 2.43 ms of copy activity per step. Tuned libllama issued 32 graph launches and 57 async copies per step. Whole-graph tracing hides the kernels inside each graph.

Nsight raised forward wall time to 176.91 ms/step on the custom engine and 33.74 on libllama. Recorded GPU kernels, whole graph spans and copy/memset activity covered 26.79 of 176.88 ms and 16.59 of 33.71 ms between the first and last GPU events respectively. These device spans overlap host execution and graph spans can include internal gaps. This supports testing larger GPU graphs around the attention projections and short-convolution path. A matched-token ablation is needed to measure the recoverable latency. [Matched timings, component repeats, CUDA summaries and three-question rollup](profiling/aime3-steady-decode-profile.json)

## Fuse the static short convolution during cached decode

The first pass at `e1d110b` combined the FP32 history update, four-tap convolution, residual and scale into one CUDA kernel. The tap order and separate rounding of the convolution output were chosen to match the PyTorch fallback. The Nsight trace showed 96 fused launches per token and 80 remaining static depthwise convolution launches. The first wrapper skipped K/V calls because they pass the optional dynamic input positionally. This partial run moved matched decode from 125.00 to 120.77 ms/token over six timed windows per mode. It removed 384 ordinary kernel launches per token. Commit `30841d0` fixed the positional dispatch.

The corrected path fuses all 176 static calls per token, including 80 K/V calls and 96 post-layer calls. The 16 dynamic K/V calls follow the existing path. The default remains the PyTorch control and the fused path is available with `--short-conv fused`.

AIME question 1 used the same 183-token prompt and continuation, async projections, CUDA graphs, Flash Attention and three loop passes in each run. Each mode timed six windows of eight fixed decode steps after discarding 16 steps per window. The corrected fused processes ran after the positional fix. The control and preliminary fused processes ran in alternating order, with the second pair reversing that order.

| Static convolution path | Mean ms/token | Forward tok/s | Window range, ms/token | Convolution scope, ms/token | Ordinary CUDA launches/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch fallback | 125.00 | 8.00 | 120.32–129.81 | 20.01 | 5,450 |
| Fuse post-layer calls | 120.77 | 8.28 | 115.91–128.04 | 13.75 | 5,066 |
| Fuse all static calls | 112.00 | 8.93 | 109.63–113.73 | 7.74 | 4,746 |

The corrected path reduced forward latency by 13.01 ms/token. The independently instrumented convolution scope fell by 12.27 ms/token. The new kernel took 0.31 ms/token across its 176 device launches. Graph launch and async copy counts stayed at 689 and 1,877 per token. The remaining ordinary launches include 3,735 calls to the two main generic elementwise kernels and 362 generic reductions. The data supports testing RMSNorm fusion and fusing the relative-bias/mask preparation separately from removing copies at the packed projection boundary or covering larger GPU regions with graphs.

Full GPU pytest reported 12 passes and the documented expected llama.cpp near-tie at AIME token 37. Fused decode matched the optimized PyTorch control bit for bit on logits and greedy IDs at 12 arithmetic and 37 AIME positions. This ablation measured a short fixed-token forward interval. [Raw timing windows, component timings and CUDA summaries](profiling/short-convolution-ablation.json)

## Attribute ordinary CUDA launches during fused decode

At `9082fee`, wrapped the custom forward's named components with NVTX and assigned host CUDA calls to the innermost active range on the issuing thread. The Nsight capture used whole-graph tracing during eight warmed decode steps on the fixed AIME question 1 continuation. Separate wall timing used two processes per mode and three windows per process, in the order async, async-graphs, async-graphs, async. Both modes use Flash Attention, fused static short convolution and the same 183-token prompt, three loop passes and 16 discarded decode steps before each measured window.

```sh
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=graph \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o /tmp/inkling-launch-scopes \
  uv run --locked python scripts/profile_decode.py --trace experiment_results/profiling/aime1-decode-trace.json \
  --warmup-steps 16 --execution async-graphs --attention flash --short-conv fused --nsys --launch-scopes
nsys export --type sqlite --output /tmp/inkling-launch-scopes.sqlite /tmp/inkling-launch-scopes.nsys-rep
uv run --locked python scripts/profile_decode.py --trace experiment_results/profiling/aime1-decode-trace.json \
  --warmup-steps 16 --summarize-nsys /tmp/inkling-launch-scopes.sqlite
```

The annotated capture reconciled exactly with the unannotated fused-convolution trace. Counts are per token. Nsight reports a graph replay as one submission and hides its internal kernels.

| Exclusive component | Direct kernel launches | Graph launches | Async copies |
| --- | ---: | ---: | ---: |
| RMSNorm | 924 | 0 | 0 |
| GPU experts | 864 | 72 | 216 |
| Relative-position bias | 736 | 48 | 144 |
| Attention body including sinks, mask and Flash Attention | 528 | 48 | 96 |
| Q projection and associated ops | 400 | 48 | 96 |
| K projection and associated ops | 288 | 48 | 96 |
| V projection and associated ops | 240 | 48 | 96 |
| KV cache update | 192 | 0 | 0 |
| Fused static short convolution | 176 | 0 | 0 |
| Dynamic short convolution | 160 | 16 | 32 |
| Output attention projection and gating | 96 | 96 | 192 |
| Remaining decoder-layer work | 96 | 0 | 0 |
| Model setup and loop bookkeeping | 43 | 0 | 0 |
| Outside named scopes | 3 | 0 | 1 |
| Block residual and loop message mixing | 0 | 216 | 664 |
| Router | 0 | 48 | 192 |
| CPU experts | 0 | 0 | 48 |
| Embedding and output head | 0 | 1 | 4 |
| **Total** | **4,746** | **689** | **1,877** |

The current Torch graph wrapper selects stateless, fixed-shape residual mixing, message mixing and routing modules. It excludes subtrees with packed projections. The packed engine uses its own graph replays for individual projections. Python dispatch, workspace copies and CUDA event handoffs remain between the two runtimes. Attention bias, masks and KV storage also depend on current context length. Growing KV storage must move to fixed-address buffers, with fixed shapes for each context bucket, to capture those regions together. Synchronous CPU expert work separates GPU graph segments. RMSNorm is a fixed-shape example outside the current allowlist. It issues six kernels on each of 154 calls.

With async projections enabled in both modes, enabling the existing Torch graphs reduced untraced wall time from 156.64 to 110.79 ms/token, or 29.3%, and raised forward throughput from 6.38 to 9.03 tok/s. The six-window ranges were 149.75–181.26 and 107.73–113.84 ms/token. Graph replay amortizes host submission. The next experiment would need to measure the savings from larger captures and the cost of staging inputs and outputs. Moving work into a graph preserves its GPU computation and copy dependencies. [Raw launch breakdown and timing windows](profiling/decode-launch-attribution.json)

## Fuse RMSNorm and expand GPU expert capture

At `4c38a38`, the CUDA RMSNorm replaced six launches with one for eligible FP32 width-2304 single-token tensors. It follows the locked ATen reduction order, with four accumulators per lane and the same descending block reduction. A standalone test compared 768 vectors spanning input scales from zero to 100 and found bitwise-identical outputs. The fused option preserves the existing path for other shapes and dtypes.

The optional `--graph-scope experts` captures two GPU regions per routed expert block visit. The first covers scaling and softcapped SwiGLU between the packed gate/up and down projections. The second covers output scaling, routing weights and the ordered expert sum after the down projection. The captures use the existing graph pool and leave the packed backend's two projection graphs and CPU expert path in place. The independent ablation flags are `--rms-norm fused` and `--graph-scope experts` with graph execution enabled.

The variants ran sequentially as three windows of eight fixed-token forward steps on AIME question 1 after prefill and 16 warm-up steps, with Flash Attention, fused short convolution, async packed projections and three loop passes. Capture and timing runs were separate. The matching control's launch counts came from the previous annotated trace.

| Variant | Decode ms/token | Decode tok/s | Direct CUDA launches/token | Graph replays/token | Async copies/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 114.45 | 8.74 | 4,746 | 689 | 1,877 |
| Fused RMSNorm | 105.33 | 9.49 | 3,976 | 689 | 1,877 |
| Fused RMSNorm and GPU expert captures | 98.85 | 10.12 | 3,148 | 761 | 2,129 |

RMSNorm removed 770 direct launches per token. The expert captures moved another 828 submissions into 72 graph replays per token, with 252 additional staging copies. The mean decode step fell by 15.60 ms, or 13.6%, in the combined ablation.

The pinned llama.cpp build uses CUDA graphs. Its ggml scheduler forms backend splits and the CUDA backend targets 512 ggml nodes per capture chunk by default. It allows a split to extend through fusions and concurrent regions and exposes the chunk target as `GGML_CUDA_GRAPH_CHUNK_SIZE`. The unit is a ggml operation in the scheduled graph. Actual replay sizes depend on the split, fusion and how operations lower to kernels.

A matching llama.cpp Nsight run used `--cuda-graph-trace=node` and `--backend ggml`. Grouping kernel activities by the CUDA correlation ID of each `cudaGraphLaunch` accounted for all 56,528 CUDA kernels in the eight captured steps. There were 32 graph replays per token. Each replay recorded 15–338 kernel activities, with a median of 287 and a mean of 220.81. We can follow the same approach by capturing contiguous GPU regions between backend boundaries. Widening the packed projection and Torch stages requires stable device buffers and fewer handoffs. [Raw timing windows, CUDA traces and graph-size histogram](profiling/rms-norm-expert-cuda-graphs.json)

The CUDA smoke test passed. The full GPU pytest run reported 12 passes and the existing expected llama.cpp near-tie failure at AIME token 37. The combined ablation matched the control bit for bit across full-vocabulary logits and greedy token IDs at 12 arithmetic and 37 AIME positions, including repeated requests after cache reset.

## Remaining decode gap after RMSNorm fusion and expert graphs

Source `f46687d`. Each untraced value is the mean of three windows of eight forward steps on the same AIME question 1 continuation after 16 discarded steps. The 183-token prompt, pinned Q4 checkpoint, three loop passes, FP16 KV and expert placement were held fixed. The custom engine enabled all the current decode optimizations. The separate CPU graph probe measures synchronous ggml graph calls containing routed expert matmuls. Host module timers and Nsight captures ran separately.

| Engine or graph setting | Forward ms/token | Routed CPU graph ms/token | CUDA graph replays/token |
| --- | ---: | ---: | ---: |
| Custom, all decode optimizations | 100.62 | 16.15 | 761 |
| Tuned llama.cpp, default 512 ggml nodes per chunk | 33.25 | 15.59 | 32 |
| Tuned llama.cpp, target 32 ggml nodes per chunk | 33.83 | 15.46 | 374 |
| Tuned llama.cpp, CUDA graphs disabled | 39.76 | 15.78 | 0 |

The matched wall gap was 67.37 ms/token. The measured CPU expert difference accounted for 0.56 ms/token. Splitting llama.cpp into much smaller graphs added 0.57 ms/token in this run. Disabling CUDA graphs added 6.51 ms/token and left a 60.86 ms/token cross-engine gap. The ablation uses the pinned native backend's `GGML_CUDA_GRAPH_CHUNK_SIZE=32` and `GGML_CUDA_DISABLE_GRAPHS=1` controls.

The custom component timing pass averaged 103.75 ms/token. Attention projections took 24.93 ms, learned relative-position bias 11.63, remaining attention work 11.37 and KV updates 2.23, totaling 50.16 ms/token across those four scopes. CPU expert calls including transfers and combining took 19.14 ms, short convolutions 7.68, residual and message mixing 7.25, and GPU experts 6.61. The Flash Attention kernels and their combine kernels accumulated 0.41 ms/token in the separate CUDA trace. Named host scopes charge submission and waits to the issuing component and exclude separately timed children.

The four attention scopes generated 2,480 of the 3,148 direct launches. The 761 graph launches consist of 425 packed projections and 336 Torch graph replays. The packed projection bridge uses 922 device-to-device copies per token for inputs, optional expert IDs and outputs. Torch graph staging accounts for another 1,108. In total the scoped trace recorded 2,129 async copy calls versus 57 for tuned llama.cpp. The data movement itself occupies only a few milliseconds in the custom trace. The work is interleaved with Python/ATen dispatch, stream events and graph submission. The native scheduler retains buffers across adjacent ops and submits them from one backend path. The graph-chunk experiment isolates some of the submission cost inside llama.cpp. The full difference also covers the two engines' native kernel paths, fusions and buffer management. [Raw timing windows and CUDA counters](profiling/remaining-decode-gap.json)

The graph-disabled llama.cpp trace verified zero graph replays and 7,066 direct kernel launches per token. It showed 200 GPU-to-GPU copies that the whole-graph trace hides inside the baseline's replays. This contrasts with 2,078 GPU-to-GPU copies visible outside graphs in the custom trace. The native engine still processed tokens in 39.76 ms without replay, despite issuing more individual launches than the custom engine's 3,148 direct calls. This points to how the engines prepare and submit GPU work as a larger difference than graph launch counts alone.

## Audit of attention projection and MoE fusion

At `fa8d889`, the pinned GGUF stores Q, K, V, learned relative-bias input projection and attention output gate as Q8_0 in all 24 physical layers. The sink projection has BF16 weights. With three passes, there are 20 visits to sliding-window layers with a common Q/K/V source, 20 sliding-window visits with distinct loop-message sources and eight full-attention visits with distinct normalized sources. Packing the Q8_0 rows for Q, relative bias and gate is applicable to all 48 visits. Adding K/V rows to the same projection is applicable to the first 20. This would replace 240 packed calls with 104 for those five projections, before measuring latency or parity. The custom engine and pinned llama.cpp issue separate Q/K/V projections today.

All 12 GPU-resident expert layers have NVFP4 gate/up and down weights with separate FP32 per-expert scales. The file has 20 NVFP4 expert layers overall and four CPU-placed layers with Q5_K gate/up and Q8_0 down. Gate/up already shares one packed routed projection and down uses another. The saved llama.cpp node trace has 576 NVFP4 matvec kernel activities and 384 top-k routing kernels over eight steps, or 72 matvecs and 48 routers per token. The custom path uses the same ggml packed backend for both expert projections and brackets them with separate Torch graphs for softcapped SwiGLU and output reduction.

The current vLLM and SGLang Inkling2 implementations merge compatible attention projections into a wider projection and use model-specific CUDA paths for quantized MoE. The upstream implementations are references for layout and staging. The pinned GGUF holds a mixture of exact formats, and this comparison holds activation precision and the SiTU and routing math fixed. [vLLM packed attention](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/inkling2/nvidia/attention.py) · [vLLM MoE](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/inkling2/nvidia/moe.py) · [SGLang packed attention](https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/inkling_common/inkling2_attn.py) · [SGLang MoE](https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/inkling_common/inkling2_moe.py)

## Packed projections, fixed FP16 KV and native GPU experts

Source `7c75042`. The same pinned Q4 checkpoint and tuned expert placement were used throughout. Each run prefills the 183-token AIME question 1, consumes 16 discarded continuation tokens and times eight one-token forwards. The table averages three windows per mode. Flash Attention, fused static short convolutions and fused RMSNorm are enabled throughout on the custom engine. The `torch` control also uses the previous expert CUDA graphs. The optimized paths are cumulative ablations of that control.

| Path | Forward ms/token | Forward steps/s |
| --- | ---: | ---: |
| Previous custom engine | 98.84 | 10.12 |
| Pack Q8_0 attention projections | 91.04 | 10.98 |
| Share Torch buffers with Q8_0 matvecs | 88.49 | 11.30 |
| Fixed FP16 KV and fused attention preparation | 83.73 | 11.94 |
| Native GPU experts | 77.43 | 12.91 |
| Tuned llama.cpp | 33.44 | 29.90 |

Packing puts Q, relative bias and output-gate rows together in all 48 visits and adds K/V in the 20 visits with one common input. The grouped weights are loaded from unchanged GGUF rows into one device allocation per physical layer, with views for the original projections. The original rows stay mmap-backed on the host. The shared Q8_0 path binds device tensors to ggml descriptors and orders their use via stream events. The attention stage writes and casts K/V in place, presents a chronological sliding-window view and prepares the padded mask and sink subtraction in one kernel. Full-attention buffers grow between capacities. Clipping continues through the existing Torch path. The GPU MoE stage keeps the two ggml NVFP4 matvecs, fuses SiTU and per-expert gate/up scaling, and combines down scales and routing weights with the existing ordered sum. Synchronization between the Torch and ggml streams still orders these operations.

Use `--execution async-graphs --short-conv fused --rms-norm fused --graph-scope experts --decode-path native-moe` for the optimized engine. This experiment measures one-token forward throughput with warmed state.

| Time per measured forward | Optimized custom | Tuned llama.cpp |
| --- | ---: | ---: |
| Forward wall, without Nsight | 77.43 ms | 33.44 ms |
| Routed CPU graph compute, without Nsight | 15.56 ms | 15.48 ms |
| Forward wall, with Nsight | 110.40 ms | 34.61 ms |
| Host CUDA API calls excluding explicit synchronization, with Nsight | 25.79 ms | 2.14 ms |
| Host explicit CUDA synchronization, with Nsight | 0.80 ms | 16.38 ms |
| GPU kernels, graph spans and copies, union with Nsight | 19.38 ms | 17.50 ms |

Nsight records whole graph intervals, which can contain internal gaps. Host synchronization can overlap GPU activity. These are views of the same timeline and cannot be added to reconstruct wall time. The custom trace recorded 2,852 direct launches, 329 graph replays and 1,037 async copies per token, down from 3,148, 761 and 2,129 in the previous trace. Tuned llama.cpp recorded 32 graph replays and 57 async copy calls outside graphs. The custom CPU component profile places 30.49 ms inside the attention body excluding KV writes and separately timed convolutions. CPU expert calls took 18.76 ms including transfers and surrounding work, short convolutions 7.68 ms, residual and message mixing 7.32 ms, and GPU expert calls 2.53 ms. The remaining wall gap is 43.99 ms per forward. The comparable CPU expert compute and GPU activity durations and the scattered submission timeline point to host orchestration and between-stage dependencies.

The trace uses Nsight CUDA and NVTX capture, whole-graph tracing, `--nsys --forward-ranges` on both engines, and `--launch-scopes` on custom. The probe enables NVTX with `INKLING_TRACE_CPU_SPLITS=1`. The PNG shows the fifth matched forward. The Perfetto export contains all eight paired forwards, with starts aligned pairwise and all intra-forward durations preserved. [Timeline PNG](profiling/optimized-forward/decode-timeline.png) · [Perfetto trace](profiling/optimized-forward/decode-perfetto.json.gz) · [Timing and profiling details](profiling/optimized-forward/stats.json)

The complete GPU parity suite reported 13 passes and the existing expected failure for the llama.cpp near-tie at AIME token 37. The optimized custom path was bitwise identical to its custom control on all logits and greedy IDs at 12 arithmetic and 37 AIME positions. The standalone KV regression covered prefill, allocation growth, the 1,024-token sliding-window boundary and a return to multi-token updates. The CUDA smoke test passed.

## Default decode preset and replacement parity prompt

The CLI, custom benchmark adapter and unqualified Transformers runtime now select the native decode preset. An explicit execution mode keeps the earlier ablation settings unless flags override them. The parity suite exercises the default without optimization flags and uses an explicit eager control. AIME problem 5 replaces problem 1 in the parity fixture. The engines agreed on all 37 greedy tokens, with minimum top-two probability margins of 4.27 percentage points for llama.cpp and 6.98 for custom. The fixture retains the same probability tolerances and checks for a two-point minimum margin. AIME problem 1 remains the profiling workload. The CUDA KV boundary test runs in its own process so it releases VRAM before the full-checkpoint tests.

The optimized trace was reanalyzed by finding the longest interval between successive routed CPU graph calls for each forward. On this checkpoint and placement, it brackets the GPU-resident loop core. The interval includes the nearby work outside those two CPU graph markers. Figures below average the eight existing traced forwards.

| Between the CPU expert sections | Optimized custom | Tuned llama.cpp |
| --- | ---: | ---: |
| Traced span | 70.39 ms | 14.61 ms |
| Recorded GPU activity within the span | 16.06 ms | 14.34 ms |
| Direct kernel submissions | 2,246 | 0 |
| CUDA graph submissions | 280 | 20 |
| Async CUDA copies submitted | 844 | 4 |

The zero direct submissions for llama.cpp reflect whole-graph tracing. The kernels inside each replay still execute. In the custom engine each visit through the core returns to the Transformers loop for the next operation. ggml launches on a separate stream with CUDA event handoffs. Fixed-shape PyTorch graph modules still stage their inputs and clone outputs for repeated physical layers. The in-place KV write removed concatenation during decode, while full-attention buffers can grow and sliding-window views change offsets. A single capture of the existing forward would encounter synchronous CPU expert work and changing host-side cache metadata. A larger replay can target the GPU-resident interval once the planner uses persistent buffers, position updates and stream dependencies valid across replay. [Aligned timeline](profiling/optimized-forward/decode-timeline.png)

The updated GPU suite passed all 15 tests. The default preserved all 49 tested full-vocabulary logit rows bit for bit against the custom Torch control. The benchmark parser resolved the full native preset by default and retained explicit eager and attention-only ablation settings.

## One CUDA graph for the first GPU loop pass

Source `61a2a13`. Both custom modes used the pinned GGUF, the same expert placement, Flash Attention, fused short convolution and RMSNorm, and native GPU experts. Each of three windows prefills the 183-token AIME 2026 problem 1 prompt, discards 16 forced decode steps, and times eight more one-token forwards. The tuned llama.cpp result comes from the previous experiment with the same input, continuation and placement.

| Mode | Forward ms/token | Forwards/s | Routed CPU compute ms/token |
| --- | ---: | ---: | ---: |
| Default custom | 77.46 | 12.91 | 15.68 |
| First-loop graph | 66.81 | 14.97 | 15.44 |
| Tuned llama.cpp | 33.44 | 29.90 | 15.48 |

`--graph-scope first-loop` captures layers 6–17 on their first visit. The graph uses the current device position to write FP16 keys and values and construct the padded Flash Attention mask. Fused convolutions update the request's existing FP32 histories. CUDA rejected the nested executable graph launch from ggml's normal BF16 sink projection. Capture now calls the same ggml BF16 matvec kernel directly and records CUDA event dependencies between the native and Torch streams. The regular Transformers schedule consumes the graph's layer outputs and handles the two message-conditioned passes. [CUDA cross-stream capture](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/04-special-topics/cuda-graphs.html#cross-stream-dependencies-and-events)

The graph replayed on all 24 measured forwards and reduced mean forward latency by 13.8%. It captures per request after two ordinary decode steps and returns to the regular path at query position 256. The forward containing capture took 84.58–91.85 ms and was in the discarded warm-up. These timings measure forward throughput on a short fixed continuation. The opt-in mode still requires a longer-context graph before it can cover most of a full AIME generation.

The Nsight captures use the same eight measured tokens. The table describes the longest interval between consecutive CPU expert graph calls in each forward. It covers the GPU-resident loop passes and nearby host work. Whole-graph spans can include internal gaps.

| Between the CPU expert sections | Default custom | First-loop graph | Tuned llama.cpp |
| --- | ---: | ---: | ---: |
| Traced span | 70.36 ms | 51.30 ms | 14.61 ms |
| GPU activity union | 15.99 ms | 15.52 ms | 14.34 ms |
| Direct kernel submissions | 2,246 | 1,554 | 0 |
| CUDA graph submissions | 280 | 229 | 20 |
| Async CUDA copy submissions | 844 | 691 | 4 |
| Longest device graph span | 0.04 ms | 3.14 ms | 1.06 ms |

The first custom pass now has a single 3.14 ms device graph span. Nsight records 692 fewer direct kernel submissions per token in the loop interval. The device activity union changed by 0.47 ms while the traced interval shrank by 19.06 ms. The timeline shows separated GPU submissions throughout the two later passes. llama.cpp submits its 20 graphs in succession and keeps the GPU active for almost the entire interval. [Timeline PNG](profiling/first-loop-graph/decode-timeline.png) · [Perfetto trace](profiling/first-loop-graph/decode-perfetto.json.gz) · [Per-repetition timings and trace statistics](profiling/first-loop-graph/stats.json)

The first-loop graph preserved all full-vocabulary logits at 12 arithmetic positions, 37 AIME problem 5 positions, and eight forced positions around the 256-key transition. The test also matched bitwise hashes of each captured layer's FP16 keys/values, FP32 convolution history and KV length at all eight boundary positions. It verifies graph use at positions 253–255 and fallback at positions 256–258. The native CUDA smoke test passed.

## One CUDA graph for all three GPU loop passes

Source `a5ff307`. `--graph-scope all-loops` records all 36 visits to GPU layers 6–17 in one graph, including the previous-pass message reads and message gates. The graph writes each pass's own FP16 KV and FP32 convolution state. The Transformers scheduler consumes the recorded layer outputs and runs the surrounding layers. Checkpoint, cache precision, expert placement, and loop depth match the first-pass experiment.

The first-pass and all-pass runs each repeated the same 183-token AIME problem 1 prompt three times. Each repetition discarded 16 forced continuation steps and timed eight more one-token forwards. The default and tuned llama.cpp references are from the previous matched experiment at `5346fcb`.

| Mode | Forward ms/token | Forwards/s | Routed CPU compute ms/token |
| --- | ---: | ---: | ---: |
| Default custom | 77.46 | 12.91 | 15.68 |
| First-loop graph, repeated | 65.45 | 15.28 | 15.49 |
| All-loop graph | 46.48 | 21.52 | 15.45 |
| Tuned llama.cpp | 33.44 | 29.90 | 15.48 |

One replay of all three passes cut latency 29.0% versus the first-pass graph and 40.0% versus the default. The graph covered all 24 measured forwards. It captures per request after two ordinary decode steps and uses the 256-key attention bucket. The forward containing capture took 125.01–148.69 ms during the discarded warm-up.

| Traced CUDA activity per forward | First-loop graph | All-loop graph | Tuned llama.cpp |
| --- | ---: | ---: | ---: |
| Interval between CPU expert sections | 51.30 ms | 16.44 ms | 14.61 ms |
| GPU activity union in that interval | 15.52 ms | 14.75 ms | 14.34 ms |
| Longest graph span in the interval | 3.14 ms | 14.52 ms | 1.06 ms |
| Direct kernel submissions in the interval | 1,554 | 50 | 0 |
| CUDA graph submissions in the interval | 229 | 5 | 20 |
| Wall time before and after that interval | 39.77 ms | 40.68 ms | 20.01 ms |

The GPU loop is within 1.83 ms of llama.cpp under Nsight. The surrounding layers account for 20.68 ms of the 22.51 ms traced wall-time gap. In the separate untraced runs, routed CPU graph compute stays near 15.5 ms, and the overall gap is 13.03 ms. The new trace attributes 460 of 656 direct launches in the full forward to the attention bodies outside the replay. Capturing the GPU attention and routing leading up to each CPU expert call is the next target supported by this profile. [Timeline PNG](profiling/all-loops-graph/decode-timeline.png) · [Perfetto trace](profiling/all-loops-graph/decode-perfetto.json.gz) · [Timings and trace statistics](profiling/all-loops-graph/stats.json)

The long CUDA API span overlapping the all-pass replay belongs to a 64-byte device-to-host copy in the first following CPU expert call. CUPTI correlates an average 12.44 ms host call with 1.24 µs of device copy activity. The CPU call is waiting for the queued GPU work.

Both graph scopes matched the default bit for bit on 57 full-vocabulary logit rows. They also matched FP16 KV, FP32 convolution history, and cache lengths for all 36 loop visits at eight positions around the 256-token boundary.

## CUDA graphs for attention in the CPU-expert layers

Source `db38909`. `--graph-scope all-loops-attention` adds one CUDA graph per attention block in layers 0–5 and 18–23. The graphs include packed projections, key/value short convolution, positional bias, FP16 KV writes, Flash Attention and the gated output projection. Attention inputs and position are staged for replay. Residuals, routing and CPU expert computation follow the existing schedule. The 36 GPU loop visits continue to use one graph.

Both custom modes used the pinned checkpoint and identical AIME problem 1 inputs and expert placement. Each of three windows prefills 183 tokens, discards 16 forced decode forwards and times eight more single-token forwards. The tuned llama.cpp wall time is reused from the earlier matched run.

| Mode | Forward ms/token | Forwards/s | Routed CPU compute ms/token |
| --- | ---: | ---: | ---: |
| All-loop graph, repeated | 46.93 | 21.31 | 15.34 |
| All-loop plus outer attention graphs | 38.11 | 26.24 | 15.55 |
| Tuned llama.cpp | 33.44 | 29.90 | 15.48 |

Outer attention capture cut warmed latency by 18.8%. All 12 attention graphs replayed on each measured forward. The forward containing capture took 139.61–161.97 ms, compared with 128.36–151.98 ms for the all-loop graph alone. Capture occurs per request after two ordinary forwards and falls back at query position 256.

| Nsight submissions per forward | All-loop graph | With outer attention graphs | Tuned llama.cpp |
| --- | ---: | ---: | ---: |
| Direct kernel launches in attention scope | 460 | 0 | 0 |
| Direct kernel launches, whole forward | 656 | 124 | 0 |
| CUDA graph launches, whole forward | 54 | 50 | 32 |
| Async copy calls, whole forward | 212 | 208 | 57 |
| Traced wall time | 57.12 ms | 43.07 ms | 34.61 ms |

The attention call now stages its inputs and submits the replay. The graph contains the previous dynamic convolution and KV-update launches as well. The remaining 124 direct kernel submissions are outside these attention blocks, including model setup, RMSNorm and the convolutions after attention and MoE. The separate untraced comparison is 4.66 ms per forward behind tuned llama.cpp. [Timeline PNG](profiling/outer-attention-graphs/decode-timeline.png) · [Perfetto trace](profiling/outer-attention-graphs/decode-perfetto.json.gz) · [Timings and launch counts](profiling/outer-attention-graphs/stats.json)

Parity matched all 57 full-vocabulary logit rows bit for bit. FP16 KV, FP32 convolution history and cache lengths matched for all 48 cache entries at eight positions around the cutoff. The outer graphs replayed at positions 253–255 and regular attention handled positions 256–258.

## CUDA graph replay across context lengths

Sources `d1e383f`, `1be1c98` and `de109bb`. The first prototype recorded a single 256-key Flash Attention shape and stopped replaying when the KV view outgrew it. The new path captures each ordinary 256-key Flash Attention bucket as needed. The first forward at a new shape uses regular execution to grow KV storage and initialize ggml scratch. The next forward captures the new graph. The outer attention graphs track their shape independently, so a full-attention bucket change after the sliding window is saturated only recaptures the affected outer graphs. vLLM's Flash Attention backend passes used sequence lengths and page tables as inputs to its kernel. This experiment keeps the existing ggml kernels and their padded shapes. [vLLM Flash Attention backend](https://docs.vllm.ai/en/stable/api/vllm/v1/attention/backends/flash_attn/)

After the 1,024-token sliding window wraps, the native write uses the position modulo the window. A graph kernel copies the live KV into fixed-address buffers in chronological order. This preserves the key order and FP16 values used by ordinary attention. Bitwise parity covered 65 full-model logit positions. It also covered all 48 cache entries at eight positions around each of the transitions at 256 and 1,024. The graphs resumed at positions 257 and 1,025. A separate synthetic CUDA graph test compared full and sliding KV through position 12,287.

The first short rerun ran out of VRAM during an outer attention capture. PyTorch had allocated 286 MiB in graph-private pools at the point of failure. The outer attention captures now share one scratch pool and copy each result inside its graph into a separate persistent output buffer. These graphs replay serially. The short rerun completed at 38.35 ms per forward, compared with 38.11 ms in the prior short-context experiment. [PyTorch graph memory management](https://docs.pytorch.org/docs/main/notes/cuda.html#sharing-memory-across-captures)

At the largest shape, the full model initially ran out of VRAM while replacing the full KV buffers and then during loop capture. KV growth now releases the old key storage before allocating new values. The loop and outer attention graphs also share intermediate scratch. After a short arithmetic prefill, a synthetic check repeated the prefill KV to a logical length of 12,283 and kept the convolution histories from prefill. All five full-model forwards through query position 12,287 matched the regular path bit for bit, including logits and all 48 cache entries. The last three forwards each replayed the loop and 12 attention graphs. This check exercised the largest decode bucket using synthetic KV. The full GPU suite passed 18 tests at `1be1c98`. The final memory layout at `de109bb` passed the focused KV test and the full-model boundary parity cases.

The long-context microbenchmark pads AIME 2026 problem 1 to 1,273 prompt tokens with repeated ordinary text tokens. Both paths consume the same forced continuation, cross position 1,280 during 16 discarded decode steps, and time positions 1,289–1,296. Each mode repeats this window three times.

| 1,273-token prompt | Forward ms/token | Forwards/s | Routed CPU compute ms/token |
| --- | ---: | ---: | ---: |
| Default native path | 80.17 | 12.47 | 15.68 |
| All-loop and outer attention graphs | 38.35 | 26.08 | 15.50 |

The extended graph reduced warmed latency by 52.2%. Each timed token used one loop replay and all 12 surrounding attention replays. The most recent capture step in each discarded warm-up took 125.73–126.28 ms, including the rest of that forward. [Per-repetition timings and parity counts](profiling/decode-context-buckets/stats.json)

## Default growing-context graphs and remaining decode gap

Source `dd1e3b7`. The single-turn benchmark now selects `inkling` by default. The custom CLI and benchmark resolve to `all-loops-attention`, and `--graph-scope experts` selects the earlier native preset. The capped smoke run used the implicit defaults and recorded 25.94 steady decode tokens/s. [Smoke result](20261128T082308Z-inkling-1352ccde/stats.json)

The fresh default timing uses the 183-token AIME 2026 problem 1 prompt and the matched forced continuation. It discards 16 decode steps and measures the next eight in each of three windows. The tuned llama.cpp run and trace are reused on the same tokens and placement. The GPU-loop interval is the longest gap between consecutive CPU expert NVTX ranges. The before and after intervals include CPU expert compute and the GPU and host work around it.

| Measurement per forward | Custom default | Tuned llama.cpp |
| --- | ---: | ---: |
| Warmed wall time without Nsight | 38.09 ms | 33.44 ms |
| Routed CPU graph compute without Nsight | 15.52 ms | 15.48 ms |
| Nsight interval before the GPU loop | 14.08 ms | 8.65 ms |
| Nsight GPU-loop interval | 14.68 ms | 14.61 ms |
| Nsight interval after the GPU loop | 15.50 ms | 11.35 ms |
| Direct CUDA kernel submissions | 124 | 0 |
| CUDA graph submissions | 50 | 32 |
| Async copy calls | 208 | 57 |

The warmed wall gap is 4.65 ms. The traced GPU loop differs by 0.07 ms, and 9.57 ms of the traced gap falls in the surrounding layers. Nsight adds host overhead, so its phase differences localize the gap on this trace. The custom path spends 36 graph submissions and 124 copy calls on the separate residual and router scopes. The CPU expert adapters issue 48 additional copy calls. The device copy durations sum to 0.23 ms for custom and 0.13 ms for llama.cpp. The next decode experiment is one GPU segment between each pair of CPU expert calls, combining the previous post-expert convolution and residual work with the next attention, normalization and router. The CPU expert kernels and ordered accumulation remain the parity control. [Per-window timings and submission counts](profiling/default-decode-gap/stats.json)

Prefill on the same prompt averaged 2.47 s for custom and 1.53 s for tuned llama.cpp. Routed CPU compute during prefill averaged 1.06 s and 1.08 s respectively. The decode graph measurements exclude prefill.

## 20261128T082308Z-inkling-1352ccde

- Status: completed
- Source commit: `dd1e3b756ed5e99676c85eeaa97839a3a9fad0a7`
- Engine: inkling · dd1e3b756ed5e99676c85eeaa97839a3a9fad0a7 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 1 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 12 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention
- Experiment notes: End-to-end smoke check of the default growing-context graph preset
- [Detailed stats](20261128T082308Z-inkling-1352ccde/stats.json)
- Mean throughput: 4.02 output tok/s
- pass@1: 0.0% (1 problems)

## Feasibility study: dynamic expert caching, DSpark speculative decoding, and long-context KV

Source `444d0ae` on the RTX 3080 (PCIe 4.0 x16 measured at 19.14 GB/s for 4 MiB, 23.89 GB/s for 32 MiB, and 25.26 GB/s for 256 MiB pinned H2D). Non-expert GPU weights total 1,266 MiB (`797` MiB block weights + `469` MiB `output.weight`); individual experts are 4.272 MiB in NVFP4 (`blk.0–19`) and 6.169 MiB in Q5_K/Q8_0 (`blk.20–23`).

### Multi-token verification scaling and `Q8_0` KV cache

On pinned in-process `libllama` (`f5e6915`, 12 looped blocks on GPU, 12 outer blocks on CPU, FP16 KV) with `libcpu_splits.so`, single verification forwards of $N$ consecutive AIME problem 1 tokens scale sublinearly on CPU experts due to token-to-token routing overlap, while CPU experts grow from 45% to 64% of step latency:

| Verification batch $N$ | Ctx ~153 total (CPU / non-CPU) | Ctx ~8,200 total (CPU / non-CPU) | Raw tok/s (8K) |
| ---: | ---: | ---: | ---: |
| 1 | 33.01 ms (15.25 / 17.76) | 33.78 ms (15.18 / 18.60) | 29.61 |
| 4 | 70.84 ms (42.13 / 28.71) | 72.25 ms (39.70 / 32.56) | 55.36 |
| 6 | 90.23 ms (56.93 / 33.30) | 95.65 ms (57.10 / 38.55) | 62.73 |
| 8 | 108.15 ms (69.32 / 38.83) | 110.94 ms (66.09 / 44.86) | 72.11 |
| 16 | 160.28 ms (110.97 / 49.30) | 169.05 ms (108.40 / 60.65) | 94.65 |

In `llama-server` (`12loop`, `ctx=12288`, greedy 200 tokens), switching KV from `f16` (584.0 MiB) to `q8_0` (310.3 MiB, 17.0 MiB per 1K full-attention tokens + 106.25 MiB fixed SWA) changed decode speed from 29.78 to 29.76 tok/s at 168 prompt tokens (-0.07%) and from 29.29 to 28.90 tok/s at 4,988 prompt tokens (-1.3%). Long-context `llama-server` probes also exposed compute scratch growth from 172 MiB at 12K to 816 MiB at 64K, 1,608 MiB at 128K, and 3,192 MiB at 256K from materializing full-context attention masks despite `rel_extent = 1024`.

### DSpark speculative decoding in `llama.cpp` PR `#32218`

Pinned `b12651` lacks Inkling-2-Mini's DSpark variant (`markov_ctx_mix` / `5120×768` `joint_proj.weight`). Building PR `#32218` (`9f57b44`) in `/tmp/llama-dspark` with `Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file` (`480.55 MiB`, trained block size 8, no confidence head) on AIME problem 1 (`q8_0` KV) exceeded 12-loop VRAM by ~300 MiB and ran on `11loop`, `8loop@64K`, and `allcpu@64K`:

| Configuration (`--spec-draft-p-min 0`) | Decode tok/s | Accept rate | Mean tok/step |
| --- | ---: | ---: | ---: |
| `nodraft_12loop` (`12K`, greedy) | 28.96 | — | 1.00 |
| `dspark_11loop_n3` (`12K`, greedy) | 35.39 | 61.3% | 2.80 |
| `dspark_11loop_n5` (`12K`, greedy / `temp=1.0`) | 31.92 / 29.95 | 47.8% / 47.2% | 3.33 / 3.33 |
| `dspark_11loop_n7` (`12K`, greedy / `temp=1.0`) | 29.48 / 28.45 | 38.5% / 41.0% | 3.61 / 3.75 |
| `nodraft_8loop_64k` → `dspark_8loop_64k_n5` | 21.07 → 24.95 | 47.5% | 3.33 |
| `nodraft_allcpu_64k` → `dspark_allcpu_64k_n5` / `n7` | 13.77 → 16.40 / 15.73 | 54.0% / 48.5% | 3.57 / 4.29 |

Longer draft blocks (`n_max=5, 7`) land more tokens per step but lose wall-clock speed in `llama.cpp` because static CPU outer-expert compute grows faster than accepted tokens.

### Non-AIME expert routing skew, dynamic caches, and linear predictors

Collected 2,692 tokens across four non-AIME prompts (math, C++, algebra, held-out Raft debugging) and evaluated on the held-out fourth sequence (675 tokens):

- **Skew and locality**: The top 50% of experts carry 87.9% (`blk.0–5`), 93.8% (`blk.6–17`), and 96.7% (`blk.18–23`) of activations. Previous-token top-8 overlap is 40.1% (outer) and 45.5% (looped); same-token loop overlap is 62.3% (`Pass1→Pass2`) and 52.6% (`Pass2→Pass3`). At $N=8$, consecutive windows touch only 31.0/128 unique outer experts (vs 51.6 uniform) and 41.1/128 looped experts across all three passes.
- **Global dynamic expert cache**: At $N=1$, a global LRU across all 24 layers reached 86.9% hit rate at 4.0 GiB (est. 7.47 ms/tok CPU misses), 90.8% at 5.0 GiB (5.26 ms/tok), and 94.8% at 6.41 GiB (2.98 ms/tok vs 15.52 ms/tok layer-level). At $N=8$, plain LRU thrashed below 5 GiB, whereas an anti-thrash decaying-LFU weighted by visits/MiB (decay 0.92, 1.15× hysteresis) achieved 76.2% unique hits at 4.0 GiB (49.9 ms CPU / 140 MiB PCIe), 83.5% at 5.0 GiB (34.7 ms / 160 MiB), and 90.5% at 6.41 GiB (20.1 ms / 186 MiB — 7.8 ms at 25 GB/s).
- **Linear probes (`2304 → 128`, trained on 2,017 tokens)**: Adjacent probes reached R@8 / R@16 of 66.8% / 82.7% on `blk.4→5` and 74.2% / 89.9% on `blk.22→23`. Tapping `Pass2_end` to prefetch only the top 4 or 8 uncached `blk.18–23` experts during the idle GPU loop window lifted 4.0 GiB cache coverage on `blk.18–23` from 81.5% to 88.3% (133 MiB / 5.6 ms DMA) and 91.0% (266 MiB / 11.1 ms DMA). [Full measurements and simulation tables](profiling/expert-cache-dspark-feasibility.json)

## DSpark speculative decoding in the custom engine

Implemented Inkling-2-Mini's 3-layer DSpark (DFlash + rank-256 Markov RNN head) speculative drafter (`dspark-Inkling-2-Mini-Q8_0-mainline.gguf`, SHA-256 `3da00cf7...`) with batched `N=1..8` CUDA verification kernels, CUDA graph capture/replay, non-mirrored SWA ring buffers, exact KV + 192 short-conv state rollback, and lossless rejection sampling. Packing `markov_w2` to ggml `Q8_0` at load time reduced VRAM by 45.8 MiB (582.7 MiB free after init on all 12 looped blocks + FP16 KV) and lowered `markov_w2` GEMV latency to `0.096 ms`.

Single-step profiling on AIME 2026 problem 1 (20 warmed steps after 5 warm-ups):

| Mode (`N` verify tokens) | Total step (greedy / `temp=1.0`) | Drafter (Markov head) | Target verify (CPU experts / GPU+host) | Effective tok/s (greedy / `temp=1.0`) |
| --- | ---: | ---: | ---: | ---: |
| AR (`N=1`) | 36.57 ms | — | 36.57 ms (15.25 / 21.32) | 27.34 |
| `spec_draft=2` (`N=3`) | 73.12 / 75.28 ms | 4.27 ms (0.83) | 66.39 ms (34.49 / 31.90) | 33.34 / 30.72 |
| `spec_draft=3` (`N=4`) | 82.08 / 82.38 ms | 4.50 ms (1.16) | 74.97 ms (41.46 / 33.50) | 32.74 / 31.10 |
| `spec_draft=5` (`N=6`) | 103.91 / 107.33 ms | 5.21 ms (1.84) | 95.88 ms (57.34 / 38.54) | 30.08 / 23.88 |
| `spec_draft=7` (`N=8`) | 120.64 / 119.73 ms | 6.07 ms (2.59) | 111.52 ms (68.90 / 42.62) | 24.87 / 19.84 |

Three-prompt AIME 2026 comparison (1 unseeded rep, `temp=1.0`, FP16 KV, 2,048-token cap, 12 looped blocks on GPU):

| Runtime | Generated tokens | Pooled full decode | Pooled steady decode | Wall time | Correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuned `llama.cpp` 12-loop (AR) | 3,999 | 27.85 tok/s | — | 2m 27s | 2/3 |
| **Custom + DSpark (`spec_draft=3`, 12-loop)** | **4,469** | **32.54 tok/s** | **32.78 tok/s** | **2m 23s** | **2/3** |

Across the three problems (`1,650` speculative steps), acceptance averaged 56.9% (`2.71` tok/step; Problem 1 reached `36.83 tok/s` steady decode at 68.7% accept / `3.06` tok/step), with `46.6%` of decode time (`38.8 ms`/step) spent in CPU outer experts. Full GPU parity verified (`19 passed` on `pytest --gpu-parity`, `1/1` on `ctest`).

## 20261129T062823Z-inkling-e548d10f

- Status: completed
- Source commit: `48d0eda103bebefe31117f8f6603c657f43e663f`
- Engine: inkling · 48d0eda103bebefe31117f8f6603c657f43e663f / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 3
- Experiment notes: DSpark spec_draft=3 (N=4) custom engine on 3-prompt AIME 2026
- [Detailed stats](20261129T062823Z-inkling-e548d10f/stats.json)
- Mean throughput: 31.24 output tok/s
- pass@1: 66.7% (3 problems)

## Dynamic 2-slab GPU expert cache with compacted CPU misses

Replaced static 12-loop (`blk.6–17`) expert placement with a unified per-expert GPU cache (`--expert-cache-mib 6500`, `6,498 MiB` allocated = `1,241` Slab A `NVFP4` slots across `blk.0–19` + `194` Slab B `Q5_K/Q8_0` slots across `blk.20–23`, leaving `~900 MiB` free after DSpark init). Uses Decaying-LFU (`decay=0.92`, `3×` looped weight / MiB, `1.15×` hysteresis), a background `PromotionWorker` with 8 pinned host bounce buffers on a non-blocking `copy_stream` (`cudaStreamCaptureModeRelaxed`), all-48 per-visit attention CUDA graphs (`attention_only=True`, `capture_error_mode="thread_local"`), and per-token compacted CPU miss execution (`max_k_miss` instead of `TOP_K=8`) overlapped with GPU slab hits.

Three-prompt AIME 2026 comparison (1 unseeded rep, `temp=1.0`, FP16 KV, 2,048-token cap, 1 discarded 32-token warm-up):

| Configuration | Tokens | Pooled steady decode | Pooled full decode | Aggregate E2E | Wall time | CPU experts / step | Cache hit rate (0-miss layers) | Correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned `llama.cpp` 12-loop (AR) | 3,999 | — | 27.85 tok/s | 27.20 tok/s | 2m 27s | 15.5 ms | — | 2/3 |
| Custom + DSpark `spec_draft=3`, static 12-loop | 4,469 | 32.78 tok/s | 32.54 tok/s | 31.24 tok/s | 2m 23s | 38.8 ms (46.6%) | — | 2/3 |
| **Custom + DSpark `spec_draft=3`, dynamic cache (6.5 GiB)** | **5,097** | **49.81 tok/s** | **49.48 tok/s** | **43.54 tok/s** | **1m 57s** | **11.1 ms (20.0%)** | **96.5% (62.6%)** | **2/3** |
| **Custom + DSpark `spec_draft=7`, dynamic cache (6.5 GiB)** | **4,592** | **47.24 tok/s** | **46.77 tok/s** | **40.84 tok/s** | **1m 52s** | **19.3 ms (26.5%)** | **96.3% (50.7%)** | **2/3** |

- `spec_draft=3` (`N=4`) reached **54.29 tok/s** steady on Problem 1, **50.82 tok/s** on Problem 2, and **46.56 tok/s** on Problem 3 (`55.6 ms`/step average vs `83.2 ms` static; `2.75` tok/step at 58.4% accept), beating tuned `llama.cpp` AR by **+77.7%** on pooled full decode (`49.48` vs `27.85 tok/s`).
- `spec_draft=7` (`N=8`) reached **53.31 tok/s** steady on Problem 1 (`3.92` tok/step), **48.85 tok/s** on Problem 2, and **41.52 tok/s** on Problem 3 (`73.0 ms`/step vs `120.6 ms` static; `3.41` tok/step at 34.5% accept).
- Prefill currently runs all 24 layers' experts on CPU in dynamic cache mode (`3.25–5.67s` vs `1.37–2.12s`), leaving a clear follow-up win for E2E alongside the remaining `11.1–19.3 ms`/step CPU misses and per-layer Python glue.

## 20261129T074507Z-inkling-ac1c505b

- Status: completed
- Source commit: `099e7ed8ec9f43fac55fdac61cc20452e63ac0ef`
- Engine: inkling · 099e7ed8ec9f43fac55fdac61cc20452e63ac0ef / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 3, dynamic expert cache 6500 MiB
- Experiment notes: Dynamic 2-slab GPU expert cache (6.5 GiB) + DSpark spec_draft=3 (N=4) on 3-prompt AIME 2026
- [Detailed stats](20261129T074507Z-inkling-ac1c505b/stats.json)
- Mean throughput: 43.54 output tok/s
- pass@1: 66.7% (3 problems)

## 20261129T074741Z-inkling-ca3a1ef3

- Status: completed
- Source commit: `099e7ed8ec9f43fac55fdac61cc20452e63ac0ef`
- Engine: inkling · 099e7ed8ec9f43fac55fdac61cc20452e63ac0ef / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 7, dynamic expert cache 6500 MiB
- Experiment notes: Dynamic 2-slab GPU expert cache (6.5 GiB) + DSpark spec_draft=7 (N=8) on 3-prompt AIME 2026
- [Detailed stats](20261129T074741Z-inkling-ca3a1ef3/stats.json)
- Mean throughput: 40.84 output tok/s
- pass@1: 66.7% (3 problems)

## Fused pre/post-MoE segment CUDA graphs and GPU-slab prefill

Collapsed all per-layer pre-MoE Python/graph glue (`attention_input`, message gates, layer norms, `self_attn`, `post_attention_convolution`, `block_states` update, `mlp_input`, `post_attention_layernorm`, `mlp.gate` router, and `int32` ID cast) into a single per-visit `pre_moe` CUDA graph plus a 2-kernel `post_moe` graph (`post_mlp_convolution` + residual add) in `LoopGraph.layer_segment`, and extended `PackedOps::cached_experts` to accept `1..512` tokens in 8-token slices so prefill runs its GPU hits on the 2-slab expert cache while warming LFU scores for decode.

- **Autoregressive (`N=1`, no DSpark)** on AIME Q1 (`150` greedy tokens, `6.5 GiB` dynamic cache): steady decode jumped from `27.13` → **38.10 tok/s** (**+40.4%**, reclaiming `10.6 ms/tok` of Python/graph overhead and beating tuned `llama.cpp` AR without speculation); prefill dropped `5.65s` → `2.58s` (`cpu_exp` `4.20s` → `1.20s`). Parity on `arithmetic` vs `libllama` stayed well within bounds (`mean_total_variation: 0.00372 <= 0.0065`, exact greedy match).
- **3-prompt AIME 2026 (`temp=1.0`, `FP16` KV, 2,048-token cap, `6.5 GiB` dynamic cache)**:

| Configuration | Tokens | Prefill mean | Pooled steady decode | Pooled full decode | Aggregate E2E | Wall time | Step / CPU experts | Cache hit rate | Correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned `llama.cpp` 12-loop (AR) | 3,999 | ~1.5s | — | 27.85 tok/s | 27.20 tok/s | 2m 27s | 33.4 ms / 15.5 ms | — | 2/3 |
| Dynamic cache (before segment graphs / GPU prefill), `spec_draft=3` | 5,097 | 4.56s | 49.81 tok/s | 49.48 tok/s | 43.54 tok/s | 1m 57s | 55.6 ms / 11.1 ms | 96.5% | 2/3 |
| **Fused segment graphs + GPU prefill, `spec_draft=3`** | **5,152** | **2.08s** | **50.74 tok/s** | **50.31 tok/s** | **47.26 tok/s** | **1m 49s** | **53.2 ms / 11.3 ms** | **96.6%** | **2/3** |
| **Fused segment graphs + GPU prefill, `spec_draft=7`** | **4,840** | **2.05s** | **48.04 tok/s** | **47.65 tok/s** | **44.77 tok/s** | **1m 48s** | **69.9 ms / 19.3 ms** | **96.3%** | **3/3** |

Prefill dropped **2.2–2.3×** (`4.56–4.64s` → `2.05–2.08s`), lifting aggregate E2E to **47.26 tok/s** (`spec_draft=3`, `54.14 tok/s` steady on P1) and **44.77 tok/s** (`spec_draft=7`, **55.91 tok/s** steady on P1, `3/3` correct). At `N=4` and `N=8`, GPU execution already hid most Python overhead (`-2.4` to `-3.1 ms/step` reclaimed vs `-10.6 ms/step` at `N=1`), leaving `~35 ms` GPU roofline work, `11.3–19.3 ms` CPU expert misses, and `~6.9 ms` DSpark draft/post-verify.

## 20261129T080557Z-inkling-818cd009

- Status: completed
- Source commit: `ee3851b528cca44ebdc74a3bea5ec91c0eb89c95`
- Engine: inkling · ee3851b528cca44ebdc74a3bea5ec91c0eb89c95 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 3, dynamic expert cache 6500 MiB
- Experiment notes: Fused pre/post-MoE segment graphs + GPU-slab prefill + 6.5 GiB dynamic cache + DSpark spec_draft=3 on 3-prompt AIME 2026
- [Detailed stats](20261129T080557Z-inkling-818cd009/stats.json)
- Mean throughput: 47.26 output tok/s
- pass@1: 66.7% (3 problems)

## 20261129T080823Z-inkling-e0334a6e

- Status: completed
- Source commit: `ee3851b528cca44ebdc74a3bea5ec91c0eb89c95`
- Engine: inkling · ee3851b528cca44ebdc74a3bea5ec91c0eb89c95 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 7, dynamic expert cache 6500 MiB
- Experiment notes: Fused pre/post-MoE segment graphs + GPU-slab prefill + 6.5 GiB dynamic cache + DSpark spec_draft=7 on 3-prompt AIME 2026
- [Detailed stats](20261129T080823Z-inkling-e0334a6e/stats.json)
- Mean throughput: 44.77 output tok/s
- pass@1: 100.0% (3 problems)

## Phase 2: Trained expert predictor, zero-copy CUDA_Host DMA, and ping-pong staging

Added a trained non-AIME lookahead-2 + mid-loop tail expert predictor (`scripts/train_expert_predictor.py`, `src/inference_engine/expert_predictor.py`, `baselines/models/expert_predictor_v1.safetensors` FP16 29.83 MiB) wired directly into `pre_moe` CUDA graphs (`src/inference_engine/loop_graph.py`), and replaced `ExpertCache`'s `std::memcpy` bounce ring with zero-copy pinned `CUDA_Host` PCIe DMA (`mp.load_mode = LLAMA_LOAD_MODE_NONE` + compact 159 MiB 3-bank ping-pong + tail staging + zero-PCIe D2D stage-to-hot promotion in `csrc/expert_cache.h`). Controlled via `--prefetch-k` (default `0`).

- **Predictor training & held-out evaluation** ([expert-predictor-v1.json](profiling/expert-predictor-v1.json)):
  - Collected 24 diverse non-AIME sequences (`12,427` tokens: 20 train = `10,359`, 4 held-out val = `2,068`). Linear probes (`2304 -> 128`) beat bottleneck MLPs (`2304 -> 256 -> 128`) on held-out recall (`R@8: 73.76% vs 73.58%`, `R@16: 89.84% vs 89.63%`, `R@24: 94.52% vs 94.33%`).
  - Held-out cache+staging simulations cut CPU misses by **-66.1%** (`8.21% -> 2.78%` at `6.2 GiB`, `N=4, K=8`) and **-60.2%** (`14.85% -> 5.92%` at `4.5 GiB`, `N=4, K=8`).
- **Controlled A/B hardware findings** (`200–250` greedy tokens, AIME-style math prompt, `spec_draft=3` & `7`):
  - **6.5 GiB (`spec_draft=3`, `logit_threshold=0.0`)**: `pk=4` raised decode from `51.32` → **51.86 tok/s**, cut CPU misses by **-25%** (`6,131 -> 4,596`), and raised hit rate `95.89% -> 96.75%` (`zero_miss_layers`: `60.0% -> 65.0%`).
  - **4.5 GiB long-context budget (`spec_draft=3`, threshold sweep)**:
    - Pure in-graph predictor overhead (`pk=4, t=+99.0`, 0 DMAs) = `+1.51 ms/step` in `router_sync_ms`; GPU DMA waits (`stage_wait_events`) were negligible (`1–5` across `4,500` layers).
    - Confidence gating at `logit_threshold = +2.0` (now default) was the clear sweet spot: cut `cpu_miss_ms` from `28.15 -> 23.58 ms/step` (`-4.57 ms/step`), raised hit rate `88.61% -> 91.69%` (`+2.70%` stage hits) with `29.7` high-precision prefetches/step, and lowered step time from `65.27 -> 63.29 ms/step` (**-1.98 ms/step**, ~+2–3% steady speedup).
    - Lower thresholds (`t <= +1.0`) issued `42–55` prefetches/step whose DDR4 contention and un-hidden GPU overlap offset most CPU savings.
  - **4.5 GiB (`spec_draft=7`)**: warm step time at `t=+1.5..+2.0` (`87.47–88.05 ms/step`, `cpu_miss_ms` `-4.0 ms/step`) is roughly break-even to slightly faster vs warm `pk=0` (`~87.4 ms/step`).
  - **Trade-off noted**: `LLAMA_LOAD_MODE_NONE` places all 15 GiB of experts into pinned `CUDA_Host` RAM (~25 GB/s zero-copy DMA), increasing cold startup to ~45s vs ~4s with `mmap`. Full 3-prompt AIME 2026 benchmarks at `6.5 GiB` and `4.5 GiB` with `t=+2.0` remain to be run next session.

## Expert-grouped CUDA MoE kernels (NVFP4/Q5_K/Q8_0) and DDR4-idle async promoter

Replaced `ggml_cuda_mul_mat_vec_q` inside `ExpertCache::forward` (`csrc/moe_decode.cu`, `csrc/moe_grouped.h`, `csrc/expert_cache.h`, commit `1bce498`) with custom expert-grouped CUDA `dp4a` kernels (`NVFP4`, `Q5_K`, `Q8_0`) that run directly on PyTorch's CUDA stream:
- Coalesces all speculative tokens sharing a GPU slab slot so every unique expert weight matrix is loaded from GDDR6X **once** instead of up to `N` times (**1.92×** fewer weight reads at `N=4`, **2.72×** fewer at `N=8`).
- Skips all CPU-missed slots completely (no dummy `any_hit_slot` compute or activation/quantization) and eliminates 96 `ggml_init` allocations + 192 cross-stream CUDA event handoffs per step.
- Restored fast `mmap` startup for `--prefetch-k 0` paired with a non-blocking, DDR4-idle-gated background `AsyncPromoter` (yielding while CPU miss threads execute, cutting main-thread promotion stall from `10.5 ms` → `0.15 ms/step`).
- Verified `19/19` on `uv run --locked pytest -q --gpu-parity`, `1/1` on `ctest`, and `prefill_tv = 0.000000` / `mean_tv = 0.005052` / `13/13` greedy match vs `libllama`.
- **Autoregressive (`N=1`, no DSpark)** on 250-token math prompt (`6.5 GiB` dynamic cache): jumped `38.10` → **42.19 tok/s** (`23.90 ms/tok`, **+51.5%** over tuned `llama.cpp` AR `27.85 tok/s` without speculation).
- **3-prompt AIME 2026 (`temp=1.0`, `FP16` KV, 2,048-token cap, `6.5 GiB` dynamic cache)**:

| Configuration | Tokens | Prefill mean | Pooled steady decode | Mean steady (P1 / P2 / P3) | Full decode | Aggregate E2E | Wall time | Correct |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Tuned `llama.cpp` 12-loop (AR) | 3,999 | ~1.5s | — | — | 27.85 tok/s | 27.20 tok/s | 2m 27s | 2/3 |
| Prior dynamic cache + segment graphs, `spec_draft=3` | 5,152 | 2.08s | 50.74 tok/s | 51.25 (54.1 / 51.1 / 48.5) | 50.31 tok/s | 47.26 tok/s | 1m 49s | 2/3 |
| Prior dynamic cache + segment graphs, `spec_draft=7` | 4,840 | 2.05s | 48.04 tok/s | 49.38 (55.9 / 48.2 / 44.1) | 47.65 tok/s | 44.77 tok/s | 1m 48s | 3/3 |
| **Expert-grouped MoE + async promoter, `spec_draft=3`** | **5,075** | **2.04s** | **59.75 tok/s** | **60.20 (63.3 / 61.2 / 56.2)** | **59.69 tok/s** | **54.89 tok/s** | **1m 32s** | **2/3** |
| **Expert-grouped MoE + async promoter, `spec_draft=7`** | **5,260** | **2.03s** | **56.34 tok/s** | **57.16 (61.9 / 59.0 / 50.6)** | **57.04 tok/s** | **52.20 tok/s** | **1m 41s** | **2/3** |

## 20261129T203420Z-inkling-e62a0ee6

- Status: completed
- Source commit: `1bce49860685a1370c8573a398417c18f8608494`
- Engine: inkling · 1bce49860685a1370c8573a398417c18f8608494 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 3, dynamic expert cache 6500 MiB
- Experiment notes: Expert-grouped CUDA MoE (NVFP4/Q5_K/Q8_0) + DDR4-idle async promoter + 6.5 GiB dynamic cache + DSpark spec_draft=3 on 3-prompt AIME 2026
- [Detailed stats](20261129T203420Z-inkling-e62a0ee6/stats.json)
- Mean throughput: 54.89 output tok/s
- pass@1: 66.7% (3 problems)

## 20261129T203629Z-inkling-d836bfc3

- Status: completed
- Source commit: `1bce49860685a1370c8573a398417c18f8608494`
- Engine: inkling · 1bce49860685a1370c8573a398417c18f8608494 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 7, dynamic expert cache 6500 MiB
- Experiment notes: Expert-grouped CUDA MoE (NVFP4/Q5_K/Q8_0) + DDR4-idle async promoter + 6.5 GiB dynamic cache + DSpark spec_draft=7 on 3-prompt AIME 2026
- [Detailed stats](20261129T203629Z-inkling-d836bfc3/stats.json)
- Mean throughput: 52.20 output tok/s
- pass@1: 66.7% (3 problems)

## 20261129T215927Z-inkling-d8aa8c6d

- Status: completed
- Source commit: `5f1487db6218418ca88ee4e342d12a885ae7ccbc`
- Engine: inkling · 5f1487db6218418ca88ee4e342d12a885ae7ccbc / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 7, spec_conf 0.65, dynamic expert cache 6500 MiB
- Experiment notes: Baseline
- [Detailed stats](20261129T215927Z-inkling-d8aa8c6d/stats.json)
- Mean throughput: 53.05 output tok/s
- pass@1: 77.8% (3 problems)
- pass@3: 100.0% (3 problems)

## 20261129T220429Z-inkling-595ac8af

- Status: completed
- Source commit: `5f1487db6218418ca88ee4e342d12a885ae7ccbc`
- Engine: inkling · 5f1487db6218418ca88ee4e342d12a885ae7ccbc / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 3, dynamic expert cache 4500 MiB
- Experiment notes: Baseline
- [Detailed stats](20261129T220429Z-inkling-595ac8af/stats.json)
- Mean throughput: 42.14 output tok/s
- pass@1: 77.8% (3 problems)
- pass@3: 100.0% (3 problems)

## 20261129T221043Z-inkling-27bfc35a

- Status: completed
- Source commit: `5f1487db6218418ca88ee4e342d12a885ae7ccbc`
- Engine: inkling · 5f1487db6218418ca88ee4e342d12a885ae7ccbc / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 7, spec_conf 0.65, dynamic expert cache 4500 MiB
- Experiment notes: Baseline
- [Detailed stats](20261129T221043Z-inkling-27bfc35a/stats.json)
- Mean throughput: 44.03 output tok/s
- pass@1: 55.6% (3 problems)
- pass@3: 66.7% (3 problems)


## Lossless DSpark Confidence-Gated Dynamic Verify Bucketing (`--spec-conf`)

Implemented 100% mathematically lossless two-bucket `{4, 8}` dynamic speculative verification gated by DSpark's cumulative probability product $\prod_{j<3} q_j(x_j)\cdot \max(q_3) \ge \tau$ evaluated before sampling draft slot $3$ (depends only on already-sampled $x_0, x_1, x_2$ and distribution $q_3$, preserving exact target sampling at any temperature $T \ge 0$). Also fixed multi-bucket CUDA graph plan keying `(cache_layer, tokens)`, fixed-capacity short-conv snapshots, and the `tokens == 1` non-mirrored SWA ring-buffer path in `decode_kv.py` and `packed_attention.py`. Verified `19/19` GPU parity tests (`pytest --gpu-parity`), `1/1` `ctest`, and `28/28` greedy parity across the sliding-window wrap (`pos 1015..1042`) with mixed buckets `[1, 2, 4, 8]` and rollbacks.

| Cache MiB | Config | Pooled Steady | Mean Steady | Full Decode | Agg E2E | Prefill | Reps × Prompts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 6500 | `fixed sd=3` (`N=4`, default) | **59.75** | **60.20** | **59.69** | **54.89** | 2.04s | 1 × 3 (`e62a0ee6`) |
| 6500 | `sd=7 --spec-conf 0.65` (`{4, 8}`) | 58.00 | 58.71 | 58.21 | 53.05 | 1.99s | 3 × 3 (`d8aa8c6d`) |
| 6500 | `fixed sd=7` (`N=8`) | 56.34 | 57.16 | 57.04 | 52.20 | 2.03s | 1 × 3 (`d836bfc3`) |
| 4500 | `fixed sd=3` (`N=4`) | 45.85 | 46.19 | 45.81 | 42.14 | 2.47s | 3 × 3 (`595ac8af`) |
| 4500 | **`sd=7 --spec-conf 0.65` (`{4, 8}`)** | **47.82** | **48.38** | **48.12** | **44.03** | 2.49s | 3 × 3 (`27bfc35a`) |

- At **4.5 GiB** (tighter VRAM / long-context KV regime), `--spec-draft 7 --spec-conf 0.65` beats fixed `sd=3` by **+4.3% pooled steady** (**+4.7% mean steady**, **+4.5% agg E2E**) on 3-repetition AIME 2026 (and **+17.9% / +38.9%** vs fixed `sd=3` / `sd=7` on non-AIME math/code prompts).
- At **6.5 GiB**, `{4, 8}` beats fixed `sd=7` by **+2.9% pooled** (`58.00` vs `56.34`), while fixed `sd=3` (`59.75` pooled / `60.20` mean) remains the fastest default because grouped CUDA MoE makes `N=4` cheap enough that `sd=7`'s `+1.2 ms` extra DSpark draft overhead and `+128 MiB` multi-bucket reserve offset the `N=8` bursts on AIME. Kept `--spec-conf 0.0` (fixed `sd=3`) as default and `--spec-conf` as opt-in. [Feasibility study](profiling/spec-pruning-feasibility.json)


## Step 2: Distilled Forward-KL Tuned Lens for Mid-Depth Speculative Early-Rejection

Evaluated whether trained mid-depth Tuned Lens adapters (`h_hat = final_norm(h_d + adapter(h_d))`) can losslessly trim speculative draft blocks mid-forward (Rule A: keep through rejected slot $x_k$, drop $x_{k+1}\dots x_N$) on top of Step 1's Depth-0 `{4, 8} cum_q >= 0.65` gate.

- **Training data:** 30,000 on-policy completion tokens (train) + 3,000 (val) collected via 64-token prefill from `schneewolflabs/Inkling2-compact-thinking-SFT` (strictly filtering out any AIME mentions).
- **Architecture & supervision:** Tapped true AttnRes-aggregated end-of-block states via frozen `model.model.final_input(block_states, out)` at `v5` (pre-loop end, 12.5%), `v17` (Pass 1 end, 37.5%), `v29` (Pass 2 end, 62.5%), `v41` (Pass 3 end, 87.5%), and `v44` (mid post-loop, 93.7%). Trained both Affine residual (`2304×2304`) and Rank-512 SiLU MLP residual adapters for 6 epochs with exact 200,058-vocab Forward KL $\mathrm{KL}(p_{\text{final}} \| p_{\text{mid}}) + 0.25\,\mathrm{MSE}(h_{\text{hat}}, h_{48})$.
- **Held-out evaluation:** 384 `N=8` (`temp=1.0`) speculative steps across 12 unseen non-AIME math/code/prose prompts (`1,158` reachable slots, `791` high-confidence `q >= 0.70` slots). Depth-0 DSpark `q_tok` alone achieved **0.8490 ROC-AUC** (`inv_ppl = 0.8467`), lifting calibrated throughput from `48.68 / 46.45 → 52.66 tok/s` at 6.5 GiB and `37.43 / 32.37 → 39.37 tok/s` at 4.5 GiB.

| Depth | Stage (Rem. Compute) | Zero-Shot → Tuned KL (nats) | Zero-Shot → Tuned Top-1 | Rej. ROC-AUC | Conf. Mistake AUC (`q≥0.7`) | Oracle Ceiling vs Step 1 (6.5 / 4.5 GiB) | Real Tuned Lens Delta vs Step 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth 0 | DSpark `q_tok` (100%) | — | — | **0.8490** | — | baseline (`52.66` / `39.37`) | — |
| `v05` | Pre-loop end (88%) | 13.07 → **3.44** | 2.6% → **37.5%** | 0.6010 | 0.6063 | +5.0% / +7.8% | +0.00 tok/s |
| `v17` | Pass 1 end (65%) | 6.09 → **2.57** | 16.1% → **50.3%** | 0.6482 | 0.6370 | +3.7% / +5.7% | +0.005 tok/s (`thr=1e-6`) |
| `v29` | Pass 2 end (40%) | 5.92 → **2.26** | 19.5% → **55.9%** | 0.6862 | 0.6703 | +2.2% / +3.4% | +0.00 tok/s |
| `v41` | Pass 3 end (18%) | 8.75 → **1.27** | 28.1% → **71.8%** | **0.7891** | **0.7729** | +1.0% / +1.5% | +0.00 tok/s |
| `v44` | Mid post-loop (9%) | 2.39 → **0.62** | 58.7% → **83.8%** | **0.8862** | **0.8650** | +0.5% / +0.7% | +0.00 tok/s |

**Conclusion (negative result — do not ship mid-depth trimming):** Forward-KL Tuned Lenses cleanly learn Inkling-2-Mini's looped AttnRes representation (cutting validation KL 4–7× and lifting `v44` to `0.8862` AUC / `83.8%` top-1), **but hit a fundamental "scissors trap" against Depth-0 DSpark**: at early/mid depths where substantial compute remains (`v17`/`v29`), the looped target has not converged (`0.65–0.69` AUC vs DSpark's `0.849`), so false rejections hurt APF more than saved layers recover; by the time the target surpasses DSpark (`v41`/`v44`), 82–91% of the forward pass is already complete and even a zero-latency 100%-recall Oracle caps at `+0.5–1.5%`. Skipping mid-depth trimming keeps the runtime simple and VRAM dedicated to the expert cache. [Full Tuned Lens report](profiling/tuned-lens-feasibility.json)

## 20261130T013008Z-inkling-d19cdec9

- Status: completed
- Source commit: `bfc768fb0d5f915aad2171f36f59c953f22ae900`
- Engine: inkling · bfc768fb0d5f915aad2171f36f59c953f22ae900 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 3, dynamic expert cache 6500 MiB
- Experiment notes: Baseline
- [Detailed stats](20261130T013008Z-inkling-d19cdec9/stats.json)
- Mean throughput: 72.90 output tok/s
- pass@1: 88.9% (3 problems)
- pass@3: 100.0% (3 problems)

## 20261130T013350Z-inkling-8ba41299

- Status: completed
- Source commit: `bfc768fb0d5f915aad2171f36f59c953f22ae900`
- Engine: inkling · bfc768fb0d5f915aad2171f36f59c953f22ae900 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 7, spec_conf 0.65, dynamic expert cache 6500 MiB
- Experiment notes: Baseline
- [Detailed stats](20261130T013350Z-inkling-8ba41299/stats.json)
- Mean throughput: 70.82 output tok/s
- pass@1: 88.9% (3 problems)
- pass@3: 100.0% (3 problems)

## 20261130T013800Z-inkling-bb4de007

- Status: completed
- Source commit: `bfc768fb0d5f915aad2171f36f59c953f22ae900`
- Engine: inkling · bfc768fb0d5f915aad2171f36f59c953f22ae900 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 7, spec_conf 0.65, dynamic expert cache 4500 MiB
- Experiment notes: Baseline
- [Detailed stats](20261130T013800Z-inkling-bb4de007/stats.json)
- Mean throughput: 54.69 output tok/s
- pass@1: 66.7% (3 problems)
- pass@3: 100.0% (3 problems)

## 20261130T014240Z-inkling-e7800c02

- Status: completed
- Source commit: `bfc768fb0d5f915aad2171f36f59c953f22ae900`
- Engine: inkling · bfc768fb0d5f915aad2171f36f59c953f22ae900 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, dynamic expert cache 6500 MiB
- Experiment notes: Baseline
- [Detailed stats](20261130T014240Z-inkling-e7800c02/stats.json)
- Mean throughput: 54.08 output tok/s
- pass@1: 77.8% (3 problems)
- pass@3: 100.0% (3 problems)

### Summary — Commit `4f016b7` (49-Graph Verify Chain + Fused Loop CUDA Kernels + Graphed DSpark + Grouped AVX2 CPU NVFP4 MoE)

All four runs above ran with the exact code committed in `4f016b7` (benchmark script recorded base HEAD `bfc768f` because `--no-commit` was passed before committing). 3-problem × 3-rep AIME 2026 (`max_tokens=2048`, `warmup=1×32`, `steady_after=16`):

| Run | Config | Pooled Steady | Mean Steady (p90) | Full Decode | Agg E2E | TTFT | Prefill | Pass@1 / Pass@3 | vs Prior (`bfc768f`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `d19cdec9` | 6.5 GiB, `sd=3` (default) | **81.96** | **82.61** (86.70) | **81.94** | **72.90** | 2104 ms | 1867 ms | 88.9% / 100% | **+22.21 (+37.2%)** |
| `8ba41299` | 6.5 GiB, `sd=7, sc=0.65` | **78.64** | **79.51** (83.34) | **79.28** | **70.82** | 2137 ms | 1861 ms | 88.9% / 100% | **+20.64 (+35.6%)** |
| `bb4de007` | 4.5 GiB, `sd=7, sc=0.65` | **60.52** | **61.27** (64.72) | **61.06** | **54.69** | 2581 ms | 2282 ms | 66.7% / 100% | **+12.70 (+26.6%)** |
| `e7800c02` | 6.5 GiB, `sd=0` (pure AR) | **60.12** | **60.17** (60.70) | **59.15** | **54.08** | 2353 ms | 2077 ms | 77.8% / 100% | ~+35% (beats old spec!) |

## 20261130T040228Z-inkling-1801a329

- Status: completed
- Source commit: `7a837cd061f14ba8c1bebe970d73dee4aee70bd6`
- Engine: inkling · 7a837cd061f14ba8c1bebe970d73dee4aee70bd6 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 2048 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, FP16 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 3, dynamic expert cache 6500 MiB
- Experiment notes: Phase 2 prefill optimization (batched PCIe MoE + prefill FlashAttn/ShortConv + direct MMQ) regression check
- [Detailed stats](20261130T040228Z-inkling-1801a329/stats.json)
- Mean throughput: 78.15 output tok/s
- pass@1: 66.7% (3 problems)
- pass@3: 100.0% (3 problems)

### Summary — Commit `b9a8a10` (Batched PCIe Prefill MoE + Prefill FlashAttn/ShortConv + Direct MMQ + Lossless 2-Level Hybrid Prefix Caching)

All runs below executed on the exact code committed in `b9a8a10` (`21/21 pytest --gpu-parity`, `1/1 ctest`, `ruff` clean) on RTX 3080 10 GiB + Ryzen 7 5800X at concurrency 1 with recorded & discarded warm-up.

#### 1. Cold Long-Context Prefill — `zai-org/LongBench-v2` (3 prompts/bucket, `prefix_cache_mib=0`)

- Inkling (`expert_cache_mib=6500`, `spec_draft=3`): [prefill_longbench_inkling.json](prefill_longbench_inkling.json)
- Pinned `llama.cpp` tuned 12-loop server (`f5e6915`, `--no-cache-prompt --cache-ram 0`): [prefill_longbench_llamacpp.json](prefill_longbench_llamacpp.json)

| Context Bucket | Pinned `llama.cpp` TTFT (tok/s) | Inkling TTFT (tok/s) | Speedup | Inkling Min Free VRAM |
|---:|---:|---:|---:|---:|
| 512 tok | 3,705.8 ms (138.2 tok/s) | **1,100.2 ms (465.4 tok/s)** | **3.37×** | 721 MiB |
| 2,048 tok | 14,474.1 ms (141.5 tok/s) | **4,301.0 ms (476.2 tok/s)** | **3.37×** | 323 MiB |
| 4,096 tok | 29,591.2 ms (138.4 tok/s) | **8,976.2 ms (456.3 tok/s)** | **3.30×** | 227 MiB |
| 8,192 tok | 59,270.5 ms (138.2 tok/s) | **24,902.4 ms (329.0 tok/s)** | **2.38×** | 303 MiB |

#### 2. Multi-Turn Agentic Trajectories — `nebius/SWE-agent-trajectories` (4 trajectories × 7 turns = 28 turns, 79,796 total prompt tokens)

- Results: [prefill_swe_agent_inkling.json](prefill_swe_agent_inkling.json) (`expert_cache_mib=6500`, `spec_draft=3`, `prefix_cache_mib=4096`)

| Mode | Turn Hit Rate | Token Reuse | Mean TTFT (All / T2+) | Effective Prefill (All / T2+) | Mean Restore | Top-1 Parity vs Cold |
|---|---:|---:|---:|---:|---:|---:|
| Cold (`prefix_cache=0`) | 0.0% | 0.0% | 6,984.6 / 7,713.5 ms | 408.0 / 409.1 tok/s | 0.0 ms | baseline |
| Warm Sequential (Level-1 VRAM) | 85.7% (24/28) | 74.6% | **2,246.6 / 2,163.6 ms** | **1,268.5 / 1,458.5 tok/s** (**3.57× T2+**) | 0.0 ms | **28 / 28 (100%)** |
| Warm 4-Way Interleaved (Level-2 Host-RAM LRU) | 85.7% (24/28) | 74.6% | **2,336.3 / 2,291.6 ms** | **1,219.8 / 1,377.0 tok/s** (**3.37× T2+**) | **21.3 ms** | **28 / 28 (100%)** |

#### 3. AIME 2026 Single-Turn Regression Check (`1801a329` vs `d19cdec9`, 3 problems × 3 reps, `max_tokens=2048`, `6.5 GiB`, `sd=3`, cold)

| Run | Pooled Steady | Mean Steady (p90) | Full Decode | Agg E2E | TTFT | Prefill | Pass@3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `d19cdec9` (`4f016b7`) | 81.96 | 82.61 (86.70) | 81.94 | 72.90 | 2,104 ms | 1,867 ms | 100% |
| `1801a329` (`b9a8a10`) | **83.16** | **84.02 (89.20)** | **83.18** | **78.15 (+7.2%)** | **1,009 ms (2.09×)** | **888 ms (2.10×)** | **100%** |

### Summary — Phase 3: Q8_0 KV Cache (Stage 1A) + O(1)-Mask Far/Near Flash Attention (Stage 1B) + ClusterKV Prototype (Stage 2 / Idea 1)

Hardware: RTX 3080 10 GiB (SM 8.6) + Ryzen 7 5800X (30 GiB RAM), concurrency 1, pinned `Inkling-2-Mini-UD-Q4_K_M.gguf` (`8078d149`). User explicitly authorized Q8_0 KV cache and sparse cluster KV experiments while preserving the FP16 KV default for all existing parity tests.

#### 1. Stage 1A: Q8_0 KV Cache + Ringed DSpark SWA + Q8_0 PrefixCache (`tests/test_q8_kv.py`)

- Added CUDA kernels `_quantize_kv_q8`, `_write_kv_q8`, `_write_kv_batch_q8`, `_gather_kv_q8`, `_gather_kv_batch_q8` (exact ggml `block_q8_0`: 34 B/32 elems = 136 B/head-token) and wired `GGML_TYPE_Q8_0` directly into `ggml_flash_attn_ext` (`PackedOps::attention`).
- Ring-buffered DSpark's 2 SWA layers (`il in {0, 2}`, cap `1,040` tokens), cutting DSpark KV growth from `12 → 4 MiB / 1K` (`-124 MiB` at 16K).
- Added `u8_slab` Q8_0 snapshot support to `PrefixCache` and lifted `max_ctx` to `65,536` for `--kv-cache-type q8_0` (`12,288` for `f16`).
- **KV VRAM reduction**: **-46.9%** (`4K: 287.8 → 152.9 MiB`, `8K: 415.8 → 220.9 MiB`, `16K: 356.9 MiB` with `506 MiB` free VRAM & finite DSpark `N=4` verify).
- **Parity vs F16 KV**: **8/8 top-1 match** across short & 4K LongBench-v2 prefill, `Q=1` decode, and `N=4` DSpark verify (`short`: `cos = 0.9999`, `KL <= 0.0014`; `4K`: `cos = 0.9963–0.9989`, `KL = 0.00012–0.052`).
- **Q8_0 `PrefixCache` restore across SWA wrap (`P = 512, 1024, 1280`)**: **bitwise `0.0`** max logit diff and `0.0` DSpark `f_rnn` diff.

#### 2. Stage 1B: O(1)-Mask Exact Far/Near Flash Attention (`packed_attention.py`, `attention_decode.cu`)

- Exploits Inkling-2-Mini's `rel_extent = 1024` (zero relative bias and strictly past for all keys at distance `>= 1024`):
  - **Far (`0 .. pos0 - 1024`)**: 2K-chunked `_dequantize_kv_q8_f16` (`<= 16 MiB` scratch) + unmasked native GQA `_scaled_dot_product_flash_attention` (`0` mask bytes!) with online LSE merge.
  - **Near (`pos0 - 1024 .. visible`)**: bounded FP16 bias via `_prepare_near_bias_batch` (`<= 36 MiB` forever) + `_scaled_dot_product_efficient_attention(..., compute_log_sumexp=True)`.
  - **Exact 3-way LSE merge (`Far + Near + virtual sink_proj`)** in FP32, eliminating the `[1, 24, Q, K]` attention mask wall and restoring `chunk = 512` prefill through 16K+.
- **Numerical accuracy vs Exact FP32 reference** (Layer 5, `pos0 = 2048, vis = 2560`, same Q8_0 KV):
  - `Far/Near`: **`max = 0.00541`, `mean = 7.3e-5`** (**31× more accurate** than single-pass `ggml_flash_attn_ext`, which had `max = 0.168`, `mean = 6.1e-4` from baking `bias - sink` up to `13.8` into FP16!).
- **Dense Q8_0 Prefill Sweep** (`expert_cache_mib=6000`, `spec_draft=3`, `prefix_cache_mib=0`, LongBench-v2):

| Context `L` | Prefill Time | Throughput | Free VRAM | Notes |
|---:|---:|---:|---:|---|
| **8,192** | **18,458 ms** | **443.8 tok/s** | 755 MiB | **+34.9%** vs Phase 2 `329.0 tok/s` (**3.22×** vs `llama.cpp`) |
| **16,384** | **37,485 ms** | **437.1 tok/s** | 455 MiB | Virtually flat throughput from 8K → 16K |
| **24,576** | **67,030 ms** | **366.6 tok/s** | 471 MiB | `chunk = 256` above 16K to bound HF causal/rel mask |

#### 3. Stage 2 / Idea 1 Prototype: `ClusterKV` — Local 1K + VRAM LRU Hot Clusters + Cold Cluster Summaries

- Architecture ([cluster_kv.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/cluster_kv.py)): exploits Inkling-2-Mini's **no-RoPE (`rope_dim = 0`)** position-invariant far keys on the 8 full-attention layers (`5, 11, 17, 23, 29, 35, 41, 47`).
  - Dense **Local 1,024** ring in VRAM (exact `relative_position_bias`, rollback-safe deferred eviction).
  - Per-KV-head GPU Euclidean K-means (`target_cluster_size = 32`, local 2-means split to `B_max = 64`, cold-pair cosine merge at hard `C_max` cap) → `228.9` clusters/head at 8K (`314` splits), `489.8` clusters/head at 16K (`628` splits).
  - Exact far KV packed by cluster in pinned Host RAM + fixed VRAM LRU hot cluster cache (`lru_slots = 64` slabs/head) + exact **4-way LSE merge (`Local + Far-Hot + Far-Cold (k_centroid, v_mean, +log n_c) + Virtual Sink`)**.
- **Teacher-forced agreement vs Exact Q8_0 Oracle** (`64` decode steps, [cluster_kv_idea1_eval.json](cluster_kv_idea1_eval.json)):

| Prompt / Config (`Local 1K + Far top-k`) | Top-1 Agreement $p$ | Mean KL | Cos Sim | LRU Hit % | Fetch ms/tok | Free VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **LongBench-8K — Exact Q8_0 Oracle** | 100.0% (64/64) | 0.0000 | 1.00000 | — | — | 1,104 MiB |
| 8K `k=512` `dot` **`cold=True`** | **100.0% (64/64)** | 0.0039 | 0.99932 | 85.6% | 2.41 ms | **1,236 MiB** |
| 8K `k=512` `dot` `cold=False` | 98.4% (63/64) | 0.0056 | 0.99865 | 85.5% | 2.46 ms | 1,236 MiB |
| 8K `k=1024` `dot` **`cold=True`** | 98.4% (63/64) | 0.0026 | 0.99951 | 80.6% | 6.28 ms | 1,216 MiB |
| 8K `k=2048` `dot` **`cold=True`** | 98.4% (63/64) | **0.0011** | **0.99967** | 81.4% | 11.97 ms | 1,132 MiB |
| **LongBench-16K — Exact Q8_0 Oracle** | 100.0% (64/64) | 0.0000 | 1.00000 | — | — | 882 MiB |
| 16K `k=512` `dot` **`cold=True`** (3.3% far) | 96.9% (62/64) | 0.0083 | 0.99948 | **87.7%** | **2.08 ms** | **1,232 MiB** |
| 16K `k=512` `dot` `cold=False` | 95.3% (61/64) | 0.0186 | 0.99889 | 86.6% | 2.29 ms | 1,232 MiB |
| **16K `k=1024` `dot` `cold=True` (6.7% far)** | **100.0% (64/64)** | **0.0034** | **0.99970** | **84.1%** | 5.25 ms | **1,212 MiB** |
| 16K `k=1024` `dot` `cold=False` | 93.8% (60/64) | 0.0074 | 0.99930 | 83.3% | 5.53 ms | 1,212 MiB |
| 16K `k=1024` `mass` `cold=True` | 96.9% (62/64) | 0.0036 | 0.99969 | 84.7% | 5.10 ms | 1,212 MiB |
| 16K `k=1024` `dot` `α=0.25` `cold=True` | **100.0% (64/64)** | **0.0032** | **0.99969** | **85.7%** | 4.68 ms | **1,212 MiB** |
| 16K `k=2048` `dot` **`cold=True`** | **100.0% (64/64)** | **0.0022** | **0.99974** | 83.4% | 10.83 ms | 1,134 MiB |

- **16K Needle-in-a-Haystack Retrieval** (6-digit passkey at 20%, 50%, 80% depths with direct-answer assistant prefix): **3/3 (100%) exact passkey recall** across Oracle and every ClusterKV config (`k=512`, `1024`, `2048`), matching Oracle verbatim.
- **Prototype decode speed note**: ungraphed prototype ran at `8.4–8.8 tok/s` vs Oracle `26.9 tok/s` strictly because `loop_graph` was bypassed (~80 ms/tok Python dispatch across 48 layers; PCIe fetch itself was only `2.1–5.2 ms/tok` before Q8_0 Host packing or C++ batching).

#### 4. Idea 1 Optimization (`LoopGraph` + DSpark + Batched Q8_0 Host + Vectorized Batch Eviction) & Multi-Domain KL Divergence Evals

- Integrated `ClusterKV` directly into `LoopGraph.run_fused_verify` (`40` SWA single-graph visits + `8` full-attention visits split cleanly into `pre_g` [norms + `qrgkv` + shortconv + rel-bias + sinks] → `ClusterKV.append_local + attend` → `post_g` [`o_proj * sigmoid(gate)` + post-attn conv + router] → `cached_experts_raw`), enabling full CUDA-graphed AR and **DSpark (`spec_draft = 3`)** speculative decode.
- Moved Host RAM cluster slabs to **Q8_0** (`16.6 MiB / 1K`, 2× less RAM & PCIe traffic), replaced per-cluster `.copy_()` with batched async H2D + single GPU dequant, switched `attend()` matmuls to FP16 `torch.bmm` (exact FP32 softmax + 4-way LSE merge), and replaced per-token eviction with vectorized batched eviction (`evict_batch = 64`).
- **16K Steady-State Decode Speedup** (`expert_cache_mib=6000`, RTX 3080):

| Mode (16K Context) | Prototype (`a86dbde`) | **Optimized Idea 1** | Dense Q8_0 Oracle | Speedup vs Prototype | Fetch Overhead | Free VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Pure AR (`Q=1`), `k=512` | 8.7 tok/s | **27.5 tok/s** (36.3 ms/t) | 34.6 tok/s (28.9 ms/t) | **3.16×** | 1.57 ms/t (LRU 87.2%) | **842 MiB** |
| Pure AR (`Q=1`), `k=1024` | 8.4 tok/s | **26.1 tok/s** (38.4 ms/t) | 34.6 tok/s (28.9 ms/t) | **3.11×** | 2.13 ms/t (LRU 83.6%) | **822 MiB** |
| **DSpark (`sd=3, N=4`), `k=512`** | — | **41.5 tok/s** (`acc=2.46`) | 51.0 tok/s (`acc=2.52`) | **4.77×** | **0.64 ms/t** (LRU 85.6%) | **632 MiB** |
| **DSpark (`sd=3, N=4`), `k=1024`** | — | **41.2 tok/s** (`acc=2.53`) | 51.0 tok/s (`acc=2.52`) | **4.90×** | **0.83 ms/t** (LRU 80.9%) | **666 MiB** |

- **6-Domain Long-Context KL Divergence vs Dense Q8_0 Oracle** (`768` tokens/config across LB-8K CodeRepo, Literary, ManyShot, LB-4K Dialogue, SWE-Agent ToolCall, LB-16K MultiDoc; [cluster_kv_multidomain_kl.json](cluster_kv_multidomain_kl.json)):

| Config (`Local 1K + Far Clusters`) | Mean KL | Median KL | p95 KL | p99 KL | Top-1 Agree ($p$) | Flip Rate | Top-5 Overlap | Mean AR tok/s | LRU Hit % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `k=256` `B=32` `cold=True` | 0.0086 | 0.0000 | 0.0339 | 0.1160 | 97.3% | 2.7% | 91.7% | 26.9 | **89.8%** |
| `k=512` `B=32` `cold=True` | 0.0038 | 0.0000 | 0.0173 | 0.0636 | 97.5% | 2.5% | 92.9% | 26.4 | 89.3% |
| `k=512` `B=16` `cold=True` | **0.0026** | **0.0000** | **0.0124** | **0.0367** | **98.0%** | **2.0%** | **93.4%** | 25.3 | 88.9% |
| **`k=1024` `B=32` `cold=True`** | **0.0018** | **0.0000** | **0.0078** | **0.0262** | **98.4%** | **1.6%** | **94.2%** | 25.6 | 85.6% |
| `k=1024` `B=32` `cold=False` | 0.0031 | 0.0000 | 0.0148 | 0.0315 | 98.3% | 1.7% | 92.9% | 27.1 | 85.5% |

- **End-to-End KL Divergence vs Dense FP16 KV Oracle** (`640` tokens/config across 5 real 4K–8K domains; [cluster_kv_vs_fp16_kl.json](cluster_kv_vs_fp16_kl.json)):

| System (all vs Dense FP16 KV Oracle) | Mean KL | Median KL | p95 KL | p99 KL | Top-1 Agree ($p$) | Flip Rate | Top-5 Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense Q8_0 KV | 0.0112 | 0.0001 | 0.0357 | 0.0886 | 98.0% | 2.0% | 91.4% |
| Q8_0 + `ClusterKV` (`k=512, B=16, cold=True`) | 0.0124 | 0.0001 | 0.0433 | 0.0931 | 97.3% | 2.7% | 90.1% |
| **Q8_0 + `ClusterKV` (`k=1024, B=32, cold=True`)** | **0.0082** | **0.0001** | **0.0391** | **0.0871** | **98.6%** | **1.4%** | **90.9%** |
| Q8_0 + `ClusterKV` (`k=1024, B=32, no-cold`) | 0.0091 | 0.0001 | 0.0398 | 0.1086 | 97.7% | 2.3% | 90.3% |

Combined `Q8_0 + ClusterKV (k=1024, B=32, cold=True)` achieved **`0.0082` mean KL (`0.0871` p99 KL, `98.6%` agreement)** against Dense FP16 KV — beating Dense Q8_0 KV (`0.0112`, thanks to FP16 Local-1K + FP32 4-way LSE sink merge) and staying 2×–6× below the `~0.015–0.05` mean (`~0.3–0.6` p99) KLD of `UD-Q4_K_M` weight quantization itself.

#### 5. 256K Host-Streamed Far/Near Prefill + Ringed DSpark + Fused CUDA `ClusterKV` Attention (`inkling_cluster_attend_f16`)

- **O(1)-VRAM Host-Streamed Far/Near Prefill** ([host_prefill_kv.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/host_prefill_kv.py), [decode_kv.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/decode_kv.py), [packed_attention.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/packed_attention.py), [transformers_forward.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/transformers_forward.py), [runtime.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/runtime.py)):
  - Keeps only a bounded `<= 2,048`-token Q8_0 Near window in VRAM (`4.25 MiB/layer` = `34.9 MiB` across all 8 full-attention layers forever) and evicts finished Far tokens (`distance >= 1,024`) to pinned Host RAM (`16.6 MiB / 1K` → `4.25 GiB` at 256K).
  - Streams Far Q8_0 blocks back in `2,048`-token double-buffered async H2D chunks on a dedicated `copy_stream` overlapped with GPU dequantization and unmasked FlashAttention-2, plus exact 3-way FP32 LSE merge (`Far + Near + virtual sink`).
  - Bypasses HF's `O(Q × K)` prefill masks (`_skip_hf_masks`, bitwise `0.000000` diff at 4K) so `chunk = 512` runs all the way to 256K (`max_ctx = 262,144`).
  - Ring-buffered DSpark full-attention layer 1 (`DSPARK_FULL_RING = 16,384`, cap `16,400` → `<= 64.1 MiB` forever; on-the-fly RoPE past `16,400`) in [dspark.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/dspark.py).
  - Streaming bounded-VRAM (`<= 32 MiB` K-means scratch) `LayerClusterKV.build_from_host_prefill()` with `max_clusters = 4096` and radial outlier-preserving splitting, immediately freeing each layer's prefill Host archive.
  - **Parity**: `100.0000%` byte-exact Q8_0 KV match on Layer 5 across 8K multi-block streaming (`cos = 0.99944`, `top1_eq = True` vs in-VRAM Far/Near); `< 2e-3` max diff vs exact FP32 attention across 10 chunks (`5,120` tokens) in `test_host_stream_prefill_exact_fp32_parity`.
- **Fused CUDA `ClusterKV` Attention Kernel (`inkling_cluster_attend_f16`)** ([attention_decode.cu](file:///home/lawrence-liu/projects/inference-engine/csrc/attention_decode.cu), [inkling.cpp](file:///home/lawrence-liu/projects/inference-engine/csrc/inkling.cpp), [cluster_kv.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/cluster_kv.py)):
  - Single-pass FP32 online-softmax CUDA kernel (`grid(H_q=24, T)`, 256 threads = 8 warps × 32 lanes, vectorized `half2` loads, 4 KiB shared memory) fusing: (1) Local ring with exact relative bias (zero `torch.cat`), (2) indirect Far-Hot VRAM LRU slab reads (eliminates `64 MB/step` VRAM gather copy), (3) Far-Cold cluster summaries reusing precomputed `q_dot_c + log_counts` (skipping cold V loads when `s <= m - 25`), and (4) learned virtual sink reduction.
  - Replaced per-step `pin_memory=True` allocations in `_lru_fetch` with reusable preallocated pinned/GPU transfer buffers.
  - **Kernel parity & microbenchmark**: `max_diff = 7.9e-6..3.7e-5` (`mean_diff = 1.3e-6`) vs PyTorch `ClusterKV.attend()` across `T=1`/`T=4` and `cold=True`/`False`; cuts 8-layer `attend()` from `11.18 ms/step` → **`3.06 ms/step` (`3.65×` faster)** for `T=4` DSpark (`1.43 ms` in the CUDA kernel itself).
- **End-to-End 16K–64K Benchmarks & 256K Scaling** (`expert_cache_mib = 6000`, `kv_cache_type = q8_0`, `spec_draft = 3`, `k = 1024, B = 32, cold = True`, RTX 3080 10 GiB):

| Config | Context | Prefill | Full Decode | Steady Decode | DSpark `acc` | Peak PyTorch VRAM | Quality (Needle@25% + Math) |
|---|---:|---:|---:|---:|---:|---:|---|
| 16K Dense Q8_0 Oracle (`sd=3`) | 16,402 | OOM (bucket > 16K) | — | — | — | OOM | — |
| 16K `ClusterKV` PyTorch (`sd=3`) | 16,402 | 421.5 tok/s | 35.7 tok/s | 40.6 tok/s | 2.72 | 786 MiB | PASS + PASS |
| **16K `ClusterKV` Fused CUDA (`sd=3`)** | **16,402** | **419.4 tok/s** | **39.4 tok/s** | **46.6 tok/s** (`+14.8%`) | **2.81** | **786 MiB** | **PASS + PASS** |
| 16K `ClusterKV` Fused CUDA (`AR, sd=0`) | 16,274 | 403.2 tok/s | 28.9 tok/s | **32.6 tok/s** (`+24.9%` vs `26.1`) | 1.00 | 698 MiB | PASS |
| 32K `ClusterKV` PyTorch (`sd=3`, NIAH) | 32,702 | **429.8 tok/s** (76.1s) | 24.1 tok/s | — | — | 1,373 MiB | PASS (`EMERALD-7492`) |
| 64K `ClusterKV` PyTorch (`sd=3`, NIAH) | 65,479 | **408.9 tok/s** (160.1s) | 22.8 tok/s | — | — | 844 MiB | PASS (`COBALT-5831`) |
| **64K `ClusterKV` Fused CUDA (`sd=3`)** | **66,362** | **407.3 tok/s** | **34.8 tok/s** | **44.0 tok/s** (`+93%`) | **2.68** | **821 MiB** | **PASS (`DELTA-8841`) + PASS (`2870`)** |
| **256K 8-Layer HostStream + ClusterKV Build** | **262,144** | — | — | — | — | **34.9 MiB** prefill / **296.1 MiB** post-build (`460 MiB` peak) | RSS `8.70 → 10.12 GiB` (`C=4096`, build `22.1s`) |

- **Verification**: `1/1 ctest`, `ruff check` clean, **`26/26` `uv run --locked pytest -q --gpu-parity`** passed.

## 20261201T023721Z-inkling-7e44c40c

- Status: completed
- Source commit: `2e62fdb3ef7a7d51bd36149291f84a3289508164`
- Engine: inkling · 2e62fdb3ef7a7d51bd36149291f84a3289508164 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 30 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 8192 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, Q8_0 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 3, dynamic expert cache 6200 MiB
- Experiment notes: Full 30-problem x 3-rep natural-stop AIME 2026 (Q8_0 KV, 6200 MiB dynamic expert cache, DSpark sd=3)
- [Detailed stats](20261201T023721Z-inkling-7e44c40c/stats.json)
- Mean throughput: 74.66 output tok/s
- pass@1: 66.7% (30 problems)
- pass@3: 76.7% (30 problems)

## 20261201T043647Z-inkling-c2f11f8b

- Status: completed
- Source commit: `b675b5ddf69c570cba281ffe89f4048f23996959`
- Engine: inkling · b675b5ddf69c570cba281ffe89f4048f23996959 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 30 requests per rep
- Settings: 1 reps, 3 loop passes, reasoning medium, cap 32768 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, Q8_0 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 3, dynamic expert cache 6000 MiB, ClusterKV (k=1024, cold=True, fused CUDA, 256K host-stream)
- Experiment notes: Standardized 256K deployment profile (6000 MiB, Q8_0 KV, ClusterKV k=1024 + mid-decode handoff@4096 + fused CUDA, DSpark sd=3): full 30-problem AIME 2026, 1 rep, 32K natural-stop cap
- [Detailed stats](20261201T043647Z-inkling-c2f11f8b/stats.json)
- Mean throughput: 58.08 output tok/s
- pass@1: 96.7% (30 problems)

#### 6. C++ Flat-Array LRU + Fused CUDA Routing/Dequant-Scatter + Fast Online Eviction (`ClusterFastPool` / `ClusterFastLayer`)

- **Root Cause Profile (`c2f11f8b` long-problem slowdown: `56.8` vs `78.3 tok/s`)**: Profiling the 8 full-attention `ClusterKV` layers at 12K context (`6000 MiB`, `q8_0`, `sd=3`) isolated **`+12.67 ms/step`** of overhead inside `ClusterKV` (`5.41 ms` eager routing + 8 `top_idx.tolist()` syncs + kernel, `3.79 ms` pure-Python `_lru_fetch` + CPU `index_select` + `index_copy_`, and `3.46 ms` online `evict_batch=64` eviction).
- **Optimizations** ([attention_decode.cu](file:///home/lawrence-liu/projects/inference-engine/csrc/attention_decode.cu), [cluster_lru.h](file:///home/lawrence-liu/projects/inference-engine/csrc/cluster_lru.h), [inkling.cpp](file:///home/lawrence-liu/projects/inference-engine/csrc/inkling.cpp), [cluster_kv.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/cluster_kv.py), [loop_graph.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/loop_graph.py)):
  - Added 4 fused CUDA kernels: `cluster_score_f32q_f16k_kernel` (reads FP32 `q` directly via `float4`), `cluster_topk_select_kernel` (single-kernel per-head top-M + `hot_mask` write), `dequant_scatter_q8_slabs_f16_kernel` (dequantizes missed Q8_0 slabs directly into `vram_k/v` slots, eliminating temp FP16 buffers & `index_copy_`), and `cluster_attend_f32q_f16kv_kernel` (direct FP32 `q` reads, writing directly into `LoopGraph`'s `c_aout_buf` via `attend_into`).
  - Moved per-layer LRU state (`cid_to_slot[8][4096]`, `slot_to_cid[8][64]`, `slot_age[8][64]`, `slab_counts[8][4096]`) and miss DMA staging (`ClusterFastPool` shared ~4.5 MiB pinned RAM + ~4.5 MiB VRAM across all 8 layers) into C++ `ClusterFastLayer.step()` with a single 1 KiB `ev_route`-synchronized D2H copy.
  - Increased `evict_batch` `64 → 256` (4× fewer evictions), switched host slab writes to direct NumPy array assignment, and pre-sized/exponentially grew cluster capacity (`c_cap >= 512`, `grow_by >= 256`).
- **Results** (standardized deployment profile: `expert_cache_mib=6000`, `kv_cache_type=q8_0`, `ClusterKV k=1024, B=32, B_max=64, C_max=4096, cold=True`, `mid_decode_threshold=4096`, `spec_draft=3`):

| Benchmark | Before (`dbc8aef`) | **After (`ClusterFastLayer`)** | Delta |
|---|---:|---:|---:|
| 8-Layer `T=4` Microbench (16K, warm / cycling misses) | 2.95 / 7.06 ms/step | **1.88 / 2.46 ms/step** | **1.56× / 2.87× faster** |
| 12K Full-Model `ClusterKV` Breakdown (`append` / `attend` / **total**) | 3.46 / 9.20 / **12.67 ms/step** | **0.63 / 2.38 / 3.01 ms/step** | **4.21× faster (`-9.66 ms/step`)** |
| AIME 2026 Problem #10 (handoff @ `4,096`, `7,163` tok, `\boxed{156}`) | 63.1 tok/s (`44.8 ms/step`) | **72.0 tok/s (`39.0 ms/step`)** | **`+14.1%` (`-5.8 ms/step`, fetch `0.25 ms/st`)** |
| 16K–17.6K Prompt (`sd=3`, full / steady decode, needle@25%) | 39.4 / 46.6 tok/s (`786 MiB`) | **46.4 / 48.6 tok/s (`634 MiB`)** | **`+17.8%` full (`fetch 0.57 ms/st`, PASS)** |
| 64K–76.1K Prompt (`sd=3`, full / steady decode, needle@25%) | 34.8 / 44.0 tok/s (`821 MiB`) | **39.5 / 43.8 tok/s (`701 MiB`)** | **`+13.5%` full @ +15% ctx (`fetch 0.78 ms/st`, PASS)** |

- **Verification**: `1/1 ctest`, `ruff check` clean, **`27/27` `uv run --locked pytest -v --gpu-parity`** passed (including new `test_cluster_fast_layer_cuda_parity_and_online_sync`).

#### 7. `inkling-serve` HTTP/SSE AIME 2026 Stress Test, `ClusterKV` Hot-Split `NaN` Fix & Agentic Multi-Turn Cache Hardening

- **Deployment & Stress Test** (standardized 256K profile: `--expert-cache-mib 6000 --kv-cache-type q8_0 --cluster-kv --spec-draft 3 --ctx-len 262144 --prefix-cache-mib 0 --disk-cache`, `default_max_tokens=32768`, `./prev_convos` 100 GiB LRU Radix Tree):
  - Stress-tested all 30 AIME 2026 problems sequentially as separate OpenAI HTTP/SSE sessions through `inkling-serve`.
  - Caught & fixed:
    1. **Hot-cluster split `NaN` propagation** ([cluster_kv.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/cluster_kv.py)): `vram_k/v` & `local_k/v` were `torch.empty`, and `_evict_local_batch` skipped `vram_sync` for split clusters even on post-split appends in the same 256-token batch (triggering `22 tok/s` + `NaN` token-0 loops on P15 & P24). Fixed by zero-initializing `local_k/v` & `vram_k/v`, invalidating split clusters in C++ `_fast_layer` and Python LRU, checking `still_hot` before `vram_sync`, and hardening `_merge_closest_cold_pair`.
    2. **Multi-turn OpenCode/agentic `ClusterKV` + stripped-thinking gaps** ([cluster_kv.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/cluster_kv.py), [runtime.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/runtime.py), [server.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/server.py)): cleared stale Python LRU dicts when `ClusterFastLayer` falls back to `_lru_fetch` (`tokens > 8` multi-turn prefill), added end-of-prompt disk checkpoints + `same_conv_stripped_thinking` guard so stripped `reasoning_content` still hits ~95–99% of prior prompt/ClusterKV state, and honored `tool_choice == "none"`.
- **Patched Re-Run Results (P15, P24, P28–P30 through `inkling-serve`, `0` NaNs across all disk snapshots)**:

| Problem | Tokens | Wall | E2E / Decode | Finish | Answer | Disk Snapshot Audit (`max_c`, `nan`) |
|---|---:|---:|---:|---|---|---|
| **P15** | 32,768 | 560.7s | **58.4 / 58.6 tok/s** (was 22.0) | `length` | `None` (gt `83`) | `790.9 MB`, `max_c=899`, `nan=0` |
| **P24** | 3,800 | 54.2s | **70.1 / 73.5 tok/s** (was 20.1) | `stop` | `669` (**PASS**) | — |
| **P28** | 17,301 | 311.8s | **55.5 / 55.7 tok/s** | `stop` | `107` (**PASS**) | `503.8 MB`, `max_c=442`, `nan=0` |
| **P29** | 28,731 | 505.2s | **56.9 / 57.1 tok/s** | `stop` | `157` (**PASS**) | `715.3 MB`, `max_c=763`, `nan=0` |
| **P30** | 29,156 | 481.1s | **60.6 / 60.9 tok/s** | `stop` | `393` (**PASS**) | `722.1 MB`, `max_c=754`, `nan=0` |

- **Combined 30-problem HTTP/SSE throughput** (25 clean `stop` + 5 patched): **`248,003` tokens in `3,923.7s` = `63.2 tok/s` aggregate E2E** (up from `58.1 tok/s` in `c2f11f8b`), **median E2E `68.84 tok/s`** (`min 55.50`, `max 75.37`). Disk offload added only `2.54s` total (~`0.63s` per ~30K `ClusterKV` snapshot).
- **Verification**: `1/1 ctest`, `ruff check` clean, **`36/36` `uv run --locked pytest -v --gpu-parity`** passed (including new regression tests `test_cluster_fast_layer_hot_split_same_batch_no_nan`, `test_cluster_fast_layer_mixed_decode_and_multiturn_prefill_parity`, `test_openai_server_single_gpu_thread_serialization`, and `test_opencode_agentic_multiturn_cluster_kv_and_stripped_thinking_parity`).

#### 8. Uncapped Natural-Stop SWE-Agent Multi-Turn Coding Benchmark (`inkling-serve`, Interleaved 4 Sessions × 7 Turns)

- **Workload & Profile**: `data/prefill/swe_agent_trajectories.jsonl` (4 real GitHub coding trajectories × 7 turns = **28 interleaved multi-turn requests**, `T1` of all 4 repos → `T2` → … → `T7`, up to `6,566` prompt tokens) run live through `inkling-serve` under the standardized 256K profile (`--expert-cache-mib 6000 --kv-cache-type q8_0 --cluster-kv --spec-draft 3 --ctx-len 262144 --default-max-tokens 32768 --prefix-cache-mib 0 --disk-cache`), `reasoning_effort="medium"`, `temperature=1.0`, **no `max_tokens` cap (natural stop)**.
- **Bug Caught & Fixed**: The initial interleaved run showed `0/24` disk hits (`superseded=27`) because [runtime.py](file:///home/lawrence-liu/projects/inference-engine/src/inference_engine/runtime.py) saved end-of-prompt checkpoints with `is_prefix_checkpoint=False`, causing the subsequent post-decode offload (`prompt + generated_thinking`) to supersede/delete the pre-decode prompt boundary whenever another session intervened. Fixed by saving end-of-prompt checkpoints with `is_prefix_checkpoint=True` (and lowering delta threshold `128 → 32`), plus regression test in [test_server_and_disk_cache.py](file:///home/lawrence-liu/projects/inference-engine/tests/test_server_and_disk_cache.py).
- **Results** ([swe_agent_server_eval.json](file:///home/lawrence-liu/projects/inference-engine/experiment_results/swe_agent_server_eval.json)):

| Metric (Interleaved 4 Sessions × 7 Turns, Natural Stop) | Before Fix | **After `is_prefix_checkpoint=True` Fix** |
|---|---:|---:|
| Turn 2+ Disk Cache Hit Rate | `0 / 24` (`0.0%`) | **`24 / 24` (`100.0%`)** |
| Turn 2+ Prompt Token Reuse (`cached / total`) | `0.0%` (`0 / 75,733`) | **`78.6%` (`59,555 / 75,733`; `74.6%` overall)** |
| Turn 2+ Median TTFT | `7,542 ms` | **`2,910 ms`** (`2.59×` faster; `T7 Azure 6.6K` `18.1s → 1.73s` = **`10.4×`**) |
| Turn 2+ Effective Prefill Throughput | `356.5 tok/s` | **`616.2 tok/s`** (`1.73×`) |
| Mean Disk Restore Latency (24 session switches) | — | **`147.7 ms/restore`** (`3.55s` total) |
| Coding / Agentic Decode Speed (median full / steady) | `46.9 / 55.6 tok/s` | **`46.6 / 49.0 tok/s`** (`mean 47.6 / 52.5 tok/s`) |
| Finish Reasons & Disk Snapshot NaN Audit | `21 stop, 7 tool_calls, 0 length` | **`21 stop, 7 tool_calls, 0 length` · `57` `.kvsnap` (`50` ClusterKV), `0` NaNs** |

## 20261202T083329Z-inkling-3ccd38c4

- Status: completed
- Source commit: `b284ee663f7fc35d5d9751f4c536ac1f4169f329`
- Engine: inkling · b284ee663f7fc35d5d9751f4c536ac1f4169f329 / libllama f5e6915c28f10330885fcb9243a93ae98d3115ab / transformers 5.24.1
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 3 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 32768 tokens
- Configuration: Transformers Inkling2LoopForCausalLM, packed ggml projections, loop experts + attention on GPU, Q8_0 KV, threads 8, execution async-graphs, attention flash, short convolution fused, RMSNorm fused, decode path native-moe, graph scope all-loops-attention, DSpark spec_draft 3, dynamic expert cache 6000 MiB, ClusterKV (k=1024, cold=True, fused CUDA, 256K host-stream)
- Experiment notes: Standardized 256K profile post-C++ LRU + hot-split NaN fix (3 problems x 3 reps, natural stop 32K cap)
- [Detailed stats](20261202T083329Z-inkling-3ccd38c4/stats.json)
- Mean throughput: 71.91 output tok/s
- pass@1: 100.0% (3 problems)
- pass@3: 100.0% (3 problems)
