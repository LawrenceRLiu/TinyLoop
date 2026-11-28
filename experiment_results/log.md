# Inference experiments

Each entry records the code revision measured, engine and checkpoint pins, run settings, and a link to the per-request results. Find the corresponding result commit with `git log -- experiment_results/<run-id>/stats.json`. Use the notes field to name the comparison run and state the hypothesis or ablation.



## Full AIME 2026 and startup depth sweep

The full comparison uses all 30 problems, three repetitions per configuration, one active request, medium reasoning, temperature 1.0, top-p 1.0, top-k 0, min-p 0.0, and an 8,192-token cap. Both servers use the same pinned GGUF, 12,288-token context, FP16 KV, and fresh prompt state. Stock uses upstream automatic fit, default batching, and default operation placement. Tuned uses the loop-first expert placement and 64-token physical prefill batch documented in the README. This compares two complete configurations. The results cannot isolate the impact of each changed flag.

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

The initial greedy and fixed-seed runs were interrupted and saved as pilots. The sampled comparison leaves seed selection to the server and reports pass@1 and pass@3. The benchmark queue runs tuned at depth 3, stock at depth 3, and a tuned two-pass ablation. The shipped checkpoint is designed for three passes. The startup probes above characterize runtime limits. They do not establish valid inference settings for this checkpoint. Four- and five-pass full runs were dropped. The two-pass run changes the computation and may change accuracy and generation length. Compare engines at three passes when judging lossless speedups.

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

## 20261128T003926Z-llama.cpp-6d2334f5

- Status: interrupted
- Source commit: `82a2146370077669b918d78903af77d5052cb286`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 30 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 8192 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18081 --parallel 1 --ctx-size 12288 --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-ui --log-verbosity 4 --batch-size 512 --ubatch-size 64 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --threads 8 --threads-batch 8 --override-tensor '^blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'
- Experiment notes: tuned-experts, 3 architectural passes, 406 MiB free VRAM at startup.
- [Detailed stats](20261128T003926Z-llama.cpp-6d2334f5/stats.json)
- Error: `KeyboardInterrupt: `

## 20261128T004338Z-llama.cpp-ddce5753

- Status: interrupted
- Source commit: `936728118ec5bbb26a9ca9419b6ea45504225489`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 30 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 8192 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18081 --parallel 1 --ctx-size 12288 --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-ui --log-verbosity 4 --batch-size 512 --ubatch-size 64 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --threads 8 --threads-batch 8 --override-tensor '^blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'
- Experiment notes: tuned-experts-sampled, 3 architectural passes, 665 MiB free VRAM at startup.
- [Detailed stats](20261128T004338Z-llama.cpp-ddce5753/stats.json)
- Error: `KeyboardInterrupt: `

## 20261128T004528Z-llama.cpp-26f29492

- Status: interrupted
- Source commit: `03c2859b34268cc958737202ed2897a12a247676`
- Engine: llama.cpp · f5e6915c28f10330885fcb9243a93ae98d3115ab
- Checkpoint: unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf@8078d149286eec7193795413b9e0643da6d11fa1
- Dataset: data/aime2026/data/train-00000-of-00001.parquet · 30 requests per rep
- Settings: 3 reps, 3 loop passes, reasoning medium, cap 8192 tokens
- Configuration: baselines/llama.cpp/build/bin/llama-server -m baselines/models/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port 18081 --parallel 1 --ctx-size 12288 --cache-type-k f16 --cache-type-v f16 --cache-ram 0 --no-cache-prompt --no-context-shift --no-ui --log-verbosity 4 --batch-size 512 --ubatch-size 64 --n-gpu-layers 99 --fit off --no-op-offload --flash-attn on --threads 8 --threads-batch 8 --override-tensor '^blk\.([0-5]|1[89]|2[0-3])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'
- Experiment notes: tuned-experts-sampled, 3 architectural passes, 651 MiB free VRAM at startup.
- [Detailed stats](20261128T004528Z-llama.cpp-26f29492/stats.json)
- Error: `KeyboardInterrupt: `
