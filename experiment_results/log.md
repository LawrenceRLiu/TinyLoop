# Inference experiments

Each entry records the code revision measured, engine and checkpoint pins, run settings, and a link to the per-request results. Find the corresponding result commit with `git log -- experiment_results/<run-id>/stats.json`. Use the notes field to name the comparison run and state the hypothesis or ablation.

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
