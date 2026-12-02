# TinyLoop OpenAI-Compatible Server (`tinyloop-serve`)

A single-command, batch-size-1 OpenAI-compatible HTTP server for `thinkingmachines/Inkling-2-Mini` powered by **TinyLoop**, designed for **OpenWebUI**, **OpenCode**, and any OpenAI SDK client.

## Quick Start

From the repository root (after building `build/_inkling.so`):

```sh
uv run --locked tinyloop-serve
```

*(Equivalently: `uv run --locked tinyloop serve`, `uv run --locked inkling-serve` [alias], or `uv run --locked python -m inference_engine.server`.)*

With zero arguments, the server launches in the **standardized 256K deployment profile**:
- **API**: `http://0.0.0.0:8000/v1` (`GET /v1/models`, `POST /v1/chat/completions`, `GET /health`)
- **Context length**: `262,144` tokens (`--ctx-len 262144`)
- **GPU Expert Cache**: `6,000 MiB` dynamic 2-slab cache across all 24 layers
- **KV Cache**: `q8_0` + `ClusterKV` (`k=1024, B=32, B_max=64, C_max=4096, cold=True`, C++ LRU + fused CUDA routing/attention, O(1)-VRAM Host-Streamed 256K prefill + mid-decode handoff at `4,096` tokens)
- **Speculative Decoding**: Ringed DSpark (`--spec-draft 3`) with lossless verifier rejection sampling
- **Session Offload**: Bounded **100 GiB on-disk LRU Radix Tree** at `./prev_convos` (`--disk-cache`, `--prefix-cache-mib 0` so Host RAM stays free for 256K context)

---

## Startup Fail-Fast Memory Checks & Pre-Allocation

Before loading weights, `tinyloop-serve` computes exact itemized budgets for:
1. **GPU VRAM** — base weights + packed projections + expert cache + DSpark + SWA KV + Full KV (`O(1)` when `--cluster-kv` is on, linear in `--ctx-len` when off) + CUDA graph & scratch headroom.
2. **Host CPU RAM** — runtime working set + worst-case `HostStreamPrefill` / `ClusterKV` pinned slabs at `--ctx-len` + optional `--prefix-cache-mib` + OS floor (`1.5 GiB`).
3. **Disk Space** — checks usable space at `--disk-cache-dir` against `--disk-cache-gb` (accounting for existing cache bytes minus a `2 GiB` OS floor).

If **any** resource cannot fit `--ctx-len`, startup exits immediately with an itemized breakdown. After loading, the server warms up CUDA graphs (`T=1` & `T=4`), initializes `ClusterFastPool`, and verifies/holds worst-case GPU KV headroom upfront so runtime requests cannot OOM.

---

## On-Disk LRU Radix Tree (`./prev_convos`)

Because Inkling-2-Mini is a hybrid model (8 full-attention layers + 16 SWA rings + 192 ShortConv FP32 states + DSpark), resuming a conversation requires its exact hybrid checkpoint.

- **Live continuation (`0 ms`)**: Consecutive turns in the active conversation continue directly in VRAM/live memory with zero disk I/O.
- **Session switch offload**: When a different conversation arrives, the outgoing session (both `< 4K` dense Q8_0 and `>= 4K` compact `ClusterKV`) is atomically saved to `./prev_convos/<id>.kvsnap` and indexed in `./prev_convos/radix_index.json`. Graceful server shutdown (`Ctrl+C` / `SIGTERM`) also flushes the active session.
- **Radix Tree prefix sharing**: System prompts + tool declarations are auto-checkpointed at the first `<|message_user|>` boundary (`is_prefix_checkpoint=True`) so new sessions sharing the same system prompt/tools match in $O(L)$ and skip prefilling them.
- **Linear turn superseding**: Extending an unbranched conversation replaces its earlier turn's file instead of duplicating every turn on disk.
- **Bounded LRU eviction**: When usage would exceed `--disk-cache-gb` (default `100 GiB`), the least-recently-used leaf snapshots are **permanently deleted** until within budget. Old evicted sessions transparently fall back to normal prefill when revisited.

Toggle off completely with `--no-disk-cache`.

---

## Connecting Clients

### OpenWebUI
Install OpenWebUI in its own isolated `uv` Python 3.11 tool environment (so its dependencies never conflict with this repo's locked PyTorch/Transformers environment):

```sh
uv tool install --python 3.11 open-webui
```

Launch OpenWebUI with `CUDA_VISIBLE_DEVICES=""` (so OpenWebUI's embedding/helper models use **0 MiB** of RTX 3080 VRAM), pre-wired to `tinyloop-serve`, and with all background helper LLM calls disabled (so your active chat stays in VRAM for `0 ms` multi-turn continuation and titles simply use the first user message):

```sh
CUDA_VISIBLE_DEVICES="" \
OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 \
OPENAI_API_KEY=local \
ENABLE_OLLAMA_API=false \
ENABLE_PERSISTENT_CONFIG=false \
ENABLE_TITLE_GENERATION=false \
ENABLE_TAGS_GENERATION=false \
ENABLE_FOLLOW_UP_GENERATION=false \
ENABLE_SEARCH_QUERY_GENERATION=false \
ENABLE_RETRIEVAL_QUERY_GENERATION=false \
ENABLE_AUTOCOMPLETE_GENERATION=false \
open-webui serve --port 3000
```

Then open `http://localhost:3000` and select `inkling-2-mini`. Thinking tokens stream natively in `delta.reasoning_content`.

*(You can also toggle these off permanently in the UI under **Admin Panel → Settings → Interface** → Title / Follow-Up / Tags / Search / Retrieval Generation.)*

*(If you run OpenWebUI in Docker or manually configure it instead: go to **Admin Panel → Settings → Connections → OpenAI API**, set URL to `http://<host-ip>:8000/v1` and API Key to any non-empty string unless `--api-key` is set.)*

### OpenCode (`opencode.json`)
Add a custom OpenAI-compatible provider to your `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "tinyloop": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "TinyLoop Local",
      "options": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "local"
      },
      "models": {
        "inkling-2-mini": {
          "name": "Inkling-2-Mini (256K)",
          "tool_call": true,
          "reasoning": true,
          "limit": {
            "context": 262144,
            "output": 32768
          }
        }
      }
    }
  }
}
```

Native Inkling-2-Mini tool declarations (`tools`), multi-turn `role: "tool"` messages, streaming `delta.tool_calls` + `finish_reason: "tool_calls"`, `stream_options.include_usage` (with `cached_tokens`), and `Ctrl+C` mid-stream cancellation all work out of the box.

### `curl` Smoke Test

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "What is 17 * 23?"}],
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

---

## CLI Arguments Reference

### Server & API
| Flag | Default | Description |
|---|---:|---|
| `--host` | `0.0.0.0` | Bind host address |
| `--port` | `8000` | Bind TCP port |
| `--model-id` | `inkling-2-mini` | Model ID advertised by `GET /v1/models` |
| `--api-key` | `None` | Optional Bearer API key (when unset, accepts any or no key) |
| `--ctx-len` | `262144` | Max context window in tokens (validated fail-fast at startup) |
| `--default-max-tokens` | `32768` | Default output token cap when omitted by client (clamped to remaining context) |
| `--reasoning-effort` | `medium` | Default reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) |
| `--reasoning-format` | `reasoning_content` | Emit thinking via `reasoning_content` (OpenWebUI/OpenCode) or inline `<think>` tags (`think_tags`) |
| `--skip-warmup` | `False` | Skip startup CUDA graph warmup & GPU KV headroom reservation |

### Session & Prefix Caching
| Flag | Default | Description |
|---|---:|---|
| `--disk-cache` / `--no-disk-cache` | `True` | Toggle bounded on-disk LRU Radix Tree session cache |
| `--disk-cache-dir` | `./prev_convos` | Directory for persisted `.kvsnap` files and `radix_index.json` |
| `--disk-cache-gb` | `100.0` | Maximum disk budget in GiB (checked at startup; oldest leaves permanently evicted) |
| `--prefix-cache-mib` | `0` | Optional pinned host-RAM prefix cache in MiB (`0` keeps Host RAM free for 256K context) |

### Runtime & Deployment Profile Overrides
| Flag | Default | Description |
|---|---:|---|
| `--expert-cache-mib` | `6000` | Dynamic 2-slab GPU expert cache budget in MiB (`0` uses static 12-loop placement) |
| `--kv-cache-type` | `q8_0` | KV cache precision (`q8_0` or `f16`) |
| `--cluster-kv` / `--no-cluster-kv` | `True` | Enable ClusterKV + 256K Host-Streamed prefill + mid-decode handoff |
| `--cluster-top-k` | `1024` | Target active far tokens per head in ClusterKV |
| `--cluster-mid-decode-threshold` | `4096` | Token threshold for dense → ClusterKV handoff (`0` disables mid-decode handoff) |
| `--spec-draft` | `3` | DSpark speculative draft tokens per step (`0` disables speculative decoding) |
| `--spec-conf` | `0.0` | Lossless DSpark cumulative confidence gate (`0.0` disables dynamic bucketing) |
| `--prefetch-k` | `0` | Predicted uncached experts to prefetch per layer (`0..8`) |
| `--execution` | `None` | Execution mode override (`eager`, `async`, `graphs`, `async-graphs`) |
| `--attention` | `flash` | Attention backend (`flash`, `eager`, `eager-fp16-mask`) |
| `--short-conv` | `None` | Short convolution implementation (`torch`, `fused`) |
| `--rms-norm` | `None` | RMSNorm implementation (`torch`, `fused`) |
| `--graph-scope` | `None` | CUDA graph scope (`module`, `experts`, `first-loop`, `all-loops`, `all-loops-attention`) |
| `--decode-path` | `None` | Decode path (`torch`, `packed`, `shared`, `attention`, `native-moe`) |

### Supported `/v1/chat/completions` Request Fields
- `messages` (supports `system`, `developer` → `system`, `user`, `assistant`, `tool`, string or multimodal text-part arrays, `tool_calls`, `reasoning_content`)
- `tools` (OpenAI function tool schemas → Inkling native `tool_declare` & `<|content_invoke_tool_json|>` parsing)
- `stream`, `stream_options: {"include_usage": true}`
- `max_tokens` / `max_completion_tokens`, `reasoning_effort`
- `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stop` (string or list)
- **Not yet supported**: constrained JSON grammar decoding (`response_format: {"type": "json_schema" | "json_object"}`).
