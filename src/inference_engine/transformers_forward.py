"""Hugging Face Inkling forward with packed GGUF projections and explicit expert placement."""

import gc
import re
import sys
from functools import partial

import torch
from torch import nn
from transformers import DynamicCache, Inkling2LoopForCausalLM, Inkling2LoopTextConfig
from transformers.models.inkling2_loop import modeling_inkling2_loop as _inkling_mod

from .checkpoint import CHECKPOINT, ROOT

if not getattr(_inkling_mod.get_relative_distance, "_inkling_skip_wrapped", False):
    _orig_get_relative_distance = _inkling_mod.get_relative_distance

    def _fast_get_relative_distance(inputs_embeds, cache, is_sliding=False):
        if getattr(cache, "_skip_hf_masks", False):
            return None
        return _orig_get_relative_distance(inputs_embeds, cache, is_sliding=is_sliding)

    _fast_get_relative_distance._inkling_skip_wrapped = True
    _inkling_mod.get_relative_distance = _fast_get_relative_distance


class HalfKV(DynamicCache):
    def __init__(
        self, config, fp16_output=False, *, kv_cache_type="f16", quantize_q8=None
    ):
        super().__init__(config=config)
        if kv_cache_type not in ("f16", "q8_0"):
            raise ValueError(f"Unsupported kv_cache_type: {kv_cache_type}")
        self.fp16_output = fp16_output
        self.kv_cache_type = kv_cache_type
        self.quantize_q8 = quantize_q8

    def _quantize_q8(self, x):
        if self.quantize_q8 is None:
            raise RuntimeError("Q8_0 KV cache requires native _quantize_kv_q8")
        xc = x.float().contiguous()
        batch, heads, tokens, width = xc.shape
        if batch != 1 or width % 32 != 0 or not xc.is_cuda:
            raise ValueError(
                f"Incompatible tensor for Q8_0 KV quantization: {xc.shape}"
            )
        out = xc.new_empty((1, heads, tokens, (width // 32) * 34), dtype=torch.uint8)
        self.quantize_q8(
            xc.data_ptr(),
            out.data_ptr(),
            width,
            heads,
            tokens,
            torch.cuda.current_stream(xc.device).cuda_stream,
        )
        return out

    def update(self, key_states, value_states, layer_idx, **kwargs):
        if self.kv_cache_type == "q8_0":
            k_q8 = self._quantize_q8(key_states)
            v_q8 = self._quantize_q8(value_states)
            return super().update(k_q8, v_q8, layer_idx, **kwargs)
        key, value = super().update(
            key_states.half(), value_states.half(), layer_idx, **kwargs
        )
        if self.fp16_output:
            return key, value
        return key.to(key_states.dtype), value.to(value_states.dtype)


class PackedLinear(nn.Module):
    def __init__(self, store, name, width):
        super().__init__()
        self.store, self.name, self.width = store, name, width

    def forward(self, x):
        y = self.store.matmul(
            self.name, x.reshape(-1, 1, x.shape[-1]).contiguous(), None
        )
        return y[..., : self.width].reshape(*x.shape[:-1], self.width)


class PackedExperts(nn.Module):
    def __init__(self, store, layer, tensors, activation):
        super().__init__()
        self.store = store
        self.layer = layer
        self.has_cache = store.has_expert_cache()
        self.device = "cpu" if self.has_cache else ("cuda" if 6 <= layer < 18 else "cpu")
        self.prefix = f"blk.{layer}.ffn_"
        self.activate = ExpertActivation(
            activation, self.load_scale(tensors, "gate_up")
        )
        self.combine = ExpertOutput(self.load_scale(tensors, "down"))
        self.gate_cap = activation.gate_softcap.softcap
        self.up_cap = activation.up_softcap.softcap
        self.native = None

    def enable_native(self):
        if self.has_cache:
            return
        activate = getattr(self.activate, "inner", self.activate)
        combine = getattr(self.combine, "inner", self.combine)
        if (
            self.device == "cuda"
            and activate.scale is not None
            and combine.scale is not None
        ):
            self.native = (
                activate.scale,
                combine.scale,
                activate.activation.gate_softcap.softcap,
                activate.activation.up_softcap.softcap,
            )

    def load_scale(self, tensors, projection):
        scale = tensors.get(self.prefix + projection + "_exps.scale")
        return (
            None
            if scale is None
            else torch.from_numpy(scale.data.copy()).reshape(-1).to(self.device)
        )

    def forward(self, x, selected, weights):
        if self.has_cache and 1 <= x.shape[0] <= 512 and x.dtype == torch.float32 and x.is_cuda:
            ids = (
                selected
                if selected.dtype == torch.int32 and selected.is_contiguous()
                else selected.to(dtype=torch.int32).contiguous()
            )
            return self.store.cached_experts(
                self.layer,
                x.contiguous(),
                ids,
                weights.contiguous(),
                self.gate_cap,
                self.up_cap,
            )
        ids = selected.to(device=self.device, dtype=torch.int32).contiguous()
        if self.has_cache and self.device == "cpu":
            self.store.expert_cache_touch(self.layer, ids)
        if self.native is not None and 1 <= x.shape[0] <= 8 and x.dtype == torch.float32:
            return self.store.experts(
                self.prefix, x.contiguous(), ids, weights.contiguous(), *self.native
            )
        gate_up = self.store.matmul(
            self.prefix + "gate_up_exps.weight",
            x.to(self.device).unsqueeze(1).contiguous(),
            ids,
        )
        down = self.store.matmul(
            self.prefix + "down_exps.weight",
            self.activate(gate_up, ids).contiguous(),
            ids,
        )
        return self.combine(down, ids, weights.to(self.device)).to(x.device)


class ExpertActivation(nn.Module):
    def __init__(self, activation, scale):
        super().__init__()
        self.activation = activation
        self.register_buffer("scale", scale)

    def forward(self, gate_up, ids):
        if self.scale is not None:
            gate_up = gate_up * self.scale[ids.long()].unsqueeze(-1)
        return self.activation(*gate_up.chunk(2, dim=-1))


class ExpertOutput(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.register_buffer("scale", scale)

    def forward(self, down, ids, weights):
        if self.scale is not None:
            down = down * self.scale[ids.long()].unsqueeze(-1)
        y = down * weights.unsqueeze(-1)
        result = y[:, 0]
        for expert in range(1, y.shape[1]):
            result = result + y[:, expert]
        return result


class RowEmbedding(nn.Module):
    def __init__(self, tensor, norm, dequantize):
        super().__init__()
        self.tensor, self.norm, self.dequantize = tensor, norm, dequantize

    def forward(self, ids):
        rows = self.tensor.data[ids.cpu().numpy()]
        return self.norm(
            torch.from_numpy(self.dequantize(rows, self.tensor.tensor_type)).to(
                ids.device
            )
        )


def gguf_name(name, mapping):
    mapped = mapping.get_name(name, try_suffixes=(".weight", ".bias"))
    if mapped:
        if mapped.endswith((".weight", ".bias")):
            return mapped
        return mapped + (".bias" if name.endswith("correction_bias") else ".weight")
    _, _, layer, local = name.split(".", 3)
    prefix = f"blk.{layer}."
    gate = re.fullmatch(
        r"(q|k|v|mlp)_message_gate\.(down_proj|forget_gate_proj|message_gate_proj)\.weight",
        local,
    )
    if gate:
        kind = "ffn" if gate[1] == "mlp" else gate[1]
        op = {
            "down_proj": "down",
            "forget_gate_proj": "forget",
            "message_gate_proj": "gain",
        }[gate[2]]
        return f"{prefix}loop_{kind}_ctrl_{op}.weight"
    path = local.removeprefix("self_attn.")
    attn = {
        "o_proj.gate_proj.weight": "gate",
        "o_proj.linear.weight": "output",
        "q_proj.norm.scale": "q_clip",
        "relative_position_bias.proj": "rel_bias",
        "relative_position_bias.linear.weight": "rel",
        "relative_position_bias.norm.scale": "rel_clip",
    }
    for channel in ("q", "k", "v"):
        attn[f"{channel}_proj.linear.weight"] = channel
        for conv in ("conv1d.weight", "static_weight"):
            attn[f"{channel}_proj.sconv.{conv}"] = channel + "_conv"
        attn[f"{channel}_proj.sconv.weight_proj.weight"] = channel + "_conv_proj"
    return prefix + "attn_" + attn[path] + ".weight"


def load_model(store):
    sys.path.insert(0, str(ROOT / "baselines/llama.cpp/gguf-py"))
    from gguf import MODEL_ARCH, GGUFReader, TensorNameMap, dequantize

    reader = GGUFReader(str(CHECKPOINT))
    tensors = {t.name: t for t in reader.tensors}
    # The locked Transformers class defaults describe this exact Mini checkpoint.
    config = Inkling2LoopTextConfig(attn_implementation="eager")
    mapping = TensorNameMap(MODEL_ARCH.INKLING2_LOOP, config.num_hidden_layers)
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(config)
    for i, layer in enumerate(model.model.layers):
        layer.mlp.experts = PackedExperts(store, i, tensors, layer.mlp.experts.act_fn)
    norm = model.model.embed_tokens.embed_norm
    embed = RowEmbedding(tensors["token_embd.weight"], norm, dequantize)
    # Load the embedding norm before replacing the embedding module.
    norm.weight = nn.Parameter(
        torch.from_numpy(tensors["token_embd_norm.weight"].data.copy()).cuda(),
        requires_grad=False,
    )
    model.model.embed_tokens = embed
    for name, target in list(model.named_parameters()) + list(model.named_buffers()):
        if not target.is_meta:
            continue
        parent, attr = name.rsplit(".", 1)
        module = model.get_submodule(parent)
        if name == "model.message_input.query":
            value = torch.stack(
                [
                    torch.from_numpy(
                        tensors[f"blk.{i}.loop_msg_query.weight"].data.copy()
                    )
                    for i in range(6, 18)
                ]
            )
        else:
            key = gguf_name(name, mapping)
            t = tensors[key]
            if isinstance(module, nn.Linear) and t.tensor_type.name != "F32":
                model.set_submodule(parent, PackedLinear(store, key, target.shape[0]))
                continue
            value = torch.from_numpy(dequantize(t.data, t.tensor_type).copy())
            if name.endswith("relative_position_bias.proj"):
                value = value.T
            elif name.endswith("static_weight"):
                value = value.T.flip(0)
            elif name.endswith("conv1d.weight"):
                value = value.unsqueeze(1)
            elif name.endswith(".query") and target.ndim == 1:
                value = value.squeeze(0)
        if value.shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {name}: {value.shape} vs {target.shape}"
            )
        value = value.contiguous().cuda()
        setattr(
            module,
            attr,
            nn.Parameter(value, requires_grad=False)
            if isinstance(target, nn.Parameter)
            else value,
        )
    return model.eval()


class TransformersForward:
    def __init__(
        self,
        store,
        execution="eager",
        attention="flash",
        graph_scope="module",
        *,
        kv_cache_type="f16",
        quantize_q8=None,
    ):
        from .attention import install_attention

        self.attention = attention
        self.kv_cache_type = kv_cache_type
        self.store = store
        self.loop_graph = None
        self.cache_factory = (
            partial(HalfKV, kv_cache_type=kv_cache_type, quantize_q8=quantize_q8)
            if kv_cache_type != "f16"
            else HalfKV
        )
        self.cache = None
        self.dspark_taps = None
        self.last_feats = None
        torch.set_num_threads(8)
        self.model = load_model(store)
        install_attention(self.model, store, attention)
        if execution in ("async", "async-graphs"):
            store.enable_async()
        if execution in ("graphs", "async-graphs"):
            from .decode_graphs import install_decode_graphs

            install_decode_graphs(self.model, graph_scope)
        self.reset()

    def enable_dspark_taps(self):
        if self.dspark_taps is not None:
            return
        taps = {}
        self.dspark_taps = taps
        layers = self.model.model.layers

        def wrap_layer(idx, expected_offset, visit_id):
            orig = layers[idx].forward

            def wrapped(hidden_states, *args, **kwargs):
                if kwargs.get("cache_offset", 0) == expected_offset:
                    taps[visit_id] = hidden_states[0]
                return orig(hidden_states, *args, **kwargs)

            layers[idx].forward = wrapped

        # Visits 5 (blk.5), 23 (blk.11 pass 2, offset 18), 41 (blk.17 pass 3, offset 30).
        wrap_layer(5, 0, 5)
        wrap_layer(11, 18, 23)
        wrap_layer(17, 30, 41)

        orig_norm = self.model.model.norm.forward

        def wrapped_norm(hidden_states):
            out = orig_norm(hidden_states)
            taps[48] = out[0]
            return out

        self.model.model.norm.forward = wrapped_norm

    def reset(self):
        if self.dspark_taps is not None:
            self.dspark_taps.clear()
        if self.cache is not None:
            if hasattr(self.cache, "loop_plan"):
                self.cache.loop_plan = None
            if hasattr(self.cache, "attention_plans"):
                self.cache.attention_plans.clear()
            if hasattr(self.cache, "fused_plans"):
                self.cache.fused_plans.clear()
            if hasattr(self.cache, "conv_snapshots"):
                self.cache.conv_snapshots.clear()
            if hasattr(self.cache, "slots"):
                self.cache.slots.clear()
            if getattr(self.cache, "cluster_kv", None) is not None:
                self.cache.cluster_kv.reset()
            if getattr(self.cache, "host_prefill", None) is not None:
                self.cache.host_prefill.reset()
        self.cache = None
        self.last = None
        self.last_feats = None
        if self.loop_graph is not None:
            self.loop_graph.pool = torch.cuda.graph_pool_handle()
        gc.collect()
        torch.cuda.empty_cache()
        self.cache = self.cache_factory(
            config=self.model.config, fp16_output=self.attention == "flash"
        )

    def begin_decode(self):
        if hasattr(self.cache, "_prefill_mask_buf"):
            self.cache._prefill_mask_buf = None
        if hasattr(self.cache, "_far_kv_buf"):
            self.cache._far_kv_buf = None
        if (
            getattr(self.cache, "cluster_kv", None) is not None
            and not self.cache.cluster_kv.active
        ):
            self.cache.cluster_kv.build_from_cache(self.cache)
        if hasattr(self.cache, "slots"):
            self.cache.enabled = True
        torch.cuda.empty_cache()

    def _collect_feats(self):
        if self.dspark_taps is None:
            return None
        return torch.stack(
            [
                self.dspark_taps[5],
                self.dspark_taps[23],
                self.dspark_taps[41],
                self.dspark_taps[48],
            ],
            dim=1,
        )

    @torch.inference_mode()
    def decode(self, tokens, want_logits=True):
        if self.dspark_taps is not None:
            self.dspark_taps.clear()
        if self.store.has_expert_cache():
            self.store.expert_cache_step()
        cache_enabled = getattr(self.cache, "enabled", False)
        if self.loop_graph is not None and cache_enabled and 1 <= len(tokens) <= 8:
            self.loop_graph.begin(self.cache)
            if want_logits:
                fused = self.loop_graph.run_fused_verify(
                    self.model,
                    self.cache,
                    tokens,
                    want_feats=self.dspark_taps is not None,
                )
                if fused is not None:
                    logits_buf, feats_buf = fused
                    self.last = logits_buf[-1]
                    self.last_feats = feats_buf
                    self.loop_graph.active_cache = None
                    self.cache.loop_outputs = None
                    torch.cuda.synchronize()
                    return
        ids = torch.tensor([tokens], device="cuda")
        skip_masks = (
            not cache_enabled
            and len(tokens) > 1
            and getattr(self, "skip_hf_prefill_masks", False)
        )
        attn_mask_arg = (
            {"full_attention": None, "sliding_attention": None, "linear_attention": None}
            if skip_masks
            else None
        )
        if skip_masks:
            self.cache._skip_hf_masks = True
        try:
            if want_logits:
                self.last = self.model(
                    input_ids=ids,
                    attention_mask=attn_mask_arg,
                    cache=self.cache,
                    use_cache=True,
                    logits_to_keep=1,
                ).logits[0, -1]
            else:
                self.model.model(
                    input_ids=ids,
                    attention_mask=attn_mask_arg,
                    cache=self.cache,
                    use_cache=True,
                )
                self.last = None
            self.last_feats = self._collect_feats()
            if (
                want_logits
                and cache_enabled
                and 1 <= len(tokens) <= 8
                and hasattr(self.cache, "fused_warmed")
            ):
                self.cache.fused_warmed.add(len(tokens))
        finally:
            if skip_masks and self.cache is not None:
                self.cache._skip_hf_masks = False
            if self.loop_graph is not None:
                self.loop_graph.active_cache = None
                self.cache.loop_outputs = None
        torch.cuda.synchronize()

    @torch.inference_mode()
    def decode_verify(self, tokens):
        if self.dspark_taps is not None:
            self.dspark_taps.clear()
        cache_enabled = getattr(self.cache, "enabled", False)
        if cache_enabled and self.store.has_expert_cache():
            self.store.expert_cache_step()
        if hasattr(self.cache, "recording_conv_snapshots"):
            self.cache.recording_conv_snapshots = len(tokens) > 1
        if self.loop_graph is not None and cache_enabled and 1 <= len(tokens) <= 8:
            self.loop_graph.begin(self.cache)
            try:
                fused = self.loop_graph.run_fused_verify(
                    self.model,
                    self.cache,
                    tokens,
                    want_feats=self.dspark_taps is not None,
                )
            except Exception:
                if hasattr(self.cache, "recording_conv_snapshots"):
                    self.cache.recording_conv_snapshots = False
                self.loop_graph.active_cache = None
                self.cache.loop_outputs = None
                raise
            if fused is not None:
                logits_buf, feats_buf = fused
                self.last = logits_buf[-1]
                self.last_feats = feats_buf
                if hasattr(self.cache, "recording_conv_snapshots"):
                    self.cache.recording_conv_snapshots = False
                self.loop_graph.active_cache = None
                self.cache.loop_outputs = None
                torch.cuda.synchronize()
                return logits_buf, feats_buf
        ids = torch.tensor([tokens], device="cuda")
        try:
            logits = self.model(
                input_ids=ids,
                cache=self.cache,
                use_cache=True,
                logits_to_keep=len(tokens),
            ).logits[0]
            self.last = logits[-1]
            self.last_feats = self._collect_feats()
            if (
                self.cache.enabled
                and 1 <= len(tokens) <= 8
                and hasattr(self.cache, "fused_warmed")
            ):
                self.cache.fused_warmed.add(len(tokens))
        finally:
            if hasattr(self.cache, "recording_conv_snapshots"):
                self.cache.recording_conv_snapshots = False
            if self.loop_graph is not None:
                self.loop_graph.active_cache = None
                self.cache.loop_outputs = None
        torch.cuda.synchronize()
        return logits, self.last_feats

    @torch.inference_mode()
    def rollback_to(self, new_seen, keep_index, block_tokens):
        self.cache.rollback_to(new_seen, keep_index, block_tokens)

    def logits(self):
        return self.last.cpu().numpy()

    def sample(self, temperature=1.0):
        if temperature <= 0.0:
            return int(self.last.argmax(-1).item())
        return torch.multinomial((self.last / temperature).softmax(-1), 1).item()

    def tokenize(self, text, special):
        return self.store.tokenize(text, special)

    def chat_template(self):
        return self.store.chat_template()

    def is_end(self, token):
        return self.store.is_end(token)

    def piece(self, token):
        return self.store.piece(token)
