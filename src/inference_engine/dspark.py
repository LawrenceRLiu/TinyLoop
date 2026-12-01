"""DSpark (DFlash + Markov RNN head) speculative drafter for Inkling-2-Mini."""

import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import DSPARK_CHECKPOINT, ROOT, verify_dspark

TARGET_VISITS = (5, 23, 41, 48)
DSPARK_NUM_LAYERS = 3
DSPARK_HIDDEN = 2304
DSPARK_HEADS = 24
DSPARK_KV_HEADS = 8
DSPARK_HEAD_DIM = 128
DSPARK_ROPE_BASE = 1_000_000.0
DSPARK_RMS_EPS = 1e-6
DSPARK_SWA_PATTERN = (True, False, True)
DSPARK_SWA_WINDOW = 1025
DSPARK_SWA_RING = DSPARK_SWA_WINDOW - 1
DSPARK_SWA_CAP = DSPARK_SWA_RING + 16
DSPARK_FULL_RING = 16384
DSPARK_FULL_CAP = DSPARK_FULL_RING + 16
DSPARK_ROPE_TABLE_CAP = 16400
DSPARK_SOFTCAP = 30.0
DSPARK_BLOCK_SIZE = 8
DSPARK_VOCAB = 200058


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = DSPARK_RMS_EPS) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _bf16_tensor(gguf_tensor, device: str) -> torch.Tensor:
    # GGUF BF16 stores raw 16-bit big-endian/little-endian uint16 words matching PyTorch bfloat16.
    arr = gguf_tensor.data.view(np.uint16).reshape(int(gguf_tensor.shape[1]), int(gguf_tensor.shape[0]))
    t = torch.from_numpy(arr.copy()).view(torch.bfloat16)
    return t.to(device) if device != "cpu" else t


def _f32_tensor(gguf_tensor, device: str = "cuda") -> torch.Tensor:
    shape = tuple(int(d) for d in reversed(gguf_tensor.shape))
    arr = np.asarray(gguf_tensor.data, dtype=np.float32).reshape(shape)
    return torch.from_numpy(arr.copy()).to(device)


def _pack_q8_0(w_cpu: torch.Tensor) -> bytes:
    """Pack a contiguous 2D [rows, cols] tensor (cols % 32 == 0) into ggml Q8_0 bytes."""
    rows, cols = w_cpu.shape
    assert cols % 32 == 0
    wf = w_cpu.float().view(rows, cols // 32, 32)
    amax = wf.abs().amax(dim=-1)  # [rows, nb]
    d = amax / 127.0
    inv_d = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    qs = (wf * inv_d.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    d_bytes = d.half().numpy().view(np.uint8).reshape(rows, cols // 32, 2)
    q_bytes = qs.numpy().view(np.uint8)
    return np.concatenate([d_bytes, q_bytes], axis=-1).tobytes()


class DSparkDrafter:
    """3-layer DFlash block drafter with Inkling-2-Mini's Markov RNN head."""

    def __init__(self, store, target_model, path=DSPARK_CHECKPOINT, max_ctx=65536):
        verify_dspark(path)
        sys.path.insert(0, str(ROOT / "baselines/llama.cpp/gguf-py"))
        from gguf import GGUFReader

        self.store = store
        self.embed_tensor = target_model.model.embed_tokens.tensor
        self.embed_dequant = target_model.model.embed_tokens.dequantize
        self.lm_head = target_model.lm_head
        self.max_ctx = max_ctx

        reader = GGUFReader(str(path))
        tensors = {t.name: t for t in reader.tensors}

        # Load the 27 Q8_0 projection matrices compactly into ggml VRAM (~264 MiB),
        # fusing (q,k,v), (k_ctx,v_ctx), and (gate,up) along output rows (zero extra VRAM,
        # cuts Q8_0 projection calls per draft+inject step from 27 -> 15).
        def _add_fused(prefix: str, out_name: str, parts: tuple[str, ...]) -> tuple[str, tuple[int, ...]]:
            raw_parts = []
            widths = []
            ne0 = None
            for p in parts:
                t = tensors[prefix + p + ".weight"]
                if ne0 is None:
                    ne0 = int(t.shape[0])
                assert int(t.shape[0]) == ne0
                widths.append(int(t.shape[1]))
                raw_parts.append(t.data.tobytes())
            key = f"dspark.{prefix}{out_name}.weight"
            store.add_q8_weight(key, b"".join(raw_parts), ne0, sum(widths))
            return key, tuple(widths)

        self.layer_weights = []
        for il in range(DSPARK_NUM_LAYERS):
            prefix = f"blk.{il}."
            qkv_key, qkv_widths = _add_fused(prefix, "attn_qkv", ("attn_q", "attn_k", "attn_v"))
            kv_ctx_key, kv_ctx_widths = _add_fused(prefix, "attn_kv_ctx", ("attn_k_ctx", "attn_v_ctx"))
            gate_up_key, gate_up_widths = _add_fused(prefix, "ffn_gate_up", ("ffn_gate", "ffn_up"))
            out_key, _ = _add_fused(prefix, "attn_output", ("attn_output",))
            down_key, _ = _add_fused(prefix, "ffn_down", ("ffn_down",))

            self.layer_weights.append(
                {
                    "attn_qkv": qkv_key,
                    "qkv_widths": qkv_widths,
                    "attn_kv_ctx": kv_ctx_key,
                    "kv_ctx_widths": kv_ctx_widths,
                    "ffn_gate_up": gate_up_key,
                    "gate_up_widths": gate_up_widths,
                    "attn_output": out_key,
                    "ffn_down": down_key,
                    "ctx_mix": _f32_tensor(tensors[prefix + "ctx_mix.weight"]),
                    "ctx_norm": _f32_tensor(tensors[prefix + "ctx_norm.weight"]),
                    "attn_k_ctx_norm": _f32_tensor(tensors[prefix + "attn_k_ctx_norm.weight"]),
                    "attn_norm": _f32_tensor(tensors[prefix + "attn_norm.weight"]),
                    "attn_q_norm": _f32_tensor(tensors[prefix + "attn_q_norm.weight"]),
                    "attn_k_norm": _f32_tensor(tensors[prefix + "attn_k_norm.weight"]),
                    "ffn_norm": _f32_tensor(tensors[prefix + "ffn_norm.weight"]),
                }
            )

        self.token_embd_norm = _f32_tensor(tensors["token_embd_norm.weight"])
        self.output_norm = _f32_tensor(tensors["output_norm.weight"])
        self.mask_embd = _f32_tensor(tensors["mask_embd.weight"])  # [7, 2304]

        # Markov RNN head: keep pinned markov_w1 (98 MiB, 1-row lookup) on CPU, and pack
        # markov_w2 [200058, 256] as ggml Q8_0 (51.9 MiB vs 97.7 MiB BF16) to save VRAM.
        # Rejection sampling is exact regardless of drafter precision.
        self.markov_ctx_mix = _f32_tensor(tensors["markov_ctx_mix.weight"])
        self.markov_ctx_norm = _f32_tensor(tensors["markov_ctx_norm.weight"])
        self.markov_w1_cpu = _bf16_tensor(tensors["markov_w1.weight"], "cpu").pin_memory()  # [200058, 256]
        markov_w2_cpu = _bf16_tensor(tensors["markov_w2.weight"], "cpu")  # [200058, 256]
        store.add_q8_weight(
            "dspark.markov_w2.weight",
            _pack_q8_0(markov_w2_cpu),
            markov_w2_cpu.shape[1],
            markov_w2_cpu.shape[0],
        )
        del markov_w2_cpu
        self.markov_w2_b = _f32_tensor(tensors["markov_w2.bias"])  # [200058]
        self.joint_proj_w = _bf16_tensor(tensors["joint_proj.weight"], "cuda")  # [768, 5120]
        self.joint_proj_b = _f32_tensor(tensors["joint_proj.bias"])  # [768]

        # Lazy NeoX RoPE cos/sin table growing up to max_ctx + 16 (avoids preallocating 32 MiB at short ctx).
        self._rope_inv_freq = 1.0 / (
            DSPARK_ROPE_BASE
            ** (
                torch.arange(0, DSPARK_HEAD_DIM, 2, device="cuda", dtype=torch.float32)
                / DSPARK_HEAD_DIM
            )
        )
        self.rope_cos = None
        self.rope_sin = None
        self._ensure_rope_capacity(min(max_ctx + 16, 4096))

        self._graph_stream = torch.cuda.Stream()
        self._graph_pool = torch.cuda.graph_pool_handle()
        self._bb_plans = {}
        self._inject_plans = {}
        self._markov_plan = None
        self.reset()

    def _ensure_rope_capacity(self, needed: int):
        cur = 0 if self.rope_cos is None else self.rope_cos.shape[0]
        target = min(needed, DSPARK_ROPE_TABLE_CAP)
        if target <= cur:
            return
        new_len = max(target, min(DSPARK_ROPE_TABLE_CAP, max(4096, cur * 2)))
        positions = torch.arange(new_len, device="cuda", dtype=torch.float32)
        freqs = torch.outer(positions, self._rope_inv_freq)  # [new_len, 64]
        self.rope_cos = freqs.cos().unsqueeze(1)  # [pos, 1, 64]
        self.rope_sin = freqs.sin().unsqueeze(1)  # [pos, 1, 64]

    def _get_rope_cs(self, pos_start: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = pos_start + length
        if self.rope_cos is not None and end <= self.rope_cos.shape[0]:
            return self.rope_cos[pos_start:end], self.rope_sin[pos_start:end]
        positions = torch.arange(pos_start, end, device="cuda", dtype=torch.float32)
        freqs = torch.outer(positions, self._rope_inv_freq)
        return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)

    def reset(self):
        # SWA layers (0, 2) use fixed-capacity ring buffers [1, 8, DSPARK_SWA_CAP, 128];
        # full-attention layer (1) lazily grows [1, 8, cap, 128].
        self.k_cache = [None] * DSPARK_NUM_LAYERS
        self.v_cache = [None] * DSPARK_NUM_LAYERS
        self._bb_plans.clear()
        self.ctx_len = 0
        self.last_f_rnn = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_kv_capacity(self, needed: int):
        for il in range(DSPARK_NUM_LAYERS):
            if DSPARK_SWA_PATTERN[il] and self.k_cache[il] is None:
                self.k_cache[il] = torch.zeros(
                    (1, DSPARK_KV_HEADS, DSPARK_SWA_CAP, DSPARK_HEAD_DIM),
                    dtype=torch.float16,
                    device="cuda",
                )
                self.v_cache[il] = torch.zeros(
                    (1, DSPARK_KV_HEADS, DSPARK_SWA_CAP, DSPARK_HEAD_DIM),
                    dtype=torch.float16,
                    device="cuda",
                )
        cur_cap = 0 if self.k_cache[1] is None else self.k_cache[1].shape[2]
        capped_needed = min(needed, DSPARK_FULL_CAP)
        if capped_needed <= cur_cap:
            return
        self._bb_plans.clear()
        new_cap = min(DSPARK_FULL_CAP, ((capped_needed + 511) // 512) * 512)
        for il in range(DSPARK_NUM_LAYERS):
            if DSPARK_SWA_PATTERN[il]:
                continue
            # Zero-initialized so masked tail slots in graphed SDPA never hold NaN garbage.
            new_k = torch.zeros(
                (1, DSPARK_KV_HEADS, new_cap, DSPARK_HEAD_DIM),
                dtype=torch.float16,
                device="cuda",
            )
            valid_copy = min(self.ctx_len, cur_cap)
            if valid_copy > 0 and self.k_cache[il] is not None:
                new_k[:, :, :valid_copy, :].copy_(self.k_cache[il][:, :, :valid_copy, :])
            self.k_cache[il] = new_k
            new_v = torch.zeros(
                (1, DSPARK_KV_HEADS, new_cap, DSPARK_HEAD_DIM),
                dtype=torch.float16,
                device="cuda",
            )
            if valid_copy > 0 and self.v_cache[il] is not None:
                new_v[:, :, :valid_copy, :].copy_(self.v_cache[il][:, :, :valid_copy, :])
            self.v_cache[il] = new_v

    def _write_kv_layer(self, il: int, k_src: torch.Tensor, v_src: torch.Tensor, pos_start: int):
        t_len = k_src.shape[1]
        ring = DSPARK_SWA_RING if DSPARK_SWA_PATTERN[il] else DSPARK_FULL_RING
        if t_len > ring:
            skip = t_len - ring
            k_src = k_src[:, skip:, :]
            v_src = v_src[:, skip:, :]
            pos_start += skip
            t_len = ring
        start = pos_start % ring
        first = min(t_len, ring - start)
        self.k_cache[il][0, :, start : start + first, :].copy_(k_src[:, :first, :])
        self.v_cache[il][0, :, start : start + first, :].copy_(v_src[:, :first, :])
        if first < t_len:
            tail = t_len - first
            self.k_cache[il][0, :, :tail, :].copy_(k_src[:, first:, :])
            self.v_cache[il][0, :, :tail, :].copy_(v_src[:, first:, :])

    @staticmethod
    def _apply_rope_cs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : DSPARK_HEAD_DIM // 2]
        x2 = x[..., DSPARK_HEAD_DIM // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def _apply_rope_neox(self, x: torch.Tensor, pos_start: int) -> torch.Tensor:
        cos, sin = self._get_rope_cs(pos_start, x.shape[0])
        return self._apply_rope_cs(x, cos, sin)

    def _q8_proj(self, name: str, x: torch.Tensor) -> torch.Tensor:
        # x: [T, width] FP32 contiguous -> [T, out] FP32
        y = self.store.matmul(name, x.unsqueeze(1).contiguous(), None)
        return y.squeeze(1)

    def _run_inject_body(self, feats_f, cos, sin, f_rnn_out, k_outs, v_outs):
        last_mix = torch.einsum("i,id->d", self.markov_ctx_mix, feats_f[-1])
        f_rnn_out.copy_(_rms_norm(last_mix, self.markov_ctx_norm))
        t_len = feats_f.shape[0]
        for il, lw in enumerate(self.layer_weights):
            mixed = torch.einsum("i,tid->td", lw["ctx_mix"], feats_f)
            cur = _rms_norm(mixed, lw["ctx_norm"])
            kv = self._q8_proj(lw["attn_kv_ctx"], cur)
            k, v = kv.split(lw["kv_ctx_widths"], dim=-1)
            k = _rms_norm(k.view(t_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM), lw["attn_k_ctx_norm"])
            k = self._apply_rope_cs(k, cos, sin)
            v = v.view(t_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
            k_outs[il].copy_(k.transpose(0, 1).half())
            v_outs[il].copy_(v.transpose(0, 1).half())

    def _get_inject_plan(self, t_len: int):
        plan = self._inject_plans.get(t_len)
        if plan is not None:
            return plan
        feats_buf = torch.empty((t_len, 4, DSPARK_HIDDEN), dtype=torch.float32, device="cuda")
        cos_buf = torch.empty((t_len, 1, DSPARK_HEAD_DIM // 2), dtype=torch.float32, device="cuda")
        sin_buf = torch.empty((t_len, 1, DSPARK_HEAD_DIM // 2), dtype=torch.float32, device="cuda")
        f_rnn_out = torch.empty((DSPARK_HIDDEN,), dtype=torch.float32, device="cuda")
        k_outs = [
            torch.empty((DSPARK_KV_HEADS, t_len, DSPARK_HEAD_DIM), dtype=torch.float16, device="cuda")
            for _ in range(DSPARK_NUM_LAYERS)
        ]
        v_outs = [
            torch.empty((DSPARK_KV_HEADS, t_len, DSPARK_HEAD_DIM), dtype=torch.float16, device="cuda")
            for _ in range(DSPARK_NUM_LAYERS)
        ]
        # Warmup once outside graph
        self._run_inject_body(feats_buf, cos_buf, sin_buf, f_rnn_out, k_outs, v_outs)
        g = torch.cuda.CUDAGraph()
        self._graph_stream.wait_stream(torch.cuda.current_stream())
        self.store.record_loop(True)
        try:
            with torch.cuda.graph(
                g, stream=self._graph_stream, pool=self._graph_pool, capture_error_mode="thread_local"
            ):
                self._run_inject_body(feats_buf, cos_buf, sin_buf, f_rnn_out, k_outs, v_outs)
        finally:
            self.store.record_loop(False)
        plan = (g, feats_buf, cos_buf, sin_buf, f_rnn_out, k_outs, v_outs)
        self._inject_plans[t_len] = plan
        return plan

    @torch.inference_mode()
    def inject(self, feats: torch.Tensor, pos_start: int):
        """Inject committed target features `feats` [T, 4, 2304] at positions [pos_start, pos_start + T)."""
        t_len = feats.shape[0]
        if t_len == 0:
            return
        self._ensure_rope_capacity(pos_start + t_len)
        self._ensure_kv_capacity(pos_start + t_len + DSPARK_BLOCK_SIZE)
        if t_len <= DSPARK_BLOCK_SIZE:
            g, feats_buf, cos_buf, sin_buf, f_rnn_out, k_outs, v_outs = self._get_inject_plan(t_len)
            feats_buf.copy_(feats.float())
            cos_s, sin_s = self._get_rope_cs(pos_start, t_len)
            cos_buf.copy_(cos_s)
            sin_buf.copy_(sin_s)
            g.replay()
            self.last_f_rnn = f_rnn_out
            for il in range(DSPARK_NUM_LAYERS):
                self._write_kv_layer(il, k_outs[il], v_outs[il], pos_start)
            self.ctx_len = pos_start + t_len
            return

        feats_f = feats.float()
        last_mix = torch.einsum("i,id->d", self.markov_ctx_mix, feats_f[-1])
        self.last_f_rnn = _rms_norm(last_mix, self.markov_ctx_norm)
        for il, lw in enumerate(self.layer_weights):
            mixed = torch.einsum("i,tid->td", lw["ctx_mix"], feats_f)
            cur = _rms_norm(mixed, lw["ctx_norm"])
            kv = self._q8_proj(lw["attn_kv_ctx"], cur)
            k, v = kv.split(lw["kv_ctx_widths"], dim=-1)
            k = _rms_norm(k.view(t_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM), lw["attn_k_ctx_norm"])
            k = self._apply_rope_neox(k, pos_start)
            v = v.view(t_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
            self._write_kv_layer(il, k.transpose(0, 1).half(), v.transpose(0, 1).half(), pos_start)
        self.ctx_len = pos_start + t_len

    def _anchor_embed_raw(self, token_id: int) -> torch.Tensor:
        row = self.embed_tensor.data[token_id : token_id + 1]
        return torch.from_numpy(self.embed_dequant(row, self.embed_tensor.tensor_type).copy())

    def _run_bb_body(
        self,
        anchor_buf: torch.Tensor,
        cos_buf: torch.Tensor,
        sin_buf: torch.Tensor,
        mask_full: torch.Tensor,
        mask_swa: torch.Tensor,
        draft_hidden_out: torch.Tensor,
        n_draft: int,
        kv_len: int,
    ):
        block_len = 1 + n_draft
        anchor = _rms_norm(anchor_buf, self.token_embd_norm)
        inp = torch.cat([anchor, self.mask_embd[:n_draft]], dim=0)  # [B, 2304]
        scale = 1.0 / math.sqrt(DSPARK_HEAD_DIM)
        tail_start = kv_len - block_len
        tail_start_swa = DSPARK_SWA_CAP - block_len
        for il, lw in enumerate(self.layer_weights):
            h = _rms_norm(inp, lw["attn_norm"])
            qkv = self._q8_proj(lw["attn_qkv"], h)
            q, k_blk, v_blk = qkv.split(lw["qkv_widths"], dim=-1)
            q = _rms_norm(q.view(block_len, DSPARK_HEADS, DSPARK_HEAD_DIM), lw["attn_q_norm"])
            k_blk = _rms_norm(k_blk.view(block_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM), lw["attn_k_norm"])
            v_blk = v_blk.view(block_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
            q = self._apply_rope_cs(q, cos_buf, sin_buf)
            k_blk = self._apply_rope_cs(k_blk, cos_buf, sin_buf)

            if DSPARK_SWA_PATTERN[il]:
                self.k_cache[il][0, :, tail_start_swa:DSPARK_SWA_CAP, :].copy_(k_blk.transpose(0, 1).half())
                self.v_cache[il][0, :, tail_start_swa:DSPARK_SWA_CAP, :].copy_(v_blk.transpose(0, 1).half())
                k_slice = self.k_cache[il]
                v_slice = self.v_cache[il]
                mask = mask_swa
            else:
                self.k_cache[il][0, :, tail_start:kv_len, :].copy_(k_blk.transpose(0, 1).half())
                self.v_cache[il][0, :, tail_start:kv_len, :].copy_(v_blk.transpose(0, 1).half())
                k_slice = self.k_cache[il][:, :, :kv_len, :]
                v_slice = self.v_cache[il][:, :, :kv_len, :]
                mask = mask_full
            q_half = q.transpose(0, 1).unsqueeze(0).half()
            attn = F.scaled_dot_product_attention(
                q_half, k_slice, v_slice, attn_mask=mask, is_causal=False, scale=scale, enable_gqa=True
            )
            attn_flat = attn[0].transpose(0, 1).reshape(block_len, DSPARK_HEADS * DSPARK_HEAD_DIM).float()
            ffn_inp = inp + self._q8_proj(lw["attn_output"], attn_flat)

            h2 = _rms_norm(ffn_inp, lw["ffn_norm"])
            gu = self._q8_proj(lw["ffn_gate_up"], h2)
            gate, up = gu.split(lw["gate_up_widths"], dim=-1)
            inp = ffn_inp + self._q8_proj(lw["ffn_down"], F.silu(gate) * up)

        hidden = _rms_norm(inp, self.output_norm)
        draft_hidden_out.copy_(hidden[1:])

    def _get_bb_plan(self, n_draft: int, kv_len: int):
        key = (n_draft, kv_len)
        plan = self._bb_plans.get(key)
        if plan is not None:
            return plan
        block_len = 1 + n_draft
        anchor_buf = torch.zeros((1, DSPARK_HIDDEN), dtype=torch.float32, device="cuda")
        cos_buf = torch.ones((block_len, 1, DSPARK_HEAD_DIM // 2), dtype=torch.float32, device="cuda")
        sin_buf = torch.zeros((block_len, 1, DSPARK_HEAD_DIM // 2), dtype=torch.float32, device="cuda")
        mask_full = torch.zeros((1, 1, 1, kv_len), dtype=torch.float16, device="cuda")
        mask_swa = torch.zeros((1, 1, 1, DSPARK_SWA_CAP), dtype=torch.float16, device="cuda")
        draft_hidden_out = torch.empty((n_draft, DSPARK_HIDDEN), dtype=torch.float32, device="cuda")
        self._run_bb_body(
            anchor_buf, cos_buf, sin_buf, mask_full, mask_swa, draft_hidden_out, n_draft, kv_len
        )
        g = torch.cuda.CUDAGraph()
        self._graph_stream.wait_stream(torch.cuda.current_stream())
        self.store.record_loop(True)
        try:
            with torch.cuda.graph(
                g, stream=self._graph_stream, pool=self._graph_pool, capture_error_mode="thread_local"
            ):
                self._run_bb_body(
                    anchor_buf, cos_buf, sin_buf, mask_full, mask_swa, draft_hidden_out, n_draft, kv_len
                )
        finally:
            self.store.record_loop(False)
        plan = (g, anchor_buf, cos_buf, sin_buf, mask_full, mask_swa, draft_hidden_out)
        self._bb_plans[key] = plan
        return plan

    def _run_markov_step(self, state_buf, w1_buf, dh_buf, f_rnn_buf, base_buf, logits_out):
        joint_in = torch.cat(
            [state_buf.bfloat16(), w1_buf, dh_buf.bfloat16(), f_rnn_buf.bfloat16()], dim=0
        )
        joint = F.linear(joint_in, self.joint_proj_w).float() + self.joint_proj_b
        g_raw, c_raw, m_raw = joint.chunk(3, dim=0)
        gate = torch.sigmoid(g_raw)
        cand = torch.tanh(c_raw)
        state_buf.copy_(gate * state_buf + (1.0 - gate) * cand)
        markov = torch.tanh(m_raw)
        bias = self._q8_proj("dspark.markov_w2.weight", markov.unsqueeze(0))[0] + self.markov_w2_b
        logits_out.copy_(torch.tanh((base_buf + bias) * (1.0 / DSPARK_SOFTCAP)) * DSPARK_SOFTCAP)

    def _get_markov_plan(self):
        if self._markov_plan is not None:
            return self._markov_plan
        rank = self.markov_w1_cpu.shape[1]
        state_buf = torch.zeros(rank, dtype=torch.float32, device="cuda")
        w1_buf = torch.zeros(rank, dtype=torch.bfloat16, device="cuda")
        dh_buf = torch.zeros(DSPARK_HIDDEN, dtype=torch.float32, device="cuda")
        f_rnn_buf = torch.zeros(DSPARK_HIDDEN, dtype=torch.float32, device="cuda")
        base_buf = torch.zeros(DSPARK_VOCAB, dtype=torch.float32, device="cuda")
        logits_out = torch.empty(DSPARK_VOCAB, dtype=torch.float32, device="cuda")
        self._run_markov_step(state_buf, w1_buf, dh_buf, f_rnn_buf, base_buf, logits_out)
        g = torch.cuda.CUDAGraph()
        self._graph_stream.wait_stream(torch.cuda.current_stream())
        self.store.record_loop(True)
        try:
            with torch.cuda.graph(
                g, stream=self._graph_stream, pool=self._graph_pool, capture_error_mode="thread_local"
            ):
                self._run_markov_step(state_buf, w1_buf, dh_buf, f_rnn_buf, base_buf, logits_out)
        finally:
            self.store.record_loop(False)
        self._markov_plan = (g, state_buf, w1_buf, dh_buf, f_rnn_buf, base_buf, logits_out)
        return self._markov_plan

    @torch.inference_mode()
    def draft(
        self,
        anchor_token: int,
        pos0: int,
        n_draft: int,
        temperature: float = 1.0,
        conf_threshold: float = 0.0,
    ):
        """Draft up to `n_draft` tokens (1 <= n_draft <= 7) starting after `anchor_token` at `pos0`.

        When `conf_threshold > 0`, applies a 100% lossless distribution-entropy confidence gate
        at verify-bucket boundaries (`{4, 8}`), breaking out of the Markov RNN loop early on
        uncertain tokens to avoid wasted target CPU expert misses.

        Returns (draft_tokens: list[int], draft_probs: list[torch.Tensor | None]).
        """
        if not 1 <= n_draft <= DSPARK_BLOCK_SIZE - 1:
            raise ValueError(f"n_draft must be in 1..{DSPARK_BLOCK_SIZE - 1}, got {n_draft}")
        if self.last_f_rnn is None or pos0 != self.ctx_len:
            raise RuntimeError(f"DSpark context out of sync: pos0={pos0}, ctx_len={self.ctx_len}")

        block_len = 1 + n_draft
        self._ensure_rope_capacity(pos0 + block_len)
        self._ensure_kv_capacity(pos0 + block_len)
        kv_len = self.k_cache[1].shape[2]
        g_bb, anchor_buf, cos_buf, sin_buf, mask_full, mask_swa, draft_hidden = self._get_bb_plan(
            n_draft, kv_len
        )

        anchor_buf.copy_(self._anchor_embed_raw(anchor_token))
        cos_s, sin_s = self._get_rope_cs(pos0, block_len)
        cos_buf.copy_(cos_s)
        sin_buf.copy_(sin_s)

        tail_start = kv_len - block_len
        tail_start_swa = DSPARK_SWA_CAP - block_len
        full_valid = min(pos0, DSPARK_FULL_RING)
        swa_valid = min(pos0, DSPARK_SWA_RING)
        mask_full.fill_(float("-inf"))
        if full_valid > 0:
            mask_full[..., :full_valid].zero_()
        mask_full[..., tail_start:].zero_()
        mask_swa.fill_(float("-inf"))
        if swa_valid > 0:
            mask_swa[..., :swa_valid].zero_()
        mask_swa[..., tail_start_swa:].zero_()

        g_bb.replay()
        # Shared target lm_head on positions 1..n_draft only (slot 0 is anchor, not drafted).
        base = self.lm_head(draft_hidden)[:, :DSPARK_VOCAB]  # [n_draft, 200058] uncapped

        # Markov RNN head chained across positions 1..n_draft (CUDA-graphed per step).
        g_mk, state_buf, w1_buf, dh_buf, f_rnn_buf, base_buf, logits_out = self._get_markov_plan()
        state_buf.zero_()
        f_rnn_buf.copy_(self.last_f_rnn)
        prev = anchor_token
        draft_tokens = []
        draft_probs = []

        # Two-bucket {4, 8} lossless cumulative confidence gate: checking before slot i == 3
        # using prod_{j < 3} q_j[x_j] * max(q_3) depends only on already-sampled tokens x_0..x_2
        # and distribution q_3 (never on x_3), preserving exact target sampling at any T >= 0
        # while expanding N=4 -> N=8 only on high-confidence streaks.
        gate_slot = 3 if (conf_threshold > 0.0 and n_draft > 3) else -1
        cum_q = 1.0

        for i in range(n_draft):
            w1_buf.copy_(self.markov_w1_cpu[prev], non_blocking=True)
            dh_buf.copy_(draft_hidden[i])
            base_buf.copy_(base[i])
            g_mk.replay()

            if temperature <= 0.0:
                if gate_slot >= 0:
                    max_p = F.softmax(logits_out, dim=-1).max().item()
                    if i == gate_slot and cum_q * max_p < conf_threshold:
                        break
                    if i < gate_slot:
                        cum_q *= max_p
                tok = int(torch.argmax(logits_out).item())
                draft_tokens.append(tok)
                draft_probs.append(None)
            else:
                scaled = logits_out / temperature
                probs = F.softmax(scaled, dim=-1)
                if i == gate_slot and cum_q * probs.max().item() < conf_threshold:
                    break
                p_clean = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
                p_sum = float(p_clean.sum().item())
                if math.isfinite(p_sum) and p_sum > 1e-12:
                    tok = int(torch.multinomial(p_clean / p_sum, 1).item())
                else:
                    tok = int(torch.nan_to_num(logits_out, nan=-1e9).argmax().item())
                    probs = torch.zeros_like(probs)
                    probs[tok] = 1.0
                if gate_slot >= 0 and i < gate_slot:
                    cum_q *= probs[tok].item()
                draft_tokens.append(tok)
                draft_probs.append(probs)
            prev = tok

        return draft_tokens, draft_probs
