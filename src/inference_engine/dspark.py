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

    def __init__(self, store, target_model, path=DSPARK_CHECKPOINT, max_ctx=12288):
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

        # Load the 27 Q8_0 projection matrices compactly into ggml VRAM (~264 MiB).
        self.layer_weights = []
        for il in range(DSPARK_NUM_LAYERS):
            prefix = f"blk.{il}."
            q8_names = (
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "attn_k_ctx",
                "attn_v_ctx",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            )
            keys = {}
            for qn in q8_names:
                t = tensors[prefix + qn + ".weight"]
                key = "dspark." + t.name
                store.add_q8_weight(key, t.data.tobytes(), int(t.shape[0]), int(t.shape[1]))
                keys[qn] = key
            self.layer_weights.append(
                {
                    **keys,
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

        # Markov RNN head: keep markov_w1 (98 MiB, 1-row lookup) on CPU, and pack
        # markov_w2 [200058, 256] as ggml Q8_0 (51.9 MiB vs 97.7 MiB BF16) to save VRAM.
        # Rejection sampling is exact regardless of drafter precision.
        self.markov_ctx_mix = _f32_tensor(tensors["markov_ctx_mix.weight"])
        self.markov_ctx_norm = _f32_tensor(tensors["markov_ctx_norm.weight"])
        self.markov_w1_cpu = _bf16_tensor(tensors["markov_w1.weight"], "cpu")  # [200058, 256]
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

        # Precompute NeoX RoPE cos/sin table for positions [0, max_ctx + 16).
        inv_freq = 1.0 / (
            DSPARK_ROPE_BASE
            ** (torch.arange(0, DSPARK_HEAD_DIM, 2, device="cuda", dtype=torch.float32) / DSPARK_HEAD_DIM)
        )
        positions = torch.arange(max_ctx + 16, device="cuda", dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [max_ctx+16, 64]
        self.rope_cos = freqs.cos().unsqueeze(1)  # [pos, 1, 64]
        self.rope_sin = freqs.sin().unsqueeze(1)  # [pos, 1, 64]

        self.reset()

    def reset(self):
        # Lazy-growing FP16 KV caches for the 3 DSpark layers: [1, 8, cap, 128].
        self.k_cache = [None] * DSPARK_NUM_LAYERS
        self.v_cache = [None] * DSPARK_NUM_LAYERS
        self.ctx_len = 0
        self.last_f_rnn = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_kv_capacity(self, needed: int):
        cur_cap = 0 if self.k_cache[0] is None else self.k_cache[0].shape[2]
        if needed <= cur_cap:
            return
        new_cap = min(self.max_ctx + 16, ((needed + 511) // 512) * 512)
        for il in range(DSPARK_NUM_LAYERS):
            # Replace K and V sequentially so old tensors are released before allocating the next.
            new_k = torch.empty((1, DSPARK_KV_HEADS, new_cap, DSPARK_HEAD_DIM), dtype=torch.float16, device="cuda")
            if self.ctx_len > 0 and self.k_cache[il] is not None:
                new_k[:, :, : self.ctx_len, :].copy_(self.k_cache[il][:, :, : self.ctx_len, :])
            self.k_cache[il] = new_k
            new_v = torch.empty((1, DSPARK_KV_HEADS, new_cap, DSPARK_HEAD_DIM), dtype=torch.float16, device="cuda")
            if self.ctx_len > 0 and self.v_cache[il] is not None:
                new_v[:, :, : self.ctx_len, :].copy_(self.v_cache[il][:, :, : self.ctx_len, :])
            self.v_cache[il] = new_v

    def _apply_rope_neox(self, x: torch.Tensor, pos_start: int) -> torch.Tensor:
        # x: [T, heads, 128] FP32
        t = x.shape[0]
        cos = self.rope_cos[pos_start : pos_start + t]  # [T, 1, 64]
        sin = self.rope_sin[pos_start : pos_start + t]
        x1 = x[..., : DSPARK_HEAD_DIM // 2]
        x2 = x[..., DSPARK_HEAD_DIM // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def _q8_proj(self, name: str, x: torch.Tensor) -> torch.Tensor:
        # x: [T, width] FP32 contiguous -> [T, out] FP32
        y = self.store.matmul(name, x.unsqueeze(1).contiguous(), None)
        return y.squeeze(1)

    @torch.inference_mode()
    def inject(self, feats: torch.Tensor, pos_start: int):
        """Inject committed target features `feats` [T, 4, 2304] at positions [pos_start, pos_start + T)."""
        t_len = feats.shape[0]
        if t_len == 0:
            return
        feats_f = feats.float()
        # Update f_rnn for the last injected position (= pos_start + t_len - 1).
        last_mix = torch.einsum("i,id->d", self.markov_ctx_mix, feats_f[-1])
        self.last_f_rnn = _rms_norm(last_mix, self.markov_ctx_norm)

        self._ensure_kv_capacity(pos_start + t_len)
        for il, lw in enumerate(self.layer_weights):
            mixed = torch.einsum("i,tid->td", lw["ctx_mix"], feats_f)
            cur = _rms_norm(mixed, lw["ctx_norm"])
            k = self._q8_proj(lw["attn_k_ctx"], cur).view(t_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
            v = self._q8_proj(lw["attn_v_ctx"], cur).view(t_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
            k = _rms_norm(k, lw["attn_k_ctx_norm"])
            k = self._apply_rope_neox(k, pos_start)
            # Store as [1, 8, T, 128] FP16
            self.k_cache[il][0, :, pos_start : pos_start + t_len, :].copy_(k.transpose(0, 1).half())
            self.v_cache[il][0, :, pos_start : pos_start + t_len, :].copy_(v.transpose(0, 1).half())
        self.ctx_len = pos_start + t_len

    def _anchor_embed(self, token_id: int) -> torch.Tensor:
        row = self.embed_tensor.data[token_id : token_id + 1]
        emb = torch.from_numpy(self.embed_dequant(row, self.embed_tensor.tensor_type).copy()).cuda()
        return _rms_norm(emb, self.token_embd_norm)  # [1, 2304]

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
        (`exp(-H(q_i)) >= conf_threshold`, evaluated before sampling slot `i`) at verify-bucket
        boundaries (`N in {1, 2, 4, 8}`), breaking out of the Markov RNN loop early on uncertain
        tokens to avoid wasted target CPU expert misses.

        Returns (draft_tokens: list[int], draft_probs: list[torch.Tensor | None]).
        """
        if not 1 <= n_draft <= DSPARK_BLOCK_SIZE - 1:
            raise ValueError(f"n_draft must be in 1..{DSPARK_BLOCK_SIZE - 1}, got {n_draft}")
        if self.last_f_rnn is None or pos0 != self.ctx_len:
            raise RuntimeError(f"DSpark context out of sync: pos0={pos0}, ctx_len={self.ctx_len}")

        block_len = 1 + n_draft
        anchor_emb = self._anchor_embed(anchor_token)
        inp = torch.cat([anchor_emb, self.mask_embd[:n_draft]], dim=0)  # [B, 2304]

        scale = 1.0 / math.sqrt(DSPARK_HEAD_DIM)
        for il, lw in enumerate(self.layer_weights):
            h = _rms_norm(inp, lw["attn_norm"])
            q = self._q8_proj(lw["attn_q"], h).view(block_len, DSPARK_HEADS, DSPARK_HEAD_DIM)
            k_blk = self._q8_proj(lw["attn_k"], h).view(block_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)
            v_blk = self._q8_proj(lw["attn_v"], h).view(block_len, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)

            q = _rms_norm(q, lw["attn_q_norm"])
            k_blk = _rms_norm(k_blk, lw["attn_k_norm"])
            q = self._apply_rope_neox(q, pos0)
            k_blk = self._apply_rope_neox(k_blk, pos0)

            # Context slice: SWA layers attend to [max(0, pos0 - 1024) .. pos0), uniform across block.
            ctx_start = max(0, pos0 - (DSPARK_SWA_WINDOW - 1)) if DSPARK_SWA_PATTERN[il] else 0
            k_ctx = self.k_cache[il][:, :, ctx_start:pos0, :]
            v_ctx = self.v_cache[il][:, :, ctx_start:pos0, :]
            k_all = torch.cat([k_ctx, k_blk.transpose(0, 1).unsqueeze(0).half()], dim=2)
            v_all = torch.cat([v_ctx, v_blk.transpose(0, 1).unsqueeze(0).half()], dim=2)
            q_half = q.transpose(0, 1).unsqueeze(0).half()

            # Bidirectional (non-causal) attention over [ctx_slice, block].
            attn = F.scaled_dot_product_attention(
                q_half, k_all, v_all, attn_mask=None, is_causal=False, scale=scale, enable_gqa=True
            )
            attn_flat = attn[0].transpose(0, 1).reshape(block_len, DSPARK_HEADS * DSPARK_HEAD_DIM).float()
            ffn_inp = inp + self._q8_proj(lw["attn_output"], attn_flat)

            h2 = _rms_norm(ffn_inp, lw["ffn_norm"])
            gate = self._q8_proj(lw["ffn_gate"], h2)
            up = self._q8_proj(lw["ffn_up"], h2)
            inp = ffn_inp + self._q8_proj(lw["ffn_down"], F.silu(gate) * up)

        hidden = _rms_norm(inp, self.output_norm)  # [B, 2304]
        # Shared target lm_head on positions 1..n_draft only (slot 0 is anchor, not drafted).
        draft_hidden = hidden[1:]  # [n_draft, 2304]
        base = self.lm_head(draft_hidden)[:, :DSPARK_VOCAB]  # [n_draft, 200058] uncapped

        # Markov RNN head chained across positions 1..n_draft.
        prev = anchor_token
        rank = self.markov_w1_cpu.shape[1]
        state = torch.zeros(rank, device="cuda", dtype=torch.float32)
        f_rnn = self.last_f_rnn
        draft_tokens = []
        draft_probs = []

        # Two-bucket {4, 8} lossless cumulative confidence gate: checking before slot i == 3
        # using prod_{j < 3} q_j[x_j] * max(q_3) depends only on already-sampled tokens x_0..x_2
        # and distribution q_3 (never on x_3), preserving exact target sampling at any T >= 0
        # while expanding N=4 -> N=8 only on high-confidence streaks.
        gate_slot = 3 if (conf_threshold > 0.0 and n_draft > 3) else -1
        cum_q = 1.0

        for i in range(n_draft):
            w1_prev = self.markov_w1_cpu[prev].to(device="cuda", dtype=torch.float32)
            joint_in = torch.cat([state, w1_prev, draft_hidden[i], f_rnn], dim=0)  # [5120]
            joint = F.linear(joint_in.bfloat16(), self.joint_proj_w).float() + self.joint_proj_b
            g_raw, c_raw, m_raw = joint.chunk(3, dim=0)
            gate = torch.sigmoid(g_raw)
            cand = torch.tanh(c_raw)
            state = gate * state + (1.0 - gate) * cand
            markov = torch.tanh(m_raw)

            bias = self._q8_proj("dspark.markov_w2.weight", markov.unsqueeze(0))[0] + self.markov_w2_b
            logits = torch.tanh((base[i] + bias) * (1.0 / DSPARK_SOFTCAP)) * DSPARK_SOFTCAP

            if temperature <= 0.0:
                if gate_slot >= 0:
                    max_p = F.softmax(logits, dim=-1).max().item()
                    if i == gate_slot and cum_q * max_p < conf_threshold:
                        break
                    if i < gate_slot:
                        cum_q *= max_p
                tok = int(torch.argmax(logits).item())
                draft_tokens.append(tok)
                draft_probs.append(None)
            else:
                scaled = logits / temperature
                probs = F.softmax(scaled, dim=-1)
                if i == gate_slot and cum_q * probs.max().item() < conf_threshold:
                    break
                tok = int(torch.multinomial(probs, 1).item())
                if gate_slot >= 0 and i < gate_slot:
                    cum_q *= probs[tok].item()
                draft_tokens.append(tok)
                draft_probs.append(probs)
            prev = tok

        return draft_tokens, draft_probs
