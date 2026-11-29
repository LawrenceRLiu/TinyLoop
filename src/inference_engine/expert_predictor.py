"""Lightweight GPU linear probes for lookahead-2 and mid-loop tail expert prefetching."""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .checkpoint import ROOT

PREDICTOR_CHECKPOINT = ROOT / "baselines/models/expert_predictor_v1.safetensors"
VISIT_TO_LAYER = tuple(range(6)) + tuple(range(6, 18)) * 3 + tuple(range(18, 24))
TAIL_SRC_VISIT = 35


def to_visit(layer_idx: int, cache_offset: int) -> int:
    if cache_offset == 0:
        return layer_idx if layer_idx < 18 else (layer_idx + 24)
    if cache_offset == 18:
        return 18 + (layer_idx - 6)
    if cache_offset == 30:
        return 30 + (layer_idx - 6)
    raise ValueError(f"Unexpected layer={layer_idx}, cache_offset={cache_offset}")


class ExpertPredictor:
    """Holds compact FP16 lookahead-2 (v -> v+2) and tail (v=35 -> blk.18..23) linear probes."""

    def __init__(
        self,
        path: Path = PREDICTOR_CHECKPOINT,
        device: str = "cuda",
        logit_threshold: float = 2.0,
    ):
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"Expert predictor artifact missing: {path} (train via scripts/train_expert_predictor.py)"
            )
        self.logit_threshold = logit_threshold
        raw = load_file(str(path), device=device)
        # Map src_visit -> (dst_visit, dst_layer, weight[128, 2304] fp16, bias[128] fp16)
        self.la2 = {}
        for dst_v in range(2, 48):
            src_v = dst_v - 2
            w = raw[f"la2.v{dst_v}.weight"].half().contiguous()
            b = raw[f"la2.v{dst_v}.bias"].half().contiguous()
            self.la2[src_v] = (dst_v, VISIT_TO_LAYER[dst_v], w, b)

        # Stack all 6 tail probes (v=35 -> visits 42..47 = blk.18..23) for one fused GEMM.
        self.tail_w = torch.cat(
            [raw[f"tail.v{v}.weight"].half() for v in range(42, 48)], dim=0
        ).contiguous()  # [768, 2304]
        self.tail_b = torch.cat(
            [raw[f"tail.v{v}.bias"].half() for v in range(42, 48)], dim=0
        ).contiguous()  # [768]

    def predict_la2(self, src_visit: int, moe_in: torch.Tensor, top_m: int = 16):
        entry = self.la2.get(src_visit)
        if entry is None:
            return None
        dst_v, dst_l, w, b = entry
        logits = F.linear(moe_in.half(), w, b)  # [tokens, 128]
        vals, idx = logits.amax(dim=0).topk(top_m)
        ids = torch.where(
            vals >= self.logit_threshold,
            idx.to(torch.int32),
            torch.full_like(idx, -1, dtype=torch.int32),
        ).contiguous()
        return dst_v, dst_l, ids

    def predict_tail(self, moe_in: torch.Tensor, top_m: int = 16) -> torch.Tensor:
        # [tokens, 768] -> [tokens, 6, 128] -> max over tokens -> [6, top_m] int32
        logits = F.linear(moe_in.half(), self.tail_w, self.tail_b).view(
            moe_in.shape[0], 6, 128
        )
        vals, idx = logits.amax(dim=0).topk(top_m, dim=-1)
        return torch.where(
            vals >= self.logit_threshold,
            idx.to(torch.int32),
            torch.full_like(idx, -1, dtype=torch.int32),
        ).contiguous()
