"""Sampling filters, stop-sequence holdback matching, and Inkling tool-call parsing."""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int | None = None
    stop: tuple[str, ...] = ()

    @classmethod
    def coerce(
        cls,
        *,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        seed: int | None = None,
        stop: str | list[str] | tuple[str, ...] | None = None,
    ) -> SamplingParams:
        if stop is None:
            stop_t: tuple[str, ...] = ()
        elif isinstance(stop, str):
            stop_t = (stop,) if stop else ()
        else:
            stop_t = tuple(s for s in stop if s)
        return cls(
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            min_p=float(min_p),
            presence_penalty=float(presence_penalty),
            frequency_penalty=float(frequency_penalty),
            seed=int(seed) if seed is not None else None,
            stop=stop_t,
        )

    @property
    def has_penalties(self) -> bool:
        return self.presence_penalty != 0.0 or self.frequency_penalty != 0.0

    @property
    def is_plain_temperature(self) -> bool:
        return (
            not self.has_penalties
            and self.top_k <= 0
            and self.top_p >= 1.0
            and self.min_p <= 0.0
        )


def apply_penalties(
    logits: torch.Tensor,
    params: SamplingParams,
    token_counts: dict[int, int] | None,
) -> torch.Tensor:
    if not params.has_penalties or not token_counts:
        return logits
    out = logits.float().clone()
    ids = torch.tensor(list(token_counts.keys()), dtype=torch.long, device=out.device)
    cnts = torch.tensor(list(token_counts.values()), dtype=torch.float32, device=out.device)
    penalty = params.frequency_penalty * cnts + params.presence_penalty
    out.index_add_(0, ids, -penalty)
    return out


def target_probs(
    logits: torch.Tensor,
    params: SamplingParams,
    token_counts: dict[int, int] | None = None,
) -> torch.Tensor:
    """Compute filtered target probability distribution on the verifier logits."""
    work = apply_penalties(logits.float(), params, token_counts)
    if params.temperature <= 0.0:
        p = torch.zeros_like(work)
        p[int(work.argmax(-1).item())] = 1.0
        return p
    if params.temperature != 1.0:
        work = work / params.temperature
    if params.top_k > 0 and params.top_k < work.numel():
        kth = torch.topk(work, params.top_k).values[-1]
        work = work.masked_fill(work < kth, float("-inf"))
    probs = torch.softmax(work, dim=-1)
    if params.min_p > 0.0:
        thresh = probs.max() * params.min_p
        probs = probs.masked_fill(probs < thresh, 0.0)
    if 0.0 < params.top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        remove = (cdf - sorted_p) > params.top_p
        remove[0] = False
        if remove.any():
            sorted_p = sorted_p.masked_fill(remove, 0.0)
            probs = torch.zeros_like(probs)
            probs.scatter_(0, sorted_idx, sorted_p)
    total = probs.sum()
    t_val = float(total.item())
    if not math.isfinite(t_val) or t_val <= 1e-12:
        clean = torch.nan_to_num(work, nan=0.0, posinf=0.0, neginf=-1e9)
        probs = torch.softmax(clean, dim=-1)
    else:
        probs = (probs / total).clamp_min(0.0)
    return probs


def safe_multinomial(probs: torch.Tensor, generator: torch.Generator | None = None) -> int:
    """Sample 1 token safely without ever triggering a CUDA device-side assert on NaN/0 probs."""
    p = torch.nan_to_num(probs.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    s = float(p.sum().item())
    if not math.isfinite(s) or s <= 1e-12:
        return int(torch.nan_to_num(probs, nan=-1e9).argmax(-1).item())
    return int(torch.multinomial(p / s, 1, generator=generator).item())


def sample_from_logits(
    logits: torch.Tensor,
    params: SamplingParams,
    token_counts: dict[int, int] | None = None,
    generator: torch.Generator | None = None,
) -> int:
    work = apply_penalties(logits.float(), params, token_counts)
    if params.temperature <= 0.0:
        return int(torch.nan_to_num(work, nan=-1e9).argmax(-1).item())
    probs = target_probs(logits, params, token_counts)
    return safe_multinomial(probs, generator=generator)


class StopStringMatcher:
    """Incremental stop-sequence matcher with exact suffix holdback."""

    def __init__(self, stop_strings: tuple[str, ...]):
        self.stops = tuple(s for s in stop_strings if s)
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.buf = ""
        self.matched: str | None = None

    def push(self, piece: str) -> tuple[str, bool]:
        """Feed text piece; returns (safe_text_to_emit, hit_stop)."""
        if not self.stops:
            return piece, False
        self.buf += piece
        earliest_pos = None
        earliest_stop = None
        for s in self.stops:
            idx = self.buf.find(s)
            if idx != -1 and (earliest_pos is None or idx < earliest_pos):
                earliest_pos = idx
                earliest_stop = s
        if earliest_pos is not None:
            emit = self.buf[:earliest_pos]
            self.buf = ""
            self.matched = earliest_stop
            return emit, True
        keep = self.max_len - 1
        if keep <= 0:
            emit, self.buf = self.buf, ""
            return emit, False
        if len(self.buf) > keep:
            emit = self.buf[:-keep]
            self.buf = self.buf[-keep:]
            return emit, False
        return "", False

    def flush(self) -> str:
        emit, self.buf = self.buf, ""
        return emit


def parse_inkling_tool_call(raw_json: str, call_index: int) -> dict | None:
    """Parse Inkling `<|content_invoke_tool_json|>` payload into an OpenAI tool_call delta."""
    text = raw_json.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None
    args = obj.get("args", obj.get("arguments", {}))
    if isinstance(args, str):
        args_str = args
    else:
        args_str = json.dumps(args if args is not None else {}, separators=(",", ":"))
    return {
        "index": call_index,
        "id": f"call_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": args_str,
        },
    }
