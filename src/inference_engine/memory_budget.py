"""Startup resource-budget validation (GPU VRAM, Host RAM, Disk) and GPU pre-allocation."""

from __future__ import annotations

import gc
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

# Empirical Inkling-2-Mini (UD-Q4_K_M, 24 layers, 16 SWA + 8 Full, 8 KV heads, D=128) footprints
FIXED_MODEL_GPU_MIB = 1280.0
STATIC_12LOOP_EXPERTS_MIB = 6560.0
DSPARK_GPU_MIB = 555.0
SWA_KV_Q8_MIB = 110.0
SWA_KV_F16_MIB = 218.0
FULL_KV_Q8_MIB_PER_1K = 17.0
FULL_KV_F16_MIB_PER_1K = 34.0
CLUSTER_KV_GPU_PEAK_MIB = 310.0  # local_k/v + 64-slot VRAM LRU + centroids + ClusterFastPool + build scratch
GRAPH_AND_SCRATCH_GPU_MIB = 450.0
EAGER_SCRATCH_GPU_MIB = 300.0
GPU_SAFETY_MARGIN_MIB = 150.0

BASE_PROCESS_RAM_MIB = 4200.0  # Python + PyTorch + ggml + active CPU expert working set
OS_RAM_FLOOR_MIB = 1536.0
HOST_KV_Q8_MIB_PER_1K = 16.6
CLUSTER_BUILD_TRANSIENT_RAM_MIB = 600.0
DISK_OS_FLOOR_GIB = 2.0


@dataclass(frozen=True)
class ResourceEstimate:
    ctx_len: int
    # GPU VRAM (MiB)
    gpu_total_mib: float
    gpu_free_mib: float
    gpu_required_mib: float
    gpu_breakdown: dict[str, float]
    # Host RAM (MiB)
    ram_total_mib: float
    ram_avail_mib: float
    ram_required_mib: float
    ram_pinned_mib: float
    ram_breakdown: dict[str, float]
    # Disk (GiB)
    disk_enabled: bool
    disk_dir: str
    disk_free_gib: float
    disk_existing_gib: float
    disk_budget_gib: float

    def summary_lines(self) -> list[str]:
        g = self.gpu_breakdown
        r = self.ram_breakdown
        lines = [
            f"Context length: {self.ctx_len:,} tokens",
            (
                f"GPU VRAM: required {self.gpu_required_mib:.0f} MiB / "
                f"available {self.gpu_free_mib:.0f} MiB (total {self.gpu_total_mib:.0f} MiB) "
                f"[base={g['base']:.0f}, experts={g['experts']:.0f}, dspark={g['dspark']:.0f}, "
                f"swa_kv={g['swa_kv']:.0f}, full_kv={g['full_kv']:.0f}, graphs={g['graphs']:.0f}]"
            ),
            (
                f"Host RAM: required {self.ram_required_mib:.0f} MiB (pinned {self.ram_pinned_mib:.0f} MiB) / "
                f"available {self.ram_avail_mib:.0f} MiB (total {self.ram_total_mib:.0f} MiB) "
                f"[runtime={r['runtime']:.0f}, ctx_host_kv={r['ctx_host_kv']:.0f}, prefix_ram={r['prefix_ram']:.0f}]"
            ),
        ]
        if self.disk_enabled:
            lines.append(
                f"Disk LRU ({self.disk_dir}): budget {self.disk_budget_gib:.1f} GiB / "
                f"usable {self.disk_free_gib + self.disk_existing_gib:.1f} GiB "
                f"(free={self.disk_free_gib:.1f} GiB, existing_cache={self.disk_existing_gib:.1f} GiB)"
            )
        else:
            lines.append("Disk LRU: disabled")
        return lines


def read_host_memory_mib() -> tuple[float, float]:
    """Return (MemTotal MiB, MemAvailable MiB) from /proc/meminfo."""
    total_kb = avail_kb = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
    except OSError:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        total_kb = (pages * psize) // 1024
        avail_kb = total_kb
    return total_kb / 1024.0, avail_kb / 1024.0


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def estimate_resources(
    *,
    ctx_len: int,
    expert_cache_mib: int,
    kv_cache_type: str,
    cluster_kv: bool,
    spec_draft: int,
    prefix_cache_mib: int,
    execution: str | None = None,
    disk_cache_enabled: bool = False,
    disk_cache_dir: str | Path = "./prev_convos",
    disk_cache_gb: float = 100.0,
    cluster_max_clusters: int = 4096,
    cluster_lru_slots: int = 64,
    cluster_max_size: int = 64,
    gpu_free_mib: float | None = None,
    gpu_total_mib: float | None = None,
    ram_total_mib: float | None = None,
    ram_avail_mib: float | None = None,
    disk_free_gib: float | None = None,
    disk_existing_gib: float | None = None,
) -> ResourceEstimate:
    if ctx_len <= 0:
        raise ValueError(f"ctx_len must be positive, got {ctx_len}")
    if kv_cache_type not in ("q8_0", "f16"):
        raise ValueError(f"Unsupported kv_cache_type: {kv_cache_type}")

    if gpu_free_mib is None or gpu_total_mib is None:
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            gpu_free_mib = free_b / MIB
            gpu_total_mib = total_b / MIB
        else:
            gpu_free_mib = 0.0
            gpu_total_mib = 0.0

    if ram_total_mib is None or ram_avail_mib is None:
        ram_total_mib, ram_avail_mib = read_host_memory_mib()

    # GPU VRAM calculation
    experts_mib = float(expert_cache_mib) if expert_cache_mib > 0 else STATIC_12LOOP_EXPERTS_MIB
    dspark_mib = DSPARK_GPU_MIB if spec_draft > 0 else 0.0
    swa_mib = SWA_KV_Q8_MIB if kv_cache_type == "q8_0" else SWA_KV_F16_MIB
    if cluster_kv and kv_cache_type == "q8_0":
        # ClusterKV bounds full-attention GPU VRAM to O(1) regardless of ctx_len up to 256K.
        # Scale centroid/LRU portion slightly if custom cluster params are overridden.
        vram_lru_mib = (8 * 8 * cluster_lru_slots * cluster_max_size * 128 * 2 * 2) / MIB
        centroid_mib = (8 * 8 * min(cluster_max_clusters, max(512, (ctx_len + 31) // 32)) * 128 * 2 * 2) / MIB
        full_kv_mib = max(CLUSTER_KV_GPU_PEAK_MIB, 36.0 + vram_lru_mib + centroid_mib + 68.0)
    else:
        rate = FULL_KV_Q8_MIB_PER_1K if kv_cache_type == "q8_0" else FULL_KV_F16_MIB_PER_1K
        full_kv_mib = (ctx_len / 1024.0) * rate
    graphs_mib = EAGER_SCRATCH_GPU_MIB if execution == "eager" else GRAPH_AND_SCRATCH_GPU_MIB
    gpu_breakdown = {
        "base": FIXED_MODEL_GPU_MIB,
        "experts": experts_mib,
        "dspark": dspark_mib,
        "swa_kv": swa_mib,
        "full_kv": full_kv_mib,
        "graphs": graphs_mib,
    }
    gpu_required_mib = sum(gpu_breakdown.values())

    # Host RAM calculation
    if cluster_kv and kv_cache_type == "q8_0":
        # HostStreamPrefill Q8_0 archive + transient per-layer cluster build + packed host_k/v slabs
        ctx_host_kv_mib = (ctx_len / 1024.0) * HOST_KV_Q8_MIB_PER_1K + (
            CLUSTER_BUILD_TRANSIENT_RAM_MIB if ctx_len > 1024 else 0.0
        )
        # Cluster slabs can allocate up to C_max * B_max worst-case sparse fill
        c_est = min(cluster_max_clusters, max(512, (ctx_len + 31) // 32))
        slab_max_mib = (8 * 8 * c_est * cluster_max_size * 136 * 2) / MIB
        ctx_host_kv_mib = max(ctx_host_kv_mib, slab_max_mib if ctx_len > 4096 else ctx_host_kv_mib)
    else:
        ctx_host_kv_mib = 0.0
    prefix_ram_mib = float(max(0, prefix_cache_mib))
    ram_breakdown = {
        "runtime": BASE_PROCESS_RAM_MIB,
        "ctx_host_kv": ctx_host_kv_mib,
        "prefix_ram": prefix_ram_mib,
    }
    ram_pinned_mib = ctx_host_kv_mib + prefix_ram_mib
    ram_required_mib = sum(ram_breakdown.values())

    # Disk calculation
    d_path = Path(disk_cache_dir).resolve()
    if disk_cache_enabled:
        if disk_existing_gib is None:
            disk_existing_gib = dir_size_bytes(d_path) / GIB
        if disk_free_gib is None:
            probe = d_path
            while not probe.exists() and probe.parent != probe:
                probe = probe.parent
            disk_free_gib = shutil.disk_usage(probe).free / GIB
    else:
        disk_existing_gib = 0.0
        disk_free_gib = 0.0

    return ResourceEstimate(
        ctx_len=ctx_len,
        gpu_total_mib=gpu_total_mib,
        gpu_free_mib=gpu_free_mib,
        gpu_required_mib=gpu_required_mib,
        gpu_breakdown=gpu_breakdown,
        ram_total_mib=ram_total_mib,
        ram_avail_mib=ram_avail_mib,
        ram_required_mib=ram_required_mib,
        ram_pinned_mib=ram_pinned_mib,
        ram_breakdown=ram_breakdown,
        disk_enabled=disk_cache_enabled,
        disk_dir=str(d_path),
        disk_free_gib=disk_free_gib,
        disk_existing_gib=disk_existing_gib,
        disk_budget_gib=float(disk_cache_gb),
    )


def validate_startup_resources(est: ResourceEstimate) -> None:
    """Fail fast with a detailed itemized MemoryError if GPU, Host RAM, or Disk cannot fit."""
    errors: list[str] = []

    if est.gpu_total_mib <= 0:
        errors.append("No CUDA GPU detected.")
    elif est.gpu_required_mib + GPU_SAFETY_MARGIN_MIB > est.gpu_free_mib:
        deficit = (est.gpu_required_mib + GPU_SAFETY_MARGIN_MIB) - est.gpu_free_mib
        errors.append(
            f"Insufficient GPU VRAM for ctx_len={est.ctx_len:,}: need "
            f"{est.gpu_required_mib:.0f} MiB (+{GPU_SAFETY_MARGIN_MIB:.0f} MiB margin), "
            f"only {est.gpu_free_mib:.0f} MiB free (short by {deficit:.0f} MiB). "
            f"Enable --cluster-kv, reduce --ctx-len, or lower --expert-cache-mib."
        )

    usable_ram_mib = max(0.0, est.ram_avail_mib - OS_RAM_FLOOR_MIB)
    if est.ram_required_mib > usable_ram_mib:
        deficit = est.ram_required_mib - usable_ram_mib
        errors.append(
            f"Insufficient Host RAM for ctx_len={est.ctx_len:,}: need "
            f"{est.ram_required_mib:.0f} MiB (pinned {est.ram_pinned_mib:.0f} MiB), "
            f"usable RAM is {usable_ram_mib:.0f} MiB ({est.ram_avail_mib:.0f} MiB available "
            f"minus {OS_RAM_FLOOR_MIB:.0f} MiB OS floor; short by {deficit:.0f} MiB). "
            f"Reduce --ctx-len or set --prefix-cache-mib 0."
        )

    if est.disk_enabled:
        if est.disk_budget_gib <= 0:
            errors.append(f"--disk-cache-gb must be positive, got {est.disk_budget_gib}")
        else:
            usable_disk_gib = est.disk_free_gib + est.disk_existing_gib - DISK_OS_FLOOR_GIB
            if est.disk_budget_gib > usable_disk_gib:
                errors.append(
                    f"Insufficient disk space at {est.disk_dir} for --disk-cache-gb "
                    f"{est.disk_budget_gib:.1f} GiB: usable space is {usable_disk_gib:.1f} GiB "
                    f"({est.disk_free_gib:.1f} GiB free + {est.disk_existing_gib:.1f} GiB existing cache "
                    f"- {DISK_OS_FLOOR_GIB:.1f} GiB OS floor)."
                )

    if errors:
        detail = "\n  - ".join(errors)
        summary = "\n  ".join(est.summary_lines())
        raise MemoryError(
            f"Startup resource check FAILED (fail-fast):\n  - {detail}\n\n"
            f"Resource breakdown:\n  {summary}"
        )


def warmup_and_hold_gpu_pools(runtime, est: ResourceEstimate) -> dict[str, float]:
    """Warm up CUDA graphs & pre-reserve steady-state GPU KV headroom so runtime cannot OOM."""
    # 1. Warm up CUDA graphs (prefill + decode/speculative verify capture) and discard state.
    for _ in runtime.stream("Compute 2 + 2.", max_tokens=20, effort="low", temperature=0.0):
        pass
    runtime.forward.reset()
    if runtime.drafter is not None:
        runtime.drafter.reset()
    runtime._live_tokens.clear()
    if runtime.prefix_cache is not None:
        runtime.prefix_cache.clear()
        runtime.prefix_cache.reset_stats()
    if getattr(runtime, "disk_cache", None) is not None:
        runtime.disk_cache.reset_stats()
    gc.collect()

    # 2. Pre-allocate ClusterFastPool (shared pinned RAM + GPU staging across all 8 layers)
    cache = getattr(runtime.forward, "cache", None)
    if cache is not None and getattr(cache, "cluster_kv", None) is not None:
        cache.cluster_kv._get_fast_pool(8, 128)

    # 3. Probe-allocate worst-case dynamic KV headroom into PyTorch's caching allocator
    # so GPU VRAM is held cleanly upfront (like vLLM/SGLang) and fail fast if fragmented.
    kv_reserve_mib = est.gpu_breakdown["full_kv"] + est.gpu_breakdown["swa_kv"]
    reserve_bytes = int(kv_reserve_mib * MIB)
    free_b, total_b = torch.cuda.mem_get_info()
    # Account for blocks already cached by PyTorch allocator (reusable without extra cudaMalloc)
    cached_reusable_b = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
    if free_b + cached_reusable_b < reserve_bytes:
        raise MemoryError(
            f"Post-warmup GPU VRAM check FAILED: need {kv_reserve_mib:.0f} MiB for "
            f"ctx_len={est.ctx_len:,} KV cache, but only "
            f"{(free_b + cached_reusable_b) / MIB:.0f} MiB remains after model & CUDA graph load."
        )
    try:
        # Allocate and immediately drop to warm PyTorch's block pool without fragmenting
        probe = torch.empty((reserve_bytes,), dtype=torch.uint8, device="cuda")
        del probe
    except torch.OutOfMemoryError as exc:
        raise MemoryError(
            f"Failed to reserve {kv_reserve_mib:.0f} MiB contiguous GPU KV headroom "
            f"for ctx_len={est.ctx_len:,}: {exc}"
        ) from exc

    free_after, _ = torch.cuda.mem_get_info()
    return {
        "gpu_total_mib": total_b / MIB,
        "gpu_allocated_mib": torch.cuda.memory_allocated() / MIB,
        "gpu_reserved_mib": torch.cuda.memory_reserved() / MIB,
        "gpu_free_mib": free_after / MIB,
        "kv_verified_mib": kv_reserve_mib,
    }
