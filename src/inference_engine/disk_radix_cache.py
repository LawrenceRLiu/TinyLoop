"""Bounded on-disk LRU Radix Tree KV cache (`./prev_convos`) for dense & ClusterKV sessions."""

from __future__ import annotations

import copy
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import torch

from .dspark import (
    DSPARK_BLOCK_SIZE,
    DSPARK_FULL_RING,
    DSPARK_NUM_LAYERS,
    DSPARK_SWA_PATTERN,
    DSPARK_SWA_RING,
)

INDEX_VERSION = 1
GIB = 1024 * 1024 * 1024


@dataclass
class RadixNode:
    node_id: str
    edge: list[int] = field(default_factory=list)
    depth: int = 0
    parent_id: str | None = None
    children: dict[int, str] = field(default_factory=dict)
    snapshot_file: str | None = None
    nbytes: int = 0
    last_used: float = 0.0
    is_prefix_checkpoint: bool = False
    has_logits: bool = False
    kv_mode: str = "dense"
    kv_cache_type: str = "q8_0"

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "edge": self.edge,
            "depth": self.depth,
            "parent_id": self.parent_id,
            "children": {str(k): v for k, v in self.children.items()},
            "snapshot_file": self.snapshot_file,
            "nbytes": self.nbytes,
            "last_used": self.last_used,
            "is_prefix_checkpoint": self.is_prefix_checkpoint,
            "has_logits": self.has_logits,
            "kv_mode": self.kv_mode,
            "kv_cache_type": self.kv_cache_type,
        }

    @classmethod
    def from_dict(cls, data: dict) -> RadixNode:
        return cls(
            node_id=str(data["node_id"]),
            edge=[int(x) for x in data.get("edge", [])],
            depth=int(data.get("depth", 0)),
            parent_id=data.get("parent_id"),
            children={int(k): str(v) for k, v in data.get("children", {}).items()},
            snapshot_file=data.get("snapshot_file"),
            nbytes=int(data.get("nbytes", 0)),
            last_used=float(data.get("last_used", 0.0)),
            is_prefix_checkpoint=bool(data.get("is_prefix_checkpoint", False)),
            has_logits=bool(data.get("has_logits", False)),
            kv_mode=str(data.get("kv_mode", "dense")),
            kv_cache_type=str(data.get("kv_cache_type", "q8_0")),
        )


class DiskRadixCache:
    """Persisted LRU Radix Tree storing exact hybrid KV + ShortConv + DSpark snapshots on disk."""

    def __init__(self, cache_dir: str | Path = "./prev_convos", budget_gb: float = 100.0):
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_dir / "radix_index.json"
        self.budget_bytes = max(0, int(float(budget_gb) * GIB))
        self.nodes: dict[str, RadixNode] = {"root": RadixNode(node_id="root")}
        self.used_bytes = 0
        self.reset_stats()
        self._load_index()

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0
        self.saves = 0
        self.evictions = 0
        self.superseded = 0
        self.save_ms = 0.0
        self.restore_ms = 0.0
        self.cached_tokens_reused = 0

    def stats(self) -> dict:
        snap_count = sum(1 for n in self.nodes.values() if n.snapshot_file is not None)
        return {
            "dir": str(self.cache_dir),
            "snapshots": snap_count,
            "nodes": len(self.nodes),
            "used_gib": round(self.used_bytes / GIB, 3),
            "budget_gib": round(self.budget_bytes / GIB, 3),
            "hits": self.hits,
            "misses": self.misses,
            "saves": self.saves,
            "evictions": self.evictions,
            "superseded": self.superseded,
            "save_ms": round(self.save_ms, 2),
            "restore_ms": round(self.restore_ms, 2),
            "cached_tokens_reused": self.cached_tokens_reused,
        }

    def _load_index(self) -> None:
        if self.index_path.is_file():
            try:
                raw = json.loads(self.index_path.read_text(encoding="utf-8"))
                if raw.get("version") == INDEX_VERSION and isinstance(raw.get("nodes"), dict):
                    loaded = {nid: RadixNode.from_dict(nd) for nid, nd in raw["nodes"].items()}
                    if "root" in loaded:
                        self.nodes = loaded
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                self.nodes = {"root": RadixNode(node_id="root")}

        # Reconcile indexed files against actual disk files & remove orphans/partial temps
        referenced: set[str] = set()
        used = 0
        for node in list(self.nodes.values()):
            if node.snapshot_file is None:
                node.nbytes = 0
                continue
            fpath = self.cache_dir / node.snapshot_file
            if fpath.is_file():
                sz = fpath.stat().st_size
                node.nbytes = sz
                used += sz
                referenced.add(node.snapshot_file)
            else:
                node.snapshot_file = None
                node.nbytes = 0
        self.used_bytes = used

        for p in self.cache_dir.iterdir():
            if not p.is_file():
                continue
            if p.name == self.index_path.name:
                continue
            if p.suffix == ".tmp" or (p.suffix == ".kvsnap" and p.name not in referenced):
                try:
                    p.unlink()
                except OSError:
                    pass

        self._prune_empty_nodes()
        self._evict_for(0)
        self._save_index()

    def _save_index(self) -> None:
        payload = {
            "version": INDEX_VERSION,
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
        }
        tmp = self.cache_dir / f"radix_index.{uuid.uuid4().hex[:8]}.tmp"
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.index_path)

    def _new_id(self) -> str:
        return uuid.uuid4().hex[:16]

    def _insert_path(self, tokens: list[int] | tuple[int, ...]) -> RadixNode:
        """Insert token sequence into compressed radix tree and return exact node."""
        cur = self.nodes["root"]
        pos = 0
        n = len(tokens)
        while pos < n:
            first = int(tokens[pos])
            child_id = cur.children.get(first)
            if child_id is None:
                nid = self._new_id()
                leaf = RadixNode(
                    node_id=nid,
                    edge=[int(x) for x in tokens[pos:]],
                    depth=n,
                    parent_id=cur.node_id,
                )
                self.nodes[nid] = leaf
                cur.children[first] = nid
                return leaf
            child = self.nodes[child_id]
            edge = child.edge
            # Find common prefix length between tokens[pos:] and edge
            max_k = min(len(edge), n - pos)
            k = 0
            while k < max_k and edge[k] == tokens[pos + k]:
                k += 1
            if k == len(edge):
                cur = child
                pos += k
                continue
            # Split `child` at offset `k`
            mid_id = self._new_id()
            mid = RadixNode(
                node_id=mid_id,
                edge=edge[:k],
                depth=cur.depth + k,
                parent_id=cur.node_id,
                children={edge[k]: child.node_id},
            )
            child.edge = edge[k:]
            child.parent_id = mid_id
            cur.children[first] = mid_id
            self.nodes[mid_id] = mid
            pos += k
            if pos == n:
                return mid
            leaf_id = self._new_id()
            leaf = RadixNode(
                node_id=leaf_id,
                edge=[int(x) for x in tokens[pos:]],
                depth=n,
                parent_id=mid_id,
            )
            mid.children[int(tokens[pos])] = leaf_id
            self.nodes[leaf_id] = leaf
            return leaf
        return cur

    def _has_snapshot_descendant(self, node: RadixNode) -> bool:
        stack = list(node.children.values())
        while stack:
            cid = stack.pop()
            c = self.nodes.get(cid)
            if c is None:
                continue
            if c.snapshot_file is not None:
                return True
            stack.extend(c.children.values())
        return False

    def _delete_snapshot(self, node: RadixNode) -> None:
        if node.snapshot_file is not None:
            fpath = self.cache_dir / node.snapshot_file
            try:
                if fpath.exists():
                    fpath.unlink()
            except OSError:
                pass
            self.used_bytes = max(0, self.used_bytes - node.nbytes)
            node.snapshot_file = None
            node.nbytes = 0
            node.has_logits = False

    def _prune_node_upward(self, node_id: str | None) -> None:
        cur_id = node_id
        while cur_id and cur_id != "root":
            node = self.nodes.get(cur_id)
            if node is None:
                break
            if node.snapshot_file is not None:
                break
            if len(node.children) == 0:
                parent_id = node.parent_id
                if parent_id and parent_id in self.nodes:
                    p = self.nodes[parent_id]
                    if node.edge:
                        p.children.pop(node.edge[0], None)
                self.nodes.pop(cur_id, None)
                cur_id = parent_id
            elif len(node.children) == 1:
                # Compress single-child non-snapshot internal node back into its child
                only_child_id = next(iter(node.children.values()))
                child = self.nodes[only_child_id]
                child.edge = node.edge + child.edge
                child.parent_id = node.parent_id
                if node.parent_id and node.parent_id in self.nodes:
                    p = self.nodes[node.parent_id]
                    p.children[child.edge[0]] = child.node_id
                self.nodes.pop(cur_id, None)
                break
            else:
                break

    def _prune_empty_nodes(self) -> None:
        # Iteratively prune leaves with no snapshots
        changed = True
        while changed:
            changed = False
            for nid in list(self.nodes.keys()):
                if nid == "root" or nid not in self.nodes:
                    continue
                node = self.nodes[nid]
                if node.snapshot_file is None and len(node.children) <= 1:
                    self._prune_node_upward(nid)
                    changed = True

    def _evict_for(self, needed_bytes: int, *, protect_id: str | None = None) -> bool:
        if self.budget_bytes <= 0 or needed_bytes > self.budget_bytes:
            return False
        while self.used_bytes + needed_bytes > self.budget_bytes:
            candidates = [
                n
                for n in self.nodes.values()
                if n.snapshot_file is not None and n.node_id != protect_id
            ]
            if not candidates:
                break
            # Prefer evicting LRU leaf snapshots (preserving shared hot ancestor prefixes)
            leaves = [n for n in candidates if not self._has_snapshot_descendant(n)]
            pool = leaves if leaves else candidates
            victim = min(pool, key=lambda n: (n.last_used, -n.depth))
            vid = victim.node_id
            self._delete_snapshot(victim)
            self._prune_node_upward(vid)
            self.evictions += 1
        return self.used_bytes + needed_bytes <= self.budget_bytes

    def _supersede_linear_ancestor(self, node: RadixNode) -> None:
        """Replace immediate non-prefix ancestor snapshot if it is an unbranched earlier turn."""
        cur_id = node.parent_id
        while cur_id and cur_id != "root":
            anc = self.nodes.get(cur_id)
            if anc is None:
                break
            if len(anc.children) > 1:
                # Shared branch point across conversations -> keep ancestor!
                break
            if anc.snapshot_file is not None:
                if not anc.is_prefix_checkpoint:
                    self._delete_snapshot(anc)
                    self.superseded += 1
                    self._prune_node_upward(anc.node_id)
                break
            cur_id = anc.parent_id

    def match(
        self,
        tokens: list[int] | tuple[int, ...],
        *,
        allow_exact: bool = True,
        kv_cache_type: str | None = None,
    ) -> RadixNode | None:
        """Walk radix tree to find the longest cached prefix snapshot on disk."""
        if not tokens or self.budget_bytes <= 0:
            return None
        cur = self.nodes["root"]
        pos = 0
        n = len(tokens)
        best: RadixNode | None = None
        visited_snaps: list[RadixNode] = []

        while pos < n:
            child_id = cur.children.get(int(tokens[pos]))
            if child_id is None:
                break
            child = self.nodes.get(child_id)
            if child is None:
                break
            edge = child.edge
            if pos + len(edge) > n:
                break
            # Exact edge comparison
            matched = True
            for i, etok in enumerate(edge):
                if tokens[pos + i] != etok:
                    matched = False
                    break
            if not matched:
                break
            cur = child
            pos += len(edge)
            if cur.snapshot_file is not None:
                if kv_cache_type is not None and cur.kv_cache_type != kv_cache_type:
                    continue
                if cur.depth == n and (not allow_exact or not cur.has_logits):
                    continue
                if (self.cache_dir / cur.snapshot_file).is_file():
                    best = cur
                    visited_snaps.append(cur)

        if best is not None:
            now = time.time()
            for sn in visited_snaps:
                sn.last_used = now
            self._save_index()
        return best

    def has(self, tokens: list[int] | tuple[int, ...], *, kv_cache_type: str | None = None) -> bool:
        node = self.match(tokens, allow_exact=True, kv_cache_type=kv_cache_type)
        return node is not None and node.depth == len(tokens)

    @torch.inference_mode()
    def save(
        self,
        tokens: list[int] | tuple[int, ...],
        cache,
        drafter=None,
        last_logits: torch.Tensor | None = None,
        *,
        is_prefix_checkpoint: bool = False,
        kv_cache_type: str = "q8_0",
    ) -> RadixNode | None:
        """Atomically serialize live hybrid session (dense or ClusterKV) into the disk radix tree."""
        if self.budget_bytes <= 0 or not tokens or cache is None:
            return None
        t0 = perf_counter()

        # Check if exact node already exists with equal or better (has_logits) state
        node = self._insert_path(tokens)
        if (
            node.snapshot_file is not None
            and (self.cache_dir / node.snapshot_file).is_file()
            and node.kv_cache_type == kv_cache_type
            and (node.has_logits or last_logits is None)
        ):
            node.last_used = time.time()
            if is_prefix_checkpoint:
                node.is_prefix_checkpoint = True
            self._save_index()
            return node

        cluster_mgr = getattr(cache, "cluster_kv", None)
        is_cluster = bool(cluster_mgr is not None and cluster_mgr.active)
        kv_mode = "cluster" if is_cluster else "dense"

        # Extract SWA (and dense full-attn if not ClusterKV) without mutating active decode slots!
        kv_layers = []
        conv_states = []
        slots = getattr(cache, "slots", {})
        host_pf = getattr(cache, "host_prefill", None)
        for layer_idx, layer in enumerate(cache.layers):
            is_sliding = bool(getattr(layer, "is_sliding", False))
            if not (is_cluster and not is_sliding):
                seen = layer.get_seq_length()
                k_cpu = v_cpu = None
                hl = (
                    host_pf.layers.get(layer_idx)
                    if (host_pf is not None and not is_sliding)
                    else None
                )
                if hl is not None and hl.near_k is not None and hl.seen > 0:
                    seen = hl.seen
                    near_k = hl.near_k[:, :, : hl.near_len, :].contiguous().cpu()
                    near_v = hl.near_v[:, :, : hl.near_len, :].contiguous().cpu()
                    if hl.host_len > 0 and hl.host_k is not None:
                        k_cpu = torch.cat(
                            [hl.host_k[:, :, : hl.host_len, :], near_k], dim=2
                        ).contiguous()
                        v_cpu = torch.cat(
                            [hl.host_v[:, :, : hl.host_len, :], near_v], dim=2
                        ).contiguous()
                    else:
                        k_cpu, v_cpu = near_k, near_v
                elif layer_idx in slots and seen > 0:
                    slot = slots[layer_idx]
                    if is_sliding:
                        window = layer.sliding_window
                        mirror = cache._mirror(window)
                        keep = min(seen, window - 1)
                        r_start = (seen - keep) % mirror
                        if r_start + keep <= mirror:
                            k_cpu = slot.keys[..., r_start : r_start + keep, :].contiguous().cpu()
                            v_cpu = slot.values[..., r_start : r_start + keep, :].contiguous().cpu()
                        else:
                            first = mirror - r_start
                            tail = keep - first
                            k_cpu = torch.cat(
                                [slot.keys[..., r_start:mirror, :], slot.keys[..., :tail, :]],
                                dim=-2,
                            ).contiguous().cpu()
                            v_cpu = torch.cat(
                                [slot.values[..., r_start:mirror, :], slot.values[..., :tail, :]],
                                dim=-2,
                            ).contiguous().cpu()
                    else:
                        k_cpu = slot.keys[..., :seen, :].contiguous().cpu()
                        v_cpu = slot.values[..., :seen, :].contiguous().cpu()
                elif (
                    getattr(layer, "is_initialized", False)
                    and layer.keys is not None
                    and layer.values is not None
                ):
                    k_cpu = layer.keys.contiguous().cpu()
                    v_cpu = layer.values.contiguous().cpu()
                if k_cpu is not None and v_cpu is not None:
                    kv_layers.append((layer_idx, k_cpu, v_cpu, int(seen), is_sliding))

            c_states = getattr(layer, "conv_states", None)
            has_prev = getattr(layer, "has_previous_state", None)
            if c_states is not None and has_prev is not None:
                for state_idx, st in c_states.items():
                    if has_prev.get(state_idx, False) and st is not None:
                        conv_states.append((layer_idx, int(state_idx), st.float().contiguous().cpu()))

        cluster_layers = []
        if is_cluster:
            for idx in sorted(cluster_mgr.layers.keys()):
                cluster_layers.append(cluster_mgr.layers[idx].export_compact_state())

        dspark_state = None
        if drafter is not None and drafter.ctx_len > 0 and drafter.k_cache[0] is not None:
            d_ctx = int(drafter.ctx_len)
            d_kv = []
            for il in range(DSPARK_NUM_LAYERS):
                ring = DSPARK_SWA_RING if DSPARK_SWA_PATTERN[il] else DSPARK_FULL_RING
                keep = min(d_ctx, ring)
                d_kv.append(
                    (
                        drafter.k_cache[il][:, :, :keep, :].contiguous().cpu(),
                        drafter.v_cache[il][:, :, :keep, :].contiguous().cpu(),
                    )
                )
            d_frnn = drafter.last_f_rnn.float().contiguous().cpu() if drafter.last_f_rnn is not None else None
            dspark_state = (d_ctx, d_kv, d_frnn)

        logits_cpu = last_logits.float().contiguous().cpu() if last_logits is not None else None
        payload = {
            "version": INDEX_VERSION,
            "n_tokens": len(tokens),
            "kv_mode": kv_mode,
            "kv_cache_type": kv_cache_type,
            "kv_layers": kv_layers,
            "cluster_layers": cluster_layers,
            "conv_states": conv_states,
            "dspark": dspark_state,
            "last_logits": logits_cpu,
        }

        fname = f"{node.node_id}.kvsnap"
        tmp_path = self.cache_dir / f"{node.node_id}.{uuid.uuid4().hex[:8]}.tmp"
        final_path = self.cache_dir / fname
        try:
            torch.save(payload, tmp_path)
            fsize = tmp_path.stat().st_size
        except OSError:
            tmp_path.unlink(missing_ok=True)
            self._prune_node_upward(node.node_id)
            return None

        # Replace existing file on same node if updating with logits
        old_bytes = node.nbytes if node.snapshot_file is not None else 0
        delta_needed = max(0, fsize - old_bytes)
        if not self._evict_for(delta_needed, protect_id=node.node_id):
            tmp_path.unlink(missing_ok=True)
            if node.snapshot_file is None:
                self._prune_node_upward(node.node_id)
            return None

        os.replace(tmp_path, final_path)
        self.used_bytes = max(0, self.used_bytes - old_bytes) + fsize
        node.snapshot_file = fname
        node.nbytes = fsize
        node.last_used = time.time()
        node.is_prefix_checkpoint = node.is_prefix_checkpoint or is_prefix_checkpoint
        node.has_logits = logits_cpu is not None
        node.kv_mode = kv_mode
        node.kv_cache_type = kv_cache_type

        if not is_prefix_checkpoint:
            self._supersede_linear_ancestor(node)
        self._save_index()
        self.saves += 1
        self.save_ms += (perf_counter() - t0) * 1000.0
        return node

    @torch.inference_mode()
    def restore(
        self,
        node: RadixNode,
        cache,
        drafter=None,
        *,
        config=None,
        device: str | torch.device = "cuda",
    ) -> torch.Tensor | None:
        """Restore dense or ClusterKV hybrid state from a disk radix snapshot."""
        if node.snapshot_file is None:
            return None
        fpath = self.cache_dir / node.snapshot_file
        if not fpath.is_file():
            return None

        t0 = perf_counter()
        payload = torch.load(fpath, map_location="cpu", weights_only=False)
        dev = torch.device(device)

        # Match Inkling2LoopModel.forward's lazy loop-cache expansion (24 -> 48 layers).
        if (
            config is not None
            and len(cache.layers) == getattr(config, "num_hidden_layers", -1)
            and getattr(config, "loop_num_passes", 1) > 1
        ):
            loop_start = config.loop_layer_index_start
            loop_end = config.loop_layer_index_end
            loop_cache_layers = cache.layers[loop_start:loop_end]
            cache.layers += [
                copy.deepcopy(layer)
                for layer in loop_cache_layers * (config.loop_num_passes - 1)
            ]

        if hasattr(cache, "slots"):
            cache.slots.clear()
            cache.enabled = False
            cache.graph_position = None
        if getattr(cache, "host_prefill", None) is not None:
            cache.host_prefill.reset()
        if getattr(cache, "cluster_kv", None) is not None:
            cache.cluster_kv.reset()

        for layer_idx, state_idx, st_cpu in payload["conv_states"]:
            layer = cache.layers[layer_idx]
            st_gpu = st_cpu.to(dev, non_blocking=True)
            layer.conv_states[state_idx] = st_gpu
            if hasattr(layer, "is_conv_states_initialized"):
                layer.is_conv_states_initialized[state_idx] = True
            layer.has_previous_state[state_idx] = True
            if hasattr(layer, "conv_kernel_size"):
                layer.conv_kernel_size[state_idx] = st_gpu.shape[-1]
            layer.device = dev
            layer.dtype = torch.float32

        host_pf = getattr(cache, "host_prefill", None)
        use_host_pf_restore = (
            payload["kv_mode"] == "dense"
            and host_pf is not None
            and payload.get("kv_cache_type") == "q8_0"
        )
        for layer_idx, k_cpu, v_cpu, seen, is_sliding in payload["kv_layers"]:
            layer = cache.layers[layer_idx]
            if use_host_pf_restore and not is_sliding and k_cpu.dtype == torch.uint8 and seen > 0:
                kv_heads = k_cpu.shape[1]
                head_dim = (k_cpu.shape[-1] // 34) * 32
                hl = host_pf.get_or_create(layer_idx, kv_heads, head_dim, dev)
                keep_near = min(seen, hl.LOCAL_KEEP)
                far_n = seen - keep_near
                if far_n > 0:
                    hl._ensure_host_capacity(far_n)
                    hl.host_k[:, :, :far_n, :].copy_(k_cpu[:, :, :far_n, :])
                    hl.host_v[:, :, :far_n, :].copy_(v_cpu[:, :, :far_n, :])
                    hl.host_len = far_n
                hl.near_k[:, :, :keep_near, :].copy_(
                    k_cpu[:, :, far_n:seen, :].to(dev, non_blocking=True)
                )
                hl.near_v[:, :, :keep_near, :].copy_(
                    v_cpu[:, :, far_n:seen, :].to(dev, non_blocking=True)
                )
                hl.near_len = keep_near
                layer.dtype = torch.uint8
                layer.device = dev
                layer.is_initialized = True
                layer.keys = None
                layer.values = None
                layer.get_seq_length = lambda _hl=hl: _hl.seen
                continue
            k_gpu = k_cpu.to(dev, non_blocking=True)
            v_gpu = v_cpu.to(dev, non_blocking=True)
            layer.dtype = k_gpu.dtype
            layer.device = dev
            layer.is_initialized = True
            layer.keys = k_gpu
            layer.values = v_gpu
            if is_sliding:
                layer.cumulative_length = int(seen)
                if hasattr(layer, "_sliding_window_tensor"):
                    layer._sliding_window_tensor = layer._sliding_window_tensor.to(dev)
            if "get_seq_length" in layer.__dict__:
                del layer.__dict__["get_seq_length"]

        if payload["kv_mode"] == "cluster" and payload["cluster_layers"]:
            cluster_mgr = getattr(cache, "cluster_kv", None)
            if cluster_mgr is None:
                raise RuntimeError("Cannot restore ClusterKV snapshot when ClusterKV is disabled")
            cluster_mgr.restore_from_states(cache, payload["cluster_layers"], dev)

        dspark_state = payload.get("dspark")
        if drafter is not None and dspark_state is not None:
            d_ctx, d_kv, d_frnn = dspark_state
            drafter.reset()
            drafter._ensure_kv_capacity(d_ctx + DSPARK_BLOCK_SIZE)
            for il, (dk_cpu, dv_cpu) in enumerate(d_kv):
                keep = dk_cpu.shape[2]
                drafter.k_cache[il][:, :, :keep, :].copy_(dk_cpu.to(dev, non_blocking=True))
                drafter.v_cache[il][:, :, :keep, :].copy_(dv_cpu.to(dev, non_blocking=True))
            drafter.ctx_len = int(d_ctx)
            drafter.last_f_rnn = d_frnn.to(dev, non_blocking=True) if d_frnn is not None else None

        logits_cpu = payload.get("last_logits")
        restored_logits = logits_cpu.to(dev, non_blocking=True) if logits_cpu is not None else None

        torch.cuda.synchronize()
        self.hits += 1
        self.cached_tokens_reused += node.depth
        self.restore_ms += (perf_counter() - t0) * 1000.0
        return restored_logits
