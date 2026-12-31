# SPDX-License-Identifier: MIT
"""Chunk planner, VRAM allocator, halo LRU cache, CSR remap, and ring driver."""

from __future__ import annotations

import contextlib
import math
import tempfile
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from volumential._runtime.out_of_core._config import (
    _VALID_HALO_SCOPES,
    HaloScope,
    SubtreeStreamConfig,
    SyntheticTreeGeometry,
    VRAMBudgetExceeded,
    _choose_initial_chunk_boxes,
    _device_int_attr,
    _is_discrete_gpu_device,
    _require_int,
    _resolve_opencl_device,
)
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    SubtreeHaloSpec,
    TraversalPlan,
    build_traversal_plan,
    extract_subtree_halos,
)


INT32_MAX: int = (1 << 31) - 1


@dataclass(frozen=True)
class StreamMemoryReport:
    """Memory footprint, halo overhead, and overlap projection for a plan."""

    n_chunks: int
    max_chunk_boxes: int
    max_halo_boxes: int
    peak_vram_bytes: int
    full_problem_bytes: int
    vram_reduction_ratio: float
    halo_overhead_ratio: float
    estimated_overlap_efficiency: float


@dataclass(frozen=True)
class SubtreeChunkSpec:
    """One disjoint Morton-ordered subtree chunk and its surface halo."""

    chunk_index: int
    start: int
    end: int
    box_start: int
    box_end: int
    owned_boxes: np.ndarray
    halo_boxes: np.ndarray
    halo_spec: SubtreeHaloSpec | None
    n_owned: int
    n_halo: int
    chunk_bytes: int
    halo_bytes: int


@dataclass(frozen=True)
class SubtreeChunkPlan:
    """Verified out-of-core Morton subtree chunking plan."""

    config: SubtreeStreamConfig
    chunks: tuple[SubtreeChunkSpec, ...]
    memory_report: StreamMemoryReport
    dofs_per_box: int
    operator_bytes: int
    halo_scope: HaloScope
    morton_leaf_order: np.ndarray | None
    traversal_plan: TraversalPlan | None
    n_input_fields: int = 1
    n_output_fields: int = 1
    is_synthetic: bool = False
    _runtime_cache: dict[str, Any] = field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def n_chunks(self) -> int:
        """Return total number of disjoint Morton chunks in this plan."""
        return len(self.chunks)

    @property
    def active_ring_slots(self) -> int:
        """Return number of ring slots actually needed for this plan."""
        return min(self.config.n_ring_slots, max(1, len(self.chunks)))

    @property
    def halo_specs(self) -> tuple[SubtreeHaloSpec, ...]:
        """Return the underlying List 1-4 ``SubtreeHaloSpec`` tuple."""
        return tuple(ch.halo_spec for ch in self.chunks if ch.halo_spec is not None)


def _analytic_halo(dim: int, n_l: int, cb: int, scope: HaloScope) -> int:
    if cb <= 0 or cb >= n_l:
        return 0
    r, dom = 1 if scope == "list1" else 3, max(1, round(n_l ** (1.0 / dim)))
    base, rem = divmod(max(1, (cb - 1).bit_length()), dim) if cb > 1 else (0, 0)
    cl = tuple(
        min(dom, 1 if cb <= 1 else (1 << (base + (a < rem)))) for a in range(dim)
    )
    vol = math.prod(cl)
    sh = max(0, math.prod(min(dom, s + 2 * r) for s in cl) - vol)
    return min(n_l - cb, math.ceil(sh * 1.15) if vol != cb else sh)


def plan_subtree_stream(
    geom: NativeTreeGeometry | SyntheticTreeGeometry, *, config: SubtreeStreamConfig,
    dofs_per_box: int, operator_bytes: int = 0, n_input_fields: int = 1,
    n_output_fields: int = 1, halo_scope: HaloScope = "list1",
    traversal_plan: TraversalPlan | None = None, queue: Any | None = None,
    target_chunks: int | None = None,
) -> SubtreeChunkPlan:
    """Partition leaf boxes in Morton order into VRAM-bounded streaming chunks."""
    _require_int(dofs_per_box, "dofs_per_box", 1)
    _require_int(operator_bytes, "operator_bytes", 0)
    if target_chunks is not None:
        _require_int(target_chunks, "target_chunks", 1)
    if (
        n_input_fields < 1 or n_output_fields < 1
        or halo_scope not in _VALID_HALO_SCOPES
    ):
        raise ValueError("invalid field counts or halo_scope")
    is_syn = isinstance(geom, SyntheticTreeGeometry)
    if is_syn:
        a_plan = m_leaves = leaf_pos = m_order = None
        n_leaves = geom.n_leaves
    else:
        a_plan = traversal_plan or build_traversal_plan(
            geom, mode="auto", queue=None
        )
        m_order = a_plan.morton_table.morton_order
        leaf_pos = np.flatnonzero(geom.is_leaf_mask[m_order] == 1)
        m_leaves = np.ascontiguousarray(m_order[leaf_pos], dtype=np.int32)
        n_leaves = int(m_leaves.shape[0])
    max_s = _device_int_attr(
        _resolve_opencl_device(queue), "max_mem_alloc_size", None
    )
    bpb, ns = dofs_per_box * config.precision_bytes, config.n_ring_slots
    c_bpb, h_bpb = (n_input_fields + n_output_fields) * bpb, n_input_fields * bpb
    sf_bpb = max(n_input_fields, n_output_fields) * bpb
    full_b, usable = n_leaves * c_bpb, config.max_vram_bytes - operator_bytes
    if usable <= 0:
        raise VRAMBudgetExceeded("operator_bytes leaves no VRAM inside cap")
    max_up = min(n_leaves, (usable // ns) // c_bpb)
    if max_s is not None:
        max_up = min(max_up, max_s // sf_bpb)
    if max_up < config.min_boxes_per_chunk:
        raise VRAMBudgetExceeded("max_vram_bytes cannot fit min_boxes_per_chunk")
    init_c = _choose_initial_chunk_boxes(
        n_leaves, max_up, config.min_boxes_per_chunk, c_bpb, full_b, ns,
        target_chunks, queue,
    )

    def _search(
        cand: int, measure: Callable[[int], tuple[int, int, int, Any]], p2_keep: bool
    ) -> tuple[int, Any]:
        min_b = config.min_boxes_per_chunk
        while cand >= min_b:
            mc, mh, req, meta = measure(cand)
            if req <= config.max_vram_bytes and (
                max_s is None or (mc * sf_bpb <= max_s and mh * h_bpb <= max_s)
            ):
                return cand, meta
            if cand == min_b:
                break
            eff = (
                max(req, operator_bytes + math.ceil(usable * (mh * h_bpb) / max_s))
                if max_s is not None and mh * h_bpb > max_s else req
            )
            sc = usable * 0.95 / max(1, eff - operator_bytes)
            nxt = min(cand - 1, max(min_b, math.floor(cand * sc)))
            if p2_keep and cand > 1:
                p2 = 1 << ((cand - 1).bit_length() - 1)
                if nxt < p2 < cand and p2 >= min_b:
                    nxt = p2
            cand = nxt
        raise VRAMBudgetExceeded(f"max_vram_bytes={config.max_vram_bytes} too small")

    chunks: list[SubtreeChunkSpec] = []
    if is_syn:
        assert isinstance(geom, SyntheticTreeGeometry)
        if (
            target_chunks is None and ns * full_b <= usable
            and (max_s is None or n_leaves * sf_bpb <= max_s)
        ):
            chosen = n_leaves
        else:
            p2 = 1 << (init_c.bit_length() - 1)
            c0 = (
                p2 if target_chunks is None and p2 >= config.min_boxes_per_chunk
                else init_c
            )

            def _msyn(c: int) -> tuple[int, int, int, None]:
                h = _analytic_halo(geom.dim, n_leaves, c, halo_scope)
                if (rem := n_leaves % c) > 0 and c < n_leaves:
                    h = max(h, _analytic_halo(geom.dim, n_leaves, rem, halo_scope))
                return c, h, ns * (c * c_bpb + h * h_bpb) + operator_bytes, None

            chosen, _ = _search(c0, _msyn, False)
        empty, n_est = np.empty(0, np.int32), math.ceil(n_leaves / chosen)
        for cid, s0 in enumerate(range(0, n_leaves, chosen)):
            no = (s1 := min(n_leaves, s0 + chosen)) - s0
            nh = (
                0 if n_est == 1
                else _analytic_halo(geom.dim, n_leaves, no, halo_scope)
            )
            chunks.append(SubtreeChunkSpec(
                cid, s0, s1, s0, s1, empty, empty, None,
                no, nh, no * c_bpb, nh * h_bpb,
            ))
    else:
        assert isinstance(geom, NativeTreeGeometry) and a_plan is not None
        assert leaf_pos is not None and m_order is not None and m_leaves is not None
        n_b = geom.n_boxes
        scopes = (
            ("list1", "list2", "list3", "list4")
            if halo_scope == "all" else (halo_scope,)
        )
        pmap = {
            sc: getattr(a_plan, f"query_{sc}_pairs")(queue=None) for sc in scopes
        }
        ts = [t for t, _ in pmap.values() if t.size]
        ss = [s for _, s in pmap.values() if s.size]
        z0 = np.empty(0, dtype=np.int32)
        sc_t = np.concatenate(ts) if len(ts) > 1 else (ts[0] if ts else z0)
        sc_s = np.concatenate(ss) if len(ss) > 1 else (ss[0] if ss else z0)

        def _mconc(bpc: int) -> tuple[int, int, int, tuple[Any, Any]]:
            lr, br, cur = [], [], 0
            for l0 in range(0, n_leaves, bpc):
                l1 = min(n_leaves, l0 + bpc)
                b1 = n_b if l1 == n_leaves else int(leaf_pos[l1])
                lr.append((l0, l1))
                br.append((cur, b1))
                cur = b1
            mc, mh = max(l1 - l0 for l0, l1 in lr), 0
            if len(br) > 1 and sc_t.size:
                cob = np.empty(n_b, dtype=np.int32)
                for cid, (b0, b1) in enumerate(br):
                    cob[m_order[b0:b1]] = cid
                if np.any(ext := cob[sc_t] != cob[sc_s]):
                    nb64 = np.int64(n_b)
                    ks = (
                        cob[sc_t][ext].astype(np.int64) * nb64
                        + sc_s[ext].astype(np.int64)
                    )
                    cnt = np.bincount(np.unique(ks) // nb64, minlength=len(br))
                    mh = int(cnt.max())
            return mc, mh, ns * (mc * c_bpb + mh * h_bpb) + operator_bytes, (lr, br)

        _, (l_rng, b_rng) = _search(init_c, _mconc, True)
        h_specs = extract_subtree_halos(
            geom, b_rng, plan=a_plan, ordering="morton", queue=None,
            scopes=scopes, precomputed_pairs=pmap,
        )
        for cid, ((l0, l1), (b0, b1), hs) in enumerate(
            zip(l_rng, b_rng, h_specs, strict=True)
        ):
            own = np.ascontiguousarray(m_leaves[l0:l1], np.int32)
            hal = np.ascontiguousarray(
                getattr(hs, f"{halo_scope}_halo_boxes"), np.int32
            )
            no, nh = int(own.shape[0]), int(hal.shape[0])
            chunks.append(SubtreeChunkSpec(
                cid, l0, l1, b0, b1, own, hal, hs, no, nh, no * c_bpb, nh * h_bpb
            ))
    nc = len(chunks)
    max_c = max((c.n_owned for c in chunks), default=0)
    max_h = max((c.n_halo for c in chunks), default=0)
    peak = min(ns, max(1, nc)) * (max_c * c_bpb + max_h * h_bpb) + operator_bytes
    assert peak <= config.max_vram_bytes
    ov = 0.0 if nc <= 1 or ns <= 1 else (1.0 if ns >= 3 else 0.5) * (nc - 1) / nc
    rep = StreamMemoryReport(
        nc, max_c, max_h, peak, full_b, full_b / max(1, peak),
        sum(c.n_halo for c in chunks) / max(1, n_leaves), float(ov),
    )
    return SubtreeChunkPlan(
        config, tuple(chunks), rep, dofs_per_box, operator_bytes, halo_scope,
        m_leaves, a_plan, n_input_fields, n_output_fields, is_syn,
    )


class TrackedDeviceAllocator:
    """Tracked buffer allocator enforcing a strict ``max_vram_bytes`` ceiling."""

    def __init__(self, max_vram_bytes: int, *, operator_bytes: int = 0) -> None:
        _require_int(max_vram_bytes, "max_vram_bytes", 1)
        _require_int(operator_bytes, "operator_bytes", 0)
        if operator_bytes > max_vram_bytes:
            raise VRAMBudgetExceeded("operator_bytes exceeds max_vram_bytes")
        self.max_vram_bytes, self.n_allocations = int(max_vram_bytes), 0
        self.operator_bytes = self.current_bytes = self.peak_bytes = int(
            operator_bytes
        )

    def _reserve(self, nbytes: int) -> None:
        if nbytes < 0:
            raise ValueError(f"logical_nbytes must be >= 0, got {nbytes}")
        if (proj := self.current_bytes + nbytes) > self.max_vram_bytes:
            raise VRAMBudgetExceeded(f"{proj} B > {self.max_vram_bytes} B")
        self.current_bytes, self.peak_bytes = proj, max(self.peak_bytes, proj)
        self.n_allocations += 1

    def allocate_opencl_buffer(
        self, context: Any, logical_nbytes: int, flags: int
    ) -> Any:
        """Allocate a tracked ``pyopencl.Buffer`` enforcing ``max_vram_bytes``."""
        import pyopencl as cl

        self._reserve(logical_nbytes)
        n = int(logical_nbytes)
        return cl.Buffer(context, flags, size=n) if n else None

    def allocate_host_slot(self, logical_nbytes: int) -> np.ndarray:
        """Allocate a tracked host ring slot buffer enforcing ``max_vram_bytes``."""
        self._reserve(logical_nbytes)
        return np.empty(int(logical_nbytes), dtype=np.uint8)

    def release(self, logical_nbytes: int) -> None:
        """Release ``logical_nbytes`` back to the tracked budget."""
        rem = self.current_bytes - int(logical_nbytes)
        self.current_bytes = max(self.operator_bytes, rem)


class HaloLRUCache:
    """Bounded-memory LRU cache for neighbor halo multipole slabs."""

    def __init__(
        self, max_bytes: int, *, allocator: TrackedDeviceAllocator | None = None,
        device_label: str = "halo_lru_cache",
    ) -> None:
        _ = device_label
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes!r}")
        self.max_bytes, self._allocator = int(max_bytes), allocator
        self._entries: OrderedDict[tuple[int, int], tuple[Any, int]] = OrderedDict()
        self.current_bytes = self.peak_bytes = 0
        self.hits = self.misses = self.evictions = self.bytes_saved = 0

    @property
    def n_entries(self) -> int:
        """Number of resident cache entries."""
        return len(self._entries)

    @property
    def hit_rate(self) -> float:
        """Cache hit rate in ``[0.0, 1.0]``."""
        tot = self.hits + self.misses
        return float(self.hits) / float(tot) if tot > 0 else 0.0

    def _rel(self, val: Any) -> None:
        if self._allocator is not None:
            with contextlib.suppress(Exception):
                self._allocator.release(val)

    def get(
        self, key: tuple[int, int], *, saved_bytes_override: int | None = None
    ) -> Any | None:
        """Look up *key*, promoting it to MRU on hit and recording stats."""
        if (item := self._entries.get(key)) is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        ov = saved_bytes_override
        self.bytes_saved += item[1] if ov is None else int(ov)
        return item[0]

    def put(
        self, key: tuple[int, int], value: Any, nbytes: int | None = None
    ) -> bool:
        """Insert or update *key* while strictly enforcing ``max_bytes``."""
        if nbytes is not None:
            size = int(nbytes)
        elif (nb := getattr(value, "nbytes", None)) is not None:
            size = int(nb)
        elif isinstance(getattr(value, "size", None), int):
            size = int(value.size)
        elif isinstance(value, dict):
            size = sum(v.nbytes for v in value.values() if isinstance(v, np.ndarray))
        else:
            raise ValueError("nbytes must be provided for non-ndarray values")
        if size <= 0 or size > self.max_bytes:
            return False
        if key in self._entries:
            ov, ob = self._entries.pop(key)
            self.current_bytes -= ob
            if ov is not value:
                self._rel(ov)
        while self._entries and self.current_bytes + size > self.max_bytes:
            ev_v, ev_b = self._entries.popitem(last=False)[1]
            self.current_bytes -= ev_b
            self.evictions += 1
            self._rel(ev_v)
        self._entries[key] = (value, size)
        self.current_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.current_bytes)
        return True

    def clear(self) -> None:
        """Evict and release all entries."""
        while self._entries:
            self._rel(self._entries.popitem(last=False)[1][0])
        self.current_bytes = 0

    def stats(self) -> dict[str, int | float]:
        """Return a JSON-serializable summary of cache telemetry."""
        return {
            "max_bytes": self.max_bytes, "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes, "n_entries": len(self._entries),
            "hits": self.hits, "misses": self.misses, "evictions": self.evictions,
            "hit_rate": self.hit_rate, "bytes_saved": self.bytes_saved,
        }


@dataclass
class RingSlot:
    """One reusable slot in a fixed-VRAM 2- or 3-slot streaming ring."""

    slot_id: int
    src_buf: Any
    halo_buf: Any
    out_buf: Any
    src_nbytes: int
    halo_nbytes: int
    out_nbytes: int
    h2d_events: list[Any] = field(default_factory=list)
    compute_event: Any = None
    d2h_event: Any = None


@dataclass(frozen=True)
class StreamRunStats:
    """Runtime execution and latency-hiding telemetry from a streaming run."""

    n_chunks: int
    n_ring_slots_used: int
    total_h2d_bytes: int
    total_d2h_bytes: int
    peak_allocated_device_bytes: int
    max_vram_bytes: int
    wall_ms: float
    h2d_ms: float
    compute_ms: float
    d2h_ms: float
    achieved_effective_gbs: float
    overlap_efficiency: float
    backend: Literal["opencl", "cpu"]
    used_loopty_ooc: bool
    device_profiling_used: bool
    memmap_used: bool
    pinned_staging_used: bool = False
    zero_outputs_used: bool = True


def normalize_csr_row_ptr_i64(
    row_ptr: np.ndarray | Sequence[int], *, validate: bool = True
) -> np.ndarray:
    """Return a C-contiguous ``int64`` CSR ``row_ptr`` array."""
    arr = np.ascontiguousarray(row_ptr, dtype=np.int64)
    if validate and (
        arr.ndim != 1 or arr.size < 1 or int(arr[0]) < 0
        or (arr.size > 1 and bool(np.any(arr[1:] < arr[:-1])))
    ):
        raise ValueError("CSR row_ptr must be 1D, >=0, monotonically non-decreasing")
    return arr


def select_col_idx_dtype(n_entries: int) -> np.dtype[Any]:
    """Select polymorphic CSR ``col_idx`` dtype (``int32`` or ``int64``)."""
    if isinstance(n_entries, bool) or not isinstance(n_entries, (int, np.integer)):
        raise TypeError(f"n_entries must be int, got {type(n_entries).__name__}")
    if int(n_entries) < 0:
        raise ValueError(f"n_entries must be >= 0, got {int(n_entries)}")
    return np.dtype(np.int32 if int(n_entries) <= INT32_MAX else np.int64)


def normalize_csr_col_idx(
    col_idx: np.ndarray | Sequence[int], *, n_entries: int | None = None
) -> np.ndarray:
    """Normalize CSR column indices to polymorphic ``int32`` or ``int64``."""
    raw = np.asarray(col_idx)
    if raw.ndim != 1:
        raise ValueError(f"CSR col_idx must be 1D, got shape {raw.shape!r}")
    if raw.size == 0:
        return np.empty(
            0, select_col_idx_dtype(0 if n_entries is None else n_entries)
        )
    if raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"CSR col_idx must have integer dtype, got {raw.dtype}")
    lo, hi = int(raw.min()), int(raw.max())
    if lo < 0 or (n_entries is not None and hi >= int(n_entries)):
        raise ValueError(f"CSR col_idx range [{lo}, {hi}] out of bounds")
    eff = max(hi + 1, 0 if n_entries is None else int(n_entries))
    return np.ascontiguousarray(raw, dtype=select_col_idx_dtype(eff))


@dataclass(frozen=True)
class ChunkLocalCSR:
    """Chunk-local ``int32`` CSR structure remapped from ``int64`` global IDs."""

    row_ptr: np.ndarray
    row_ptr_i32: np.ndarray
    col_idx: np.ndarray
    n_owned: int
    n_halo: int
    nnz: int
    owned_global_ids: np.ndarray
    halo_global_ids: np.ndarray


def _lookup_sorted(
    sorted_vals: np.ndarray, query: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if (n := sorted_vals.size) == 0:
        return np.zeros(query.size, np.intp), np.zeros(query.size, bool)
    pos = np.searchsorted(sorted_vals, query)
    cl = np.minimum(pos, n - 1)
    return cl, (pos < n) & (sorted_vals[cl] == query)


def remap_chunk_csr_to_local_i32(
    row_ptr_global: np.ndarray | Sequence[int],
    col_idx_global: np.ndarray | Sequence[int],
    owned_global_ids: np.ndarray | Sequence[int],
    halo_global_ids: np.ndarray | Sequence[int] | None = None,
    *, row_slice_is_owned: bool = False,
) -> ChunkLocalCSR:
    """Remap ``int64`` global CSR adjacency onto compact chunk-local ``int32``."""
    rp = normalize_csr_row_ptr_i64(row_ptr_global, validate=True)
    cols_all = np.ascontiguousarray(col_idx_global, dtype=np.int64)
    owned = np.ascontiguousarray(owned_global_ids, dtype=np.int64)
    if cols_all.ndim != 1 or owned.ndim != 1:
        raise ValueError("col_idx_global and owned_global_ids must be 1D")
    n_owned, n_rows = int(owned.size), int(rp.size) - 1
    if n_owned > INT32_MAX:
        raise OverflowError(f"chunk n_owned={n_owned} exceeds int32 capacity")
    is_sl = row_slice_is_owned or (
        n_rows == n_owned and n_owned > 0 and int(owned.max()) >= n_rows
    )
    if is_sl:
        if n_rows != n_owned:
            raise ValueError(f"row_ptr has {n_rows} rows, expected {n_owned}")
        local_rp, nnz = rp - rp[0], int(rp[-1] - rp[0])
        chunk_cols = cols_all[int(rp[0]) : int(rp[-1])]
    else:
        if n_owned and (int(owned.min()) < 0 or int(owned.max()) >= n_rows):
            raise ValueError("owned_global_ids out of bounds")
        ps, pe = rp[owned], rp[owned + 1]
        local_rp = np.concatenate(([0], np.cumsum(pe - ps, dtype=np.int64)))
        nnz = int(local_rp[-1])
        chunk_cols = (
            np.empty(0, np.int64) if nnz == 0
            else cols_all[int(ps[0]) : int(pe[-1])]
            if n_owned and int(pe[-1] - ps[0]) == nnz and bool(
                np.all(ps[1:] == pe[:-1])
            )
            else np.concatenate(
                [cols_all[int(a) : int(b)] for a, b in zip(ps, pe, strict=True)]
            )
        )
    if nnz > INT32_MAX:
        raise OverflowError(f"chunk nnz={nnz} exceeds int32 capacity")
    owned_s = np.sort(owned, kind="mergesort")
    if n_owned > 1 and bool(np.any(owned_s[1:] == owned_s[:-1])):
        raise ValueError("owned_global_ids must contain unique box IDs")
    if halo_global_ids is None:
        uc = np.unique(chunk_cols) if chunk_cols.size else np.empty(0, np.int64)
        halo = np.ascontiguousarray(uc[~_lookup_sorted(owned_s, uc)[1]], np.int64)
    else:
        halo = np.ascontiguousarray(halo_global_ids, dtype=np.int64)
        if halo.ndim != 1:
            raise ValueError(f"halo_global_ids must be 1D, got {halo.shape!r}")
    if (n_tot := n_owned + int(halo.size)) > INT32_MAX:
        raise OverflowError(f"chunk boxes {n_tot} exceeds int32 capacity")
    all_g = np.concatenate([owned, halo]) if halo.size else owned
    ord_g = np.argsort(all_g, kind="mergesort")
    sg, sl = all_g[ord_g], np.arange(n_tot, dtype=np.int32)[ord_g]
    cl, valid = _lookup_sorted(sg, chunk_cols)
    if chunk_cols.size and not bool(np.all(valid)):
        bad = int(chunk_cols[int(np.flatnonzero(~valid)[0])])
        raise ValueError(f"chunk CSR col ID {bad} outside owned union halo")
    local_cols = (
        np.ascontiguousarray(sl[cl], dtype=np.int32)
        if chunk_cols.size else np.empty(0, dtype=np.int32)
    )
    return ChunkLocalCSR(
        local_rp, np.ascontiguousarray(local_rp, np.int32), local_cols,
        n_owned, int(halo.size), nnz, owned, halo,
    )


def open_memmap_slab(
    path: str | Path, shape: tuple[int, ...], dtype: Any,
    *, mode: Literal["r", "r+", "w+", "c"] = "w+",
) -> np.memmap:
    """Create parent directories and open a ``np.memmap`` slab."""
    (p := Path(path)).parent.mkdir(parents=True, exist_ok=True)
    return np.memmap(p, dtype=np.dtype(dtype), mode=mode, shape=shape)


def _allocate_output_array(
    shape: tuple[int, ...], dtype: np.dtype[Any], config: SubtreeStreamConfig
) -> tuple[np.ndarray, bool]:
    if not config.use_memmap:
        return np.zeros(shape, dtype=dtype), False
    base = Path(config.memmap_dir or tempfile.gettempdir())
    p = base / f"vol_ooc_{uuid.uuid4().hex}.dat"
    return open_memmap_slab(p, shape, dtype), True


def _box_ids_to_array_selector(
    box_ids: np.ndarray, box_to_row: np.ndarray | None
) -> np.ndarray | slice:
    if not box_ids.size:
        return np.empty(0, dtype=np.intp)
    raw = box_ids if box_to_row is None else box_to_row[box_ids]
    rows = raw.astype(np.intp, copy=False)
    r0, r1 = int(rows[0]), int(rows[-1])
    if rows.size == 1 or (
        r1 - r0 + 1 == rows.size and bool(np.all(rows[1:] == rows[:-1] + 1))
    ):
        return slice(r0, r1 + 1)
    return np.ascontiguousarray(rows, dtype=np.intp)


def create_three_opencl_queues(
    queue: Any, *, h2d_queue: Any | None = None, d2h_queue: Any | None = None,
    profile: bool = False, fresh_compute_queue: bool = False,
) -> tuple[Any, Any, Any, Any, Any]:
    """Resolve ``(context, device, q_compute, q_h2d, q_d2h)`` for 3-queue rings."""
    import pyopencl as cl

    props: Any = cl.command_queue_properties.PROFILING_ENABLE if profile else 0
    if hasattr(queue, "context") and hasattr(queue, "device"):
        ctx, dev = queue.context, queue.device
        q_c = cl.CommandQueue(ctx, dev, props) if fresh_compute_queue else queue
    elif hasattr(queue, "devices"):
        ctx, dev, q_c = queue, queue.devices[0], cl.CommandQueue(
            queue, queue.devices[0], props
        )
    else:
        raise TypeError(f"expected CommandQueue/Context, got {type(queue).__name__}")
    aux = []
    for qa, lbl in ((h2d_queue, "h2d_queue"), (d2h_queue, "d2h_queue")):
        if qa is None:
            aux.append(cl.CommandQueue(ctx, dev, props))
        elif getattr(qa, "context", None) != ctx:
            raise TypeError(f"{lbl} must share OpenCL context with queue")
        else:
            aux.append(qa)
    return ctx, dev, q_c, aux[0], aux[1]


def _event_elapsed_ms(ev: Any, *, wait: bool = False) -> float | None:
    if ev is None:
        return None
    try:
        if wait:
            ev.wait()
        s, e = int(ev.profile.start), int(ev.profile.end)
        return float(e - s) * 1.0e-6 if e >= s else None
    except Exception:
        return None


def _try_import_loopty_ooc() -> Any | None:
    try:
        import loopty.pipeline.out_of_core as looc
    except ImportError:
        return None
    return looc if hasattr(looc, "OutOfCoreStream") else None


def _gather_host(arr: np.ndarray, sel: np.ndarray | slice) -> np.ndarray:
    if isinstance(sel, slice):
        v = arr[sel]
        return v if v.flags.c_contiguous else np.ascontiguousarray(v)
    return (
        np.empty((0, *arr.shape[1:]), arr.dtype) if not sel.size
        else np.ascontiguousarray(arr[sel])
    )


def _commit_out(
    out_arr: np.ndarray, sel: np.ndarray | slice, vals: np.ndarray
) -> None:
    if isinstance(sel, slice):
        np.copyto(out_arr[sel], vals)
    else:
        out_arr[sel] = vals


class _LooptyRunnerAdapter:
    def __init__(self, eval_chunk: Callable[..., Any], *, is_opencl: bool) -> None:
        self._fn, self.target = eval_chunk, "opencl" if is_opencl else "cpu"

    def launch(
        self, q: Any, *, src_dev: Any, halo_src_dev: Any, out_dev: Any,
        chunk_spec: SubtreeChunkSpec, wait_for: Any = None,
    ) -> Any:
        import pyopencl as cl

        ev = self._fn(chunk_spec, src_dev, halo_src_dev, out_dev, q, wait_for)
        return ev or cl.enqueue_marker(q, wait_for=wait_for or None)

    def __call__(
        self, *, src_dev: Any, halo_src_dev: Any, out_dev: Any,
        chunk_spec: SubtreeChunkSpec,
    ) -> None:
        self._fn(chunk_spec, src_dev, halo_src_dev, out_dev, None, None)


class OutOfCoreSubtreeDriver:
    """Triple-buffered out-of-core Morton subtree streaming executor."""

    def __init__(
        self, plan: SubtreeChunkPlan, *, queue: Any | None = None,
        h2d_queue: Any | None = None, d2h_queue: Any | None = None,
        profile: bool = False, prefer_loopty_ooc: bool = False,
        pinned_staging: bool | None = None,
    ) -> None:
        if plan.is_synthetic:
            raise ValueError("OutOfCoreSubtreeDriver requires a concrete plan")
        self.plan, self.profile = plan, bool(profile)
        self.prefer_loopty_ooc, self.is_closed = bool(prefer_loopty_ooc), False
        self.compute_queue = self.h2d_queue = self.d2h_queue = None
        self._context = self._device = self.last_stats = None
        self.allocator = TrackedDeviceAllocator(
            plan.config.max_vram_bytes, operator_bytes=plan.operator_bytes
        )
        self._selector_cache: dict[int, tuple[list[Any], list[Any]]] = {}
        self._loopty_state: tuple[Any, Any, _LooptyRunnerAdapter] | None = None
        self._pinned_cleanup_refs: list[Any] = []
        if queue is not None:
            (
                self._context, self._device, self.compute_queue,
                self.h2d_queue, self.d2h_queue,
            ) = create_three_opencl_queues(
                queue, h2d_queue=h2d_queue, d2h_queue=d2h_queue, profile=self.profile
            )
        self.pinned_staging = bool(
            self.compute_queue is not None and (
                _is_discrete_gpu_device(self._device)
                if pinned_staging is None else pinned_staging
            )
        )

    @property
    def backend(self) -> Literal["opencl", "cpu"]:
        """Return ``'opencl'`` when a queue/context was provided, else ``'cpu'``."""
        return "opencl" if self.compute_queue is not None else "cpu"

    def close(self) -> None:
        """Release cached ring buffers and streaming state."""
        if (st := self._loopty_state) is not None and hasattr(st[1], "close"):
            st[1].close()
        self.is_closed, self._loopty_state = True, None
        self._pinned_cleanup_refs.clear()
        self.allocator = TrackedDeviceAllocator(
            self.plan.config.max_vram_bytes, operator_bytes=self.plan.operator_bytes
        )

    def __enter__(self) -> OutOfCoreSubtreeDriver:
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()

    def _resolve_layout(
        self, src: np.ndarray, out: np.ndarray | None
    ) -> tuple[list[Any], list[Any], tuple[int, ...], np.ndarray, bool]:
        cfg = self.plan.config
        if src.ndim < 1 or src.dtype.itemsize != cfg.precision_bytes:
            raise ValueError(f"src_values incompatible with {cfg.precision_bytes}B")
        dshape = tuple(int(d) for d in src.shape[1:])
        if (math.prod(dshape) if dshape else 1) != self.plan.dofs_per_box:
            raise ValueError("src_values DOFs != plan.dofs_per_box")
        n_rows = int(src.shape[0])
        if (sel := self._selector_cache.get(n_rows)) is None:
            assert self.plan.traversal_plan is not None
            geom = self.plan.traversal_plan.geometry
            if n_rows == geom.n_boxes:
                b2r: np.ndarray | None = None
            elif n_rows == geom.n_leaves:
                assert geom.leaf_box_ids is not None
                b2r = np.full(geom.n_boxes, -1, dtype=np.intp)
                b2r[geom.leaf_box_ids] = np.arange(geom.n_leaves, dtype=np.intp)
            else:
                raise ValueError(f"src_values rows ({n_rows}) != n_leaves/n_boxes")
            chs = self.plan.chunks
            own = [_box_ids_to_array_selector(c.owned_boxes, b2r) for c in chs]
            hal = [_box_ids_to_array_selector(c.halo_boxes, b2r) for c in chs]
            seen = np.zeros(n_rows, dtype=np.int8)
            for ch, s in zip(chs, own, strict=True):
                if np.any(seen[s] != 0):
                    raise ValueError(f"overlapping write in chunk {ch.chunk_index}")
                seen[s] = 1
            sel = self._selector_cache[n_rows] = (own, hal)
        own, hal = sel
        mm = isinstance(src, np.memmap)
        if out is None:
            arr, created = _allocate_output_array(src.shape, src.dtype, cfg)
            return own, hal, dshape, arr, mm or created
        if out.shape != src.shape or out.dtype != src.dtype:
            raise ValueError("out_values shape/dtype does not match src_values")
        return own, hal, dshape, out, mm or isinstance(out, np.memmap)

    def _run_loopty(
        self, looc: Any, src: np.ndarray, out: np.ndarray,
        eval_fn: Callable[..., Any], own: list[Any], hal: list[Any],
        dshape: tuple[int, ...], zero_out: bool, wait_for: Any, mm: bool,
    ) -> StreamRunStats:
        cfg, p = self.plan.config, self.plan
        act, chs, is_cl = p.active_ring_slots, p.chunks, self.backend == "opencl"
        if self._loopty_state is None:
            sp = [looc.ChunkSpec(c.chunk_index, c.start, c.end) for c in chs]
            tot = sum(c.n_owned for c in chs)
            part = looc.ChunkPartition(
                tuple(sp), tot, looc.verify_partition(sp, tot, owner="vol_ooc")
            )
            adp = _LooptyRunnerAdapter(eval_fn, is_opencl=is_cl)
            stm = looc.OutOfCoreStream(
                adp, backend=self.backend, queue=self.compute_queue,
                h2d_queue=self.h2d_queue, d2h_queue=self.d2h_queue, ring_depth=act,
                max_vram_bytes=cfg.max_vram_bytes - p.operator_bytes,
                pinned=self.pinned_staging, profile=self.profile,
            )
            self._loopty_state = (part, stm, adp)
        else:
            part, stm, adp = self._loopty_state
            adp._fn = eval_fn
        try:
            st = stm.run(
                part,
                inputs=lambda lc: {
                    "src_dev": _gather_host(src, own[int(lc.chunk_id)]),
                    "halo_src_dev": _gather_host(src, hal[int(lc.chunk_id)]),
                },
                output_specs={"out_dev": (dshape, src.dtype)},
                output_sink=lambda lc, hm: _commit_out(
                    out, own[int(lc.chunk_id)], hm["out_dev"]
                ),
                step_kwargs=[{"chunk_spec": c} for c in chs],
                zero_outputs=zero_out, wait_for=wait_for or (),
            )
        except looc.VRAMBudgetExceeded as exc:
            raise VRAMBudgetExceeded(str(exc)) from exc
        peak = int(st.peak_vram_bytes) + p.operator_bytes
        if peak > cfg.max_vram_bytes:
            raise VRAMBudgetExceeded(f"peak VRAM {peak} > {cfg.max_vram_bytes}")
        return StreamRunStats(
            int(st.n_chunks), act, int(st.total_h2d_bytes), int(st.total_d2h_bytes),
            peak, cfg.max_vram_bytes, float(st.wall_ms), float(st.h2d_ms),
            float(st.compute_ms), float(st.d2h_ms), float(st.achieved_effective_gbs),
            float(st.overlap_efficiency), self.backend, True,
            bool(self.profile and is_cl), mm, bool(is_cl and self.pinned_staging),
            zero_out,
        )

    def execute(
        self, src_values: np.ndarray, eval_chunk: Callable[..., Any], *,
        out_values: np.ndarray | None = None, zero_outputs: bool | None = None,
        wait_for: Sequence[Any] | None = None,
    ) -> tuple[np.ndarray, StreamRunStats]:
        """Stream all chunks through the fixed-VRAM ring and return outputs."""
        self.is_closed = False
        own, hal, dshape, out_arr, mm = self._resolve_layout(src_values, out_values)
        rz = (
            not bool(getattr(eval_chunk, "overwrites_output", False))
            if zero_outputs is None else bool(zero_outputs)
        )
        looc = (
            _try_import_loopty_ooc()
            if (self.backend == "opencl" or self.prefer_loopty_ooc) else None
        )
        if looc is not None:
            st = self._run_loopty(
                looc, src_values, out_arr, eval_chunk, own, hal, dshape,
                rz, wait_for, mm,
            )
        else:
            p, act, clk = self.plan, self.plan.active_ring_slots, time.perf_counter
            if not self.allocator.n_allocations:
                r, bpb = p.memory_report, p.dofs_per_box * p.config.precision_bytes
                self.allocator._reserve(
                    act * (2 * r.max_chunk_boxes + r.max_halo_boxes) * bpb
                )
            th = td = 0
            hm = cm = dm = 0.0
            tw0, mk = clk(), (np.zeros if rz else np.empty)
            for cid, ch in enumerate(p.chunks):
                t0 = clk()
                sv, hv = _gather_host(src_values, own[cid]), _gather_host(
                    src_values, hal[cid]
                )
                t1, ov = clk(), mk((ch.n_owned, *dshape), src_values.dtype)
                eval_chunk(ch, sv, hv, ov, None, None)
                t2 = clk()
                _commit_out(out_arr, own[cid], ov)
                t3 = clk()
                th, td = th + sv.nbytes + hv.nbytes, td + ov.nbytes
                hm, cm, dm = hm + (t1 - t0) * 1e3, cm + (t2 - t1) * 1e3, dm + (
                    t3 - t2
                ) * 1e3
            w = (clk() - tw0) * 1e3
            st = StreamRunStats(
                p.n_chunks, act, th, td, self.allocator.peak_bytes,
                p.config.max_vram_bytes, w, hm, cm, dm,
                (th + td) / (w * 1e6) if w > 0 else 0.0,
                0.0, "cpu", False, False, mm, False, rz,
            )
        if isinstance(out_arr, np.memmap):
            out_arr.flush()
        self.last_stats = st
        return out_arr, st
