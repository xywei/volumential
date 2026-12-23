# SPDX-License-Identifier: MIT
"""Boxtree-free native volume FMM driver built on ``volumential._runtime``.

Provides :class:`NativeTraversalAdapter`, :class:`NativeFMMPlan`,
:func:`build_native_fmm_plan`, and :func:`drive_native_fmm`: a complete 6-stage
FMM driver that executes upward pass (P2M + M2M), far-field List 2 (M2L),
adaptive cross-level List 3 (M2P) and List 4 (P2L), downward pass (L2L + L2P),
and near-field List 1 directly from ``volumential._runtime.traversal``
(``"implicit_morton"``, ``"dual_tree"``, ``"explicit_csr"``, ``"auto"``) and
``volumential._runtime.out_of_core`` without ever calling
``boxtree.traversal`` or ``boxtree.fmm.drive_fmm``.
"""

from __future__ import annotations

import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass, field as dataclass_field, replace
from functools import lru_cache
from typing import Any, Literal

import numpy as np

import pyopencl as cl
import pyopencl.array as cla
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import SumpyTimingFuture, to_host
from volumential._runtime.out_of_core import (
    OutOfCoreSubtreeDriver,
    StreamRunStats,
    SubtreeChunkPlan,
    SubtreeChunkSpec,
    SubtreeStreamConfig,
    plan_subtree_stream,
)
from volumential._runtime.tensor_ops import gather_boxes, scatter_boxes
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    ResolvedTraversalMode,
    TraversalMemoryReport,
    TraversalMode,
    TraversalPlan,
    _pairs_to_csr,
    build_traversal_plan,
)
from volumential.fmm.driver import (
    ExpansionWranglerInterface,
    FMMArray,
    TimingRecorder,
    WranglerProtocol,
    _add_obj_arrays,
    _as_obj_array,
    _CombinedTimingFuture,
    _consume_stage_zero,
    _contains_nonfinite,
    _env_flag_enabled,
    _is_obj_array,
    _normalize_source_fields,
)


logger = logging.getLogger(__name__)

#: Native (zero-``boxtree.traversal``) traversal strategy selector.
NativeTraversalMode = Literal[
    "auto",
    "implicit_morton",
    "dual_tree",
    "explicit_csr",
]

#: Unified traversal mode selector accepted by drivers and engine configs.
FMMTraversalMode = Literal[
    "boxtree",
    "auto",
    "implicit_morton",
    "dual_tree",
    "explicit_csr",
]

#: Valid native traversal mode names.
VALID_NATIVE_TRAVERSAL_MODES: frozenset[str] = frozenset(
    {"auto", "implicit_morton", "dual_tree", "explicit_csr"}
)

#: Valid unified traversal mode names (including legacy ``"boxtree"``).
VALID_FMM_TRAVERSAL_MODES: frozenset[str] = frozenset(
    {"boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"}
)


def validate_traversal_mode(mode: str, *, allow_boxtree: bool = True) -> str:
    """Validate *mode* against allowed FMM traversal mode names."""
    valid = (
        VALID_FMM_TRAVERSAL_MODES if allow_boxtree else VALID_NATIVE_TRAVERSAL_MODES
    )
    if not isinstance(mode, str) or mode not in valid:
        raise ValueError(
            f"unknown traversal_mode={mode!r}; expected one of {sorted(valid)}"
        )
    return mode


# {{{ Low-level array & canonical List-2 translation-class helpers


def _to_host_np(arr: Any, queue: cl.CommandQueue | None = None) -> np.ndarray:
    """Return *arr* as a NumPy ``ndarray`` without mutating the source."""
    if isinstance(arr, np.ndarray):
        return arr
    if queue is not None and isinstance(arr, cla.Array):
        return np.asarray(to_host(queue, arr))
    if hasattr(arr, "get"):
        return np.asarray(arr.get(queue) if queue is not None else arr.get())
    return np.asarray(arr)


def _tree_to_host(tree: Any, queue: cl.CommandQueue) -> Any:
    """Convert a device particle tree to host NumPy without importing ``boxtree``."""
    from dataclasses import fields as dc_fields, is_dataclass, replace

    def _conv(val: Any) -> Any:
        if val is None:
            return None
        if isinstance(val, cla.Array):
            return val.get(queue=queue)
        if isinstance(val, np.ndarray) and val.dtype == object:
            return obj_array_1d([_conv(x) for x in val.flat])
        if isinstance(val, tuple):
            return tuple(_conv(x) for x in val)
        if isinstance(val, list):
            return [_conv(x) for x in val]
        return val

    if is_dataclass(tree):
        updates = {f.name: _conv(getattr(tree, f.name)) for f in dc_fields(tree)}
        return replace(tree, **updates)
    if hasattr(tree, "get"):
        return tree.get(queue)
    return tree


def _to_dev_if_queue(
    arr: np.ndarray, queue: cl.CommandQueue | None
) -> np.ndarray | cla.Array:
    """Upload *arr* to *queue* if given, else return a contiguous host array."""
    host = np.ascontiguousarray(arr)
    if queue is None:
        return host
    return cla.to_device(queue, host)


def _array_nbytes(arr: Any) -> int:
    """Return byte footprint of a NumPy or PyOpenCL array, or ``0`` if ``None``."""
    if arr is None:
        return 0
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        return sum(_array_nbytes(x) for x in arr.flat)
    nbytes = getattr(arr, "nbytes", None)
    if isinstance(nbytes, (int, np.integer)):
        return int(nbytes)
    size = getattr(arr, "size", None)
    dtype = getattr(arr, "dtype", None)
    if size is not None and dtype is not None:
        return int(size) * int(np.dtype(dtype).itemsize)
    return 0


@lru_cache(maxsize=2)
def _canonical_list2_offsets(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical List-2 integer offsets and direct lookup table.

    For same-level well-separated boxes (``well_sep_is_n_away == 1``), the
    integer coordinate difference ``d = coord[tgt] - coord[src]`` satisfies
    ``d[a] in {-3, -2, -1, 0, 1, 2, 3}`` and ``max(|d[a]|) >= 2``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(offsets, lut)`` where ``offsets`` has shape ``(n_classes, dim)``
        (``40`` in 2D, ``316`` in 3D) and ``lut`` maps packed shifted offsets
        in ``[0, 7**dim)`` to ``[0, n_classes)`` (``-1`` for non-List-2).
    """
    if dim == 2:
        offs = [
            (dx, dy)
            for dx in range(-3, 4)
            for dy in range(-3, 4)
            if max(abs(dx), abs(dy)) >= 2
        ]
        lut = np.full(49, -1, dtype=np.int32)
        for cid, (dx, dy) in enumerate(offs):
            lut[(dx + 3) * 7 + (dy + 3)] = cid
    elif dim == 3:
        offs = [
            (dx, dy, dz)
            for dx in range(-3, 4)
            for dy in range(-3, 4)
            for dz in range(-3, 4)
            if max(abs(dx), abs(dy), abs(dz)) >= 2
        ]
        lut = np.full(343, -1, dtype=np.int32)
        for cid, (dx, dy, dz) in enumerate(offs):
            lut[((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)] = cid
    else:
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    return np.asarray(offs, dtype=np.int32), lut


def _encode_list2_edge_classes(
    box_coords: np.ndarray,
    tboxes: np.ndarray,
    sboxes: np.ndarray,
    dim: int,
    level_class_offset: int,
) -> np.ndarray:
    """Map same-level List-2 ``(tboxes, sboxes)`` pairs to canonical class IDs."""
    if tboxes.size == 0:
        return np.empty(0, dtype=np.int32)
    _, lut = _canonical_list2_offsets(dim)
    diff = box_coords[tboxes] - box_coords[sboxes]
    if dim == 2:
        packed = (diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)
    else:
        packed = ((diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)) * 7 + (diff[:, 2] + 3)
    local_ids = lut[packed]
    if np.any(local_ids < 0):
        raise ValueError(
            "encountered non-List-2 offset while encoding translation classes"
        )
    return np.ascontiguousarray(
        local_ids + np.int32(level_class_offset), dtype=np.int32
    )


def _group_boxes_by_level(
    box_ids: np.ndarray,
    box_levels: np.ndarray,
    nlevels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort *box_ids* by level (stable within each level) and build level starts."""
    ids = np.ascontiguousarray(box_ids, dtype=np.int32)
    if ids.size == 0:
        return np.empty(0, dtype=np.int32), np.zeros(nlevels + 1, dtype=np.int32)
    levs = box_levels[ids]
    order = np.argsort(levs, kind="stable")
    sorted_ids = np.ascontiguousarray(ids[order], dtype=np.int32)
    counts = np.bincount(levs, minlength=nlevels)
    starts = np.zeros(nlevels + 1, dtype=np.int32)
    np.cumsum(counts[:nlevels], out=starts[1:])
    return sorted_ids, starts


def _extract_structural_box_lists(
    tree: Any,
    geom: NativeTreeGeometry,
    queue: cl.CommandQueue | None,
) -> dict[str, np.ndarray]:
    """Compute O(N_boxes) structural box lists directly from *tree* and *geom*."""
    nboxes = geom.n_boxes
    nlevels = int(getattr(tree, "nlevels", geom.n_levels))
    box_levels = geom.box_levels

    raw_src_nc = getattr(tree, "box_source_counts_nonchild", None)
    if raw_src_nc is not None:
        src_nc = _to_host_np(raw_src_nc, queue)[:nboxes]
        src_mask = src_nc > 0
    else:
        src_mask = geom.is_leaf_mask == 1

    raw_src_cumul = getattr(tree, "box_source_counts_cumul", None)
    if raw_src_cumul is not None:
        src_cumul = _to_host_np(raw_src_cumul, queue)[:nboxes]
        src_parent_mask = (src_cumul > 0) & (geom.is_leaf_mask == 0)
    else:
        geom.ensure_hierarchy()
        assert geom.parent_box_ids is not None
        src_parent_mask = np.zeros(nboxes, dtype=bool)
        cur = np.flatnonzero(src_mask)
        while cur.size > 0:
            parents = geom.parent_box_ids[cur]
            non_root = geom.box_levels[cur] > 0
            parents = np.unique(parents[non_root])
            if parents.size == 0:
                break
            new_p = parents[~src_parent_mask[parents]]
            if new_p.size == 0:
                break
            src_parent_mask[new_p] = True
            cur = new_p

    sources_are_targets = bool(getattr(tree, "sources_are_targets", False))
    if sources_are_targets:
        tgt_mask = src_mask
        totp_mask = src_mask | src_parent_mask
    else:
        raw_tgt_nc = getattr(tree, "box_target_counts_nonchild", None)
        if raw_tgt_nc is not None:
            tgt_nc = _to_host_np(raw_tgt_nc, queue)[:nboxes]
            tgt_mask = tgt_nc > 0
        else:
            tgt_mask = geom.is_leaf_mask == 1

        raw_tgt_cumul = getattr(tree, "box_target_counts_cumul", None)
        if raw_tgt_cumul is not None:
            tgt_cumul = _to_host_np(raw_tgt_cumul, queue)[:nboxes]
            totp_mask = tgt_cumul > 0
        else:
            geom.ensure_hierarchy()
            assert geom.parent_box_ids is not None
            totp_mask = tgt_mask.copy()
            cur = np.flatnonzero(tgt_mask)
            while cur.size > 0:
                non_root = geom.box_levels[cur] > 0
                parents = np.unique(geom.parent_box_ids[cur[non_root]])
                if parents.size == 0:
                    break
                new_p = parents[~totp_mask[parents]]
                if new_p.size == 0:
                    break
                totp_mask[new_p] = True
                cur = new_p

    source_boxes, level_start_source_box_nrs = _group_boxes_by_level(
        np.flatnonzero(src_mask).astype(np.int32), box_levels, nlevels
    )
    source_parent_boxes, level_start_source_parent_box_nrs = _group_boxes_by_level(
        np.flatnonzero(src_parent_mask).astype(np.int32), box_levels, nlevels
    )
    if sources_are_targets:
        target_boxes = source_boxes
        level_start_target_box_nrs = level_start_source_box_nrs
    else:
        target_boxes, level_start_target_box_nrs = _group_boxes_by_level(
            np.flatnonzero(tgt_mask).astype(np.int32), box_levels, nlevels
        )
    totp_boxes, level_start_totp_box_nrs = _group_boxes_by_level(
        np.flatnonzero(totp_mask).astype(np.int32), box_levels, nlevels
    )

    return {
        "source_boxes": source_boxes,
        "level_start_source_box_nrs": level_start_source_box_nrs,
        "source_parent_boxes": source_parent_boxes,
        "level_start_source_parent_box_nrs": level_start_source_parent_box_nrs,
        "target_boxes": target_boxes,
        "level_start_target_box_nrs": level_start_target_box_nrs,
        "target_or_target_parent_boxes": totp_boxes,
        "level_start_target_or_target_parent_box_nrs": level_start_totp_box_nrs,
    }


def _build_list3_by_level_host(
    tboxes_l3: np.ndarray,
    sboxes_l3: np.ndarray,
    target_boxes_host: np.ndarray,
    box_levels: np.ndarray,
    nboxes: int,
    nlevels: int,
) -> tuple[list[np.ndarray], list[NativeSepSmallerLevelInfo]]:
    """Convert flat List-3 pairs into per-source-level CSR views."""
    tgt_index_of_box = np.full(nboxes, -1, dtype=np.int32)
    tgt_index_of_box[target_boxes_host] = np.arange(
        target_boxes_host.size, dtype=np.int32
    )

    if tboxes_l3.size > 0:
        valid = tgt_index_of_box[tboxes_l3] >= 0
        tboxes_l3 = tboxes_l3[valid]
        sboxes_l3 = sboxes_l3[valid]

    tboxes_by_lev: list[np.ndarray] = []
    info_by_lev: list[NativeSepSmallerLevelInfo] = []
    empty_i32 = np.empty(0, dtype=np.int32)
    zero_starts = np.zeros(1, dtype=np.int32)

    s_levs = box_levels[sboxes_l3] if sboxes_l3.size > 0 else empty_i32
    for lev in range(nlevels):
        mask = s_levs == lev
        if not np.any(mask):
            tboxes_by_lev.append(empty_i32)
            info_by_lev.append(
                NativeSepSmallerLevelInfo(
                    count=0,
                    starts=zero_starts,
                    lists=empty_i32,
                    num_nonempty_lists=0,
                    nonempty_indices=empty_i32,
                )
            )
            continue

        t_lev = tboxes_l3[mask]
        s_lev = sboxes_l3[mask]
        t_pos = tgt_index_of_box[t_lev]
        packed = t_pos.astype(np.int64) * np.int64(nboxes) + s_lev.astype(np.int64)
        order = np.argsort(packed, kind="mergesort")
        t_pos_sorted = t_pos[order]
        s_sorted = np.ascontiguousarray(s_lev[order], dtype=np.int32)

        uniq_pos, counts = np.unique(t_pos_sorted, return_counts=True)
        uniq_pos_i32 = np.ascontiguousarray(uniq_pos, dtype=np.int32)
        uniq_tboxes = np.ascontiguousarray(
            target_boxes_host[uniq_pos_i32], dtype=np.int32
        )
        total_l3 = int(counts.sum())
        st_dtype: Any = (
            np.int32 if total_l3 <= np.iinfo(np.int32).max else np.int64
        )
        starts = np.zeros(uniq_pos_i32.size + 1, dtype=st_dtype)
        np.cumsum(counts, out=starts[1:])

        tboxes_by_lev.append(uniq_tboxes)
        info_by_lev.append(
            NativeSepSmallerLevelInfo(
                count=int(s_sorted.size),
                starts=starts,
                lists=s_sorted,
                num_nonempty_lists=int(uniq_pos_i32.size),
                nonempty_indices=uniq_pos_i32,
            )
        )

    return tboxes_by_lev, info_by_lev


# }}}


# {{{ Public native traversal, translation-class, and memory-report containers


@dataclass(frozen=True)
class NativeSepSmallerLevelInfo:
    """Per-source-level List 3 CSR view matching :mod:`sumpy` and ``pyfmmlib``."""

    count: int
    starts: Any
    lists: Any
    num_nonempty_lists: int
    nonempty_indices: Any

    def get(self, queue: cl.CommandQueue | None = None) -> NativeSepSmallerLevelInfo:
        """Return a host NumPy copy of this per-level List 3 descriptor."""
        return NativeSepSmallerLevelInfo(
            count=self.count,
            starts=_to_host_np(self.starts, queue),
            lists=_to_host_np(self.lists, queue),
            num_nonempty_lists=self.num_nonempty_lists,
            nonempty_indices=_to_host_np(self.nonempty_indices, queue),
        )

    def to_device(self, queue: cl.CommandQueue) -> NativeSepSmallerLevelInfo:
        """Upload this per-level List 3 descriptor to *queue*."""
        return NativeSepSmallerLevelInfo(
            count=self.count,
            starts=_to_dev_if_queue(_to_host_np(self.starts, queue), queue),
            lists=_to_dev_if_queue(_to_host_np(self.lists, queue), queue),
            num_nonempty_lists=self.num_nonempty_lists,
            nonempty_indices=_to_dev_if_queue(
                _to_host_np(self.nonempty_indices, queue), queue
            ),
        )


@dataclass
class NativeTranslationClassesInfo:
    """Zero-``boxtree`` M2L translation-class metadata for :mod:`sumpy` wranglers.

    Stores only the canonical level-wise distance vectors (at most ``40`` per
    level in 2D and ``316`` per level in 3D, independent of ``N_boxes``) plus
    the optional per-edge class array when running in ``explicit_csr`` mode or
    for the active chunk in streaming M2L.
    """

    traversal: NativeTraversalAdapter
    from_sep_siblings_translation_classes: Any
    from_sep_siblings_translation_class_to_distance_vector: Any
    from_sep_siblings_translation_classes_level_starts: Any
    level_starts_host: np.ndarray

    @property
    def nfrom_sep_siblings_translation_classes(self) -> int:
        """Return total number of canonical M2L translation classes across levels."""
        return int(self.level_starts_host[-1])

    @property
    def nbytes(self) -> int:
        """Return total byte footprint of translation-class arrays."""
        return (
            _array_nbytes(self.from_sep_siblings_translation_classes)
            + _array_nbytes(
                self.from_sep_siblings_translation_class_to_distance_vector
            )
            + _array_nbytes(self.from_sep_siblings_translation_classes_level_starts)
        )


@dataclass(frozen=True)
class NativeFMMMemoryReport:
    """Resident and peak-stage interaction-list memory accounting report."""

    requested_mode: TraversalMode
    resolved_mode: ResolvedTraversalMode
    n_boxes: int
    n_leaves: int
    dim: int
    morton_hash_bytes: int
    resident_interaction_list_bytes: int
    materialized_csr_bytes: int
    peak_stage_csr_bytes: int
    explicit_csr_bytes: int
    vram_reduction_vs_explicit: float
    selection_reason: str = ""
    leaf_level_span: int = 0
    spatial_occupancy: float = 1.0


class NativeTraversalAdapter:
    """Thin read-only traversal adapter backed by ``TraversalPlan``.

    Exposes the minimal structural box lists expected by volume and particle
    FMM wranglers (``source_boxes``, ``target_boxes``, ``source_parent_boxes``,
    ``target_or_target_parent_boxes``, and their ``level_start_*`` arrays)
    without ever calling ``boxtree.traversal.FMMTraversalBuilder``.

    In ``"implicit_morton"`` and ``"dual_tree"`` modes, full-tree List 1--4 CSR
    arrays are **not** allocated at construction time and are **never** touched
    by :func:`drive_native_fmm`, keeping persistent interaction-list VRAM tiny.
    """

    def __init__(
        self,
        tree: Any,
        plan: TraversalPlan,
        *,
        queue: cl.CommandQueue | None = None,
        structural_host: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.tree = tree
        self.plan = plan
        self.geometry = plan.geometry
        self.queue = queue
        self.well_sep_is_n_away: int = 1
        self.nboxes: int = self.geometry.n_boxes
        self.nlevels: int = int(getattr(tree, "nlevels", self.geometry.n_levels))

        if structural_host is None:
            structural_host = _extract_structural_box_lists(
                tree, self.geometry, queue
            )
        self._structural_host = structural_host

        # Structural O(N_boxes) box lists (device arrays if queue is provided).
        self.source_boxes = _to_dev_if_queue(structural_host["source_boxes"], queue)
        self.level_start_source_box_nrs = _to_dev_if_queue(
            structural_host["level_start_source_box_nrs"], queue
        )
        self.source_parent_boxes = _to_dev_if_queue(
            structural_host["source_parent_boxes"], queue
        )
        self.level_start_source_parent_box_nrs = _to_dev_if_queue(
            structural_host["level_start_source_parent_box_nrs"], queue
        )
        if structural_host["target_boxes"] is structural_host["source_boxes"]:
            self.target_boxes = self.source_boxes
            self.level_start_target_box_nrs = self.level_start_source_box_nrs
        else:
            self.target_boxes = _to_dev_if_queue(
                structural_host["target_boxes"], queue
            )
            self.level_start_target_box_nrs = _to_dev_if_queue(
                structural_host["level_start_target_box_nrs"], queue
            )
        self.target_or_target_parent_boxes = _to_dev_if_queue(
            structural_host["target_or_target_parent_boxes"], queue
        )
        self.level_start_target_or_target_parent_box_nrs = _to_dev_if_queue(
            structural_host["level_start_target_or_target_parent_box_nrs"], queue
        )

        # Extent-based close lists are absent for point/canonical box quadrature.
        self.from_sep_close_smaller_starts = None
        self.from_sep_close_smaller_lists = None
        self.from_sep_close_bigger_starts = None
        self.from_sep_close_bigger_lists = None

        # Lazy CSR caches: populated eagerly ONLY in explicit_csr mode or if
        # legacy external code explicitly accesses CSR properties.
        self._l1_csr: tuple[Any, Any] | None = None
        self._l2_csr: tuple[Any, Any] | None = None
        self._l3_data: tuple[list[Any], list[NativeSepSmallerLevelInfo]] | None = (
            None
        )
        self._l4_csr: tuple[Any, Any] | None = None
        self._materialized_csr_bytes: int = 0
        self._translation_classes_cache: dict[int, NativeTranslationClassesInfo] = {}

        if plan.resolved_mode == "explicit_csr" and plan.explicit_csr is not None:
            self._materialize_all_csr_from_explicit()

    @property
    def requested_mode(self) -> TraversalMode:
        """Return the originally requested traversal mode."""
        return self.plan.requested_mode

    @property
    def resolved_mode(self) -> ResolvedTraversalMode:
        """Return the concrete resolved traversal mode."""
        return self.plan.resolved_mode

    @property
    def memory_report(self) -> TraversalMemoryReport:
        """Return the underlying ``TraversalMemoryReport``."""
        return self.plan.memory_report

    @property
    def ntarget_boxes(self) -> int:
        """Return number of target boxes."""
        return int(self._structural_host["target_boxes"].size)

    @property
    def ntarget_or_target_parent_boxes(self) -> int:
        """Return number of target or target-parent boxes."""
        return int(self._structural_host["target_or_target_parent_boxes"].size)

    @property
    def materialized_csr_bytes(self) -> int:
        """Return bytes of any CSR interaction lists materialized on this adapter."""
        return int(self._materialized_csr_bytes)

    @property
    def resident_interaction_list_bytes(self) -> int:
        """Return total resident interaction-list memory held by this adapter."""
        if self.plan.resolved_mode == "explicit_csr":
            base = (
                self.plan.explicit_csr.nbytes
                if self.plan.explicit_csr is not None
                else 0
            )
            return int(max(base, self._materialized_csr_bytes))
        if self.plan.resolved_mode == "dual_tree":
            # Dual-tree needs only packed children & coordinates; zero explicit CSR.
            packed_bytes = 4 * self.geometry.n_boxes * ((1 << self.geometry.dim) + 1)
            return int(packed_bytes + self._materialized_csr_bytes)
        # implicit_morton: compact open-addressing Morton hash table only.
        return int(self.plan.morton_table.nbytes + self._materialized_csr_bytes)

    def _materialize_all_csr_from_explicit(self) -> None:
        """Populate CSR views directly from ``self.plan.explicit_csr``."""
        _ = self._ensure_l1_csr()
        _ = self._ensure_l2_csr()
        _ = self._ensure_l3_data()
        _ = self._ensure_l4_csr()

    def _ensure_l1_csr(self) -> tuple[Any, Any]:
        """Materialize List 1 CSR indexed by ``target_boxes``."""
        if self._l1_csr is not None:
            return self._l1_csr
        t_host = self._structural_host["target_boxes"]
        if self.plan.explicit_csr is not None and np.array_equal(
            self.plan.explicit_csr.list1_targets, t_host
        ):
            st_h = self.plan.explicit_csr.list1_starts
            ls_h = self.plan.explicit_csr.list1_lists
        else:
            l1_t, l1_s = self.plan.query_list1_pairs(queue=None)
            _, st_h, ls_h = _pairs_to_csr(t_host, l1_t, l1_s)
        st = _to_dev_if_queue(st_h, self.queue)
        ls = _to_dev_if_queue(ls_h, self.queue)
        self._l1_csr = (st, ls)
        self._materialized_csr_bytes += _array_nbytes(st) + _array_nbytes(ls)
        return self._l1_csr

    def _ensure_l2_csr(self) -> tuple[Any, Any]:
        """Materialize List 2 CSR indexed by ``target_or_target_parent_boxes``."""
        if self._l2_csr is not None:
            return self._l2_csr
        totp_h = self._structural_host["target_or_target_parent_boxes"]
        if self.plan.explicit_csr is not None and np.array_equal(
            self.plan.explicit_csr.list2_targets, totp_h
        ):
            st_h = self.plan.explicit_csr.list2_starts
            ls_h = self.plan.explicit_csr.list2_lists
        else:
            l2_t, l2_s = self.plan.query_list2_pairs(queue=None)
            _, st_h, ls_h = _pairs_to_csr(totp_h, l2_t, l2_s)
        st = _to_dev_if_queue(st_h, self.queue)
        ls = _to_dev_if_queue(ls_h, self.queue)
        self._l2_csr = (st, ls)
        self._materialized_csr_bytes += _array_nbytes(st) + _array_nbytes(ls)
        return self._l2_csr

    def _ensure_l3_data(self) -> tuple[list[Any], list[NativeSepSmallerLevelInfo]]:
        """Materialize per-source-level List 3 CSR descriptors."""
        if self._l3_data is not None:
            return self._l3_data
        l3_t, l3_s = self.plan.query_list3_pairs(queue=None)
        tboxes_h, info_h = _build_list3_by_level_host(
            l3_t,
            l3_s,
            self._structural_host["target_boxes"],
            self.geometry.box_levels,
            self.geometry.n_boxes,
            self.nlevels,
        )
        if self.queue is not None:
            tboxes = [_to_dev_if_queue(a, self.queue) for a in tboxes_h]
            infos = [inf.to_device(self.queue) for inf in info_h]
        else:
            tboxes = list(tboxes_h)
            infos = info_h
        self._l3_data = (tboxes, infos)
        self._materialized_csr_bytes += sum(_array_nbytes(a) for a in tboxes) + sum(
            _array_nbytes(inf.starts)
            + _array_nbytes(inf.lists)
            + _array_nbytes(inf.nonempty_indices)
            for inf in infos
        )
        return self._l3_data

    def _ensure_l4_csr(self) -> tuple[Any, Any]:
        """Materialize List 4 CSR indexed by ``target_or_target_parent_boxes``."""
        if self._l4_csr is not None:
            return self._l4_csr
        totp_h = self._structural_host["target_or_target_parent_boxes"]
        if self.plan.explicit_csr is not None and np.array_equal(
            self.plan.explicit_csr.list4_targets, totp_h
        ):
            st_h = self.plan.explicit_csr.list4_starts
            ls_h = self.plan.explicit_csr.list4_lists
        else:
            l4_t, l4_s = self.plan.query_list4_pairs(queue=None)
            _, st_h, ls_h = _pairs_to_csr(totp_h, l4_t, l4_s)
        st = _to_dev_if_queue(st_h, self.queue)
        ls = _to_dev_if_queue(ls_h, self.queue)
        self._l4_csr = (st, ls)
        self._materialized_csr_bytes += _array_nbytes(st) + _array_nbytes(ls)
        return self._l4_csr

    @property
    def neighbor_source_boxes_starts(self) -> Any:
        """CSR starts for List 1 near-field interactions (lazy outside CSR)."""
        return self._ensure_l1_csr()[0]

    @property
    def neighbor_source_boxes_lists(self) -> Any:
        """CSR source-box lists for List 1 near-field interactions."""
        return self._ensure_l1_csr()[1]

    @property
    def from_sep_siblings_starts(self) -> Any:
        """CSR starts for List 2 M2L interactions (lazy outside explicit_csr)."""
        return self._ensure_l2_csr()[0]

    @property
    def from_sep_siblings_lists(self) -> Any:
        """CSR source-box lists for List 2 M2L interactions."""
        return self._ensure_l2_csr()[1]

    @property
    def target_boxes_sep_smaller_by_source_level(self) -> list[Any]:
        """Per-source-level target box lists for List 3 M2P interactions."""
        return self._ensure_l3_data()[0]

    @property
    def from_sep_smaller_by_level(self) -> list[NativeSepSmallerLevelInfo]:
        """Per-source-level CSR descriptors for List 3 M2P interactions."""
        return self._ensure_l3_data()[1]

    @property
    def from_sep_bigger_starts(self) -> Any:
        """CSR starts for List 4 P2L interactions (lazy outside explicit_csr)."""
        return self._ensure_l4_csr()[0]

    @property
    def from_sep_bigger_lists(self) -> Any:
        """CSR source-box lists for List 4 P2L interactions."""
        return self._ensure_l4_csr()[1]

    def get(self, queue: cl.CommandQueue | None = None) -> NativeTraversalAdapter:
        """Return a host NumPy view of this adapter (for CPU/FMMLib wranglers)."""
        if self.queue is None and not any(
            isinstance(getattr(self.tree, attr, None), cla.Array)
            for attr in ("box_centers", "box_levels")
        ):
            return self
        q = queue if queue is not None else self.queue
        host_tree = _tree_to_host(self.tree, q) if q is not None else self.tree
        return NativeTraversalAdapter(
            host_tree,
            self.plan,
            queue=None,
            structural_host=self._structural_host,
        )

    def to_device(self, queue: cl.CommandQueue) -> NativeTraversalAdapter:
        """Return a device-array view of this adapter bound to *queue*."""
        if self.queue is queue:
            return self
        return NativeTraversalAdapter(
            self.tree,
            self.plan,
            queue=queue,
            structural_host=self._structural_host,
        )

    def build_translation_classes_data(
        self,
        queue: cl.CommandQueue | None = None,
    ) -> NativeTranslationClassesInfo:
        """Build zero-``boxtree`` M2L translation-class metadata for :mod:`sumpy`.

        In ``"implicit_morton"`` and ``"dual_tree"`` modes this allocates only
        the tiny canonical per-level offset distance vectors (``O(nlevels)``),
        leaving ``from_sep_siblings_translation_classes`` empty so no whole-tree
        List-2 edge array resides in VRAM; :func:`drive_native_fmm` supplies
        per-level/per-chunk edge class IDs on the fly during M2L.
        """
        q = self.queue if queue is None else queue
        cache_key = id(q.context) if q is not None else 0
        cached = self._translation_classes_cache.get(cache_key)
        if cached is not None:
            return cached

        geom = self.geometry
        dim = geom.dim
        nlevels = self.nlevels
        offsets, _ = _canonical_list2_offsets(dim)
        n_canon = int(offsets.shape[0])
        lstarts_totp = self._structural_host[
            "level_start_target_or_target_parent_box_nrs"
        ]

        # Levels 0 and 1 have no well-separated same-level cousins.
        tc_level_starts = np.zeros(nlevels + 1, dtype=np.int32)
        dist_blocks: list[np.ndarray] = []
        for lev in range(nlevels):
            has_boxes = int(lstarts_totp[lev + 1] - lstarts_totp[lev]) > 0
            if lev >= 2 and has_boxes:
                box_extent = geom.root_extent * (0.5**lev)
                dist_blocks.append(offsets.T.astype(np.float64) * box_extent)
                tc_level_starts[lev + 1] = tc_level_starts[lev] + n_canon
            else:
                tc_level_starts[lev + 1] = tc_level_starts[lev]

        if dist_blocks:
            dist_host = np.ascontiguousarray(
                np.concatenate(dist_blocks, axis=1), dtype=np.float64
            )
        else:
            dist_host = np.zeros((dim, 0), dtype=np.float64)

        if self.resolved_mode == "explicit_csr":
            st_dev, ls_dev = self._ensure_l2_csr()
            st_h = _to_host_np(st_dev, q)
            ls_h = _to_host_np(ls_dev, q)
            totp_h = self._structural_host["target_or_target_parent_boxes"]
            counts = np.diff(st_h)
            t_all = np.repeat(totp_h, counts)
            t_levs = (
                geom.box_levels[t_all]
                if t_all.size > 0
                else np.empty(0, dtype=np.int32)
            )
            edge_tc_host = np.empty(ls_h.size, dtype=np.int32)
            for lev in range(2, nlevels):
                e0 = int(st_h[int(lstarts_totp[lev])])
                e1 = int(st_h[int(lstarts_totp[lev + 1])])
                if e1 > e0:
                    edge_tc_host[e0:e1] = _encode_list2_edge_classes(
                        geom.box_coords,
                        t_all[e0:e1],
                        ls_h[e0:e1],
                        dim,
                        int(tc_level_starts[lev]),
                    )
            _ = t_levs
        else:
            # Zero whole-tree List-2 edge allocation in implicit_morton / dual_tree!
            edge_tc_host = np.empty(0, dtype=np.int32)

        info = NativeTranslationClassesInfo(
            traversal=self,
            from_sep_siblings_translation_classes=_to_dev_if_queue(edge_tc_host, q),
            from_sep_siblings_translation_class_to_distance_vector=_to_dev_if_queue(
                dist_host, q
            ),
            from_sep_siblings_translation_classes_level_starts=_to_dev_if_queue(
                tc_level_starts, q
            ),
            level_starts_host=tc_level_starts,
        )
        self._translation_classes_cache[cache_key] = info
        return info


def _register_arraycontext_container() -> None:
    """Register :class:`NativeTraversalAdapter` with :mod:`arraycontext`."""
    try:
        from arraycontext.container import (
            deserialize_container,
            serialize_container,
        )
    except ImportError:
        return

    @serialize_container.register(NativeTraversalAdapter)
    def _serialize_native_traversal(
        ary: NativeTraversalAdapter,
    ) -> list[tuple[str, Any]]:
        if isinstance(getattr(ary.tree, "box_centers", None), np.ndarray):
            return []
        return [("tree", ary.tree)]

    @deserialize_container.register(NativeTraversalAdapter)
    def _deserialize_native_traversal(
        template: NativeTraversalAdapter, iterable: Any
    ) -> NativeTraversalAdapter:
        data = dict(iterable)
        if "tree" not in data:
            return template
        new_tree = data["tree"]
        is_host = isinstance(getattr(new_tree, "box_centers", None), np.ndarray)
        new_q = None if is_host else template.queue
        return NativeTraversalAdapter(
            new_tree,
            template.plan,
            queue=new_q,
            structural_host=template._structural_host,
        )


_register_arraycontext_container()


@dataclass
class NativeFMMPlan:
    """Reusable native FMM plan combining traversal and optional OOC stream."""

    traversal: NativeTraversalAdapter
    traversal_plan: TraversalPlan
    geometry: NativeTreeGeometry
    out_of_core: bool = False
    ooc_plan: SubtreeChunkPlan | None = None
    ooc_config: SubtreeStreamConfig | None = None
    m2l_chunk_boxes: int = 4096
    setup_time_s: float = 0.0
    last_peak_stage_csr_bytes: int = 0
    last_ooc_stats: StreamRunStats | None = None
    _ooc_runtime_cache: dict[
        tuple[int, int, int],
        tuple[
            SubtreeChunkPlan,
            list[tuple[np.ndarray, np.ndarray]],
            OutOfCoreSubtreeDriver,
        ],
    ] = dataclass_field(default_factory=dict, repr=False, compare=False)

    @property
    def requested_mode(self) -> TraversalMode:
        """Return requested native traversal mode."""
        return self.traversal_plan.requested_mode

    @property
    def resolved_mode(self) -> ResolvedTraversalMode:
        """Return resolved concrete traversal mode."""
        return self.traversal_plan.resolved_mode

    @property
    def memory_report(self) -> NativeFMMMemoryReport:
        """Return current resident and peak-stage interaction-list memory report."""
        t_rep = self.traversal_plan.memory_report
        resident = self.traversal.resident_interaction_list_bytes
        explicit_b = int(t_rep.explicit_total_csr_bytes)
        return NativeFMMMemoryReport(
            requested_mode=self.requested_mode,
            resolved_mode=self.resolved_mode,
            n_boxes=self.geometry.n_boxes,
            n_leaves=self.geometry.n_leaves,
            dim=self.geometry.dim,
            morton_hash_bytes=int(t_rep.morton_hash_bytes),
            resident_interaction_list_bytes=resident,
            materialized_csr_bytes=self.traversal.materialized_csr_bytes,
            peak_stage_csr_bytes=int(self.last_peak_stage_csr_bytes),
            explicit_csr_bytes=explicit_b,
            vram_reduction_vs_explicit=float(explicit_b) / float(max(1, resident)),
            selection_reason=t_rep.selection_reason,
            leaf_level_span=int(t_rep.leaf_level_span),
            spatial_occupancy=float(t_rep.spatial_occupancy),
        )

    def build_translation_classes_data(
        self, queue: cl.CommandQueue | None = None
    ) -> NativeTranslationClassesInfo:
        """Build zero-``boxtree`` translation-class metadata for Sumpy wranglers."""
        return self.traversal.build_translation_classes_data(queue=queue)


def build_native_traversal(
    tree: Any,
    *,
    traversal_mode: NativeTraversalMode = "auto",
    queue: cl.CommandQueue | None = None,
    transform: str = "auto",
    n_rhs_hint: int = 1,
    max_vram_bytes: int | None = None,
) -> NativeTraversalAdapter:
    """Build a :class:`NativeTraversalAdapter` without ``boxtree.traversal``."""
    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    geom = NativeTreeGeometry.from_boxtree(tree, queue=queue)
    plan = build_traversal_plan(
        geom,
        mode=traversal_mode,
        queue=queue,
        transform=transform,
        n_rhs_hint=n_rhs_hint,
        max_vram_bytes=max_vram_bytes,
    )
    return NativeTraversalAdapter(tree, plan, queue=queue)


def _plan_auto_ooc_stream(
    geom: NativeTreeGeometry,
    plan: TraversalPlan,
    *,
    dofs_per_box: int,
    precision_bytes: int,
    max_vram_bytes: int | None = None,
    ooc_config: SubtreeStreamConfig | None = None,
    queue: cl.CommandQueue | None = None,
) -> tuple[SubtreeStreamConfig, SubtreeChunkPlan]:
    """Build a feasible :class:`SubtreeChunkPlan` for OOC List 1 streaming."""
    n_leaves = geom.n_leaves
    if ooc_config is not None:
        cfg = SubtreeStreamConfig(
            max_vram_bytes=ooc_config.max_vram_bytes,
            n_ring_slots=ooc_config.n_ring_slots,
            use_memmap=ooc_config.use_memmap,
            memmap_dir=ooc_config.memmap_dir,
            precision_bytes=precision_bytes,
            min_boxes_per_chunk=ooc_config.min_boxes_per_chunk,
        )
        return cfg, plan_subtree_stream(
            geom,
            config=cfg,
            dofs_per_box=dofs_per_box,
            halo_scope="list1",
            traversal_plan=plan,
            queue=queue,
        )

    if max_vram_bytes is not None:
        cfg = SubtreeStreamConfig(
            max_vram_bytes=int(max_vram_bytes),
            n_ring_slots=3,
            precision_bytes=precision_bytes,
        )
        return cfg, plan_subtree_stream(
            geom,
            config=cfg,
            dofs_per_box=dofs_per_box,
            halo_scope="list1",
            traversal_plan=plan,
            queue=queue,
        )

    # Auto multi-chunk budget: for any c < n_leaves, 2*c + halo <= n_leaves + c,
    # guaranteeing >= 2 chunks without ever exceeding the worst-case halo bound.
    bytes_per_box = dofs_per_box * precision_bytes
    if n_leaves >= 4:
        target_chunks = min(4, max(2, n_leaves // 2))
        est_chunk = max(1, n_leaves // target_chunks)
        vram_cap = 3 * (n_leaves + est_chunk) * bytes_per_box
    else:
        vram_cap = 3 * 2 * max(1, n_leaves) * bytes_per_box
    cfg = SubtreeStreamConfig(
        max_vram_bytes=max(1, vram_cap),
        n_ring_slots=3,
        precision_bytes=precision_bytes,
    )
    return cfg, plan_subtree_stream(
        geom,
        config=cfg,
        dofs_per_box=dofs_per_box,
        halo_scope="list1",
        traversal_plan=plan,
        queue=queue,
    )


def build_native_fmm_plan(
    tree_or_adapter: Any,
    *,
    traversal_mode: NativeTraversalMode = "auto",
    queue: cl.CommandQueue | None = None,
    transform: str = "auto",
    n_rhs_hint: int = 1,
    max_vram_bytes: int | None = None,
    out_of_core: bool = False,
    ooc_config: SubtreeStreamConfig | None = None,
    dofs_per_box: int | None = None,
    m2l_chunk_boxes: int | None = None,
    precision: str | None = None,
    precision_tol: float | None = None,
) -> NativeFMMPlan:
    """Build a :class:`NativeFMMPlan` from a tree or :class:`NativeTraversalAdapter`.

    Parameters
    ----------
    tree_or_adapter:
        A duck-typed tree (with ``box_centers``, ``box_levels``,
        ``level_start_box_nrs``, ``root_extent``, ``bounding_box``), an
        existing :class:`NativeTraversalAdapter`, or an existing
        :class:`NativeFMMPlan`.
    traversal_mode:
        One of ``"auto"``, ``"implicit_morton"``, ``"dual_tree"``, or
        ``"explicit_csr"``.
    queue:
        Optional OpenCL command queue for device arrays and Loopty kernels.
    transform:
        Loopty schedule hint (``"auto"``, ``"cpu"``, or ``"gpu"``).
    n_rhs_hint:
        Expected number of right-hand sides reusing this traversal.
    max_vram_bytes:
        Optional interaction-list / streaming VRAM cap in bytes.
    out_of_core:
        When ``True``, plan Morton subtree chunks with List-1 surface halos
        via ``volumential._runtime.out_of_core.plan_subtree_stream``.
    ooc_config:
        Optional explicit ``SubtreeStreamConfig`` for out-of-core streaming.
    dofs_per_box:
        Optional per-leaf DOF count for out-of-core chunk sizing. Inferred from
        *tree_or_adapter* when omitted.
    m2l_chunk_boxes:
        Maximum target boxes per streaming List-2 M2L batch in
        ``"implicit_morton"`` / ``"dual_tree"`` mode.
    precision:
        Optional precision mode (``"auto"``, ``"fp64"``, ``"fp32"``, ``"fp16"``,
        ``"fp16_mixed"``, or ``"mixed"``) used to size out-of-core streaming
        buffers when ``out_of_core=True``.
    precision_tol:
        Optional accuracy tolerance used with ``precision="auto"``.
    """
    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    t0 = time.perf_counter()

    if isinstance(tree_or_adapter, NativeFMMPlan):
        if (
            traversal_mode in ("auto", tree_or_adapter.requested_mode)
            and bool(tree_or_adapter.out_of_core) == bool(out_of_core)
            and ooc_config is None
            and m2l_chunk_boxes is None
        ):
            return tree_or_adapter
        adapter = tree_or_adapter.traversal
        if adapter.requested_mode != traversal_mode:
            adapter = build_native_traversal(
                adapter.tree,
                traversal_mode=traversal_mode,
                queue=queue if queue is not None else adapter.queue,
                transform=transform,
                n_rhs_hint=n_rhs_hint,
                max_vram_bytes=max_vram_bytes,
            )
    elif isinstance(tree_or_adapter, NativeTraversalAdapter):
        adapter = tree_or_adapter
        if queue is not None and adapter.queue is None:
            adapter = adapter.to_device(queue)
    else:
        tree = getattr(tree_or_adapter, "tree", tree_or_adapter)
        adapter = build_native_traversal(
            tree,
            traversal_mode=traversal_mode,
            queue=queue,
            transform=transform,
            n_rhs_hint=n_rhs_hint,
            max_vram_bytes=max_vram_bytes,
        )

    geom = adapter.geometry
    plan = adapter.plan

    # Determine M2L streaming batch size.
    if m2l_chunk_boxes is not None:
        chunk_m2l = max(1, int(m2l_chunk_boxes))
    elif max_vram_bytes is not None:
        avg_l2 = (6**geom.dim) - (3**geom.dim)
        # Keep temporary List-2 CSR + translation-class IDs under 25% of cap.
        bytes_per_box_l2 = max(1, 8 * (avg_l2 + 1))
        chunk_m2l = max(
            16, min(4096, (int(max_vram_bytes) // 4) // bytes_per_box_l2)
        )
    else:
        chunk_m2l = 4096

    ooc_plan: SubtreeChunkPlan | None = None
    resolved_ooc_cfg = ooc_config
    if out_of_core or ooc_config is not None:
        n_leaves = geom.n_leaves
        if dofs_per_box is None:
            nsrc = getattr(adapter.tree, "nsources", None)
            if nsrc is not None and n_leaves > 0 and int(nsrc) >= n_leaves:
                dofs_per_box = max(1, int(nsrc) // n_leaves)
            else:
                dofs_per_box = 1
        ooc_prec_bytes = 8
        if precision is not None or precision_tol is not None:
            from volumential._runtime.precision import resolve_precision

            rep_ooc = resolve_precision(
                precision if precision is not None else "auto",
                eps=float(precision_tol) if precision_tol is not None else None,
            )
            ooc_prec_bytes = 4 if rep_ooc.resolved in ("fp32", "fp16") else 8
        resolved_ooc_cfg, ooc_plan = _plan_auto_ooc_stream(
            geom,
            plan,
            dofs_per_box=dofs_per_box,
            precision_bytes=ooc_prec_bytes,
            max_vram_bytes=max_vram_bytes,
            ooc_config=ooc_config,
            queue=queue,
        )

    elapsed = time.perf_counter() - t0
    return NativeFMMPlan(
        traversal=adapter,
        traversal_plan=plan,
        geometry=geom,
        out_of_core=bool(out_of_core or ooc_config is not None),
        ooc_plan=ooc_plan,
        ooc_config=resolved_ooc_cfg,
        m2l_chunk_boxes=chunk_m2l,
        setup_time_s=elapsed,
    )


# }}}


# {{{ Wrangler compatibility helpers (Volumential & raw Sumpy/boxtree wranglers)


def _is_boxtree_style_wrangler(wrangler: Any) -> bool:
    """Return ``True`` for raw ``sumpy``/``boxtree`` wranglers taking ``actx``."""
    return not isinstance(wrangler, ExpansionWranglerInterface) and hasattr(
        wrangler, "tree_indep"
    )


def _resolve_wrangler_actx(wrangler: Any, queue: cl.CommandQueue | None) -> Any:
    """Return the ArrayContext associated with *wrangler*."""
    actx = getattr(wrangler, "_actx", None)
    if actx is not None:
        return actx
    tree_indep = getattr(wrangler, "tree_indep", None)
    setup_actx = getattr(tree_indep, "_setup_actx", None)
    if setup_actx is not None:
        return setup_actx
    if queue is not None:
        from sumpy.array_context import PyOpenCLArrayContext

        return PyOpenCLArrayContext(queue)
    return None


def _call_stage(
    wrangler: Any,
    method_name: str,
    *args: Any,
    actx: Any = None,
    boxtree_style: bool = False,
) -> tuple[Any, Any]:
    """Invoke a wrangler stage, normalizing ``(res, fut)`` vs raw ``res`` returns."""
    fn = getattr(wrangler, method_name)
    if boxtree_style:
        return fn(actx, *args), None
    out = fn(*args)
    if isinstance(out, tuple) and len(out) == 2:
        return out
    return out, None


def _is_sumpy_preprocessed_m2l(wrangler: Any) -> bool:
    """Return ``True`` when *wrangler* uses Sumpy preprocessed/FFT M2L."""
    tree_indep = getattr(wrangler, "tree_indep", None)
    m2l_trans = getattr(tree_indep, "m2l_translation", None)
    return bool(
        m2l_trans is not None
        and getattr(m2l_trans, "use_preprocessing", False)
        and getattr(wrangler, "supports_translation_classes", False)
    )


# }}}


def _m2l_work_layout(
    wrangler: Any, n_postproc: int
) -> tuple[int, np.dtype[Any], dict[str, Any], dict[str, Any]]:
    """Return the M2L work array's width and dtype, and what they imply.

    A raw Sumpy wrangler may transform real data real-to-complex.  The M2L
    kernel then works on ``n // 2 + 1`` complex entries per box instead of
    ``n``, and the inverse transform must be told ``n``.  The last two results
    are the keyword arguments of ``tree_indep.m2l`` and of the inverse
    ``run_opencl_fft`` for that; a Sumpy without real transforms gets none.
    """
    dtype = np.dtype(wrangler.preprocessed_mpole_dtype)
    if not getattr(wrangler, "m2l_use_real_fft", False):
        return n_postproc, dtype, {}, {}
    return (
        n_postproc // 2 + 1,
        np.result_type(dtype, np.complex64),
        {"m2l_use_real_fft": True},
        {"n": n_postproc},
    )


# {{{ Native Stage Executors (List 1 OOC/stream, List 2 M2L, List 3, List 4)


def _query_list2_for_level(
    plan: TraversalPlan,
    totp_lev: np.ndarray,
    lev: int,
    dtt_l2_cache: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    """Query List-2 pairs ``(tboxes, sboxes)`` restricted to *totp_lev* on *lev*."""
    if totp_lev.size == 0 or lev < 2:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, dtt_l2_cache
    if plan.resolved_mode == "dual_tree":
        if dtt_l2_cache is None:
            dtt_l2_cache = plan.query_list2_pairs(queue=None)
        all_t, all_s = dtt_l2_cache
        if all_t.size == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty, dtt_l2_cache
        geom = plan.geometry
        mask = geom.box_levels[all_t] == lev
        if not np.any(mask):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty, dtt_l2_cache
        return (
            np.ascontiguousarray(all_t[mask], dtype=np.int32),
            np.ascontiguousarray(all_s[mask], dtype=np.int32),
            dtt_l2_cache,
        )
    # implicit_morton: O(1) Morton hash lookup for ONLY totp_lev (zero global CSR).
    t_lev, s_lev = plan._query_list2_morton_for_boxes(totp_lev, queue=None)
    return t_lev, s_lev, dtt_l2_cache


def _invalidate_m2l_tc_caches(wrangler: Any) -> None:
    """Clear memoized M2L translation-class caches on *wrangler* after a TC swap."""
    inst_dict = getattr(wrangler, "__dict__", None)
    if isinstance(inst_dict, dict):
        for attr in list(inst_dict.keys()):
            if attr in (
                "translation_classes_data",
                "supports_translation_classes",
            ):
                continue
            if (
                "translation_class" in attr
                or "multipole_to_local_precompute" in attr
            ):
                inst_dict.pop(attr, None)
    if hasattr(wrangler, "_m2l_level_plan_cache"):
        wrangler._m2l_level_plan_cache = None


def _execute_native_m2l_sumpy_preprocessed(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    mpole_exps: FMMArray,
    actx: Any,
    queue: cl.CommandQueue,
) -> tuple[FMMArray, Any, int]:
    """Stream level/chunk preprocessed/FFT M2L with zero global List-2 CSR."""
    timing_start = cl.enqueue_marker(queue)
    adapter = native_plan.traversal
    plan = native_plan.traversal_plan
    geom = native_plan.geometry
    lstarts_totp = adapter._structural_host[
        "level_start_target_or_target_parent_box_nrs"
    ]
    totp_all = adapter._structural_host["target_or_target_parent_boxes"]

    # Ensure wrangler has native canonical translation-class distance vectors.
    if getattr(wrangler, "translation_classes_data", None) is None or not isinstance(
        wrangler.translation_classes_data, NativeTranslationClassesInfo
    ):
        orig_tc = getattr(wrangler, "translation_classes_data", None)
    else:
        orig_tc = wrangler.translation_classes_data

    native_tc = adapter.build_translation_classes_data(queue=queue)
    swapped_non_native = not isinstance(orig_tc, NativeTranslationClassesInfo)
    if swapped_non_native:
        wrangler.translation_classes_data = native_tc
        _invalidate_m2l_tc_caches(wrangler)

    local_exps = wrangler.local_expansion_zeros(actx)
    tr_classes = wrangler.m2l_translation_class_level_start_box_nrs()
    use_fft = bool(wrangler.tree_indep.m2l_translation.use_fft)
    preproc_dtype = np.dtype(wrangler.preprocessed_mpole_dtype)
    preproc_itemsize = int(preproc_dtype.itemsize)
    budget_bytes = (
        wrangler._resolve_m2l_max_work_bytes()
        if hasattr(wrangler, "_resolve_m2l_max_work_bytes")
        else 512 * 1024 * 1024
    )
    box_lstarts = _to_host_np(wrangler.tree.level_start_box_nrs, queue)
    max_chunk = max(1, int(native_plan.m2l_chunk_boxes))
    peak_csr_bytes = 0
    dtt_l2_cache: tuple[np.ndarray, np.ndarray] | None = None

    try:
        for lev in range(2, adapter.nlevels):
            start = int(lstarts_totp[lev])
            stop = int(lstarts_totp[lev + 1])
            if start == stop or int(tr_classes[lev]) == int(tr_classes[lev + 1]):
                continue

            box_start = int(box_lstarts[lev])
            box_stop = int(box_lstarts[lev + 1])
            n_level_boxes = box_stop - box_start
            if n_level_boxes <= 0:
                continue

            order = int(wrangler.level_orders[lev])
            mpole_expn = wrangler.tree_indep.multipole_expansion(order)
            local_expn = wrangler.tree_indep.local_expansion(order)
            m2l_trans = local_expn.m2l_translation
            n_preproc = int(
                m2l_trans.preprocess_multipole_nexprs(local_expn, mpole_expn)
            )
            n_postproc = int(
                m2l_trans.postprocess_local_nexprs(local_expn, mpole_expn)
            )
            n_work, work_dtype, m2l_kwargs, ifft_kwargs = _m2l_work_layout(
                wrangler, n_postproc
            )

            precompute_kwargs: dict[str, Any] = {}
            wrangler._add_m2l_precompute_kwargs(precompute_kwargs, lev)
            if (
                "m2l_translation_classes_dependent_data" in precompute_kwargs
                and precompute_kwargs["m2l_translation_classes_dependent_data"].size
                == 0
            ):
                continue

            preprocess_mpole_kernel = (
                wrangler.tree_indep.m2l_preprocess_mpole_kernel(order, order)
            )
            m2l_knl = wrangler.tree_indep.m2l(
                order,
                order,
                wrangler.supports_translation_classes,
                **m2l_kwargs,
            )
            postprocess_local_kernel = (
                wrangler.tree_indep.m2l_postprocess_local_kernel(order, order)
            )
            src_base_ibox, source_mpoles_view = wrangler.multipole_expansions_view(
                mpole_exps, lev
            )
            tgt_base_ibox, target_locals_view = wrangler.local_expansions_view(
                local_exps, lev
            )
            rscale = wrangler.level_to_rscale(lev)

            totp_lev = totp_all[start:stop]
            n_lev_tgts = int(totp_lev.size)
            bytes_per_box = max(n_preproc, n_postproc, 1) * preproc_itemsize
            level_work_bytes = n_level_boxes * bytes_per_box

            # Bound both FFT workspace and temporary List-2 CSR per chunk.
            max_tgt_fft = max(1, budget_bytes // bytes_per_box)
            chunk_tgt = min(n_lev_tgts, max_chunk, max_tgt_fft)

            # Precompute full-level preprocessed multipoles if within budget.
            preproc_level: Any = None
            if level_work_bytes <= budget_bytes:
                preproc_tmp = actx.np.zeros(
                    (n_level_boxes, n_preproc), dtype=preproc_dtype
                )
                preprocess_mpole_kernel(
                    actx,
                    src_expansions=source_mpoles_view,
                    preprocessed_src_expansions=preproc_tmp,
                    src_rscale=rscale,
                    **wrangler.kernel_extra_kwargs,
                )
                if use_fft:
                    preproc_level = wrangler.run_opencl_fft(
                        actx, preproc_tmp, inverse=False
                    )
                    del preproc_tmp
                else:
                    preproc_level = preproc_tmp

            chunk_precompute = {
                k: v
                for k, v in precompute_kwargs.items()
                if k != "m2l_translation_classes_lists"
            }
            ncoeff_src = int(source_mpoles_view.shape[1])
            ncoeff_tgt = int(target_locals_view.shape[1])

            for c0 in range(0, n_lev_tgts, chunk_tgt):
                c1 = min(c0 + chunk_tgt, n_lev_tgts)
                tgt_chunk = totp_lev[c0:c1]
                n_chunk_tgt = int(tgt_chunk.size)

                t_pairs, s_pairs, dtt_l2_cache = _query_list2_for_level(
                    plan, tgt_chunk, lev, dtt_l2_cache
                )
                if t_pairs.size == 0:
                    continue

                _, st_chunk_h, ls_chunk_h = _pairs_to_csr(
                    tgt_chunk, t_pairs, s_pairs
                )
                if ls_chunk_h.size == 0:
                    continue

                counts_chunk = np.diff(st_chunk_h)
                t_rep = np.repeat(tgt_chunk, counts_chunk)
                tc_chunk_h = _encode_list2_edge_classes(
                    geom.box_coords,
                    t_rep,
                    ls_chunk_h,
                    geom.dim,
                    int(native_tc.level_starts_host[lev]),
                )

                st_dev = actx.from_numpy(st_chunk_h)
                tc_dev = actx.from_numpy(tc_chunk_h)
                tgt_rel_h = tgt_chunk - int(tgt_base_ibox)

                if preproc_level is not None and c0 == 0 and c1 == n_lev_tgts:
                    # Single-chunk fast path for the whole level.
                    ls_dev = actx.from_numpy(ls_chunk_h)
                    tgt_dev = actx.from_numpy(tgt_chunk)
                    chunk_csr_bytes = (
                        _array_nbytes(st_dev)
                        + _array_nbytes(ls_dev)
                        + _array_nbytes(tc_dev)
                    )
                    peak_csr_bytes = max(peak_csr_bytes, chunk_csr_bytes)

                    work = actx.np.zeros(
                        (n_level_boxes, n_work), dtype=work_dtype
                    )
                    m2l_knl(
                        actx,
                        src_expansions=preproc_level,
                        src_base_ibox=int(src_base_ibox),
                        tgt_expansions=work,
                        tgt_base_ibox=int(tgt_base_ibox),
                        target_boxes=tgt_dev,
                        src_box_starts=st_dev,
                        src_box_lists=ls_dev,
                        centers=wrangler.tree.box_centers,
                        src_rscale=rscale,
                        tgt_rscale=rscale,
                        m2l_translation_classes_lists=tc_dev,
                        **chunk_precompute,
                        **wrangler.kernel_extra_kwargs,
                    )
                    del ls_dev, tgt_dev, st_dev, tc_dev
                    local_ifft = (
                        wrangler.run_opencl_fft(
                            actx, work, inverse=True, **ifft_kwargs
                        )
                        if use_fft
                        else work
                    )
                    if use_fft:
                        del work
                    postprocess_local_kernel(
                        actx,
                        tgt_expansions=target_locals_view,
                        tgt_expansions_before_postprocessing=local_ifft,
                        src_rscale=rscale,
                        tgt_rscale=rscale,
                        **wrangler.kernel_extra_kwargs,
                    )
                    del local_ifft
                    continue

                # Chunked path: remap local target/source indices cleanly.
                local_tgt_dev = actx.from_numpy(
                    np.arange(n_chunk_tgt, dtype=np.int32)
                )
                if preproc_level is not None:
                    src_exp_arg = preproc_level
                    src_base_arg = int(src_base_ibox)
                    ls_dev = actx.from_numpy(ls_chunk_h)
                    tmp_src_buf = None
                else:
                    rel_src = ls_chunk_h.astype(np.int64) - int(src_base_ibox)
                    uniq_rel_src, inv_idx = np.unique(rel_src, return_inverse=True)
                    n_uniq_src = int(uniq_rel_src.size)
                    ls_dev = actx.from_numpy(
                        np.ascontiguousarray(inv_idx, dtype=np.int32)
                    )
                    src_mpoles_chunk = actx.np.zeros(
                        (n_uniq_src, ncoeff_src), dtype=wrangler.dtype
                    )
                    uniq_dev = cla.to_device(
                        queue, np.ascontiguousarray(uniq_rel_src, dtype=np.int32)
                    )
                    _, g_evt = gather_boxes(
                        queue,
                        source_mpoles_view,
                        uniq_dev,
                        out_dev=src_mpoles_chunk,
                    )
                    del uniq_dev
                    preproc_tmp = actx.np.zeros(
                        (n_uniq_src, n_preproc), dtype=preproc_dtype
                    )
                    preprocess_mpole_kernel(
                        actx,
                        src_expansions=src_mpoles_chunk,
                        preprocessed_src_expansions=preproc_tmp,
                        src_rscale=rscale,
                        wait_for=[g_evt],
                        **wrangler.kernel_extra_kwargs,
                    )
                    del src_mpoles_chunk
                    if use_fft:
                        tmp_src_buf = wrangler.run_opencl_fft(
                            actx, preproc_tmp, inverse=False
                        )
                        del preproc_tmp
                    else:
                        tmp_src_buf = preproc_tmp
                    src_exp_arg = tmp_src_buf
                    src_base_arg = 0

                chunk_csr_bytes = (
                    _array_nbytes(st_dev)
                    + _array_nbytes(ls_dev)
                    + _array_nbytes(tc_dev)
                )
                peak_csr_bytes = max(peak_csr_bytes, chunk_csr_bytes)

                work = actx.np.zeros((n_chunk_tgt, n_work), dtype=work_dtype)
                m2l_knl(
                    actx,
                    src_expansions=src_exp_arg,
                    src_base_ibox=src_base_arg,
                    tgt_expansions=work,
                    tgt_base_ibox=0,
                    target_boxes=local_tgt_dev,
                    src_box_starts=st_dev,
                    src_box_lists=ls_dev,
                    centers=wrangler.tree.box_centers,
                    src_rscale=rscale,
                    tgt_rscale=rscale,
                    m2l_translation_classes_lists=tc_dev,
                    **chunk_precompute,
                    **wrangler.kernel_extra_kwargs,
                )
                del st_dev, ls_dev, tc_dev, local_tgt_dev
                if tmp_src_buf is not None:
                    del tmp_src_buf
                local_ifft = (
                    wrangler.run_opencl_fft(
                        actx, work, inverse=True, **ifft_kwargs
                    )
                    if use_fft
                    else work
                )
                if use_fft:
                    del work

                is_contiguous = int(tgt_rel_h[-1]) - int(
                    tgt_rel_h[0]
                ) + 1 == n_chunk_tgt and bool(np.all(np.diff(tgt_rel_h) == 1))
                if is_contiguous:
                    t0_idx = int(tgt_rel_h[0])
                    tgt_out = target_locals_view[t0_idx : t0_idx + n_chunk_tgt]
                else:
                    tgt_out = actx.np.zeros(
                        (n_chunk_tgt, ncoeff_tgt), dtype=wrangler.dtype
                    )
                postprocess_local_kernel(
                    actx,
                    tgt_expansions=tgt_out,
                    tgt_expansions_before_postprocessing=local_ifft,
                    src_rscale=rscale,
                    tgt_rscale=rscale,
                    **wrangler.kernel_extra_kwargs,
                )
                if not is_contiguous:
                    tgt_rel_dev = cla.to_device(
                        queue, np.ascontiguousarray(tgt_rel_h, dtype=np.int32)
                    )
                    scatter_boxes(
                        queue,
                        tgt_out,
                        tgt_rel_dev,
                        target_locals_view,
                        accumulate=False,
                    )
                    del tgt_out, tgt_rel_dev
                del local_ifft

            if preproc_level is not None:
                del preproc_level
    finally:
        if swapped_non_native:
            wrangler.translation_classes_data = orig_tc
            _invalidate_m2l_tc_caches(wrangler)

    end_marker = cl.enqueue_marker(queue)
    return (
        local_exps,
        SumpyTimingFuture(queue, [], markers=(timing_start, end_marker)),
        peak_csr_bytes,
    )


def _execute_native_m2l(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    mpole_exps: FMMArray,
    *,
    actx: Any,
    queue: cl.CommandQueue | None,
    boxtree_style: bool,
) -> tuple[FMMArray, Any, int]:
    """Execute Stage 4 (List 2 M2L) driven directly by ``native_plan``."""
    adapter = native_plan.traversal
    plan = native_plan.traversal_plan

    # Explicit CSR mode: pass prebuilt native CSR directly in one call.
    if plan.resolved_mode == "explicit_csr":
        orig_tc = getattr(wrangler, "translation_classes_data", None)
        swapped_tc = False
        if getattr(wrangler, "supports_translation_classes", False):
            native_tc = adapter.build_translation_classes_data(queue=queue)
            if orig_tc is not native_tc:
                wrangler.translation_classes_data = native_tc
                swapped_tc = True
                if not isinstance(orig_tc, NativeTranslationClassesInfo):
                    _invalidate_m2l_tc_caches(wrangler)
        st, ls = adapter._ensure_l2_csr()
        try:
            res, fut = _call_stage(
                wrangler,
                "multipole_to_local",
                adapter.level_start_target_or_target_parent_box_nrs,
                adapter.target_or_target_parent_boxes,
                st,
                ls,
                mpole_exps,
                actx=actx,
                boxtree_style=boxtree_style,
            )
        finally:
            if swapped_tc and not isinstance(orig_tc, NativeTranslationClassesInfo):
                wrangler.translation_classes_data = orig_tc
                _invalidate_m2l_tc_caches(wrangler)
        return res, fut, _array_nbytes(st) + _array_nbytes(ls)

    # Sumpy preprocessed/FFT M2L in implicit_morton / dual_tree mode:
    # stream level-by-level & chunk-by-chunk with ZERO global List-2 CSR!
    if (
        _is_sumpy_preprocessed_m2l(wrangler)
        and actx is not None
        and queue is not None
    ):
        return _execute_native_m2l_sumpy_preprocessed(
            native_plan, wrangler, mpole_exps, actx, queue
        )

    # Generic / FMMLib / non-preprocessed Sumpy wrangler in zero-CSR mode:
    # stream one level at a time using temporary single-level CSR.
    local_exps = (
        wrangler.local_expansion_zeros(actx)
        if boxtree_style
        else wrangler.local_expansion_zeros()
    )
    lstarts_totp = adapter._structural_host[
        "level_start_target_or_target_parent_box_nrs"
    ]
    totp_all = adapter._structural_host["target_or_target_parent_boxes"]
    peak_csr_bytes = 0
    futs: list[Any] = []
    dtt_l2_cache: tuple[np.ndarray, np.ndarray] | None = None

    for lev in range(2, adapter.nlevels):
        s0 = int(lstarts_totp[lev])
        s1 = int(lstarts_totp[lev + 1])
        if s0 == s1:
            continue
        totp_lev = totp_all[s0:s1]
        t_lev, s_lev, dtt_l2_cache = _query_list2_for_level(
            plan, totp_lev, lev, dtt_l2_cache
        )
        if t_lev.size == 0:
            continue
        _, st_h, ls_h = _pairs_to_csr(totp_lev, t_lev, s_lev)
        if ls_h.size == 0:
            continue

        lev_lstarts_h = np.zeros(adapter.nlevels + 1, dtype=np.int32)
        lev_lstarts_h[lev + 1 :] = int(totp_lev.size)

        lev_lstarts = _to_dev_if_queue(lev_lstarts_h, adapter.queue)
        lev_totp = _to_dev_if_queue(totp_lev, adapter.queue)
        lev_st = _to_dev_if_queue(st_h, adapter.queue)
        lev_ls = _to_dev_if_queue(ls_h, adapter.queue)
        peak_csr_bytes = max(
            peak_csr_bytes, _array_nbytes(lev_st) + _array_nbytes(lev_ls)
        )

        lev_res, fut = _call_stage(
            wrangler,
            "multipole_to_local",
            lev_lstarts,
            lev_totp,
            lev_st,
            lev_ls,
            mpole_exps,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        del lev_lstarts, lev_totp, lev_st, lev_ls
        if fut is not None:
            futs.append(fut)
        if (
            isinstance(local_exps, cla.Array)
            and isinstance(lev_res, cla.Array)
            and local_exps.shape == lev_res.shape
            and local_exps.dtype == lev_res.dtype
        ):
            local_exps += lev_res
        else:
            local_exps = local_exps + lev_res
        del lev_res

    combined_fut = _CombinedTimingFuture(futs) if futs else None
    return local_exps, combined_fut, peak_csr_bytes


def _execute_native_list3(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    mpole_exps: FMMArray,
    *,
    actx: Any,
    boxtree_style: bool,
) -> tuple[FMMArray, Any, int]:
    """Execute Stage 5 (adaptive List 3 M2P) driven directly by ``native_plan``."""
    adapter = native_plan.traversal
    plan = native_plan.traversal_plan

    if plan.resolved_mode == "explicit_csr":
        tboxes_by_lev, info_by_lev = adapter._ensure_l3_data()
        res, fut = _call_stage(
            wrangler,
            "eval_multipoles",
            tboxes_by_lev,
            info_by_lev,
            mpole_exps,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        l3_bytes = sum(_array_nbytes(a) for a in tboxes_by_lev) + sum(
            _array_nbytes(inf.starts)
            + _array_nbytes(inf.lists)
            + _array_nbytes(inf.nonempty_indices)
            for inf in info_by_lev
        )
        return res, fut, l3_bytes

    l3_t, l3_s = plan.query_list3_pairs(queue=None)
    if l3_t.size == 0:
        if getattr(wrangler, "_driver_skip_empty_stage_alloc", False):
            wrangler._last_stage_zero = True
            return None, None, 0
        out = (
            wrangler.output_zeros(actx) if boxtree_style else wrangler.output_zeros()
        )
        return out, None, 0

    tboxes_h, info_h = _build_list3_by_level_host(
        l3_t,
        l3_s,
        adapter._structural_host["target_boxes"],
        native_plan.geometry.box_levels,
        native_plan.geometry.n_boxes,
        adapter.nlevels,
    )
    if adapter.queue is not None:
        tboxes_arg: list[Any] = [
            _to_dev_if_queue(a, adapter.queue) for a in tboxes_h
        ]
        info_arg = [inf.to_device(adapter.queue) for inf in info_h]
    else:
        tboxes_arg = list(tboxes_h)
        info_arg = info_h

    l3_bytes = sum(_array_nbytes(a) for a in tboxes_arg) + sum(
        _array_nbytes(inf.starts)
        + _array_nbytes(inf.lists)
        + _array_nbytes(inf.nonempty_indices)
        for inf in info_arg
    )
    res, fut = _call_stage(
        wrangler,
        "eval_multipoles",
        tboxes_arg,
        info_arg,
        mpole_exps,
        actx=actx,
        boxtree_style=boxtree_style,
    )
    return res, fut, l3_bytes


def _execute_native_list4(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    src_weights: FMMArray,
    *,
    actx: Any,
    boxtree_style: bool,
) -> tuple[FMMArray, Any, int]:
    """Execute Stage 6 (adaptive List 4 P2L) driven directly by ``native_plan``."""
    adapter = native_plan.traversal
    plan = native_plan.traversal_plan

    if plan.resolved_mode == "explicit_csr":
        st, ls = adapter._ensure_l4_csr()
        res, fut = _call_stage(
            wrangler,
            "form_locals",
            adapter.level_start_target_or_target_parent_box_nrs,
            adapter.target_or_target_parent_boxes,
            st,
            ls,
            src_weights,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        return res, fut, _array_nbytes(st) + _array_nbytes(ls)

    l4_t, l4_s = plan.query_list4_pairs(queue=None)
    if l4_t.size == 0:
        if getattr(wrangler, "_driver_skip_empty_stage_alloc", False):
            wrangler._last_stage_zero = True
            return None, None, 0
        out = (
            wrangler.local_expansion_zeros(actx)
            if boxtree_style
            else wrangler.local_expansion_zeros()
        )
        return out, None, 0

    totp_h = adapter._structural_host["target_or_target_parent_boxes"]
    _, st_h, ls_h = _pairs_to_csr(totp_h, l4_t, l4_s)
    st = _to_dev_if_queue(st_h, adapter.queue)
    ls = _to_dev_if_queue(ls_h, adapter.queue)
    l4_bytes = _array_nbytes(st) + _array_nbytes(ls)
    res, fut = _call_stage(
        wrangler,
        "form_locals",
        adapter.level_start_target_or_target_parent_box_nrs,
        adapter.target_or_target_parent_boxes,
        st,
        ls,
        src_weights,
        actx=actx,
        boxtree_style=boxtree_style,
    )
    return res, fut, l4_bytes


def _execute_list1_out_of_core_field(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    field: Any,
    *,
    actx: Any,
    queue: cl.CommandQueue | None,
    boxtree_style: bool,
) -> tuple[FMMArray, StreamRunStats, int]:
    """Stream List 1 near-field evaluation via ``OutOfCoreSubtreeDriver``."""
    adapter = native_plan.traversal
    geom = native_plan.geometry
    tree = adapter.tree
    plan = native_plan.traversal_plan
    assert geom.leaf_box_ids is not None
    leaf_ids = geom.leaf_box_ids
    n_leaves = geom.n_leaves

    field_host = _to_host_np(field, queue)
    is_complex = np.iscomplexobj(field_host)
    real_dtype = (
        np.dtype(np.float32)
        if field_host.dtype in (np.dtype(np.float32), np.dtype(np.complex64))
        else np.dtype(np.float64)
    )
    prec_bytes = int(real_dtype.itemsize)

    box_src_starts = _to_host_np(tree.box_source_starts, queue)
    box_src_counts = _to_host_np(tree.box_source_counts_nonchild, queue)
    box_tgt_starts = _to_host_np(tree.box_target_starts, queue)
    box_tgt_counts = _to_host_np(tree.box_target_counts_nonchild, queue)

    leaf_src_counts = box_src_counts[leaf_ids]
    leaf_tgt_counts = box_tgt_counts[leaf_ids]
    uniform_leaf_dofs = bool(
        n_leaves > 0
        and np.all(leaf_src_counts == leaf_src_counts[0])
        and np.all(leaf_tgt_counts == leaf_src_counts[0])
        and int(leaf_src_counts[0]) > 0
    )

    if not uniform_leaf_dofs:
        # Irregular particle counts per leaf: still partition by Morton chunks
        # and evaluate chunk-local List 1 CSR with exact halo union.
        all_t, all_s = plan.query_list1_pairs(queue=None)
        ooc_plan = native_plan.ooc_plan
        if ooc_plan is None:
            ooc_plan = plan_subtree_stream(
                geom,
                config=SubtreeStreamConfig(
                    max_vram_bytes=max(4096, 64 * max(1, n_leaves) * prec_bytes),
                    n_ring_slots=3,
                    precision_bytes=prec_bytes,
                ),
                dofs_per_box=1,
                halo_scope="list1",
                traversal_plan=plan,
                queue=None,
            )
        pot_total = (
            wrangler.output_zeros(actx) if boxtree_style else wrangler.output_zeros()
        )
        peak_csr = 0
        t0 = time.perf_counter()
        for ch in ooc_plan.chunks:
            owned = np.sort(ch.owned_boxes)
            mask = np.isin(all_t, owned)
            _, st_h, ls_h = _pairs_to_csr(owned, all_t[mask], all_s[mask])
            t_arg = _to_dev_if_queue(owned, adapter.queue)
            st_arg = _to_dev_if_queue(st_h, adapter.queue)
            ls_arg = _to_dev_if_queue(ls_h, adapter.queue)
            peak_csr = max(peak_csr, _array_nbytes(st_arg) + _array_nbytes(ls_arg))
            chunk_pot, _ = _call_stage(
                wrangler,
                "eval_direct",
                t_arg,
                st_arg,
                ls_arg,
                [field] if boxtree_style else field,
                actx=actx,
                boxtree_style=boxtree_style,
            )
            pot_total = _add_obj_arrays(pot_total, chunk_pot, inplace=True)
        wall_ms = (time.perf_counter() - t0) * 1.0e3
        stats = StreamRunStats(
            n_chunks=ooc_plan.n_chunks,
            n_ring_slots_used=ooc_plan.active_ring_slots,
            total_h2d_bytes=field_host.nbytes,
            total_d2h_bytes=field_host.nbytes,
            peak_allocated_device_bytes=peak_csr,
            max_vram_bytes=ooc_plan.config.max_vram_bytes,
            wall_ms=wall_ms,
            h2d_ms=0.0,
            compute_ms=wall_ms,
            d2h_ms=0.0,
            achieved_effective_gbs=0.0,
            overlap_efficiency=0.0,
            backend="opencl" if queue is not None else "cpu",
            used_loopty_ooc=False,
            device_profiling_used=False,
            memmap_used=False,
        )
        return pot_total, stats, peak_csr

    # Uniform q^d volume-box layout: stream directly through OutOfCoreSubtreeDriver!
    n_q = int(leaf_src_counts[0])
    real_dofs_per_box = n_q * (2 if is_complex else 1)

    # Pack leaf values into (n_leaves, real_dofs_per_box) real view.
    # Fast zero-allocation slice when leaf source starts are contiguous in
    # tree order (avoiding an O(n_leaves * n_q) int64 index table).
    leaf_src_starts = box_src_starts[leaf_ids].astype(np.intp, copy=False)
    src_is_contiguous = bool(
        n_leaves > 0
        and field_host.ndim == 1
        and (
            n_leaves == 1
            or np.all(np.diff(leaf_src_starts) == n_q)
        )
    )
    if src_is_contiguous:
        s0 = int(leaf_src_starts[0])
        src_leaves = np.ascontiguousarray(
            field_host[s0 : s0 + n_leaves * n_q].reshape(n_leaves, n_q)
        )
    else:
        src_box_idx = (
            leaf_src_starts[:, None]
            + np.arange(n_q, dtype=np.intp)[None, :]
        )
        src_leaves = np.ascontiguousarray(field_host[src_box_idx])
    if is_complex:
        src_stream = np.ascontiguousarray(
            src_leaves.view(real_dtype).reshape(n_leaves, real_dofs_per_box)
        )
    else:
        src_stream = np.ascontiguousarray(
            src_leaves.astype(real_dtype, copy=False).reshape(n_leaves, n_q)
        )

    # Reuse cached OOC chunk plan, pre-bucketed List-1 pairs, and ring driver
    # on NativeFMMPlan across repeated drive_native_fmm calls (ABA-safe via
    # live compute_queue identity check).
    ooc_cache_key = (real_dofs_per_box, prec_bytes, id(queue))
    cached_entry = native_plan._ooc_runtime_cache.get(ooc_cache_key)
    if (
        cached_entry is not None
        and cached_entry[2].compute_queue is queue
    ):
        ooc_plan, chunk_pairs, ooc_driver = cached_entry
    else:
        ooc_plan = native_plan.ooc_plan
        if (
            ooc_plan is None
            or ooc_plan.dofs_per_box != real_dofs_per_box
            or ooc_plan.config.precision_bytes != prec_bytes
        ):
            adapted_ooc_cfg: SubtreeStreamConfig | None = None
            if (
                native_plan.ooc_config is not None
                and native_plan.ooc_plan is not None
                and native_plan.ooc_plan.dofs_per_box == real_dofs_per_box
            ):
                adapted_ooc_cfg = replace(
                    native_plan.ooc_config, precision_bytes=prec_bytes
                )
            _, ooc_plan = _plan_auto_ooc_stream(
                geom,
                plan,
                dofs_per_box=real_dofs_per_box,
                precision_bytes=prec_bytes,
                max_vram_bytes=(
                    adapted_ooc_cfg.max_vram_bytes
                    if adapted_ooc_cfg is not None
                    else None
                ),
                ooc_config=adapted_ooc_cfg,
                queue=queue,
            )

        # Pre-bucket List-1 pairs by chunk (disjoint owned targets).
        all_t, all_s = plan.query_list1_pairs(queue=None)
        chunk_of_box = np.full(geom.n_boxes, -1, dtype=np.int32)
        for ch in ooc_plan.chunks:
            chunk_of_box[ch.owned_boxes] = ch.chunk_index
        chunk_pairs = []
        if all_t.size > 0:
            p_ch = chunk_of_box[all_t]
            order = np.argsort(p_ch, kind="stable")
            st_t, st_s = all_t[order], all_s[order]
            cnts = np.bincount(p_ch, minlength=ooc_plan.n_chunks)
            offs = np.zeros(ooc_plan.n_chunks + 1, dtype=np.intp)
            np.cumsum(cnts, out=offs[1:])
            for cid in range(ooc_plan.n_chunks):
                p0, p1 = int(offs[cid]), int(offs[cid + 1])
                chunk_pairs.append(
                    (
                        np.ascontiguousarray(st_t[p0:p1], dtype=np.int32),
                        np.ascontiguousarray(st_s[p0:p1], dtype=np.int32),
                    )
                )
        else:
            empty_i32 = np.empty(0, dtype=np.int32)
            chunk_pairs = [
                (empty_i32, empty_i32) for _ in range(ooc_plan.n_chunks)
            ]

        ooc_driver = OutOfCoreSubtreeDriver(
            ooc_plan,
            queue=queue,
            prefer_loopty_ooc=False,
        )
        if len(native_plan._ooc_runtime_cache) >= 4:
            old_key = next(iter(native_plan._ooc_runtime_cache))
            _, _, old_drv = native_plan._ooc_runtime_cache.pop(old_key)
            old_drv.close()
        native_plan._ooc_runtime_cache[ooc_cache_key] = (
            ooc_plan,
            chunk_pairs,
            ooc_driver,
        )

    # Probe output kernel count & dtype from wrangler.output_zeros().
    proto_pot = (
        wrangler.output_zeros(actx) if boxtree_style else wrangler.output_zeros()
    )
    proto_oa = _as_obj_array(proto_pot)
    n_out_knls = len(proto_oa)
    out_was_obj = _is_obj_array(proto_pot)
    out_dtypes = [np.dtype(p.dtype) for p in proto_oa]
    out_on_dev = [isinstance(p, cla.Array) for p in proto_oa]
    del proto_pot, proto_oa

    peak_csr_bytes = 0
    # Collect per-output-kernel host results when multi-kernel; single-kernel
    # writes directly into OutOfCoreSubtreeDriver's out_dev buffer!
    use_host_out_buf = n_out_knls > 1 or (
        out_dtypes[0].kind == "c" and not is_complex
    )
    multi_out_host: list[np.ndarray] | None = (
        [np.zeros(int(tree.ntargets), dtype=dt) for dt in out_dtypes]
        if use_host_out_buf
        else None
    )

    pde_active_fn = getattr(wrangler, "_pde_conforming_active", None)
    pde_engine = getattr(wrangler, "_pde_conforming_engine", None)
    use_pde_chunk = bool(
        not boxtree_style
        and pde_active_fn is not None
        and pde_engine is not None
        and pde_active_fn()
        and getattr(wrangler, "traversal", None) is adapter
    )

    def _eval_chunk(
        chunk_spec: SubtreeChunkSpec,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        q_comp: Any,
        wait_for: Any,
    ) -> Any:
        nonlocal peak_csr_bytes
        if q_comp is not None and wait_for:
            cl.wait_for_events(list(wait_for))

        # Reconstruct host view of ONLY owned + halo source boxes from staged ring.
        if q_comp is not None:
            src_h = (
                src_dev.get(queue=q_comp)
                if src_dev.size > 0
                else np.empty(src_dev.shape, dtype=real_dtype)
            )
            halo_h = (
                halo_src_dev.get(queue=q_comp)
                if halo_src_dev.size > 0
                else np.empty(halo_src_dev.shape, dtype=real_dtype)
            )
        else:
            src_h = np.asarray(src_dev)
            halo_h = np.asarray(halo_src_dev)

        def _unpack_field(arr_r: np.ndarray) -> np.ndarray:
            if arr_r.shape[0] == 0:
                return np.empty((0, n_q), dtype=field_host.dtype)
            if is_complex:
                return (
                    np.ascontiguousarray(arr_r)
                    .view(field_host.dtype)
                    .reshape(-1, n_q)
                )
            return arr_r.astype(field_host.dtype, copy=False).reshape(-1, n_q)

        owned_vals = _unpack_field(src_h)
        halo_vals = _unpack_field(halo_h)

        # Populate a sparse source field containing ONLY owned U halo boxes.
        chunk_field_host = np.zeros(field_host.shape, dtype=field_host.dtype)
        owned_boxes = chunk_spec.owned_boxes
        halo_boxes = chunk_spec.halo_boxes
        if owned_boxes.size > 0:
            idx_o = (
                box_src_starts[owned_boxes, None].astype(np.intp)
                + np.arange(n_q, dtype=np.intp)[None, :]
            )
            chunk_field_host[idx_o] = owned_vals
        if halo_boxes.size > 0:
            idx_h = (
                box_src_starts[halo_boxes, None].astype(np.intp)
                + np.arange(n_q, dtype=np.intp)[None, :]
            )
            chunk_field_host[idx_h] = halo_vals

        field_arg = (
            cla.to_device(queue, chunk_field_host)
            if isinstance(field, cla.Array) and queue is not None
            else chunk_field_host
        )
        if use_pde_chunk:
            assert pde_engine is not None
            pde_engine.clear_transient_state()
            chunk_pot, _ = pde_engine.eval_direct(field_arg, defer_decode=False)
        else:
            t_ch, s_ch = chunk_pairs[chunk_spec.chunk_index]
            _, st_h, ls_h = _pairs_to_csr(owned_boxes, t_ch, s_ch)

            t_arg = _to_dev_if_queue(owned_boxes, adapter.queue)
            st_arg = _to_dev_if_queue(st_h, adapter.queue)
            ls_arg = _to_dev_if_queue(ls_h, adapter.queue)
            peak_csr_bytes = max(
                peak_csr_bytes, _array_nbytes(st_arg) + _array_nbytes(ls_arg)
            )
            chunk_pot, _ = _call_stage(
                wrangler,
                "eval_direct",
                t_arg,
                st_arg,
                ls_arg,
                [field_arg] if boxtree_style else field_arg,
                actx=actx,
                boxtree_style=boxtree_style,
            )
        pot_oa = _as_obj_array(chunk_pot)
        tgt_idx_o = (
            box_tgt_starts[owned_boxes, None].astype(np.intp)
            + np.arange(n_q, dtype=np.intp)[None, :]
        )
        if multi_out_host is not None:
            for k_idx in range(n_out_knls):
                pk_h = _to_host_np(pot_oa[k_idx], queue)
                multi_out_host[k_idx][tgt_idx_o] = pk_h[tgt_idx_o]
            out_chunk_r = np.zeros(out_dev.shape, dtype=real_dtype)
        else:
            p0_h = _to_host_np(pot_oa[0], queue)
            owned_pot = np.ascontiguousarray(p0_h[tgt_idx_o])
            if is_complex:
                out_chunk_r = np.ascontiguousarray(
                    owned_pot.view(real_dtype).reshape(
                        owned_boxes.size, real_dofs_per_box
                    )
                )
            else:
                out_chunk_r = np.ascontiguousarray(
                    owned_pot.astype(real_dtype, copy=False).reshape(
                        owned_boxes.size, n_q
                    )
                )

        if q_comp is not None:
            if out_chunk_r.nbytes == 0:
                return cl.enqueue_marker(q_comp)
            return cl.enqueue_copy(
                q_comp, out_dev.data, out_chunk_r, is_blocking=True
            )
        np.copyto(out_dev, out_chunk_r)
        return None

    out_stream_arr, stats = ooc_driver.execute(
        src_stream, _eval_chunk, zero_outputs=False
    )

    if multi_out_host is not None:
        comps = [
            (
                cla.to_device(queue, arr)
                if out_on_dev[k] and queue is not None
                else arr
            )
            for k, arr in enumerate(multi_out_host)
        ]
        result = obj_array_1d(comps) if (out_was_obj or len(comps) > 1) else comps[0]
        return result, stats, peak_csr_bytes

    # Scatter single-kernel streamed leaf results back into tree target order.
    if is_complex:
        out_leaves = (
            np.ascontiguousarray(out_stream_arr)
            .view(out_dtypes[0])
            .reshape(n_leaves, n_q)
        )
    else:
        out_leaves = np.ascontiguousarray(
            out_stream_arr, dtype=out_dtypes[0]
        ).reshape(n_leaves, n_q)
    full_pot_host = np.zeros(int(tree.ntargets), dtype=out_dtypes[0])
    leaf_tgt_starts = box_tgt_starts[leaf_ids].astype(np.intp, copy=False)
    tgt_is_contiguous = bool(
        n_leaves > 0
        and (
            n_leaves == 1
            or np.all(np.diff(leaf_tgt_starts) == n_q)
        )
    )
    if tgt_is_contiguous:
        t0 = int(leaf_tgt_starts[0])
        full_pot_host[t0 : t0 + n_leaves * n_q] = out_leaves.ravel()
    else:
        tgt_box_idx = (
            leaf_tgt_starts[:, None]
            + np.arange(n_q, dtype=np.intp)[None, :]
        )
        full_pot_host[tgt_box_idx] = out_leaves
    full_pot: Any = (
        cla.to_device(queue, full_pot_host)
        if out_on_dev[0] and queue is not None
        else full_pot_host
    )
    if out_was_obj:
        full_pot = obj_array_1d([full_pot])
    return full_pot, stats, peak_csr_bytes


def _execute_native_list1(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    src_func: np.ndarray,
    *,
    actx: Any,
    queue: cl.CommandQueue | None,
    boxtree_style: bool,
    check_finite: bool,
    exclude_list1: bool,
    list1_only: bool,
) -> tuple[FMMArray, Any, int, StreamRunStats | None]:
    """Execute Stage 3 (List 1 near field) via PDE-conforming, OOC, or native CSR."""
    if exclude_list1 and not list1_only:
        pot = (
            wrangler.output_zeros(actx) if boxtree_style else wrangler.output_zeros()
        )
        return pot, None, 0, None

    adapter = native_plan.traversal
    plan = native_plan.traversal_plan

    # Out-of-core Morton subtree halo streaming path.
    if native_plan.out_of_core:
        potentials = None
        last_stats: StreamRunStats | None = None
        peak_csr = 0
        for idx_s, field in enumerate(src_func):
            fpots, stats, ch_csr = _execute_list1_out_of_core_field(
                native_plan,
                wrangler,
                field,
                actx=actx,
                queue=queue,
                boxtree_style=boxtree_style,
            )
            if check_finite and _contains_nonfinite(fpots, queue=queue):
                raise RuntimeError(
                    f"out-of-core list1 produced non-finite values for field {idx_s}"
                )
            last_stats = stats
            peak_csr = max(peak_csr, ch_csr)
            potentials = (
                fpots
                if potentials is None
                else _add_obj_arrays(potentials, fpots, inplace=True)
            )
        assert potentials is not None
        return potentials, None, peak_csr, last_stats

    # PDE-conforming engine hook: route directly into the engine without
    # materializing whole-tree CSR on NativeTraversalAdapter.
    pde_active_fn = getattr(wrangler, "_pde_conforming_active", None)
    pde_engine = getattr(wrangler, "_pde_conforming_engine", None)
    if (
        not boxtree_style
        and pde_active_fn is not None
        and pde_engine is not None
        and pde_active_fn()
        and getattr(wrangler, "traversal", None) is adapter
    ):
        futs: list[Any] = []
        potentials = None
        defer_decode = bool(getattr(wrangler, "_pde_defer_list1_decode", False))
        for idx_s, field in enumerate(src_func):
            fpots, fut = pde_engine.eval_direct(field, defer_decode=defer_decode)
            if check_finite and _contains_nonfinite(fpots, queue=queue):
                raise RuntimeError(
                    f"PDE-conforming list1 non-finite values for field {idx_s}"
                )
            futs.append(fut)
            potentials = (
                fpots if potentials is None else _add_obj_arrays(potentials, fpots)
            )
        assert potentials is not None
        return potentials, _CombinedTimingFuture(futs), 0, None

    # Standard List 1 path (explicit_csr uses prebuilt CSR; implicit_morton /
    # dual_tree builds an ephemeral List-1 CSR for the call and drops it).
    if plan.resolved_mode == "explicit_csr":
        st, ls = adapter._ensure_l1_csr()
    else:
        t_host = adapter._structural_host["target_boxes"]
        l1_t, l1_s = plan.query_list1_pairs(queue=None)
        _, st_h, ls_h = _pairs_to_csr(t_host, l1_t, l1_s)
        st = _to_dev_if_queue(st_h, adapter.queue)
        ls = _to_dev_if_queue(ls_h, adapter.queue)
    l1_csr_bytes = _array_nbytes(st) + _array_nbytes(ls)

    if boxtree_style:
        pot, fut = _call_stage(
            wrangler,
            "eval_direct",
            adapter.target_boxes,
            st,
            ls,
            list(src_func),
            actx=actx,
            boxtree_style=True,
        )
        return pot, fut, l1_csr_bytes, None

    futs = []
    potentials = None
    for idx_s, field in enumerate(src_func):
        fpots, fut = _call_stage(
            wrangler,
            "eval_direct",
            adapter.target_boxes,
            st,
            ls,
            field,
            actx=actx,
            boxtree_style=False,
        )
        if check_finite and _contains_nonfinite(fpots, queue=queue):
            raise RuntimeError(
                f"table-based list1 produced non-finite values for field {idx_s}; "
                "check near-field table data integrity"
            )
        futs.append(fut)
        potentials = (
            fpots if potentials is None else _add_obj_arrays(potentials, fpots)
        )
    assert potentials is not None
    return potentials, _CombinedTimingFuture(futs), l1_csr_bytes, None


# }}}


# {{{ Public top-level native FMM driver


def drive_native_fmm(
    plan_or_tree: NativeFMMPlan | NativeTraversalAdapter | Any,
    expansion_wrangler: ExpansionWranglerInterface | WranglerProtocol | Any,
    src_weights: Any,
    src_func: Any = None,
    *,
    traversal_mode: NativeTraversalMode = "auto",
    out_of_core: bool = False,
    ooc_config: SubtreeStreamConfig | None = None,
    max_vram_bytes: int | None = None,
    m2l_chunk_boxes: int | None = None,
    timing_data: dict[str, Any] | None = None,
    memory_stats: dict[str, Any] | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    list1_only: bool = False,
    exclude_list1: bool = False,
    check_finite: bool = False,
    canonical_src_weights: bool = False,
    transform: str = "auto",
    n_rhs_hint: int = 1,
) -> FMMArray:
    """Execute all 6 FMM stages using ``volumential._runtime.traversal``.

    Completely bypasses ``boxtree.traversal`` and ``boxtree.fmm.drive_fmm``:
    upward pass (P2M + M2M), near-field List 1 (with optional out-of-core
    Morton subtree halo streaming or PDE-conforming leaf engine), far-field
    List 2 (M2L, streamed level-by-level/chunk-by-chunk in ``implicit_morton``
    and ``dual_tree`` modes), adaptive List 3 (M2P) and List 4 (P2L), and
    downward pass (L2L + L2P) all execute directly against
    :class:`NativeFMMPlan`.

    Parameters
    ----------
    plan_or_tree:
        A :class:`NativeFMMPlan`, :class:`NativeTraversalAdapter`, or particle
        tree object (e.g. ``tree`` or ``traversal.tree``).
    expansion_wrangler:
        A :class:`~volumential.fmm.driver.WranglerProtocol` /
        :class:`~volumential.fmm.driver.ExpansionWranglerInterface` wrangler
        (``FPNDSumpyExpansionWrangler``, ``FPNDFMMLibExpansionWrangler``, with
        or without PDE-conforming engines) or a standard
        ``sumpy.fmm.SumpyExpansionWrangler``.
    src_weights:
        Far-field source weights (density times quadrature weights).
    src_func:
        Near-field bare source density (defaults to *src_weights* for particle
        wranglers).
    traversal_mode:
        Native traversal strategy: ``"auto"``, ``"implicit_morton"``,
        ``"dual_tree"``, or ``"explicit_csr"``.
    out_of_core:
        When ``True``, stream List 1 near-field evaluation through
        ``OutOfCoreSubtreeDriver`` using thin Morton surface halos.
    ooc_config:
        Optional ``SubtreeStreamConfig`` for out-of-core streaming.
    max_vram_bytes:
        Optional VRAM budget in bytes for traversal mode selection, M2L
        chunking, and out-of-core List 1 streaming.
    m2l_chunk_boxes:
        Optional maximum number of target boxes per streaming List 2 M2L batch.
    timing_data:
        Optional dict updated with per-stage wall-time summaries.
    memory_stats:
        Optional dict populated with resident and peak-stage interaction-list
        VRAM accounting from :class:`NativeFMMMemoryReport`.
    reorder_sources:
        Reorder input source arrays from user order to tree order.
    reorder_potentials:
        Reorder output potentials from tree order back to user order.
    list1_only:
        Evaluate only List 1 near-field interactions.
    exclude_list1:
        Skip List 1 near-field interactions (far-field only).
    check_finite:
        Verify finite near-field outputs.
    canonical_src_weights:
        Hint that *src_weights* match canonical GL box weights.
    transform:
        Loopty schedule hint (``"auto"``, ``"cpu"``, or ``"gpu"``).
    n_rhs_hint:
        Expected multi-RHS reuse hint for ``traversal_mode="auto"``.

    Returns
    -------
    FMMArray
        Computed volume or particle potential array(s).
    """
    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    wrangler: Any = expansion_wrangler
    boxtree_style = _is_boxtree_style_wrangler(wrangler)
    recorder = TimingRecorder()
    logger.info(
        "start native fmm (mode=%s, out_of_core=%s)", traversal_mode, out_of_core
    )

    if src_func is None:
        src_func = src_weights

    # Infer queue from inputs, wrangler, or adapter.
    wrangler_queue = getattr(wrangler, "queue", None)
    if wrangler_queue is None:
        setup_actx = getattr(
            getattr(wrangler, "tree_indep", None), "_setup_actx", None
        )
        wrangler_queue = getattr(setup_actx, "queue", None)

    if isinstance(plan_or_tree, NativeFMMPlan):
        adapter_queue = plan_or_tree.traversal.queue
    elif isinstance(plan_or_tree, NativeTraversalAdapter):
        adapter_queue = plan_or_tree.queue
    else:
        adapter_queue = None

    inferred_queue = wrangler_queue if wrangler_queue is not None else adapter_queue

    # Build or reuse NativeFMMPlan (zero boxtree.traversal!).
    # Note: FMMLib wranglers operate on host NumPy traversal arrays.
    is_fmmlib_wrangler = getattr(wrangler, "_fmmlib_actx", None) is not None or (
        not boxtree_style
        and isinstance(getattr(wrangler, "traversal", None), NativeTraversalAdapter)
        and wrangler.traversal.queue is None
    )
    plan_queue = None if is_fmmlib_wrangler else inferred_queue

    native_plan = build_native_fmm_plan(
        plan_or_tree,
        traversal_mode=traversal_mode,
        queue=plan_queue,
        transform=transform,
        n_rhs_hint=n_rhs_hint,
        max_vram_bytes=max_vram_bytes,
        out_of_core=out_of_core,
        ooc_config=ooc_config,
        m2l_chunk_boxes=m2l_chunk_boxes,
    )
    adapter = native_plan.traversal
    tree = adapter.tree

    expected_src = getattr(tree, "nsources", None)
    if expected_src is None:
        expected_src = getattr(tree, "ntargets", None)

    src_weights = _normalize_source_fields(
        src_weights,
        wrangler.dtype,
        expected_length=expected_src,
        field_name="src_weights",
    )
    src_func = _normalize_source_fields(
        src_func,
        wrangler.dtype,
        expected_length=expected_src,
        field_name="src_func",
    )
    ns = len(src_weights)
    if ns != len(src_func):
        raise ValueError("src_weights and src_func must have the same field count")

    validate_fn = getattr(wrangler, "validate_source_fields", None)
    if validate_fn is not None:
        validate_fn(ns, list1_only=list1_only)

    queue = (
        src_func[0].queue
        if isinstance(src_func[0], cla.Array)
        else src_weights[0].queue
        if isinstance(src_weights[0], cla.Array)
        else inferred_queue
    )
    prepare_fn = getattr(wrangler, "prepare_driver_inputs", None)
    if prepare_fn is not None:
        prepared_trav, src_weights, src_func, queue = prepare_fn(
            adapter, src_weights, src_func, queue
        )
        if isinstance(prepared_trav, NativeTraversalAdapter):
            adapter = prepared_trav
            native_plan.traversal = adapter

    actx = _resolve_wrangler_actx(wrangler, queue)

    if reorder_sources:
        for i in range(ns):
            src_weights[i] = wrangler.reorder_sources(src_weights[i])
            src_func[i] = wrangler.reorder_sources(src_func[i])

    eff_check_finite = bool(check_finite) or _env_flag_enabled(
        "VOLUMENTIAL_CHECK_FINITE"
    )
    pass_ctx_fn = getattr(wrangler, "fmm_pass_context", None)
    # Disable deferred PDE-conforming List-1 decode when out-of-core streaming
    # evaluates List 1 outside the PDE-conforming engine's internal cache.
    pass_ctx = (
        pass_ctx_fn(
            direct_evaluation=False,
            list1_only=bool(list1_only),
            n_fields=ns,
            check_finite=eff_check_finite or bool(native_plan.out_of_core),
            canonical_src_weights=bool(canonical_src_weights),
        )
        if pass_ctx_fn is not None
        else nullcontext()
    )

    peak_stage_csr_bytes = 0
    ooc_stats: StreamRunStats | None = None

    with pass_ctx:
        # Stage 1 & 2: Upward pass (P2M + M2M)
        mpole_exps: Any = None
        if not list1_only:
            mpole_exps, fut = _call_stage(
                wrangler,
                "form_multipoles",
                adapter.level_start_source_box_nrs,
                adapter.source_boxes,
                list(src_weights) if boxtree_style else src_weights,
                actx=actx,
                boxtree_style=boxtree_style,
            )
            recorder.add("form_multipoles", fut)

            mpole_exps, fut = _call_stage(
                wrangler,
                "coarsen_multipoles",
                adapter.level_start_source_parent_box_nrs,
                adapter.source_parent_boxes,
                mpole_exps,
                actx=actx,
                boxtree_style=boxtree_style,
            )
            recorder.add("coarsen_multipoles", fut)

        # Stage 3: Near-field List 1
        potentials, fut, l1_bytes, ooc_stats = _execute_native_list1(
            native_plan,
            wrangler,
            src_func,
            actx=actx,
            queue=queue,
            boxtree_style=boxtree_style,
            check_finite=eff_check_finite,
            exclude_list1=exclude_list1,
            list1_only=list1_only,
        )
        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l1_bytes)
        if fut is not None:
            recorder.add("eval_direct", fut)
        src_func = None

        if list1_only:
            result = (
                wrangler.reorder_potentials(potentials)
                if reorder_potentials
                else potentials
            )
            result = (
                wrangler.finalize_potentials(actx, result)
                if boxtree_style
                else wrangler.finalize_potentials(result)
            )
            native_plan.last_peak_stage_csr_bytes = peak_stage_csr_bytes
            native_plan.last_ooc_stats = ooc_stats
            if timing_data is not None:
                timing_data.update(recorder.summarize())
            if memory_stats is not None:
                _populate_memory_stats(memory_stats, native_plan)
            return result

        # Stage 4: Far-field List 2 (M2L)
        local_exps, fut, l2_bytes = _execute_native_m2l(
            native_plan,
            wrangler,
            mpole_exps,
            actx=actx,
            queue=queue,
            boxtree_style=boxtree_style,
        )
        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l2_bytes)
        if fut is not None:
            recorder.add("multipole_to_local", fut)

        # Stage 5: Adaptive cross-level List 3 (M2P)
        mpole_res, fut, l3_bytes = _execute_native_list3(
            native_plan,
            wrangler,
            mpole_exps,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        del mpole_exps
        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l3_bytes)
        if fut is not None:
            recorder.add("eval_multipoles", fut)
        if not _consume_stage_zero(wrangler) and mpole_res is not None:
            potentials = _add_obj_arrays(potentials, mpole_res, inplace=True)
        del mpole_res

        # Stage 6a: Adaptive cross-level List 4 (P2L)
        local_res, fut, l4_bytes = _execute_native_list4(
            native_plan,
            wrangler,
            list(src_weights) if boxtree_style else src_weights,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l4_bytes)
        if fut is not None:
            recorder.add("form_locals", fut)
        if not _consume_stage_zero(wrangler) and local_res is not None:
            if (
                isinstance(local_exps, cla.Array)
                and isinstance(local_res, cla.Array)
                and local_exps.dtype
                == np.result_type(local_exps.dtype, local_res.dtype)
                and local_exps.shape == local_res.shape
            ):
                local_exps += local_res
            else:
                local_exps = local_exps + local_res
        del local_res
        src_weights = None

        # Stage 6b: Downward pass L2L (refine_locals)
        local_exps, fut = _call_stage(
            wrangler,
            "refine_locals",
            adapter.level_start_target_or_target_parent_box_nrs,
            adapter.target_or_target_parent_boxes,
            local_exps,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        if fut is not None:
            recorder.add("refine_locals", fut)

        # Stage 6c: Downward pass L2P (eval_locals)
        acc_inplace = (
            not boxtree_style
            and hasattr(wrangler, "_pde_accumulate_pot")
            and getattr(wrangler, "_pde_driver_pass_active", False)
            and not native_plan.out_of_core
        )
        if acc_inplace:
            wrangler._pde_accumulate_pot = potentials
        try:
            local_pot, fut = _call_stage(
                wrangler,
                "eval_locals",
                adapter.level_start_target_box_nrs,
                adapter.target_boxes,
                local_exps,
                actx=actx,
                boxtree_style=boxtree_style,
            )
        finally:
            if acc_inplace:
                wrangler._pde_accumulate_pot = None
        del local_exps
        if fut is not None:
            recorder.add("eval_locals", fut)
        if local_pot is not potentials:
            potentials = _add_obj_arrays(potentials, local_pot, inplace=True)
        del local_pot

    result = (
        wrangler.reorder_potentials(potentials) if reorder_potentials else potentials
    )
    if reorder_potentials:
        del potentials
    result = (
        wrangler.finalize_potentials(actx, result)
        if boxtree_style
        else wrangler.finalize_potentials(result)
    )

    native_plan.last_peak_stage_csr_bytes = peak_stage_csr_bytes
    native_plan.last_ooc_stats = ooc_stats
    if timing_data is not None:
        timing_data.update(recorder.summarize())
    if memory_stats is not None:
        _populate_memory_stats(memory_stats, native_plan)
        pde_eng = getattr(wrangler, "_pde_conforming_engine", None)
        prec_trace = getattr(pde_eng, "precision_trace", None)
        if prec_trace is not None:
            memory_stats["precision"] = prec_trace.summary()
        else:
            w_rep = getattr(wrangler, "precision_report", None)
            if w_rep is not None:
                memory_stats["precision"] = w_rep.to_dict()
    logger.info("native fmm complete")
    return result


def _normalize_batch_field_2d(
    arr: Any,
    dtype: Any,
    *,
    rhs_axis: int,
    expected_length: int | None,
    field_name: str,
) -> tuple[Any, bool, bool]:
    """Normalize a 2D multi-RHS array to ``(K, N)`` preserving device residency."""
    if rhs_axis not in (0, 1, -1):
        raise ValueError(f"rhs_axis must be 0 or -1 (or 1), got {rhs_axis!r}")
    is_trailing = rhs_axis in (1, -1)
    is_dev = isinstance(arr, cla.Array)
    if is_dev:
        if arr.ndim != 2:
            raise ValueError(
                f"{field_name} must be 2D of shape (K, N) or (N, K), got {arr.shape}"
            )
        q_arr = arr.queue
        host_np = arr.get(queue=q_arr)
        kn = np.ascontiguousarray(host_np.T if is_trailing else host_np, dtype=dtype)
        if expected_length is not None and int(kn.shape[1]) != int(expected_length):
            raise ValueError(
                f"{field_name} has N={kn.shape[1]}, expected {expected_length}"
            )
        if (
            not is_trailing
            and np.dtype(arr.dtype) == np.dtype(dtype)
            and arr.flags.c_contiguous
        ):
            return arr, True, False
        return cla.to_device(q_arr, kn), True, is_trailing
    host_np = np.asarray(arr)
    if host_np.ndim != 2:
        raise ValueError(
            f"{field_name} must be 2D of shape (K, N) or (N, K), got {host_np.shape}"
        )
    kn = np.ascontiguousarray(host_np.T if is_trailing else host_np, dtype=dtype)
    if expected_length is not None and int(kn.shape[1]) != int(expected_length):
        raise ValueError(
            f"{field_name} has N={kn.shape[1]}, expected {expected_length}"
        )
    return kn, False, is_trailing


def _stack_batch_rows(
    rows: list[Any],
    queue: cl.CommandQueue | None,
) -> Any:
    """Stack 1D rows into a contiguous ``(K, N)`` array without host copies."""
    n_rhs = len(rows)
    r0 = rows[0]
    if isinstance(r0, cla.Array):
        assert queue is not None
        n_col = int(r0.size)
        row_bytes = int(r0.nbytes)
        out_dev = cla.empty(queue, (n_rhs, n_col), dtype=r0.dtype)
        for k_i, r_k in enumerate(rows):
            wait = list(getattr(r_k, "events", ())) or None
            ev = cl.enqueue_copy(
                queue,
                out_dev.base_data,
                r_k.base_data,
                dst_offset=int(out_dev.offset) + k_i * row_bytes,
                src_offset=int(r_k.offset),
                byte_count=row_bytes,
                wait_for=wait,
            )
            out_dev.add_event(ev)
        return out_dev
    return np.ascontiguousarray(np.stack([np.asarray(r) for r in rows], axis=0))


def _apply_batch_rows(
    arr_kn: Any,
    fn: Any,
    queue: cl.CommandQueue | None,
) -> Any:
    """Apply a per-RHS 1D callable *fn* to every row of a ``(K, N)`` array."""
    n_rhs = int(arr_kn.shape[0])
    if n_rhs == 0:
        return arr_kn
    is_dev = isinstance(arr_kn, cla.Array)
    if is_dev:
        assert queue is not None
        rows = [fn(arr_kn[k].copy(queue=queue)) for k in range(n_rhs)]
        return _stack_batch_rows(rows, queue)
    rows_h = [np.asarray(fn(np.ascontiguousarray(arr_kn[k]))) for k in range(n_rhs)]
    return np.ascontiguousarray(np.stack(rows_h, axis=0))


def _reorder_batch_rows(
    wrangler: Any,
    arr_kn: Any,
    method_name: str,
    queue: cl.CommandQueue | None,
) -> Any:
    """Reorder every RHS row of a ``(K, N)`` array using *wrangler*."""
    fn = getattr(wrangler, method_name)
    return _apply_batch_rows(arr_kn, fn, queue)


def _execute_native_m2l_batch(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    mpole_exps_list: list[Any],
    *,
    actx: Any,
    queue: cl.CommandQueue | None,
    boxtree_style: bool,
) -> tuple[list[Any], Any, int]:
    """Execute Stage 4 (List 2 M2L) for ``K`` RHSs amortizing traversal setup."""
    n_rhs = len(mpole_exps_list)
    if n_rhs == 0:
        return [], None, 0
    adapter = native_plan.traversal
    plan = native_plan.traversal_plan

    if plan.resolved_mode == "explicit_csr":
        orig_tc = getattr(wrangler, "translation_classes_data", None)
        swapped_tc = False
        if getattr(wrangler, "supports_translation_classes", False):
            native_tc = adapter.build_translation_classes_data(queue=queue)
            if orig_tc is not native_tc:
                wrangler.translation_classes_data = native_tc
                swapped_tc = True
                if not isinstance(orig_tc, NativeTranslationClassesInfo):
                    _invalidate_m2l_tc_caches(wrangler)
        st, ls = adapter._ensure_l2_csr()
        l2_bytes = _array_nbytes(st) + _array_nbytes(ls)
        locals_list: list[Any] = []
        futs: list[Any] = []
        try:
            for mp in mpole_exps_list:
                loc, fut = _call_stage(
                    wrangler,
                    "multipole_to_local",
                    adapter.level_start_target_or_target_parent_box_nrs,
                    adapter.target_or_target_parent_boxes,
                    st,
                    ls,
                    mp,
                    actx=actx,
                    boxtree_style=boxtree_style,
                )
                locals_list.append(loc)
                if fut is not None:
                    futs.append(fut)
        finally:
            if swapped_tc and not isinstance(orig_tc, NativeTranslationClassesInfo):
                wrangler.translation_classes_data = orig_tc
                _invalidate_m2l_tc_caches(wrangler)
        return locals_list, (_CombinedTimingFuture(futs) if futs else None), l2_bytes

    # Zero-CSR / streaming mode: amortize List-2 pair queries & translation-class
    # encoding ONCE across all K RHSs per level/chunk!
    if (
        _is_sumpy_preprocessed_m2l(wrangler)
        and actx is not None
        and queue is not None
    ):
        timing_start = cl.enqueue_marker(queue)
        geom = native_plan.geometry
        lstarts_totp = adapter._structural_host[
            "level_start_target_or_target_parent_box_nrs"
        ]
        totp_all = adapter._structural_host["target_or_target_parent_boxes"]
        orig_tc = getattr(wrangler, "translation_classes_data", None)
        native_tc = adapter.build_translation_classes_data(queue=queue)
        swapped_non_native_b = not isinstance(orig_tc, NativeTranslationClassesInfo)
        if swapped_non_native_b:
            wrangler.translation_classes_data = native_tc
            _invalidate_m2l_tc_caches(wrangler)

        locals_list = [wrangler.local_expansion_zeros(actx) for _ in range(n_rhs)]
        tr_classes = wrangler.m2l_translation_class_level_start_box_nrs()
        use_fft = bool(wrangler.tree_indep.m2l_translation.use_fft)
        preproc_dtype = np.dtype(wrangler.preprocessed_mpole_dtype)
        preproc_itemsize = int(preproc_dtype.itemsize)
        budget_bytes = (
            wrangler._resolve_m2l_max_work_bytes()
            if hasattr(wrangler, "_resolve_m2l_max_work_bytes")
            else 512 * 1024 * 1024
        )
        box_lstarts = _to_host_np(wrangler.tree.level_start_box_nrs, queue)
        max_chunk = max(1, int(native_plan.m2l_chunk_boxes))
        peak_csr_bytes = 0
        dtt_l2_cache: tuple[np.ndarray, np.ndarray] | None = None

        try:
            for lev in range(2, adapter.nlevels):
                start = int(lstarts_totp[lev])
                stop = int(lstarts_totp[lev + 1])
                if start == stop or int(tr_classes[lev]) == int(tr_classes[lev + 1]):
                    continue
                box_start = int(box_lstarts[lev])
                box_stop = int(box_lstarts[lev + 1])
                n_level_boxes = box_stop - box_start
                if n_level_boxes <= 0:
                    continue

                order = int(wrangler.level_orders[lev])
                mpole_expn = wrangler.tree_indep.multipole_expansion(order)
                local_expn = wrangler.tree_indep.local_expansion(order)
                m2l_trans = local_expn.m2l_translation
                n_preproc = int(
                    m2l_trans.preprocess_multipole_nexprs(local_expn, mpole_expn)
                )
                n_postproc = int(
                    m2l_trans.postprocess_local_nexprs(local_expn, mpole_expn)
                )
                n_work, work_dtype, m2l_kwargs, ifft_kwargs = _m2l_work_layout(
                    wrangler, n_postproc
                )

                precompute_kwargs: dict[str, Any] = {}
                wrangler._add_m2l_precompute_kwargs(precompute_kwargs, lev)
                if (
                    "m2l_translation_classes_dependent_data" in precompute_kwargs
                    and precompute_kwargs[
                        "m2l_translation_classes_dependent_data"
                    ].size
                    == 0
                ):
                    continue

                preprocess_mpole_kernel = (
                    wrangler.tree_indep.m2l_preprocess_mpole_kernel(order, order)
                )
                m2l_knl = wrangler.tree_indep.m2l(
                    order,
                    order,
                    wrangler.supports_translation_classes,
                    **m2l_kwargs,
                )
                postprocess_local_kernel = (
                    wrangler.tree_indep.m2l_postprocess_local_kernel(order, order)
                )
                rscale = wrangler.level_to_rscale(lev)
                totp_lev = totp_all[start:stop]
                n_lev_tgts = int(totp_lev.size)
                bytes_per_box = max(n_preproc, n_postproc, 1) * preproc_itemsize
                max_tgt_fft = max(1, budget_bytes // bytes_per_box)
                chunk_tgt = min(n_lev_tgts, max_chunk, max_tgt_fft)

                chunk_precompute = {
                    k: v
                    for k, v in precompute_kwargs.items()
                    if k != "m2l_translation_classes_lists"
                }

                # Build level chunks ONCE and reuse across all K RHSs.
                chunks_meta = []
                for c0 in range(0, n_lev_tgts, chunk_tgt):
                    c1 = min(c0 + chunk_tgt, n_lev_tgts)
                    tgt_chunk = totp_lev[c0:c1]
                    t_pairs, s_pairs, dtt_l2_cache = _query_list2_for_level(
                        plan, tgt_chunk, lev, dtt_l2_cache
                    )
                    if t_pairs.size == 0:
                        continue
                    _, st_chunk_h, ls_chunk_h = _pairs_to_csr(
                        tgt_chunk, t_pairs, s_pairs
                    )
                    if ls_chunk_h.size == 0:
                        continue
                    counts_chunk = np.diff(st_chunk_h)
                    t_rep = np.repeat(tgt_chunk, counts_chunk)
                    tc_chunk_h = _encode_list2_edge_classes(
                        geom.box_coords,
                        t_rep,
                        ls_chunk_h,
                        geom.dim,
                        int(native_tc.level_starts_host[lev]),
                    )
                    st_dev = actx.from_numpy(st_chunk_h)
                    ls_dev = actx.from_numpy(ls_chunk_h)
                    tc_dev = actx.from_numpy(tc_chunk_h)
                    tgt_dev = actx.from_numpy(tgt_chunk)
                    peak_csr_bytes = max(
                        peak_csr_bytes,
                        _array_nbytes(st_dev)
                        + _array_nbytes(ls_dev)
                        + _array_nbytes(tc_dev),
                    )
                    chunks_meta.append(
                        (
                            c0,
                            c1,
                            tgt_chunk,
                            tgt_dev,
                            st_dev,
                            ls_dev,
                            tc_dev,
                            ls_chunk_h,
                        )
                    )

                if not chunks_meta:
                    continue

                for k_i in range(n_rhs):
                    src_base_ibox, source_mpoles_view = (
                        wrangler.multipole_expansions_view(mpole_exps_list[k_i], lev)
                    )
                    tgt_base_ibox, target_locals_view = (
                        wrangler.local_expansions_view(locals_list[k_i], lev)
                    )
                    preproc_tmp = actx.np.zeros(
                        (n_level_boxes, n_preproc), dtype=preproc_dtype
                    )
                    preprocess_mpole_kernel(
                        actx,
                        src_expansions=source_mpoles_view,
                        preprocessed_src_expansions=preproc_tmp,
                        src_rscale=rscale,
                        **wrangler.kernel_extra_kwargs,
                    )
                    if use_fft:
                        preproc_level = wrangler.run_opencl_fft(
                            actx, preproc_tmp, inverse=False
                        )
                        del preproc_tmp
                    else:
                        preproc_level = preproc_tmp

                    for (
                        _c0,
                        _c1,
                        tgt_chunk,
                        _tgt_dev,
                        st_dev,
                        ls_dev,
                        tc_dev,
                        _,
                    ) in chunks_meta:
                        n_chunk_tgt = int(tgt_chunk.size)
                        tgt_rel_h = tgt_chunk - int(tgt_base_ibox)
                        local_tgt_dev = actx.from_numpy(
                            np.arange(n_chunk_tgt, dtype=np.int32)
                        )
                        work = actx.np.zeros(
                            (n_chunk_tgt, n_work), dtype=work_dtype
                        )
                        m2l_knl(
                            actx,
                            src_expansions=preproc_level,
                            src_base_ibox=src_base_ibox,
                            tgt_expansions=work,
                            tgt_base_ibox=0,
                            target_boxes=local_tgt_dev,
                            src_box_starts=st_dev,
                            src_box_lists=ls_dev,
                            centers=wrangler.tree.box_centers,
                            src_rscale=rscale,
                            tgt_rscale=rscale,
                            m2l_translation_classes_lists=tc_dev,
                            **chunk_precompute,
                            **wrangler.kernel_extra_kwargs,
                        )
                        local_ifft = (
                            wrangler.run_opencl_fft(
                                actx, work, inverse=True, **ifft_kwargs
                            )
                            if use_fft
                            else work
                        )
                        if use_fft:
                            del work
                        is_contiguous = (
                            int(tgt_rel_h[-1]) - int(tgt_rel_h[0]) + 1 == n_chunk_tgt
                            and bool(np.all(np.diff(tgt_rel_h) == 1))
                        )
                        if is_contiguous:
                            t0_idx = int(tgt_rel_h[0])
                            t1_idx = t0_idx + n_chunk_tgt
                            tgt_out = target_locals_view[t0_idx:t1_idx]
                        else:
                            tgt_out = actx.np.zeros(
                                (n_chunk_tgt, int(target_locals_view.shape[1])),
                                dtype=target_locals_view.dtype,
                            )
                        postprocess_local_kernel(
                            actx,
                            tgt_expansions=tgt_out,
                            tgt_expansions_before_postprocessing=local_ifft,
                            src_rscale=rscale,
                            tgt_rscale=rscale,
                            **wrangler.kernel_extra_kwargs,
                        )
                        if not is_contiguous:
                            tgt_rel_i32 = np.ascontiguousarray(
                                tgt_rel_h, dtype=np.int32
                            )
                            tgt_rel_dev = cla.to_device(queue, tgt_rel_i32)
                            scatter_boxes(
                                queue,
                                tgt_out,
                                tgt_rel_dev,
                                target_locals_view,
                                accumulate=False,
                            )
                            del tgt_out, tgt_rel_dev
                        del local_ifft
                    del preproc_level
        finally:
            if swapped_non_native_b:
                wrangler.translation_classes_data = orig_tc
                _invalidate_m2l_tc_caches(wrangler)

        end_marker = cl.enqueue_marker(queue)
        return (
            locals_list,
            SumpyTimingFuture(queue, [], markers=(timing_start, end_marker)),
            peak_csr_bytes,
        )

    locals_list = []
    futs = []
    peak_csr = 0
    for mp in mpole_exps_list:
        loc, fut, l2_b = _execute_native_m2l(
            native_plan,
            wrangler,
            mp,
            actx=actx,
            queue=queue,
            boxtree_style=boxtree_style,
        )
        locals_list.append(loc)
        if fut is not None:
            futs.append(fut)
        peak_csr = max(peak_csr, l2_b)
    return locals_list, (_CombinedTimingFuture(futs) if futs else None), peak_csr


def _execute_list1_out_of_core_batch(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    src_func_kn: Any,
    *,
    actx: Any,
    queue: cl.CommandQueue | None,
    boxtree_style: bool,
) -> tuple[Any, StreamRunStats, int]:
    """Stream List 1 across ``K`` RHSs amortizing Morton chunk and CSR setup."""
    n_rhs = int(src_func_kn.shape[0])
    is_dev = isinstance(src_func_kn, cla.Array)

    # Reuse the single-RHS out-of-core chunk partition and amortize chunk CSR
    # construction across all K RHSs when chunking directly over List 1.
    adapter = native_plan.traversal
    geom = native_plan.geometry
    plan = native_plan.traversal_plan
    assert geom.leaf_box_ids is not None

    if (
        not boxtree_style
        and queue is not None
        and hasattr(wrangler, "eval_direct_batch")
        and getattr(wrangler, "near_field_table", None) is not None
    ):
        all_t, all_s = plan.query_list1_pairs(queue=None)
        ooc_plan = native_plan.ooc_plan
        if ooc_plan is None:
            ooc_plan = plan_subtree_stream(
                geom,
                config=SubtreeStreamConfig(
                    max_vram_bytes=max(
                        4096,
                        64
                        * max(1, geom.n_leaves)
                        * int(np.dtype(wrangler.dtype).itemsize),
                    ),
                    n_ring_slots=3,
                    precision_bytes=int(np.dtype(wrangler.dtype).itemsize),
                ),
                dofs_per_box=1,
                halo_scope="list1",
                traversal_plan=plan,
                queue=None,
            )
        ntargets = int(adapter.tree.ntargets)
        n_tk = len(wrangler.tree_indep.target_kernels)
        pot_arrs = [
            cla.zeros(queue, (n_rhs, ntargets), dtype=wrangler.dtype)
            if is_dev
            else np.zeros((n_rhs, ntargets), dtype=wrangler.dtype)
            for _ in range(n_tk)
        ]
        peak_csr = 0
        t0 = time.perf_counter()
        for ch in ooc_plan.chunks:
            owned = np.sort(ch.owned_boxes)
            mask = np.isin(all_t, owned)
            _, st_h, ls_h = _pairs_to_csr(owned, all_t[mask], all_s[mask])
            t_arg = _to_dev_if_queue(owned, adapter.queue)
            st_arg = _to_dev_if_queue(st_h, adapter.queue)
            ls_arg = _to_dev_if_queue(ls_h, adapter.queue)
            peak_csr = max(peak_csr, _array_nbytes(st_arg) + _array_nbytes(ls_arg))
            chunk_pot, _ = wrangler.eval_direct_batch(
                t_arg, st_arg, ls_arg, src_func_kn, rhs_axis=0
            )
            for ti in range(n_tk):
                pot_arrs[ti] = pot_arrs[ti] + chunk_pot[ti]
        wall_ms = (time.perf_counter() - t0) * 1.0e3
        total_bytes = int(src_func_kn.nbytes)
        stats = StreamRunStats(
            n_chunks=ooc_plan.n_chunks,
            n_ring_slots_used=ooc_plan.active_ring_slots,
            total_h2d_bytes=total_bytes,
            total_d2h_bytes=total_bytes,
            peak_allocated_device_bytes=peak_csr,
            max_vram_bytes=ooc_plan.config.max_vram_bytes,
            wall_ms=wall_ms,
            h2d_ms=0.0,
            compute_ms=wall_ms,
            d2h_ms=0.0,
            achieved_effective_gbs=0.0,
            overlap_efficiency=0.0,
            backend="opencl",
            used_loopty_ooc=False,
            device_profiling_used=False,
            memmap_used=False,
        )
        return obj_array_1d(pot_arrs), stats, peak_csr

    # Generic out-of-core fallback preserving exact StreamRunStats per RHS.
    per_k_pots: list[Any] = []
    last_stats: StreamRunStats | None = None
    peak_csr = 0
    for k_i in range(n_rhs):
        field_k = (
            src_func_kn[k_i].copy(queue=queue)
            if (is_dev and queue is not None)
            else np.ascontiguousarray(src_func_kn[k_i])
        )
        fpots, st_k, ch_csr = _execute_list1_out_of_core_field(
            native_plan,
            wrangler,
            field_k,
            actx=actx,
            queue=queue,
            boxtree_style=boxtree_style,
        )
        per_k_pots.append(_as_obj_array(fpots))
        last_stats = st_k
        peak_csr = max(peak_csr, ch_csr)
    assert last_stats is not None
    n_out = len(per_k_pots[0])
    stacked_out = []
    for o_i in range(n_out):
        h_stack = np.stack(
            [_to_host_np(per_k_pots[k_i][o_i], queue) for k_i in range(n_rhs)],
            axis=0,
        )
        stacked_out.append(
            cla.to_device(queue, np.ascontiguousarray(h_stack))
            if (is_dev and queue is not None)
            else np.ascontiguousarray(h_stack)
        )
    return obj_array_1d(stacked_out), last_stats, peak_csr


def drive_native_fmm_batch(
    plan_or_tree: NativeFMMPlan | NativeTraversalAdapter | Any,
    expansion_wrangler: ExpansionWranglerInterface | WranglerProtocol | Any,
    src_weights_batch: Any,
    src_func_batch: Any = None,
    *,
    rhs_axis: int = 0,
    traversal_mode: NativeTraversalMode = "auto",
    out_of_core: bool = False,
    ooc_config: SubtreeStreamConfig | None = None,
    max_vram_bytes: int | None = None,
    m2l_chunk_boxes: int | None = None,
    timing_data: dict[str, Any] | None = None,
    memory_stats: dict[str, Any] | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    list1_only: bool = False,
    exclude_list1: bool = False,
    check_finite: bool = False,
    canonical_src_weights: bool = False,
    transform: str = "auto",
    n_rhs_hint: int | None = None,
) -> Any:
    """Execute batched multi-RHS volume FMM for ``K`` simultaneous source densities.

    Amortizes :class:`NativeFMMPlan` traversal construction, List-1/List-2 CSR
    and translation-class metadata, PDE-conforming orbit table loads, and
    optional ``out_of_core=True`` Morton subtree chunking across all ``K`` RHSs.

    Parameters
    ----------
    plan_or_tree:
        A :class:`NativeFMMPlan`, :class:`NativeTraversalAdapter`, or tree.
    expansion_wrangler:
        A Volumential or Sumpy expansion wrangler (with or without
        PDE-conforming acceleration).
    src_weights_batch:
        Far-field source weights of shape ``(K, N)`` (``rhs_axis=0``) or
        ``(N, K)`` (``rhs_axis=-1``).
    src_func_batch:
        Near-field bare source densities of shape ``(K, N)`` or ``(N, K)``
        (defaults to *src_weights_batch*).
    rhs_axis:
        Axis indexing the ``K`` right-hand sides: ``0`` for ``(K, N)``
        (default) or ``-1`` / ``1`` for ``(N, K)``.
    traversal_mode, out_of_core, ooc_config, max_vram_bytes, m2l_chunk_boxes:
        Passed through to :func:`build_native_fmm_plan`.
    timing_data, memory_stats:
        Optional dicts updated with stage timing and memory summaries.
    reorder_sources, reorder_potentials, list1_only, exclude_list1, check_finite:
        Same semantics as :func:`drive_native_fmm`.
    canonical_src_weights, transform, n_rhs_hint:
        Same semantics as :func:`drive_native_fmm`.

    Returns
    -------
    Any
        Computed potentials of shape ``(K, N)`` (when ``rhs_axis=0``) or
        ``(N, K)`` (when ``rhs_axis=-1``), or a 1D object array of such arrays
        for multi-target-kernel wranglers, matching :func:`drive_native_fmm`
        for every ``k in range(K)``.
    """
    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    wrangler: Any = expansion_wrangler
    boxtree_style = _is_boxtree_style_wrangler(wrangler)
    recorder = TimingRecorder()

    if src_func_batch is None:
        src_func_batch = src_weights_batch

    wrangler_queue = getattr(wrangler, "queue", None)
    if wrangler_queue is None:
        setup_actx = getattr(
            getattr(wrangler, "tree_indep", None), "_setup_actx", None
        )
        wrangler_queue = getattr(setup_actx, "queue", None)

    if isinstance(plan_or_tree, NativeFMMPlan):
        adapter_queue = plan_or_tree.traversal.queue
    elif isinstance(plan_or_tree, NativeTraversalAdapter):
        adapter_queue = plan_or_tree.queue
    else:
        adapter_queue = None

    inferred_queue = wrangler_queue if wrangler_queue is not None else adapter_queue
    is_fmmlib_wrangler = getattr(wrangler, "_fmmlib_actx", None) is not None or (
        not boxtree_style
        and isinstance(getattr(wrangler, "traversal", None), NativeTraversalAdapter)
        and wrangler.traversal.queue is None
    )
    plan_queue = None if is_fmmlib_wrangler else inferred_queue

    # Infer K before building the plan so traversal_mode="auto" sees the true K.
    raw_shape = (
        src_weights_batch.shape
        if hasattr(src_weights_batch, "shape")
        else np.asarray(src_weights_batch).shape
    )
    if len(raw_shape) != 2:
        raise ValueError(
            "src_weights_batch must be 2D of shape (K, N) or (N, K), "
            f"got {raw_shape}"
        )
    is_trailing = rhs_axis in (1, -1)
    n_rhs_val = int(raw_shape[1] if is_trailing else raw_shape[0])
    eff_rhs_hint = max(n_rhs_val, 1) if n_rhs_hint is None else int(n_rhs_hint)

    native_plan = build_native_fmm_plan(
        plan_or_tree,
        traversal_mode=traversal_mode,
        queue=plan_queue,
        transform=transform,
        n_rhs_hint=eff_rhs_hint,
        max_vram_bytes=max_vram_bytes,
        out_of_core=out_of_core,
        ooc_config=ooc_config,
        m2l_chunk_boxes=m2l_chunk_boxes,
    )
    adapter = native_plan.traversal
    tree = adapter.tree
    expected_src = getattr(tree, "nsources", None)
    if expected_src is None:
        expected_src = getattr(tree, "ntargets", None)

    src_w_kn, w_is_dev, _ = _normalize_batch_field_2d(
        src_weights_batch,
        wrangler.dtype,
        rhs_axis=rhs_axis,
        expected_length=expected_src,
        field_name="src_weights_batch",
    )
    src_f_kn, f_is_dev, _ = _normalize_batch_field_2d(
        src_func_batch,
        wrangler.dtype,
        rhs_axis=rhs_axis,
        expected_length=expected_src,
        field_name="src_func_batch",
    )
    if int(src_w_kn.shape[0]) != int(src_f_kn.shape[0]):
        raise ValueError(
            f"RHS count mismatch: src_weights_batch has K={src_w_kn.shape[0]}, "
            f"src_func_batch has K={src_f_kn.shape[0]}"
        )
    queue = (
        src_f_kn.queue
        if isinstance(src_f_kn, cla.Array)
        else src_w_kn.queue
        if isinstance(src_w_kn, cla.Array)
        else inferred_queue
    )
    actx = _resolve_wrangler_actx(wrangler, queue)

    # Ensure device residency for OpenCL wranglers (matching drive_native_fmm).
    if queue is not None and not is_fmmlib_wrangler:
        if not isinstance(src_w_kn, cla.Array):
            src_w_kn = cla.to_device(queue, np.ascontiguousarray(src_w_kn))
        if not isinstance(src_f_kn, cla.Array):
            src_f_kn = cla.to_device(queue, np.ascontiguousarray(src_f_kn))

    if reorder_sources:
        src_w_kn = _reorder_batch_rows(wrangler, src_w_kn, "reorder_sources", queue)
        src_f_kn = _reorder_batch_rows(wrangler, src_f_kn, "reorder_sources", queue)

    eff_check_finite = bool(check_finite) or _env_flag_enabled(
        "VOLUMENTIAL_CHECK_FINITE"
    )
    pass_ctx_fn = getattr(wrangler, "fmm_pass_context", None)
    pass_ctx = (
        pass_ctx_fn(
            direct_evaluation=False,
            list1_only=bool(list1_only),
            n_fields=1,
            check_finite=eff_check_finite or bool(native_plan.out_of_core),
            canonical_src_weights=bool(canonical_src_weights),
        )
        if pass_ctx_fn is not None
        else nullcontext()
    )

    pde_active_fn = getattr(wrangler, "_pde_conforming_active", None)
    pde_engine = getattr(wrangler, "_pde_conforming_engine", None)
    use_pde_batch = bool(
        not boxtree_style
        and not native_plan.out_of_core
        and pde_active_fn is not None
        and pde_engine is not None
        and pde_active_fn()
        and getattr(wrangler, "traversal", None) is adapter
        and hasattr(pde_engine, "eval_direct_batch")
    )

    peak_stage_csr_bytes = 0
    ooc_stats: StreamRunStats | None = None

    def _finalize_batch_result(pot_obj_kn: Any) -> Any:
        pot_obj = _as_obj_array(pot_obj_kn)
        n_out = len(pot_obj)
        cur_fields = [
            _reorder_batch_rows(wrangler, p_item, "reorder_potentials", queue)
            if reorder_potentials
            else p_item
            for p_item in pot_obj
        ]
        finalize_fn = getattr(wrangler, "finalize_potentials", None)
        if finalize_fn is not None and n_rhs_val > 0:
            fin_per_field: list[list[Any]] = [[] for _ in range(n_out)]
            for k_i in range(n_rhs_val):
                row_obj = obj_array_1d(
                    [
                        f[k_i].copy(queue=queue)
                        if (isinstance(f, cla.Array) and queue is not None)
                        else np.ascontiguousarray(f[k_i])
                        for f in cur_fields
                    ]
                )
                fin_k = _as_obj_array(
                    finalize_fn(actx, row_obj)
                    if boxtree_style
                    else finalize_fn(row_obj)
                )
                for o_i in range(n_out):
                    fin_per_field[o_i].append(fin_k[o_i])
            cur_fields = [
                _stack_batch_rows(fin_per_field[o_i], queue)
                for o_i in range(n_out)
            ]
        out_fields = []
        for p_field in cur_fields:
            p_cur = p_field
            if is_trailing:
                host_nk = np.ascontiguousarray(_to_host_np(p_cur, queue).T)
                keep_dev = (
                    (w_is_dev or f_is_dev)
                    and queue is not None
                    and not is_fmmlib_wrangler
                )
                p_cur = cla.to_device(queue, host_nk) if keep_dev else host_nk
            elif not (w_is_dev or f_is_dev) and isinstance(p_cur, cla.Array):
                p_cur = _to_host_np(p_cur, queue)
            out_fields.append(p_cur)
        if len(out_fields) == 1:
            return out_fields[0]
        return obj_array_1d(out_fields)

    with pass_ctx:
        # Stage 1 & 2: Upward pass (P2M + M2M)
        mpole_exps_list: list[Any] = []
        if not list1_only:
            if use_pde_batch and hasattr(pde_engine, "form_multipoles_batch"):
                mpole_exps_list, fut = pde_engine.form_multipoles_batch(
                    adapter.level_start_source_box_nrs,
                    adapter.source_boxes,
                    [src_w_kn],
                    rhs_axis=0,
                )
                if fut is not None:
                    recorder.add("form_multipoles", fut)
            else:
                futs_p2m: list[Any] = []
                for k_i in range(n_rhs_val):
                    sw_k = (
                        src_w_kn[k_i].copy(queue=queue)
                        if (isinstance(src_w_kn, cla.Array) and queue is not None)
                        else np.ascontiguousarray(src_w_kn[k_i])
                    )
                    mp_k, fut_k = _call_stage(
                        wrangler,
                        "form_multipoles",
                        adapter.level_start_source_box_nrs,
                        adapter.source_boxes,
                        [sw_k] if boxtree_style else obj_array_1d([sw_k]),
                        actx=actx,
                        boxtree_style=boxtree_style,
                    )
                    mpole_exps_list.append(mp_k)
                    if fut_k is not None:
                        futs_p2m.append(fut_k)
                if futs_p2m:
                    recorder.add("form_multipoles", _CombinedTimingFuture(futs_p2m))

            futs_m2m: list[Any] = []
            for k_i in range(n_rhs_val):
                mp_k, fut_k = _call_stage(
                    wrangler,
                    "coarsen_multipoles",
                    adapter.level_start_source_parent_box_nrs,
                    adapter.source_parent_boxes,
                    mpole_exps_list[k_i],
                    actx=actx,
                    boxtree_style=boxtree_style,
                )
                mpole_exps_list[k_i] = mp_k
                if fut_k is not None:
                    futs_m2m.append(fut_k)
            if futs_m2m:
                recorder.add("coarsen_multipoles", _CombinedTimingFuture(futs_m2m))

        # Stage 3: Near-field List 1 (batched GEMM / orbit-resident / OOC!)
        if exclude_list1 and not list1_only:
            ntargets = int(tree.ntargets)
            n_tk = (
                len(wrangler.tree_indep.target_kernels)
                if hasattr(wrangler, "tree_indep")
                and hasattr(wrangler.tree_indep, "target_kernels")
                else 1
            )
            potentials = obj_array_1d(
                [
                    cla.zeros(queue, (n_rhs_val, ntargets), dtype=wrangler.dtype)
                    if (queue is not None and not is_fmmlib_wrangler)
                    else np.zeros((n_rhs_val, ntargets), dtype=wrangler.dtype)
                    for _ in range(n_tk)
                ]
            )
            fut_l1: Any = None
            l1_bytes = 0
        elif native_plan.out_of_core:
            potentials, ooc_stats, l1_bytes = _execute_list1_out_of_core_batch(
                native_plan,
                wrangler,
                src_f_kn,
                actx=actx,
                queue=queue,
                boxtree_style=boxtree_style,
            )
            fut_l1 = None
        elif use_pde_batch:
            defer_decode = bool(
                getattr(wrangler, "_pde_defer_list1_decode", False)
                and not list1_only
                and hasattr(pde_engine, "eval_locals_batch")
            )
            potentials, fut_l1 = pde_engine.eval_direct_batch(
                src_f_kn, defer_decode=defer_decode, rhs_axis=0
            )
            potentials = _as_obj_array(potentials)
            l1_bytes = 0
        elif (
            not boxtree_style
            and hasattr(wrangler, "eval_direct_batch")
            and getattr(wrangler, "near_field_table", None) is not None
        ):
            if native_plan.traversal_plan.resolved_mode == "explicit_csr":
                st, ls = adapter._ensure_l1_csr()
            else:
                t_host = adapter._structural_host["target_boxes"]
                l1_t, l1_s = native_plan.traversal_plan.query_list1_pairs(queue=None)
                _, st_h, ls_h = _pairs_to_csr(t_host, l1_t, l1_s)
                st = _to_dev_if_queue(st_h, adapter.queue)
                ls = _to_dev_if_queue(ls_h, adapter.queue)
            l1_bytes = _array_nbytes(st) + _array_nbytes(ls)
            potentials, fut_l1 = wrangler.eval_direct_batch(
                adapter.target_boxes, st, ls, src_f_kn, rhs_axis=0
            )
            potentials = _as_obj_array(potentials)
        else:
            if native_plan.traversal_plan.resolved_mode == "explicit_csr":
                st, ls = adapter._ensure_l1_csr()
            else:
                t_host = adapter._structural_host["target_boxes"]
                l1_t, l1_s = native_plan.traversal_plan.query_list1_pairs(queue=None)
                _, st_h, ls_h = _pairs_to_csr(t_host, l1_t, l1_s)
                st = _to_dev_if_queue(st_h, adapter.queue)
                ls = _to_dev_if_queue(ls_h, adapter.queue)
            l1_bytes = _array_nbytes(st) + _array_nbytes(ls)
            per_k_p: list[Any] = []
            futs_l1: list[Any] = []
            for k_i in range(n_rhs_val):
                sf_k = (
                    src_f_kn[k_i].copy(queue=queue)
                    if (isinstance(src_f_kn, cla.Array) and queue is not None)
                    else np.ascontiguousarray(src_f_kn[k_i])
                )
                pk, fk = _call_stage(
                    wrangler,
                    "eval_direct",
                    adapter.target_boxes,
                    st,
                    ls,
                    [sf_k] if boxtree_style else sf_k,
                    actx=actx,
                    boxtree_style=boxtree_style,
                )
                per_k_p.append(_as_obj_array(pk))
                if fk is not None:
                    futs_l1.append(fk)
            n_out = len(per_k_p[0])
            potentials = obj_array_1d(
                [
                    cla.to_device(
                        queue,
                        np.ascontiguousarray(
                            np.stack(
                                [
                                    _to_host_np(per_k_p[k_i][o_i], queue)
                                    for k_i in range(n_rhs_val)
                                ],
                                axis=0,
                            )
                        ),
                    )
                    if (queue is not None and not is_fmmlib_wrangler)
                    else np.ascontiguousarray(
                        np.stack(
                            [
                                _to_host_np(per_k_p[k_i][o_i], queue)
                                for k_i in range(n_rhs_val)
                            ],
                            axis=0,
                        )
                    )
                    for o_i in range(n_out)
                ]
            )
            fut_l1 = _CombinedTimingFuture(futs_l1) if futs_l1 else None

        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l1_bytes)
        if fut_l1 is not None:
            recorder.add("eval_direct", fut_l1)
        if eff_check_finite and _contains_nonfinite(potentials, queue=queue):
            raise RuntimeError("batched native List 1 produced non-finite values")

        if list1_only:
            result = _finalize_batch_result(potentials)
            native_plan.last_peak_stage_csr_bytes = peak_stage_csr_bytes
            native_plan.last_ooc_stats = ooc_stats
            if timing_data is not None:
                timing_data.update(recorder.summarize())
            if memory_stats is not None:
                _populate_memory_stats(memory_stats, native_plan)
            return result

        # Stage 4: Far-field List 2 (M2L) — amortized across all K RHSs
        local_exps_list, fut_m2l, l2_bytes = _execute_native_m2l_batch(
            native_plan,
            wrangler,
            mpole_exps_list,
            actx=actx,
            queue=queue,
            boxtree_style=boxtree_style,
        )
        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l2_bytes)
        if fut_m2l is not None:
            recorder.add("multipole_to_local", fut_m2l)

        # Stage 5: Adaptive List 3 (M2P)
        futs_l3: list[Any] = []
        for k_i in range(n_rhs_val):
            mp_res, fut_k, l3_b = _execute_native_list3(
                native_plan,
                wrangler,
                mpole_exps_list[k_i],
                actx=actx,
                boxtree_style=boxtree_style,
            )
            peak_stage_csr_bytes = max(peak_stage_csr_bytes, l3_b)
            if fut_k is not None:
                futs_l3.append(fut_k)
            if not _consume_stage_zero(wrangler) and mp_res is not None:
                mp_arr = _as_obj_array(mp_res)
                for o_i in range(len(potentials)):
                    if isinstance(potentials[o_i], cla.Array) and queue is not None:
                        potentials[o_i][k_i] += mp_arr[o_i]
                    else:
                        potentials[o_i][k_i] = potentials[o_i][k_i] + _to_host_np(
                            mp_arr[o_i], queue
                        )
        del mpole_exps_list
        if futs_l3:
            recorder.add("eval_multipoles", _CombinedTimingFuture(futs_l3))

        # Stage 6a: Adaptive List 4 (P2L)
        futs_l4: list[Any] = []
        for k_i in range(n_rhs_val):
            sw_k = (
                src_w_kn[k_i].copy(queue=queue)
                if (isinstance(src_w_kn, cla.Array) and queue is not None)
                else np.ascontiguousarray(src_w_kn[k_i])
            )
            loc_res, fut_k, l4_b = _execute_native_list4(
                native_plan,
                wrangler,
                [sw_k] if boxtree_style else obj_array_1d([sw_k]),
                actx=actx,
                boxtree_style=boxtree_style,
            )
            peak_stage_csr_bytes = max(peak_stage_csr_bytes, l4_b)
            if fut_k is not None:
                futs_l4.append(fut_k)
            if not _consume_stage_zero(wrangler) and loc_res is not None:
                local_exps_list[k_i] = local_exps_list[k_i] + loc_res
        if futs_l4:
            recorder.add("form_locals", _CombinedTimingFuture(futs_l4))

        # Stage 6b: Downward pass L2L (refine_locals)
        futs_l2l: list[Any] = []
        for k_i in range(n_rhs_val):
            loc_k, fut_k = _call_stage(
                wrangler,
                "refine_locals",
                adapter.level_start_target_or_target_parent_box_nrs,
                adapter.target_or_target_parent_boxes,
                local_exps_list[k_i],
                actx=actx,
                boxtree_style=boxtree_style,
            )
            local_exps_list[k_i] = loc_k
            if fut_k is not None:
                futs_l2l.append(fut_k)
        if futs_l2l:
            recorder.add("refine_locals", _CombinedTimingFuture(futs_l2l))

        # Stage 6c: Downward pass L2P (eval_locals)
        if use_pde_batch and hasattr(pde_engine, "eval_locals_batch"):
            potentials, fut_l2p = pde_engine.eval_locals_batch(
                adapter.level_start_target_box_nrs,
                adapter.target_boxes,
                local_exps_list,
                out_pot_batch=potentials,
            )
            if fut_l2p is not None:
                recorder.add("eval_locals", fut_l2p)
        else:
            futs_l2p: list[Any] = []
            for k_i in range(n_rhs_val):
                lp_k, fut_k = _call_stage(
                    wrangler,
                    "eval_locals",
                    adapter.level_start_target_box_nrs,
                    adapter.target_boxes,
                    local_exps_list[k_i],
                    actx=actx,
                    boxtree_style=boxtree_style,
                )
                if fut_k is not None:
                    futs_l2p.append(fut_k)
                lp_arr = _as_obj_array(lp_k)
                for o_i in range(len(potentials)):
                    if isinstance(potentials[o_i], cla.Array) and queue is not None:
                        potentials[o_i][k_i] += lp_arr[o_i]
                    else:
                        potentials[o_i][k_i] = potentials[o_i][k_i] + _to_host_np(
                            lp_arr[o_i], queue
                        )
            if futs_l2p:
                recorder.add("eval_locals", _CombinedTimingFuture(futs_l2p))
        del local_exps_list

    result = _finalize_batch_result(potentials)
    native_plan.last_peak_stage_csr_bytes = peak_stage_csr_bytes
    native_plan.last_ooc_stats = ooc_stats
    if timing_data is not None:
        timing_data.update(recorder.summarize())
    if memory_stats is not None:
        _populate_memory_stats(memory_stats, native_plan)
    return result


def _populate_memory_stats(
    memory_stats: dict[str, Any], native_plan: NativeFMMPlan
) -> None:
    """Populate *memory_stats* dictionary from *native_plan*'s memory report."""
    rep = native_plan.memory_report
    memory_stats.update(
        {
            "requested_mode": rep.requested_mode,
            "resolved_mode": rep.resolved_mode,
            "n_boxes": rep.n_boxes,
            "n_leaves": rep.n_leaves,
            "dim": rep.dim,
            "morton_hash_bytes": rep.morton_hash_bytes,
            "resident_interaction_list_bytes": rep.resident_interaction_list_bytes,
            "materialized_csr_bytes": rep.materialized_csr_bytes,
            "peak_stage_csr_bytes": rep.peak_stage_csr_bytes,
            "explicit_csr_bytes": rep.explicit_csr_bytes,
            "vram_reduction_vs_explicit": rep.vram_reduction_vs_explicit,
            "out_of_core": native_plan.out_of_core,
            "ooc_stats": native_plan.last_ooc_stats,
        }
    )


# }}}


__all__ = [
    "VALID_FMM_TRAVERSAL_MODES",
    "VALID_NATIVE_TRAVERSAL_MODES",
    "FMMTraversalMode",
    "NativeFMMMemoryReport",
    "NativeFMMPlan",
    "NativeSepSmallerLevelInfo",
    "NativeTranslationClassesInfo",
    "NativeTraversalAdapter",
    "NativeTraversalMode",
    "build_native_fmm_plan",
    "build_native_traversal",
    "drive_native_fmm",
    "drive_native_fmm_batch",
    "validate_traversal_mode",
]
