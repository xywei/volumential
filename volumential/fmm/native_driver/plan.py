# SPDX-License-Identifier: MIT
"""Native FMM traversal adapter, translation-class containers, and plan builders."""

from __future__ import annotations

import contextlib
import time
import weakref
from dataclasses import dataclass, field as dataclass_field
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.out_of_core import (
    OutOfCoreSubtreeDriver,
    StreamRunStats,
    SubtreeChunkPlan,
    SubtreeStreamConfig,
    plan_subtree_stream,
)
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    ResolvedTraversalMode,
    TraversalMemoryReport,
    TraversalMode,
    TraversalPlan,
    _pairs_to_csr,
    build_traversal_plan,
)
from volumential.fmm.native_driver._helpers import (
    NativeTraversalMode,
    _array_nbytes,
    _canonical_list2_offsets,
    _encode_list2_edge_classes,
    _extract_structural_box_lists,
    _is_cl_array,
    _to_dev_if_queue,
    _to_host_np,
    _tree_to_host,
    validate_traversal_mode,
)


if TYPE_CHECKING:
    import pyopencl as cl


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
        self._translation_classes_cache: weakref.WeakKeyDictionary[
            Any, NativeTranslationClassesInfo
        ] = weakref.WeakKeyDictionary()
        self._translation_classes_host_cache: (
            NativeTranslationClassesInfo | None
        ) = None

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
            _is_cl_array(getattr(self.tree, attr, None))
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
        if q is None:
            if self._translation_classes_host_cache is not None:
                return self._translation_classes_host_cache
        else:
            try:
                cached = self._translation_classes_cache.get(q.context)
            except TypeError:
                cached = None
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
        if q is None:
            self._translation_classes_host_cache = info
        else:
            with contextlib.suppress(TypeError):
                self._translation_classes_cache[q.context] = info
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
                warn_on_tol_floor=False,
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
