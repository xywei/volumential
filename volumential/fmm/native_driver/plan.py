# SPDX-License-Identifier: MIT
"""Native FMM traversal adapter, translation-class containers, and plan builders."""

from __future__ import annotations

import contextlib
import time
import weakref
from dataclasses import asdict, dataclass, field as dataclass_field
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

type _L3Pair = tuple[list[Any], list[NativeSepSmallerLevelInfo]]
type _OocCacheVal = tuple[
    SubtreeChunkPlan, list[tuple[np.ndarray, np.ndarray]], OutOfCoreSubtreeDriver
]


def _csr_prop(slot: str, tkey: str, pref: str, qn: str, idx: int, doc: str):
    return property(
        lambda s: s._ensure_pair_csr(slot, tkey, pref, qn)[idx], doc=doc
    )


@dataclass(frozen=True)
class NativeSepSmallerLevelInfo:
    """Per-source-level List 3 CSR view matching :mod:`sumpy` and ``pyfmmlib``."""

    count: int
    starts: Any
    lists: Any
    num_nonempty_lists: int
    nonempty_indices: Any

    def _map(self, fn: Any) -> NativeSepSmallerLevelInfo:
        return NativeSepSmallerLevelInfo(
            self.count, fn(self.starts), fn(self.lists),
            self.num_nonempty_lists, fn(self.nonempty_indices),
        )

    def get(self, queue: cl.CommandQueue | None = None) -> NativeSepSmallerLevelInfo:
        """Return a host NumPy copy of this per-level List 3 descriptor."""
        return self._map(lambda a: _to_host_np(a, queue))

    def to_device(self, queue: cl.CommandQueue) -> NativeSepSmallerLevelInfo:
        """Upload this per-level List 3 descriptor to *queue*."""
        return self.get(queue)._map(lambda a: _to_dev_if_queue(a, queue))


def _list3_nbytes(tb: list[Any], inf: list[NativeSepSmallerLevelInfo]) -> int:
    return sum(_array_nbytes(a) for a in tb) + sum(
        _array_nbytes(i.starts) + _array_nbytes(i.lists)
        + _array_nbytes(i.nonempty_indices)
        for i in inf
    )


def _build_list3_by_level_host(
    tboxes_l3: np.ndarray, sboxes_l3: np.ndarray, target_boxes_host: np.ndarray,
    box_levels: np.ndarray, nboxes: int, nlevels: int,
) -> tuple[list[np.ndarray], list[NativeSepSmallerLevelInfo]]:
    tgt_idx = np.full(nboxes, -1, dtype=np.int32)
    tgt_idx[target_boxes_host] = np.arange(target_boxes_host.size, dtype=np.int32)
    if tboxes_l3.size > 0:
        v = tgt_idx[tboxes_l3] >= 0
        tboxes_l3, sboxes_l3 = tboxes_l3[v], sboxes_l3[v]
    tb_lev: list[np.ndarray] = []
    inf_lev: list[NativeSepSmallerLevelInfo] = []
    e32, zst = np.empty(0, np.int32), np.zeros(1, np.int32)
    s_levs = box_levels[sboxes_l3] if sboxes_l3.size > 0 else e32
    max_i32 = np.iinfo(np.int32).max
    for lev in range(nlevels):
        if not np.any(mask := s_levs == lev):
            tb_lev.append(e32)
            inf_lev.append(NativeSepSmallerLevelInfo(0, zst, e32, 0, e32))
            continue
        tp, sl = tgt_idx[tboxes_l3[mask]], sboxes_l3[mask]
        order = np.argsort(
            tp.astype(np.int64) * np.int64(nboxes) + sl.astype(np.int64),
            kind="mergesort",
        )
        s_s = np.ascontiguousarray(sl[order], np.int32)
        upos, cnts = np.unique(tp[order], return_counts=True)
        up = np.ascontiguousarray(upos, np.int32)
        st_dt = np.int32 if int(cnts.sum()) <= max_i32 else np.int64
        st = np.zeros(up.size + 1, dtype=st_dt)
        np.cumsum(cnts, out=st[1:])
        tb_lev.append(np.ascontiguousarray(target_boxes_host[up], np.int32))
        inf_lev.append(
            NativeSepSmallerLevelInfo(int(s_s.size), st, s_s, int(up.size), up)
        )
    return tb_lev, inf_lev


@dataclass
class NativeTranslationClassesInfo:
    """Zero-``boxtree`` M2L translation-class metadata for :mod:`sumpy` wranglers."""

    traversal: NativeTraversalAdapter
    from_sep_siblings_translation_classes: Any
    from_sep_siblings_translation_class_to_distance_vector: Any
    from_sep_siblings_translation_classes_level_starts: Any
    level_starts_host: np.ndarray

    nfrom_sep_siblings_translation_classes = property(
        lambda s: int(s.level_starts_host[-1]), doc="Total M2L translation classes."
    )
    nbytes = property(
        lambda s: (
            _array_nbytes(s.from_sep_siblings_translation_classes)
            + _array_nbytes(s.from_sep_siblings_translation_class_to_distance_vector)
            + _array_nbytes(s.from_sep_siblings_translation_classes_level_starts)
        ),
        doc="Total byte footprint of translation-class arrays.",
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
    """Thin read-only traversal adapter backed by ``TraversalPlan``."""

    def __init__(
        self, tree: Any, plan: TraversalPlan, *,
        queue: cl.CommandQueue | None = None,
        structural_host: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.tree, self.plan, self.geometry = tree, plan, plan.geometry
        self.queue, self.well_sep_is_n_away = queue, 1
        self.nboxes = self.geometry.n_boxes
        self.nlevels = int(getattr(tree, "nlevels", self.geometry.n_levels))
        sh = (
            _extract_structural_box_lists(tree, self.geometry, queue)
            if structural_host is None else structural_host
        )
        self._structural_host = sh
        up = lambda k: _to_dev_if_queue(sh[k], queue)  # noqa: E731
        self.source_boxes, self.level_start_source_box_nrs = (
            up("source_boxes"), up("level_start_source_box_nrs")
        )
        self.source_parent_boxes, self.level_start_source_parent_box_nrs = (
            up("source_parent_boxes"), up("level_start_source_parent_box_nrs")
        )
        same_st = sh["target_boxes"] is sh["source_boxes"]
        self.target_boxes = self.source_boxes if same_st else up("target_boxes")
        self.level_start_target_box_nrs = (
            self.level_start_source_box_nrs if same_st
            else up("level_start_target_box_nrs")
        )
        self.target_or_target_parent_boxes = up("target_or_target_parent_boxes")
        self.level_start_target_or_target_parent_box_nrs = up(
            "level_start_target_or_target_parent_box_nrs"
        )
        self.from_sep_close_smaller_starts = self.from_sep_close_smaller_lists = None
        self.from_sep_close_bigger_starts = self.from_sep_close_bigger_lists = None
        self._l1_csr: tuple[Any, Any] | None = None
        self._l2_csr: tuple[Any, Any] | None = None
        self._l3_data: _L3Pair | None = None
        self._l4_csr: tuple[Any, Any] | None = None
        self._materialized_csr_bytes = 0
        self._tc_cache: weakref.WeakKeyDictionary[
            Any, NativeTranslationClassesInfo
        ] = weakref.WeakKeyDictionary()
        self._tc_host_cache: NativeTranslationClassesInfo | None = None
        if plan.resolved_mode == "explicit_csr" and plan.explicit_csr is not None:
            self._ensure_l1_csr()
            self._ensure_l2_csr()
            self._ensure_l3_data()
            self._ensure_l4_csr()

    requested_mode = property(lambda s: s.plan.requested_mode, doc="Requested mode.")
    resolved_mode = property(lambda s: s.plan.resolved_mode, doc="Resolved mode.")
    memory_report = property(lambda s: s.plan.memory_report, doc="Memory report.")
    ntarget_boxes = property(
        lambda s: int(s._structural_host["target_boxes"].size),
        doc="Number of target boxes.",
    )
    ntarget_or_target_parent_boxes = property(
        lambda s: int(s._structural_host["target_or_target_parent_boxes"].size),
        doc="Number of target or target-parent boxes.",
    )
    materialized_csr_bytes = property(
        lambda s: int(s._materialized_csr_bytes),
        doc="Bytes of materialized CSR interaction lists.",
    )

    @property
    def resident_interaction_list_bytes(self) -> int:
        """Return total resident interaction-list memory held by this adapter."""
        if self.plan.resolved_mode == "explicit_csr":
            b = self.plan.explicit_csr.nbytes if self.plan.explicit_csr else 0
            return int(max(b, self._materialized_csr_bytes))
        if self.plan.resolved_mode == "dual_tree":
            p = 4 * self.geometry.n_boxes * ((1 << self.geometry.dim) + 1)
            return int(p + self._materialized_csr_bytes)
        return int(self.plan.morton_table.nbytes + self._materialized_csr_bytes)

    def _ensure_pair_csr(
        self, slot: str, tkey: str, pref: str, qname: str
    ) -> tuple[Any, Any]:
        if (cached := getattr(self, slot)) is not None:
            return cached
        th, ecsr = self._structural_host[tkey], self.plan.explicit_csr
        if ecsr is not None and np.array_equal(getattr(ecsr, f"{pref}_targets"), th):
            st_h = getattr(ecsr, f"{pref}_starts")
            ls_h = getattr(ecsr, f"{pref}_lists")
        else:
            pt, ps = getattr(self.plan, qname)(queue=None)
            _, st_h, ls_h = _pairs_to_csr(th, pt, ps)
        st = _to_dev_if_queue(st_h, self.queue)
        ls = _to_dev_if_queue(ls_h, self.queue)
        setattr(self, slot, (st, ls))
        self._materialized_csr_bytes += _array_nbytes(st) + _array_nbytes(ls)
        return st, ls

    def _ensure_l1_csr(self) -> tuple[Any, Any]:
        return self._ensure_pair_csr(
            "_l1_csr", "target_boxes", "list1", "query_list1_pairs"
        )

    def _ensure_l2_csr(self) -> tuple[Any, Any]:
        return self._ensure_pair_csr(
            "_l2_csr", "target_or_target_parent_boxes", "list2", "query_list2_pairs"
        )

    def _ensure_l4_csr(self) -> tuple[Any, Any]:
        return self._ensure_pair_csr(
            "_l4_csr", "target_or_target_parent_boxes", "list4", "query_list4_pairs"
        )

    def _ensure_l3_data(self) -> _L3Pair:
        if self._l3_data is not None:
            return self._l3_data
        l3_t, l3_s = self.plan.query_list3_pairs(queue=None)
        tb_h, inf_h = _build_list3_by_level_host(
            l3_t, l3_s, self._structural_host["target_boxes"],
            self.geometry.box_levels, self.geometry.n_boxes, self.nlevels,
        )
        tb: list[Any] = (
            [_to_dev_if_queue(a, self.queue) for a in tb_h]
            if self.queue is not None else list(tb_h)
        )
        inf = (
            [i.to_device(self.queue) for i in inf_h]
            if self.queue is not None else inf_h
        )
        self._l3_data = (tb, inf)
        self._materialized_csr_bytes += _list3_nbytes(tb, inf)
        return self._l3_data

    neighbor_source_boxes_starts = _csr_prop(
        "_l1_csr", "target_boxes", "list1", "query_list1_pairs", 0, "List 1 starts."
    )
    neighbor_source_boxes_lists = _csr_prop(
        "_l1_csr", "target_boxes", "list1", "query_list1_pairs", 1, "List 1 lists."
    )
    from_sep_siblings_starts = _csr_prop(
        "_l2_csr", "target_or_target_parent_boxes", "list2", "query_list2_pairs",
        0, "List 2 starts.",
    )
    from_sep_siblings_lists = _csr_prop(
        "_l2_csr", "target_or_target_parent_boxes", "list2", "query_list2_pairs",
        1, "List 2 lists.",
    )
    from_sep_bigger_starts = _csr_prop(
        "_l4_csr", "target_or_target_parent_boxes", "list4", "query_list4_pairs",
        0, "List 4 starts.",
    )
    from_sep_bigger_lists = _csr_prop(
        "_l4_csr", "target_or_target_parent_boxes", "list4", "query_list4_pairs",
        1, "List 4 lists.",
    )
    target_boxes_sep_smaller_by_source_level = property(
        lambda s: s._ensure_l3_data()[0], doc="List 3 target boxes by level."
    )
    from_sep_smaller_by_level = property(
        lambda s: s._ensure_l3_data()[1], doc="List 3 CSR descriptors by level."
    )

    def get(self, queue: cl.CommandQueue | None = None) -> NativeTraversalAdapter:
        """Return a host NumPy view of this adapter (for CPU/FMMLib wranglers)."""
        if self.queue is None and not any(
            _is_cl_array(getattr(self.tree, a, None))
            for a in ("box_centers", "box_levels")
        ):
            return self
        q = self.queue if queue is None else queue
        return NativeTraversalAdapter(
            _tree_to_host(self.tree, q) if q is not None else self.tree,
            self.plan, queue=None, structural_host=self._structural_host,
        )

    def to_device(self, queue: cl.CommandQueue) -> NativeTraversalAdapter:
        """Return a device-array view of this adapter bound to *queue*."""
        return (
            self if self.queue is queue else NativeTraversalAdapter(
                self.tree, self.plan, queue=queue,
                structural_host=self._structural_host,
            )
        )

    def build_translation_classes_data(
        self, queue: cl.CommandQueue | None = None
    ) -> NativeTranslationClassesInfo:
        """Build zero-``boxtree`` M2L translation-class metadata for :mod:`sumpy`."""
        q = self.queue if queue is None else queue
        if q is None:
            if self._tc_host_cache is not None:
                return self._tc_host_cache
        else:
            with contextlib.suppress(TypeError):
                if (cached := self._tc_cache.get(q.context)) is not None:
                    return cached

        geom, nlev = self.geometry, self.nlevels
        offs, _ = _canonical_list2_offsets(geom.dim)
        n_c = int(offs.shape[0])
        ls_t = self._structural_host["level_start_target_or_target_parent_box_nrs"]
        tc_ls = np.zeros(nlev + 1, dtype=np.int32)
        dblocks: list[np.ndarray] = []
        for lv in range(nlev):
            if lv >= 2 and int(ls_t[lv + 1] - ls_t[lv]) > 0:
                ext = geom.root_extent * (0.5**lv)
                dblocks.append(offs.T.astype(np.float64) * ext)
                tc_ls[lv + 1] = tc_ls[lv] + n_c
            else:
                tc_ls[lv + 1] = tc_ls[lv]
        dist_h = (
            np.ascontiguousarray(np.concatenate(dblocks, axis=1), np.float64)
            if dblocks else np.zeros((geom.dim, 0), dtype=np.float64)
        )
        edge_tc = np.empty(0, dtype=np.int32)
        if self.resolved_mode == "explicit_csr":
            st_d, ls_d = self._ensure_l2_csr()
            st_h, ls_h = _to_host_np(st_d, q), _to_host_np(ls_d, q)
            t_all = np.repeat(
                self._structural_host["target_or_target_parent_boxes"], np.diff(st_h)
            )
            edge_tc = np.empty(ls_h.size, dtype=np.int32)
            for lv in range(2, nlev):
                e0, e1 = int(st_h[int(ls_t[lv])]), int(st_h[int(ls_t[lv + 1])])
                if e1 > e0:
                    edge_tc[e0:e1] = _encode_list2_edge_classes(
                        geom.box_coords, t_all[e0:e1], ls_h[e0:e1], geom.dim,
                        int(tc_ls[lv]),
                    )
        info = NativeTranslationClassesInfo(
            self, _to_dev_if_queue(edge_tc, q), _to_dev_if_queue(dist_h, q),
            _to_dev_if_queue(tc_ls, q), tc_ls,
        )
        if q is None:
            self._tc_host_cache = info
        else:
            with contextlib.suppress(TypeError):
                self._tc_cache[q.context] = info
        return info


def _register_arraycontext_container() -> None:
    try:
        from arraycontext.container import deserialize_container, serialize_container
    except ImportError:
        return

    @serialize_container.register(NativeTraversalAdapter)
    def _serialize(ary: NativeTraversalAdapter) -> list[tuple[str, Any]]:
        return (
            [] if isinstance(getattr(ary.tree, "box_centers", None), np.ndarray)
            else [("tree", ary.tree)]
        )

    @deserialize_container.register(NativeTraversalAdapter)
    def _deser(tmpl: NativeTraversalAdapter, it: Any) -> NativeTraversalAdapter:
        if "tree" not in (data := dict(it)):
            return tmpl
        nt = data["tree"]
        nq = (
            None if isinstance(getattr(nt, "box_centers", None), np.ndarray)
            else tmpl.queue
        )
        return NativeTraversalAdapter(
            nt, tmpl.plan, queue=nq, structural_host=tmpl._structural_host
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
    _ooc_runtime_cache: dict[tuple[int, int, int], Any] = dataclass_field(
        default_factory=dict, repr=False, compare=False
    )

    requested_mode = property(
        lambda s: s.traversal_plan.requested_mode, doc="Requested traversal mode."
    )
    resolved_mode = property(
        lambda s: s.traversal_plan.resolved_mode, doc="Resolved traversal mode."
    )

    @property
    def memory_report(self) -> NativeFMMMemoryReport:
        """Return current resident and peak-stage interaction-list memory report."""
        tr = self.traversal_plan.memory_report
        res = self.traversal.resident_interaction_list_bytes
        eb = int(tr.explicit_total_csr_bytes)
        return NativeFMMMemoryReport(
            self.requested_mode, self.resolved_mode, self.geometry.n_boxes,
            self.geometry.n_leaves, self.geometry.dim, int(tr.morton_hash_bytes),
            res, self.traversal.materialized_csr_bytes,
            int(self.last_peak_stage_csr_bytes), eb, float(eb) / float(max(1, res)),
            tr.selection_reason, int(tr.leaf_level_span),
            float(tr.spatial_occupancy),
        )

    def build_translation_classes_data(
        self, queue: cl.CommandQueue | None = None
    ) -> NativeTranslationClassesInfo:
        """Build zero-``boxtree`` translation-class metadata for Sumpy wranglers."""
        return self.traversal.build_translation_classes_data(queue=queue)


def build_native_traversal(
    tree: Any, *, traversal_mode: NativeTraversalMode = "auto",
    queue: cl.CommandQueue | None = None, transform: str = "auto",
    n_rhs_hint: int = 1, max_vram_bytes: int | None = None,
) -> NativeTraversalAdapter:
    """Build a :class:`NativeTraversalAdapter` without ``boxtree.traversal``."""
    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    geom = NativeTreeGeometry.from_boxtree(tree, queue=queue)
    plan = build_traversal_plan(
        geom, mode=traversal_mode, queue=queue, transform=transform,
        n_rhs_hint=n_rhs_hint, max_vram_bytes=max_vram_bytes,
    )
    return NativeTraversalAdapter(tree, plan, queue=queue)


def _plan_auto_ooc_stream(
    geom: NativeTreeGeometry, plan: TraversalPlan, *, dofs_per_box: int,
    precision_bytes: int, max_vram_bytes: int | None = None,
    ooc_config: SubtreeStreamConfig | None = None,
    queue: cl.CommandQueue | None = None,
) -> tuple[SubtreeStreamConfig, SubtreeChunkPlan]:
    if ooc_config is not None:
        cfg = SubtreeStreamConfig(
            max_vram_bytes=ooc_config.max_vram_bytes,
            n_ring_slots=ooc_config.n_ring_slots,
            use_memmap=ooc_config.use_memmap, memmap_dir=ooc_config.memmap_dir,
            precision_bytes=precision_bytes,
            min_boxes_per_chunk=ooc_config.min_boxes_per_chunk,
        )
    else:
        nl, bpb = geom.n_leaves, dofs_per_box * precision_bytes
        cap = (
            int(max_vram_bytes) if max_vram_bytes is not None
            else 3 * (nl + max(1, nl // min(4, max(2, nl // 2)))) * bpb if nl >= 4
            else 3 * 2 * max(1, nl) * bpb
        )
        cfg = SubtreeStreamConfig(
            max_vram_bytes=max(1, cap), n_ring_slots=3,
            precision_bytes=precision_bytes,
        )
    return cfg, plan_subtree_stream(
        geom, config=cfg, dofs_per_box=dofs_per_box, halo_scope="list1",
        traversal_plan=plan, queue=queue,
    )


def build_native_fmm_plan(
    tree_or_adapter: Any, *, traversal_mode: NativeTraversalMode = "auto",
    queue: cl.CommandQueue | None = None, transform: str = "auto",
    n_rhs_hint: int = 1, max_vram_bytes: int | None = None,
    out_of_core: bool = False, ooc_config: SubtreeStreamConfig | None = None,
    dofs_per_box: int | None = None, m2l_chunk_boxes: int | None = None,
    precision: str | None = None, precision_tol: float | None = None,
) -> NativeFMMPlan:
    """Build a :class:`NativeFMMPlan` from a tree, adapter, or existing plan."""
    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    t0 = time.perf_counter()
    if isinstance(tree_or_adapter, NativeFMMPlan):
        if (
            traversal_mode in ("auto", tree_or_adapter.requested_mode)
            and bool(tree_or_adapter.out_of_core) == bool(out_of_core)
            and ooc_config is None and m2l_chunk_boxes is None
        ):
            return tree_or_adapter
        adapter = tree_or_adapter.traversal
        if adapter.requested_mode != traversal_mode:
            adapter = build_native_traversal(
                adapter.tree, traversal_mode=traversal_mode,
                queue=adapter.queue if queue is None else queue,
                transform=transform, n_rhs_hint=n_rhs_hint,
                max_vram_bytes=max_vram_bytes,
            )
    elif isinstance(tree_or_adapter, NativeTraversalAdapter):
        adapter = (
            tree_or_adapter.to_device(queue)
            if (queue is not None and tree_or_adapter.queue is None)
            else tree_or_adapter
        )
    else:
        adapter = build_native_traversal(
            getattr(tree_or_adapter, "tree", tree_or_adapter),
            traversal_mode=traversal_mode, queue=queue, transform=transform,
            n_rhs_hint=n_rhs_hint, max_vram_bytes=max_vram_bytes,
        )

    geom, plan = adapter.geometry, adapter.plan
    if m2l_chunk_boxes is not None:
        chunk_m2l = max(1, int(m2l_chunk_boxes))
    elif max_vram_bytes is not None:
        avg_l2 = (6**geom.dim) - (3**geom.dim)
        chunk_m2l = max(
            16, min(4096, (int(max_vram_bytes) // 4) // max(1, 8 * (avg_l2 + 1)))
        )
    else:
        chunk_m2l = 4096

    ooc_plan, res_cfg = None, ooc_config
    if out_of_core or ooc_config is not None:
        nl = geom.n_leaves
        if dofs_per_box is None:
            nsrc = getattr(adapter.tree, "nsources", None)
            dofs_per_box = (
                max(1, int(nsrc) // nl)
                if (nsrc is not None and nl > 0 and int(nsrc) >= nl) else 1
            )
        ooc_pb = 8
        if precision is not None or precision_tol is not None:
            from volumential._runtime.precision import resolve_precision

            rep = resolve_precision(
                "auto" if precision is None else precision,
                eps=None if precision_tol is None else float(precision_tol),
                warn_on_tol_floor=False,
            )
            ooc_pb = 4 if rep.resolved in ("fp32", "fp16") else 8
        res_cfg, ooc_plan = _plan_auto_ooc_stream(
            geom, plan, dofs_per_box=dofs_per_box, precision_bytes=ooc_pb,
            max_vram_bytes=max_vram_bytes, ooc_config=ooc_config, queue=queue,
        )

    return NativeFMMPlan(
        adapter, plan, geom, bool(out_of_core or ooc_config is not None),
        ooc_plan, res_cfg, chunk_m2l, time.perf_counter() - t0,
    )


def _populate_memory_stats(
    memory_stats: dict[str, Any], native_plan: NativeFMMPlan
) -> None:
    rep_d = asdict(native_plan.memory_report)
    for k in ("selection_reason", "leaf_level_span", "spatial_occupancy"):
        rep_d.pop(k, None)
    rep_d["out_of_core"] = native_plan.out_of_core
    rep_d["ooc_stats"] = native_plan.last_ooc_stats
    memory_stats.update(rep_d)
