# SPDX-License-Identifier: MIT
"""Top-level 6-directional ExpM2L far-field engine and solver factory."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import CPUBackend
from volumential._runtime.precision import PrecisionPolicy
from volumential.fmm._base import _FPNDWranglerBase
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.exp_m2l._engine_downward import (
    _eval_locals_impl,
    _refine_locals_impl,
    _solve_impl,
    _solve_in_memory_impl,
)
from volumential.fmm.exp_m2l._engine_far import (
    _coarsen_multipoles_impl,
    _eval_direct_impl,
    _form_multipoles_impl,
    _multipole_to_local_impl,
    _run_level_exp_m2l_impl,
)
from volumential.fmm.exp_m2l._engine_setup import (
    _get_hierarchy_plan_impl,
    _get_leaf_box_gather_and_mats_impl,
    _get_m2l_level_plan_impl,
    _init_engine_impl,
    _LevelExpansionList,
)
from volumential.fmm.exp_m2l._engine_unequal import (
    _build_list3_level_plan_impl,
    _eval_multipoles_impl,
    _form_locals_impl,
    _stored_unequal_lists_bytes_impl,
)
from volumential.fmm.exp_m2l.harmonics import (
    eval_singular_solid_harmonics,
    l2p_particles_exp,
    p2m_particles_exp,
)
from volumential.fmm.exp_m2l.kernels import _is_cl_array, _require_pyopencl
from volumential.fmm.exp_m2l.plans import (
    ExpM2LConfig,
    _LevelHierarchyPlan,
    _LevelM2LPlan,
    _List34LevelPlan,
)
from volumential.fmm.exp_m2l.quadrature import (
    ExpM2LQuadratureRule,
    build_exp_m2l_quadrature,
)
from volumential.fmm.native_driver import NativeFMMPlan, NativeTraversalAdapter
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_recurrence import KernelBackend, ScatteredBoxChunks
from volumential.fmm.unequal_lists import LevelModes, UnequalListsReport


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class ExpM2LFarFieldEngine(_FPNDWranglerBase):
    """Native Loopty 6-directional diagonal exponential M2L volume FMM engine.

    Implements :class:`~volumential.fmm.driver.WranglerProtocol` natively in
    :mod:`loopty` with zero :mod:`sumpy` far-field codegen and zero Fortran
    ``fmmlib``/``fmm3d`` dependencies. Supports:

    - 3D Laplace (:math:`1/(4\\pi r)`) and 3D Yukawa (:math:`e^{-\\kappa r}/(4\\pi
      r)`),
    - uniform and adaptive 2:1 3D trees via Wave-9c
      :class:`~volumential.fmm.native_driver.NativeFMMPlan`,
    - ``FP64``, ``FP32``, and ``FP16-mixed`` precision tiers,
    - seamless coupling with Wave-9d :math:`B_3` orbit-resident
      :class:`ExpM2LPDEConformingEngine` List 1 (or standard table List 1,
      or pure far-field with ``near_field_table=None``).
    """


    def __init__(
        self,
        queue: cl.CommandQueue,
        tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any,
        *,
        quad_order: int,
        near_field_table: Any = None,
        config: ExpM2LConfig | None = None,
        dtype: Any = np.float64,
        kernel: Any = None,
        kernel_extra_kwargs: dict | None = None,
        list1_extra_kwargs: dict | None = None,
    ) -> None:
        """Initialize the native 6-directional ExpM2L engine on *queue*."""
        _init_engine_impl(
            self,
            queue,
            tree_or_plan,
            quad_order=quad_order,
            near_field_table=near_field_table,
            config=config,
            dtype=dtype,
            kernel=kernel,
            kernel_extra_kwargs=kernel_extra_kwargs,
            list1_extra_kwargs=list1_extra_kwargs,
        )

    @property
    def mode_counts(self) -> tuple[int, int, int]:
        """Return ``(S_e_z, S_e_y, S_e_x)`` directional exponential mode counts."""
        return self._ref_rule.mode_counts_by_axis

    @property
    def avg_mode_count(self) -> float:
        """Return average exponential mode count :math:`S_e` across the 6 cones."""
        return self._ref_rule.avg_mode_count

    def quadrature_rule(self, level: int = 2) -> ExpM2LQuadratureRule:
        """Return the exponential quadrature rule active at tree *level*."""
        b_l = self._root_extent * (0.5 ** int(level))
        return build_exp_m2l_quadrature(self.config.tol, kappa_b=self.kappa * b_l)

    def multipole_expansion_zeros(self) -> list[Any]:
        """Allocate per-level zeroed real spherical-harmonic multipole arrays."""
        out = _LevelExpansionList()
        if self._use_native_c:
            for lev in range(self.nlevels):
                n_lev = int(
                    self._level_start_box_nrs[lev + 1]
                    - self._level_start_box_nrs[lev]
                )
                out.append(np.zeros((n_lev, self.n_sh), dtype=self.work_dtype))
            return out
        _, cla = _require_pyopencl()
        for lev in range(self.nlevels):
            n_lev = int(
                self._level_start_box_nrs[lev + 1] - self._level_start_box_nrs[lev]
            )
            out.append(
                cla.zeros(
                    self.queue,
                    (n_lev, self.n_sh),
                    dtype=self.work_dtype,
                    allocator=self._mem_pool,
                )
            )
        return out

    def local_expansion_zeros(self) -> list[Any]:
        """Allocate per-level zeroed real spherical-harmonic local arrays."""
        return self.multipole_expansion_zeros()

    def _stage_level_zeros(self, name: str) -> list[Any]:
        """Return zeroed level arrays for a native-C stage.

        In :meth:`solve` they are the kept ones of this *name*.
        """
        n_box = np.diff(self._level_start_box_nrs)
        return _LevelExpansionList(
            self._solver_calls.zeros(
                f"{name} {lev}", (int(n_box[lev]), self.n_sh), self.work_dtype
            )
            for lev in range(self.nlevels)
        )

    def output_zeros(self) -> Any:
        """Allocate zeroed potential output array in tree target order."""
        if self._use_native_c:
            return obj_array_1d(
                [np.zeros((int(self.tree.ntargets),), dtype=self.dtype)]
            )
        _, cla = _require_pyopencl()
        return obj_array_1d(
            [
                cla.zeros(
                    self.queue,
                    (int(self.tree.ntargets),),
                    dtype=self.dtype,
                    allocator=self._mem_pool,
                )
            ]
        )

    def reorder_sources(self, source_array: FMMArray) -> FMMArray:
        """Reorder *source_array* from user order to tree source order."""
        if self._use_native_c:
            if self._user_source_ids_host is None:
                self._user_source_ids_host = np.ascontiguousarray(
                    to_host(self.queue, self.tree.user_source_ids)
                )
            arr_h = np.ascontiguousarray(
                to_host(self.queue, source_array), dtype=self.dtype
            )
            return np.ascontiguousarray(arr_h[self._user_source_ids_host])
        _, cla = _require_pyopencl()
        dev = (
            source_array.with_queue(self.queue)
            if _is_cl_array(source_array)
            else cla.to_device(
                self.queue, np.ascontiguousarray(source_array, dtype=self.dtype)
            )
        )
        return dev[self.tree.user_source_ids]

    def reorder_potentials(self, potentials: FMMArray) -> FMMArray:
        """Reorder *potentials* from tree target order to user target order."""
        if self._use_native_c:
            if self._sorted_target_ids_host is None:
                self._sorted_target_ids_host = np.ascontiguousarray(
                    to_host(self.queue, self.tree.sorted_target_ids)
                )
            if isinstance(potentials, np.ndarray) and potentials.dtype == object:
                return obj_array_1d(
                    [
                        np.ascontiguousarray(
                            to_host(self.queue, p)[self._sorted_target_ids_host]
                        )
                        for p in potentials
                    ]
                )
            return np.ascontiguousarray(
                to_host(self.queue, potentials)[self._sorted_target_ids_host]
            )
        _, cla = _require_pyopencl()
        sids = self.tree.sorted_target_ids.with_queue(self.queue)
        if isinstance(potentials, np.ndarray) and potentials.dtype == object:
            return obj_array_1d([p.with_queue(self.queue)[sids] for p in potentials])
        assert isinstance(potentials, cla.Array)
        return potentials.with_queue(self.queue)[sids]

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        """Cast reordered potentials to ``self.dtype`` (``1/(4*pi)`` is already
        applied).
        """
        if self._use_native_c:
            if isinstance(potentials, np.ndarray) and potentials.dtype == object:
                res_h = [
                    np.ascontiguousarray(to_host(self.queue, p), dtype=self.dtype)
                    for p in potentials
                ]
                return obj_array_1d(res_h) if len(res_h) > 1 else res_h[0]
            return np.ascontiguousarray(
                to_host(self.queue, potentials), dtype=self.dtype
            )
        _, cla = _require_pyopencl()
        if isinstance(potentials, np.ndarray) and potentials.dtype == object:
            res = []
            for p in potentials:
                p_dev = p.with_queue(self.queue)
                if np.dtype(p_dev.dtype) != self.dtype:
                    p_dev = p_dev.astype(self.dtype, queue=self.queue)
                res.append(p_dev)
            return obj_array_1d(res) if len(res) > 1 else res[0]
        assert isinstance(potentials, cla.Array)
        p_dev = potentials.with_queue(self.queue)
        if np.dtype(p_dev.dtype) != self.dtype:
            p_dev = p_dev.astype(self.dtype, queue=self.queue)
        return p_dev

    def prepare_driver_inputs(
        self,
        traversal: Any,
        src_weights: FMMArray,
        src_func: FMMArray,
        queue: Any,
    ) -> tuple[Any, FMMArray, FMMArray, Any]:
        """Ensure source arrays reside on ``self.queue`` (or host for Native-C)."""
        q = self.queue
        if self._use_native_c:
            sw_h = obj_array_1d(
                [
                    np.ascontiguousarray(to_host(q, s), dtype=self.dtype)
                    for s in src_weights
                ]
            )
            sf_h = obj_array_1d(
                [
                    np.ascontiguousarray(to_host(q, s), dtype=self.dtype)
                    for s in src_func
                ]
            )
            return traversal, sw_h, sf_h, q
        _, cla = _require_pyopencl()
        sw_dev = obj_array_1d(
            [
                s.with_queue(q)
                if _is_cl_array(s)
                else cla.to_device(q, np.ascontiguousarray(s, dtype=self.dtype))
                for s in src_weights
            ]
        )
        sf_dev = obj_array_1d(
            [
                s.with_queue(q)
                if _is_cl_array(s)
                else cla.to_device(q, np.ascontiguousarray(s, dtype=self.dtype))
                for s in src_func
            ]
        )
        return traversal, sw_dev, sf_dev, q

    def _get_leaf_box_gather_and_mats(
        self, lev: int, lev_boxes_host: np.ndarray
    ) -> tuple[
        pyopencl.array.Array,
        pyopencl.array.Array,
        pyopencl.array.Array,
        pyopencl.array.Array,
    ]:
        """Build cached ``(box_gidx, dst_local_ids, p2m_mat, l2p_mat)`` for *lev*."""
        return _get_leaf_box_gather_and_mats_impl(self, lev, lev_boxes_host)

    def _get_leaf_box_gather_and_mats_host(
        self, lev: int, lev_boxes_host: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return cached host ``(box_gidx, dst_ids, p2m_mat, l2p_mat)`` for *lev*."""
        if (
            lev not in self._leaf_gidx_host_cache
            or lev not in self._p2m_mat_host_cache
        ):
            self._get_leaf_box_gather_and_mats(lev, lev_boxes_host)
        gidx_h, dst_h, _ = self._leaf_gidx_host_cache[lev]
        return (
            gidx_h,
            dst_h,
            self._p2m_mat_host_cache[lev],
            self._l2p_mat_host_cache[lev],
        )

    def _get_hierarchy_plan(self, parent_level: int) -> _LevelHierarchyPlan | None:
        """Build or retrieve cached octant-butterfly plan for *parent_level*."""
        return _get_hierarchy_plan_impl(self, parent_level)

    def _get_m2l_level_plan(self, level: int) -> _LevelM2LPlan:
        """Build or retrieve cached 6-cone M2L plan for *level*."""
        return _get_m2l_level_plan_impl(self, level)

    def validate_source_fields(
        self, n_fields: int, *, list1_only: bool = False
    ) -> None:
        """Validate source-field count for scalar Laplace/Yukawa solves."""
        if not list1_only and int(n_fields) != 1:
            raise ValueError(
                "ExpM2LFarFieldEngine supports a single scalar source field "
                f"for full FMM solves, got n_fields={n_fields}"
            )

    def form_multipoles(
        self,
        level_start_source_box_nrs: BoxIndexArray,
        source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2M: form real spherical-harmonic multipoles at all source leaf levels."""
        return _form_multipoles_impl(
            self,
            level_start_source_box_nrs,
            source_boxes,
            src_weights,
        )

    def coarsen_multipoles(
        self,
        level_start_source_parent_box_nrs: BoxIndexArray,
        source_parent_boxes: BoxIndexArray,
        mpoles: list[Any],
    ) -> StageResult:
        """M2M: translate child multipoles via 8-point octant Walsh--Hadamard
        or :math:`O(p^3)` 4-diagonal Rotate--:math:`z`-Shift--Rotate."""
        return _coarsen_multipoles_impl(
            self,
            level_start_source_parent_box_nrs,
            source_parent_boxes,
            mpoles,
        )

    def eval_direct(
        self,
        target_boxes: BoxIndexArray,
        neighbor_sources_starts: BoxIndexArray,
        neighbor_sources_lists: BoxIndexArray,
        *args: Any,
    ) -> StageResult:
        """List 1: evaluate near-field via PDE-conforming or table backend."""
        return _eval_direct_impl(
            self,
            target_boxes,
            neighbor_sources_starts,
            neighbor_sources_lists,
            *args,
        )

    def _run_level_exp_m2l(
        self,
        plan_lv: _LevelM2LPlan,
        mp_lev: pyopencl.array.Array,
        loc_lev: pyopencl.array.Array,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Execute ``M2E -> E2E (6 cones) -> E2L`` on one tree level."""
        return _run_level_exp_m2l_impl(
            self,
            plan_lv,
            mp_lev,
            loc_lev,
            wait_for,
        )

    def multipole_to_local(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        mpole_exps: list[Any],
    ) -> StageResult:
        """List 2 M2L: 6-directional ``M2E -> E2E -> E2L`` across levels."""
        return _multipole_to_local_impl(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            mpole_exps,
        )

    def unequal_lists_report(self) -> UnequalListsReport:
        """Return the route of List 3 and List 4 and the memory it holds."""
        return self._unequal_lists.report()

    def _unequal_level_modes(self, kind: int, level: int) -> LevelModes:
        """Describe the expansions of *level* to :class:`UnequalLists`."""
        _ = kind  # one set of functions serves multipoles and locals
        b_l = self._root_extent * (0.5**level)
        kappa_b = self.kappa * b_l
        return LevelModes(
            key=0 if self.kappa == 0.0 else level,
            scale=1.0 / (4.0 * math.pi * b_l),
            n_modes=self.n_sh,
            modes=lambda pts: eval_singular_solid_harmonics(
                self.order, pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=kappa_b
            ),
        )

    def _unequal_node_index(self, kind: int, boxes: np.ndarray) -> np.ndarray:
        """Return the tree-order indices ``(box, node)`` of the leaves *boxes*."""
        _ = kind
        struct = self.traversal._structural_host
        starts, leaves = (
            struct["level_start_source_box_nrs"],
            struct["source_boxes"],
        )
        out = np.empty((boxes.size, self.quad_order**3), dtype=np.int32)
        levels = self.geometry.box_levels[boxes]
        for lev in np.unique(levels).tolist():
            on_level = leaves[int(starts[lev]) : int(starts[lev + 1])]
            gidx, _, _, _ = self._get_leaf_box_gather_and_mats_host(lev, on_level)
            sel = np.flatnonzero(levels == lev)
            out[sel] = gidx[np.searchsorted(on_level, boxes[sel])]
        return out

    def _stored_unequal_lists_bytes(self) -> dict[str, Any]:
        """Return the sizes of the stored route for :class:`UnequalListsReport`."""
        return _stored_unequal_lists_bytes_impl(self)

    def _build_list3_level_plan(
        self, src_lev: int, tboxes_lv: np.ndarray, info_lv: Any
    ) -> _List34LevelPlan | None:
        """Build cached 2:1 adaptive List-3 M2P canonical-offset CSR plan."""
        return _build_list3_level_plan_impl(
            self,
            src_lev,
            tboxes_lv,
            info_lv,
        )

    def eval_multipoles(
        self,
        target_boxes_by_source_level: list[Any],
        from_sep_smaller_by_level: list[Any],
        mpole_exps: list[Any],
    ) -> StageResult:
        """List 3 M2P: evaluate finer-level multipoles at coarser leaf targets."""
        return _eval_multipoles_impl(
            self,
            target_boxes_by_source_level,
            from_sep_smaller_by_level,
            mpole_exps,
        )

    def form_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """List 4 P2L: form upsampled local expansions from nearby bigger source
        boxes.
        """
        return _form_locals_impl(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            src_weights,
        )

    def refine_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: list[Any],
    ) -> StageResult:
        """L2L: translate parent local expansions downward via octant
        Walsh--Hadamard.
        """
        return _refine_locals_impl(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            local_exps,
        )

    def eval_locals(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        local_exps: list[pyopencl.array.Array],
    ) -> StageResult:
        """L2P: evaluate local expansions at leaf nodes (or fused into
        PDE-conforming).
        """
        return _eval_locals_impl(
            self,
            level_start_target_box_nrs,
            target_boxes,
            local_exps,
        )

    def solve(
        self,
        src_weights: Any,
        src_func: Any = None,
        *,
        timing_data: dict | None = None,
        memory_stats: dict | None = None,
        reorder_sources: bool = True,
        reorder_potentials: bool = True,
        list1_only: bool = False,
        exclude_list1: bool = False,
        check_finite: bool = False,
        canonical_src_weights: bool = False,
    ) -> FMMArray:
        """Execute a full volume FMM solve using Wave-9c native traversal and 6-dir
        ExpM2L.

        Zero ``boxtree.traversal``, zero :mod:`sumpy` far-field codegen, zero
        external Fortran ``fmmlib``/``fmm3d``. Reuses cached per-level 6-cone
        M2L plans and Wave-9d :math:`B_3` orbit-resident List 1 tables across
        warm solves.
        """
        return _solve_impl(
            self,
            src_weights,
            src_func,
            timing_data=timing_data,
            memory_stats=memory_stats,
            reorder_sources=reorder_sources,
            reorder_potentials=reorder_potentials,
            list1_only=list1_only,
            exclude_list1=exclude_list1,
            check_finite=check_finite,
            canonical_src_weights=canonical_src_weights,
        )

    def _solve_in_memory(
        self,
        src_weights: FMMArray,
        src_func: FMMArray,
        *,
        timing_data: dict[str, Any] | None,
        memory_stats: dict[str, Any] | None,
        reorder_sources: bool,
        reorder_potentials: bool,
        exclude_list1: bool,
        check_finite: bool,
        canonical_src_weights: bool,
    ) -> FMMArray:
        """Run the stages of :meth:`solve` in one pass."""
        return _solve_in_memory_impl(
            self,
            src_weights,
            src_func,
            timing_data=timing_data,
            memory_stats=memory_stats,
            reorder_sources=reorder_sources,
            reorder_potentials=reorder_potentials,
            exclude_list1=exclude_list1,
            check_finite=check_finite,
            canonical_src_weights=canonical_src_weights,
        )

    def p2m_particles(
        self,
        box_starts: np.ndarray,
        box_ends: np.ndarray,
        centers: np.ndarray,
        box_extents: np.ndarray | float,
        sources: np.ndarray,
        charges: np.ndarray,
        *,
        backend: KernelBackend = "auto",
        chunks: ScatteredBoxChunks | None = None,
    ) -> np.ndarray:
        """Form scattered-particle multipoles matching this engine's order and
        kernel (3D Laplace or Yukawa) via :func:`p2m_particles_exp`."""
        return p2m_particles_exp(
            box_starts,
            box_ends,
            centers,
            box_extents,
            sources,
            charges,
            self.order,
            kappa=self.kappa,
            backend=backend,
            chunks=chunks,
        )

    def l2p_particles(
        self,
        box_starts: np.ndarray,
        box_ends: np.ndarray,
        centers: np.ndarray,
        box_extents: np.ndarray | float,
        targets: np.ndarray,
        locals_arr: np.ndarray,
        *,
        backend: KernelBackend = "auto",
        chunks: ScatteredBoxChunks | None = None,
    ) -> np.ndarray:
        """Evaluate local expansions at scattered targets matching this engine's
        order and kernel (3D Laplace or Yukawa) via :func:`l2p_particles_exp`."""
        return l2p_particles_exp(
            box_starts,
            box_ends,
            centers,
            box_extents,
            targets,
            locals_arr,
            self.order,
            kappa=self.kappa,
            backend=backend,
            chunks=chunks,
        )


def make_exp_m2l_solver(
    queue: cl.CommandQueue,
    tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any,
    *,
    quad_order: int,
    near_field_table: Any = None,
    tol: float = 1e-9,
    order: int | None = None,
    precision: str = "auto",
    precision_policy: PrecisionPolicy | None = None,
    transform: str = "auto",
    use_merge_shift: bool = True,
    pde_conforming: bool | str | PDEConformingConfig | dict | None = "auto",
    traversal_mode: str = "auto",
    list4_upsampling: float | None = None,
    kernel: Any = None,
    kernel_type: str = "laplace",
    kappa: float = 0.0,
    dtype: Any = np.float64,
    kernel_extra_kwargs: dict | None = None,
    list1_extra_kwargs: dict | None = None,
    backend: str = "opencl",
    use_native_c: bool = False,
    m2m_mode: str = "auto",
    unequal_lists: str = "auto",
) -> ExpM2LFarFieldEngine:
    """Factory creating a ready-to-solve :class:`ExpM2LFarFieldEngine`.

    Without a *near_field_table* the solver has no List 1 part, whatever
    *pde_conforming* says, and a solve that does not pass ``exclude_list1=True``
    warns with ``MissingNearFieldWarning``, a :class:`RuntimeWarning`.
    """
    cfg = ExpM2LConfig(
        tol=tol,
        order=order,
        precision=precision,
        precision_policy=precision_policy,
        transform=transform,
        use_merge_shift=use_merge_shift,
        pde_conforming=pde_conforming,
        traversal_mode=traversal_mode,
        list4_upsampling=list4_upsampling,
        kernel_type=kernel_type,
        kappa=kappa,
        backend=cast(CPUBackend, backend),
        use_native_c=use_native_c,
        m2m_mode=m2m_mode,
        unequal_lists=unequal_lists,
    )
    return ExpM2LFarFieldEngine(
        queue,
        tree_or_plan,
        quad_order=quad_order,
        near_field_table=near_field_table,
        config=cfg,
        dtype=dtype,
        kernel=kernel,
        kernel_extra_kwargs=kernel_extra_kwargs,
        list1_extra_kwargs=list1_extra_kwargs,
    )
