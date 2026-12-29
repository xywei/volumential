# SPDX-License-Identifier: MIT
"""TaylorM2LFarFieldEngine public facade and solver factory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.native_c_backend import (
    CPUBackend,
)
from volumential._runtime.precision import (
    PrecisionPolicy,
)
from volumential.fmm._base import _FPNDWranglerBase
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.native_driver import (
    NativeFMMPlan,
    NativeTraversalAdapter,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
)
from volumential.fmm.taylor_m2l.basis import (
    TaylorBasisSpec,
    build_taylor_basis,
)
from volumential.fmm.taylor_m2l.engine._config import TaylorM2LConfig
from volumential.fmm.taylor_m2l.engine._far_downward import (
    _eval_batch_impl,
    _eval_locals_impl,
    _refine_locals_impl,
    _run_l2l_general_host_impl,
    _run_l2l_real_array_impl,
    _solve_batch_impl,
    _solve_impl,
    _solve_in_memory_impl,
)
from volumential.fmm.taylor_m2l.engine._far_m2l_bessel import (
    _run_level_bessel_exp_m2l_impl,
)
from volumential.fmm.taylor_m2l.engine._far_m2l_dispatch import (
    _multipole_to_local_impl,
    _run_level_svd_m2l_impl,
)
from volumential.fmm.taylor_m2l.engine._far_m2l_monomial import (
    _run_level_monomial_exp_m2l_impl,
)
from volumential.fmm.taylor_m2l.engine._far_setup import (
    _get_hierarchy_plan_impl,
    _get_leaf_box_gather_and_mats_impl,
    _get_m2l_level_plan_impl,
    _init_far_field_engine_impl,
)
from volumential.fmm.taylor_m2l.engine._far_unequal import (
    _build_canonical_box_gidx_impl,
    _build_list3_level_plan_impl,
    _build_list4_device_plan_impl,
    _eval_multipoles_impl,
    _eval_taylor_m2p_kernel_mat_impl,
    _eval_taylor_p2l_kernel_mat_impl,
    _form_locals_impl,
)
from volumential.fmm.taylor_m2l.engine._far_upward import (
    _coarsen_multipoles_impl,
    _eval_direct_impl,
    _form_multipoles_impl,
    _run_m2m_general_host_impl,
    _run_m2m_real_array_impl,
)
from volumential.fmm.taylor_m2l.engine._schedules import (
    _engine_to_host as to_host,
    _is_cl_array,
    _LevelExpansionList,
    _require_pyopencl,
    _SplitComplexLevel,
)
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBasisSpec,
    build_legendre_basis,
)
from volumential.fmm.taylor_m2l.operators import (
    compute_m2l_memory_metrics,
)
from volumential.fmm.taylor_m2l.plans import (
    LevelHierarchyPlan,
    LevelM2LPlan,
    List4DevicePlan,
    List34LevelPlan,
)
from volumential.fmm.taylor_m2l.recurrence_basis import (
    RecurrenceBasisSpec,
    build_recurrence_basis,
)
from volumential.fmm.taylor_m2l.rsr_m2m import (
    SO3BasisSpec,
    build_so3_basis,
)
from volumential.fmm.unequal_lists import (
    LevelModes,
    UnequalListsReport,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class TaylorM2LFarFieldEngine(_FPNDWranglerBase):
    """Wave-11 Symbolic Cartesian Taylor 6-Cone Volume FMM Engine.

    Combines universal PDE-compressed Cartesian Taylor expansions (Laplace,
    Yukawa, Helmholtz, Biharmonic, Stokeslet, Elasticity, and arbitrary
    symbolic :mod:`sumpy` kernels) with:

    1. 8x-reduced :math:`B_3` Walsh--Hadamard octant butterfly ``M2M``/``L2L``,
    2. Exact degree-block Cartesian axis swaps (:math:`\\pm z \\leftrightarrow \\pm
       y, \\pm x`),
    3. Two pluggable :math:`O(p^2)` 6-cone M2L engines sharing one checked Loopty
       runtime: flagship register-resident ``m2l_mode="monomial_exp"`` (zero
       special functions, separable 5-scalar shifts, symbolic Biharmonic
       :math:`-\\partial_\\lambda` lifting) and universal ``m2l_mode="svd"``
       (cached 32-quadrant parity-blocked SVD for every symbolic kernel).
    """


    def __init__(
        self,
        queue: cl.CommandQueue,
        tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any,
        *,
        quad_order: int,
        near_field_table: Any = None,
        config: TaylorM2LConfig | None = None,
        dtype: Any = np.float64,
        kernel: Any = None,
        kernel_extra_kwargs: dict | None = None,
        list1_extra_kwargs: dict | None = None,
    ) -> None:
        """Initialize the Wave-11 Cartesian Taylor 6-cone FMM engine on *queue*."""
        _init_far_field_engine_impl(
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

    def order_for_level(self, level: int) -> int:
        """Return the expansion order :math:`p(L)` assigned to tree *level*."""
        return int(self._order_by_level[int(level)])

    def n_modes_for_level(self, level: int) -> int:
        """Return the compressed PDE-conforming mode count at tree *level*."""
        return int(self._n_modes_by_level[int(level)])

    def basis_for_level(
        self, level: int
    ) -> TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec:
        """Return canonical monomial, orthonormal Legendre, :math:`SO(3)`, or
        Wave-14d recurrence target basis for *level*."""
        lv = int(level)
        b_l = self._root_extent * (0.5**lv)
        ord_lv = self._order_by_level[lv]
        if self._use_so3_basis:
            return build_so3_basis(
                ord_lv,
                kind=self.parsed_kernel.kind,
                param_b=self.parsed_kernel.param_at_extent(b_l),
            )
        if self.basis_kind == "recurrence":
            if self._custom_pde_terms_phys is not None:
                return build_recurrence_basis(
                    ord_lv,
                    pde_terms=self._custom_pde_terms_phys,
                    box_extent=b_l,
                    dim=self.dim,
                )
            return build_recurrence_basis(
                ord_lv,
                pde_kind=self.parsed_kernel.kind,
                param_b=self.parsed_kernel.param_at_extent(b_l),
                box_extent=b_l,
                dim=self.dim,
            )
        if self.basis_kind == "legendre":
            if self._custom_pde_terms_phys is not None:
                return build_legendre_basis(
                    ord_lv,
                    pde_terms=self._custom_pde_terms_phys,
                    box_extent=b_l,
                    dim=self.dim,
                )
            return build_legendre_basis(
                ord_lv,
                pde_order=self.parsed_kernel.pde_order,
                sigma_b=self.parsed_kernel.sigma_at_extent(b_l),
                dim=self.dim,
            )
        return build_taylor_basis(
            ord_lv,
            pde_order=self.parsed_kernel.pde_order,
            sigma_b=self.parsed_kernel.sigma_at_extent(b_l),
            dim=self.dim,
        )

    def source_basis_for_level(
        self, level: int
    ) -> TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec:
        """Return multipole/source basis for *level* (formal adjoint
        :math:`\\ker(\\mathcal{L}^*)` for non-self-adjoint PDEs, otherwise
        identical to :meth:`basis_for_level`)."""
        if self._custom_pde_terms_adj_phys is not None:
            lv = int(level)
            b_l = self._root_extent * (0.5**lv)
            ord_lv = self._order_by_level[lv]
            if self.basis_kind == "recurrence":
                return build_recurrence_basis(
                    ord_lv,
                    pde_terms=self._custom_pde_terms_adj_phys,
                    box_extent=b_l,
                    dim=self.dim,
                )
            return build_legendre_basis(
                ord_lv,
                pde_terms=self._custom_pde_terms_adj_phys,
                box_extent=b_l,
                dim=self.dim,
            )
        return self.basis_for_level(level)

    def memory_metrics(self) -> dict[str, Any]:
        """Return exact table-bytes-per-box and FLOP-to-byte telemetry."""
        avg_c = {1: 3.0, 2: 27.0, 3: 189.0}[self.dim]
        if self.m2l_mode == "monomial_exp" and self._ref_bessel_ops is not None:
            bops = self._ref_bessel_ops.ops
            dt_b = int(self.work_dtype.itemsize)
            mc_axes = bops.rule.mode_counts_by_axis
            avg_se = bops.rule.avg_mode_count
            sep_shift_bytes = int(sum(mc_axes) * 18 * dt_b)
            total_table_bytes = (
                round(bops.table_bytes_f64 * (float(dt_b) / 8.0)) + sep_shift_bytes
            )
            e2e_stream_bytes = float(avg_c * avg_se * 2 * dt_b + sep_shift_bytes)
            e2e_flops = float(avg_c * avg_se * 12.0)
            return {
                "m2l_mode": "bessel_exp",
                "m2m_mode": self.m2m_mode,
                "basis": self.basis_kind,
                "use_lz_decoupling": bool(bops.use_lz_decoupling),
                "dim": int(bops.dim),
                "order": int(self.order),
                "order_by_level": list(self._order_by_level),
                "n_modes": int(self.n_modes),
                "mode_counts_by_axis": mc_axes,
                "avg_mode_count": round(avg_se, 2),
                "table_bytes_total": total_table_bytes,
                "separable_shift_table_bytes": sep_shift_bytes,
                "e2e_flops_per_box": round(e2e_flops, 1),
                "e2e_stream_bytes_per_box": round(e2e_stream_bytes, 1),
                "e2e_flop_per_byte": round(
                    e2e_flops / max(e2e_stream_bytes, 1.0), 3
                ),
            }
        lift_bytes = (
            self._ref_mono_ops.lifting_ops.table_bytes_f64
            if (
                self._ref_mono_ops is not None
                and self._ref_mono_ops.lifting_ops is not None
            )
            else 0
        )
        res = compute_m2l_memory_metrics(
            m2l_mode=self.m2l_mode,
            order=self.order,
            n_modes=self.n_modes,
            avg_cousins=avg_c,
            dtype_bytes=int(self.work_dtype.itemsize),
            monomial_ops=(
                self._ref_mono_ops.ops if self._ref_mono_ops is not None else None
            ),
            svd_ops=(
                self._ref_svd_ops.ops if self._ref_svd_ops is not None else None
            ),
            is_complex=self.is_complex,
            lifting_extra_bytes=lift_bytes,
        )
        res["basis"] = self.basis_kind
        res["m2m_mode"] = self.m2m_mode
        res["order_by_level"] = list(self._order_by_level)
        return res

    def multipole_expansion_zeros(self) -> _LevelExpansionList:
        """Allocate per-level zeroed PDE-compressed multipole arrays."""
        out = _LevelExpansionList()
        if self._use_native_c:
            for lev in range(self.nlevels):
                n_lev = int(
                    self._level_start_box_nrs[lev + 1]
                    - self._level_start_box_nrs[lev]
                )
                nm_lv = self.n_modes_for_level(lev)
                if self.is_complex:
                    out.append(
                        _SplitComplexLevel(
                            cast(
                                Any,
                                np.zeros((n_lev, nm_lv), dtype=self.work_dtype),
                            ),
                            cast(
                                Any,
                                np.zeros((n_lev, nm_lv), dtype=self.work_dtype),
                            ),
                        )
                    )
                else:
                    out.append(np.zeros((n_lev, nm_lv), dtype=self.work_dtype))
            return out
        _, cla = _require_pyopencl()
        for lev in range(self.nlevels):
            n_lev = int(
                self._level_start_box_nrs[lev + 1] - self._level_start_box_nrs[lev]
            )
            nm_lv = self.n_modes_for_level(lev)
            if self.is_complex:
                out.append(
                    _SplitComplexLevel(
                        cla.zeros(
                            self.queue,
                            (n_lev, nm_lv),
                            dtype=self.work_dtype,
                            allocator=self._mem_pool,
                        ),
                        cla.zeros(
                            self.queue,
                            (n_lev, nm_lv),
                            dtype=self.work_dtype,
                            allocator=self._mem_pool,
                        ),
                    )
                )
            else:
                out.append(
                    cla.zeros(
                        self.queue,
                        (n_lev, nm_lv),
                        dtype=self.work_dtype,
                        allocator=self._mem_pool,
                    )
                )
        return out

    def local_expansion_zeros(self) -> _LevelExpansionList:
        """Allocate per-level zeroed Cartesian Taylor local arrays."""
        return self.multipole_expansion_zeros()

    def _stage_level_zeros(self, name: str) -> _LevelExpansionList:
        """Return zeroed level arrays for a native-C stage.

        In :meth:`solve` they are the kept ones of this *name*.
        """

        def level_zeros(part: str, lev: int) -> Any:
            starts = self._level_start_box_nrs
            shape = (int(starts[lev + 1] - starts[lev]), self.n_modes_for_level(lev))
            return self._solver_calls.zeros(
                f"{name} {part} {lev}", shape, self.work_dtype
            )

        levels = range(self.nlevels)
        if self.is_complex:
            return _LevelExpansionList(
                _SplitComplexLevel(level_zeros("re", lev), level_zeros("im", lev))
                for lev in levels
            )
        return _LevelExpansionList(level_zeros("re", lev) for lev in levels)

    def _run_native_c_stage(
        self, name: str, level: int, driver: Any, *args: Any, **kwargs: Any
    ) -> None:
        """Run a native-C stage driver, with bound calls on the kept arrays."""
        self._solver_calls.run((name, level), driver, *args, **kwargs)

    def _pot_zeros(self, name: str) -> np.ndarray:
        """Return a zeroed potential for a native-C stage, kept in a solve."""
        n = int(self.tree.ntargets)
        return self._solver_calls.zeros(f"pot {name}", (n,), self.work_dtype)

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
        """Cast reordered potentials to ``self.dtype``."""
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

    def validate_source_fields(
        self, n_fields: int, *, list1_only: bool = False
    ) -> None:
        """Validate scalar source-field count."""
        if not list1_only and int(n_fields) != 1:
            raise ValueError(
                f"TaylorM2LFarFieldEngine supports a single scalar source "
                f"field, got {n_fields}"
            )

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

    def _leaf_mat_transposed(
        self, name: str, lev: int, mat: np.ndarray
    ) -> np.ndarray:
        """Return the transpose of a leaf matrix of level *lev*, made once."""
        held, mat_t = self._leaf_mat_t_cache.get((name, lev), (None, None))
        if held is not mat or mat_t is None:
            mat_t = np.ascontiguousarray(mat.T)
            self._leaf_mat_t_cache[name, lev] = mat, mat_t
        return mat_t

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

    def _get_hierarchy_plan(self, parent_level: int) -> LevelHierarchyPlan | None:
        """Build or retrieve cached :math:`2^d` orthant-butterfly M2M/L2L plan."""
        return _get_hierarchy_plan_impl(self, parent_level)

    def _get_m2l_level_plan(self, level: int) -> LevelM2LPlan:
        """Build or retrieve cached :math:`2d`-cone M2L plan for *level*."""
        return _get_m2l_level_plan_impl(self, level)

    def _split_real_imag_dev(
        self, arr: pyopencl.array.Array
    ) -> tuple[pyopencl.array.Array, pyopencl.array.Array | None]:
        """Return ``(re_dev, im_dev)`` cast to ``self.work_dtype``."""
        if not self.is_complex:
            if np.dtype(arr.dtype) != self.work_dtype:
                arr = arr.astype(self.work_dtype, queue=self.queue)
            return arr, None
        _, cla = _require_pyopencl()
        h = np.asarray(to_host(self.queue, arr))
        re_d = cla.to_device(
            self.queue,
            np.ascontiguousarray(np.real(h), dtype=self.work_dtype),
            allocator=self._mem_pool,
        )
        im_d = cla.to_device(
            self.queue,
            np.ascontiguousarray(np.imag(h), dtype=self.work_dtype),
            allocator=self._mem_pool,
        )
        return re_d, im_d

    def _split_real_imag_host(
        self, arr: Any
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return host ``(re, im)`` arrays cast to ``self.work_dtype``.

        In a solve they are kept arrays, so there is one *arr* at a time.
        """
        h = np.asarray(to_host(self.queue, arr))
        hold = self._solver_calls.hold
        if not self.is_complex:
            return hold("weights re", h, self.work_dtype), None
        return (
            hold("weights re", np.real(h), self.work_dtype),
            hold("weights im", np.imag(h), self.work_dtype),
        )

    def form_multipoles(
        self,
        level_start_source_box_nrs: BoxIndexArray,
        source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2M: form PDE-compressed Cartesian Taylor multipoles at all source
        leaves."""
        return _form_multipoles_impl(
            self,
            level_start_source_box_nrs,
            source_boxes,
            src_weights,
        )

    def _run_m2m_general_host(
        self,
        hplan: LevelHierarchyPlan,
        mp_child: np.ndarray,
        mp_parent: np.ndarray,
    ) -> None:
        """Apply exact per-orthant general M2M on host arrays when mixed
        derivatives or convection break :math:`B_d` orthant parity."""
        return _run_m2m_general_host_impl(self, hplan, mp_child, mp_parent)

    def _run_m2m_real_array(
        self,
        hplan: LevelHierarchyPlan,
        mp_child: pyopencl.array.Array,
        mp_parent: pyopencl.array.Array,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Apply 8x octant Walsh--Hadamard (or general per-orthant / RSR) M2M to
        one real array pair."""
        return _run_m2m_real_array_impl(self, hplan, mp_child, mp_parent, wait_for)

    def coarsen_multipoles(
        self,
        level_start_source_parent_box_nrs: BoxIndexArray,
        source_parent_boxes: BoxIndexArray,
        mpoles: Any,
    ) -> StageResult:
        """M2M: translate child multipoles upward via 8x octant Walsh--Hadamard
        butterfly.
        """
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
        """List 1: evaluate near-field via Wave-9d PDE-conforming or table
        backend."""
        return _eval_direct_impl(
            self,
            target_boxes,
            neighbor_sources_starts,
            neighbor_sources_lists,
            *args,
        )

    def _run_level_monomial_exp_m2l(
        self,
        plan_lv: LevelM2LPlan,
        mp_lev: pyopencl.array.Array,
        loc_lev: pyopencl.array.Array,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Execute flagship register-resident ``monomial_exp`` 6-cone M2L."""
        return _run_level_monomial_exp_m2l_impl(
            self,
            plan_lv,
            mp_lev,
            loc_lev,
            wait_for,
        )

    def _run_level_bessel_exp_m2l(
        self,
        plan_lv: LevelM2LPlan,
        mp_lev: pyopencl.array.Array,
        loc_lev: pyopencl.array.Array,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Execute orthonormal Legendre Spherical Bessel :math:`2d`-cone M2L."""
        return _run_level_bessel_exp_m2l_impl(
            self,
            plan_lv,
            mp_lev,
            loc_lev,
            wait_for,
        )

    def _run_level_svd_m2l(
        self,
        plan_lv: LevelM2LPlan,
        mp_lev: Any,
        loc_lev: Any,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Execute universal 6-cone SVD M2L (real or split-complex Helmholtz)."""
        return _run_level_svd_m2l_impl(self, plan_lv, mp_lev, loc_lev, wait_for)

    def multipole_to_local(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        mpole_exps: Any,
    ) -> StageResult:
        """List 2 M2L: 6-cone ``monomial_exp`` or ``svd`` across all active
        levels."""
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
        pk = self.parsed_kernel
        b_l = self._root_extent * (0.5**level)
        # A homogeneous kernel has the matrices of the unit box on every level.
        extent = 1.0 if pk.is_homogeneous else b_l
        shared = pk.is_homogeneous and not self._has_varying_orders
        lev_b = 0 if shared else level
        if kind == 3:
            shared = shared and self._custom_pde_terms_adj_phys is None
            bas = self.source_basis_for_level(lev_b if shared else level)

            def modes(pts: np.ndarray) -> np.ndarray:
                return self._eval_taylor_m2p_kernel_mat(bas, pts, extent)
        else:
            bas = self.basis_for_level(lev_b)

            def modes(pts: np.ndarray) -> np.ndarray:
                return self._eval_taylor_p2l_kernel_mat(bas, pts, extent).T

        return LevelModes(
            key=0 if shared else level,
            scale=float(pk.extent_scale(b_l)) if pk.is_homogeneous else 1.0,
            n_modes=int(bas.n_modes),
            modes=modes,
        )

    def _unequal_node_index(self, kind: int, boxes: np.ndarray) -> np.ndarray:
        """Return the tree-order indices ``(box, node)`` of the leaves *boxes*."""
        return self._build_canonical_box_gidx(boxes, is_source=kind == 4)

    def _stored_unequal_lists_bytes(self) -> dict[str, Any]:
        """Return the sizes of the stored route for :class:`UnequalListsReport`."""
        l3 = list(self._list3_plan_cache.values())
        l4 = [p for p in self._list4_plan_cache.values() if p is not None]
        plans = [*l3, *(lp for p in l4 for _, lp in p.level_plans)]
        mats: dict[int, int] = {}
        idx = 0
        for p in plans:
            host = getattr(p, "_native_c_host", None)
            arrays = [p.case_mats_t_re_dev, p.case_mats_t_im_dev]
            index = [p.dst_idx_dev, p.box_gidx_dev]
            rows = [p.pair_sbox_rows, p.pair_case_rows, p.pair_scale_rows]
            if host is not None:
                arrays += [host.case_mats_t_re, host.case_mats_t_im]
                index += [host.dst_idx, host.box_gidx]
                rows += [host.pair_sbox_rows, host.pair_case_rows]
                rows += [host.pair_scale_rows]
            mats.update({id(a): int(a.nbytes) for a in arrays if a is not None})
            idx += sum(int(a.nbytes) for a in index if a is not None)
            idx += sum(int(r.values.nbytes) for r in rows)
        idx += sum(int(p.src_gidx_dev.nbytes) for p in l4)
        return {
            "n_pairs": (
                sum(int(p.n_pairs) for p in l3),
                sum(int(lp.n_pairs) for p in l4 for _, lp in p.level_plans),
            ),
            "n_matrices": (
                sum(int(p.case_mats_t_re_dev.shape[0]) for p in l3),
                sum(int(p.n_cases) for p in l4),
            ),
            "matrix_bytes": sum(mats.values()),
            "index_bytes": idx,
            "work_bytes": 0,
        }

    def _eval_taylor_m2p_kernel_mat(
        self,
        basis: (
            TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec
        ),
        w_pts: np.ndarray,
        box_extent: float,
    ) -> np.ndarray:
        """Build exact M2P matrix ``(N_pts, n_modes)`` from *basis* multipoles to
        *w_pts*.
        """
        return _eval_taylor_m2p_kernel_mat_impl(self, basis, w_pts, box_extent)

    def _eval_taylor_p2l_kernel_mat(
        self,
        basis: (
            TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec
        ),
        w_pts: np.ndarray,
        box_extent: float,
    ) -> np.ndarray:
        """Build exact P2L matrix ``(n_modes, N_pts)`` from *w_pts* sources to
        *basis* local.
        """
        return _eval_taylor_p2l_kernel_mat_impl(self, basis, w_pts, box_extent)

    def _build_canonical_box_gidx(
        self, box_ids_host: np.ndarray, *, is_source: bool
    ) -> np.ndarray:
        """Build canonical ``(n_boxes, q^d)`` GL gather/scatter index table."""
        return _build_canonical_box_gidx_impl(
            self,
            box_ids_host,
            is_source=is_source,
        )

    def _build_list3_level_plan(
        self, src_lev: int, tboxes_lv: np.ndarray, info_lv: Any
    ) -> List34LevelPlan | None:
        """Build cached 2:1 adaptive List-3 M2P canonical-offset CSR plan."""
        return _build_list3_level_plan_impl(self, src_lev, tboxes_lv, info_lv)

    def eval_multipoles(
        self,
        target_boxes_by_source_level: Any,
        from_sep_smaller_by_crit: Any,
        mpole_exps: Any,
    ) -> StageResult:
        """List 3 M2P: evaluate coarse multipoles at fine target leaves on
        device."""
        return _eval_multipoles_impl(
            self,
            target_boxes_by_source_level,
            from_sep_smaller_by_crit,
            mpole_exps,
        )

    def _build_list4_device_plan(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
    ) -> List4DevicePlan | None:
        """Build cached device-CSR plan for 2:1 adaptive List-4 P2L."""
        return _build_list4_device_plan_impl(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
        )

    def form_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """List 4 P2L: form coarse local expansions via cached device-CSR plan."""
        return _form_locals_impl(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            src_weights,
        )

    def _run_l2l_general_host(
        self,
        hplan: LevelHierarchyPlan,
        loc_parent: np.ndarray,
        loc_child: np.ndarray,
    ) -> None:
        """Apply exact per-orthant general L2L on host arrays when mixed
        derivatives or convection break :math:`B_d` orthant parity."""
        return _run_l2l_general_host_impl(self, hplan, loc_parent, loc_child)

    def _run_l2l_real_array(
        self,
        hplan: LevelHierarchyPlan,
        loc_parent: pyopencl.array.Array,
        loc_child: pyopencl.array.Array,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Apply 8x octant Walsh--Hadamard (or general per-orthant / RSR) L2L to
        one real array pair."""
        return _run_l2l_real_array_impl(self, hplan, loc_parent, loc_child, wait_for)

    def refine_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: Any,
    ) -> StageResult:
        """L2L: propagate parent local expansions downward via 8x Walsh--Hadamard
        butterfly.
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
        local_exps: Any,
    ) -> StageResult:
        """L2P: evaluate Cartesian Taylor local expansions at all target leaves."""
        return _eval_locals_impl(
            self,
            level_start_target_box_nrs,
            target_boxes,
            local_exps,
        )

    def solve(
        self,
        src_weights: FMMArray,
        src_func: FMMArray,
        *,
        timing_data: dict[str, Any] | None = None,
        memory_stats: dict[str, Any] | None = None,
        reorder_sources: bool = True,
        reorder_potentials: bool = True,
        list1_only: bool = False,
        exclude_list1: bool = False,
        check_finite: bool = False,
        canonical_src_weights: bool = False,
    ) -> FMMArray:
        """Evaluate the 3D volume potential via Wave-9c native traversal + Wave-11
        Taylor M2L.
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

    def solve_batch(
        self,
        src_weights_batch: Any,
        src_func_batch: Any,
        *,
        rhs_axis: int = 0,
        timing_data: dict[str, Any] | None = None,
        reorder_sources: bool = True,
        reorder_potentials: bool = True,
        list1_only: bool = False,
        exclude_list1: bool = False,
        max_k_chunk: int | None = None,
    ) -> np.ndarray:
        """Evaluate ``K`` simultaneous RHS densities reusing M2L & List-1 tables.

        On ``backend="loopty-c"``, executes the dedicated batched AVX-512
        Native-C pipeline with trailing unit-stride batch axis ``(..., K)``
        and zero OpenCL launches. On ``backend="opencl"``, falls back cleanly
        to per-RHS :meth:`solve` calls.

        Parameters
        ----------
        src_weights_batch:
            Weighted source densities of shape ``(K, n_pts)`` (``rhs_axis=0``)
            or ``(n_pts, K)`` (``rhs_axis=-1``).
        src_func_batch:
            Unweighted source densities matching *src_weights_batch*.
        rhs_axis:
            Batch axis (``0`` for ``(K, n_pts)`` or ``-1`` for ``(n_pts, K)``).
        timing_data:
            Optional dictionary populated with stage timings in seconds.
        reorder_sources:
            Whether inputs are in user source order.
        reorder_potentials:
            Whether to reorder output potentials back to user target order.
        list1_only:
            If ``True``, evaluate only the List-1 near-field interaction.
        exclude_list1:
            If ``True``, evaluate only the far-field interaction.
        max_k_chunk:
            Optional cap on simultaneous RHS columns per Native-C pass.

        Returns
        -------
        numpy.ndarray
            Potentials matching the input batch shape and ``self.dtype``.
        """
        return _solve_batch_impl(
            self,
            src_weights_batch,
            src_func_batch,
            rhs_axis=rhs_axis,
            timing_data=timing_data,
            reorder_sources=reorder_sources,
            reorder_potentials=reorder_potentials,
            list1_only=list1_only,
            exclude_list1=exclude_list1,
            max_k_chunk=max_k_chunk,
        )

    def eval_batch(
        self,
        src_weights_batch: Any,
        src_func_batch: Any,
        *,
        rhs_axis: int = 0,
        timing_data: dict[str, Any] | None = None,
        reorder_sources: bool = True,
        reorder_potentials: bool = True,
        list1_only: bool = False,
        exclude_list1: bool = False,
        max_k_chunk: int | None = None,
    ) -> np.ndarray:
        """Alias for :meth:`solve_batch`."""
        return _eval_batch_impl(
            self,
            src_weights_batch,
            src_func_batch,
            rhs_axis=rhs_axis,
            timing_data=timing_data,
            reorder_sources=reorder_sources,
            reorder_potentials=reorder_potentials,
            list1_only=list1_only,
            exclude_list1=exclude_list1,
            max_k_chunk=max_k_chunk,
        )


def make_taylor_m2l_solver(
    queue: cl.CommandQueue,
    tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any,
    *,
    quad_order: int,
    near_field_table: Any = None,
    tol: float = 1e-9,
    order: int | None = None,
    m2l_mode: str = "auto",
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
    helmholtz_k: float = 0.0,
    dtype: Any = np.float64,
    kernel_extra_kwargs: dict | None = None,
    list1_extra_kwargs: dict | None = None,
    backend: str = "opencl",
    use_native_c: bool = False,
    basis: str = "auto",
    order_by_level: dict | Sequence[int] | Literal["auto"] | None = None,
    pde_terms: dict | None = None,
    pde_expr: Any = None,
    pde_diff_vars: Sequence[Any] | None = None,
    pde_params: dict | None = None,
    m2m_mode: str = "auto",
    unequal_lists: str = "auto",
) -> TaylorM2LFarFieldEngine:
    """Factory creating a ready-to-solve :class:`TaylorM2LFarFieldEngine`.

    Without a *near_field_table* the solver has no List 1 part, whatever
    *pde_conforming* says, and a solve that does not pass ``exclude_list1=True``
    warns with ``MissingNearFieldWarning``, a :class:`RuntimeWarning`.
    """
    cfg = TaylorM2LConfig(
        tol=tol,
        order=order,
        m2l_mode=m2l_mode,
        precision=precision,
        precision_policy=precision_policy,
        transform=transform,
        use_merge_shift=use_merge_shift,
        pde_conforming=pde_conforming,
        traversal_mode=traversal_mode,
        list4_upsampling=list4_upsampling,
        kernel_type=kernel_type,
        kappa=kappa,
        helmholtz_k=helmholtz_k,
        backend=cast(CPUBackend, backend),
        use_native_c=use_native_c,
        basis=basis,
        order_by_level=order_by_level,
        pde_terms=pde_terms,
        pde_expr=pde_expr,
        pde_diff_vars=pde_diff_vars,
        pde_params=pde_params,
        m2m_mode=m2m_mode,
        unequal_lists=unequal_lists,
    )
    return TaylorM2LFarFieldEngine(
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
