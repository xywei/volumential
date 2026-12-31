# SPDX-License-Identifier: MIT
"""TaylorM2LFarFieldEngine public facade and solver factory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.native_c_backend import CPUBackend
from volumential._runtime.precision import PrecisionPolicy
from volumential.fmm._base import _FPNDWranglerBase
from volumential.fmm.driver import FMMArray
from volumential.fmm.native_driver import NativeFMMPlan, NativeTraversalAdapter
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.taylor_m2l.basis import TaylorBasisSpec, build_taylor_basis
from volumential.fmm.taylor_m2l.engine import (
    _far_downward as _fd,
    _far_m2l_bessel as _fmb,
    _far_m2l_dispatch as _fmd,
    _far_m2l_monomial as _fmm,
    _far_setup as _fs,
    _far_unequal as _fun,
    _far_upward as _fu,
)
from volumential.fmm.taylor_m2l.engine._config import TaylorM2LConfig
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
from volumential.fmm.taylor_m2l.operators import compute_m2l_memory_metrics
from volumential.fmm.taylor_m2l.recurrence_basis import (
    RecurrenceBasisSpec,
    build_recurrence_basis,
)
from volumential.fmm.taylor_m2l.rsr_m2m import SO3BasisSpec, build_so3_basis
from volumential.fmm.unequal_lists import LevelModes, UnequalListsReport


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class TaylorM2LFarFieldEngine(_FPNDWranglerBase):
    """Wave-11 Symbolic Cartesian Taylor 6-Cone Volume FMM Engine."""

    if TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            """Dynamic attributes initialized by ``_init_far_field_engine_impl``."""
            ...

    def __init__(
        self, queue: cl.CommandQueue,
        tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any, *,
        quad_order: int, near_field_table: Any = None,
        config: TaylorM2LConfig | None = None, dtype: Any = np.float64,
        kernel: Any = None, kernel_extra_kwargs: dict | None = None,
        list1_extra_kwargs: dict | None = None,
    ) -> None:
        _fs._init_far_field_engine_impl(
            self, queue, tree_or_plan, quad_order=quad_order,
            near_field_table=near_field_table, config=config, dtype=dtype,
            kernel=kernel, kernel_extra_kwargs=kernel_extra_kwargs,
            list1_extra_kwargs=list1_extra_kwargs,
        )

    _get_leaf_box_gather_and_mats = _fs._get_leaf_box_gather_and_mats_impl
    _get_hierarchy_plan = _fs._get_hierarchy_plan_impl
    _get_m2l_level_plan = _fs._get_m2l_level_plan_impl
    form_multipoles = _fu._form_multipoles_impl
    _run_m2m_general_host = _fu._run_m2m_general_host_impl
    _run_m2m_real_array = _fu._run_m2m_real_array_impl
    coarsen_multipoles = _fu._coarsen_multipoles_impl
    eval_direct = _fu._eval_direct_impl
    _run_level_monomial_exp_m2l = _fmm._run_level_monomial_exp_m2l_impl
    _run_level_bessel_exp_m2l = _fmb._run_level_bessel_exp_m2l_impl
    _run_level_svd_m2l = _fmd._run_level_svd_m2l_impl
    multipole_to_local = _fmd._multipole_to_local_impl
    _eval_taylor_m2p_kernel_mat = _fun._eval_taylor_m2p_kernel_mat_impl
    _eval_taylor_p2l_kernel_mat = _fun._eval_taylor_p2l_kernel_mat_impl
    _build_canonical_box_gidx = _fun._build_canonical_box_gidx_impl
    _ensure_nc_l3_inputs = _fun._ensure_nc_l3_inputs_impl
    _ensure_nc_l4_inputs = _fun._ensure_nc_l4_inputs_impl
    _build_list3_level_plan = _fun._build_list3_level_plan_impl
    eval_multipoles = _fun._eval_multipoles_impl  # type: ignore[assignment]
    _build_list4_device_plan = _fun._build_list4_device_plan_impl
    form_locals = _fun._form_locals_impl
    _run_l2l_general_host = _fd._run_l2l_general_host_impl
    _run_l2l_real_array = _fd._run_l2l_real_array_impl
    refine_locals = _fd._refine_locals_impl
    eval_locals = _fd._eval_locals_impl
    solve = _fd._solve_impl
    _solve_in_memory = _fd._solve_in_memory_impl
    solve_batch = _fd._solve_batch_impl
    eval_batch = _fd._eval_batch_impl

    def order_for_level(self, level: int) -> int:
        """Return the expansion order :math:`p(L)` assigned to tree *level*."""
        return int(self._order_by_level[int(level)])

    def n_modes_for_level(self, level: int) -> int:
        """Return the compressed PDE-conforming mode count at tree *level*."""
        return int(self._n_modes_by_level[int(level)])

    def basis_for_level(
        self, level: int
    ) -> TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec:
        """Return canonical target polynomial basis for tree *level*."""
        lv = int(level)
        b_l, p, pk = (
            self._root_extent * (0.5**lv), self._order_by_level[lv],
            self.parsed_kernel,
        )
        if self._use_so3_basis:
            return build_so3_basis(p, kind=pk.kind, param_b=pk.param_at_extent(b_l))
        if self.basis_kind == "recurrence":
            if self._custom_pde_terms_phys is not None:
                return build_recurrence_basis(
                    p, pde_terms=self._custom_pde_terms_phys,
                    box_extent=b_l, dim=self.dim,
                )
            return build_recurrence_basis(
                p, pde_kind=pk.kind, param_b=pk.param_at_extent(b_l),
                box_extent=b_l, dim=self.dim,
            )
        if self.basis_kind == "legendre":
            if self._custom_pde_terms_phys is not None:
                return build_legendre_basis(
                    p, pde_terms=self._custom_pde_terms_phys,
                    box_extent=b_l, dim=self.dim,
                )
            return build_legendre_basis(
                p, pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_l), dim=self.dim,
            )
        return build_taylor_basis(
            p, pde_order=pk.pde_order, sigma_b=pk.sigma_at_extent(b_l), dim=self.dim
        )

    def source_basis_for_level(
        self, level: int
    ) -> TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec:
        """Return multipole/source basis for *level* (adjoint if needed)."""
        if self._custom_pde_terms_adj_phys is not None:
            lv = int(level)
            bld = (
                build_recurrence_basis if self.basis_kind == "recurrence"
                else build_legendre_basis
            )
            return bld(
                self._order_by_level[lv], pde_terms=self._custom_pde_terms_adj_phys,
                box_extent=self._root_extent * (0.5**lv), dim=self.dim,
            )
        return self.basis_for_level(level)

    def memory_metrics(self) -> dict[str, Any]:
        """Return exact table-bytes-per-box and FLOP-to-byte telemetry."""
        avg_c = {1: 3.0, 2: 27.0, 3: 189.0}[self.dim]
        if self.m2l_mode == "monomial_exp" and self._ref_bessel_ops is not None:
            bo, dt_b = self._ref_bessel_ops.ops, int(self.work_dtype.itemsize)
            mca, avg_s = bo.rule.mode_counts_by_axis, bo.rule.avg_mode_count
            sep_b = int(sum(mca) * 18 * dt_b)
            tot_b = round(bo.table_bytes_f64 * (float(dt_b) / 8.0)) + sep_b
            str_b, flp = float(avg_c * avg_s * 2 * dt_b + sep_b), float(
                avg_c * avg_s * 12.0
            )
            return {
                "m2l_mode": "bessel_exp", "m2m_mode": self.m2m_mode,
                "basis": self.basis_kind,
                "use_lz_decoupling": bool(bo.use_lz_decoupling), "dim": int(bo.dim),
                "order": int(self.order),
                "order_by_level": list(self._order_by_level),
                "n_modes": int(self.n_modes), "mode_counts_by_axis": mca,
                "avg_mode_count": round(avg_s, 2), "table_bytes_total": tot_b,
                "separable_shift_table_bytes": sep_b,
                "e2e_flops_per_box": round(flp, 1),
                "e2e_stream_bytes_per_box": round(str_b, 1),
                "e2e_flop_per_byte": round(flp / max(str_b, 1.0), 3),
            }
        lb = (
            self._ref_mono_ops.lifting_ops.table_bytes_f64
            if self._ref_mono_ops and self._ref_mono_ops.lifting_ops else 0
        )
        res = compute_m2l_memory_metrics(
            m2l_mode=self.m2l_mode, order=self.order, n_modes=self.n_modes,
            avg_cousins=avg_c, dtype_bytes=int(self.work_dtype.itemsize),
            monomial_ops=self._ref_mono_ops.ops if self._ref_mono_ops else None,
            svd_ops=self._ref_svd_ops.ops if self._ref_svd_ops else None,
            is_complex=self.is_complex, lifting_extra_bytes=lb,
        )
        res.update(
            basis=self.basis_kind, m2m_mode=self.m2m_mode,
            order_by_level=list(self._order_by_level),
        )
        return res

    def _populate_engine_memory_stats(self, memory_stats: dict[str, Any]) -> None:
        """Populate engine-specific keys into *memory_stats* after a solve."""
        memory_stats["taylor_m2l"] = self.memory_metrics()
        memory_stats["precision"] = self.precision_report.to_dict()

    def _alloc_level_exps(self, alloc_fn: Any) -> _LevelExpansionList:
        """Allocate per-level real or split-complex expansion buffers."""
        s = self._level_start_box_nrs
        out = _LevelExpansionList()
        for lv in range(self.nlevels):
            sh = (int(s[lv + 1] - s[lv]), self.n_modes_for_level(lv))
            out.append(
                _SplitComplexLevel(alloc_fn("re", lv, sh), alloc_fn("im", lv, sh))
                if self.is_complex else alloc_fn("re", lv, sh)
            )
        return out

    def multipole_expansion_zeros(self) -> _LevelExpansionList:
        """Allocate per-level zeroed PDE-compressed multipole arrays."""
        cla = None if self._use_native_c else _require_pyopencl()[1]
        return self._alloc_level_exps(
            lambda _p, _l, sh: (
                np.zeros(sh, dtype=self.work_dtype) if cla is None
                else cla.zeros(
                    self.queue, sh, dtype=self.work_dtype, allocator=self._mem_pool
                )
            )
        )

    def local_expansion_zeros(self) -> _LevelExpansionList:
        """Allocate per-level zeroed Cartesian Taylor local arrays."""
        return self.multipole_expansion_zeros()

    def _stage_level_zeros(self, name: str) -> _LevelExpansionList:
        """Return zeroed level arrays for a native-C stage."""
        return self._alloc_level_exps(
            lambda p, lv, sh: self._solver_calls.zeros(
                f"{name} {p} {lv}", sh, self.work_dtype
            )
        )

    def _run_native_c_stage(
        self, name: str, level: int, driver: Any, *args: Any, **kwargs: Any
    ) -> None:
        """Run a native-C stage driver, with bound calls on the kept arrays."""
        self._solver_calls.run((name, level), driver, *args, **kwargs)

    def _pot_zeros(self, name: str) -> np.ndarray:
        """Return a zeroed potential for a native-C stage, kept in a solve."""
        return self._solver_calls.zeros(
            f"pot {name}", (int(self.tree.ntargets),), self.work_dtype
        )

    def output_zeros(self) -> Any:
        """Allocate zeroed potential output array in tree target order."""
        n = (int(self.tree.ntargets),)
        if self._use_native_c:
            return obj_array_1d([np.zeros(n, dtype=self.dtype)])
        _, cla = _require_pyopencl()
        return obj_array_1d(
            [cla.zeros(self.queue, n, dtype=self.dtype, allocator=self._mem_pool)]
        )

    def _to_dev_arr(self, arr: Any) -> Any:
        """Ensure *arr* is a device array on ``self.queue``."""
        if _is_cl_array(arr):
            return arr.with_queue(self.queue)
        return _require_pyopencl()[1].to_device(
            self.queue, np.ascontiguousarray(arr, dtype=self.dtype)
        )

    def reorder_sources(self, source_array: FMMArray) -> FMMArray:
        """Reorder *source_array* from user order to tree source order."""
        if self._use_native_c:
            if self._user_source_ids_host is None:
                self._user_source_ids_host = np.ascontiguousarray(
                    to_host(self.queue, self.tree.user_source_ids)
                )
            ah = np.ascontiguousarray(
                to_host(self.queue, source_array), dtype=self.dtype
            )
            return np.ascontiguousarray(ah[self._user_source_ids_host])
        return self._to_dev_arr(source_array)[self.tree.user_source_ids]

    def reorder_potentials(self, potentials: FMMArray) -> FMMArray:
        """Reorder *potentials* from tree target order to user target order."""
        is_obj = isinstance(potentials, np.ndarray) and potentials.dtype == object
        if self._use_native_c:
            if self._sorted_target_ids_host is None:
                self._sorted_target_ids_host = np.ascontiguousarray(
                    to_host(self.queue, self.tree.sorted_target_ids)
                )
            idx = self._sorted_target_ids_host
            if is_obj:
                return obj_array_1d(
                    [np.ascontiguousarray(to_host(self.queue, p)[idx])
                     for p in potentials]
                )
            return np.ascontiguousarray(to_host(self.queue, potentials)[idx])
        sids = self.tree.sorted_target_ids.with_queue(self.queue)
        if is_obj:
            return obj_array_1d([p.with_queue(self.queue)[sids] for p in potentials])
        return cast(Any, potentials).with_queue(self.queue)[sids]

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        """Cast reordered potentials to ``self.dtype``."""
        is_obj = isinstance(potentials, np.ndarray) and potentials.dtype == object

        def _fin(p: Any) -> Any:
            if self._use_native_c:
                return np.ascontiguousarray(to_host(self.queue, p), dtype=self.dtype)
            pd = p.with_queue(self.queue)
            return (
                pd if np.dtype(pd.dtype) == self.dtype
                else pd.astype(self.dtype, queue=self.queue)
            )

        if is_obj:
            res = [_fin(p) for p in potentials]
            return obj_array_1d(res) if len(res) > 1 else res[0]
        return _fin(potentials)

    def prepare_driver_inputs(
        self, traversal: Any, src_weights: FMMArray, src_func: FMMArray, queue: Any
    ) -> tuple[Any, FMMArray, FMMArray, Any]:
        """Ensure source arrays reside on ``self.queue`` (or host for Native-C)."""
        q = self.queue

        def _conv(seq: Any) -> Any:
            if self._use_native_c:
                return obj_array_1d(
                    [np.ascontiguousarray(to_host(q, s), dtype=self.dtype)
                     for s in seq]
                )
            return obj_array_1d([self._to_dev_arr(s) for s in seq])

        return traversal, _conv(src_weights), _conv(src_func), q

    def validate_source_fields(
        self, n_fields: int, *, list1_only: bool = False
    ) -> None:
        """Validate scalar source-field count."""
        if not list1_only and int(n_fields) != 1:
            raise ValueError(
                f"TaylorM2LFarFieldEngine supports 1 scalar field, got {n_fields}"
            )

    def _leaf_mat_transposed(
        self, name: str, lev: int, mat: np.ndarray
    ) -> np.ndarray:
        """Return the transpose of a leaf matrix of level *lev*, made once."""
        held, mt = self._leaf_mat_t_cache.get((name, lev), (None, None))
        if held is not mat or mt is None:
            mt = np.ascontiguousarray(mat.T)
            self._leaf_mat_t_cache[name, lev] = mat, mt
        return mt

    def _get_leaf_box_gather_and_mats_host(
        self, lev: int, lev_boxes_host: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return cached host ``(box_gidx, dst_ids, p2m_mat, l2p_mat)``."""
        if (
            lev not in self._leaf_gidx_host_cache
            or lev not in self._p2m_mat_host_cache
        ):
            self._get_leaf_box_gather_and_mats(lev, lev_boxes_host)
        gh, dh, _ = self._leaf_gidx_host_cache[lev]
        return gh, dh, self._p2m_mat_host_cache[lev], self._l2p_mat_host_cache[lev]

    def _split_real_imag_dev(
        self, arr: pyopencl.array.Array
    ) -> tuple[pyopencl.array.Array, pyopencl.array.Array | None]:
        """Return ``(re_dev, im_dev)`` cast to ``self.work_dtype``."""
        dt = self.work_dtype
        if not self.is_complex:
            return (
                arr if np.dtype(arr.dtype) == dt
                else arr.astype(dt, queue=self.queue)
            ), None
        _, cla = _require_pyopencl()
        h = np.asarray(to_host(self.queue, arr))
        return (
            cla.to_device(
                self.queue, np.ascontiguousarray(np.real(h), dtype=dt),
                allocator=self._mem_pool,
            ),
            cla.to_device(
                self.queue, np.ascontiguousarray(np.imag(h), dtype=dt),
                allocator=self._mem_pool,
            ),
        )

    def _split_real_imag_host(
        self, arr: Any
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return host ``(re, im)`` arrays cast to ``self.work_dtype``."""
        h, hold = np.asarray(to_host(self.queue, arr)), self._solver_calls.hold
        if not self.is_complex:
            return hold("weights re", h, self.work_dtype), None
        return (
            hold("weights re", np.real(h), self.work_dtype),
            hold("weights im", np.imag(h), self.work_dtype),
        )

    def unequal_lists_report(self) -> UnequalListsReport:
        """Return the route of List 3 and List 4 and the memory it holds."""
        return self._unequal_lists.report()

    def _unequal_level_modes(self, kind: int, level: int) -> LevelModes:
        """Describe the expansions of *level* to :class:`UnequalLists`."""
        pk, b_l = self.parsed_kernel, self._root_extent * (0.5**level)
        ext = 1.0 if pk.is_homogeneous else b_l
        sh = pk.is_homogeneous and not self._has_varying_orders
        lb = 0 if sh else level
        if kind == 3:
            sh = sh and self._custom_pde_terms_adj_phys is None
            bas = self.source_basis_for_level(lb if sh else level)

            def _modes(pts: np.ndarray) -> np.ndarray:
                return self._eval_taylor_m2p_kernel_mat(bas, pts, ext)

        else:
            bas = self.basis_for_level(lb)

            def _modes(pts: np.ndarray) -> np.ndarray:
                return self._eval_taylor_p2l_kernel_mat(bas, pts, ext).T

        return LevelModes(
            key=0 if sh else level,
            scale=float(pk.extent_scale(b_l)) if pk.is_homogeneous else 1.0,
            n_modes=int(bas.n_modes), modes=_modes,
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
                rows += [
                    host.pair_sbox_rows, host.pair_case_rows, host.pair_scale_rows
                ]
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
            "matrix_bytes": sum(mats.values()), "index_bytes": idx, "work_bytes": 0,
        }


def make_taylor_m2l_solver(
    queue: cl.CommandQueue,
    tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any, *,
    quad_order: int, near_field_table: Any = None, tol: float = 1e-9,
    order: int | None = None, m2l_mode: str = "auto", precision: str = "auto",
    precision_policy: PrecisionPolicy | None = None, transform: str = "auto",
    use_merge_shift: bool = True,
    pde_conforming: bool | str | PDEConformingConfig | dict | None = "auto",
    traversal_mode: str = "auto", list4_upsampling: float | None = None,
    kernel: Any = None, kernel_type: str = "laplace", kappa: float = 0.0,
    helmholtz_k: float = 0.0, dtype: Any = np.float64,
    kernel_extra_kwargs: dict | None = None,
    list1_extra_kwargs: dict | None = None, backend: str = "opencl",
    use_native_c: bool = False, basis: str = "auto",
    order_by_level: dict | Sequence[int] | Literal["auto"] | None = None,
    pde_terms: dict | None = None, pde_expr: Any = None,
    pde_diff_vars: Sequence[Any] | None = None, pde_params: dict | None = None,
    m2m_mode: str = "auto", unequal_lists: str = "auto",
) -> TaylorM2LFarFieldEngine:
    """Factory creating a ready-to-solve :class:`TaylorM2LFarFieldEngine`."""
    cfg = TaylorM2LConfig(
        tol=tol, order=order, m2l_mode=m2l_mode, precision=precision,
        precision_policy=precision_policy, transform=transform,
        use_merge_shift=use_merge_shift, pde_conforming=pde_conforming,
        traversal_mode=traversal_mode, list4_upsampling=list4_upsampling,
        kernel_type=kernel_type, kappa=kappa, helmholtz_k=helmholtz_k,
        backend=cast(CPUBackend, backend), use_native_c=use_native_c, basis=basis,
        order_by_level=order_by_level, pde_terms=pde_terms, pde_expr=pde_expr,
        pde_diff_vars=pde_diff_vars, pde_params=pde_params, m2m_mode=m2m_mode,
        unequal_lists=unequal_lists,
    )
    return TaylorM2LFarFieldEngine(
        queue, tree_or_plan, quad_order=quad_order,
        near_field_table=near_field_table, config=cfg, dtype=dtype, kernel=kernel,
        kernel_extra_kwargs=kernel_extra_kwargs,
        list1_extra_kwargs=list1_extra_kwargs,
    )
