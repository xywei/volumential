# SPDX-License-Identifier: MIT
"""Initialization and level-plan construction helpers for ExpM2LFarFieldEngine."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.device import _resolve_queue, to_host
from volumential._runtime.native_c_backend import SolverCalls
from volumential.fmm.exp_m2l import (
    harmonics as _h,
    plans as _p,
    quadrature as _q,
    rsr as _r,
)
from volumential.fmm.exp_m2l.kernels import _require_pyopencl
from volumential.fmm.exp_m2l.pde_conforming import ExpM2LPDEConformingEngine
from volumential.fmm.native_driver import NativeFMMPlan, build_native_fmm_plan
from volumential.fmm.taylor_m2l.basis import parse_taylor_kernel
from volumential.fmm.taylor_m2l.engine import _far_setup as _ts
from volumential.fmm.taylor_m2l.engine._schedules import (
    _LevelExpansionList,
    _TaylorTreeIndepProxy as _ExpM2LTreeIndepProxy,
)
from volumential.fmm.unequal_lists import UnequalLists


_INIT_EMPTY = (
    "_level_ops_cache", "_m2l_plans", "_hier_plans", "_leaf_gidx_cache",
    "_leaf_gidx_host_cache", "_p2m_mat_cache", "_p2m_mat_host_cache",
    "_l2p_mat_cache", "_l2p_mat_host_cache", "_leaf_mat_t_cache",
    "_list3_plan_cache", "_list4_plan_cache", "source_extra_kwargs",
)
_INIT_NONE = (
    "_user_source_ids_host", "_sorted_target_ids_host", "_user_target_ids",
    "_nc_l3_inputs_cache", "_nc_l4_inputs_cache", "_custom_pde_terms_adj_phys",
    "_pde_accumulate_pot",
)
_INIT_FALSE = (
    "_has_varying_orders", "_nc_l3_inputs_built", "_nc_l4_inputs_built",
    "_driver_skip_empty_stage_alloc", "_last_stage_zero",
)

def _to_dev(queue: Any, arr: np.ndarray) -> Any:
    """Upload *arr* to *queue* when OpenCL is active, else return *arr*."""
    return _require_pyopencl()[1].to_device(queue, arr) if queue is not None else arr

def _init_engine_impl(
    self: Any, queue: Any, tree_or_plan: Any, *, quad_order: int,
    near_field_table: Any = None, config: _p.ExpM2LConfig | None = None,
    dtype: Any = np.float64, kernel: Any = None,
    kernel_extra_kwargs: dict | None = None, list1_extra_kwargs: dict | None = None,
) -> None:
    """Initialize the native 6-directional ExpM2L engine on *queue*."""
    self.queue = _resolve_queue(queue, tree_or_plan, None)
    self.config = _p.ExpM2LConfig() if config is None else config
    self.backend = self.config.effective_backend
    self._use_native_c = self.backend == "loopty-c"
    self._drive_on_explicit_csr, self.quad_order, self.potential_kind = (
        True, int(quad_order), 1
    )
    self.dtype, self.dim, self.n_orth, self.is_complex = np.dtype(dtype), 3, 8, False
    self._mem_pool = None
    if self.queue is not None:
        import pyopencl.tools as cl_tools

        self._mem_pool = cl_tools.MemoryPool(cl_tools.ImmediateAllocator(self.queue))
    self._solver_calls = SolverCalls(enabled=self._use_native_c)
    self._nc_scratch = self._solver_calls.scratch
    pk = parse_taylor_kernel(
        kernel=kernel, kernel_type=self.config.kernel_type,
        kappa=self.config.kappa, kernel_extra_kwargs=kernel_extra_kwargs, dim=3,
    )
    if pk.kind not in ("laplace", "yukawa"):
        raise ValueError(
            "ExpM2LFarFieldEngine supports only 3D Laplace and Yukawa "
            f"kernels, got {type(pk.kernel).__name__}"
        )
    self.parsed_kernel, self.kernel = pk, pk.kernel
    self.kernel_extra_kwargs = dict(pk.kernel_extra_kwargs)
    self.kernel_type, self.kappa = pk.kind, float(pk.param)
    self.tree_indep = _ExpM2LTreeIndepProxy([self.kernel])
    self.native_plan = (
        tree_or_plan if isinstance(tree_or_plan, NativeFMMPlan)
        else build_native_fmm_plan(
            tree_or_plan, traversal_mode=cast(Any, self.config.traversal_mode),
            queue=self.queue, transform=self.config.transform,
        )
    )
    self.traversal = self.native_plan.traversal
    self.tree, self.geometry = self.traversal.tree, self.native_plan.geometry
    if int(self.geometry.dim) != 3:
        raise ValueError(f"ExpM2L requires dim=3, got {self.geometry.dim}")
    if not getattr(self.tree, "sources_are_targets", False):
        raise ValueError("ExpM2L requires tree.sources_are_targets=True")
    self.nlevels = int(self.traversal.nlevels)
    self.nboxes = int(self.geometry.n_boxes)
    self._level_start_box_nrs = np.asarray(
        to_host(self.queue, self.tree.level_start_box_nrs), dtype=np.int64
    )
    self._root_extent = float(self.tree.root_extent)
    _ts._resolve_engine_precision_tier(
        self, dim=3, near_field_table=near_field_table,
        dtype_for_report=self.dtype, is_complex=False, supports_fp16_e2e=True,
    )
    ref_lv = min(2, max(0, self.nlevels - 1))
    max_kb = self.kappa * self._root_extent * (0.5**ref_lv)
    self.order = (
        _q.select_exp_m2l_order(self.config.tol, kappa_b=max_kb)
        if self.config.order is None else int(self.config.order)
    )
    self.n_sh = self.n_modes = (self.order + 1) ** 2
    self._order_by_level = (self.order,) * self.nlevels
    self._n_modes_by_level = (self.n_sh,) * self.nlevels
    self.m2m_mode = _r.resolve_exp_m2m_mode(
        self.config.m2m_mode, self.order, backend=self.backend,
        device=getattr(self.queue, "device", None), dtype=self.work_dtype,
        kappa=self.kappa,
    )
    wh_h = np.ascontiguousarray(_h._walsh_hadamard_8(), dtype=self.work_dtype)
    sp = _h._sh_mode_parities(self.order) if self.m2m_mode == "dense_wh" else None
    par_xor = (
        np.ascontiguousarray(np.bitwise_xor(sp[:, None], sp[None, :]), np.int32)
        if sp is not None else np.zeros((1, 1), dtype=np.int32)
    )
    self._wh_signs_host, self._par_xor_host = wh_h, par_xor
    self._wh_signs_dev = _to_dev(self.queue, wh_h) if self.queue else None
    self._par_xor_dev = _to_dev(self.queue, par_xor) if self.queue else None
    for nm in _INIT_EMPTY:
        setattr(self, nm, {})
    for nm in _INIT_NONE:
        setattr(self, nm, None)
    for nm in _INIT_FALSE:
        setattr(self, nm, False)
    self._unequal_lists = UnequalLists(
        self, self.config.unequal_lists, backend=self.backend,
        wave_tol=self.config.tol if self.kappa == 0.0 else None)
    self._ref_rule = _q.build_exp_m2l_quadrature(self.config.tol, kappa_b=max_kb)
    _ts._init_engine_nearfield_and_pde(
        self, near_field_table=near_field_table,
        list1_extra_kwargs=list1_extra_kwargs,
        pde_engine_cls=ExpM2LPDEConformingEngine, backend_label="ExpM2L", dim=3)

def _get_leaf_box_gather_and_mats_impl(
    self: Any, lev: int, lev_boxes_host: np.ndarray
) -> tuple[Any, Any, Any, Any]:
    """Build cached ``(box_gidx, dst_local_ids, p2m_mat, l2p_mat)`` for *lev*."""
    q = self.queue
    if lev not in self._leaf_gidx_cache:
        gc, dc, bc = _ts._build_leaf_box_gidx_host(self, lev, lev_boxes_host, 3)
        self._leaf_gidx_host_cache[lev] = (gc, dc, bc)
        self._leaf_gidx_cache[lev] = tuple(_to_dev(q, a) for a in (gc, dc, bc))
    if lev not in self._p2m_mat_cache:
        xi = 0.5 * leggauss(self.quad_order)[0]
        g = np.stack([a.ravel() for a in np.meshgrid(xi, xi, xi, indexing="ij")])
        r = _h.eval_regular_solid_harmonics(
            self.order, g[0], g[1], g[2],
            kappa_b=self.kappa * self._root_extent * (0.5**lev),
        )
        p2m_h = np.ascontiguousarray(r.T, dtype=self.work_dtype)
        l2p_h = np.ascontiguousarray(r, dtype=self.work_dtype)
        self._p2m_mat_host_cache[lev], self._l2p_mat_host_cache[lev] = p2m_h, l2p_h
        self._p2m_mat_cache[lev] = _to_dev(q, p2m_h)
        self._l2p_mat_cache[lev] = _to_dev(q, l2p_h)
    gd, dd, _ = self._leaf_gidx_cache[lev]
    return gd, dd, self._p2m_mat_cache[lev], self._l2p_mat_cache[lev]

def _get_hierarchy_plan_impl(
    self: Any, parent_level: int
) -> _p._LevelHierarchyPlan | None:
    """Build or retrieve cached octant-butterfly plan for *parent_level*."""
    if (cached := self._hier_plans.get(parent_level)) is not None:
        return cached
    clev, s = parent_level + 1, self._level_start_box_nrs
    if clev >= self.nlevels:
        return None
    p0, p1, c0, c1 = (
        int(s[parent_level]), int(s[clev]), int(s[clev]), int(s[clev + 1]))
    if p1 <= p0 or c1 <= c0:
        return None
    self.geometry.ensure_hierarchy()
    assert self.geometry.parent_box_ids is not None
    cboxes = np.arange(c0, c1, dtype=np.int32)
    cc = self.geometry.box_coords[cboxes]
    cocts = ((1 - (cc[:, 0] & 1)) | ((1 - (cc[:, 1] & 1)) << 1)
             | ((1 - (cc[:, 2] & 1)) << 2)).astype(np.int32)
    upars, inv_p = np.unique(
        self.geometry.parent_box_ids[cboxes], return_inverse=True)
    if (n_par := int(upars.size)) == 0:
        return None
    dt, q = self.work_dtype, self.queue
    c_ids, c_val = np.zeros((n_par, 8), np.int32), np.zeros((n_par, 8), dt)
    c_loc = (cboxes - c0).astype(np.int32)
    c_ids[inv_p, cocts], c_val[inv_p, cocts] = c_loc, dt.type(1.0)
    kb_ch, use_rsr = (
        self.kappa * self._root_extent * (0.5**clev),
        self.m2m_mode == "rotate_shift_rotate")
    if use_rsr:
        rsr_ops = _r.build_exp_rsr_m2m_operators(self.order, kappa_b_child=kb_ch)
        tm_h, lv_h, lr_h = (np.zeros((1, 1), dt), np.zeros((1, 1, 1), dt),
                            np.zeros((1, 1, 1), np.int32))
    else:
        rsr_ops = None
        m2m = _r.build_octant_m2m_matrix(self.order, kappa_b_child=kb_ch)
        sp, tm_h = _h._sh_mode_parities(self.order), np.ascontiguousarray(m2m.T, dt)
        lv_h, lr_h = _ts._pack_wh_l2l_tables(m2m, sp, sp, 8, dt)
    arrs = {
        "child_ids": c_ids, "child_valid": c_val,
        "parent_local_ids": (upars - p0).astype(np.int32),
        "active_child_parent": np.ascontiguousarray(inv_p, np.int32),
        "active_child_oct": np.ascontiguousarray(cocts, np.int32),
        "active_child_dst": np.ascontiguousarray(c_loc, np.int32),
        "t_m2m": tm_h, "t_l2l_val": lv_h, "t_l2l_row": lr_h}
    hp = _p._LevelHierarchyPlan(
        parent_level=parent_level, child_level=clev, n_parents=n_par,
        n_active_children=int(cboxes.size), use_rsr_m2m=use_rsr, rsr_ops=rsr_ops,
        **{f"{k}_dev": _to_dev(q, v) for k, v in arrs.items()})
    self._hier_plans[parent_level] = hp
    return hp

def _get_m2l_level_plan_impl(self: Any, level: int) -> _p._LevelM2LPlan:
    """Build or retrieve cached 6-cone M2L plan for *level*."""
    if (plan_lv := self._m2l_plans.get(level)) is not None:
        return plan_lv
    ops = _p._upload_level_m2l_ops(
        self.queue, self.order, self._root_extent * (0.5**level), self.kappa,
        self.config.tol, self.work_dtype, self._level_ops_cache)
    st = self.traversal._structural_host
    ls = st["level_start_target_or_target_parent_box_nrs"]
    totp = st["target_or_target_parent_boxes"]
    plan_lv = _p._build_level_m2l_plan(
        self.queue, level, self.geometry, self.native_plan.traversal_plan,
        self._level_start_box_nrs, totp[int(ls[level]) : int(ls[level + 1])],
        ops, self.work_dtype, use_merge_shift=bool(self.config.use_merge_shift))
    self._m2l_plans[level] = plan_lv
    return plan_lv

__all__ = [
    "_ExpM2LTreeIndepProxy", "_LevelExpansionList", "_get_hierarchy_plan_impl",
    "_get_leaf_box_gather_and_mats_impl", "_get_m2l_level_plan_impl",
    "_init_engine_impl",
]
