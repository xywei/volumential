# SPDX-License-Identifier: MIT
"""Adaptive unequal-level List-3 (M2P) and List-4 (P2L) stages for TaylorM2L."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows
from numpy.polynomial.legendre import leggauss

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import (
    SumpyTimingFuture,
    collect_events,
)
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.list4 import (
    list4_upsampled_q_order,
    list4_upsampling_matrix,
)
from volumential.fmm.taylor_m2l.basis import (
    TaylorBasisSpec,
    eval_kernel_taylor_derivatives,
)
from volumential.fmm.taylor_m2l.engine._schedules import (
    _any_pairs,
    _engine_to_host as to_host,
    _HostTimingFuture,
    _list34_acc_sched,
    _list34_ow_sched,
    _real_levels,
    _require_pyopencl,
    _SplitComplexLevel,
)
from volumential.fmm.taylor_m2l.kernels import (
    launch_2d,
    taylor_gather_box_weights_schedule,
    taylor_scatter_box_pot_schedule,
)
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBasisSpec,
    eval_legendre_m2p_kernel_mat,
    eval_legendre_p2l_kernel_mat,
)
from volumential.fmm.taylor_m2l.plans import (
    List4DevicePlan,
    List34LevelPlan,
)
from volumential.fmm.taylor_m2l.recurrence_basis import (
    RecurrenceBasisSpec,
    eval_recurrence_m2p_kernel_mat,
    eval_recurrence_p2l_kernel_mat,
)
from volumential.fmm.taylor_m2l.rsr_m2m import (
    SO3BasisSpec,
    eval_so3_m2p_kernel_mat,
    eval_so3_p2l_kernel_mat,
)


def _eval_taylor_m2p_kernel_mat_impl(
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
    if isinstance(basis, SO3BasisSpec):
        return eval_so3_m2p_kernel_mat(
            self.parsed_kernel, basis, w_pts, box_extent
        )
    if isinstance(basis, RecurrenceBasisSpec):
        return eval_recurrence_m2p_kernel_mat(
            self.parsed_kernel, basis, w_pts, box_extent
        )
    if isinstance(basis, LegendreBasisSpec):
        return eval_legendre_m2p_kernel_mat(
            self.parsed_kernel, basis, w_pts, box_extent
        )
    d = basis.dim
    f_arr = eval_kernel_taylor_derivatives(
        self.parsed_kernel, w_pts, basis.order, box_extent=box_extent
    )
    ci = np.asarray(basis.comp_ids, dtype=np.int32)
    degs = basis.degrees
    facts = np.array(
        [math.factorial(k) for k in range(basis.order + 1)], dtype=np.float64
    )
    fact_prod = facts[ci[:, 0]]
    for ax in range(1, d):
        fact_prod = fact_prod * facts[ci[:, ax]]
    mult = ((-1.0) ** degs) * (basis.rho**degs) * fact_prod * basis.b_norms
    idx_axes = tuple(ci[:, ax] for ax in range(d))
    return np.ascontiguousarray(
        f_arr[(*idx_axes, slice(None))].T * mult[None, :]
    )


def _eval_taylor_p2l_kernel_mat_impl(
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
    if isinstance(basis, SO3BasisSpec):
        return eval_so3_p2l_kernel_mat(
            self.parsed_kernel, basis, w_pts, box_extent
        )
    if isinstance(basis, RecurrenceBasisSpec):
        return eval_recurrence_p2l_kernel_mat(
            self.parsed_kernel, basis, w_pts, box_extent
        )
    if isinstance(basis, LegendreBasisSpec):
        return eval_legendre_p2l_kernel_mat(
            self.parsed_kernel, basis, w_pts, box_extent
        )
    d = basis.dim
    f_arr = eval_kernel_taylor_derivatives(
        self.parsed_kernel, -w_pts, basis.order, box_extent=box_extent
    )
    ci = np.asarray(basis.comp_ids, dtype=np.int32)
    degs = basis.degrees
    facts = np.array(
        [math.factorial(k) for k in range(basis.order + 1)], dtype=np.float64
    )
    fact_prod = facts[ci[:, 0]]
    for ax in range(1, d):
        fact_prod = fact_prod * facts[ci[:, ax]]
    mult = (basis.rho**degs) * fact_prod * basis.b_norms
    idx_axes = tuple(ci[:, ax] for ax in range(d))
    return np.ascontiguousarray(f_arr[(*idx_axes, slice(None))] * mult[:, None])


def _build_canonical_box_gidx_impl(
    self, box_ids_host: np.ndarray, *, is_source: bool
) -> np.ndarray:
    """Build canonical ``(n_boxes, q^d)`` GL gather/scatter index table."""
    d = self.dim
    q = self.quad_order
    n_q = q**d
    box_starts_h = np.asarray(
        to_host(
            self.queue,
            self.tree.box_source_starts
            if is_source
            else self.tree.box_target_starts,
        ),
        dtype=np.int64,
    )
    box_centers_h = np.asarray(
        to_host(self.queue, self.tree.box_centers), dtype=np.float64
    )
    pts_h = np.asarray(
        [
            to_host(self.queue, c)
            for c in (self.tree.sources if is_source else self.tree.targets)
        ],
        dtype=np.float64,
    )
    levels_h = self.geometry.box_levels
    xi_1d, _ = leggauss(q)
    xi_u = 0.5 * xi_1d
    strides = np.array([q ** (d - 1 - ax) for ax in range(d)], dtype=np.int64)

    n_b = int(box_ids_host.size)
    gidx = np.empty((n_b, n_q), dtype=np.int32)
    for idx_b, bid in enumerate(box_ids_host.tolist()):
        s0 = int(box_starts_h[bid])
        b_ext = self._root_extent * (0.5 ** int(levels_h[bid]))
        pts_rel = (
            pts_h[:, s0 : s0 + n_q] - box_centers_h[:, bid : bid + 1]
        ) / b_ext
        c_pos = sum(
            np.argmin(np.abs(pts_rel[ax, :, None] - xi_u[None, :]), axis=1)
            * strides[ax]
            for ax in range(d)
        )
        inv_p = np.empty(n_q, dtype=np.int32)
        inv_p[c_pos] = np.arange(s0, s0 + n_q, dtype=np.int32)
        gidx[idx_b] = inv_p
    return gidx


if TYPE_CHECKING:
    import pyopencl.array


def _build_list3_level_plan_impl(
    self, src_lev: int, tboxes_lv: np.ndarray, info_lv: Any
) -> List34LevelPlan | None:
    """Build cached 2:1 adaptive List-3 M2P canonical-offset CSR plan."""
    if src_lev in self._list3_plan_cache:
        return self._list3_plan_cache[src_lev]
    if int(info_lv.count) == 0 or tboxes_lv.size == 0:
        return None
    _, cla = _require_pyopencl()

    d = self.dim
    starts_h = np.asarray(to_host(self.queue, info_lv.starts), dtype=np.int64)
    lists_h = np.asarray(to_host(self.queue, info_lv.lists), dtype=np.int32)
    coords = self.geometry.box_coords
    levels = self.geometry.box_levels
    src_lev_start = int(self._level_start_box_nrs[src_lev])
    b_s = self._root_extent * (0.5**src_lev)
    bas_s = self.source_basis_for_level(src_lev)

    q = self.quad_order
    xi_1d, _ = leggauss(q)
    xi_u = 0.5 * xi_1d
    grid_t = np.stack(
        [g.ravel() for g in np.meshgrid(*([xi_u] * d), indexing="ij")],
        axis=-1,
    )  # (n_q, d)

    case_map: dict[tuple[int, ...], int] = {}
    case_mats_list: list[np.ndarray] = []
    p_starts = np.zeros(int(tboxes_lv.size) + 1, dtype=np.int32)
    p_sbox: list[int] = []
    p_case: list[int] = []
    p_scale: list[float] = []

    for idx_t, tb in enumerate(tboxes_lv.tolist()):
        s0, s1 = int(starts_h[idx_t]), int(starts_h[idx_t + 1])
        lt = int(levels[tb])
        ct = coords[tb]
        for j in range(s0, s1):
            sb = int(lists_h[j])
            ls = int(levels[sb])
            delta = ls - lt
            cs = coords[sb]
            if delta >= 0:
                scale_rel = float(1 << delta)
                off_num = tuple(
                    int(
                        (2 * int(ct[a]) + 1) * (1 << delta)
                        - (2 * int(cs[a]) + 1)
                    )
                    for a in range(d)
                )
                center_rel = np.array(off_num, dtype=np.float64) * 0.5
            else:
                scale_rel = 0.5 ** (-delta)
                off_num = tuple(
                    int(
                        2 * int(ct[a])
                        + 1
                        - (1 << (-delta)) * (2 * int(cs[a]) + 1)
                    )
                    for a in range(d)
                )
                center_rel = np.array(off_num, dtype=np.float64) * (
                    0.5 * scale_rel
                )
            ckey = (delta, *off_num)
            cid = case_map.get(ckey)
            if cid is None:
                cid = len(case_mats_list)
                case_map[ckey] = cid
                w_pts = center_rel[None, :] + scale_rel * grid_t
                m_mat = self._eval_taylor_m2p_kernel_mat(bas_s, w_pts, b_s)
                case_mats_list.append(m_mat.T)
            p_sbox.append(sb - src_lev_start)
            p_case.append(cid)
            p_scale.append(1.0)
        p_starts[idx_t + 1] = len(p_sbox)

    if not p_sbox:
        return None

    mats_np = np.stack(case_mats_list, axis=0)
    tgt_gidx = self._build_canonical_box_gidx(tboxes_lv, is_source=False)
    dt = self.work_dtype
    starts_dev = cla.to_device(self.queue, p_starts)
    plan = List34LevelPlan(
        n_tgt_boxes=int(tboxes_lv.size),
        n_pairs=len(p_sbox),
        case_mats_t_re_dev=cla.to_device(
            self.queue, np.ascontiguousarray(np.real(mats_np), dtype=dt)
        ),
        case_mats_t_im_dev=(
            cla.to_device(
                self.queue, np.ascontiguousarray(np.imag(mats_np), dtype=dt)
            )
            if self.is_complex
            else None
        ),
        pair_sbox_rows=Rows(
            cla.to_device(
                self.queue, np.ascontiguousarray(p_sbox, dtype=np.int32)
            ),
            offsets=starts_dev,
        ),
        pair_case_rows=Rows(
            cla.to_device(
                self.queue, np.ascontiguousarray(p_case, dtype=np.int32)
            ),
            offsets=starts_dev,
        ),
        pair_scale_rows=Rows(
            cla.to_device(self.queue, np.ascontiguousarray(p_scale, dtype=dt)),
            offsets=starts_dev,
        ),
        dst_idx_dev=cla.to_device(
            self.queue, np.arange(int(tboxes_lv.size), dtype=np.int32)
        ),
        box_gidx_dev=cla.to_device(self.queue, np.ascontiguousarray(tgt_gidx)),
    )
    self._list3_plan_cache[src_lev] = plan
    return plan


def _eval_multipoles_impl(
    self,
    target_boxes_by_source_level: Any,
    from_sep_smaller_by_crit: Any,
    mpole_exps: Any,
) -> StageResult:
    """List 3 M2P: evaluate coarse multipoles at fine target leaves on
    device."""
    if self._use_native_c:
        from volumential.fmm.taylor_m2l._native_c import (
            run_taylor_list3_level_native_c,
        )

        t_s = time.perf_counter()
        pot_re = self._pot_zeros("list3 re")
        pot_im = self._pot_zeros("list3 im") if self.is_complex else None
        n_q = self.quad_order**self.dim
        any_work = False
        sep_list = (
            from_sep_smaller_by_crit[0]
            if isinstance(from_sep_smaller_by_crit, (list, tuple))
            and from_sep_smaller_by_crit
            and isinstance(from_sep_smaller_by_crit[0], (list, tuple))
            else from_sep_smaller_by_crit
        )
        if self._unequal_lists.active and _any_pairs(sep_list):
            any_work = True
            self._unequal_lists.list3(
                target_boxes_by_source_level,
                sep_list,
                _real_levels(mpole_exps, self.is_complex),
                [pot_re] if pot_im is None else [pot_re, pot_im],
            )
            sep_list = []
        for src_lev in range(len(sep_list)):
            info_lv = sep_list[src_lev]
            if info_lv is None or int(getattr(info_lv, "count", 0)) == 0:
                continue
            plan_l3 = self._list3_plan_cache.get(src_lev)
            if plan_l3 is None:
                tboxes_lv = np.asarray(
                    to_host(self.queue, target_boxes_by_source_level[src_lev]),
                    dtype=np.int32,
                )
                plan_l3 = self._build_list3_level_plan(
                    src_lev, tboxes_lv, info_lv
                )
            if plan_l3 is None:
                continue
            any_work = True
            run_taylor_list3_level_native_c(
                self.queue,
                plan_l3,
                mpole_exps[src_lev],
                pot_re,
                pot_im,
                n_q=n_q,
                is_complex=self.is_complex,
                scratch_pool=self._nc_scratch,
            )
        self._last_stage_zero = not any_work
        if not any_work:
            return self.output_zeros(), None
        if self.is_complex:
            assert pot_im is not None
            out_h = np.ascontiguousarray(
                pot_re.astype(np.float64) + 1j * pot_im.astype(np.float64),
                dtype=self.dtype,
            )
        else:
            out_h = (
                pot_re
                if np.dtype(pot_re.dtype) == self.dtype
                else np.ascontiguousarray(pot_re, dtype=self.dtype)
            )
        return obj_array_1d([out_h]), _HostTimingFuture(
            time.perf_counter() - t_s
        )

    cl, cla = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    pot_re = cla.zeros(
        self.queue,
        (int(self.tree.ntargets),),
        dtype=self.work_dtype,
        allocator=self._mem_pool,
    )
    pot_im = (
        cla.zeros(
            self.queue,
            (int(self.tree.ntargets),),
            dtype=self.work_dtype,
            allocator=self._mem_pool,
        )
        if self.is_complex
        else None
    )
    dt = self.work_dtype
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    spec_2 = (("T_val", dt), ("T_out", dt))
    n_q = self.quad_order**self.dim
    any_work = False
    evt = t0

    sep_list = (
        from_sep_smaller_by_crit[0]
        if isinstance(from_sep_smaller_by_crit, (list, tuple))
        and from_sep_smaller_by_crit
        and isinstance(from_sep_smaller_by_crit[0], (list, tuple))
        else from_sep_smaller_by_crit
    )

    if self._unequal_lists.active and _any_pairs(sep_list):
        any_work = True
        evt = self._unequal_lists.list3(
            target_boxes_by_source_level,
            sep_list,
            _real_levels(mpole_exps, self.is_complex),
            [pot_re] if pot_im is None else [pot_re, pot_im],
            wait_for=[t0],
        )
        sep_list = []

    for src_lev in range(len(sep_list)):
        info_lv = sep_list[src_lev]
        if info_lv is None or int(getattr(info_lv, "count", 0)) == 0:
            continue
        plan_l3 = self._list3_plan_cache.get(src_lev)
        if plan_l3 is None:
            tboxes_lv = np.asarray(
                to_host(self.queue, target_boxes_by_source_level[src_lev]),
                dtype=np.int32,
            )
            plan_l3 = self._build_list3_level_plan(src_lev, tboxes_lv, info_lv)
        if plan_l3 is None:
            continue
        assert plan_l3.box_gidx_dev is not None
        any_work = True
        y_re = cla.empty(
            self.queue,
            (plan_l3.n_tgt_boxes, n_q),
            dtype=dt,
            allocator=self._mem_pool,
        )
        if not self.is_complex:
            evt = launch_2d(
                _list34_ow_sched,
                self.queue,
                self.config.transform,
                n_q,
                plan_l3.n_tgt_boxes,
                spec_3,
                {
                    "x_src": mpole_exps[src_lev],
                    "case_mats_t": plan_l3.case_mats_t_re_dev,
                    "pair_sbox": plan_l3.pair_sbox_rows,
                    "pair_case": plan_l3.pair_case_rows,
                    "pair_scale": plan_l3.pair_scale_rows,
                    "dst_idx": plan_l3.dst_idx_dev,
                    "y_out": y_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                taylor_scatter_box_pot_schedule,
                self.queue,
                self.config.transform,
                n_q,
                plan_l3.n_tgt_boxes,
                spec_2,
                {
                    "y_box": y_re,
                    "box_gidx": plan_l3.box_gidx_dev,
                    "pot": pot_re,
                },
                wait_for=[evt],
            )
            del y_re
        else:
            assert pot_im is not None and plan_l3.case_mats_t_im_dev is not None
            y_im = cla.empty(
                self.queue,
                (plan_l3.n_tgt_boxes, n_q),
                dtype=dt,
                allocator=self._mem_pool,
            )
            tmp_re = cla.empty(
                self.queue,
                (plan_l3.n_tgt_boxes, n_q),
                dtype=dt,
                allocator=self._mem_pool,
            )
            mp_c: _SplitComplexLevel = mpole_exps[src_lev]
            # Real part: M_re * x_re - M_im * x_im
            evt = launch_2d(
                _list34_ow_sched,
                self.queue,
                self.config.transform,
                n_q,
                plan_l3.n_tgt_boxes,
                spec_3,
                {
                    "x_src": mp_c.re,
                    "case_mats_t": plan_l3.case_mats_t_re_dev,
                    "pair_sbox": plan_l3.pair_sbox_rows,
                    "pair_case": plan_l3.pair_case_rows,
                    "pair_scale": plan_l3.pair_scale_rows,
                    "dst_idx": plan_l3.dst_idx_dev,
                    "y_out": y_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _list34_ow_sched,
                self.queue,
                self.config.transform,
                n_q,
                plan_l3.n_tgt_boxes,
                spec_3,
                {
                    "x_src": mp_c.im,
                    "case_mats_t": plan_l3.case_mats_t_im_dev,
                    "pair_sbox": plan_l3.pair_sbox_rows,
                    "pair_case": plan_l3.pair_case_rows,
                    "pair_scale": plan_l3.pair_scale_rows,
                    "dst_idx": plan_l3.dst_idx_dev,
                    "y_out": tmp_re,
                },
                wait_for=[evt],
            )
            y_re.add_event(evt)
            tmp_re.add_event(evt)
            y_re -= tmp_re
            evt = cl.enqueue_marker(
                self.queue, wait_for=collect_events([evt], y_re)
            )
            # Imag part: M_re * x_im + M_im * x_re
            evt = launch_2d(
                _list34_ow_sched,
                self.queue,
                self.config.transform,
                n_q,
                plan_l3.n_tgt_boxes,
                spec_3,
                {
                    "x_src": mp_c.im,
                    "case_mats_t": plan_l3.case_mats_t_re_dev,
                    "pair_sbox": plan_l3.pair_sbox_rows,
                    "pair_case": plan_l3.pair_case_rows,
                    "pair_scale": plan_l3.pair_scale_rows,
                    "dst_idx": plan_l3.dst_idx_dev,
                    "y_out": y_im,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _list34_acc_sched,
                self.queue,
                self.config.transform,
                n_q,
                plan_l3.n_tgt_boxes,
                spec_3,
                {
                    "x_src": mp_c.re,
                    "case_mats_t": plan_l3.case_mats_t_im_dev,
                    "pair_sbox": plan_l3.pair_sbox_rows,
                    "pair_case": plan_l3.pair_case_rows,
                    "pair_scale": plan_l3.pair_scale_rows,
                    "dst_idx": plan_l3.dst_idx_dev,
                    "y_out": y_im,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                taylor_scatter_box_pot_schedule,
                self.queue,
                self.config.transform,
                n_q,
                plan_l3.n_tgt_boxes,
                spec_2,
                {
                    "y_box": y_re,
                    "box_gidx": plan_l3.box_gidx_dev,
                    "pot": pot_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                taylor_scatter_box_pot_schedule,
                self.queue,
                self.config.transform,
                n_q,
                plan_l3.n_tgt_boxes,
                spec_2,
                {
                    "y_box": y_im,
                    "box_gidx": plan_l3.box_gidx_dev,
                    "pot": pot_im,
                },
                wait_for=[evt],
            )
            del y_re, y_im, tmp_re

    self._last_stage_zero = not any_work
    if not any_work:
        return self.output_zeros(), None
    if self.is_complex:
        assert pot_im is not None
        evt.wait()
        comb = np.asarray(
            to_host(self.queue, pot_re), dtype=np.float64
        ) + 1j * np.asarray(to_host(self.queue, pot_im), dtype=np.float64)
        out_arr = cla.to_device(
            self.queue, np.ascontiguousarray(comb, dtype=self.dtype)
        )
    else:
        pot_re.add_event(evt)
        out_arr = (
            pot_re
            if np.dtype(pot_re.dtype) == self.dtype
            else pot_re.astype(self.dtype, queue=self.queue)
        )
    self._mem_pool.free_held()
    return obj_array_1d([out_arr]), SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )


def _build_list4_device_plan_impl(
    self,
    level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    starts: BoxIndexArray,
    lists: BoxIndexArray,
) -> List4DevicePlan | None:
    """Build cached device-CSR plan for 2:1 adaptive List-4 P2L."""
    starts_h = np.asarray(to_host(self.queue, starts), dtype=np.int64)
    if starts_h.size == 0 or int(starts_h[-1]) == 0:
        return None
    lists_h = np.asarray(to_host(self.queue, lists), dtype=np.int32)
    if lists_h.size == 0:
        return None
    _, cla = _require_pyopencl()

    totp_h = np.asarray(
        to_host(self.queue, target_or_target_parent_boxes), dtype=np.int32
    )
    lstarts_h = np.asarray(
        to_host(self.queue, level_start_target_or_target_parent_box_nrs),
        dtype=np.int64,
    )
    coords = self.geometry.box_coords
    levels = self.geometry.box_levels

    d = self.dim
    q = self.quad_order
    up_factor = (
        float(self.list4_upsampling)
        if self.list4_upsampling is not None
        else 1.0
    )
    q_up = list4_upsampled_q_order(q, up_factor)
    ref_nodes_up, u_nd = list4_upsampling_matrix(q, q_up, d)
    grid_up = np.ascontiguousarray(0.5 * ref_nodes_up.T, dtype=np.float64)

    uniq_sboxes, inv_s = np.unique(lists_h, return_inverse=True)
    src_gidx = self._build_canonical_box_gidx(uniq_sboxes, is_source=True)
    src_gidx_dev = cla.to_device(self.queue, np.ascontiguousarray(src_gidx))

    is_homogeneous = (
        self.parsed_kernel.is_homogeneous and not self._has_varying_orders
    )
    bas_unit = self.basis_for_level(0) if is_homogeneous else None

    case_map_shared: dict[tuple[int, ...], int] = {}
    case_mats_shared: list[np.ndarray] = []
    raw_levels: list[
        tuple[
            int,
            np.ndarray,
            np.ndarray,
            list[int],
            list[int],
            list[float],
            list[np.ndarray] | None,
        ]
    ] = []

    for lev in range(self.nlevels):
        t0_i, t1_i = int(lstarts_h[lev]), int(lstarts_h[lev + 1])
        if t0_i == t1_i:
            continue
        b_t = self._root_extent * (0.5**lev)
        eff_ext = 1.0 if self.parsed_kernel.is_homogeneous else b_t
        bas_eff = bas_unit if bas_unit is not None else self.basis_for_level(lev)
        lev_scale = (
            float(self.parsed_kernel.extent_scale(b_t))
            if self.parsed_kernel.is_homogeneous
            else 1.0
        )
        lev_key_id = 0 if is_homogeneous else lev
        lev_start = int(self._level_start_box_nrs[lev])

        case_map = {} if self._has_varying_orders else case_map_shared
        case_mats_list: list[np.ndarray] = (
            [] if self._has_varying_orders else case_mats_shared
        )

        dst_list: list[int] = []
        p_starts_list: list[int] = [0]
        p_sbox: list[int] = []
        p_case: list[int] = []
        p_scale: list[float] = []

        for idx_totp in range(t0_i, t1_i):
            p0, p1 = int(starts_h[idx_totp]), int(starts_h[idx_totp + 1])
            if p0 == p1:
                continue
            tb = int(totp_h[idx_totp])
            ct = coords[tb]
            dst_list.append(tb - lev_start)
            for j in range(p0, p1):
                sb = int(lists_h[j])
                ls = int(levels[sb])
                delta = lev - ls
                cs = coords[sb]
                if delta >= 0:
                    scale_rel = float(1 << delta)
                    off_num = tuple(
                        int(
                            (2 * int(cs[a]) + 1) * (1 << delta)
                            - (2 * int(ct[a]) + 1)
                        )
                        for a in range(d)
                    )
                    center_rel = np.array(off_num, dtype=np.float64) * 0.5
                else:
                    scale_rel = 0.5 ** (-delta)
                    off_num = tuple(
                        int(
                            2 * int(cs[a])
                            + 1
                            - (1 << (-delta)) * (2 * int(ct[a]) + 1)
                        )
                        for a in range(d)
                    )
                    center_rel = np.array(off_num, dtype=np.float64) * (
                        0.5 * scale_rel
                    )
                ckey = (delta, *off_num, lev_key_id)
                cid = case_map.get(ckey)
                if cid is None:
                    cid = len(case_mats_list)
                    case_map[ckey] = cid
                    w_pts = center_rel[None, :] + scale_rel * grid_up
                    p2l_up = self._eval_taylor_p2l_kernel_mat(
                        bas_eff, w_pts, eff_ext
                    )
                    case_mats_list.append((p2l_up @ u_nd).T)
                p_sbox.append(int(inv_s[j]))
                p_case.append(cid)
                p_scale.append(lev_scale)
            p_starts_list.append(len(p_sbox))

        if p_sbox:
            raw_levels.append(
                (
                    lev,
                    np.asarray(dst_list, dtype=np.int32),
                    np.asarray(p_starts_list, dtype=np.int32),
                    p_sbox,
                    p_case,
                    p_scale,
                    case_mats_list if self._has_varying_orders else None,
                )
            )

    if not raw_levels:
        return None

    dt = self.work_dtype
    shared_re_dev: pyopencl.array.Array | None = None
    shared_im_dev: pyopencl.array.Array | None = None
    total_cases = 0
    if not self._has_varying_orders:
        mats_np = np.stack(case_mats_shared, axis=0)
        total_cases = len(case_mats_shared)
        shared_re_dev = cla.to_device(
            self.queue, np.ascontiguousarray(np.real(mats_np), dtype=dt)
        )
        shared_im_dev = (
            cla.to_device(
                self.queue, np.ascontiguousarray(np.imag(mats_np), dtype=dt)
            )
            if self.is_complex
            else None
        )

    lev_plans: list[tuple[int, List34LevelPlan]] = []
    first_re_dev: pyopencl.array.Array | None = shared_re_dev
    first_im_dev: pyopencl.array.Array | None = shared_im_dev
    for (
        lev,
        dst_arr,
        st_arr,
        sb_list,
        cid_list,
        sc_list,
        lv_mats,
    ) in raw_levels:
        if lv_mats is not None:
            mats_lv = np.stack(lv_mats, axis=0)
            total_cases += len(lv_mats)
            c_re_dev = cla.to_device(
                self.queue, np.ascontiguousarray(np.real(mats_lv), dtype=dt)
            )
            c_im_dev = (
                cla.to_device(
                    self.queue, np.ascontiguousarray(np.imag(mats_lv), dtype=dt)
                )
                if self.is_complex
                else None
            )
            if first_re_dev is None:
                first_re_dev = c_re_dev
                first_im_dev = c_im_dev
        else:
            assert shared_re_dev is not None
            c_re_dev = shared_re_dev
            c_im_dev = shared_im_dev
        st_dev = cla.to_device(self.queue, st_arr)
        lev_plans.append(
            (
                lev,
                List34LevelPlan(
                    n_tgt_boxes=int(dst_arr.size),
                    n_pairs=len(sb_list),
                    case_mats_t_re_dev=c_re_dev,
                    case_mats_t_im_dev=c_im_dev,
                    pair_sbox_rows=Rows(
                        cla.to_device(
                            self.queue,
                            np.ascontiguousarray(sb_list, dtype=np.int32),
                        ),
                        offsets=st_dev,
                    ),
                    pair_case_rows=Rows(
                        cla.to_device(
                            self.queue,
                            np.ascontiguousarray(cid_list, dtype=np.int32),
                        ),
                        offsets=st_dev,
                    ),
                    pair_scale_rows=Rows(
                        cla.to_device(
                            self.queue, np.ascontiguousarray(sc_list, dtype=dt)
                        ),
                        offsets=st_dev,
                    ),
                    dst_idx_dev=cla.to_device(self.queue, dst_arr),
                ),
            )
        )

    assert first_re_dev is not None
    return List4DevicePlan(
        n_src_boxes=int(uniq_sboxes.size),
        n_cases=total_cases,
        src_gidx_dev=src_gidx_dev,
        case_mats_t_re_dev=first_re_dev,
        case_mats_t_im_dev=first_im_dev,
        level_plans=tuple(lev_plans),
    )


def _form_locals_impl(
    self,
    level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    starts: BoxIndexArray,
    lists: BoxIndexArray,
    src_weights: FMMArray,
) -> StageResult:
    """List 4 P2L: form coarse local expansions via cached device-CSR plan."""
    if self._use_native_c:
        from volumential.fmm.taylor_m2l._native_c import (
            run_taylor_list4_native_c,
        )

        t_s = time.perf_counter()
        local_exps = self._stage_level_zeros("list4")
        n_lists = int(lists.size)
        if n_lists == 0:
            self._last_stage_zero = True
            return local_exps, None
        if self._unequal_lists.active:
            sw_re, sw_im = self._split_real_imag_host(src_weights[0])
            self._unequal_lists.list4(
                target_or_target_parent_boxes,
                starts,
                lists,
                [sw_re, sw_im] if self.is_complex else [sw_re],
                _real_levels(local_exps, self.is_complex),
            )
            self._last_stage_zero = False
            return local_exps, _HostTimingFuture(time.perf_counter() - t_s)
        cache_key = (
            n_lists,
            int(starts.size),
            int(target_or_target_parent_boxes.size),
        )
        if cache_key not in self._list4_plan_cache:
            self._list4_plan_cache[cache_key] = self._build_list4_device_plan(
                level_start_target_or_target_parent_box_nrs,
                target_or_target_parent_boxes,
                starts,
                lists,
            )
        plan_l4 = self._list4_plan_cache[cache_key]
        if plan_l4 is None:
            self._last_stage_zero = True
            return local_exps, None
        sw_re, sw_im = self._split_real_imag_host(src_weights[0])
        run_taylor_list4_native_c(
            self.queue,
            plan_l4,
            sw_re,
            sw_im,
            local_exps,
            n_q=self.quad_order**self.dim,
            is_complex=self.is_complex,
            scratch_pool=self._nc_scratch,
        )
        self._last_stage_zero = False
        return local_exps, _HostTimingFuture(time.perf_counter() - t_s)

    cl, cla = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    local_exps = self.local_expansion_zeros()
    n_lists = int(lists.size)
    if n_lists == 0:
        self._last_stage_zero = True
        return local_exps, None

    if self._unequal_lists.active:
        sw_re, sw_im = self._split_real_imag_dev(
            src_weights[0].with_queue(self.queue)
        )
        evt = self._unequal_lists.list4(
            target_or_target_parent_boxes,
            starts,
            lists,
            [sw_re, sw_im] if self.is_complex else [sw_re],
            _real_levels(local_exps, self.is_complex),
            wait_for=[t0, *sw_re.events],
        )
        self._last_stage_zero = False
        return local_exps, SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )

    cache_key = (
        n_lists,
        int(starts.size),
        int(target_or_target_parent_boxes.size),
    )
    if cache_key not in self._list4_plan_cache:
        self._list4_plan_cache[cache_key] = self._build_list4_device_plan(
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
        )
    plan_l4 = self._list4_plan_cache[cache_key]
    if plan_l4 is None:
        self._last_stage_zero = True
        return local_exps, None

    dt = self.work_dtype
    n_q = self.quad_order**self.dim
    spec_2 = (("T_val", dt), ("T_out", dt))
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))

    sw_re, sw_im = self._split_real_imag_dev(
        src_weights[0].with_queue(self.queue)
    )
    x_src_re = cla.empty(
        self.queue,
        (plan_l4.n_src_boxes, n_q),
        dtype=dt,
        allocator=self._mem_pool,
    )
    evt = launch_2d(
        taylor_gather_box_weights_schedule,
        self.queue,
        self.config.transform,
        n_q,
        plan_l4.n_src_boxes,
        spec_2,
        {
            "src_weights": sw_re,
            "box_gidx": plan_l4.src_gidx_dev,
            "x_src": x_src_re,
        },
        wait_for=[t0],
    )
    if self.is_complex:
        assert sw_im is not None and plan_l4.case_mats_t_im_dev is not None
        x_src_im = cla.empty(
            self.queue,
            (plan_l4.n_src_boxes, n_q),
            dtype=dt,
            allocator=self._mem_pool,
        )
        evt = launch_2d(
            taylor_gather_box_weights_schedule,
            self.queue,
            self.config.transform,
            n_q,
            plan_l4.n_src_boxes,
            spec_2,
            {
                "src_weights": sw_im,
                "box_gidx": plan_l4.src_gidx_dev,
                "x_src": x_src_im,
            },
            wait_for=[evt],
        )
    else:
        x_src_im = None

    for lev, plan_lv in plan_l4.level_plans:
        nm_lv = self.n_modes_for_level(lev)
        if not self.is_complex:
            evt = launch_2d(
                _list34_acc_sched,
                self.queue,
                self.config.transform,
                nm_lv,
                plan_lv.n_tgt_boxes,
                spec_3,
                {
                    "x_src": x_src_re,
                    "case_mats_t": plan_lv.case_mats_t_re_dev,
                    "pair_sbox": plan_lv.pair_sbox_rows,
                    "pair_case": plan_lv.pair_case_rows,
                    "pair_scale": plan_lv.pair_scale_rows,
                    "dst_idx": plan_lv.dst_idx_dev,
                    "y_out": local_exps[lev],
                },
                wait_for=[evt],
            )
            local_exps[lev].add_event(evt)
        else:
            assert (
                x_src_im is not None and plan_lv.case_mats_t_im_dev is not None
            )
            lo_c: _SplitComplexLevel = local_exps[lev]
            tmp_re = cla.zeros(
                self.queue,
                lo_c.re.shape,
                dtype=dt,
                allocator=self._mem_pool,
            )
            evt = launch_2d(
                _list34_ow_sched,
                self.queue,
                self.config.transform,
                nm_lv,
                plan_lv.n_tgt_boxes,
                spec_3,
                {
                    "x_src": x_src_re,
                    "case_mats_t": plan_lv.case_mats_t_re_dev,
                    "pair_sbox": plan_lv.pair_sbox_rows,
                    "pair_case": plan_lv.pair_case_rows,
                    "pair_scale": plan_lv.pair_scale_rows,
                    "dst_idx": plan_lv.dst_idx_dev,
                    "y_out": lo_c.re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _list34_ow_sched,
                self.queue,
                self.config.transform,
                nm_lv,
                plan_lv.n_tgt_boxes,
                spec_3,
                {
                    "x_src": x_src_im,
                    "case_mats_t": plan_lv.case_mats_t_im_dev,
                    "pair_sbox": plan_lv.pair_sbox_rows,
                    "pair_case": plan_lv.pair_case_rows,
                    "pair_scale": plan_lv.pair_scale_rows,
                    "dst_idx": plan_lv.dst_idx_dev,
                    "y_out": tmp_re,
                },
                wait_for=[evt],
            )
            lo_c.re.add_event(evt)
            tmp_re.add_event(evt)
            lo_c.re -= tmp_re
            evt = cl.enqueue_marker(
                self.queue, wait_for=collect_events([evt], lo_c.re)
            )
            del tmp_re
            evt = launch_2d(
                _list34_ow_sched,
                self.queue,
                self.config.transform,
                nm_lv,
                plan_lv.n_tgt_boxes,
                spec_3,
                {
                    "x_src": x_src_im,
                    "case_mats_t": plan_lv.case_mats_t_re_dev,
                    "pair_sbox": plan_lv.pair_sbox_rows,
                    "pair_case": plan_lv.pair_case_rows,
                    "pair_scale": plan_lv.pair_scale_rows,
                    "dst_idx": plan_lv.dst_idx_dev,
                    "y_out": lo_c.im,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _list34_acc_sched,
                self.queue,
                self.config.transform,
                nm_lv,
                plan_lv.n_tgt_boxes,
                spec_3,
                {
                    "x_src": x_src_re,
                    "case_mats_t": plan_lv.case_mats_t_im_dev,
                    "pair_sbox": plan_lv.pair_sbox_rows,
                    "pair_case": plan_lv.pair_case_rows,
                    "pair_scale": plan_lv.pair_scale_rows,
                    "dst_idx": plan_lv.dst_idx_dev,
                    "y_out": lo_c.im,
                },
                wait_for=[evt],
            )
            lo_c.re.add_event(evt)
            lo_c.im.add_event(evt)

    del x_src_re
    if x_src_im is not None:
        del x_src_im
    self._mem_pool.free_held()
    self._last_stage_zero = False
    return local_exps, SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )
