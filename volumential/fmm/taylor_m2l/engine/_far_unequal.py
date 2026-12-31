# SPDX-License-Identifier: MIT
"""Adaptive unequal-level List-3 (M2P) and List-4 (P2L) stages for TaylorM2L."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from loopty import Rows
from numpy.polynomial.legendre import leggauss

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import collect_events
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.list4 import list4_upsampled_q_order, list4_upsampling_matrix
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l.basis import (
    TaylorBasisSpec,
    eval_kernel_taylor_derivatives,
)
from volumential.fmm.taylor_m2l.engine._far_setup import _gl_box_gidx_host
from volumential.fmm.taylor_m2l.engine._schedules import (
    _any_pairs,
    _combine_complex_pot,
    _engine_to_host as to_host,
    _HostTimingFuture,
    _list34_acc_sched,
    _list34_ow_sched,
    _opencl_timing,
    _real_levels,
    _require_pyopencl,
    _spec3,
)
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBasisSpec,
    eval_legendre_m2p_kernel_mat,
    eval_legendre_p2l_kernel_mat,
)
from volumential.fmm.taylor_m2l.plans import List4DevicePlan, List34LevelPlan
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


def _eval_monomial_m2p_or_p2l(
    pk: Any, bas: TaylorBasisSpec, w_pts: np.ndarray, ext: float, *, is_m2p: bool
) -> np.ndarray:
    """Evaluate monomial M2P ``(N, n_modes)`` or P2L ``(n_modes, N)`` matrix."""
    d = bas.dim
    f_arr = eval_kernel_taylor_derivatives(
        pk, w_pts if is_m2p else -w_pts, bas.order, box_extent=ext
    )
    ci, degs = np.asarray(bas.comp_ids, dtype=np.int32), bas.degrees
    facts = np.array(
        [math.factorial(k) for k in range(bas.order + 1)], dtype=np.float64
    )
    fp = facts[ci[:, 0]]
    for ax in range(1, d):
        fp = fp * facts[ci[:, ax]]
    mult = (bas.rho**degs) * fp * bas.b_norms
    if is_m2p:
        mult = ((-1.0) ** degs) * mult
    sl = f_arr[(*(ci[:, ax] for ax in range(d)), slice(None))]
    out = sl.T * mult[None, :] if is_m2p else sl * mult[:, None]
    return np.ascontiguousarray(out)


_L34_DISPATCH: tuple[
    tuple[type, Callable[..., np.ndarray], Callable[..., np.ndarray]], ...
] = (
    (SO3BasisSpec, eval_so3_m2p_kernel_mat, eval_so3_p2l_kernel_mat),
    (
        RecurrenceBasisSpec,
        eval_recurrence_m2p_kernel_mat,
        eval_recurrence_p2l_kernel_mat,
    ),
    (LegendreBasisSpec, eval_legendre_m2p_kernel_mat, eval_legendre_p2l_kernel_mat),
)


def _eval_l34_kernel_mat(
    self: Any, basis: Any, w_pts: np.ndarray, box_extent: float, *, is_m2p: bool
) -> np.ndarray:
    """Dispatch M2P or P2L kernel matrix construction across basis types."""
    for cls, fn_m2p, fn_p2l in _L34_DISPATCH:
        if isinstance(basis, cls):
            return (fn_m2p if is_m2p else fn_p2l)(
                self.parsed_kernel, basis, w_pts, box_extent
            )
    return _eval_monomial_m2p_or_p2l(
        self.parsed_kernel, basis, w_pts, box_extent, is_m2p=is_m2p
    )


def _eval_taylor_m2p_kernel_mat_impl(
    self: Any, basis: Any, w_pts: np.ndarray, box_extent: float
) -> np.ndarray:
    """Build exact M2P matrix ``(N_pts, n_modes)`` from *basis* to *w_pts*."""
    return _eval_l34_kernel_mat(self, basis, w_pts, box_extent, is_m2p=True)


def _eval_taylor_p2l_kernel_mat_impl(
    self: Any, basis: Any, w_pts: np.ndarray, box_extent: float
) -> np.ndarray:
    """Build exact P2L matrix ``(n_modes, N_pts)`` from *w_pts* to *basis*."""
    return _eval_l34_kernel_mat(self, basis, w_pts, box_extent, is_m2p=False)


def _unequal_rel_offset(
    c_hi: np.ndarray, c_lo: np.ndarray, delta: int, d: int
) -> tuple[float, tuple[int, ...], np.ndarray]:
    """Compute canonical ``(scale_rel, off_num, center_rel)`` for unequal pair."""
    if delta >= 0:
        sr = float(1 << delta)
        off = tuple(
            int((2 * int(c_hi[a]) + 1) * (1 << delta) - (2 * int(c_lo[a]) + 1))
            for a in range(d)
        )
        return sr, off, np.array(off, dtype=np.float64) * 0.5
    sr = 0.5 ** (-delta)
    off = tuple(
        int(2 * int(c_hi[a]) + 1 - (1 << (-delta)) * (2 * int(c_lo[a]) + 1))
        for a in range(d)
    )
    return sr, off, np.array(off, dtype=np.float64) * (0.5 * sr)


def _build_canonical_box_gidx_impl(
    self: Any, box_ids_host: np.ndarray, *, is_source: bool
) -> np.ndarray:
    """Build canonical ``(n_boxes, q^d)`` GL gather/scatter index table."""
    return _gl_box_gidx_host(self, box_ids_host, dim=self.dim, is_source=is_source)


def _ensure_nc_l3_inputs_impl(
    self: Any,
) -> tuple[list[np.ndarray], list[Any]] | None:
    """Build and cache host List-3 inputs for Native-C solves."""
    if not self._nc_l3_inputs_built:
        from volumential.fmm.native_driver import _build_list3_by_level_host

        l3_t, l3_s = self.native_plan.traversal_plan.query_list3_pairs(queue=None)
        self._nc_l3_inputs_cache = (
            _build_list3_by_level_host(
                l3_t, l3_s, self.traversal._structural_host["target_boxes"],
                self.geometry.box_levels, self.geometry.n_boxes,
                self.traversal.nlevels,
            )
            if l3_t.size > 0 else None
        )
        self._nc_l3_inputs_built = True
    return self._nc_l3_inputs_cache


def _ensure_nc_l4_inputs_impl(self: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Build and cache host List-4 CSR inputs for Native-C solves."""
    if not self._nc_l4_inputs_built:
        from volumential._runtime.traversal import _pairs_to_csr

        l4_t, l4_s = self.native_plan.traversal_plan.query_list4_pairs(queue=None)
        totp = self.traversal._structural_host["target_or_target_parent_boxes"]
        self._nc_l4_inputs_cache = (
            _pairs_to_csr(totp, l4_t, l4_s)[1:] if l4_t.size > 0 else None
        )
        self._nc_l4_inputs_built = True
    return self._nc_l4_inputs_cache


def _upload_case_mats(
    queue: Any, mats: list[np.ndarray], dt: np.dtype[Any], is_complex: bool
) -> tuple[Any, Any]:
    """Stack and upload real (and optional imag) case-matrix arrays to device."""
    _, cla = _require_pyopencl()
    sk = np.stack(mats, axis=0)
    re_d = cla.to_device(queue, np.ascontiguousarray(np.real(sk), dtype=dt))
    im_d = (
        cla.to_device(queue, np.ascontiguousarray(np.imag(sk), dtype=dt))
        if is_complex else None
    )
    return re_d, im_d


def _upload_list34_level(
    queue: Any, dt: np.dtype[Any], n_tgt: int, st_arr: np.ndarray,
    p_sbox: list[int], p_case: list[int], p_scale: list[float],
    dst_arr: np.ndarray, c_re_d: Any, c_im_d: Any, gidx_d: Any = None,
) -> List34LevelPlan:
    """Upload one List-3/4 CSR level plan to OpenCL device."""
    _, cla = _require_pyopencl()
    st_d = cla.to_device(queue, st_arr)

    def _r(vals: list[Any], vdt: Any) -> Rows:
        return Rows(
            cla.to_device(queue, np.ascontiguousarray(vals, dtype=vdt)), offsets=st_d
        )

    return List34LevelPlan(
        n_tgt_boxes=n_tgt, n_pairs=len(p_sbox), case_mats_t_re_dev=c_re_d,
        case_mats_t_im_dev=c_im_d, pair_sbox_rows=_r(p_sbox, np.int32),
        pair_case_rows=_r(p_case, np.int32), pair_scale_rows=_r(p_scale, dt),
        dst_idx_dev=cla.to_device(queue, dst_arr), box_gidx_dev=gidx_d,
    )


def _launch_list34_opencl(
    queue: Any, tf: str, dt: np.dtype[Any], alloc: Any, plv: List34LevelPlan,
    x_re: Any, x_im: Any, y_re: Any, y_im: Any, n_out: int, *,
    is_complex: bool, accumulate_real: bool, evt: Any,
) -> Any:
    """Launch real or split-complex List-3/4 CSR matvec on OpenCL."""
    cl, cla = _require_pyopencl()
    sp3 = _spec3(dt)
    base = {
        "pair_sbox": plv.pair_sbox_rows, "pair_case": plv.pair_case_rows,
        "pair_scale": plv.pair_scale_rows, "dst_idx": plv.dst_idx_dev,
    }

    def _run(sc: Any, x: Any, m: Any, y: Any, ev: Any) -> Any:
        return _tk.launch_2d(
            sc, queue, tf, n_out, plv.n_tgt_boxes, sp3,
            {"x_src": x, "case_mats_t": m, "y_out": y, **base}, wait_for=[ev],
        )

    if not is_complex:
        sc = _list34_acc_sched if accumulate_real else _list34_ow_sched
        return _run(sc, x_re, plv.case_mats_t_re_dev, y_re, evt)
    assert (
        x_im is not None and y_im is not None and plv.case_mats_t_im_dev is not None
    )
    tmp = cla.zeros(queue, y_re.shape, dtype=dt, allocator=alloc)
    evt = _run(_list34_ow_sched, x_re, plv.case_mats_t_re_dev, y_re, evt)
    evt = _run(_list34_ow_sched, x_im, plv.case_mats_t_im_dev, tmp, evt)
    y_re.add_event(evt)
    tmp.add_event(evt)
    y_re -= tmp
    evt = cl.enqueue_marker(queue, wait_for=collect_events([evt], y_re))
    del tmp
    evt = _run(_list34_ow_sched, x_im, plv.case_mats_t_re_dev, y_im, evt)
    return _run(_list34_acc_sched, x_re, plv.case_mats_t_im_dev, y_im, evt)


def _build_list3_level_plan_impl(
    self: Any, src_lev: int, tboxes_lv: np.ndarray, info_lv: Any
) -> List34LevelPlan | None:
    """Build cached 2:1 adaptive List-3 M2P canonical-offset CSR plan."""
    if src_lev in self._list3_plan_cache:
        return self._list3_plan_cache[src_lev]
    if int(info_lv.count) == 0 or tboxes_lv.size == 0:
        return None
    _, cla = _require_pyopencl()
    d, q = self.dim, self.quad_order
    st_h = np.asarray(to_host(self.queue, info_lv.starts), dtype=np.int64)
    ls_h = np.asarray(to_host(self.queue, info_lv.lists), dtype=np.int32)
    coords, levels = self.geometry.box_coords, self.geometry.box_levels
    s_start = int(self._level_start_box_nrs[src_lev])
    b_s, bas_s = self._root_extent * (0.5**src_lev), self.source_basis_for_level(
        src_lev
    )
    xi_u = 0.5 * leggauss(q)[0]
    gt = np.stack(
        [g.ravel() for g in np.meshgrid(*([xi_u] * d), indexing="ij")], axis=-1
    )

    cmap: dict[tuple[int, ...], int] = {}
    cmats: list[np.ndarray] = []
    pst = np.zeros(int(tboxes_lv.size) + 1, dtype=np.int32)
    psb, pcas, psc = [], [], []
    for it, tb in enumerate(tboxes_lv.tolist()):
        lt, ct = int(levels[tb]), coords[tb]
        for j in range(int(st_h[it]), int(st_h[it + 1])):
            sb = int(ls_h[j])
            dl = int(levels[sb]) - lt
            sr, off, cr = _unequal_rel_offset(ct, coords[sb], dl, d)
            ck = (dl, *off)
            if (cid := cmap.get(ck)) is None:
                cid = len(cmats)
                cmap[ck] = cid
                cmats.append(
                    self._eval_taylor_m2p_kernel_mat(
                        bas_s, cr[None, :] + sr * gt, b_s
                    ).T
                )
            psb.append(sb - s_start)
            pcas.append(cid)
            psc.append(1.0)
        pst[it + 1] = len(psb)
    if not psb:
        return None
    re_d, im_d = _upload_case_mats(
        self.queue, cmats, self.work_dtype, self.is_complex
    )
    g_h = np.ascontiguousarray(
        self._build_canonical_box_gidx(tboxes_lv, is_source=False)
    )
    plan = _upload_list34_level(
        self.queue, self.work_dtype, int(tboxes_lv.size), pst, psb, pcas, psc,
        np.arange(int(tboxes_lv.size), dtype=np.int32), re_d, im_d,
        cla.to_device(self.queue, g_h),
    )
    self._list3_plan_cache[src_lev] = plan
    return plan


def _unwrap_sep_list(sep: Any) -> Any:
    """Unwrap nested criterion list for List-3 traversal inputs."""
    if isinstance(sep, (list, tuple)) and sep and isinstance(sep[0], (list, tuple)):
        return sep[0]
    return sep


def _get_l3_plan(self: Any, slev: int, tboxes_by_lev: Any, ilv: Any) -> Any:
    """Fetch or build cached List-3 level plan for *slev*."""
    if (pl := self._list3_plan_cache.get(slev)) is not None:
        return pl
    tb = np.asarray(to_host(self.queue, tboxes_by_lev[slev]), dtype=np.int32)
    return self._build_list3_level_plan(slev, tb, ilv)


def _eval_multipoles_impl(
    self: Any, target_boxes_by_source_level: Any, from_sep_smaller_by_crit: Any,
    mpole_exps: Any,
) -> StageResult:
    """List 3 M2P: evaluate coarse multipoles at fine target leaves."""
    nc, cplx, nq, dt = (
        self._use_native_c, self.is_complex, self.quad_order**self.dim,
        self.work_dtype,
    )
    sep = _unwrap_sep_list(from_sep_smaller_by_crit)
    evt: Any
    if nc:
        t_s, t0, evt = time.perf_counter(), None, None
        pr = self._pot_zeros("list3 re")
        pi = self._pot_zeros("list3 im") if cplx else None
    else:
        cl, cla = _require_pyopencl()
        t_s, t0 = 0.0, cl.enqueue_marker(self.queue)
        evt = t0
        nt = (int(self.tree.ntargets),)
        pr = cla.zeros(self.queue, nt, dtype=dt, allocator=self._mem_pool)
        pi = (
            cla.zeros(self.queue, nt, dtype=dt, allocator=self._mem_pool)
            if cplx else None
        )

    any_w = False
    if self._unequal_lists.active and _any_pairs(sep):
        any_w = True
        kw_u = {} if nc else {"wait_for": [t0]}
        res_ev = self._unequal_lists.list3(
            target_boxes_by_source_level, sep, _real_levels(mpole_exps, cplx),
            [pr] if pi is None else [pr, pi], **kw_u,
        )
        if not nc:
            evt = res_ev
        sep = []

    for slv, ilv in enumerate(sep):
        if ilv is None or int(getattr(ilv, "count", 0)) == 0:
            continue
        p3 = _get_l3_plan(self, slv, target_boxes_by_source_level, ilv)
        if p3 is None:
            continue
        any_w = True
        if nc:
            from volumential.fmm.taylor_m2l._native_c import (
                run_taylor_list3_level_native_c,
            )

            run_taylor_list3_level_native_c(
                self.queue, p3, mpole_exps[slv], pr, pi, n_q=nq,
                is_complex=cplx, scratch_pool=self._nc_scratch,
            )
            continue
        _, cla = _require_pyopencl()
        assert p3.box_gidx_dev is not None
        sh = (p3.n_tgt_boxes, nq)
        yr = cla.empty(self.queue, sh, dtype=dt, allocator=self._mem_pool)
        yi = (
            cla.empty(self.queue, sh, dtype=dt, allocator=self._mem_pool)
            if cplx else None
        )
        mlv = mpole_exps[slv]
        xr, xi = (mlv.re, mlv.im) if cplx else (mlv, None)
        evt = _launch_list34_opencl(
            self.queue, self.config.transform, dt, self._mem_pool, p3,
            xr, xi, yr, yi, nq, is_complex=cplx, accumulate_real=False, evt=evt,
        )
        sp2 = (("T_val", dt), ("T_out", dt))
        for yb, pb in ((yr, pr), *([(yi, pi)] if cplx else [])):
            evt = _tk.launch_2d(
                _tk.taylor_scatter_box_pot_schedule, self.queue,
                self.config.transform, nq, p3.n_tgt_boxes, sp2,
                {"y_box": yb, "box_gidx": p3.box_gidx_dev, "pot": pb},
                wait_for=[evt],
            )
        del yr, yi

    self._last_stage_zero = not any_w
    if not any_w:
        return self.output_zeros(), None
    if cplx:
        assert pi is not None
        if not nc:
            evt.wait()
        out = _combine_complex_pot(self.queue, pr, pi, self.dtype, on_device=not nc)
    elif nc:
        out = (
            pr if np.dtype(pr.dtype) == self.dtype
            else np.ascontiguousarray(pr, dtype=self.dtype)
        )
    else:
        pr.add_event(evt)
        out = (
            pr if np.dtype(pr.dtype) == self.dtype
            else pr.astype(self.dtype, queue=self.queue)
        )
    if nc:
        return obj_array_1d([out]), _HostTimingFuture(time.perf_counter() - t_s)
    self._mem_pool.free_held()
    return obj_array_1d([out]), _opencl_timing(self.queue, t0, evt)


def _build_list4_device_plan_impl(
    self: Any, level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    starts: BoxIndexArray, lists: BoxIndexArray,
) -> List4DevicePlan | None:
    """Build cached device-CSR plan for 2:1 adaptive List-4 P2L."""
    st_h = np.asarray(to_host(self.queue, starts), dtype=np.int64)
    if st_h.size == 0 or int(st_h[-1]) == 0:
        return None
    ls_h = np.asarray(to_host(self.queue, lists), dtype=np.int32)
    if ls_h.size == 0:
        return None
    _, cla = _require_pyopencl()
    totp_h = np.asarray(
        to_host(self.queue, target_or_target_parent_boxes), dtype=np.int32
    )
    lst_h = np.asarray(
        to_host(self.queue, level_start_target_or_target_parent_box_nrs),
        dtype=np.int64,
    )
    coords, levels = self.geometry.box_coords, self.geometry.box_levels
    d, q = self.dim, self.quad_order
    up_f = float(self.list4_upsampling) if self.list4_upsampling is not None else 1.0
    ref_up, u_nd = list4_upsampling_matrix(q, list4_upsampled_q_order(q, up_f), d)
    g_up = np.ascontiguousarray(0.5 * ref_up.T, dtype=np.float64)

    usb, inv_s = np.unique(ls_h, return_inverse=True)
    sg_d = cla.to_device(
        self.queue,
        np.ascontiguousarray(self._build_canonical_box_gidx(usb, is_source=True)),
    )
    hom = self.parsed_kernel.is_homogeneous and not self._has_varying_orders
    b_unit = self.basis_for_level(0) if hom else None
    cm_sh: dict[tuple[int, ...], int] = {}
    ml_sh: list[np.ndarray] = []
    raw_lvs: list[tuple[Any, ...]] = []

    for lev in range(self.nlevels):
        t0_i, t1_i = int(lst_h[lev]), int(lst_h[lev + 1])
        if t0_i == t1_i:
            continue
        b_t, is_h = self._root_extent * (0.5**lev), self.parsed_kernel.is_homogeneous
        ext = 1.0 if is_h else b_t
        beff = b_unit if b_unit is not None else self.basis_for_level(lev)
        lsc = float(self.parsed_kernel.extent_scale(b_t)) if is_h else 1.0
        lk, l_st = (0 if hom else lev), int(self._level_start_box_nrs[lev])
        cmap = {} if self._has_varying_orders else cm_sh
        cmats: list[np.ndarray] = [] if self._has_varying_orders else ml_sh

        dsts, psts, psb, pcas, psc = [], [0], [], [], []
        for it in range(t0_i, t1_i):
            p0, p1 = int(st_h[it]), int(st_h[it + 1])
            if p0 == p1:
                continue
            tb = int(totp_h[it])
            ct = coords[tb]
            dsts.append(tb - l_st)
            for j in range(p0, p1):
                sb = int(ls_h[j])
                dl = lev - int(levels[sb])
                sr, off, cr = _unequal_rel_offset(coords[sb], ct, dl, d)
                ck = (dl, *off, lk)
                if (cid := cmap.get(ck)) is None:
                    cid = len(cmats)
                    cmap[ck] = cid
                    p2l = self._eval_taylor_p2l_kernel_mat(
                        beff, cr[None, :] + sr * g_up, ext
                    )
                    cmats.append((p2l @ u_nd).T)
                psb.append(int(inv_s[j]))
                pcas.append(cid)
                psc.append(lsc)
            psts.append(len(psb))
        if psb:
            raw_lvs.append((
                lev, np.asarray(dsts, dtype=np.int32),
                np.asarray(psts, dtype=np.int32), psb, pcas, psc,
                cmats if self._has_varying_orders else None,
            ))

    if not raw_lvs:
        return None
    dt = self.work_dtype
    sh_r, sh_i = (
        (None, None) if self._has_varying_orders
        else _upload_case_mats(self.queue, ml_sh, dt, self.is_complex)
    )
    tot_c = 0 if self._has_varying_orders else len(ml_sh)
    f_r, f_i = sh_r, sh_i
    lplans: list[tuple[int, List34LevelPlan]] = []
    for lev, da, sa, sbl, cidl, scl, lm in raw_lvs:
        if lm is not None:
            tot_c += len(lm)
            cr_d, ci_d = _upload_case_mats(self.queue, lm, dt, self.is_complex)
            if f_r is None:
                f_r, f_i = cr_d, ci_d
        else:
            cr_d, ci_d = sh_r, sh_i
        lplans.append((
            lev, _upload_list34_level(
                self.queue, dt, int(da.size), sa, sbl, cidl, scl, da, cr_d, ci_d
            ),
        ))
    assert f_r is not None
    return List4DevicePlan(
        n_src_boxes=int(usb.size), n_cases=tot_c, src_gidx_dev=sg_d,
        case_mats_t_re_dev=f_r, case_mats_t_im_dev=f_i, level_plans=tuple(lplans),
    )


def _get_l4_plan(self: Any, lstarts: Any, totp: Any, starts: Any, lists: Any) -> Any:
    """Fetch or build cached List-4 device plan."""
    ck = (int(lists.size), int(starts.size), int(totp.size))
    if ck not in self._list4_plan_cache:
        self._list4_plan_cache[ck] = self._build_list4_device_plan(
            lstarts, totp, starts, lists
        )
    return self._list4_plan_cache[ck]


def _form_locals_impl(
    self: Any, level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    starts: BoxIndexArray, lists: BoxIndexArray, src_weights: FMMArray,
) -> StageResult:
    """List 4 P2L: form coarse local expansions via cached device-CSR plan."""
    nc, cplx = self._use_native_c, self.is_complex
    t_s = time.perf_counter() if nc else 0.0
    t0 = None if nc else _require_pyopencl()[0].enqueue_marker(self.queue)
    locs = self._stage_level_zeros("list4") if nc else self.local_expansion_zeros()
    if int(lists.size) == 0:
        self._last_stage_zero = True
        return locs, None

    sw_r, sw_i = (
        self._split_real_imag_host(src_weights[0]) if nc
        else self._split_real_imag_dev(src_weights[0].with_queue(self.queue))
    )
    if self._unequal_lists.active:
        kw_u = {} if nc else {"wait_for": [t0, *sw_r.events]}
        evt = self._unequal_lists.list4(
            target_or_target_parent_boxes, starts, lists,
            [sw_r, sw_i] if cplx else [sw_r], _real_levels(locs, cplx), **kw_u,
        )
        self._last_stage_zero = False
        return locs, (
            _HostTimingFuture(time.perf_counter() - t_s) if nc
            else _opencl_timing(self.queue, t0, evt)
        )

    p4 = _get_l4_plan(
        self, level_start_target_or_target_parent_box_nrs,
        target_or_target_parent_boxes, starts, lists,
    )
    if p4 is None:
        self._last_stage_zero = True
        return locs, None

    nq = self.quad_order**self.dim
    if nc:
        from volumential.fmm.taylor_m2l._native_c import run_taylor_list4_native_c

        run_taylor_list4_native_c(
            self.queue, p4, sw_r, sw_i, locs, n_q=nq,
            is_complex=cplx, scratch_pool=self._nc_scratch,
        )
        self._last_stage_zero = False
        return locs, _HostTimingFuture(time.perf_counter() - t_s)

    _, cla = _require_pyopencl()
    dt, sh = self.work_dtype, (p4.n_src_boxes, nq)
    evt: Any = t0
    sp2 = (("T_val", dt), ("T_out", dt))
    xr = cla.empty(self.queue, sh, dtype=dt, allocator=self._mem_pool)
    xi = (
        cla.empty(self.queue, sh, dtype=dt, allocator=self._mem_pool)
        if cplx else None
    )
    for sw_p, xs_p in ((sw_r, xr), *([(sw_i, xi)] if cplx else [])):
        evt = _tk.launch_2d(
            _tk.taylor_gather_box_weights_schedule, self.queue,
            self.config.transform, nq, p4.n_src_boxes, sp2,
            {"src_weights": sw_p, "box_gidx": p4.src_gidx_dev, "x_src": xs_p},
            wait_for=[evt],
        )
    for lev, plv in p4.level_plans:
        ll = locs[lev]
        yr, yi = (ll.re, ll.im) if cplx else (ll, None)
        evt = _launch_list34_opencl(
            self.queue, self.config.transform, dt, self._mem_pool, plv,
            xr, xi, yr, yi, self.n_modes_for_level(lev),
            is_complex=cplx, accumulate_real=True, evt=evt,
        )
        yr.add_event(evt)
        if yi is not None:
            yi.add_event(evt)
    del xr, xi
    self._mem_pool.free_held()
    self._last_stage_zero = False
    return locs, _opencl_timing(self.queue, t0, evt)
