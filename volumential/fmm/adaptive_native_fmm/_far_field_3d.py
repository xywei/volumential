# SPDX-License-Identifier: MIT
"""Shared 3D far-field Loopty dispatchers for adaptive and classical FMM."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm._operators import _M2L3DOperators
from volumential.fmm.adaptive_native_fmm.runtime import _get_adaptive_kernels_mod
from volumential.tree.adaptive import AdaptiveTree


def _active_parents_and_children(
    tree: AdaptiveTree, b0: int, b1: int, *, is_src: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(par_boxes, child_safe, has_pts)`` for active non-leaf parents."""
    if b1 <= b0:
        return None
    starts = tree.src_start if is_src else tree.tgt_start
    ends = tree.src_end if is_src else tree.tgt_end
    cands = np.arange(int(b0), int(b1), dtype=np.int32)
    par_boxes = np.ascontiguousarray(
        cands[(tree.is_leaf[cands] == 0) & (ends[cands] > starts[cands])],
        dtype=np.int32,
    )
    if par_boxes.size == 0:
        return None
    ch = tree.children[par_boxes]
    valid = ch >= 0
    ch_safe = np.ascontiguousarray(np.where(valid, ch, 0), dtype=np.int32)
    has_pts = valid & (ends[ch_safe] > starts[ch_safe])
    return (par_boxes, ch_safe, has_pts) if np.any(has_pts) else None


def _run_adaptive_fmm3d_p2m(
    order: int, nd: int, has_chg: int, has_dip: int, kappa: float,
    root_extent: float, tree: AdaptiveTree,
    sx: np.ndarray, sy: np.ndarray, sz: np.ndarray,
    q_soa: np.ndarray | None, d_soa: np.ndarray | None,
    a_nm: np.ndarray, b_nm: np.ndarray, sec_c: np.ndarray, sub_c: np.ndarray,
    ox: np.ndarray, cx_d: np.ndarray, vx: np.ndarray,
    oy: np.ndarray, cy_d: np.ndarray, vy: np.ndarray,
    oz: np.ndarray, cz_d: np.ndarray, vz: np.ndarray,
    mp: np.ndarray, *, src_leaf_plan: Any | None = None,
) -> None:
    """Execute 3D Laplace/Yukawa adaptive ``P2M`` via canonical Loopty AOT."""
    del src_leaf_plan
    if tree.n_leaves == 0:
        return
    from volumential.fmm.classical_kernels_native.runtime import (
        _EMPTY_F64,
        _f64,
        _f64_1d,
        _get_classical_aot_lib,
        _i64,
    )

    n_sh = (int(order) + 1) ** 2
    h_lvl = np.array([
        float(root_extent) / float(1 << lv) for lv in range(tree.max_depth + 2)
    ])
    _get_classical_aot_lib().classical_fmm3d_p2m_f64(
        1 if float(kappa) > 0.0 else 0, int(order), int(nd), int(has_chg),
        int(has_dip), float(kappa), 0.0, tree.n_leaves, tree.n_src,
        _i64(tree.leaf_boxes), _i64(tree.level), h_lvl, _f64(tree.centers.ravel()),
        _i64(tree.src_start), _i64(tree.src_end), _f64(sx), _f64(sy), _f64(sz),
        _f64_1d(q_soa), _EMPTY_F64, _f64_1d(d_soa), _EMPTY_F64,
        _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
        _i64(ox), _i64(cx_d), _f64(vx), _i64(oy), _i64(cy_d), _f64(vy),
        _i64(oz), _i64(cz_d), _f64(vz), np.empty(tree.n_leaves * 4 * n_sh),
        mp.ravel(), _EMPTY_F64,
    )


def _run_adaptive_fmm3d_shift_level(
    nd: int, b0: int, b1: int, tree: AdaptiveTree, pars: np.ndarray,
    t_m2m: np.ndarray, arr: np.ndarray, *, is_l2l: bool,
) -> None:
    """Execute one 3D Walsh--Hadamard M2M or L2L level via Loopty."""
    sel = _active_parents_and_children(tree, b0, b1, is_src=not is_l2l)
    if sel is None:
        return
    par_b, ch_safe, has_c = sel
    af_k = _get_adaptive_kernels_mod()
    wh8, xor8 = af_k.wh8_and_xor8_tables()
    pars_i32 = np.ascontiguousarray(pars, dtype=np.int32)
    t_mat = np.ascontiguousarray(t_m2m, dtype=np.float64)
    kn = af_k.native_c_adaptive_fmm_kernel(
        "fmm3d_l2l_level" if is_l2l else "fmm3d_m2m_level", "<f8"
    )
    ch_out = np.empty((par_b.size, 8, int(arr.shape[2]))) if is_l2l else None
    c_mask = None if is_l2l else np.ascontiguousarray(has_c.astype(np.float64))
    valid_c = ch_safe[has_c] if is_l2l else None
    for d in range(int(nd)):
        buf = (
            arr[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(arr[:, d, :], np.float64)
        )
        if is_l2l:
            assert ch_out is not None and valid_c is not None
            kn(par_b, wh8, xor8, pars_i32, t_mat, buf, ch_out)
            buf[valid_c] += ch_out[has_c]
        else:
            kn(par_b, ch_safe, c_mask, wh8, xor8, pars_i32, t_mat, buf.copy(), buf)
        if int(nd) > 1:
            arr[:, d, :] = buf


def _run_adaptive_fmm3d_m2m_level(
    order: int, nd: int, is_laplace: int, b0: int, b1: int,
    tree: AdaptiveTree, pars: np.ndarray, t_m2m: np.ndarray, mp: np.ndarray,
) -> None:
    """Execute one 3D adaptive Walsh--Hadamard ``M2M`` level via Loopty."""
    del order, is_laplace
    _run_adaptive_fmm3d_shift_level(nd, b0, b1, tree, pars, t_m2m, mp, is_l2l=False)


def _run_adaptive_fmm3d_l2l_level(
    order: int, nd: int, is_laplace: int, b0: int, b1: int,
    tree: AdaptiveTree, pars: np.ndarray, t_m2m: np.ndarray, loc: np.ndarray,
) -> None:
    """Execute one 3D adaptive Walsh--Hadamard ``L2L`` level via Loopty."""
    del order, is_laplace
    _run_adaptive_fmm3d_shift_level(nd, b0, b1, tree, pars, t_m2m, loc, is_l2l=True)


def _run_adaptive_fmm3d_m2l_axis_pair(
    ax: int, order: int, nd: int, inv_h: float, ops: _M2L3DOperators,
    act_s: np.ndarray, act_t: np.ndarray,
    ps: np.ndarray, psi: np.ndarray, pci: np.ndarray,
    ns_a: np.ndarray, nsi: np.ndarray, nci: np.ndarray,
    mp: np.ndarray, loc: np.ndarray,
) -> int:
    """Execute one 3D 6-cone plane-wave ``M2L`` axis pair via canonical Loopty."""
    del order
    n_act_s, n_act_t = int(act_s.size), int(act_t.size)
    if n_act_s == 0 or n_act_t == 0:
        return 0
    from loopty import Rows

    from volumential.fmm.classical_kernels_native._scalar_native import (
        _pack_wigner_rows,
    )
    from volumential.fmm.classical_kernels_native.runtime import (
        _f64,
        _get_classical_native_kernel,
        _i64,
    )

    nd_i, n_sh, n_exp = int(nd), int(ops.n_sh), int(ops.mode_counts[ax])
    ncr, nci_c = int(ops.n_ch_re), int(ops.n_ch) - int(ops.n_ch_re)
    ns_p, nt_p = ((n_act_s + 3) // 4) * 4, ((n_act_t + 3) // 4) * 4
    n_bts, n_btt = nd_i * (ns_p // 4), nd_i * (nt_p // 4)
    ring_m = Rows(
        np.arange(n_exp, dtype=np.int32), offsets=_i64(ops.ring_starts[ax])
    )
    m_pad = np.zeros((ns_p, nd_i, n_sh))
    m_pad[:n_act_s] = mp[act_s]
    m_sub = np.ascontiguousarray(
        m_pad.reshape(ns_p // 4, 4, nd_i, n_sh)
        .transpose(2, 0, 3, 1)
        .reshape(n_bts, n_sh, 4)
    )
    w_col = w_fwd = w_bwd = None
    if ax != 0:
        w_col, wv = _pack_wigner_rows(
            ops.deg_meta,
            ops.w_z2y if ax == 1 else ops.w_z2x,
            ops.w_y2z if ax == 1 else ops.w_x2z,
        )
        w_fwd, w_bwd = wv[0], wv[1]
        m_rot = np.empty_like(m_sub)
        _get_classical_native_kernel("fmm3d_real_wrot_nd", parallel=n_bts >= 8)(
            w_fwd, w_col, m_sub, m_rot
        )
        m_sub = m_rot
    ep_r, ep_i, en_r, en_i = (np.empty((nd_i, ns_p, n_exp)) for _ in range(4))
    _get_classical_native_kernel("fmm3d_real_m2e_nd", parallel=n_bts >= 8)(
        m_sub, _f64(ops.rad_even_val[:ncr].transpose(1, 0, 2)),
        np.ascontiguousarray(ops.rad_even_col[:ncr], np.int32),
        _f64(ops.rad_odd_val[:ncr].transpose(1, 0, 2)),
        np.ascontiguousarray(ops.rad_odd_col[:ncr], np.int32),
        _f64(ops.rad_even_val[ncr:].transpose(1, 0, 2)),
        np.ascontiguousarray(ops.rad_even_col[ncr:], np.int32),
        _f64(ops.rad_odd_val[ncr:].transpose(1, 0, 2)),
        np.ascontiguousarray(ops.rad_odd_col[ncr:], np.int32),
        ring_m, ops.az_m2e_re[ax], ops.az_m2e_im[ax],
        *(b.reshape(n_bts, 4, n_exp) for b in (ep_r, ep_i, en_r, en_i)),
    )
    ps_l, ns_l = _i64(ps), _i64(ns_a)
    if nt_p != n_act_t:
        pad = nt_p - n_act_t
        ps_l = np.concatenate([ps_l, np.full(pad, ps_l[-1], np.int64)])
        ns_l = np.concatenate([ns_l, np.full(pad, ns_l[-1], np.int64)])
    vp_r, vp_i, vn_r, vn_i = (np.empty((nd_i, nt_p, n_exp)) for _ in range(4))
    _get_classical_native_kernel("fmm3d_real_e2e_nd", parallel=nt_p * nd_i >= 32)(
        ep_r, ep_i, en_r, en_i,
        ops.shift_re[2 * ax], ops.shift_im[2 * ax],
        ops.shift_re[2 * ax + 1], ops.shift_im[2 * ax + 1],
        Rows(np.ascontiguousarray(psi, np.int32), offsets=ps_l),
        Rows(np.ascontiguousarray(pci, np.int32), offsets=ps_l),
        Rows(np.ascontiguousarray(nsi, np.int32), offsets=ns_l),
        Rows(np.ascontiguousarray(nci, np.int32), offsets=ns_l),
        vp_r, vp_i, vn_r, vn_i,
    )
    az_r, az_i = (np.zeros((n_exp, max(ncr, nci_c))) for _ in range(2))
    az_r[:, :ncr], az_i[:, :nci_c] = ops.az_e2l[ax][:, :ncr], ops.az_e2l[ax][:, ncr:]
    is_im = ops.ch_is_imag[ops.sh_to_ch] >= 0.5
    sh_slot = np.ascontiguousarray(
        is_im.astype(np.int32) * 2 + (ops.sh_z_par <= 0.0).astype(np.int32), np.int32
    )
    sh_c = np.ascontiguousarray(
        np.where(is_im, ops.sh_to_ch - ncr, ops.sh_to_ch), np.int32
    )
    l_rot = np.empty((n_btt, n_sh, 4))
    _get_classical_native_kernel("fmm3d_real_e2l_nd", parallel=n_btt >= 8)(
        *(b.reshape(n_btt, 4, n_exp) for b in (vp_r, vp_i, vn_r, vn_i)),
        ring_m, az_r, az_i, ops.rad_e2l_val, sh_slot, sh_c, l_rot,
    )
    if ax != 0:
        l_out = np.empty_like(l_rot)
        _get_classical_native_kernel("fmm3d_real_wrot_nd", parallel=n_btt >= 8)(
            w_bwd, w_col, l_rot, l_out
        )
        l_rot = l_out
    loc[act_t] += float(inv_h) * (
        l_rot.reshape(nd_i, nt_p // 4, n_sh, 4)
        .transpose(1, 3, 0, 2)
        .reshape(nt_p, nd_i, n_sh)[:n_act_t]
    )
    return 0
