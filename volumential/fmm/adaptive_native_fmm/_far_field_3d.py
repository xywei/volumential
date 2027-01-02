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
    st, en = (
        (tree.src_start, tree.src_end) if is_src else (tree.tgt_start, tree.tgt_end)
    )
    cands = np.arange(int(b0), int(b1), dtype=np.int32)
    par_b = np.ascontiguousarray(
        cands[(tree.is_leaf[cands] == 0) & (en[cands] > st[cands])], np.int32
    )
    if par_b.size == 0:
        return None
    ch = tree.children[par_b]
    valid = ch >= 0
    ch_safe = np.ascontiguousarray(np.where(valid, ch, 0), np.int32)
    has_pts = valid & (en[ch_safe] > st[ch_safe])
    return (par_b, ch_safe, has_pts) if np.any(has_pts) else None


def _pack_w4(arr: np.ndarray, n_pad: int) -> np.ndarray:
    """Pack ``(n_b, nd, n_sh)`` into ``(nd * n_pad // 4, n_sh, 4)``."""
    n_b, nd, n_sh = arr.shape
    if n_pad != n_b:
        buf = np.zeros((n_pad, nd, n_sh))
        buf[:n_b] = arr
        arr = buf
    return np.ascontiguousarray(
        arr.reshape(n_pad // 4, 4, nd, n_sh)
        .transpose(2, 0, 3, 1)
        .reshape(nd * (n_pad // 4), n_sh, 4)
    )


def _unpack_w4(out: np.ndarray, nd: int, n_pad: int, n_b: int) -> np.ndarray:
    """Unpack ``(nd * n_pad // 4, n_sh, 4)`` back to ``(n_b, nd, n_sh)``."""
    n_sh = int(out.shape[1])
    return (
        out.reshape(nd, n_pad // 4, n_sh, 4)
        .transpose(1, 3, 0, 2)
        .reshape(n_pad, nd, n_sh)[:n_b]
    )


def _prep_real_m2l_tables(
    ops: _M2L3DOperators,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Return ``(rad_args, sh_slot, sh_c)`` for 3D real M2E/E2L kernels."""
    ncr = int(ops.n_ch_re)
    rad_args = (
        np.ascontiguousarray(ops.rad_even_val[:ncr].transpose(1, 0, 2), np.float64),
        np.ascontiguousarray(ops.rad_even_col[:ncr], np.int32),
        np.ascontiguousarray(ops.rad_odd_val[:ncr].transpose(1, 0, 2), np.float64),
        np.ascontiguousarray(ops.rad_odd_col[:ncr], np.int32),
        np.ascontiguousarray(ops.rad_even_val[ncr:].transpose(1, 0, 2), np.float64),
        np.ascontiguousarray(ops.rad_even_col[ncr:], np.int32),
        np.ascontiguousarray(ops.rad_odd_val[ncr:].transpose(1, 0, 2), np.float64),
        np.ascontiguousarray(ops.rad_odd_col[ncr:], np.int32),
    )
    is_im = ops.ch_is_imag[ops.sh_to_ch] >= 0.5
    sh_slot = np.ascontiguousarray(
        is_im.astype(np.int32) * 2 + (ops.sh_z_par <= 0.0).astype(np.int32), np.int32
    )
    sh_c = np.ascontiguousarray(
        np.where(is_im, ops.sh_to_ch - ncr, ops.sh_to_ch), np.int32
    )
    return rad_args, sh_slot, sh_c


def _pack_wigner_rows(
    deg_meta: np.ndarray, *w_mats: np.ndarray
) -> tuple[Any, list[Any]]:
    """Pack block-diagonal Wigner rotation matrices into exact ragged ``Rows``."""
    from loopty import Rows

    n_sh = int(deg_meta.shape[0])
    w_offs = np.zeros(n_sh + 1, np.int64)
    np.cumsum(deg_meta[:, 1], out=w_offs[1:])
    cols = np.ascontiguousarray(
        np.concatenate([
            np.arange(
                int(deg_meta[r, 0]), int(deg_meta[r, 0]) + int(deg_meta[r, 1]),
                dtype=np.int32,
            )
            for r in range(n_sh)
        ]),
        np.int32,
    )
    vals = [
        Rows(
            np.ascontiguousarray(
                np.concatenate([wm[r, : int(deg_meta[r, 1])] for r in range(n_sh)]),
                np.float64,
            ),
            offsets=w_offs,
        )
        for wm in w_mats
    ]
    return Rows(cols, offsets=w_offs), vals


def _build_real_m2l_axis_step(
    ops: _M2L3DOperators, ax: int, entry: tuple[np.ndarray, ...], nd: int,
    inv_h: float, rad_args: tuple[np.ndarray, ...], sh_slot: np.ndarray,
    sh_c: np.ndarray, w_col: Any, w_fwd: Any, w_bwd: Any, *, chunk_t: int = 256,
) -> dict[str, Any] | None:
    """Build a pre-bound 3D real plane-wave M2L step for one axis pair."""
    act_s, act_t, ps, psi, pci, ns_a, nsi, nci_a = entry
    n_act_s, n_act_t = int(act_s.size), int(act_t.size)
    if n_act_s == 0 or n_act_t == 0:
        return None
    from loopty import Rows

    from volumential.fmm.classical_kernels_native.runtime import (
        _get_classical_native_kernel,
        _i64,
    )

    n_sh, n_exp = int(ops.n_sh), int(ops.mode_counts[ax])
    ncr, nci = int(ops.n_ch_re), int(ops.n_ch) - int(ops.n_ch_re)
    ns_pad = ((n_act_s + 3) // 4) * 4
    n_bt_s = nd * (ns_pad // 4)
    ring_m = Rows(
        np.arange(n_exp, dtype=np.int32), offsets=_i64(ops.ring_starts[ax])
    )
    az_re, az_im = (np.zeros((n_exp, max(ncr, nci))) for _ in range(2))
    az_re[:, :ncr], az_im[:, :nci] = ops.az_e2l[ax][:, :ncr], ops.az_e2l[ax][:, ncr:]
    m_sub = np.empty((n_bt_s, n_sh, 4))
    m_rot = np.empty((n_bt_s, n_sh, 4)) if ax != 0 else None
    b_wf = (
        _get_classical_native_kernel(
            "fmm3d_real_wrot_nd", parallel=n_bt_s >= 8
        ).bind(w_fwd, w_col, m_sub, m_rot)
        if ax != 0 else None
    )
    ep_r, ep_i, en_r, en_i = (np.empty((nd, ns_pad, n_exp)) for _ in range(4))
    b_m2e = _get_classical_native_kernel(
        "fmm3d_real_m2e_nd", parallel=n_bt_s >= 8
    ).bind(
        m_rot if m_rot is not None else m_sub, *rad_args, ring_m,
        ops.az_m2e_re[ax], ops.az_m2e_im[ax],
        *(b.reshape(n_bt_s, 4, n_exp) for b in (ep_r, ep_i, en_r, en_i)),
    )
    chunks = []
    step_t = n_act_t if chunk_t <= 0 else min(n_act_t, chunk_t)
    for t0 in range(0, n_act_t, step_t):
        t1 = min(t0 + step_t, n_act_t)
        nt_c = t1 - t0
        nt_pad = ((nt_c + 3) // 4) * 4
        n_bt_t = nd * (nt_pad // 4)
        ps0, ps1, ns0, ns1 = int(ps[t0]), int(ps[t1]), int(ns_a[t0]), int(ns_a[t1])
        ps_l, ns_l = _i64(ps[t0 : t1 + 1] - ps0), _i64(ns_a[t0 : t1 + 1] - ns0)
        if nt_pad != nt_c:
            pad_n = nt_pad - nt_c
            ps_l = np.concatenate([ps_l, np.full(pad_n, ps_l[-1], np.int64)])
            ns_l = np.concatenate([ns_l, np.full(pad_n, ns_l[-1], np.int64)])
        vp_r, vp_i, vn_r, vn_i = (np.empty((nd, nt_pad, n_exp)) for _ in range(4))
        l_rot = np.empty((n_bt_t, n_sh, 4))
        l_out = np.empty((n_bt_t, n_sh, 4)) if ax != 0 else None
        rows_e2e = tuple(
            Rows(np.ascontiguousarray(a[s0:s1], np.int32), offsets=loc)
            for a, s0, s1, loc in (
                (psi, ps0, ps1, ps_l), (pci, ps0, ps1, ps_l),
                (nsi, ns0, ns1, ns_l), (nci_a, ns0, ns1, ns_l),
            )
        )
        b_e2e = _get_classical_native_kernel(
            "fmm3d_real_e2e_nd", parallel=(nt_pad * nd) >= 32
        ).bind(
            ep_r, ep_i, en_r, en_i,
            ops.shift_re[2 * ax], ops.shift_im[2 * ax],
            ops.shift_re[2 * ax + 1], ops.shift_im[2 * ax + 1],
            *rows_e2e, vp_r, vp_i, vn_r, vn_i,
        )
        b_e2l = _get_classical_native_kernel(
            "fmm3d_real_e2l_nd", parallel=n_bt_t >= 8
        ).bind(
            *(b.reshape(n_bt_t, 4, n_exp) for b in (vp_r, vp_i, vn_r, vn_i)),
            ring_m, az_re, az_im, ops.rad_e2l_val, sh_slot, sh_c, l_rot,
        )
        b_wb = (
            _get_classical_native_kernel(
                "fmm3d_real_wrot_nd", parallel=n_bt_t >= 8
            ).bind(w_bwd, w_col, l_rot, l_out)
            if ax != 0 else None
        )
        chunks.append((
            b_e2e, b_e2l, b_wb, l_out if l_out is not None else l_rot,
            act_t[t0:t1], nt_c, nt_pad,
        ))
    return {
        "act_s": act_s, "ns_pad": ns_pad, "inv_h": float(inv_h), "m_sub": m_sub,
        "b_wrot_fwd": b_wf, "b_m2e": b_m2e, "chunks": chunks,
    }


def _exec_real_m2l_step(
    step: dict[str, Any], nd: int, mp: np.ndarray, loc: np.ndarray
) -> None:
    """Execute one pre-bound 3D real plane-wave M2L axis step."""
    step["m_sub"][:] = _pack_w4(mp[step["act_s"]], step["ns_pad"])
    if step["b_wrot_fwd"] is not None:
        step["b_wrot_fwd"]()
    step["b_m2e"]()
    for b_e2e, b_e2l, b_wb, out_b, act_t, nt_c, nt_pad in step["chunks"]:
        b_e2e()
        b_e2l()
        if b_wb is not None:
            b_wb()
        loc[act_t] += step["inv_h"] * _unpack_w4(out_b, nd, nt_pad, nt_c)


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
        _f64,
        _f64_1d,
        _get_classical_lir_stage,
        _i64,
    )

    del has_chg, has_dip
    n_sh = (int(order) + 1) ** 2
    h_lvl = np.array([
        float(root_extent) / float(1 << lv) for lv in range(tree.max_depth + 2)
    ])
    leaf_b = _i64(tree.leaf_boxes)
    opt_kw: dict[str, Any] = {}
    if q_soa is not None:
        opt_kw["qr"] = _f64_1d(q_soa)
    if d_soa is not None:
        opt_kw["dr"] = _f64_1d(d_soa)
    fn = _get_classical_lir_stage(
        "fmm3d_src",
        qr=True if q_soa is not None else None,
        qi=None,
        dr=True if d_soa is not None else None,
        di=None,
        out_i=None,
    )
    fn(
        pde_kind=1 if float(kappa) > 0.0 else 0, is_p2l=0, p=int(order),
        nd=int(nd), kr=float(kappa), ki=0.0, n_tbox=tree.n_leaves,
        n_src=tree.n_src, tgt_boxes=leaf_b, level=_i64(tree.level),
        h_lvl=h_lvl, centers=_f64(tree.centers.ravel()),
        src_start=_i64(tree.src_start), src_end=_i64(tree.src_end),
        pair_offs=np.arange(tree.n_leaves + 1, dtype=np.int64),
        pair_src=leaf_b, sx=_f64(sx), sy=_f64(sy), sz=_f64(sz),
        a_nm=_f64(a_nm), b_nm=_f64(b_nm), sec_c=_f64(sec_c), sub_c=_f64(sub_c),
        dx_o=_i64(ox), dx_c=_i64(cx_d), dx_v=_f64(vx), dy_o=_i64(oy),
        dy_c=_i64(cy_d), dy_v=_f64(vy), dz_o=_i64(oz), dz_c=_i64(cz_d),
        dz_v=_f64(vz), ws=np.empty(tree.n_leaves * 4 * n_sh),
        out_r=mp.ravel(), **opt_kw,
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
    pars_i32, t_mat = np.ascontiguousarray(pars, np.int32), np.ascontiguousarray(
        t_m2m, np.float64
    )
    kn = af_k.native_c_adaptive_fmm_kernel(
        "fmm3d_l2l_level" if is_l2l else "fmm3d_m2m_level", "<f8"
    )
    ch_out = np.empty((par_b.size, 8, int(arr.shape[2]))) if is_l2l else None
    c_mask = None if is_l2l else np.ascontiguousarray(has_c.astype(np.float64))
    valid_c = ch_safe[has_c] if is_l2l else None
    for d in range(int(nd)):
        buf = arr[:, 0, :] if int(nd) == 1 else np.ascontiguousarray(arr[:, d, :])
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
    rad_args, sh_slot, sh_c = _prep_real_m2l_tables(ops)
    w_col = w_fwd = w_bwd = None
    if ax != 0:
        w_col, wv = _pack_wigner_rows(
            ops.deg_meta, ops.w_z2y if ax == 1 else ops.w_z2x,
            ops.w_y2z if ax == 1 else ops.w_x2z,
        )
        w_fwd, w_bwd = wv[0], wv[1]
    step = _build_real_m2l_axis_step(
        ops, ax, (act_s, act_t, ps, psi, pci, ns_a, nsi, nci), int(nd), inv_h,
        rad_args, sh_slot, sh_c, w_col, w_fwd, w_bwd, chunk_t=0,
    )
    if step is not None:
        _exec_real_m2l_step(step, int(nd), mp, loc)
    return 0
