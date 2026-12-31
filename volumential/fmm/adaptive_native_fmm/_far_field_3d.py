# SPDX-License-Identifier: MIT
"""Shared 3D far-field Loopty dispatchers for adaptive and classical FMM."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm._operators import _M2L3DOperators
from volumential.fmm.adaptive_native_fmm.runtime import (
    _build_leaf_point_plan,
    _get_adaptive_kernels_mod,
    _LeafPointPlan,
)
from volumential.tree.adaptive import AdaptiveTree


def _gather_lp(arr: np.ndarray, lp: _LeafPointPlan) -> np.ndarray:
    """Gather *arr* into leaf-contiguous ``float64`` order for *lp*."""
    if lp.is_contiguous:
        return np.ascontiguousarray(arr, dtype=np.float64)
    assert lp.gather_idx is not None
    return np.ascontiguousarray(arr[lp.gather_idx], dtype=np.float64)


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


def _build_m2l_3d_axis_step(
    ax: int,
    inv_h: float,
    ops: _M2L3DOperators,
    w_col_idx: np.ndarray,
    act_s: np.ndarray,
    act_t: np.ndarray,
    ps: np.ndarray,
    psi: np.ndarray,
    pci: np.ndarray,
    ns_a: np.ndarray,
    nsi: np.ndarray,
    nci: np.ndarray,
) -> dict[str, Any] | None:
    """Pre-bind one 3D 6-cone plane-wave M2L axis pair to reusable buffers."""
    n_act_s, n_act_t = int(act_s.size), int(act_t.size)
    if n_act_s == 0 or n_act_t == 0:
        return None
    from loopty import Rows

    af_k = _get_adaptive_kernels_mod()
    n_sh, n_ch, n_lam = int(ops.n_sh), int(ops.n_ch), int(ops.n_lam)
    n_ch_re, n_ch_im = int(ops.n_ch_re), int(ops.n_ch_im)
    n_exp, par_s = int(ops.mode_counts[ax]), n_act_s >= 32
    ch_im_f = np.ascontiguousarray(ops.ch_is_imag, dtype=np.float64)
    w_fwd = None if ax == 0 else (ops.w_z2y if ax == 1 else ops.w_z2x)
    w_bwd = None if ax == 0 else (ops.w_y2z if ax == 1 else ops.w_x2z)
    ring_rows = Rows(
        np.arange(n_exp, dtype=np.int32),
        offsets=np.ascontiguousarray(ops.ring_starts[ax], dtype=np.int64),
    )

    m_sub = np.empty((n_act_s, n_sh), dtype=np.float64)
    m_rot = np.empty((n_act_s, n_sh), dtype=np.float64) if ax != 0 else None
    b_wf = (
        af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_wigner_rot", "<f8", parallel=par_s
        ).bind(w_fwd, w_col_idx, m_sub, m_rot)
        if ax != 0
        else None
    )
    wp, wn = (np.empty((n_act_s, n_lam, n_ch)) for _ in range(2))
    wp_re, wn_re = (np.empty((n_act_s, n_lam, n_ch_re)) for _ in range(2))
    wp_im, wn_im = (np.empty((n_act_s, n_lam, n_ch_im)) for _ in range(2))
    ep_re, ep_im, en_re, en_im = (
        np.empty((n_act_s, n_exp)) for _ in range(4)
    )
    b_rad = af_k.native_c_adaptive_fmm_kernel(
        "fmm3d_m2e_rad", "<f8", parallel=par_s
    ).bind(
        m_rot if m_rot is not None else m_sub,
        ops.rad_even_val, ops.rad_even_col, ops.rad_odd_val, ops.rad_odd_col,
        wp, wn,
    )
    b_az = af_k.native_c_adaptive_fmm_kernel(
        "fmm3d_m2e_az", "<f8", parallel=par_s
    ).bind(
        wp_re, wp_im, wn_re, wn_im, ops.ring_of_mode[ax],
        ops.az_m2e_re[ax], ops.az_m2e_im[ax], ep_re, ep_im, en_re, en_im,
    )

    chunks: list[dict[str, Any]] = []
    chunk_t = min(n_act_t, 256)
    for t0 in range(0, n_act_t, chunk_t):
        t1 = min(t0 + chunk_t, n_act_t)
        nt_c, par_t = t1 - t0, (t1 - t0) >= 32
        ps0, ps1, ns0, ns1 = (
            int(ps[t0]), int(ps[t1]), int(ns_a[t0]), int(ns_a[t1])
        )
        ps_l = np.ascontiguousarray(ps[t0 : t1 + 1] - ps0, dtype=np.int64)
        ns_l = np.ascontiguousarray(ns_a[t0 : t1 + 1] - ns0, dtype=np.int64)
        vp_r, vp_i, vn_r, vn_i = (np.empty((nt_c, n_exp)) for _ in range(4))
        t_ev, t_od = (np.empty((nt_c, n_lam, n_ch)) for _ in range(2))
        l_rot = np.empty((nt_c, n_sh))
        l_out = np.empty((nt_c, n_sh)) if ax != 0 else None
        r_psi = Rows(
            np.ascontiguousarray(psi[ps0:ps1], dtype=np.int32), offsets=ps_l
        )
        r_pci = Rows(
            np.ascontiguousarray(pci[ps0:ps1], dtype=np.int32), offsets=ps_l
        )
        r_nsi = Rows(
            np.ascontiguousarray(nsi[ns0:ns1], dtype=np.int32), offsets=ns_l
        )
        r_nci = Rows(
            np.ascontiguousarray(nci[ns0:ns1], dtype=np.int32), offsets=ns_l
        )
        chunks.append({
            "b_e2e": af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_e2e_cone", "<f8", parallel=par_t
            ).bind(
                ep_re, ep_im, en_re, en_im,
                ops.shift_re[2 * ax], ops.shift_im[2 * ax],
                ops.shift_re[2 * ax + 1], ops.shift_im[2 * ax + 1],
                r_psi, r_pci, r_nsi, r_nci, vp_r, vp_i, vn_r, vn_i,
            ),
            "b_e2l_az": af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_e2l_az", "<f8", parallel=par_t
            ).bind(
                vp_r, vp_i, vn_r, vn_i, ring_rows, ops.az_e2l[ax], ch_im_f,
                t_ev, t_od,
            ),
            "b_e2l_rad": af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_e2l_rad", "<f8", parallel=par_t
            ).bind(
                t_ev, t_od, ops.rad_e2l_val, ops.sh_to_ch, ops.sh_z_par, l_rot,
            ),
            "b_wrot_bwd": (
                af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_wigner_rot", "<f8", parallel=par_t
                ).bind(w_bwd, w_col_idx, l_rot, l_out)
                if ax != 0
                else None
            ),
            "out_buf": l_out if l_out is not None else l_rot,
            "act_t": act_t[t0:t1],
        })
    return {
        "act_s": act_s, "inv_h": float(inv_h), "n_ch_re": n_ch_re, "m_sub": m_sub,
        "wp": wp, "wn": wn, "wp_re": wp_re, "wp_im": wp_im, "wn_re": wn_re,
        "wn_im": wn_im, "b_wrot_fwd": b_wf, "b_m2e_rad": b_rad, "b_m2e_az": b_az,
        "chunks": chunks,
    }


def _run_m2l_3d_axis_step(
    step: dict[str, Any], mp_d: np.ndarray, loc_d: np.ndarray
) -> None:
    """Execute one pre-bound 3D 6-cone plane-wave M2L axis step."""
    step["m_sub"][:] = mp_d[step["act_s"]]
    if step["b_wrot_fwd"] is not None:
        step["b_wrot_fwd"]()
    step["b_m2e_rad"]()
    n_re = step["n_ch_re"]
    step["wp_re"][:] = step["wp"][:, :, :n_re]
    step["wp_im"][:] = step["wp"][:, :, n_re:]
    step["wn_re"][:] = step["wn"][:, :, :n_re]
    step["wn_im"][:] = step["wn"][:, :, n_re:]
    step["b_m2e_az"]()
    inv_h_f = step["inv_h"]
    for ch_s in step["chunks"]:
        ch_s["b_e2e"]()
        ch_s["b_e2l_az"]()
        ch_s["b_e2l_rad"]()
        if ch_s["b_wrot_bwd"] is not None:
            ch_s["b_wrot_bwd"]()
        loc_d[ch_s["act_t"]] += inv_h_f * ch_s["out_buf"]


def _run_adaptive_fmm3d_p2m(
    order: int, nd: int, has_chg: int, has_dip: int, kappa: float,
    root_extent: float, tree: AdaptiveTree,
    sx: np.ndarray, sy: np.ndarray, sz: np.ndarray,
    q_soa: np.ndarray | None, d_soa: np.ndarray | None,
    a_nm: np.ndarray, b_nm: np.ndarray, sec_c: np.ndarray, sub_c: np.ndarray,
    ox: np.ndarray, cx_d: np.ndarray, vx: np.ndarray,
    oy: np.ndarray, cy_d: np.ndarray, vy: np.ndarray,
    oz: np.ndarray, cz_d: np.ndarray, vz: np.ndarray,
    mp: np.ndarray, *, src_leaf_plan: _LeafPointPlan | None = None,
) -> None:
    """Execute 3D Laplace/Yukawa adaptive ``P2M`` via Loopty Native-C kernels."""
    del a_nm, b_nm, sec_c, sub_c, ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz
    from loopty import Rows

    af_k = _get_adaptive_kernels_mod()
    lp = (
        src_leaf_plan
        if src_leaf_plan is not None
        else _build_leaf_point_plan(tree, is_src=True)
    )
    if lp.leaf_boxes.size == 0:
        return
    tbls = af_k.schmidt_adaptive_tables(int(order))
    x_v, y_v, z_v = _gather_lp(sx, lp), _gather_lp(sy, lp), _gather_lp(sz, lp)
    x_r, y_r, z_r = (Rows(v, offsets=lp.offsets) for v in (x_v, y_v, z_v))
    use_chg = bool(has_chg) and q_soa is not None
    use_dip = bool(has_dip) and d_soa is not None
    kappa_f = float(kappa)

    for d in range(int(nd)):
        mp_d = (
            mp[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(mp[:, d, :], dtype=np.float64)
        )
        if kappa_f == 0.0:
            kn_chg = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_p2m_laplace_chg", "<f8"
            )
            dummy_mil = af_k.miller_3d_cf_coefs(1)

            def _run_lap(
                vals: np.ndarray, out_mp: np.ndarray,
                _kn: Any = kn_chg, _mil: np.ndarray = dummy_mil,
            ) -> None:
                _kn(
                    lp.leaf_boxes, lp.cx, lp.cy, lp.cz, lp.inv_h, x_r, y_r, z_r,
                    Rows(_gather_lp(vals, lp), offsets=lp.offsets),
                    tbls["a_mat"], tbls["b_mat"], tbls["sec_shift"], _mil,
                    tbls["sh_cos"], tbls["sh_sin"], 0.0, out_mp,
                )

            if use_chg and q_soa is not None:
                _run_lap(q_soa[d], mp_d)
            if use_dip and d_soa is not None:
                mx, my, mz = (np.zeros_like(mp_d) for _ in range(3))
                for axis, m_buf in enumerate((mx, my, mz)):
                    _run_lap(d_soa[d, axis], m_buf)
                af_k.native_c_adaptive_fmm_kernel("fmm3d_apply_diff_add", "<f8")(
                    lp.leaf_boxes, lp.inv_h, mx, my, mz,
                    tbls["dx_c0"], tbls["dx_c1"], tbls["dx_v0"], tbls["dx_v1"],
                    tbls["dy_c0"], tbls["dy_c1"], tbls["dy_v0"], tbls["dy_v1"],
                    tbls["dz_c0"], tbls["dz_v0"], mp_d,
                )
        else:
            h_max = float(root_extent) / float(1 << lp.min_leaf_level)
            n_mil = af_k.compute_miller_start(
                int(order) + int(use_dip), kappa_f * 0.5 * math.sqrt(3.0) * h_max
            )
            miller_c = af_k.miller_3d_cf_coefs(n_mil)
            if use_chg and not use_dip and q_soa is not None:
                af_k.native_c_adaptive_fmm_kernel("fmm3d_p2m_yukawa_chg", "<f8")(
                    lp.leaf_boxes, lp.cx, lp.cy, lp.cz, lp.inv_h, x_r, y_r, z_r,
                    Rows(_gather_lp(q_soa[d], lp), offsets=lp.offsets),
                    tbls["a_mat"], tbls["b_mat"], tbls["sec_shift"], miller_c,
                    tbls["sh_cos"], tbls["sh_sin"], kappa_f, mp_d,
                )
            else:
                z0 = np.zeros_like(x_v)
                q_v = (
                    _gather_lp(q_soa[d], lp)
                    if (use_chg and q_soa is not None)
                    else z0
                )
                dx_v, dy_v, dz_v = (
                    tuple(_gather_lp(d_soa[d, a], lp) for a in range(3))
                    if (use_dip and d_soa is not None)
                    else (z0, z0, z0)
                )
                g2 = np.ascontiguousarray(
                    (kappa_f / lp.inv_h) ** 2, dtype=np.float64
                )
                af_k.native_c_adaptive_fmm_kernel("fmm3d_p2m_yukawa_full", "<f8")(
                    lp.leaf_boxes, lp.cx, lp.cy, lp.cz, lp.inv_h, g2,
                    x_r, y_r, z_r, Rows(q_v, offsets=lp.offsets),
                    Rows(dx_v, offsets=lp.offsets), Rows(dy_v, offsets=lp.offsets),
                    Rows(dz_v, offsets=lp.offsets),
                    tbls["a_mat"], tbls["b_mat"], tbls["sec_shift"], miller_c,
                    tbls["sh_cos"], tbls["sh_sin"], tbls["deg_of_sh"],
                    tbls["inv_2n3"], tbls["dx_c0"], tbls["dx_c1"], tbls["dx_v0"],
                    tbls["dx_v1"], tbls["dy_c0"], tbls["dy_c1"], tbls["dy_v0"],
                    tbls["dy_v1"], tbls["dz_c0"], tbls["dz_v0"],
                    kappa_f, float(use_chg), float(use_dip), mp_d,
                )
        if int(nd) > 1:
            mp[:, d, :] = mp_d


def _run_adaptive_fmm3d_m2m_level(
    order: int, nd: int, is_laplace: int, b0: int, b1: int,
    tree: AdaptiveTree, pars: np.ndarray, t_m2m: np.ndarray, mp: np.ndarray,
) -> None:
    """Execute one 3D adaptive Walsh--Hadamard ``M2M`` level via Loopty."""
    del order, is_laplace
    sel = _active_parents_and_children(tree, b0, b1, is_src=True)
    if sel is None:
        return
    par_b, ch_safe, has_src = sel
    af_k = _get_adaptive_kernels_mod()
    wh8, xor8 = af_k.wh8_and_xor8_tables()
    pars_i32 = np.ascontiguousarray(pars, dtype=np.int32)
    t_mat = np.ascontiguousarray(t_m2m, dtype=np.float64)
    c_mask = np.ascontiguousarray(has_src.astype(np.float64))
    kn = af_k.native_c_adaptive_fmm_kernel("fmm3d_m2m_level", "<f8")
    for d in range(int(nd)):
        mp_d = (
            mp[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(mp[:, d, :], dtype=np.float64)
        )
        kn(par_b, ch_safe, c_mask, wh8, xor8, pars_i32, t_mat, mp_d.copy(), mp_d)
        if int(nd) > 1:
            mp[:, d, :] = mp_d


def _run_adaptive_fmm3d_l2l_level(
    order: int, nd: int, is_laplace: int, b0: int, b1: int,
    tree: AdaptiveTree, pars: np.ndarray, t_m2m: np.ndarray, loc: np.ndarray,
) -> None:
    """Execute one 3D adaptive Walsh--Hadamard ``L2L`` level via Loopty."""
    del order, is_laplace
    sel = _active_parents_and_children(tree, b0, b1, is_src=False)
    if sel is None:
        return
    par_b, ch_safe, has_tgt = sel
    af_k = _get_adaptive_kernels_mod()
    wh8, xor8 = af_k.wh8_and_xor8_tables()
    pars_i32 = np.ascontiguousarray(pars, dtype=np.int32)
    t_mat = np.ascontiguousarray(t_m2m, dtype=np.float64)
    kn = af_k.native_c_adaptive_fmm_kernel("fmm3d_l2l_level", "<f8")
    ch_out = np.empty((par_b.size, 8, int(loc.shape[2])), dtype=np.float64)
    valid_c = ch_safe[has_tgt]
    for d in range(int(nd)):
        loc_d = (
            loc[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(loc[:, d, :], dtype=np.float64)
        )
        kn(par_b, wh8, xor8, pars_i32, t_mat, loc_d, ch_out)
        loc_d[valid_c] += ch_out[has_tgt]
        if int(nd) > 1:
            loc[:, d, :] = loc_d


def _run_adaptive_fmm3d_m2l_axis_pair(
    ax: int, order: int, nd: int, inv_h: float, ops: _M2L3DOperators,
    act_s: np.ndarray, act_t: np.ndarray,
    ps: np.ndarray, psi: np.ndarray, pci: np.ndarray,
    ns_a: np.ndarray, nsi: np.ndarray, nci: np.ndarray,
    mp: np.ndarray, loc: np.ndarray,
) -> int:
    """Execute one 3D 6-cone plane-wave ``M2L`` axis pair via Loopty kernels."""
    af_k = _get_adaptive_kernels_mod()
    w_col_idx = af_k.schmidt_adaptive_tables(int(order))["w_col_idx"]
    step = _build_m2l_3d_axis_step(
        ax, inv_h, ops, w_col_idx, act_s, act_t, ps, psi, pci, ns_a, nsi, nci
    )
    if step is None:
        return 0
    for d in range(int(nd)):
        mp_d = (
            mp[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(mp[:, d, :], dtype=np.float64)
        )
        loc_d = (
            loc[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(loc[:, d, :], dtype=np.float64)
        )
        _run_m2l_3d_axis_step(step, mp_d, loc_d)
        if int(nd) > 1:
            loc[:, d, :] = loc_d
    return 0
