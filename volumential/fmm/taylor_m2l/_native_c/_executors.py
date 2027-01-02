# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
# pyright: reportUndefinedVariable=false
"""Native-C stage executors for :class:`TaylorM2LFarFieldEngine`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime import native_c_backend as _ncb
from volumential._runtime.native_c_backend import (
    DIRECT_CALLS,
    DirectCalls,
    per_box_rescale_native_c,
    zero_array_native_c,
)
from volumential.fmm.taylor_m2l._native_c import _bundles as _b
from volumential.fmm.taylor_m2l._native_c._mirrors import (
    _HostObj,
    _mirror_hierarchy_plan,
    _mirror_level_m2l_plan,
    _mirror_list4_plan,
    _mirror_list34_level_plan,
)


def _iter_tiles(n: int, tile: int = 8) -> tuple[tuple[slice, int, int], ...]:
    nm = (n // tile) * tile
    return (slice(0, nm), n // tile, tile), (slice(nm, n), n - nm, 1)


def _pair(
    get: Any, names: tuple[str, str], sh: tuple[int, ...], dt: np.dtype[Any],
    on: bool = True,
) -> tuple[Any, Any]:
    return (get(names[0], sh, dt), get(names[1], sh, dt)) if on else (None, None)


def _run_svd_m2l_driver(
    dim: int, direct_cones: Any, s_ops: Any, mp_lev: Any, loc_lev: Any, *,
    n_modes: int, is_complex: bool, pair_attr: str, suf: str,
    alloc: Callable[[str, int], Any], zero: Callable[[list[Any]], None],
    sparse: Callable[[bool, Any, Any, Any, Any], None],
    dense: Callable[[bool, int, Any, Any, Any, Any, Any, float, Any, Any], None],
    svd: Callable[[Any, int, Any, Any, Any, Any, Any, Any], None],
) -> None:
    esc = float(s_ops.extent_scale)
    cpairs = getattr(s_ops, pair_attr)
    rot_r, lrot_r = alloc("rot_re", n_modes), alloc("loc_rot_re", n_modes)
    rot_i = alloc("rot_im", n_modes) if is_complex else None
    lrot_i = alloc("loc_rot_im", n_modes) if is_complex else None
    mp_r, mp_i = (mp_lev.re, mp_lev.im) if is_complex else (mp_lev, None)
    lo_r, lo_i = (loc_lev.re, loc_lev.im) if is_complex else (loc_lev, None)
    ax_b: list[Any] = [None] * 4

    def _swap(ax: int, *, inv: bool) -> tuple[Any, Any]:
        pfx = (
            ("swap_y2z_t" if ax == 1 else "swap_x2z_t") if inv
            else ("swap_z2y" if ax == 1 else "swap_z2x")
        )
        return getattr(s_ops, f"{pfx}_val{suf}"), getattr(s_ops, f"{pfx}_col{suf}")

    for ax in range(dim):
        cp, cn = 2 * ax, 2 * ax + 1
        hp, hn = direct_cones[cp].n_pairs > 0, direct_cones[cn].n_pairs > 0
        if not hp and not hn:
            continue
        rk = int(cpairs[ax].rank)
        ax_b[0], ax_b[1] = alloc("w_re", rk), alloc("v_re", rk)
        ax_b[2], ax_b[3] = (
            (alloc("w_im", rk), alloc("v_im", rk)) if is_complex else (None, None)
        )
        if ax == 0:
            mfr, mfi, dr, di = mp_r, mp_i, lo_r, lo_i
        else:
            wv, wc = _swap(ax, inv=False)
            for sa, da in ((mp_r, rot_r), *([(mp_i, rot_i)] if is_complex else [])):
                sparse(False, sa, wv, wc, da)
            zero([lrot_r, *([lrot_i] if lrot_i is not None else ())])
            mfr, mfi, dr, di = rot_r, rot_i, lrot_r, lrot_i
        wr, vr, wi, vi = ax_b
        cph = cpairs[ax]
        for cid, pos, act in ((cp, True, hp), (cn, False, hn)):
            if not act:
                continue
            tag = "pos" if pos else "neg"
            vhr, utr = getattr(cph, f"v_h_{tag}_re"), getattr(cph, f"u_t_{tag}_re")
            vhi = getattr(cph, f"v_h_{tag}_im") if is_complex else None
            uti = getattr(cph, f"u_t_{tag}_im") if is_complex else None
            dense(False, rk, mfr, mfi, vhr, vhi, 1.0, 1.0, wr, wi)
            svd(cph, cid, direct_cones[cid], wr, wi, vr, vi, rk)
            dense(True, n_modes, vr, vi, utr, uti, esc, esc, dr, di)
        ax_b[:] = [None] * 4
        if ax > 0:
            wv, wc = _swap(ax, inv=True)
            for sa, da in (
                (lrot_r, lo_r), *([(lrot_i, lo_i)] if is_complex else [])
            ):
                sparse(True, sa, wv, wc, da)


def _run_t2e_azimuthal_native_c(
    dt_s: str, mh: _HostObj, ax: int,
    c_flat: np.ndarray, w_re: np.ndarray, w_im: np.ndarray,
) -> None:
    n_b, n_lam, n_ch_p = map(int, c_flat.shape[:3])
    n_ex = int(w_re.shape[1])
    if int(mh.even_ch_idx.size) <= 64 and int(mh.odd_ch_idx.size) <= 64:
        com = {
            "ring_mode_idx": mh.ring_mode_rows[ax],
            "even_ch_idx": mh.even_ch_idx, "odd_ch_idx": mh.odd_ch_idx,
            "az_ev_t": mh.az_t2e_ev_t[ax], "az_od_t": mh.az_t2e_od_t[ax],
        }
        for sl, ng, tb in _iter_tiles(n_b):
            if ng > 0:
                _b._t2e_azimuthal_tiled_knl(dt_s, tb)(
                    c_flat=c_flat[sl].reshape(ng, tb, n_lam, n_ch_p),
                    w_re=w_re[sl].reshape(ng, tb, n_ex),
                    w_im=w_im[sl].reshape(ng, tb, n_ex), **com,
                )
        return
    _b._t2e_azimuthal_knl(dt_s)(
        c_flat=c_flat, ring_of_mode=mh.ring_of_mode[ax],
        az_re_t=mh.az_t2e_re_t[ax], az_im_t=mh.az_t2e_im_t[ax],
        w_re=w_re, w_im=w_im,
    )


def _run_e2t_azimuthal_native_c(
    dt_s: str, mh: _HostObj, ax: int,
    v_re: np.ndarray, v_im: np.ndarray, d_out: np.ndarray,
) -> None:
    n_b, n_lam, n_m = int(d_out.shape[0]), int(d_out.shape[2]), int(d_out.shape[3])
    n_ex = int(v_re.shape[1])
    if int(mh.even_m_idx.size) <= 32 and int(mh.odd_m_idx.size) <= 32:
        com = {
            "ring_mode_idx": mh.ring_mode_rows[ax],
            "even_m_idx": mh.even_m_idx, "odd_m_idx": mh.odd_m_idx,
            "az_c_ev_t": mh.az_e2t_c_ev_t[ax], "az_s_ev_t": mh.az_e2t_s_ev_t[ax],
            "az_c_od_t": mh.az_e2t_c_od_t[ax], "az_s_od_t": mh.az_e2t_s_od_t[ax],
        }
        for sl, ng, tb in _iter_tiles(n_b):
            if ng > 0:
                _b._e2t_azimuthal_tiled_knl(dt_s, tb)(
                    v_re=v_re[sl].reshape(ng, tb, n_ex),
                    v_im=v_im[sl].reshape(ng, tb, n_ex),
                    d_out=d_out[sl].reshape(ng, tb, 2, n_lam, n_m), **com,
                )
        return
    _b._e2t_azimuthal_knl(dt_s)(
        v_re=v_re, v_im=v_im, ring_mode_idx=mh.ring_mode_rows[ax],
        az_cos_re=mh.az_e2t_cos_re[ax], az_cos_im=mh.az_e2t_cos_im[ax],
        az_sin_re=mh.az_e2t_sin_re[ax], az_sin_im=mh.az_e2t_sin_im[ax], d_out=d_out,
    )


def _run_e2e_fp16_or_full(
    w_re: np.ndarray, w_im: np.ndarray, common: dict[str, Any],
    knl_full: Any, knl_fp16: Any, *, use_fp16: bool, calls: DirectCalls,
) -> None:
    if use_fp16:
        wr_b, wr_s = per_box_rescale_native_c(w_re, temporary=True, calls=calls)
        wi_b, wi_s = per_box_rescale_native_c(w_im, temporary=True, calls=calls)
        calls.on(knl_fp16)(
            w_re_bits=wr_b, w_im_bits=wi_b,
            w_re_scales=wr_s, w_im_scales=wi_s, **common,
        )
        return
    calls.on(knl_full)(w_re=w_re, w_im=w_im, **common)


def _run_precomp_e2e_csr_native_c(
    w_re: np.ndarray, w_im: np.ndarray, phi_re: np.ndarray, phi_im: np.ndarray,
    pair_sbox_rows: Rows, pair_cid_rows: Rows, v_re: np.ndarray, v_im: np.ndarray,
    *, use_fp16_storage: bool, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    if v_re.size == 0:
        return
    _run_e2e_fp16_or_full(
        w_re, w_im, {
            "phi_re": phi_re, "phi_im": phi_im, "pair_sbox": pair_sbox_rows,
            "pair_cid": pair_cid_rows, "v_re": v_re, "v_im": v_im,
        },
        _b._e2e_precomp_knl(np.dtype(v_re.dtype).str),
        _b._e2e_precomp_fp16_knl() if use_fp16_storage else None,
        use_fp16=use_fp16_storage, calls=calls,
    )


def _run_sep_e2e_csr_native_c(
    w_re: np.ndarray, w_im: np.ndarray, dec_pow: np.ndarray,
    u_re_pow: np.ndarray, u_im_pow: np.ndarray, v_re_pow: np.ndarray,
    v_im_pow: np.ndarray, cid_du_abs: np.ndarray, cid_du_sgn: np.ndarray,
    cid_dv_abs: np.ndarray, cid_dv_sgn: np.ndarray, cid_dd_idx: np.ndarray,
    pair_sbox_rows: Rows, pair_cid_rows: Rows, v_re: np.ndarray, v_im: np.ndarray,
    *, use_fp16_storage: bool,
) -> None:
    if v_re.size == 0:
        return
    _run_e2e_fp16_or_full(
        w_re, w_im, {
            "dec_pow": dec_pow, "u_re_pow": u_re_pow, "u_im_pow": u_im_pow,
            "v_re_pow": v_re_pow, "v_im_pow": v_im_pow, "cid_du_abs": cid_du_abs,
            "cid_du_sgn": cid_du_sgn, "cid_dv_abs": cid_dv_abs,
            "cid_dv_sgn": cid_dv_sgn, "cid_dd_idx": cid_dd_idx,
            "pair_sbox": pair_sbox_rows, "pair_cid": pair_cid_rows,
            "v_re": v_re, "v_im": v_im,
        },
        _b._e2e_sep_knl(np.dtype(v_re.dtype).str),
        _b._e2e_sep_fp16_knl() if use_fp16_storage else None,
        use_fp16=use_fp16_storage, calls=DIRECT_CALLS,
    )


def _run_merge_shift_cone_host(
    plan_lv: _HostObj, ops_h: _HostObj, cone_id: int, dt: np.dtype[Any],
    slab_tail: tuple[int, ...], w0_re: np.ndarray, w0_im: np.ndarray,
    v0_re: np.ndarray, v0_im: np.ndarray, *, scratch_pool: _ncb.HostScratchPool,
    pfx: str, merge_fn: Any, e2e_fn: Any, split_z_fn: Any, split_y_fn: Any,
) -> None:
    ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
    ms_y = plan_lv.merge_y[cone_id - 2] if 2 <= cone_id < 4 else None
    if (ms := ms_z if ms_z is not None else ms_y) is not None:
        g = scratch_pool.get
        u_re, u_im = _pair(g, (f"{pfx}_u_re", f"{pfx}_u_im"),
                           (ms.n_src_slabs, *slab_tail), dt)
        q_re, q_im = _pair(g, (f"{pfx}_q_re", f"{pfx}_q_im"),
                           (ms.n_tgt_slabs, *slab_tail), dt)
        merge_fn(
            w_re=w0_re, w_im=w0_im, slab_children=ms.src_children,
            slab_valid=ms.src_valid, sh_re=ms.merge_re, sh_im=ms.merge_im,
            u_re=u_re, u_im=u_im,
        )
        e2e_fn(
            u_re, u_im, ms.slab_phi_re, ms.slab_phi_im,
            ms.slab_sbox_rows, ms.slab_cid_rows, q_re, q_im,
        )
        base = {"q_re": q_re, "q_im": q_im, "v_re": v0_re, "v_im": v0_im}
        if ms_z is not None:
            split_z_fn(
                tgt_slab0=ms_z.tgt_slab0, tgt_slab1=ms_z.tgt_slab1,
                tgt_has1=ms_z.tgt_has1, tgt_use_decay0=ms_z.tgt_use_decay0,
                tgt_xy_id=ms_z.tgt_xy_id, decay_one=ms_z.decay_one,
                xy_re=ms_z.split_xy_re, xy_im=ms_z.split_xy_im, **base,
            )
        else:
            assert ms_y is not None
            split_y_fn(
                tgt_slab=ms_y.tgt_slab, tgt_x_id=ms_y.tgt_x_id,
                x_re=ms_y.split_x_re, x_im=ms_y.split_x_im, **base,
            )
        return
    cc = plan_lv.direct_cones[cone_id]
    assert cc.pair_sbox_rows is not None and cc.pair_cid_rows is not None
    e2e_fn(
        w0_re, w0_im, ops_h.cone_phi_re[cone_id], ops_h.cone_phi_im[cone_id],
        cc.pair_sbox_rows, cc.pair_cid_rows, v0_re, v0_im,
    )


def _run_scalar_e2e_cone_native_c(
    plan_lv: _HostObj, ops_h: _HostObj, cone_id: int, dt: np.dtype[Any],
    n_exp_ax: int, w0_re: np.ndarray, w0_im: np.ndarray, v0_re: np.ndarray,
    v0_im: np.ndarray, *, use_fp16_e2e: bool, scratch_pool: _ncb.HostScratchPool,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    on, dt_s = calls.on, dt.str
    _run_merge_shift_cone_host(
        plan_lv, ops_h, cone_id, dt, (n_exp_ax,), w0_re, w0_im, v0_re, v0_im,
        scratch_pool=scratch_pool, pfx="ms", merge_fn=on(_b._e2e_merge_knl(dt_s)),
        e2e_fn=lambda *a: _run_precomp_e2e_csr_native_c(
            *a, use_fp16_storage=use_fp16_e2e, calls=calls
        ),
        split_z_fn=on(_b._e2e_split_z_knl(dt_s)),
        split_y_fn=on(_b._e2e_split_y_knl(dt_s)),
    )


def _is_contiguous_range_idx(idx: np.ndarray) -> int | None:
    if (n := int(idx.size)) == 0:
        return 0
    s0 = int(idx[0])
    if int(idx[-1]) == s0 + n - 1 and (
        n <= 2 or bool(np.array_equal(idx, np.arange(s0, s0 + n, dtype=idx.dtype)))
    ):
        return s0
    return None


def _use_gemm_vol(mode: str, n_b: int, n_q: int, n_m: int) -> bool:
    return mode == "gemm" or (mode == "auto" and n_b >= 64 and n_q * n_m >= 4096)


def _vol_buf(
    pool: _ncb.HostScratchPool | None, key: str, sh: tuple[int, ...],
    dt: np.dtype[Any],
) -> np.ndarray:
    return pool.get(key, sh, dt) if pool is not None else np.empty(sh, dt)


def _alloc_exp_axis_bufs(
    pool: _ncb.HostScratchPool, n_b: int, n_ex: int, dt: np.dtype[Any], is_bih: bool
) -> tuple[Any, ...]:
    sh = (n_b, n_ex)
    b0 = tuple(pool.get(nm, sh, dt) for nm in ("w0_re", "w0_im", "v0_re", "v0_im"))
    b1 = (
        tuple(pool.get(nm, sh, dt) for nm in ("w1_re", "w1_im", "v1_re", "v1_im"))
        if is_bih else (None,) * 4
    )
    return (*b0, *b1)


def _apply_monopole_if_needed(
    ops: Any, plan_lv: _HostObj, zero_mode: np.ndarray,
    mp_lev: np.ndarray, loc_lev: np.ndarray, dt_s: str, on: Any,
) -> None:
    if abs(ops.monopole_const) > 0.0 and plan_lv.all_cousins_sbox_rows is not None:
        sc = float(ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2))
        on(_b._bih_monopole_knl(dt_s))(
            mpole=mp_lev, pair_sbox=plan_lv.all_cousins_sbox_rows,
            zero_mode=zero_mode, const_scale=sc, loc=loc_lev,
        )


def _swap_axis_pair(
    ops_h: Any, ax: int, *, inverse: bool
) -> tuple[np.ndarray, np.ndarray]:
    if not inverse:
        return (
            (ops_h.swap_z2y_val, ops_h.swap_z2y_col) if ax == 1
            else (ops_h.swap_z2x_val, ops_h.swap_z2x_col)
        )
    return (
        (ops_h.swap_y2z_t_val, ops_h.swap_y2z_t_col) if ax == 1
        else (ops_h.swap_x2z_t_val, ops_h.swap_x2z_t_col)
    )


def run_taylor_p2m_native_c(
    src_weights: np.ndarray, box_gidx: np.ndarray, p2m_mat: np.ndarray,
    dst_idx: np.ndarray, mpole: np.ndarray, *,
    p2m_mat_t: np.ndarray | None = None,
    scratch_pool: _ncb.HostScratchPool | None = None, mode: str = "auto",
) -> None:
    """Run volume ``P2M`` on host NumPy buffers via BLAS GEMM or Loopty P2M."""
    if box_gidx.size == 0 or mpole.size == 0:
        return
    n_b, n_q, n_m, dt = int(box_gidx.shape[0]), *map(int, p2m_mat.shape), np.dtype(
        mpole.dtype
    )
    if not _use_gemm_vol(mode, n_b, n_q, n_m):
        mt = p2m_mat_t if p2m_mat_t is not None else np.ascontiguousarray(
            p2m_mat.T, dt
        )
        _b._p2m_contig_knl(dt.str)(
            src_weights=src_weights, box_gidx=box_gidx, p2m_mat_t=mt,
            dst_idx=dst_idx, mpole=mpole,
        )
        return
    b_ch = min(n_b, max(128, min(1024, (1 << 19) // max(n_q, 1))))
    gather = _b._gather_weights_knl(dt.str)
    w_buf = _vol_buf(scratch_pool, "p2m_w_chunk", (b_ch, n_q), dt)
    d0 = _is_contiguous_range_idx(dst_idx)
    mp_buf = None if d0 is not None else _vol_buf(
        scratch_pool, "p2m_mp_chunk", (b_ch, n_m), dt
    )
    for b0 in range(0, n_b, b_ch):
        b1 = min(b0 + b_ch, n_b)
        wv = w_buf[: b1 - b0]
        gather(src_weights=src_weights, box_gidx=box_gidx[b0:b1], x_src=wv)
        if d0 is not None:
            np.matmul(wv, p2m_mat, out=mpole[d0 + b0 : d0 + b1])
        else:
            assert mp_buf is not None
            mv = mp_buf[: b1 - b0]
            np.matmul(wv, p2m_mat, out=mv)
            mpole[dst_idx[b0:b1]] = mv


def run_taylor_l2p_native_c(
    loc: np.ndarray, src_idx: np.ndarray, l2p_mat: np.ndarray,
    box_gidx: np.ndarray, pot: np.ndarray, *, accumulate: bool = False,
    l2p_mat_t: np.ndarray | None = None,
    scratch_pool: _ncb.HostScratchPool | None = None, mode: str = "auto",
) -> None:
    """Run volume ``L2P`` on host NumPy buffers via BLAS GEMM or Loopty L2P."""
    if src_idx.size == 0 or pot.size == 0:
        return
    n_b, n_m, n_q, dt = int(src_idx.shape[0]), *map(int, l2p_mat.shape), np.dtype(
        pot.dtype
    )
    if not _use_gemm_vol(mode, n_b, n_q, n_m):
        mt = l2p_mat_t if l2p_mat_t is not None else np.ascontiguousarray(
            l2p_mat.T, dt
        )
        _b._l2p_contig_knl(dt.str, bool(accumulate))(
            loc=loc, src_idx=src_idx, l2p_mat_t=mt, box_gidx=box_gidx, pot=pot
        )
        return
    b_ch = min(n_b, max(128, min(1024, (1 << 19) // max(n_q, 1))))
    sc_k = (_b._scatter_pot_knl if accumulate else _b._scatter_pot_ow_knl)(dt.str)
    y_buf = _vol_buf(scratch_pool, "l2p_y_chunk", (b_ch, n_q), dt)
    s0 = _is_contiguous_range_idx(src_idx)
    for b0 in range(0, n_b, b_ch):
        b1 = min(b0 + b_ch, n_b)
        blk = loc[s0 + b0 : s0 + b1] if s0 is not None else loc[src_idx[b0:b1]]
        yv = y_buf[: b1 - b0]
        np.matmul(blk, l2p_mat, out=yv)
        sc_k(y_box=yv, box_gidx=box_gidx[b0:b1], pot=pot)


def run_taylor_m2m_native_c(
    queue: Any, hplan_dev: Any, wh_signs: np.ndarray, par_xor: np.ndarray,
    mp_child: np.ndarray, mp_parent: np.ndarray,
    scratch_pool: _ncb.HostScratchPool, *, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run :math:`2^d` orthant Walsh--Hadamard M2M on host NumPy buffers."""
    hp = _mirror_hierarchy_plan(queue, hplan_dev)
    if hp.n_parents == 0:
        return
    dt = np.dtype(mp_parent.dtype)
    wh = scratch_pool.get(
        "wh_buf", (hp.n_parents, int(wh_signs.shape[0]), int(mp_child.shape[1])), dt
    )
    calls.on(_b._octant_wh_fwd_knl(dt.str))(
        mpole_child=mp_child, child_ids=hp.child_ids, child_valid=hp.child_valid,
        wh_signs=wh_signs, wh_buf=wh,
    )
    calls.on(_b._m2m_wh_knl(dt.str, True))(
        wh_buf=wh, t_m2m=hp.t_m2m,
        par_xor=hp.par_xor if hp.par_xor is not None else par_xor,
        dst_parent=hp.parent_local_ids, mpole_parent=mp_parent,
    )


def run_taylor_l2l_native_c(
    queue: Any, hplan_dev: Any, wh_signs: np.ndarray,
    loc_parent: np.ndarray, loc_child: np.ndarray,
    scratch_pool: _ncb.HostScratchPool, *, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run :math:`2^d` orthant Walsh--Hadamard L2L on host NumPy buffers."""
    hp = _mirror_hierarchy_plan(queue, hplan_dev)
    if hp.n_parents == 0 or hp.n_active_children == 0:
        return
    dt = np.dtype(loc_child.dtype)
    wh = scratch_pool.get(
        "wh_loc", (hp.n_parents, int(wh_signs.shape[0]), int(loc_child.shape[1])), dt
    )
    calls.on(_b._l2l_wh_knl(dt.str))(
        loc_parent=loc_parent, src_parent=hp.parent_local_ids,
        t_l2l_val=hp.t_l2l_val, t_l2l_row=hp.t_l2l_row, wh_loc=wh,
    )
    calls.on(_b._octant_wh_bwd_knl(dt.str))(
        wh_loc=wh, wh_signs=wh_signs, child_parent_idx=hp.active_child_parent,
        child_oct=hp.active_child_oct, child_dst=hp.active_child_dst,
        loc_child=loc_child,
    )


def _run_rsr_hier(
    queue: Any, hplan_dev: Any, src: np.ndarray, dst: np.ndarray,
    calls: DirectCalls, *, upward: bool,
) -> None:
    hp = _mirror_hierarchy_plan(queue, hplan_dev)
    n_par = int(hp.n_parents)
    if n_par == 0 or (not upward and hp.n_active_children == 0):
        return
    rsr, dt_s = hp.rsr_ops, np.dtype(dst.dtype).str
    assert rsr is not None
    if upward:
        com = {
            **{k: getattr(rsr, k) for k in (
                "ch_sz", "mid_sz", "mid_pz", "par_pz", "t1_col", "t1_val",
                "t2_col", "t2_val", "t3_col", "t3_val", "wm_t_col", "wm_t_val",
                "wp_t_col", "wp_t_val",
            )},
            "mpole_child": src, "mpole_parent": dst,
        }
        for sl, ng, tp in _iter_tiles(n_par):
            if ng > 0:
                calls.on(_b._rsr_cyclic_m2m_knl(dt_s, tp))(
                    child_ids=hp.child_ids[sl].reshape((ng, tp, 2, 2, 2)),
                    child_valid=hp.child_valid[sl].reshape((ng, tp, 2, 2, 2)),
                    dst_parent=hp.parent_local_ids[sl].reshape((ng, tp)), **com,
                )
        return
    com = {
        **{k: getattr(rsr, k) for k in (
            "ch_sz", "mid_sz", "wp_col", "wp_val", "wm_col", "wm_val"
        )},
        **{
            f"t{i}{p}_{s}": getattr(
                rsr, f"t{i}_l2l_{'ev' if p == 'e' else 'od'}_{s}"
            )
            for i in (3, 2, 1) for p in ("e", "o") for s in ("col", "val")
        },
        "loc_parent": src, "loc_child": dst,
    }
    for (sl, ng, tp), tag in zip(
        _iter_tiles(n_par), ("bulk8", "tail1"), strict=True
    ):
        gd, gb, go = (
            getattr(hp, f"grp_child_{k}_{tag}") for k in ("dst", "bi", "oct")
        )
        if ng > 0 and gd is not None and gb is not None and go is not None:
            calls.on(_b._rsr_cyclic_l2l_knl(dt_s, tp))(
                src_parent=hp.parent_local_ids[sl].reshape((ng, tp)),
                grp_child_dst=gd, grp_child_bi=gb, grp_child_oct=go, **com,
            )


def run_taylor_rsr_m2m_native_c(
    queue: Any, hplan_dev: Any, mp_child: np.ndarray, mp_parent: np.ndarray,
    scratch_pool: _ncb.HostScratchPool, *, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run parent-tiled AVX-512 Fused Cyclic RSR M2M on host NumPy buffers."""
    _ = scratch_pool
    _run_rsr_hier(queue, hplan_dev, mp_child, mp_parent, calls, upward=True)


def run_taylor_rsr_l2l_native_c(
    queue: Any, hplan_dev: Any, loc_parent: np.ndarray, loc_child: np.ndarray,
    scratch_pool: _ncb.HostScratchPool, *, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run parent-tiled AVX-512 Fused Cyclic RSR L2L on host NumPy buffers."""
    _ = scratch_pool
    _run_rsr_hier(queue, hplan_dev, loc_parent, loc_child, calls, upward=False)


def _run_sep_exp_2d_cone_native_c(
    plan_lv: _HostObj, ops_h: _HostObj, dim: int, dt: np.dtype[Any],
    is_bih: bool, use_fp16_e2e: bool, scratch_pool: _ncb.HostScratchPool, *,
    pre_axis: Callable[[int], None],
    t2e_az: Callable[[int, int, int, Any, Any, Any, Any], None],
    bih_e2e: Callable[[int, int, Any, Any, Any, Any, Any, Any, Any, Any], None],
    e2t_az: Callable[[int, int, int, Any, Any, Any, Any], None],
    zero_cone: Callable[[int, int], None],
    post_axis: Callable[[int], None],
    l_ops: Any = None, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    n_b, dt_s = plan_lv.n_src_lev, dt.str
    for ax in range(dim):
        cp, cn = 2 * ax, 2 * ax + 1
        hp, hn = (plan_lv.direct_cones[c].n_pairs > 0 for c in (cp, cn))
        if not hp and not hn:
            continue
        pre_axis(ax)
        ne = ops_h.ops.rule.mode_counts_by_axis[ax]
        w0r, w0i, v0r, v0i, w1r, w1i, v1r, v1i = _alloc_exp_axis_bufs(
            scratch_pool, n_b, ne, dt, is_bih
        )
        for slot, cid, act in ((0, cp, hp), (1, cn, hn)):
            if not act:
                zero_cone(ax, slot)
                continue
            t2e_az(ax, slot, ne, w0r, w0i, w1r, w1i)
            if is_bih:
                bih_e2e(ax, cid, w0r, w0i, w1r, w1i, v0r, v0i, v1r, v1i)
            else:
                _run_scalar_e2e_cone_native_c(
                    plan_lv, ops_h, cid, dt, ne, w0r, w0i, v0r, v0i,
                    use_fp16_e2e=use_fp16_e2e, scratch_pool=scratch_pool,
                    calls=calls,
                )
            if l_ops is not None:
                from volumential.fmm.taylor_m2l._lifting import (
                    apply_cone_lifting_native_c,
                )

                apply_cone_lifting_native_c(
                    l_ops, cid, dt_s, v0r, v0i, w0r, w0i,
                    v1_re=v1r, v1_im=v1i, out1_re=w1r, out1_im=w1i,
                )
                e2t_az(ax, slot, ne, w0r, w0i, w1r, w1i)
            else:
                e2t_az(ax, slot, ne, v0r, v0i, v1r, v1i)
        post_axis(ax)


def run_taylor_level_monomial_exp_m2l_native_c(
    queue: Any, plan_lv_dev: Any, mp_lev: np.ndarray, loc_lev: np.ndarray, *,
    dim: int, n_modes: int, use_fp16_e2e: bool,
    scratch_pool: _ncb.HostScratchPool,
) -> None:
    """Execute ``monomial_exp`` :math:`2d`-cone M2L on host NumPy arrays."""
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    mh = plan_lv.monomial_ops
    assert mh is not None
    ops, dt = mh.ops, np.dtype(mh.work_dtype)
    dt_s, n_b, n_g, n_m, n_rad, n_lam = (
        dt.str, plan_lv.n_src_lev, ops.n_gamma, ops.n_m,
        ops.n_rad_slots, ops.rule.n_lam,
    )
    n_ch, n_f, is_bih = 2 * n_m, n_g * n_rad * (2 * n_m), n_g == 4
    m_dev = plan_lv_dev.monomial_ops
    l_ops = m_dev.lifting_ops if m_dev is not None else None
    g_sc = float(l_ops.global_scale if l_ops is not None else ops.global_scale)
    sp_ow, sp_acc = _b._sparse_apply_knl(dt_s, False), _b._sparse_apply_knl(
        dt_s, True
    )
    t2e_r = (
        _b._t2e_radial_knl(dt_s, True) if is_bih else _b._t2e_radial_fast_knl(dt_s)
    )
    e2t_r = (
        _b._e2t_radial_knl(dt_s, True) if is_bih else _b._e2t_radial_fast_knl(dt_s)
    )
    get = scratch_pool.get
    rot_t, loc_r = _pair(get, ("rot_tmp", "loc_rot"), (n_b, n_modes), dt)
    f_buf, f_loc = _pair(get, ("f_buf", "f_loc"), (n_b, n_f), dt)
    f_buf4 = f_buf.reshape((n_b, n_g, n_rad, n_ch))
    f_loc5 = f_loc.reshape((n_b, n_g, n_rad, 2, n_m))
    sh_c, sh_d = (n_b, n_lam, n_ch), (n_b, 2, n_lam, n_m)
    c0 = _pair(get, ("c_pos0", "c_neg0"), sh_c, dt)
    c1 = _pair(get, ("c_pos1", "c_neg1"), sh_c, dt, is_bih)
    d0 = _pair(get, ("d_pos0", "d_neg0"), sh_d, dt)
    d1 = _pair(get, ("d_pos1", "d_neg1"), sh_d, dt, is_bih)

    def _pre(ax: int) -> None:
        mp_f = mp_lev
        if ax > 0:
            wv, wc = _swap_axis_pair(mh, ax, inverse=False)
            sp_ow(inp=mp_lev, w_val=wv, w_col=wc, scale=1.0, out=rot_t)
            mp_f = rot_t
        sp_ow(inp=mp_f, w_val=mh.c2f_val, w_col=mh.c2f_col, scale=1.0, out=f_buf)
        if not is_bih:
            t2e_r(
                f_buf=f_buf4, lam2=mh.lam2, t2e_lm=mh.t2e_lm,
                t2e_lm_srho=mh.t2e_lm_srho, c_pos=c0[0], c_neg=c0[1],
            )
        else:
            t2e_r(
                f_buf=f_buf4, lam_pows=mh.lam_pows, s_rho=mh.s_rho,
                ch_bits_lsb=mh.ch_bits_lsb, c_pos0=c0[0], c_neg0=c0[1],
                c_pos1=c1[0], c_neg1=c1[1],
            )

    def _t2e(ax: int, sl: int, _ne: int, w0r: Any, w0i: Any, w1r: Any, w1i: Any):
        _run_t2e_azimuthal_native_c(dt_s, mh, ax, c0[sl], w0r, w0i)
        if is_bih:
            _run_t2e_azimuthal_native_c(dt_s, mh, ax, c1[sl], w1r, w1i)

    def _bih(
        ax: int, cid: int, w0r: Any, w0i: Any, w1r: Any, w1i: Any,
        v0r: Any, v0i: Any, v1r: Any, v1i: Any,
    ) -> None:
        cc = plan_lv.direct_cones[cid]
        _b._e2e_bih_precomp_knl(dt_s)(
            w0_re=w0r, w0_im=w0i, w1_re=w1r, w1_im=w1i, f_dd_pow=mh.f_dd_pow[ax],
            phi_re=mh.cone_phi_re[cid], phi_im=mh.cone_phi_im[cid],
            cid_dd_idx=mh.cid_dd3[cid], pair_sbox=cc.pair_sbox_rows,
            pair_cid=cc.pair_cid_rows, v0_re=v0r, v0_im=v0i, v1_re=v1r, v1_im=v1i,
        )

    def _e2t(ax: int, sl: int, _ne: int, e0r: Any, e0i: Any, e1r: Any, e1i: Any):
        _run_e2t_azimuthal_native_c(dt_s, mh, ax, e0r, e0i, d0[sl])
        if is_bih:
            _run_e2t_azimuthal_native_c(dt_s, mh, ax, e1r, e1i, d1[sl])

    def _zero(_ax: int, sl: int) -> None:
        zero_array_native_c(d0[sl])
        if d1[sl] is not None:
            zero_array_native_c(d1[sl])

    def _post(ax: int) -> None:
        if not is_bih:
            e2t_r(
                d_pos=d0[0], d_neg=d0[1], e2t_w0=mh.e2t_w0, e2t_w1=mh.e2t_w1,
                f_loc=f_loc5,
            )
        else:
            e2t_r(
                d_pos0=d0[0], d_neg0=d0[1], d_pos1=d1[0], d_neg1=d1[1],
                lam_pows=mh.lam_pows, s_rho=mh.s_rho, m_bits_lsb=mh.m_bits_lsb,
                r_valid_m=mh.r_valid_m, f_loc=f_loc5,
            )
        (sp_acc if ax == 0 else sp_ow)(
            inp=f_loc, w_val=mh.f2c_val, w_col=mh.f2c_col,
            scale=g_sc, out=loc_lev if ax == 0 else loc_r,
        )
        if ax > 0:
            wv, wc = _swap_axis_pair(mh, ax, inverse=True)
            sp_acc(inp=loc_r, w_val=wv, w_col=wc, scale=1.0, out=loc_lev)

    _run_sep_exp_2d_cone_native_c(
        plan_lv, mh, dim, dt, is_bih, use_fp16_e2e, scratch_pool,
        pre_axis=_pre, t2e_az=_t2e, bih_e2e=_bih, e2t_az=_e2t,
        zero_cone=_zero, post_axis=_post, l_ops=l_ops,
    )
    if l_ops is not None:
        from volumential.fmm.taylor_m2l._lifting import apply_cone_monopole_native_c

        apply_cone_monopole_native_c(
            l_ops, plan_lv, mh, mp_lev, loc_lev,
            dt_str=dt_s, monopole_knl=_b._bih_monopole_knl(dt_s),
        )
    else:
        _apply_monopole_if_needed(
            ops, plan_lv, mh.zero_mode, mp_lev, loc_lev, dt_s, lambda k: k
        )


def run_taylor_level_bessel_exp_m2l_native_c(
    queue: Any, plan_lv_dev: Any, mp_lev: np.ndarray, loc_lev: np.ndarray, *,
    dim: int, n_modes: int, use_fp16_e2e: bool,
    scratch_pool: _ncb.HostScratchPool, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Execute Legendre Spherical Bessel :math:`2d`-cone M2L on host NumPy."""
    on, zero, get = calls.on, calls.zero, scratch_pool.get
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    bh = plan_lv.bessel_ops
    assert bh is not None
    ops, dt = bh.ops, np.dtype(bh.work_dtype)
    dt_s, n_b, n_m, n_lam = dt.str, plan_lv.n_src_lev, ops.n_m, ops.rule.n_lam
    n_ch, is_bih, g_sc = 2 * n_m, ops.n_gamma == 4, float(ops.global_scale)
    tiled = bool(bh.can_use_tiled_3d and not is_bih)
    rot_ow = on(
        (_b._bessel_wigner_axpy_knl if tiled else _b._sparse_apply_knl)(dt_s, False)
    )
    rot_acc = on(
        (_b._bessel_wigner_axpy_knl if tiled else _b._sparse_apply_knl)(dt_s, True)
    )
    rot_t, loc_r = _pair(get, ("b_rot_tmp", "b_loc_rot"), (n_b, n_modes), dt)
    tiles = (
        [
            (
                sl, ng, tb,
                _pair(
                    get, (f"b_cp_t{tb}", f"b_cn_t{tb}"), (ng, n_lam, n_ch, tb), dt
                ),
                _pair(
                    get, (f"b_dp_t{tb}", f"b_dn_t{tb}"), (ng, n_lam, n_ch, tb), dt
                ),
            )
            for sl, ng, tb in _iter_tiles(n_b) if ng > 0
        ]
        if tiled else []
    )
    c0 = _pair(get, ("b_c_pos0", "b_c_neg0"), (n_b, n_lam, n_ch), dt, not tiled)
    c1 = _pair(get, ("b_c_pos1", "b_c_neg1"), (n_b, n_lam, n_ch), dt, is_bih)
    d0 = _pair(get, ("b_d_pos0", "b_d_neg0"), (n_b, 2, n_lam, n_m), dt, not tiled)
    d1 = _pair(get, ("b_d_pos1", "b_d_neg1"), (n_b, 2, n_lam, n_m), dt, is_bih)

    def _pre(ax: int) -> None:
        pv, pc = bh.pre_val_by_axis[ax], bh.pre_col_by_axis[ax]
        mp_f = mp_lev
        if pv is not None and pc is not None:
            rot_ow(inp=mp_lev, w_val=pv, w_col=pc, scale=1.0, out=rot_t)
            mp_f = rot_t
        if tiled:
            for sl, ng, tb, ct, _ in tiles:
                on(_b._bessel_m2e_rad_tiled_knl(dt_s, tb))(
                    mpole=mp_f[sl].reshape((ng, tb, n_modes)),
                    ev_id=bh.tiled_ev_id, od_id=bh.tiled_od_id,
                    ev_mode_flat=bh.tiled_ev_mode_flat,
                    od_mode_flat=bh.tiled_od_mode_flat,
                    rad_ev_val=bh.tiled_rad_ev_val0,
                    rad_od_val=bh.tiled_rad_od_val0,
                    c_pos_t=ct[0], c_neg_t=ct[1],
                )
            return
        t2e_r = on(_b._t2e_bessel_radial_knl(dt_s))
        for we, wo, cb in (
            (bh.w_ev0, bh.w_od0, c0),
            *([(bh.w_ev1, bh.w_od1, c1)] if is_bih else []),
        ):
            t2e_r(
                mp_frame=mp_f, w_ev=we, idx_ev=bh.idx_ev, w_od=wo,
                idx_od=bh.idx_od, c_pos=cb[0], c_neg=cb[1],
            )

    def _t2e(ax: int, sl: int, ne: int, w0r: Any, w0i: Any, w1r: Any, w1i: Any):
        if tiled:
            for bsl, ng, tb, ct, _ in tiles:
                on(_b._bessel_m2e_az_tiled_knl(dt_s, tb))(
                    c_ring_t=ct[sl], ring_mode_idx=bh.ring_mode_rows[ax],
                    ch_re_idx=bh.tiled_ch_re_idx, ch_im_idx=bh.tiled_ch_im_idx,
                    az_re_t=bh.tiled_az_re_t[ax], az_im_t=bh.tiled_az_im_t[ax],
                    w_re=w0r[bsl].reshape((ng, tb, ne)),
                    w_im=w0i[bsl].reshape((ng, tb, ne)),
                )
            return
        t2e_a = on(_b._t2e_azimuthal_knl(dt_s))
        az = {
            "ring_of_mode": bh.ring_of_mode[ax],
            "az_re_t": bh.az_t2e_re_t[ax], "az_im_t": bh.az_t2e_im_t[ax],
        }
        for cr, wr, wi in (
            (c0[sl], w0r, w0i), *([(c1[sl], w1r, w1i)] if is_bih else [])
        ):
            t2e_a(c_flat=cr, w_re=wr, w_im=wi, **az)

    def _bih(
        ax: int, cid: int, w0r: Any, w0i: Any, w1r: Any, w1i: Any,
        v0r: Any, v0i: Any, v1r: Any, v1i: Any,
    ) -> None:
        cc = plan_lv.direct_cones[cid]
        on(_b._e2e_bih_sep_knl(dt_s))(
            w0_re=w0r, w0_im=w0i, w1_re=w1r, w1_im=w1i, f_dd_pow=bh.f_dd_pow[ax],
            dec_pow=bh.dec_pow[ax], u_re_pow=bh.u_re_pow[ax],
            u_im_pow=bh.u_im_pow[ax], v_re_pow=bh.v_re_pow[ax],
            v_im_pow=bh.v_im_pow[ax], cid_du_abs=bh.cid_du_abs[cid],
            cid_du_sgn=bh.cid_du_sgn[cid], cid_dv_abs=bh.cid_dv_abs[cid],
            cid_dv_sgn=bh.cid_dv_sgn[cid], cid_dd_idx=bh.cid_dd3[cid],
            pair_sbox=cc.pair_sbox_rows, pair_cid=cc.pair_cid_rows,
            v0_re=v0r, v0_im=v0i, v1_re=v1r, v1_im=v1i,
        )

    def _e2t(ax: int, sl: int, ne: int, e0r: Any, e0i: Any, e1r: Any, e1i: Any):
        if tiled:
            for bsl, ng, tb, _, dt_b in tiles:
                on(_b._bessel_e2l_az_tiled_knl(dt_s, tb))(
                    v_re=e0r[bsl].reshape((ng, tb, ne)),
                    v_im=e0i[bsl].reshape((ng, tb, ne)),
                    ring_mode_idx=bh.ring_mode_rows[ax],
                    ch_re_idx=bh.tiled_ch_re_idx, ch_im_idx=bh.tiled_ch_im_idx,
                    az_adj_re_t=bh.tiled_az_adj_re_t[ax],
                    az_adj_im_t=bh.tiled_az_adj_im_t[ax], d_ring_t=dt_b[sl],
                )
            return
        e2t_a = on(_b._e2t_azimuthal_knl(dt_s))
        az = {
            "ring_mode_idx": bh.ring_mode_rows[ax],
            "az_cos_re": bh.az_e2t_cos_re[ax], "az_cos_im": bh.az_e2t_cos_im[ax],
            "az_sin_re": bh.az_e2t_sin_re[ax], "az_sin_im": bh.az_e2t_sin_im[ax],
        }
        for vr, vi, dr in (
            (e0r, e0i, d0[sl]), *([(e1r, e1i, d1[sl])] if is_bih else [])
        ):
            e2t_a(v_re=vr, v_im=vi, d_out=dr, **az)

    def _zero(_ax: int, sl: int) -> None:
        for buf in (*(t[4][sl] for t in tiles), d0[sl], d1[sl]):
            if buf is not None:
                zero(buf)

    def _post(ax: int) -> None:
        pv, pc = bh.post_val_by_axis[ax], bh.post_col_by_axis[ax]
        no_post = pv is None or pc is None
        dst_b = loc_lev if no_post else loc_r
        if tiled:
            for bsl, ng, tb, _, dt_b in tiles:
                on(_b._bessel_e2l_rad_tiled_knl(dt_s, no_post, tb))(
                    d_pos_t=dt_b[0], d_neg_t=dt_b[1], ev_id=bh.tiled_ev_id,
                    od_id=bh.tiled_od_id, rad_e2t_ev=bh.tiled_rad_e2t_ev0,
                    rad_e2t_od=bh.tiled_rad_e2t_od0,
                    ev_mode_flat=bh.tiled_ev_mode_flat,
                    od_mode_flat=bh.tiled_od_mode_flat, scale=g_sc,
                    loc_out=dst_b[bsl].reshape((ng, tb, n_modes)),
                )
        else:
            rkw = {
                "ch_cs": bh.e2t_cs, "ch_m": bh.e2t_m,
                "pz_sgn": bh.e2t_pz_sgn, "scale": g_sc, "loc_out": dst_b,
            }
            on(_b._e2t_bessel_radial_knl(dt_s, no_post))(
                d_pos=d0[0], d_neg=d0[1], w_e2t=bh.e2t_w0, **rkw
            )
            if is_bih:
                on(_b._e2t_bessel_radial_knl(dt_s, True))(
                    d_pos=d1[0], d_neg=d1[1], w_e2t=bh.e2t_w1, **rkw
                )
        if not no_post:
            rot_acc(inp=loc_r, w_val=pv, w_col=pc, scale=1.0, out=loc_lev)

    _run_sep_exp_2d_cone_native_c(
        plan_lv, bh, dim, dt, is_bih, use_fp16_e2e, scratch_pool,
        pre_axis=_pre, t2e_az=_t2e, bih_e2e=_bih, e2t_az=_e2t,
        zero_cone=_zero, post_axis=_post, calls=calls,
    )
    _apply_monopole_if_needed(ops, plan_lv, bh.zero_mode, mp_lev, loc_lev, dt_s, on)


def _run_svd_m2l_host(
    queue: Any, plan_lv_dev: Any, mp_lev: Any, loc_lev: Any, *,
    dim: int, n_modes: int, tail: tuple[int, ...], is_complex: bool,
    scratch_pool: _ncb.HostScratchPool, pfx: str, sp_ow: Any, sp_acc: Any,
    dense_r: tuple[Any, Any], svd_r: Any,
    dense_c: tuple[Any, Any] | None = None, svd_c: Any = None,
) -> None:
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    sh = plan_lv.svd_ops
    assert sh is not None
    dt, n_b = np.dtype(sh.work_dtype), plan_lv.n_src_lev

    def _dense(
        acc: bool, _no: int, ir: Any, ii: Any, mr: Any, mi: Any, sc: Any, _s: float,
        or_: Any, oi: Any,
    ) -> None:
        if not is_complex:
            dense_r[int(acc)](inp=ir, mat_t=mr, scale=sc, out=or_)
            return
        assert dense_c is not None
        dense_c[int(acc)](
            inp_re=ir, inp_im=ii, mat_re_t=mr, mat_im_t=mi,
            scale=sc, out_re=or_, out_im=oi,
        )

    def _svd(
        cph: Any, cid: int, cc: Any, wr: Any, wi: Any, vr: Any, vi: Any, _rk: int
    ) -> None:
        skw = {
            "u_sgn_lut": cph.u_sgn_lut, "v_sgn_lut": cph.v_sgn_lut,
            "cid_qid": sh.cid_qid[cid], "cid_fxy": sh.cid_fxy[cid],
            "pair_sbox": cc.pair_sbox_rows, "pair_cid": cc.pair_cid_rows,
        }
        if not is_complex:
            svd_r(w_src=wr, c_quad_t=cph.c_quad_t_re, v_out=vr, **skw)
            return
        assert svd_c is not None
        svd_c(
            w_re=wr, w_im=wi, c_re_t=cph.c_quad_t_re, c_im_t=cph.c_quad_t_im,
            v_re=vr, v_im=vi, **skw,
        )

    _run_svd_m2l_driver(
        dim, plan_lv.direct_cones, sh, mp_lev, loc_lev, n_modes=n_modes,
        is_complex=is_complex, pair_attr="cone_pair", suf="",
        alloc=lambda nm, nc: scratch_pool.get(f"{pfx}_{nm}", (n_b, nc, *tail), dt),
        zero=lambda arrs: [zero_array_native_c(a) for a in arrs],
        sparse=lambda acc, sa, wv, wc, da: (sp_acc if acc else sp_ow)(
            inp=sa, w_val=wv, w_col=wc, scale=1.0, out=da
        ),
        dense=_dense, svd=_svd,
    )


def run_taylor_level_svd_m2l_native_c(
    queue: Any, plan_lv_dev: Any, mp_lev: Any, loc_lev: Any, *,
    dim: int, n_modes: int, is_complex: bool, scratch_pool: _ncb.HostScratchPool,
) -> None:
    """Execute universal :math:`2d`-cone SVD M2L (real or complex)."""
    s = plan_lv_dev.svd_ops
    if s is None:
        return
    dt_s = np.dtype(s.work_dtype).str
    _run_svd_m2l_host(
        queue, plan_lv_dev, mp_lev, loc_lev, dim=dim, n_modes=n_modes, tail=(),
        is_complex=is_complex, scratch_pool=scratch_pool, pfx="svd",
        sp_ow=_b._sparse_apply_knl(dt_s, False),
        sp_acc=_b._sparse_apply_knl(dt_s, True),
        dense_r=(
            _b._dense_matvec_knl(dt_s, False), _b._dense_matvec_knl(dt_s, True)
        ),
        svd_r=_b._svd_m2l_knl(dt_s),
        dense_c=(
            (
                _b._dense_matvec_complex_knl(dt_s, False),
                _b._dense_matvec_complex_knl(dt_s, True),
            )
            if is_complex else None
        ),
        svd_c=_b._svd_m2l_complex_knl(dt_s) if is_complex else None,
    )


def _run_list34_one(
    dt_s: str, plv: _HostObj, x_re: np.ndarray, x_im: np.ndarray | None,
    out_re: np.ndarray, out_im: np.ndarray | None, *,
    is_complex: bool, accumulate_out: bool,
    scratch_pool: _ncb.HostScratchPool, tmp_key: str,
) -> None:
    l_ow, l_acc = _b._list34_knl(dt_s, False), _b._list34_knl(dt_s, True)
    first = l_acc if accumulate_out else l_ow
    ikw = {
        "pair_sbox": plv.pair_sbox_rows, "pair_case": plv.pair_case_rows,
        "pair_scale": plv.pair_scale_rows, "dst_idx": plv.dst_idx,
    }
    first(x_src=x_re, case_mats_t=plv.case_mats_t_re, y_out=out_re, **ikw)
    if not is_complex:
        return
    assert x_im is not None and out_im is not None and plv.case_mats_t_im is not None
    tmp_re = scratch_pool.get(tmp_key, out_re.shape, np.dtype(dt_s))
    if accumulate_out:
        zero_array_native_c(tmp_re)
    l_ow(x_src=x_im, case_mats_t=plv.case_mats_t_im, y_out=tmp_re, **ikw)
    out_re -= tmp_re
    first(x_src=x_im, case_mats_t=plv.case_mats_t_re, y_out=out_im, **ikw)
    l_acc(x_src=x_re, case_mats_t=plv.case_mats_t_im, y_out=out_im, **ikw)


def run_taylor_list3_level_native_c(
    queue: Any, plan_l3_dev: Any, mp_lev: Any, pot_re: np.ndarray,
    pot_im: np.ndarray | None, *, n_q: int, is_complex: bool,
    scratch_pool: _ncb.HostScratchPool,
) -> None:
    """Execute one level of adaptive 2:1 List-3 M2P directly on host arrays."""
    pl3 = _mirror_list34_level_plan(queue, plan_l3_dev)
    assert pl3.box_gidx is not None
    dt = np.dtype(pot_re.dtype)
    y_re = scratch_pool.get("l3_y_re", (pl3.n_tgt_boxes, n_q), dt)
    y_im = (
        scratch_pool.get("l3_y_im", (pl3.n_tgt_boxes, n_q), dt)
        if is_complex else None
    )
    xr, xi = (mp_lev.re, mp_lev.im) if is_complex else (mp_lev, None)
    _run_list34_one(
        dt.str, pl3, xr, xi, y_re, y_im, is_complex=is_complex,
        accumulate_out=False, scratch_pool=scratch_pool, tmp_key="l3_tmp_re",
    )
    sc_k = _b._scatter_pot_knl(dt.str)
    sc_k(y_box=y_re, box_gidx=pl3.box_gidx, pot=pot_re)
    if is_complex:
        assert pot_im is not None and y_im is not None
        sc_k(y_box=y_im, box_gidx=pl3.box_gidx, pot=pot_im)


def run_taylor_list4_native_c(
    queue: Any, plan_l4_dev: Any, sw_re: np.ndarray, sw_im: np.ndarray | None,
    local_exps: list[Any], *, n_q: int, is_complex: bool,
    scratch_pool: _ncb.HostScratchPool,
) -> None:
    """Execute adaptive 2:1 List-4 P2L across all target levels on host."""
    pl4 = _mirror_list4_plan(queue, plan_l4_dev)
    dt = np.dtype(sw_re.dtype)
    g_k = _b._gather_weights_knl(dt.str)
    x_re = scratch_pool.get("l4_x_re", (pl4.n_src_boxes, n_q), dt)
    g_k(src_weights=sw_re, box_gidx=pl4.src_gidx, x_src=x_re)
    x_im = (
        scratch_pool.get("l4_x_im", (pl4.n_src_boxes, n_q), dt)
        if is_complex else None
    )
    if is_complex:
        g_k(src_weights=sw_im, box_gidx=pl4.src_gidx, x_src=x_im)
    for lev, plv in pl4.level_plans:
        lo = local_exps[lev]
        yr, yi = (lo.re, lo.im) if is_complex else (lo, None)
        _run_list34_one(
            dt.str, plv, x_re, x_im, yr, yi, is_complex=is_complex,
            accumulate_out=True, scratch_pool=scratch_pool, tmp_key="l4_tmp_re",
        )
