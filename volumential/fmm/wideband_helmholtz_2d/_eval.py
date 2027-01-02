# SPDX-License-Identifier: MIT
"""Unified 100%-Loopty streaming far-field evaluator for 2D wideband FMM."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from volumential.fmm._wideband_2d_kernels import (
    D4_QUADRANT_MAP,
    WATSON_U2,
    WATSON_WE,
    native_c_wideband_2d_kernel,
)
from volumential.fmm._wideband_core import distinct_grad_buffers
from volumential.fmm.wideband_helmholtz_2d.specs import (
    _SIG_CHUNK_BYTES,
    _rows,
)


def _pack_and_fft_2d(
    lib: Any, c_str: str, rdt: np.dtype[Any], p_sig: int,
    src_boxes: np.ndarray, bins: np.ndarray, sc_r: np.ndarray, sc_i: np.ndarray,
    m_r: np.ndarray, m_i: np.ndarray, *, nt: int, use_p: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack compact cylindrical modes into spectrum and transform to signatures."""
    nb = src_boxes.size
    sp_r, sp_i = np.empty((nb, p_sig), dtype=rdt), np.empty((nb, p_sig), dtype=rdt)
    sig_r, sig_i = np.empty((nb, p_sig), dtype=rdt), np.empty((nb, p_sig), dtype=rdt)
    native_c_wideband_2d_kernel("pack_bessel_to_spec", c_str, parallel=use_p)(
        src_boxes=src_boxes, mode_bins=bins, mode_scale_re=sc_r, mode_scale_im=sc_i,
        m_in_re=m_r, m_in_im=m_i, spec_re=sp_r, spec_im=sp_i,
    )
    lib.fft_batch(sp_r, sp_i, sig_r, sig_i, 1, nt)
    return sig_r, sig_i


def _fft_and_unpack_2d(
    lib: Any, c_str: str, rdt: np.dtype[Any], p_sig: int,
    sig_r: np.ndarray, sig_i: np.ndarray, dst_boxes: np.ndarray,
    bins: np.ndarray, sc_r: np.ndarray, sc_i: np.ndarray,
    out_r: np.ndarray, out_i: np.ndarray, *, nt: int, use_p: bool,
) -> None:
    """Transform signatures back to spectrum and unpack into compact modes."""
    nb = dst_boxes.size
    sp_r, sp_i = np.empty((nb, p_sig), dtype=rdt), np.empty((nb, p_sig), dtype=rdt)
    lib.fft_batch(sig_r, sig_i, sp_r, sp_i, -1, nt)
    native_c_wideband_2d_kernel("unpack_spec_add_bessel", c_str, parallel=use_p)(
        dst_boxes=dst_boxes, mode_bins=bins, mode_scale_re=sc_r, mode_scale_im=sc_i,
        spec_re=sp_r, spec_im=sp_i, out_re=out_r, out_im=out_i,
    )


def _run_far_field_2d(
    solver: Any, lib: Any, *, has_chg: bool, cr_ord: np.ndarray, ci_ord: np.ndarray,
    has_dip: bool, pxr_ord: np.ndarray, pxi_ord: np.ndarray, pyr_ord: np.ndarray,
    pyi_ord: np.ndarray, kr: float, ki: float, nt: int, par_flag: bool, pg: int,
    pot_r: np.ndarray, pot_i: np.ndarray, gx_r: np.ndarray, gx_i: np.ndarray,
    gy_r: np.ndarray, gy_i: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, int]:
    """Streaming 100%-Loopty upward, M2L, List-3/4, downward, and L2P pass for 2D."""
    p2m_s = upward_s = m2l_s = downward_s = l2p_s = list3_s = list4_s = 0.0
    peak_bytes = cur_bytes = 0
    rdt, c_str, item_c = solver._rdt, solver._c_str, 2 * solver._rdt.itemsize

    def _add(nb: int) -> None:
        nonlocal cur_bytes, peak_bytes
        cur_bytes += nb
        peak_bytes = max(peak_bytes, cur_bytes)

    def _sub(nb: int) -> None:
        nonlocal cur_bytes
        cur_bytes = max(0, cur_bytes - nb)

    gxr_b, gxi_b, gyr_b, gyi_b = distinct_grad_buffers(
        2, pg, rdt, gx_r, gx_i, gy_r, gy_i
    )
    bundle = lib.stage_bundle

    def _s2e(
        tl: np.ndarray, ptr: np.ndarray, ss: np.ndarray, se: np.ndarray,
        cx: np.ndarray, cy: np.ndarray, op: Any, is_sing: int,
        out_r: np.ndarray, out_i: np.ndarray,
    ) -> None:
        bundle["eval_cyl_src_to_exp"](
            grp_tgt_loc=tl, grp_ptr=ptr, pair_src_start=ss, pair_src_end=se,
            box_cx=cx, box_cy=cy, sx=solver._sx_ord, sy=solver._sy_ord,
            has_chg=1 if has_chg else 0, cr=cr_ord, ci=ci_ord,
            has_dip=1 if has_dip else 0,
            pxr=pxr_ord, pxi=pxi_ord, pyr=pyr_ord, pyi=pyi_ord,
            kr=float(kr), ki=float(ki), rscale=float(op.rscale),
            p=int(op.p), is_singular=is_sing,
            watson_u2=WATSON_U2, watson_we=WATSON_WE, out_r=out_r, out_i=out_i,
        )

    def _e2t(
        ts: np.ndarray, te: np.ndarray, ptr: np.ndarray, psl: np.ndarray,
        cx: np.ndarray, cy: np.ndarray, op: Any, is_sing: int,
        er: np.ndarray, ei: np.ndarray,
    ) -> None:
        bundle["eval_cyl_exp_to_tgt"](
            grp_tgt_start=ts, grp_tgt_end=te, grp_ptr=ptr, pair_src_loc=psl,
            box_cx=cx, box_cy=cy, tx=solver._tx_ord, ty=solver._ty_ord,
            kr=float(kr), ki=float(ki), rscale=float(op.rscale),
            p=int(op.p), pg=int(pg), is_singular=is_sing,
            watson_u2=WATSON_U2, watson_we=WATSON_WE,
            exp_r=er, exp_i=ei, pot_r=pot_r, pot_i=pot_i,
            gx_r=gxr_b, gx_i=gxi_b, gy_r=gyr_b, gy_i=gyi_b,
        )

    l_r_map: dict[int, np.ndarray] = {}
    l_i_map: dict[int, np.ndarray] = {}
    m_ch_r: np.ndarray | None = None
    m_ch_i: np.ndarray | None = None
    m_ch_bytes = 0

    for ell in range(solver._max_level, 1, -1):
        op = solver._level_ops[ell]
        b0, b1 = int(solver._lvl_start[ell]), int(solver._lvl_end[ell])
        n_lvl, nterms = b1 - b0, 2 * op.p + 1
        m_bytes = n_lvl * nterms * item_c
        lvl_cx = np.ascontiguousarray(solver._cx[b0:b1], dtype=rdt)
        lvl_cy = np.ascontiguousarray(solver._cy[b0:b1], dtype=rdt)
        lr = np.zeros((n_lvl, nterms), dtype=rdt)
        li = np.zeros((n_lvl, nterms), dtype=rdt)
        _add(m_bytes)
        l_r_map[ell], l_i_map[ell] = lr, li

        if op.is_high:
            p_sig = op.P_sig
            s_bytes = n_lvl * p_sig * item_c
            sr = np.zeros((n_lvl, p_sig), dtype=rdt)
            si = np.zeros((n_lvl, p_sig), dtype=rdt)
            _add(s_bytes)
            if ell < solver._max_level and m_ch_r is not None and m_ch_i is not None:
                tu0 = time.perf_counter()
                for pb0, pb1, ch_sl, sl_rows, q_rows in op.m2m_hi_chunks:
                    use_p = par_flag and (ch_sl.size * p_sig >= 262144)
                    cs_r, cs_i = _pack_and_fft_2d(
                        lib, c_str, rdt, p_sig, ch_sl,
                        op.m2m_pack_bins, op.m2m_pack_sc_r, op.m2m_pack_sc_i,
                        m_ch_r, m_ch_i, nt=nt, use_p=use_p,
                    )
                    knl_m2m = native_c_wideband_2d_kernel(
                        "m2m_shift_accum", c_str, parallel=use_p
                    )
                    knl_m2m(
                        child_slot=sl_rows, child_quad=q_rows,
                        shift_up_re=op.shift_up_r, shift_up_im=op.shift_up_i,
                        child_sig_re=cs_r, child_sig_im=cs_i,
                        parent_sig_re=sr[pb0:pb1], parent_sig_im=si[pb0:pb1],
                    )
                upward_s += time.perf_counter() - tu0
            if m_ch_r is not None:
                m_ch_r = m_ch_i = None
                _sub(m_ch_bytes)
                m_ch_bytes = 0

            ls_loc, s_starts, s_ends, _, _ = solver._level_leaves_src[ell]
            if ls_loc.size > 0:
                tp0 = time.perf_counter()
                mt_r = np.zeros((n_lvl, nterms), dtype=rdt)
                mt_i = np.zeros((n_lvl, nterms), dtype=rdt)
                _s2e(
                    ls_loc, np.arange(ls_loc.size + 1, dtype=np.int32),
                    s_starts, s_ends, lvl_cx, lvl_cy, op, 0, mt_r, mt_i,
                )
                c_lim = _SIG_CHUNK_BYTES // max(16 * p_sig, 1)
                ch_sz = max(1, min(ls_loc.size, c_lim))
                for i0 in range(0, ls_loc.size, ch_sz):
                    sub = np.ascontiguousarray(ls_loc[i0 : i0 + ch_sz], np.int32)
                    use_p = par_flag and (sub.size * p_sig >= 262144)
                    or_, oi_ = _pack_and_fft_2d(
                        lib, c_str, rdt, p_sig, sub,
                        op.pack_bins, op.pack_sc_r, op.pack_sc_i,
                        mt_r, mt_i, nt=nt, use_p=use_p,
                    )
                    knl_add = native_c_wideband_2d_kernel(
                        "s_sig_add_indexed", c_str, parallel=use_p
                    )
                    knl_add(
                        dst_boxes=sub, add_sig_re=or_, add_sig_im=oi_,
                        dst_sig_re=sr, dst_sig_im=si,
                    )
                p2m_s += time.perf_counter() - tp0

            tm0 = time.perf_counter()
            if op.m2l_d4_chunks:
                q_sig = p_sig // 4
                sr_q, si_q = sr.reshape(n_lvl, 4, q_sig), si.reshape(n_lvl, 4, q_sig)
                for cb0, cb1, n_ec, src_r, tr_r, rq_r, dst_b in op.m2l_d4_chunks:
                    nb_c = cb1 - cb0
                    use_d4 = par_flag and (nb_c >= 4 and n_ec * p_sig >= 32768)
                    use_u = par_flag and (nb_c * nterms >= 262144)
                    lsig_r = np.empty((nb_c, 4, q_sig), dtype=rdt)
                    lsig_i = np.empty((nb_c, 4, q_sig), dtype=rdt)
                    knl_d4 = native_c_wideband_2d_kernel(
                        "m2l_high_d4", c_str, parallel=use_d4
                    )
                    knl_d4(
                        l2_src=src_r, l2_trow=tr_r, l2_rotq=rq_r,
                        q_map=D4_QUADRANT_MAP, t14_re=op.T14_r, t14_im=op.T14_i,
                        s_sig_re=sr_q, s_sig_im=si_q,
                        l_sig_re=lsig_r, l_sig_im=lsig_i,
                    )
                    _fft_and_unpack_2d(
                        lib, c_str, rdt, p_sig,
                        lsig_r.reshape(nb_c, p_sig), lsig_i.reshape(nb_c, p_sig),
                        dst_b, op.unpack_bins, op.unpack_sc_r, op.unpack_sc_i,
                        lr, li, nt=nt, use_p=use_u,
                    )
            m2l_s += time.perf_counter() - tm0

            mr_cur: np.ndarray | None = None
            mi_cur: np.ndarray | None = None
            if (ell > 2) or (ell in solver._l3_by_src_level):
                tu1 = time.perf_counter()
                mr_b = np.zeros((n_lvl, nterms), dtype=rdt)
                mi_b = np.zeros((n_lvl, nterms), dtype=rdt)
                _add(m_bytes)
                active = np.flatnonzero(solver._level_has_src[ell]).astype(np.int32)
                if active.size > 0:
                    c_lim = _SIG_CHUNK_BYTES // max(16 * p_sig, 1)
                    ch_sz = max(1, min(active.size, c_lim))
                    for i0 in range(0, active.size, ch_sz):
                        sub = np.ascontiguousarray(active[i0 : i0 + ch_sz], np.int32)
                        use_p = par_flag and (sub.size * nterms >= 262144)
                        _fft_and_unpack_2d(
                            lib, c_str, rdt, p_sig,
                            np.ascontiguousarray(sr[sub], dtype=rdt),
                            np.ascontiguousarray(si[sub], dtype=rdt),
                            sub, op.unpack_bins, op.unpack_sc_r, op.unpack_sc_i,
                            mr_b, mi_b, nt=nt, use_p=use_p,
                        )
                mr_cur, mi_cur = mr_b, mi_b
                upward_s += time.perf_counter() - tu1
            del sr, si
            _sub(s_bytes)
        else:
            mr_cur = np.zeros((n_lvl, nterms), dtype=rdt)
            mi_cur = np.zeros((n_lvl, nterms), dtype=rdt)
            _add(m_bytes)
            ls_loc, s_starts, s_ends, _, _ = solver._level_leaves_src[ell]
            if ls_loc.size > 0:
                tp0 = time.perf_counter()
                _s2e(
                    ls_loc, np.arange(ls_loc.size + 1, dtype=np.int32),
                    s_starts, s_ends, lvl_cx, lvl_cy, op, 0, mr_cur, mi_cur,
                )
                p2m_s += time.perf_counter() - tp0
            if ell < solver._max_level and m_ch_r is not None and m_ch_i is not None:
                tu0 = time.perf_counter()
                pc_ptr, pc_child, pc_quad = solver._m2m_csr_by_level[ell]
                if pc_child.size > 0:
                    p_c = solver._level_ops[ell + 1].p
                    work_m = pc_child.size * nterms * (2 * p_c + 1)
                    use_p = par_flag and (n_lvl >= 8 and work_m >= 65536)
                    native_c_wideband_2d_kernel("m2m_low", c_str, parallel=use_p)(
                        src_loc=_rows(pc_child, offsets=pc_ptr),
                        op_id=_rows(pc_quad, offsets=pc_ptr),
                        mat_t_re=op.m2m_low_t_r, mat_t_im=op.m2m_low_t_i,
                        x_in_re=m_ch_r, x_in_im=m_ch_i,
                        y_out_re=mr_cur, y_out_im=mi_cur,
                    )
                upward_s += time.perf_counter() - tu0
            if m_ch_r is not None:
                m_ch_r = m_ch_i = None
                _sub(m_ch_bytes)
                m_ch_bytes = 0
            l2_entry = solver._l2_by_level.get(ell)
            if l2_entry is not None and l2_entry[1].size > 0:
                tm0 = time.perf_counter()
                l2_ptr64, l2_sl_ro, _, _ = solver._l2_d4_by_level[ell]
                work_l = l2_sl_ro.size * nterms * nterms
                use_p = par_flag and (n_lvl >= 8 and work_l >= 65536)
                native_c_wideband_2d_kernel("m2l_low", c_str, parallel=use_p)(
                    src_loc=_rows(l2_sl_ro, offsets=l2_ptr64),
                    op_id=_rows(l2_entry[2], offsets=l2_ptr64),
                    mat_t_re=op.m2l_low_t_r, mat_t_im=op.m2l_low_t_i,
                    x_in_re=mr_cur, x_in_im=mi_cur, y_out_re=lr, y_out_im=li,
                )
                m2l_s += time.perf_counter() - tm0

        if (
            ell in solver._l3_by_src_level
            and mr_cur is not None
            and mi_cur is not None
        ):
            tl3 = time.perf_counter()
            g_ts, g_te, g_ptr, pair_sl = solver._l3_by_src_level[ell]
            _e2t(g_ts, g_te, g_ptr, pair_sl, lvl_cx, lvl_cy, op, 1, mr_cur, mi_cur)
            list3_s += time.perf_counter() - tl3
        if ell > 2:
            m_ch_r, m_ch_i = mr_cur, mi_cur
            m_ch_bytes = m_bytes if mr_cur is not None else 0
        elif mr_cur is not None:
            del mr_cur, mi_cur
            _sub(m_bytes)

    for ell in range(2, solver._max_level + 1):
        op = solver._level_ops[ell]
        b0, b1 = int(solver._lvl_start[ell]), int(solver._lvl_end[ell])
        n_lvl, nterms = b1 - b0, 2 * op.p + 1
        lvl_cx = np.ascontiguousarray(solver._cx[b0:b1], dtype=rdt)
        lvl_cy = np.ascontiguousarray(solver._cy[b0:b1], dtype=rdt)
        lr, li = l_r_map[ell], l_i_map[ell]

        if ell in solver._l4_by_tgt_level:
            tl4 = time.perf_counter()
            g_tl, g_ptr, p_ss, p_se = solver._l4_by_tgt_level[ell]
            _s2e(g_tl, g_ptr, p_ss, p_se, lvl_cx, lvl_cy, op, 1, lr, li)
            list4_s += time.perf_counter() - tl4

        lt_loc, t_starts, t_ends, _, _ = solver._level_leaves_tgt[ell]
        if lt_loc.size > 0:
            tlp = time.perf_counter()
            _e2t(
                t_starts, t_ends, np.arange(lt_loc.size + 1, dtype=np.int32),
                lt_loc, lvl_cx, lvl_cy, op, 0, lr, li,
            )
            l2p_s += time.perf_counter() - tlp

        if ell < solver._max_level:
            td0 = time.perf_counter()
            lc_r, lc_i = l_r_map[ell + 1], l_i_map[ell + 1]
            if op.is_high:
                p_sig = op.P_sig
                for p_sub, pair_p, pair_c, pair_q in op.l2l_hi_chunks:
                    use_p = par_flag and (p_sub.size * p_sig >= 262144)
                    use_c = par_flag and (pair_c.size * p_sig >= 262144)
                    ls_r, ls_i = _pack_and_fft_2d(
                        lib, c_str, rdt, p_sig, p_sub,
                        op.pack_bins, op.pack_sc_r, op.pack_sc_i,
                        lr, li, nt=nt, use_p=use_p,
                    )
                    sh_r = np.empty((pair_c.size, p_sig), dtype=rdt)
                    sh_i = np.empty((pair_c.size, p_sig), dtype=rdt)
                    knl_l2l = native_c_wideband_2d_kernel(
                        "l2l_shift_mul", c_str, parallel=use_c
                    )
                    knl_l2l(
                        pair_par=pair_p, pair_quad=pair_q,
                        shift_dn_re=op.shift_dn_r, shift_dn_im=op.shift_dn_i,
                        parent_sig_re=ls_r, parent_sig_im=ls_i,
                        shifted_re=sh_r, shifted_im=sh_i,
                    )
                    _fft_and_unpack_2d(
                        lib, c_str, rdt, p_sig, sh_r, sh_i, pair_c,
                        op.l2l_unpack_bins, op.l2l_unpack_sc_r, op.l2l_unpack_sc_i,
                        lc_r, lc_i, nt=nt, use_p=use_c,
                    )
            else:
                act_ch, act_par, act_quad = solver._l2l_active_by_level[ell + 1]
                if act_ch.size > 0:
                    p_c = solver._level_ops[ell + 1].p
                    work_l2l = act_ch.size * nterms * (2 * p_c + 1)
                    use_p = par_flag and (act_ch.size >= 8 and work_l2l >= 65536)
                    native_c_wideband_2d_kernel("l2l_low", c_str, parallel=use_p)(
                        child_ids=act_ch, child_parent=act_par, child_quad=act_quad,
                        mat_t_re=op.l2l_low_t_r, mat_t_im=op.l2l_low_t_i,
                        lp_re=lr, lp_im=li, lc_re=lc_r, lc_im=lc_i,
                    )
            downward_s += time.perf_counter() - td0
        del l_r_map[ell], l_i_map[ell]
        _sub(n_lvl * nterms * item_c)

    return p2m_s, upward_s, m2l_s, downward_s, l2p_s, list3_s, list4_s, peak_bytes
