# SPDX-License-Identifier: MIT
"""Pre-bound Loopty kernel far-field execution path for 2D wideband Helmholtz FMM."""

from __future__ import annotations

import time
from typing import Any

import numpy as np


def _run_bound_far_field_2d(
    self: Any,
    lib: Any,
    ws: dict[str, Any],
    *,
    has_chg: bool,
    cr_ord: np.ndarray,
    ci_ord: np.ndarray,
    has_dip: bool,
    pxr_ord: np.ndarray,
    pxi_ord: np.ndarray,
    pyr_ord: np.ndarray,
    pyi_ord: np.ndarray,
    kr: float,
    ki: float,
    nt: int,
    pg: int,
    pot_r: np.ndarray,
    pot_i: np.ndarray,
    gx_r: np.ndarray,
    gx_i: np.ndarray,
    gy_r: np.ndarray,
    gy_i: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, int]:
    """Execute upward, M2L, List-3/4, downward, and L2P via pre-bound workspaces."""
    p2m_s = 0.0
    upward_s = 0.0
    m2l_s = 0.0
    downward_s = 0.0
    l2p_s = 0.0
    list3_s = 0.0
    list4_s = 0.0
    l_r_ws = ws["l_r"]
    l_i_ws = ws["l_i"]
    m_r_ws = ws["m_r"]
    m_i_ws = ws["m_i"]
    s_r_ws = ws["s_r"]
    s_i_ws = ws["s_i"]
    peak_far_bytes = int(ws["est_bytes"])

    # ===== UPWARD + M2L + LIST-3 (PRE-BOUND LOOPTY KERNELS) =====
    for ell in range(self._max_level, 1, -1):
        op = self._level_ops[ell]
        b0, b1 = int(self._lvl_start[ell]), int(self._lvl_end[ell])
        lr = l_r_ws[ell]
        li = l_i_ws[ell]
        mr = m_r_ws[ell]
        mi = m_i_ws[ell]
        lr.fill(0.0)
        li.fill(0.0)
        mr.fill(0.0)
        mi.fill(0.0)

        if op.is_high:
            sr = s_r_ws[ell]
            si = s_i_ws[ell]
            sr.fill(0.0)
            si.fill(0.0)

            # (a) Child M2M into signature buffer
            if ell in ws["m2m_hi_steps"]:
                tu0 = time.perf_counter()
                for b_pack, fft_args, b_shacc in ws["m2m_hi_steps"][ell]:
                    b_pack()
                    n_sl, p_sig_c, sp_r, sp_i, cs_r, cs_i = fft_args
                    rc = lib.fft_235_batch_2d_c(
                        n_sl, p_sig_c, sp_r, sp_i, cs_r, cs_i, 1, nt
                    )
                    if rc != 0:
                        raise MemoryError("AOT high-freq M2M FFT failed")
                    b_shacc()
                upward_s += time.perf_counter() - tu0

            # (b) Leaf P2M -> M2S -> add into sr/si
            ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
            if ls_loc.size > 0:
                tp0 = time.perf_counter()
                rc = lib.eval_p2m_level_2d_c(
                    ls_loc.size,
                    ls_loc,
                    s_starts,
                    s_ends,
                    bcx,
                    bcy,
                    self._sx_ord,
                    self._sy_ord,
                    1 if has_chg else 0,
                    cr_ord,
                    ci_ord,
                    1 if has_dip else 0,
                    pxr_ord,
                    pxi_ord,
                    pyr_ord,
                    pyi_ord,
                    kr,
                    ki,
                    op.rscale,
                    op.p,
                    nt,
                    mr,
                    mi,
                )
                if rc != 0:
                    raise MemoryError("AOT P2M allocation failed")
                for b_pack, fft_args, b_sadd in ws["m2s_steps"][ell]:
                    b_pack()
                    nb_c, p_sig_c, sp_r, sp_i, out_r, out_i = fft_args
                    rc = lib.fft_235_batch_2d_c(
                        nb_c, p_sig_c, sp_r, sp_i, out_r, out_i, 1, nt
                    )
                    if rc != 0:
                        raise MemoryError("AOT M2S FFT failed")
                    b_sadd()
                p2m_s += time.perf_counter() - tp0

            # (c) High-frequency Rokhlin D4 diagonal M2L
            if ell in ws["m2l_d4_steps"]:
                tm0 = time.perf_counter()
                for b_d4, fft_args, b_unp in ws["m2l_d4_steps"][ell]:
                    b_d4()
                    nb_c, p_sig_c, ls_r, ls_i, sp_r, sp_i = fft_args
                    rc = lib.fft_235_batch_2d_c(
                        nb_c, p_sig_c, ls_r, ls_i, sp_r, sp_i, -1, nt
                    )
                    if rc != 0:
                        raise MemoryError("AOT high-freq M2L FFT failed")
                    b_unp()
                m2l_s += time.perf_counter() - tm0

            # (d) Extract compact m_cur if parent or List-3 needs it
            if ell in ws["s2m_steps"]:
                tu1 = time.perf_counter()
                mr.fill(0.0)
                mi.fill(0.0)
                for sub_act, fft_args, b_unp in ws["s2m_steps"][ell]:
                    nb_c, p_sig_c, in_r, in_i, sp_r, sp_i = fft_args
                    if sub_act is not None:
                        in_r[:] = sr[sub_act]
                        in_i[:] = si[sub_act]
                    rc = lib.fft_235_batch_2d_c(
                        nb_c, p_sig_c, in_r, in_i, sp_r, sp_i, -1, nt
                    )
                    if rc != 0:
                        raise MemoryError("AOT S2M FFT failed")
                    b_unp()
                upward_s += time.perf_counter() - tu1

            # (e) List-3 M2P for source boxes at this level
            if ell in self._l3_by_src_level:
                tl3 = time.perf_counter()
                g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
                scx = np.ascontiguousarray(
                    self._cx[b0:b1], dtype=np.float64
                )
                scy = np.ascontiguousarray(
                    self._cy[b0:b1], dtype=np.float64
                )
                rc = lib.eval_list3_m2p_grouped_2d_c(
                    g_ts.size,
                    g_ts,
                    g_te,
                    g_ptr,
                    pair_sl,
                    scx,
                    scy,
                    self._tx_ord,
                    self._ty_ord,
                    kr,
                    ki,
                    op.rscale,
                    op.p,
                    pg,
                    nt,
                    mr,
                    mi,
                    pot_r,
                    pot_i,
                    gx_r,
                    gx_i,
                    gy_r,
                    gy_i,
                )
                if rc != 0:
                    raise MemoryError("AOT List-3 M2P failed")
                list3_s += time.perf_counter() - tl3
        else:
            # Low-frequency Bessel/Hankel level
            ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
            if ls_loc.size > 0:
                tp0 = time.perf_counter()
                rc = lib.eval_p2m_level_2d_c(
                    ls_loc.size,
                    ls_loc,
                    s_starts,
                    s_ends,
                    bcx,
                    bcy,
                    self._sx_ord,
                    self._sy_ord,
                    1 if has_chg else 0,
                    cr_ord,
                    ci_ord,
                    1 if has_dip else 0,
                    pxr_ord,
                    pxi_ord,
                    pyr_ord,
                    pyi_ord,
                    kr,
                    ki,
                    op.rscale,
                    op.p,
                    nt,
                    mr,
                    mi,
                )
                if rc != 0:
                    raise MemoryError("AOT P2M allocation failed")
                p2m_s += time.perf_counter() - tp0

            if ell in ws["m2m_low_fn"]:
                tu0 = time.perf_counter()
                ws["m2m_low_fn"][ell]()
                upward_s += time.perf_counter() - tu0

            if ell in ws["m2l_low_fn"]:
                tm0 = time.perf_counter()
                ws["m2l_low_fn"][ell]()
                m2l_s += time.perf_counter() - tm0

            if ell in self._l3_by_src_level:
                tl3 = time.perf_counter()
                g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
                scx = np.ascontiguousarray(
                    self._cx[b0:b1], dtype=np.float64
                )
                scy = np.ascontiguousarray(
                    self._cy[b0:b1], dtype=np.float64
                )
                rc = lib.eval_list3_m2p_grouped_2d_c(
                    g_ts.size,
                    g_ts,
                    g_te,
                    g_ptr,
                    pair_sl,
                    scx,
                    scy,
                    self._tx_ord,
                    self._ty_ord,
                    kr,
                    ki,
                    op.rscale,
                    op.p,
                    pg,
                    nt,
                    mr,
                    mi,
                    pot_r,
                    pot_i,
                    gx_r,
                    gx_i,
                    gy_r,
                    gy_i,
                )
                if rc != 0:
                    raise MemoryError("AOT List-3 M2P failed")
                list3_s += time.perf_counter() - tl3

    # ===== DOWNWARD + LIST-4 + L2P (PRE-BOUND LOOPTY KERNELS) =====
    for ell in range(2, self._max_level + 1):
        op = self._level_ops[ell]
        b0, b1 = int(self._lvl_start[ell]), int(self._lvl_end[ell])
        lr = l_r_ws[ell]
        li = l_i_ws[ell]

        if ell in self._l4_by_tgt_level:
            tl4 = time.perf_counter()
            g_tl, g_ptr, p_ss, p_se = self._l4_by_tgt_level[ell]
            tcx = np.ascontiguousarray(self._cx[b0:b1], dtype=np.float64)
            tcy = np.ascontiguousarray(self._cy[b0:b1], dtype=np.float64)
            rc = lib.eval_list4_p2l_grouped_2d_c(
                g_tl.size,
                g_tl,
                g_ptr,
                p_ss,
                p_se,
                tcx,
                tcy,
                self._sx_ord,
                self._sy_ord,
                1 if has_chg else 0,
                cr_ord,
                ci_ord,
                1 if has_dip else 0,
                pxr_ord,
                pxi_ord,
                pyr_ord,
                pyi_ord,
                kr,
                ki,
                op.rscale,
                op.p,
                nt,
                lr,
                li,
            )
            if rc != 0:
                raise MemoryError("AOT List-4 P2L allocation failed")
            list4_s += time.perf_counter() - tl4

        lt_loc, t_starts, t_ends, bcx, bcy = self._level_leaves_tgt[ell]
        if lt_loc.size > 0:
            tlp = time.perf_counter()
            rc = lib.eval_l2p_level_2d_c(
                lt_loc.size,
                lt_loc,
                t_starts,
                t_ends,
                bcx,
                bcy,
                self._tx_ord,
                self._ty_ord,
                kr,
                ki,
                op.rscale,
                op.p,
                pg,
                nt,
                lr,
                li,
                pot_r,
                pot_i,
                gx_r,
                gx_i,
                gy_r,
                gy_i,
            )
            if rc != 0:
                raise MemoryError("AOT L2P allocation failed")
            l2p_s += time.perf_counter() - tlp

        if ell < self._max_level:
            td0 = time.perf_counter()
            if op.is_high:
                if ell in ws["l2l_hi_steps"]:
                    for (
                        b_pack,
                        ifft_args,
                        b_shmul,
                        fft_args,
                        b_unp,
                    ) in ws["l2l_hi_steps"][ell]:
                        b_pack()
                        np_c, p_sig_c, sp_r, sp_i, ls_r, ls_i = ifft_args
                        rc = lib.fft_235_batch_2d_c(
                            np_c, p_sig_c, sp_r, sp_i, ls_r, ls_i, 1, nt
                        )
                        if rc != 0:
                            raise MemoryError(
                                "AOT high-freq L2L IFFT failed"
                            )
                        b_shmul()
                        n_pairs, p_sig_c2, sh_r, sh_i = fft_args
                        rc = lib.fft_235_batch_2d_c(
                            n_pairs,
                            p_sig_c2,
                            sh_r,
                            sh_i,
                            sh_r,
                            sh_i,
                            -1,
                            nt,
                        )
                        if rc != 0:
                            raise MemoryError(
                                "AOT high-freq L2L FFT failed"
                            )
                        b_unp()
            elif ell in ws["l2l_low_fn"]:
                ws["l2l_low_fn"][ell]()
            downward_s += time.perf_counter() - td0

    return (
        p2m_s,
        upward_s,
        m2l_s,
        downward_s,
        l2p_s,
        list3_s,
        list4_s,
        peak_far_bytes,
    )
