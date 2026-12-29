# SPDX-License-Identifier: MIT
"""Streaming far-field execution (compiled C99 and NumPy) for 2D wideband FMM."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from volumential.fmm.wideband_helmholtz_2d._math import (
    _L2_OFF_BASE,
    _L2_OFF_FLIP,
    _L2_OFF_ROTQ,
)
from volumential.fmm.wideband_helmholtz_2d.specs import (
    _SIG_CHUNK_BYTES,
    _rows,
)


def _run_streaming_far_field_2d(
    self: Any,
    lib: Any | None,
    *,
    has_chg: bool,
    chg_ord: np.ndarray | None,
    cr_ord: np.ndarray,
    ci_ord: np.ndarray,
    has_dip: bool,
    px_ord: np.ndarray | None,
    py_ord: np.ndarray | None,
    pxr_ord: np.ndarray,
    pxi_ord: np.ndarray,
    pyr_ord: np.ndarray,
    pyi_ord: np.ndarray,
    kr: float,
    ki: float,
    nt: int,
    par_flag: bool,
    pg: int,
    pot_r: np.ndarray,
    pot_i: np.ndarray,
    gx_r: np.ndarray,
    gx_i: np.ndarray,
    gy_r: np.ndarray,
    gy_i: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, int]:
    """Execute level-streaming upward, M2L, List-3/4, downward, and L2P passes."""
    p2m_s = 0.0
    upward_s = 0.0
    m2l_s = 0.0
    downward_s = 0.0
    l2p_s = 0.0
    list3_s = 0.0
    list4_s = 0.0
    peak_far_bytes = 0
    cur_far_bytes = 0

    def _track_add(nbytes: int) -> None:
        nonlocal cur_far_bytes, peak_far_bytes
        cur_far_bytes += nbytes
        peak_far_bytes = max(peak_far_bytes, cur_far_bytes)

    def _track_sub(nbytes: int) -> None:
        nonlocal cur_far_bytes
        cur_far_bytes = max(0, cur_far_bytes - nbytes)

    # Compact local expansions l_modes[ell] stored as (n_lvl, 2*p+1)
    l_modes_r: dict[int, np.ndarray] = {}
    l_modes_i: dict[int, np.ndarray] = {}

    # Child compact multipole modes carried one level up
    m_child_r: np.ndarray | None = None
    m_child_i: np.ndarray | None = None
    m_child_bytes = 0

    # ===== UPWARD + M2L + LIST-3 STREAMING (ell = max_level .. 2) =====
    for ell in range(self._max_level, 1, -1):
        op = self._level_ops[ell]
        b0, b1 = int(self._lvl_start[ell]), int(self._lvl_end[ell])
        n_lvl = b1 - b0
        nterms = 2 * op.p + 1
        m_bytes = 2 * n_lvl * nterms * 8

        lr = np.zeros((n_lvl, nterms), dtype=np.float64)
        li = np.zeros((n_lvl, nterms), dtype=np.float64)
        _track_add(m_bytes)
        l_modes_r[ell] = lr
        l_modes_i[ell] = li

        if op.is_high:
            p_sig = op.P_sig
            s_bytes = 2 * n_lvl * p_sig * 8
            sr = np.zeros((n_lvl, p_sig), dtype=np.float64)
            si = np.zeros((n_lvl, p_sig), dtype=np.float64)
            _track_add(s_bytes)

            # (a) Child M2M into signature buffer (low->high and high->high)
            if (
                ell < self._max_level
                and m_child_r is not None
                and m_child_i is not None
            ):
                tu0 = time.perf_counter()
                op_c = self._level_ops[ell + 1]
                pc_loc = self._parent_children_loc[ell]
                assert (
                    op.shift_up_r is not None and op.shift_up_i is not None
                )
                if lib is not None:
                    from volumential.fmm._wideband_2d_kernels import (
                        native_c_wideband_2d_kernel,
                    )

                    if op.m2m_hi_chunks:
                        assert (
                            op.m2m_pack_bins is not None
                            and op.m2m_pack_sc_r is not None
                            and op.m2m_pack_sc_i is not None
                        )
                        for (
                            pb0,
                            pb1,
                            ch_slice,
                            slots_rows,
                            quads_rows,
                        ) in op.m2m_hi_chunks:
                            n_sl = ch_slice.size
                            use_par = par_flag and (n_sl * p_sig >= 262144)
                            k_pack = native_c_wideband_2d_kernel(
                                "pack_bessel_to_spec",
                                "<c16",
                                parallel=use_par,
                            )
                            k_shacc = native_c_wideband_2d_kernel(
                                "m2m_shift_accum",
                                "<c16",
                                parallel=use_par,
                            )
                            spec_r = np.empty(
                                (n_sl, p_sig), dtype=np.float64
                            )
                            spec_i = np.empty(
                                (n_sl, p_sig), dtype=np.float64
                            )
                            csig_r = np.empty(
                                (n_sl, p_sig), dtype=np.float64
                            )
                            csig_i = np.empty(
                                (n_sl, p_sig), dtype=np.float64
                            )
                            k_pack(
                                src_boxes=ch_slice,
                                mode_bins=op.m2m_pack_bins,
                                mode_scale_re=op.m2m_pack_sc_r,
                                mode_scale_im=op.m2m_pack_sc_i,
                                m_in_re=m_child_r,
                                m_in_im=m_child_i,
                                spec_re=spec_r,
                                spec_im=spec_i,
                            )
                            rc = lib.fft_235_batch_2d_c(
                                n_sl,
                                p_sig,
                                spec_r,
                                spec_i,
                                csig_r,
                                csig_i,
                                1,
                                nt,
                            )
                            if rc != 0:
                                raise MemoryError(
                                    "AOT high-freq M2M FFT failed"
                                )
                            k_shacc(
                                child_slot=slots_rows,
                                child_quad=quads_rows,
                                shift_up_re=op.shift_up_r,
                                shift_up_im=op.shift_up_i,
                                child_sig_re=csig_r,
                                child_sig_im=csig_i,
                                parent_sig_re=sr[pb0:pb1],
                                parent_sig_im=si[pb0:pb1],
                            )
                else:
                    mc = m_child_r + 1j * m_child_i
                    ns_c = np.arange(-op_c.p, op_c.p + 1, dtype=np.int32)
                    rot_c = np.array([1.0, 1.0j, -1.0, -1.0j])[(-ns_c) & 3]
                    sc_c = (op_c.rscale ** np.abs(ns_c)) * rot_c
                    bins_c = np.where(ns_c >= 0, ns_c, p_sig + ns_c)
                    sh_up = op.shift_up_r + 1j * op.shift_up_i
                    sc_acc = np.zeros((n_lvl, p_sig), dtype=np.complex128)
                    for q in range(4):
                        ch_q = pc_loc[:, q]
                        valid = ch_q >= 0
                        if not np.any(valid):
                            continue
                        spec = np.zeros(
                            (int(np.sum(valid)), p_sig), dtype=np.complex128
                        )
                        spec[:, bins_c] = mc[ch_q[valid]] * sc_c[None, :]
                        sc_acc[valid] += (
                            np.fft.ifft(spec, axis=1) * float(p_sig)
                        ) * sh_up[q][None, :]
                    sr += sc_acc.real
                    si += sc_acc.imag
                upward_s += time.perf_counter() - tu0
                m_child_r = None
                m_child_i = None
                _track_sub(m_child_bytes)
                m_child_bytes = 0

            # (b) Leaf P2M at this high-freq level -> M2S -> add into sr/si
            ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
            if ls_loc.size > 0:
                tp0 = time.perf_counter()
                mr_tmp = np.zeros((n_lvl, nterms), dtype=np.float64)
                mi_tmp = np.zeros((n_lvl, nterms), dtype=np.float64)
                if lib is not None:
                    from volumential.fmm._wideband_2d_kernels import (
                        native_c_wideband_2d_kernel,
                    )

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
                        mr_tmp,
                        mi_tmp,
                    )
                    if rc != 0:
                        raise MemoryError("AOT P2M allocation failed")
                    assert (
                        op.pack_bins is not None
                        and op.pack_sc_r is not None
                        and op.pack_sc_i is not None
                    )
                    k_pack = native_c_wideband_2d_kernel(
                        "pack_bessel_to_spec", "<c16", parallel=par_flag
                    )
                    k_sadd = native_c_wideband_2d_kernel(
                        "s_sig_add_indexed", "<c16", parallel=par_flag
                    )
                    ch_sz = max(
                        1,
                        min(
                            ls_loc.size,
                            _SIG_CHUNK_BYTES // max(16 * p_sig, 1),
                        ),
                    )
                    for i0 in range(0, ls_loc.size, ch_sz):
                        i1 = min(ls_loc.size, i0 + ch_sz)
                        sub_loc = np.ascontiguousarray(
                            ls_loc[i0:i1], dtype=np.int32
                        )
                        nb_c = i1 - i0
                        spec_r = np.empty((nb_c, p_sig), dtype=np.float64)
                        spec_i = np.empty((nb_c, p_sig), dtype=np.float64)
                        out_r = np.empty((nb_c, p_sig), dtype=np.float64)
                        out_i = np.empty((nb_c, p_sig), dtype=np.float64)
                        k_pack(
                            src_boxes=sub_loc,
                            mode_bins=op.pack_bins,
                            mode_scale_re=op.pack_sc_r,
                            mode_scale_im=op.pack_sc_i,
                            m_in_re=mr_tmp,
                            m_in_im=mi_tmp,
                            spec_re=spec_r,
                            spec_im=spec_i,
                        )
                        rc = lib.fft_235_batch_2d_c(
                            nb_c,
                            p_sig,
                            spec_r,
                            spec_i,
                            out_r,
                            out_i,
                            1,
                            nt,
                        )
                        if rc != 0:
                            raise MemoryError("AOT M2S FFT failed")
                        k_sadd(
                            dst_boxes=sub_loc,
                            add_sig_re=out_r,
                            add_sig_im=out_i,
                            dst_sig_re=sr,
                            dst_sig_im=si,
                        )
                else:
                    m_tmp = np.zeros((n_lvl, nterms), dtype=np.complex128)
                    self._p2m_level_numpy(
                        ell,
                        op,
                        has_chg,
                        chg_ord,
                        has_dip,
                        px_ord,
                        py_ord,
                        m_tmp,
                    )
                    ns = np.arange(-op.p, op.p + 1, dtype=np.int32)
                    rot = np.array([1.0, 1.0j, -1.0, -1.0j])[(-ns) & 3]
                    bins = np.where(ns >= 0, ns, p_sig + ns)
                    spec = np.zeros(
                        (ls_loc.size, p_sig), dtype=np.complex128
                    )
                    spec[:, bins] = m_tmp[ls_loc] * rot[None, :]
                    s_add = np.fft.ifft(spec, axis=1) * float(p_sig)
                    sr[ls_loc] += s_add.real
                    si[ls_loc] += s_add.imag
                p2m_s += time.perf_counter() - tp0

            # (c) High-frequency Rokhlin diagonal M2L
            tm0 = time.perf_counter()
            l2_ptr, l2_sl, l2_oid = self._l2_by_level.get(
                ell,
                (
                    np.zeros(n_lvl + 1, dtype=np.int32),
                    np.empty(0, dtype=np.int32),
                    np.empty(0, dtype=np.int32),
                ),
            )
            if l2_sl.size > 0:
                assert op.T_high_r is not None and op.T_high_i is not None
                if lib is not None:
                    from volumential.fmm._wideband_2d_kernels import (
                        D4_QUADRANT_MAP,
                        native_c_wideband_2d_kernel,
                    )

                    assert (
                        op.T14_r is not None
                        and op.T14_i is not None
                        and op.unpack_bins is not None
                        and op.unpack_sc_r is not None
                        and op.unpack_sc_i is not None
                    )
                    q_sig = p_sig // 4
                    sr_q = sr.reshape(n_lvl, 4, q_sig)
                    si_q = si.reshape(n_lvl, 4, q_sig)
                    for (
                        cb0,
                        cb1,
                        n_edges_c,
                        src_rows,
                        tr_rows,
                        rq_rows,
                        dst_b,
                    ) in op.m2l_d4_chunks:
                        nb_c = cb1 - cb0
                        use_par_d4 = par_flag and (
                            nb_c >= 4 and n_edges_c * p_sig >= 32768
                        )
                        use_par_u = par_flag and (nb_c * nterms >= 262144)
                        k_d4 = native_c_wideband_2d_kernel(
                            "m2l_high_d4", "<c16", parallel=use_par_d4
                        )
                        k_unp = native_c_wideband_2d_kernel(
                            "unpack_spec_add_bessel",
                            "<c16",
                            parallel=use_par_u,
                        )
                        lsig_r = np.empty(
                            (nb_c, 4, q_sig), dtype=np.float64
                        )
                        lsig_i = np.empty(
                            (nb_c, 4, q_sig), dtype=np.float64
                        )
                        k_d4(
                            l2_src=src_rows,
                            l2_trow=tr_rows,
                            l2_rotq=rq_rows,
                            q_map=D4_QUADRANT_MAP,
                            t14_re=op.T14_r,
                            t14_im=op.T14_i,
                            s_sig_re=sr_q,
                            s_sig_im=si_q,
                            l_sig_re=lsig_r,
                            l_sig_im=lsig_i,
                        )
                        spec_r = np.empty((nb_c, p_sig), dtype=np.float64)
                        spec_i = np.empty((nb_c, p_sig), dtype=np.float64)
                        rc = lib.fft_235_batch_2d_c(
                            nb_c,
                            p_sig,
                            lsig_r.reshape(nb_c, p_sig),
                            lsig_i.reshape(nb_c, p_sig),
                            spec_r,
                            spec_i,
                            -1,
                            nt,
                        )
                        if rc != 0:
                            raise MemoryError("AOT high-freq M2L FFT failed")
                        k_unp(
                            dst_boxes=dst_b,
                            mode_bins=op.unpack_bins,
                            mode_scale_re=op.unpack_sc_r,
                            mode_scale_im=op.unpack_sc_i,
                            spec_re=spec_r,
                            spec_im=spec_i,
                            out_re=lr,
                            out_im=li,
                        )
                else:
                    t7 = op.T_high_r + 1j * op.T_high_i
                    q_step = p_sig // 4
                    js = np.arange(p_sig, dtype=np.int32)
                    t_cache: dict[int, np.ndarray] = {}
                    s_c = sr + 1j * si
                    ns = np.arange(-op.p, op.p + 1, dtype=np.int32)
                    rot_p = np.array([1.0, 1.0j, -1.0, -1.0j])[ns & 3]
                    bins = np.where(ns >= 0, ns, p_sig + ns)
                    for b_loc in range(n_lvl):
                        e0, e1 = int(l2_ptr[b_loc]), int(l2_ptr[b_loc + 1])
                        if e0 >= e1:
                            continue
                        lsig = np.zeros(p_sig, dtype=np.complex128)
                        for e in range(e0, e1):
                            oid = int(l2_oid[e])
                            t_vec = t_cache.get(oid)
                            if t_vec is None:
                                b7 = int(_L2_OFF_BASE[oid])
                                flip = int(_L2_OFF_FLIP[oid])
                                sh = int(_L2_OFF_ROTQ[oid]) * q_step
                                idx_t = (
                                    (sh - js) % p_sig
                                    if flip
                                    else (js - sh) % p_sig
                                )
                                t_vec = t7[b7, idx_t]
                                t_cache[oid] = t_vec
                            lsig += t_vec * s_c[l2_sl[e]]
                        spec = np.fft.fft(lsig) / float(p_sig)
                        lm = rot_p * spec[bins]
                        lr[b_loc] += lm.real
                        li[b_loc] += lm.imag
            m2l_s += time.perf_counter() - tm0

            # (d) Extract compact m_cur if parent or List-3 needs it
            need_m_cur = (ell > 2) or (ell in self._l3_by_src_level)
            if need_m_cur:
                mr_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
                mi_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
                _track_add(m_bytes)
                tu1 = time.perf_counter()
                has_src = self._level_has_src[ell]
                if lib is not None:
                    from volumential.fmm._wideband_2d_kernels import (
                        native_c_wideband_2d_kernel,
                    )

                    active = np.flatnonzero(has_src).astype(np.int32)
                    if active.size > 0:
                        assert (
                            op.unpack_bins is not None
                            and op.unpack_sc_r is not None
                            and op.unpack_sc_i is not None
                        )
                        k_unp = native_c_wideband_2d_kernel(
                            "unpack_spec_add_bessel",
                            "<c16",
                            parallel=par_flag,
                        )
                        ch_sz = max(
                            1,
                            min(
                                active.size,
                                _SIG_CHUNK_BYTES // max(16 * p_sig, 1),
                            ),
                        )
                        for i0 in range(0, active.size, ch_sz):
                            i1 = min(active.size, i0 + ch_sz)
                            sub_act = np.ascontiguousarray(
                                active[i0:i1], dtype=np.int32
                            )
                            nb_c = i1 - i0
                            in_r = np.ascontiguousarray(
                                sr[sub_act], dtype=np.float64
                            )
                            in_i = np.ascontiguousarray(
                                si[sub_act], dtype=np.float64
                            )
                            spec_r = np.empty(
                                (nb_c, p_sig), dtype=np.float64
                            )
                            spec_i = np.empty(
                                (nb_c, p_sig), dtype=np.float64
                            )
                            rc = lib.fft_235_batch_2d_c(
                                nb_c,
                                p_sig,
                                in_r,
                                in_i,
                                spec_r,
                                spec_i,
                                -1,
                                nt,
                            )
                            if rc != 0:
                                raise MemoryError("AOT S2M FFT failed")
                            k_unp(
                                dst_boxes=sub_act,
                                mode_bins=op.unpack_bins,
                                mode_scale_re=op.unpack_sc_r,
                                mode_scale_im=op.unpack_sc_i,
                                spec_re=spec_r,
                                spec_im=spec_i,
                                out_re=mr_cur,
                                out_im=mi_cur,
                            )
                else:
                    s_c = sr + 1j * si
                    ns = np.arange(-op.p, op.p + 1, dtype=np.int32)
                    rot_p = np.array([1.0, 1.0j, -1.0, -1.0j])[ns & 3]
                    bins = np.where(ns >= 0, ns, p_sig + ns)
                    active = np.flatnonzero(has_src)
                    if active.size > 0:
                        spec = np.fft.fft(s_c[active], axis=1) / float(p_sig)
                        mc = spec[:, bins] * rot_p[None, :]
                        mr_cur[active] = mc.real
                        mi_cur[active] = mc.imag
                upward_s += time.perf_counter() - tu1
            else:
                mr_cur = None
                mi_cur = None

            del sr, si
            _track_sub(s_bytes)

            # (e) List-3 M2P for source boxes at this level
            if (
                ell in self._l3_by_src_level
                and mr_cur is not None
                and mi_cur is not None
            ):
                tl3 = time.perf_counter()
                if lib is not None:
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
                        mr_cur,
                        mi_cur,
                        pot_r,
                        pot_i,
                        gx_r,
                        gx_i,
                        gy_r,
                        gy_i,
                    )
                    if rc != 0:
                        raise MemoryError("AOT List-3 M2P failed")
                else:
                    pot_c = pot_r + 1j * pot_i
                    gx_c = (gx_r + 1j * gx_i) if pg == 2 else None
                    gy_c = (gy_r + 1j * gy_i) if pg == 2 else None
                    self._list3_m2p_level_numpy(
                        ell, op, mr_cur + 1j * mi_cur, pg, pot_c, gx_c, gy_c
                    )
                    pot_r[:] = pot_c.real
                    pot_i[:] = pot_c.imag
                    if pg == 2 and gx_c is not None and gy_c is not None:
                        gx_r[:] = gx_c.real
                        gx_i[:] = gx_c.imag
                        gy_r[:] = gy_c.real
                        gy_i[:] = gy_c.imag
                list3_s += time.perf_counter() - tl3

            if ell > 2:
                m_child_r, m_child_i = mr_cur, mi_cur
                m_child_bytes = m_bytes
            elif mr_cur is not None:
                del mr_cur, mi_cur
                _track_sub(m_bytes)
        else:
            # Low-frequency Bessel/Hankel level
            mr_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
            mi_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
            _track_add(m_bytes)

            # (a) Leaf P2M
            ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
            if ls_loc.size > 0:
                tp0 = time.perf_counter()
                if lib is not None:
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
                        mr_cur,
                        mi_cur,
                    )
                    if rc != 0:
                        raise MemoryError("AOT P2M allocation failed")
                else:
                    m_c = mr_cur + 1j * mi_cur
                    self._p2m_level_numpy(
                        ell,
                        op,
                        has_chg,
                        chg_ord,
                        has_dip,
                        px_ord,
                        py_ord,
                        m_c,
                    )
                    mr_cur[:] = m_c.real
                    mi_cur[:] = m_c.imag
                p2m_s += time.perf_counter() - tp0

            # (b) Child M2M (low-to-low Graf)
            if (
                ell < self._max_level
                and m_child_r is not None
                and m_child_i is not None
            ):
                tu0 = time.perf_counter()
                op_c = self._level_ops[ell + 1]
                pc_loc = self._parent_children_loc[ell]
                assert op.m2m_low_r is not None and op.m2m_low_i is not None
                if lib is not None:
                    from volumential.fmm._wideband_2d_kernels import (
                        native_c_wideband_2d_kernel,
                    )

                    pc_ptr, pc_child, pc_quad = self._m2m_csr_by_level[ell]
                    if self._lib is not None and pc_child.size > 0:
                        assert (
                            op.m2m_low_t_r is not None
                            and op.m2m_low_t_i is not None
                        )
                        use_par = par_flag and (
                            n_lvl >= 8
                            and pc_child.size * nterms * (2 * op_c.p + 1)
                            >= 65536
                        )
                        k_m2m = native_c_wideband_2d_kernel(
                            "m2m_low", "<c16", parallel=use_par
                        )
                        k_m2m(
                            child_loc=_rows(pc_child, offsets=pc_ptr),
                            child_quad=_rows(pc_quad, offsets=pc_ptr),
                            mat_t_re=op.m2m_low_t_r,
                            mat_t_im=op.m2m_low_t_i,
                            mc_re=m_child_r,
                            mc_im=m_child_i,
                            mp_re=mr_cur,
                            mp_im=mi_cur,
                        )
                else:
                    mc = m_child_r + 1j * m_child_i
                    mats = op.m2m_low_r + 1j * op.m2m_low_i
                    mp = mr_cur + 1j * mi_cur
                    for q in range(4):
                        ch_q = pc_loc[:, q]
                        valid = ch_q >= 0
                        if np.any(valid):
                            mp[valid] += mc[ch_q[valid]] @ mats[q].T
                    mr_cur[:] = mp.real
                    mi_cur[:] = mp.imag
                upward_s += time.perf_counter() - tu0
                m_child_r = None
                m_child_i = None
                _track_sub(m_child_bytes)
                m_child_bytes = 0

            # (c) Low-frequency Graf M2L
            tm0 = time.perf_counter()
            l2_ptr, l2_sl, l2_oid = self._l2_by_level.get(
                ell,
                (
                    np.zeros(n_lvl + 1, dtype=np.int32),
                    np.empty(0, dtype=np.int32),
                    np.empty(0, dtype=np.int32),
                ),
            )
            if l2_sl.size > 0:
                assert op.m2l_low_r is not None and op.m2l_low_i is not None
                if lib is not None:
                    from volumential.fmm._wideband_2d_kernels import (
                        native_c_wideband_2d_kernel,
                    )

                    assert (
                        op.m2l_low_t_r is not None
                        and op.m2l_low_t_i is not None
                    )
                    l2_ptr64, l2_sl_ro, _, _ = self._l2_d4_by_level[ell]
                    use_par = par_flag and (
                        n_lvl >= 8
                        and l2_sl_ro.size * nterms * nterms >= 65536
                    )
                    k_m2l = native_c_wideband_2d_kernel(
                        "m2l_low", "<c16", parallel=use_par
                    )
                    k_m2l(
                        l2_src=_rows(l2_sl_ro, offsets=l2_ptr64),
                        l2_oid=_rows(l2_oid, offsets=l2_ptr64),
                        mat_t_re=op.m2l_low_t_r,
                        mat_t_im=op.m2l_low_t_i,
                        m_in_re=mr_cur,
                        m_in_im=mi_cur,
                        l_out_re=lr,
                        l_out_im=li,
                    )
                else:
                    m_c = mr_cur + 1j * mi_cur
                    mats = op.m2l_low_r + 1j * op.m2l_low_i
                    l_c = lr + 1j * li
                    for b_loc in range(n_lvl):
                        e0, e1 = int(l2_ptr[b_loc]), int(l2_ptr[b_loc + 1])
                        for e in range(e0, e1):
                            l_c[b_loc] += mats[l2_oid[e]] @ m_c[l2_sl[e]]
                    lr[:] = l_c.real
                    li[:] = l_c.imag
            m2l_s += time.perf_counter() - tm0

            # (d) List-3 M2P for source boxes at this level
            if ell in self._l3_by_src_level:
                tl3 = time.perf_counter()
                if lib is not None:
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
                        mr_cur,
                        mi_cur,
                        pot_r,
                        pot_i,
                        gx_r,
                        gx_i,
                        gy_r,
                        gy_i,
                    )
                    if rc != 0:
                        raise MemoryError("AOT List-3 M2P failed")
                else:
                    pot_c = pot_r + 1j * pot_i
                    gx_c = (gx_r + 1j * gx_i) if pg == 2 else None
                    gy_c = (gy_r + 1j * gy_i) if pg == 2 else None
                    self._list3_m2p_level_numpy(
                        ell, op, mr_cur + 1j * mi_cur, pg, pot_c, gx_c, gy_c
                    )
                    pot_r[:] = pot_c.real
                    pot_i[:] = pot_c.imag
                    if pg == 2 and gx_c is not None and gy_c is not None:
                        gx_r[:] = gx_c.real
                        gx_i[:] = gx_c.imag
                        gy_r[:] = gy_c.real
                        gy_i[:] = gy_c.imag
                list3_s += time.perf_counter() - tl3

            if ell > 2:
                m_child_r, m_child_i = mr_cur, mi_cur
                m_child_bytes = m_bytes
            else:
                del mr_cur, mi_cur
                _track_sub(m_bytes)

    # ===== DOWNWARD + LIST-4 + L2P STREAMING (ell = 2 .. max_level) =====
    for ell in range(2, self._max_level + 1):
        op = self._level_ops[ell]
        b0, b1 = int(self._lvl_start[ell]), int(self._lvl_end[ell])
        n_lvl = b1 - b0
        nterms = 2 * op.p + 1
        m_bytes = 2 * n_lvl * nterms * 8
        lr = l_modes_r[ell]
        li = l_modes_i[ell]

        # (a) List-4 P2L into l_modes[ell]
        if ell in self._l4_by_tgt_level:
            tl4 = time.perf_counter()
            if lib is not None:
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
            else:
                l_c = lr + 1j * li
                self._list4_p2l_level_numpy(
                    ell, op, has_chg, chg_ord, has_dip, px_ord, py_ord, l_c
                )
                lr[:] = l_c.real
                li[:] = l_c.imag
            list4_s += time.perf_counter() - tl4

        # (b) Leaf L2P at level ell
        lt_loc, t_starts, t_ends, bcx, bcy = self._level_leaves_tgt[ell]
        if lt_loc.size > 0:
            tlp = time.perf_counter()
            if lib is not None:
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
            else:
                pot_c = pot_r + 1j * pot_i
                gx_c = (gx_r + 1j * gx_i) if pg == 2 else None
                gy_c = (gy_r + 1j * gy_i) if pg == 2 else None
                self._l2p_level_numpy(
                    ell, op, lr + 1j * li, pg, pot_c, gx_c, gy_c
                )
                pot_r[:] = pot_c.real
                pot_i[:] = pot_c.imag
                if pg == 2 and gx_c is not None and gy_c is not None:
                    gx_r[:] = gx_c.real
                    gx_i[:] = gx_c.imag
                    gy_r[:] = gy_c.real
                    gy_i[:] = gy_c.imag
            l2p_s += time.perf_counter() - tlp

        # (c) L2L down to child level ell + 1
        if ell < self._max_level:
            td0 = time.perf_counter()
            op_c = self._level_ops[ell + 1]
            lcr = l_modes_r[ell + 1]
            lci = l_modes_i[ell + 1]
            if op.is_high:
                pc_loc = self._parent_children_loc[ell]
                assert (
                    op.shift_dn_r is not None and op.shift_dn_i is not None
                )
                if lib is not None:
                    from volumential.fmm._wideband_2d_kernels import (
                        native_c_wideband_2d_kernel,
                    )

                    if op.l2l_hi_chunks:
                        assert (
                            op.pack_bins is not None
                            and op.pack_sc_r is not None
                            and op.pack_sc_i is not None
                            and op.l2l_unpack_bins is not None
                            and op.l2l_unpack_sc_r is not None
                            and op.l2l_unpack_sc_i is not None
                        )
                        p_sig_p = op.P_sig
                        for (
                            p_sub,
                            pair_p,
                            pair_c,
                            pair_q,
                        ) in op.l2l_hi_chunks:
                            np_c = p_sub.size
                            n_pairs = pair_c.size
                            use_par_p = par_flag and (
                                np_c * p_sig_p >= 262144
                            )
                            use_par_c = par_flag and (
                                n_pairs * p_sig_p >= 262144
                            )
                            k_pack = native_c_wideband_2d_kernel(
                                "pack_bessel_to_spec",
                                "<c16",
                                parallel=use_par_p,
                            )
                            k_shmul = native_c_wideband_2d_kernel(
                                "l2l_shift_mul",
                                "<c16",
                                parallel=use_par_c,
                            )
                            k_unp = native_c_wideband_2d_kernel(
                                "unpack_spec_add_bessel",
                                "<c16",
                                parallel=use_par_c,
                            )
                            spec_r = np.empty(
                                (np_c, p_sig_p), dtype=np.float64
                            )
                            spec_i = np.empty(
                                (np_c, p_sig_p), dtype=np.float64
                            )
                            lsig_r = np.empty(
                                (np_c, p_sig_p), dtype=np.float64
                            )
                            lsig_i = np.empty(
                                (np_c, p_sig_p), dtype=np.float64
                            )
                            k_pack(
                                src_boxes=p_sub,
                                mode_bins=op.pack_bins,
                                mode_scale_re=op.pack_sc_r,
                                mode_scale_im=op.pack_sc_i,
                                m_in_re=lr,
                                m_in_im=li,
                                spec_re=spec_r,
                                spec_im=spec_i,
                            )
                            rc = lib.fft_235_batch_2d_c(
                                np_c,
                                p_sig_p,
                                spec_r,
                                spec_i,
                                lsig_r,
                                lsig_i,
                                1,
                                nt,
                            )
                            if rc != 0:
                                raise MemoryError(
                                    "AOT high-freq L2L IFFT failed"
                                )
                            sh_r = np.empty(
                                (n_pairs, p_sig_p), dtype=np.float64
                            )
                            sh_i = np.empty(
                                (n_pairs, p_sig_p), dtype=np.float64
                            )
                            k_shmul(
                                pair_par=pair_p,
                                pair_quad=pair_q,
                                shift_dn_re=op.shift_dn_r,
                                shift_dn_im=op.shift_dn_i,
                                parent_sig_re=lsig_r,
                                parent_sig_im=lsig_i,
                                shifted_re=sh_r,
                                shifted_im=sh_i,
                            )
                            rc = lib.fft_235_batch_2d_c(
                                n_pairs,
                                p_sig_p,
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
                            k_unp(
                                dst_boxes=pair_c,
                                mode_bins=op.l2l_unpack_bins,
                                mode_scale_re=op.l2l_unpack_sc_r,
                                mode_scale_im=op.l2l_unpack_sc_i,
                                spec_re=sh_r,
                                spec_im=sh_i,
                                out_re=lcr,
                                out_im=lci,
                            )
                else:
                    lp = lr + 1j * li
                    p_sig_p = op.P_sig
                    ns_p = np.arange(-op.p, op.p + 1, dtype=np.int32)
                    rot_neg = np.array([1.0, 1.0j, -1.0, -1.0j])[(-ns_p) & 3]
                    bins_p = np.where(ns_p >= 0, ns_p, p_sig_p + ns_p)
                    ns_c = np.arange(-op_c.p, op_c.p + 1, dtype=np.int32)
                    rot_pos = np.array([1.0, 1.0j, -1.0, -1.0j])[ns_c & 3]
                    sc_c = (
                        (op_c.rscale ** np.abs(ns_c))
                        * rot_pos
                        / float(p_sig_p)
                    )
                    bins_c = np.where(ns_c >= 0, ns_c, p_sig_p + ns_c)
                    sh_dn = op.shift_dn_r + 1j * op.shift_dn_i
                    has_ch = np.any(pc_loc >= 0, axis=1)
                    p_ids = np.flatnonzero(has_ch)
                    if p_ids.size > 0:
                        spec_p = np.zeros(
                            (p_ids.size, p_sig_p), dtype=np.complex128
                        )
                        spec_p[:, bins_p] = lp[p_ids] * rot_neg[None, :]
                        lsig_p = np.fft.ifft(spec_p, axis=1) * float(p_sig_p)
                        for q in range(4):
                            ch_q = pc_loc[p_ids, q]
                            valid = ch_q >= 0
                            if not np.any(valid):
                                continue
                            shifted = lsig_p[valid] * sh_dn[q][None, :]
                            spec_c = (
                                np.fft.fft(shifted, axis=1)[:, bins_c]
                                * sc_c[None, :]
                            )
                            lcr[ch_q[valid]] += spec_c.real
                            lci[ch_q[valid]] += spec_c.imag
            else:
                par_loc, quad = self._child_parent_loc[ell + 1]
                assert op.l2l_low_r is not None and op.l2l_low_i is not None
                if lib is not None:
                    from volumential.fmm._wideband_2d_kernels import (
                        native_c_wideband_2d_kernel,
                    )

                    act_ch, act_par, act_quad = self._l2l_active_by_level[
                        ell + 1
                    ]
                    if act_ch.size > 0:
                        assert (
                            op.l2l_low_t_r is not None
                            and op.l2l_low_t_i is not None
                        )
                        use_par = par_flag and (
                            act_ch.size >= 8
                            and act_ch.size * nterms * (2 * op_c.p + 1)
                            >= 65536
                        )
                        k_l2l = native_c_wideband_2d_kernel(
                            "l2l_low", "<c16", parallel=use_par
                        )
                        k_l2l(
                            child_ids=act_ch,
                            child_parent=act_par,
                            child_quad=act_quad,
                            mat_t_re=op.l2l_low_t_r,
                            mat_t_im=op.l2l_low_t_i,
                            lp_re=lr,
                            lp_im=li,
                            lc_re=lcr,
                            lc_im=lci,
                        )
                else:
                    lp = lr + 1j * li
                    mats = op.l2l_low_r + 1j * op.l2l_low_i
                    lc = lcr + 1j * lci
                    for q in range(4):
                        mask = quad == q
                        if np.any(mask):
                            lc[mask] += lp[par_loc[mask]] @ mats[q].T
                    lcr[:] = lc.real
                    lci[:] = lc.imag
            downward_s += time.perf_counter() - td0

        del l_modes_r[ell], l_modes_i[ell]
        _track_sub(m_bytes)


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
