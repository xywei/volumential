# SPDX-License-Identifier: MIT
"""Persistent pre-bound Loopty kernel workspace builder for 2D wideband FMM."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.wideband_helmholtz_2d._numpy_ops import (
    _WidebandHelmholtz2DNumPyBase,
)
from volumential.fmm.wideband_helmholtz_2d.specs import (
    _MAX_PERSISTENT_WS_BYTES,
    _SIG_CHUNK_BYTES,
    _make_readonly,
    _rows,
)


class _WidebandHelmholtz2DWorkspaceBase(_WidebandHelmholtz2DNumPyBase):
    """Persistent bound-workspace management for 2D wideband Helmholtz FMM."""

    def _get_or_build_bound_workspace(self) -> dict[str, Any] | None:
        """Lazily allocate reusable far-field buffers and pre-bind Loopty kernels."""
        if self._bound_ws_built:
            return self._bound_ws
        self._bound_ws_built = True
        if self._lib is None or self._max_level < 2:
            self._bound_ws = None
            return None

        # Estimate persistent memory footprint; skip binding if > 64 MB
        est_bytes = 0
        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            n_lvl = int(self._lvl_end[ell] - self._lvl_start[ell])
            nterms = 2 * op.p + 1
            est_bytes += 4 * n_lvl * nterms * 8
            if op.is_high:
                est_bytes += 2 * n_lvl * op.P_sig * 8
        if est_bytes > _MAX_PERSISTENT_WS_BYTES:
            self._bound_ws = None
            return None

        from volumential.fmm._wideband_2d_kernels import (
            D4_QUADRANT_MAP,
            native_c_wideband_2d_kernel,
        )

        par_flag = self._num_threads != 1
        l_r: dict[int, np.ndarray] = {}
        l_i: dict[int, np.ndarray] = {}
        m_r: dict[int, np.ndarray] = {}
        m_i: dict[int, np.ndarray] = {}
        s_r: dict[int, np.ndarray] = {}
        s_i: dict[int, np.ndarray] = {}

        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            n_lvl = int(self._lvl_end[ell] - self._lvl_start[ell])
            nterms = 2 * op.p + 1
            l_r[ell] = np.zeros((n_lvl, nterms), dtype=np.float64)
            l_i[ell] = np.zeros((n_lvl, nterms), dtype=np.float64)
            m_r[ell] = np.zeros((n_lvl, nterms), dtype=np.float64)
            m_i[ell] = np.zeros((n_lvl, nterms), dtype=np.float64)
            if op.is_high:
                s_r[ell] = np.zeros((n_lvl, op.P_sig), dtype=np.float64)
                s_i[ell] = np.zeros((n_lvl, op.P_sig), dtype=np.float64)

        m2m_low_fn: dict[int, Any] = {}
        m2l_low_fn: dict[int, Any] = {}
        l2l_low_fn: dict[int, Any] = {}
        m2m_hi_steps: dict[int, list[Any]] = {}
        m2s_steps: dict[int, list[Any]] = {}
        m2l_d4_steps: dict[int, list[Any]] = {}
        s2m_steps: dict[int, list[Any]] = {}
        l2l_hi_steps: dict[int, list[Any]] = {}

        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            n_lvl = int(self._lvl_end[ell] - self._lvl_start[ell])
            nterms = 2 * op.p + 1
            if op.is_high:
                p_sig = op.P_sig
                q_sig = p_sig // 4
                # M2M to signature
                if ell < self._max_level and op.m2m_hi_chunks:
                    assert (
                        op.m2m_pack_bins is not None
                        and op.m2m_pack_sc_r is not None
                        and op.m2m_pack_sc_i is not None
                        and op.shift_up_r is not None
                        and op.shift_up_i is not None
                    )
                    steps_u: list[Any] = []
                    for (
                        pb0,
                        pb1,
                        ch_slice,
                        slots_rows,
                        quads_rows,
                    ) in op.m2m_hi_chunks:
                        n_sl = ch_slice.size
                        use_par = par_flag and (n_sl * p_sig >= 262144)
                        spec_r = np.empty((n_sl, p_sig), dtype=np.float64)
                        spec_i = np.empty((n_sl, p_sig), dtype=np.float64)
                        csig_r = np.empty((n_sl, p_sig), dtype=np.float64)
                        csig_i = np.empty((n_sl, p_sig), dtype=np.float64)
                        k_pack = native_c_wideband_2d_kernel(
                            "pack_bessel_to_spec", "<c16", parallel=use_par
                        )
                        k_shacc = native_c_wideband_2d_kernel(
                            "m2m_shift_accum", "<c16", parallel=use_par
                        )
                        b_pack = k_pack.bind(
                            src_boxes=ch_slice,
                            mode_bins=op.m2m_pack_bins,
                            mode_scale_re=op.m2m_pack_sc_r,
                            mode_scale_im=op.m2m_pack_sc_i,
                            m_in_re=m_r[ell + 1],
                            m_in_im=m_i[ell + 1],
                            spec_re=spec_r,
                            spec_im=spec_i,
                        )
                        b_shacc = k_shacc.bind(
                            child_slot=slots_rows,
                            child_quad=quads_rows,
                            shift_up_re=op.shift_up_r,
                            shift_up_im=op.shift_up_i,
                            child_sig_re=csig_r,
                            child_sig_im=csig_i,
                            parent_sig_re=s_r[ell][pb0:pb1],
                            parent_sig_im=s_i[ell][pb0:pb1],
                        )
                        steps_u.append(
                            (
                                b_pack,
                                (n_sl, p_sig, spec_r, spec_i, csig_r, csig_i),
                                b_shacc,
                            )
                        )
                    m2m_hi_steps[ell] = steps_u

                # Leaf M2S
                ls_loc = self._level_leaves_src[ell][0]
                if ls_loc.size > 0:
                    assert (
                        op.pack_bins is not None
                        and op.pack_sc_r is not None
                        and op.pack_sc_i is not None
                    )
                    steps_m2s: list[Any] = []
                    ch_sz = max(
                        1,
                        min(ls_loc.size, _SIG_CHUNK_BYTES // max(16 * p_sig, 1)),
                    )
                    for i0 in range(0, ls_loc.size, ch_sz):
                        i1 = min(ls_loc.size, i0 + ch_sz)
                        sub_loc = np.ascontiguousarray(ls_loc[i0:i1], dtype=np.int32)
                        _make_readonly(sub_loc)
                        nb_c = i1 - i0
                        use_par = par_flag and (nb_c * p_sig >= 262144)
                        spec_r = np.empty((nb_c, p_sig), dtype=np.float64)
                        spec_i = np.empty((nb_c, p_sig), dtype=np.float64)
                        out_r = np.empty((nb_c, p_sig), dtype=np.float64)
                        out_i = np.empty((nb_c, p_sig), dtype=np.float64)
                        b_pack = native_c_wideband_2d_kernel(
                            "pack_bessel_to_spec", "<c16", parallel=use_par
                        ).bind(
                            src_boxes=sub_loc,
                            mode_bins=op.pack_bins,
                            mode_scale_re=op.pack_sc_r,
                            mode_scale_im=op.pack_sc_i,
                            m_in_re=m_r[ell],
                            m_in_im=m_i[ell],
                            spec_re=spec_r,
                            spec_im=spec_i,
                        )
                        b_sadd = native_c_wideband_2d_kernel(
                            "s_sig_add_indexed", "<c16", parallel=use_par
                        ).bind(
                            dst_boxes=sub_loc,
                            add_sig_re=out_r,
                            add_sig_im=out_i,
                            dst_sig_re=s_r[ell],
                            dst_sig_im=s_i[ell],
                        )
                        steps_m2s.append(
                            (
                                b_pack,
                                (nb_c, p_sig, spec_r, spec_i, out_r, out_i),
                                b_sadd,
                            )
                        )
                    m2s_steps[ell] = steps_m2s

                # High-freq D4 M2L
                if op.m2l_d4_chunks:
                    assert (
                        op.T14_r is not None
                        and op.T14_i is not None
                        and op.unpack_bins is not None
                        and op.unpack_sc_r is not None
                        and op.unpack_sc_i is not None
                    )
                    sr_q = s_r[ell].reshape(n_lvl, 4, q_sig)
                    si_q = s_i[ell].reshape(n_lvl, 4, q_sig)
                    steps_m2l: list[Any] = []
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
                        lsig_r = np.empty((nb_c, 4, q_sig), dtype=np.float64)
                        lsig_i = np.empty((nb_c, 4, q_sig), dtype=np.float64)
                        spec_r = np.empty((nb_c, p_sig), dtype=np.float64)
                        spec_i = np.empty((nb_c, p_sig), dtype=np.float64)
                        b_d4 = native_c_wideband_2d_kernel(
                            "m2l_high_d4", "<c16", parallel=use_par_d4
                        ).bind(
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
                        b_unp = native_c_wideband_2d_kernel(
                            "unpack_spec_add_bessel", "<c16", parallel=use_par_u
                        ).bind(
                            dst_boxes=dst_b,
                            mode_bins=op.unpack_bins,
                            mode_scale_re=op.unpack_sc_r,
                            mode_scale_im=op.unpack_sc_i,
                            spec_re=spec_r,
                            spec_im=spec_i,
                            out_re=l_r[ell],
                            out_im=l_i[ell],
                        )
                        steps_m2l.append(
                            (
                                b_d4,
                                (
                                    nb_c,
                                    p_sig,
                                    lsig_r.reshape(nb_c, p_sig),
                                    lsig_i.reshape(nb_c, p_sig),
                                    spec_r,
                                    spec_i,
                                ),
                                b_unp,
                            )
                        )
                    m2l_d4_steps[ell] = steps_m2l

                # S2M extraction
                need_m_cur = (ell > 2) or (ell in self._l3_by_src_level)
                if need_m_cur:
                    active = np.flatnonzero(self._level_has_src[ell]).astype(
                        np.int32
                    )
                    if active.size > 0:
                        assert (
                            op.unpack_bins is not None
                            and op.unpack_sc_r is not None
                            and op.unpack_sc_i is not None
                        )
                        steps_s2m: list[Any] = []
                        ch_sz = max(
                            1,
                            min(active.size, _SIG_CHUNK_BYTES // max(16 * p_sig, 1)),
                        )
                        is_all = active.size == n_lvl and np.array_equal(
                            active, np.arange(n_lvl, dtype=np.int32)
                        )
                        for i0 in range(0, active.size, ch_sz):
                            i1 = min(active.size, i0 + ch_sz)
                            sub_act = np.ascontiguousarray(
                                active[i0:i1], dtype=np.int32
                            )
                            _make_readonly(sub_act)
                            nb_c = i1 - i0
                            use_par_u = par_flag and (nb_c * nterms >= 262144)
                            in_r = (
                                s_r[ell][i0:i1]
                                if is_all
                                else np.empty((nb_c, p_sig), dtype=np.float64)
                            )
                            in_i = (
                                s_i[ell][i0:i1]
                                if is_all
                                else np.empty((nb_c, p_sig), dtype=np.float64)
                            )
                            spec_r = np.empty((nb_c, p_sig), dtype=np.float64)
                            spec_i = np.empty((nb_c, p_sig), dtype=np.float64)
                            b_unp = native_c_wideband_2d_kernel(
                                "unpack_spec_add_bessel", "<c16", parallel=use_par_u
                            ).bind(
                                dst_boxes=sub_act,
                                mode_bins=op.unpack_bins,
                                mode_scale_re=op.unpack_sc_r,
                                mode_scale_im=op.unpack_sc_i,
                                spec_re=spec_r,
                                spec_im=spec_i,
                                out_re=m_r[ell],
                                out_im=m_i[ell],
                            )
                            steps_s2m.append(
                                (
                                    None if is_all else sub_act,
                                    (nb_c, p_sig, in_r, in_i, spec_r, spec_i),
                                    b_unp,
                                )
                            )
                        s2m_steps[ell] = steps_s2m

                # High-freq L2L
                if ell < self._max_level and op.l2l_hi_chunks:
                    assert (
                        op.pack_bins is not None
                        and op.pack_sc_r is not None
                        and op.pack_sc_i is not None
                        and op.l2l_unpack_bins is not None
                        and op.l2l_unpack_sc_r is not None
                        and op.l2l_unpack_sc_i is not None
                        and op.shift_dn_r is not None
                        and op.shift_dn_i is not None
                    )
                    steps_d: list[Any] = []
                    for p_sub, pair_p, pair_c, pair_q in op.l2l_hi_chunks:
                        np_c = p_sub.size
                        n_pairs = pair_c.size
                        use_par_p = par_flag and (np_c * p_sig >= 262144)
                        use_par_c = par_flag and (n_pairs * p_sig >= 262144)
                        spec_r = np.empty((np_c, p_sig), dtype=np.float64)
                        spec_i = np.empty((np_c, p_sig), dtype=np.float64)
                        lsig_r = np.empty((np_c, p_sig), dtype=np.float64)
                        lsig_i = np.empty((np_c, p_sig), dtype=np.float64)
                        sh_r = np.empty((n_pairs, p_sig), dtype=np.float64)
                        sh_i = np.empty((n_pairs, p_sig), dtype=np.float64)
                        b_pack = native_c_wideband_2d_kernel(
                            "pack_bessel_to_spec", "<c16", parallel=use_par_p
                        ).bind(
                            src_boxes=p_sub,
                            mode_bins=op.pack_bins,
                            mode_scale_re=op.pack_sc_r,
                            mode_scale_im=op.pack_sc_i,
                            m_in_re=l_r[ell],
                            m_in_im=l_i[ell],
                            spec_re=spec_r,
                            spec_im=spec_i,
                        )
                        b_shmul = native_c_wideband_2d_kernel(
                            "l2l_shift_mul", "<c16", parallel=use_par_c
                        ).bind(
                            pair_par=pair_p,
                            pair_quad=pair_q,
                            shift_dn_re=op.shift_dn_r,
                            shift_dn_im=op.shift_dn_i,
                            parent_sig_re=lsig_r,
                            parent_sig_im=lsig_i,
                            shifted_re=sh_r,
                            shifted_im=sh_i,
                        )
                        b_unp = native_c_wideband_2d_kernel(
                            "unpack_spec_add_bessel", "<c16", parallel=use_par_c
                        ).bind(
                            dst_boxes=pair_c,
                            mode_bins=op.l2l_unpack_bins,
                            mode_scale_re=op.l2l_unpack_sc_r,
                            mode_scale_im=op.l2l_unpack_sc_i,
                            spec_re=sh_r,
                            spec_im=sh_i,
                            out_re=l_r[ell + 1],
                            out_im=l_i[ell + 1],
                        )
                        steps_d.append(
                            (
                                b_pack,
                                (np_c, p_sig, spec_r, spec_i, lsig_r, lsig_i),
                                b_shmul,
                                (n_pairs, p_sig, sh_r, sh_i),
                                b_unp,
                            )
                        )
                    l2l_hi_steps[ell] = steps_d
            else:
                # Low-frequency M2M, M2L, L2L
                if ell < self._max_level:
                    pc_ptr, pc_child, pc_quad = self._m2m_csr_by_level[ell]
                    if self._lib is not None and pc_child.size > 0:
                        assert (
                            op.m2m_low_t_r is not None and op.m2m_low_t_i is not None
                        )
                        op_c = self._level_ops[ell + 1]
                        use_par = par_flag and (
                            n_lvl >= 8
                            and pc_child.size * nterms * (2 * op_c.p + 1) >= 65536
                        )
                        m2m_low_fn[ell] = native_c_wideband_2d_kernel(
                            "m2m_low", "<c16", parallel=use_par
                        ).bind(
                            child_loc=_rows(pc_child, offsets=pc_ptr),
                            child_quad=_rows(pc_quad, offsets=pc_ptr),
                            mat_t_re=op.m2m_low_t_r,
                            mat_t_im=op.m2m_low_t_i,
                            mc_re=m_r[ell + 1],
                            mc_im=m_i[ell + 1],
                            mp_re=m_r[ell],
                            mp_im=m_i[ell],
                        )
                    act_ch, act_par, act_quad = self._l2l_active_by_level[ell + 1]
                    if act_ch.size > 0:
                        assert (
                            op.l2l_low_t_r is not None and op.l2l_low_t_i is not None
                        )
                        op_c = self._level_ops[ell + 1]
                        use_par = par_flag and (
                            act_ch.size >= 8
                            and act_ch.size * nterms * (2 * op_c.p + 1) >= 65536
                        )
                        l2l_low_fn[ell] = native_c_wideband_2d_kernel(
                            "l2l_low", "<c16", parallel=use_par
                        ).bind(
                            child_ids=act_ch,
                            child_parent=act_par,
                            child_quad=act_quad,
                            mat_t_re=op.l2l_low_t_r,
                            mat_t_im=op.l2l_low_t_i,
                            lp_re=l_r[ell],
                            lp_im=l_i[ell],
                            lc_re=l_r[ell + 1],
                            lc_im=l_i[ell + 1],
                        )
                l2_entry = self._l2_by_level.get(ell)
                if l2_entry is not None and l2_entry[1].size > 0:
                    assert op.m2l_low_t_r is not None and op.m2l_low_t_i is not None
                    l2_ptr64, l2_sl_ro, _, _ = self._l2_d4_by_level[ell]
                    use_par = par_flag and (
                        n_lvl >= 8 and l2_sl_ro.size * nterms * nterms >= 65536
                    )
                    m2l_low_fn[ell] = native_c_wideband_2d_kernel(
                        "m2l_low", "<c16", parallel=use_par
                    ).bind(
                        l2_src=_rows(l2_sl_ro, offsets=l2_ptr64),
                        l2_oid=_rows(l2_entry[2], offsets=l2_ptr64),
                        mat_t_re=op.m2l_low_t_r,
                        mat_t_im=op.m2l_low_t_i,
                        m_in_re=m_r[ell],
                        m_in_im=m_i[ell],
                        l_out_re=l_r[ell],
                        l_out_im=l_i[ell],
                    )

        self._bound_ws = {
            "l_r": l_r,
            "l_i": l_i,
            "m_r": m_r,
            "m_i": m_i,
            "s_r": s_r,
            "s_i": s_i,
            "m2m_low_fn": m2m_low_fn,
            "m2l_low_fn": m2l_low_fn,
            "l2l_low_fn": l2l_low_fn,
            "m2m_hi_steps": m2m_hi_steps,
            "m2s_steps": m2s_steps,
            "m2l_d4_steps": m2l_d4_steps,
            "s2m_steps": s2m_steps,
            "l2l_hi_steps": l2l_hi_steps,
            "est_bytes": est_bytes,
        }
        return self._bound_ws
