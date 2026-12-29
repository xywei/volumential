# SPDX-License-Identifier: MIT
"""Pure-NumPy fallback kernels for 2D wideband Helmholtz FMM."""

from __future__ import annotations

import numpy as np
from scipy.special import hankel1

from volumential.fmm.wideband_helmholtz_2d._math import (
    _scaled_bessel_seq,
    _scaled_hankel_seq,
)
from volumential.fmm.wideband_helmholtz_2d._setup import (
    _WidebandHelmholtz2DSetupBase,
)
from volumential.fmm.wideband_helmholtz_2d.specs import _LevelOps


class _WidebandHelmholtz2DNumPyBase(_WidebandHelmholtz2DSetupBase):
    """Pure-NumPy reference stage implementations for 2D wideband Helmholtz FMM."""

    def _p2p_list1_numpy(
        self,
        has_chg: bool,
        chg: np.ndarray | None,
        has_dip: bool,
        px: np.ndarray | None,
        py: np.ndarray | None,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
    ) -> None:
        """Evaluate List-1 near-field P2P in pure NumPy/SciPy."""
        k = self._k
        for li, tb in enumerate(self._tgt_leaf_ids):
            ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
            p0, p1 = int(self._l1_ptr[li]), int(self._l1_ptr[li + 1])
            if ts >= te or p0 >= p1:
                continue
            tx_b = self._tx_ord[ts:te, None]
            ty_b = self._ty_ord[ts:te, None]
            for e in range(p0, p1):
                sb = int(self._l1_src_boxes[e])
                ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                if ss >= se:
                    continue
                dx = tx_b - self._sx_ord[None, ss:se]
                dy = ty_b - self._sy_ord[None, ss:se]
                r = np.hypot(dx, dy)
                mask = r > 0.0
                if self._same_src_tgt and sb == int(tb):
                    np.fill_diagonal(mask, False)
                safe_r = np.where(mask, r, 1.0)
                z = k * safe_r
                h0 = np.where(mask, hankel1(0, z), 0.0)
                need_h1 = has_dip or (pg == 2)
                h1 = np.where(mask, hankel1(1, z), 0.0) if need_h1 else None
                inv_r = np.where(mask, 1.0 / safe_r, 0.0)
                rx = dx * inv_r
                ry = dy * inv_r

                if has_chg and chg is not None:
                    c_s = chg[None, ss:se]
                    pot[ts:te] += np.sum(h0 * c_s, axis=1)
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and h1 is not None
                    ):
                        f = (-k * h1) * c_s
                        gx[ts:te] += np.sum(f * rx, axis=1)
                        gy[ts:te] += np.sum(f * ry, axis=1)
                if has_dip and px is not None and py is not None and h1 is not None:
                    px_s = px[None, ss:se]
                    py_s = py[None, ss:se]
                    rdp = rx * px_s + ry * py_s
                    kh1 = k * h1
                    pot[ts:te] += np.sum(kh1 * rdp, axis=1)
                    if pg == 2 and gx is not None and gy is not None:
                        a = kh1 * inv_r
                        b = (k * k * h0 - 2.0 * a) * rdp
                        gx[ts:te] += np.sum(a * px_s + b * rx, axis=1)
                        gy[ts:te] += np.sum(a * py_s + b * ry, axis=1)

    def _p2m_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        has_chg: bool,
        chg: np.ndarray | None,
        has_dip: bool,
        px: np.ndarray | None,
        py: np.ndarray | None,
        m_buf: np.ndarray,
    ) -> None:
        """Pure-NumPy leaf P2M for one level."""
        ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
        if ls_loc.size == 0:
            return
        k = self._k
        p = op.p
        p1 = p + 1
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        scale_m = np.where(ns > 0, rs_inv, rs)
        scale_p = np.where(ns < 0, rs_inv, rs)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)

        for idx_l in range(ls_loc.size):
            b_loc = int(ls_loc[idx_l])
            ss, se = int(s_starts[idx_l]), int(s_ends[idx_l])
            dx = self._sx_ord[ss:se] - bcx[idx_l]
            dy = self._sy_ord[ss:se] - bcy[idx_l]
            r = np.hypot(dx, dy)
            theta = np.arctan2(dy, dx)
            for j_rel in range(se - ss):
                j = ss + j_rel
                j_pos = _scaled_bessel_seq(p1, k * float(r[j_rel]), rs)
                em = np.exp(
                    -1j * np.arange(p1 + 1, dtype=np.float64) * float(theta[j_rel])
                )
                psi = np.empty(2 * p1 + 1, dtype=np.complex128)
                psi[p1:] = j_pos * em
                psi[:p1] = (signs * j_pos[1:] * np.conj(em[1:]))[::-1]
                if has_chg and chg is not None:
                    m_buf[b_loc] += chg[j] * psi[1 : 2 * p + 2]
                if has_dip and px is not None and py is not None:
                    dm = 0.5 * k * (px[j] - 1j * py[j])
                    dp = 0.5 * k * (px[j] + 1j * py[j])
                    m_buf[b_loc] += dm * (psi[0 : 2 * p + 1] * scale_m) - dp * (
                        psi[2 : 2 * p + 3] * scale_p
                    )

    def _l2p_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        l_buf: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
    ) -> None:
        """Pure-NumPy leaf L2P for one level."""
        lt_loc, t_starts, t_ends, bcx, bcy = self._level_leaves_tgt[ell]
        if lt_loc.size == 0:
            return
        k = self._k
        p = op.p
        p1 = p + 1 if pg == 2 else p
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        sm = np.where(ns > 0, rs_inv, rs)
        sp = np.where(ns < 0, rs_inv, rs)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)

        for idx_l in range(lt_loc.size):
            b_loc = int(lt_loc[idx_l])
            ts, te = int(t_starts[idx_l]), int(t_ends[idx_l])
            lb = l_buf[b_loc]
            dx = self._tx_ord[ts:te] - bcx[idx_l]
            dy = self._ty_ord[ts:te] - bcy[idx_l]
            r = np.hypot(dx, dy)
            theta = np.arctan2(dy, dx)
            for i_rel in range(te - ts):
                i = ts + i_rel
                j_pos = _scaled_bessel_seq(p1, k * float(r[i_rel]), rs)
                ep = np.exp(
                    +1j * np.arange(p1 + 1, dtype=np.float64) * float(theta[i_rel])
                )
                phi = np.empty(2 * p1 + 1, dtype=np.complex128)
                phi[p1:] = j_pos * ep
                phi[:p1] = (signs * j_pos[1:] * np.conj(ep[1:]))[::-1]
                off = 1 if pg == 2 else 0
                pot[i] += np.dot(lb, phi[off : off + 2 * p + 1])
                if pg == 2 and gx is not None and gy is not None:
                    pm = phi[0 : 2 * p + 1] * sm
                    pp = phi[2 : 2 * p + 3] * sp
                    gx[i] += 0.5 * k * np.dot(lb, pm - pp)
                    gy[i] += 0.5j * k * np.dot(lb, pm + pp)

    def _list3_m2p_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        m_buf: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List-3 M2P for source boxes at level ``ell``."""
        if ell not in self._l3_by_src_level:
            return
        g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
        b0 = int(self._lvl_start[ell])
        scx = self._cx[b0 : int(self._lvl_end[ell])]
        scy = self._cy[b0 : int(self._lvl_end[ell])]
        k = self._k
        p = op.p
        p1 = p + 1 if pg == 2 else p
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        sm = np.where(ns > 0, rs, rs_inv)
        sp = np.where(ns < 0, rs, rs_inv)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)

        for gi in range(g_ts.size):
            ts, te = int(g_ts[gi]), int(g_te[gi])
            e0, e1 = int(g_ptr[gi]), int(g_ptr[gi + 1])
            for e in range(e0, e1):
                sl = int(pair_sl[e])
                mb = m_buf[sl]
                dx = self._tx_ord[ts:te] - scx[sl]
                dy = self._ty_ord[ts:te] - scy[sl]
                r = np.hypot(dx, dy)
                theta = np.arctan2(dy, dx)
                for i_rel in range(te - ts):
                    i = ts + i_rel
                    rv = float(r[i_rel])
                    if rv == 0.0:
                        continue
                    w_pos = _scaled_hankel_seq(p1, k * rv, rs)
                    ep = np.exp(
                        +1j
                        * np.arange(p1 + 1, dtype=np.float64)
                        * float(theta[i_rel])
                    )
                    chi = np.empty(2 * p1 + 1, dtype=np.complex128)
                    chi[p1:] = w_pos * ep
                    chi[:p1] = (signs * w_pos[1:] * np.conj(ep[1:]))[::-1]
                    off = 1 if pg == 2 else 0
                    pot[i] += np.dot(mb, chi[off : off + 2 * p + 1])
                    if pg == 2 and gx is not None and gy is not None:
                        cm = chi[0 : 2 * p + 1] * sm
                        cp = chi[2 : 2 * p + 3] * sp
                        gx[i] += 0.5 * k * np.dot(mb, cm - cp)
                        gy[i] += 0.5j * k * np.dot(mb, cm + cp)

    def _list4_p2l_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        has_chg: bool,
        chg: np.ndarray | None,
        has_dip: bool,
        px: np.ndarray | None,
        py: np.ndarray | None,
        l_buf: np.ndarray,
    ) -> None:
        """Pure-NumPy List-4 P2L for target boxes at level ``ell``."""
        if ell not in self._l4_by_tgt_level:
            return
        g_tl, g_ptr, p_ss, p_se = self._l4_by_tgt_level[ell]
        b0 = int(self._lvl_start[ell])
        tcx = self._cx[b0 : int(self._lvl_end[ell])]
        tcy = self._cy[b0 : int(self._lvl_end[ell])]
        k = self._k
        p = op.p
        p1 = p + 1 if has_dip else p
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        s1 = np.where(ns > 0, rs, rs_inv)
        s2 = np.where(ns < 0, rs, rs_inv)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)
        idx_neg_n = p1 - ns

        for gi in range(g_tl.size):
            tl = int(g_tl[gi])
            e0, e1 = int(g_ptr[gi]), int(g_ptr[gi + 1])
            for e in range(e0, e1):
                ss, se = int(p_ss[e]), int(p_se[e])
                dx = tcx[tl] - self._sx_ord[ss:se]
                dy = tcy[tl] - self._sy_ord[ss:se]
                d = np.hypot(dx, dy)
                phi = np.arctan2(dy, dx)
                for j_rel in range(se - ss):
                    j = ss + j_rel
                    dv = float(d[j_rel])
                    if dv == 0.0:
                        continue
                    w_pos = _scaled_hankel_seq(p1, k * dv, rs)
                    ep = np.exp(
                        +1j * np.arange(p1 + 1, dtype=np.float64) * float(phi[j_rel])
                    )
                    chi = np.empty(2 * p1 + 1, dtype=np.complex128)
                    chi[p1:] = w_pos * ep
                    chi[:p1] = (signs * w_pos[1:] * np.conj(ep[1:]))[::-1]
                    if has_chg and chg is not None:
                        l_buf[tl] += chg[j] * chi[idx_neg_n]
                    if has_dip and px is not None and py is not None:
                        dm = 0.5 * k * (px[j] - 1j * py[j])
                        dp = 0.5 * k * (px[j] + 1j * py[j])
                        l_buf[tl] += dm * (chi[idx_neg_n + 1] * s1) - dp * (
                            chi[idx_neg_n - 1] * s2
                        )
