# SPDX-License-Identifier: MIT
"""Pure-NumPy fallback stage kernels for 3D wideband Helmholtz FMM."""

from __future__ import annotations

import math

import numpy as np

from volumential.fmm.wideband_helmholtz_3d._operators import (
    _apply_block_wigner_np,
    _eval_phi_tilde_batch_np,
    _eval_psi_tilde_batch_np,
    _modal_deriv_np,
    _modal_deriv_transpose_np,
)
from volumential.fmm.wideband_helmholtz_3d._setup import (
    _WidebandHelmholtz3DSetupBase,
)
from volumential.fmm.wideband_helmholtz_3d.specs import (
    _INV_4PI,
    _LevelOp3D,
)
from volumential.kernels.special_functions import (
    eval_sph_hankel1_scalar as _sph_hankel1_vec,
)


class _WidebandHelmholtz3DNumPyBase(_WidebandHelmholtz3DSetupBase):
    """Pure-NumPy reference stage implementations for 3D wideband Helmholtz FMM."""

    def _p2p_list1_numpy(
        self,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List-1 near-field evaluator."""
        q_c = (cr + 1j * ci) if has_chg else None
        px_c = (pxr + 1j * pxi) if has_dip else None
        py_c = (pyr + 1j * pyi) if has_dip else None
        pz_c = (pzr + 1j * pzi) if has_dip else None
        kc = self._k

        for li, tb in enumerate(self._l1_tgt_leaves):
            ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
            p0, p1 = int(self._l1_ptr[li]), int(self._l1_ptr[li + 1])
            if ts >= te or p0 >= p1:
                continue
            tx = self._tx_ord[ts:te, None]
            ty = self._ty_ord[ts:te, None]
            tz = self._tz_ord[ts:te, None]
            for e in range(p0, p1):
                sb = int(self._l1_src_boxes[e])
                ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                dx = tx - self._sx_ord[None, ss:se]
                dy = ty - self._sy_ord[None, ss:se]
                dz = tz - self._sz_ord[None, ss:se]
                r2 = dx * dx + dy * dy + dz * dz
                mask = r2 > 0.0
                if self._same_src_tgt and sb == int(tb):
                    np.fill_diagonal(mask, False)
                safe_r2 = np.where(mask, r2, 1.0)
                r = np.sqrt(safe_r2)
                inv_r = np.where(mask, 1.0 / r, 0.0)
                inv_r2 = np.where(mask, 1.0 / safe_r2, 0.0)
                ekr = np.where(mask, np.exp(1j * kc * r) * inv_r, 0.0)

                if has_chg and q_c is not None:
                    qs = q_c[ss:se]
                    pot[ts:te] += ekr @ qs
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and gz is not None
                    ):
                        f = ekr * (1j * kc * r - 1.0) * inv_r2
                        fq = f * qs[None, :]
                        gx[ts:te] += np.sum(fq * dx, axis=1)
                        gy[ts:te] += np.sum(fq * dy, axis=1)
                        gz[ts:te] += np.sum(fq * dz, axis=1)
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    pxs, pys, pzs = px_c[ss:se], py_c[ss:se], pz_c[ss:se]
                    rdp = dx * pxs[None, :] + dy * pys[None, :] + dz * pzs[None, :]
                    f = ekr * (1.0 - 1j * kc * r) * inv_r2
                    pot[ts:te] += np.sum(f * rdp, axis=1)
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and gz is not None
                    ):
                        fp_r = (
                            ekr
                            * ((kc * kc) * safe_r2 - 3.0 * (1.0 - 1j * kc * r))
                            * (inv_r2 * inv_r2)
                        )
                        c_term = fp_r * rdp
                        gx[ts:te] += np.sum(f * pxs[None, :] + c_term * dx, axis=1)
                        gy[ts:te] += np.sum(f * pys[None, :] + c_term * dy, axis=1)
                        gz[ts:te] += np.sum(f * pzs[None, :] + c_term * dz, axis=1)

    def _p2m_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        m_arr: np.ndarray,
    ) -> None:
        """Pure-NumPy P2M at level ``ell``."""
        leaf_ids, leaf_locs = self._level_src_leaves[ell]
        if leaf_ids.size == 0:
            return
        q_c = (cr + 1j * ci) if has_chg else None
        px_c = (pxr + 1j * pxi) if has_dip else None
        py_c = (pyr + 1j * pyi) if has_dip else None
        pz_c = (pzr + 1j * pzi) if has_dip else None

        if not op.is_high:
            p = op.p
            p1 = (p + 1) if has_dip else p
            flip_idx = np.array(
                [n * n + n - m for n in range(p + 1) for m in range(-n, n + 1)],
                dtype=np.int32,
            )
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ss, se = int(self._src_start[b]), int(self._src_end[b])
                dx = self._sx_ord[ss:se] - self._cx[b]
                dy = self._sy_ord[ss:se] - self._cy[b]
                dz = self._sz_ord[ss:se] - self._cz[b]
                psi = _eval_psi_tilde_batch_np(p1, dx, dy, dz, self._k, op.rscale)
                if has_chg and q_c is not None:
                    acc = q_c[ss:se] @ psi[:, : (p + 1) * (p + 1)]
                    m_arr[loc] += acc[flip_idx]
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    ax = px_c[ss:se] @ psi
                    ay = py_c[ss:se] @ psi
                    az = pz_c[ss:se] @ psi
                    dxm, _, _ = _modal_deriv_np(p, 0, self._k, op.rscale, ax)
                    _, dym, _ = _modal_deriv_np(p, 0, self._k, op.rscale, ay)
                    _, _, dzm = _modal_deriv_np(p, 0, self._k, op.rscale, az)
                    m_arr[loc] += (dxm + dym + dzm)[flip_idx]
        else:
            assert op.grid is not None
            g = op.grid
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ss, se = int(self._src_start[b]), int(self._src_end[b])
                dx = self._sx_ord[ss:se] - self._cx[b]
                dy = self._sy_ord[ss:se] - self._cy[b]
                dz = self._sz_ord[ss:se] - self._cz[b]
                dot = (
                    g.dir_x[:, None] * dx[None, :]
                    + g.dir_y[:, None] * dy[None, :]
                    + g.dir_z[:, None] * dz[None, :]
                )
                ex = np.exp(-1j * self._k * dot)
                if has_chg and q_c is not None:
                    m_arr[loc] += ex @ q_c[ss:se]
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    sdp = (
                        g.dir_x[:, None] * px_c[None, ss:se]
                        + g.dir_y[:, None] * py_c[None, ss:se]
                        + g.dir_z[:, None] * pz_c[None, ss:se]
                    )
                    m_arr[loc] += np.sum((-1j * self._k) * sdp * ex, axis=1)

    def _l2p_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        l_arr: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy L2P at level ``ell``."""
        leaf_ids, leaf_locs = self._level_tgt_leaves[ell]
        if leaf_ids.size == 0:
            return
        if not op.is_high:
            p = op.p
            p1 = (p + 1) if pg == 2 else p
            nmodes = (p + 1) * (p + 1)
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ts, te = int(self._tgt_start[b]), int(self._tgt_end[b])
                dx = self._tx_ord[ts:te] - self._cx[b]
                dy = self._ty_ord[ts:te] - self._cy[b]
                dz = self._tz_ord[ts:te] - self._cz[b]
                psi = _eval_psi_tilde_batch_np(p1, dx, dy, dz, self._k, op.rscale)
                pot[ts:te] += psi[:, :nmodes] @ l_arr[loc]
                if pg == 2 and gx is not None and gy is not None and gz is not None:
                    lx, ly, lz = _modal_deriv_transpose_np(
                        p, 0, self._k, op.rscale, l_arr[loc]
                    )
                    gx[ts:te] += psi @ lx
                    gy[ts:te] += psi @ ly
                    gz[ts:te] += psi @ lz
        else:
            assert op.grid is not None
            g = op.grid
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ts, te = int(self._tgt_start[b]), int(self._tgt_end[b])
                dx = self._tx_ord[ts:te] - self._cx[b]
                dy = self._ty_ord[ts:te] - self._cy[b]
                dz = self._tz_ord[ts:te] - self._cz[b]
                dot = (
                    dx[:, None] * g.dir_x[None, :]
                    + dy[:, None] * g.dir_y[None, :]
                    + dz[:, None] * g.dir_z[None, :]
                )
                wg = g.weights * l_arr[loc]
                ex = np.exp(1j * self._k * dot)
                pot[ts:te] += ex @ wg
                if pg == 2 and gx is not None and gy is not None and gz is not None:
                    ik_wg = (1j * self._k) * wg
                    gx[ts:te] += ex @ (ik_wg * g.dir_x)
                    gy[ts:te] += ex @ (ik_wg * g.dir_y)
                    gz[ts:te] += ex @ (ik_wg * g.dir_z)

    def _m2l_pw_level_numpy(
        self, op: _LevelOp3D, m_arr: np.ndarray, l_arr: np.ndarray
    ) -> None:
        """Pure-NumPy 6-cone plane-wave M2L at low-frequency level ``op.level``."""
        if op.m2l_cones is None:
            return
        p = op.p
        n_boxes = m_arr.shape[0]
        rot_y = self._rot_y_r + 1j * self._rot_y_i
        rot_x = self._rot_x_r + 1j * self._rot_x_i

        axis_specs = [
            ("z", op.pw_z, None, op.m2l_cones["+z"], op.m2l_cones["-z"]),
            ("y", op.pw_y, rot_y, op.m2l_cones["+y"], op.m2l_cones["-y"]),
            ("x", op.pw_x, rot_x, op.m2l_cones["+x"], op.m2l_cones["-x"]),
        ]
        for _, plan, rot_mat, pos_csr, neg_csr in axis_specs:
            if plan is None:
                continue
            m_use = (
                _apply_block_wigner_np(
                    p, rot_mat, self._rot_off, m_arr, adjoint=False
                )
                if rot_mat is not None
                else m_arr
            )
            qm2e = plan.qm2e_r + 1j * plan.qm2e_i
            qe2l = plan.qe2l_r + 1j * plan.qe2l_i
            t_uv = plan.t_uv_r + 1j * plan.t_uv_i
            t_w = plan.t_w_r + 1j * plan.t_w_i

            wp = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)
            wn = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)

            # M2E
            for j in range(plan.n_rad):
                m_cnt = int(plan.ring_m[j])
                d0 = int(plan.ring_off[j])
                fp = np.zeros((n_boxes, m_cnt), dtype=np.complex128)
                fn = np.zeros((n_boxes, m_cnt), dtype=np.complex128)
                for m in range(-p, p + 1):
                    am = abs(m)
                    ns_ev = np.arange(am, p + 1, 2)
                    ns_od = np.arange(am + 1, p + 1, 2)
                    ev = (
                        m_use[:, ns_ev * ns_ev + ns_ev + m] @ qm2e[am, j, ns_ev]
                        if ns_ev.size
                        else 0.0
                    )
                    od = (
                        m_use[:, ns_od * ns_od + ns_od + m] @ qm2e[am, j, ns_od]
                        if ns_od.size
                        else 0.0
                    )
                    k_bin = m % m_cnt
                    fp[:, k_bin] += ev + od
                    fn[:, k_bin] += ev - od
                ang = (2.0 * math.pi / m_cnt) * np.outer(
                    np.arange(m_cnt), np.arange(m_cnt)
                )
                epos = np.exp(1j * ang)  # (k, q)
                wp[:, d0 : d0 + m_cnt] = fp @ epos
                wn[:, d0 : d0 + m_cnt] = fn @ epos

            # E2E + E2L
            l_rot = np.zeros_like(m_use)
            pos_ptr, pos_src, pos_uv, pos_dw = pos_csr
            neg_ptr, neg_src, neg_uv, neg_dw = neg_csr
            vp = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)
            vn = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)

            for t in range(n_boxes):
                p0, p1 = int(pos_ptr[t]), int(pos_ptr[t + 1])
                if p0 < p1:
                    s_ids = pos_src[p0:p1]
                    uv_ids = pos_uv[p0:p1]
                    dws = pos_dw[p0:p1]
                    m2 = dws == 2
                    m3 = ~m2
                    if np.any(m2):
                        vp[t] += t_w[0] * np.sum(
                            t_uv[uv_ids[m2]] * wp[s_ids[m2]], axis=0
                        )
                    if np.any(m3):
                        vp[t] += t_w[1] * np.sum(
                            t_uv[uv_ids[m3]] * wp[s_ids[m3]], axis=0
                        )
                n0, n1 = int(neg_ptr[t]), int(neg_ptr[t + 1])
                if n0 < n1:
                    s_ids = neg_src[n0:n1]
                    uv_ids = neg_uv[n0:n1]
                    dws = neg_dw[n0:n1]
                    m2 = dws == 2
                    m3 = ~m2
                    if np.any(m2):
                        vn[t] += t_w[0] * np.sum(
                            t_uv[uv_ids[m2]] * wn[s_ids[m2]], axis=0
                        )
                    if np.any(m3):
                        vn[t] += t_w[1] * np.sum(
                            t_uv[uv_ids[m3]] * wn[s_ids[m3]], axis=0
                        )

            for j in range(plan.n_rad):
                m_cnt = int(plan.ring_m[j])
                d0 = int(plan.ring_off[j])
                ang = (2.0 * math.pi / m_cnt) * np.outer(
                    np.arange(m_cnt), np.arange(m_cnt)
                )
                eneg = np.exp(-1j * ang)  # (q, k)
                hp = vp[:, d0 : d0 + m_cnt] @ eneg
                hn = vn[:, d0 : d0 + m_cnt] @ eneg
                for m in range(-p, p + 1):
                    am = abs(m)
                    k_bin = m % m_cnt
                    ev = hp[:, k_bin] + hn[:, k_bin]
                    od = hp[:, k_bin] - hn[:, k_bin]
                    ns_ev = np.arange(am, p + 1, 2)
                    ns_od = np.arange(am + 1, p + 1, 2)
                    if ns_ev.size:
                        l_rot[:, ns_ev * ns_ev + ns_ev + m] += (
                            ev[:, None] * qe2l[am, j, ns_ev][None, :]
                        )
                    if ns_od.size:
                        l_rot[:, ns_od * ns_od + ns_od + m] += (
                            od[:, None] * qe2l[am, j, ns_od][None, :]
                        )

            if rot_mat is not None:
                l_arr += _apply_block_wigner_np(
                    p, rot_mat, self._rot_off, l_rot, adjoint=True
                )
            else:
                l_arr += l_rot

    def _m2l_rokhlin_level_numpy(
        self, op: _LevelOp3D, f_arr: np.ndarray, g_arr: np.ndarray
    ) -> None:
        """Pure-NumPy Clenshaw Rokhlin M2L at high-frequency level ``op.level``."""
        if op.rokhlin_cousins is None or op.grid is None:
            return
        grid = op.grid
        c_rad, c_dx, c_dy, c_dz, c_ptr, p_src, p_tgt = op.rokhlin_cousins
        c_rev = grid.c_rev_r + 1j * grid.c_rev_i
        n_ell = grid.L + 1
        for c in range(c_rad.size):
            p0, p1 = int(c_ptr[c]), int(c_ptr[c + 1])
            if p0 >= p1:
                continue
            mu = grid.dir_x * c_dx[c] + grid.dir_y * c_dy[c] + grid.dir_z * c_dz[c]
            cr = c_rev[int(c_rad[c])]
            b1 = np.zeros(grid.n_dir, dtype=np.complex128)
            b2 = np.zeros(grid.n_dir, dtype=np.complex128)
            for idx in range(n_ell):
                b0 = cr[idx] + (grid.a_rev[idx] * mu) * b1 - grid.b_rev[idx] * b2
                b2, b1 = b1, b0
            t_vec = b1
            for e in range(p0, p1):
                g_arr[int(p_tgt[e])] += t_vec * f_arr[int(p_src[e])]

    def _m2m_numpy(
        self,
        ell_p: int,
        op_p: _LevelOp3D,
        op_c: _LevelOp3D,
        mc: np.ndarray,
        mp: np.ndarray,
    ) -> None:
        """Pure-NumPy upward M2M (low-low, low-high bridge, or high-high)."""
        pc_loc = self._parent_children_loc[ell_p]
        n_p = pc_loc.shape[0]
        if not op_p.is_high and not op_c.is_high:
            assert op_p.coax_m2m_r is not None and op_p.coax_m2m_i is not None
            coax = op_p.coax_m2m_r + 1j * op_p.coax_m2m_i
            p_p, p_c = op_p.p, op_c.p
            p_min = min(p_p, p_c)
            e_phi = self._c_phi_tab + 1j * self._s_phi_tab
            for oct_id in range(8):
                ch_col = pc_loc[:, oct_id]
                valid = ch_col >= 0
                if not np.any(valid):
                    continue
                p_ids = np.flatnonzero(valid)
                c_ids = ch_col[valid]
                q_xy = oct_id & 3
                oz = (oct_id >> 2) & 1
                d_use = self._d_pos if oz else self._d_neg
                tw_c = np.array(
                    [
                        e_phi[q_xy, abs(m)]
                        if m >= 0
                        else np.conj(e_phi[q_xy, abs(m)])
                        for n in range(p_c + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                tw_p = np.array(
                    [
                        np.conj(e_phi[q_xy, abs(m)])
                        if m >= 0
                        else e_phi[q_xy, abs(m)]
                        for n in range(p_p + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                t1 = mc[c_ids] * tw_c[None, :]
                t2 = _apply_block_wigner_np(
                    p_c, d_use, self._d_off, t1, adjoint=False
                )
                t3 = np.zeros(
                    (p_ids.size, (p_p + 1) * (p_p + 1)), dtype=np.complex128
                )
                for m in range(-p_min, p_min + 1):
                    am = abs(m)
                    ns_c = np.arange(am, p_c + 1)
                    ns_p = np.arange(am, p_p + 1)
                    mat = coax[am, am : p_p + 1, am : p_c + 1]
                    t3[:, ns_p * ns_p + ns_p + m] = (
                        t2[:, ns_c * ns_c + ns_c + m] @ mat.T
                    )
                t4 = _apply_block_wigner_np(
                    p_p, d_use, self._d_off, t3, adjoint=True
                )
                mp[p_ids] += t4 * tw_p[None, :]
        elif op_p.is_high and op_c.is_high:
            assert (
                op_p.grid is not None
                and op_c.grid is not None
                and op_p.i_even is not None
                and op_p.i_odd is not None
                and op_p.sh_up_r is not None
                and op_p.sh_up_i is not None
            )
            gc, gp = op_c.grid, op_p.grid
            half_c, half_p = gc.n_th // 2, gp.n_th // 2
            sh_up = op_p.sh_up_r + 1j * op_p.sh_up_i
            for pi in range(n_p):
                for oct_id in range(8):
                    cloc = int(pc_loc[pi, oct_id])
                    if cloc < 0:
                        continue
                    fc = mc[cloc].reshape(gc.n_th, gc.n_ph)
                    sc = np.fft.fft(fc, axis=1) / float(gc.n_ph)
                    sp = np.zeros((gp.n_th, gp.n_ph), dtype=np.complex128)
                    for m in range(-gc.L, gc.L + 1):
                        am = abs(m)
                        bc = m % gc.n_ph
                        bp = m % gp.n_ph
                        col = sc[:, bc]
                        ev = 0.5 * (col[:half_c] + col[: half_c - 1 : -1])
                        od = 0.5 * (col[:half_c] - col[: half_c - 1 : -1])
                        ye = op_p.i_even[am] @ ev
                        yo = op_p.i_odd[am] @ od
                        sp[:half_p, bp] = ye + yo
                        sp[: half_p - 1 : -1, bp] = ye - yo
                    fp_c = (np.fft.ifft(sp, axis=1) * float(gp.n_ph)).ravel()
                    mp[pi] += fp_c * sh_up[oct_id]
        elif op_p.is_high and not op_c.is_high:
            assert (
                op_p.grid is not None
                and op_p.bridge_b_r is not None
                and op_p.bridge_b_i is not None
                and op_p.sh_up_r is not None
                and op_p.sh_up_i is not None
            )
            gp = op_p.grid
            half_p = gp.n_th // 2
            b_mat = op_p.bridge_b_r + 1j * op_p.bridge_b_i
            sh_up = op_p.sh_up_r + 1j * op_p.sh_up_i
            p_c = op_c.p
            for pi in range(n_p):
                for oct_id in range(8):
                    cloc = int(pc_loc[pi, oct_id])
                    if cloc < 0:
                        continue
                    m_vec = mc[cloc]
                    sp = np.zeros((gp.n_th, gp.n_ph), dtype=np.complex128)
                    for m in range(-p_c, p_c + 1):
                        am = abs(m)
                        bp = m % gp.n_ph
                        ns_ev = np.arange(am, p_c + 1, 2)
                        ns_od = np.arange(am + 1, p_c + 1, 2)
                        ev = (
                            b_mat[am][:, ns_ev] @ m_vec[ns_ev * ns_ev + ns_ev + m]
                            if ns_ev.size
                            else 0.0
                        )
                        od = (
                            b_mat[am][:, ns_od] @ m_vec[ns_od * ns_od + ns_od + m]
                            if ns_od.size
                            else 0.0
                        )
                        sp[:half_p, bp] += ev + od
                        sp[: half_p - 1 : -1, bp] += ev - od
                    fp_c = (np.fft.ifft(sp, axis=1) * float(gp.n_ph)).ravel()
                    mp[pi] += fp_c * sh_up[oct_id]

    def _l2l_numpy(
        self,
        ell_p: int,
        op_p: _LevelOp3D,
        op_c: _LevelOp3D,
        lp: np.ndarray,
        lc: np.ndarray,
    ) -> None:
        """Pure-NumPy downward L2L (low-low, high-low bridge, or high-high)."""
        par_loc, oct_c = self._child_parent_loc[ell_p + 1]
        n_c = par_loc.size
        if not op_p.is_high and not op_c.is_high:
            assert op_p.coax_l2l_r is not None and op_p.coax_l2l_i is not None
            coax = op_p.coax_l2l_r + 1j * op_p.coax_l2l_i
            p_p, p_c = op_p.p, op_c.p
            p_min = min(p_p, p_c)
            e_phi = self._c_phi_tab + 1j * self._s_phi_tab
            for oct_id in range(8):
                mask = (par_loc >= 0) & (oct_c == oct_id)
                if not np.any(mask):
                    continue
                c_ids = np.flatnonzero(mask)
                p_ids = par_loc[mask]
                q_xy = oct_id & 3
                oz = (oct_id >> 2) & 1
                d_use = self._d_pos if oz else self._d_neg
                tw_p = np.array(
                    [
                        e_phi[q_xy, abs(m)]
                        if m >= 0
                        else np.conj(e_phi[q_xy, abs(m)])
                        for n in range(p_p + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                tw_c = np.array(
                    [
                        np.conj(e_phi[q_xy, abs(m)])
                        if m >= 0
                        else e_phi[q_xy, abs(m)]
                        for n in range(p_c + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                t1 = lp[p_ids] * tw_p[None, :]
                t2 = _apply_block_wigner_np(
                    p_p, d_use, self._d_off, t1, adjoint=False
                )
                t3 = np.zeros(
                    (c_ids.size, (p_c + 1) * (p_c + 1)), dtype=np.complex128
                )
                for m in range(-p_min, p_min + 1):
                    am = abs(m)
                    ns_p = np.arange(am, p_p + 1)
                    ns_c = np.arange(am, p_c + 1)
                    mat = coax[am, am : p_c + 1, am : p_p + 1]
                    t3[:, ns_c * ns_c + ns_c + m] = (
                        t2[:, ns_p * ns_p + ns_p + m] @ mat.T
                    )
                t4 = _apply_block_wigner_np(
                    p_c, d_use, self._d_off, t3, adjoint=True
                )
                lc[c_ids] += t4 * tw_c[None, :]
        elif op_p.is_high and op_c.is_high:
            assert (
                op_p.grid is not None
                and op_c.grid is not None
                and op_p.an_even is not None
                and op_p.an_odd is not None
                and op_p.sh_dn_r is not None
                and op_p.sh_dn_i is not None
            )
            gc, gp = op_c.grid, op_p.grid
            half_c, half_p = gc.n_th // 2, gp.n_th // 2
            sh_dn = op_p.sh_dn_r + 1j * op_p.sh_dn_i
            for ci in range(n_c):
                ploc = int(par_loc[ci])
                if ploc < 0:
                    continue
                oct_id = int(oct_c[ci])
                shifted = (lp[ploc] * sh_dn[oct_id]).reshape(gp.n_th, gp.n_ph)
                sp = np.fft.ifft(shifted, axis=1) * float(gp.n_ph)
                sc = np.zeros((gc.n_th, gc.n_ph), dtype=np.complex128)
                for m in range(-gc.L, gc.L + 1):
                    am = abs(m)
                    bp = m % gp.n_ph
                    bc = m % gc.n_ph
                    col = sp[:, bp]
                    ev = 0.5 * (col[:half_p] + col[: half_p - 1 : -1])
                    od = 0.5 * (col[:half_p] - col[: half_p - 1 : -1])
                    ye = op_p.an_even[am] @ ev
                    yo = op_p.an_odd[am] @ od
                    sc[:half_c, bc] = ye + yo
                    sc[: half_c - 1 : -1, bc] = ye - yo
                lc[ci] += np.fft.fft(sc, axis=1).ravel()
        elif op_p.is_high and not op_c.is_high:
            assert (
                op_p.grid is not None
                and op_p.bridge_a_r is not None
                and op_p.bridge_a_i is not None
                and op_p.sh_dn_r is not None
                and op_p.sh_dn_i is not None
            )
            gp = op_p.grid
            half_p = gp.n_th // 2
            a_mat = op_p.bridge_a_r + 1j * op_p.bridge_a_i
            sh_dn = op_p.sh_dn_r + 1j * op_p.sh_dn_i
            p_c = op_c.p
            for ci in range(n_c):
                ploc = int(par_loc[ci])
                if ploc < 0:
                    continue
                oct_id = int(oct_c[ci])
                shifted = (lp[ploc] * sh_dn[oct_id]).reshape(gp.n_th, gp.n_ph)
                sp = np.fft.fft(shifted, axis=1)
                for m in range(-p_c, p_c + 1):
                    am = abs(m)
                    bp = m % gp.n_ph
                    col = sp[:, bp]
                    ev = col[:half_p] + col[: half_p - 1 : -1]
                    od = col[:half_p] - col[: half_p - 1 : -1]
                    ns_ev = np.arange(am, p_c + 1, 2)
                    ns_od = np.arange(am + 1, p_c + 1, 2)
                    if ns_ev.size:
                        lc[ci, ns_ev * ns_ev + ns_ev + m] += a_mat[am, ns_ev, :] @ ev
                    if ns_od.size:
                        lc[ci, ns_od * ns_od + ns_od + m] += a_mat[am, ns_od, :] @ od

    def _list3_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        m_arr: np.ndarray,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List 3 M2P for source boxes at level ``ell``."""
        if ell not in self._l3_by_level:
            return
        tgt_leaves, ptr, src_boxes, src_locs = self._l3_by_level[ell]
        if not op.is_high:
            p = op.p
            p1 = (p + 1) if pg == 2 else p
            nmodes = (p + 1) * (p + 1)
            for ti, tb in enumerate(tgt_leaves):
                ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                for e in range(p0, p1_):
                    sb = int(src_boxes[e])
                    sloc = int(src_locs[e])
                    dx = self._tx_ord[ts:te] - self._cx[sb]
                    dy = self._ty_ord[ts:te] - self._cy[sb]
                    dz = self._tz_ord[ts:te] - self._cz[sb]
                    phi = _eval_phi_tilde_batch_np(
                        p1, dx, dy, dz, self._k, op.rscale
                    )
                    pot[ts:te] += phi[:, :nmodes] @ m_arr[sloc]
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and gz is not None
                    ):
                        mx, my, mz = _modal_deriv_transpose_np(
                            p, 1, self._k, op.rscale, m_arr[sloc]
                        )
                        gx[ts:te] += phi @ mx
                        gy[ts:te] += phi @ my
                        gz[ts:te] += phi @ mz
        else:
            # High-freq List 3 via Clenshaw or exact P2P fallback
            assert op.grid is not None
            g = op.grid
            l_eff = op.l_eff_list34
            n_ell = l_eff + 1
            ells = np.arange(n_ell, dtype=np.int32)
            i_pows = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[
                ells & 3
            ]
            pref = (1j * self._k * _INV_4PI) * i_pows * (2 * ells + 1)
            ell_rev = np.arange(l_eff, -1, -1, dtype=np.float64)
            a_rev = (2.0 * ell_rev + 1.0) / (ell_rev + 1.0)
            b_rev = (ell_rev + 1.0) / (ell_rev + 2.0)
            q_c = (cr + 1j * ci) if has_chg else None
            px_c = (pxr + 1j * pxi) if has_dip else None
            py_c = (pyr + 1j * pyi) if has_dip else None
            pz_c = (pzr + 1j * pzi) if has_dip else None

            for ti, tb in enumerate(tgt_leaves):
                ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                for e in range(p0, p1_):
                    sb = int(src_boxes[e])
                    sloc = int(src_locs[e])
                    fs = m_arr[sloc]
                    for i in range(ts, te):
                        dx = float(self._tx_ord[i] - self._cx[sb])
                        dy = float(self._ty_ord[i] - self._cy[sb])
                        dz = float(self._tz_ord[i] - self._cz[sb])
                        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                        hv = _sph_hankel1_vec(l_eff, self._k * dist)
                        if abs(hv[l_eff]) > 1e4 or not np.isfinite(hv[l_eff]):
                            ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                            rx = self._tx_ord[i] - self._sx_ord[ss:se]
                            ry = self._ty_ord[i] - self._sy_ord[ss:se]
                            rz = self._tz_ord[i] - self._sz_ord[ss:se]
                            r2 = rx * rx + ry * ry + rz * rz
                            r = np.sqrt(r2)
                            ekr = np.exp(1j * self._k * r) / r
                            if has_chg and q_c is not None:
                                qs = q_c[ss:se]
                                pot[i] += np.dot(ekr, qs)
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    f = ekr * (1j * self._k * r - 1.0) / r2 * qs
                                    gx[i] += np.dot(f, rx)
                                    gy[i] += np.dot(f, ry)
                                    gz[i] += np.dot(f, rz)
                            if (
                                has_dip
                                and px_c is not None
                                and py_c is not None
                                and pz_c is not None
                            ):
                                pxs, pys, pzs = px_c[ss:se], py_c[ss:se], pz_c[ss:se]
                                rdp = rx * pxs + ry * pys + rz * pzs
                                f = ekr * (1.0 - 1j * self._k * r) / r2
                                pot[i] += np.dot(f, rdp)
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    fp = (
                                        ekr
                                        * (
                                            (self._k**2) * r2
                                            - 3.0 * (1.0 - 1j * self._k * r)
                                        )
                                        / (r2 * r2)
                                        * rdp
                                    )
                                    gx[i] += np.dot(f, pxs) + np.dot(fp, rx)
                                    gy[i] += np.dot(f, pys) + np.dot(fp, ry)
                                    gz[i] += np.dot(f, pzs) + np.dot(fp, rz)
                            continue
                        c_rev = (pref * hv)[::-1]
                        mu = (g.dir_x * dx + g.dir_y * dy + g.dir_z * dz) / dist
                        b1 = np.zeros(g.n_dir, dtype=np.complex128)
                        b2 = np.zeros(g.n_dir, dtype=np.complex128)
                        for idx in range(n_ell):
                            b0 = (
                                c_rev[idx] + (a_rev[idx] * mu) * b1 - b_rev[idx] * b2
                            )
                            b2, b1 = b1, b0
                        v = g.weights * b1 * fs
                        pot[i] += np.sum(v)
                        if (
                            pg == 2
                            and gx is not None
                            and gy is not None
                            and gz is not None
                        ):
                            ikv = (1j * self._k) * v
                            gx[i] += np.dot(ikv, g.dir_x)
                            gy[i] += np.dot(ikv, g.dir_y)
                            gz[i] += np.dot(ikv, g.dir_z)

    def _list4_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        l_arr: np.ndarray,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List 4 P2L into target boxes at level ``ell``."""
        if ell not in self._l4_by_level:
            return
        tgt_boxes, tgt_locs, ptr, src_boxes = self._l4_by_level[ell]
        q_c = (cr + 1j * ci) if has_chg else None
        px_c = (pxr + 1j * pxi) if has_dip else None
        py_c = (pyr + 1j * pyi) if has_dip else None
        pz_c = (pzr + 1j * pzi) if has_dip else None

        if not op.is_high:
            p = op.p
            p1 = (p + 1) if has_dip else p
            flip_idx = np.array(
                [n * n + n - m for n in range(p + 1) for m in range(-n, n + 1)],
                dtype=np.int32,
            )
            for ti, tb in enumerate(tgt_boxes):
                tloc = int(tgt_locs[ti])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                s_idx_list = [
                    np.arange(
                        int(self._src_start[sb]),
                        int(self._src_end[sb]),
                        dtype=np.int32,
                    )
                    for sb in src_boxes[p0:p1_]
                ]
                if not s_idx_list:
                    continue
                s_idx = np.concatenate(s_idx_list)
                dx = self._sx_ord[s_idx] - self._cx[tb]
                dy = self._sy_ord[s_idx] - self._cy[tb]
                dz = self._sz_ord[s_idx] - self._cz[tb]
                phi = _eval_phi_tilde_batch_np(p1, dx, dy, dz, self._k, op.rscale)
                if has_chg and q_c is not None:
                    acc = q_c[s_idx] @ phi[:, : (p + 1) * (p + 1)]
                    l_arr[tloc] += acc[flip_idx]
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    ax = px_c[s_idx] @ phi
                    ay = py_c[s_idx] @ phi
                    az = pz_c[s_idx] @ phi
                    dxm, _, _ = _modal_deriv_np(p, 1, self._k, op.rscale, ax)
                    _, dym, _ = _modal_deriv_np(p, 1, self._k, op.rscale, ay)
                    _, _, dzm = _modal_deriv_np(p, 1, self._k, op.rscale, az)
                    l_arr[tloc] += (dxm + dym + dzm)[flip_idx]
        else:
            assert op.grid is not None
            g = op.grid
            l_eff = op.l_eff_list34
            n_ell = l_eff + 1
            ells = np.arange(n_ell, dtype=np.int32)
            i_pows = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[
                ells & 3
            ]
            pref = (1j * self._k * _INV_4PI) * i_pows * (2 * ells + 1)
            ell_rev = np.arange(l_eff, -1, -1, dtype=np.float64)
            a_rev = (2.0 * ell_rev + 1.0) / (ell_rev + 1.0)
            b_rev = (ell_rev + 1.0) / (ell_rev + 2.0)

            for ti, tb in enumerate(tgt_boxes):
                tloc = int(tgt_locs[ti])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
                for e in range(p0, p1_):
                    sb = int(src_boxes[e])
                    ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                    for j in range(ss, se):
                        dx = float(self._cx[tb] - self._sx_ord[j])
                        dy = float(self._cy[tb] - self._sy_ord[j])
                        dz = float(self._cz[tb] - self._sz_ord[j])
                        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                        hv = _sph_hankel1_vec(l_eff, self._k * dist)
                        if abs(hv[l_eff]) > 1e4 or not np.isfinite(hv[l_eff]):
                            rx = self._tx_ord[ts:te] - self._sx_ord[j]
                            ry = self._ty_ord[ts:te] - self._sy_ord[j]
                            rz = self._tz_ord[ts:te] - self._sz_ord[j]
                            r2 = rx * rx + ry * ry + rz * rz
                            r = np.sqrt(r2)
                            ekr = np.exp(1j * self._k * r) / r
                            if has_chg and q_c is not None:
                                pot[ts:te] += ekr * q_c[j]
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    f = ekr * (1j * self._k * r - 1.0) / r2 * q_c[j]
                                    gx[ts:te] += f * rx
                                    gy[ts:te] += f * ry
                                    gz[ts:te] += f * rz
                            if (
                                has_dip
                                and px_c is not None
                                and py_c is not None
                                and pz_c is not None
                            ):
                                rdp = rx * px_c[j] + ry * py_c[j] + rz * pz_c[j]
                                f = ekr * (1.0 - 1j * self._k * r) / r2
                                pot[ts:te] += f * rdp
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    fp = (
                                        ekr
                                        * (
                                            (self._k**2) * r2
                                            - 3.0 * (1.0 - 1j * self._k * r)
                                        )
                                        / (r2 * r2)
                                        * rdp
                                    )
                                    gx[ts:te] += f * px_c[j] + fp * rx
                                    gy[ts:te] += f * py_c[j] + fp * ry
                                    gz[ts:te] += f * pz_c[j] + fp * rz
                            continue
                        c_rev = (pref * hv)[::-1]
                        mu = (g.dir_x * dx + g.dir_y * dy + g.dir_z * dz) / dist
                        b1 = np.zeros(g.n_dir, dtype=np.complex128)
                        b2 = np.zeros(g.n_dir, dtype=np.complex128)
                        for idx in range(n_ell):
                            b0 = (
                                c_rev[idx] + (a_rev[idx] * mu) * b1 - b_rev[idx] * b2
                            )
                            b2, b1 = b1, b0
                        w_vec = np.zeros(g.n_dir, dtype=np.complex128)
                        if has_chg and q_c is not None:
                            w_vec += q_c[j]
                        if (
                            has_dip
                            and px_c is not None
                            and py_c is not None
                            and pz_c is not None
                        ):
                            w_vec += (-1j * self._k) * (
                                g.dir_x * px_c[j]
                                + g.dir_y * py_c[j]
                                + g.dir_z * pz_c[j]
                            )
                        l_arr[tloc] += w_vec * b1
