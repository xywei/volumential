# SPDX-License-Identifier: MIT
"""Plane-wave and upward/downward proxy stages for :class:`FastNativeBoxDMK`."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.fast_volume_pareto.topology import (
    SparseSweepTopology,
    _get_split_topo,
)


def _run_pw_level_numpy_impl(
    self: Any,
    lev: int,
    topo: SparseSweepTopology,
    pw_mats: tuple[np.ndarray, ...],
    kft: np.ndarray,
    f_2d: np.ndarray,
    int_pc: np.ndarray,
    int_pp: np.ndarray,
    out: np.ndarray,
) -> None:
    """Pure-NumPy exact reference for one DMK plane-wave level."""
    _, _, _, _, sh_fr, sh_fi, sh_hr, sh_hi = pw_mats
    n_pw = int(sh_fr.size)
    nh = int(sh_hr.size)
    p_ord = self.proxy_order
    m_half = n_pw // 2
    # Build full complex 1D transform matrices (n_pw, P) and (nh, P)
    xi_p, _ = leggauss(p_ord)
    xp = 0.5 * xi_p
    # Reconstruct k*b from atan2 of shift? Use exact k_1d * b_lev!
    if lev == -1:
        k_1d_b = self.plan.root_level.k_1d * self.plan.root_level.box_extent
        b_lev = self.tree.root_extent
        isl = self._level_box_is_leaf[0]
        slot = self._level_box_slot[0]
    else:
        k_1d_b = (
            self.plan.diff_levels[lev].k_1d
            * self.plan.diff_levels[lev].box_extent
        )
        b_lev = self.tree.root_extent * (0.5**lev)
        isl = self._level_box_is_leaf[lev]
        slot = self._level_box_slot[lev]
    k_half_b = k_1d_b[m_half:]
    e_full = np.exp(-1j * np.outer(k_1d_b, xp))  # (npw, P)
    e_half = np.exp(-1j * np.outer(k_half_b, xp))  # (nh, P)
    e_full_inv = np.conj(e_full.T)  # (P, npw)
    e_half_inv = np.conj(e_half.T)  # (P, nh)

    sh_f = sh_fr + 1j * sh_fi
    sh_h = sh_hr + 1j * sh_hi

    n0, n1, n2 = topo.n_s0, topo.n_s1, topo.n_s2
    pw0 = np.empty((n0, n_pw, n_pw, nh), dtype=np.complex128)
    for b in range(n0):
        if isl[b] == 1:
            fb = f_2d[int(slot[b])].reshape(
                self.quad_order, self.quad_order, self.quad_order
            )
            pc = (b_lev**3) * np.einsum(
                "ai,bj,ck,ijk->abc", self._den2pc, self._den2pc, self._den2pc, fb
            )
        else:
            pc = int_pc[int(slot[b])].reshape(p_ord, p_ord, p_ord)
        t1 = np.einsum("ai,ijk->ajk", e_full, pc)
        t2 = np.einsum("bj,ajk->abk", e_full, t1)
        pw0[b] = np.einsum("ck,abk->abc", e_half, t2)

    # 3-stage colleague shift
    pw1 = np.zeros((n1, n_pw, n_pw, nh), dtype=np.complex128)
    for b in range(n1):
        ip, is_, in_ = (
            int(topo.x_nbr[b, 0]),
            int(topo.x_nbr[b, 1]),
            int(topo.x_nbr[b, 2]),
        )
        if is_ >= 0:
            pw1[b] += pw0[is_]
        if ip >= 0:
            pw1[b] += sh_f[:, None, None] * pw0[ip]
        if in_ >= 0:
            pw1[b] += np.conj(sh_f)[:, None, None] * pw0[in_]

    pw2 = np.zeros((n2, n_pw, n_pw, nh), dtype=np.complex128)
    for b in range(n2):
        ip, is_, in_ = (
            int(topo.y_nbr[b, 0]),
            int(topo.y_nbr[b, 1]),
            int(topo.y_nbr[b, 2]),
        )
        if is_ >= 0:
            pw2[b] += pw1[is_]
        if ip >= 0:
            pw2[b] += sh_f[None, :, None] * pw1[ip]
        if in_ >= 0:
            pw2[b] += np.conj(sh_f)[None, :, None] * pw1[in_]

    for b in range(n0):
        ip, is_, in_ = (
            int(topo.z_nbr[b, 0]),
            int(topo.z_nbr[b, 1]),
            int(topo.z_nbr[b, 2]),
        )
        loc = np.zeros((n_pw, n_pw, nh), dtype=np.complex128)
        if is_ >= 0:
            loc += pw2[is_]
        if ip >= 0:
            loc += sh_h[None, None, :] * pw2[ip]
        if in_ >= 0:
            loc += np.conj(sh_h)[None, None, :] * pw2[in_]
        loc *= kft
        t1 = np.einsum("ia,abc->ibc", e_full_inv, loc)
        t2 = np.einsum("jb,ibc->ijc", e_full_inv, t1)
        pp = np.real(np.einsum("kc,ijc->ijk", e_half_inv, t2))
        if isl[b] == 1:
            u_l = np.einsum(
                "ai,bj,ck,ijk->abc", self._pc2pot, self._pc2pot, self._pc2pot, pp
            )
            out[int(slot[b])] += u_l.ravel()
        else:
            int_pp[int(slot[b])] += pp.ravel()


def _run_dmk_upward_loopty_impl(
    self: Any,
    p_int_ids: np.ndarray,
    ch_isl: np.ndarray,
    ch_slot: np.ndarray,
    leaf_vol: float,
    f_2d: np.ndarray,
    int_buf: np.ndarray,
) -> None:
    """Execute DMK upward child->parent proxy pass via Loopty Native-C."""
    from volumential.fmm._pareto_kernels import native_c_pareto_kernel

    q = self.quad_order
    p_ord = self.proxy_order
    n_p_lev = int(p_int_ids.size)
    if n_p_lev == 0:
        return
    p_idx_2d = np.broadcast_to(p_int_ids[:, None], (n_p_lev, 8))
    oct_2d = np.broadcast_to(np.arange(8, dtype=np.int32)[None, :], (n_p_lev, 8))

    def _apply_octant_3d(
        m0: np.ndarray,
        m1: np.ndarray,
        src_3d: np.ndarray,
        octs: np.ndarray,
        scale: float,
        n_in: int,
        n_out: int,
    ) -> np.ndarray:
        nb = int(src_3d.shape[0])
        k_oct = native_c_pareto_kernel(
            "dmk_axis0_octant_select_rot", "<f8", parallel=(nb >= 4)
        )
        ux = np.ascontiguousarray((octs >> 2) & 1, dtype=np.int32)
        uy = np.ascontiguousarray((octs >> 1) & 1, dtype=np.int32)
        uz = np.ascontiguousarray(octs & 1, dtype=np.int32)
        t1 = self._dmk_tmp("u_t1", (nb, n_in * n_in, n_out))
        t2 = self._dmk_tmp("u_t2", (nb, n_in * n_out, n_out))
        t3 = self._dmk_tmp("u_t3", (nb, n_out * n_out, n_out))
        k_oct(
            m0, m1, ux, float(scale), src_3d.reshape(nb, n_in, n_in * n_in), t1
        )
        k_oct(m0, m1, uy, 1.0, t1.reshape(nb, n_in, n_in * n_out), t2)
        k_oct(m0, m1, uz, 1.0, t2.reshape(nb, n_in, n_out * n_out), t3)
        return t3.reshape(nb, n_out**3)

    # Stream in bounded chunks (<= ~16 MiB per chunk) so leaf proxy
    # scratch stays tiny even at high proxy_order P = 44..50.
    bytes_per_p3 = max(1, max(q, p_ord) ** 3 * 8)
    b_chunk = max(8, 4_000_000 // bytes_per_p3)

    # Leaf children (fused leaf->parent 1D operators)
    leaf_mask = ch_isl == 1
    if np.any(leaf_mask):
        l_slots = ch_slot[leaf_mask]
        l_octs = oct_2d[leaf_mask]
        l_pars = p_idx_2d[leaf_mask]
        n_lc = int(l_slots.size)
        all_l = (n_lc == n_p_lev * 8) and bool(np.all(leaf_mask))
        if all_l and n_lc <= b_chunk:
            l_src = np.ascontiguousarray(f_2d[l_slots], dtype=np.float64)
            l_res = _apply_octant_3d(
                self._leaf2p_0,
                self._leaf2p_1,
                l_src,
                l_octs,
                leaf_vol,
                q,
                p_ord,
            )
            int_buf[p_int_ids] += l_res.reshape(n_p_lev, 8, self.n_p).sum(
                axis=1
            )
        else:
            for c0 in range(0, n_lc, b_chunk):
                c1 = min(n_lc, c0 + b_chunk)
                l_src = np.ascontiguousarray(
                    f_2d[l_slots[c0:c1]], dtype=np.float64
                )
                l_res = _apply_octant_3d(
                    self._leaf2p_0,
                    self._leaf2p_1,
                    l_src,
                    l_octs[c0:c1],
                    leaf_vol,
                    q,
                    p_ord,
                )
                np.add.at(int_buf, l_pars[c0:c1], l_res)
                del l_src, l_res

    # Internal children (c2p 1D operators)
    int_mask = ch_isl == 0
    if np.any(int_mask):
        i_slots = ch_slot[int_mask]
        i_octs = oct_2d[int_mask]
        i_pars = p_idx_2d[int_mask]
        n_ic = int(i_slots.size)
        all_i = (n_ic == n_p_lev * 8) and bool(np.all(int_mask))
        if all_i and n_ic <= b_chunk:
            i_src = np.ascontiguousarray(int_buf[i_slots], dtype=np.float64)
            i_res = _apply_octant_3d(
                self._c2p_0,
                self._c2p_1,
                i_src,
                i_octs,
                1.0,
                p_ord,
                p_ord,
            )
            int_buf[p_int_ids] += i_res.reshape(n_p_lev, 8, self.n_p).sum(
                axis=1
            )
        else:
            for c0 in range(0, n_ic, b_chunk):
                c1 = min(n_ic, c0 + b_chunk)
                i_src = np.ascontiguousarray(
                    int_buf[i_slots[c0:c1]], dtype=np.float64
                )
                i_res = _apply_octant_3d(
                    self._c2p_0,
                    self._c2p_1,
                    i_src,
                    i_octs[c0:c1],
                    1.0,
                    p_ord,
                    p_ord,
                )
                np.add.at(int_buf, i_pars[c0:c1], i_res)
                del i_src, i_res


def _run_dmk_downward_loopty_impl(
    self: Any,
    p_int_ids: np.ndarray,
    ch_isl: np.ndarray,
    ch_slot: np.ndarray,
    int_buf: np.ndarray,
    out: np.ndarray,
) -> None:
    """Execute DMK downward parent->child proxy pass via Loopty Native-C."""
    from volumential.fmm._pareto_kernels import native_c_pareto_kernel

    q = self.quad_order
    p_ord = self.proxy_order
    n_p_lev = int(p_int_ids.size)
    if n_p_lev == 0:
        return
    p_idx_2d = np.broadcast_to(p_int_ids[:, None], (n_p_lev, 8))
    oct_2d = np.broadcast_to(np.arange(8, dtype=np.int32)[None, :], (n_p_lev, 8))

    def _apply_octant_3d(
        m0: np.ndarray,
        m1: np.ndarray,
        src_3d: np.ndarray,
        octs: np.ndarray,
        n_in: int,
        n_out: int,
    ) -> np.ndarray:
        nb = int(src_3d.shape[0])
        k_oct = native_c_pareto_kernel(
            "dmk_axis0_octant_select_rot", "<f8", parallel=(nb >= 4)
        )
        ux = np.ascontiguousarray((octs >> 2) & 1, dtype=np.int32)
        uy = np.ascontiguousarray((octs >> 1) & 1, dtype=np.int32)
        uz = np.ascontiguousarray(octs & 1, dtype=np.int32)
        t1 = self._dmk_tmp("d_t1", (nb, n_in * n_in, n_out))
        t2 = self._dmk_tmp("d_t2", (nb, n_in * n_out, n_out))
        t3 = self._dmk_tmp("d_t3", (nb, n_out * n_out, n_out))
        k_oct(m0, m1, ux, 1.0, src_3d.reshape(nb, n_in, n_in * n_in), t1)
        k_oct(m0, m1, uy, 1.0, t1.reshape(nb, n_in, n_in * n_out), t2)
        k_oct(m0, m1, uz, 1.0, t2.reshape(nb, n_in, n_out * n_out), t3)
        return t3.reshape(nb, n_out**3)

    # Stream in bounded chunks (<= ~16 MiB per chunk) for < 500 MB RSS
    bytes_per_p3 = max(1, max(q, p_ord) ** 3 * 8)
    b_chunk = max(8, 4_000_000 // bytes_per_p3)

    # Leaf children (fused parent->leaf 1D operators; leaf slots are distinct)
    leaf_mask = ch_isl == 1
    if np.any(leaf_mask):
        l_slots = ch_slot[leaf_mask]
        l_octs = oct_2d[leaf_mask]
        l_pars = p_idx_2d[leaf_mask]
        n_lc = int(l_slots.size)
        for c0 in range(0, n_lc, b_chunk):
            c1 = min(n_lc, c0 + b_chunk)
            p_src = np.ascontiguousarray(
                int_buf[l_pars[c0:c1]], dtype=np.float64
            )
            out[l_slots[c0:c1]] += _apply_octant_3d(
                self._p2leaf_0,
                self._p2leaf_1,
                p_src,
                l_octs[c0:c1],
                p_ord,
                q,
            )
            del p_src

    # Internal children (p2c 1D operators; child slots are distinct)
    int_mask = ch_isl == 0
    if np.any(int_mask):
        i_slots = ch_slot[int_mask]
        i_octs = oct_2d[int_mask]
        i_pars = p_idx_2d[int_mask]
        n_ic = int(i_slots.size)
        for c0 in range(0, n_ic, b_chunk):
            c1 = min(n_ic, c0 + b_chunk)
            p_src = np.ascontiguousarray(
                int_buf[i_pars[c0:c1]], dtype=np.float64
            )
            int_buf[i_slots[c0:c1]] += _apply_octant_3d(
                self._p2c_0,
                self._p2c_1,
                p_src,
                i_octs[c0:c1],
                p_ord,
                p_ord,
            )
            del p_src


def _run_pw_level_loopty_impl(
    self: Any,
    topo: SparseSweepTopology,
    isl: np.ndarray,
    slot: np.ndarray,
    i0_l: int,
    leaf_vol: float,
    pw_mats: tuple[np.ndarray, ...],
    lf_mats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    kft: np.ndarray,
    f_2d: np.ndarray,
    pc_lev: np.ndarray,
    int_buf: np.ndarray,
    out: np.ndarray,
) -> None:
    """Execute one DMK plane-wave level pass via Loopty Native-C kernels."""
    from volumential.fmm._pareto_kernels import native_c_pareto_kernel

    c_f, s_f, c_i, s_i, sfr, sfi, shr, shi = pw_mats
    q = self.quad_order
    p_ord = self.proxy_order
    n_pw = int(sfr.size)
    nh = int(shr.size)
    n0, n1, n2 = topo.n_s0, topo.n_s1, topo.n_s2
    if n0 == 0:
        return

    def _fwd_batch(
        arr_3d: np.ndarray,
        n_ax: int,
        cz: np.ndarray,
        sz: np.ndarray,
        cf: np.ndarray,
        sf: np.ndarray,
        nh_s: int,
        scale: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        nb = int(arr_3d.shape[0])
        k_z = native_c_pareto_kernel(
            "dmk_p2pw_z", "<f8", parallel=(nb >= 4)
        )
        k_ay = native_c_pareto_kernel(
            "dmk_p2pw_axis", "<f8", parallel=(nb * n_ax >= 8)
        )
        k_ax = native_c_pareto_kernel(
            "dmk_p2pw_axis", "<f8", parallel=(nb >= 4)
        )
        t1_r = self._dmk_tmp("f_t1r", (nb, n_ax * n_ax, nh_s))
        t1_i = self._dmk_tmp("f_t1i", (nb, n_ax * n_ax, nh_s))
        k_z(
            cz,
            sz,
            float(scale),
            arr_3d.reshape(nb, n_ax * n_ax, n_ax),
            t1_r,
            t1_i,
        )
        t2_r = self._dmk_tmp("f_t2r", (nb * n_ax, n_pw, nh_s))
        t2_i = self._dmk_tmp("f_t2i", (nb * n_ax, n_pw, nh_s))
        k_ay(
            cf,
            sf,
            t1_r.reshape(nb * n_ax, n_ax, nh_s),
            t1_i.reshape(nb * n_ax, n_ax, nh_s),
            t2_r,
            t2_i,
        )
        del t1_r, t1_i
        pw_r = self._dmk_tmp("f_pwr", (nb, n_pw, n_pw * nh_s))
        pw_i = self._dmk_tmp("f_pwi", (nb, n_pw, n_pw * nh_s))
        k_ax(
            cf,
            sf,
            t2_r.reshape(nb, n_ax, n_pw * nh_s),
            t2_i.reshape(nb, n_ax, n_pw * nh_s),
            pw_r,
            pw_i,
        )
        del t2_r, t2_i
        return pw_r.reshape(nb, n_pw, n_pw, nh_s), pw_i.reshape(
            nb, n_pw, n_pw, nh_s
        )

    def _bwd_batch(
        loc_r: np.ndarray,
        loc_i: np.ndarray,
        n_ax: int,
        czi: np.ndarray,
        szi: np.ndarray,
        ci: np.ndarray,
        si: np.ndarray,
        nh_s: int,
        dst_3d: np.ndarray | None = None,
        *,
        accumulate: bool = False,
    ) -> np.ndarray:
        nb = int(loc_r.shape[0])
        k_ax = native_c_pareto_kernel(
            "dmk_pw2p_axis", "<f8", parallel=(nb >= 4)
        )
        k_ay = native_c_pareto_kernel(
            "dmk_pw2p_axis", "<f8", parallel=(nb * n_ax >= 8)
        )
        k_z = native_c_pareto_kernel(
            "dmk_pw2p_z",
            "<f8",
            accumulate=accumulate,
            parallel=(nb >= 4),
        )
        b1_r = self._dmk_tmp("b_b1r", (nb, n_ax, n_pw * nh_s))
        b1_i = self._dmk_tmp("b_b1i", (nb, n_ax, n_pw * nh_s))
        ci_t = np.ascontiguousarray(ci.T)
        si_t = np.ascontiguousarray(si.T)
        k_ax(
            ci_t,
            si_t,
            b1_r,
            b1_i,
            loc_r.reshape(nb, n_pw, n_pw * nh_s),
            loc_i.reshape(nb, n_pw, n_pw * nh_s),
        )
        b2_r = self._dmk_tmp("b_b2r", (nb * n_ax, n_ax, nh_s))
        b2_i = self._dmk_tmp("b_b2i", (nb * n_ax, n_ax, nh_s))
        k_ay(
            ci_t,
            si_t,
            b2_r,
            b2_i,
            b1_r.reshape(nb * n_ax, n_pw, nh_s),
            b1_i.reshape(nb * n_ax, n_pw, nh_s),
        )
        del b1_r, b1_i
        if dst_3d is None:
            out_3d = np.empty((nb, n_ax * n_ax, n_ax), dtype=np.float64)
        else:
            out_3d = dst_3d.reshape(nb, n_ax * n_ax, n_ax)
        k_z(
            np.ascontiguousarray(czi.T),
            np.ascontiguousarray(szi.T),
            1.0,
            out_3d,
            b2_r.reshape(nb, n_ax * n_ax, nh_s),
            b2_i.reshape(nb, n_ax * n_ax, nh_s),
        )
        del b2_r, b2_i
        return out_3d.reshape(nb, n_ax**3)

    def _contract_3d(
        mat: np.ndarray, src_3d: np.ndarray, scale: float, n_in: int, n_out: int
    ) -> np.ndarray:
        nb = int(src_3d.shape[0])
        k_c = native_c_pareto_kernel(
            "dmk_axis0_contract_rot", "<f8", accumulate=False, parallel=(nb >= 4)
        )
        z_sel = np.zeros(nb, dtype=np.int32)
        t1 = np.empty((nb, n_in * n_in, n_out), dtype=np.float64)
        t2 = np.empty((nb, n_in * n_out, n_out), dtype=np.float64)
        t3 = np.empty((nb, n_out * n_out, n_out), dtype=np.float64)
        k_c(mat, mat, z_sel, float(scale), src_3d.reshape(nb, n_in, n_in * n_in), t1)
        k_c(mat, mat, z_sel, 1.0, t1.reshape(nb, n_in, n_in * n_out), t2)
        k_c(mat, mat, z_sel, 1.0, t2.reshape(nb, n_in, n_out * n_out), t3)
        return t3.reshape(nb, n_out**3)

    leaf_idx = np.flatnonzero(isl == 1)
    int_idx = np.flatnonzero(isl == 0)
    all_int = int_idx.size == n0
    all_leaf = leaf_idx.size == n0
    int_contig = all_int and np.array_equal(
        slot - i0_l, np.arange(n0, dtype=np.int32)
    )
    leaf_contig = (
        all_leaf
        and lf_mats is not None
        and np.array_equal(slot, np.arange(n0, dtype=np.int32))
    )

    # Prepare hoisted source buffers once across all Z-frequency slabs
    src_int_buf: np.ndarray | None = None
    src_leaf_buf: np.ndarray | None = None
    src_leaf_pc_odd: np.ndarray | None = None
    if int_contig:
        src_int_buf = pc_lev
    elif int_idx.size > 0:
        rel_int = slot[int_idx] - i0_l
        if np.array_equal(rel_int, np.arange(int_idx.size, dtype=np.int32)):
            src_int_buf = pc_lev
        else:
            src_int_buf = np.ascontiguousarray(
                pc_lev[rel_int], dtype=np.float64
            )
    if leaf_contig:
        src_leaf_buf = f_2d
    elif leaf_idx.size > 0:
        f_sub = np.ascontiguousarray(f_2d[slot[leaf_idx]], dtype=np.float64)
        if lf_mats is not None:
            src_leaf_buf = f_sub
        else:
            src_leaf_pc_odd = _contract_3d(
                self._den2pc, f_sub, leaf_vol, q, p_ord
            )

    (xp, xps, xs, xss, xn, xns), (yp, yps, ys, yss, yn, yns), (
        zp,
        zps,
        zs,
        zss,
        zn,
        zns,
    ) = _get_split_topo(topo)
    k_sx = native_c_pareto_kernel(
        "dmk_pw_shift_x", "<f8", parallel=(n1 >= 4)
    )
    k_sy = native_c_pareto_kernel(
        "dmk_pw_shift_y", "<f8", parallel=(n2 >= 4)
    )
    k_sz = native_c_pareto_kernel(
        "dmk_pw_shift_z_mul", "<f8", parallel=(n0 >= 4)
    )

    # Stream over Z-frequency slabs so peak PW scratch stays <= ~16 MiB
    max_nb = max(n0, n1, n2, 1)
    bytes_per_kz = 32 * max_nb * n_pw * n_pw
    hz_chunk = max(1, min(nh, 4_000_000 // max(bytes_per_kz, 1)))
    int_b_chunk = max(4, 2_000_000 // max(1, p_ord**3 * 8))
    leaf_b_chunk = max(8, 1_000_000 // max(1, 16 * n_pw * n_pw))

    for kz0 in range(0, nh, hz_chunk):
        kz1 = min(nh, kz0 + hz_chunk)
        nh_s = kz1 - kz0
        cz_f = np.ascontiguousarray(c_f[kz0:kz1])
        sz_f = np.ascontiguousarray(s_f[kz0:kz1])
        cz_i = np.ascontiguousarray(c_i[:, kz0:kz1])
        sz_i = np.ascontiguousarray(s_i[:, kz0:kz1])
        if lf_mats is not None:
            lcz_f = np.ascontiguousarray(lf_mats[0][kz0:kz1])
            lsz_f = np.ascontiguousarray(lf_mats[1][kz0:kz1])
            lcz_i = np.ascontiguousarray(lf_mats[2][:, kz0:kz1])
            lsz_i = np.ascontiguousarray(lf_mats[3][:, kz0:kz1])
        else:
            lcz_f = lsz_f = lcz_i = lsz_i = cz_f

        # Stage 1: proxy / leaf -> PW slab
        if all_int:
            assert src_int_buf is not None
            pw0_r, pw0_i = _fwd_batch(
                src_int_buf, p_ord, cz_f, sz_f, c_f, s_f, nh_s, 1.0
            )
        elif all_leaf and lf_mats is not None:
            assert src_leaf_buf is not None
            pw0_r, pw0_i = _fwd_batch(
                src_leaf_buf,
                q,
                lcz_f,
                lsz_f,
                lf_mats[0],
                lf_mats[1],
                nh_s,
                leaf_vol,
            )
        else:
            pw0_r = np.empty((n0, n_pw, n_pw, nh_s), dtype=np.float64)
            pw0_i = np.empty((n0, n_pw, n_pw, nh_s), dtype=np.float64)
            if src_int_buf is not None:
                n_ii = int(int_idx.size)
                for c0 in range(0, n_ii, int_b_chunk):
                    c1 = min(n_ii, c0 + int_b_chunk)
                    r_i, i_i = _fwd_batch(
                        src_int_buf[c0:c1],
                        p_ord,
                        cz_f,
                        sz_f,
                        c_f,
                        s_f,
                        nh_s,
                        1.0,
                    )
                    pw0_r[int_idx[c0:c1]] = r_i
                    pw0_i[int_idx[c0:c1]] = i_i
                    del r_i, i_i
            if src_leaf_buf is not None and lf_mats is not None:
                n_li = int(leaf_idx.size)
                for c0 in range(0, n_li, leaf_b_chunk):
                    c1 = min(n_li, c0 + leaf_b_chunk)
                    r_l, i_l = _fwd_batch(
                        src_leaf_buf[c0:c1],
                        q,
                        lcz_f,
                        lsz_f,
                        lf_mats[0],
                        lf_mats[1],
                        nh_s,
                        leaf_vol,
                    )
                    pw0_r[leaf_idx[c0:c1]] = r_l
                    pw0_i[leaf_idx[c0:c1]] = i_l
                    del r_l, i_l
            elif src_leaf_pc_odd is not None:
                n_li = int(leaf_idx.size)
                for c0 in range(0, n_li, int_b_chunk):
                    c1 = min(n_li, c0 + int_b_chunk)
                    r_l, i_l = _fwd_batch(
                        src_leaf_pc_odd[c0:c1],
                        p_ord,
                        cz_f,
                        sz_f,
                        c_f,
                        s_f,
                        nh_s,
                        1.0,
                    )
                    pw0_r[leaf_idx[c0:c1]] = r_l
                    pw0_i[leaf_idx[c0:c1]] = i_l
                    del r_l, i_l

        # Stage 2: 3-stage colleague PW shifts + kft multiply (freeing stages)
        shr_s = np.ascontiguousarray(shr[kz0:kz1])
        shi_s = np.ascontiguousarray(shi[kz0:kz1])
        slab_shift_bytes = 32 * max_nb * n_pw * n_pw * nh_s
        if slab_shift_bytes > 16_000_000 and n_pw > 8:
            # Chunk Stage-2 shifts over kx and write loc in-place back into
            # pw0_r/pw0_i so pw0+pw1 never coexist at full n_pw width.
            bytes_per_kx = max(1, 32 * max_nb * n_pw * nh_s)
            kx_chunk = max(1, min(n_pw, 4_000_000 // bytes_per_kx))
            pw0_4r = pw0_r.reshape(n0, n_pw, n_pw, nh_s)
            pw0_4i = pw0_i.reshape(n0, n_pw, n_pw, nh_s)
            pw1_rc = np.empty((n1, kx_chunk, n_pw * nh_s), dtype=np.float64)
            pw1_ic = np.empty((n1, kx_chunk, n_pw * nh_s), dtype=np.float64)
            pw2_rc = np.empty((n2, kx_chunk, n_pw, nh_s), dtype=np.float64)
            pw2_ic = np.empty((n2, kx_chunk, n_pw, nh_s), dtype=np.float64)
            loc_rc = np.empty((n0, kx_chunk * n_pw, nh_s), dtype=np.float64)
            loc_ic = np.empty((n0, kx_chunk * n_pw, nh_s), dtype=np.float64)
            for kx0 in range(0, n_pw, kx_chunk):
                kx1 = min(n_pw, kx0 + kx_chunk)
                nkx = kx1 - kx0
                p0_rc = np.ascontiguousarray(
                    pw0_4r[:, kx0:kx1, :, :]
                ).reshape(n0, nkx, n_pw * nh_s)
                p0_ic = np.ascontiguousarray(
                    pw0_4i[:, kx0:kx1, :, :]
                ).reshape(n0, nkx, n_pw * nh_s)
                pw1_rv = pw1_rc[:, :nkx, :]
                pw1_iv = pw1_ic[:, :nkx, :]
                if nkx < kx_chunk:
                    pw1_rv = np.empty((n1, nkx, n_pw * nh_s), dtype=np.float64)
                    pw1_iv = np.empty((n1, nkx, n_pw * nh_s), dtype=np.float64)
                k_sx(
                    p0_rc.reshape(n0, 1, nkx, n_pw * nh_s),
                    p0_ic.reshape(n0, 1, nkx, n_pw * nh_s),
                    xp,
                    xps,
                    xs,
                    xss,
                    xn,
                    xns,
                    np.ascontiguousarray(sfr[kx0:kx1]),
                    np.ascontiguousarray(sfi[kx0:kx1]),
                    pw1_rv.reshape(n1, 1, nkx, n_pw * nh_s),
                    pw1_iv.reshape(n1, 1, nkx, n_pw * nh_s),
                )
                del p0_rc, p0_ic
                pw2_rv = pw2_rc[:, :nkx, :, :]
                pw2_iv = pw2_ic[:, :nkx, :, :]
                if nkx < kx_chunk:
                    pw2_rv = np.empty((n2, nkx, n_pw, nh_s), dtype=np.float64)
                    pw2_iv = np.empty((n2, nkx, n_pw, nh_s), dtype=np.float64)
                k_sy(
                    pw1_rv.reshape(n1, nkx, n_pw, nh_s),
                    pw1_iv.reshape(n1, nkx, n_pw, nh_s),
                    yp,
                    yps,
                    ys,
                    yss,
                    yn,
                    yns,
                    sfr,
                    sfi,
                    pw2_rv,
                    pw2_iv,
                )
                loc_rv = loc_rc[:, : nkx * n_pw, :]
                loc_iv = loc_ic[:, : nkx * n_pw, :]
                if nkx < kx_chunk:
                    loc_rv = np.empty(
                        (n0, nkx * n_pw, nh_s), dtype=np.float64
                    )
                    loc_iv = np.empty(
                        (n0, nkx * n_pw, nh_s), dtype=np.float64
                    )
                kft_c = np.ascontiguousarray(
                    kft[kx0:kx1, :, kz0:kz1]
                ).reshape(nkx * n_pw, nh_s)
                k_sz(
                    pw2_rv.reshape(n2, nkx * n_pw, 1, nh_s),
                    pw2_iv.reshape(n2, nkx * n_pw, 1, nh_s),
                    zp,
                    zps,
                    zs,
                    zss,
                    zn,
                    zns,
                    shr_s,
                    shi_s,
                    loc_rv.reshape(n0, nkx * n_pw, 1, nh_s),
                    loc_iv.reshape(n0, nkx * n_pw, 1, nh_s),
                    kft_c,
                )
                pw0_4r[:, kx0:kx1, :, :] = loc_rv.reshape(
                    n0, nkx, n_pw, nh_s
                )
                pw0_4i[:, kx0:kx1, :, :] = loc_iv.reshape(
                    n0, nkx, n_pw, nh_s
                )
            del pw1_rc, pw1_ic, pw2_rc, pw2_ic, loc_rc, loc_ic
            loc_r = pw0_4r.reshape(n0, n_pw * n_pw, nh_s)
            loc_i = pw0_4i.reshape(n0, n_pw * n_pw, nh_s)
            del pw0_r, pw0_i, pw0_4r, pw0_4i
        else:
            pw1_r = self._dmk_tmp("s_pw1r", (n1, n_pw, n_pw * nh_s))
            pw1_i = self._dmk_tmp("s_pw1i", (n1, n_pw, n_pw * nh_s))
            k_sx(
                pw0_r.reshape(n0, 1, n_pw, n_pw * nh_s),
                pw0_i.reshape(n0, 1, n_pw, n_pw * nh_s),
                xp,
                xps,
                xs,
                xss,
                xn,
                xns,
                sfr,
                sfi,
                pw1_r.reshape(n1, 1, n_pw, n_pw * nh_s),
                pw1_i.reshape(n1, 1, n_pw, n_pw * nh_s),
            )
            del pw0_r, pw0_i
            pw2_r = self._dmk_tmp("s_pw2r", (n2, n_pw, n_pw, nh_s))
            pw2_i = self._dmk_tmp("s_pw2i", (n2, n_pw, n_pw, nh_s))
            k_sy(
                pw1_r.reshape(n1, n_pw, n_pw, nh_s),
                pw1_i.reshape(n1, n_pw, n_pw, nh_s),
                yp,
                yps,
                ys,
                yss,
                yn,
                yns,
                sfr,
                sfi,
                pw2_r,
                pw2_i,
            )
            del pw1_r, pw1_i
            loc_r = self._dmk_tmp("s_locr", (n0, n_pw * n_pw, nh_s))
            loc_i = self._dmk_tmp("s_loci", (n0, n_pw * n_pw, nh_s))
            kft_s = np.ascontiguousarray(kft[:, :, kz0:kz1]).reshape(
                n_pw * n_pw, nh_s
            )
            k_sz(
                pw2_r.reshape(n2, n_pw * n_pw, 1, nh_s),
                pw2_i.reshape(n2, n_pw * n_pw, 1, nh_s),
                zp,
                zps,
                zs,
                zss,
                zn,
                zns,
                shr_s,
                shi_s,
                loc_r.reshape(n0, n_pw * n_pw, 1, nh_s),
                loc_i.reshape(n0, n_pw * n_pw, 1, nh_s),
                kft_s,
            )
            del pw2_r, pw2_i

        # Stage 3: PW slab -> proxy / leaf potential accumulation
        if int_contig:
            _bwd_batch(
                loc_r,
                loc_i,
                p_ord,
                cz_i,
                sz_i,
                c_i,
                s_i,
                nh_s,
                dst_3d=int_buf[i0_l : i0_l + n0],
                accumulate=True,
            )
        elif leaf_contig and lf_mats is not None:
            _bwd_batch(
                loc_r,
                loc_i,
                q,
                lcz_i,
                lsz_i,
                lf_mats[2],
                lf_mats[3],
                nh_s,
                dst_3d=out,
                accumulate=True,
            )
        else:
            if int_idx.size > 0:
                n_ii = int(int_idx.size)
                for c0 in range(0, n_ii, int_b_chunk):
                    c1 = min(n_ii, c0 + int_b_chunk)
                    sub_i = int_idx[c0:c1]
                    lr_i = np.ascontiguousarray(loc_r[sub_i], dtype=np.float64)
                    li_i = np.ascontiguousarray(loc_i[sub_i], dtype=np.float64)
                    pp_i = _bwd_batch(
                        lr_i,
                        li_i,
                        p_ord,
                        cz_i,
                        sz_i,
                        c_i,
                        s_i,
                        nh_s,
                        accumulate=False,
                    )
                    int_buf[slot[sub_i]] += pp_i
                    del lr_i, li_i, pp_i
            if leaf_idx.size > 0:
                n_li = int(leaf_idx.size)
                for c0 in range(0, n_li, leaf_b_chunk):
                    c1 = min(n_li, c0 + leaf_b_chunk)
                    sub_l = leaf_idx[c0:c1]
                    lr_l = np.ascontiguousarray(loc_r[sub_l], dtype=np.float64)
                    li_l = np.ascontiguousarray(loc_i[sub_l], dtype=np.float64)
                    if lf_mats is not None:
                        u_l = _bwd_batch(
                            lr_l,
                            li_l,
                            q,
                            lcz_i,
                            lsz_i,
                            lf_mats[2],
                            lf_mats[3],
                            nh_s,
                            accumulate=False,
                        )
                    else:
                        pp_l = _bwd_batch(
                            lr_l,
                            li_l,
                            p_ord,
                            cz_i,
                            sz_i,
                            c_i,
                            s_i,
                            nh_s,
                            accumulate=False,
                        )
                        u_l = _contract_3d(self._pc2pot, pp_l, 1.0, p_ord, q)
                    out[slot[sub_l]] += u_l
                    del lr_l, li_l, u_l
        del loc_r, loc_i
