# SPDX-License-Identifier: MIT
"""O(p^3) cyclic 8 -> 4 -> 2 -> 1 axial-collapse M2M/L2L operators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import sph_harm_y

from volumential.fmm.taylor_m2l.rsr_m2m._so3_basis import (
    _SHIFT_RADII,
    _SHIFT_RADII_ORDER4,
    AXIAL_OCTANT_SHIFT,
    SO3BasisSpec,
    _build_so3_basis_cached,
    _eval_basis_radial,
    _quantize_param,
)
from volumential.fmm.taylor_m2l.rsr_m2m._wigner import _build_so3_axis_swaps_cached


@dataclass(frozen=True)
class RSROperators:
    """Compact :math:`O(p^3)` Cyclic Axial-Collapse (``C · T_z``) M2M & L2L
    tables for one parent/child level transition (uniform or rectangular
    ``order_child -> order_parent``).

    Factors the 3D octant shift into three commuting 1D axial :math:`z`-shifts
    (:math:`T_1, T_2, T_3`, each :math:`m`-block-diagonal with exact even/odd
    :math:`z`-parity halving) interleaved with the single strictly orthogonal
    cyclic coordinate rotation :math:`W = W_{z\\to x}: (x, y, z) \\mapsto
    (y, z, x)` (exact :math:`B_3` 4-sector quarter-blocking,
    :math:`\\sum_{\\ell=0}^p (\\ell^2 + \\ell + 1) \\approx \\tfrac{1}{3} p^3`
    nonzeros).

    Total arithmetic cost for homogeneous PDEs (Laplace, Biharmonic):
    :math:`4.67 p^3` mul-adds per parent for BOTH M2M (``8 -> 4 -> 2 -> 1``)
    and exact-transpose L2L (``1 -> 2 -> 4 -> 8``), using only 4 intermediate
    vectors per parent.
    """

    basis_parent: SO3BasisSpec
    basis_child: SO3BasisSpec
    basis_mid: SO3BasisSpec
    order_mid: int
    pad_mid: int
    # Exact B_3 4-sector quarter-blocked cyclic rotation W = W_z2x and W^T:
    # - wm_t (M2M on mid), wm (L2L on mid)
    # - wp_t (M2M on parent), wp (L2L on parent)
    wm_offs: np.ndarray
    wm_cols: np.ndarray
    wm_vals: np.ndarray
    wm_t_offs: np.ndarray
    wm_t_cols: np.ndarray
    wm_t_vals: np.ndarray
    wp_offs: np.ndarray
    wp_cols: np.ndarray
    wp_vals: np.ndarray
    wp_t_offs: np.ndarray
    wp_t_cols: np.ndarray
    wp_t_vals: np.ndarray
    # Axial z-shifts T_1 (+1/4, scale 1/2: ch->mid), T_2 (+1/4, scale 1: mid->mid),
    # T_3 (+1/4, scale 1: mid->par) in CSR format for M2M and split even/odd
    # z-parity CSR format for exact-transpose L2L.
    t1_m2m_offs: np.ndarray
    t1_m2m_cols: np.ndarray
    t1_m2m_vals: np.ndarray
    t1_l2l_ev_offs: np.ndarray
    t1_l2l_ev_cols: np.ndarray
    t1_l2l_ev_vals: np.ndarray
    t1_l2l_od_offs: np.ndarray
    t1_l2l_od_cols: np.ndarray
    t1_l2l_od_vals: np.ndarray
    t2_m2m_offs: np.ndarray
    t2_m2m_cols: np.ndarray
    t2_m2m_vals: np.ndarray
    t2_l2l_ev_offs: np.ndarray
    t2_l2l_ev_cols: np.ndarray
    t2_l2l_ev_vals: np.ndarray
    t2_l2l_od_offs: np.ndarray
    t2_l2l_od_cols: np.ndarray
    t2_l2l_od_vals: np.ndarray
    t3_m2m_offs: np.ndarray
    t3_m2m_cols: np.ndarray
    t3_m2m_vals: np.ndarray
    t3_l2l_ev_offs: np.ndarray
    t3_l2l_ev_cols: np.ndarray
    t3_l2l_ev_vals: np.ndarray
    t3_l2l_od_offs: np.ndarray
    t3_l2l_od_cols: np.ndarray
    t3_l2l_od_vals: np.ndarray
    # O(p^2) z-parity sign tables: sz = (-1)^(ell - m), pz = (ell - m) & 1
    ch_sz: np.ndarray
    mid_sz: np.ndarray
    mid_pz: np.ndarray
    par_pz: np.ndarray
    # Raw axial z-shift blocks by m = 0..min(p_mid, p_ch) (for introspection/tests)
    z_blocks_by_m: tuple[np.ndarray, ...]
    # Dense W_z2x blocks by ell (cached for GPU folded table construction)
    w_mid_blocks_by_l: tuple[np.ndarray, ...]
    t1_blocks_by_m: tuple[np.ndarray, ...]
    t2_blocks_by_m: tuple[np.ndarray, ...]
    t3_blocks_by_m: tuple[np.ndarray, ...]

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all unique :math:`O(p^3)` cyclic RSR tables in FP64.

        Counts the minimal unique stored tables (``wm``, ``t1``, ``t2``, plus
        ``wp`` and ``t3`` when ``basis_mid != basis_parent``, and the
        :math:`O(p^2)` :math:`z`-parity arrays).
        """
        total = (
            self.wm_vals.nbytes
            + self.t1_m2m_vals.nbytes
            + self.t2_m2m_vals.nbytes
            + self.ch_sz.nbytes
            + self.mid_sz.nbytes
            + self.mid_pz.nbytes
            + self.par_pz.nbytes
        )
        if self.basis_mid.order != self.basis_parent.order:
            total += self.wp_vals.nbytes + self.t3_m2m_vals.nbytes
        return int(total)


def _pack_block_diag_csr(
    n_rows: int, blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a list of ``(row_ids, col_ids, mat)`` dense blocks into CSR arrays
    ``(offsets, cols, vals)`` sorted by row index ``0..n_rows - 1``.
    """
    row_cols: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(n_rows)]
    row_vals: list[np.ndarray] = [
        np.empty(0, dtype=np.float64) for _ in range(n_rows)
    ]
    for r_ids, c_ids, mat in blocks:
        c_arr = np.asarray(c_ids, dtype=np.int32)
        for i_r, r_idx in enumerate(r_ids):
            row_cols[int(r_idx)] = c_arr
            row_vals[int(r_idx)] = np.ascontiguousarray(
                mat[i_r, :], dtype=np.float64
            )
    offs = np.zeros(n_rows + 1, dtype=np.int32)
    for r in range(n_rows):
        offs[r + 1] = offs[r] + int(row_cols[r].size)
    cols = (
        np.ascontiguousarray(np.concatenate(row_cols), dtype=np.int32)
        if offs[-1] > 0
        else np.zeros(0, dtype=np.int32)
    )
    vals = (
        np.ascontiguousarray(np.concatenate(row_vals), dtype=np.float64)
        if offs[-1] > 0
        else np.zeros(0, dtype=np.float64)
    )
    for arr in (offs, cols, vals):
        arr.setflags(write=False)
    return offs, cols, vals


def _build_cyclic_w_csr_pair(
    basis: SO3BasisSpec,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, ...],
]:
    """Build exact :math:`B_3` 4-sector quarter-blocked CSR tables for the
    cyclic coordinate rotation ``(W_z2x, W_z2x^T)`` on *basis*.

    For each angular momentum :math:`\\ell`, the :math:`2\\ell + 1` modes split
    into 4 disjoint :math:`B_3` reflection-parity sectors mapped bijectively by
    ``(px, py, pz) -> (py, pz, px)``, yielding exactly
    :math:`\\sum_{\\ell=0}^p (\\ell^2 + \\ell + 1) \\approx \\tfrac{1}{3} p^3`
    nonzeros per branch.
    """
    _, w_z2x, _, _ = _build_so3_axis_swaps_cached(basis.order, basis.pde_order)
    pars = basis.parities
    blocks_fwd: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    blocks_tr: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    dense_by_l: list[np.ndarray] = []

    def _add_branch(base_off: int, max_l: int, record_dense: bool) -> None:
        for ell in range(max_l + 1):
            s0 = base_off + ell * ell
            sz = 2 * ell + 1
            blk = w_z2x[s0 : s0 + sz, s0 : s0 + sz]
            p_blk = pars[s0 : s0 + sz]
            clean_blk = np.zeros((sz, sz), dtype=np.float64)
            for p_in in range(8):
                c_loc = np.where(p_blk == p_in)[0]
                if c_loc.size == 0:
                    continue
                p_out = (
                    ((p_in >> 1) & 1) | (((p_in >> 2) & 1) << 1) | ((p_in & 1) << 2)
                )
                r_loc = np.where(p_blk == p_out)[0]
                sub = np.ascontiguousarray(
                    blk[np.ix_(r_loc, c_loc)], dtype=np.float64
                )
                clean_blk[np.ix_(r_loc, c_loc)] = sub
                r_ids = (s0 + r_loc).astype(np.int32)
                c_ids = (s0 + c_loc).astype(np.int32)
                blocks_fwd.append((r_ids, c_ids, sub))
                blocks_tr.append((c_ids, r_ids, np.ascontiguousarray(sub.T)))
            if record_dense:
                clean_blk.setflags(write=False)
                dense_by_l.append(clean_blk)

    _add_branch(0, basis.order, True)
    if basis.pde_order == 4 and basis.order >= 2:
        _add_branch((basis.order + 1) ** 2, basis.order - 2, False)

    return (
        _pack_block_diag_csr(basis.n_modes, blocks_fwd),
        _pack_block_diag_csr(basis.n_modes, blocks_tr),
        tuple(dense_by_l),
    )


def _p_tilde_table(max_l: int, m: int, t_arr: np.ndarray) -> np.ndarray:
    """Evaluate normalized associated Legendre ``sqrt(2*pi) * Re(Y_l^m(theta, 0))``
    for ``l = m..max_l`` at ``t = cos(theta)``.
    """
    th = np.arccos(np.clip(t_arr, -1.0, 1.0))
    z_ph = np.zeros_like(th)
    s2p = math.sqrt(2.0 * math.pi)
    out = np.empty((max_l - m + 1, t_arr.size), dtype=np.float64)
    for i, ell in enumerate(range(m, max_l + 1)):
        out[i] = s2p * sph_harm_y(ell, m, th, z_ph).real
    return out


def _mode_indices_for_m_cs(basis: SO3BasisSpec, m: int, cs: int) -> list[int]:
    """Return all mode indices in *basis* with azimuthal ``(m, cs)``."""
    out: list[int] = []
    # Branch 0
    for ell in range(m, basis.order + 1):
        out.append(ell * ell + (0 if m == 0 else (2 * m - 1 + cs)))
    # Branch 1 (4th-order)
    if basis.pde_order == 4 and basis.order >= 2:
        b1_off = (basis.order + 1) ** 2
        for ell in range(m, basis.order - 1):
            out.append(b1_off + ell * ell + (0 if m == 0 else (2 * m - 1 + cs)))
    return out


def _compute_axial_z_shift_block_for_m(
    basis_out: SO3BasisSpec,
    basis_in: SO3BasisSpec,
    m: int,
    *,
    r_scale: float,
    z_shift: float,
) -> np.ndarray:
    """Compute exact axial :math:`z`-shift M2M matrix ``T_m(r_scale, z_shift)``
    of shape ``(n_out_m, n_in_m)`` (transpose of L2L) via 1D Gauss--Legendre
    projection on two concentric spheres.
    """
    p_o = basis_out.order
    p_i = basis_in.order
    q_th = max(p_o, p_i) + 12
    t_gl, w_gl = leggauss(q_th)

    in_specs: list[tuple[int, int]] = [(ell, 0) for ell in range(m, p_i + 1)]
    if basis_in.pde_order == 4 and p_i >= 2:
        in_specs.extend((ell, 1) for ell in range(m, p_i - 1))

    out_specs: list[tuple[int, int]] = [(ell, 0) for ell in range(m, p_o + 1)]
    if basis_out.pde_order == 4 and p_o >= 2:
        out_specs.extend((ell, 1) for ell in range(m, p_o - 1))

    n_in_m = len(in_specs)
    n_out_m = len(out_specs)
    if n_in_m == 0 or n_out_m == 0:
        return np.zeros((n_out_m, n_in_m), dtype=np.float64)

    radii = _SHIFT_RADII_ORDER4 if basis_in.pde_order == 4 else _SHIFT_RADII
    pt_i = _p_tilde_table(p_i, m, t_gl)
    r_arr_2 = np.array(radii, dtype=np.float64)

    rhs = np.zeros((n_in_m, n_out_m), dtype=np.float64)
    for rad in radii:
        r_i_vec = np.array([rad], dtype=np.float64)
        rho_i = rad * np.sqrt(np.maximum(1.0 - t_gl * t_gl, 0.0))
        z_i = rad * t_gl
        rho_o = r_scale * rho_i
        z_o = r_scale * z_i + z_shift
        r_o = np.sqrt(rho_o * rho_o + z_o * z_o)
        t_o = z_o / np.maximum(r_o, 1e-300)
        pt_o = _p_tilde_table(p_o, m, t_o)

        vi = np.empty((n_in_m, t_gl.size), dtype=np.float64)
        for ii, (ell_i, br_i) in enumerate(in_specs):
            rv_i = float(_eval_basis_radial(basis_in, ell_i, br_i, r_i_vec)[0])
            vi[ii] = rv_i * pt_i[ell_i - m]

        vo = np.empty((n_out_m, t_gl.size), dtype=np.float64)
        for io, (ell_o, br_o) in enumerate(out_specs):
            rv_o = _eval_basis_radial(basis_out, ell_o, br_o, r_o)
            vo[io] = rv_o * pt_o[ell_o - m]

        rhs += (vi * w_gl[None, :]) @ vo.T

    z_l2l = np.empty_like(rhs)
    if basis_in.pde_order == 2:
        for ii, (ell_i, _) in enumerate(in_specs):
            rv = _eval_basis_radial(basis_in, ell_i, 0, r_arr_2)
            denom = float(np.dot(rv, rv))
            z_l2l[ii, :] = rhs[ii, :] / max(denom, 1e-300)
    else:
        n_b0 = p_i - m + 1
        for ii in range(n_b0):
            ell_i = m + ii
            rv0 = _eval_basis_radial(basis_in, ell_i, 0, r_arr_2)
            if ell_i <= p_i - 2:
                i_b1 = n_b0 + (ell_i - m)
                rv1 = _eval_basis_radial(basis_in, ell_i, 1, r_arr_2)
                g2 = np.array(
                    [
                        [float(np.dot(rv0, rv0)), float(np.dot(rv0, rv1))],
                        [float(np.dot(rv1, rv0)), float(np.dot(rv1, rv1))],
                    ],
                    dtype=np.float64,
                )
                sol = np.linalg.solve(g2, np.vstack([rhs[ii], rhs[i_b1]]))
                z_l2l[ii, :] = sol[0]
                z_l2l[i_b1, :] = sol[1]
            else:
                denom = float(np.dot(rv0, rv0))
                z_l2l[ii, :] = rhs[ii, :] / max(denom, 1e-300)

    # Zero sub-roundoff strictly lower entries for homogeneous Laplace / Biharmonic
    if basis_in.kind == "laplace":
        for ii, (ell_i, _) in enumerate(in_specs):
            for io, (ell_o, _) in enumerate(out_specs):
                if ell_i > ell_o:
                    z_l2l[ii, io] = 0.0
    elif basis_in.kind == "biharmonic":
        for ii, (ell_i, br_i) in enumerate(in_specs):
            deg_i = ell_i + 2 * br_i
            for io, (ell_o, br_o) in enumerate(out_specs):
                deg_o = ell_o + 2 * br_o
                if deg_i > deg_o or (br_i == 1 and br_o == 0):
                    z_l2l[ii, io] = 0.0

    z_m2m = np.ascontiguousarray(z_l2l.T, dtype=np.float64)
    z_m2m.setflags(write=False)
    return z_m2m


def _pack_axial_shift_csr_triple(
    basis_out: SO3BasisSpec,
    basis_in: SO3BasisSpec,
    *,
    r_scale: float,
    z_shift: float,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, ...],
]:
    """Build ``(m2m_csr, l2l_ev_csr, l2l_od_csr, blocks_by_m)`` for an axial
    :math:`z`-shift ``basis_in -> basis_out``.

    For Laplace, only nonzero upper-triangular entries (``ell_in <= ell_out``)
    are packed, achieving exact :math:`\\tfrac{1}{3} p^3` nonzeros per shift!
    """
    m_max = min(basis_out.order, basis_in.order)
    blocks_by_m: list[np.ndarray] = []
    m2m_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    l2l_ev_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    l2l_od_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    out_pz = (basis_out.parities >> 2) & 1
    is_lap = basis_in.kind == "laplace"

    for m in range(m_max + 1):
        zm = _compute_axial_z_shift_block_for_m(
            basis_out, basis_in, m, r_scale=r_scale, z_shift=z_shift
        )
        blocks_by_m.append(zm)
        cs_list = (0,) if m == 0 else (0, 1)
        for cs in cs_list:
            out_ids = np.array(
                _mode_indices_for_m_cs(basis_out, m, cs), dtype=np.int32
            )
            in_ids = np.array(
                _mode_indices_for_m_cs(basis_in, m, cs), dtype=np.int32
            )
            if is_lap:
                # Pack triangular rows ell_in <= ell_out to cut nonzeros in half!
                for io, r_id in enumerate(out_ids):
                    ell_o = m + io
                    n_c = min(ell_o - m + 1, in_ids.size)
                    if n_c > 0:
                        m2m_blocks.append(
                            (
                                np.array([r_id], dtype=np.int32),
                                in_ids[:n_c],
                                zm[io : io + 1, :n_c],
                            )
                        )
                ev_mask = out_pz[out_ids] == 0
                od_mask = ~ev_mask
                for ii, c_id in enumerate(in_ids):
                    ell_i = m + ii
                    ge_mask = basis_out.mode_ell[out_ids] >= ell_i
                    ev_sel = ev_mask & ge_mask
                    od_sel = od_mask & ge_mask
                    if np.any(ev_sel):
                        l2l_ev_blocks.append(
                            (
                                np.array([c_id], dtype=np.int32),
                                out_ids[ev_sel],
                                np.ascontiguousarray(zm[ev_sel, ii : ii + 1].T),
                            )
                        )
                    if np.any(od_sel):
                        l2l_od_blocks.append(
                            (
                                np.array([c_id], dtype=np.int32),
                                out_ids[od_sel],
                                np.ascontiguousarray(zm[od_sel, ii : ii + 1].T),
                            )
                        )
            else:
                m2m_blocks.append((out_ids, in_ids, zm))
                ev_mask = out_pz[out_ids] == 0
                od_mask = ~ev_mask
                if np.any(ev_mask):
                    l2l_ev_blocks.append(
                        (
                            in_ids,
                            out_ids[ev_mask],
                            np.ascontiguousarray(zm[ev_mask, :].T),
                        )
                    )
                if np.any(od_mask):
                    l2l_od_blocks.append(
                        (
                            in_ids,
                            out_ids[od_mask],
                            np.ascontiguousarray(zm[od_mask, :].T),
                        )
                    )

    return (
        _pack_block_diag_csr(basis_out.n_modes, m2m_blocks),
        _pack_block_diag_csr(basis_in.n_modes, l2l_ev_blocks),
        _pack_block_diag_csr(basis_in.n_modes, l2l_od_blocks),
        tuple(blocks_by_m),
    )


def _cyclic_mid_padding(kind: str, param_parent: float) -> int:
    """Return intermediate order padding ``pad >= 0`` for cyclic ``C · T_z``.

    Homogeneous PDEs (``laplace``, ``biharmonic``) preserve polynomial degree
    under axial shifts so ``pad = 0`` is exact to machine precision.
    Non-homogeneous PDEs (``yukawa``, ``helmholtz``, ``modified_biharmonic``)
    pad the intermediate cyclic order slightly so sequential axial-shift
    truncation stays below target FMM accuracy even at large ``kH``.
    """
    if kind in ("laplace", "biharmonic") or abs(param_parent) <= 1e-14:
        return 0
    return min(8, max(4, math.ceil(0.5 * abs(param_parent))))


@lru_cache(maxsize=128)
def _build_rsr_m2m_ops_cached(
    order_parent: int,
    order_child: int,
    kind: str,
    param_child_key: float,
) -> RSROperators:
    """Build and cache cyclic :class:`RSROperators` for
    ``order_child -> order_parent``."""
    param_par = _quantize_param(2.0 * param_child_key)
    pad = _cyclic_mid_padding(kind, param_par)
    order_mid = max(int(order_parent), int(order_child)) + pad

    bas_ch = _build_so3_basis_cached(order_child, kind, param_child_key)
    bas_par = _build_so3_basis_cached(order_parent, kind, param_par)
    bas_mid = (
        bas_par
        if order_mid == order_parent
        else _build_so3_basis_cached(order_mid, kind, param_par)
    )

    (
        (wm_offs, wm_cols, wm_vals),
        (wm_t_offs, wm_t_cols, wm_t_vals),
        w_mid_blocks_by_l,
    ) = _build_cyclic_w_csr_pair(bas_mid)
    if bas_mid.order == bas_par.order and bas_mid.pde_order == bas_par.pde_order:
        wp_offs, wp_cols, wp_vals = wm_offs, wm_cols, wm_vals
        wp_t_offs, wp_t_cols, wp_t_vals = wm_t_offs, wm_t_cols, wm_t_vals
    else:
        (
            (wp_offs, wp_cols, wp_vals),
            (wp_t_offs, wp_t_cols, wp_t_vals),
            _,
        ) = _build_cyclic_w_csr_pair(bas_par)

    (
        (t1_m2m_offs, t1_m2m_cols, t1_m2m_vals),
        (t1_l2l_ev_offs, t1_l2l_ev_cols, t1_l2l_ev_vals),
        (t1_l2l_od_offs, t1_l2l_od_cols, t1_l2l_od_vals),
        t1_blocks_by_m,
    ) = _pack_axial_shift_csr_triple(
        bas_mid, bas_ch, r_scale=0.5, z_shift=AXIAL_OCTANT_SHIFT
    )
    (
        (t2_m2m_offs, t2_m2m_cols, t2_m2m_vals),
        (t2_l2l_ev_offs, t2_l2l_ev_cols, t2_l2l_ev_vals),
        (t2_l2l_od_offs, t2_l2l_od_cols, t2_l2l_od_vals),
        t2_blocks_by_m,
    ) = _pack_axial_shift_csr_triple(
        bas_mid, bas_mid, r_scale=1.0, z_shift=AXIAL_OCTANT_SHIFT
    )
    if bas_mid.order == bas_par.order and bas_mid.pde_order == bas_par.pde_order:
        t3_m2m_offs, t3_m2m_cols, t3_m2m_vals = (
            t2_m2m_offs,
            t2_m2m_cols,
            t2_m2m_vals,
        )
        t3_l2l_ev_offs, t3_l2l_ev_cols, t3_l2l_ev_vals = (
            t2_l2l_ev_offs,
            t2_l2l_ev_cols,
            t2_l2l_ev_vals,
        )
        t3_l2l_od_offs, t3_l2l_od_cols, t3_l2l_od_vals = (
            t2_l2l_od_offs,
            t2_l2l_od_cols,
            t2_l2l_od_vals,
        )
        t3_blocks_by_m = t2_blocks_by_m
    else:
        (
            (t3_m2m_offs, t3_m2m_cols, t3_m2m_vals),
            (t3_l2l_ev_offs, t3_l2l_ev_cols, t3_l2l_ev_vals),
            (t3_l2l_od_offs, t3_l2l_od_cols, t3_l2l_od_vals),
            t3_blocks_by_m,
        ) = _pack_axial_shift_csr_triple(
            bas_par, bas_mid, r_scale=1.0, z_shift=AXIAL_OCTANT_SHIFT
        )

    ch_pz = ((bas_ch.parities >> 2) & 1).astype(np.int32)
    mid_pz = ((bas_mid.parities >> 2) & 1).astype(np.int32)
    par_pz = ((bas_par.parities >> 2) & 1).astype(np.int32)
    ch_sz = np.where(ch_pz != 0, -1.0, 1.0).astype(np.float64)
    mid_sz = np.where(mid_pz != 0, -1.0, 1.0).astype(np.float64)
    for arr in (ch_sz, mid_sz, mid_pz, par_pz):
        arr.setflags(write=False)

    return RSROperators(
        basis_parent=bas_par,
        basis_child=bas_ch,
        basis_mid=bas_mid,
        order_mid=order_mid,
        pad_mid=pad,
        wm_offs=wm_offs,
        wm_cols=wm_cols,
        wm_vals=wm_vals,
        wm_t_offs=wm_t_offs,
        wm_t_cols=wm_t_cols,
        wm_t_vals=wm_t_vals,
        wp_offs=wp_offs,
        wp_cols=wp_cols,
        wp_vals=wp_vals,
        wp_t_offs=wp_t_offs,
        wp_t_cols=wp_t_cols,
        wp_t_vals=wp_t_vals,
        t1_m2m_offs=t1_m2m_offs,
        t1_m2m_cols=t1_m2m_cols,
        t1_m2m_vals=t1_m2m_vals,
        t1_l2l_ev_offs=t1_l2l_ev_offs,
        t1_l2l_ev_cols=t1_l2l_ev_cols,
        t1_l2l_ev_vals=t1_l2l_ev_vals,
        t1_l2l_od_offs=t1_l2l_od_offs,
        t1_l2l_od_cols=t1_l2l_od_cols,
        t1_l2l_od_vals=t1_l2l_od_vals,
        t2_m2m_offs=t2_m2m_offs,
        t2_m2m_cols=t2_m2m_cols,
        t2_m2m_vals=t2_m2m_vals,
        t2_l2l_ev_offs=t2_l2l_ev_offs,
        t2_l2l_ev_cols=t2_l2l_ev_cols,
        t2_l2l_ev_vals=t2_l2l_ev_vals,
        t2_l2l_od_offs=t2_l2l_od_offs,
        t2_l2l_od_cols=t2_l2l_od_cols,
        t2_l2l_od_vals=t2_l2l_od_vals,
        t3_m2m_offs=t3_m2m_offs,
        t3_m2m_cols=t3_m2m_cols,
        t3_m2m_vals=t3_m2m_vals,
        t3_l2l_ev_offs=t3_l2l_ev_offs,
        t3_l2l_ev_cols=t3_l2l_ev_cols,
        t3_l2l_ev_vals=t3_l2l_ev_vals,
        t3_l2l_od_offs=t3_l2l_od_offs,
        t3_l2l_od_cols=t3_l2l_od_cols,
        t3_l2l_od_vals=t3_l2l_od_vals,
        ch_sz=ch_sz,
        mid_sz=mid_sz,
        mid_pz=mid_pz,
        par_pz=par_pz,
        z_blocks_by_m=t1_blocks_by_m,
        w_mid_blocks_by_l=w_mid_blocks_by_l,
        t1_blocks_by_m=t1_blocks_by_m,
        t2_blocks_by_m=t2_blocks_by_m,
        t3_blocks_by_m=t3_blocks_by_m,
    )


def build_rsr_m2m_operators(
    order_parent: int,
    order_child: int | None = None,
    *,
    kind: str = "laplace",
    param_child: float = 0.0,
) -> RSROperators:
    """Return cached :math:`O(p^3)` cyclic :class:`RSROperators` for one level
    transition."""
    pp = int(order_parent)
    pc = pp if order_child is None else int(order_child)
    return _build_rsr_m2m_ops_cached(
        pp, pc, str(kind).strip().lower(), _quantize_param(param_child)
    )


def _apply_csr_dense(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Apply CSR operator to vector/matrix *x* along axis 0 (NumPy reference)."""
    n_out = int(offs.size) - 1
    out = np.zeros((n_out, *x.shape[1:]), dtype=x.dtype)
    for r in range(n_out):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            out[r] = np.tensordot(vals[s0:s1], x[cols[s0:s1]], axes=(0, 0))
    return out


def build_rsr_dense_octant_m2m(ops: RSROperators) -> np.ndarray:
    """Materialize the exact dense canonical ``(+, +, +)`` orthant M2M matrix
    :math:`T_0 = W_p^T T_3 W_m^T T_2 W_m^T T_1` of shape
    ``(n_modes_parent, n_modes_child)`` matching *ops* to machine precision.
    """
    n_mc = ops.basis_child.n_modes
    eye_c = np.eye(n_mc, dtype=np.float64)
    y1 = _apply_csr_dense(ops.t1_m2m_offs, ops.t1_m2m_cols, ops.t1_m2m_vals, eye_c)
    w1 = _apply_csr_dense(ops.wm_t_offs, ops.wm_t_cols, ops.wm_t_vals, y1)
    y2 = _apply_csr_dense(ops.t2_m2m_offs, ops.t2_m2m_cols, ops.t2_m2m_vals, w1)
    w2 = _apply_csr_dense(ops.wm_t_offs, ops.wm_t_cols, ops.wm_t_vals, y2)
    y3 = _apply_csr_dense(ops.t3_m2m_offs, ops.t3_m2m_cols, ops.t3_m2m_vals, w2)
    t0 = _apply_csr_dense(ops.wp_t_offs, ops.wp_t_cols, ops.wp_t_vals, y3)
    return np.ascontiguousarray(t0, dtype=np.float64)


def _apply_axial_eo_batch(
    offs: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    row_pz: np.ndarray,
    sz_in: np.ndarray,
    u_pos: np.ndarray,
    u_neg: np.ndarray,
) -> np.ndarray:
    """Apply ``T(+1/4) u_pos + T(-1/4) u_neg`` over a batch ``(n_par, n_in)``."""
    e = u_pos + u_neg * sz_in[None, :]
    o = u_pos - u_neg * sz_in[None, :]
    n_out = int(offs.size) - 1
    out = np.zeros((u_pos.shape[0], n_out), dtype=u_pos.dtype)
    for r in range(n_out):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            src = e if int(row_pz[r]) == 0 else o
            out[:, r] = src[:, cols[s0:s1]] @ vals[s0:s1]
    return out


def _apply_csr_batch(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Apply CSR operator to a batch ``(n_par, n_in)``."""
    n_out = int(offs.size) - 1
    out = np.zeros((x.shape[0], n_out), dtype=x.dtype)
    for r in range(n_out):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            out[:, r] = x[:, cols[s0:s1]] @ vals[s0:s1]
    return out


def _apply_axial_tr_eo_batch(
    ev_offs: np.ndarray,
    ev_cols: np.ndarray,
    ev_vals: np.ndarray,
    od_offs: np.ndarray,
    od_cols: np.ndarray,
    od_vals: np.ndarray,
    sz_in: np.ndarray,
    v_out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply adjoint ``(T(+1/4)^T v_out, T(-1/4)^T v_out)`` over a batch."""
    ye = _apply_csr_batch(ev_offs, ev_cols, ev_vals, v_out)
    yo = _apply_csr_batch(od_offs, od_cols, od_vals, v_out)
    return ye + yo, (ye - yo) * sz_in[None, :]


def apply_rsr_m2m_numpy(
    ops: RSROperators,
    mp_child: np.ndarray,
    child_ids: np.ndarray,
    child_valid: np.ndarray,
    parent_local_ids: np.ndarray,
    mp_parent: np.ndarray,
) -> None:
    """Reference NumPy execution of cyclic ``8 -> 4 -> 2 -> 1``
    :math:`O(p^3)` ``C · T_z`` RSR M2M (accumulating into *mp_parent*).
    """
    n_par = int(child_ids.shape[0])
    if n_par == 0:
        return
    u_x: list[np.ndarray] = []
    for sx in (0, 1):
        u_y: list[np.ndarray] = []
        for sy in (0, 1):
            oc_p = sx | (sy << 1)
            oc_n = oc_p | 4
            m_pos = mp_child[child_ids[:, oc_p]] * child_valid[:, oc_p : oc_p + 1]
            m_neg = mp_child[child_ids[:, oc_n]] * child_valid[:, oc_n : oc_n + 1]
            tz1 = _apply_axial_eo_batch(
                ops.t1_m2m_offs,
                ops.t1_m2m_cols,
                ops.t1_m2m_vals,
                ops.mid_pz,
                ops.ch_sz,
                m_pos,
                m_neg,
            )
            u_y.append(
                _apply_csr_batch(ops.wm_t_offs, ops.wm_t_cols, ops.wm_t_vals, tz1)
            )
        tz2 = _apply_axial_eo_batch(
            ops.t2_m2m_offs,
            ops.t2_m2m_cols,
            ops.t2_m2m_vals,
            ops.mid_pz,
            ops.mid_sz,
            u_y[0],
            u_y[1],
        )
        u_x.append(
            _apply_csr_batch(ops.wm_t_offs, ops.wm_t_cols, ops.wm_t_vals, tz2)
        )
    tz3 = _apply_axial_eo_batch(
        ops.t3_m2m_offs,
        ops.t3_m2m_cols,
        ops.t3_m2m_vals,
        ops.par_pz,
        ops.mid_sz,
        u_x[0],
        u_x[1],
    )
    acc = _apply_csr_batch(ops.wp_t_offs, ops.wp_t_cols, ops.wp_t_vals, tz3)
    mp_parent[parent_local_ids] += acc


def apply_rsr_l2l_numpy(
    ops: RSROperators,
    loc_parent: np.ndarray,
    parent_local_ids: np.ndarray,
    active_child_parent: np.ndarray,
    active_child_oct: np.ndarray,
    active_child_dst: np.ndarray,
    loc_child: np.ndarray,
) -> None:
    """Reference NumPy execution of exact-transpose cyclic ``1 -> 2 -> 4 -> 8``
    :math:`O(p^3)` ``C · T_z`` RSR L2L (accumulating into *loc_child*).
    """
    n_par = int(parent_local_ids.size)
    if n_par == 0 or active_child_dst.size == 0:
        return
    lp = loc_parent[parent_local_ids]
    v0 = _apply_csr_batch(ops.wp_offs, ops.wp_cols, ops.wp_vals, lp)
    vx_pos, vx_neg = _apply_axial_tr_eo_batch(
        ops.t3_l2l_ev_offs,
        ops.t3_l2l_ev_cols,
        ops.t3_l2l_ev_vals,
        ops.t3_l2l_od_offs,
        ops.t3_l2l_od_cols,
        ops.t3_l2l_od_vals,
        ops.mid_sz,
        v0,
    )
    oct_vecs: list[np.ndarray] = [
        np.empty((0, 0), dtype=loc_child.dtype) for _ in range(8)
    ]
    for sx, vx in ((0, vx_pos), (1, vx_neg)):
        vy_in = _apply_csr_batch(ops.wm_offs, ops.wm_cols, ops.wm_vals, vx)
        vy_pos, vy_neg = _apply_axial_tr_eo_batch(
            ops.t2_l2l_ev_offs,
            ops.t2_l2l_ev_cols,
            ops.t2_l2l_ev_vals,
            ops.t2_l2l_od_offs,
            ops.t2_l2l_od_cols,
            ops.t2_l2l_od_vals,
            ops.mid_sz,
            vy_in,
        )
        for sy, vy in ((0, vy_pos), (1, vy_neg)):
            vz_in = _apply_csr_batch(ops.wm_offs, ops.wm_cols, ops.wm_vals, vy)
            vz_pos, vz_neg = _apply_axial_tr_eo_batch(
                ops.t1_l2l_ev_offs,
                ops.t1_l2l_ev_cols,
                ops.t1_l2l_ev_vals,
                ops.t1_l2l_od_offs,
                ops.t1_l2l_od_cols,
                ops.t1_l2l_od_vals,
                ops.ch_sz,
                vz_in,
            )
            oc_p = sx | (sy << 1)
            oct_vecs[oc_p] = vz_pos
            oct_vecs[oc_p | 4] = vz_neg

    for ci in range(int(active_child_dst.size)):
        p_idx = int(active_child_parent[ci])
        oct_id = int(active_child_oct[ci])
        dst = int(active_child_dst[ci])
        loc_child[dst] += oct_vecs[oct_id][p_idx]
