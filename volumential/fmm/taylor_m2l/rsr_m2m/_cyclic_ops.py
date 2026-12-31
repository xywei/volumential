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
    """Compact :math:`O(p^3)` Cyclic Axial-Collapse (``C · T_z``) M2M/L2L tables."""

    basis_parent: SO3BasisSpec
    basis_child: SO3BasisSpec
    basis_mid: SO3BasisSpec
    order_mid: int
    pad_mid: int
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
    ch_sz: np.ndarray
    mid_sz: np.ndarray
    mid_pz: np.ndarray
    par_pz: np.ndarray
    z_blocks_by_m: tuple[np.ndarray, ...]
    w_mid_blocks_by_l: tuple[np.ndarray, ...]
    t1_blocks_by_m: tuple[np.ndarray, ...]
    t2_blocks_by_m: tuple[np.ndarray, ...]
    t3_blocks_by_m: tuple[np.ndarray, ...]

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all unique :math:`O(p^3)` cyclic RSR tables in FP64."""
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
    """Pack ``(row_ids, col_ids, mat)`` dense blocks into CSR arrays."""
    row_cols: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(n_rows)]
    row_vals: list[np.ndarray] = [
        np.empty(0, dtype=np.float64) for _ in range(n_rows)
    ]
    for r_ids, c_ids, mat in blocks:
        c_arr = np.asarray(c_ids, dtype=np.int32)
        for i_r, r_idx in enumerate(r_ids):
            row_cols[int(r_idx)] = c_arr
            row_vals[int(r_idx)] = np.ascontiguousarray(mat[i_r, :], np.float64)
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
    """Build 4-sector quarter-blocked CSR tables for ``(W_z2x, W_z2x^T)``."""
    _, w_z2x, _, _ = _build_so3_axis_swaps_cached(basis.order, basis.pde_order)
    pars = basis.parities
    fwd: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    tr: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    dense_by_l: list[np.ndarray] = []

    def _add_branch(base_off: int, max_l: int, record: bool) -> None:
        for ell in range(max_l + 1):
            s0, sz = base_off + ell * ell, 2 * ell + 1
            blk, p_blk = w_z2x[s0 : s0 + sz, s0 : s0 + sz], pars[s0 : s0 + sz]
            clean = np.zeros((sz, sz), dtype=np.float64)
            for p_in in range(8):
                c_loc = np.where(p_blk == p_in)[0]
                if c_loc.size == 0:
                    continue
                p_out = (
                    ((p_in >> 1) & 1) | (((p_in >> 2) & 1) << 1) | ((p_in & 1) << 2)
                )
                r_loc = np.where(p_blk == p_out)[0]
                sub = np.ascontiguousarray(blk[np.ix_(r_loc, c_loc)], np.float64)
                clean[np.ix_(r_loc, c_loc)] = sub
                r_ids, c_ids = (
                    (s0 + r_loc).astype(np.int32),
                    (s0 + c_loc).astype(np.int32),
                )
                fwd.append((r_ids, c_ids, sub))
                tr.append((c_ids, r_ids, np.ascontiguousarray(sub.T)))
            if record:
                clean.setflags(write=False)
                dense_by_l.append(clean)

    _add_branch(0, basis.order, True)
    if basis.pde_order == 4 and basis.order >= 2:
        _add_branch((basis.order + 1) ** 2, basis.order - 2, False)
    return (
        _pack_block_diag_csr(basis.n_modes, fwd),
        _pack_block_diag_csr(basis.n_modes, tr),
        tuple(dense_by_l),
    )


def _p_tilde_table(max_l: int, m: int, t_arr: np.ndarray) -> np.ndarray:
    """Evaluate normalized associated Legendre ``sqrt(2*pi) Re(Y_l^m(theta, 0))``."""
    th = np.arccos(np.clip(t_arr, -1.0, 1.0))
    z_ph, s2p = np.zeros_like(th), math.sqrt(2.0 * math.pi)
    out = np.empty((max_l - m + 1, t_arr.size), dtype=np.float64)
    for i, ell in enumerate(range(m, max_l + 1)):
        out[i] = s2p * sph_harm_y(ell, m, th, z_ph).real
    return out


def _mode_indices_for_m_cs(basis: SO3BasisSpec, m: int, cs: int) -> list[int]:
    """Return all mode indices in *basis* with azimuthal ``(m, cs)``."""
    loc = 0 if m == 0 else (2 * m - 1 + cs)
    out = [ell * ell + loc for ell in range(m, basis.order + 1)]
    if basis.pde_order == 4 and basis.order >= 2:
        b1 = (basis.order + 1) ** 2
        out.extend(b1 + ell * ell + loc for ell in range(m, basis.order - 1))
    return out


def _compute_axial_z_shift_block_for_m(
    basis_out: SO3BasisSpec,
    basis_in: SO3BasisSpec,
    m: int,
    *,
    r_scale: float,
    z_shift: float,
) -> np.ndarray:
    """Compute exact axial :math:`z`-shift M2M matrix ``(n_out_m, n_in_m)``."""
    p_o, p_i = basis_out.order, basis_in.order
    t_gl, w_gl = leggauss(max(p_o, p_i) + 12)
    in_specs = [(ell, 0) for ell in range(m, p_i + 1)] + (
        [(ell, 1) for ell in range(m, p_i - 1)]
        if (basis_in.pde_order == 4 and p_i >= 2)
        else []
    )
    out_specs = [(ell, 0) for ell in range(m, p_o + 1)] + (
        [(ell, 1) for ell in range(m, p_o - 1)]
        if (basis_out.pde_order == 4 and p_o >= 2)
        else []
    )
    n_in_m, n_out_m = len(in_specs), len(out_specs)
    if n_in_m == 0 or n_out_m == 0:
        return np.zeros((n_out_m, n_in_m), dtype=np.float64)

    radii = _SHIFT_RADII_ORDER4 if basis_in.pde_order == 4 else _SHIFT_RADII
    pt_i = _p_tilde_table(p_i, m, t_gl)
    r_arr = np.array(radii, dtype=np.float64)
    rhs = np.zeros((n_in_m, n_out_m), dtype=np.float64)
    for rad in radii:
        r_vec = np.array([rad], dtype=np.float64)
        rho_o = r_scale * rad * np.sqrt(np.maximum(1.0 - t_gl * t_gl, 0.0))
        z_o = r_scale * rad * t_gl + z_shift
        r_o = np.sqrt(rho_o * rho_o + z_o * z_o)
        pt_o = _p_tilde_table(p_o, m, z_o / np.maximum(r_o, 1e-300))
        vi = np.vstack(
            [
                float(_eval_basis_radial(basis_in, el, br, r_vec)[0]) * pt_i[el - m]
                for el, br in in_specs
            ]
        )
        vo = np.vstack(
            [
                _eval_basis_radial(basis_out, el, br, r_o) * pt_o[el - m]
                for el, br in out_specs
            ]
        )
        rhs += (vi * w_gl[None, :]) @ vo.T

    z_l2l = np.empty_like(rhs)
    if basis_in.pde_order == 2:
        for ii, (el, _) in enumerate(in_specs):
            rv = _eval_basis_radial(basis_in, el, 0, r_arr)
            z_l2l[ii] = rhs[ii] / max(float(np.dot(rv, rv)), 1e-300)
    else:
        n_b0 = p_i - m + 1
        for ii in range(n_b0):
            el = m + ii
            rv0 = _eval_basis_radial(basis_in, el, 0, r_arr)
            if el <= p_i - 2:
                ib1 = n_b0 + ii
                rv1 = _eval_basis_radial(basis_in, el, 1, r_arr)
                d01 = float(np.dot(rv0, rv1))
                g2 = np.array(
                    [[float(np.dot(rv0, rv0)), d01], [d01, float(np.dot(rv1, rv1))]],
                    dtype=np.float64,
                )
                sol = np.linalg.solve(g2, np.vstack([rhs[ii], rhs[ib1]]))
                z_l2l[ii], z_l2l[ib1] = sol[0], sol[1]
            else:
                z_l2l[ii] = rhs[ii] / max(float(np.dot(rv0, rv0)), 1e-300)

    if basis_in.kind in ("laplace", "biharmonic"):
        for ii, (el_i, br_i) in enumerate(in_specs):
            di = el_i + 2 * br_i
            for io, (el_o, br_o) in enumerate(out_specs):
                if di > el_o + 2 * br_o or (br_i == 1 and br_o == 0):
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
    """Build ``(m2m_csr, l2l_ev_csr, l2l_od_csr, blocks_by_m)``."""
    m_max = min(basis_out.order, basis_in.order)
    blocks_by_m: list[np.ndarray] = []
    m2m_b: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    ev_b: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    od_b: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    out_pz, is_lap = (basis_out.parities >> 2) & 1, (basis_in.kind == "laplace")

    for m in range(m_max + 1):
        zm = _compute_axial_z_shift_block_for_m(
            basis_out, basis_in, m, r_scale=r_scale, z_shift=z_shift
        )
        blocks_by_m.append(zm)
        for cs in (0,) if m == 0 else (0, 1):
            out_ids = np.array(_mode_indices_for_m_cs(basis_out, m, cs), np.int32)
            in_ids = np.array(_mode_indices_for_m_cs(basis_in, m, cs), np.int32)
            ev_m = out_pz[out_ids] == 0
            od_m = ~ev_m
            if is_lap:
                for io, r_id in enumerate(out_ids):
                    n_c = min(io + 1, in_ids.size)
                    if n_c > 0:
                        m2m_b.append(
                            (
                                np.array([r_id], np.int32),
                                in_ids[:n_c],
                                zm[io : io + 1, :n_c],
                            )
                        )
                for ii, c_id in enumerate(in_ids):
                    ge = basis_out.mode_ell[out_ids] >= (m + ii)
                    for mask, dst in ((ev_m & ge, ev_b), (od_m & ge, od_b)):
                        if np.any(mask):
                            dst.append(
                                (
                                    np.array([c_id], np.int32),
                                    out_ids[mask],
                                    np.ascontiguousarray(zm[mask, ii : ii + 1].T),
                                )
                            )
            else:
                m2m_b.append((out_ids, in_ids, zm))
                for mask, dst in ((ev_m, ev_b), (od_m, od_b)):
                    if np.any(mask):
                        dst.append(
                            (
                                in_ids,
                                out_ids[mask],
                                np.ascontiguousarray(zm[mask, :].T),
                            )
                        )
    return (
        _pack_block_diag_csr(basis_out.n_modes, m2m_b),
        _pack_block_diag_csr(basis_in.n_modes, ev_b),
        _pack_block_diag_csr(basis_in.n_modes, od_b),
        tuple(blocks_by_m),
    )


def _cyclic_mid_padding(kind: str, param_parent: float) -> int:
    """Return intermediate order padding ``pad >= 0`` for cyclic ``C · T_z``."""
    if kind in ("laplace", "biharmonic") or abs(param_parent) <= 1e-14:
        return 0
    return min(8, max(4, math.ceil(0.5 * abs(param_parent))))


@lru_cache(maxsize=128)
def _build_rsr_m2m_ops_cached(
    order_parent: int, order_child: int, kind: str, param_child_key: float
) -> RSROperators:
    """Build and cache cyclic :class:`RSROperators`."""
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
    wm, wm_t, w_mid_l = _build_cyclic_w_csr_pair(bas_mid)
    same_mp = (
        bas_mid.order == bas_par.order and bas_mid.pde_order == bas_par.pde_order
    )
    wp, wp_t = (wm, wm_t) if same_mp else _build_cyclic_w_csr_pair(bas_par)[:2]
    t1_m, t1_ev, t1_od, t1_blk = _pack_axial_shift_csr_triple(
        bas_mid, bas_ch, r_scale=0.5, z_shift=AXIAL_OCTANT_SHIFT
    )
    t2_m, t2_ev, t2_od, t2_blk = _pack_axial_shift_csr_triple(
        bas_mid, bas_mid, r_scale=1.0, z_shift=AXIAL_OCTANT_SHIFT
    )
    t3_m, t3_ev, t3_od, t3_blk = (
        (t2_m, t2_ev, t2_od, t2_blk)
        if same_mp
        else _pack_axial_shift_csr_triple(
            bas_par, bas_mid, r_scale=1.0, z_shift=AXIAL_OCTANT_SHIFT
        )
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
        wm_offs=wm[0],
        wm_cols=wm[1],
        wm_vals=wm[2],
        wm_t_offs=wm_t[0],
        wm_t_cols=wm_t[1],
        wm_t_vals=wm_t[2],
        wp_offs=wp[0],
        wp_cols=wp[1],
        wp_vals=wp[2],
        wp_t_offs=wp_t[0],
        wp_t_cols=wp_t[1],
        wp_t_vals=wp_t[2],
        t1_m2m_offs=t1_m[0],
        t1_m2m_cols=t1_m[1],
        t1_m2m_vals=t1_m[2],
        t1_l2l_ev_offs=t1_ev[0],
        t1_l2l_ev_cols=t1_ev[1],
        t1_l2l_ev_vals=t1_ev[2],
        t1_l2l_od_offs=t1_od[0],
        t1_l2l_od_cols=t1_od[1],
        t1_l2l_od_vals=t1_od[2],
        t2_m2m_offs=t2_m[0],
        t2_m2m_cols=t2_m[1],
        t2_m2m_vals=t2_m[2],
        t2_l2l_ev_offs=t2_ev[0],
        t2_l2l_ev_cols=t2_ev[1],
        t2_l2l_ev_vals=t2_ev[2],
        t2_l2l_od_offs=t2_od[0],
        t2_l2l_od_cols=t2_od[1],
        t2_l2l_od_vals=t2_od[2],
        t3_m2m_offs=t3_m[0],
        t3_m2m_cols=t3_m[1],
        t3_m2m_vals=t3_m[2],
        t3_l2l_ev_offs=t3_ev[0],
        t3_l2l_ev_cols=t3_ev[1],
        t3_l2l_ev_vals=t3_ev[2],
        t3_l2l_od_offs=t3_od[0],
        t3_l2l_od_cols=t3_od[1],
        t3_l2l_od_vals=t3_od[2],
        ch_sz=ch_sz,
        mid_sz=mid_sz,
        mid_pz=mid_pz,
        par_pz=par_pz,
        z_blocks_by_m=t1_blk,
        w_mid_blocks_by_l=w_mid_l,
        t1_blocks_by_m=t1_blk,
        t2_blocks_by_m=t2_blk,
        t3_blocks_by_m=t3_blk,
    )


def build_rsr_m2m_operators(
    order_parent: int,
    order_child: int | None = None,
    *,
    kind: str = "laplace",
    param_child: float = 0.0,
) -> RSROperators:
    """Return cached :math:`O(p^3)` cyclic :class:`RSROperators`."""
    pp = int(order_parent)
    pc = pp if order_child is None else int(order_child)
    return _build_rsr_m2m_ops_cached(
        pp, pc, str(kind).strip().lower(), _quantize_param(param_child)
    )


def _apply_csr_dense(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Apply CSR operator to vector/matrix *x* along axis 0."""
    n_out = int(offs.size) - 1
    out = np.zeros((n_out, *x.shape[1:]), dtype=x.dtype)
    for r in range(n_out):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            out[r] = np.tensordot(vals[s0:s1], x[cols[s0:s1]], axes=(0, 0))
    return out


def build_rsr_dense_octant_m2m(ops: RSROperators) -> np.ndarray:
    """Materialize the exact dense canonical ``(+, +, +)`` orthant M2M matrix."""
    x = np.eye(ops.basis_child.n_modes, dtype=np.float64)
    for offs, cols, vals in (
        (ops.t1_m2m_offs, ops.t1_m2m_cols, ops.t1_m2m_vals),
        (ops.wm_t_offs, ops.wm_t_cols, ops.wm_t_vals),
        (ops.t2_m2m_offs, ops.t2_m2m_cols, ops.t2_m2m_vals),
        (ops.wm_t_offs, ops.wm_t_cols, ops.wm_t_vals),
        (ops.t3_m2m_offs, ops.t3_m2m_cols, ops.t3_m2m_vals),
        (ops.wp_t_offs, ops.wp_t_cols, ops.wp_t_vals),
    ):
        x = _apply_csr_dense(offs, cols, vals, x)
    return np.ascontiguousarray(x, dtype=np.float64)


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
    e, o = u_pos + u_neg * sz_in[None, :], u_pos - u_neg * sz_in[None, :]
    n_out = int(offs.size) - 1
    out = np.zeros((u_pos.shape[0], n_out), dtype=u_pos.dtype)
    for r in range(n_out):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            src = e if int(row_pz[r]) == 0 else o
            out[:, r] = src[:, cols[s0:s1]] @ vals[s0:s1]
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
    """Reference NumPy execution of cyclic ``8 -> 4 -> 2 -> 1`` RSR M2M."""
    if int(child_ids.shape[0]) == 0:
        return
    u_x: list[np.ndarray] = []
    for sx in (0, 1):
        u_y: list[np.ndarray] = []
        for sy in (0, 1):
            oc_p = sx | (sy << 1)
            mp = mp_child[child_ids[:, oc_p]] * child_valid[:, oc_p : oc_p + 1]
            mn = (
                mp_child[child_ids[:, oc_p | 4]]
                * child_valid[:, oc_p + 4 : oc_p + 5]
            )
            tz1 = _apply_axial_eo_batch(
                ops.t1_m2m_offs,
                ops.t1_m2m_cols,
                ops.t1_m2m_vals,
                ops.mid_pz,
                ops.ch_sz,
                mp,
                mn,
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
    mp_parent[parent_local_ids] += _apply_csr_batch(
        ops.wp_t_offs, ops.wp_t_cols, ops.wp_t_vals, tz3
    )


def apply_rsr_l2l_numpy(
    ops: RSROperators,
    loc_parent: np.ndarray,
    parent_local_ids: np.ndarray,
    active_child_parent: np.ndarray,
    active_child_oct: np.ndarray,
    active_child_dst: np.ndarray,
    loc_child: np.ndarray,
) -> None:
    """Reference NumPy execution of exact-transpose cyclic RSR L2L."""
    if int(parent_local_ids.size) == 0 or active_child_dst.size == 0:
        return
    v0 = _apply_csr_batch(
        ops.wp_offs, ops.wp_cols, ops.wp_vals, loc_parent[parent_local_ids]
    )
    vx_p, vx_n = _apply_axial_tr_eo_batch(
        ops.t3_l2l_ev_offs,
        ops.t3_l2l_ev_cols,
        ops.t3_l2l_ev_vals,
        ops.t3_l2l_od_offs,
        ops.t3_l2l_od_cols,
        ops.t3_l2l_od_vals,
        ops.mid_sz,
        v0,
    )
    oct_v: list[np.ndarray] = [np.empty((0, 0), loc_child.dtype) for _ in range(8)]
    for sx, vx in ((0, vx_p), (1, vx_n)):
        vy_p, vy_n = _apply_axial_tr_eo_batch(
            ops.t2_l2l_ev_offs,
            ops.t2_l2l_ev_cols,
            ops.t2_l2l_ev_vals,
            ops.t2_l2l_od_offs,
            ops.t2_l2l_od_cols,
            ops.t2_l2l_od_vals,
            ops.mid_sz,
            _apply_csr_batch(ops.wm_offs, ops.wm_cols, ops.wm_vals, vx),
        )
        for sy, vy in ((0, vy_p), (1, vy_n)):
            vz_p, vz_n = _apply_axial_tr_eo_batch(
                ops.t1_l2l_ev_offs,
                ops.t1_l2l_ev_cols,
                ops.t1_l2l_ev_vals,
                ops.t1_l2l_od_offs,
                ops.t1_l2l_od_cols,
                ops.t1_l2l_od_vals,
                ops.ch_sz,
                _apply_csr_batch(ops.wm_offs, ops.wm_cols, ops.wm_vals, vy),
            )
            oc_p = sx | (sy << 1)
            oct_v[oc_p], oct_v[oc_p | 4] = vz_p, vz_n
    for ci in range(int(active_child_dst.size)):
        loc_child[int(active_child_dst[ci])] += oct_v[int(active_child_oct[ci])][
            int(active_child_parent[ci])
        ]
