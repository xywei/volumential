# SPDX-License-Identifier: MIT
"""O(p^3) rotate-shift-rotate (RSR) octant M2M/L2L operators for ExpM2L."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_legendre

from volumential.fmm.exp_m2l.harmonics import (
    _scaled_spherical_in_ratio,
    _sh_mode_parities,
    eval_real_spherical_harmonics,
    eval_regular_solid_harmonics,
)


#: Expansion order threshold where :math:`O(p^3)` RSR M2M/L2L becomes preferred
#: over :math:`O(p^4)` 8x Walsh--Hadamard ``"dense_wh"``.
AUTO_EXP_RSR_ORDER_THRESHOLD: int = 10

_EXP_RSR_BETA_DIAG: float = math.acos(1.0 / math.sqrt(3.0))
_EXP_RSR_R_DIAG: float = math.sqrt(3.0) / 4.0


def resolve_exp_m2m_mode(
    m2m_mode: str,
    order: int,
    *,
    backend: str = "loopty-c",
    device: Any = None,
    dtype: Any = np.float64,
    kappa: float = 0.0,
) -> Literal["dense_wh", "rotate_shift_rotate"]:
    """Resolve *m2m_mode* to ``'dense_wh'`` or ``'rotate_shift_rotate'``.

    On CPU (``backend='loopty-c'``), ``'auto'`` switches to
    ``'rotate_shift_rotate'`` at ``order >= AUTO_EXP_RSR_ORDER_THRESHOLD``
    (``10``).  On OpenCL GPUs (``backend='opencl'``), ``'auto'`` gates cyclic
    shared-memory dispatch on half of ``device.local_mem_size`` so that
    ``<= 48 KiB`` GPUs do not collapse to 1 work-group per SM when
    ``smem_bytes > local_mem_size // 2``; explicit
    ``m2m_mode='rotate_shift_rotate'`` always honors the caller's request.
    """
    norm = str(m2m_mode).strip().lower()
    if norm == "dense_wh":
        return "dense_wh"
    if norm == "rotate_shift_rotate":
        return "rotate_shift_rotate"
    if norm == "auto":
        p_int = int(order)
        if p_int < AUTO_EXP_RSR_ORDER_THRESHOLD:
            return "dense_wh"
        if str(backend).strip().lower() == "opencl" and device is not None:
            dev_type = int(getattr(device, "type", 0))
            cl_mod = sys.modules.get("pyopencl")
            is_gpu = bool(
                cl_mod is not None and (dev_type & int(cl_mod.device_type.GPU))
            )
            if is_gpu:
                if float(kappa) > 0.0:
                    return "dense_wh"
                from volumential.fmm._exp_m2l_native_c import (
                    _select_gpu_cyclic_deg_cap,
                )

                dt = np.dtype(dtype)
                caps = _select_gpu_cyclic_deg_cap(p_int, dt)
                if caps is None:
                    return "dense_wh"
                deg_cap, ch_cap = caps
                smem_bytes = 8 * deg_cap * ch_cap * dt.itemsize
                local_mem = int(getattr(device, "local_mem_size", 48 * 1024))
                if smem_bytes > local_mem // 2:
                    return "dense_wh"
        return "rotate_shift_rotate"
    raise ValueError(
        f"unknown m2m_mode={m2m_mode!r}; "
        "expected 'auto', 'dense_wh', or 'rotate_shift_rotate'"
    )


@dataclass(frozen=True)
class ExpRSROperators:
    """Compact :math:`O(p^3)` Rotate--:math:`z`-Shift--Rotate M2M and
    exact-transpose L2L operator tables for 3D :mod:`~volumential.fmm.exp_m2l`.

    Uses half-size strictly orthogonal Wigner :math:`R_y(-\\beta_0)` blocks
    (decoupled ``cos`` of size :math:`\\ell+1` and ``sin`` of size :math:`\\ell`),
    :math:`O(p^2)` azimuthal :math:`R_z(-\\pi/4)` and octant reflection tables,
    and :math:`m`-block-diagonal axial :math:`z`-shift :math:`Z_m(+r_0)` blocks
    (exact closed-form lower-triangular binomial for 3D Laplace; exact 1D
    Gauss--Legendre spherical projection for 3D Yukawa).
    """

    order: int
    n_sh: int
    kappa_b_child: float
    is_cyclic: bool
    # Half-size R_y(-beta0) CSR blocks: D_y^T (M2M fwd / L2L fwd) & D_y (bwd)
    # (populated for 3D Yukawa 4-diagonal RSR; empty for cyclic 3D Laplace)
    dy_t_offs: np.ndarray
    dy_t_cols: np.ndarray
    dy_t_vals: np.ndarray
    dy_offs: np.ndarray
    dy_cols: np.ndarray
    dy_vals: np.ndarray
    # Axial z-shift Z(+r0) CSR (M2M) and even/odd split Z_ev^T, Z_od^T (L2L)
    z_m2m_offs: np.ndarray
    z_m2m_cols: np.ndarray
    z_m2m_vals: np.ndarray
    z_m2m_row_eo: np.ndarray
    z_l2l_ev_offs: np.ndarray
    z_l2l_ev_cols: np.ndarray
    z_l2l_ev_vals: np.ndarray
    z_l2l_od_offs: np.ndarray
    z_l2l_od_cols: np.ndarray
    z_l2l_od_vals: np.ndarray
    # O(p^2) R_z(-pi/4), spatial inversion (-1)^ell, and 4-diagonal D_k signs
    rz_cos: np.ndarray
    rz_sin: np.ndarray
    rz_partner: np.ndarray
    s_inv: np.ndarray
    dk_signs: np.ndarray
    z_blocks_by_m: tuple[np.ndarray, ...]
    # Exact B_3 quarter-blocked cyclic 8->4->2->1 (C' * T_z(+1/4)) operators
    # for 3D Laplace (kappa_b_child == 0): CSR for CPU AVX-512 + coalesced
    # (k_max, n_sh) for GPU OpenCL/CUDA workgroup shared-memory execution.
    c_offs: np.ndarray
    c_cols: np.ndarray
    c_vals: np.ndarray
    ct_offs: np.ndarray
    ct_cols: np.ndarray
    ct_vals: np.ndarray
    tz_offs: np.ndarray
    tz_cols: np.ndarray
    tz_vals: np.ndarray
    tz_l2l_ev_offs: np.ndarray
    tz_l2l_ev_cols: np.ndarray
    tz_l2l_ev_vals: np.ndarray
    tz_l2l_od_offs: np.ndarray
    tz_l2l_od_cols: np.ndarray
    tz_l2l_od_vals: np.ndarray
    sz_par: np.ndarray
    sz_sign: np.ndarray
    half_pow: np.ndarray
    sh_of_nch: np.ndarray
    mask_nch: np.ndarray
    deg_of_sh: np.ndarray
    ch_of_sh: np.ndarray
    sz_sign_nch: np.ndarray
    half_pow_n: np.ndarray
    tz_ev_gpu_2d: np.ndarray
    tz_od_gpu_2d: np.ndarray
    tz_l2l_ev_gpu_2d: np.ndarray
    tz_l2l_od_gpu_2d: np.ndarray
    c_gpu_2d: np.ndarray
    ct_gpu_2d: np.ndarray

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of the unique :math:`O(p^3)` FP64 RSR operator tables."""
        if self.is_cyclic:
            return int(
                self.c_vals.nbytes
                + self.tz_vals.nbytes
                + self.sz_sign.nbytes
                + self.half_pow.nbytes
            )
        return int(
            self.dy_vals.nbytes
            + self.z_m2m_vals.nbytes
            + self.rz_cos.nbytes
            + self.rz_sin.nbytes
            + self.s_inv.nbytes
            + self.dk_signs.nbytes
        )


@lru_cache(maxsize=128)
def _wigner_dy_exp_block_cached(
    ell: int, beta_key: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact orthogonal half-size real Wigner :math:`R_y(\\beta)` blocks
    ``(D_cos, D_sin)`` for ExpM2L's Ferrers-normalized :math:`S_\\ell^m`.
    """
    n = 2 * ell + 1
    if ell == 0:
        one = np.ones((1, 1), dtype=np.float64)
        empty = np.zeros((0, 0), dtype=np.float64)
        one.setflags(write=False)
        empty.setflags(write=False)
        return one, empty

    m_vals = np.arange(-ell, ell, dtype=np.float64)
    off = 0.5 * np.sqrt((ell - m_vals) * (ell + m_vals + 1.0))
    evals, evecs = eigh_tridiagonal(np.zeros(n, dtype=np.float64), -off)
    s_diag = np.power(1j, np.arange(n, dtype=np.int32))
    v_cplx = s_diag[:, None] * evecs
    d_cplx = (v_cplx * np.exp(1j * beta_key * evals)[None, :]) @ v_cplx.conj().T

    u_mat = np.zeros((n, n), dtype=np.complex128)
    u_mat[0, ell] = 1.0
    s2 = math.sqrt(0.5)
    for m in range(1, ell + 1):
        sgn = -1.0 if (m & 1) else 1.0
        u_mat[2 * m - 1, ell + m] = s2
        u_mat[2 * m - 1, ell - m] = sgn * s2
        u_mat[2 * m, ell + m] = -1j * s2
        u_mat[2 * m, ell - m] = 1j * sgn * s2
    d_cs = (u_mat.conj() @ d_cplx @ u_mat.T).real

    # Convert from Condon-Shortley Y_l^m to ExpM2L Ferrers S_l^m via (-1)^m
    cs_sgn = np.ones(n, dtype=np.float64)
    for m in range(1, ell + 1):
        if m & 1:
            cs_sgn[2 * m - 1] = -1.0
            cs_sgn[2 * m] = -1.0
    d_full = cs_sgn[:, None] * d_cs * cs_sgn[None, :]

    cos_idx = [0] + [2 * m - 1 for m in range(1, ell + 1)]
    sin_idx = [2 * m for m in range(1, ell + 1)]
    d_cos = np.ascontiguousarray(d_full[np.ix_(cos_idx, cos_idx)], dtype=np.float64)
    d_sin = np.ascontiguousarray(d_full[np.ix_(sin_idx, sin_idx)], dtype=np.float64)
    d_cos.setflags(write=False)
    d_sin.setflags(write=False)
    return d_cos, d_sin


def _pack_csr_blocks_exp(
    n_rows: int,
    blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    drop_zeros: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack dense ``(row_ids, col_ids, mat)`` blocks into CSR arrays."""
    row_cols: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(n_rows)]
    row_vals: list[np.ndarray] = [
        np.empty(0, dtype=np.float64) for _ in range(n_rows)
    ]
    for r_ids, c_ids, mat in blocks:
        c_arr = np.asarray(c_ids, dtype=np.int32)
        for i_r, r_idx in enumerate(r_ids):
            vals_r = np.asarray(mat[i_r, :], dtype=np.float64)
            if drop_zeros:
                nz = vals_r != 0.0
                row_cols[int(r_idx)] = np.ascontiguousarray(
                    c_arr[nz], dtype=np.int32
                )
                row_vals[int(r_idx)] = np.ascontiguousarray(
                    vals_r[nz], dtype=np.float64
                )
            else:
                row_cols[int(r_idx)] = c_arr
                row_vals[int(r_idx)] = np.ascontiguousarray(vals_r, dtype=np.float64)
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


def _precompute_yukawa_gaunt_basis(
    p: int, gamma_c: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute shared Gauss--Legendre nodes, :math:`P_\\nu(u)`,
    :math:`\\hat{i}_\\nu(2\\gamma_c r_0)`, and log double factorials for the
    exact cancellation-free Bessel--Gaunt Yukawa axial :math:`z`-shift.
    """
    q = 2 * p + 1
    u_gl, w_gl = roots_legendre(q)
    s_gl = np.sqrt(np.maximum(1.0 - u_gl * u_gl, 0.0))

    p_nu = np.empty((2 * p + 1, q), dtype=np.float64)
    p_nu[0] = 1.0
    if 2 * p >= 1:
        p_nu[1] = u_gl
    for nu in range(2, 2 * p + 1):
        p_nu[nu] = (
            (2 * nu - 1) * u_gl * p_nu[nu - 1] - (nu - 1) * p_nu[nu - 2]
        ) / float(nu)

    a = 2.0 * gamma_c * _EXP_RSR_R_DIAG
    a_arr = np.array([a], dtype=np.float64)
    hat_i = np.array(
        [float(_scaled_spherical_in_ratio(nu, a_arr)[0]) for nu in range(2 * p + 1)],
        dtype=np.float64,
    )
    ldf = np.zeros(2 * p + 1, dtype=np.float64)
    for k in range(1, 2 * p + 1):
        ldf[k] = ldf[k - 1] + math.log(float(2 * k + 1))

    return u_gl, w_gl, s_gl, p_nu, hat_i, ldf


def _compute_exp_z_shift_block(
    p: int,
    m: int,
    gamma_c: float,
    yukawa_basis: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]
    | None = None,
) -> np.ndarray:
    """Compute exact axial :math:`z`-shift M2M block ``Z_m(+r_0)`` for 3D
    Laplace (closed-form lower-triangular binomial) or 3D Yukawa (exact
    cancellation-free Bessel--Gaunt addition theorem).
    """
    n_m = p - m + 1
    log2 = math.log(2.0)
    log_r0 = math.log(_EXP_RSR_R_DIAG)
    if gamma_c == 0.0:
        z_m = np.zeros((n_m, n_m), dtype=np.float64)
        for i_p in range(n_m):
            np_ = m + i_p
            lg_p = 0.5 * (math.lgamma(np_ - m + 1) + math.lgamma(np_ + m + 1))
            for i_c in range(i_p + 1):
                nc_ = m + i_c
                dn = np_ - nc_
                lg_c = 0.5 * (math.lgamma(nc_ - m + 1) + math.lgamma(nc_ + m + 1))
                log_val = (
                    -nc_ * log2
                    + (dn * log_r0 if dn > 0 else 0.0)
                    + lg_p
                    - lg_c
                    - math.lgamma(dn + 1)
                )
                z_m[i_p, i_c] = math.exp(log_val)
        z_m.setflags(write=False)
        return z_m

    u_gl, w_gl, s_gl, p_nu, hat_i, ldf = (
        _precompute_yukawa_gaunt_basis(p, gamma_c)
        if yukawa_basis is None
        else yukawa_basis
    )
    q = int(u_gl.size)
    pt = np.empty((n_m, q), dtype=np.float64)
    log_cmm = (
        0.5 * (math.log(0.5 * (2 * m + 1)) + math.lgamma(2 * m + 1))
        - m * log2
        - math.lgamma(m + 1)
    )
    pt[0] = math.exp(log_cmm) * np.power(s_gl, m)
    if n_m > 1:
        pt[1] = math.sqrt(float(2 * m + 3)) * u_gl * pt[0]
    for i in range(2, n_m):
        n = m + i
        a_n = math.sqrt(float((2 * n - 1) * (2 * n + 1)) / float((n - m) * (n + m)))
        b_n = math.sqrt(
            float((2 * n + 1) * (n - 1 - m) * (n - 1 + m))
            / float((2 * n - 3) * (n - m) * (n + m))
        )
        pt[i] = a_n * u_gl * pt[i - 1] - b_n * pt[i - 2]

    # Precompute nu-dependent factor without gamma_c (overflow-free for any
    # gamma_c > 0 down to 1e-300, since pow_g = nu + n_c - n_p >= 0 on valid):
    nu_idx = np.arange(2 * p + 1, dtype=np.float64)
    nu_base = (
        np.exp(nu_idx * (log2 + log_r0) - ldf + np.log(2.0 * nu_idx + 1.0)) * hat_i
    )
    g_pows = np.power(gamma_c, np.arange(4 * p + 1, dtype=np.float64))

    # Vectorized contraction over nu for each (i_p, i_c):
    # G(n_p, n_c, nu; m) vanishes whenever nu < |n_p - n_c|, nu > n_p + n_c,
    # or (n_p + n_c + nu) is odd. Track per-entry alternating cancellation so
    # large-a high-m entries can be refined via exact exp(a * (u - 1)) GL
    # quadrature whenever that representation is better conditioned.
    n_vec = np.arange(m, p + 1, dtype=np.int32)
    np_col = n_vec[:, None]
    nc_row = n_vec[None, :]
    log_scale = (
        -np_col.astype(np.float64) * log2
        + ldf[np_col]
        - ldf[nc_row]
        + 0.5 * np.log((2.0 * nc_row + 1.0) / (2.0 * np_col + 1.0))
    )
    scale_mat = np.exp(log_scale)

    nu_int = np.arange(2 * p + 1, dtype=np.int32)
    z_m = np.empty((n_m, n_m), dtype=np.float64)
    gaunt_cond = np.ones((n_m, n_m), dtype=np.float64)
    abs_nu_base = np.abs(nu_base)
    for i_p in range(n_m):
        np_ = m + i_p
        gaunt_row = (pt * (pt[i_p] * w_gl)[None, :]) @ p_nu.T
        lo = np.abs(np_ - n_vec)[:, None]
        hi = (np_ + n_vec)[:, None]
        pow_g = nu_int[None, :] + n_vec[:, None] - np_
        valid = (
            (nu_int[None, :] >= lo) & (nu_int[None, :] <= hi) & ((pow_g & 1) == 0)
        )
        g_mat = np.where(valid, g_pows[np.clip(pow_g, 0, 4 * p)], 0.0)
        terms = gaunt_row * g_mat
        signed = terms @ nu_base
        abssum = np.abs(terms) @ abs_nu_base
        z_m[i_p, :] = scale_mat[i_p, :] * signed
        gaunt_cond[i_p, :] = abssum / np.maximum(np.abs(signed), 1e-300)

    a_shift = 2.0 * gamma_c * _EXP_RSR_R_DIAG
    if a_shift > 4.0 and bool(np.any(gaunt_cond > 1e2)):
        # Refine ill-conditioned large-a entries via the equivalent identity
        # sum_nu (2*nu+1) i_nu(a) G(np, nc, nu; m) = int P_p^m P_c^m e^{au} du.
        q2 = max(2 * p + 4, math.ceil(2.0 * p + 2.0 * a_shift + 20.0))
        u2, w2 = np.polynomial.legendre.leggauss(q2)
        s2 = np.sqrt(np.maximum(1.0 - u2 * u2, 0.0))
        pt2 = np.empty((n_m, q2), dtype=np.float64)
        pt2[0] = math.exp(log_cmm) * np.power(s2, m)
        if n_m > 1:
            pt2[1] = math.sqrt(float(2 * m + 3)) * u2 * pt2[0]
        for i in range(2, n_m):
            n = m + i
            a_n = math.sqrt(
                float((2 * n - 1) * (2 * n + 1)) / float((n - m) * (n + m))
            )
            b_n = math.sqrt(
                float((2 * n + 1) * (n - 1 - m) * (n - 1 + m))
                / float((2 * n - 3) * (n - m) * (n + m))
            )
            pt2[i] = a_n * u2 * pt2[i - 1] - b_n * pt2[i - 2]
        w_exp = np.exp(a_shift * (u2 - 1.0)) * w2
        integ = (pt2 * w_exp[None, :]) @ pt2.T
        integ_abs = (np.abs(pt2) * w_exp[None, :]) @ np.abs(pt2).T
        quad_cond = integ_abs / np.maximum(np.abs(integ), 1e-300)
        log_g = math.log(gamma_c)
        z_quad = (
            np.exp(
                np.clip(
                    log_scale + a_shift + (nc_row - np_col) * log_g,
                    -700.0,
                    700.0,
                )
            )
            * integ
        )
        use_quad = (
            (gaunt_cond > 1e2) & (quad_cond < gaunt_cond) & np.isfinite(z_quad)
        )
        z_m = np.where(use_quad, z_quad, z_m)

    if not np.all(np.isfinite(z_m)):
        raise ValueError(
            "Yukawa RSR axial z-shift is non-finite; kappa*b_child is too large"
        )

    z_m = np.ascontiguousarray(z_m, dtype=np.float64)
    z_m.setflags(write=False)
    return z_m


def _build_cyclic_gpu_2d_tables(
    p: int,
    c_offs: np.ndarray,
    c_cols: np.ndarray,
    c_vals: np.ndarray,
    tz_offs: np.ndarray,
    tz_cols: np.ndarray,
    tz_vals: np.ndarray,
    sz_par: np.ndarray,
    sz_sign: np.ndarray,
    mode_ell: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Pack cyclic ``C'`` and ``T_z(+1/4)`` into affine ``(n_deg, n_ch)`` GPU
    tables for coalesced workgroup shared-memory execution.
    """
    n_deg = p + 1
    n_ch = 2 * p + 1
    n_sh = n_deg * n_deg

    sh_of_nch = np.zeros((n_deg, n_ch), dtype=np.int32)
    mask_nch = np.zeros((n_deg, n_ch), dtype=np.float64)
    sz_sign_nch = np.ones((n_deg, n_ch), dtype=np.float64)
    deg_of_sh = np.ascontiguousarray(mode_ell, dtype=np.int32)
    ch_of_sh = np.empty(n_sh, dtype=np.int32)
    for ell in range(n_deg):
        base = ell * ell
        w = 2 * ell + 1
        sh_of_nch[ell, :w] = np.arange(base, base + w, dtype=np.int32)
        mask_nch[ell, :w] = 1.0
        sz_sign_nch[ell, :w] = sz_sign[base : base + w]
        ch_of_sh[base : base + w] = np.arange(w, dtype=np.int32)
    half_pow_n = np.power(0.5, np.arange(n_deg, dtype=np.float64))

    c_gpu_2d = np.zeros((n_ch, n_deg, n_ch), dtype=np.float64)
    for r in range(n_sh):
        ell = int(deg_of_sh[r])
        co = int(ch_of_sh[r])
        s0, s1 = int(c_offs[r]), int(c_offs[r + 1])
        for j in range(s0, s1):
            ci = int(ch_of_sh[int(c_cols[j])])
            c_gpu_2d[ci, ell, co] = c_vals[j]
    ct_gpu_2d = np.ascontiguousarray(np.swapaxes(c_gpu_2d, 0, 2))

    tz_ev_gpu_2d = np.zeros((n_deg, n_deg, n_ch), dtype=np.float64)
    tz_od_gpu_2d = np.zeros((n_deg, n_deg, n_ch), dtype=np.float64)
    for r in range(n_sh):
        np_ = int(deg_of_sh[r])
        ch = int(ch_of_sh[r])
        is_od = int(sz_par[r]) != 0
        s0, s1 = int(tz_offs[r]), int(tz_offs[r + 1])
        for j in range(s0, s1):
            nc_ = int(deg_of_sh[int(tz_cols[j])])
            if is_od:
                tz_od_gpu_2d[nc_, np_, ch] = tz_vals[j]
            else:
                tz_ev_gpu_2d[nc_, np_, ch] = tz_vals[j]
    tz_l2l_ev_gpu_2d = np.ascontiguousarray(np.swapaxes(tz_ev_gpu_2d, 0, 1))
    tz_l2l_od_gpu_2d = np.ascontiguousarray(np.swapaxes(tz_od_gpu_2d, 0, 1))

    out = (
        sh_of_nch,
        mask_nch,
        deg_of_sh,
        ch_of_sh,
        sz_sign_nch,
        half_pow_n,
        tz_ev_gpu_2d,
        tz_od_gpu_2d,
        tz_l2l_ev_gpu_2d,
        tz_l2l_od_gpu_2d,
        c_gpu_2d,
        ct_gpu_2d,
    )
    for arr in out:
        arr.setflags(write=False)
    return out


def _build_cyclic_c_prime_csr(
    p: int, pars: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact :math:`B_3` 4-sector quarter-blocked orthogonal cyclic
    axis permutation :math:`C': (x, y, z) \\mapsto (z, x, y)` and its
    transpose :math:`(C')^T` in CSR format (:math:`\\approx \\frac{1}{3} p^3`
    nonzeros).
    """
    n_sh = (p + 1) ** 2
    beta_half_pi = float(f"{0.5 * math.pi:.15g}")
    c_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    ct_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for ell in range(p + 1):
        base = ell * ell
        w = 2 * ell + 1
        dc, ds = _wigner_dy_exp_block_cached(ell, beta_half_pi)
        dy = np.zeros((w, w), dtype=np.float64)
        cos_idx = [0] + [2 * m - 1 for m in range(1, ell + 1)]
        sin_idx = [2 * m for m in range(1, ell + 1)]
        dy[np.ix_(cos_idx, cos_idx)] = dc
        if ell > 0:
            dy[np.ix_(sin_idx, sin_idx)] = ds
        rz = np.zeros((w, w), dtype=np.float64)
        rz[0, 0] = 1.0
        for m in range(1, ell + 1):
            ang = m * (0.5 * math.pi)
            ca = float(round(math.cos(ang)))
            sa = float(round(math.sin(ang)))
            ic, is_ = 2 * m - 1, 2 * m
            rz[ic, ic] = ca
            rz[ic, is_] = -sa
            rz[is_, ic] = sa
            rz[is_, is_] = ca
        # Exact analytical C' = D_y(+pi/2)^T @ R_z(+pi/2) maps R(x,y,z) -> R(z,x,y)
        blk = dy.T @ rz
        p_ell = pars[base : base + w]
        # Under (x,y,z) -> (z,x,y), 3-bit Cartesian parity (px, py, pz) maps
        # bijectively to (pz, px, py), partitioning each degree into 4 disjoint
        # B_3 sectors of size ~ ell/2.
        rot_par = ((p_ell >> 2) & 1) | ((p_ell & 1) << 1) | (((p_ell >> 1) & 1) << 2)
        for sec in range(8):
            col_loc = np.flatnonzero(rot_par == sec)
            if col_loc.size == 0:
                continue
            row_loc = np.flatnonzero(p_ell == sec)
            r_ids = (base + row_loc).astype(np.int32)
            c_ids = (base + col_loc).astype(np.int32)
            sub = np.ascontiguousarray(
                blk[np.ix_(row_loc, col_loc)], dtype=np.float64
            )
            c_blocks.append((r_ids, c_ids, sub))
            ct_blocks.append((c_ids, r_ids, np.ascontiguousarray(sub.T)))

    c_offs, c_cols, c_vals = _pack_csr_blocks_exp(n_sh, c_blocks)
    ct_offs, ct_cols, ct_vals = _pack_csr_blocks_exp(n_sh, ct_blocks)
    return c_offs, c_cols, c_vals, ct_offs, ct_cols, ct_vals


@lru_cache(maxsize=128)
def _build_exp_rsr_ops_cached(
    order: int, kappa_b_child_key: float
) -> ExpRSROperators:
    """Build and cache :class:`ExpRSROperators` for *order* and *kappa_b_child*."""
    p = int(order)
    n_sh = (p + 1) ** 2
    gamma_c = float(kappa_b_child_key)
    is_cyclic = gamma_c == 0.0
    pars = _sh_mode_parities(p)

    mode_ell = np.empty(n_sh, dtype=np.int32)
    for ell in range(p + 1):
        mode_ell[ell * ell : (ell + 1) ** 2] = ell

    empty_i32 = np.zeros(0, dtype=np.int32)
    empty_f64 = np.zeros(0, dtype=np.float64)
    empty_offs = np.zeros(n_sh + 1, dtype=np.int32)
    empty_2d_f = np.zeros((1, n_sh), dtype=np.float64)
    empty_2d_i = np.zeros((1, n_sh), dtype=np.int32)
    for arr in (empty_i32, empty_f64, empty_offs, empty_2d_f, empty_2d_i):
        arr.setflags(write=False)

    if is_cyclic:
        # Exact B_3 quarter-blocked Cyclic 8->4->2->1 axial-collapse (C' * T_z(+1/4))
        # for 3D Laplace: 4.67 p^3 FMAs/parent, zero diagonal rotation matrix!
        c_offs, c_cols, c_vals, ct_offs, ct_cols, ct_vals = (
            _build_cyclic_c_prime_csr(p, pars)
        )
        sz_par = np.ascontiguousarray((pars >> 2) & 1, dtype=np.int32)
        sz_sign = np.where(sz_par != 0, -1.0, 1.0).astype(np.float64)
        half_pow = np.power(0.5, mode_ell.astype(np.float64))

        log_a = math.log(0.25)
        tz_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        tz_ev_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        tz_od_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        z_blocks: list[np.ndarray] = []

        for m in range(p + 1):
            n_m = p - m + 1
            tz_m = np.zeros((n_m, n_m), dtype=np.float64)
            for i_p in range(n_m):
                np_ = m + i_p
                lg_p = 0.5 * (math.lgamma(np_ - m + 1) + math.lgamma(np_ + m + 1))
                for i_c in range(i_p + 1):
                    nc_ = m + i_c
                    dn = np_ - nc_
                    lg_c = 0.5 * (
                        math.lgamma(nc_ - m + 1) + math.lgamma(nc_ + m + 1)
                    )
                    tz_m[i_p, i_c] = math.exp(
                        (dn * log_a if dn > 0 else 0.0)
                        + lg_p
                        - lg_c
                        - math.lgamma(dn + 1)
                    )
            tz_m.setflags(write=False)
            z_blocks.append(tz_m)
            for cs in (0,) if m == 0 else (0, 1):
                ids = np.array(
                    [
                        ell * ell + (0 if m == 0 else (2 * m - 1 + cs))
                        for ell in range(m, p + 1)
                    ],
                    dtype=np.int32,
                )
                tz_blocks.append((ids, ids, tz_m))
                ev_mask = sz_par[ids] == 0
                od_mask = ~ev_mask
                if np.any(ev_mask):
                    tz_ev_blocks.append(
                        (
                            ids,
                            ids[ev_mask],
                            np.ascontiguousarray(tz_m[ev_mask, :].T),
                        )
                    )
                if np.any(od_mask):
                    tz_od_blocks.append(
                        (
                            ids,
                            ids[od_mask],
                            np.ascontiguousarray(tz_m[od_mask, :].T),
                        )
                    )

        tz_offs, tz_cols, tz_vals = _pack_csr_blocks_exp(
            n_sh, tz_blocks, drop_zeros=True
        )
        tz_l2l_ev_offs, tz_l2l_ev_cols, tz_l2l_ev_vals = _pack_csr_blocks_exp(
            n_sh, tz_ev_blocks, drop_zeros=True
        )
        tz_l2l_od_offs, tz_l2l_od_cols, tz_l2l_od_vals = _pack_csr_blocks_exp(
            n_sh, tz_od_blocks, drop_zeros=True
        )
        (
            sh_of_nch,
            mask_nch,
            deg_of_sh,
            ch_of_sh,
            sz_sign_nch,
            half_pow_n,
            tz_ev_gpu_2d,
            tz_od_gpu_2d,
            tz_l2l_ev_gpu_2d,
            tz_l2l_od_gpu_2d,
            c_gpu_2d,
            ct_gpu_2d,
        ) = _build_cyclic_gpu_2d_tables(
            p,
            c_offs,
            c_cols,
            c_vals,
            tz_offs,
            tz_cols,
            tz_vals,
            sz_par,
            sz_sign,
            mode_ell,
        )
        for arr in (sz_par, sz_sign, half_pow):
            arr.setflags(write=False)

        return ExpRSROperators(
            order=p,
            n_sh=n_sh,
            kappa_b_child=0.0,
            is_cyclic=True,
            dy_t_offs=empty_offs,
            dy_t_cols=empty_i32,
            dy_t_vals=empty_f64,
            dy_offs=empty_offs,
            dy_cols=empty_i32,
            dy_vals=empty_f64,
            z_m2m_offs=empty_offs,
            z_m2m_cols=empty_i32,
            z_m2m_vals=empty_f64,
            z_m2m_row_eo=empty_i32,
            z_l2l_ev_offs=empty_offs,
            z_l2l_ev_cols=empty_i32,
            z_l2l_ev_vals=empty_f64,
            z_l2l_od_offs=empty_offs,
            z_l2l_od_cols=empty_i32,
            z_l2l_od_vals=empty_f64,
            rz_cos=empty_f64,
            rz_sin=empty_f64,
            rz_partner=empty_i32,
            s_inv=empty_f64,
            dk_signs=empty_2d_f,
            z_blocks_by_m=tuple(z_blocks),
            c_offs=c_offs,
            c_cols=c_cols,
            c_vals=c_vals,
            ct_offs=ct_offs,
            ct_cols=ct_cols,
            ct_vals=ct_vals,
            tz_offs=tz_offs,
            tz_cols=tz_cols,
            tz_vals=tz_vals,
            tz_l2l_ev_offs=tz_l2l_ev_offs,
            tz_l2l_ev_cols=tz_l2l_ev_cols,
            tz_l2l_ev_vals=tz_l2l_ev_vals,
            tz_l2l_od_offs=tz_l2l_od_offs,
            tz_l2l_od_cols=tz_l2l_od_cols,
            tz_l2l_od_vals=tz_l2l_od_vals,
            sz_par=sz_par,
            sz_sign=sz_sign,
            half_pow=half_pow,
            sh_of_nch=sh_of_nch,
            mask_nch=mask_nch,
            deg_of_sh=deg_of_sh,
            ch_of_sh=ch_of_sh,
            sz_sign_nch=sz_sign_nch,
            half_pow_n=half_pow_n,
            tz_ev_gpu_2d=tz_ev_gpu_2d,
            tz_od_gpu_2d=tz_od_gpu_2d,
            tz_l2l_ev_gpu_2d=tz_l2l_ev_gpu_2d,
            tz_l2l_od_gpu_2d=tz_l2l_od_gpu_2d,
            c_gpu_2d=c_gpu_2d,
            ct_gpu_2d=ct_gpu_2d,
        )

    # 3D Yukawa (kappa_b_child > 0): exact single-step 4-diagonal RSR with
    # cancellation-free Bessel--Gaunt axial z-shift (zero intermediate degree
    # truncation).
    beta_key = float(f"{-_EXP_RSR_BETA_DIAG:.15g}")
    dy_blocks_fwd: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    dy_blocks_tr: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    rz_cos = np.ones(n_sh, dtype=np.float64)
    rz_sin = np.zeros(n_sh, dtype=np.float64)
    rz_partner = np.arange(n_sh, dtype=np.int32)

    for ell in range(p + 1):
        base = ell * ell
        dc, ds = _wigner_dy_exp_block_cached(ell, beta_key)
        cos_ids = np.array(
            [base] + [base + 2 * m - 1 for m in range(1, ell + 1)], dtype=np.int32
        )
        dy_blocks_fwd.append((cos_ids, cos_ids, dc))
        dy_blocks_tr.append((cos_ids, cos_ids, dc.T))
        if ell > 0:
            sin_ids = np.array(
                [base + 2 * m for m in range(1, ell + 1)], dtype=np.int32
            )
            dy_blocks_fwd.append((sin_ids, sin_ids, ds))
            dy_blocks_tr.append((sin_ids, sin_ids, ds.T))
        for m in range(1, ell + 1):
            ang = m * (math.pi / 4.0)
            ca, sa = math.cos(ang), math.sin(ang)
            ic, is_ = base + 2 * m - 1, base + 2 * m
            rz_cos[ic] = ca
            rz_sin[ic] = -sa
            rz_partner[ic] = is_
            rz_cos[is_] = ca
            rz_sin[is_] = sa
            rz_partner[is_] = ic

    dy_offs, dy_cols, dy_vals = _pack_csr_blocks_exp(n_sh, dy_blocks_fwd)
    dy_t_offs, dy_t_cols, dy_t_vals = _pack_csr_blocks_exp(n_sh, dy_blocks_tr)

    s_inv = np.where((mode_ell & 1) != 0, -1.0, 1.0).astype(np.float64)
    dk_signs = np.empty((4, n_sh), dtype=np.float64)
    for k in range(4):
        bits = np.bitwise_count(k & pars)
        dk_signs[k] = np.where((bits & 1) != 0, -1.0, 1.0)

    z_blocks = []
    z_m2m_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    z_l2l_ev_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    z_l2l_od_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    yukawa_basis = _precompute_yukawa_gaunt_basis(p, gamma_c)

    for m in range(p + 1):
        z_m = _compute_exp_z_shift_block(p, m, gamma_c, yukawa_basis=yukawa_basis)
        z_blocks.append(z_m)
        for cs in (0,) if m == 0 else (0, 1):
            ids = np.array(
                [
                    ell * ell + (0 if m == 0 else (2 * m - 1 + cs))
                    for ell in range(m, p + 1)
                ],
                dtype=np.int32,
            )
            z_m2m_blocks.append((ids, ids, z_m))
            ev_mask = (mode_ell[ids] & 1) == 0
            od_mask = ~ev_mask
            if np.any(ev_mask):
                z_l2l_ev_blocks.append(
                    (ids, ids[ev_mask], np.ascontiguousarray(z_m[ev_mask, :].T))
                )
            if np.any(od_mask):
                z_l2l_od_blocks.append(
                    (ids, ids[od_mask], np.ascontiguousarray(z_m[od_mask, :].T))
                )

    z_m2m_offs, z_m2m_cols, z_m2m_vals = _pack_csr_blocks_exp(
        n_sh, z_m2m_blocks, drop_zeros=False
    )
    z_l2l_ev_offs, z_l2l_ev_cols, z_l2l_ev_vals = _pack_csr_blocks_exp(
        n_sh, z_l2l_ev_blocks, drop_zeros=False
    )
    z_l2l_od_offs, z_l2l_od_cols, z_l2l_od_vals = _pack_csr_blocks_exp(
        n_sh, z_l2l_od_blocks, drop_zeros=False
    )
    z_m2m_row_eo = np.ascontiguousarray(mode_ell & 1, dtype=np.int32)

    for arr in (rz_cos, rz_sin, rz_partner, s_inv, dk_signs, z_m2m_row_eo):
        arr.setflags(write=False)

    return ExpRSROperators(
        order=p,
        n_sh=n_sh,
        kappa_b_child=gamma_c,
        is_cyclic=False,
        dy_t_offs=dy_t_offs,
        dy_t_cols=dy_t_cols,
        dy_t_vals=dy_t_vals,
        dy_offs=dy_offs,
        dy_cols=dy_cols,
        dy_vals=dy_vals,
        z_m2m_offs=z_m2m_offs,
        z_m2m_cols=z_m2m_cols,
        z_m2m_vals=z_m2m_vals,
        z_m2m_row_eo=z_m2m_row_eo,
        z_l2l_ev_offs=z_l2l_ev_offs,
        z_l2l_ev_cols=z_l2l_ev_cols,
        z_l2l_ev_vals=z_l2l_ev_vals,
        z_l2l_od_offs=z_l2l_od_offs,
        z_l2l_od_cols=z_l2l_od_cols,
        z_l2l_od_vals=z_l2l_od_vals,
        rz_cos=rz_cos,
        rz_sin=rz_sin,
        rz_partner=rz_partner,
        s_inv=s_inv,
        dk_signs=dk_signs,
        z_blocks_by_m=tuple(z_blocks),
        c_offs=empty_offs,
        c_cols=empty_i32,
        c_vals=empty_f64,
        ct_offs=empty_offs,
        ct_cols=empty_i32,
        ct_vals=empty_f64,
        tz_offs=empty_offs,
        tz_cols=empty_i32,
        tz_vals=empty_f64,
        tz_l2l_ev_offs=empty_offs,
        tz_l2l_ev_cols=empty_i32,
        tz_l2l_ev_vals=empty_f64,
        tz_l2l_od_offs=empty_offs,
        tz_l2l_od_cols=empty_i32,
        tz_l2l_od_vals=empty_f64,
        sz_par=empty_i32,
        sz_sign=empty_f64,
        half_pow=empty_f64,
        sh_of_nch=empty_2d_i,
        mask_nch=empty_2d_f,
        deg_of_sh=empty_i32,
        ch_of_sh=empty_i32,
        sz_sign_nch=empty_2d_f,
        half_pow_n=empty_f64,
        tz_ev_gpu_2d=empty_2d_f,
        tz_od_gpu_2d=empty_2d_f,
        tz_l2l_ev_gpu_2d=empty_2d_f,
        tz_l2l_od_gpu_2d=empty_2d_f,
        c_gpu_2d=empty_2d_f,
        ct_gpu_2d=empty_2d_f,
    )


def build_exp_rsr_m2m_operators(
    order: int, *, kappa_b_child: float = 0.0
) -> ExpRSROperators:
    """Return cached :math:`O(p^3)` 4-diagonal RSR M2M/L2L operators for 3D
    Laplace (``kappa_b_child == 0``) or 3D Yukawa (``kappa_b_child > 0``).
    """
    gamma = float(kappa_b_child)
    return _build_exp_rsr_ops_cached(
        int(order), 0.0 if gamma == 0.0 else float(f"{gamma:.12g}")
    )


def _apply_csr_batched(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Apply CSR operator ``(n_sh, n_sh)`` to ``x`` of shape ``(..., n_sh)``."""
    out = np.zeros_like(x)
    n_sh = int(x.shape[-1])
    for r in range(n_sh):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            out[..., r] = x[..., cols[s0:s1]] @ vals[s0:s1]
    return out


def apply_exp_rsr_m2m_numpy(
    ops: ExpRSROperators,
    mp_child: np.ndarray,
    child_ids: np.ndarray,
    child_valid: np.ndarray,
    parent_local_ids: np.ndarray,
    mp_parent: np.ndarray,
) -> None:
    """Reference NumPy execution of :math:`O(p^3)` RSR M2M (cyclic
    ``8 -> 4 -> 2 -> 1`` axial collapse for 3D Laplace; 4-diagonal opposite-pair
    RSR for 3D Yukawa), accumulating into *mp_parent*.
    """
    n_par = int(child_ids.shape[0])
    if n_par == 0:
        return
    dt = mp_parent.dtype
    n_sh = ops.n_sh

    if ops.is_cyclic:
        sz = ops.sz_sign.astype(dt, copy=False)
        hp = ops.half_pow.astype(dt, copy=False)
        ev_rows = ops.sz_par == 0
        tz_vals = ops.tz_vals.astype(dt, copy=False)
        c_vals = ops.c_vals.astype(dt, copy=False)

        def _collapse_pair(v_pos: np.ndarray, v_neg: np.ndarray) -> np.ndarray:
            neg_s = v_neg * sz[None, :]
            w_ev = v_pos + neg_s
            w_od = v_pos - neg_s
            tmp = np.zeros((n_par, n_sh), dtype=dt)
            for r in range(n_sh):
                s0, s1 = int(ops.tz_offs[r]), int(ops.tz_offs[r + 1])
                if s1 > s0:
                    src = w_ev if ev_rows[r] else w_od
                    tmp[:, r] = src[:, ops.tz_cols[s0:s1]] @ tz_vals[s0:s1]
            return _apply_csr_batched(ops.c_offs, ops.c_cols, c_vals, tmp)

        # Stage 1: collapse z (8 -> 4) with child 2^{-ell} scaling
        buf4 = np.empty((4, n_par, n_sh), dtype=dt)
        for s in range(4):
            vp = mp_child[child_ids[:, s]] * child_valid[:, s : s + 1] * hp[None, :]
            vn = (
                mp_child[child_ids[:, s + 4]]
                * child_valid[:, s + 4 : s + 5]
                * hp[None, :]
            )
            buf4[s] = _collapse_pair(vp, vn)

        # Stage 2: collapse y (4 -> 2)
        buf2 = np.empty((2, n_par, n_sh), dtype=dt)
        for s in range(2):
            buf2[s] = _collapse_pair(buf4[s], buf4[s + 2])

        # Stage 3: collapse x (2 -> 1)
        mp_parent[parent_local_ids] += _collapse_pair(buf2[0], buf2[1])
        return

    eo_in = np.zeros((n_par, n_sh, 8), dtype=dt)

    for k in range(4):
        oct_pos = k
        oct_neg = k ^ 7
        m_pos = (
            mp_child[child_ids[:, oct_pos]] * child_valid[:, oct_pos : oct_pos + 1]
        )
        m_neg = (
            mp_child[child_ids[:, oct_neg]] * child_valid[:, oct_neg : oct_neg + 1]
        )
        s_dk = ops.dk_signs[k][None, :]
        s_inv = ops.s_inv[None, :]
        p_sig = m_pos * s_dk
        n_sig = m_neg * (s_dk * s_inv)
        e_raw = p_sig + n_sig
        o_raw = p_sig - n_sig
        c_rz = ops.rz_cos[None, :]
        s_rz = ops.rz_sin[None, :]
        pt = ops.rz_partner
        eo_in[:, :, k] = c_rz * e_raw - s_rz * e_raw[:, pt]
        eo_in[:, :, k + 4] = c_rz * o_raw - s_rz * o_raw[:, pt]

    eo_rot = np.zeros((n_par, n_sh, 8), dtype=dt)
    for r in range(n_sh):
        s0, s1 = int(ops.dy_t_offs[r]), int(ops.dy_t_offs[r + 1])
        if s1 > s0:
            eo_rot[:, r, :] = np.einsum(
                "k,pkd->pd",
                ops.dy_t_vals[s0:s1],
                eo_in[:, ops.dy_t_cols[s0:s1], :],
            )

    z_out = np.zeros((n_par, n_sh, 4), dtype=dt)
    for r in range(n_sh):
        s0, s1 = int(ops.z_m2m_offs[r]), int(ops.z_m2m_offs[r + 1])
        if s1 > s0:
            eo = int(ops.z_m2m_row_eo[r])
            z_out[:, r, :] = np.einsum(
                "k,pkd->pd",
                ops.z_m2m_vals[s0:s1],
                eo_rot[:, ops.z_m2m_cols[s0:s1], 4 * eo : 4 * eo + 4],
            )

    par_rot = np.zeros((n_par, n_sh, 4), dtype=dt)
    for r in range(n_sh):
        s0, s1 = int(ops.dy_offs[r]), int(ops.dy_offs[r + 1])
        if s1 > s0:
            par_rot[:, r, :] = np.einsum(
                "k,pkd->pd",
                ops.dy_vals[s0:s1],
                z_out[:, ops.dy_cols[s0:s1], :],
            )

    c_p = ops.rz_cos[None, :, None]
    s_p = ops.rz_sin[None, :, None]
    pt_p = ops.rz_partner
    par_rz = c_p * par_rot + s_p * par_rot[:, pt_p, :]
    dk_p = ops.dk_signs.T[None, :, :]
    mp_parent[parent_local_ids] += np.sum(par_rz * dk_p, axis=2)


def apply_exp_rsr_l2l_numpy(
    ops: ExpRSROperators,
    loc_parent: np.ndarray,
    parent_local_ids: np.ndarray,
    active_child_parent: np.ndarray,
    active_child_oct: np.ndarray,
    active_child_dst: np.ndarray,
    loc_child: np.ndarray,
) -> None:
    """Reference NumPy execution of exact-transpose :math:`O(p^3)` RSR L2L
    (cyclic ``1 -> 2 -> 4 -> 8`` for 3D Laplace; 4-diagonal for 3D Yukawa),
    accumulating into *loc_child*.
    """
    n_par = int(parent_local_ids.size)
    if n_par == 0 or active_child_dst.size == 0:
        return
    dt = loc_child.dtype
    n_sh = ops.n_sh

    if ops.is_cyclic:
        sz = ops.sz_sign.astype(dt, copy=False)
        hp = ops.half_pow.astype(dt, copy=False)
        ct_vals = ops.ct_vals.astype(dt, copy=False)
        ev_vals = ops.tz_l2l_ev_vals.astype(dt, copy=False)
        od_vals = ops.tz_l2l_od_vals.astype(dt, copy=False)

        def _expand_pair(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            tmp = _apply_csr_batched(ops.ct_offs, ops.ct_cols, ct_vals, u)
            q_ev = _apply_csr_batched(
                ops.tz_l2l_ev_offs, ops.tz_l2l_ev_cols, ev_vals, tmp
            )
            q_od = _apply_csr_batched(
                ops.tz_l2l_od_offs, ops.tz_l2l_od_cols, od_vals, tmp
            )
            return q_ev + q_od, (q_ev - q_od) * sz[None, :]

        # Stage 1: expand x (1 -> 2)
        lp = loc_parent[parent_local_ids]
        b2_0, b2_1 = _expand_pair(lp)
        # Stage 2: expand y (2 -> 4)
        buf4 = np.empty((4, n_par, n_sh), dtype=dt)
        buf4[0], buf4[2] = _expand_pair(b2_0)
        buf4[1], buf4[3] = _expand_pair(b2_1)
        # Stage 3: expand z (4 -> 8) + child 2^{-ell} scaling
        buf8 = np.empty((8, n_par, n_sh), dtype=dt)
        for s in range(4):
            up, un = _expand_pair(buf4[s])
            buf8[s] = up * hp[None, :]
            buf8[s + 4] = un * hp[None, :]
        for i in range(int(active_child_dst.size)):
            p_idx = int(active_child_parent[i])
            oc = int(active_child_oct[i])
            dst = int(active_child_dst[i])
            loc_child[dst] += buf8[oc, p_idx]
        return

    lp = loc_parent[parent_local_ids]
    lp_dk = lp[:, :, None] * ops.dk_signs.T[None, :, :]
    c_p = ops.rz_cos[None, :, None]
    s_p = ops.rz_sin[None, :, None]
    pt_p = ops.rz_partner
    par_in = c_p * lp_dk - s_p * lp_dk[:, pt_p, :]

    par_rot = np.zeros((n_par, n_sh, 4), dtype=dt)
    for r in range(n_sh):
        s0, s1 = int(ops.dy_t_offs[r]), int(ops.dy_t_offs[r + 1])
        if s1 > s0:
            par_rot[:, r, :] = np.einsum(
                "k,pkd->pd",
                ops.dy_t_vals[s0:s1],
                par_in[:, ops.dy_t_cols[s0:s1], :],
            )

    eo_rot = np.zeros((n_par, n_sh, 8), dtype=dt)
    for r in range(n_sh):
        s0, s1 = int(ops.z_l2l_ev_offs[r]), int(ops.z_l2l_ev_offs[r + 1])
        if s1 > s0:
            eo_rot[:, r, 0:4] = np.einsum(
                "k,pkd->pd",
                ops.z_l2l_ev_vals[s0:s1],
                par_rot[:, ops.z_l2l_ev_cols[s0:s1], :],
            )
        t0, t1 = int(ops.z_l2l_od_offs[r]), int(ops.z_l2l_od_offs[r + 1])
        if t1 > t0:
            eo_rot[:, r, 4:8] = np.einsum(
                "k,pkd->pd",
                ops.z_l2l_od_vals[t0:t1],
                par_rot[:, ops.z_l2l_od_cols[t0:t1], :],
            )

    eo_ch = np.zeros((n_par, n_sh, 8), dtype=dt)
    for r in range(n_sh):
        s0, s1 = int(ops.dy_offs[r]), int(ops.dy_offs[r + 1])
        if s1 > s0:
            eo_ch[:, r, :] = np.einsum(
                "k,pkd->pd",
                ops.dy_vals[s0:s1],
                eo_rot[:, ops.dy_cols[s0:s1], :],
            )

    eo_rz = c_p * eo_ch + s_p * eo_ch[:, pt_p, :]
    oct_signs = np.empty((8, n_sh), dtype=dt)
    for k in range(4):
        oct_signs[k] = ops.dk_signs[k].astype(dt, copy=False)
        oct_signs[k ^ 7] = (ops.dk_signs[k] * ops.s_inv).astype(dt, copy=False)

    for i in range(int(active_child_dst.size)):
        p_idx = int(active_child_parent[i])
        oc = int(active_child_oct[i])
        dst = int(active_child_dst[i])
        if oc < 4:
            u = eo_rz[p_idx, :, oc] + eo_rz[p_idx, :, oc + 4]
        else:
            k = oc ^ 7
            u = eo_rz[p_idx, :, k] - eo_rz[p_idx, :, k + 4]
        loc_child[dst] += oct_signs[oc] * u


@lru_cache(maxsize=64)
def _build_octant_m2m_cached(order: int, kappa_b_child_key: float) -> np.ndarray:
    """Cached canonical ``(+,+,+)`` child-to-parent M2M matrix."""
    p = int(order)
    gamma_c = float(kappa_b_child_key)
    if gamma_c > 0.0:
        # Assemble exact T_m2m^(0) = R_z(+pi/4) D_y Z(+r_0) D_y^T R_z(-pi/4)
        # from the cancellation-free Bessel--Gaunt RSR operator factors.
        ops = _build_exp_rsr_ops_cached(p, gamma_c)
        n_sh = ops.n_sh
        # Start from identity columns (each column j is basis vector e_j):
        # Step 1: v1 = R_z(-pi/4) I  (shape (n_sh, n_sh), rows=mode, cols=j)
        v1 = np.zeros((n_sh, n_sh), dtype=np.float64)
        idx = np.arange(n_sh, dtype=np.int32)
        v1[idx, idx] += ops.rz_cos
        v1[idx, ops.rz_partner] -= ops.rz_sin
        # Step 2: v2 = D_y^T v1
        v2 = np.zeros((n_sh, n_sh), dtype=np.float64)
        for r in range(n_sh):
            s0, s1 = int(ops.dy_t_offs[r]), int(ops.dy_t_offs[r + 1])
            if s1 > s0:
                v2[r, :] = ops.dy_t_vals[s0:s1] @ v1[ops.dy_t_cols[s0:s1], :]
        # Step 3: v3 = Z(+r_0) v2
        v3 = np.zeros((n_sh, n_sh), dtype=np.float64)
        for r in range(n_sh):
            s0, s1 = int(ops.z_m2m_offs[r]), int(ops.z_m2m_offs[r + 1])
            if s1 > s0:
                v3[r, :] = ops.z_m2m_vals[s0:s1] @ v2[ops.z_m2m_cols[s0:s1], :]
        # Step 4: v4 = D_y v3
        v4 = np.zeros((n_sh, n_sh), dtype=np.float64)
        for r in range(n_sh):
            s0, s1 = int(ops.dy_offs[r]), int(ops.dy_offs[r + 1])
            if s1 > s0:
                v4[r, :] = ops.dy_vals[s0:s1] @ v3[ops.dy_cols[s0:s1], :]
        # Step 5: t_mat = R_z(+pi/4) v4
        t_mat = (
            ops.rz_cos[:, None] * v4 + ops.rz_sin[:, None] * v4[ops.rz_partner, :]
        )
        return np.ascontiguousarray(t_mat, dtype=np.float64)

    n_th = p + 2
    n_ph = 2 * n_th + 1
    u_gl, w_gl = roots_legendre(n_th)
    ph = 2.0 * math.pi * np.arange(n_ph, dtype=np.float64) / n_ph
    sin_th = np.sqrt(np.maximum(1.0 - u_gl * u_gl, 0.0))
    uu = np.repeat(u_gl, n_ph)
    ss = np.repeat(sin_th, n_ph)
    pp = np.tile(ph, n_th)
    ww = np.repeat(w_gl, n_ph) * (2.0 * math.pi / n_ph)
    xc, yc, zc = ss * np.cos(pp), ss * np.sin(pp), uu
    xp, yp, zp = 0.5 * xc + 0.25, 0.5 * yc + 0.25, 0.5 * zc + 0.25

    r_p = eval_regular_solid_harmonics(p, xp, yp, zp, kappa_b=0.0)
    s_c, _ = eval_real_spherical_harmonics(p, xc, yc, zc)

    s_c_norm2 = np.sum((s_c * s_c) * ww[:, None], axis=0)
    scale_c = 1.0 / s_c_norm2

    t_mat = (r_p.T * ww[None, :]) @ s_c * scale_c[None, :]
    # Strictly zero tiny floating-point noise above the degree triangle
    for n_p in range(p + 1):
        t_mat[n_p * n_p : (n_p + 1) ** 2, (n_p + 1) ** 2 :] = 0.0
    return np.ascontiguousarray(t_mat, dtype=np.float64)


def build_octant_m2m_matrix(order: int, *, kappa_b_child: float = 0.0) -> np.ndarray:
    """Build canonical ``(+,+,+)`` child-to-parent M2M matrix
    :math:`T_{\\text{M2M}}^{(0)}`.

    The exact child-to-parent L2L matrix is :math:`(T_{\\text{M2M}}^{(0)})^T`.
    All 8 child octants are obtained via exact 3D Walsh--Hadamard parity signs.
    """
    gamma = float(kappa_b_child)
    return _build_octant_m2m_cached(
        int(order), 0.0 if gamma == 0.0 else float(f"{gamma:.12g}")
    )
