# SPDX-License-Identifier: MIT
"""Two-shell collocation M2L/M2P/P2L, Legendre SVD operators, and basis policy."""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel,
    _check_taylor_dim,
    _quantize_sigma,
    eval_kernel_direct,
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.legendre_basis._ops_1d import (
    LegendreBasisSpec,
    _quantize_pde_terms,
    _rotate_pde_terms,
    adjoint_pde_terms,
    is_self_adjoint_pde,
    normalize_pde_terms,
)
from volumential.fmm.taylor_m2l.legendre_basis._pde_basis import (
    _build_legendre_basis_cached,
    _build_legendre_basis_general_cached,
    build_legendre_basis,
    eval_legendre_basis,
)
from volumential.fmm.taylor_m2l.legendre_basis._transforms import (
    _build_legendre_axis_swaps_general_cached,
    build_legendre_axis_swaps,
)
from volumential.fmm.taylor_m2l.operators import (
    SVDConePairOps,
    SVDOperators,
    _canonical_quadrant_offsets,
    _compress_cone_pair_svd,
    _rotate_parsed_kernel_for_axis,
    canonical_list2_cone_tables,
    select_taylor_m2l_order,
    symbolic_kernel_axis_refl_signs,
)


# ---------------------------------------------------------------------------
# 6. Resonance-Free 2-Shell Collocation M2L / M2P / P2L & Legendre SVD Ops
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _collocation_nodes_and_pinv(
    order: int,
    pde_order: int,
    sigma_key: float,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric collocation nodes and pseudoinverse ``(pts, V_pinv)``
    for derivative-free M2L / M2P / P2L in :class:`LegendreBasisSpec`.

    - ``pde_order == 0`` (non-PDE): tensor Gauss--Legendre volume nodes
      (orthogonal, :math:`\\kappa_2(V) = 1.000`).
    - ``pde_order == 2, 4`` in 2D/3D: symmetric 2-shell Gauss--Legendre faces
      at :math:`r = 0.5` and :math:`r = 0.31`, avoiding interior Dirichlet
      Helmholtz resonances and achieving :math:`\\kappa_2(V) = O(10)`.
    - ``dim == 1``: Gauss--Legendre nodes on :math:`[-1/2, 1/2]`.
    """
    basis = _build_legendre_basis_cached(order, pde_order, sigma_key, None, dim)
    p = int(order)
    d = int(dim)

    if d == 1:
        q = max(p + 2, 4)
        t_gl, w_gl = leggauss(q)
        pts = (0.5 * t_gl)[:, None]
        w_sqrt = np.sqrt(0.5 * w_gl)
        v_mat = eval_legendre_basis(basis, pts) * w_sqrt[:, None]
        # Exact orthonormal quadrature: V^T V = I => V^+ = V^T
        v_pinv = np.ascontiguousarray(v_mat.T * w_sqrt[None, :], dtype=np.float64)
        pts = np.ascontiguousarray(pts, dtype=np.float64)
        pts.setflags(write=False)
        v_pinv.setflags(write=False)
        return pts, v_pinv

    if pde_order == 0:
        q = p + 1
        t_gl, w_gl = leggauss(q)
        u_1d = 0.5 * t_gl
        w_1d = 0.5 * w_gl
        if d == 2:
            gx, gy = np.meshgrid(u_1d, u_1d, indexing="ij")
            wx, wy = np.meshgrid(w_1d, w_1d, indexing="ij")
            pts = np.column_stack([gx.ravel(), gy.ravel()])
            w_all = (wx * wy).ravel()
        else:
            gx, gy, gz = np.meshgrid(u_1d, u_1d, u_1d, indexing="ij")
            wx, wy, wz = np.meshgrid(w_1d, w_1d, w_1d, indexing="ij")
            pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
            w_all = (wx * wy * wz).ravel()
        v_raw = eval_legendre_basis(basis, pts)
        v_pinv = np.ascontiguousarray(v_raw.T * w_all[None, :], dtype=np.float64)
        pts = np.ascontiguousarray(pts, dtype=np.float64)
        pts.setflags(write=False)
        v_pinv.setflags(write=False)
        return pts, v_pinv

    # PDE-conforming 2-shell symmetric Gauss-Legendre face nodes
    pts_list: list[np.ndarray] = []
    if d == 2:
        m_out = max(p + 2, 6)
        m_in = max(p // 2 + 3, 5) if (sigma_key != 0.0 or pde_order == 4) else 0
        for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
            if m_s <= 0:
                continue
            t_gl, _ = leggauss(m_s)
            u_s = rad * t_gl
            for sgn in (-rad, rad):
                pts_list.append(np.column_stack([np.full(m_s, sgn), u_s]))
                pts_list.append(np.column_stack([u_s, np.full(m_s, sgn)]))
    else:
        m_out = max((2 * p) // 3 + 3, 6)
        if pde_order == 4:
            m_in = max(p // 2 + 3, 5)
        elif sigma_key != 0.0:
            m_in = max(p // 3 + 3, 4)
        else:
            m_in = 0
        for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
            if m_s <= 0:
                continue
            t_gl, _ = leggauss(m_s)
            u_s = rad * t_gl
            g1, g2 = np.meshgrid(u_s, u_s, indexing="ij")
            g1_f, g2_f = g1.ravel(), g2.ravel()
            for ax in range(3):
                for sgn in (-rad, rad):
                    arr = np.empty((g1_f.size, 3), dtype=np.float64)
                    if ax == 0:
                        arr[:, 0], arr[:, 1], arr[:, 2] = sgn, g1_f, g2_f
                    elif ax == 1:
                        arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, sgn, g2_f
                    else:
                        arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, g2_f, sgn
                    pts_list.append(arr)

    pts = np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)
    v_mat = eval_legendre_basis(basis, pts)
    v_pinv = np.ascontiguousarray(np.linalg.pinv(v_mat), dtype=np.float64)
    pts.setflags(write=False)
    v_pinv.setflags(write=False)
    return pts, v_pinv


@lru_cache(maxsize=128)
def _collocation_nodes_and_pinv_general(
    order: int,
    pde_order: int,
    sigma_key: float,
    shift_key: tuple[complex, ...] | None,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...] | None,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric collocation nodes and pseudoinverse ``(pts, V_pinv)``
    for any :class:`LegendreBasisSpec` (including arbitrary constant-coefficient
    PDEs and shifted envelopes).

    Uses 2-shell symmetric Gauss--Legendre faces for 2nd/4th-order PDEs in
    2D/3D and automatically falls back to exact orthonormal tensor
    Gauss--Legendre volume nodes (:math:`\\kappa_2(V) = 1.000`) whenever the
    PDE order or operator structure requires interior degrees of freedom.
    """
    if pde_terms_key is None and shift_key is None:
        return _collocation_nodes_and_pinv(order, pde_order, sigma_key, dim)
    if pde_terms_key is not None:
        basis = _build_legendre_basis_general_cached(order, pde_terms_key, dim)
    else:
        basis = _build_legendre_basis_cached(
            order, pde_order, sigma_key, shift_key, dim
        )

    p = int(order)
    d = int(dim)
    dt = np.complex128 if basis.is_complex else np.float64

    def _volume_gl_nodes() -> tuple[np.ndarray, np.ndarray]:
        q = max(p + 1, 2)
        t_gl, w_gl = leggauss(q)
        u_1d = 0.5 * t_gl
        w_1d = 0.5 * w_gl
        if d == 1:
            pts_v = u_1d[:, None]
            w_all = w_1d
        elif d == 2:
            gx, gy = np.meshgrid(u_1d, u_1d, indexing="ij")
            wx, wy = np.meshgrid(w_1d, w_1d, indexing="ij")
            pts_v = np.column_stack([gx.ravel(), gy.ravel()])
            w_all = (wx * wy).ravel()
        else:
            gx, gy, gz = np.meshgrid(u_1d, u_1d, u_1d, indexing="ij")
            wx, wy, wz = np.meshgrid(w_1d, w_1d, w_1d, indexing="ij")
            pts_v = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
            w_all = (wx * wy * wz).ravel()
        v_raw = eval_legendre_basis(basis, pts_v)
        # Exact orthonormal quadrature: V^H diag(w) V = Q^H Q = I
        v_pinv_v = np.ascontiguousarray(v_raw.conj().T * w_all[None, :], dtype=dt)
        pts_v = np.ascontiguousarray(pts_v, dtype=np.float64)
        pts_v.setflags(write=False)
        v_pinv_v.setflags(write=False)
        return pts_v, v_pinv_v

    if d == 1 or basis.pde_order not in (2, 4):
        return _volume_gl_nodes()

    # 2-shell symmetric Gauss-Legendre face collocation (always includes inner
    # shell for general PDEs to avoid resonances and support order-4 operators)
    pts_list: list[np.ndarray] = []
    if d == 2:
        m_out = max(p + 2, 6)
        m_in = max(p // 2 + 3, 5)
        for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
            t_gl, _ = leggauss(m_s)
            u_s = rad * t_gl
            for sgn in (-rad, rad):
                pts_list.append(np.column_stack([np.full(m_s, sgn), u_s]))
                pts_list.append(np.column_stack([u_s, np.full(m_s, sgn)]))
    else:
        m_out = max((2 * p) // 3 + 3, 6)
        m_in = max(p // 2 + 3, 5) if basis.pde_order == 4 else max(p // 3 + 3, 4)
        for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
            t_gl, _ = leggauss(m_s)
            u_s = rad * t_gl
            g1, g2 = np.meshgrid(u_s, u_s, indexing="ij")
            g1_f, g2_f = g1.ravel(), g2.ravel()
            for ax in range(3):
                for sgn in (-rad, rad):
                    arr = np.empty((g1_f.size, 3), dtype=np.float64)
                    if ax == 0:
                        arr[:, 0], arr[:, 1], arr[:, 2] = sgn, g1_f, g2_f
                    elif ax == 1:
                        arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, sgn, g2_f
                    else:
                        arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, g2_f, sgn
                    pts_list.append(arr)

    pts = np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)
    if pts.shape[0] < basis.n_modes:
        return _volume_gl_nodes()
    v_mat = eval_legendre_basis(basis, pts)
    u_svd, s_svd, vh_svd = np.linalg.svd(v_mat, full_matrices=False)
    if s_svd.size < basis.n_modes or float(s_svd[-1]) < 1e-6 * max(
        float(s_svd[0]), 1e-300
    ):
        return _volume_gl_nodes()
    v_pinv = np.ascontiguousarray(
        (vh_svd.conj().T / s_svd[None, :]) @ u_svd.conj().T, dtype=dt
    )
    pts.setflags(write=False)
    v_pinv.setflags(write=False)
    return pts, v_pinv


def _collocation_for_basis(
    basis: LegendreBasisSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(pts, V_pinv)`` for *basis*."""
    return _collocation_nodes_and_pinv_general(
        basis.order,
        basis.pde_order,
        _quantize_sigma(basis.sigma_b),
        basis.shift_vec,
        basis.pde_terms,
        basis.dim,
    )


def _resolve_source_basis(basis: LegendreBasisSpec) -> LegendreBasisSpec:
    """Return the formal-adjoint source basis matching target *basis*."""
    if basis.pde_terms is not None:
        terms_d = dict(basis.pde_terms)
        if not is_self_adjoint_pde(terms_d):
            adj_key = _quantize_pde_terms(adjoint_pde_terms(terms_d), basis.dim)
            return _build_legendre_basis_general_cached(
                basis.order, adj_key, basis.dim
            )
    elif basis.shift_vec is not None:
        neg_shift = tuple(-c for c in basis.shift_vec)
        return _build_legendre_basis_cached(
            basis.order,
            basis.pde_order,
            _quantize_sigma(basis.sigma_b),
            neg_shift,
            basis.dim,
        )
    return basis


def build_legendre_m2l_matrices(
    parsed: ParsedTaylorKernel,
    basis: LegendreBasisSpec,
    d_arr: np.ndarray,
    *,
    source_basis: LegendreBasisSpec | None = None,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact M2L matrices ``T_all (M, n_modes_tgt, n_modes_src)`` in the
    orthonormal :class:`LegendreBasisSpec` with zero monomials and zero
    high-order derivatives.

    Satisfies :math:`G(b(\\mathbf{d}_m + \\mathbf{v} - \\mathbf{u})) \\approx
    \\mathbf{B}_{\\text{tgt}}(\\mathbf{v})^T\\, T_{\\text{all}}[m]\\,
    \\mathbf{B}_{\\text{src}}(\\mathbf{u})`. For non-self-adjoint PDEs (such as
    convection--diffusion :math:`\\Delta + \\mathbf{v}\\cdot\\nabla - \\sigma`),
    when *source_basis* is ``None``, automatically uses the formal adjoint basis
    :math:`\\ker(\\mathcal{L}^*)` on the source side.
    """
    if parsed.dim != basis.dim:
        raise ValueError(
            f"parsed.dim={parsed.dim} does not match basis.dim={basis.dim}"
        )
    src_basis = (
        _resolve_source_basis(basis) if source_basis is None else source_basis
    )
    if src_basis.dim != basis.dim:
        raise ValueError(
            f"source_basis.dim={src_basis.dim} does not match basis.dim={basis.dim}"
        )
    d_f64 = np.ascontiguousarray(d_arr, dtype=np.float64)
    m_offs = int(d_f64.shape[0])
    pts_t, v_pinv_t = _collocation_for_basis(basis)
    if src_basis is basis:
        pts_s, v_pinv_s = pts_t, v_pinv_t
    else:
        pts_s, v_pinv_s = _collocation_for_basis(src_basis)
    dt = (
        np.complex128
        if (parsed.is_complex or basis.is_complex or src_basis.is_complex)
        else np.float64
    )
    t_all = np.empty((m_offs, basis.n_modes, src_basis.n_modes), dtype=dt)
    b_ext = float(box_extent)
    delta_pts = pts_t[:, None, :] - pts_s[None, :, :]  # (Ns_t, Ns_s, d)
    v_pinv_s_t = v_pinv_s.T
    for m_i in range(m_offs):
        disp = b_ext * (d_f64[m_i][None, None, :] + delta_pts)
        g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
        t_all[m_i] = (v_pinv_t @ g_mat) @ v_pinv_s_t
    return np.ascontiguousarray(t_all)


def eval_legendre_m2p_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: LegendreBasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free M2P matrix ``(N_pts, n_modes)`` mapping Legendre
    multipoles to target displacements *w_pts* (in dimensionless box units).
    """
    pts, v_pinv = _collocation_for_basis(basis)
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (w_f64[:, None, :] - pts[None, :, :])
    dt = np.complex128 if (parsed.is_complex or basis.is_complex) else np.float64
    g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    return np.ascontiguousarray(g_mat @ v_pinv.T)


def eval_legendre_p2l_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: LegendreBasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free P2L matrix ``(n_modes, N_pts)`` mapping source
    displacements *w_pts* (in dimensionless box units) to Legendre locals.
    """
    pts, v_pinv = _collocation_for_basis(basis)
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (pts[:, None, :] - w_f64[None, :, :])
    dt = np.complex128 if (parsed.is_complex or basis.is_complex) else np.float64
    g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    return np.ascontiguousarray(v_pinv @ g_mat)


def _compress_cone_pair_svd_unblocked(
    t_all: np.ndarray,
    tol: float,
) -> SVDConePairOps:
    """Compress full signed cone M2L matrices ``t_all (n_offs, n_m, n_m)``
    via unblocked SVD (used when mixed derivatives or convection break
    axis-reflection parity).
    """
    _, n_modes, _ = t_all.shape
    is_cplx = np.iscomplexobj(t_all)
    dt = np.complex128 if is_cplx else np.float64

    m_left = t_all.transpose(1, 0, 2).reshape(n_modes, -1)
    r_left = np.asarray(np.linalg.qr(m_left.conj().T, mode="r"))
    u_raw, su, _ = np.linalg.svd(r_left.conj().T, full_matrices=False)

    m_right = t_all.transpose(2, 0, 1).reshape(n_modes, -1).conj()
    r_right = np.asarray(np.linalg.qr(m_right.conj().T, mode="r"))
    v_raw, sv, _ = np.linalg.svd(r_right.conj().T, full_matrices=False)

    thresh_u = 0.025 * float(tol) * max(float(su[0]) if su.size else 0.0, 1e-300)
    thresh_v = 0.025 * float(tol) * max(float(sv[0]) if sv.size else 0.0, 1e-300)
    r_u = max(1, int(np.sum(su > thresh_u)))
    r_v = max(1, int(np.sum(sv > thresh_v)))
    rank = max(r_u, r_v)

    u_mat = np.zeros((n_modes, rank), dtype=dt)
    v_mat = np.zeros((n_modes, rank), dtype=dt)
    u_mat[:, :r_u] = u_raw[:, :r_u]
    v_mat[:, :r_v] = v_raw[:, :r_v]

    c_quad = np.ascontiguousarray(
        u_mat.conj().T[None, :, :] @ t_all @ v_mat[None, :, :], dtype=dt
    )
    t_rec = u_mat[None, :, :] @ c_quad @ v_mat.conj().T[None, :, :]
    max_rel_err = float(
        np.max(
            np.linalg.norm(t_all - t_rec, axis=(1, 2))
            / np.maximum(np.linalg.norm(t_all, axis=(1, 2)), 1e-300)
        )
    )
    ones_r = np.ones(rank, dtype=np.float64)
    u_sx = ones_r.copy()
    u_sy = ones_r.copy()
    u_sz = ones_r.copy()
    v_sx = ones_r.copy()
    v_sy = ones_r.copy()
    v_sz = ones_r.copy()
    for arr in (u_mat, v_mat, c_quad, u_sx, u_sy, u_sz, v_sx, v_sy, v_sz):
        arr.setflags(write=False)
    return SVDConePairOps(
        rank=rank,
        u_mat=u_mat,
        v_mat=v_mat,
        c_quad=c_quad,
        u_sgn_x=u_sx,
        u_sgn_y=u_sy,
        u_sgn_z=u_sz,
        v_sgn_x=v_sx,
        v_sgn_y=v_sy,
        v_sgn_z=v_sz,
        max_rel_err=max_rel_err,
    )


def _kernel_has_axis_refl_symmetry(parsed: ParsedTaylorKernel) -> bool:
    """Return whether *parsed* has definite even/odd symmetry along every axis."""
    if parsed.is_isotropic or parsed.kind in ("stokeslet", "elasticity"):
        return True
    if parsed.dim == 1:
        return parsed.is_isotropic
    try:
        symbolic_kernel_axis_refl_signs(parsed)
    except ValueError:
        return False
    return True


@lru_cache(maxsize=64)
def _build_legendre_svd_ops_cached(
    order: int,
    parsed: ParsedTaylorKernel,
    tol_key: float,
    box_extent_key: float,
    pde_terms_phys_key: tuple[tuple[tuple[int, ...], complex], ...] | None = None,
) -> SVDOperators:
    """Build and cache :class:`SVDOperators` in the orthonormal Legendre basis."""
    d = parsed.dim
    p = int(order)
    sigma_b = parsed.sigma_at_extent(box_extent_key)
    if pde_terms_phys_key is not None:
        scaled_0 = normalize_pde_terms(
            dict(pde_terms_phys_key), dim=d, box_extent=box_extent_key
        )
        scaled_key_0 = _quantize_pde_terms(scaled_0, d)
        basis = _build_legendre_basis_general_cached(p, scaled_key_0, d)
        if not is_self_adjoint_pde(scaled_0):
            adj_key_0: tuple[tuple[tuple[int, ...], complex], ...] | None = (
                _quantize_pde_terms(adjoint_pde_terms(scaled_0), d)
            )
        else:
            adj_key_0 = scaled_key_0
    else:
        scaled_key_0 = None
        adj_key_0 = None
        basis = build_legendre_basis(
            p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=d
        )

    use_full_signed = False
    if pde_terms_phys_key is not None:
        use_full_signed = (
            (not basis.has_full_orthant_parity)
            or (adj_key_0 != scaled_key_0)
            or (not _kernel_has_axis_refl_symmetry(parsed))
        )
    elif d == 1 and not parsed.is_isotropic:
        use_full_signed = False
    elif (
        not parsed.is_isotropic
        and parsed.kind == "symbolic"
        and d in (2, 3)
        and not _kernel_has_axis_refl_symmetry(parsed)
    ):
        use_full_signed = True

    q_offs = _canonical_quadrant_offsets(d)
    if use_full_signed:
        cone_offs, _, _ = canonical_list2_cone_tables(d)
        cps_full: list[SVDConePairOps] = []
        for ax in range(d):
            pk_ax = _rotate_parsed_kernel_for_axis(parsed, ax)
            if scaled_key_0 is not None:
                bas_tgt_ax = _build_legendre_basis_general_cached(
                    p, _rotate_pde_terms(scaled_key_0, ax, d), d
                )
                assert adj_key_0 is not None
                bas_src_ax = (
                    bas_tgt_ax
                    if adj_key_0 == scaled_key_0
                    else _build_legendre_basis_general_cached(
                        p, _rotate_pde_terms(adj_key_0, ax, d), d
                    )
                )
            else:
                bas_tgt_ax = basis
                bas_src_ax = basis
            offs_pos = cone_offs[2 * ax].astype(np.float64)
            offs_neg = cone_offs[2 * ax + 1].astype(np.float64).copy()
            offs_neg[:, -1] *= -1.0
            all_offs = np.ascontiguousarray(np.vstack([offs_pos, offs_neg]))
            t_all = build_legendre_m2l_matrices(
                pk_ax,
                bas_tgt_ax,
                all_offs,
                source_basis=bas_src_ax,
                box_extent=box_extent_key,
            )
            cps_full.append(_compress_cone_pair_svd_unblocked(t_all, tol_key))
        cone_pairs: tuple[SVDConePairOps, ...] = tuple(cps_full)
    elif d == 1 and not parsed.is_isotropic:
        q_offs = np.ascontiguousarray([[2], [3], [-2], [-3]], dtype=np.int32)
        t_quad = build_legendre_m2l_matrices(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)  # type: ignore[arg-type]
        cone_pairs = (cp0,)
    elif parsed.is_isotropic and scaled_key_0 is None:
        t_quad = build_legendre_m2l_matrices(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)  # type: ignore[arg-type]
        cone_pairs = tuple(cp0 for _ in range(d))
    else:
        if parsed.kind == "symbolic" and d in (2, 3):
            symbolic_kernel_axis_refl_signs(parsed)
        cps: list[SVDConePairOps] = []
        for ax in range(d):
            pk_ax = _rotate_parsed_kernel_for_axis(parsed, ax)
            if scaled_key_0 is not None:
                bas_ax = _build_legendre_basis_general_cached(
                    p, _rotate_pde_terms(scaled_key_0, ax, d), d
                )
            else:
                bas_ax = basis
            t_quad_ax = build_legendre_m2l_matrices(
                pk_ax, bas_ax, q_offs.astype(np.float64), box_extent=box_extent_key
            )
            cps.append(_compress_cone_pair_svd(t_quad_ax, bas_ax, tol_key))  # type: ignore[arg-type]
        cone_pairs = tuple(cps)

    dummy_v = np.zeros((1, 1), dtype=np.float64)
    dummy_c = np.zeros((1, 1), dtype=np.int32)
    if d == 3:
        if scaled_key_0 is not None:
            assert adj_key_0 is not None
            w_tgt_z2y, w_tgt_z2x, _, _ = _build_legendre_axis_swaps_general_cached(
                p, scaled_key_0, 3
            )
            if adj_key_0 == scaled_key_0:
                w_src_z2y, w_src_z2x = w_tgt_z2y, w_tgt_z2x
            else:
                w_src_z2y, w_src_z2x, _, _ = (
                    _build_legendre_axis_swaps_general_cached(p, adj_key_0, 3)
                )
        else:
            w_tgt_z2y, w_tgt_z2x, _, _ = build_legendre_axis_swaps(
                p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=3
            )
            w_src_z2y, w_src_z2x = w_tgt_z2y, w_tgt_z2x
        sw_z2y_v, sw_z2y_c = pack_sparse_block_verified(
            w_src_z2y,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_z2y",
        )
        sw_z2x_v, sw_z2x_c = pack_sparse_block_verified(
            w_src_z2x,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_z2x",
        )
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_verified(
            w_tgt_z2y.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_y2z_t",
        )
        sw_x2z_tv, sw_x2z_tc = pack_sparse_block_verified(
            w_tgt_z2x.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_x2z_t",
        )
    elif d == 2:
        if scaled_key_0 is not None:
            assert adj_key_0 is not None
            w_tgt_y2x, _ = _build_legendre_axis_swaps_general_cached(
                p, scaled_key_0, 2
            )
            if adj_key_0 == scaled_key_0:
                w_src_y2x = w_tgt_y2x
            else:
                w_src_y2x, _ = _build_legendre_axis_swaps_general_cached(
                    p, adj_key_0, 2
                )
        else:
            w_tgt_y2x, _ = build_legendre_axis_swaps(
                p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=2
            )
            w_src_y2x = w_tgt_y2x
        sw_z2y_v, sw_z2y_c = pack_sparse_block_verified(
            w_src_y2x,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_y2x",
        )
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_verified(
            w_tgt_y2x.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_x2y_t",
        )
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()
    else:
        sw_z2y_v, sw_z2y_c = dummy_v.copy(), dummy_c.copy()
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_y2z_tv, sw_y2z_tc = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()

    for arr in (
        q_offs,
        sw_z2y_v,
        sw_z2y_c,
        sw_z2x_v,
        sw_z2x_c,
        sw_y2z_tv,
        sw_y2z_tc,
        sw_x2z_tv,
        sw_x2z_tc,
    ):
        arr.setflags(write=False)

    return SVDOperators(
        basis=basis,  # type: ignore[arg-type]
        parsed=parsed,
        tol=tol_key,
        is_complex=parsed.is_complex or basis.is_complex,
        cone_pair_ops=cone_pairs,
        swap_z2y_val=sw_z2y_v,
        swap_z2y_col=sw_z2y_c,
        swap_z2x_val=sw_z2x_v,
        swap_z2x_col=sw_z2x_c,
        swap_y2z_t_val=sw_y2z_tv,
        swap_y2z_t_col=sw_y2z_tc,
        swap_x2z_t_val=sw_x2z_tv,
        swap_x2z_t_col=sw_x2z_tc,
        quad_offsets=q_offs,
        dim=d,
        full_signed_cones=use_full_signed,
    )


def build_legendre_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None = None,
) -> SVDOperators:
    """Return cached
    :class:`~volumential.fmm.taylor_m2l.operators.SVDOperators` constructed in
    the orthonormal :class:`LegendreBasisSpec` (supporting arbitrary
    constant-coefficient PDEs via *pde_terms_phys*).
    """
    terms_key = (
        _quantize_pde_terms(pde_terms_phys, parsed.dim)
        if pde_terms_phys is not None
        else None
    )
    eff_ext = (
        1.0
        if (parsed.is_homogeneous and terms_key is None)
        else float(f"{float(box_extent):.12g}")
    )
    return _build_legendre_svd_ops_cached(
        int(order), parsed, float(f"{float(tol):.6g}"), eff_ext, terms_key
    )


# ---------------------------------------------------------------------------
# 7. Per-Level Adaptive Order p(L) & Basis Auto-Switch Policy
# ---------------------------------------------------------------------------


def select_adaptive_orders_by_level(
    nlevels: int,
    root_extent: float,
    *,
    tol: float,
    kind: str = "laplace",
    param: float = 0.0,
    dim: int = 3,
    min_order: int = 4,
    max_order: int = 48,
) -> tuple[int, ...]:
    """Select per-level expansion orders :math:`p(L)` for ``L = 0..nlevels-1``.

    Uses the Helmholtz excess-bandwidth law
    :math:`p(L) \\approx p_0(\\varepsilon) + \\lceil c_1 k H_L +
    c_2 (k H_L)^{1/3} \\log_{10}(1/\\varepsilon) \\rceil` so fine leaves keep
    small :math:`p` while coarse levels scale smoothly with optical box size
    :math:`k H_L`.
    """
    nlev = int(nlevels)
    if nlev < 1:
        raise ValueError(f"nlevels must be >= 1, got {nlevels!r}")
    d = _check_taylor_dim(dim)
    tol_f = max(float(tol), 1e-13)
    log_eps = max(2.0, -math.log10(tol_f))
    p_lap = select_taylor_m2l_order(tol_f, kind="laplace", param_b=0.0, dim=d)

    orders: list[int] = []
    for lev in range(nlev):
        # Levels 0 and 1 never participate in M2L; cap them to level 2's order
        eff_lev = max(lev, min(2, nlev - 1))
        h_l = float(root_extent) * (0.5**eff_lev)
        kb = abs(float(param)) * h_l
        if kind == "helmholtz" and kb > 0.0:
            # Rokhlin excess-bandwidth rule for box circumradius R = sqrt(d)/2 * H_L
            kr = 0.5 * math.sqrt(float(d)) * kb
            extra = math.ceil(1.15 * kr + 0.35 * (kr ** (1.0 / 3.0)) * log_eps)
            p_l = p_lap + extra
        elif kind == "yukawa" and kb > 0.5:
            p_l = p_lap + min(8, math.ceil(0.35 * kb))
        else:
            p_l = p_lap
        orders.append(max(int(min_order), min(int(max_order), int(p_l))))
    return tuple(orders)


#: Default switch order :math:`p^*` above which ``basis="auto"`` selects
#: ``"legendre"`` over ``"monomial"`` (calibrated empirically on 3D AVX-512 CPU:
#: at :math:`p \ge 18`, monomial swap conditioning exceeds :math:`5\times 10^6`
#: while Legendre delivers 75x--850x higher accuracy at ~1% wall-clock overhead).
AUTO_LEGENDRE_ORDER_THRESHOLD: int = 18

#: Default dimensionless wavenumber :math:`kb^*` above which ``basis="auto"``
#: selects ``"legendre"`` over ``"monomial"`` (calibrated across 2D/3D Helmholtz
#: :math:`kH \in [0, 16]`).
AUTO_LEGENDRE_KB_THRESHOLD: float = 3.0


def resolve_basis_kind(
    basis: str,
    *,
    max_order: int,
    max_param_b: float = 0.0,
    tol: float = 1e-9,
    has_adaptive_orders: bool = False,
    has_custom_pde: bool = False,
    pde: Any = None,
    dim: int = 3,
    pde_kwargs: dict[str, Any] | None = None,
) -> str:
    """Resolve ``basis in ('monomial', 'legendre', 'recurrence', 'auto')``
    into a concrete basis kind.

    When ``basis == "auto"`` and a 2D/3D *pde* descriptor is supplied,
    delegates to :func:`~volumential.fmm.pde_recurrence.symmetry.select_pde_basis`
    to choose ``"recurrence"`` for symmetric PDEs up to :math:`p \\le 36` in 3D
    (or any :math:`p` in 2D) and ``"legendre"`` for non-symmetric PDEs or
    :math:`p > 36` in 3D. When *pde* is ``None`` (or ``dim == 1``), preserves
    the legacy monomial/Legendre heuristic for backward compatibility.
    """
    b = str(basis).strip().lower()
    if b in ("monomial", "legendre", "recurrence"):
        return b
    if b != "auto":
        raise ValueError(
            f"unknown basis={basis!r}; expected 'monomial', 'legendre', "
            f"'recurrence', or 'auto'"
        )
    if pde is not None and int(dim) in (2, 3):
        from volumential.fmm.pde_recurrence.symmetry import select_pde_basis

        return select_pde_basis(
            pde,
            order=int(max_order),
            dim=int(dim),
            domain="cube",
            **(pde_kwargs or {}),
        )
    if (
        has_custom_pde
        or has_adaptive_orders
        or int(max_order) >= AUTO_LEGENDRE_ORDER_THRESHOLD
        or float(max_param_b) >= AUTO_LEGENDRE_KB_THRESHOLD
        or float(tol) < 1e-10
    ):
        return "legendre"
    return "monomial"
