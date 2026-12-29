# SPDX-License-Identifier: MIT
"""Orthonormal PDE-conforming Legendre basis construction and evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.linalg import lapack as scipy_lapack, qr as scipy_qr

from volumential.fmm.taylor_m2l.basis import (
    _canonical_full_multi_indices,
    _check_taylor_dim,
    _quantize_sigma,
)
from volumential.fmm.taylor_m2l.legendre_basis._ops_1d import (
    LegendreBasisSpec,
    _quantize_pde_terms,
    _quantize_shift_vec,
    detect_pde_parity_axes,
    legendre_diff_matrix_1d,
    legendre_diff_power_1d,
    normalize_pde_terms,
    parse_symbolic_pde,
    pde_order_from_terms,
)


def _qr_nullspace_trailing(l_blk: np.ndarray, nf: int) -> np.ndarray:
    """Compute the trailing *nf* orthonormal nullspace columns of ``l_blk``
    ``(mr, nb)`` (with ``nf = nb - mr``) via fast LAPACK ``geqrf + ormqr``.

    Avoids forming the full ``nb x nb`` Householder ``Q`` matrix, yielding a
    3--5x speedup over ``np.linalg.qr(..., mode='complete')`` while maintaining
    machine-precision orthogonality even at :math:`p = 48`.
    """
    mr, nb = int(l_blk.shape[0]), int(l_blk.shape[1])
    is_cplx = np.iscomplexobj(l_blk)
    dt = np.complex128 if is_cplx else np.float64
    if mr == 0:
        return np.eye(nb, dtype=dt)
    # Row-normalize so every PDE row contributes uniformly to Householder QR
    row_norms = np.linalg.norm(l_blk, axis=1, keepdims=True)
    l_norm = l_blk / np.maximum(row_norms, 1e-300)
    a_t = np.asfortranarray(l_norm.conj().T, dtype=dt)  # (nb, mr)

    # Raw QR + ormqr/unmqr applied only to the trailing [0; I_nf] block
    qr_raw: Any = scipy_qr(a_t, mode="raw", check_finite=False)
    h_mat, tau = qr_raw[0]
    c_rhs = np.zeros((nb, nf), dtype=dt, order="F")
    c_rhs[mr:, :] = np.eye(nf, dtype=dt)
    if is_cplx:
        unmqr: Any = scipy_lapack.get_lapack_funcs("unmqr", (h_mat, tau, c_rhs))
        _, work_res, _ = unmqr("L", "N", h_mat, tau, c_rhs, lwork=-1)
        lwork = max(int(np.real(work_res[0])), 1)
        q_null, _, info = unmqr("L", "N", h_mat, tau, c_rhs, lwork=lwork)
    else:
        ormqr: Any = scipy_lapack.get_lapack_funcs("ormqr", (h_mat, tau, c_rhs))
        _, work_res, _ = ormqr("L", "N", h_mat, tau, c_rhs, lwork=-1)
        lwork = max(int(np.real(work_res[0])), 1)
        q_null, _, info = ormqr("L", "N", h_mat, tau, c_rhs, lwork=lwork)
    if info != 0:
        # Fallback to full Householder QR if LAPACK workspace query fails
        q_full, _ = np.linalg.qr(a_t, mode="complete")
        return np.ascontiguousarray(q_full[:, mr:], dtype=dt)
    return np.ascontiguousarray(q_null, dtype=dt)


def _align_constant_mode_first(q_blk: np.ndarray) -> np.ndarray:
    """Rotate orthonormal block ``q_blk`` (in ``par=0`` where ``e_0`` lies in
    ``span(q_blk)``) so column 0 is exactly ``e_0 = [1, 0, ..., 0]^T``.
    """
    nf = int(q_blk.shape[1])
    if nf == 0:
        return q_blk
    # Project e_0 into q_blk coordinates: u = q_blk^H e_0 = q_blk[0, :].conj()
    u = q_blk[0, :].conj().copy()
    nrm = float(np.linalg.norm(u))
    if abs(nrm - 1.0) > 1e-10:
        return q_blk
    # Householder reflection H mapping u -> [1, 0, ..., 0]^T in C^nf
    alpha = u[0]
    phase = 1.0 if abs(alpha) < 1e-30 else (alpha / abs(alpha))
    v = u.copy()
    v[0] = v[0] + phase * nrm
    vnrm2 = float(np.real(np.vdot(v, v)))
    if vnrm2 < 1e-30:
        out = q_blk.copy()
        out[:, 0] *= phase.conjugate()
        return out
    # Apply right-multiplication by H = I - 2 v v^H / ||v||^2
    q_rot = q_blk - (2.0 / vnrm2) * np.outer(q_blk @ v, v.conj())
    # Fix global phase so q_rot[0, 0] == +1.0
    if abs(q_rot[0, 0]) > 1e-30:
        q_rot[:, 0] *= np.conj(q_rot[0, 0]) / abs(q_rot[0, 0])
    # Clean roundoff on column 0
    q_rot[0, 0] = 1.0
    q_rot[1:, 0] = 0.0
    q_rot[0, 1:] = 0.0
    return q_rot


def _assemble_pde_block_rows(
    ids_arr: np.ndarray,
    row_mask: np.ndarray,
    col_mask: np.ndarray,
    p: int,
    d: int,
    pde_order: int,
    sigma_b: float,
    shift_vec: tuple[complex, ...] | None,
    d1: np.ndarray,
    d2: np.ndarray,
    d4: np.ndarray | None,
    is_complex: bool,
) -> np.ndarray:
    """Assemble PDE constraint submatrix ``L_blk (mr, nb)`` for one parity block."""
    dt = np.complex128 if is_complex else np.float64
    mr = int(row_mask.size)
    nb = int(col_mask.size)
    l_blk = np.zeros((mr, nb), dtype=dt)
    c_ids = ids_arr[col_mask]
    r_ids = ids_arr[row_mask]

    if d == 1:
        c_map_1 = {int(c_ids[j, 0]): j for j in range(nb)}
        a0 = shift_vec[0] if shift_vec is not None else 0.0j
        for i in range(mr):
            a = int(r_ids[i, 0])
            if pde_order == 2:
                if sigma_b != 0.0:
                    l_blk[i, c_map_1[a]] -= sigma_b
                for a2 in range(a + 2, p + 1, 2):
                    j = c_map_1.get(a2)
                    if j is not None:
                        l_blk[i, j] += d2[a, a2]
                if a0 != 0.0:
                    a0_val = a0 if is_complex else float(a0.real)
                    for a2 in range(a + 1, p + 1, 2):
                        j = c_map_1.get(a2)
                        if j is not None:
                            l_blk[i, j] += 2.0 * a0_val * d1[a, a2]
            else:
                assert d4 is not None
                for a2 in range(a + 4, p + 1, 2):
                    j = c_map_1.get(a2)
                    if j is not None:
                        l_blk[i, j] += d4[a, a2]
        return l_blk

    if d == 2:
        c_map_2 = {(int(c_ids[j, 0]), int(c_ids[j, 1])): j for j in range(nb)}
        ax_sh = shift_vec[0] if shift_vec is not None else 0.0j
        ay_sh = shift_vec[1] if shift_vec is not None else 0.0j
        for i in range(mr):
            a, b = int(r_ids[i, 0]), int(r_ids[i, 1])
            if pde_order == 2:
                if sigma_b != 0.0:
                    l_blk[i, c_map_2[(a, b)]] -= sigma_b
                for a2 in range(a + 2, p - b + 1, 2):
                    j = c_map_2.get((a2, b))
                    if j is not None:
                        l_blk[i, j] += d2[a, a2]
                for b2 in range(b + 2, p - a + 1, 2):
                    j = c_map_2.get((a, b2))
                    if j is not None:
                        l_blk[i, j] += d2[b, b2]
                if ax_sh != 0.0:
                    sh_v = ax_sh if is_complex else float(ax_sh.real)
                    for a2 in range(a + 1, p - b + 1, 2):
                        j = c_map_2.get((a2, b))
                        if j is not None:
                            l_blk[i, j] += 2.0 * sh_v * d1[a, a2]
                if ay_sh != 0.0:
                    sh_v = ay_sh if is_complex else float(ay_sh.real)
                    for b2 in range(b + 1, p - a + 1, 2):
                        j = c_map_2.get((a, b2))
                        if j is not None:
                            l_blk[i, j] += 2.0 * sh_v * d1[b, b2]
            else:
                assert d4 is not None
                for a2 in range(a + 4, p - b + 1, 2):
                    j = c_map_2.get((a2, b))
                    if j is not None:
                        l_blk[i, j] += d4[a, a2]
                for b2 in range(b + 4, p - a + 1, 2):
                    j = c_map_2.get((a, b2))
                    if j is not None:
                        l_blk[i, j] += d4[b, b2]
                for a2 in range(a + 2, p - b - 1, 2):
                    da = 2.0 * d2[a, a2]
                    for b2 in range(b + 2, p - a2 + 1, 2):
                        j = c_map_2.get((a2, b2))
                        if j is not None:
                            l_blk[i, j] += da * d2[b, b2]
        return l_blk

    # 3D
    c_map_3 = {
        (int(c_ids[j, 0]), int(c_ids[j, 1]), int(c_ids[j, 2])): j for j in range(nb)
    }
    sh0 = shift_vec[0] if shift_vec is not None else 0.0j
    sh1 = shift_vec[1] if shift_vec is not None else 0.0j
    sh2 = shift_vec[2] if shift_vec is not None else 0.0j
    for i in range(mr):
        a, b, g = int(r_ids[i, 0]), int(r_ids[i, 1]), int(r_ids[i, 2])
        if pde_order == 2:
            if sigma_b != 0.0:
                l_blk[i, c_map_3[(a, b, g)]] -= sigma_b
            for a2 in range(a + 2, p - b - g + 1, 2):
                j = c_map_3.get((a2, b, g))
                if j is not None:
                    l_blk[i, j] += d2[a, a2]
            for b2 in range(b + 2, p - a - g + 1, 2):
                j = c_map_3.get((a, b2, g))
                if j is not None:
                    l_blk[i, j] += d2[b, b2]
            for g2 in range(g + 2, p - a - b + 1, 2):
                j = c_map_3.get((a, b, g2))
                if j is not None:
                    l_blk[i, j] += d2[g, g2]
            if sh0 != 0.0:
                sv = sh0 if is_complex else float(sh0.real)
                for a2 in range(a + 1, p - b - g + 1, 2):
                    j = c_map_3.get((a2, b, g))
                    if j is not None:
                        l_blk[i, j] += 2.0 * sv * d1[a, a2]
            if sh1 != 0.0:
                sv = sh1 if is_complex else float(sh1.real)
                for b2 in range(b + 1, p - a - g + 1, 2):
                    j = c_map_3.get((a, b2, g))
                    if j is not None:
                        l_blk[i, j] += 2.0 * sv * d1[b, b2]
            if sh2 != 0.0:
                sv = sh2 if is_complex else float(sh2.real)
                for g2 in range(g + 1, p - a - b + 1, 2):
                    j = c_map_3.get((a, b, g2))
                    if j is not None:
                        l_blk[i, j] += 2.0 * sv * d1[g, g2]
        else:
            assert d4 is not None
            for a2 in range(a + 4, p - b - g + 1, 2):
                j = c_map_3.get((a2, b, g))
                if j is not None:
                    l_blk[i, j] += d4[a, a2]
            for b2 in range(b + 4, p - a - g + 1, 2):
                j = c_map_3.get((a, b2, g))
                if j is not None:
                    l_blk[i, j] += d4[b, b2]
            for g2 in range(g + 4, p - a - b + 1, 2):
                j = c_map_3.get((a, b, g2))
                if j is not None:
                    l_blk[i, j] += d4[g, g2]
            for a2 in range(a + 2, p - b - g - 1, 2):
                da = 2.0 * d2[a, a2]
                for b2 in range(b + 2, p - a2 - g + 1, 2):
                    j = c_map_3.get((a2, b2, g))
                    if j is not None:
                        l_blk[i, j] += da * d2[b, b2]
                for g2 in range(g + 2, p - a2 - b + 1, 2):
                    j = c_map_3.get((a2, b, g2))
                    if j is not None:
                        l_blk[i, j] += da * d2[g, g2]
            for b2 in range(b + 2, p - a - g - 1, 2):
                db = 2.0 * d2[b, b2]
                for g2 in range(g + 2, p - a - b2 + 1, 2):
                    j = c_map_3.get((a, b2, g2))
                    if j is not None:
                        l_blk[i, j] += db * d2[g, g2]
    return l_blk


def _assemble_general_pde_block_rows(
    ids_arr: np.ndarray,
    row_mask: np.ndarray,
    col_mask: np.ndarray,
    p: int,
    d: int,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    is_complex: bool,
) -> np.ndarray:
    """Assemble arbitrary constant-coefficient PDE constraint submatrix
    ``L_blk (mr, nb)`` for one reflection-parity block using cached 1D
    differentiation powers :func:`legendre_diff_power_1d`.
    """
    dt = np.complex128 if is_complex else np.float64
    mr = int(row_mask.size)
    nb = int(col_mask.size)
    l_blk = np.zeros((mr, nb), dtype=dt)
    if mr == 0 or nb == 0 or not pde_terms_key:
        return l_blk

    r_ids = ids_arr[row_mask]
    c_ids = ids_arr[col_mask]
    max_abs = max(abs(c) for _, c in pde_terms_key)
    inv_scale = 1.0 / max(max_abs, 1e-300)

    # Pre-fetch all needed 1D differentiation matrix powers
    needed_k = {int(b) for beta, _ in pde_terms_key for b in beta if b > 0}
    d_pows = {k: legendre_diff_power_1d(p, k) for k in needed_k}
    norm_terms = [
        (
            beta,
            (c * inv_scale) if is_complex else float(c.real * inv_scale),
        )
        for beta, c in pde_terms_key
    ]

    # Chunk rows so peak temporary working memory stays <= 16 MB
    chunk = max(1, 2_000_000 // max(nb, 1))
    for r0 in range(0, mr, chunk):
        r1 = min(mr, r0 + chunk)
        r_sub = r_ids[r0:r1]
        for beta, coeff in norm_terms:
            b0 = beta[0]
            if b0 == 0:
                term = (r_sub[:, 0:1] == c_ids[None, :, 0]).astype(np.float64)
            else:
                term = d_pows[b0][np.ix_(r_sub[:, 0], c_ids[:, 0])]
            for ax in range(1, d):
                ba = beta[ax]
                if ba == 0:
                    term = term * (r_sub[:, ax : ax + 1] == c_ids[None, :, ax])
                else:
                    term = term * d_pows[ba][np.ix_(r_sub[:, ax], c_ids[:, ax])]
            l_blk[r0:r1] += coeff * term
    return l_blk


@lru_cache(maxsize=256)
def _build_legendre_basis_general_cached(
    order: int,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    dim: int = 3,
) -> LegendreBasisSpec:
    """Build and cache a :class:`LegendreBasisSpec` for an arbitrary
    constant-coefficient linear PDE
    :math:`\\mathcal{L}(\\partial) = \\sum c_{\\boldsymbol{\\beta}}
    \\partial^{\\boldsymbol{\\beta}}`.
    """
    d = _check_taylor_dim(dim)
    p = int(order)
    full_ids = _canonical_full_multi_indices(p, dim=d)
    full_idx = {mi: i for i, mi in enumerate(full_ids)}
    ids_arr = np.asarray(full_ids, dtype=np.int32)
    degs_full = np.sum(ids_arr, axis=1).astype(np.int32)
    n_full = len(full_ids)

    terms_dict = dict(pde_terms_key)
    pde_order = pde_order_from_terms(terms_dict)
    is_complex = any(abs(c.imag) > 0.0 for _, c in pde_terms_key)
    dt = np.complex128 if is_complex else np.float64
    sym_axes, flip_mask = detect_pde_parity_axes(terms_dict, d)

    if pde_order == 0 or p < pde_order:
        q_mat = np.eye(n_full, dtype=dt)
        parities = np.zeros(n_full, dtype=np.int32)
        for ax in sym_axes:
            parities |= (ids_arr[:, ax] & 1) << ax
        b_norms = np.ones(n_full, dtype=np.float64)
        for arr in (q_mat, parities, degs_full, b_norms):
            arr.setflags(write=False)
        return LegendreBasisSpec(
            order=p,
            pde_order=int(pde_order),
            sigma_b=0.0,
            shift_vec=None,
            full_ids=full_ids,
            full_idx=full_idx,
            q_mat=q_mat,
            parities=parities,
            degrees=degs_full,
            b_norms=b_norms,
            is_complex=is_complex,
            dim=d,
            pde_terms=pde_terms_key,
            parity_axes=sym_axes,
        )

    n_blocks = 1 << len(sym_axes)
    blk_codes = np.zeros(n_full, dtype=np.int32)
    for bit_i, ax in enumerate(sym_axes):
        blk_codes |= (ids_arr[:, ax] & 1) << bit_i

    n_modes = int(np.sum(degs_full > p - pde_order))
    q_mat = np.zeros((n_full, n_modes), dtype=dt)
    q_pars = np.zeros(n_modes, dtype=np.int32)
    q_degs = np.zeros(n_modes, dtype=np.int32)
    has_zero_term = abs(terms_dict.get((0,) * d, 0.0j)) > 0.0

    col_off = 0
    for code in range(n_blocks):
        col_mask = np.flatnonzero(blk_codes == code)
        row_code = code ^ flip_mask
        row_pool = np.flatnonzero(blk_codes == row_code)
        row_mask = row_pool[degs_full[row_pool] <= p - pde_order]
        nb = int(col_mask.size)
        mr = int(row_mask.size)
        nf = nb - mr
        if nf <= 0:
            continue
        if mr == 0:
            q_blk = np.eye(nb, dtype=dt)
        else:
            l_blk = _assemble_general_pde_block_rows(
                ids_arr, row_mask, col_mask, p, d, pde_terms_key, is_complex
            )
            q_blk = _qr_nullspace_trailing(l_blk, nf)
            if (
                code == 0
                and flip_mask == 0
                and not has_zero_term
                and int(col_mask[0]) == 0
            ):
                q_blk = _align_constant_mode_first(q_blk)

        q_mat[col_mask, col_off : col_off + nf] = q_blk
        par_val = 0
        for bit_i, ax in enumerate(sym_axes):
            if (code >> bit_i) & 1:
                par_val |= 1 << ax
        q_pars[col_off : col_off + nf] = par_val
        col_degs = degs_full[col_mask]
        for j in range(nf):
            nz_j = np.abs(q_blk[:, j]) > 1e-12
            q_degs[col_off + j] = int(np.max(col_degs[nz_j])) if np.any(nz_j) else 0
        col_off += nf

    b_norms = np.ones(n_modes, dtype=np.float64)
    for arr in (q_mat, q_pars, q_degs, b_norms):
        arr.setflags(write=False)

    return LegendreBasisSpec(
        order=p,
        pde_order=int(pde_order),
        sigma_b=0.0,
        shift_vec=None,
        full_ids=full_ids,
        full_idx=full_idx,
        q_mat=q_mat,
        parities=q_pars,
        degrees=q_degs,
        b_norms=b_norms,
        is_complex=is_complex,
        dim=d,
        pde_terms=pde_terms_key,
        parity_axes=sym_axes,
    )


@lru_cache(maxsize=256)
def _build_legendre_basis_cached(
    order: int,
    pde_order: int,
    sigma_key: float,
    shift_key: tuple[complex, ...] | None,
    dim: int = 3,
) -> LegendreBasisSpec:
    """Build and cache a dimension-generic :class:`LegendreBasisSpec`."""
    d = _check_taylor_dim(dim)
    p = int(order)
    full_ids = _canonical_full_multi_indices(p, dim=d)
    full_idx = {mi: i for i, mi in enumerate(full_ids)}
    ids_arr = np.asarray(full_ids, dtype=np.int32)
    degs_full = np.sum(ids_arr, axis=1).astype(np.int32)
    n_full = len(full_ids)

    is_complex = shift_key is not None and any(abs(c.imag) > 0.0 for c in shift_key)
    dt = np.complex128 if is_complex else np.float64

    if pde_order == 0 or p < pde_order:
        q_mat = np.eye(n_full, dtype=dt)
        parities = np.zeros(n_full, dtype=np.int32)
        for ax in range(d):
            parities |= (ids_arr[:, ax] & 1) << ax
        b_norms = np.ones(n_full, dtype=np.float64)
        for arr in (q_mat, parities, degs_full, b_norms):
            arr.setflags(write=False)
        return LegendreBasisSpec(
            order=p,
            pde_order=int(pde_order),
            sigma_b=sigma_key,
            shift_vec=shift_key,
            full_ids=full_ids,
            full_idx=full_idx,
            q_mat=q_mat,
            parities=parities,
            degrees=degs_full,
            b_norms=b_norms,
            is_complex=is_complex,
            dim=d,
            parity_axes=tuple(range(d)),
        )

    # Axes retaining exact parity symmetry (all axes with shift_vec[ax] == 0)
    sym_axes = tuple(
        ax for ax in range(d) if shift_key is None or shift_key[ax] == 0.0
    )
    n_blocks = 1 << len(sym_axes)
    blk_codes = np.zeros(n_full, dtype=np.int32)
    full_par = np.zeros(n_full, dtype=np.int32)
    for ax in range(d):
        full_par |= (ids_arr[:, ax] & 1) << ax
    for bit_i, ax in enumerate(sym_axes):
        blk_codes |= (ids_arr[:, ax] & 1) << bit_i

    n_modes = int(np.sum(degs_full > p - pde_order))
    q_mat = np.zeros((n_full, n_modes), dtype=dt)
    q_pars = np.zeros(n_modes, dtype=np.int32)
    q_degs = np.zeros(n_modes, dtype=np.int32)

    d1 = legendre_diff_matrix_1d(p)
    d2 = d1 @ d1
    d4 = (d2 @ d2) if pde_order == 4 else None

    col_off = 0
    for code in range(n_blocks):
        col_mask = np.flatnonzero(blk_codes == code)
        row_mask = col_mask[degs_full[col_mask] <= p - pde_order]
        nb = int(col_mask.size)
        mr = int(row_mask.size)
        nf = nb - mr
        if nf == 0:
            continue
        if mr == 0:
            q_blk = np.eye(nb, dtype=dt)
        else:
            l_blk = _assemble_pde_block_rows(
                ids_arr,
                row_mask,
                col_mask,
                p,
                d,
                pde_order,
                sigma_key,
                shift_key,
                d1,
                d2,
                d4,
                is_complex,
            )
            q_blk = _qr_nullspace_trailing(l_blk, nf)
            # Ensure constant e_0 = [1, 0, ...] is mode 0 for Laplace/Biharmonic
            if (
                code == 0
                and sigma_key == 0.0
                and shift_key is None
                and int(col_mask[0]) == 0
            ):
                q_blk = _align_constant_mode_first(q_blk)

        q_mat[col_mask, col_off : col_off + nf] = q_blk
        # Store exact full parity bitmask when all axes are parity-symmetric,
        # otherwise store the transverse parity bitmask over sym_axes.
        par_val = 0
        for bit_i, ax in enumerate(sym_axes):
            if (code >> bit_i) & 1:
                par_val |= 1 << ax
        q_pars[col_off : col_off + nf] = par_val
        # Effective polynomial degree per mode
        col_degs = degs_full[col_mask]
        for j in range(nf):
            nz_j = np.abs(q_blk[:, j]) > 1e-12
            q_degs[col_off + j] = int(np.max(col_degs[nz_j])) if np.any(nz_j) else 0
        col_off += nf

    b_norms = np.ones(n_modes, dtype=np.float64)
    for arr in (q_mat, q_pars, q_degs, b_norms):
        arr.setflags(write=False)

    return LegendreBasisSpec(
        order=p,
        pde_order=int(pde_order),
        sigma_b=sigma_key,
        shift_vec=shift_key,
        full_ids=full_ids,
        full_idx=full_idx,
        q_mat=q_mat,
        parities=q_pars,
        degrees=q_degs,
        b_norms=b_norms,
        is_complex=is_complex,
        dim=d,
        parity_axes=sym_axes,
    )


def build_legendre_basis(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    shift_vec: Sequence[float | complex] | None = None,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent: float = 1.0,
    dim: int = 3,
) -> LegendreBasisSpec:
    """Return the cached orthonormal PDE-conforming :class:`LegendreBasisSpec`.

    Supports fast specialized paths for Laplace (``pde_order=2, sigma_b=0``),
    Yukawa (``sigma_b=+(kb)^2``), Helmholtz (``sigma_b=-(kb)^2``), Biharmonic
    (``pde_order=4``), non-PDE (``pde_order=0``), and shifted-PDE envelopes
    :math:`(\\Delta - \\sigma_b + 2\\mathbf{a}\\cdot\\nabla) u = 0` via
    *shift_vec* :math:`\\mathbf{a}`, as well as **arbitrary constant-coefficient
    linear PDEs** :math:`\\sum c_{\\boldsymbol{\\beta}}
    \\partial^{\\boldsymbol{\\beta}} u = 0` via *pde_terms* (scaled by
    ``box_extent**(-sum(beta))`` when ``box_extent != 1.0``).
    """
    d = _check_taylor_dim(dim)
    if int(order) < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if pde_terms is not None:
        scaled = normalize_pde_terms(pde_terms, dim=d, box_extent=box_extent)
        terms_key = _quantize_pde_terms(scaled, d)
        return _build_legendre_basis_general_cached(int(order), terms_key, d)
    if int(pde_order) not in (0, 2, 4):
        raise ValueError(f"pde_order must be 0, 2, or 4, got {pde_order!r}")
    shift_key = _quantize_shift_vec(shift_vec, d)
    if shift_key is not None and int(pde_order) != 2:
        raise ValueError("shift_vec is only supported for pde_order=2")
    return _build_legendre_basis_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_b), shift_key, d
    )


def build_legendre_pde_basis(
    order: int,
    *,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    pde_expr: Any = None,
    diff_vars: Sequence[Any] | None = None,
    params: Mapping[Any, float | complex] | None = None,
    box_extent: float = 1.0,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    shift_vec: Sequence[float | complex] | None = None,
    dim: int | None = None,
) -> LegendreBasisSpec:
    """Build an orthonormal PDE-conforming :class:`LegendreBasisSpec` from
    explicit multi-index *pde_terms*, a symbolic *pde_expr* (SymPy, Pymbolic,
    or :mod:`sumpy` kernel), or built-in ``(pde_order, sigma_b, shift_vec)``
    parameters.
    """
    if pde_terms is not None and pde_expr is not None:
        raise ValueError("Specify at most one of pde_terms or pde_expr")
    resolved_terms: dict[tuple[int, ...], float | complex] | None = None
    inferred_dim = dim
    if pde_expr is not None:
        resolved_terms = parse_symbolic_pde(
            pde_expr, diff_vars, box_extent=box_extent, params=params
        )
        if inferred_dim is None:
            if resolved_terms:
                inferred_dim = len(next(iter(resolved_terms)))
            elif diff_vars is not None:
                inferred_dim = len(diff_vars)
            else:
                inferred_dim = int(getattr(pde_expr, "dim", 3))
    elif pde_terms is not None:
        resolved_terms = normalize_pde_terms(
            pde_terms, dim=inferred_dim, box_extent=box_extent
        )
        if inferred_dim is None:
            if resolved_terms:
                inferred_dim = len(next(iter(resolved_terms)))
            elif pde_terms:
                inferred_dim = len(next(iter(pde_terms)))
            else:
                inferred_dim = 3
    elif inferred_dim is None:
        inferred_dim = 3 if shift_vec is None else len(shift_vec)

    d = _check_taylor_dim(inferred_dim)
    if resolved_terms is not None:
        return build_legendre_basis(
            order, pde_terms=resolved_terms, box_extent=1.0, dim=d
        )
    return build_legendre_basis(
        order,
        pde_order=pde_order,
        sigma_b=sigma_b,
        shift_vec=shift_vec,
        dim=d,
    )


def eval_legendre_basis(
    basis: LegendreBasisSpec,
    x: np.ndarray,
    y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate orthonormal PDE-conforming Legendre basis :math:`B(\\mathbf{u})`
    at dimensionless coordinates :math:`\\mathbf{u} \\in [-\\tfrac{1}{2},
    \\tfrac{1}{2}]^d`.
    """
    d = basis.dim
    if d == 1:
        coords_1d = [np.asarray(x, dtype=np.float64).ravel()]
    elif d == 2:
        if y is None:
            arr = np.asarray(x, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError("2D eval_legendre_basis requires (x, y) or (N, 2)")
            coords_1d = [arr[:, 0], arr[:, 1]]
        else:
            coords_1d = [
                np.asarray(x, dtype=np.float64).ravel(),
                np.asarray(y, dtype=np.float64).ravel(),
            ]
    elif y is None or z is None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("3D eval_legendre_basis requires (x, y, z) or (N, 3)")
        coords_1d = [arr[:, 0], arr[:, 1], arr[:, 2]]
    else:
        coords_1d = [
            np.asarray(x, dtype=np.float64).ravel(),
            np.asarray(y, dtype=np.float64).ravel(),
            np.asarray(z, dtype=np.float64).ravel(),
        ]

    p = basis.order
    s2 = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    v_axes = [legvander(2.0 * c, p) * s2[None, :] for c in coords_1d]
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    phi = v_axes[0][:, fi[:, 0]]
    for ax in range(1, d):
        phi = phi * v_axes[ax][:, fi[:, ax]]
    return np.ascontiguousarray(phi @ basis.q_mat)
