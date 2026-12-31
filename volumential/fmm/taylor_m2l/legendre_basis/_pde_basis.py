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
from volumential.fmm.taylor_m2l.basis._polynomial import _unpack_coords
from volumential.fmm.taylor_m2l.legendre_basis._ops_1d import (
    LegendreBasisSpec,
    _quantize_pde_terms,
    _quantize_shift_vec,
    detect_pde_parity_axes,
    legendre_diff_power_1d,
    normalize_pde_terms,
    parse_symbolic_pde,
    pde_order_from_terms,
)


def _qr_nullspace_trailing(l_blk: np.ndarray, nf: int) -> np.ndarray:
    """Compute trailing *nf* orthonormal nullspace columns via LAPACK QR."""
    mr, nb = int(l_blk.shape[0]), int(l_blk.shape[1])
    is_cplx = np.iscomplexobj(l_blk)
    dt = np.complex128 if is_cplx else np.float64
    if mr == 0:
        return np.eye(nb, dtype=dt)
    row_norms = np.linalg.norm(l_blk, axis=1, keepdims=True)
    a_t = np.asfortranarray(
        (l_blk / np.maximum(row_norms, 1e-300)).conj().T, dtype=dt
    )
    h_mat, tau = scipy_qr(a_t, mode="raw", check_finite=False)[0]
    c_rhs = np.zeros((nb, nf), dtype=dt, order="F")
    c_rhs[mr:, :] = np.eye(nf, dtype=dt)
    fn: Any = scipy_lapack.get_lapack_funcs(
        "unmqr" if is_cplx else "ormqr", (h_mat, tau, c_rhs)
    )
    _, w_res, _ = fn("L", "N", h_mat, tau, c_rhs, lwork=-1)
    q_null, _, info = fn(
        "L", "N", h_mat, tau, c_rhs, lwork=max(int(np.real(w_res[0])), 1)
    )
    if info != 0:
        q_full, _ = np.linalg.qr(a_t, mode="complete")
        return np.ascontiguousarray(q_full[:, mr:], dtype=dt)
    return np.ascontiguousarray(q_null, dtype=dt)


def _align_constant_mode_first(q_blk: np.ndarray) -> np.ndarray:
    """Rotate orthonormal block *q_blk* so column 0 is ``e_0``."""
    if int(q_blk.shape[1]) == 0:
        return q_blk
    u = q_blk[0, :].conj().copy()
    nrm = float(np.linalg.norm(u))
    if abs(nrm - 1.0) > 1e-10:
        return q_blk
    alpha = u[0]
    phase = 1.0 if abs(alpha) < 1e-30 else (alpha / abs(alpha))
    v = u.copy()
    v[0] = v[0] + phase * nrm
    vnrm2 = float(np.real(np.vdot(v, v)))
    if vnrm2 < 1e-30:
        out = q_blk.copy()
        out[:, 0] *= phase.conjugate()
        return out
    q_rot = q_blk - (2.0 / vnrm2) * np.outer(q_blk @ v, v.conj())
    if abs(q_rot[0, 0]) > 1e-30:
        q_rot[:, 0] *= np.conj(q_rot[0, 0]) / abs(q_rot[0, 0])
    q_rot[0, 0], q_rot[1:, 0], q_rot[0, 1:] = 1.0, 0.0, 0.0
    return q_rot


def _builtin_pde_terms(
    d: int,
    pde_order: int,
    sigma_b: float,
    shift_vec: tuple[complex, ...] | None,
) -> tuple[tuple[tuple[int, ...], complex], ...]:
    """Convert built-in ``(pde_order, sigma_b, shift_vec)`` to PDE term tuples."""
    terms: list[tuple[tuple[int, ...], complex]] = []
    zeros = (0,) * d
    if pde_order == 2:
        if sigma_b != 0.0:
            terms.append((zeros, complex(-sigma_b)))
        for ax in range(d):
            beta = [0] * d
            beta[ax] = 2
            terms.append((tuple(beta), 1.0 + 0.0j))
            if shift_vec is not None and shift_vec[ax] != 0.0:
                b1 = [0] * d
                b1[ax] = 1
                terms.append((tuple(b1), 2.0 * complex(shift_vec[ax])))
    else:
        for ax in range(d):
            b4 = [0] * d
            b4[ax] = 4
            terms.append((tuple(b4), 1.0 + 0.0j))
        for ax1 in range(d):
            for ax2 in range(ax1 + 1, d):
                b22 = [0] * d
                b22[ax1], b22[ax2] = 2, 2
                terms.append((tuple(b22), 2.0 + 0.0j))
    return tuple(terms)


def _assemble_general_pde_block_rows(
    ids_arr: np.ndarray,
    row_mask: np.ndarray,
    col_mask: np.ndarray,
    p: int,
    d: int,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    is_complex: bool,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Assemble constant-coefficient PDE constraint submatrix for one block."""
    dt = np.complex128 if is_complex else np.float64
    mr, nb = int(row_mask.size), int(col_mask.size)
    l_blk = np.zeros((mr, nb), dtype=dt)
    if mr == 0 or nb == 0 or not pde_terms_key:
        return l_blk
    r_ids, c_ids = ids_arr[row_mask], ids_arr[col_mask]
    inv_s = (
        1.0 / max(*(abs(c) for _, c in pde_terms_key), 1e-300) if normalize else 1.0
    )
    needed_k = {int(b) for beta, _ in pde_terms_key for b in beta if b > 0}
    d_pows = {k: legendre_diff_power_1d(p, k) for k in needed_k}
    norm_terms = [
        (beta, (c * inv_s) if is_complex else float(c.real * inv_s))
        for beta, c in pde_terms_key
    ]
    chunk = max(1, 2_000_000 // max(nb, 1))
    for r0 in range(0, mr, chunk):
        r1 = min(mr, r0 + chunk)
        r_sub = r_ids[r0:r1]
        for beta, coeff in norm_terms:
            term: Any = None
            for ax in range(d):
                ba = beta[ax]
                fac = (
                    (r_sub[:, ax : ax + 1] == c_ids[None, :, ax]).astype(np.float64)
                    if ba == 0
                    else d_pows[ba][np.ix_(r_sub[:, ax], c_ids[:, ax])]
                )
                term = fac if term is None else (term * fac)
            l_blk[r0:r1] += coeff * term
    return l_blk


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
    """Assemble built-in PDE constraint submatrix ``L_blk (mr, nb)``."""
    _ = (d1, d2, d4)
    return _assemble_general_pde_block_rows(
        ids_arr,
        row_mask,
        col_mask,
        p,
        d,
        _builtin_pde_terms(d, pde_order, sigma_b, shift_vec),
        is_complex,
        normalize=False,
    )


def _build_legendre_basis_core(
    p: int,
    d: int,
    pde_order: int,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    sym_axes: tuple[int, ...],
    flip_mask: int,
    *,
    is_complex: bool,
    sigma_b: float,
    shift_vec: tuple[complex, ...] | None,
    stored_pde_terms: tuple[tuple[tuple[int, ...], complex], ...] | None,
    align_const: bool,
    normalize_rows: bool,
) -> LegendreBasisSpec:
    """Shared parity-blocked QR nullspace builder for Legendre PDE bases."""
    full_ids = _canonical_full_multi_indices(p, dim=d)
    full_idx = {mi: i for i, mi in enumerate(full_ids)}
    ids_arr = np.asarray(full_ids, dtype=np.int32)
    degs_full = np.sum(ids_arr, axis=1).astype(np.int32)
    n_full = len(full_ids)
    dt = np.complex128 if is_complex else np.float64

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
            sigma_b=sigma_b,
            shift_vec=shift_vec,
            full_ids=full_ids,
            full_idx=full_idx,
            q_mat=q_mat,
            parities=parities,
            degrees=degs_full,
            b_norms=b_norms,
            is_complex=is_complex,
            dim=d,
            pde_terms=stored_pde_terms,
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
    col_off = 0
    for code in range(n_blocks):
        col_mask = np.flatnonzero(blk_codes == code)
        row_pool = np.flatnonzero(blk_codes == (code ^ flip_mask))
        row_mask = row_pool[degs_full[row_pool] <= p - pde_order]
        nb, mr = int(col_mask.size), int(row_mask.size)
        nf = nb - mr
        if nf <= 0:
            continue
        if mr == 0:
            q_blk = np.eye(nb, dtype=dt)
        else:
            l_blk = _assemble_general_pde_block_rows(
                ids_arr,
                row_mask,
                col_mask,
                p,
                d,
                pde_terms_key,
                is_complex,
                normalize=normalize_rows,
            )
            q_blk = _qr_nullspace_trailing(l_blk, nf)
            if align_const and code == 0 and int(col_mask[0]) == 0:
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
        sigma_b=sigma_b,
        shift_vec=shift_vec,
        full_ids=full_ids,
        full_idx=full_idx,
        q_mat=q_mat,
        parities=q_pars,
        degrees=q_degs,
        b_norms=b_norms,
        is_complex=is_complex,
        dim=d,
        pde_terms=stored_pde_terms,
        parity_axes=sym_axes,
    )


@lru_cache(maxsize=256)
def _build_legendre_basis_general_cached(
    order: int,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    dim: int = 3,
) -> LegendreBasisSpec:
    """Build and cache a :class:`LegendreBasisSpec` for arbitrary PDE terms."""
    d, p = _check_taylor_dim(dim), int(order)
    terms_dict = dict(pde_terms_key)
    pde_order = pde_order_from_terms(terms_dict)
    is_complex = any(abs(c.imag) > 0.0 for _, c in pde_terms_key)
    sym_axes, flip_mask = detect_pde_parity_axes(terms_dict, d)
    has_zero = abs(terms_dict.get((0,) * d, 0.0j)) > 0.0
    return _build_legendre_basis_core(
        p,
        d,
        pde_order,
        pde_terms_key,
        sym_axes,
        flip_mask,
        is_complex=is_complex,
        sigma_b=0.0,
        shift_vec=None,
        stored_pde_terms=pde_terms_key,
        align_const=(flip_mask == 0 and not has_zero),
        normalize_rows=True,
    )


@lru_cache(maxsize=256)
def _build_legendre_basis_cached(
    order: int,
    pde_order: int,
    sigma_key: float,
    shift_key: tuple[complex, ...] | None,
    dim: int = 3,
) -> LegendreBasisSpec:
    """Build and cache a built-in :class:`LegendreBasisSpec`."""
    d, p = _check_taylor_dim(dim), int(order)
    is_complex = shift_key is not None and any(abs(c.imag) > 0.0 for c in shift_key)
    if pde_order == 0 or p < pde_order:
        sym_axes = tuple(range(d))
        terms_key: tuple[tuple[tuple[int, ...], complex], ...] = ()
    else:
        sym_axes = tuple(
            ax for ax in range(d) if shift_key is None or shift_key[ax] == 0.0
        )
        terms_key = _builtin_pde_terms(d, pde_order, sigma_key, shift_key)
    return _build_legendre_basis_core(
        p,
        d,
        pde_order,
        terms_key,
        sym_axes,
        0,
        is_complex=is_complex,
        sigma_b=sigma_key,
        shift_vec=shift_key,
        stored_pde_terms=None,
        align_const=(sigma_key == 0.0 and shift_key is None),
        normalize_rows=False,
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
    """Return the cached orthonormal PDE-conforming :class:`LegendreBasisSpec`."""
    d = _check_taylor_dim(dim)
    if int(order) < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if pde_terms is not None:
        scaled = normalize_pde_terms(pde_terms, dim=d, box_extent=box_extent)
        return _build_legendre_basis_general_cached(
            int(order), _quantize_pde_terms(scaled, d), d
        )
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
    """Build an orthonormal PDE-conforming :class:`LegendreBasisSpec`."""
    if pde_terms is not None and pde_expr is not None:
        raise ValueError("Specify at most one of pde_terms or pde_expr")
    resolved: dict[tuple[int, ...], float | complex] | None = None
    inferred_dim = dim
    if pde_expr is not None:
        resolved = parse_symbolic_pde(
            pde_expr, diff_vars, box_extent=box_extent, params=params
        )
        if inferred_dim is None:
            inferred_dim = (
                len(next(iter(resolved)))
                if resolved
                else (
                    len(diff_vars)
                    if diff_vars is not None
                    else int(getattr(pde_expr, "dim", 3))
                )
            )
    elif pde_terms is not None:
        resolved = normalize_pde_terms(
            pde_terms, dim=inferred_dim, box_extent=box_extent
        )
        if inferred_dim is None:
            src = resolved or pde_terms
            inferred_dim = len(next(iter(src))) if src else 3
    elif inferred_dim is None:
        inferred_dim = 3 if shift_vec is None else len(shift_vec)

    d = _check_taylor_dim(inferred_dim)
    if resolved is not None:
        return build_legendre_basis(order, pde_terms=resolved, box_extent=1.0, dim=d)
    return build_legendre_basis(
        order, pde_order=pde_order, sigma_b=sigma_b, shift_vec=shift_vec, dim=d
    )


def eval_legendre_basis(
    basis: LegendreBasisSpec,
    x: np.ndarray,
    y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate orthonormal PDE-conforming Legendre basis :math:`B(\\mathbf{u})`."""
    d, p = basis.dim, basis.order
    coords = _unpack_coords(d, x, y, z, label="eval_legendre_basis")
    s2 = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    v_axes = [legvander(2.0 * c, p) * s2[None, :] for c in coords]
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    phi = v_axes[0][:, fi[:, 0]]
    for ax in range(1, d):
        phi = phi * v_axes[ax][:, fi[:, ax]]
    return np.ascontiguousarray(phi @ basis.q_mat)
