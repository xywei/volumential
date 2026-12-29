# SPDX-License-Identifier: MIT
"""Chebyshev modal indices, 1D GL transforms, monomial layers, and octant tables."""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from numpy.polynomial.legendre import leggauss


def select_chebyshev_mode_indices(
    dim: int, q_order: int, truncation: str = "max"
) -> list[tuple[int, ...]]:
    """Return sorted 2D/3D Chebyshev multi-indices for *truncation*.

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg q_order: Number of Gauss--Legendre nodes per axis.
    :arg truncation: One of ``"max"``, ``"euclidean"``, or ``"total"``.
    """
    if dim not in (2, 3):
        raise NotImplementedError(f"dim={dim} not supported")
    if truncation not in ("max", "euclidean", "total"):
        raise ValueError(f"unknown truncation={truncation!r}")
    r = q_order - 1
    r2 = r * r
    all_mi = product(range(q_order), repeat=dim)
    if truncation == "max":
        return list(all_mi)
    if truncation == "euclidean":
        return [mi for mi in all_mi if sum(c * c for c in mi) <= r2]
    return [mi for mi in all_mi if sum(mi) <= r]


def _mode_parity(mi: tuple[int, ...]) -> int:
    """Return the axis-parity bitmask of multi-index *mi*."""
    p = 0
    for ax, v in enumerate(mi):
        if int(v) & 1:
            p |= 1 << ax
    return p


@lru_cache(maxsize=64)
def _cheb_to_monomial_1d(max_deg: int) -> np.ndarray:
    """Return ``(max_deg+1, max_deg+1)`` matrix converting Chebyshev ``T_k`` to
    monomials.
    """
    mat = np.zeros((max_deg + 1, max_deg + 1), dtype=np.float64)
    mat[0, 0] = 1.0
    if max_deg >= 1:
        mat[1, 1] = 1.0
    for k in range(2, max_deg + 1):
        mat[1 : k + 1, k] = 2.0 * mat[:k, k - 1]
        mat[: k - 1, k] -= mat[: k - 1, k - 2]
    mat.setflags(write=False)
    return mat


@lru_cache(maxsize=64)
def _build_1d_gl_to_cheb_cached(
    q: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached read-only 1D Gauss--Legendre-to-Chebyshev matrices on
    ``[-1/2, 1/2]``.
    """
    t_gl, w_std = leggauss(q)
    xi = np.ascontiguousarray(0.5 * t_gl)
    w1 = np.ascontiguousarray(0.5 * w_std)
    v_cheb = np.ascontiguousarray(chebvander(t_gl, q - 1))
    c_mat = np.ascontiguousarray(np.linalg.inv(v_cheb))
    for arr in (xi, w1, v_cheb, c_mat):
        arr.setflags(write=False)
    return xi, w1, v_cheb, c_mat


def _build_1d_gl_to_cheb(
    q: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xi_unit, w_unit_1d, V_cheb_at_gl, C_gl_to_cheb)`` on
    ``[-1/2, 1/2]``.
    """
    xi, w1, v_cheb, c_mat = _build_1d_gl_to_cheb_cached(int(q))
    return xi.copy(), w1.copy(), v_cheb.copy(), c_mat.copy()


@lru_cache(maxsize=256)
def _homogeneous_monomial_layer_data(
    dim: int, deg: int
) -> tuple[
    list[tuple[int, ...]],
    np.ndarray,
    np.ndarray,
    dict[tuple[int, ...], int],
    tuple[np.ndarray, ...],
]:
    """Cached ``(layer_tuples, exps, parities, idx_map, idx_by_parity)`` for
    ``(dim, deg)``.
    """
    if dim == 2:
        lay = [(a, deg - a) for a in range(deg + 1)]
    else:
        lay = [
            (a, b, deg - a - b) for a in range(deg + 1) for b in range(deg - a + 1)
        ]
    exps = np.asarray(lay, dtype=np.int32)
    weights = np.array([1 << ax for ax in range(dim)], dtype=np.int32)
    par = ((exps & 1) @ weights).astype(np.int32)
    by_par = tuple(np.flatnonzero(par == p) for p in range(1 << dim))
    for arr in (exps, par, *by_par):
        arr.setflags(write=False)
    idx_map = {e: i for i, e in enumerate(lay)}
    return lay, exps, par, idx_map, by_par


def _homogeneous_monomial_layer(dim: int, deg: int) -> list[tuple[int, ...]]:
    """Return all *dim*-dimensional monomial multi-indices of total degree *deg*."""
    return list(_homogeneous_monomial_layer_data(dim, deg)[0])


@lru_cache(maxsize=256)
def _laplacian_parity_blocks(
    dim: int, deg: int
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Cached parity-block minimum-norm right-inverses of ``-Delta`` on
    ``(dim, deg)``.

    Every parity sector ``L_p`` of ``-Delta: P_{deg+2}^{(p)} -> P_{deg}^{(p)}``
    has full row rank, so normal-equations ``L_p^T (L_p L_p^T)^{-1}`` (with thin
    QR fallback at extreme degrees) matches ``np.linalg.pinv(L_p)`` to machine
    precision (~``1e-16``) at >300x the speed of dense SVD.
    """
    _, exps_f, _, _, f_by_par = _homogeneous_monomial_layer_data(dim, deg)
    _, exps_u, _, _, u_by_par = _homogeneous_monomial_layer_data(dim, deg + 2)
    n_f = int(exps_f.shape[0])
    sectors: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for p in range(1 << dim):
        r_idx = f_by_par[p]
        c_idx = u_by_par[p]
        if r_idx.size == 0:
            continue
        inv_r = np.empty(n_f, dtype=np.int32)
        inv_r[r_idx] = np.arange(r_idx.size, dtype=np.int32)
        e_u = exps_u[c_idx]
        lap_p = np.zeros((r_idx.size, c_idx.size), dtype=np.float64)
        for ax in range(dim):
            a_ax = e_u[:, ax]
            mask = a_ax >= 2
            if not np.any(mask):
                continue
            j_loc = np.flatnonzero(mask)
            b_exps = e_u[mask].copy()
            b_exps[:, ax] -= 2
            if dim == 2:
                f_glob = b_exps[:, 0]
            else:
                ba = b_exps[:, 0]
                f_glob = ba * (deg + 1) - (ba * (ba - 1)) // 2 + b_exps[:, 1]
            a_f = a_ax[mask].astype(np.float64)
            lap_p[inv_r[f_glob], j_loc] += -4.0 * a_f * (a_f - 1.0)
        try:
            if deg <= 40:
                s_p = np.ascontiguousarray(
                    np.linalg.solve(lap_p @ lap_p.T, lap_p).T
                )
            else:
                q_m, r_m = np.linalg.qr(lap_p.T, mode="reduced")
                s_p = np.ascontiguousarray(np.linalg.solve(r_m, q_m.T).T)
        except np.linalg.LinAlgError:
            s_p = np.ascontiguousarray(np.linalg.pinv(lap_p, rcond=1e-14))
        s_p.setflags(write=False)
        sectors[p] = (r_idx, c_idx, s_p)
    return sectors


def _add_deriv_axes(alpha: tuple[int, ...], *axes: int) -> tuple[int, ...]:
    """Return *alpha* incremented by one along each axis in *axes*."""
    out = list(alpha)
    for ax in axes:
        out[ax] += 1
    return tuple(out)


def _pts_cache_key(pts_unit: np.ndarray) -> tuple[tuple[int, ...], str, bytes]:
    """Build a deterministic hashable key for a small quadrature-node array."""
    arr = np.ascontiguousarray(pts_unit, dtype=np.float64)
    return arr.shape, arr.dtype.str, arr.tobytes()


@lru_cache(maxsize=64)
def _octant_host_tables(
    dim: int, q: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached host ``(oct_flat_idx, node_oct_idx, node_par_signs)`` for a
    ``q^d`` grid.
    """
    q_h = (q + 1) // 2
    offset = q - q_h
    n_par = 1 << dim
    n_q = q**dim

    oct_grids = np.meshgrid(
        *([np.arange(offset, q, dtype=np.int64)] * dim), indexing="ij"
    )
    oct_flat = np.ascontiguousarray(
        sum(oct_grids[a].ravel() * (q ** (dim - 1 - a)) for a in range(dim)),
        dtype=np.int64,
    )

    full_grids = np.meshgrid(*([np.arange(q, dtype=np.int64)] * dim), indexing="ij")
    node_oct = np.zeros(n_q, dtype=np.int32)
    node_smask = np.zeros(n_q, dtype=np.int32)
    for a in range(dim):
        ia = full_grids[a].ravel()
        mirrored = np.maximum(ia, q - 1 - ia) - offset
        node_oct += (mirrored * (q_h ** (dim - 1 - a))).astype(np.int32)
        node_smask |= np.where(ia < offset, 1 << a, 0).astype(np.int32)

    p_vec = np.arange(n_par, dtype=np.int32)[None, :]
    bits = node_smask[:, None] & p_vec
    pop = (bits & 1) + ((bits >> 1) & 1) + ((bits >> 2) & 1)
    par_signs = np.ascontiguousarray(np.where((pop & 1) == 0, 1.0, -1.0))
    for arr in (oct_flat, node_oct, par_signs):
        arr.setflags(write=False)
    return oct_flat, node_oct, par_signs


def _detect_symmetric_tensor_octant(
    pts_unit: np.ndarray, dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(oct_flat, node_oct, par_signs)`` if *pts_unit* is a
    reflection-symmetric ``q^d`` grid.
    """
    n_q = int(pts_unit.shape[1])
    q = round(n_q ** (1.0 / dim))
    if q < 2 or q**dim != n_q:
        return None
    oct_flat, node_oct, par_signs = _octant_host_tables(dim, q)
    pts_oct = pts_unit[:, oct_flat]
    for ax in range(dim):
        if not np.allclose(
            pts_unit[ax],
            par_signs[:, 1 << ax] * pts_oct[ax, node_oct],
            atol=1e-14,
            rtol=0.0,
        ):
            return None
    return oct_flat, node_oct, par_signs


def _fmmlib_expansion_degrees(dim: int, eqn_letter: str, nterms: int) -> np.ndarray:
    """Return per-flattened-coefficient harmonic degree array for Laplace FMMLib."""
    if eqn_letter == "l" and dim == 2:
        return np.arange(nterms + 1, dtype=np.int32)
    if eqn_letter == "l" and dim == 3:
        return np.broadcast_to(
            np.arange(nterms + 1, dtype=np.int32)[None, :],
            (2 * nterms + 1, nterms + 1),
        ).ravel()
    raise ValueError(
        f"Degree scaling only defined for Laplace, got ({dim}, {eqn_letter!r})"
    )
