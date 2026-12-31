# SPDX-License-Identifier: MIT
"""Equilibrated PDE-compressed Cartesian Taylor basis, M2M shifts, and axis swaps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l.basis._kernel_parser import (
    DEFAULT_RHO,
    _check_taylor_dim,
)


@dataclass(frozen=True)
class TaylorBasisSpec:
    """Canonical PDE-compressed :math:`d`-D Cartesian Taylor basis specification."""

    order: int
    pde_order: int
    sigma_b: float
    rho: float
    full_ids: tuple[tuple[int, ...], ...]
    comp_ids: tuple[tuple[int, ...], ...]
    full_idx: dict[tuple[int, ...], int]
    comp_idx: dict[tuple[int, ...], int]
    proj_mat: np.ndarray
    b_norms: np.ndarray
    parities: np.ndarray
    degrees: np.ndarray
    dim: int = 3

    @property
    def n_full(self) -> int:
        """Number of uncompressed :math:`d`-D Taylor monomials."""
        return len(self.full_ids)

    @property
    def n_modes(self) -> int:
        """Number of PDE-compressed Taylor basis modes."""
        return len(self.comp_ids)


def _canonical_full_multi_indices(
    order: int, dim: int = 3
) -> tuple[tuple[int, ...], ...]:
    """Return *dim*-D multi-indices ordered by total degree ``n = 0..order``."""
    d = _check_taylor_dim(dim)
    if d == 1:
        return tuple((a,) for a in range(order + 1))
    if d == 2:
        return tuple((a, n - a) for n in range(order + 1) for a in range(n + 1))
    return tuple(
        (a, b, n - a - b)
        for n in range(order + 1)
        for a in range(n + 1)
        for b in range(n - a + 1)
    )


def _quantize_sigma(sigma_b: float) -> float:
    """Round *sigma_b* to 12 significant digits for deterministic LRU caching."""
    val = float(sigma_b)
    return 0.0 if abs(val) < 1e-15 else float(f"{val:.12g}")


def _unpack_coords(
    dim: int,
    x: np.ndarray,
    y: np.ndarray | None = None,
    z: np.ndarray | None = None,
    *,
    label: str = "eval_basis",
) -> list[np.ndarray]:
    """Normalize ``(x[, y[, z]])`` or ``(N, dim)`` inputs into *dim* 1D arrays."""
    if dim == 1:
        return [np.asarray(x, dtype=np.float64).ravel()]
    if (dim == 2 and y is None) or (dim == 3 and (y is None or z is None)):
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != dim:
            raise ValueError(
                f"{dim}D {label} requires coordinate args or (N, {dim})"
            )
        return [arr[:, ax] for ax in range(dim)]
    raw = (x, y) if dim == 2 else (x, y, z)
    return [np.asarray(c, dtype=np.float64).ravel() for c in raw]


@lru_cache(maxsize=256)
def _build_taylor_basis_cached(
    order: int, pde_order: int, sigma_key: float, rho: float, dim: int = 3
) -> TaylorBasisSpec:
    """Build and cache a dimension-generic :class:`TaylorBasisSpec`."""
    d, p = _check_taylor_dim(dim), int(order)
    full_ids = _canonical_full_multi_indices(p, dim=d)
    comp_ids = (
        tuple(mi for mi in full_ids if mi[d - 1] < pde_order)
        if pde_order in (2, 4)
        else full_ids
    )
    full_idx = {mi: i for i, mi in enumerate(full_ids)}
    comp_idx = {mi: i for i, mi in enumerate(comp_ids)}
    n_full, n_comp = len(full_ids), len(comp_ids)
    proj = np.zeros((n_full, n_comp), dtype=np.float64)

    if pde_order == 0:
        np.fill_diagonal(proj, 1.0)
    else:
        sig_rho2 = sigma_key * rho * rho
        # Order by last coordinate so PDE recurrence resolves bottom-up for any dim.
        for mi in sorted(full_ids, key=lambda t: t[d - 1]):
            row = full_idx[mi]
            last = mi[d - 1]
            if last < pde_order:
                proj[row, comp_idx[mi]] = 1.0
            elif pde_order == 2:
                acc = np.zeros(n_comp, dtype=np.float64)
                for ax in range(d - 1):
                    nbr = list(mi)
                    nbr[ax] += 2
                    nbr[d - 1] -= 2
                    acc -= proj[full_idx[tuple(nbr)]]
                if sig_rho2 != 0.0:
                    nbr = list(mi)
                    nbr[d - 1] -= 2
                    acc += sig_rho2 * proj[full_idx[tuple(nbr)]]
                proj[row] = acc
            elif pde_order == 4 and d >= 2:
                acc = np.zeros(n_comp, dtype=np.float64)
                for ax in range(d - 1):
                    n2 = list(mi)
                    n2[ax] += 2
                    n2[d - 1] -= 2
                    acc -= 2.0 * proj[full_idx[tuple(n2)]]
                    n4 = list(mi)
                    n4[ax] += 4
                    n4[d - 1] -= 4
                    acc -= proj[full_idx[tuple(n4)]]
                if d == 3:
                    a, b, g = mi
                    acc -= 2.0 * proj[full_idx[(a + 2, b + 2, g - 4)]]
                proj[row] = acc

    xi_1d, wi_1d = leggauss(max(p + 1, 4))
    u_sc, wi_u = (0.5 * xi_1d) / rho, 0.5 * wi_1d
    inv_f = np.array([1.0 / math.factorial(k) for k in range(p + 1)], np.float64)
    phi_1d = np.vstack([(u_sc**k) * inv_f[k] for k in range(p + 1)])
    g1d = (phi_1d * wi_u[None, :]) @ phi_1d.T

    fi = np.asarray(full_ids, dtype=np.int32)
    b_norms = np.empty(n_comp, dtype=np.float64)
    for mu in range(n_comp):
        col = proj[:, mu]
        nz = np.flatnonzero(col)
        c_nz = col[nz]
        gram = g1d[np.ix_(fi[nz, 0], fi[nz, 0])]
        for ax in range(1, d):
            idx_ax = fi[nz, ax]
            gram = gram * g1d[np.ix_(idx_ax, idx_ax)]
        b_norms[mu] = math.sqrt(max(float(c_nz @ gram @ c_nz), 1e-300))

    ci = np.asarray(comp_ids, dtype=np.int32)
    parities = np.zeros(n_comp, dtype=np.int32)
    for ax in range(d):
        parities |= (ci[:, ax] & 1) << ax
    degrees = np.sum(ci, axis=1).astype(np.int32)
    for arr in (proj, b_norms, parities, degrees):
        arr.setflags(write=False)
    return TaylorBasisSpec(
        order=p,
        pde_order=int(pde_order),
        sigma_b=sigma_key,
        rho=float(rho),
        full_ids=full_ids,
        comp_ids=comp_ids,
        full_idx=full_idx,
        comp_idx=comp_idx,
        proj_mat=proj,
        b_norms=b_norms,
        parities=parities,
        degrees=degrees,
        dim=d,
    )


def build_taylor_basis(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    rho: float = DEFAULT_RHO,
    dim: int = 3,
) -> TaylorBasisSpec:
    """Return the cached canonical PDE-compressed :class:`TaylorBasisSpec`."""
    d = _check_taylor_dim(dim)
    if int(order) < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if int(pde_order) not in (0, 2, 4):
        raise ValueError(f"pde_order must be 0, 2, or 4, got {pde_order!r}")
    return _build_taylor_basis_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_b), float(rho), d
    )


def eval_taylor_basis(
    basis: Any,
    x: np.ndarray,
    y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate equilibrated PDE-compressed Taylor or orthonormal Legendre basis."""
    if getattr(basis, "is_so3", False):
        from volumential.fmm.taylor_m2l.rsr_m2m import eval_so3_basis

        return eval_so3_basis(basis, x, y, z)
    bkind = getattr(basis, "basis_kind", "monomial")
    if bkind == "recurrence":
        from volumential.fmm.taylor_m2l.recurrence_basis import (
            eval_recurrence_basis,
        )

        return eval_recurrence_basis(basis, x, y, z)
    if bkind == "legendre":
        from volumential.fmm.taylor_m2l.legendre_basis import eval_legendre_basis

        return eval_legendre_basis(basis, x, y, z)
    d, p = basis.dim, basis.order
    coords = [
        c / basis.rho for c in _unpack_coords(d, x, y, z, label="eval_taylor_basis")
    ]
    inv_f = np.array([1.0 / math.factorial(k) for k in range(p + 1)], np.float64)
    pows = [np.vstack([(c**k) * inv_f[k] for k in range(p + 1)]) for c in coords]
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    psi = pows[0][fi[:, 0]]
    for ax in range(1, d):
        psi = psi * pows[ax][fi[:, ax]]
    return np.ascontiguousarray((basis.proj_mat.T @ psi).T / basis.b_norms[None, :])


def walsh_hadamard(dim: int) -> np.ndarray:
    """Return the symmetric :math:`2^d \\times 2^d` :math:`B_d` Walsh--Hadamard."""
    d = _check_taylor_dim(dim)
    idx = np.arange(1 << d, dtype=np.int32)
    bits = idx[:, None] & idx[None, :]
    pop = sum(((bits >> ax) & 1 for ax in range(d)), np.zeros_like(bits))
    return np.where((pop & 1) == 0, 1.0, -1.0).astype(np.float64)


def walsh_hadamard_8() -> np.ndarray:
    """Return the symmetric 8x8 3D Walsh--Hadamard octant sign matrix."""
    return walsh_hadamard(3)


@lru_cache(maxsize=256)
def _build_full_binomial_shift_cached(
    order: int, rho: float, dim: int = 3
) -> np.ndarray:
    """Build exact full-Taylor child-to-parent shift for orthant ``(+, ..., +)``."""
    d, p = _check_taylor_dim(dim), int(order)
    full_ids = _canonical_full_multi_indices(p, dim=d)
    s_1d = np.zeros((p + 1, p + 1), dtype=np.float64)
    shift_sc = 0.25 / float(rho)
    for a in range(p + 1):
        for k in range(a + 1):
            s_1d[a, k] = (0.5**k) * (shift_sc ** (a - k)) / math.factorial(a - k)
    fi = np.asarray(full_ids, dtype=np.int32)
    s_full = s_1d[fi[:, 0][:, None], fi[:, 0][None, :]]
    for ax in range(1, d):
        s_full = s_full * s_1d[fi[:, ax][:, None], fi[:, ax][None, :]]
    s_full = np.ascontiguousarray(s_full)
    s_full.setflags(write=False)
    return s_full


@lru_cache(maxsize=256)
def _build_taylor_octant_m2m_cached(
    order: int, pde_order: int, sigma_child_key: float, rho: float, dim: int = 3
) -> np.ndarray:
    """Cached canonical ``(+, ..., +)`` orthant M2M matrix (``L2L = T_m2m.T``)."""
    d = _check_taylor_dim(dim)
    basis_c = _build_taylor_basis_cached(order, pde_order, sigma_child_key, rho, d)
    basis_p = _build_taylor_basis_cached(
        order, pde_order, 4.0 * sigma_child_key, rho, d
    )
    s_full = _build_full_binomial_shift_cached(order, rho, d)
    comp_rows = np.asarray(
        [basis_c.full_idx[mi] for mi in basis_c.comp_ids], dtype=np.int32
    )
    a_unscaled = basis_p.proj_mat.T @ s_full[:, comp_rows]
    t_m2m = np.ascontiguousarray(
        (a_unscaled / basis_p.b_norms[:, None]) * basis_c.b_norms[None, :],
        dtype=np.float64,
    )
    t_m2m.setflags(write=False)
    return t_m2m


def build_taylor_octant_m2m(
    order: int,
    *,
    pde_order: int = 2,
    sigma_child: float = 0.0,
    rho: float = DEFAULT_RHO,
    dim: int = 3,
) -> np.ndarray:
    """Return canonical ``(+,...,+)`` orthant M2M matrix :math:`T_{\\text{M2M}}`."""
    return _build_taylor_octant_m2m_cached(
        int(order),
        int(pde_order),
        _quantize_sigma(sigma_child),
        float(rho),
        _check_taylor_dim(dim),
    ).copy()


@lru_cache(maxsize=256)
def _build_taylor_axis_swaps_cached(
    order: int, pde_order: int, sigma_key: float, rho: float, dim: int = 3
) -> tuple[np.ndarray, ...]:
    """Cached exact Cartesian axis-swap matrices for ``dim in (1, 2, 3)``."""
    d = _check_taylor_dim(dim)
    if d == 1:
        return ()
    basis = _build_taylor_basis_cached(order, pde_order, sigma_key, rho, d)
    full_idx, comp_ids, inv_b = basis.full_idx, basis.comp_ids, 1.0 / basis.b_norms

    def _perm_mat(perm_fn: Any) -> np.ndarray:
        rows = np.asarray([full_idx[perm_fn(mi)] for mi in comp_ids], np.int32)
        w = np.ascontiguousarray(
            (basis.proj_mat[rows, :].T * inv_b[:, None]) * basis.b_norms[None, :]
        )
        w.setflags(write=False)
        return w

    if d == 2:
        w_y2x = _perm_mat(lambda mi: (mi[1], mi[0]))
        return (w_y2x, w_y2x)
    w_z2y = _perm_mat(lambda mi: (mi[2], mi[0], mi[1]))
    w_z2x = _perm_mat(lambda mi: (mi[1], mi[2], mi[0]))
    return (w_z2y, w_z2x, w_z2x, w_z2y)


def build_taylor_axis_swaps(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    rho: float = DEFAULT_RHO,
    dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Return exact Cartesian axis-swap matrices for ``dim in (1, 2, 3)``."""
    swaps = _build_taylor_axis_swaps_cached(
        int(order),
        int(pde_order),
        _quantize_sigma(sigma_b),
        float(rho),
        _check_taylor_dim(dim),
    )
    return tuple(arr.copy() for arr in swaps)
