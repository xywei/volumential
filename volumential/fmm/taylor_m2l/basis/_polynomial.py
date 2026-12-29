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
    """Canonical PDE-compressed :math:`d`-D Cartesian Taylor basis specification.

    For a box of side length :math:`b` in dimension :math:`d \\in \\{1, 2, 3\\}`,
    basis function :math:`\\tilde{B}_{\\mu}(\\mathbf{u})` on dimensionless
    coordinates :math:`\\mathbf{u} \\in [-\\tfrac{1}{2}, \\tfrac{1}{2}]^d` is
    defined via the exact PDE projection :math:`P \\in
    \\mathbb{R}^{N_{\\text{full}} \\times N_{\\text{comp}}}`:

    .. math::

        \\tilde{B}_{\\mu}(\\mathbf{u}) = \\frac{1}{s_{\\mu}}
        \\sum_{\\boldsymbol{\\alpha} \\in \\mathcal{I}_{\\text{full}}}
        P_{\\boldsymbol{\\alpha}, \\mu}\\,
        \\frac{(\\mathbf{u}/\\rho)^{\\boldsymbol{\\alpha}}}{\\boldsymbol{\\alpha}!},

    where :math:`s_{\\mu} = \\|B_{\\mu}\\|_{L^2([-1/2, 1/2]^d)}` equilibrates
    every basis mode to unit :math:`L^2` norm while preserving exact
    :math:`B_d` orthant parity.
    """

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
        """Number of uncompressed :math:`d`-D Taylor monomials
        :math:`\\binom{p+d}{d}`."""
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
    if abs(val) < 1e-15:
        return 0.0
    return float(f"{val:.12g}")


@lru_cache(maxsize=256)
def _build_taylor_basis_cached(
    order: int, pde_order: int, sigma_key: float, rho: float, dim: int = 3
) -> TaylorBasisSpec:
    """Build and cache a dimension-generic :class:`TaylorBasisSpec`."""
    d = _check_taylor_dim(dim)
    p = int(order)
    full_ids = _canonical_full_multi_indices(p, dim=d)
    if pde_order in (2, 4):
        comp_ids = tuple(mi for mi in full_ids if mi[d - 1] < pde_order)
    else:
        comp_ids = full_ids
    full_idx = {mi: i for i, mi in enumerate(full_ids)}
    comp_idx = {mi: i for i, mi in enumerate(comp_ids)}

    n_full = len(full_ids)
    n_comp = len(comp_ids)
    proj = np.zeros((n_full, n_comp), dtype=np.float64)

    if pde_order == 0:
        np.fill_diagonal(proj, 1.0)
    else:
        sig_rho2 = sigma_key * rho * rho
        if d == 1:
            for a in range(p + 1):
                row = full_idx[(a,)]
                if a < pde_order:
                    proj[row, comp_idx[(a,)]] = 1.0
                elif pde_order == 2 and sig_rho2 != 0.0:
                    proj[row] = sig_rho2 * proj[full_idx[(a - 2,)]]
                # For 1D Laplace (pde_order=2, sigma=0) and 1D Biharmonic
                # (pde_order=4), higher derivatives vanish identically.
        elif d == 2:
            for b in range(p + 1):
                for n in range(b, p + 1):
                    a = n - b
                    row = full_idx[(a, b)]
                    if b < pde_order:
                        proj[row, comp_idx[(a, b)]] = 1.0
                    elif pde_order == 2:
                        proj[row] = -proj[full_idx[(a + 2, b - 2)]]
                        if sig_rho2 != 0.0:
                            proj[row] += sig_rho2 * proj[full_idx[(a, b - 2)]]
                    elif pde_order == 4:
                        proj[row] = (
                            -2.0 * proj[full_idx[(a + 2, b - 2)]]
                            - proj[full_idx[(a + 4, b - 4)]]
                        )
        else:
            for g in range(p + 1):
                for n in range(g, p + 1):
                    for a in range(n - g + 1):
                        b = n - g - a
                        row = full_idx[(a, b, g)]
                        if g < pde_order:
                            proj[row, comp_idx[(a, b, g)]] = 1.0
                        elif pde_order == 2:
                            proj[row] = (
                                -proj[full_idx[(a + 2, b, g - 2)]]
                                - proj[full_idx[(a, b + 2, g - 2)]]
                            )
                            if sig_rho2 != 0.0:
                                proj[row] += sig_rho2 * proj[full_idx[(a, b, g - 2)]]
                        elif pde_order == 4:
                            proj[row] = (
                                -2.0 * proj[full_idx[(a + 2, b, g - 2)]]
                                - 2.0 * proj[full_idx[(a, b + 2, g - 2)]]
                                - proj[full_idx[(a + 4, b, g - 4)]]
                                - 2.0 * proj[full_idx[(a + 2, b + 2, g - 4)]]
                                - proj[full_idx[(a, b + 4, g - 4)]]
                            )

    # Exact L2([-1/2, 1/2]^d) norm of each compressed basis function via GL
    q_norm = max(p + 1, 4)
    xi_1d, wi_1d = leggauss(q_norm)
    xi_u = 0.5 * xi_1d
    wi_u = 0.5 * wi_1d
    u_sc = xi_u / rho
    inv_f = np.array(
        [1.0 / math.factorial(k) for k in range(p + 1)], dtype=np.float64
    )
    phi_1d = np.vstack([(u_sc**k) * inv_f[k] for k in range(p + 1)])  # (p+1, q_norm)
    g1d = (phi_1d * wi_u[None, :]) @ phi_1d.T  # (p+1, p+1)

    fi = np.asarray(full_ids, dtype=np.int32)
    b_norms = np.empty(n_comp, dtype=np.float64)
    for mu in range(n_comp):
        col = proj[:, mu]
        nz = np.flatnonzero(col)
        c_nz = col[nz]
        gram_sub = g1d[np.ix_(fi[nz, 0], fi[nz, 0])]
        for ax in range(1, d):
            idx_ax = fi[nz, ax]
            gram_sub = gram_sub * g1d[np.ix_(idx_ax, idx_ax)]
        nrm2 = float(c_nz @ gram_sub @ c_nz)
        b_norms[mu] = math.sqrt(max(nrm2, 1e-300))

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
    """Evaluate equilibrated PDE-compressed Taylor or orthonormal Legendre basis
    :math:`\\tilde{B}(\\mathbf{u})`.

    Parameters
    ----------
    basis:
        Canonical :class:`TaylorBasisSpec` or
        :class:`~volumential.fmm.taylor_m2l.legendre_basis.LegendreBasisSpec`
        (``dim in (1, 2, 3)``).
    x:
        1D array of dimensionless :math:`x`-coordinates in :math:`[-1/2, 1/2]`
        of length ``N`` (or array of shape ``(N, dim)`` if *y* and *z* are
        ``None`` and ``basis.dim > 1``).
    y, z:
        Optional 1D coordinate arrays for ``dim >= 2`` and ``dim == 3``.

    Returns
    -------
    np.ndarray
        Array of shape ``(N, basis.n_modes)`` with entry ``(i, mu) =
        B_tilde_mu(u_i)``.
    """
    if getattr(basis, "is_so3", False):
        from volumential.fmm.taylor_m2l.rsr_m2m import eval_so3_basis

        return eval_so3_basis(basis, x, y, z)
    if getattr(basis, "basis_kind", "monomial") == "recurrence":
        from volumential.fmm.taylor_m2l.recurrence_basis import (
            eval_recurrence_basis,
        )

        return eval_recurrence_basis(basis, x, y, z)
    if getattr(basis, "basis_kind", "monomial") == "legendre":
        from volumential.fmm.taylor_m2l.legendre_basis import eval_legendre_basis

        return eval_legendre_basis(basis, x, y, z)
    d = basis.dim
    if d == 1:
        coords_1d = [np.asarray(x, dtype=np.float64).ravel() / basis.rho]
    elif d == 2:
        if y is None:
            arr = np.asarray(x, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError("2D eval_taylor_basis requires (x, y) or (N, 2)")
            coords_1d = [arr[:, 0] / basis.rho, arr[:, 1] / basis.rho]
        else:
            coords_1d = [
                np.asarray(x, dtype=np.float64).ravel() / basis.rho,
                np.asarray(y, dtype=np.float64).ravel() / basis.rho,
            ]
    elif y is None or z is None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("3D eval_taylor_basis requires (x, y, z) or (N, 3)")
        coords_1d = [
            arr[:, 0] / basis.rho,
            arr[:, 1] / basis.rho,
            arr[:, 2] / basis.rho,
        ]
    else:
        coords_1d = [
            np.asarray(x, dtype=np.float64).ravel() / basis.rho,
            np.asarray(y, dtype=np.float64).ravel() / basis.rho,
            np.asarray(z, dtype=np.float64).ravel() / basis.rho,
        ]

    p = basis.order
    inv_f = np.array(
        [1.0 / math.factorial(k) for k in range(p + 1)], dtype=np.float64
    )
    pows = [np.vstack([(c**k) * inv_f[k] for k in range(p + 1)]) for c in coords_1d]
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    psi = pows[0][fi[:, 0]]
    for ax in range(1, d):
        psi = psi * pows[ax][fi[:, ax]]
    raw = (basis.proj_mat.T @ psi).T  # (N, n_modes)
    return np.ascontiguousarray(raw / basis.b_norms[None, :])


def walsh_hadamard(dim: int) -> np.ndarray:
    """Return the symmetric :math:`2^d \\times 2^d` :math:`B_d` Walsh--Hadamard
    orthant sign matrix for ``dim in (1, 2, 3)``.
    """
    d = _check_taylor_dim(dim)
    n_orth = 1 << d
    idx = np.arange(n_orth, dtype=np.int32)
    bits = idx[:, None] & idx[None, :]
    pop = np.zeros_like(bits)
    for ax in range(d):
        pop += (bits >> ax) & 1
    return np.where((pop & 1) == 0, 1.0, -1.0).astype(np.float64)


def walsh_hadamard_8() -> np.ndarray:
    """Return the symmetric 8x8 3D Walsh--Hadamard octant sign matrix."""
    return walsh_hadamard(3)


@lru_cache(maxsize=256)
def _build_full_binomial_shift_cached(
    order: int, rho: float, dim: int = 3
) -> np.ndarray:
    """Build exact full-Taylor child-to-parent shift ``S_full`` for orthant
    ``(+, ..., +)``.
    """
    d = _check_taylor_dim(dim)
    p = int(order)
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
    order: int,
    pde_order: int,
    sigma_child_key: float,
    rho: float,
    dim: int = 3,
) -> np.ndarray:
    """Cached canonical ``(+, ..., +)`` orthant M2M matrix ``T_m2m`` (``L2L =
    T_m2m.T``).
    """
    d = _check_taylor_dim(dim)
    basis_c = _build_taylor_basis_cached(order, pde_order, sigma_child_key, rho, d)
    basis_p = _build_taylor_basis_cached(
        order, pde_order, 4.0 * sigma_child_key, rho, d
    )
    s_full = _build_full_binomial_shift_cached(order, rho, d)
    comp_rows = np.asarray(
        [basis_c.full_idx[mi] for mi in basis_c.comp_ids], dtype=np.int32
    )
    a_unscaled = basis_p.proj_mat.T @ s_full[:, comp_rows]  # (n_modes, n_modes)
    t_m2m = (a_unscaled / basis_p.b_norms[:, None]) * basis_c.b_norms[None, :]
    t_m2m = np.ascontiguousarray(t_m2m, dtype=np.float64)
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
    """Return canonical ``(+, ..., +)`` orthant M2M matrix :math:`T_{\\text{M2M}}`.

    Satisfies :math:`\\tilde{\\mathbf{B}}^{(p)}(\\tfrac{1}{2}\\mathbf{u}_c +
    (\\tfrac{1}{4}, \\dots, \\tfrac{1}{4})) = T_{\\text{M2M}}
    \\tilde{\\mathbf{B}}^{(c)}(\\mathbf{u}_c)` to machine precision; the adjoint
    ``T_m2m.T`` is the exact canonical ``(+, ..., +)`` orthant L2L matrix.
    """
    d = _check_taylor_dim(dim)
    return _build_taylor_octant_m2m_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_child), float(rho), d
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
    full_idx = basis.full_idx
    comp_ids = basis.comp_ids
    inv_b = 1.0 / basis.b_norms

    if d == 2:
        # Swap (x, y) <-> (y, x): psi_(a, b)(y, x) = psi_(b, a)(x, y)
        rows_y2x = np.asarray(
            [full_idx[(ay, ax)] for (ax, ay) in comp_ids], dtype=np.int32
        )
        w_y2x_raw = basis.proj_mat[rows_y2x, :].T
        w_y2x = np.ascontiguousarray(
            (w_y2x_raw * inv_b[:, None]) * basis.b_norms[None, :]
        )
        w_y2x.setflags(write=False)
        return (w_y2x, w_y2x)

    # 3D cyclic permutations:
    #   z2y: (x', y', z') = (z, x, y), z2x: (x', y', z') = (y, z, x)
    rows_z2y = np.asarray(
        [full_idx[(az, ax, ay)] for (ax, ay, az) in comp_ids], dtype=np.int32
    )
    rows_z2x = np.asarray(
        [full_idx[(ay, az, ax)] for (ax, ay, az) in comp_ids], dtype=np.int32
    )
    w_z2y_raw = basis.proj_mat[rows_z2y, :].T
    w_z2x_raw = basis.proj_mat[rows_z2x, :].T
    w_z2y = np.ascontiguousarray(
        (w_z2y_raw * inv_b[:, None]) * basis.b_norms[None, :]
    )
    w_z2x = np.ascontiguousarray(
        (w_z2x_raw * inv_b[:, None]) * basis.b_norms[None, :]
    )
    w_y2z = w_z2x
    w_x2z = w_z2y
    for arr in (w_z2y, w_z2x):
        arr.setflags(write=False)
    return (w_z2y, w_z2x, w_y2z, w_x2z)


def build_taylor_axis_swaps(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    rho: float = DEFAULT_RHO,
    dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Return exact Cartesian axis-swap matrices for ``dim in (1, 2, 3)``.

    - ``dim == 3``: returns ``(W_z2y, W_z2x, W_y2z, W_x2z)`` where
      :math:`\\tilde{\\mathbf{B}}(z, x, y) = W_{z\\to y}
      \\tilde{\\mathbf{B}}(x, y, z)` and :math:`\\tilde{\\mathbf{B}}(y, z, x)
      = W_{z\\to x} \\tilde{\\mathbf{B}}(x, y, z)`.
    - ``dim == 2``: returns ``(W_y2x, W_x2y)`` where
      :math:`\\tilde{\\mathbf{B}}(y, x) = W_{y\\to x}
      \\tilde{\\mathbf{B}}(x, y)` and :math:`W_{x\\to y} = W_{y\\to x}`
      (:math:`W_{y\\to x}^2 = I`).
    - ``dim == 1``: returns ``()`` (no transverse axes).
    """
    d = _check_taylor_dim(dim)
    swaps = _build_taylor_axis_swaps_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_b), float(rho), d
    )
    return tuple(arr.copy() for arr in swaps)


