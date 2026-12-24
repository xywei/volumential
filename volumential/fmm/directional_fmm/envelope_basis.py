# SPDX-License-Identifier: MIT
"""Orthonormal shifted-PDE Legendre envelopes for parabolic directional FMM.

In a directional cone with unit axis :math:`\\hat{\\mathbf{u}}` aligned with the
last local coordinate axis, demodulating a Helmholtz or Yukawa field via

.. math::

    u(\\mathbf{x}) = e^{a \\hat{\\mathbf{u}} \\cdot (\\mathbf{x} - \\mathbf{c})}
    v(\\boldsymbol{\\xi}),
    \\qquad a = \\begin{cases} i k & \\text{(Helmholtz)}, \\\\
    -\\kappa & \\text{(Yukawa)}, \\end{cases}

cancels the :math:`a^2` reaction term identically and yields the exact
constant-coefficient shifted PDE on :math:`[-1/2, 1/2]^d`:

.. math::

    (\\Delta_{\\boldsymbol{\\xi}} + 2 \\alpha \\, \\partial_{\\xi_{d-1}})
    v(\\boldsymbol{\\xi}) = 0,
    \\qquad \\alpha = a H_{\\mathrm{eff}}.

This module builds the exact orthonormal Legendre nullspace :math:`Q(\\alpha)`
via transverse-parity-blocked Sylvester / SVD factorizations with condition
number :math:`\\kappa(Q) = 1.0` and exact mode count:

* :math:`2 p + 1` in 2D
  (on :math:`\\mathbb{P}_{2p}(\\xi_x) \\otimes \\mathbb{P}_p(\\xi_y)`),
* :math:`(p + 1)^2` in 3D
  (on :math:`\\mathbb{P}_p(\\xi_x) \\otimes \\mathbb{P}_p(\\xi_y)
  \\otimes \\mathbb{P}_p(\\xi_z)`),

compressing every 3D directional cone from classical :math:`O(p^3)` down to
:math:`O(p^2)` (and 2D from :math:`O(p^2)` down to :math:`O(p)`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.polynomial import chebyshev as cheb, legendre as leg
from scipy.special import hankel1e, k0e


@lru_cache(maxsize=64)
def legendre_diff_matrix_1d(n: int) -> np.ndarray:
    """Return the exact 1D differentiation matrix in the orthonormal Legendre basis.

    Uses the :math:`L^2([-1/2, 1/2])`-orthonormal basis
    :math:`\\phi_k(\\xi) = \\sqrt{2 k + 1}\\, P_k(2 \\xi)` for
    :math:`k = 0, \\dots, n - 1`.

    :arg n: Number of 1D Legendre modes (degree up to ``n - 1``).
    :returns: Strictly upper-triangular ``(n, n)`` ``float64`` matrix ``D``
        such that ``d/dxi phi_k = sum_j D[j, k] phi_j``.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    d_mat = np.zeros((n, n), dtype=np.float64)
    for k in range(1, n):
        coeffs = np.zeros(k + 1, dtype=np.float64)
        coeffs[k] = 1.0
        dcoeffs = leg.legder(coeffs) * 2.0
        for j in range(len(dcoeffs)):
            d_mat[j, k] = dcoeffs[j] * np.sqrt((2 * k + 1) / (2 * j + 1))
    d_mat.setflags(write=False)
    return d_mat


def eval_orthonormal_legendre_1d(xi: np.ndarray, n: int) -> np.ndarray:
    """Evaluate the first *n* orthonormal Legendre polynomials on ``[-1/2, 1/2]``.

    :arg xi: 1D array of coordinates in ``[-1/2, 1/2]``.
    :arg n: Number of modes (degree up to ``n - 1``).
    :returns: Array of shape ``(len(xi), n)`` containing
        :math:`\\sqrt{2 k + 1}\\, P_k(2 \\xi)`.
    """
    xi_arr = np.asarray(xi, dtype=np.float64)
    vand = leg.legvander(2.0 * xi_arr, n - 1)
    scales = np.sqrt(2.0 * np.arange(n, dtype=np.float64) + 1.0)
    return vand * scales[None, :]


def shifted_pde_operator_matrix(
    dim: int,
    order: int,
    alpha: complex | float,
) -> np.ndarray:
    """Assemble the explicit shifted-PDE differential operator on the tensor basis.

    Returns :math:`L = D_x^2 + D_y^2 + 2 \\alpha D_y` in 2D (on
    :math:`\\mathbb{P}_{2p} \\otimes \\mathbb{P}_p`) and
    :math:`L = D_x^2 + D_y^2 + D_z^2 + 2 \\alpha D_z` in 3D (on
    :math:`\\mathbb{P}_p^{\\otimes 3}`).

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg order: Polynomial degree parameter :math:`p \\ge 1`.
    :arg alpha: Dimensionless shift parameter :math:`\\alpha = a H_{\\mathrm{eff}}`.
    :returns: Square matrix ``L`` in the orthonormal tensor Legendre basis.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    alpha_c = complex(alpha)
    is_real = abs(alpha_c.imag) == 0.0
    nz = order + 1
    dz = legendre_diff_matrix_1d(nz)
    az = dz @ dz + (2.0 * alpha_c.real if is_real else 2.0 * alpha_c) * dz
    if dim == 2:
        nx = 2 * order + 1
        dx = legendre_diff_matrix_1d(nx)
        dx2 = dx @ dx
        return np.kron(dx2, np.eye(nz)) + np.kron(np.eye(nx), az)
    nx = order + 1
    d1 = legendre_diff_matrix_1d(nx)
    d2 = d1 @ d1
    eye_n = np.eye(nx)
    return (
        np.kron(np.kron(d2, eye_n), eye_n)
        + np.kron(np.kron(eye_n, d2), eye_n)
        + np.kron(np.kron(eye_n, eye_n), az)
    )


@dataclass(frozen=True)
class ShiftedPDEBasis:
    """Orthonormal shifted-PDE Legendre nullspace on ``[-1/2, 1/2]^d``.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar order: Polynomial order parameter :math:`p`.
    :ivar alpha: Dimensionless shift :math:`\\alpha = a H_{\\mathrm{eff}}`.
    :ivar tensor_shape: 1D Legendre mode counts per axis:
        ``(2*p + 1, p + 1)`` in 2D or ``(p + 1, p + 1, p + 1)`` in 3D.
    :ivar n_modes: Exact shifted-PDE nullspace dimension:
        ``2*p + 1`` in 2D or ``(p + 1)**2`` in 3D.
    :ivar Q_loc: Orthonormal local-expansion basis matrix of shape
        ``(prod(tensor_shape), n_modes)`` satisfying
        :math:`(\\Delta + 2 \\alpha \\partial_{\\text{axis}}) Q_{\\mathrm{loc}} = 0`.
    :ivar Q_src: Orthonormal source-multipole basis matrix
        :math:`S_{\\mathrm{flip}} Q_{\\mathrm{loc}}` satisfying
        :math:`(\\Delta - 2 \\alpha \\partial_{\\text{axis}}) Q_{\\mathrm{src}} = 0`.
    :ivar residual: Relative Frobenius PDE residual
        :math:`\\|L Q_{\\mathrm{loc}}\\|_F / \\|L\\|_F`.
    :ivar condition_number: 2-norm condition number
        :math:`\\kappa(Q_{\\mathrm{loc}})`.
    """

    dim: int
    order: int
    alpha: complex
    tensor_shape: tuple[int, ...]
    n_modes: int
    Q_loc: np.ndarray
    Q_src: np.ndarray
    residual: float
    condition_number: float


def _solve_parity_block_nullspace(
    dp: np.ndarray,
    az: np.ndarray,
    order: int,
    alpha_c: complex,
    dtype: np.dtype,
) -> tuple[np.ndarray, float, float]:
    """Compute orthonormal nullspace of ``(dp x I + I x az)`` for one parity block.

    Returns ``(q_blk, res_sq, norm_L_sq)`` where ``q_blk`` has shape
    ``(m * nz, m)``. Uses the exact nilpotent Sylvester recursion when
    ``|alpha|`` is well-conditioned and falls back to exact block SVD for small
    ``|alpha|``.
    """
    m = dp.shape[0]
    nz = az.shape[0]
    eye_m = np.eye(m, dtype=dtype)
    eye_z = np.eye(nz, dtype=dtype)
    l_blk = np.kron(dp.astype(dtype, copy=False), eye_z) + np.kron(eye_m, az)
    norm_l_sq = float(np.sum(np.abs(l_blk) ** 2))

    # For large |alpha|, the nilpotent Sylvester solve is exact and O(m^2 * p^2).
    # For small |alpha| relative to order, block SVD avoids amplification.
    use_sylvester = abs(alpha_c) >= max(2.0, 0.75 * order)
    if use_sylvester:
        bz = az[:order, 1:]
        bzt_inv = np.linalg.inv(bz.T)
        c_tensor = np.zeros((m, nz, m), dtype=dtype)
        c_tensor[:, 0, :] = eye_m
        dp_cast = dp.astype(dtype, copy=False)
        for _ in range(order):
            rhs = -np.einsum("ab,bks->aks", dp_cast, c_tensor[:, :order, :])
            c_new = np.einsum("aks,kj->ajs", rhs, bzt_inv)
            if float(np.max(np.abs(c_new - c_tensor[:, 1:, :]))) < 1e-16:
                c_tensor[:, 1:, :] = c_new
                break
            c_tensor[:, 1:, :] = c_new
        q_blk, _ = np.linalg.qr(c_tensor.reshape(m * nz, m), mode="reduced")
        res_sq = float(np.sum(np.abs(l_blk @ q_blk) ** 2))
        if res_sq <= (1e-13**2) * max(norm_l_sq, 1.0):
            return q_blk, res_sq, norm_l_sq

    # Exact block SVD fallback: guaranteed machine-precision residual.
    _, _, vh = np.linalg.svd(l_blk, full_matrices=True)
    q_blk = np.ascontiguousarray(vh[-m:, :].conj().T)
    res_sq = float(np.sum(np.abs(l_blk @ q_blk) ** 2))
    return q_blk, res_sq, norm_l_sq


@lru_cache(maxsize=256)
def build_shifted_pde_basis(
    dim: int,
    order: int,
    alpha: complex | float,
) -> ShiftedPDEBasis:
    """Build the orthonormal shifted-PDE Legendre nullspace on ``[-1/2, 1/2]^d``.

    Constructs :math:`Q_{\\mathrm{loc}}(\\alpha)` satisfying
    :math:`(\\Delta + 2 \\alpha \\partial_{\\text{axis}}) Q_{\\mathrm{loc}} = 0`
    via transverse-parity-blocked Sylvester / SVD + QR factorizations, together
    with its exact axis-reflected source dual
    :math:`Q_{\\mathrm{src}}(\\alpha)
    = S_{\\mathrm{flip}} Q_{\\mathrm{loc}}(\\alpha)`.

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg order: Polynomial order parameter :math:`p \\ge 1`.
    :arg alpha: Dimensionless shift parameter :math:`\\alpha = a H_{\\mathrm{eff}}`.
        Must be nonzero (for the zero-frequency Laplace limit, use
        :func:`build_isotropic_pde_basis`).
    :returns: Cached :class:`ShiftedPDEBasis` with exact mode count ``2*p + 1``
        (2D) or ``(p + 1)**2`` (3D) and :math:`\\kappa(Q) = 1.0`.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    alpha_c = complex(alpha)
    if abs(alpha_c) == 0.0:
        raise ValueError(
            "alpha must be nonzero for shifted-PDE directional basis; "
            "use build_isotropic_pde_basis for alpha=0."
        )

    is_real = abs(alpha_c.imag) == 0.0
    dtype = np.dtype(np.float64 if is_real else np.complex128)
    alpha_val: float | complex = alpha_c.real if is_real else alpha_c

    nz = order + 1
    dz = legendre_diff_matrix_1d(nz)
    az = (dz @ dz + 2.0 * alpha_val * dz).astype(dtype, copy=False)

    res_sq_total = 0.0
    norm_l_sq_total = 0.0

    if dim == 2:
        nx = 2 * order + 1
        dx = legendre_diff_matrix_1d(nx)
        dx2 = dx @ dx
        n_modes = nx
        tensor_shape: tuple[int, ...] = (nx, nz)
        q_loc = np.zeros((nx * nz, n_modes), dtype=dtype)
        col = 0
        for par in (0, 1):
            idx = np.arange(par, nx, 2)
            m = len(idx)
            dp = dx2[np.ix_(idx, idx)]
            q_blk, res_sq, norm_sq = _solve_parity_block_nullspace(
                dp, az, order, alpha_c, dtype
            )
            res_sq_total += res_sq
            norm_l_sq_total += norm_sq
            full_idx = (idx[:, None] * nz + np.arange(nz)[None, :]).ravel()
            q_loc[full_idx, col : col + m] = q_blk
            col += m
        kz = np.tile(np.arange(nz), nx)
    else:
        nx = ny = order + 1
        d1 = legendre_diff_matrix_1d(nx)
        d2 = d1 @ d1
        n_modes = nx * ny
        tensor_shape = (nx, ny, nz)
        q_loc = np.zeros((nx * ny * nz, n_modes), dtype=dtype)
        col = 0
        for px in (0, 1):
            ix = np.arange(px, nx, 2)
            dx2_blk = d2[np.ix_(ix, ix)]
            mx = len(ix)
            for py in (0, 1):
                iy = np.arange(py, ny, 2)
                dy2_blk = d2[np.ix_(iy, iy)]
                my = len(iy)
                m = mx * my
                dp = np.kron(dx2_blk, np.eye(my)) + np.kron(np.eye(mx), dy2_blk)
                q_blk, res_sq, norm_sq = _solve_parity_block_nullspace(
                    dp, az, order, alpha_c, dtype
                )
                res_sq_total += res_sq
                norm_l_sq_total += norm_sq
                grid = (
                    ix[:, None, None] * (ny * nz)
                    + iy[None, :, None] * nz
                    + np.arange(nz)[None, None, :]
                ).ravel()
                q_loc[grid, col : col + m] = q_blk
                col += m
        kz = np.tile(np.arange(nz), nx * ny)

    signs = ((-1.0) ** kz).astype(np.float64)
    q_src = np.ascontiguousarray(q_loc * signs[:, None])
    q_loc = np.ascontiguousarray(q_loc)
    q_loc.setflags(write=False)
    q_src.setflags(write=False)

    residual = float(np.sqrt(res_sq_total / max(norm_l_sq_total, 1e-300)))
    # Verify orthonormality cheaply via Gram matrix Q^* Q
    gram = q_loc.conj().T @ q_loc
    s_gram = np.linalg.eigvalsh(0.5 * (gram + gram.conj().T))
    cond = float(np.sqrt(max(s_gram[-1], 0.0) / max(s_gram[0], 1e-300)))

    return ShiftedPDEBasis(
        dim=dim,
        order=order,
        alpha=alpha_c,
        tensor_shape=tensor_shape,
        n_modes=n_modes,
        Q_loc=q_loc,
        Q_src=q_src,
        residual=residual,
        condition_number=cond,
    )


def eval_shifted_pde_basis(
    basis: ShiftedPDEBasis,
    xi: np.ndarray,
    *,
    role: Literal["loc", "src"] = "loc",
) -> np.ndarray:
    """Evaluate the shifted-PDE Legendre basis at local coordinates *xi*.

    :arg basis: Precomputed :class:`ShiftedPDEBasis`.
    :arg xi: Array of shape ``(n_pts, dim)`` in ``[-1/2, 1/2]^d``.
    :arg role: ``"loc"`` for the target local basis :math:`Q_{\\mathrm{loc}}`
        or ``"src"`` for the source multipole basis :math:`Q_{\\mathrm{src}}`.
    :returns: Array of shape ``(n_pts, basis.n_modes)``.
    """
    xi_arr = np.asarray(xi, dtype=np.float64)
    if xi_arr.ndim != 2 or xi_arr.shape[1] != basis.dim:
        raise ValueError(
            f"xi must have shape (n_pts, {basis.dim}), got {xi_arr.shape}"
        )
    if role == "loc":
        q_mat = basis.Q_loc
    elif role == "src":
        q_mat = basis.Q_src
    else:
        raise ValueError(f"role must be 'loc' or 'src', got {role!r}")

    n_pts = xi_arr.shape[0]
    if n_pts == 0:
        return np.zeros((0, basis.n_modes), dtype=q_mat.dtype)

    if basis.dim == 2:
        nx, nz = basis.tensor_shape
        vx = eval_orthonormal_legendre_1d(xi_arr[:, 0], nx)
        vz = eval_orthonormal_legendre_1d(xi_arr[:, 1], nz)
        # BLAS GEMM: (n_pts, nx * nz) @ (nx * nz, n_modes)
        v_mat = (vx[:, :, None] * vz[:, None, :]).reshape(n_pts, nx * nz)
        return v_mat @ q_mat

    nx, ny, nz = basis.tensor_shape
    vx = eval_orthonormal_legendre_1d(xi_arr[:, 0], nx)
    vy = eval_orthonormal_legendre_1d(xi_arr[:, 1], ny)
    vz = eval_orthonormal_legendre_1d(xi_arr[:, 2], nz)
    v_mat = (
        vx[:, :, None, None] * vy[:, None, :, None] * vz[:, None, None, :]
    ).reshape(n_pts, nx * ny * nz)
    return v_mat @ q_mat


@dataclass(frozen=True)
class IsotropicPDEBasis:
    """Orthonormal isotropic Helmholtz/Yukawa/Laplace basis on ``[-1/2, 1/2]^d``.

    Built as the :math:`2^d`-parity-blocked nullspace of
    :math:`P_{\\mathbb{P}_{p-2}}(\\Delta_{\\boldsymbol{\\xi}} - \\beta^2) u = 0`
    on total-degree :math:`\\mathbb{P}_p([-1/2, 1/2]^d)`, with exact mode count
    ``2*p + 1`` in 2D and ``(p + 1)**2`` in 3D and :math:`\\kappa(Q) = 1.0`.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar order: Total polynomial degree :math:`p`.
    :ivar reaction_coeff: Real scalar :math:`-a^2 H^2` (``+k^2 H^2`` for
        Helmholtz, ``-kappa^2 H^2`` for Yukawa, ``0.0`` for Laplace).
    :ivar n_modes: Exact isotropic PDE mode count (``2*p + 1`` or ``(p + 1)**2``).
    :ivar multi_indices: Integer array of shape ``(n_poly, dim)`` for total
        degree :math:`\\le p`.
    :ivar Q: Real orthonormal basis matrix of shape ``(n_poly, n_modes)``.
    :ivar residual: Relative residual of
        :math:`P_{\\mathbb{P}_{p-2}}(\\Delta + c) Q`.
    :ivar condition_number: 2-norm condition number :math:`\\kappa(Q)`.
    """

    dim: int
    order: int
    reaction_coeff: float
    n_modes: int
    multi_indices: np.ndarray
    Q: np.ndarray
    residual: float
    condition_number: float


@lru_cache(maxsize=256)
def build_isotropic_pde_basis(
    dim: int,
    order: int,
    reaction_coeff: float,
) -> IsotropicPDEBasis:
    """Build the real orthonormal isotropic PDE-conforming Legendre basis.

    Solves :math:`P_{\\mathbb{P}_{p-2}}(\\Delta_{\\boldsymbol{\\xi}} + c) u = 0`
    where ``c = reaction_coeff`` equals :math:`+k^2 H^2` for Helmholtz,
    :math:`-\\kappa^2 H^2` for Yukawa, and ``0.0`` for Laplace.

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg order: Total polynomial degree :math:`p \\ge 1`.
    :arg reaction_coeff: Real PDE reaction coefficient ``-a^2 * H^2``.
    :returns: Cached :class:`IsotropicPDEBasis`.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")

    n1 = order + 1
    d1 = legendre_diff_matrix_1d(n1)
    d2 = d1 @ d1

    if dim == 2:
        mi_list = [(i, j) for i in range(n1) for j in range(n1 - i)]
        n_modes = 2 * order + 1
    else:
        mi_list = [
            (i, j, k)
            for i in range(n1)
            for j in range(n1 - i)
            for k in range(n1 - i - j)
        ]
        n_modes = (order + 1) ** 2

    mi = np.asarray(mi_list, dtype=np.int32)
    n_poly = mi.shape[0]
    mi_to_idx = {tuple(int(v) for v in row): idx for idx, row in enumerate(mi)}
    deg_sum = np.sum(mi, axis=1)
    row_mask = deg_sum <= order - 2
    row_indices = np.flatnonzero(row_mask)

    # Assemble sparse-structured P_{p-2}(Delta + reaction_coeff) on total-deg <= p.
    weights = np.array([1 << ax for ax in range(dim)], dtype=np.int32)
    parities = ((mi & 1) @ weights).astype(np.int32)

    q_iso = np.zeros((n_poly, n_modes), dtype=np.float64)
    col = 0
    res_sq = 0.0
    norm_sq = 0.0

    for par in range(1 << dim):
        c_idx = np.flatnonzero(parities == par)
        r_idx = np.flatnonzero((parities == par) & row_mask)
        n_c = len(c_idx)
        n_r = len(r_idx)
        n_null = n_c - n_r
        if n_null <= 0:
            continue
        if n_r == 0:
            q_iso[c_idx, col : col + n_c] = np.eye(n_c, dtype=np.float64)
            col += n_c
            continue

        r_local = {int(g): loc for loc, g in enumerate(r_idx)}
        blk = np.zeros((n_r, n_c), dtype=np.float64)
        for loc_c, g_c in enumerate(c_idx):
            tup = mi_list[int(g_c)]
            if int(g_c) in r_local:
                blk[r_local[int(g_c)], loc_c] += reaction_coeff
            for ax in range(dim):
                deg_ax = tup[ax]
                for target_deg in range(deg_ax - 2, -1, -2):
                    val = d2[target_deg, deg_ax]
                    if val == 0.0:
                        continue
                    t_list = list(tup)
                    t_list[ax] = target_deg
                    g_r = mi_to_idx.get(tuple(t_list))
                    if g_r is not None and g_r in r_local:
                        blk[r_local[g_r], loc_c] += val

        norm_sq += float(np.sum(blk * blk))
        _, _, vh = np.linalg.svd(blk, full_matrices=True)
        q_blk = np.ascontiguousarray(vh[n_r:, :].T)
        res_sq += float(np.sum((blk @ q_blk) ** 2))
        q_iso[c_idx, col : col + n_null] = q_blk
        col += n_null

    if col != n_modes:
        raise RuntimeError(f"Expected {n_modes} isotropic PDE modes, built {col}")

    q_iso = np.ascontiguousarray(q_iso)
    q_iso.setflags(write=False)
    mi.setflags(write=False)

    residual = (
        float(np.sqrt(res_sq / max(norm_sq, 1e-300)))
        if len(row_indices) > 0
        else 0.0
    )
    gram = q_iso.T @ q_iso
    s_gram = np.linalg.eigvalsh(0.5 * (gram + gram.T))
    cond = float(np.sqrt(max(s_gram[-1], 0.0) / max(s_gram[0], 1e-300)))

    return IsotropicPDEBasis(
        dim=dim,
        order=order,
        reaction_coeff=float(reaction_coeff),
        n_modes=n_modes,
        multi_indices=mi,
        Q=q_iso,
        residual=residual,
        condition_number=cond,
    )


def eval_isotropic_pde_basis(
    basis: IsotropicPDEBasis,
    xi: np.ndarray,
) -> np.ndarray:
    """Evaluate the isotropic PDE-conforming Legendre basis at *xi*.

    :arg basis: Precomputed :class:`IsotropicPDEBasis`.
    :arg xi: Array of shape ``(n_pts, dim)`` in ``[-1/2, 1/2]^d``.
    :returns: Real ``float64`` array of shape ``(n_pts, basis.n_modes)``.
    """
    xi_arr = np.asarray(xi, dtype=np.float64)
    if xi_arr.ndim != 2 or xi_arr.shape[1] != basis.dim:
        raise ValueError(
            f"xi must have shape (n_pts, {basis.dim}), got {xi_arr.shape}"
        )
    n_pts = xi_arr.shape[0]
    if n_pts == 0:
        return np.zeros((0, basis.n_modes), dtype=np.float64)

    n1 = basis.order + 1
    v_axes = [
        eval_orthonormal_legendre_1d(xi_arr[:, ax], n1) for ax in range(basis.dim)
    ]
    mi = basis.multi_indices
    if basis.dim == 2:
        v_poly = v_axes[0][:, mi[:, 0]] * v_axes[1][:, mi[:, 1]]
    else:
        v_poly = (
            v_axes[0][:, mi[:, 0]] * v_axes[1][:, mi[:, 1]] * v_axes[2][:, mi[:, 2]]
        )
    return v_poly @ basis.Q


def compare_envelope_vs_chebyshev(
    dim: int,
    order: int,
    *,
    kernel_type: Literal["helmholtz", "yukawa"] = "helmholtz",
    wavenumber: float = 8.0,
    box_size: float = 1.0,
    c_par: float = 1.5,
    n_pts: int = 400,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compare shifted-PDE Legendre vs uncompressed Chebyshev in a wedge.

    Evaluates a demodulated Helmholtz or Yukawa Green's function from an
    off-axis point source at parabolic distance ``r = max(3 H, c_par k H^2)``
    onto random points inside ``[-H/2, H/2]^d`` and fits:

    1. Orthonormal shifted-PDE Legendre basis (:math:`2p+1` modes in 2D,
       :math:`(p+1)^2` modes in 3D).
    2. Uncompressed tensor Chebyshev at the *same* degree ``p``
       (:math:`(p+1)^d` modes).
    3. Uncompressed tensor Chebyshev at matched DOF
       (:math:`m_{\\mathrm{cheb}}^d \\approx n_{\\mathrm{modes}}`).

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg order: Polynomial order parameter :math:`p`.
    :arg kernel_type: ``"helmholtz"`` or ``"yukawa"``.
    :arg wavenumber: Positive wavenumber :math:`k` or Yukawa
        parameter :math:`\\kappa`.
    :arg box_size: Target box side length :math:`H`.
    :arg c_par: Parabolic separation factor for the source distance.
    :arg n_pts: Number of random test points in ``[-H/2, H/2]^d``.
    :arg seed: RNG seed for reproducible test points.
    :returns: Dictionary of mode counts, relative :math:`L_2` fit errors,
        compression ratio, and accuracy gain at matched DOF.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if kernel_type not in ("helmholtz", "yukawa"):
        raise ValueError(f"unknown kernel_type={kernel_type!r}")

    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.5 * box_size, 0.5 * box_size, size=(n_pts, dim))
    r_dist = max(3.0 * box_size, c_par * wavenumber * box_size * box_size)
    src = np.zeros(dim, dtype=np.float64)
    src[0] = 0.23 * box_size
    if dim == 3:
        src[1] = -0.11 * box_size
    src[-1] = -r_dist + 0.17 * box_size

    diff = pts - src[None, :]
    r_sq = np.sum(diff * diff, axis=1)
    dist = np.sqrt(r_sq)
    proj = diff[:, -1]
    r_perp_sq = np.maximum(r_sq - proj * proj, 0.0)
    excess = np.where(
        proj > 0.0,
        r_perp_sq / np.maximum(dist + proj, 1e-300),
        dist - proj,
    )
    if kernel_type == "helmholtz":
        a_param: complex | float = 1j * wavenumber
        v_true = (
            0.25j * hankel1e(0, wavenumber * dist) * np.exp(1j * wavenumber * excess)
            if dim == 2
            else np.exp(1j * wavenumber * excess) / (4.0 * np.pi * dist)
        )
    else:
        a_param = -float(wavenumber)
        v_true = (
            (k0e(wavenumber * dist) / (2.0 * np.pi)) * np.exp(-wavenumber * excess)
            if dim == 2
            else np.exp(-wavenumber * excess) / (4.0 * np.pi * dist)
        )
    v_norm = float(np.linalg.norm(v_true))

    # 1. Shifted-PDE orthonormal Legendre basis
    basis = build_shifted_pde_basis(dim, order, a_param * box_size)
    phi_pde = eval_shifted_pde_basis(basis, pts / box_size, role="loc")
    c_pde, *_ = np.linalg.lstsq(phi_pde, v_true, rcond=None)
    err_pde = float(np.linalg.norm(phi_pde @ c_pde - v_true) / v_norm)

    # 2. Uncompressed tensor Chebyshev at matched DOF
    m_match = max(2, round(basis.n_modes ** (1.0 / dim)))
    vc_match = [
        cheb.chebvander(2.0 * pts[:, ax] / box_size, m_match - 1)
        for ax in range(dim)
    ]
    if dim == 2:
        phi_match = (vc_match[0][:, :, None] * vc_match[1][:, None, :]).reshape(
            n_pts, -1
        )
    else:
        phi_match = (
            vc_match[0][:, :, None, None]
            * vc_match[1][:, None, :, None]
            * vc_match[2][:, None, None, :]
        ).reshape(n_pts, -1)
    c_match, *_ = np.linalg.lstsq(phi_match, v_true, rcond=None)
    err_cheb_matched = float(np.linalg.norm(phi_match @ c_match - v_true) / v_norm)

    # 3. Uncompressed tensor Chebyshev at same order p: (p + 1)^d modes
    m_same = order + 1
    vc_same = [
        cheb.chebvander(2.0 * pts[:, ax] / box_size, m_same - 1) for ax in range(dim)
    ]
    if dim == 2:
        phi_same = (vc_same[0][:, :, None] * vc_same[1][:, None, :]).reshape(
            n_pts, -1
        )
    else:
        phi_same = (
            vc_same[0][:, :, None, None]
            * vc_same[1][:, None, :, None]
            * vc_same[2][:, None, None, :]
        ).reshape(n_pts, -1)
    c_same, *_ = np.linalg.lstsq(phi_same, v_true, rcond=None)
    err_cheb_same_p = float(np.linalg.norm(phi_same @ c_same - v_true) / v_norm)

    return {
        "dim": dim,
        "order": order,
        "pde_modes": basis.n_modes,
        "cheb_same_order_modes": int(phi_same.shape[1]),
        "cheb_matched_dof_modes": int(phi_match.shape[1]),
        "cheb_matched_dof_order": int(m_match - 1),
        "pde_residual": basis.residual,
        "pde_condition_number": basis.condition_number,
        "err_shifted_pde": err_pde,
        "err_cheb_matched_dof": err_cheb_matched,
        "err_cheb_same_order": err_cheb_same_p,
        "dof_compression_ratio": float(phi_same.shape[1] / basis.n_modes),
        "accuracy_gain_at_matched_dof": float(
            err_cheb_matched / max(err_pde, 1e-16)
        ),
    }
