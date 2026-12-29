# SPDX-License-Identifier: MIT
"""Cached 1D/3D quadrature, orthonormal Legendre, and monomial polynomial helpers."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leg2poly, leggauss, legvander


_UNIT_5_1D = np.linspace(0.0, 1.0, 5, dtype=np.float64)
_UNIT_5_U, _UNIT_5_V = np.meshgrid(_UNIT_5_1D, _UNIT_5_1D, indexing="ij")
_UNIT_5_UF = _UNIT_5_U.ravel()
_UNIT_5_VF = _UNIT_5_V.ravel()


@lru_cache(maxsize=64)
def _cached_leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached 1D Gauss-Legendre nodes and weights on ``[-1, 1]``."""
    t, w = leggauss(int(n))
    t.setflags(write=False)
    w.setflags(write=False)
    return t, w


@lru_cache(maxsize=32)
def _total_degree_exponents(degree: int) -> np.ndarray:
    """Return ``(n_modes, 3)`` integer multi-indices with ``i + j + k <= degree``."""
    exps = [
        (i, j, k)
        for total in range(degree + 1)
        for i in range(total, -1, -1)
        for j in range(total - i, -1, -1)
        for k in (total - i - j,)
    ]
    arr = np.asarray(exps, dtype=np.int64)
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=32)
def _legendre_norms(degree: int) -> np.ndarray:
    """Orthonormalization weights ``sqrt((2*n + 1) / 2)`` on ``[-1, 1]``."""
    n = np.arange(degree + 1, dtype=np.float64)
    arr = np.sqrt((2.0 * n + 1.0) / 2.0)
    arr.setflags(write=False)
    return arr


def _eval_orthonormal_legendre_3d(xi: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate total-degree ``<= degree`` orthonormal 3D Legendre basis."""
    exps = _total_degree_exponents(degree)
    norms = _legendre_norms(degree)
    vx = legvander(xi[:, 0], degree) * norms[None, :]
    vy = legvander(xi[:, 1], degree) * norms[None, :]
    vz = legvander(xi[:, 2], degree) * norms[None, :]
    return vx[:, exps[:, 0]] * vy[:, exps[:, 1]] * vz[:, exps[:, 2]]


@lru_cache(maxsize=32)
def _legendre_to_monomial_1d(degree: int) -> np.ndarray:
    """Return ``(q+1, q+1)`` matrix mapping 1D orthonormal Legendre to monomials."""
    mat = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    for n in range(degree + 1):
        c_leg = np.zeros(n + 1, dtype=np.float64)
        c_leg[n] = math.sqrt((2.0 * n + 1.0) / 2.0)
        poly = leg2poly(c_leg)
        mat[: len(poly), n] = poly
    mat.setflags(write=False)
    return mat


@lru_cache(maxsize=32)
def _cheb_nodes_to_monomial_1d(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D Chebyshev-Lobatto nodes and monomial conversion matrix."""
    if degree == 0:
        nodes = np.array([0.0], dtype=np.float64)
        inv_v = np.array([[1.0]], dtype=np.float64)
    else:
        nodes = np.cos(
            np.pi * np.arange(degree + 1, dtype=np.float64) / float(degree)
        )
        vander = np.vander(nodes, N=degree + 1, increasing=True)
        inv_v = np.linalg.inv(vander)
    nodes.setflags(write=False)
    inv_v.setflags(write=False)
    return nodes, inv_v


@lru_cache(maxsize=32)
def _cheb_grid_3d(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``((q+1)^3, 3)`` Chebyshev-Lobatto points and 1D inv Vandermonde."""
    nodes, inv_v = _cheb_nodes_to_monomial_1d(degree)
    gx, gy, gz = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    pts.setflags(write=False)
    return pts, inv_v


def _eval_monomial_3d(coeffs: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Evaluate 3D tensor monomial polynomial ``coeffs`` at points ``pts``."""
    d0, d1, d2 = coeffs.shape
    p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    px = np.vander(p[:, 0], N=d0, increasing=True)
    py = np.vander(p[:, 1], N=d1, increasing=True)
    pz = np.vander(p[:, 2], N=d2, increasing=True)
    # Separable contraction: (n, d0) x (d0, d1, d2) -> (n, d1, d2) -> (n, d2) -> (n,)
    t1 = np.tensordot(px, coeffs, axes=([1], [0]))
    t2 = np.einsum("njk,nj->nk", t1, py)
    return np.einsum("nk,nk->n", t2, pz)


def _eval_monomial_3d_val_and_grad(
    coeffs: np.ndarray, pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D monomial polynomial value and gradient in local coordinates."""
    d0, d1, d2 = coeffs.shape
    p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    n = len(p)

    px = np.vander(p[:, 0], N=d0, increasing=True)
    py = np.vander(p[:, 1], N=d1, increasing=True)
    pz = np.vander(p[:, 2], N=d2, increasing=True)

    dpx = np.zeros_like(px)
    if d0 > 1:
        dpx[:, 1:] = px[:, :-1] * np.arange(1, d0, dtype=np.float64)[None, :]
    dpy = np.zeros_like(py)
    if d1 > 1:
        dpy[:, 1:] = py[:, :-1] * np.arange(1, d1, dtype=np.float64)[None, :]
    dpz = np.zeros_like(pz)
    if d2 > 1:
        dpz[:, 1:] = pz[:, :-1] * np.arange(1, d2, dtype=np.float64)[None, :]

    # Fast BLAS matrix multiplication instead of unoptimized einsum
    c_mat = coeffs.reshape(d0, d1 * d2)
    t_x = (px @ c_mat).reshape(n, d1, d2)
    t_dx = (dpx @ c_mat).reshape(n, d1, d2)

    t_xz = np.sum(t_x * pz[:, None, :], axis=2)
    val = np.sum(t_xz * py, axis=1)

    grad = np.empty((n, 3), dtype=coeffs.dtype)
    grad[:, 0] = np.sum(np.sum(t_dx * pz[:, None, :], axis=2) * py, axis=1)
    grad[:, 1] = np.sum(t_xz * dpy, axis=1)
    grad[:, 2] = np.sum(np.sum(t_x * dpz[:, None, :], axis=2) * py, axis=1)
    return val, grad


def _laplacian_monomial(coeffs: np.ndarray) -> np.ndarray:
    """Apply the 3D Laplacian operator to a monomial coefficient tensor."""
    d0, d1, d2 = coeffs.shape
    out = np.zeros_like(coeffs)
    if d0 >= 3:
        w = np.arange(2, d0, dtype=np.float64) * np.arange(
            1, d0 - 1, dtype=np.float64
        )
        out[:-2, :, :] += coeffs[2:, :, :] * w[:, None, None]
    if d1 >= 3:
        w = np.arange(2, d1, dtype=np.float64) * np.arange(
            1, d1 - 1, dtype=np.float64
        )
        out[:, :-2, :] += coeffs[:, 2:, :] * w[None, :, None]
    if d2 >= 3:
        w = np.arange(2, d2, dtype=np.float64) * np.arange(
            1, d2 - 1, dtype=np.float64
        )
        out[:, :, :-2] += coeffs[:, :, 2:] * w[None, None, :]
    return out


def _mul_r2_same_shape(coeffs: np.ndarray) -> np.ndarray:
    """Multiply a monomial tensor by ``x^2 + y^2 + z^2``, growing shape by 2."""
    d0, d1, d2 = coeffs.shape
    out = np.zeros((d0 + 2, d1 + 2, d2 + 2), dtype=coeffs.dtype)
    out[2:, :-2, :-2] += coeffs
    out[:-2, 2:, :-2] += coeffs
    out[:-2, :-2, 2:] += coeffs
    return out


def _orthonormal_frame_from_normal(normal: np.ndarray) -> np.ndarray:
    """Build a ``(3, 3)`` orthogonal matrix whose first column is ``normal``."""
    e0 = np.asarray(normal, dtype=np.float64)
    e0 = e0 / max(float(np.linalg.norm(e0)), 1e-30)
    ref = (
        np.array([0.0, 0.0, 1.0]) if abs(e0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    )
    e1 = np.cross(e0, ref)
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(e0, e1)
    return np.column_stack([e0, e1, e2])


def _recenter_and_rotate_monomial(
    coeffs: np.ndarray,
    old_center: np.ndarray,
    old_halfwidth: float,
    new_center: np.ndarray,
    new_halfwidth: float,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    """Transform box-local monomials exactly to a new center/frame via Chebyshev."""
    deg = coeffs.shape[0] - 1
    cheb_s, inv_v = _cheb_grid_3d(deg)
    rot = np.eye(3, dtype=np.float64) if rotation is None else rotation
    phys = new_center[None, :] + float(new_halfwidth) * (cheb_s @ rot.T)
    old_s = (phys - old_center[None, :]) / float(old_halfwidth)
    vals = _eval_monomial_3d(coeffs, old_s).reshape(deg + 1, deg + 1, deg + 1)
    c = np.tensordot(inv_v, vals, axes=([1], [0]))
    c = np.tensordot(inv_v, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(inv_v, c, axes=([1], [2])).transpose(1, 2, 0)
    grid = np.indices((deg + 1, deg + 1, deg + 1)).sum(axis=0)
    return np.where(grid <= deg, c, 0.0)


def _composite_gl(
    edges: np.ndarray | list[float], n_per: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss-Legendre rule over breakpoint intervals ``edges``."""
    t, w = _cached_leggauss(n_per)
    e = np.asarray(edges, dtype=np.float64)
    widths = e[1:] - e[:-1]
    x = (e[:-1, None] + 0.5 * widths[:, None] * (t[None, :] + 1.0)).ravel()
    wx = (0.5 * widths[:, None] * w[None, :]).ravel()
    return x, wx
