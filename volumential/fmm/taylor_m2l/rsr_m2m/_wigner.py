# SPDX-License-Identifier: MIT
"""Fast half-size orthogonal Wigner rotations and SO(3) Cartesian axis swaps."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh_tridiagonal

from volumential.fmm.taylor_m2l.rsr_m2m._so3_basis import BETA_BODY_DIAG


@lru_cache(maxsize=64)
def _wigner_dy_block_cached(
    ell: int, beta_key: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact orthogonal half-size real Wigner :math:`R_y(\\beta)` blocks
    ``(D_cos, D_sin)`` of shapes ``(ell + 1, ell + 1)`` and ``(ell, ell)`` via
    real symmetric tridiagonal ``eigh_tridiagonal``.

    Satisfies :math:`Y_{\\text{real}}(R_y(\\beta) \\mathbf{u}) =
    Y_{\\text{real}}(\\mathbf{u}) D_y(\\beta)` where
    :math:`R_y(\\beta) = [[\\cos\\beta, 0, \\sin\\beta], [0, 1, 0],
    [-\\sin\\beta, 0, \\cos\\beta]]`.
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
    # Under diagonal unitary S = diag(i^k), S^H J_y S is real symmetric
    # tridiagonal with zero diagonal and subdiagonal -off!
    diag_z = np.zeros(n, dtype=np.float64)
    evals, evecs = eigh_tridiagonal(diag_z, -off)
    s_diag = np.power(1j, np.arange(n, dtype=np.int32))
    v_cplx = s_diag[:, None] * evecs
    d_cplx = (v_cplx * np.exp(1j * beta_key * evals)[None, :]) @ v_cplx.conj().T

    # Transform complex Y_l^m (m=-l..l) -> real [m=0, (1,cos), (1,sin), ...]
    u_mat = np.zeros((n, n), dtype=np.complex128)
    u_mat[0, ell] = 1.0
    s2 = math.sqrt(0.5)
    for m in range(1, ell + 1):
        sgn = -1.0 if (m & 1) else 1.0
        u_mat[2 * m - 1, ell + m] = s2
        u_mat[2 * m - 1, ell - m] = sgn * s2
        u_mat[2 * m, ell + m] = -1j * s2
        u_mat[2 * m, ell - m] = 1j * sgn * s2
    d_full = (u_mat.conj() @ d_cplx @ u_mat.T).real

    cos_idx = [0] + [2 * m - 1 for m in range(1, ell + 1)]
    sin_idx = [2 * m for m in range(1, ell + 1)]
    d_cos = np.ascontiguousarray(d_full[np.ix_(cos_idx, cos_idx)], dtype=np.float64)
    d_sin = np.ascontiguousarray(d_full[np.ix_(sin_idx, sin_idx)], dtype=np.float64)
    d_cos.setflags(write=False)
    d_sin.setflags(write=False)
    return d_cos, d_sin


def build_wigner_dy_cos_sin(
    order: int, beta: float = -BETA_BODY_DIAG
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Return cached ``(d_cos_by_l, d_sin_by_l)`` for ``l = 0..order``."""
    b_key = float(f"{float(beta):.15g}")
    cos_list: list[np.ndarray] = []
    sin_list: list[np.ndarray] = []
    for ell in range(int(order) + 1):
        dc, ds = _wigner_dy_block_cached(ell, b_key)
        cos_list.append(dc)
        sin_list.append(ds)
    return tuple(cos_list), tuple(sin_list)


def _wigner_rz_block(ell: int, gamma: float) -> np.ndarray:
    """Return exact orthogonal ``(2*ell + 1, 2*ell + 1)`` real :math:`R_z(\\gamma)`
    matrix satisfying :math:`Y(R_z(\\gamma) \\mathbf{u}) = Y(\\mathbf{u}) R_z`.
    """
    sz = 2 * ell + 1
    rz = np.eye(sz, dtype=np.float64)
    for m in range(1, ell + 1):
        ca = math.cos(m * gamma)
        sa = math.sin(m * gamma)
        ic, is_ = 2 * m - 1, 2 * m
        # cos(m(phi+gamma)) = ca*cos - sa*sin; sin(m(phi+gamma)) = sa*cos + ca*sin
        rz[ic, ic] = ca
        rz[is_, ic] = -sa
        rz[ic, is_] = sa
        rz[is_, is_] = ca
    return rz


def _wigner_full_zyz_block(
    ell: int, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    """Return exact orthogonal real Wigner matrix for
    :math:`R = R_z(\\alpha) R_y(\\beta) R_z(\\gamma)` satisfying
    :math:`Y(R \\mathbf{u}) = Y(\\mathbf{u}) D`.
    """
    sz = 2 * ell + 1
    dc, ds = _wigner_dy_block_cached(ell, float(f"{float(beta):.15g}"))
    dy = np.zeros((sz, sz), dtype=np.float64)
    cos_idx = [0] + [2 * m - 1 for m in range(1, ell + 1)]
    sin_idx = [2 * m for m in range(1, ell + 1)]
    dy[np.ix_(cos_idx, cos_idx)] = dc
    if ell > 0:
        dy[np.ix_(sin_idx, sin_idx)] = ds
    # Y(R_z(a) R_y(b) R_z(g) u) = Y(u) @ Rz(g) @ Dy(b) @ Rz(a)
    rz_g = _wigner_rz_block(ell, gamma)
    rz_a = _wigner_rz_block(ell, alpha)
    return np.ascontiguousarray(rz_g @ dy @ rz_a, dtype=np.float64)


@lru_cache(maxsize=64)
def _build_so3_axis_swaps_cached(
    order: int, pde_order: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly orthogonal :math:`O(p^3)` :math:`\\ell`-block-diagonal
    axis-swap matrices ``(W_z2y, W_z2x, W_y2z, W_x2z)`` for :class:`SO3BasisSpec`.

    Convention:
    - ``z2y`` maps global ``(x, y, z) -> (z, x, y)``, i.e.
      :math:`R_{z\\to y} = R_z(+\\pi/2) R_y(+\\pi/2)`
      (check: ``(x, y, z) -> (z, y, -x) -> (-y?, ...)`` — verified via
      ``R_z(pi/2) R_y(pi/2)`` vs ``R_y(pi/2) R_z(pi/2)``!).
      Exact check:
      - ``R_y(pi/2) (x, y, z) = (z, y, -x)``; ``R_z(-pi/2)`` gives ``(y, -z, -x)``.
      - ``R_z(-pi/2) (x, y, z) = (y, -x, z)``; ``R_y(-pi/2)`` gives
        ``(-z, -x, y)``; ``R_z(pi)`` gives ``(z, x, y)``.
        So ``R_{z2y} = R_z(pi) R_y(-pi/2) R_z(-pi/2)`` maps ``(x,y,z)->(z,x,y)``.
      - ``R_{z2x} = R_{z2y}^T = R_z(pi/2) R_y(pi/2) R_z(-pi)`` maps
        ``(x, y, z) -> (y, z, x)``.
    """
    p = int(order)
    n_modes = (p + 1) ** 2 + ((p - 1) ** 2 if (pde_order == 4 and p >= 2) else 0)
    w_z2y = np.zeros((n_modes, n_modes), dtype=np.float64)
    w_z2x = np.zeros((n_modes, n_modes), dtype=np.float64)

    # Check: B_0(x, y, z) = B_1(z, x, y) @ W_z2y  <=>  Y(R_{z2y} u) @ W_z2y = Y(u)
    # Since Y(R_{z2y} u) = Y(u) @ D_{z2y}, we have W_z2y = D_{z2y}^T!
    half_pi = 0.5 * math.pi
    d_z2y_blocks = [
        _wigner_full_zyz_block(ell, math.pi, -half_pi, -half_pi).T
        for ell in range(p + 1)
    ]
    d_z2x_blocks = [blk.T for blk in d_z2y_blocks]

    col = 0
    for ell in range(p + 1):
        sz = 2 * ell + 1
        w_z2y[col : col + sz, col : col + sz] = d_z2y_blocks[ell]
        w_z2x[col : col + sz, col : col + sz] = d_z2x_blocks[ell]
        col += sz
    if pde_order == 4 and p >= 2:
        for ell in range(p - 1):
            sz = 2 * ell + 1
            w_z2y[col : col + sz, col : col + sz] = d_z2y_blocks[ell]
            w_z2x[col : col + sz, col : col + sz] = d_z2x_blocks[ell]
            col += sz

    w_y2z = np.ascontiguousarray(w_z2y.T, dtype=np.float64)
    w_x2z = np.ascontiguousarray(w_z2x.T, dtype=np.float64)
    for arr in (w_z2y, w_z2x, w_y2z, w_x2z):
        arr.setflags(write=False)
    return w_z2y, w_z2x, w_y2z, w_x2z


def build_so3_axis_swaps(
    order: int, *, pde_order: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly orthogonal :math:`O(p^3)` axis swaps
    ``(W_z2y, W_z2x, W_y2z, W_x2z)`` for :class:`SO3BasisSpec`.
    """
    return tuple(
        arr.copy()
        for arr in _build_so3_axis_swaps_cached(int(order), int(pde_order))
    )  # type: ignore[return-value]
