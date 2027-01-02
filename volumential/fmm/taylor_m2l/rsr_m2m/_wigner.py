# SPDX-License-Identifier: MIT
"""Fast half-size orthogonal Wigner rotations and SO(3) Cartesian axis swaps."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh_tridiagonal

from volumential.fmm.taylor_m2l.basis import _freeze
from volumential.fmm.taylor_m2l.rsr_m2m import _so3_basis as _sb


@lru_cache(maxsize=64)
def _wigner_dy_block_cached(
    ell: int, beta_key: float
) -> tuple[np.ndarray, np.ndarray]:
    n = 2 * ell + 1
    if ell == 0:
        one, empty = np.ones((1, 1)), np.zeros((0, 0))
        _freeze(one, empty)
        return one, empty
    mv = np.arange(-ell, ell, dtype=np.float64)
    ev, evec = eigh_tridiagonal(
        np.zeros(n), -0.5 * np.sqrt((ell - mv) * (ell + mv + 1.0))
    )
    vc = np.power(1j, np.arange(n, dtype=np.int32))[:, None] * evec
    dc_m = (vc * np.exp(1j * beta_key * ev)[None, :]) @ vc.conj().T
    u, s2 = np.zeros((n, n), np.complex128), math.sqrt(0.5)
    u[0, ell] = 1.0
    for m in range(1, ell + 1):
        sg = -1.0 if (m & 1) else 1.0
        u[2 * m - 1, ell + m], u[2 * m - 1, ell - m] = s2, sg * s2
        u[2 * m, ell + m], u[2 * m, ell - m] = -1j * s2, 1j * sg * s2
    df = (u.conj() @ dc_m @ u.T).real
    ci, si = [0, *range(1, n, 2)], list(range(2, n, 2))
    d_cos = np.ascontiguousarray(df[np.ix_(ci, ci)], np.float64)
    d_sin = np.ascontiguousarray(df[np.ix_(si, si)], np.float64)
    _freeze(d_cos, d_sin)
    return d_cos, d_sin

def build_wigner_dy_cos_sin(
    order: int, beta: float = -_sb.BETA_BODY_DIAG
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Return cached ``(d_cos_by_l, d_sin_by_l)`` for ``l = 0..order``."""
    bk = float(f"{float(beta):.15g}")
    pairs = [_wigner_dy_block_cached(ell, bk) for ell in range(int(order) + 1)]
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)

def _wigner_rz_block(ell: int, gamma: float) -> np.ndarray:
    rz = np.eye(2 * ell + 1, dtype=np.float64)
    for m in range(1, ell + 1):
        ca, sa = math.cos(m * gamma), math.sin(m * gamma)
        ic, is_ = 2 * m - 1, 2 * m
        rz[ic, ic] = rz[is_, is_] = ca
        rz[is_, ic], rz[ic, is_] = -sa, sa
    return rz

def _wigner_full_zyz_block(
    ell: int, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    n = 2 * ell + 1
    dc, ds = _wigner_dy_block_cached(ell, float(f"{float(beta):.15g}"))
    dy = np.zeros((n, n), dtype=np.float64)
    ci, si = [0, *range(1, n, 2)], list(range(2, n, 2))
    dy[np.ix_(ci, ci)] = dc
    if ell > 0:
        dy[np.ix_(si, si)] = ds
    return np.ascontiguousarray(
        _wigner_rz_block(ell, gamma) @ dy @ _wigner_rz_block(ell, alpha), np.float64
    )

@lru_cache(maxsize=64)
def _build_so3_axis_swaps_cached(
    order: int, pde_order: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p, hp = int(order), 0.5 * math.pi
    brs = _sb._so3_branches(p, pde_order)
    nm = sum((ml + 1) ** 2 for _, ml in brs)
    w0, w1 = np.zeros((nm, nm)), np.zeros((nm, nm))
    dz = [_wigner_full_zyz_block(ell, math.pi, -hp, -hp).T for ell in range(p + 1)]
    col = 0
    for _, ml in brs:
        for ell in range(ml + 1):
            sz = 2 * ell + 1
            w0[col : col + sz, col : col + sz] = dz[ell]
            w1[col : col + sz, col : col + sz] = dz[ell].T
            col += sz
    w2, w3 = np.ascontiguousarray(w0.T), np.ascontiguousarray(w1.T)
    _freeze(w0, w1, w2, w3)
    return w0, w1, w2, w3

def build_so3_axis_swaps(
    order: int, *, pde_order: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly orthogonal :math:`O(p^3)` SO(3) axis-swap matrices."""
    sw = _build_so3_axis_swaps_cached(int(order), int(pde_order))
    return tuple(a.copy() for a in sw)  # type: ignore[return-value]
