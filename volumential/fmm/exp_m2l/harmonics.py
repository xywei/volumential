# SPDX-License-Identifier: MIT
"""Real spherical/solid harmonics, Wigner axis rotations, and octant M2M."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.fmm import pde_recurrence as _pr
from volumential.fmm.taylor_m2l.basis import walsh_hadamard
from volumential.fmm.taylor_m2l.rsr_m2m._wigner import _build_so3_axis_swaps_cached


def _sh_mode_parities(order: int) -> np.ndarray:
    """Return 3-bit ``(x, y, z)`` octant parity codes ``0..7`` for harmonics."""
    p = int(order)
    pars = np.empty((p + 1) ** 2, dtype=np.int32)
    for n in range(p + 1):
        b = n * n
        pars[b] = (n & 1) << 2
        if n > 0:
            k = np.arange(1, n + 1, dtype=np.int32)
            pz = ((n - k) & 1) << 2
            pars[b + 2 * k - 1] = (k & 1) | pz
            pars[b + 2 * k] = ((k - 1) & 1) | 2 | pz
    return pars


def _walsh_hadamard_8() -> np.ndarray:
    """Return the exact ``8 x 8`` 3D Walsh--Hadamard octant sign matrix."""
    return walsh_hadamard(3).copy()

def _cs_phase_vec(order: int) -> np.ndarray:
    """Return Condon--Shortley ``(-1)^m`` phase vector for degree ``0..order``."""
    p = int(order)
    s = np.ones((p + 1) ** 2, dtype=np.float64)
    for n in range(1, p + 1):
        for m in range(1, n + 1, 2):
            s[n * n + 2 * m - 1] = s[n * n + 2 * m] = -1.0
    return s

def _bcast_pts(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Broadcast ``(x, y, z)`` to ``(N, 3)`` float64 points and return shape."""
    xa, ya, za = np.broadcast_arrays(
        np.asarray(x, np.float64), np.asarray(y, np.float64),
        np.asarray(z, np.float64))
    return np.column_stack((xa.ravel(), ya.ravel(), za.ravel())), xa.shape

def eval_real_spherical_harmonics(
    order: int, x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Schmidt-normalized real spherical harmonics and radii."""
    p, (pts, orig) = int(order), _bcast_pts(x, y, z)
    n_modes, r_flat = (p + 1) ** 2, np.sqrt(np.sum(pts * pts, axis=1))
    r = r_flat.reshape(orig)
    if pts.shape[0] == 0:
        return np.empty((*orig, n_modes), dtype=np.float64), r
    nz, unit = r_flat > 0.0, np.zeros_like(pts)
    unit[nz], unit[~nz, 2] = pts[nz] / r_flat[nz, None], 1.0
    s_flat = _pr.eval_laplace_3d(unit, p, radius=1.0, normalization="schmidt")
    assert isinstance(s_flat, np.ndarray)
    return np.ascontiguousarray(s_flat.reshape((*orig, n_modes)), np.float64), r

def _scaled_spherical_in_ratio(n: int, gr: np.ndarray) -> np.ndarray:
    """Compute :math:`(2n+1)!!\\, i_n(x) / x^n` stably for all :math:`x \\ge 0`."""
    x = np.asarray(gr, dtype=np.float64)
    return np.ascontiguousarray(
        _pr.reduced_spherical_bessel_i(n, x.ravel())[:, n].reshape(x.shape),
        dtype=np.float64)

def _scaled_spherical_kn_ratio(n: int, gr: np.ndarray) -> np.ndarray:
    """Compute :math:`\\frac{2}{\\pi}\\frac{x^{n+1}}{(2n-1)!!} k_n(x)` stably."""
    x = np.asarray(gr, dtype=np.float64)
    poly = term = np.ones_like(x)
    for k in range(1, n + 1):
        term = term * x * (float(2 * (n - k + 1)) / float(k * (2 * n - k + 1)))
        poly = poly + term
    return np.exp(-x) * poly


def eval_regular_solid_harmonics(
    order: int, x: np.ndarray, y: np.ndarray, z: np.ndarray,
    *, kappa_b: float = 0.0,
) -> np.ndarray:
    """Evaluate normalized regular solid harmonics :math:`R_{n,m}`."""
    p, gamma, (pts, orig) = int(order), float(kappa_b), _bcast_pts(x, y, z)
    n_modes = (p + 1) ** 2
    if pts.shape[0] == 0:
        return np.empty((*orig, n_modes), dtype=np.float64)
    vals = _pr.eval_laplace_3d(pts, p, radius=1.0, normalization="schmidt")
    assert isinstance(vals, np.ndarray)
    if gamma == 0.0:
        return np.ascontiguousarray(vals.reshape((*orig, n_modes)), np.float64)
    out = np.array(vals, dtype=np.float64, copy=True)
    fn = _pr.reduced_spherical_bessel_i(
        p, abs(gamma) * np.sqrt(np.sum(pts * pts, axis=1))
    )
    for n in range(p + 1):
        out[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
    return np.ascontiguousarray(out.reshape((*orig, n_modes)), np.float64)


def _dispatch_particles_exp(
    lap_fn: Callable[..., np.ndarray], yuk_fn: Callable[..., np.ndarray],
    box_starts: np.ndarray, box_ends: np.ndarray, centers: np.ndarray,
    box_extents: np.ndarray | float, pts: np.ndarray, vals: np.ndarray,
    order: int, kappa: float, backend: _pr.KernelBackend,
    chunks: _pr.ScatteredBoxChunks | None,
) -> np.ndarray:
    """Shared Laplace/Yukawa scattered-particle P2M/L2P dispatcher."""
    p, kap = int(order), float(kappa)
    radii = np.broadcast_to(
        np.asarray(box_extents, np.float64), (int(np.asarray(box_starts).shape[0]),)
    )
    kw: dict[str, Any] = {
        "normalization": "schmidt", "backend": backend, "chunks": chunks,
    }
    if kap == 0.0:
        return lap_fn(box_starts, box_ends, centers, radii, pts, vals, p, **kw)
    if kap < 0.0:
        raise ValueError(f"kappa must be >= 0, got {kappa!r}")
    return yuk_fn(box_starts, box_ends, centers, radii, pts, vals, p, kap, **kw)


def p2m_particles_exp(
    box_starts: np.ndarray, box_ends: np.ndarray, centers: np.ndarray,
    box_extents: np.ndarray | float, sources: np.ndarray, charges: np.ndarray,
    order: int, *, kappa: float = 0.0, backend: _pr.KernelBackend = "auto",
    chunks: _pr.ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Form Schmidt-normalized 3D ``exp_m2l`` multipoles from particles."""
    return _dispatch_particles_exp(
        _pr.p2m_laplace_3d, _pr.p2m_yukawa_3d, box_starts, box_ends, centers,
        box_extents, sources, charges, order, kappa, backend, chunks,
    )


def l2p_particles_exp(
    box_starts: np.ndarray, box_ends: np.ndarray, centers: np.ndarray,
    box_extents: np.ndarray | float, targets: np.ndarray, locals_arr: np.ndarray,
    order: int, *, kappa: float = 0.0, backend: _pr.KernelBackend = "auto",
    chunks: _pr.ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Evaluate Schmidt-normalized 3D ``exp_m2l`` locals at targets."""
    return _dispatch_particles_exp(
        _pr.l2p_laplace_3d, _pr.l2p_yukawa_3d, box_starts, box_ends, centers,
        box_extents, targets, locals_arr, order, kappa, backend, chunks,
    )


def eval_singular_solid_harmonics(
    order: int, x: np.ndarray, y: np.ndarray, z: np.ndarray,
    *, kappa_b: float = 0.0,
) -> np.ndarray:
    """Evaluate normalized singular solid harmonics :math:`K_{n,m}`."""
    p, gamma = int(order), float(kappa_b)
    s_vals, r = eval_real_spherical_harmonics(p, x, y, z)
    out, inv_r, gr = np.empty_like(s_vals), 1.0 / r, gamma * r
    rp = inv_r.copy()
    for n in range(p + 1):
        rad = rp if gamma == 0.0 else rp * _scaled_spherical_kn_ratio(n, gr)
        sl = slice(n * n, (n + 1) ** 2)
        out[..., sl] = s_vals[..., sl] * rad[..., None]
        rp = rp * inv_r
    return out


@lru_cache(maxsize=32)
def build_wigner_axis_rotations(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact block-diagonal Wigner axis-rotation matrices for ``z -> y/x``."""
    p = int(order)
    w_z2y_so3, w_z2x_so3, _, _ = _build_so3_axis_swaps_cached(p, 2)
    s = _cs_phase_vec(p)
    w_z2y = np.ascontiguousarray(s[:, None] * w_z2y_so3 * s[None, :], np.float64)
    w_z2x = np.ascontiguousarray(s[:, None] * w_z2x_so3 * s[None, :], np.float64)
    return w_z2y, w_z2x, np.ascontiguousarray(w_z2y.T), np.ascontiguousarray(w_z2x.T)


def _pack_wigner_block_diag(
    order: int, w_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pack block-diagonal Wigner rotation into ``(2*p+1, n_sh)`` arrays."""
    p = int(order)
    n_sh, n_bw = (p + 1) ** 2, 2 * p + 1
    w_val, w_col = np.zeros((n_bw, n_sh)), np.zeros((n_bw, n_sh), np.int32)
    for n in range(p + 1):
        s0, w = n * n, 2 * n + 1
        w_val[:w, s0 : s0 + w] = w_mat[s0 : s0 + w, s0 : s0 + w].T
        w_col[:w, s0 : s0 + w] = np.arange(s0, s0 + w, dtype=np.int32)[:, None]
        w_col[w:, s0 : s0 + w] = s0
    return np.ascontiguousarray(w_val), np.ascontiguousarray(w_col)
