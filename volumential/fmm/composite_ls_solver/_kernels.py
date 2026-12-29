# SPDX-License-Identifier: MIT
"""Iterated Green kernels and separable 1D-Gaussian box volume quadrature."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss


# ---------------------------------------------------------------------------
# Section 1: Iterated Green kernels & quadratic variable coefficients
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuadraticCoeff:
    """Spatially varying quadratic coefficient ``c(x) = c0 + c1.x + c2 |x|^2``.

    Parameters
    ----------
    c0 : float
        Constant term.
    c1 : tuple[float, ...]
        Linear gradient vector (length 2 in 2D, length 3 in 3D).
    c2 : float
        Isotropic quadratic coefficient multiplying ``|x|^2``.
    """

    c0: float
    c1: tuple[float, ...]
    c2: float

    @property
    def dim(self) -> int:
        """Spatial dimension inferred from ``c1``."""
        return len(self.c1)

    def eval_points(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate ``c(x)`` on an array of points with shape ``(..., dim)``."""
        c1_arr = np.asarray(self.c1, dtype=np.float64)
        lin = np.tensordot(pts, c1_arr, axes=([-1], [0]))
        r2 = np.sum(pts * pts, axis=-1)
        return self.c0 + lin + self.c2 * r2

    def eval_2d(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate ``c(x, y)`` for separate 2D coordinate arrays."""
        return (
            self.c0
            + self.c1[0] * x
            + self.c1[1] * y
            + self.c2 * (x * x + y * y)
        )


def laplace_2d_iterated_kernel(
    r: np.ndarray | float,
    order: int = 1,
) -> np.ndarray:
    """Evaluate 2D Laplace fundamental and iterated kernels ``H^(m)(r)``.

    For ``order == 0`` returns ``G(r) = -log(r) / (2 pi)`` satisfying
    ``-Delta G = delta``. For ``order >= 1`` returns

    .. math::

       H^{(m)}(r) = -\\frac{1}{2\\pi} \\frac{r^{2m}}{4^m (m!)^2}
                    (\\log r - h_m), \\qquad h_m = \\sum_{j=1}^m \\frac{1}{j},

    which satisfies ``Delta H^(m) = H^(m-1)`` pointwise for ``r > 0``.
    """
    if order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    r_arr = np.asarray(r, dtype=np.float64)
    r_safe = np.maximum(r_arr, 1e-300)
    if order == 0:
        return (-1.0 / (2.0 * np.pi)) * np.log(r_safe)
    hm = sum(1.0 / j for j in range(1, order + 1))
    denom = float((4**order) * (math.factorial(order) ** 2))
    out = (
        (-1.0 / (2.0 * np.pi * denom))
        * (r_safe ** (2 * order))
        * (np.log(r_safe) - hm)
    )
    return np.where(r_arr == 0.0, 0.0, out)


def laplace_3d_iterated_kernel(
    r: np.ndarray | float,
    order: int = 1,
) -> np.ndarray:
    """Evaluate 3D Laplace fundamental and iterated kernels ``H^(m)(r)``.

    For ``order == 0`` returns ``G(r) = 1 / (4 pi r)`` satisfying
    ``-Delta G = delta``. For ``order >= 1`` returns ``H^(m)(r)`` satisfying
    ``-Delta H^(m) = H^(m-1)``; in particular ``H^(1)(r) = -r / (8 pi)``,
    ``H^(2)(r) = r^3 / (96 pi)``, and ``H^(3)(r) = -r^5 / (2880 pi)``.
    """
    if order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    r_arr = np.asarray(r, dtype=np.float64)
    if order == 0:
        return 1.0 / (4.0 * np.pi * np.maximum(r_arr, 1e-300))
    sign = -1.0 if (order % 2 == 1) else 1.0
    denom = 4.0 * np.pi * float(math.factorial(2 * order))
    return (sign / denom) * (r_arr ** (2 * order - 1))


def helmholtz_3d_iterated_kernel(
    r: np.ndarray | float,
    wavenumber: float,
    order: int = 1,
) -> np.ndarray:
    """Evaluate 3D Helmholtz fundamental and iterated kernels ``H_k^(m)(r)``.

    For ``order == 0`` returns ``G_k(r) = exp(i k r) / (4 pi r)`` satisfying
    ``(-Delta - k^2) G_k = delta``. For ``order in {1, 2, 3}`` returns
    ``H_k^(m)(r)`` satisfying ``(Delta + k^2) H_k^(m) = H_k^(m-1)``:

    - ``order == 1``: ``H_k^(1)(r) = -i exp(i k r) / (8 pi k)``
    - ``order == 2``: ``H_k^(2)(r) = -(k r + i) exp(i k r) / (32 pi k^3)``
    - ``order == 3``:
      ``H_k^(3)(r) = (i (k r)^2 - 3 k r - 3 i) exp(i k r) / (192 pi k^5)``
    """
    if wavenumber <= 0.0:
        raise ValueError(f"wavenumber must be positive, got {wavenumber}")
    r_arr = np.asarray(r, dtype=np.float64)
    kr = wavenumber * r_arr
    exp_ikr = np.exp(1j * kr)
    if order == 0:
        return exp_ikr / (4.0 * np.pi * np.maximum(r_arr, 1e-300))
    if order == 1:
        return (-1j / (8.0 * np.pi * wavenumber)) * exp_ikr
    if order == 2:
        return (-(kr + 1j) / (32.0 * np.pi * (wavenumber**3))) * exp_ikr
    if order == 3:
        num = 1j * (kr * kr) - 3.0 * kr - 3j
        return (num / (192.0 * np.pi * (wavenumber**5))) * exp_ikr
    raise ValueError(f"order must be in {{0, 1, 2, 3}}, got {order}")


def verify_iterated_kernel_identities(
    wavenumber: float = 2.0,
) -> dict[str, Any]:
    """Verify iterated-kernel PDE identities numerically by finite differences.

    Checks ``Delta H^(m) = H^(m-1)`` for 2D Laplace (orders 1..3),
    ``-Delta H^(m) = H^(m-1)`` for 3D Laplace (orders 1..3), and
    ``(Delta + k^2) H_k^(m) = H_k^(m-1)`` for 3D Helmholtz (orders 1..3)
    using a fourth-order radial stencil.
    """
    r0 = 0.85
    eps = 1e-4

    def _rad_lap(fn: Callable[[float], Any], dim: int) -> Any:
        fp2 = fn(r0 + 2.0 * eps)
        fp1 = fn(r0 + eps)
        f0 = fn(r0)
        fm1 = fn(r0 - eps)
        fm2 = fn(r0 - 2.0 * eps)
        d1 = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * eps)
        d2 = (-fp2 + 16.0 * fp1 - 30.0 * f0 + 16.0 * fm1 - fm2) / (
            12.0 * eps * eps
        )
        return d2 + ((dim - 1.0) / r0) * d1

    res_2d: dict[str, float] = {}
    res_3d: dict[str, float] = {}
    res_h3: dict[str, float] = {}
    for m in (1, 2, 3):
        lhs_2d = _rad_lap(
            lambda rv, ord_=m: float(laplace_2d_iterated_kernel(rv, ord_)),
            dim=2,
        )
        rhs_2d = float(laplace_2d_iterated_kernel(r0, m - 1))
        res_2d[f"order_{m}"] = float(abs(lhs_2d - rhs_2d) / abs(rhs_2d))

        lhs_3d = -_rad_lap(
            lambda rv, ord_=m: float(laplace_3d_iterated_kernel(rv, ord_)),
            dim=3,
        )
        rhs_3d = float(laplace_3d_iterated_kernel(r0, m - 1))
        res_3d[f"order_{m}"] = float(abs(lhs_3d - rhs_3d) / abs(rhs_3d))

        lhs_h3 = _rad_lap(
            lambda rv, ord_=m: complex(
                helmholtz_3d_iterated_kernel(rv, wavenumber, ord_)
            ),
            dim=3,
        ) + (wavenumber**2) * complex(
            helmholtz_3d_iterated_kernel(r0, wavenumber, m)
        )
        rhs_h3 = complex(helmholtz_3d_iterated_kernel(r0, wavenumber, m - 1))
        res_h3[f"order_{m}"] = float(abs(lhs_h3 - rhs_h3) / abs(rhs_h3))

    return {
        "laplace_2d": res_2d,
        "laplace_3d": res_3d,
        "helmholtz_3d": res_h3,
        "wavenumber": float(wavenumber),
    }


# ---------------------------------------------------------------------------
# Section 2: Separable 1D-Gaussian exact box volume potential quadrature
# ---------------------------------------------------------------------------


_GAUSS_RULE_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_GL_QUAD_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_gl(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached Gauss-Legendre nodes and weights on ``[-1, 1]``."""
    if n not in _GL_QUAD_CACHE:
        _GL_QUAD_CACHE[n] = leggauss(n)
    return _GL_QUAD_CACHE[n]


def _build_gaussian_transform_rule(
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 16-digit quadrature nodes ``t`` and weights for ``log r`` or ``1/r``.

    Uses 24-pt Gauss-Legendre on ``t in [0, 1]`` and graded composite
    Gauss-Legendre on ``s = log(t) in [0, 20]`` achieving ``~1e-16`` accuracy
    across self-box, neighbor-box, and box-edge targets.
    """
    if dim in _GAUSS_RULE_CACHE:
        return _GAUSS_RULE_CACHE[dim]
    xi_0, wi_0 = _get_gl(24)
    t_low = 0.5 * (xi_0 + 1.0)
    w_low_dt = 0.5 * wi_0
    w_low_dtt = w_low_dt / t_low

    xi_s, wi_s = _get_gl(14)
    s_edges = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 14.0, 20.0])
    s_hi = np.concatenate(
        [
            0.5 * (a + b) + 0.5 * (b - a) * xi_s
            for a, b in itertools.pairwise(s_edges)
        ]
    )
    w_hi_ds = np.concatenate(
        [0.5 * (b - a) * wi_s for a, b in itertools.pairwise(s_edges)]
    )
    t_hi = np.exp(s_hi)
    t_all = np.concatenate([t_low, t_hi])
    if dim == 2:
        w_all = np.concatenate([w_low_dtt, w_hi_ds]) / (2.0 * np.pi)
    elif dim == 3:
        w_all = np.concatenate([w_low_dt, t_hi * w_hi_ds]) / (
            2.0 * (np.pi**1.5)
        )
    else:
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    _GAUSS_RULE_CACHE[dim] = (t_all, w_all)
    return t_all, w_all


def _eval_1d_gauss_leg_batch(
    x_pts: np.ndarray,
    t_vals: np.ndarray,
    n_leg: int,
    n_q: int = 22,
) -> np.ndarray:
    """Evaluate ``int_{-1}^1 P_k(y) exp(-t^2 (x - y)^2) dy`` for all ``(t, x)``.

    Vectorized over both ``t_vals`` (shape ``(T,)``) and ``x_pts`` (shape
    ``(M,)``), returning shape ``(T, M, n_leg)``. Splits the clamped support
    at ``x`` so each half-interval is monotone and exact to ``~1e-16``.
    """
    xi_q, wi_q = _get_gl(n_q)
    half_w = 6.5 / np.maximum(t_vals, 1e-12)  # (T,)
    a_arr = np.maximum(-1.0, x_pts[None, :] - half_w[:, None])  # (T, M)
    b_arr = np.minimum(1.0, x_pts[None, :] + half_w[:, None])  # (T, M)
    mid = np.clip(x_pts[None, :], a_arr, b_arr)
    out = np.zeros((len(t_vals), len(x_pts), n_leg), dtype=np.float64)

    for lo, hi in ((a_arr, mid), (mid, b_arr)):
        mask = hi > lo + 1e-15
        if not np.any(mask):
            continue
        ti, mi = np.where(mask)
        av = lo[ti, mi][:, None]  # (K, 1)
        bv = hi[ti, mi][:, None]
        xv = x_pts[mi][:, None]
        tv = t_vals[ti][:, None]
        y = 0.5 * (av + bv) + 0.5 * (bv - av) * xi_q[None, :]  # (K, n_q)
        w = 0.5 * (bv - av) * wi_q[None, :]
        kern = np.exp(-((tv * (xv - y)) ** 2)) * w
        p_mat = np.empty((y.shape[0], n_q, n_leg), dtype=np.float64)
        p_mat[:, :, 0] = 1.0
        if n_leg > 1:
            p_mat[:, :, 1] = y
        for k in range(1, n_leg - 1):
            p_mat[:, :, k + 1] = (
                (2 * k + 1) * y * p_mat[:, :, k] - k * p_mat[:, :, k - 1]
            ) / (k + 1)
        out[ti, mi, :] += np.einsum("kq,kql->kl", kern, p_mat)
    return out


def _eval_2d_box_potential_tensor(
    x_1d: np.ndarray,
    y_1d: np.ndarray,
    box_h: float,
    box_order: int,
    v_inv: np.ndarray,
) -> np.ndarray:
    """Exact 2D Laplace potential matrix from a box to a 1D tensor grid.

    Targets are the ``len(x_1d) * len(y_1d)`` tensor-product points
    ``(x_1d[i], y_1d[j])`` in ``[-1, 1]`` relative box coordinates (C-order).
    """
    half_h = 0.5 * box_h
    t_all, w_t = _build_gaussian_transform_rule(dim=2)
    mx = _eval_1d_gauss_leg_batch(x_1d, t_all, box_order)  # (T, Nx, p)
    my = _eval_1d_gauss_leg_batch(y_1d, t_all, box_order)  # (T, Ny, p)
    # modal[ix, iy, a, b] = sum_t w_t * mx[t, ix, a] * my[t, iy, b]
    modal = np.einsum("t,tia,tjb->ijab", w_t, mx, my)
    sub_coeff = float(np.sum(w_t * 4.0 * np.exp(-(t_all * t_all))))
    modal[:, :, 0, 0] -= sub_coeff

    area_scale = half_h * half_h
    modal *= area_scale
    modal[:, :, 0, 0] -= (area_scale * math.log(half_h) / (2.0 * np.pi)) * 4.0
    nodal = np.einsum("ijab,ak,bl->ijkl", modal, v_inv, v_inv)
    return nodal.reshape(len(x_1d) * len(y_1d), box_order * box_order)


def _eval_2d_box_potential_points(
    x_rel: np.ndarray,
    y_rel: np.ndarray,
    box_h: float,
    box_order: int,
    v_inv: np.ndarray,
) -> np.ndarray:
    """Exact 2D Laplace potential matrix from a box to arbitrary targets."""
    half_h = 0.5 * box_h
    t_all, w_t = _build_gaussian_transform_rule(dim=2)
    mx = _eval_1d_gauss_leg_batch(x_rel, t_all, box_order)  # (T, M, p)
    my = _eval_1d_gauss_leg_batch(y_rel, t_all, box_order)  # (T, M, p)
    modal = np.einsum("t,tma,tmb->mab", w_t, mx, my)
    sub_coeff = float(np.sum(w_t * 4.0 * np.exp(-(t_all * t_all))))
    modal[:, 0, 0] -= sub_coeff

    area_scale = half_h * half_h
    modal *= area_scale
    modal[:, 0, 0] -= (area_scale * math.log(half_h) / (2.0 * np.pi)) * 4.0
    nodal = np.einsum("mab,ai,bj->mij", modal, v_inv, v_inv)
    return nodal.reshape(len(x_rel), box_order * box_order)


def _eval_3d_box_potential_tensor(
    x_1d: np.ndarray,
    y_1d: np.ndarray,
    z_1d: np.ndarray,
    box_h: float,
    box_order: int,
    v_inv: np.ndarray,
) -> np.ndarray:
    """Exact 3D Laplace potential matrix from a cube box to a 3D tensor grid."""
    half_h = 0.5 * box_h
    t_all, w_t = _build_gaussian_transform_rule(dim=3)
    mx = _eval_1d_gauss_leg_batch(x_1d, t_all, box_order, n_q=20)  # (T, Nx, p)
    my = _eval_1d_gauss_leg_batch(y_1d, t_all, box_order, n_q=20)  # (T, Ny, p)
    mz = _eval_1d_gauss_leg_batch(z_1d, t_all, box_order, n_q=20)  # (T, Nz, p)
    # Transform 1D Legendre modal -> 1D nodal first for O(T * p^2) cost!
    nx_m = np.einsum("tia,ak->tik", mx, v_inv)
    ny_m = np.einsum("tjb,bl->tjl", my, v_inv)
    nz_m = np.einsum("tkc,cm->tkm", mz, v_inv)
    # Contract over t into (Nx, Ny, Nz, p, p, p)
    nodal = np.einsum("t,tia,tjb,tkc->ijkabc", w_t, nx_m, ny_m, nz_m)
    nodal *= half_h * half_h
    return nodal.reshape(
        len(x_1d) * len(y_1d) * len(z_1d), box_order**3
    )


def _eval_3d_box_potential_points(
    x_rel: np.ndarray,
    y_rel: np.ndarray,
    z_rel: np.ndarray,
    box_h: float,
    box_order: int,
    v_inv: np.ndarray,
) -> np.ndarray:
    """Exact 3D Laplace potential matrix from a cube box to arbitrary points."""
    half_h = 0.5 * box_h
    t_all, w_t = _build_gaussian_transform_rule(dim=3)
    mx = _eval_1d_gauss_leg_batch(x_rel, t_all, box_order, n_q=20)
    my = _eval_1d_gauss_leg_batch(y_rel, t_all, box_order, n_q=20)
    mz = _eval_1d_gauss_leg_batch(z_rel, t_all, box_order, n_q=20)
    nx_m = np.einsum("tma,ai->tmi", mx, v_inv)
    ny_m = np.einsum("tmb,bj->tmj", my, v_inv)
    nz_m = np.einsum("tmc,ck->tmk", mz, v_inv)
    nodal = np.einsum("t,tmi,tmj,tmk->mijk", w_t, nx_m, ny_m, nz_m)
    nodal *= half_h * half_h
    return nodal.reshape(len(x_rel), box_order**3)



def _safe_rel_norm(err_norm: float, ref_norm: float) -> float:
    """Compute ``err_norm / ref_norm`` without ``NaN`` when ``ref_norm == 0``."""
    if ref_norm == 0.0:
        return 0.0 if err_norm == 0.0 else float("inf")
    return float(err_norm / ref_norm)

