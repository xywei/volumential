# SPDX-License-Identifier: MIT
"""Composite closed-loop Lippmann-Schwinger solver and normal-collar collapse.

Implements a unified two-component field representation
(``BoxField + SingularField``) for variable-coefficient elliptic PDEs and
singular boundary-collar sources with zero volume mesh grading:

1. **Closed-loop 2D L-shape Lippmann-Schwinger GMRES solver**: solves
   ``(-Delta + c(x)) u = f`` with Dirichlet data on the non-convex
   270-degree L-shape domain where ``u ~ r^(2/3)`` near the reentrant corner.
   Both the smooth coarse-box volume density and the RCIP-compressed boundary
   density are solved jointly inside GMRES; inside every matvec, the singular
   coupling ``c(x) w_layer(sigma)`` is lifted to boundary integrals via
   iterated Green kernels and Almansi polynomial peeling from the live
   boundary traces of ``sigma``. Viewed through the classical Multiple
   Reciprocity Method (MRM; Nowak & Brebbia 1989), this scheme truncates
   iterated-kernel lifting at 1--2 singular peeling steps and hands the
   resulting smooth remainder to the unfitted boxcode, avoiding MRM's
   high-order polyharmonic divergence and cancellation.
2. **Closed-loop 3D variable-coefficient Laplace and Helmholtz solvers**:
   verifies joint GMRES solution of ``(-Delta - k^2 + c(x)) u = f`` on 3D
   domains (unit ball for Laplace and Helmholtz, and uniform-box cube for
   Laplace) using the 3D iterated kernels ``H(r) = -r / (8 pi)`` and
   ``H_k(r) = -i exp(i k r) / (8 pi k)`` with Almansi linear/quadratic
   peeling.
3. **Variable-curvature normal-collar scale collapse and singular-RHS BVP**:
   evaluates volume potentials of boundary-singular densities
   ``d(x)^alpha g(s) chi(d / delta)`` on variable-curvature 2D curves
   (ellipse, starfish) and 3D surfaces (ellipsoid ``1:1.5:2.5``, wavy torus)
   using the exact Weingarten principal-curvature Jacobian
   ``J(s, d) = (1 - kappa_1(s) d)(1 - kappa_2(s) d)`` and solves a full
   ``d^(-1/2)`` singular-RHS Poisson BVP on curved domains to ``< 1e-10``
   with zero volume grading.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import roots_jacobi, spherical_jn, spherical_yn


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


# ---------------------------------------------------------------------------
# Section 3: Deliverable 1 — 2D 270-deg L-shape closed-loop GMRES solver
# ---------------------------------------------------------------------------


def _cauchy_panel_weights_leg(
    z_a: complex,
    z_b: complex,
    z_targets: np.ndarray,
    leg_inv: np.ndarray,
    *,
    is_self: bool = False,
) -> np.ndarray:
    """Helsing-Ojala exact Legendre recurrence for ``int d(zeta)/(zeta - z)``."""
    z_mid = 0.5 * (z_a + z_b)
    z_half = 0.5 * (z_b - z_a)
    t_t = (z_targets - z_mid) / z_half
    n_gl = leg_inv.shape[0]
    q_mat = np.zeros((len(z_targets), n_gl), dtype=np.complex128)
    if is_self:
        t_real = np.real(t_t)
        q_mat[:, 0] = np.log(np.abs((1.0 - t_real) / (1.0 + t_real)))
    else:
        q_mat[:, 0] = np.log((1.0 - t_t) / (-1.0 - t_t))
    if n_gl > 1:
        q_mat[:, 1] = t_t * q_mat[:, 0] + 2.0
    for k in range(1, n_gl - 1):
        q_mat[:, k + 1] = (
            (2 * k + 1) * t_t * q_mat[:, k] - k * q_mat[:, k - 1]
        ) / (k + 1)
    return q_mat @ leg_inv


def _build_dl_block_ho(
    za_t: complex,
    zb_t: complex,
    za_s: complex,
    zb_s: complex,
    xi: np.ndarray,
    wi: np.ndarray,
    leg_inv: np.ndarray,
) -> np.ndarray:
    """Double-layer panel interaction matrix with close-evaluation quadrature."""
    zt = 0.5 * (za_t + zb_t) + 0.5 * (zb_t - za_t) * xi
    z_mid = 0.5 * (za_s + zb_s)
    z_half = 0.5 * (zb_s - za_s)
    t_t = (zt - z_mid) / z_half
    if float(np.min(np.abs(t_t))) < 1.8:
        w_ho = _cauchy_panel_weights_leg(
            za_s, zb_s, zt, leg_inv, is_self=False
        )
        return np.real((-1.0 / (2j * np.pi)) * w_ho)
    zs = z_mid + z_half * xi
    ds = abs(zb_s - za_s)
    t_s = (zb_s - za_s) / ds
    n_s = t_s.imag - 1j * t_s.real
    diff = zt[:, None] - zs[None, :]
    dot = diff.real * n_s.real + diff.imag * n_s.imag
    return (
        (1.0 / (2.0 * np.pi))
        * dot
        / (np.abs(diff) ** 2)
        * (0.5 * ds * wi)[None, :]
    )


def _rcip_corner_operator(
    z_prev: complex,
    z_corner: complex,
    z_next: complex,
    n_sub: int,
    n_gl: int,
) -> tuple[np.ndarray, list[tuple[np.ndarray | None, np.ndarray]]]:
    """Compute Helsing-Ojala RCIP compressed inverse ``R`` and back-factors."""
    xi, wi = _get_gl(n_gl)
    leg_inv = np.linalg.inv(legvander(xi, n_gl - 1))
    p_l = legvander(0.5 * (xi - 1.0), n_gl - 1) @ leg_inv
    p_r = legvander(0.5 * (xi + 1.0), n_gl - 1) @ leg_inv

    prol = np.zeros((4 * n_gl, 2 * n_gl), dtype=np.float64)
    prol[0:n_gl, 0:n_gl] = p_r
    prol[n_gl : 2 * n_gl, n_gl : 2 * n_gl] = p_l
    prol[2 * n_gl : 3 * n_gl, 0:n_gl] = p_l
    prol[3 * n_gl : 4 * n_gl, n_gl : 2 * n_gl] = p_r

    len0 = abs(z_corner - z_prev)
    len1 = abs(z_next - z_corner)
    w_c = np.concatenate([0.5 * len0 * wi, 0.5 * len1 * wi])
    w_f = np.concatenate(
        [
            0.25 * len0 * wi,
            0.25 * len1 * wi,
            0.25 * len0 * wi,
            0.25 * len1 * wi,
        ]
    )
    pw_t = (prol.T * w_f[None, :]) / w_c[:, None]

    mid0 = 0.5 * (z_prev + z_corner)
    mid1 = 0.5 * (z_corner + z_next)
    segs = [
        (mid0, z_corner),
        (z_corner, mid1),
        (z_prev, mid0),
        (mid1, z_next),
    ]
    k4 = np.zeros((4 * n_gl, 4 * n_gl), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            if (i % 2) != (j % 2):
                k4[
                    i * n_gl : (i + 1) * n_gl, j * n_gl : (j + 1) * n_gl
                ] = -2.0 * _build_dl_block_ho(
                    segs[i][0],
                    segs[i][1],
                    segs[j][0],
                    segs[j][1],
                    xi,
                    wi,
                    leg_inv,
                )

    k_io = k4[: 2 * n_gl, 2 * n_gl :]
    k_oi = k4[2 * n_gl :, : 2 * n_gl]
    k_oo = k4[2 * n_gl :, 2 * n_gl :]
    r_mat = np.eye(2 * n_gl, dtype=np.float64)
    back_factors: list[tuple[np.ndarray | None, np.ndarray]] = []
    for lvl in range(n_sub):
        if lvl == 0:
            a_lvl = np.eye(4 * n_gl, dtype=np.float64) + k4
            r_prev_inv = None
        else:
            r_prev_inv = np.linalg.inv(r_mat)
            a_lvl = np.block(
                [[r_prev_inv, k_io], [k_oi, np.eye(2 * n_gl) + k_oo]]
            )
        a_inv_p = np.linalg.solve(a_lvl, prol)
        r_mat = pw_t @ a_inv_p
        back_factors.append((r_prev_inv, a_inv_p))
    return r_mat, back_factors


@dataclass(frozen=True)
class LShapeRCIPBoundary:
    """RCIP-compressed boundary discretization of the 2D 270-degree L-shape.

    The domain is ``[-1, 1]^2 \\ (0, 1)^2`` with reentrant 270-degree corner at
    ``(0, 0)``. Compressed boundary unknowns ``sigma_tilde`` live on the coarse
    panels (``n_coarse_dofs``), while ``reconstruct_mat`` and ``trace_mat`` map
    live ``sigma_tilde`` to the dyadically graded fine panels and holomorphic
    boundary traces ``F = w + i w*`` without solving any fine-grid linear system.
    """

    n_gl: int
    n_coarse_dofs: int
    n_fine_dofs: int
    z_coarse: np.ndarray
    w_coarse: np.ndarray
    n_coarse: np.ndarray
    z_fine: np.ndarray
    w_fine: np.ndarray
    t_fine: np.ndarray
    n_fine: np.ndarray
    fine_panels: tuple[tuple[complex, complex], ...]
    rcip_operator: np.ndarray
    reconstruct_mat: np.ndarray
    trace_mat: np.ndarray
    leg_inv: np.ndarray


_LSHAPE_BDY_CACHE: dict[tuple[int, int, int], LShapeRCIPBoundary] = {}


def _safe_rel_norm(err_norm: float, ref_norm: float) -> float:
    """Compute ``err_norm / ref_norm`` without ``NaN`` when ``ref_norm == 0``."""
    if ref_norm == 0.0:
        return 0.0 if err_norm == 0.0 else float("inf")
    return float(err_norm / ref_norm)


def build_lshape_rcip_boundary(
    n_gl: int = 16,
    n_sub_reentrant: int = 28,
    n_sub_convex: int = 16,
) -> LShapeRCIPBoundary:
    """Build (and cache) the RCIP-compressed boundary of the 2D L-shape."""
    if n_sub_reentrant < 1 or n_sub_convex < 1:
        raise ValueError(
            "RCIP corner subdivision counts must be >= 1, got "
            f"n_sub_reentrant={n_sub_reentrant}, n_sub_convex={n_sub_convex}"
        )
    key = (n_gl, n_sub_reentrant, n_sub_convex)
    if key in _LSHAPE_BDY_CACHE:
        return _LSHAPE_BDY_CACHE[key]

    xi, wi = _get_gl(n_gl)
    leg_inv = np.linalg.inv(legvander(xi, n_gl - 1))

    verts = [
        1.0 + 0.0j,
        0.0 + 0.0j,  # index 1: reentrant 270-degree corner
        0.0 + 1.0j,
        -1.0 + 1.0j,
        -1.0 - 1.0j,
        1.0 - 1.0j,
    ]
    coarse_panels: list[tuple[complex, complex]] = []
    corner_pairs: list[tuple[int, int]] = []
    idx = 0
    seg_counts = [
        4 if abs(verts[(e + 1) % 6] - verts[e]) > 1.5 else 2 for e in range(6)
    ]
    n_cp = sum(seg_counts)
    for e in range(6):
        v0, v1 = verts[e], verts[(e + 1) % 6]
        n_seg = seg_counts[e]
        corner_pairs.append(((idx - 1) % n_cp, idx))
        for s in range(n_seg):
            coarse_panels.append(
                (
                    v0 + (s / n_seg) * (v1 - v0),
                    v0 + ((s + 1) / n_seg) * (v1 - v0),
                )
            )
        idx += n_seg

    n_c = n_cp * n_gl
    r_reent, bm_reent = _rcip_corner_operator(
        0.5 + 0.0j, 0.0 + 0.0j, 0.0 + 0.5j, n_sub=n_sub_reentrant, n_gl=n_gl
    )
    r_conv, bm_conv = _rcip_corner_operator(
        0.0 + 0.5j, 0.0 + 1.0j, -0.5 + 1.0j, n_sub=n_sub_convex, n_gl=n_gl
    )

    r_global = np.eye(n_c, dtype=np.float64)
    corner_info: dict[
        int, tuple[int, int, list[tuple[np.ndarray | None, np.ndarray]], int]
    ] = {}
    for c_idx, (p_in, p_out) in enumerate(corner_pairs):
        if c_idx == 1:
            r_c, bm, n_sub = r_reent, bm_reent, n_sub_reentrant
        else:
            r_c, bm, n_sub = r_conv, bm_conv, n_sub_convex
        inds = list(range(p_in * n_gl, (p_in + 1) * n_gl)) + list(
            range(p_out * n_gl, (p_out + 1) * n_gl)
        )
        r_global[np.ix_(inds, inds)] = r_c
        corner_info[c_idx] = (p_in, p_out, bm, n_sub)

    z_coarse = np.concatenate(
        [0.5 * (a + b) + 0.5 * (b - a) * xi for a, b in coarse_panels]
    )
    w_coarse = np.concatenate(
        [0.5 * abs(b - a) * wi for a, b in coarse_panels]
    )
    t_coarse = np.concatenate(
        [np.full(n_gl, (b - a) / abs(b - a)) for a, b in coarse_panels]
    )
    n_coarse = np.imag(t_coarse) - 1j * np.real(t_coarse)

    diff_c = z_coarse[:, None] - z_coarse[None, :]
    r2_c = np.abs(diff_c) ** 2
    np.fill_diagonal(r2_c, 1.0)
    k_coarse = (
        -2.0
        * (1.0 / (2.0 * np.pi))
        * (
            np.real(diff_c) * np.real(n_coarse)[None, :]
            + np.imag(diff_c) * np.imag(n_coarse)[None, :]
        )
        / r2_c
        * w_coarse[None, :]
    )
    np.fill_diagonal(k_coarse, 0.0)
    for p_in, p_out in corner_pairs:
        k_coarse[
            p_in * n_gl : (p_in + 1) * n_gl, p_out * n_gl : (p_out + 1) * n_gl
        ] = 0.0
        k_coarse[
            p_out * n_gl : (p_out + 1) * n_gl, p_in * n_gl : (p_in + 1) * n_gl
        ] = 0.0

    rcip_op = np.eye(n_c, dtype=np.float64) + k_coarse @ r_global

    # Assemble linear backward reconstruction matrix B_rcip: (N_f, N_c)
    panel_geom_map: dict[int, list[tuple[complex, complex]]] = {}
    panel_mat_map: dict[int, list[tuple[np.ndarray, list[int]]]] = {}
    for _c_idx, (p_in, p_out, bm, n_sub) in corner_info.items():
        za = coarse_panels[p_in][0]
        zcorn = coarse_panels[p_in][1]
        zb = coarse_panels[p_out][1]
        col_inds = list(range(p_in * n_gl, (p_in + 1) * n_gl)) + list(
            range(p_out * n_gl, (p_out + 1) * n_gl)
        )
        cur_map = np.eye(2 * n_gl, dtype=np.float64)
        in_geom: list[tuple[complex, complex]] = []
        out_geom: list[tuple[complex, complex]] = []
        in_mats: list[tuple[np.ndarray, list[int]]] = []
        out_mats: list[tuple[np.ndarray, list[int]]] = []
        cur_a, cur_b = za, zb
        for lvl in range(n_sub - 1, -1, -1):
            r_prev_inv, a_inv_p = bm[lvl]
            sol_map = a_inv_p @ cur_map
            u_in_map = sol_map[: 2 * n_gl, :]
            sig_out_map = sol_map[2 * n_gl :, :]
            mid_a = 0.5 * (cur_a + zcorn)
            mid_b = 0.5 * (zcorn + cur_b)
            in_geom.append((cur_a, mid_a))
            in_mats.append((sig_out_map[:n_gl, :], col_inds))
            out_geom.append((mid_b, cur_b))
            out_mats.append((sig_out_map[n_gl:, :], col_inds))
            if lvl == 0:
                in_geom.append((mid_a, zcorn))
                in_mats.append((u_in_map[:n_gl, :], col_inds))
                out_geom.append((zcorn, mid_b))
                out_mats.append((u_in_map[n_gl:, :], col_inds))
            else:
                assert r_prev_inv is not None
                cur_map = r_prev_inv @ u_in_map
            cur_a, cur_b = mid_a, mid_b
        panel_geom_map[p_in] = in_geom
        panel_mat_map[p_in] = in_mats
        panel_geom_map[p_out] = out_geom[::-1]
        panel_mat_map[p_out] = out_mats[::-1]

    fine_panels: list[tuple[complex, complex]] = []
    fine_blocks: list[tuple[np.ndarray, list[int]]] = []
    for p, (za, zb) in enumerate(coarse_panels):
        if p in panel_geom_map:
            fine_panels.extend(panel_geom_map[p])
            fine_blocks.extend(panel_mat_map[p])
        else:
            fine_panels.append((za, zb))
            fine_blocks.append(
                (
                    np.eye(n_gl, dtype=np.float64),
                    list(range(p * n_gl, (p + 1) * n_gl)),
                )
            )

    n_f = len(fine_panels) * n_gl
    reconstruct_mat = np.zeros((n_f, n_c), dtype=np.float64)
    for fp_idx, (blk, cols) in enumerate(fine_blocks):
        reconstruct_mat[fp_idx * n_gl : (fp_idx + 1) * n_gl, cols] = blk

    z_fine = np.concatenate(
        [0.5 * (a + b) + 0.5 * (b - a) * xi for a, b in fine_panels]
    )
    w_fine = np.concatenate([0.5 * abs(b - a) * wi for a, b in fine_panels])
    t_fine = np.concatenate(
        [np.full(n_gl, (b - a) / abs(b - a)) for a, b in fine_panels]
    )
    n_fine = np.imag(t_fine) - 1j * np.real(t_fine)

    # Build exact Cauchy boundary trace operator F^- = (-0.5 I + C) @ B_rcip
    # directly into shape (N_f, N_c) in column blocks to keep memory low & fast.
    dz_f = t_fine * w_fine
    diff_f = z_fine[None, :] - z_fine[:, None]
    np.fill_diagonal(diff_f, 1.0)
    c_mat = (-1.0 / (2j * np.pi)) * (dz_f[None, :] / diff_f)
    for j, (za, zb) in enumerate(fine_panels):
        z_mid = 0.5 * (za + zb)
        z_half = 0.5 * (zb - za)
        t_all = (z_fine - z_mid) / z_half
        sl_j = slice(j * n_gl, (j + 1) * n_gl)
        c_mat[sl_j, sl_j] = (-1.0 / (2j * np.pi)) * _cauchy_panel_weights_leg(
            za, zb, z_fine[sl_j], leg_inv, is_self=True
        )
        mask = np.abs(t_all) < 1.8
        mask[sl_j] = False
        idx_close = np.where(mask)[0]
        if len(idx_close) > 0:
            c_mat[idx_close, sl_j] = (
                -1.0 / (2j * np.pi)
            ) * _cauchy_panel_weights_leg(
                za, zb, z_fine[idx_close], leg_inv, is_self=False
            )

    trace_mat = -0.5 * reconstruct_mat + c_mat @ reconstruct_mat

    bdy = LShapeRCIPBoundary(
        n_gl=n_gl,
        n_coarse_dofs=n_c,
        n_fine_dofs=n_f,
        z_coarse=z_coarse,
        w_coarse=w_coarse,
        n_coarse=n_coarse,
        z_fine=z_fine,
        w_fine=w_fine,
        t_fine=t_fine,
        n_fine=n_fine,
        fine_panels=tuple(fine_panels),
        rcip_operator=rcip_op,
        reconstruct_mat=reconstruct_mat,
        trace_mat=trace_mat,
        leg_inv=leg_inv,
    )
    _LSHAPE_BDY_CACHE[key] = bdy
    return bdy


def _eval_lshape_dl_potential(
    bdy: LShapeRCIPBoundary,
    z_targets: np.ndarray,
    sigma_fine: np.ndarray,
) -> np.ndarray:
    """Evaluate double-layer potential ``w = D[sigma]`` at interior targets."""
    dz_f = bdy.t_fine * bdy.w_fine
    val = np.real(
        (-1.0 / (2j * np.pi))
        * (
            (dz_f[None, :] / (bdy.z_fine[None, :] - z_targets[:, None]))
            @ sigma_fine
        )
    )
    n_gl = bdy.n_gl
    for j, (za, zb) in enumerate(bdy.fine_panels):
        z_mid = 0.5 * (za + zb)
        z_half = 0.5 * (zb - za)
        t_all = (z_targets - z_mid) / z_half
        idx_c = np.where(np.abs(t_all) < 1.8)[0]
        if len(idx_c) > 0:
            sl_j = slice(j * n_gl, (j + 1) * n_gl)
            w_gl = dz_f[None, sl_j] / (
                bdy.z_fine[None, sl_j] - z_targets[idx_c, None]
            )
            w_ho = _cauchy_panel_weights_leg(
                za, zb, z_targets[idx_c], bdy.leg_inv, is_self=False
            )
            val[idx_c] += np.real(
                (-1.0 / (2j * np.pi)) * ((w_ho - w_gl) @ sigma_fine[sl_j])
            )
    return val


def _almansi_2d_grad_kernels(
    dx: np.ndarray,
    dy: np.ndarray,
    a0: np.ndarray,
    a1x: np.ndarray,
    a1y: np.ndarray,
    a2: float,
    level: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``grad_y K_c^(level)(x, y)`` for 2D Laplace Almansi peeling."""
    r2 = dx * dx + dy * dy
    r2_safe = np.maximum(r2, 1e-300)
    logr = 0.5 * np.log(r2_safe)

    if level == 1:
        c_h = (2.0 * logr - 1.0) / (8.0 * np.pi)
        gh_x = dx * c_h
        gh_y = dy * c_h

        f_lin = r2 * (-4.0 * logr + 3.0) / (64.0 * np.pi)
        df_lin_r = (-4.0 * logr + 1.0) / (32.0 * np.pi)
        gkx_x = -(f_lin + dx * dx * df_lin_r)
        gkx_y = -(dx * dy * df_lin_r)
        gky_x = gkx_y
        gky_y = -(f_lin + dy * dy * df_lin_r)

        c_iso = -r2 * (-4.0 * logr + 1.0) / (32.0 * np.pi)
        giso_x = dx * c_iso
        giso_y = dy * c_iso
    elif level == 2:
        c_h = r2 * (4.0 * logr - 5.0) / (128.0 * np.pi)
        gh_x = dx * c_h
        gh_y = dy * c_h

        f_lin = (r2 * r2) * (-12.0 * logr + 17.0) / (2304.0 * np.pi)
        df_lin_r = r2 * (-6.0 * logr + 7.0) / (288.0 * np.pi)
        gkx_x = -(f_lin + dx * dx * df_lin_r)
        gkx_y = -(dx * dy * df_lin_r)
        gky_x = gkx_y
        gky_y = -(f_lin + dy * dy * df_lin_r)

        c_iso = -(r2 * r2) * (-6.0 * logr + 7.0) / (288.0 * np.pi)
        giso_x = dx * c_iso
        giso_y = dy * c_iso
    else:
        raise ValueError(f"level must be 1 or 2, got {level}")

    gx = a0 * gh_x + a1x * gkx_x + a1y * gky_x + a2 * giso_x
    gy = a0 * gh_y + a1x * gkx_y + a1y * gky_y + a2 * giso_y
    zero_mask = r2 < 1e-28
    if np.any(zero_mask):
        gx = np.where(zero_mask, 0.0, gx)
        gy = np.where(zero_mask, 0.0, gy)
    return gx, gy


def _eval_almansi_panel_close(
    za: complex,
    zb: complex,
    x_t: np.ndarray,
    y_t: np.ndarray,
    coeff: QuadraticCoeff,
    leg_inv: np.ndarray,
    *,
    level: int = 1,
    n_q: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Cubic-graded split-panel quadrature for near/on-panel Almansi lifting.

    Eliminates the ``r log r`` weak singularity for targets lying on or near
    panel ``[za, zb]`` to 15-digit precision.
    """
    z_mid = 0.5 * (za + zb)
    z_half = 0.5 * (zb - za)
    ds_half = abs(z_half)
    t_dir = (zb - za) / abs(zb - za)
    n_dir = t_dir.imag - 1j * t_dir.real
    z_t = x_t + 1j * y_t
    t_proj = np.clip(np.real((z_t - z_mid) / z_half), -1.0, 1.0)

    xi_q, wi_q = _get_gl(n_q)
    u_q = 0.5 * (xi_q + 1.0)
    w_q = 0.5 * wi_q
    s_g = u_q**3
    ws_g = 3.0 * (u_q * u_q) * w_q

    n_tgt = len(x_t)
    n_gl = leg_inv.shape[0]
    mw_out = np.zeros((n_tgt, n_gl), dtype=np.float64)
    ms_out = np.zeros((n_tgt, n_gl), dtype=np.float64)

    a0 = coeff.eval_2d(x_t, y_t)
    a1x = -(coeff.c1[0] + 2.0 * coeff.c2 * x_t)
    a1y = -(coeff.c1[1] + 2.0 * coeff.c2 * y_t)
    a2 = coeff.c2

    for side in (-1.0, 1.0):
        len_s = (1.0 + t_proj) if side < 0.0 else (1.0 - t_proj)
        active = len_s > 1e-15
        if not np.any(active):
            continue
        la = len_s[active, None]
        tpa = t_proj[active, None]
        t_val = tpa + side * la * s_g[None, :]
        w_val = (la * ds_half) * ws_g[None, :]
        z_y = z_mid + z_half * t_val
        dx = x_t[active, None] - z_y.real
        dy = y_t[active, None] - z_y.imag
        gx, gy = _almansi_2d_grad_kernels(
            dx,
            dy,
            a0[active, None],
            a1x[active, None],
            a1y[active, None],
            a2,
            level=level,
        )
        dn = (gx * n_dir.real + gy * n_dir.imag) * w_val
        dt = (gx * t_dir.real + gy * t_dir.imag) * w_val
        p_t = np.empty((t_val.shape[0], n_q, n_gl), dtype=np.float64)
        p_t[:, :, 0] = 1.0
        if n_gl > 1:
            p_t[:, :, 1] = t_val
        for k in range(1, n_gl - 1):
            p_t[:, :, k + 1] = (
                (2 * k + 1) * t_val * p_t[:, :, k] - k * p_t[:, :, k - 1]
            ) / (k + 1)
        mw_out[active] += np.einsum("mq,mqk->mk", dn, p_t) @ leg_inv
        ms_out[active] += np.einsum("mq,mqk->mk", dt, p_t) @ leg_inv
    return mw_out, ms_out


def _build_lshape_almansi_lift_matrices(
    bdy: LShapeRCIPBoundary,
    x_tgt: np.ndarray,
    y_tgt: np.ndarray,
    coeff: QuadraticCoeff,
    *,
    level: int = 1,
    patch_close: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build boundary-to-target Almansi Green-lift matrices ``(M_w, M_wstar)``."""
    xf = np.real(bdy.z_fine)[None, :]
    yf = np.imag(bdy.z_fine)[None, :]
    dx = x_tgt[:, None] - xf
    dy = y_tgt[:, None] - yf

    a0 = coeff.eval_2d(x_tgt, y_tgt)[:, None]
    a1x = -(coeff.c1[0] + 2.0 * coeff.c2 * x_tgt)[:, None]
    a1y = -(coeff.c1[1] + 2.0 * coeff.c2 * y_tgt)[:, None]
    gx, gy = _almansi_2d_grad_kernels(
        dx, dy, a0, a1x, a1y, coeff.c2, level=level
    )

    nfx = np.real(bdy.n_fine)[None, :]
    nfy = np.imag(bdy.n_fine)[None, :]
    tfx = np.real(bdy.t_fine)[None, :]
    tfy = np.imag(bdy.t_fine)[None, :]
    wf = bdy.w_fine[None, :]

    m_w = wf * (gx * nfx + gy * nfy)
    m_wstar = wf * (gx * tfx + gy * tfy)

    if patch_close:
        z_tgt = x_tgt + 1j * y_tgt
        n_gl = bdy.n_gl
        for j, (za, zb) in enumerate(bdy.fine_panels):
            z_mid = 0.5 * (za + zb)
            z_half = 0.5 * (zb - za)
            idx_c = np.where(np.abs((z_tgt - z_mid) / z_half) < 1.6)[0]
            if len(idx_c) > 0:
                sl_j = slice(j * n_gl, (j + 1) * n_gl)
                mw_c, ms_c = _eval_almansi_panel_close(
                    za,
                    zb,
                    x_tgt[idx_c],
                    y_tgt[idx_c],
                    coeff,
                    bdy.leg_inv,
                    level=level,
                )
                m_w[idx_c, sl_j] = mw_c
                m_wstar[idx_c, sl_j] = ms_c

    return m_w, m_wstar


@dataclass(frozen=True)
class UniformLShapeBoxMesh:
    """Strictly uniform (zero-grading) box mesh tiling the 2D L-shape."""

    n_per_unit: int
    box_order: int
    box_h: float
    box_centers: np.ndarray
    box_grid_idx: np.ndarray
    nodes_x: np.ndarray
    nodes_y: np.ndarray
    weights: np.ndarray
    near_tables: dict[tuple[int, int], np.ndarray]
    v_inv: np.ndarray
    w_1d: np.ndarray


def build_lshape_uniform_boxes(
    n_per_unit: int = 2,
    box_order: int = 8,
) -> UniformLShapeBoxMesh:
    """Tile the 2D L-shape ``[-1,1]^2 \\ (0,1)^2`` with uniform square boxes."""
    h = 1.0 / n_per_unit
    xi, wi = _get_gl(box_order)
    v_inv = np.linalg.inv(legvander(xi, box_order - 1))

    centers: list[tuple[float, float]] = []
    grid_idx: list[tuple[int, int]] = []
    for ix in range(-n_per_unit, n_per_unit):
        for iy in range(-n_per_unit, n_per_unit):
            if ix >= 0 and iy >= 0:
                continue
            centers.append(((ix + 0.5) * h, (iy + 0.5) * h))
            grid_idx.append((ix, iy))

    centers_arr = np.asarray(centers, dtype=np.float64)
    grid_idx_arr = np.asarray(grid_idx, dtype=np.int64)
    n_boxes = len(centers)

    loc_x, loc_y = np.meshgrid(0.5 * h * xi, 0.5 * h * xi, indexing="ij")
    loc_w = np.outer(0.5 * h * wi, 0.5 * h * wi).ravel()
    loc_x_flat = loc_x.ravel()
    loc_y_flat = loc_y.ravel()

    n_loc = box_order * box_order
    nodes_x = np.empty(n_boxes * n_loc, dtype=np.float64)
    nodes_y = np.empty_like(nodes_x)
    weights = np.empty_like(nodes_x)
    for b in range(n_boxes):
        sl = slice(b * n_loc, (b + 1) * n_loc)
        nodes_x[sl] = centers_arr[b, 0] + loc_x_flat
        nodes_y[sl] = centers_arr[b, 1] + loc_y_flat
        weights[sl] = loc_w

    # Fast 1D-separable tensor precomputation of all 9 relative near-field tables
    near_tables: dict[tuple[int, int], np.ndarray] = {}
    for d_ix in (-1, 0, 1):
        for d_iy in (-1, 0, 1):
            near_tables[(d_ix, d_iy)] = _eval_2d_box_potential_tensor(
                xi + 2.0 * d_ix, xi + 2.0 * d_iy, h, box_order, v_inv
            )

    return UniformLShapeBoxMesh(
        n_per_unit=n_per_unit,
        box_order=box_order,
        box_h=h,
        box_centers=centers_arr,
        box_grid_idx=grid_idx_arr,
        nodes_x=nodes_x,
        nodes_y=nodes_y,
        weights=weights,
        near_tables=near_tables,
        v_inv=v_inv,
        w_1d=wi,
    )


def _build_lshape_box_volume_operator(
    mesh: UniformLShapeBoxMesh,
) -> np.ndarray:
    """Assemble exact box-to-box volume potential matrix on uniform L-shape."""
    n_loc = mesh.box_order * mesh.box_order
    n_boxes = len(mesh.box_centers)

    dx = mesh.nodes_x[:, None] - mesh.nodes_x[None, :]
    dy = mesh.nodes_y[:, None] - mesh.nodes_y[None, :]
    r2 = dx * dx + dy * dy
    np.fill_diagonal(r2, 1.0)
    v_mat = (-1.0 / (4.0 * np.pi)) * np.log(r2) * mesh.weights[None, :]

    for bi in range(n_boxes):
        ix_i, iy_i = int(mesh.box_grid_idx[bi, 0]), int(mesh.box_grid_idx[bi, 1])
        sl_i = slice(bi * n_loc, (bi + 1) * n_loc)
        for bj in range(n_boxes):
            d_ix = ix_i - int(mesh.box_grid_idx[bj, 0])
            d_iy = iy_i - int(mesh.box_grid_idx[bj, 1])
            if abs(d_ix) <= 1 and abs(d_iy) <= 1:
                sl_j = slice(bj * n_loc, (bj + 1) * n_loc)
                v_mat[sl_i, sl_j] = mesh.near_tables[(d_ix, d_iy)]
    return v_mat


def _build_lshape_box_to_targets_operator(
    mesh: UniformLShapeBoxMesh,
    x_tgt: np.ndarray,
    y_tgt: np.ndarray,
) -> np.ndarray:
    """Assemble exact box-to-arbitrary-targets 2D volume potential matrix."""
    n_loc = mesh.box_order * mesh.box_order
    n_boxes = len(mesh.box_centers)
    half_h = 0.5 * mesh.box_h

    dx = x_tgt[:, None] - mesh.nodes_x[None, :]
    dy = y_tgt[:, None] - mesh.nodes_y[None, :]
    r2 = np.maximum(dx * dx + dy * dy, 1e-300)
    out = (-1.0 / (4.0 * np.pi)) * np.log(r2) * mesh.weights[None, :]

    for bj in range(n_boxes):
        cx = float(mesh.box_centers[bj, 0])
        cy = float(mesh.box_centers[bj, 1])
        xr = (x_tgt - cx) / half_h
        yr = (y_tgt - cy) / half_h
        near_idx = np.where((np.abs(xr) <= 2.5) & (np.abs(yr) <= 2.5))[0]
        if len(near_idx) > 0:
            sl_j = slice(bj * n_loc, (bj + 1) * n_loc)
            out[near_idx, sl_j] = _eval_2d_box_potential_points(
                xr[near_idx],
                yr[near_idx],
                mesh.box_h,
                mesh.box_order,
                mesh.v_inv,
            )
    return out


class ExactLShapeSingularSolution:
    """Exact analytic ``r^(2/3)``-singular solution of ``(-Delta + c(x)) u = f``.

    Constructs ``u_exact = u_smooth + u_0 - u_1 + u_2 - u_3`` where
    ``u_0 = r^(2/3) sin(2/3 (theta - pi/2))`` is the exact 270-degree L-shape
    corner singularity and ``-Delta u_j = c(x) u_{j-1}`` is solved analytically
    in polar harmonics, so the forcing ``f = (-Delta + c) u_smooth - c u_3`` is
    ``C^6`` smooth (``r^(20/3)``) while ``u_exact`` carries the full genuine
    ``r^(2/3)`` corner singularity and its variable-coefficient cascade.
    """

    def __init__(
        self,
        coeff: QuadraticCoeff,
        *,
        sing_amp: float = 1.0,
        cascade_depth: int = 3,
    ) -> None:
        self.coeff = coeff
        self.sing_amp = float(sing_amp)
        self.cascade_depth = int(cascade_depth)
        u0_terms: list[tuple[float, float, float, bool]] = [
            (self.sing_amp, 2.0 / 3.0, 2.0 / 3.0, True)
        ]
        self._layers: list[list[tuple[float, float, float, bool]]] = [u0_terms]
        for _ in range(self.cascade_depth):
            prev = self._layers[-1]
            c_prev = self._multiply_by_c(prev)
            self._layers.append(self._invert_neg_laplacian(c_prev))

    def _multiply_by_c(
        self,
        terms: list[tuple[float, float, float, bool]],
    ) -> list[tuple[float, float, float, bool]]:
        """Multiply polar expansion by ``c0 + c1x x + c1y y + c2 r^2``."""
        c0 = self.coeff.c0
        c1x = self.coeff.c1[0]
        c1y = self.coeff.c1[1]
        c2 = self.coeff.c2
        accum: dict[tuple[int, int, bool], float] = {}

        def _add(amp: float, beta_3: int, mu_3: int, is_sin: bool) -> None:
            if abs(amp) < 1e-16:
                return
            if mu_3 < 0:
                mu_3 = -mu_3
                if is_sin:
                    amp = -amp
            if mu_3 == 0 and is_sin:
                return
            key = (beta_3, mu_3, is_sin)
            accum[key] = accum.get(key, 0.0) + amp

        for amp, beta, mu, is_sin in terms:
            b3 = round(3.0 * beta)
            m3 = round(3.0 * mu)
            _add(c0 * amp, b3, m3, is_sin)
            _add(c2 * amp, b3 + 6, m3, is_sin)
            _add(0.5 * c1y * amp, b3 + 3, m3 + 3, is_sin)
            _add(0.5 * c1y * amp, b3 + 3, m3 - 3, is_sin)
            if is_sin:
                _add(0.5 * c1x * amp, b3 + 3, m3 + 3, False)
                _add(-0.5 * c1x * amp, b3 + 3, m3 - 3, False)
            else:
                _add(-0.5 * c1x * amp, b3 + 3, m3 + 3, True)
                _add(0.5 * c1x * amp, b3 + 3, m3 - 3, True)

        return [
            (val, b3 / 3.0, m3 / 3.0, is_sin)
            for (b3, m3, is_sin), val in accum.items()
            if abs(val) > 1e-16
        ]

    @staticmethod
    def _invert_neg_laplacian(
        terms: list[tuple[float, float, float, bool]],
    ) -> list[tuple[float, float, float, bool]]:
        """Solve ``-Delta(a_new r^(beta+2) trig) = a r^beta trig``."""
        out: list[tuple[float, float, float, bool]] = []
        for amp, beta, mu, is_sin in terms:
            denom = -((beta + 2.0) ** 2 - mu * mu)
            if abs(denom) < 1e-12:
                raise ValueError(
                    f"Resonant polar harmonic encountered: beta={beta}, mu={mu}"
                )
            out.append((amp / denom, beta + 2.0, mu, is_sin))
        return out

    @staticmethod
    def _eval_polar_terms(
        terms: list[tuple[float, float, float, bool]],
        x: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        """Evaluate a polar harmonic expansion in ``phi = theta - pi/2``."""
        r = np.hypot(x, y)
        theta = np.mod(np.arctan2(y, x), 2.0 * np.pi)
        theta = np.where((np.abs(y) < 1e-14) & (x > 0.0), 2.0 * np.pi, theta)
        phi = theta - 0.5 * np.pi
        out = np.zeros_like(r, dtype=np.float64)
        for amp, beta, mu, is_sin in terms:
            trig = np.sin(mu * phi) if is_sin else np.cos(mu * phi)
            out += amp * (r**beta) * trig
        return out

    @staticmethod
    def _u_smooth_and_neg_lap(
        x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Smooth bulk component and its negative Laplacian."""
        dx = x + 0.35
        dy = y + 0.4
        r2 = dx * dx + dy * dy
        alp = 0.6
        g_val = np.exp(-alp * r2)
        neg_lap_g = -(4.0 * alp * alp * r2 - 4.0 * alp) * g_val

        kx, ky = 1.1, -0.8
        w_val = 0.35 * np.cos(kx * x + ky * y)
        neg_lap_w = (kx * kx + ky * ky) * w_val
        return g_val + w_val, neg_lap_g + neg_lap_w

    def eval_u(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate the exact singular solution ``u_exact(x, y)``."""
        u_sm, _ = self._u_smooth_and_neg_lap(x, y)
        out = u_sm.copy()
        for idx, layer in enumerate(self._layers):
            sign = 1.0 if (idx % 2 == 0) else -1.0
            out += sign * self._eval_polar_terms(layer, x, y)
        return out

    def eval_rhs(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate the ``C^6``-smooth forcing ``f = (-Delta + c(x)) u_exact``."""
        u_sm, neg_lap_sm = self._u_smooth_and_neg_lap(x, y)
        c_val = self.coeff.eval_2d(x, y)
        last_sign = 1.0 if (self.cascade_depth % 2 == 0) else -1.0
        u_last = self._eval_polar_terms(self._layers[-1], x, y)
        return neg_lap_sm + c_val * u_sm + last_sign * c_val * u_last


@dataclass(frozen=True)
class CompositeLSSolveResult:
    """Result summary for the 2D L-shape closed-loop Lippmann-Schwinger solve."""

    rel_err_interior: float
    max_err_interior: float
    l2_density_err: float
    gmres_iters: int
    gmres_residual: float
    n_volume_boxes: int
    n_volume_dofs: int
    n_boundary_dofs: int
    zero_volume_grading: bool
    lift_depth: int
    solve_ms: float
    setup_ms: float
    u_interior: np.ndarray
    u_exact_interior: np.ndarray | None


def _default_lshape_interior_targets() -> tuple[np.ndarray, np.ndarray]:
    """Return representative interior check points across all 3 L-shape arms."""
    pts = np.array(
        [
            [-0.45, 0.55],
            [-0.65, 0.25],
            [-0.25, 0.72],
            [-0.55, -0.55],
            [-0.25, -0.30],
            [-0.08, -0.06],
            [0.35, -0.45],
            [0.65, -0.25],
            [0.20, -0.75],
            [-0.04, 0.12],
        ],
        dtype=np.float64,
    )
    return pts[:, 0], pts[:, 1]


def solve_lshape_composite_ls(
    coeff: QuadraticCoeff,
    rhs_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    bc_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    n_per_unit: int = 4,
    box_order: int = 8,
    lift_depth: int = 1,
    n_gl_bdy: int = 16,
    n_sub_reentrant: int = 28,
    n_sub_convex: int = 16,
    rtol: float = 1e-12,
    maxiter: int = 80,
    exact_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    check_targets: tuple[np.ndarray, np.ndarray] | None = None,
    bdy: LShapeRCIPBoundary | None = None,
) -> CompositeLSSolveResult:
    """Solve ``(-Delta + c(x)) u = f`` on the 2D L-shape via closed-loop GMRES.

    Represents the solution jointly as ``u = v_box + w_0 - w_1`` (for
    ``lift_depth == 1``, exact iterated Green + Almansi quadratic lifting)
    or ``u = v_box + w_0`` (for ``lift_depth == 0``, naive unfitted boxcode),
    solving simultaneously for the smooth coarse-box density ``rho_box`` and
    the RCIP-compressed boundary density ``sigma_tilde`` via GMRES.
    """
    if lift_depth not in (0, 1):
        raise ValueError(f"lift_depth must be 0 or 1, got {lift_depth}")

    t_setup0 = time.perf_counter()
    if bdy is None:
        bdy = build_lshape_rcip_boundary(
            n_gl=n_gl_bdy,
            n_sub_reentrant=n_sub_reentrant,
            n_sub_convex=n_sub_convex,
        )
    mesh = build_lshape_uniform_boxes(
        n_per_unit=n_per_unit, box_order=box_order
    )
    v_box_vol = _build_lshape_box_volume_operator(mesh)
    v_box_bdy = _build_lshape_box_to_targets_operator(
        mesh, np.real(bdy.z_coarse), np.imag(bdy.z_coarse)
    )

    n_vol = len(mesh.nodes_x)
    n_bdy = bdy.n_coarse_dofs
    c_vol = coeff.eval_2d(mesh.nodes_x, mesh.nodes_y)
    z_vol = mesh.nodes_x + 1j * mesh.nodes_y

    dl_vol_mat: np.ndarray | None = None
    mw1_vol: np.ndarray | None = None
    ms1_vol: np.ndarray | None = None
    mw1_bdy: np.ndarray | None = None
    ms1_bdy: np.ndarray | None = None

    if lift_depth == 0:
        dz_f = bdy.t_fine * bdy.w_fine
        dl_vol_mat = np.real(
            (-1.0 / (2j * np.pi))
            * (dz_f[None, :] / (bdy.z_fine[None, :] - z_vol[:, None]))
        )
        n_gl = bdy.n_gl
        for j, (za, zb) in enumerate(bdy.fine_panels):
            z_mid = 0.5 * (za + zb)
            z_half = 0.5 * (zb - za)
            idx_c = np.where(np.abs((z_vol - z_mid) / z_half) < 1.8)[0]
            if len(idx_c) > 0:
                sl_j = slice(j * n_gl, (j + 1) * n_gl)
                w_gl = dz_f[None, sl_j] / (
                    bdy.z_fine[None, sl_j] - z_vol[idx_c, None]
                )
                w_ho = _cauchy_panel_weights_leg(
                    za, zb, z_vol[idx_c], bdy.leg_inv, is_self=False
                )
                dl_vol_mat[idx_c, sl_j] += np.real(
                    (-1.0 / (2j * np.pi)) * (w_ho - w_gl)
                )
    else:
        mw1_vol, ms1_vol = _build_lshape_almansi_lift_matrices(
            bdy, mesh.nodes_x, mesh.nodes_y, coeff, level=1, patch_close=True
        )
        mw1_bdy, ms1_bdy = _build_lshape_almansi_lift_matrices(
            bdy,
            np.real(bdy.z_coarse),
            np.imag(bdy.z_coarse),
            coeff,
            level=1,
            patch_close=True,
        )

    setup_ms = (time.perf_counter() - t_setup0) * 1e3

    rhs_vol = rhs_fn(mesh.nodes_x, mesh.nodes_y)
    rhs_bdy = -2.0 * bc_fn(np.real(bdy.z_coarse), np.imag(bdy.z_coarse))
    rhs_vec = np.concatenate([rhs_vol, rhs_bdy])

    def _matvec(x_vec: np.ndarray) -> np.ndarray:
        rho_box = x_vec[:n_vol]
        sigma_tilde = x_vec[n_vol:]

        v_vol = v_box_vol @ rho_box
        v_bdy = v_box_bdy @ rho_box
        bdy_res = bdy.rcip_operator @ sigma_tilde - 2.0 * v_bdy

        if lift_depth == 0:
            assert dl_vol_mat is not None
            sigma_fine = bdy.reconstruct_mat @ sigma_tilde
            w0_vol = dl_vol_mat @ sigma_fine
            vol_res = rho_box + c_vol * (v_vol + w0_vol)
            return np.concatenate([vol_res, bdy_res])

        # Live holomorphic traces F = w + i w* directly from live sigma_tilde
        assert mw1_vol is not None and ms1_vol is not None
        assert mw1_bdy is not None and ms1_bdy is not None
        f_bdy = bdy.trace_mat @ sigma_tilde
        w_live = np.real(f_bdy)
        wstar_live = np.imag(f_bdy)

        # Exact quadratic Almansi Green lift w_1 = V[c * w_0]
        w1_vol = mw1_vol @ w_live + ms1_vol @ wstar_live
        w1_bdy = mw1_bdy @ w_live + ms1_bdy @ wstar_live

        vol_res = rho_box + c_vol * v_vol - c_vol * w1_vol
        bdy_res = bdy_res + 2.0 * w1_bdy
        return np.concatenate([vol_res, bdy_res])

    lin_op = cast(Any, LinearOperator)(
        shape=(n_vol + n_bdy, n_vol + n_bdy),
        matvec=_matvec,
        dtype=np.float64,
    )

    n_iters = 0

    def _callback(_rk: Any) -> None:
        nonlocal n_iters
        n_iters += 1

    t_solve0 = time.perf_counter()
    sol_vec, info = gmres(
        lin_op,
        rhs_vec,
        rtol=rtol,
        atol=0.0,
        restart=min(60, maxiter),
        maxiter=maxiter,
        callback=_callback,
        callback_type="pr_norm",
    )
    solve_ms = (time.perf_counter() - t_solve0) * 1e3
    if info < 0:
        raise RuntimeError(f"GMRES breakdown with info={info}")
    res_norm = _safe_rel_norm(
        float(np.linalg.norm(_matvec(sol_vec) - rhs_vec)),
        float(np.linalg.norm(rhs_vec)),
    )

    if check_targets is None:
        xt, yt = _default_lshape_interior_targets()
    else:
        xt, yt = check_targets

    rho_sol = sol_vec[:n_vol]
    sigma_tilde_sol = sol_vec[n_vol:]
    sigma_fine_sol = bdy.reconstruct_mat @ sigma_tilde_sol

    v_box_tgt = _build_lshape_box_to_targets_operator(mesh, xt, yt) @ rho_sol
    w0_tgt = _eval_lshape_dl_potential(bdy, xt + 1j * yt, sigma_fine_sol)
    u_tgt = v_box_tgt + w0_tgt

    if lift_depth == 1:
        f_bdy_sol = bdy.trace_mat @ sigma_tilde_sol
        w_sol = np.real(f_bdy_sol)
        wstar_sol = np.imag(f_bdy_sol)
        mw1_t, ms1_t = _build_lshape_almansi_lift_matrices(
            bdy, xt, yt, coeff, level=1, patch_close=True
        )
        u_tgt = u_tgt - (mw1_t @ w_sol + ms1_t @ wstar_sol)

    # Measure continuous L2(Omega) density representation error on oversampled
    # 2*box_order quadrature inside each box (shows exact O(h^(5/3)) stall
    # for naive lift_depth=0 vs spectral/high-order accuracy for lifted!)
    l2_density_err = float("nan")
    u_ex_tgt: np.ndarray | None = None
    rel_err = float("nan")
    max_err = float("nan")
    if exact_fn is not None:
        u_ex_tgt = exact_fn(xt, yt)
        err = u_tgt - u_ex_tgt
        rel_err = _safe_rel_norm(
            float(np.linalg.norm(err)), float(np.linalg.norm(u_ex_tgt))
        )
        max_err = float(np.max(np.abs(err)))

        # Oversampled 1D interpolation from box_order GL nodes -> 2*box_order GL
        n_over = 2 * box_order
        xi_o, wi_o = _get_gl(n_over)
        interp_1d = legvander(xi_o, box_order - 1) @ mesh.v_inv
        half_h = 0.5 * mesh.box_h
        ox_g, oy_g = np.meshgrid(half_h * xi_o, half_h * xi_o, indexing="ij")
        ow_loc = np.outer(half_h * wi_o, half_h * wi_o).ravel()
        n_loc = box_order * box_order
        n_boxes = len(mesh.box_centers)
        rho_over_all = np.empty(n_boxes * n_over * n_over, dtype=np.float64)
        x_over_all = np.empty_like(rho_over_all)
        y_over_all = np.empty_like(rho_over_all)
        w_over_all = np.tile(ow_loc, n_boxes)
        n_oloc = n_over * n_over
        for b, (cx, cy) in enumerate(mesh.box_centers):
            rho_b = rho_sol[b * n_loc : (b + 1) * n_loc].reshape(
                box_order, box_order
            )
            sl_o = slice(b * n_oloc, (b + 1) * n_oloc)
            rho_over_all[sl_o] = (interp_1d @ rho_b @ interp_1d.T).ravel()
            x_over_all[sl_o] = cx + ox_g.ravel()
            y_over_all[sl_o] = cy + oy_g.ravel()

        if lift_depth == 0:
            rho_ref = rhs_fn(x_over_all, y_over_all) - coeff.eval_2d(
                x_over_all, y_over_all
            ) * exact_fn(x_over_all, y_over_all)
        else:
            w0_o = _eval_lshape_dl_potential(
                bdy, x_over_all + 1j * y_over_all, sigma_fine_sol
            )
            rho_ref = rhs_fn(x_over_all, y_over_all) - coeff.eval_2d(
                x_over_all, y_over_all
            ) * (exact_fn(x_over_all, y_over_all) - w0_o)
        err_sq = float(np.sum(w_over_all * ((rho_over_all - rho_ref) ** 2)))
        ref_sq = float(np.sum(w_over_all * (rho_ref**2)))
        l2_density_err = math.sqrt(err_sq / max(ref_sq, 1e-300))

    return CompositeLSSolveResult(
        rel_err_interior=rel_err,
        max_err_interior=max_err,
        l2_density_err=l2_density_err,
        gmres_iters=n_iters,
        gmres_residual=res_norm,
        n_volume_boxes=len(mesh.box_centers),
        n_volume_dofs=n_vol,
        n_boundary_dofs=n_bdy,
        zero_volume_grading=True,
        lift_depth=lift_depth,
        solve_ms=solve_ms,
        setup_ms=setup_ms,
        u_interior=u_tgt,
        u_exact_interior=u_ex_tgt,
    )


def compare_lshape_naive_vs_composite(
    coeff: QuadraticCoeff | None = None,
    *,
    n_per_unit_list: tuple[int, ...] = (2, 4),
    box_order: int = 8,
) -> dict[str, Any]:
    """Compare naive unfitted boxcode GMRES against lifted composite GMRES."""
    if coeff is None:
        coeff = QuadraticCoeff(c0=1.5, c1=(0.4, -0.3), c2=0.6)
    exact = ExactLShapeSingularSolution(coeff, sing_amp=1.0, cascade_depth=3)
    bdy = build_lshape_rcip_boundary(
        n_gl=16, n_sub_reentrant=28, n_sub_convex=16
    )

    naive_rows: list[dict[str, Any]] = []
    lifted_rows: list[dict[str, Any]] = []

    for n_pu in n_per_unit_list:
        for depth, bucket in ((0, naive_rows), (1, lifted_rows)):
            res = solve_lshape_composite_ls(
                coeff,
                exact.eval_rhs,
                exact.eval_u,
                n_per_unit=n_pu,
                box_order=box_order,
                lift_depth=depth,
                exact_fn=exact.eval_u,
                bdy=bdy,
            )
            bucket.append(
                {
                    "n_per_unit": n_pu,
                    "h": 1.0 / n_pu,
                    "n_boxes": res.n_volume_boxes,
                    "n_vol_dofs": res.n_volume_dofs,
                    "n_bdy_dofs": res.n_boundary_dofs,
                    "rel_err_interior": res.rel_err_interior,
                    "max_err_interior": res.max_err_interior,
                    "l2_density_err": res.l2_density_err,
                    "gmres_iters": res.gmres_iters,
                    "gmres_residual": res.gmres_residual,
                    "solve_ms": round(res.solve_ms, 2),
                }
            )

    naive_density_rate = float("nan")
    naive_pot_rate = float("nan")
    if len(naive_rows) >= 2:
        h0 = naive_rows[0]["h"]
        h1 = naive_rows[-1]["h"]
        d0 = naive_rows[0]["l2_density_err"]
        d1 = naive_rows[-1]["l2_density_err"]
        p0 = naive_rows[0]["rel_err_interior"]
        p1 = naive_rows[-1]["rel_err_interior"]
        if d0 > 0.0 and d1 > 0.0:
            naive_density_rate = float(math.log(d0 / d1) / math.log(h0 / h1))
        if p0 > 0.0 and p1 > 0.0:
            naive_pot_rate = float(math.log(p0 / p1) / math.log(h0 / h1))

    per_level_summary: list[dict[str, Any]] = []
    for n_row, l_row in zip(naive_rows, lifted_rows, strict=True):
        per_level_summary.append(
            {
                "n_per_unit": n_row["n_per_unit"],
                "h": n_row["h"],
                "n_boxes": n_row["n_boxes"],
                "naive_rel_err": n_row["rel_err_interior"],
                "lifted_rel_err": l_row["rel_err_interior"],
                "pot_error_reduction": float(
                    n_row["rel_err_interior"]
                    / max(l_row["rel_err_interior"], 1e-16)
                ),
                "naive_l2_density_err": n_row["l2_density_err"],
                "lifted_l2_density_err": l_row["l2_density_err"],
                "density_error_reduction": float(
                    n_row["l2_density_err"]
                    / max(l_row["l2_density_err"], 1e-16)
                ),
                "naive_gmres_iters": n_row["gmres_iters"],
                "lifted_gmres_iters": l_row["gmres_iters"],
            }
        )

    return {
        "domain": "2D_270deg_L_shape",
        "method_context": (
            "Truncated 1-step Multiple Reciprocity Method (Nowak & Brebbia "
            "1989) with Almansi polynomial peeling coupled to unfitted "
            "coarse-box volume potentials"
        ),
        "box_order": box_order,
        "zero_volume_grading": True,
        "naive_lift0": naive_rows,
        "composite_lifted": lifted_rows,
        "per_level_summary": per_level_summary,
        "naive_empirical_density_rate": naive_density_rate,
        "naive_empirical_pot_rate": naive_pot_rate,
        "error_reduction_factor": per_level_summary[-1]["pot_error_reduction"],
        "density_error_reduction_factor": per_level_summary[-1][
            "density_error_reduction"
        ],
    }


# ---------------------------------------------------------------------------
# Section 4: Deliverable 2 — 3D closed-loop variable-coefficient solvers
# ---------------------------------------------------------------------------


def _real_spherical_harmonics_basis(
    theta: np.ndarray,
    phi: np.ndarray,
    l_max: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate orthonormal real spherical harmonics ``Y_{l,m}(theta, phi)``."""
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    n_pts = len(theta)
    n_modes = (l_max + 1) ** 2
    y_mat = np.zeros((n_pts, n_modes), dtype=np.float64)
    ell_vec = np.zeros(n_modes, dtype=np.int64)

    p_lm: dict[tuple[int, int], np.ndarray] = {}
    p_lm[(0, 0)] = np.ones(n_pts, dtype=np.float64)
    for m in range(1, l_max + 1):
        p_lm[(m, m)] = (2 * m - 1) * sin_t * p_lm[(m - 1, m - 1)]
    for m in range(l_max):
        p_lm[(m + 1, m)] = (2 * m + 1) * cos_t * p_lm[(m, m)]
    for m in range(l_max + 1):
        for ell in range(m + 2, l_max + 1):
            p_lm[(ell, m)] = (
                (2 * ell - 1) * cos_t * p_lm[(ell - 1, m)]
                - (ell + m - 1) * p_lm[(ell - 2, m)]
            ) / (ell - m)

    col = 0
    for ell in range(l_max + 1):
        for m in range(-ell, ell + 1):
            am = abs(m)
            norm = math.sqrt(
                (2 * ell + 1)
                * math.factorial(ell - am)
                / (4.0 * np.pi * math.factorial(ell + am))
            )
            if m == 0:
                y_mat[:, col] = norm * p_lm[(ell, 0)]
            elif m > 0:
                y_mat[:, col] = (
                    math.sqrt(2.0) * norm * p_lm[(ell, am)] * np.cos(am * phi)
                )
            else:
                y_mat[:, col] = (
                    math.sqrt(2.0) * norm * p_lm[(ell, am)] * np.sin(am * phi)
                )
            ell_vec[col] = ell
            col += 1
    return y_mat, ell_vec


def _complex_matmul_fast(a_mat: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
    """Fast complex/real matrix multiply avoiding tiny-zgemm thread overhead."""
    a_is_c = np.iscomplexobj(a_mat)
    b_is_c = np.iscomplexobj(b_mat)
    if not a_is_c and not b_is_c:
        return a_mat @ b_mat
    ar = np.ascontiguousarray(np.real(a_mat))
    ai = np.ascontiguousarray(np.imag(a_mat)) if a_is_c else None
    br = np.ascontiguousarray(np.real(b_mat))
    bi = np.ascontiguousarray(np.imag(b_mat)) if b_is_c else None
    if ai is not None and bi is not None:
        return (ar @ br - ai @ bi) + 1j * (ar @ bi + ai @ br)
    if ai is not None:
        return (ar @ br) + 1j * (ai @ br)
    assert bi is not None
    return (ar @ br) + 1j * (ar @ bi)


def _eval_3d_almansi_green_lift(
    x_tgt: np.ndarray,
    x_bdy: np.ndarray,
    n_bdy: np.ndarray,
    w_bdy_quad: np.ndarray,
    w_trace: np.ndarray,
    dn_w_trace: np.ndarray,
    coeff: QuadraticCoeff,
    *,
    wavenumber: float = 0.0,
) -> np.ndarray:
    """Lift ``int_Omega G(x-y) c(y) w(y) dy`` to ``partial Omega`` in 3D.

    Works for both 3D Laplace (``wavenumber == 0.0``, using
    ``H(r) = -r / (8 pi)``) and 3D Helmholtz (``wavenumber > 0.0``, using
    ``H_k(r) = -i exp(i k r) / (8 pi k)``) with exact Almansi linear and
    isotropic quadratic peeling kernels.
    """
    diff = x_tgt[:, None, :] - x_bdy[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    r = np.sqrt(np.maximum(r2, 1e-300))

    a0 = coeff.eval_points(x_tgt)[:, None]
    c1_arr = np.asarray(coeff.c1, dtype=np.float64)
    a1 = -(c1_arr[None, :] + 2.0 * coeff.c2 * x_tgt)
    a2 = coeff.c2
    a1_dot_z = np.einsum("md,mnd->mn", a1, diff)

    if wavenumber == 0.0:
        k_val = (
            a0 * (r / (8.0 * np.pi))
            + a1_dot_z * (r / (16.0 * np.pi))
            + a2 * (r2 * r / (48.0 * np.pi))
        )
        inv_r = np.where(r > 1e-14, 1.0 / r, 0.0)
        z_dot_n = np.einsum("mnd,nd->mn", diff, n_bdy)
        a1_dot_n = np.einsum("md,nd->mn", a1, n_bdy)
        dn_k = (
            a0 * (-z_dot_n * inv_r / (8.0 * np.pi))
            + (-(a1_dot_n * r + a1_dot_z * z_dot_n * inv_r) / (16.0 * np.pi))
            + a2 * (-r * z_dot_n / (16.0 * np.pi))
        )
        return (dn_k * w_bdy_quad[None, :]) @ w_trace - (
            k_val * w_bdy_quad[None, :]
        ) @ dn_w_trace

    k = wavenumber
    kr = k * r
    e_ikr = np.exp(1j * kr)
    h1 = (-1j / (8.0 * np.pi * k)) * e_ikr
    dh1_dr = e_ikr / (8.0 * np.pi)
    f_lin = (-1j / (16.0 * np.pi * k)) * e_ikr
    df_lin_dr = (1.0 / (16.0 * np.pi)) * e_ikr
    k_iso = ((-2j * kr * kr + 3.0 * kr + 3j) / (48.0 * np.pi * (k**3))) * e_ikr
    dk_iso_dr = (
        (2.0 * k * kr * r - 1j * k * r) / (48.0 * np.pi * (k**2))
    ) * e_ikr

    k_val = a0 * h1 + a1_dot_z * f_lin + a2 * k_iso
    inv_r = np.where(r > 1e-14, 1.0 / r, 0.0)
    z_dot_n = np.einsum("mnd,nd->mn", diff, n_bdy)
    a1_dot_n = np.einsum("md,nd->mn", a1, n_bdy)

    dn_h1 = -(z_dot_n * inv_r) * dh1_dr
    dn_lin = -(a1_dot_n * f_lin + a1_dot_z * (z_dot_n * inv_r) * df_lin_dr)
    dn_iso = -(z_dot_n * inv_r) * dk_iso_dr
    dn_k = a0 * dn_h1 + dn_lin + a2 * dn_iso

    return _complex_matmul_fast(
        dn_k * w_bdy_quad[None, :], w_trace
    ) - _complex_matmul_fast(k_val * w_bdy_quad[None, :], dn_w_trace)


@dataclass(frozen=True)
class Ball3DCompositeLSResult:
    """Result summary for 3D closed-loop variable-coefficient GMRES solve."""

    pde: str
    wavenumber: float
    rel_err_interior: float
    max_err_interior: float
    gmres_iters: int
    gmres_residual: float
    n_volume_dofs: int
    n_boundary_dofs: int
    lift_enabled: bool
    solve_ms: float


def _hankel_sph_h1(ell: int, z: np.ndarray | float) -> np.ndarray:
    """Spherical Hankel function of the first kind ``h_l^(1)(z) = j_l + i y_l``."""
    return spherical_jn(ell, z) + 1j * spherical_yn(ell, z)


def _build_ball_3d_radial_green_matrix(
    r_nodes: np.ndarray,
    ell: int,
    wavenumber: float,
) -> np.ndarray:
    """Exact 1D radial volume Green's operator for spherical mode ``ell``."""
    n_r = len(r_nodes)
    xi_r = 2.0 * r_nodes - 1.0
    leg_inv = np.linalg.inv(legvander(xi_r, n_r - 1))
    xi_q, wi_q = _get_gl(max(16, n_r + 6))

    dtype = np.float64 if wavenumber == 0.0 else np.complex128
    g_mat = np.zeros((n_r, n_r), dtype=dtype)

    for i, ri in enumerate(r_nodes):
        s_l = 0.5 * ri * (xi_q + 1.0)
        w_l = 0.5 * ri * wi_q
        s_r = 0.5 * (1.0 - ri) * xi_q + 0.5 * (1.0 + ri)
        w_r = 0.5 * (1.0 - ri) * wi_q

        if wavenumber == 0.0:
            k_l = (s_l**ell) / ((2 * ell + 1) * (ri ** (ell + 1))) * (s_l * s_l)
            k_r = (ri**ell) / ((2 * ell + 1) * (s_r ** (ell + 1))) * (s_r * s_r)
        else:
            k = wavenumber
            k_l = (
                1j
                * k
                * spherical_jn(ell, k * s_l)
                * _hankel_sph_h1(ell, k * ri)
                * (s_l * s_l)
            )
            k_r = (
                1j
                * k
                * spherical_jn(ell, k * ri)
                * _hankel_sph_h1(ell, k * s_r)
                * (s_r * s_r)
            )

        p_l = legvander(2.0 * s_l - 1.0, n_r - 1)
        p_r = legvander(2.0 * s_r - 1.0, n_r - 1)
        modal_row = (k_l * w_l) @ p_l + (k_r * w_r) @ p_r
        g_mat[i, :] = modal_row @ leg_inv
    return g_mat


def _ball_3d_polar_lift_counts(l_bdy: int) -> tuple[int, int, int]:
    """Return ``(n_gamma_near, n_gamma_bdy, n_alpha)`` for polar-aligned 3D lifting.

    Because the quadratic polar grading ``t = u^2`` maps
    ``cos(gamma) = 1 - 2 u^4``, a degree-``l`` spherical harmonic has
    polynomial degree ``4 l`` in ``u``; scaling ``n_gamma >= 2 l + margin``
    preserves near-machine accuracy across all supported spherical-harmonic
    orders.
    """
    n_gamma_near = max(22, 2 * l_bdy + 10)
    n_gamma_bdy = max(20, 2 * l_bdy + 8)
    n_alpha = max(22, 2 * l_bdy + 2)
    return n_gamma_near, n_gamma_bdy, n_alpha


def solve_ball_3d_composite_ls(
    coeff: QuadraticCoeff,
    rhs_fn: Callable[[np.ndarray], np.ndarray],
    bc_fn: Callable[[np.ndarray], np.ndarray],
    *,
    wavenumber: float = 0.0,
    n_radial: int = 10,
    l_max: int = 8,
    n_theta_bdy: int = 20,
    lift_enabled: bool = True,
    rtol: float = 1e-12,
    maxiter: int = 80,
    exact_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Ball3DCompositeLSResult:
    """Solve 3D variable-coefficient Laplace or Helmholtz PDE in the unit ball.

    Solves ``(-Delta - k^2 + c(x)) u = f`` in ``B_1(0)``, ``u = b`` on
    ``partial B_1``, representing ``u = v_vol + w_layer(sigma) - w_1(sigma)``
    where both the smooth bulk density ``rho_vol`` and the boundary density
    ``sigma`` are solved jointly by GMRES, lifting ``c(x) w_layer(sigma)`` via
    the exact 3D iterated kernel ``H(r) = -r / (8 pi)`` (Laplace) or
    ``H_k(r) = -i exp(i k r) / (8 pi k)`` (Helmholtz) inside every matvec.
    """
    is_helm = wavenumber > 0.0
    dtype = np.complex128 if is_helm else np.float64

    mu_b, w_mu_b = _get_gl(n_theta_bdy)
    theta_b = np.arccos(mu_b)
    n_phi_b = 2 * n_theta_bdy
    phi_b = np.linspace(0.0, 2.0 * np.pi, n_phi_b, endpoint=False)
    dphi_b = 2.0 * np.pi / n_phi_b
    th_grid, ph_grid = np.meshgrid(theta_b, phi_b, indexing="ij")
    w_s2 = np.outer(w_mu_b, np.full(n_phi_b, dphi_b)).ravel()
    th_flat = th_grid.ravel()
    ph_flat = ph_grid.ravel()
    x_s2 = np.stack(
        [
            np.sin(th_flat) * np.cos(ph_flat),
            np.sin(th_flat) * np.sin(ph_flat),
            np.cos(th_flat),
        ],
        axis=-1,
    )
    n_s2 = x_s2.copy()

    l_bdy = min(l_max, n_theta_bdy - 2)
    y_s2, ell_bdy = _real_spherical_harmonics_basis(th_flat, ph_flat, l_bdy)
    n_bdy_modes = len(ell_bdy)

    n_th_vol = l_max + 2
    n_ph_vol = 2 * n_th_vol
    mu_v, w_mu_v = _get_gl(n_th_vol)
    th_v = np.arccos(mu_v)
    ph_v = np.linspace(0.0, 2.0 * np.pi, n_ph_vol, endpoint=False)
    th_vg, ph_vg = np.meshgrid(th_v, ph_v, indexing="ij")
    w_ang_v = np.outer(w_mu_v, np.full(n_ph_vol, 2.0 * np.pi / n_ph_vol)).ravel()
    th_vf = th_vg.ravel()
    ph_vf = ph_vg.ravel()
    y_vol, ell_vol = _real_spherical_harmonics_basis(th_vf, ph_vf, l_max)
    ang_to_modes = y_vol.T * w_ang_v[None, :]

    xi_r, wi_r = _get_gl(n_radial)
    r_nodes = 0.5 * (xi_r + 1.0)
    r_weights = 0.5 * wi_r

    unit_v = np.stack(
        [
            np.sin(th_vf) * np.cos(ph_vf),
            np.sin(th_vf) * np.sin(ph_vf),
            np.cos(th_vf),
        ],
        axis=-1,
    )
    pts_vol = (r_nodes[:, None, None] * unit_v[None, :, :]).reshape(-1, 3)
    n_ang_v = len(th_vf)
    n_vol_dofs = n_radial * n_ang_v
    c_vol = coeff.eval_points(pts_vol)

    g_rad_by_ell = [
        _build_ball_3d_radial_green_matrix(r_nodes, ell, wavenumber)
        for ell in range(l_max + 1)
    ]
    v_bdy_rad_by_ell: list[np.ndarray] = []
    for ell in range(l_max + 1):
        if not is_helm:
            v_bdy_rad_by_ell.append(
                (r_nodes ** (ell + 2)) * r_weights / (2 * ell + 1)
            )
        else:
            k = wavenumber
            v_bdy_rad_by_ell.append(
                1j
                * k
                * _hankel_sph_h1(ell, k)
                * spherical_jn(ell, k * r_nodes)
                * (r_nodes * r_nodes)
                * r_weights
            )

    dl_eig = np.zeros(n_bdy_modes, dtype=dtype)
    dtn_eig = np.zeros(n_bdy_modes, dtype=dtype)
    radial_layer_modes = np.zeros((n_radial, n_bdy_modes), dtype=dtype)
    for m_idx, ell in enumerate(ell_bdy):
        ell_i = int(ell)
        if not is_helm:
            dl_eig[m_idx] = -(ell_i + 1.0) / (2.0 * ell_i + 1.0)
            dtn_eig[m_idx] = float(ell_i)
            radial_layer_modes[:, m_idx] = r_nodes**ell_i
        else:
            k = wavenumber
            jl_k = float(spherical_jn(ell_i, k))
            jl_p = float(spherical_jn(ell_i, k, derivative=True))
            hl_p = float(spherical_jn(ell_i, k, derivative=True)) + 1j * float(
                spherical_yn(ell_i, k, derivative=True)
            )
            dl_eig[m_idx] = 1j * (k * k) * jl_k * hl_p
            dtn_eig[m_idx] = k * jl_p / jl_k
            radial_layer_modes[:, m_idx] = spherical_jn(ell_i, k * r_nodes) / jl_k

    # Fast polar-aligned 3D Green lift for near-boundary targets (|x| > 0.52).
    n_gamma_near, n_gamma_bdy, n_alpha_lift = _ball_3d_polar_lift_counts(l_bdy)

    def _build_polar_aligned_lift_matrix(
        x_targets: np.ndarray,
        n_gamma: int = n_gamma_bdy,
        n_alpha: int = n_alpha_lift,
    ) -> np.ndarray:
        # Quadratic grading t = u^2 clusters nodes around the north pole
        # gamma = 0 so sqrt((1 - r)^2 + 4 r t^2) is resolved to ~1e-14 even
        # on the outermost radial GL shell r ~ 0.99!
        xi_u, wi_u = _get_gl(n_gamma)
        u_q = 0.5 * (xi_u + 1.0)
        t_q = u_q * u_q
        w_t = 2.0 * u_q * (0.5 * wi_u)
        cos_g = 1.0 - 2.0 * (t_q * t_q)
        sin_g = 2.0 * t_q * np.sqrt(np.maximum(1.0 - t_q * t_q, 0.0))
        dalpha = 2.0 * np.pi / n_alpha
        alpha = np.linspace(0.0, 2.0 * np.pi, n_alpha, endpoint=False)
        w_pol = np.outer(4.0 * t_q * w_t, np.full(n_alpha, dalpha)).ravel()
        cg_g, al_g = np.meshgrid(cos_g, alpha, indexing="ij")
        sg_g, _ = np.meshgrid(sin_g, alpha, indexing="ij")
        cg_f = cg_g.ravel()
        sg_f = sg_g.ravel()
        ca_f = np.cos(al_g.ravel())
        sa_f = np.sin(al_g.ravel())

        n_tgt = len(x_targets)
        lift_mat = np.zeros((n_tgt, n_bdy_modes), dtype=dtype)
        for idx_t in range(n_tgt):
            xt = x_targets[idx_t]
            rt = float(np.linalg.norm(xt))
            e3 = np.array([0.0, 0.0, 1.0]) if rt < 1e-14 else xt / rt
            ref = (
                np.array([1.0, 0.0, 0.0])
                if abs(e3[0]) < 0.9
                else np.array([0.0, 1.0, 0.0])
            )
            e1 = np.cross(e3, ref)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(e3, e1)

            y_pts = (
                cg_f[:, None] * e3[None, :]
                + (sg_f * ca_f)[:, None] * e1[None, :]
                + (sg_f * sa_f)[:, None] * e2[None, :]
            )
            th_y = np.arccos(np.clip(y_pts[:, 2], -1.0, 1.0))
            ph_y = np.mod(np.arctan2(y_pts[:, 1], y_pts[:, 0]), 2.0 * np.pi)
            y_basis, _ = _real_spherical_harmonics_basis(th_y, ph_y, l_bdy)
            dn_basis = y_basis * dtn_eig[None, :]
            lift_mat[idx_t, :] = _eval_3d_almansi_green_lift(
                xt[None, :],
                y_pts,
                y_pts,
                w_pol,
                y_basis,
                dn_basis,
                coeff,
                wavenumber=wavenumber,
            )[0, :]
        return lift_mat

    n_th_c = l_bdy + 2
    n_ph_c = 2 * n_th_c
    mu_c, w_mu_c = _get_gl(n_th_c)
    th_c = np.arccos(mu_c)
    ph_c = np.linspace(0.0, 2.0 * np.pi, n_ph_c, endpoint=False)
    th_cg, ph_cg = np.meshgrid(th_c, ph_c, indexing="ij")
    w_c_s2 = np.outer(w_mu_c, np.full(n_ph_c, 2.0 * np.pi / n_ph_c)).ravel()
    th_cf = th_cg.ravel()
    ph_cf = ph_cg.ravel()
    x_c_s2 = np.stack(
        [
            np.sin(th_cf) * np.cos(ph_cf),
            np.sin(th_cf) * np.sin(ph_cf),
            np.cos(th_cf),
        ],
        axis=-1,
    )
    y_c_s2, _ = _real_spherical_harmonics_basis(th_cf, ph_cf, l_bdy)
    c_s2_to_modes = y_c_s2.T * w_c_s2[None, :]

    lift_vol_mat: np.ndarray | None = None
    lift_bdy_mode_mat: np.ndarray | None = None
    if lift_enabled:
        lift_vol_mat = np.zeros((n_vol_dofs, n_bdy_modes), dtype=dtype)
        r_pts = np.linalg.norm(pts_vol, axis=-1)
        far_mask = r_pts <= 0.52
        near_mask = ~far_mask
        if np.any(far_mask):
            dn_y_s2 = y_s2 * dtn_eig[None, :]
            lift_vol_mat[far_mask, :] = _eval_3d_almansi_green_lift(
                pts_vol[far_mask],
                x_s2,
                n_s2,
                w_s2,
                y_s2,
                dn_y_s2,
                coeff,
                wavenumber=wavenumber,
            )
        if np.any(near_mask):
            lift_vol_mat[near_mask, :] = _build_polar_aligned_lift_matrix(
                pts_vol[near_mask], n_gamma=n_gamma_near, n_alpha=n_alpha_lift
            )
        lift_bdy_pts = _build_polar_aligned_lift_matrix(
            x_c_s2, n_gamma=n_gamma_bdy, n_alpha=n_alpha_lift
        )
        lift_bdy_mode_mat = _complex_matmul_fast(c_s2_to_modes, lift_bdy_pts)

    y_vol_bdy, _ = _real_spherical_harmonics_basis(th_vf, ph_vf, l_bdy)

    def _eval_v_vol_and_bdy(
        rho_grid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        rho_2d = rho_grid.reshape(n_radial, n_ang_v)
        rho_modes = _complex_matmul_fast(rho_2d, ang_to_modes.T)
        v_modes = np.zeros_like(rho_modes, dtype=dtype)
        v_bdy_modes = np.zeros(n_bdy_modes, dtype=dtype)
        for m_idx, ell in enumerate(ell_vol):
            ell_i = int(ell)
            v_modes[:, m_idx] = _complex_matmul_fast(
                g_rad_by_ell[ell_i], rho_modes[:, m_idx]
            )
            if m_idx < n_bdy_modes:
                v_bdy_modes[m_idx] = np.dot(
                    v_bdy_rad_by_ell[ell_i], rho_modes[:, m_idx]
                )
        v_grid = _complex_matmul_fast(v_modes, y_vol.T).ravel()
        return v_grid, v_bdy_modes

    rhs_vol = np.asarray(rhs_fn(pts_vol), dtype=dtype)
    bc_vals = np.asarray(bc_fn(x_c_s2), dtype=dtype)
    rhs_bdy_modes = _complex_matmul_fast(c_s2_to_modes, bc_vals)
    rhs_vec = np.concatenate([rhs_vol, rhs_bdy_modes])

    def _matvec(x_vec: np.ndarray) -> np.ndarray:
        rho_box = x_vec[:n_vol_dofs]
        sigma_modes = x_vec[n_vol_dofs:]

        v_vol, v_bdy_modes = _eval_v_vol_and_bdy(rho_box)
        w0_bdy_modes = dl_eig * sigma_modes

        if not lift_enabled:
            w0_vol = _complex_matmul_fast(
                radial_layer_modes * w0_bdy_modes[None, :], y_vol_bdy.T
            ).ravel()
            vol_res = rho_box + c_vol * (v_vol + w0_vol)
            bdy_res = w0_bdy_modes + v_bdy_modes
            return np.concatenate([vol_res, bdy_res])

        assert lift_vol_mat is not None and lift_bdy_mode_mat is not None
        w1_vol = _complex_matmul_fast(lift_vol_mat, w0_bdy_modes)
        w1_bdy_modes = _complex_matmul_fast(lift_bdy_mode_mat, w0_bdy_modes)
        vol_res = rho_box + c_vol * v_vol - c_vol * w1_vol
        bdy_res = w0_bdy_modes + v_bdy_modes - w1_bdy_modes
        return np.concatenate([vol_res, bdy_res])

    lin_op = cast(Any, LinearOperator)(
        shape=(n_vol_dofs + n_bdy_modes, n_vol_dofs + n_bdy_modes),
        matvec=_matvec,
        dtype=dtype,
    )
    n_iters = 0

    def _cb(_rk: Any) -> None:
        nonlocal n_iters
        n_iters += 1

    t0 = time.perf_counter()
    sol_vec, info = gmres(
        lin_op,
        rhs_vec,
        rtol=rtol,
        atol=0.0,
        restart=min(60, maxiter),
        maxiter=maxiter,
        callback=_cb,
        callback_type="pr_norm",
    )
    solve_ms = (time.perf_counter() - t0) * 1e3
    if info < 0:
        raise RuntimeError(f"3D Ball GMRES breakdown with info={info}")
    res_norm = _safe_rel_norm(
        float(np.linalg.norm(_matvec(sol_vec) - rhs_vec)),
        float(np.linalg.norm(rhs_vec)),
    )

    chk_pts = np.array(
        [
            [0.25, -0.30, 0.18],
            [-0.40, 0.22, -0.25],
            [0.10, 0.45, 0.30],
            [-0.18, -0.35, 0.42],
            [0.52, -0.10, -0.20],
            [0.05, 0.12, -0.55],
        ],
        dtype=np.float64,
    )
    rho_sol = sol_vec[:n_vol_dofs]
    sigma_sol = sol_vec[n_vol_dofs:]
    w0_bdy_sol = dl_eig * sigma_sol

    rho_modes_sol = rho_sol.reshape(n_radial, n_ang_v) @ ang_to_modes.T
    r_chk = np.linalg.norm(chk_pts, axis=-1)
    th_chk = np.arccos(
        np.clip(chk_pts[:, 2] / np.maximum(r_chk, 1e-300), -1.0, 1.0)
    )
    ph_chk = np.mod(np.arctan2(chk_pts[:, 1], chk_pts[:, 0]), 2.0 * np.pi)
    y_chk_vol, _ = _real_spherical_harmonics_basis(th_chk, ph_chk, l_max)
    y_chk_bdy, _ = _real_spherical_harmonics_basis(th_chk, ph_chk, l_bdy)

    xi_r_ref = 2.0 * r_nodes - 1.0
    leg_inv_r = np.linalg.inv(legvander(xi_r_ref, n_radial - 1))
    xi_q, wi_q = _get_gl(max(18, n_radial + 6))

    v_chk = np.zeros(len(chk_pts), dtype=dtype)
    for ic, rc in enumerate(r_chk):
        s_l = 0.5 * rc * (xi_q + 1.0)
        w_l = 0.5 * rc * wi_q
        s_r = 0.5 * (1.0 - rc) * xi_q + 0.5 * (1.0 + rc)
        w_r = 0.5 * (1.0 - rc) * wi_q
        p_l = legvander(2.0 * s_l - 1.0, n_radial - 1)
        p_r = legvander(2.0 * s_r - 1.0, n_radial - 1)
        for m_idx, ell in enumerate(ell_vol):
            ell_i = int(ell)
            if not is_helm:
                kl = (
                    (s_l**ell_i)
                    / ((2 * ell_i + 1) * (rc ** (ell_i + 1)))
                    * (s_l**2)
                )
                kr = (
                    (rc**ell_i)
                    / ((2 * ell_i + 1) * (s_r ** (ell_i + 1)))
                    * (s_r**2)
                )
            else:
                k = wavenumber
                kl = (
                    1j
                    * k
                    * spherical_jn(ell_i, k * s_l)
                    * _hankel_sph_h1(ell_i, k * rc)
                    * (s_l**2)
                )
                kr = (
                    1j
                    * k
                    * spherical_jn(ell_i, k * rc)
                    * _hankel_sph_h1(ell_i, k * s_r)
                    * (s_r**2)
                )
            row = ((kl * w_l) @ p_l + (kr * w_r) @ p_r) @ leg_inv_r
            v_chk[ic] += (row @ rho_modes_sol[:, m_idx]) * y_chk_vol[ic, m_idx]

    w0_chk = np.zeros(len(chk_pts), dtype=dtype)
    for m_idx, ell in enumerate(ell_bdy):
        ell_i = int(ell)
        rad_val = (
            (r_chk**ell_i)
            if not is_helm
            else spherical_jn(ell_i, wavenumber * r_chk)
            / float(spherical_jn(ell_i, wavenumber))
        )
        w0_chk += w0_bdy_sol[m_idx] * rad_val * y_chk_bdy[:, m_idx]

    u_chk = v_chk + w0_chk
    if lift_enabled:
        w_s2_sol = y_s2 @ w0_bdy_sol
        dn_s2_sol = y_s2 @ (dtn_eig * w0_bdy_sol)
        w1_chk = _eval_3d_almansi_green_lift(
            chk_pts,
            x_s2,
            n_s2,
            w_s2,
            w_s2_sol,
            dn_s2_sol,
            coeff,
            wavenumber=wavenumber,
        )
        u_chk = u_chk - w1_chk

    rel_err = float("nan")
    max_err = float("nan")
    if exact_fn is not None:
        u_ex = np.asarray(exact_fn(chk_pts), dtype=dtype)
        err = u_chk - u_ex
        rel_err = _safe_rel_norm(
            float(np.linalg.norm(err)), float(np.linalg.norm(u_ex))
        )
        max_err = float(np.max(np.abs(err)))

    return Ball3DCompositeLSResult(
        pde="helmholtz_3d" if is_helm else "laplace_3d",
        wavenumber=float(wavenumber),
        rel_err_interior=rel_err,
        max_err_interior=max_err,
        gmres_iters=n_iters,
        gmres_residual=res_norm,
        n_volume_dofs=n_vol_dofs,
        n_boundary_dofs=n_bdy_modes,
        lift_enabled=lift_enabled,
        solve_ms=solve_ms,
    )


def make_3d_ball_manufactured_problem(
    coeff: QuadraticCoeff,
    *,
    wavenumber: float = 0.0,
) -> tuple[
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
]:
    """Build exact 3D variable-coefficient Laplace or Helmholtz test problem.

    Combines a smooth off-center Gaussian bulk component with a rich exact
    asymmetric harmonic (Laplace) or spherical-Bessel (Helmholtz) boundary
    layer (modes ``l = 1..4``), returning ``(exact_u, rhs_f, bc_b)``.
    """
    is_helm = wavenumber > 0.0
    center = np.array([-0.10, 0.08, -0.06], dtype=np.float64)
    alp = 0.25

    def _eval_layer(pts: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(pts, axis=-1)
        th = np.arccos(np.clip(pts[:, 2] / np.maximum(r, 1e-300), -1.0, 1.0))
        ph = np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2.0 * np.pi)
        y_mat, _ = _real_spherical_harmonics_basis(th, ph, 4)
        spec = [(1, 0, 0.45), (2, 1, 0.60), (3, -2, -0.45), (4, 3, 0.35)]
        dtype = np.complex128 if is_helm else np.float64
        out = np.zeros(len(pts), dtype=dtype)
        for ell, m, amp in spec:
            col = ell * ell + (m + ell)
            rad = (
                (r**ell)
                if not is_helm
                else spherical_jn(ell, wavenumber * r)
                / float(spherical_jn(ell, wavenumber))
            )
            out += amp * rad * y_mat[:, col]
        return out

    def exact_u(pts: np.ndarray) -> np.ndarray:
        dp = pts - center[None, :]
        r2 = np.sum(dp * dp, axis=-1)
        u_sm = np.exp(-alp * r2)
        u_lay = _eval_layer(pts)
        if not is_helm:
            return u_sm + u_lay
        return u_sm.astype(np.complex128) + u_lay

    def rhs_f(pts: np.ndarray) -> np.ndarray:
        dp = pts - center[None, :]
        r2 = np.sum(dp * dp, axis=-1)
        u_sm = np.exp(-alp * r2)
        neg_lap_sm = -(4.0 * alp * alp * r2 - 6.0 * alp) * u_sm
        c_val = coeff.eval_points(pts)
        u_tot = exact_u(pts)
        if not is_helm:
            return neg_lap_sm + c_val * u_tot
        return (
            neg_lap_sm - (wavenumber**2) * u_sm
        ).astype(np.complex128) + c_val * u_tot

    return exact_u, rhs_f, exact_u


def verify_cube_3d_almansi_green_lift(
    coeff: QuadraticCoeff,
    *,
    n_face_gl: int = 16,
    box_order_ref: int = 10,
) -> dict[str, Any]:
    """Verify exact 6-face 3D Almansi Green lifting on the cube ``[-0.5, 0.5]^3``.

    Compares the zero-volume-box iterated Green lift of ``c(x) w(x)`` (for a
    singular exterior-pole harmonic layer ``w(x) = 1 / |x - x_pole|`` plus
    harmonic polynomial) via ``H(r) = -r / (8 pi)`` + Almansi linear/quadratic
    peeling against an independent 3D tensor-product box volume integral.
    """
    t0 = time.perf_counter()
    xi_f, wi_f = _get_gl(n_face_gl)
    u_1d = 0.5 * xi_f
    u_g, v_g = np.meshgrid(u_1d, u_1d, indexing="ij")
    wf_loc = np.outer(0.5 * wi_f, 0.5 * wi_f).ravel()
    uf, vf = u_g.ravel(), v_g.ravel()
    face_pts, face_nrm, face_w = [], [], []
    for axis in range(3):
        for sgn in (-1.0, 1.0):
            p = np.zeros((len(uf), 3), dtype=np.float64)
            n = np.zeros((len(uf), 3), dtype=np.float64)
            other = [a for a in range(3) if a != axis]
            p[:, axis] = 0.5 * sgn
            p[:, other[0]] = uf
            p[:, other[1]] = vf
            n[:, axis] = sgn
            face_pts.append(p)
            face_nrm.append(n)
            face_w.append(wf_loc)
    x_f = np.vstack(face_pts)
    n_f = np.vstack(face_nrm)
    w_f = np.concatenate(face_w)

    pole = np.array([1.35, 1.15, -1.05], dtype=np.float64)

    def eval_w_and_grad(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dp = pts - pole[None, :]
        r = np.linalg.norm(dp, axis=-1)
        x0, x1, x2 = pts[:, 0], pts[:, 1], pts[:, 2]
        w_val = 0.6 / r + 0.4 * (x0 * x0 - x1 * x1) + 0.5 * x0 * x1 * x2
        gw = -0.6 * dp / ((r**3)[:, None])
        gw[:, 0] += 0.8 * x0 + 0.5 * x1 * x2
        gw[:, 1] += -0.8 * x1 + 0.5 * x0 * x2
        gw[:, 2] += 0.5 * x0 * x1
        return w_val, gw

    w_face, gw_face = eval_w_and_grad(x_f)
    dn_w_face = np.sum(gw_face * n_f, axis=-1)

    chk_pts = np.array(
        [
            [0.12, -0.18, 0.20],
            [-0.22, 0.14, -0.16],
            [0.24, 0.18, -0.10],
            [-0.14, -0.20, 0.22],
            [0.02, 0.05, -0.24],
        ],
        dtype=np.float64,
    )
    v_lift = _eval_3d_almansi_green_lift(
        chk_pts, x_f, n_f, w_f, w_face, dn_w_face, coeff, wavenumber=0.0
    )

    # Independent 3D volume reference on [-0.5, 0.5]^3 via separable box potential
    xi_r, _ = _get_gl(box_order_ref)
    v_inv_r = np.linalg.inv(legvander(xi_r, box_order_ref - 1))
    xx, yy, zz = np.meshgrid(
        0.5 * xi_r, 0.5 * xi_r, 0.5 * xi_r, indexing="ij"
    )
    pts_r = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    w_r, _ = eval_w_and_grad(pts_r)
    rho_r = coeff.eval_points(pts_r) * w_r
    v_ref = (
        _eval_3d_box_potential_points(
            chk_pts[:, 0] / 0.5,
            chk_pts[:, 1] / 0.5,
            chk_pts[:, 2] / 0.5,
            1.0,
            box_order_ref,
            v_inv_r,
        )
        @ rho_r
    )
    err = v_lift - v_ref
    return {
        "domain": "cube_3d_[-0.5,0.5]^3",
        "n_surface_nodes": len(x_f),
        "n_volume_boxes": 0,
        "rel_err_vs_3d_box_ref": float(
            np.linalg.norm(err) / np.linalg.norm(v_ref)
        ),
        "max_err_vs_3d_box_ref": float(np.max(np.abs(err))),
        "eval_ms": round((time.perf_counter() - t0) * 1e3, 2),
    }


# ---------------------------------------------------------------------------
# Section 5: Deliverable 3 — Variable-curvature Normal-Collar Scale Collapse
# ---------------------------------------------------------------------------


def collar_cutoff_chi(u: np.ndarray | float) -> np.ndarray:
    """Smooth polynomial cutoff ``chi(u)`` on ``[0, 1]`` with ``chi(0) = 1``.

    Vanishes to third order at ``u = 1`` so the collar density blends smoothly
    into the interior bulk.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    return ((1.0 - u_arr) ** 4) * (
        1.0 + 4.0 * u_arr + 10.0 * (u_arr**2) + 20.0 * (u_arr**3)
    )


@dataclass(frozen=True)
class Curve2DGeometry:
    """Smooth closed variable-curvature 2D boundary curve ``gamma(t)``."""

    name: str
    eval_fn: Callable[
        [np.ndarray],
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ],
    ]
    max_abs_curvature: float

    def check_collar_thickness(self, delta: float) -> None:
        """Enforce injectivity safety bound ``delta < 0.5 / max |kappa|``."""
        limit = 0.5 / self.max_abs_curvature
        if delta <= 0.0 or delta >= limit:
            raise ValueError(
                f"Collar thickness delta={delta:.6g} violates safety bound "
                f"0 < delta < 0.5 / max|kappa| = {limit:.6g} for {self.name}"
            )


def make_ellipse_2d(a: float = 1.5, b: float = 0.8) -> Curve2DGeometry:
    """Construct a 2D ellipse ``(a cos t, b sin t)`` with exact curvature."""

    def _eval(
        t: np.ndarray,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        ct, st = np.cos(t), np.sin(t)
        x = a * ct
        y = b * st
        xp = -a * st
        yp = b * ct
        xpp = -a * ct
        ypp = -b * st
        spd = np.hypot(xp, yp)
        nx = yp / spd
        ny = -xp / spd
        kappa = (xp * ypp - yp * xpp) / (spd**3)
        return x, y, spd, nx, ny, kappa

    max_k = max(a / (b * b), b / (a * a))
    return Curve2DGeometry(
        name=f"ellipse_2d_{a}x{b}", eval_fn=_eval, max_abs_curvature=max_k
    )


def make_starfish_2d(
    amp: float = 0.2,
    lobes: int = 3,
) -> Curve2DGeometry:
    """Construct a non-convex 2D starfish ``r(t) = 1 + amp cos(lobes * t)``."""

    def _eval(
        t: np.ndarray,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        r = 1.0 + amp * np.cos(lobes * t)
        rp = -amp * lobes * np.sin(lobes * t)
        rpp = -amp * (lobes**2) * np.cos(lobes * t)
        ct, st = np.cos(t), np.sin(t)
        x = r * ct
        y = r * st
        xp = rp * ct - r * st
        yp = rp * st + r * ct
        xpp = (rpp - r) * ct - 2.0 * rp * st
        ypp = (rpp - r) * st + 2.0 * rp * ct
        spd = np.hypot(xp, yp)
        nx = yp / spd
        ny = -xp / spd
        kappa = (xp * ypp - yp * xpp) / (spd**3)
        return x, y, spd, nx, ny, kappa

    t_scan = np.linspace(0.0, 2.0 * np.pi, 2048, endpoint=False)
    _, _, _, _, _, k_scan = _eval(t_scan)
    return Curve2DGeometry(
        name=f"starfish_2d_a{amp}_m{lobes}",
        eval_fn=_eval,
        max_abs_curvature=float(np.max(np.abs(k_scan))),
    )


@dataclass(frozen=True)
class Surface3DGeometry:
    """Smooth closed variable-curvature 3D surface with Weingarten curvatures."""

    name: str
    points: np.ndarray
    normals: np.ndarray
    area_weights: np.ndarray
    kappa1: np.ndarray
    kappa2: np.ndarray
    max_abs_curvature: float

    def check_collar_thickness(self, delta: float) -> None:
        """Enforce injectivity safety bound ``delta < 0.5 / max |kappa_i|``."""
        limit = 0.5 / self.max_abs_curvature
        if delta <= 0.0 or delta >= limit:
            raise ValueError(
                f"Collar thickness delta={delta:.6g} violates safety bound "
                f"0 < delta < 0.5 / max|kappa_i| = {limit:.6g} for {self.name}"
            )

    def collar_jacobian(self, d: np.ndarray) -> np.ndarray:
        """Exact Weingarten collar Jacobian ``(1 - k1 d)(1 - k2 d)``."""
        return (1.0 - self.kappa1[:, None] * d[None, :]) * (
            1.0 - self.kappa2[:, None] * d[None, :]
        )


def _weingarten_principal_curvatures(
    ru: np.ndarray,
    rv: np.ndarray,
    ruu: np.ndarray,
    ruv: np.ndarray,
    rvv: np.ndarray,
    outward_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute outward normal, area element, and exact principal curvatures."""
    cross = np.cross(ru, rv) * outward_sign
    area_el = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(area_el[:, None], 1e-300)

    e_f = np.sum(ru * ru, axis=-1)
    f_f = np.sum(ru * rv, axis=-1)
    g_f = np.sum(rv * rv, axis=-1)
    det_i = np.maximum(e_f * g_f - f_f * f_f, 1e-300)

    l_s = -np.sum(ruu * nrm, axis=-1)
    m_s = -np.sum(ruv * nrm, axis=-1)
    n_s = -np.sum(rvv * nrm, axis=-1)

    h_mean = 0.5 * (e_f * n_s - 2.0 * f_f * m_s + g_f * l_s) / det_i
    k_gauss = (l_s * n_s - m_s * m_s) / det_i
    disc = np.sqrt(np.maximum(h_mean * h_mean - k_gauss, 0.0))
    kappa1 = h_mean + disc
    kappa2 = h_mean - disc
    return nrm, area_el, kappa1, kappa2


def make_ellipsoid_3d(
    axes: tuple[float, float, float] = (1.0, 1.5, 2.5),
    *,
    n_theta: int = 32,
    n_phi: int = 64,
) -> Surface3DGeometry:
    """Build 3D ellipsoid surface with exact Weingarten principal curvatures."""
    a, b, c = axes
    xi_t, wi_t = _get_gl(n_theta)
    theta = 0.5 * np.pi * (xi_t + 1.0)
    w_th = 0.5 * np.pi * wi_t
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    dphi = 2.0 * np.pi / n_phi
    th_g, ph_g = np.meshgrid(theta, phi, indexing="ij")
    w_param = np.outer(w_th, np.full(n_phi, dphi)).ravel()
    th = th_g.ravel()
    ph = ph_g.ravel()

    st, ct = np.sin(th), np.cos(th)
    sp, cp = np.sin(ph), np.cos(ph)

    pts = np.stack([a * st * cp, b * st * sp, c * ct], axis=-1)
    r_th = np.stack([a * ct * cp, b * ct * sp, -c * st], axis=-1)
    r_ph = np.stack([-a * st * sp, b * st * cp, np.zeros_like(th)], axis=-1)
    r_tt = np.stack([-a * st * cp, -b * st * sp, -c * ct], axis=-1)
    r_tp = np.stack([-a * ct * sp, b * ct * cp, np.zeros_like(th)], axis=-1)
    r_pp = np.stack([-a * st * cp, -b * st * sp, np.zeros_like(th)], axis=-1)

    nrm, area_el, k1, k2 = _weingarten_principal_curvatures(
        r_th, r_ph, r_tt, r_tp, r_pp, outward_sign=1.0
    )
    # Exact continuous maximum principal curvature of an ellipsoid with
    # semi-axes (a, b, c) is max(a, b, c) / min(a, b, c)^2.
    max_k = float(max(a, b, c) / (min(a, b, c) ** 2))
    return Surface3DGeometry(
        name=f"ellipsoid_3d_{a}:{b}:{c}",
        points=pts,
        normals=nrm,
        area_weights=area_el * w_param,
        kappa1=k1,
        kappa2=k2,
        max_abs_curvature=max_k,
    )


def make_wavy_torus_3d(
    major_r: float = 2.0,
    minor_r: float = 0.65,
    wave_amp: float = 0.08,
    *,
    n_theta: int = 36,
    n_phi: int = 72,
) -> Surface3DGeometry:
    """Build 3D wavy torus with signed Gaussian curvature and Weingarten map."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    dth = 2.0 * np.pi / n_theta
    dph = 2.0 * np.pi / n_phi
    th_g, ph_g = np.meshgrid(theta, phi, indexing="ij")
    th = th_g.ravel()
    ph = ph_g.ravel()
    w_param = np.full(len(th), dth * dph, dtype=np.float64)

    c2t, s2t = np.cos(2.0 * th), np.sin(2.0 * th)
    c3p, s3p = np.cos(3.0 * ph), np.sin(3.0 * ph)
    rho = minor_r + wave_amp * c3p * c2t
    rho_t = -2.0 * wave_amp * c3p * s2t
    rho_p = -3.0 * wave_amp * s3p * c2t
    rho_tt = -4.0 * wave_amp * c3p * c2t
    rho_tp = 6.0 * wave_amp * s3p * s2t
    rho_pp = -9.0 * wave_amp * c3p * c2t

    ct, st = np.cos(th), np.sin(th)
    cp, sp = np.cos(ph), np.sin(ph)

    rc = major_r + rho * ct
    rc_t = rho_t * ct - rho * st
    rc_p = rho_p * ct
    rc_tt = rho_tt * ct - 2.0 * rho_t * st - rho * ct
    rc_tp = rho_tp * ct - rho_p * st
    rc_pp = rho_pp * ct

    z = rho * st
    z_t = rho_t * st + rho * ct
    z_p = rho_p * st
    z_tt = rho_tt * st + 2.0 * rho_t * ct - rho * st
    z_tp = rho_tp * st + rho_p * ct
    z_pp = rho_pp * st

    pts = np.stack([rc * cp, rc * sp, z], axis=-1)
    r_th = np.stack([rc_t * cp, rc_t * sp, z_t], axis=-1)
    r_ph = np.stack([rc_p * cp - rc * sp, rc_p * sp + rc * cp, z_p], axis=-1)
    r_tt = np.stack([rc_tt * cp, rc_tt * sp, z_tt], axis=-1)
    r_tp = np.stack(
        [rc_tp * cp - rc_t * sp, rc_tp * sp + rc_t * cp, z_tp], axis=-1
    )
    r_pp = np.stack(
        [
            rc_pp * cp - 2.0 * rc_p * sp - rc * cp,
            rc_pp * sp + 2.0 * rc_p * cp - rc * sp,
            z_pp,
        ],
        axis=-1,
    )

    nrm, area_el, k1, k2 = _weingarten_principal_curvatures(
        r_th, r_ph, r_tt, r_tp, r_pp, outward_sign=-1.0
    )
    max_k = float(max(np.max(np.abs(k1)), np.max(np.abs(k2))))
    return Surface3DGeometry(
        name="wavy_torus_3d",
        points=pts,
        normals=nrm,
        area_weights=area_el * w_param,
        kappa1=k1,
        kappa2=k2,
        max_abs_curvature=max_k,
    )


def evaluate_collar_potential_2d(
    curve: Curve2DGeometry,
    x_targets: np.ndarray,
    y_targets: np.ndarray,
    g_fn: Callable[[np.ndarray], np.ndarray],
    *,
    delta: float = 0.12,
    alpha: float = -0.5,
    n_normal: int = 16,
    n_surface: int = 160,
) -> np.ndarray:
    """Evaluate 2D collar potential via Gauss-Jacobi normal collapse.

    Collapses ``rho(x) = d(x)^alpha g(s) chi(d / delta)`` onto ``curve`` with
    exact curvature Jacobian ``J(s, d) = 1 - kappa(s) d`` and zero volume boxes.
    Valid for targets outside the collar (``d(x) > delta`` or exterior).
    """
    curve.check_collar_thickness(delta)
    t_s = np.linspace(0.0, 2.0 * np.pi, n_surface, endpoint=False)
    dt = 2.0 * np.pi / n_surface
    xb, yb, spd, nx, ny, kap = curve.eval_fn(t_s)

    xi_j, wi_j = roots_jacobi(n_normal, 0.0, alpha)
    d_nodes = 0.5 * delta * (1.0 + xi_j)
    w_d = ((0.5 * delta) ** (alpha + 1.0)) * wi_j

    xs = (xb[:, None] - d_nodes[None, :] * nx[:, None]).ravel()
    ys = (yb[:, None] - d_nodes[None, :] * ny[:, None]).ravel()
    jac = 1.0 - kap[:, None] * d_nodes[None, :]
    wts = (
        (spd * dt * g_fn(t_s))[:, None]
        * jac
        * (w_d * collar_cutoff_chi(d_nodes / delta))[None, :]
    ).ravel()

    dx = x_targets[:, None] - xs[None, :]
    dy = y_targets[:, None] - ys[None, :]
    g_kern = (-1.0 / (4.0 * np.pi)) * np.log(dx * dx + dy * dy)
    return g_kern @ wts


def evaluate_collar_potential_2d_on_boundary(
    curve: Curve2DGeometry,
    t_targets: np.ndarray,
    g_fn: Callable[[np.ndarray], np.ndarray],
    *,
    delta: float = 0.12,
    alpha: float = -0.5,
    n_normal: int = 16,
    n_near: int = 28,
    n_far_panels: int = 8,
    n_far_gl: int = 16,
) -> np.ndarray:
    """Evaluate 2D collar potential right on the singular boundary ``d = 0``.

    Vectorized over ``n_normal`` normal layers using polynomial grading
    ``d = delta u^4`` and split ``sinh``-clustered near + composite far
    tangential quadrature, reaching ``~1e-14`` with only 16 normal nodes.
    """
    curve.check_collar_thickness(delta)
    q_pow = 4
    xi_u, wi_u = _get_gl(n_normal)
    u_n = 0.5 * (xi_u + 1.0)
    w_u = 0.5 * wi_u
    d_nodes = delta * (u_n**q_pow)  # (N_d,)
    w_d = (
        (delta ** (alpha + 1.0))
        * q_pow
        * (u_n ** (q_pow * (alpha + 1.0) - 1.0))
        * w_u
        * collar_cutoff_chi(d_nodes / delta)
    )

    xi_n, wi_n = _get_gl(n_near)
    xi_f, wi_f = _get_gl(n_far_gl)
    t_win = 0.25

    # Precompute vectorized near-window sinh offsets for all d_nodes: (N_d, 2*n_near)
    eta_max = np.arcsinh(t_win / d_nodes)  # (N_d,)
    eta_grid = np.concatenate(
        [
            0.5 * eta_max[:, None] * (xi_n[None, :] - 1.0),
            0.5 * eta_max[:, None] * (xi_n[None, :] + 1.0),
        ],
        axis=1,
    )
    w_eta_grid = np.concatenate(
        [
            0.5 * eta_max[:, None] * wi_n[None, :],
            0.5 * eta_max[:, None] * wi_n[None, :],
        ],
        axis=1,
    )
    dt_near = d_nodes[:, None] * np.sinh(eta_grid)
    w_near_tot = d_nodes[:, None] * np.cosh(eta_grid) * w_eta_grid

    # Precompute relative far offsets in [t_win, 2*pi - t_win]
    edges_rel = np.linspace(t_win, 2.0 * np.pi - t_win, n_far_panels + 1)
    t_far_rel = np.concatenate(
        [
            0.5 * (a + b) + 0.5 * (b - a) * xi_f
            for a, b in itertools.pairwise(edges_rel)
        ]
    )
    w_far_rel = np.concatenate(
        [0.5 * (b - a) * wi_f for a, b in itertools.pairwise(edges_rel)]
    )

    x0_arr, y0_arr, _, _, _, _ = curve.eval_fn(t_targets)
    out = np.zeros(len(t_targets), dtype=np.float64)

    for idx_t, t0 in enumerate(t_targets):
        x0 = float(x0_arr[idx_t])
        y0 = float(y0_arr[idx_t])
        t0_f = float(t0)

        # Far part: vectorized over (N_d, N_far)
        t_far = t0_f + t_far_rel
        xbf, ybf, spdf, nxf, nyf, kapf = curve.eval_fn(t_far)
        gf_far = g_fn(t_far) * spdf * w_far_rel  # (N_far,)
        xf = xbf[None, :] - d_nodes[:, None] * nxf[None, :]
        yf = ybf[None, :] - d_nodes[:, None] * nyf[None, :]
        gf = (-1.0 / (4.0 * np.pi)) * np.log((x0 - xf) ** 2 + (y0 - yf) ** 2)
        val_far = np.sum(
            gf * (1.0 - d_nodes[:, None] * kapf[None, :]) * gf_far[None, :],
            axis=1,
        )

        # Near part: vectorized over (N_d, 2*n_near)
        t_n = t0_f + dt_near
        xbn, ybn, spdn, nxn, nyn, kapn = curve.eval_fn(t_n)
        xn = xbn - d_nodes[:, None] * nxn
        yn = ybn - d_nodes[:, None] * nyn
        gn = (-1.0 / (4.0 * np.pi)) * np.log((x0 - xn) ** 2 + (y0 - yn) ** 2)
        val_near = np.sum(
            gn
            * (1.0 - d_nodes[:, None] * kapn)
            * spdn
            * g_fn(t_n)
            * w_near_tot,
            axis=1,
        )

        out[idx_t] = float(np.dot(w_d, val_far + val_near))
    return out


def evaluate_collar_potential_3d(
    surface: Surface3DGeometry,
    targets: np.ndarray,
    g_vals: np.ndarray,
    *,
    delta: float = 0.10,
    alpha: float = -0.5,
    n_normal: int = 16,
) -> np.ndarray:
    """Evaluate 3D collar potential via Gauss-Jacobi + exact Weingarten Jacobian.

    Integrates ``rho(x) = d(x)^alpha g(s) chi(d / delta)`` over the inward
    normal collar of ``surface`` using ``n_normal`` Gauss-Jacobi normal nodes
    and exact Jacobian ``J(s, d) = (1 - kappa_1(s) d)(1 - kappa_2(s) d)``.
    """
    surface.check_collar_thickness(delta)
    xi_j, wi_j = roots_jacobi(n_normal, 0.0, alpha)
    d_nodes = 0.5 * delta * (1.0 + xi_j)
    w_d = ((0.5 * delta) ** (alpha + 1.0)) * wi_j * collar_cutoff_chi(
        d_nodes / delta
    )
    jac = surface.collar_jacobian(d_nodes)
    wts = (surface.area_weights * g_vals)[:, None] * jac * w_d[None, :]

    out = np.zeros(len(targets), dtype=np.float64)
    for j, dj in enumerate(d_nodes):
        pts_j = surface.points - float(dj) * surface.normals
        diff = targets[:, None, :] - pts_j[None, :, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1))
        out += (1.0 / (4.0 * np.pi * r)) @ wts[:, j]
    return out


@dataclass(frozen=True)
class SingularRHSBVPResult:
    """Result summary for the curved-domain ``d^(-1/2)`` singular-RHS BVP."""

    domain: str
    alpha: float
    delta: float
    n_normal_nodes: int
    n_boundary_nodes: int
    n_volume_boxes: int
    box_order: int
    zero_volume_grading: bool
    rel_err_interior: float
    max_err_interior: float
    bdy_residual_max: float
    solve_ms: float


def solve_singular_rhs_poisson_bvp_2d(
    curve: Curve2DGeometry,
    *,
    delta: float = 0.12,
    alpha: float = -0.5,
    n_normal: int = 16,
    n_bdy: int = 160,
    box_n: int = 4,
    box_order: int = 10,
) -> SingularRHSBVPResult:
    """Solve ``-Delta u = d^(-1/2) g chi(d/delta) + f_smooth`` on a 2D curve.

    Decomposes ``u = V_collar + V_box[f_smooth] + D[sigma]`` with zero volume
    grading: ``V_collar`` collapses the ``d^(-1/2)`` boundary blow-up cusp onto
    ``partial Omega`` via ``n_normal`` normal nodes and exact curvature
    Jacobian ``1 - kappa(s) d``, ``V_box`` integrates the smooth bulk forcing
    on ``box_n x box_n`` uniform boxes, and ``D[sigma]`` enforces Dirichlet
    boundary conditions via a smooth periodic second-kind Nystrom BIE.
    """
    curve.check_collar_thickness(delta)
    t0 = time.perf_counter()

    def g_surf(t: np.ndarray) -> np.ndarray:
        return 1.0 + 0.35 * np.cos(2.0 * t) - 0.25 * np.sin(t)

    alp_g = 0.45

    def u_smooth_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = x - 0.15
        dy = y + 0.12
        return np.exp(-alp_g * (dx * dx + dy * dy)) + 0.25 * np.cos(
            0.9 * x - 0.7 * y
        )

    def f_smooth_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = x - 0.15
        dy = y + 0.12
        r2 = dx * dx + dy * dy
        g_val = np.exp(-alp_g * r2)
        neg_lap_g = -(4.0 * alp_g * alp_g * r2 - 4.0 * alp_g) * g_val
        neg_lap_c = (0.9 * 0.9 + 0.7 * 0.7) * 0.25 * np.cos(0.9 * x - 0.7 * y)
        return neg_lap_g + neg_lap_c

    def u_harm_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 0.4 * np.exp(0.35 * x) * np.cos(0.35 * y) + 0.3 * np.log(
            np.hypot(x - 2.8, y - 2.2)
        )

    t_bdy = np.linspace(0.0, 2.0 * np.pi, n_bdy, endpoint=False)
    dt_bdy = 2.0 * np.pi / n_bdy
    xb, yb, spd, nx, ny, kap = curve.eval_fn(t_bdy)
    lim = float(max(np.max(np.abs(xb)), np.max(np.abs(yb)))) + 0.25
    box_h = (2.0 * lim) / box_n
    half_h = 0.5 * box_h
    xi_b, wi_b = _get_gl(box_order)
    v_inv = np.linalg.inv(legvander(xi_b, box_order - 1))
    lx, ly = np.meshgrid(half_h * xi_b, half_h * xi_b, indexing="ij")
    w_loc = np.outer(half_h * wi_b, half_h * wi_b).ravel()

    box_centers = []
    rho_smooth_list = []
    for ix in range(box_n):
        for iy in range(box_n):
            cx = -lim + (ix + 0.5) * box_h
            cy = -lim + (iy + 0.5) * box_h
            box_centers.append((cx, cy))
            rho_smooth_list.append(
                f_smooth_fn(cx + lx.ravel(), cy + ly.ravel())
            )

    def _eval_v_box(xt: np.ndarray, yt: np.ndarray) -> np.ndarray:
        val = np.zeros(len(xt), dtype=np.float64)
        for (cx, cy), rho_b in zip(box_centers, rho_smooth_list, strict=True):
            xr = (xt - cx) / half_h
            yr = (yt - cy) / half_h
            near = (np.abs(xr) <= 2.5) & (np.abs(yr) <= 2.5)
            if np.any(near):
                mat_n = _eval_2d_box_potential_points(
                    xr[near], yr[near], box_h, box_order, v_inv
                )
                val[near] += mat_n @ rho_b
            far = ~near
            if np.any(far):
                dx_ = xt[far, None] - (cx + lx.ravel())[None, :]
                dy_ = yt[far, None] - (cy + ly.ravel())[None, :]
                val[far] += (
                    (-1.0 / (4.0 * np.pi))
                    * np.log(dx_ * dx_ + dy_ * dy_)
                    @ (w_loc * rho_b)
                )
        return val

    v_collar_bdy = evaluate_collar_potential_2d_on_boundary(
        curve, t_bdy, g_surf, delta=delta, alpha=alpha, n_normal=n_normal
    )
    v_box_bdy = _eval_v_box(xb, yb)

    v_collar_bdy_ref = evaluate_collar_potential_2d_on_boundary(
        curve,
        t_bdy,
        g_surf,
        delta=delta,
        alpha=alpha,
        n_normal=24,
        n_near=36,
        n_far_panels=12,
        n_far_gl=18,
    )
    bc_bdy = v_collar_bdy_ref + u_smooth_fn(xb, yb) + u_harm_fn(xb, yb)

    dx_b = xb[:, None] - xb[None, :]
    dy_b = yb[:, None] - yb[None, :]
    r2_b = dx_b * dx_b + dy_b * dy_b
    np.fill_diagonal(r2_b, 1.0)
    ds_b = spd * dt_bdy
    d_mat = (
        (1.0 / (2.0 * np.pi))
        * (dx_b * nx[None, :] + dy_b * ny[None, :])
        / r2_b
        * ds_b[None, :]
    )
    np.fill_diagonal(d_mat, (-kap / (4.0 * np.pi)) * ds_b)
    bie_rhs = bc_bdy - v_collar_bdy - v_box_bdy
    sigma = np.linalg.solve(-0.5 * np.eye(n_bdy) + d_mat, bie_rhs)
    bdy_res = float(
        np.max(np.abs((-0.5 * np.eye(n_bdy) + d_mat) @ sigma - bie_rhs))
    )
    solve_ms = (time.perf_counter() - t0) * 1e3

    chk_x = np.array([0.0, 0.25, -0.22, 0.15, -0.18, 0.30], dtype=np.float64)
    chk_y = np.array([0.0, 0.18, -0.20, -0.25, 0.22, -0.10], dtype=np.float64)

    v_collar_chk = evaluate_collar_potential_2d(
        curve,
        chk_x,
        chk_y,
        g_surf,
        delta=delta,
        alpha=alpha,
        n_normal=n_normal,
        n_surface=n_bdy,
    )
    v_box_chk = _eval_v_box(chk_x, chk_y)
    dxc = chk_x[:, None] - xb[None, :]
    dyc = chk_y[:, None] - yb[None, :]
    w_harm_chk = (
        (1.0 / (2.0 * np.pi))
        * (dxc * nx[None, :] + dyc * ny[None, :])
        / (dxc * dxc + dyc * dyc)
        * ds_b[None, :]
    ) @ sigma
    u_num = v_collar_chk + v_box_chk + w_harm_chk

    v_collar_ref_chk = evaluate_collar_potential_2d(
        curve,
        chk_x,
        chk_y,
        g_surf,
        delta=delta,
        alpha=alpha,
        n_normal=32,
        n_surface=2 * n_bdy,
    )
    u_exact = (
        v_collar_ref_chk + u_smooth_fn(chk_x, chk_y) + u_harm_fn(chk_x, chk_y)
    )
    err = u_num - u_exact

    return SingularRHSBVPResult(
        domain=curve.name,
        alpha=alpha,
        delta=delta,
        n_normal_nodes=n_normal,
        n_boundary_nodes=n_bdy,
        n_volume_boxes=box_n * box_n,
        box_order=box_order,
        zero_volume_grading=True,
        rel_err_interior=float(np.linalg.norm(err) / np.linalg.norm(u_exact)),
        max_err_interior=float(np.max(np.abs(err))),
        bdy_residual_max=bdy_res,
        solve_ms=solve_ms,
    )


# ---------------------------------------------------------------------------
# Section 6: End-to-end benchmark driver
# ---------------------------------------------------------------------------


def run_composite_ls_benchmarks(
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run all three composite solver and normal-collar benchmark suites.

    Optionally writes the structured benchmark summary JSON to ``output_json``.
    """
    kern_id = verify_iterated_kernel_identities(wavenumber=2.0)

    # Deliverable 1: 2D L-shape closed-loop GMRES vs naive boxcode
    d1_comp = compare_lshape_naive_vs_composite(
        n_per_unit_list=(2, 4), box_order=8
    )

    # Deliverable 2: 3D variable-coefficient Laplace & Helmholtz closed GMRES
    c3 = QuadraticCoeff(c0=1.2, c1=(0.3, -0.25, 0.2), c2=0.45)
    ex_lap3, rhs_lap3, bc_lap3 = make_3d_ball_manufactured_problem(
        c3, wavenumber=0.0
    )
    res_lap3 = solve_ball_3d_composite_ls(
        c3,
        rhs_lap3,
        bc_lap3,
        wavenumber=0.0,
        n_radial=10,
        l_max=8,
        n_theta_bdy=22,
        lift_enabled=True,
        exact_fn=ex_lap3,
    )
    ex_helm3, rhs_helm3, bc_helm3 = make_3d_ball_manufactured_problem(
        c3, wavenumber=2.0
    )
    res_helm3 = solve_ball_3d_composite_ls(
        c3,
        rhs_helm3,
        bc_helm3,
        wavenumber=2.0,
        n_radial=10,
        l_max=8,
        n_theta_bdy=22,
        lift_enabled=True,
        exact_fn=ex_helm3,
    )
    res_cube3 = verify_cube_3d_almansi_green_lift(
        c3, n_face_gl=20, box_order_ref=12
    )

    # Deliverable 3: Variable-curvature 2D & 3D Normal-Collar Scale Collapse + BVP
    ell2 = make_ellipse_2d(1.5, 0.8)
    star2 = make_starfish_2d(0.2, 3)
    bvp_ell2 = solve_singular_rhs_poisson_bvp_2d(
        ell2, delta=0.12, alpha=-0.5, n_normal=16, n_bdy=160, box_n=4, box_order=10
    )
    bvp_star2 = solve_singular_rhs_poisson_bvp_2d(
        star2, delta=0.12, alpha=-0.5, n_normal=16, n_bdy=160, box_n=4, box_order=10
    )

    ell3 = make_ellipsoid_3d((1.0, 1.5, 2.5), n_theta=28, n_phi=56)
    g_ell3 = 1.0 + 0.3 * ell3.points[:, 0] - 0.2 * ell3.points[:, 2] ** 2
    t_ell3 = np.array([[0.15, -0.20, 0.30], [-0.25, 0.35, -0.40]])
    v_ell3_16 = evaluate_collar_potential_3d(
        ell3, t_ell3, g_ell3, delta=0.12, alpha=-0.5, n_normal=16
    )
    v_ell3_32 = evaluate_collar_potential_3d(
        ell3, t_ell3, g_ell3, delta=0.12, alpha=-0.5, n_normal=32
    )
    err_ell3 = float(
        np.linalg.norm(v_ell3_16 - v_ell3_32) / np.linalg.norm(v_ell3_32)
    )

    tor3 = make_wavy_torus_3d(2.0, 0.65, 0.08, n_theta=32, n_phi=64)
    g_tor3 = 1.0 + 0.25 * np.cos(tor3.points[:, 0]) + 0.2 * tor3.points[:, 2]
    t_tor3 = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.05], [-1.95, 0.2, -0.05]])
    v_tor3_16 = evaluate_collar_potential_3d(
        tor3, t_tor3, g_tor3, delta=0.10, alpha=-0.5, n_normal=16
    )
    v_tor3_32 = evaluate_collar_potential_3d(
        tor3, t_tor3, g_tor3, delta=0.10, alpha=-0.5, n_normal=32
    )
    err_tor3 = float(
        np.linalg.norm(v_tor3_16 - v_tor3_32) / np.linalg.norm(v_tor3_32)
    )

    report: dict[str, Any] = {
        "zero_volume_grading": True,
        "kernel_pde_identities": kern_id,
        "deliverable_1_lshape_2d_gmres": d1_comp,
        "deliverable_2_3d_closed_gmres": {
            "ball_3d_laplace": {
                "rel_err_interior": res_lap3.rel_err_interior,
                "max_err_interior": res_lap3.max_err_interior,
                "gmres_iters": res_lap3.gmres_iters,
                "gmres_residual": res_lap3.gmres_residual,
                "n_volume_dofs": res_lap3.n_volume_dofs,
                "n_boundary_dofs": res_lap3.n_boundary_dofs,
                "solve_ms": round(res_lap3.solve_ms, 2),
            },
            "ball_3d_helmholtz_k2": {
                "wavenumber": res_helm3.wavenumber,
                "rel_err_interior": res_helm3.rel_err_interior,
                "max_err_interior": res_helm3.max_err_interior,
                "gmres_iters": res_helm3.gmres_iters,
                "gmres_residual": res_helm3.gmres_residual,
                "n_volume_dofs": res_helm3.n_volume_dofs,
                "n_boundary_dofs": res_helm3.n_boundary_dofs,
                "solve_ms": round(res_helm3.solve_ms, 2),
            },
            "cube_3d_almansi_green_lift": res_cube3,
        },
        "deliverable_3_variable_curvature_collar": {
            "bvp_2d_ellipse": {
                "domain": bvp_ell2.domain,
                "delta": bvp_ell2.delta,
                "n_normal_nodes": bvp_ell2.n_normal_nodes,
                "n_volume_boxes": bvp_ell2.n_volume_boxes,
                "rel_err_interior": bvp_ell2.rel_err_interior,
                "max_err_interior": bvp_ell2.max_err_interior,
                "bdy_residual_max": bvp_ell2.bdy_residual_max,
                "solve_ms": round(bvp_ell2.solve_ms, 2),
            },
            "bvp_2d_starfish": {
                "domain": bvp_star2.domain,
                "delta": bvp_star2.delta,
                "n_normal_nodes": bvp_star2.n_normal_nodes,
                "n_volume_boxes": bvp_star2.n_volume_boxes,
                "rel_err_interior": bvp_star2.rel_err_interior,
                "max_err_interior": bvp_star2.max_err_interior,
                "bdy_residual_max": bvp_star2.bdy_residual_max,
                "solve_ms": round(bvp_star2.solve_ms, 2),
            },
            "collar_3d_ellipsoid_1_1p5_2p5": {
                "max_abs_curvature": ell3.max_abs_curvature,
                "delta": 0.12,
                "n_normal_nodes": 16,
                "n_surface_nodes": len(ell3.points),
                "n_volume_boxes": 0,
                "rel_err_vs_32node_ref": err_ell3,
            },
            "collar_3d_wavy_torus": {
                "max_abs_curvature": tor3.max_abs_curvature,
                "min_gaussian_curvature": float(np.min(tor3.kappa1 * tor3.kappa2)),
                "max_gaussian_curvature": float(np.max(tor3.kappa1 * tor3.kappa2)),
                "delta": 0.10,
                "n_normal_nodes": 16,
                "n_surface_nodes": len(tor3.points),
                "n_volume_boxes": 0,
                "rel_err_vs_32node_ref": err_tor3,
            },
        },
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    return report
