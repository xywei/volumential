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

This module builds the exact orthonormal Legendre basis :math:`Q(\\alpha)` of
shifted-PDE polynomial solutions from the closed-form reverse-Bessel
representation of Dennis et al. (*Optics Letters* 36(22), 4452--4454, 2011;
arXiv:1108.5906) with transverse-parity blocking and extended-precision
right-preconditioned QR orthonormalization, achieving condition number
:math:`\\kappa(Q) = 1.0`, zero silent rank loss across frequency and order,
and exact mode count:

* :math:`2 p + 1` in 2D
  (on :math:`\\mathbb{P}_{2p}(\\xi_x) \\otimes \\mathbb{P}_p(\\xi_y)`), or
  :math:`p + 1` with ``total_degree=True``,
* :math:`(p + 1)^2` in 3D
  (on :math:`\\mathbb{P}_p(\\xi_x) \\otimes \\mathbb{P}_p(\\xi_y)
  \\otimes \\mathbb{P}_p(\\xi_z)`), or
  :math:`(p + 1)(p + 2) / 2` with ``total_degree=True``,

compressing every 3D directional cone from classical :math:`O(p^3)` down to
:math:`O(p^2)` (and 2D from :math:`O(p^2)` down to :math:`O(p)`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.polynomial import chebyshev as cheb, legendre as leg
from scipy.special import hankel1e, k0e


_DEKKER_SPLIT = float((1 << 27) + 1)  # 134217729.0 for IEEE-754 float64
_FAST_COND_LIMIT = 1e2
_DD_COND_LIMIT = 1e4
_FAST_RES_TOL = 1e-13
_DD_RES_TOL = 1e-12


@lru_cache(maxsize=64)
def legendre_diff_matrix_1d(n: int) -> np.ndarray:
    """Return the exact 1D differentiation matrix in the orthonormal Legendre basis.

    Uses the :math:`L^2([-1/2, 1/2])`-orthonormal basis
    :math:`\\phi_k(\\xi) = \\sqrt{2 k + 1}\\, P_k(2 \\xi)` for
    :math:`k = 0, \\dots, n - 1`, where
    :math:`D_{j, k} = 2 \\sqrt{(2 k + 1)(2 j + 1)}` for :math:`j < k` with
    :math:`j + k` odd.

    :arg n: Number of 1D Legendre modes (degree up to ``n - 1``).
    :returns: Strictly upper-triangular ``(n, n)`` ``float64`` matrix ``D``
        such that ``d/dxi phi_k = sum_j D[j, k] phi_j``.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    d_mat = np.zeros((n, n), dtype=np.float64)
    for k in range(1, n):
        for j in range(k - 1, -1, -2):
            d_mat[j, k] = 2.0 * math.sqrt((2 * k + 1) * (2 * j + 1))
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
    *,
    total_degree: bool = False,
) -> np.ndarray:
    """Assemble the explicit shifted-PDE differential operator on the tensor basis.

    Returns :math:`L = D_x^2 + D_y^2 + 2 \\alpha D_y` in 2D and
    :math:`L = D_x^2 + D_y^2 + D_z^2 + 2 \\alpha D_z` in 3D on the tensor
    Legendre carrier matching :func:`build_shifted_pde_basis`.

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg order: Polynomial degree parameter :math:`p \\ge 1`.
    :arg alpha: Dimensionless shift parameter :math:`\\alpha = a H_{\\mathrm{eff}}`.
    :arg total_degree: If ``True``, use the reduced axial carrier
        :math:`\\mathbb{P}_p \\otimes \\mathbb{P}_{\\lfloor p/2 \\rfloor}` (2D)
        or :math:`\\mathbb{P}_p \\otimes \\mathbb{P}_p \\otimes
        \\mathbb{P}_{\\lfloor p/2 \\rfloor}` (3D) containing all total-degree
        :math:`\\le p` shifted-PDE polynomial solutions.
    :returns: Square matrix ``L`` in the orthonormal tensor Legendre basis.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    alpha_c = complex(alpha)
    is_real = abs(alpha_c.imag) == 0.0
    nz = (order // 2 + 1) if total_degree else (order + 1)
    dz = legendre_diff_matrix_1d(nz)
    az = dz @ dz + (2.0 * alpha_c.real if is_real else 2.0 * alpha_c) * dz
    if dim == 2:
        nx = (order + 1) if total_degree else (2 * order + 1)
        dx = legendre_diff_matrix_1d(nx)
        dx2 = dx @ dx
        return np.kron(dx2, np.eye(nz)) + np.kron(np.eye(nx), az)
    nx = order + 1
    d1 = legendre_diff_matrix_1d(nx)
    d2 = d1 @ d1
    eye_n = np.eye(nx)
    eye_z = np.eye(nz)
    return (
        np.kron(np.kron(d2, eye_n), eye_z)
        + np.kron(np.kron(eye_n, d2), eye_z)
        + np.kron(np.kron(eye_n, eye_n), az)
    )


@dataclass(frozen=True)
class ShiftedPDEBasis:
    """Orthonormal shifted-PDE Legendre basis on ``[-1/2, 1/2]^d``.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar order: Polynomial order parameter :math:`p`.
    :ivar alpha: Dimensionless shift :math:`\\alpha = a H_{\\mathrm{eff}}`.
    :ivar tensor_shape: 1D Legendre mode counts per axis:
        ``(2*p + 1, p + 1)`` (2D) or ``(p + 1, p + 1, p + 1)`` (3D) when
        ``total_degree=False``, and ``(p + 1, p // 2 + 1)`` (2D) or
        ``(p + 1, p + 1, p // 2 + 1)`` (3D) when ``total_degree=True``.
    :ivar n_modes: Exact shifted-PDE basis dimension: ``2*p + 1`` (2D) or
        ``(p + 1)**2`` (3D) when ``total_degree=False``; ``p + 1`` (2D) or
        ``(p + 1) * (p + 2) // 2`` (3D) when ``total_degree=True``.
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
    :ivar total_degree: Whether the basis spans shifted-PDE solutions of total
        polynomial degree :math:`\\le p` rather than the full tensor carrier.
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
    total_degree: bool = False


# ---------------------------------------------------------------------------
# Vectorized Double-Double (106-bit / ~32 decimal digits) Linear Algebra
# ---------------------------------------------------------------------------


def _two_sum(
    a: np.ndarray | float,
    b: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Error-free Knuth TwoSum returning ``(s, e)`` with ``s + e == a + b``."""
    s = np.asarray(a + b, dtype=np.float64)
    v = s - a
    e = np.asarray((a - (s - v)) + (b - v), dtype=np.float64)
    return s, e


def _two_prod(
    a: np.ndarray | float,
    b: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Error-free Dekker TwoProd returning ``(p, e)`` with ``p + e == a * b``."""
    pa = _DEKKER_SPLIT * a
    a_hi = pa - (pa - a)
    a_lo = a - a_hi
    pb = _DEKKER_SPLIT * b
    b_hi = pb - (pb - b)
    b_lo = b - b_hi
    p = np.asarray(a * b, dtype=np.float64)
    e = np.asarray(
        ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo,
        dtype=np.float64,
    )
    return p, e


def _dd_add(
    a: tuple[np.ndarray | float, np.ndarray | float],
    b: tuple[np.ndarray | float, np.ndarray | float],
) -> tuple[np.ndarray, np.ndarray]:
    """Add two double-double values ``a`` and ``b``."""
    s, e = _two_sum(a[0], b[0])
    return _two_sum(s, e + (a[1] + b[1]))


def _dd_sub(
    a: tuple[np.ndarray | float, np.ndarray | float],
    b: tuple[np.ndarray | float, np.ndarray | float],
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract double-double ``b`` from ``a``."""
    return _dd_add(a, (-b[0], -b[1]))


def _dd_mul(
    a: tuple[np.ndarray | float, np.ndarray | float],
    b: tuple[np.ndarray | float, np.ndarray | float],
) -> tuple[np.ndarray, np.ndarray]:
    """Multiply two double-double values ``a`` and ``b``."""
    p, e = _two_prod(a[0], b[0])
    return _two_sum(p, e + (a[0] * b[1] + a[1] * b[0]))


def _dd_div_scalar(
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float]:
    """Divide scalar double-double ``a`` by nonzero scalar double-double ``b``."""
    if b[0] == 0.0 or not math.isfinite(b[0]):
        return math.nan, 0.0
    q1 = a[0] / b[0]
    p_h, p_l = _dd_mul((q1, 0.0), b)
    r_h, r_l = _dd_sub(a, (float(p_h), float(p_l)))
    q2 = (float(r_h) + float(r_l)) / b[0]
    s_h, s_l = _two_sum(q1, q2)
    return float(s_h), float(s_l)


def _dd_sqrt_scalar(val: float) -> tuple[float, float]:
    """Compute double-double square root of a non-negative float64 scalar."""
    if val <= 0.0:
        return 0.0, 0.0
    x = math.sqrt(val)
    qh, ql = _dd_div_scalar((val, 0.0), (x, 0.0))
    sh, sl = _dd_add((x, 0.0), (qh, ql))
    return 0.5 * float(sh), 0.5 * float(sl)


def _cdd_sub_scalar(
    z1: tuple[tuple[float, float], tuple[float, float]],
    z2: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Subtract two scalar complex double-double numbers."""
    rh, rl = _dd_sub(z1[0], z2[0])
    ih, il = _dd_sub(z1[1], z2[1])
    return (float(rh), float(rl)), (float(ih), float(il))


def _cdd_mul_scalar(
    z1: tuple[tuple[float, float], tuple[float, float]],
    z2: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Multiply two scalar complex double-double numbers."""
    re_h, re_l = _dd_sub(_dd_mul(z1[0], z2[0]), _dd_mul(z1[1], z2[1]))
    im_h, im_l = _dd_add(_dd_mul(z1[0], z2[1]), _dd_mul(z1[1], z2[0]))
    return (float(re_h), float(re_l)), (float(im_h), float(im_l))


def _cdd_div_scalar(
    z1: tuple[tuple[float, float], tuple[float, float]],
    z2: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Divide two scalar complex double-double numbers with power-of-2 scaling."""
    mag = max(abs(z2[0][0]), abs(z2[1][0]))
    if mag == 0.0 or not math.isfinite(mag):
        return (math.nan, 0.0), (math.nan, 0.0)
    # Power-of-two scaling prevents overflow/underflow of |z2|^2 with 0 round-off
    scale = math.ldexp(1.0, -math.floor(math.log2(mag)))
    z1s = (
        (z1[0][0] * scale, z1[0][1] * scale),
        (z1[1][0] * scale, z1[1][1] * scale),
    )
    z2s = (
        (z2[0][0] * scale, z2[0][1] * scale),
        (z2[1][0] * scale, z2[1][1] * scale),
    )
    den_h, den_l = _dd_add(_dd_mul(z2s[0], z2s[0]), _dd_mul(z2s[1], z2s[1]))
    den = (float(den_h), float(den_l))
    re_h, re_l = _dd_add(_dd_mul(z1s[0], z2s[0]), _dd_mul(z1s[1], z2s[1]))
    im_h, im_l = _dd_sub(_dd_mul(z1s[1], z2s[0]), _dd_mul(z1s[0], z2s[1]))
    return (
        _dd_div_scalar((float(re_h), float(re_l)), den),
        _dd_div_scalar((float(im_h), float(im_l)), den),
    )


@lru_cache(maxsize=64)
def _dd_legendre_diff_matrices(
    n: int,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return exact double-double 1D Legendre ``(D, D^2)`` matrices."""
    d1_h = np.zeros((n, n), dtype=np.float64)
    d1_l = np.zeros((n, n), dtype=np.float64)
    d2_h = np.zeros((n, n), dtype=np.float64)
    d2_l = np.zeros((n, n), dtype=np.float64)
    for k in range(1, n):
        for j in range(k - 1, -1, -2):
            sh, sl = _dd_sqrt_scalar(float((2 * k + 1) * (2 * j + 1)))
            d1_h[j, k] = 2.0 * sh
            d1_l[j, k] = 2.0 * sl
        for j in range(k - 2, -1, -2):
            sh, sl = _dd_sqrt_scalar(float((2 * k + 1) * (2 * j + 1)))
            fac = float(2 * (k - j) * (k + j + 1))
            ph, pl = _dd_mul((fac, 0.0), (sh, sl))
            d2_h[j, k] = float(ph)
            d2_l[j, k] = float(pl)
    for arr in (d1_h, d1_l, d2_h, d2_l):
        arr.setflags(write=False)
    return (d1_h, d1_l), (d2_h, d2_l)


def _dd_solve_upper_tri_real(
    u_h: np.ndarray,
    u_l: np.ndarray,
    b_h: np.ndarray,
    b_l: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve upper-triangular ``U x = b`` in real double-double precision."""
    n = u_h.shape[0]
    x_h = np.zeros(n, dtype=np.float64)
    x_l = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        rh, rl = float(b_h[i]), float(b_l[i])
        for j in range(i + 1, n):
            ph, pl = _dd_mul((float(u_h[i, j]), float(u_l[i, j])), (x_h[j], x_l[j]))
            dh, dl = _dd_sub((rh, rl), (float(ph), float(pl)))
            rh, rl = float(dh), float(dl)
        val_h, val_l = _dd_div_scalar((rh, rl), (float(u_h[i, i]), float(u_l[i, i])))
        x_h[i] = val_h
        x_l[i] = val_l
    return x_h, x_l


def _cdd_solve_upper_tri(
    u_rh: np.ndarray,
    u_rl: np.ndarray,
    u_ih: np.ndarray,
    u_il: np.ndarray,
    b_rh: np.ndarray,
    b_rl: np.ndarray,
    b_ih: np.ndarray,
    b_il: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve upper-triangular ``U x = b`` in complex double-double precision."""
    n = u_rh.shape[0]
    x_rh = np.zeros(n, dtype=np.float64)
    x_rl = np.zeros(n, dtype=np.float64)
    x_ih = np.zeros(n, dtype=np.float64)
    x_il = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        rhs = (
            (float(b_rh[i]), float(b_rl[i])),
            (float(b_ih[i]), float(b_il[i])),
        )
        for j in range(i + 1, n):
            uij = (
                (float(u_rh[i, j]), float(u_rl[i, j])),
                (float(u_ih[i, j]), float(u_il[i, j])),
            )
            xj = ((x_rh[j], x_rl[j]), (x_ih[j], x_il[j]))
            rhs = _cdd_sub_scalar(rhs, _cdd_mul_scalar(uij, xj))
        uii = (
            (float(u_rh[i, i]), float(u_rl[i, i])),
            (float(u_ih[i, i]), float(u_il[i, i])),
        )
        val = _cdd_div_scalar(rhs, uii)
        x_rh[i], x_rl[i] = val[0]
        x_ih[i], x_il[i] = val[1]
    return x_rh, x_rl, x_ih, x_il


def _dd_matmul_f64_right(
    a_h: np.ndarray,
    a_l: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute double-double product ``(a_h + a_l) @ b`` for exact float64 ``b``."""
    n_rows, k_dim = a_h.shape
    n_cols = b.shape[1]
    # Pre-split a_h and b once outside the inner k-loop for Dekker TwoProd.
    pa = _DEKKER_SPLIT * a_h
    ah_hi = pa - (pa - a_h)
    ah_lo = a_h - ah_hi
    pb = _DEKKER_SPLIT * b
    b_hi = pb - (pb - b)
    b_lo = b - b_hi

    c_h = np.zeros((n_rows, n_cols), dtype=np.float64)
    c_l = np.zeros((n_rows, n_cols), dtype=np.float64)
    for k in range(k_dim):
        ak_h = a_h[:, k : k + 1]
        ak_l = a_l[:, k : k + 1]
        ak_hi = ah_hi[:, k : k + 1]
        ak_lo = ah_lo[:, k : k + 1]
        bk = b[k : k + 1, :]
        bk_hi = b_hi[k : k + 1, :]
        bk_lo = b_lo[k : k + 1, :]
        p = ak_h * bk
        e = ((ak_hi * bk_hi - p) + ak_hi * bk_lo + ak_lo * bk_hi) + ak_lo * bk_lo
        ph, pl = _two_sum(p, e + ak_l * bk)
        c_h, c_l = _dd_add((c_h, c_l), (ph, pl))
    return c_h, c_l


def _power2_col_scales(mags: np.ndarray) -> np.ndarray:
    """Return exact power-of-two column normalization scales (zero round-off)."""
    finite = np.where(np.isfinite(mags), mags, 1.0)
    safe = np.maximum(finite, 1e-300)
    exps = np.floor(np.log2(safe)).astype(np.int32)
    return np.ldexp(1.0, -exps)


def _dd_right_precond_qr_real(
    v_h: np.ndarray,
    v_l: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Orthonormalize real double-double ``V`` via right-preconditioned QR.

    Multiplies ``V <- V @ T`` in double-double precision using the right
    singular vectors of ``R`` from ``qr(V_hi)`` until ``cond(V_hi) < 10``.
    Because right-multiplication by any invertible matrix preserves the exact
    column space, this eliminates ill-conditioning of up to ``~1e28`` without
    ever dropping modes.
    """
    if not (np.all(np.isfinite(v_h)) and np.all(np.isfinite(v_l))):
        return np.zeros_like(v_h), math.inf
    scales = _power2_col_scales(np.max(np.abs(v_h), axis=0))
    v_h = v_h * scales[None, :]
    v_l = v_l * scales[None, :]
    cond_r = math.inf
    q_mat = np.empty_like(v_h)
    for _ in range(4):
        if not (np.all(np.isfinite(v_h)) and np.all(np.isfinite(v_l))):
            return np.zeros_like(v_h), math.inf
        q_mat, r_mat = np.linalg.qr(v_h, mode="reduced")
        _, s_vals, vt = np.linalg.svd(r_mat, full_matrices=False)
        cond_r = float(s_vals[0] / max(float(s_vals[-1]), 1e-300))
        if cond_r < 10.0:
            return np.ascontiguousarray(q_mat), cond_r
        inv_s = 1.0 / np.maximum(s_vals, 1e-13 * float(s_vals[0]))
        t_mat = vt.T * inv_s[None, :]
        t_mat = np.ascontiguousarray(
            t_mat * _power2_col_scales(np.max(np.abs(t_mat), axis=0))[None, :]
        )
        v_h, v_l = _dd_matmul_f64_right(v_h, v_l, t_mat)
        scales = _power2_col_scales(np.max(np.abs(v_h), axis=0))
        v_h = v_h * scales[None, :]
        v_l = v_l * scales[None, :]
    if not (np.all(np.isfinite(v_h)) and np.all(np.isfinite(v_l))):
        return np.zeros_like(v_h), math.inf
    q_mat, r_mat = np.linalg.qr(v_h, mode="reduced")
    s_vals = np.linalg.svd(r_mat, compute_uv=False)
    cond_r = float(s_vals[0] / max(float(s_vals[-1]), 1e-300))
    return np.ascontiguousarray(q_mat), cond_r


def _dd_right_precond_qr_complex(
    v_rh: np.ndarray,
    v_rl: np.ndarray,
    v_ih: np.ndarray,
    v_il: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Orthonormalize complex double-double ``V`` via right-preconditioned QR."""
    if not (
        np.all(np.isfinite(v_rh))
        and np.all(np.isfinite(v_rl))
        and np.all(np.isfinite(v_ih))
        and np.all(np.isfinite(v_il))
    ):
        return np.zeros(v_rh.shape, dtype=np.complex128), math.inf
    col_max = np.maximum(np.max(np.abs(v_rh), axis=0), np.max(np.abs(v_ih), axis=0))
    scales = _power2_col_scales(col_max)
    v_rh = v_rh * scales[None, :]
    v_rl = v_rl * scales[None, :]
    v_ih = v_ih * scales[None, :]
    v_il = v_il * scales[None, :]
    cond_r = math.inf
    q_mat = np.empty(v_rh.shape, dtype=np.complex128)
    for _ in range(4):
        if not (
            np.all(np.isfinite(v_rh))
            and np.all(np.isfinite(v_rl))
            and np.all(np.isfinite(v_ih))
            and np.all(np.isfinite(v_il))
        ):
            return np.zeros(v_rh.shape, dtype=np.complex128), math.inf
        v_c = v_rh + 1j * v_ih
        q_mat, r_mat = np.linalg.qr(v_c, mode="reduced")
        _, s_vals, vh = np.linalg.svd(r_mat, full_matrices=False)
        cond_r = float(s_vals[0] / max(float(s_vals[-1]), 1e-300))
        if cond_r < 10.0:
            return np.ascontiguousarray(q_mat), cond_r
        inv_s = 1.0 / np.maximum(s_vals, 1e-13 * float(s_vals[0]))
        t_mat = vh.conj().T * inv_s[None, :]
        t_max = np.maximum(
            np.max(np.abs(t_mat.real), axis=0), np.max(np.abs(t_mat.imag), axis=0)
        )
        t_mat = t_mat * _power2_col_scales(t_max)[None, :]
        t_re = np.ascontiguousarray(t_mat.real)
        t_im = np.ascontiguousarray(t_mat.imag)
        rr_h, rr_l = _dd_matmul_f64_right(v_rh, v_rl, t_re)
        ii_h, ii_l = _dd_matmul_f64_right(v_ih, v_il, t_im)
        ri_h, ri_l = _dd_matmul_f64_right(v_rh, v_rl, t_im)
        ir_h, ir_l = _dd_matmul_f64_right(v_ih, v_il, t_re)
        v_rh, v_rl = _dd_sub((rr_h, rr_l), (ii_h, ii_l))
        v_ih, v_il = _dd_add((ri_h, ri_l), (ir_h, ir_l))
        col_max = np.maximum(
            np.max(np.abs(v_rh), axis=0), np.max(np.abs(v_ih), axis=0)
        )
        scales = _power2_col_scales(col_max)
        v_rh = v_rh * scales[None, :]
        v_rl = v_rl * scales[None, :]
        v_ih = v_ih * scales[None, :]
        v_il = v_il * scales[None, :]
    if not (
        np.all(np.isfinite(v_rh))
        and np.all(np.isfinite(v_rl))
        and np.all(np.isfinite(v_ih))
        and np.all(np.isfinite(v_il))
    ):
        return np.zeros(v_rh.shape, dtype=np.complex128), math.inf
    q_mat, r_mat = np.linalg.qr(v_rh + 1j * v_ih, mode="reduced")
    s_vals = np.linalg.svd(r_mat, compute_uv=False)
    cond_r = float(s_vals[0] / max(float(s_vals[-1]), 1e-300))
    return np.ascontiguousarray(q_mat), cond_r


# ---------------------------------------------------------------------------
# Closed-Form Shifted-PDE Polynomial Builders (Dennis et al., 2011)
# ---------------------------------------------------------------------------


def _build_axial_polys_f64(
    az: np.ndarray,
    max_m: int,
    dtype: np.dtype,
) -> np.ndarray:
    """Build exact Dennis et al. reverse-Bessel axial polynomials ``q_m(z)``.

    Solves ``(d^2/dz^2 + 2 alpha d/dz) q_m = -q_{m-1}`` with ``q_0 = 1`` and
    zero mean (``<phi_0, q_m> = 0`` for ``m >= 1``) in the orthonormal Legendre
    basis on ``[-1/2, 1/2]``. Up to additive constants (which lie in
    ``ker(A_z)``), ``q_m(z)`` equals the reverse-Bessel polynomial
    ``(-1)^m z / (m! (2 alpha)^m (-alpha)^(m-1)) theta_{m-1}(-alpha z)``.
    """
    nz = az.shape[0]
    q_z = np.zeros((nz, max_m + 1), dtype=dtype)
    q_z[0, 0] = 1.0
    if max_m == 0 or nz <= 1:
        return q_z
    bz = az[: nz - 1, 1:]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for m in range(1, max_m + 1):
            q_z[1:, m] = np.linalg.solve(bz, -q_z[: nz - 1, m - 1])
            if not np.all(np.isfinite(q_z[:, m])):
                q_z[:, m:] = np.nan
                break
    return q_z


@lru_cache(maxsize=64)
def _build_axial_polys_dd_real(
    nz: int,
    max_m: int,
    alpha_real: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build real double-double axial reverse-Bessel polynomials ``q_m(z)``."""
    q_h = np.zeros((nz, max_m + 1), dtype=np.float64)
    q_l = np.zeros((nz, max_m + 1), dtype=np.float64)
    q_h[0, 0] = 1.0
    if max_m == 0 or nz <= 1:
        q_h.setflags(write=False)
        q_l.setflags(write=False)
        return q_h, q_l
    (d1_h, d1_l), (d2_h, d2_l) = _dd_legendre_diff_matrices(nz)
    az_h, az_l = _dd_add(
        (d2_h, d2_l), _dd_mul((2.0 * alpha_real, 0.0), (d1_h, d1_l))
    )
    bz_h = az_h[: nz - 1, 1:]
    bz_l = az_l[: nz - 1, 1:]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for m in range(1, max_m + 1):
            sh, sl = _dd_solve_upper_tri_real(
                bz_h, bz_l, -q_h[: nz - 1, m - 1], -q_l[: nz - 1, m - 1]
            )
            q_h[1:, m] = sh
            q_l[1:, m] = sl
            if not (np.all(np.isfinite(sh)) and np.all(np.isfinite(sl))):
                q_h[:, m:] = np.nan
                q_l[:, m:] = np.nan
                break
    q_h.setflags(write=False)
    q_l.setflags(write=False)
    return q_h, q_l


@lru_cache(maxsize=64)
def _build_axial_polys_dd_complex(
    nz: int,
    max_m: int,
    alpha_c: complex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build complex double-double axial reverse-Bessel polynomials ``q_m(z)``."""
    q_rh = np.zeros((nz, max_m + 1), dtype=np.float64)
    q_rl = np.zeros((nz, max_m + 1), dtype=np.float64)
    q_ih = np.zeros((nz, max_m + 1), dtype=np.float64)
    q_il = np.zeros((nz, max_m + 1), dtype=np.float64)
    q_rh[0, 0] = 1.0
    if max_m == 0 or nz <= 1:
        for arr in (q_rh, q_rl, q_ih, q_il):
            arr.setflags(write=False)
        return q_rh, q_rl, q_ih, q_il
    (d1_h, d1_l), (d2_h, d2_l) = _dd_legendre_diff_matrices(nz)
    az_rh, az_rl = _dd_add(
        (d2_h, d2_l), _dd_mul((2.0 * alpha_c.real, 0.0), (d1_h, d1_l))
    )
    az_ih, az_il = _dd_mul((2.0 * alpha_c.imag, 0.0), (d1_h, d1_l))
    bz_rh, bz_rl = az_rh[: nz - 1, 1:], az_rl[: nz - 1, 1:]
    bz_ih, bz_il = az_ih[: nz - 1, 1:], az_il[: nz - 1, 1:]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for m in range(1, max_m + 1):
            srh, srl, sih, sil = _cdd_solve_upper_tri(
                bz_rh,
                bz_rl,
                bz_ih,
                bz_il,
                -q_rh[: nz - 1, m - 1],
                -q_rl[: nz - 1, m - 1],
                -q_ih[: nz - 1, m - 1],
                -q_il[: nz - 1, m - 1],
            )
            q_rh[1:, m] = srh
            q_rl[1:, m] = srl
            q_ih[1:, m] = sih
            q_il[1:, m] = sil
            if not (
                np.all(np.isfinite(srh))
                and np.all(np.isfinite(srl))
                and np.all(np.isfinite(sih))
                and np.all(np.isfinite(sil))
            ):
                q_rh[:, m:] = np.nan
                q_rl[:, m:] = np.nan
                q_ih[:, m:] = np.nan
                q_il[:, m:] = np.nan
                break
    for arr in (q_rh, q_rl, q_ih, q_il):
        arr.setflags(write=False)
    return q_rh, q_rl, q_ih, q_il


def _block_residual_sq_2d(
    dp: np.ndarray,
    az: np.ndarray,
    q_blk: np.ndarray,
) -> tuple[float, float]:
    """Compute exact ``(||L_blk Q_blk||_F^2, ||L_blk||_F^2)`` matrix-free in 2D."""
    m = dp.shape[0]
    nz = az.shape[0]
    q3 = q_blk.reshape(m, nz, -1)
    lq = np.einsum("ab,bks->aks", dp, q3) + np.einsum("kc,acs->aks", az, q3)
    res_sq = float(np.sum(np.abs(lq) ** 2))
    # dp and az are strictly upper-triangular -> disjoint Kronecker supports!
    norm_l_sq = float(nz * np.sum(np.abs(dp) ** 2) + m * np.sum(np.abs(az) ** 2))
    return res_sq, norm_l_sq


def _block_residual_sq_3d(
    dx2_blk: np.ndarray,
    dy2_blk: np.ndarray,
    az: np.ndarray,
    q_blk: np.ndarray,
) -> tuple[float, float]:
    """Compute exact ``(||L_blk Q_blk||_F^2, ||L_blk||_F^2)`` matrix-free in 3D."""
    mx = dx2_blk.shape[0]
    my = dy2_blk.shape[0]
    nz = az.shape[0]
    q4 = q_blk.reshape(mx, my, nz, -1)
    lq = (
        np.einsum("ia,ajks->ijks", dx2_blk, q4)
        + np.einsum("jb,ibks->ijks", dy2_blk, q4)
        + np.einsum("kc,ijcs->ijks", az, q4)
    )
    res_sq = float(np.sum(np.abs(lq) ** 2))
    # dx2, dy2, az are all strictly upper-triangular -> pairwise disjoint supports!
    norm_l_sq = float(
        my * nz * np.sum(np.abs(dx2_blk) ** 2)
        + mx * nz * np.sum(np.abs(dy2_blk) ** 2)
        + mx * my * np.sum(np.abs(az) ** 2)
    )
    return res_sq, norm_l_sq


def _solve_2d_block_x_int_dd(
    dp_h: np.ndarray,
    dp_l: np.ndarray,
    nz: int,
    alpha_c: complex,
    is_real: bool,
) -> tuple[np.ndarray, float]:
    """Build 2D parity block via exact closed-form ``(-A_z)^j`` x-integration.

    Avoids all division by ``alpha``, remaining well-conditioned down to
    ``|alpha| -> 0`` in double-double precision.
    """
    m_blk = dp_h.shape[0]
    # Build X[:, j] solving dp[:-1, 1:] @ X[1:, j] = X[:-1, j - 1] with X[:, 0] = e_0
    x_h = np.zeros((m_blk, m_blk), dtype=np.float64)
    x_l = np.zeros((m_blk, m_blk), dtype=np.float64)
    x_h[0, 0] = 1.0
    if m_blk > 1:
        u_h = dp_h[:-1, 1:]
        u_l = dp_l[:-1, 1:]
        for j in range(1, m_blk):
            sh, sl = _dd_solve_upper_tri_real(
                u_h, u_l, x_h[:-1, j - 1], x_l[:-1, j - 1]
            )
            x_h[1:, j] = sh
            x_l[1:, j] = sl

    (dz1_h, dz1_l), (dz2_h, dz2_l) = _dd_legendre_diff_matrices(nz)
    if is_real:
        az_h, az_l = _dd_add(
            (dz2_h, dz2_l), _dd_mul((2.0 * alpha_c.real, 0.0), (dz1_h, dz1_l))
        )
        maz_h, maz_l = -az_h, -az_l
        v_h = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
        v_l = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
        # p_mat = (-A_z)^j[:, :m_blk], shape (nz, m_blk)
        p_h = np.eye(nz, m_blk, dtype=np.float64)
        p_l = np.zeros((nz, m_blk), dtype=np.float64)
        for j in range(m_blk):
            if not np.any(p_h):
                break
            th, tl = _dd_mul(
                (x_h[:, j][:, None, None], x_l[:, j][:, None, None]),
                (p_h[None, :, :], p_l[None, :, :]),
            )
            v_h, v_l = _dd_add((v_h, v_l), (th, tl))
            if j + 1 < m_blk:
                nh = np.zeros_like(p_h)
                nl = np.zeros_like(p_l)
                for k in range(1, nz):
                    ph, pl = _dd_mul(
                        (maz_h[:k, k][:, None], maz_l[:k, k][:, None]),
                        (p_h[k : k + 1, :], p_l[k : k + 1, :]),
                    )
                    nh[:k], nl[:k] = _dd_add((nh[:k], nl[:k]), (ph, pl))
                p_h, p_l = nh, nl
        return _dd_right_precond_qr_real(
            v_h.reshape(m_blk * nz, m_blk), v_l.reshape(m_blk * nz, m_blk)
        )

    az_rh, az_rl = _dd_add(
        (dz2_h, dz2_l), _dd_mul((2.0 * alpha_c.real, 0.0), (dz1_h, dz1_l))
    )
    az_ih, az_il = _dd_mul((2.0 * alpha_c.imag, 0.0), (dz1_h, dz1_l))
    m_rh, m_rl, m_ih, m_il = -az_rh, -az_rl, -az_ih, -az_il
    v_rh = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
    v_rl = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
    v_ih = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
    v_il = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
    p_rh = np.eye(nz, m_blk, dtype=np.float64)
    p_rl = np.zeros((nz, m_blk), dtype=np.float64)
    p_ih = np.zeros((nz, m_blk), dtype=np.float64)
    p_il = np.zeros((nz, m_blk), dtype=np.float64)
    for j in range(m_blk):
        if not (np.any(p_rh) or np.any(p_ih)):
            break
        tr = _dd_mul(
            (x_h[:, j][:, None, None], x_l[:, j][:, None, None]),
            (p_rh[None, :, :], p_rl[None, :, :]),
        )
        ti = _dd_mul(
            (x_h[:, j][:, None, None], x_l[:, j][:, None, None]),
            (p_ih[None, :, :], p_il[None, :, :]),
        )
        v_rh, v_rl = _dd_add((v_rh, v_rl), tr)
        v_ih, v_il = _dd_add((v_ih, v_il), ti)
        if j + 1 < m_blk:
            nrh = np.zeros_like(p_rh)
            nrl = np.zeros_like(p_rl)
            nih = np.zeros_like(p_ih)
            nil = np.zeros_like(p_il)
            for k in range(1, nz):
                rr_h, rr_l = _dd_mul(
                    (m_rh[:k, k][:, None], m_rl[:k, k][:, None]),
                    (p_rh[k : k + 1, :], p_rl[k : k + 1, :]),
                )
                ii_h, ii_l = _dd_mul(
                    (m_ih[:k, k][:, None], m_il[:k, k][:, None]),
                    (p_ih[k : k + 1, :], p_il[k : k + 1, :]),
                )
                ri_h, ri_l = _dd_mul(
                    (m_rh[:k, k][:, None], m_rl[:k, k][:, None]),
                    (p_ih[k : k + 1, :], p_il[k : k + 1, :]),
                )
                ir_h, ir_l = _dd_mul(
                    (m_ih[:k, k][:, None], m_il[:k, k][:, None]),
                    (p_rh[k : k + 1, :], p_rl[k : k + 1, :]),
                )
                dr = _dd_sub((rr_h, rr_l), (ii_h, ii_l))
                di = _dd_add((ri_h, ri_l), (ir_h, ir_l))
                nrh[:k], nrl[:k] = _dd_add((nrh[:k], nrl[:k]), dr)
                nih[:k], nil[:k] = _dd_add((nih[:k], nil[:k]), di)
            p_rh, p_rl, p_ih, p_il = nrh, nrl, nih, nil
    return _dd_right_precond_qr_complex(
        v_rh.reshape(m_blk * nz, m_blk),
        v_rl.reshape(m_blk * nz, m_blk),
        v_ih.reshape(m_blk * nz, m_blk),
        v_il.reshape(m_blk * nz, m_blk),
    )


def _solve_2d_parity_block(
    dp: np.ndarray,
    dp_dd: tuple[np.ndarray, np.ndarray],
    az: np.ndarray,
    q_z_f64: np.ndarray,
    alpha_c: complex,
    is_real: bool,
    dtype: np.dtype,
) -> tuple[np.ndarray, float, float]:
    """Compute orthonormal shifted-PDE basis for one 2D transverse-parity block."""
    m_blk = dp.shape[0]
    nz = az.shape[0]
    max_m = m_blk - 1

    # Fast float64/complex128 closed-form Dennis et al. reverse-Bessel QR path:
    # accept ONLY if well-conditioned (cond_r <= 1e2) and residual < 1e-13,
    # guaranteeing >= 14 digits of span accuracy with zero rank loss.
    if np.all(np.isfinite(q_z_f64)):
        v_tensor = np.zeros((m_blk, nz, m_blk), dtype=dtype)
        dp_pow = np.eye(m_blk, dtype=np.float64)
        for m in range(max_m + 1):
            if not np.any(dp_pow):
                break
            v_tensor += dp_pow[:, None, :] * q_z_f64[None, :, m][:, :, None]
            if m < max_m:
                dp_pow = dp @ dp_pow
        v_mat = v_tensor.reshape(m_blk * nz, m_blk)
        if np.all(np.isfinite(v_mat)):
            col_max = np.max(np.abs(v_mat), axis=0)
            v_scaled = v_mat / np.where(col_max > 0.0, col_max, 1.0)[None, :]
            q_blk, r_mat = np.linalg.qr(v_scaled, mode="reduced")
            s_r = np.linalg.svd(r_mat, compute_uv=False)
            cond_r = float(s_r[0] / max(float(s_r[-1]), 1e-300))
            res_sq, norm_l_sq = _block_residual_sq_2d(dp, az, q_blk)
            if cond_r <= _FAST_COND_LIMIT and (
                norm_l_sq == 0.0 or res_sq <= (_FAST_RES_TOL**2) * norm_l_sq
            ):
                return np.ascontiguousarray(q_blk), res_sq, norm_l_sq

    # Extended-precision (106-bit double-double) closed-form path:
    # For very small |alpha|, use the dual (-A_z)^j x-integration closed form
    # (zero division by alpha). Otherwise use Dennis reverse-Bessel in dd.
    dp_h, dp_l = dp_dd
    if abs(alpha_c) < 1.5:
        q_blk, cond_dd = _solve_2d_block_x_int_dd(dp_h, dp_l, nz, alpha_c, is_real)
    else:
        max_m_all = q_z_f64.shape[1] - 1
        pow_h = np.eye(m_blk, dtype=np.float64)
        pow_l = np.zeros((m_blk, m_blk), dtype=np.float64)
        if is_real:
            qz_h, qz_l = _build_axial_polys_dd_real(nz, max_m_all, alpha_c.real)
            v_h = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
            v_l = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
            for m in range(max_m + 1):
                if not np.any(pow_h):
                    break
                th, tl = _dd_mul(
                    (pow_h[:, None, :], pow_l[:, None, :]),
                    (qz_h[None, :, m][:, :, None], qz_l[None, :, m][:, :, None]),
                )
                v_h, v_l = _dd_add((v_h, v_l), (th, tl))
                if m < max_m:
                    nh = np.zeros_like(pow_h)
                    nl = np.zeros_like(pow_l)
                    for k in range(1, m_blk):
                        ph, pl = _dd_mul(
                            (dp_h[:k, k][:, None], dp_l[:k, k][:, None]),
                            (pow_h[k : k + 1, :], pow_l[k : k + 1, :]),
                        )
                        nh[:k], nl[:k] = _dd_add((nh[:k], nl[:k]), (ph, pl))
                    pow_h, pow_l = nh, nl
            q_blk, cond_dd = _dd_right_precond_qr_real(
                v_h.reshape(m_blk * nz, m_blk), v_l.reshape(m_blk * nz, m_blk)
            )
        else:
            qz_rh, qz_rl, qz_ih, qz_il = _build_axial_polys_dd_complex(
                nz, max_m_all, alpha_c
            )
            v_rh = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
            v_rl = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
            v_ih = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
            v_il = np.zeros((m_blk, nz, m_blk), dtype=np.float64)
            for m in range(max_m + 1):
                if not np.any(pow_h):
                    break
                tr = _dd_mul(
                    (pow_h[:, None, :], pow_l[:, None, :]),
                    (qz_rh[None, :, m][:, :, None], qz_rl[None, :, m][:, :, None]),
                )
                ti = _dd_mul(
                    (pow_h[:, None, :], pow_l[:, None, :]),
                    (qz_ih[None, :, m][:, :, None], qz_il[None, :, m][:, :, None]),
                )
                v_rh, v_rl = _dd_add((v_rh, v_rl), tr)
                v_ih, v_il = _dd_add((v_ih, v_il), ti)
                if m < max_m:
                    nh = np.zeros_like(pow_h)
                    nl = np.zeros_like(pow_l)
                    for k in range(1, m_blk):
                        ph, pl = _dd_mul(
                            (dp_h[:k, k][:, None], dp_l[:k, k][:, None]),
                            (pow_h[k : k + 1, :], pow_l[k : k + 1, :]),
                        )
                        nh[:k], nl[:k] = _dd_add((nh[:k], nl[:k]), (ph, pl))
                    pow_h, pow_l = nh, nl
            q_blk, cond_dd = _dd_right_precond_qr_complex(
                v_rh.reshape(m_blk * nz, m_blk),
                v_rl.reshape(m_blk * nz, m_blk),
                v_ih.reshape(m_blk * nz, m_blk),
                v_il.reshape(m_blk * nz, m_blk),
            )

    res_sq, norm_l_sq = _block_residual_sq_2d(dp, az, q_blk)
    if cond_dd > _DD_COND_LIMIT or (
        norm_l_sq > 0.0 and res_sq > (_DD_RES_TOL**2) * norm_l_sq
    ):
        raise ValueError(
            f"Shifted-PDE basis construction exceeded 106-bit conditioning "
            f"(dim=2, alpha={alpha_c!r}, cond={cond_dd:.2e}); use "
            f"build_isotropic_pde_basis at very small |alpha| or lower order."
        )
    return np.ascontiguousarray(q_blk), res_sq, norm_l_sq


def _solve_3d_parity_block(
    dx2_blk: np.ndarray,
    dy2_blk: np.ndarray,
    dx2_dd: tuple[np.ndarray, np.ndarray],
    dy2_dd: tuple[np.ndarray, np.ndarray],
    sel: np.ndarray,
    az: np.ndarray,
    q_z_f64: np.ndarray,
    max_m: int,
    alpha_c: complex,
    is_real: bool,
    dtype: np.dtype,
) -> tuple[np.ndarray, float, float]:
    """Compute orthonormal shifted-PDE basis for one 3D transverse-parity block."""
    mx = dx2_blk.shape[0]
    my = dy2_blk.shape[0]
    nz = az.shape[0]
    n_trans = mx * my
    m_blk = len(sel)

    # Fast float64/complex128 closed-form Dennis et al. reverse-Bessel QR path:
    if np.all(np.isfinite(q_z_f64)):
        v_tensor = np.zeros((n_trans, nz, m_blk), dtype=dtype)
        pow_f = np.eye(n_trans, dtype=np.float64)[:, sel]
        for m in range(max_m + 1):
            if not np.any(pow_f):
                break
            v_tensor += pow_f[:, None, :] * q_z_f64[None, :, m][:, :, None]
            if m < max_m:
                p3 = pow_f.reshape(mx, my, m_blk)
                p3_next = np.einsum("ia,ajs->ijs", dx2_blk, p3) + np.einsum(
                    "jb,ibs->ijs", dy2_blk, p3
                )
                pow_f = p3_next.reshape(n_trans, m_blk)
        v_mat = v_tensor.reshape(n_trans * nz, m_blk)
        if np.all(np.isfinite(v_mat)):
            col_max = np.max(np.abs(v_mat), axis=0)
            v_scaled = v_mat / np.where(col_max > 0.0, col_max, 1.0)[None, :]
            q_blk, r_mat = np.linalg.qr(v_scaled, mode="reduced")
            s_r = np.linalg.svd(r_mat, compute_uv=False)
            cond_r = float(s_r[0] / max(float(s_r[-1]), 1e-300))
            res_sq, norm_l_sq = _block_residual_sq_3d(dx2_blk, dy2_blk, az, q_blk)
            if cond_r <= _FAST_COND_LIMIT and (
                norm_l_sq == 0.0 or res_sq <= (_FAST_RES_TOL**2) * norm_l_sq
            ):
                return np.ascontiguousarray(q_blk), res_sq, norm_l_sq

    # Extended-precision (106-bit double-double) closed-form Dennis et al. path:
    dx2_h, dx2_l = dx2_dd
    dy2_h, dy2_l = dy2_dd
    pow_h = np.eye(n_trans, dtype=np.float64)[:, sel]
    pow_l = np.zeros((n_trans, m_blk), dtype=np.float64)
    if is_real:
        qz_h, qz_l = _build_axial_polys_dd_real(nz, max_m, alpha_c.real)
        if not (np.all(np.isfinite(qz_h)) and np.all(np.isfinite(qz_l))):
            raise ValueError(
                f"Shifted-PDE basis construction exceeded 106-bit conditioning "
                f"(dim=3, alpha={alpha_c!r}); use build_isotropic_pde_basis "
                f"at very small |alpha| or lower order."
            )
        v_h = np.zeros((n_trans, nz, m_blk), dtype=np.float64)
        v_l = np.zeros((n_trans, nz, m_blk), dtype=np.float64)
        for m in range(max_m + 1):
            if not np.any(pow_h):
                break
            th, tl = _dd_mul(
                (pow_h[:, None, :], pow_l[:, None, :]),
                (qz_h[None, :, m][:, :, None], qz_l[None, :, m][:, :, None]),
            )
            v_h, v_l = _dd_add((v_h, v_l), (th, tl))
            if m < max_m:
                p3_h = pow_h.reshape(mx, my, m_blk)
                p3_l = pow_l.reshape(mx, my, m_blk)
                nh = np.zeros_like(p3_h)
                nl = np.zeros_like(p3_l)
                for k in range(1, mx):
                    ph, pl = _dd_mul(
                        (dx2_h[:k, k][:, None, None], dx2_l[:k, k][:, None, None]),
                        (p3_h[k : k + 1, :, :], p3_l[k : k + 1, :, :]),
                    )
                    nh[:k], nl[:k] = _dd_add((nh[:k], nl[:k]), (ph, pl))
                for k in range(1, my):
                    ph, pl = _dd_mul(
                        (dy2_h[:k, k][None, :, None], dy2_l[:k, k][None, :, None]),
                        (p3_h[:, k : k + 1, :], p3_l[:, k : k + 1, :]),
                    )
                    nh[:, :k], nl[:, :k] = _dd_add((nh[:, :k], nl[:, :k]), (ph, pl))
                pow_h = nh.reshape(n_trans, m_blk)
                pow_l = nl.reshape(n_trans, m_blk)
        q_blk, cond_dd = _dd_right_precond_qr_real(
            v_h.reshape(n_trans * nz, m_blk), v_l.reshape(n_trans * nz, m_blk)
        )
    else:
        qz_rh, qz_rl, qz_ih, qz_il = _build_axial_polys_dd_complex(
            nz, max_m, alpha_c
        )
        if not (
            np.all(np.isfinite(qz_rh))
            and np.all(np.isfinite(qz_rl))
            and np.all(np.isfinite(qz_ih))
            and np.all(np.isfinite(qz_il))
        ):
            raise ValueError(
                f"Shifted-PDE basis construction exceeded 106-bit conditioning "
                f"(dim=3, alpha={alpha_c!r}); use build_isotropic_pde_basis "
                f"at very small |alpha| or lower order."
            )
        v_rh = np.zeros((n_trans, nz, m_blk), dtype=np.float64)
        v_rl = np.zeros((n_trans, nz, m_blk), dtype=np.float64)
        v_ih = np.zeros((n_trans, nz, m_blk), dtype=np.float64)
        v_il = np.zeros((n_trans, nz, m_blk), dtype=np.float64)
        for m in range(max_m + 1):
            if not np.any(pow_h):
                break
            tr = _dd_mul(
                (pow_h[:, None, :], pow_l[:, None, :]),
                (qz_rh[None, :, m][:, :, None], qz_rl[None, :, m][:, :, None]),
            )
            ti = _dd_mul(
                (pow_h[:, None, :], pow_l[:, None, :]),
                (qz_ih[None, :, m][:, :, None], qz_il[None, :, m][:, :, None]),
            )
            v_rh, v_rl = _dd_add((v_rh, v_rl), tr)
            v_ih, v_il = _dd_add((v_ih, v_il), ti)
            if m < max_m:
                p3_h = pow_h.reshape(mx, my, m_blk)
                p3_l = pow_l.reshape(mx, my, m_blk)
                nh = np.zeros_like(p3_h)
                nl = np.zeros_like(p3_l)
                for k in range(1, mx):
                    ph, pl = _dd_mul(
                        (dx2_h[:k, k][:, None, None], dx2_l[:k, k][:, None, None]),
                        (p3_h[k : k + 1, :, :], p3_l[k : k + 1, :, :]),
                    )
                    nh[:k], nl[:k] = _dd_add((nh[:k], nl[:k]), (ph, pl))
                for k in range(1, my):
                    ph, pl = _dd_mul(
                        (dy2_h[:k, k][None, :, None], dy2_l[:k, k][None, :, None]),
                        (p3_h[:, k : k + 1, :], p3_l[:, k : k + 1, :]),
                    )
                    nh[:, :k], nl[:, :k] = _dd_add((nh[:, :k], nl[:, :k]), (ph, pl))
                pow_h = nh.reshape(n_trans, m_blk)
                pow_l = nl.reshape(n_trans, m_blk)
        q_blk, cond_dd = _dd_right_precond_qr_complex(
            v_rh.reshape(n_trans * nz, m_blk),
            v_rl.reshape(n_trans * nz, m_blk),
            v_ih.reshape(n_trans * nz, m_blk),
            v_il.reshape(n_trans * nz, m_blk),
        )

    res_sq, norm_l_sq = _block_residual_sq_3d(dx2_blk, dy2_blk, az, q_blk)
    if cond_dd > _DD_COND_LIMIT or (
        norm_l_sq > 0.0 and res_sq > (_DD_RES_TOL**2) * norm_l_sq
    ):
        raise ValueError(
            f"Shifted-PDE basis construction exceeded 106-bit conditioning "
            f"(dim=3, alpha={alpha_c!r}, cond={cond_dd:.2e}); use "
            f"build_isotropic_pde_basis at very small |alpha| or lower order."
        )
    return np.ascontiguousarray(q_blk), res_sq, norm_l_sq


@lru_cache(maxsize=256)
def build_shifted_pde_basis(
    dim: int,
    order: int,
    alpha: complex | float,
    *,
    total_degree: bool = False,
) -> ShiftedPDEBasis:
    """Build the orthonormal shifted-PDE Legendre basis on ``[-1/2, 1/2]^d``.

    Constructs :math:`Q_{\\mathrm{loc}}(\\alpha)` satisfying
    :math:`(\\Delta + 2 \\alpha \\partial_{\\text{axis}}) Q_{\\mathrm{loc}} = 0`
    directly from the closed-form reverse-Bessel shifted-PDE polynomial family
    of Dennis et al. (*Optics Letters* 36(22), 4452--4454, 2011;
    arXiv:1108.5906) via transverse-parity-blocked QR orthonormalization (with
    automatic 106-bit double-double right-preconditioned QR whenever needed to
    prevent rank loss at low frequency and high order), together with its exact
    axis-reflected source dual
    :math:`Q_{\\mathrm{src}}(\\alpha)
    = S_{\\mathrm{flip}} Q_{\\mathrm{loc}}(\\alpha)`.

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg order: Polynomial order parameter :math:`p \\ge 1`.
    :arg alpha: Dimensionless shift parameter :math:`\\alpha = a H_{\\mathrm{eff}}`.
        Must be nonzero (for the zero-frequency Laplace limit, use
        :func:`build_isotropic_pde_basis`).
    :arg total_degree: If ``True``, construct the shifted-PDE solutions of
        total polynomial degree at most :math:`p` (``(p + 1) * (p + 2) // 2``
        modes in 3D, ``p + 1`` modes in 2D) instead of the full tensor space
        (``(p + 1)**2`` in 3D, ``2*p + 1`` in 2D). In 3D directional cones,
        the total-degree space often attains equal accuracy with fewer modes.
    :returns: Cached :class:`ShiftedPDEBasis` with exact mode count and
        :math:`\\kappa(Q) = 1.0`.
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

    nz = (order // 2 + 1) if total_degree else (order + 1)
    dz = legendre_diff_matrix_1d(nz)
    az = (dz @ dz + 2.0 * alpha_val * dz).astype(dtype, copy=False)

    res_sq_total = 0.0
    norm_l_sq_total = 0.0

    if dim == 2:
        nx = (order + 1) if total_degree else (2 * order + 1)
        dx = legendre_diff_matrix_1d(nx)
        dx2 = dx @ dx
        _, (dx2_h, dx2_l) = _dd_legendre_diff_matrices(nx)
        max_m = nz - 1
        q_z_f64 = _build_axial_polys_f64(az, max_m, dtype)
        n_modes = nx
        tensor_shape: tuple[int, ...] = (nx, nz)
        q_loc = np.zeros((nx * nz, n_modes), dtype=dtype)
        col = 0
        for par in (0, 1):
            idx = np.arange(par, nx, 2)
            m = len(idx)
            if m == 0:
                continue
            dp = dx2[np.ix_(idx, idx)]
            dp_dd = (dx2_h[np.ix_(idx, idx)], dx2_l[np.ix_(idx, idx)])
            q_blk, res_sq, norm_sq = _solve_2d_parity_block(
                dp, dp_dd, az, q_z_f64, alpha_c, is_real, dtype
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
        _, (d2_h, d2_l) = _dd_legendre_diff_matrices(nx)
        max_m = (order // 2) if total_degree else (2 * (order // 2))
        q_z_f64 = _build_axial_polys_f64(az, max_m, dtype)
        n_modes = ((order + 1) * (order + 2) // 2) if total_degree else (nx * ny)
        tensor_shape = (nx, ny, nz)
        q_loc = np.zeros((nx * ny * nz, n_modes), dtype=dtype)
        col = 0
        for px in (0, 1):
            ix = np.arange(px, nx, 2)
            dx2_blk = d2[np.ix_(ix, ix)]
            dx2_dd = (d2_h[np.ix_(ix, ix)], d2_l[np.ix_(ix, ix)])
            mx = len(ix)
            for py in (0, 1):
                iy = np.arange(py, ny, 2)
                dy2_blk = d2[np.ix_(iy, iy)]
                dy2_dd = (d2_h[np.ix_(iy, iy)], d2_l[np.ix_(iy, iy)])
                my = len(iy)
                pairs = [
                    (a, b)
                    for a in range(mx)
                    for b in range(my)
                    if (not total_degree) or (int(ix[a]) + int(iy[b]) <= order)
                ]
                m = len(pairs)
                if m == 0:
                    continue
                sel = np.array([a * my + b for a, b in pairs], dtype=np.int32)
                q_blk, res_sq, norm_sq = _solve_3d_parity_block(
                    dx2_blk,
                    dy2_blk,
                    dx2_dd,
                    dy2_dd,
                    sel,
                    az,
                    q_z_f64,
                    max_m,
                    alpha_c,
                    is_real,
                    dtype,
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

    residual = (
        0.0
        if norm_l_sq_total == 0.0
        else float(np.sqrt(res_sq_total / norm_l_sq_total))
    )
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
        total_degree=bool(total_degree),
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
    total_degree: bool = False,
) -> dict[str, float | int]:
    """Compare shifted-PDE Legendre vs uncompressed Chebyshev in a wedge.

    Evaluates a demodulated Helmholtz or Yukawa Green's function from an
    off-axis point source at parabolic distance ``r = max(3 H, c_par k H^2)``
    onto random points inside ``[-H/2, H/2]^d`` and fits:

    1. Orthonormal shifted-PDE Legendre basis (:math:`2p+1` modes in 2D,
       :math:`(p+1)^2` modes in 3D, or total-degree :math:`\\le p` when
       ``total_degree=True``).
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
    :arg total_degree: If ``True``, use the total-degree :math:`\\le p`
        shifted-PDE basis.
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
    basis = build_shifted_pde_basis(
        dim, order, a_param * box_size, total_degree=total_degree
    )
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
