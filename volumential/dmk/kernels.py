"""Kernel-splitting definitions for Dual-Space Multilevel Kernel-Splitting (DMK).

Each kernel family decomposes a free-space Green's function :math:`G` into a
smooth long-range part :math:`W_\\sigma` and a rapidly decaying short-range
residual :math:`G_{\\mathrm{local}}(\\cdot; \\sigma)` satisfying

.. math::

    G(\\mathbf{r}) = W_\\sigma(\\mathbf{r})
    + G_{\\mathrm{local}}(\\mathbf{r}; \\sigma),

with multilevel difference kernels
:math:`D_\\ell = W_{\\sigma_f} - W_{\\sigma_c} = G_{\\mathrm{local}}(\\sigma_c)
- G_{\\mathrm{local}}(\\sigma_f)` telescoping identically to

.. math::

    G_{\\mathrm{root}}(\\sigma_{\\mathrm{root}})
    + \\sum_{\\ell=0}^{L-1} D_\\ell(\\sigma_\\ell, 2\\sigma_\\ell)
    + G_{\\mathrm{local}}(\\sigma_{\\mathrm{leaf}})
    = G.

Fourier transform convention
----------------------------
All Fourier symbols use the non-unitary angular-frequency convention

.. math::

    \\hat{f}(\\mathbf{k}) = \\int_{\\mathbb{R}^d} f(\\mathbf{r})
        e^{-i \\mathbf{k} \\cdot \\mathbf{r}} \\, d\\mathbf{r},
    \\qquad
    f(\\mathbf{r}) = \\frac{1}{(2\\pi)^d} \\int_{\\mathbb{R}^d}
        \\hat{f}(\\mathbf{k}) e^{i \\mathbf{k} \\cdot \\mathbf{r}} \\, d\\mathbf{k},

so that a discrete plane-wave sum with 1D quadrature weights ``w_1d``
reconstructs :math:`f(\\mathbf{r})` via

.. math::

    f(\\mathbf{r}) \\approx \\sum_{\\mathbf{k}}
        \\frac{w_{\\mathbf{k}}}{(2\\pi)^d} \\hat{f}(\\mathbf{k})
        e^{i \\mathbf{k} \\cdot \\mathbf{r}},
    \\qquad
    w_{\\mathbf{k}} = \\prod_{\\alpha=1}^d w_{1\\mathrm{d}}(k_\\alpha).
"""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import (
    erf,
    erfc,
    erfcx,
    exp1,
    hankel1,
    i0e,
    j0,
    jv,
    k0,
    spherical_jn,
)


_EULER_GAMMA = 0.577215664901532860606512090082402431
_SQRT2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_2PI = 1.0 / (2.0 * math.pi)
_INV_4PI = 1.0 / (4.0 * math.pi)
_INV_8PI = 1.0 / (8.0 * math.pi)
_INV_2PI_32 = 1.0 / ((2.0 * math.pi) ** 1.5)

# Precomputed Gauss-Legendre nodes/weights on [-1, 1] for internal 1D integrals.
_GL32_X, _GL32_W = leggauss(32)
_GL48_X, _GL48_W = leggauss(48)

# Precomputed harmonic numbers H_m = sum_{j=1}^m 1/j for small-r Y_0 expansion.
_Y0_SERIES_TERMS = 10
_Y0_COEFFS = tuple(
    ((-1) ** m)
    * sum(1.0 / j for j in range(1, m + 1))
    / (math.factorial(m) ** 2)
    for m in range(1, _Y0_SERIES_TERMS + 1)
)
_E1_SERIES_COEFFS = tuple(
    ((-1) ** n) / (n * math.factorial(n))
    for n in range(1, _Y0_SERIES_TERMS + 1)
)


def _validate_dim(dim: int) -> int:
    """Validate that *dim* is 2 or 3."""
    if dim not in (2, 3):
        raise ValueError(f"DMK kernels support dim in (2, 3), got {dim!r}")
    return int(dim)


def _validate_positive(value: float, name: str) -> float:
    """Validate that *value* is a finite positive float."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return val


def _validate_dx(dx: np.ndarray, dim: int) -> np.ndarray:
    """Validate and return displacement array of shape ``(dim, N)``."""
    arr = np.asarray(dx, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != dim:
        raise ValueError(
            f"dx must have shape ({dim}, N), got {arr.shape}"
        )
    return arr


def _validate_k_grid(
    k_grid: tuple[np.ndarray, ...], dim: int
) -> tuple[np.ndarray, ...]:
    """Validate and broadcast a ``dim``-tuple of Fourier coordinate arrays."""
    if len(k_grid) != dim:
        raise ValueError(
            f"k_grid must have length {dim}, got {len(k_grid)}"
        )
    arrays = [np.asarray(comp, dtype=np.float64) for comp in k_grid]
    return tuple(np.broadcast_arrays(*arrays))


def _root_window_params(
    dim: int, sigma_root: float, r_trunc: float
) -> tuple[float, float, float]:
    """Return ``(r_mid, s_win, r_support)`` for the smooth root taper.

    The even window

    .. math::

        \\eta(r) = \\frac{1}{2}\\left[
            \\operatorname{erfc}\\!\\left(\\frac{r - r_{\\mathrm{mid}}}
                {\\sqrt{2}\\, s_{\\mathrm{win}}}\\right)
            - \\operatorname{erfc}\\!\\left(\\frac{r + r_{\\mathrm{mid}}}
                {\\sqrt{2}\\, s_{\\mathrm{win}}}\\right)
        \\right]

    is :math:`C^\\infty` at :math:`r = 0`, matches :math:`1` for
    :math:`r \\le r_{\\mathrm{trunc}}`, and vanishes for
    :math:`r \\ge r_{\\mathrm{support}}`.
    """
    beta_est = r_trunc / (math.sqrt(dim) * sigma_root)
    beta_win = min(max(beta_est + 0.5, 6.0), 9.0)
    s_win = sigma_root
    r_mid = r_trunc + beta_win * s_win
    r_support = r_mid + beta_win * s_win
    return r_mid, s_win, r_support


def _smooth_even_window(
    r: np.ndarray, r_mid: float, s_win: float
) -> np.ndarray:
    """Evaluate the cancellation-free even erfc taper window."""
    inv = 1.0 / (_SQRT2 * s_win)
    return 0.5 * (erfc((r - r_mid) * inv) - erfc((r + r_mid) * inv))


def _composite_gl_nodes(
    breakpoints: list[float],
    k_max: float,
    sigma_scale: float,
    order: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss-Legendre nodes/weights resolving both scale and k."""
    gl_x, gl_w = (_GL32_X, _GL32_W) if order == 32 else leggauss(order)
    pts_sorted = sorted(set(breakpoints))
    all_r = []
    all_w = []
    for a, b in itertools.pairwise(pts_sorted):
        length = b - a
        if length <= 0.0:
            continue
        # Ensure at most ~8 radians of oscillation and <= 6*sigma per panel.
        n_osc = max(1, math.ceil(length * max(k_max, 1.0) / 8.0))
        n_scl = max(1, math.ceil(length / max(6.0 * sigma_scale, 1e-12)))
        n_sub = max(n_osc, min(n_scl, 64))
        edges = np.linspace(a, b, n_sub + 1)
        left = edges[:-1, None]
        right = edges[1:, None]
        nodes = 0.5 * (right - left) * gl_x[None, :] + 0.5 * (right + left)
        weights = 0.5 * (right - left) * gl_w[None, :]
        all_r.append(nodes.ravel())
        all_w.append(weights.ravel())
    return np.concatenate(all_r), np.concatenate(all_w)


def _eval_radial_function(
    kmag: np.ndarray,
    radial_fn: Callable[[np.ndarray], np.ndarray],
    r_support: float,
    deg: int = 24,
) -> np.ndarray:
    """Evaluate a smooth radial Fourier transform on arbitrary ``kmag``.

    For small grids, evaluates *radial_fn* directly. For large grids, builds a
    piecewise degree-*deg* Chebyshev interpolant on ``[0, max(kmag)]`` whose
    panel spacing resolves oscillations of frequency ``r_support`` to machine
    precision.
    """
    k_flat = kmag.ravel()
    if k_flat.size == 0:
        return np.empty(kmag.shape, dtype=np.float64)

    if k_flat.size <= 2048:
        return radial_fn(k_flat).reshape(kmag.shape)

    k_hi = float(np.max(k_flat))
    if k_hi == 0.0:
        val0 = radial_fn(np.array([0.0], dtype=np.float64))[0]
        return np.full(kmag.shape, val0, dtype=np.asarray(val0).dtype)

    # Panel phase <= 6 radians with degree-24 Chebyshev gives < 1e-15 error.
    n_panels = max(1, math.ceil(k_hi * r_support / 6.0))
    edges = np.linspace(0.0, k_hi, n_panels + 1)
    j = np.arange(deg, dtype=np.float64)
    theta = (2.0 * j + 1.0) * (math.pi / (2.0 * deg))
    x_cheb = np.cos(theta)

    a = edges[:-1, None]
    b = edges[1:, None]
    k_nodes = 0.5 * (b - a) * x_cheb[None, :] + 0.5 * (b + a)
    f_vals = radial_fn(k_nodes.ravel()).reshape(n_panels, deg)

    m = np.arange(deg, dtype=np.float64)[:, None]
    cos_mat = np.cos(m * theta[None, :])
    coeffs = (2.0 / deg) * (f_vals @ cos_mat.T)
    coeffs[:, 0] *= 0.5

    dk = k_hi / n_panels
    p_idx = np.clip((k_flat / dk).astype(np.int64), 0, n_panels - 1)
    u = 2.0 * (k_flat - edges[p_idx]) / dk - 1.0
    two_u = 2.0 * u

    b1 = np.zeros(k_flat.size, dtype=coeffs.dtype)
    b2 = np.zeros(k_flat.size, dtype=coeffs.dtype)
    for idx in range(deg - 1, 0, -1):
        b0 = coeffs[p_idx, idx] + two_u * b1 - b2
        b2 = b1
        b1 = b0
    out = coeffs[p_idx, 0] + u * b1 - b2
    return out.reshape(kmag.shape)


def _radial_ft_scalar(
    dim: int,
    kmag: np.ndarray,
    *,
    r_nodes: np.ndarray,
    w_nodes: np.ndarray,
    f_vals: np.ndarray,
    r_support: float,
) -> np.ndarray:
    """Compute the ``dim``-D radial Fourier transform of ``f_vals(r_nodes)``."""
    if dim == 3:
        weights_f = (4.0 * math.pi) * w_nodes * (r_nodes * r_nodes) * f_vals

        def _eval_3d(k_arr: np.ndarray) -> np.ndarray:
            out = np.empty(k_arr.size, dtype=weights_f.dtype)
            chunk = 1024
            inv_pi = 1.0 / math.pi
            for start in range(0, k_arr.size, chunk):
                kc = k_arr[start:start + chunk, None] * r_nodes[None, :]
                out[start:start + chunk] = np.sinc(kc * inv_pi) @ weights_f
            return out

        return _eval_radial_function(kmag, _eval_3d, r_support)

    weights_f = (2.0 * math.pi) * w_nodes * r_nodes * f_vals

    def _eval_2d(k_arr: np.ndarray) -> np.ndarray:
        out = np.empty(k_arr.size, dtype=weights_f.dtype)
        chunk = 1024
        for start in range(0, k_arr.size, chunk):
            kc = k_arr[start:start + chunk, None] * r_nodes[None, :]
            out[start:start + chunk] = j0(kc) @ weights_f
        return out

    return _eval_radial_function(kmag, _eval_2d, r_support)


def _radial_ft_isotropic_tensor(
    dim: int,
    k_grid: tuple[np.ndarray, ...],
    kmag: np.ndarray,
    *,
    r_nodes: np.ndarray,
    w_nodes: np.ndarray,
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    r_support: float,
) -> np.ndarray:
    """Compute the Fourier transform of ``A(r) delta_ij + B(r) r_i r_j / r^2``.

    Uses the exact spherical/polar harmonic decomposition into degree-0 and
    degree-2 radial Bessel transforms, which is smooth and finite at
    ``k = 0``.
    """
    c0_r = a_vals + b_vals / dim
    c0_hat = _radial_ft_scalar(
        dim,
        kmag,
        r_nodes=r_nodes,
        w_nodes=w_nodes,
        f_vals=c0_r,
        r_support=r_support,
    )

    if dim == 3:
        weights_b = (4.0 * math.pi) * w_nodes * (r_nodes * r_nodes) * b_vals

        def _eval_j2_3d(k_arr: np.ndarray) -> np.ndarray:
            out = np.empty(k_arr.size, dtype=weights_b.dtype)
            chunk = 1024
            for start in range(0, k_arr.size, chunk):
                kc = k_arr[start:start + chunk, None] * r_nodes[None, :]
                out[start:start + chunk] = spherical_jn(2, kc) @ weights_b
            return out

        c2_hat = _eval_radial_function(kmag, _eval_j2_3d, r_support)
    else:
        weights_b = (2.0 * math.pi) * w_nodes * r_nodes * b_vals

        def _eval_j2_2d(k_arr: np.ndarray) -> np.ndarray:
            out = np.empty(k_arr.size, dtype=weights_b.dtype)
            chunk = 1024
            for start in range(0, k_arr.size, chunk):
                kc = k_arr[start:start + chunk, None] * r_nodes[None, :]
                out[start:start + chunk] = jv(2, kc) @ weights_b
            return out

        c2_hat = _eval_radial_function(kmag, _eval_j2_2d, r_support)

    k2 = kmag * kmag
    nonzero = k2 > 0.0
    inv_k2 = np.where(nonzero, 1.0 / np.where(nonzero, k2, 1.0), 0.0)
    diag_coeff = c0_hat + c2_hat / dim
    out = np.empty((dim, dim, *kmag.shape), dtype=c0_hat.dtype)
    for i in range(dim):
        for j in range(dim):
            term = -c2_hat * (k_grid[i] * k_grid[j] * inv_k2)
            if i == j:
                term = diag_coeff + term
            out[i, j] = term
    return out


def _laplace_diff_symbol(
    k2: np.ndarray, sigma_fine: float, sigma_coarse: float
) -> np.ndarray:
    """Evaluate ``(exp(-sf^2 k^2 / 2) - exp(-sc^2 k^2 / 2)) / k^2`` stably."""
    ds2 = 0.5 * (sigma_coarse * sigma_coarse - sigma_fine * sigma_fine)
    u = ds2 * k2
    small = u < 1e-5
    u_safe = np.where(small, 1.0, u)
    ratio = np.where(
        small,
        1.0 - u * (0.5 - u * ((1.0 / 6.0) - u / 24.0)),
        -np.expm1(-u) / u_safe,
    )
    return ds2 * np.exp(-0.5 * sigma_fine * sigma_fine * k2) * ratio


def _e1_small_z_poly(z: np.ndarray) -> np.ndarray:
    """Evaluate ``sum_{n=1}^{10} (-z)^n / (n * n!)`` via Horner's method."""
    acc = np.zeros_like(z)
    for coeff in reversed(_E1_SERIES_COEFFS):
        acc = (acc + coeff) * z
    return acc


def _yukawa_2d_log_integral(
    r: np.ndarray,
    lam: float,
    s_lo: np.ndarray,
    s_hi: np.ndarray,
) -> np.ndarray:
    """Evaluate ``(1/(4*pi)) int_{s_lo}^{s_hi} exp(-r^2/4 e^{-s} - lam^2 e^s) ds``.

    Splits the integration interval at the sharp transition near ``log(r^2)``
    so 48-point Gauss-Legendre panels achieve full float64 precision for all
    positive ``r`` and ``lam``.
    """
    r_flat = r.ravel()
    lo_flat = np.broadcast_to(s_lo, r.shape).ravel()
    hi_flat = np.broadcast_to(s_hi, r.shape).ravel()
    out = np.zeros(r_flat.size, dtype=np.float64)

    active = hi_flat > lo_flat
    if not np.any(active):
        return out.reshape(r.shape)

    ra = r_flat[active]
    loa = lo_flat[active]
    hia = hi_flat[active]
    r2_quarter = 0.25 * ra * ra
    lam2 = lam * lam

    # Place optional interior split points near the two transition layers.
    # For r == 0, s_r is -inf so it is clamped to loa.
    with np.errstate(divide="ignore"):
        s_r = np.where(ra > 0.0, np.log(ra * ra) + 4.0, -np.inf)
    s_lam = math.log(1.0 / lam2) - 4.0
    m1 = np.clip(np.minimum(s_r, s_lam), loa, hia)
    m2 = np.clip(np.maximum(s_r, s_lam), loa, hia)

    panels = [(loa, m1), (m1, m2), (m2, hia)]
    acc = np.zeros(ra.size, dtype=np.float64)
    for a, b in panels:
        valid = b > a
        if not np.any(valid):
            continue
        av = a[valid, None]
        bv = b[valid, None]
        s_nodes = 0.5 * (bv - av) * _GL48_X[None, :] + 0.5 * (bv + av)
        w_nodes = 0.5 * (bv - av) * _GL48_W[None, :]
        exp_s = np.exp(s_nodes)
        exp_neg_s = np.exp(-s_nodes)
        arg = -r2_quarter[valid, None] * exp_neg_s - lam2 * exp_s
        acc[valid] += np.sum(w_nodes * np.exp(arg), axis=1)

    out[active] = _INV_4PI * acc
    return out.reshape(r.shape)


def _helmholtz_3d_diff_symbol(
    kmag: np.ndarray, k0_val: float, sigma_fine: float, sigma_coarse: float
) -> np.ndarray:
    """Evaluate the exact 3D Helmholtz real difference Fourier symbol."""
    tf = 0.5 * sigma_fine * sigma_fine
    tc = 0.5 * sigma_coarse * sigma_coarse
    ds2 = tc - tf

    def _g(w: np.ndarray) -> np.ndarray:
        w2 = w * w
        u = ds2 * w2
        small = u < 1e-5
        u_safe = np.where(small, 1.0, u)
        ratio = np.where(
            small,
            1.0 - u * (0.5 - u * ((1.0 / 6.0) - u / 24.0)),
            -np.expm1(-u) / u_safe,
        )
        return ds2 * w * np.exp(-tf * w2) * ratio

    small_k = (kmag * sigma_coarse < 1e-3) | (kmag < 1e-3 * k0_val)
    k_safe = np.where(small_k, 1.0, kmag)
    val_direct = (_g(k_safe + k0_val) + _g(k_safe - k0_val)) / (2.0 * k_safe)

    if not np.any(small_k):
        return val_direct

    # Cancellation-free t-integral near k = 0:
    # int_{tf}^{tc} exp(-t(k^2 + k0^2)) [cosh(theta) - 2*t*k0^2*sinh(theta)/theta] dt
    ks = kmag[small_k]
    t_nodes = 0.5 * (tc - tf) * _GL32_X + 0.5 * (tc + tf)
    t_weights = 0.5 * (tc - tf) * _GL32_W
    theta = 2.0 * ks[:, None] * k0_val * t_nodes[None, :]
    theta2 = theta * theta
    tiny = theta2 < 1e-6
    th_safe = np.where(tiny, 1.0, theta)
    sinhc = np.where(
        tiny,
        1.0 + theta2 * ((1.0 / 6.0) + theta2 / 120.0),
        np.sinh(th_safe) / th_safe,
    )
    integrand = np.exp(-t_nodes[None, :] * (ks[:, None] ** 2 + k0_val**2)) * (
        np.cosh(theta) - 2.0 * t_nodes[None, :] * (k0_val**2) * sinhc
    )
    val_small = integrand @ t_weights

    out = val_direct.copy()
    out[small_k] = val_small
    return out


class DMKKernel(ABC):
    """Abstract base class for DMK kernel-splitting families.

    Subclasses define a free-space Green's function together with its smooth
    long-range / local residual splitting, multilevel difference Fourier
    symbol, and smoothly truncated root Fourier symbol.
    """

    dim: int
    n_in: int
    n_out: int
    is_complex: bool

    @property
    def wavenumber(self) -> float:
        """Oscillatory wavenumber ``k`` (``0.0`` for non-oscillatory kernels)."""
        return 0.0

    @property
    def derivative_order(self) -> int:
        """Order of spatial derivatives appearing in the splitting symbol."""
        return 0

    @abstractmethod
    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the free-space Green's function at displacements *dx*.

        Parameters
        ----------
        dx:
            Array of shape ``(dim, N)`` giving target-minus-source vectors.

        Returns
        -------
        np.ndarray
            Shape ``(N,)`` for scalar kernels or ``(n_out, n_in, N)`` for
            vector/dyadic kernels.
        """

    @abstractmethod
    def eval_local_residual(
        self, dx: np.ndarray, sigma: float
    ) -> np.ndarray:
        """Evaluate the short-range local residual :math:`G_{\\mathrm{local}}`.

        Parameters
        ----------
        dx:
            Array of shape ``(dim, N)``.
        sigma:
            Gaussian splitting width (positive).

        Returns
        -------
        np.ndarray
            Same shape convention as :meth:`eval_free_space`.
        """

    def eval_smooth(
        self, dx: np.ndarray, sigma: float
    ) -> np.ndarray:
        """Evaluate the smooth long-range part :math:`W_\\sigma` down to ``r = 0``.

        Satisfies :math:`W_\\sigma(\\mathbf{r}) + G_{\\mathrm{local}}(\\mathbf{r}; \\sigma)
        = G(\\mathbf{r})` for :math:`\\mathbf{r} \\ne \\mathbf{0}` and stays
        smooth and cancellation-free at :math:`\\mathbf{r} = \\mathbf{0}`.

        Optional for custom :class:`DMKKernel` subclasses that only use
        particle-mode :class:`~volumential.dmk.solver.DMKBoxTreeSolver`;
        required by :class:`~volumential.dmk.volume_list1.VolumeDMKList1Evaluator`.

        Parameters
        ----------
        dx:
            Array of shape ``(dim, N)``.
        sigma:
            Gaussian splitting width (positive).

        Returns
        -------
        np.ndarray
            Same shape convention as :meth:`eval_free_space`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement eval_smooth(dx, sigma)"
        )

    @abstractmethod
    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the difference Fourier symbol :math:`\\hat{D}_\\ell`.

        Parameters
        ----------
        k_grid:
            Tuple of ``dim`` arrays of matching or broadcastable shape
            ``k_shape``.
        sigma_fine:
            Finer Gaussian splitting width.
        sigma_coarse:
            Coarser Gaussian splitting width (``sigma_coarse > sigma_fine``).

        Returns
        -------
        np.ndarray
            Shape ``k_shape`` for scalar kernels or ``(n_out, n_in, *k_shape)``
            for vector/dyadic kernels.
        """

    @abstractmethod
    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated root Fourier symbol.

        Computes the Fourier transform of
        :math:`W_{\\sigma_{\\mathrm{root}}}(\\mathbf{r}) \\eta(r)` where
        :math:`\\eta(r)` is an even :math:`C^\\infty` window equal to ``1``
        inside ``r <= r_trunc`` and vanishing outside the smooth transition
        band, yielding an entire symbol smooth and finite at ``k = 0`` with
        super-exponential spectral decay.

        Parameters
        ----------
        k_grid:
            Tuple of ``dim`` arrays of shape ``k_shape``.
        sigma_root:
            Root Gaussian splitting width.
        r_trunc:
            Evaluation radius inside which the root kernel reproduces
            :math:`W_{\\sigma_{\\mathrm{root}}}` to target precision.

        Returns
        -------
        np.ndarray
            Shape ``k_shape`` for scalar kernels or ``(n_out, n_in, *k_shape)``
            for vector/dyadic kernels.
        """


class LaplaceDMKKernel(DMKKernel):
    """Laplace Green's function DMK kernel splitting in 2D and 3D.

    Solves :math:`-\\Delta u = f`:

    - 3D: :math:`G(r) = \\frac{1}{4\\pi r}`,
      :math:`G_{\\mathrm{local}}(r; \\sigma) =
      \\frac{\\operatorname{erfc}(r / (\\sqrt{2}\\sigma))}{4\\pi r}`.
    - 2D: :math:`G(r) = -\\frac{1}{2\\pi}\\ln r`,
      :math:`G_{\\mathrm{local}}(r; \\sigma) =
      \\frac{1}{4\\pi} E_1\\!\\left(\\frac{r^2}{2\\sigma^2}\\right)`.
    """

    def __init__(self, dim: int) -> None:
        self.dim = _validate_dim(dim)
        self.n_in = 1
        self.n_out = 1
        self.is_complex = False

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D free-space Laplace Green's function."""
        arr = _validate_dx(dx, self.dim)
        r = np.linalg.norm(arr, axis=0)
        if self.dim == 3:
            return _INV_4PI / r
        return -_INV_2PI * np.log(r)

    def eval_local_residual(
        self, dx: np.ndarray, sigma: float
    ) -> np.ndarray:
        """Evaluate the Laplace short-range local residual."""
        arr = _validate_dx(dx, self.dim)
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(arr, axis=0)
        if self.dim == 3:
            return erfc(r / (_SQRT2 * sig)) * (_INV_4PI / r)
        z = (r * r) / (2.0 * sig * sig)
        return _INV_4PI * exp1(z)

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the Laplace difference Fourier symbol."""
        ks = _validate_k_grid(k_grid, self.dim)
        sf = _validate_positive(sigma_fine, "sigma_fine")
        sc = _validate_positive(sigma_coarse, "sigma_coarse")
        if sc <= sf:
            raise ValueError("sigma_coarse must be strictly greater than sigma_fine")
        k2 = sum(c * c for c in ks)
        return _laplace_diff_symbol(k2, sf, sc)

    def _eval_smooth_radial(self, r: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate ``W_{sigma}(r)`` stably down to ``r = 0``."""
        if self.dim == 3:
            xi = r / (_SQRT2 * sigma)
            small = xi < 1e-4
            r_safe = np.where(small, 1.0, r)
            xi2 = xi * xi
            return np.where(
                small,
                (_INV_2PI_32 / sigma)
                * (1.0 - xi2 * ((1.0 / 3.0) - xi2 / 10.0)),
                erf(xi) * (_INV_4PI / r_safe),
            )

        z = (r * r) / (2.0 * sigma * sigma)
        small = z < 1e-3
        r_safe = np.where(small, 1.0, r)
        z_safe = np.where(small, 1.0, z)
        return np.where(
            small,
            _INV_4PI
            * (
                _EULER_GAMMA
                - math.log(2.0 * sigma * sigma)
                + _e1_small_z_poly(z)
            ),
            -_INV_2PI * np.log(r_safe) - _INV_4PI * exp1(z_safe),
        )

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Laplace kernel :math:`W_\\sigma` down to ``r = 0``."""
        arr = _validate_dx(dx, self.dim)
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(arr, axis=0)
        return self._eval_smooth_radial(r, sig)

    def _eval_smooth_windowed(
        self, r: np.ndarray, sigma_root: float, r_mid: float, s_win: float
    ) -> np.ndarray:
        """Evaluate ``W_{sigma_root}(r) * eta(r)`` stably down to ``r = 0``."""
        return self._eval_smooth_radial(r, sigma_root) * _smooth_even_window(
            r, r_mid, s_win
        )

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated Laplace root Fourier symbol."""
        ks = _validate_k_grid(k_grid, self.dim)
        sig = _validate_positive(sigma_root, "sigma_root")
        rt = _validate_positive(r_trunc, "r_trunc")
        kmag = np.sqrt(sum(c * c for c in ks))
        k_hi = float(np.max(kmag)) if kmag.size else 0.0
        r_mid, s_win, r_supp = _root_window_params(self.dim, sig, rt)
        breaks = [0.0, min(6.0 * sig, rt), rt, r_mid, r_supp]
        r_nodes, w_nodes = _composite_gl_nodes(breaks, k_hi, sig)
        f_vals = self._eval_smooth_windowed(r_nodes, sig, r_mid, s_win)
        return _radial_ft_scalar(
            self.dim,
            kmag,
            r_nodes=r_nodes,
            w_nodes=w_nodes,
            f_vals=f_vals,
            r_support=r_supp,
        )


class YukawaDMKKernel(DMKKernel):
    """Yukawa (modified Helmholtz) DMK kernel splitting in 2D and 3D.

    Solves :math:`(-\\Delta + \\lambda^2) u = f` with :math:`\\lambda > 0`:

    - 3D: :math:`G(r) = \\frac{e^{-\\lambda r}}{4\\pi r}`.
    - 2D: :math:`G(r) = \\frac{1}{2\\pi} K_0(\\lambda r)`.
    """

    def __init__(self, dim: int, lam: float) -> None:
        self.dim = _validate_dim(dim)
        self.lam = _validate_positive(lam, "lam")
        self.n_in = 1
        self.n_out = 1
        self.is_complex = False

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D free-space Yukawa Green's function."""
        arr = _validate_dx(dx, self.dim)
        r = np.linalg.norm(arr, axis=0)
        if self.dim == 3:
            return np.exp(-self.lam * r) * (_INV_4PI / r)
        return _INV_2PI * k0(self.lam * r)

    def eval_local_residual(
        self, dx: np.ndarray, sigma: float
    ) -> np.ndarray:
        """Evaluate the Yukawa short-range local residual."""
        arr = _validate_dx(dx, self.dim)
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(arr, axis=0)
        if self.dim == 3:
            x = r / (_SQRT2 * sig)
            c = self.lam * sig / _SQRT2
            u_minus = x - c
            u_plus = x + c
            gauss_fac = np.exp(-(x * x + c * c))
            term_plus = gauss_fac * erfcx(u_plus)
            # Use erfcx when u_minus >= 0 to prevent any underflow/overflow.
            pos = u_minus >= 0.0
            term_minus = np.where(
                pos,
                gauss_fac * erfcx(np.where(pos, u_minus, 0.0)),
                np.exp(-self.lam * r) * erfc(np.where(pos, 0.0, u_minus)),
            )
            return (_INV_8PI / r) * (term_minus + term_plus)

        s_max = math.log(0.5 * sig * sig)
        s_hi = min(s_max, math.log(100.0 / (self.lam * self.lam)))
        s_lo = np.log((r * r) / 400.0)
        return _yukawa_2d_log_integral(r, self.lam, s_lo, np.full_like(r, s_hi))

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the Yukawa difference Fourier symbol."""
        ks = _validate_k_grid(k_grid, self.dim)
        sf = _validate_positive(sigma_fine, "sigma_fine")
        sc = _validate_positive(sigma_coarse, "sigma_coarse")
        if sc <= sf:
            raise ValueError("sigma_coarse must be strictly greater than sigma_fine")
        k2_lam2 = sum(c * c for c in ks) + self.lam * self.lam
        return _laplace_diff_symbol(k2_lam2, sf, sc)

    def _eval_smooth_radial(self, r: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate ``W_{sigma}(r)`` stably down to ``r = 0`` for 2D/3D Yukawa."""
        if self.dim == 3:
            x = r / (_SQRT2 * sigma)
            c = self.lam * sigma / _SQRT2
            small = x < 1e-2

            # Exact even Taylor series via F'(x)+2cF(x) = (2/sqrt(pi))e^{-c^2-x^2}.
            ec2 = math.exp(-c * c)
            two_inv_sqrt_pi = 2.0 / math.sqrt(math.pi)
            fp0 = ec2 * (two_inv_sqrt_pi - 2.0 * c * float(erfcx(c)))
            f3 = 4.0 * c * c * fp0 - 2.0 * two_inv_sqrt_pi * ec2
            f5 = 4.0 * c * c * f3 + 12.0 * two_inv_sqrt_pi * ec2
            x2 = x * x
            w_small = (_INV_4PI / (_SQRT2 * sigma)) * (
                fp0 + x2 * (f3 / 6.0 + x2 * (f5 / 120.0))
            )

            # Overflow-safe evaluation for x >= 1e-2.
            r_safe = np.where(small, 1.0, r)
            x_safe = np.where(small, 1.0, x)
            gauss_fac = np.exp(-(x_safe * x_safe + c * c))
            v_minus = c - x_safe
            v_plus = c + x_safe
            pos = v_minus >= 0.0
            t_minus = np.where(
                pos,
                gauss_fac * erfcx(np.where(pos, v_minus, 0.0)),
                np.exp(-self.lam * r_safe)
                * erfc(np.where(pos, 0.0, v_minus)),
            )
            t_plus = gauss_fac * erfcx(v_plus)
            w_direct = (_INV_8PI / r_safe) * (t_minus - t_plus)
            return np.where(small, w_small, w_direct)

        s_lo = math.log(0.5 * sigma * sigma)
        s_hi = math.log(100.0 / (self.lam * self.lam))
        return _yukawa_2d_log_integral(
            r, self.lam, np.full_like(r, s_lo), np.full_like(r, s_hi)
        )

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Yukawa kernel :math:`W_\\sigma` down to ``r = 0``."""
        arr = _validate_dx(dx, self.dim)
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(arr, axis=0)
        return self._eval_smooth_radial(r, sig)

    def _eval_smooth_windowed(
        self, r: np.ndarray, sigma_root: float, r_mid: float, s_win: float
    ) -> np.ndarray:
        """Evaluate ``W_{sigma_root}(r) * eta(r)`` stably for 2D/3D Yukawa."""
        return self._eval_smooth_radial(r, sigma_root) * _smooth_even_window(
            r, r_mid, s_win
        )

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated Yukawa root Fourier symbol."""
        ks = _validate_k_grid(k_grid, self.dim)
        sig = _validate_positive(sigma_root, "sigma_root")
        rt = _validate_positive(r_trunc, "r_trunc")
        kmag = np.sqrt(sum(c * c for c in ks))
        k_hi = float(np.max(kmag)) if kmag.size else 0.0
        r_mid, s_win, r_supp = _root_window_params(self.dim, sig, rt)
        breaks = [0.0, min(6.0 * sig, rt), rt, r_mid, r_supp]
        r_nodes, w_nodes = _composite_gl_nodes(breaks, k_hi, sig)
        f_vals = self._eval_smooth_windowed(r_nodes, sig, r_mid, s_win)
        return _radial_ft_scalar(
            self.dim,
            kmag,
            r_nodes=r_nodes,
            w_nodes=w_nodes,
            f_vals=f_vals,
            r_support=r_supp,
        )


class StokesDMKKernel(DMKKernel):
    """Stokeslet velocity DMK kernel splitting (Hasimoto/Beenakker) in 2D/3D.

    Solves :math:`-\\Delta \\mathbf{u} + \\nabla p = \\mathbf{f}`,
    :math:`\\nabla \\cdot \\mathbf{u} = 0` with unit viscosity:

    - 3D: :math:`G_{ij}(\\mathbf{r}) = \\frac{1}{8\\pi}\\left(
      \\frac{\\delta_{ij}}{r} + \\frac{r_i r_j}{r^3}\\right)`.
    - 2D: :math:`G_{ij}(\\mathbf{r}) = \\frac{1}{4\\pi}\\left(
      -\\delta_{ij} \\ln r + \\frac{r_i r_j}{r^2}\\right)`.
    """

    def __init__(self, dim: int) -> None:
        self.dim = _validate_dim(dim)
        self.n_in = self.dim
        self.n_out = self.dim
        self.is_complex = False

    @property
    def derivative_order(self) -> int:
        """Return polynomial growth order of the Hasimoto Fourier factor."""
        return 1

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D free-space Stokeslet tensor."""
        arr = _validate_dx(dx, self.dim)
        r2 = np.sum(arr * arr, axis=0)
        r = np.sqrt(r2)
        out = np.empty((self.dim, self.dim, arr.shape[1]), dtype=np.float64)
        if self.dim == 3:
            inv_8pi_r = _INV_8PI / r
            inv_8pi_r3 = inv_8pi_r / r2
            for i in range(3):
                for j in range(3):
                    val = arr[i] * arr[j] * inv_8pi_r3
                    if i == j:
                        val = inv_8pi_r + val
                    out[i, j] = val
            return out

        diag = -_INV_4PI * np.log(r)
        inv_4pi_r2 = _INV_4PI / r2
        for i in range(2):
            for j in range(2):
                val = arr[i] * arr[j] * inv_4pi_r2
                if i == j:
                    val = diag + val
                out[i, j] = val
        return out

    def eval_local_residual(
        self, dx: np.ndarray, sigma: float
    ) -> np.ndarray:
        """Evaluate the Hasimoto short-range Stokeslet local residual."""
        arr = _validate_dx(dx, self.dim)
        sig = _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        r = np.sqrt(r2)
        out = np.empty((self.dim, self.dim, arr.shape[1]), dtype=np.float64)
        if self.dim == 3:
            xi = r / (_SQRT2 * sig)
            erfc_xi = erfc(xi)
            gauss_term = (2.0 / math.sqrt(math.pi)) * xi * np.exp(-xi * xi)
            inv_8pi_r = _INV_8PI / r
            a_val = inv_8pi_r * (erfc_xi - gauss_term)
            b_over_r2 = inv_8pi_r * (erfc_xi + gauss_term) / r2
            for i in range(3):
                for j in range(3):
                    val = b_over_r2 * arr[i] * arr[j]
                    if i == j:
                        val = a_val + val
                    out[i, j] = val
            return out

        z = r2 / (2.0 * sig * sig)
        ez = np.exp(-z)
        a_val = _INV_4PI * (0.5 * exp1(z) - ez)
        b_over_r2 = (_INV_4PI * ez) / r2
        for i in range(2):
            for j in range(2):
                val = b_over_r2 * arr[i] * arr[j]
                if i == j:
                    val = a_val + val
                out[i, j] = val
        return out

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the Hasimoto Stokeslet difference Fourier symbol."""
        ks = _validate_k_grid(k_grid, self.dim)
        sf = _validate_positive(sigma_fine, "sigma_fine")
        sc = _validate_positive(sigma_coarse, "sigma_coarse")
        if sc <= sf:
            raise ValueError("sigma_coarse must be strictly greater than sigma_fine")

        k2 = sum(c * c for c in ks)
        tf = 0.5 * sf * sf
        tc = 0.5 * sc * sc
        af = tf * k2
        ac = tc * k2
        small = ac < 1e-2

        # Exact series for phi(k^2) = int_{tf}^{tc} t exp(-t k^2) dt at small k.
        phi_small = np.zeros_like(k2)
        neg_k2_pow = np.ones_like(k2)
        fact = 1.0
        tf_pow = tf * tf
        tc_pow = tc * tc
        for n in range(9):
            if n > 0:
                neg_k2_pow = neg_k2_pow * (-k2)
                fact *= n
                tf_pow *= tf
                tc_pow *= tc
            phi_small = phi_small + (
                neg_k2_pow * ((tc_pow - tf_pow) / (fact * (n + 2)))
            )

        k4_safe = np.where(small, 1.0, k2 * k2)
        num = (1.0 + af) * np.exp(-af) - (1.0 + ac) * np.exp(-ac)
        phi = np.where(small, phi_small, num / k4_safe)

        out = np.empty((self.dim, self.dim, *k2.shape), dtype=np.float64)
        for i in range(self.dim):
            for j in range(self.dim):
                proj = -ks[i] * ks[j]
                if i == j:
                    proj = k2 + proj
                out[i, j] = proj * phi
        return out

    def _eval_smooth_ab(
        self, r: np.ndarray, sigma: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate smooth Stokeslet radial coefficients ``(A(r), B(r))``."""
        if self.dim == 3:
            xi = r / (_SQRT2 * sigma)
            small = xi < 1e-2
            xi2 = xi * xi
            pref = 1.0 / (4.0 * _SQRT2 * (math.pi**1.5) * sigma)
            a_small = pref * (
                2.0 - xi2 * ((4.0 / 3.0) - xi2 * (0.6 - xi2 * (4.0 / 21.0)))
            )
            b_small = pref * (
                xi2 * ((2.0 / 3.0) - xi2 * (0.4 - xi2 * (1.0 / 7.0)))
            )
            r_safe = np.where(small, 1.0, r)
            erf_xi = erf(xi)
            gauss_term = (2.0 / math.sqrt(math.pi)) * xi * np.exp(-xi2)
            inv_8pi_r = _INV_8PI / r_safe
            a_val = np.where(small, a_small, inv_8pi_r * (erf_xi + gauss_term))
            b_val = np.where(small, b_small, inv_8pi_r * (erf_xi - gauss_term))
            return a_val, b_val

        z = (r * r) / (2.0 * sigma * sigma)
        small = z < 1e-3
        r_safe = np.where(small, 1.0, r)
        z_safe = np.where(small, 1.0, z)
        ez = np.exp(-z)
        a_small = _INV_4PI * (
            0.5 * (_EULER_GAMMA - math.log(2.0 * sigma * sigma))
            + 0.5 * _e1_small_z_poly(z)
            + ez
        )
        a_direct = _INV_4PI * (-np.log(r_safe) - 0.5 * exp1(z_safe) + ez)
        a_val = np.where(small, a_small, a_direct)
        b_val = -_INV_4PI * np.expm1(-z)
        return a_val, b_val

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Stokeslet tensor :math:`W_\\sigma` down to ``r = 0``."""
        arr = _validate_dx(dx, self.dim)
        sig = _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        r = np.sqrt(r2)
        a_val, b_val = self._eval_smooth_ab(r, sig)
        # B(r) = O(r^2) as r -> 0, so B(r) / r^2 is finite and multiplied by r_i r_j.
        nonzero = r2 > 0.0
        b_over_r2 = np.where(nonzero, b_val / np.where(nonzero, r2, 1.0), 0.0)
        out = np.empty((self.dim, self.dim, arr.shape[1]), dtype=np.float64)
        for i in range(self.dim):
            for j in range(self.dim):
                val = b_over_r2 * arr[i] * arr[j]
                if i == j:
                    val = a_val + val
                out[i, j] = val
        return out

    def _eval_smooth_ab_windowed(
        self, r: np.ndarray, sigma_root: float, r_mid: float, s_win: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(A(r)*eta(r), B(r)*eta(r))`` for smooth root Stokeslet."""
        eta = _smooth_even_window(r, r_mid, s_win)
        a_val, b_val = self._eval_smooth_ab(r, sigma_root)
        return a_val * eta, b_val * eta

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated Stokeslet root Fourier symbol."""
        ks = _validate_k_grid(k_grid, self.dim)
        sig = _validate_positive(sigma_root, "sigma_root")
        rt = _validate_positive(r_trunc, "r_trunc")
        kmag = np.sqrt(sum(c * c for c in ks))
        k_hi = float(np.max(kmag)) if kmag.size else 0.0
        r_mid, s_win, r_supp = _root_window_params(self.dim, sig, rt)
        breaks = [0.0, min(6.0 * sig, rt), rt, r_mid, r_supp]
        r_nodes, w_nodes = _composite_gl_nodes(breaks, k_hi, sig)
        a_vals, b_vals = self._eval_smooth_ab_windowed(
            r_nodes, sig, r_mid, s_win
        )
        return _radial_ft_isotropic_tensor(
            self.dim,
            ks,
            kmag,
            r_nodes=r_nodes,
            w_nodes=w_nodes,
            a_vals=a_vals,
            b_vals=b_vals,
            r_support=r_supp,
        )


class HelmholtzDMKKernel(DMKKernel):
    """Outgoing Helmholtz Green's function DMK kernel splitting in 2D and 3D.

    Solves :math:`(-\\Delta - k^2) u = f` with wavenumber :math:`k > 0`:

    - 3D: :math:`G(r) = \\frac{e^{i k r}}{4\\pi r}`,
      :math:`G_{\\mathrm{local}}(r; \\sigma) =
      \\frac{\\cos(k r)}{4\\pi r} \\operatorname{erfc}(r / (\\sqrt{2}\\sigma))`.
    - 2D: :math:`G(r) = \\frac{i}{4} H_0^{(1)}(k r)`,
      :math:`G_{\\mathrm{local}}(r; \\sigma) =
      \\frac{1}{4\\pi} J_0(k r) E_1\\!\\left(\\frac{r^2}{2\\sigma^2}\\right)`.

    Both splittings cancel the entire singular part at :math:`r = 0`, so
    :math:`W_\\sigma` and :math:`D_\\ell` are entire in :math:`\\mathbb{R}^d`
    and :math:`\\hat{D}_\\ell(\\mathbf{k})` has no pole at
    :math:`|\\mathbf{k}| = k`.
    """

    def __init__(self, dim: int, k: float) -> None:
        self.dim = _validate_dim(dim)
        self.k = _validate_positive(k, "k")
        self.n_in = 1
        self.n_out = 1
        self.is_complex = True

    @property
    def wavenumber(self) -> float:
        """Oscillatory Helmholtz wavenumber ``k``."""
        return self.k

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D outgoing Helmholtz Green's function."""
        arr = _validate_dx(dx, self.dim)
        r = np.linalg.norm(arr, axis=0)
        if self.dim == 3:
            return np.exp(1j * self.k * r) * (_INV_4PI / r)
        return (0.25j * hankel1(0, self.k * r)).astype(np.complex128)

    def eval_local_residual(
        self, dx: np.ndarray, sigma: float
    ) -> np.ndarray:
        """Evaluate the Helmholtz short-range local residual."""
        arr = _validate_dx(dx, self.dim)
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(arr, axis=0)
        if self.dim == 3:
            val = np.cos(self.k * r) * erfc(r / (_SQRT2 * sig)) * (_INV_4PI / r)
            return val.astype(np.complex128)
        z = (r * r) / (2.0 * sig * sig)
        val = _INV_4PI * j0(self.k * r) * exp1(z)
        return val.astype(np.complex128)

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the entire Helmholtz difference Fourier symbol."""
        ks = _validate_k_grid(k_grid, self.dim)
        sf = _validate_positive(sigma_fine, "sigma_fine")
        sc = _validate_positive(sigma_coarse, "sigma_coarse")
        if sc <= sf:
            raise ValueError("sigma_coarse must be strictly greater than sigma_fine")

        kmag = np.sqrt(sum(c * c for c in ks))
        if self.dim == 3:
            return _helmholtz_3d_diff_symbol(kmag, self.k, sf, sc).astype(
                np.complex128
            )

        # 2D exact Weber integral:
        # int_{sf^2/2}^{sc^2/2} exp(-t*(|k| - k0)^2) * i0e(2*t*|k|*k0) dt
        tf = 0.5 * sf * sf
        tc = 0.5 * sc * sc
        tm = 0.5 * (tf + tc)
        t_nodes = np.concatenate([
            0.5 * (tm - tf) * _GL32_X + 0.5 * (tm + tf),
            0.5 * (tc - tm) * _GL32_X + 0.5 * (tc + tm),
        ])
        t_weights = np.concatenate([
            0.5 * (tm - tf) * _GL32_W,
            0.5 * (tc - tm) * _GL32_W,
        ])
        k_flat = kmag.ravel()
        out = np.empty(k_flat.size, dtype=np.float64)
        chunk = 4096
        for start in range(0, k_flat.size, chunk):
            kc = k_flat[start:start + chunk, None]
            diff = kc - self.k
            integrand = np.exp(-t_nodes[None, :] * (diff * diff)) * i0e(
                2.0 * t_nodes[None, :] * kc * self.k
            )
            out[start:start + chunk] = integrand @ t_weights
        return out.reshape(kmag.shape).astype(np.complex128)

    def _eval_smooth_radial(self, r: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate ``W_{sigma}(r)`` stably down to ``r = 0`` for 2D/3D Helmholtz."""
        if self.dim == 3:
            xi = r / (_SQRT2 * sigma)
            small = xi < 1e-4
            r_safe = np.where(small, 1.0, r)
            xi2 = xi * xi
            erf_over_4pi_r = np.where(
                small,
                (_INV_2PI_32 / sigma)
                * (1.0 - xi2 * ((1.0 / 3.0) - xi2 / 10.0)),
                erf(xi) * (_INV_4PI / r_safe),
            )
            real_part = np.cos(self.k * r) * erf_over_4pi_r
            imag_part = (self.k * _INV_4PI) * np.sinc((self.k / math.pi) * r)
            return real_part + 1j * imag_part

        z = (r * r) / (2.0 * sigma * sigma)
        kr = self.k * r
        small = (z < 1e-3) & (kr < 0.5)
        r_safe = np.where(small, 1.0, r)
        z_safe = np.where(small, 1.0, z)
        j0_kr = j0(kr)

        # Cancellation-free series for small r.
        half_kr2 = (0.5 * kr) ** 2
        y0_poly = np.zeros_like(r)
        for coeff in reversed(_Y0_COEFFS):
            y0_poly = (y0_poly + coeff) * half_kr2
        log_term = -_EULER_GAMMA - math.log(
            0.5 * self.k * self.k * sigma * sigma
        )
        w_small = (
            0.25j * j0_kr
            + _INV_4PI * j0_kr * (log_term + _e1_small_z_poly(z))
            + _INV_2PI * y0_poly
        )
        w_direct = (
            0.25j * hankel1(0, self.k * r_safe)
            - _INV_4PI * j0_kr * exp1(z_safe)
        )
        return np.where(small, w_small, w_direct)

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Helmholtz kernel :math:`W_\\sigma` down to ``r = 0``."""
        arr = _validate_dx(dx, self.dim)
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(arr, axis=0)
        return self._eval_smooth_radial(r, sig).astype(np.complex128)

    def _eval_smooth_windowed(
        self, r: np.ndarray, sigma_root: float, r_mid: float, s_win: float
    ) -> np.ndarray:
        """Evaluate ``W_{sigma_root}(r) * eta(r)`` stably for 2D/3D Helmholtz."""
        return self._eval_smooth_radial(r, sigma_root) * _smooth_even_window(
            r, r_mid, s_win
        )

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated Helmholtz root Fourier symbol."""
        ks = _validate_k_grid(k_grid, self.dim)
        sig = _validate_positive(sigma_root, "sigma_root")
        rt = _validate_positive(r_trunc, "r_trunc")
        kmag = np.sqrt(sum(c * c for c in ks))
        k_hi = float(np.max(kmag)) if kmag.size else 0.0
        r_mid, s_win, r_supp = _root_window_params(self.dim, sig, rt)
        breaks = [0.0, min(6.0 * sig, rt), rt, r_mid, r_supp]
        # Resolve both the Fourier mode frequency k_hi and kernel wavenumber k.
        r_nodes, w_nodes = _composite_gl_nodes(
            breaks, k_hi + self.k, sig
        )
        f_vals = self._eval_smooth_windowed(r_nodes, sig, r_mid, s_win)
        return _radial_ft_scalar(
            self.dim,
            kmag,
            r_nodes=r_nodes,
            w_nodes=w_nodes,
            f_vals=f_vals,
            r_support=r_supp,
        ).astype(np.complex128)


class MaxwellDMKKernel(DMKKernel):
    """3D electric dyadic Maxwell Green's function DMK kernel splitting.

    Implements the outgoing electric dyadic Green's function for :math:`r > 0`:

    .. math::

        \\mathcal{G}(\\mathbf{r}) =
        \\left(\\mathbf{I} + \\frac{1}{k^2} \\nabla\\nabla\\right)
        \\frac{e^{i k r}}{4\\pi r}.

    Because the underlying 3D Helmholtz splitting produces an entire smooth part
    :math:`W_\\sigma`, applying :math:`\\mathbf{I} + k^{-2}\\nabla\\nabla`
    yields an exact telescoping identity with closed-form local residual and
    entire Fourier symbols.
    """

    def __init__(self, k: float) -> None:
        self.dim = 3
        self.k = _validate_positive(k, "k")
        self.n_in = 3
        self.n_out = 3
        self.is_complex = True
        self._helm3d = HelmholtzDMKKernel(3, self.k)

    @property
    def wavenumber(self) -> float:
        """Electromagnetic wavenumber ``k``."""
        return self.k

    @property
    def derivative_order(self) -> int:
        """Order of spatial derivatives in ``I + k^{-2} grad grad``."""
        return 2

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 3D free-space electric dyadic Green's function."""
        arr = _validate_dx(dx, 3)
        r2 = np.sum(arr * arr, axis=0)
        r = np.sqrt(r2)
        kr = self.k * r
        inv_kr2 = 1.0 / (kr * kr)
        g = np.exp(1j * kr) * (_INV_4PI / r)
        c1 = g * (1.0 + (1j * kr - 1.0) * inv_kr2)
        c2_over_r2 = g * (-1.0 + (3.0 - 3j * kr) * inv_kr2) / r2
        out = np.empty((3, 3, arr.shape[1]), dtype=np.complex128)
        for i in range(3):
            for j in range(3):
                val = c2_over_r2 * arr[i] * arr[j]
                if i == j:
                    val = c1 + val
                out[i, j] = val
        return out

    def eval_local_residual(
        self, dx: np.ndarray, sigma: float
    ) -> np.ndarray:
        """Evaluate the Maxwell short-range dyadic local residual."""
        arr = _validate_dx(dx, 3)
        sig = _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        r = np.sqrt(r2)
        k0_val = self.k
        inv_k02 = 1.0 / (k0_val * k0_val)

        cos_kr = np.cos(k0_val * r)
        sin_kr = np.sin(k0_val * r)
        inv_4pi_r = _INV_4PI / r
        inv_r = 1.0 / r

        g = cos_kr * inv_4pi_r
        gp = (-k0_val * sin_kr - cos_kr * inv_r) * inv_4pi_r
        gpp = (
            -k0_val * k0_val * cos_kr
            + 2.0 * k0_val * sin_kr * inv_r
            + 2.0 * cos_kr * (inv_r * inv_r)
        ) * inv_4pi_r

        h = erfc(r / (_SQRT2 * sig))
        hp = (-_SQRT_2_OVER_PI / sig) * np.exp(-0.5 * r2 / (sig * sig))
        hpp = -(r / (sig * sig)) * hp

        f = g * h
        fp = gp * h + g * hp
        fpp = gpp * h + 2.0 * gp * hp + g * hpp

        a_val = f + fp * (inv_k02 * inv_r)
        b_over_r2 = (fpp - fp * inv_r) * (inv_k02 / r2)

        out = np.empty((3, 3, arr.shape[1]), dtype=np.complex128)
        for i in range(3):
            for j in range(3):
                val = b_over_r2 * arr[i] * arr[j]
                if i == j:
                    val = a_val + val
                out[i, j] = val.astype(np.complex128)
        return out

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth 3D Maxwell dyadic :math:`W_\\sigma` down to ``r = 0``."""
        arr = _validate_dx(dx, 3)
        sig = _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        r = np.sqrt(r2)
        k0_val = self.k
        inv_k02 = 1.0 / (k0_val * k0_val)
        k2 = k0_val * k0_val

        # Small-r even Taylor series in dimensionless variables
        # xi = r / (sqrt(2) * sigma) and kappa = sqrt(2) * k * sigma,
        # avoiding intermediate sigma^{-2n} overflow even for tiny sigma.
        small = (r < 0.25 * _SQRT2 * sig) & (k0_val * r < 0.25)

        n_terms = 8
        kappa = _SQRT2 * k0_val * sig
        kappa2 = kappa * kappa
        a_erf = [
            _INV_2PI_32 * ((-1.0) ** n) / (math.factorial(n) * (2 * n + 1))
            for n in range(n_terms)
        ]
        b_cos = [((-kappa2) ** m) / math.factorial(2 * m) for m in range(n_terms)]
        c_re = [
            sum(a_erf[n] * b_cos[p - n] for n in range(p + 1))
            for p in range(n_terms)
        ]
        c_im = [
            (kappa * _INV_4PI / _SQRT2)
            * ((-kappa2) ** p)
            / math.factorial(2 * p + 1)
            for p in range(n_terms)
        ]
        c_tot = [complex(c_re[p], c_im[p]) for p in range(n_terms)]

        # Dimensionless coordinates u = arr / (sqrt(2) * sig) on the small branch
        inv_s2 = 1.0 / (_SQRT2 * sig)
        u_small = np.where(small[None, :], arr * inv_s2, 0.0)
        xi2 = np.sum(u_small * u_small, axis=0)

        f_hat = np.zeros(r.shape, dtype=np.complex128)
        fp_hat = np.zeros(r.shape, dtype=np.complex128)
        d2_hat = np.zeros(r.shape, dtype=np.complex128)
        xi2_pow = np.ones_like(r)
        for p in range(n_terms):
            f_hat = f_hat + c_tot[p] * xi2_pow
            if p >= 1:
                fp_hat = fp_hat + (2 * p) * c_tot[p] * (
                    xi2 ** (p - 1) if p > 1 else 1.0
                )
            if p >= 2:
                d2_hat = d2_hat + (2 * p * (2 * p - 2)) * c_tot[p] * (
                    xi2 ** (p - 2) if p > 2 else 1.0
                )
            xi2_pow = xi2_pow * xi2

        inv_sig = 1.0 / sig
        inv_sig_kappa2 = inv_sig / kappa2
        a_small = f_hat * inv_sig + fp_hat * inv_sig_kappa2
        b_u_small = d2_hat * inv_sig_kappa2

        # Direct formula away from r = 0 (no cancellation for small=False).
        r_safe = np.where(small, 1.0, r)
        r2_safe = np.where(small, 1.0, r2)
        inv_r = 1.0 / r_safe
        inv_4pi_r = _INV_4PI * inv_r
        kr = k0_val * r_safe
        cos_kr = np.cos(kr)
        sin_kr = np.sin(kr)

        g_re = cos_kr * inv_4pi_r
        gp_re = (-k0_val * sin_kr - cos_kr * inv_r) * inv_4pi_r
        gpp_re = (
            -k2 * cos_kr
            + 2.0 * k0_val * sin_kr * inv_r
            + 2.0 * cos_kr * (inv_r * inv_r)
        ) * inv_4pi_r

        h = erf(r_safe / (_SQRT2 * sig))
        hp = (_SQRT_2_OVER_PI / sig) * np.exp(-0.5 * r2_safe / (sig * sig))
        hpp = -(r_safe / (sig * sig)) * hp

        f_re = g_re * h
        fp_re = gp_re * h + g_re * hp
        fpp_re = gpp_re * h + 2.0 * gp_re * hp + g_re * hpp

        f_im = sin_kr * inv_4pi_r
        fp_im = (k0_val * cos_kr - sin_kr * inv_r) * inv_4pi_r
        fpp_im = (
            -k2 * sin_kr
            - 2.0 * k0_val * cos_kr * inv_r
            + 2.0 * sin_kr * (inv_r * inv_r)
        ) * inv_4pi_r

        f_dir = f_re + 1j * f_im
        fp_dir = fp_re + 1j * fp_im
        fpp_dir = fpp_re + 1j * fpp_im

        a_dir = f_dir + fp_dir * (inv_k02 * inv_r)
        b_over_r2_dir = (fpp_dir - fp_dir * inv_r) * (inv_k02 / r2_safe)

        a_val = np.where(small, a_small, a_dir)

        out = np.empty((3, 3, arr.shape[1]), dtype=np.complex128)
        for i in range(3):
            for j in range(3):
                val = np.where(
                    small,
                    b_u_small * u_small[i] * u_small[j],
                    b_over_r2_dir * arr[i] * arr[j],
                )
                if i == j:
                    val = a_val + val
                out[i, j] = val
        return out

    def _apply_dyadic_fourier(
        self, k_grid: tuple[np.ndarray, ...], scalar_hat: np.ndarray
    ) -> np.ndarray:
        """Apply ``(I - k k^T / k_0^2)`` to a scalar 3D Fourier symbol."""
        inv_k02 = 1.0 / (self.k * self.k)
        out = np.empty((3, 3, *scalar_hat.shape), dtype=np.complex128)
        for i in range(3):
            for j in range(3):
                factor = -inv_k02 * (k_grid[i] * k_grid[j])
                if i == j:
                    factor = 1.0 + factor
                out[i, j] = factor * scalar_hat
        return out

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the Maxwell dyadic difference Fourier symbol."""
        ks = _validate_k_grid(k_grid, 3)
        scalar_hat = self._helm3d.eval_diff_fourier(ks, sigma_fine, sigma_coarse)
        return self._apply_dyadic_fourier(ks, scalar_hat)

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated Maxwell dyadic root Fourier symbol."""
        ks = _validate_k_grid(k_grid, 3)
        scalar_hat = self._helm3d.eval_root_fourier(ks, sigma_root, r_trunc)
        return self._apply_dyadic_fourier(ks, scalar_hat)
