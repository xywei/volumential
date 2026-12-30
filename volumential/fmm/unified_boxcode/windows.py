# SPDX-License-Identifier: MIT
"""Leaf-scale kernel splitting windows for the Wave-13 unified box-code engine.

Splits a 1D, 2D, or 3D free-space Green's function (Laplace, Yukawa, or
Helmholtz) at leaf scale :math:`h` into a globally smooth part
:math:`K_{\\mathrm{smooth}}(r)` and a localized short-range part
:math:`K_{\\mathrm{short}}(r)`:

.. math::

    K_\\zeta(r) = K_{\\mathrm{smooth}}(r; r_{\\mathrm{cut}})
                  + K_{\\mathrm{short}}(r; r_{\\mathrm{cut}}).

Two window families are supported:

1. **Compact-support radial mollifier splits** (``window_kind`` in
   ``{"pswf0", "kb_i0", "kb_smooth", "kb_es"}``): constructed by radial
   convolution :math:`K_{\\mathrm{smooth}} = (K_\\zeta * \\rho_a) /
   \\hat{\\rho}_a(\\sqrt{-\\zeta})` with a radially symmetric mollifier
   :math:`\\rho_a` supported on :math:`B(0, r_{\\mathrm{cut}})`.  By Newton's
   shell theorem and the spherical/cylindrical Bessel mean-value theorem:

   - :math:`K_{\\mathrm{short}}(r) \\equiv 0` identically for
     :math:`r \\ge r_{\\mathrm{cut}}` (zero tail leakage into List 2), and
   - for 2D/3D Helmholtz, :math:`\\operatorname{Im}(K_{\\mathrm{smooth}})
     \\equiv \\operatorname{Im}(K_\\zeta)` everywhere, so
     :math:`K_{\\mathrm{short}}(r)` is purely real.

2. **Gaussian windowed-RKE splits** (``window_kind="gaussian"``): analytic
   heat-kernel splitting via parameter-free windowed channels
   :math:`\\sum_{m < p^*} \\frac{(-\\zeta t_w)^m}{m!} \\tilde{\\chi}_m(r; t_w)`
   and smooth remainder :math:`\\mathcal{R}_\\zeta(r; t_w)`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.polynomial.chebyshev import (
    cheb2poly,
    chebfit,
    chebpts1,
    chebpts2,
    chebval,
)
from numpy.polynomial.legendre import leggauss
from scipy import special


WindowKind = Literal["pswf0", "kb_i0", "kb_smooth", "kb_es", "gaussian"]
KernelKind = Literal["laplace", "yukawa", "helmholtz"]

#: Valid window families supported by :func:`build_window_split`.
VALID_WINDOW_KINDS: frozenset[str] = frozenset(
    {"pswf0", "kb_i0", "kb_smooth", "kb_es", "gaussian"}
)

#: Valid PDE kernel families supported by the unified box-code engine.
VALID_KERNEL_KINDS: frozenset[str] = frozenset({"laplace", "yukawa", "helmholtz"})

_EULER_GAMMA = 0.57721566490153286060651209008240243104215933593992


@dataclass(frozen=True)
class WindowParameterSelection:
    """Calibrated window, proxy-grid, and short-range Horner polynomial parameters.

    Parameters
    ----------
    dim:
        Spatial dimension (``1``, ``2``, or ``3``).
    tol:
        Target relative accuracy tolerance.
    window_kind:
        Window family identifier.
    r_cut_ratio:
        Cutoff radius ratio :math:`r_{\\mathrm{cut}} / h \\le 1.0`.
    q_ord:
        Per-axis Chebyshev proxy order for smooth List 1 evaluation.
    beta:
        Window concentration / bandwidth parameter (:math:`c` for ``pswf0``,
        :math:`\\beta` for Kaiser--Bessel / ES, or :math:`r_{\\mathrm{cut}}/\\sigma`
        for Gaussian).
    poly_deg:
        Monomial Horner polynomial degree for the short-range micro-core envelope.
    q_far:
        Per-axis Gauss--Legendre proxy order for the far-field ``TaylorM2L`` bridge.
    """

    dim: int
    tol: float
    window_kind: WindowKind
    r_cut_ratio: float
    q_ord: int
    beta: float
    poly_deg: int
    q_far: int


@dataclass(frozen=True)
class WindowSplitSpec:
    """Evaluatable leaf-scale smooth + short-range kernel split.

    Represents :math:`K_\\zeta = K_{\\mathrm{smooth}} + K_{\\mathrm{short}}`.

    Parameters
    ----------
    dim:
        Spatial dimension (``1``, ``2``, or ``3``).
    kernel_type:
        PDE kernel family (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
    window_kind:
        Window family identifier.
    r_cut:
        Physical short-range cutoff radius :math:`r_{\\mathrm{cut}} > 0`.
    param:
        Screening parameter :math:`\\mu` (Yukawa) or wavenumber :math:`k`
        (Helmholtz); ``0.0`` for Laplace.
    beta:
        Window shape/concentration parameter.
    is_complex:
        Whether :math:`K_\\zeta` and :math:`K_{\\mathrm{smooth}}` are complex-valued.
    k_smooth_zero:
        Analytic value :math:`K_{\\mathrm{smooth}}(0)` used for diagonal
        self-interaction subtraction.
    poly_coeffs:
        Monomial Horner coefficients on :math:`u = r / r_{\\mathrm{cut}} \\in [0, 1]`
        (for 1D/3D) or primary polynomial coefficients for 2D.
    poly_coeffs_aux:
        Auxiliary monomial Horner coefficients for the 2D regular part
        :math:`P_{\\mathrm{reg}}(u^2)` (``None`` in 1D/3D).
    horner_err:
        Verified maximum absolute approximation error of the short-range
        polynomial envelope on :math:`(0, r_{\\mathrm{cut}})`.
    eval_smooth:
        Vectorized evaluator :math:`r \\mapsto K_{\\mathrm{smooth}}(r)`.
    eval_short:
        Vectorized evaluator :math:`r \\mapsto K_{\\mathrm{short}}(r)` (strictly
        zero for :math:`r \\ge r_{\\mathrm{cut}}` and purely real).
    eval_full:
        Vectorized evaluator :math:`r \\mapsto K_\\zeta(r)`.
    """

    dim: int
    kernel_type: KernelKind
    window_kind: WindowKind
    r_cut: float
    param: float
    beta: float
    is_complex: bool
    k_smooth_zero: complex | float
    poly_coeffs: np.ndarray
    poly_coeffs_aux: np.ndarray | None
    horner_err: float
    eval_smooth: Callable[[np.ndarray], np.ndarray]
    eval_short: Callable[[np.ndarray], np.ndarray]
    eval_full: Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# 1. Free-Space Kernel Evaluators (1D / 2D / 3D)
# ---------------------------------------------------------------------------


def eval_free_space_kernel(
    r: np.ndarray | float,
    *,
    dim: int,
    kernel_type: KernelKind,
    param: float = 0.0,
) -> np.ndarray:
    """Evaluate the physical free-space Green's function :math:`K_\\zeta(r)`.

    Conventions
    -----------
    - **1D**: Laplace :math:`-\\frac{1}{2}|r|`, Yukawa
      :math:`\\frac{1}{2\\mu} e^{-\\mu r}`, Helmholtz
      :math:`\\frac{i}{2k} e^{i k r}`.
    - **2D**: Laplace :math:`-\\frac{1}{2\\pi}\\ln r`, Yukawa
      :math:`\\frac{1}{2\\pi} K_0(\\mu r)`, Helmholtz
      :math:`\\frac{i}{4} H_0^{(1)}(k r)`.
    - **3D**: Laplace :math:`\\frac{1}{4\\pi r}`, Yukawa
      :math:`\\frac{e^{-\\mu r}}{4\\pi r}`, Helmholtz
      :math:`\\frac{e^{i k r}}{4\\pi r}`.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    if dim == 1:
        if kernel_type == "laplace":
            return -0.5 * np.abs(r_arr)
        if kernel_type == "yukawa":
            if param <= 0.0:
                raise ValueError("1D Yukawa requires param > 0")
            return np.exp(-param * np.abs(r_arr)) / (2.0 * param)
        if kernel_type == "helmholtz":
            if param <= 0.0:
                raise ValueError("1D Helmholtz requires param > 0")
            return (0.5j / param) * np.exp(1j * param * np.abs(r_arr))
    elif dim == 2:
        if kernel_type == "laplace":
            return -np.log(r_arr) / (2.0 * math.pi)
        if kernel_type == "yukawa":
            if param <= 0.0:
                raise ValueError("2D Yukawa requires param > 0")
            return special.k0(param * r_arr) / (2.0 * math.pi)
        if kernel_type == "helmholtz":
            if param <= 0.0:
                raise ValueError("2D Helmholtz requires param > 0")
            return 0.25j * special.hankel1(0, param * r_arr)
    elif dim == 3:
        if kernel_type == "laplace":
            return 1.0 / (4.0 * math.pi * r_arr)
        if kernel_type == "yukawa":
            return np.exp(-param * r_arr) / (4.0 * math.pi * r_arr)
        if kernel_type == "helmholtz":
            return np.exp(1j * param * r_arr) / (4.0 * math.pi * r_arr)
    raise ValueError(f"Unsupported dim={dim}, kernel_type={kernel_type!r}")


def _eval_full_real(
    r: np.ndarray | float, *, dim: int, kernel_type: KernelKind, param: float
) -> np.ndarray:
    """Evaluate the real part of :math:`K_\\zeta(r)`."""
    r_arr = np.asarray(r, dtype=np.float64)
    if dim == 1:
        if kernel_type == "laplace":
            return -0.5 * np.abs(r_arr)
        if kernel_type == "yukawa":
            return np.exp(-param * np.abs(r_arr)) / (2.0 * param)
        return -np.sin(param * np.abs(r_arr)) / (2.0 * param)
    if dim == 2:
        if kernel_type == "laplace":
            return -np.log(r_arr) / (2.0 * math.pi)
        if kernel_type == "yukawa":
            return special.k0(param * r_arr) / (2.0 * math.pi)
        return -0.25 * special.y0(param * r_arr)
    if kernel_type == "laplace":
        return 1.0 / (4.0 * math.pi * r_arr)
    if kernel_type == "yukawa":
        return np.exp(-param * r_arr) / (4.0 * math.pi * r_arr)
    return np.cos(param * r_arr) / (4.0 * math.pi * r_arr)


def _eval_helmholtz_imag(r: np.ndarray, *, dim: int, param: float) -> np.ndarray:
    """Evaluate the globally smooth imaginary part of the Helmholtz kernel."""
    if dim == 1:
        return np.cos(param * np.abs(r)) / (2.0 * param)
    if dim == 2:
        return 0.25 * special.j0(param * r)
    return (param / (4.0 * math.pi)) * np.sinc(param * r / math.pi)


# ---------------------------------------------------------------------------
# 2. Fast 1D Chebyshev Clenshaw Table & Monomial Horner Conversion
# ---------------------------------------------------------------------------


def _fit_cheb2_table(
    a: float, b: float, fn: Callable[[float], float], deg: int = 36
) -> tuple[np.ndarray, float]:
    """Fit a Chebyshev-2 Clenshaw interpolant on ``[a, b]`` via exact DCT-I."""
    z = np.asarray(chebpts2(deg + 1), dtype=np.float64)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    nodes = half * z + mid
    vals = np.array([fn(float(x)) for x in nodes], dtype=np.float64)
    k = np.arange(deg + 1, dtype=np.float64)
    theta = np.arccos(np.clip(z, -1.0, 1.0))
    t_mat = np.cos(k[:, None] * theta[None, :])
    w = np.ones(deg + 1, dtype=np.float64)
    w[0] = 0.5
    w[-1] = 0.5
    coeffs = (2.0 / deg) * (t_mat @ (w * vals))
    coeffs[0] *= 0.5
    coeffs[-1] *= 0.5
    return coeffs, float(vals[0])


def _cheb_on_unit_to_monomial(cheb_c: np.ndarray, deg: int) -> np.ndarray:
    """Convert Chebyshev coeffs on ``z = 2*u - 1`` to monomials in ``u``."""
    poly_z = cheb2poly(cheb_c)
    p_u = np.polynomial.Polynomial(poly_z)(np.polynomial.Polynomial([-1.0, 2.0]))
    mono = np.asarray(p_u.coef, dtype=np.float64)
    if len(mono) < deg + 1:
        mono = np.pad(mono, (0, deg + 1 - len(mono)))
    return np.ascontiguousarray(mono[: deg + 1], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Radial Mollifiers & Compact-Support Window Splits
# ---------------------------------------------------------------------------


def _eval_mollifier_unnorm(u: np.ndarray, kind: str, beta: float) -> np.ndarray:
    """Evaluate unnormalized compact radial mollifier on ``u = r / r_cut``."""
    u_arr = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u_arr)
    mask = u_arr < 1.0
    um = u_arr[mask]
    s = np.sqrt(np.maximum(0.0, 1.0 - um * um))
    if kind == "pswf0":
        vals, _ = special.pro_ang1(0, 0, beta, um)
        v0, _ = special.pro_ang1(0, 0, beta, 0.0)
        out[mask] = vals / v0
    elif kind == "kb_i0":
        out[mask] = special.i0e(beta * s) * np.exp(beta * (s - 1.0))
    elif kind == "kb_smooth":
        out[mask] = s * special.i1e(beta * s) * np.exp(beta * (s - 1.0))
    elif kind == "kb_es":
        out[mask] = np.exp(beta * (s - 1.0))
    else:
        raise ValueError(f"Unsupported compact window kind: {kind!r}")
    return out


def _build_compact_split(
    dim: int,
    kernel_type: KernelKind,
    r_cut: float,
    window_kind: WindowKind,
    beta: float,
    param: float,
    poly_deg: int,
    n_quad: int = 96,
) -> WindowSplitSpec:
    """Build exact compact-support mollifier split for 1D/2D/3D."""
    gl_t, gl_w = leggauss(n_quad)
    t01 = 0.5 * (gl_t + 1.0)
    w01 = 0.5 * gl_w
    rho_t = _eval_mollifier_unnorm(t01, window_kind, beta)

    if dim == 1:
        if kernel_type == "laplace":
            fac = np.ones_like(t01)
        elif kernel_type == "yukawa":
            fac = np.cosh(param * r_cut * t01)
        else:
            fac = np.cos(param * r_cut * t01)
        norm = float(np.sum(w01 * fac * rho_t))
        if abs(norm) < 1e-12:
            raise ValueError(
                f"Degenerate mollifier Fourier weight hat_rho={norm:.3e} "
                f"at param*r_cut={param * r_cut:.3f}"
            )
        rho_scale = 1.0 / (2.0 * r_cut * norm)
    elif dim == 2:
        if kernel_type == "laplace":
            fac = np.ones_like(t01)
        elif kernel_type == "yukawa":
            fac = special.i0(param * r_cut * t01)
        else:
            fac = special.j0(param * r_cut * t01)
        norm = float(np.sum(w01 * t01 * fac * rho_t))
        if abs(norm) < 1e-12:
            raise ValueError(
                f"Degenerate mollifier Fourier weight hat_rho={norm:.3e} "
                f"at param*r_cut={param * r_cut:.3f}"
            )
        rho_scale = 1.0 / (2.0 * math.pi * (r_cut**2) * norm)
    else:  # dim == 3
        if kernel_type == "laplace":
            fac = np.ones_like(t01)
        elif kernel_type == "yukawa":
            mu_a = param * r_cut * t01
            fac = np.where(
                mu_a < 1e-8, 1.0 + mu_a * mu_a / 6.0, np.sinh(mu_a) / mu_a
            )
        else:
            fac = np.sinc((param * r_cut / math.pi) * t01)
        norm = float(np.sum(w01 * (t01**2) * fac * rho_t))
        if abs(norm) < 1e-12:
            raise ValueError(
                f"Degenerate mollifier Fourier weight hat_rho={norm:.3e} "
                f"at param*r_cut={param * r_cut:.3f}"
            )
        rho_scale = 1.0 / (4.0 * math.pi * (r_cut**3) * norm)

    def rho_fn(s: np.ndarray) -> np.ndarray:
        return rho_scale * _eval_mollifier_unnorm(s / r_cut, window_kind, beta)

    def eval_ksmooth_re_scalar(r: float) -> float:
        r = abs(r)
        if r >= r_cut:
            return float(
                _eval_full_real(r, dim=dim, kernel_type=kernel_type, param=param)
            )
        s_in = 0.5 * r * (gl_t + 1.0)
        w_in = 0.5 * r * gl_w
        s_out = 0.5 * (r_cut - r) * gl_t + 0.5 * (r_cut + r)
        w_out = 0.5 * (r_cut - r) * gl_w
        rin = rho_fn(s_in)
        rout = rho_fn(s_out)

        if dim == 1:
            if kernel_type == "laplace":
                # (K * rho)(r) = -r * int_0^r rho(s) ds - int_r^a s * rho(s) ds
                t_in = -r * float(np.sum(w_in * rin))
                t_out = -float(np.sum(w_out * s_out * rout))
                return t_in + t_out
            if kernel_type == "yukawa":
                mu = param
                # Even average of exp(-mu|r-s|)/(2mu):
                # s < r: exp(-mu r)/mu * cosh(mu s);
                # s > r: cosh(mu r)/mu * exp(-mu s).
                t_in = (math.exp(-mu * r) / mu) * float(
                    np.sum(w_in * np.cosh(mu * s_in) * rin)
                )
                t_out = (math.cosh(mu * r) / mu) * float(
                    np.sum(w_out * np.exp(-mu * s_out) * rout)
                )
                return t_in + t_out
            # 1D Helmholtz real part: -sin(k|r-s|)/(2k)
            k = param
            t_in = (-math.sin(k * r) / k) * float(
                np.sum(w_in * np.cos(k * s_in) * rin)
            )
            t_out = (-math.cos(k * r) / k) * float(
                np.sum(w_out * np.sin(k * s_out) * rout)
            )
            return t_in + t_out

        if dim == 2:
            if kernel_type == "laplace":
                t_in = (
                    0.0
                    if r == 0.0
                    else (-math.log(r) / (2.0 * math.pi))
                    * float(np.sum(w_in * 2.0 * math.pi * s_in * rin))
                )
                t_out = float(np.sum(w_out * (-s_out * np.log(s_out)) * rout))
                return t_in + t_out
            if kernel_type == "yukawa":
                mu = param
                t_in = (
                    0.0
                    if r == 0.0
                    else (float(special.k0(mu * r)) / (2.0 * math.pi))
                    * float(
                        np.sum(
                            w_in * 2.0 * math.pi * s_in * special.i0(mu * s_in) * rin
                        )
                    )
                )
                t_out = float(special.i0(mu * r)) * float(
                    np.sum(w_out * s_out * special.k0(mu * s_out) * rout)
                )
                return t_in + t_out
            k = param
            t_in = (
                0.0
                if r == 0.0
                else (-0.25 * float(special.y0(k * r)))
                * float(
                    np.sum(w_in * 2.0 * math.pi * s_in * special.j0(k * s_in) * rin)
                )
            )
            t_out = (-0.25 * float(special.j0(k * r))) * float(
                np.sum(w_out * 2.0 * math.pi * s_out * special.y0(k * s_out) * rout)
            )
            return t_in + t_out

        # dim == 3
        if kernel_type == "laplace":
            t_in = (
                0.0
                if r == 0.0
                else (1.0 / (4.0 * math.pi * r))
                * float(np.sum(w_in * 4.0 * math.pi * (s_in**2) * rin))
            )
            t_out = float(np.sum(w_out * s_out * rout))
            return t_in + t_out
        if kernel_type == "yukawa":
            mu = param
            if r == 0.0:
                t_in, sinh_r = 0.0, 1.0
            else:
                ms = mu * s_in
                fac_in = np.where(ms < 1e-8, 1.0 + ms * ms / 6.0, np.sinh(ms) / ms)
                t_in = (math.exp(-mu * r) / (4.0 * math.pi * r)) * float(
                    np.sum(w_in * 4.0 * math.pi * (s_in**2) * fac_in * rin)
                )
                sinh_r = math.sinh(mu * r) / (mu * r)
            t_out = sinh_r * float(
                np.sum(w_out * s_out * np.exp(-mu * s_out) * rout)
            )
            return t_in + t_out
        k = param
        if r == 0.0:
            t_in, sinc_r = 0.0, 1.0
        else:
            fac_in = np.sinc((k / math.pi) * s_in)
            t_in = (math.cos(k * r) / (4.0 * math.pi * r)) * float(
                np.sum(w_in * 4.0 * math.pi * (s_in**2) * fac_in * rin)
            )
            sinc_r = float(np.sinc(k * r / math.pi))
        t_out = sinc_r * float(np.sum(w_out * s_out * np.cos(k * s_out) * rout))
        return t_in + t_out

    cheb_c, ks_re0 = _fit_cheb2_table(0.0, r_cut, eval_ksmooth_re_scalar, deg=36)
    is_complex = kernel_type == "helmholtz"
    if is_complex:
        im0 = float(_eval_helmholtz_imag(np.array([0.0]), dim=dim, param=param)[0])
        ks_zero: complex | float = complex(ks_re0, im0)
    else:
        ks_zero = ks_re0

    def eval_smooth_fn(r: np.ndarray) -> np.ndarray:
        r_arr = np.abs(np.asarray(r, dtype=np.float64))
        out_re = np.empty_like(r_arr)
        inside = r_arr < r_cut
        if np.any(inside):
            z = (2.0 / r_cut) * r_arr[inside] - 1.0
            out_re[inside] = chebval(z, cheb_c)
        if np.any(~inside):
            out_re[~inside] = _eval_full_real(
                r_arr[~inside], dim=dim, kernel_type=kernel_type, param=param
            )
        if is_complex:
            return out_re + 1j * _eval_helmholtz_imag(r_arr, dim=dim, param=param)
        return out_re

    def eval_short_fn(r: np.ndarray) -> np.ndarray:
        r_arr = np.abs(np.asarray(r, dtype=np.float64))
        out = np.zeros_like(r_arr)
        inside = (r_arr < r_cut) if dim == 1 else ((r_arr > 0.0) & (r_arr < r_cut))
        if np.any(inside):
            ri = r_arr[inside]
            z = (2.0 / r_cut) * ri - 1.0
            out[inside] = _eval_full_real(
                ri, dim=dim, kernel_type=kernel_type, param=param
            ) - chebval(z, cheb_c)
        return out

    def eval_full_fn(r: np.ndarray) -> np.ndarray:
        return eval_free_space_kernel(
            r, dim=dim, kernel_type=kernel_type, param=param
        )

    poly_c, poly_aux, horner_err = _fit_short_horner_envelope(
        dim=dim,
        kernel_type=kernel_type,
        r_cut=r_cut,
        param=param,
        poly_deg=poly_deg,
        eval_short_fn=eval_short_fn,
    )

    return WindowSplitSpec(
        dim=dim,
        kernel_type=kernel_type,
        window_kind=window_kind,
        r_cut=float(r_cut),
        param=float(param),
        beta=float(beta),
        is_complex=is_complex,
        k_smooth_zero=ks_zero,
        poly_coeffs=poly_c,
        poly_coeffs_aux=poly_aux,
        horner_err=horner_err,
        eval_smooth=eval_smooth_fn,
        eval_short=eval_short_fn,
        eval_full=eval_full_fn,
    )


# ---------------------------------------------------------------------------
# 4. Gaussian Windowed-RKE Split (1D / 2D / 3D)
# ---------------------------------------------------------------------------


def _eval_rke_chi_m_scalar(
    r: float, t_w: float, dim: int, m: int, gl_t: np.ndarray, gl_w: np.ndarray
) -> float:
    """Evaluate windowed heat-kernel channel :math:`\\tilde{\\chi}_m(r; t_w)`."""
    sigma = 2.0 * math.sqrt(t_w)
    y = abs(r) / sigma
    x = y * y
    if dim == 1:
        # 1D Laplace/Yukawa/Helmholtz windowed heat-kernel channel:
        # int_0^{t_w} (t/t_w)^m * exp(-r^2/(4t)) / sqrt(4 pi t) dt
        # Substitute u = sqrt(t / t_w) in [0, 1], dt = 2 t_w u du:
        # = (sigma / (2 sqrt(pi))) * int_0^1 u^(2m) * exp(-y^2 / u^2) du
        u = 0.5 * (gl_t + 1.0)
        wu = 0.5 * gl_w
        val = float(np.sum(wu * (u ** (2 * m)) * np.exp(-(y * y) / (u * u))))
        return (sigma / (2.0 * math.sqrt(math.pi))) * val
    if dim == 2:
        return float(special.expn(m + 1, x) / (4.0 * math.pi))
    if m == 0:
        return float(special.erfc(y) / (4.0 * math.pi * r))
    if y <= 2.5:
        u = 0.5 * (gl_t + 1.0)
        wu = 0.5 * gl_w
        val = float(np.sum(wu * (u ** (2 * m - 2)) * np.exp(-(y * y) / (u * u))))
    else:
        tau = 6.0 * (gl_t + 1.0)
        wtau = 6.0 * gl_w
        val = math.exp(-(y * y)) * float(
            np.sum(
                wtau
                * (y ** (2 * m - 1))
                / ((y + tau) ** (2 * m))
                * np.exp(-2.0 * y * tau - tau * tau)
            )
        )
    return val / (2.0 * (math.pi**1.5) * sigma)


def _build_gaussian_rke_split(
    dim: int,
    kernel_type: KernelKind,
    r_cut: float,
    beta_gauss: float,
    param: float,
    poly_deg: int,
    p_rke: int = 5,
) -> WindowSplitSpec:
    """Build Gaussian windowed-RKE split truncated at ``r_cut``."""
    sigma = r_cut / beta_gauss
    t_w = 0.25 * (sigma**2)
    zeta = (
        0.0
        if kernel_type == "laplace"
        else (param**2 if kernel_type == "yukawa" else -(param**2))
    )
    gl_t, gl_w = leggauss(64)
    is_complex = kernel_type == "helmholtz"

    def k_smooth_re_zero() -> float:
        if dim == 1:
            if kernel_type == "laplace":
                return -0.5 * sigma / math.sqrt(math.pi)
            base_re = (1.0 / (2.0 * param)) if kernel_type == "yukawa" else 0.0
            s_val = 0.0
            coeff = 1.0
            z_tw = -zeta * t_w
            for m in range(p_rke):
                if m > 0:
                    coeff *= z_tw / m
                s_val += coeff * (sigma / (2.0 * math.sqrt(math.pi) * (2 * m + 1)))
            return base_re - s_val
        if dim == 2:
            if kernel_type == "laplace":
                return _EULER_GAMMA / (4.0 * math.pi) - math.log(sigma) / (
                    2.0 * math.pi
                )
            base_re = -(math.log(0.5 * param) + _EULER_GAMMA) / (2.0 * math.pi)
            s_val = (2.0 * math.log(sigma) - _EULER_GAMMA) / (4.0 * math.pi)
            coeff = 1.0
            z_tw = -zeta * t_w
            for m in range(1, p_rke):
                coeff *= z_tw / m
                s_val += coeff / (4.0 * math.pi * m)
            return base_re - s_val
        # dim == 3
        if kernel_type == "laplace":
            return 1.0 / (2.0 * (math.pi**1.5) * sigma)
        c0_re = (-param / (4.0 * math.pi)) if kernel_type == "yukawa" else 0.0
        s_val = -1.0 / (2.0 * (math.pi**1.5) * sigma)
        coeff = 1.0
        z_tw = -zeta * t_w
        for m in range(1, p_rke):
            coeff *= z_tw / m
            s_val += coeff / ((2 * m - 1) * 2.0 * (math.pi**1.5) * sigma)
        return c0_re - s_val

    def eval_kshort_untrunc_scalar(r: float) -> float:
        r = abs(r)
        if dim == 1 and kernel_type == "laplace":
            y = r / sigma
            return -0.5 * (
                r * float(special.erfc(y))
                - (sigma / math.sqrt(math.pi)) * math.exp(-y * y)
            )
        if kernel_type == "laplace":
            return _eval_rke_chi_m_scalar(r, t_w, dim, 0, gl_t, gl_w)
        total = 0.0
        coeff = 1.0
        z_tw = -zeta * t_w
        for m in range(p_rke):
            if m > 0:
                coeff *= z_tw / m
            total += coeff * _eval_rke_chi_m_scalar(r, t_w, dim, m, gl_t, gl_w)
        return total

    r_tab = max(2.0 * r_cut, 6.0 * sigma)

    def eval_ksmooth_re_scalar(r: float) -> float:
        r = abs(r)
        if r < 1e-12:
            return k_smooth_re_zero()
        if dim == 3 and kernel_type == "laplace":
            return float(special.erf(r / sigma) / (4.0 * math.pi * r))
        if dim == 1 and kernel_type == "laplace":
            y = r / sigma
            return -0.5 * (
                r * float(special.erf(y))
                + (sigma / math.sqrt(math.pi)) * math.exp(-y * y)
            )
        return float(
            _eval_full_real(r, dim=dim, kernel_type=kernel_type, param=param)
        ) - eval_kshort_untrunc_scalar(r)

    cheb_c, ks_re0 = _fit_cheb2_table(0.0, r_tab, eval_ksmooth_re_scalar, deg=48)
    if is_complex:
        im0 = float(_eval_helmholtz_imag(np.array([0.0]), dim=dim, param=param)[0])
        ks_zero: complex | float = complex(ks_re0, im0)
    else:
        ks_zero = ks_re0

    def eval_smooth_fn(r: np.ndarray) -> np.ndarray:
        r_arr = np.abs(np.asarray(r, dtype=np.float64))
        out_re = np.empty_like(r_arr)
        inside = r_arr < r_tab
        if np.any(inside):
            z = (2.0 / r_tab) * r_arr[inside] - 1.0
            out_re[inside] = chebval(z, cheb_c)
        if np.any(~inside):
            out_re[~inside] = _eval_full_real(
                r_arr[~inside], dim=dim, kernel_type=kernel_type, param=param
            )
        if is_complex:
            return out_re + 1j * _eval_helmholtz_imag(r_arr, dim=dim, param=param)
        return out_re

    def eval_short_fn(r: np.ndarray) -> np.ndarray:
        r_arr = np.abs(np.asarray(r, dtype=np.float64))
        out = np.zeros_like(r_arr)
        inside = (r_arr < r_cut) if dim == 1 else ((r_arr > 0.0) & (r_arr < r_cut))
        if np.any(inside):
            ri = r_arr[inside]
            z = (2.0 / r_tab) * ri - 1.0
            out[inside] = _eval_full_real(
                ri, dim=dim, kernel_type=kernel_type, param=param
            ) - chebval(z, cheb_c)
        return out

    def eval_full_fn(r: np.ndarray) -> np.ndarray:
        return eval_free_space_kernel(
            r, dim=dim, kernel_type=kernel_type, param=param
        )

    poly_c, poly_aux, horner_err = _fit_short_horner_envelope(
        dim=dim,
        kernel_type=kernel_type,
        r_cut=r_cut,
        param=param,
        poly_deg=poly_deg,
        eval_short_fn=eval_short_fn,
    )

    return WindowSplitSpec(
        dim=dim,
        kernel_type=kernel_type,
        window_kind="gaussian",
        r_cut=float(r_cut),
        param=float(param),
        beta=float(beta_gauss),
        is_complex=is_complex,
        k_smooth_zero=ks_zero,
        poly_coeffs=poly_c,
        poly_coeffs_aux=poly_aux,
        horner_err=horner_err,
        eval_smooth=eval_smooth_fn,
        eval_short=eval_short_fn,
        eval_full=eval_full_fn,
    )


def _fit_short_horner_envelope(
    *,
    dim: int,
    kernel_type: KernelKind,
    r_cut: float,
    param: float,
    poly_deg: int,
    eval_short_fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Fit monomial Horner polynomials for fast branchless short-range P2P.

    Forms:
    - **1D**: :math:`K_{\\mathrm{short}}(r) \\approx P(u)` on
      :math:`u = |x| / r_{\\mathrm{cut}} \\in [0, 1]`.
    - **2D**: :math:`K_{\\mathrm{short}}(r) \\approx -\\frac{1}{2\\pi}
      \\ln(u) P_{\\log}(u^2) + P_{\\mathrm{reg}}(u^2)` on
      :math:`u^2 = r^2 / r_{\\mathrm{cut}}^2`
      (smooth in :math:`u^2`, requiring zero ``sqrt`` in the inner P2P loop!).
    - **3D**: :math:`K_{\\mathrm{short}}(r) \\approx \\frac{1}{4\\pi r} P(u)`
      on :math:`u = r / r_{\\mathrm{cut}} \\in [0, 1]`.
    """
    u_fit = 0.5 * (np.asarray(chebpts1(poly_deg + 1), dtype=np.float64) + 1.0)
    u_test = np.linspace(1e-4, 1.0 - 1e-4, 300)

    if dim == 1:
        y_fit = eval_short_fn(u_fit * r_cut)
        cheb_c = chebfit(2.0 * u_fit - 1.0, y_fit, poly_deg)
        mono = _cheb_on_unit_to_monomial(cheb_c, poly_deg)
        y_true = eval_short_fn(u_test * r_cut)
        y_approx = np.polyval(mono[::-1], u_test)
        err = float(np.max(np.abs(y_true - y_approx)))
        return mono, None, err

    if dim == 3:
        r_fit = u_fit * r_cut
        y_fit = 4.0 * math.pi * r_fit * eval_short_fn(r_fit)
        cheb_c = chebfit(2.0 * u_fit - 1.0, y_fit, poly_deg)
        mono = _cheb_on_unit_to_monomial(cheb_c, poly_deg)
        r_test = u_test * r_cut
        y_true = 4.0 * math.pi * r_test * eval_short_fn(r_test)
        y_approx = np.polyval(mono[::-1], u_test)
        err = float(np.max(np.abs(y_true - y_approx)))
        return mono, None, err

    # dim == 2: exact logarithmic singularity factor P_log(u^2) is analytic:
    #   Laplace:   P_log(s) = 1
    #   Yukawa:    P_log(s) = I_0(mu * r_cut * sqrt(s))
    #   Helmholtz: P_log(s) = J_0(k * r_cut * sqrt(s))
    # Then R_reg(s) = K_short(r_cut * sqrt(s)) + (1/(2*pi)) * ln(sqrt(s)) * P_log(s)
    # is C^inf smooth in s = u^2 on [0, 1]!
    s_fit = u_fit  # Chebyshev-1 points on s in (0, 1)
    r_fit = r_cut * np.sqrt(s_fit)
    if kernel_type == "laplace":
        p_log_fit = np.ones_like(s_fit)
    elif kernel_type == "yukawa":
        p_log_fit = special.i0(param * r_fit)
    else:
        p_log_fit = special.j0(param * r_fit)
    p_reg_fit = eval_short_fn(r_fit) + (0.25 / math.pi) * np.log(s_fit) * p_log_fit

    cheb_log = chebfit(2.0 * s_fit - 1.0, p_log_fit, poly_deg)
    cheb_reg = chebfit(2.0 * s_fit - 1.0, p_reg_fit, poly_deg)
    mono_log = _cheb_on_unit_to_monomial(cheb_log, poly_deg)
    mono_reg = _cheb_on_unit_to_monomial(cheb_reg, poly_deg)

    s_test = u_test * u_test
    r_test = u_test * r_cut
    y_true = eval_short_fn(r_test)
    y_approx = -(0.25 / math.pi) * np.log(s_test) * np.polyval(
        mono_log[::-1], s_test
    ) + np.polyval(mono_reg[::-1], s_test)
    err = float(np.max(np.abs(y_true - y_approx)))
    return mono_log, mono_reg, err


# ---------------------------------------------------------------------------
# 5. Calibrated Parameter Selection & Public Factory
# ---------------------------------------------------------------------------


def select_window_parameters(
    dim: int,
    tol: float,
    *,
    kernel_type: KernelKind = "laplace",
    param_h: float = 0.0,
    window_kind: WindowKind = "pswf0",
) -> WindowParameterSelection:
    """Select calibrated ``(r_cut_ratio, q_ord, beta, poly_deg, q_far)`` for *tol*.

    Calibrated from Phase-1 adversarial face-touching and layer-potential
    sweeps across 1D/2D/3D Laplace, Yukawa, and Helmholtz kernels so the
    combined smooth proxy List 1 + micro-core short-range P2P + far-field
    ``TaylorM2L`` error stays below ``tol``.
    """
    if dim not in (1, 2, 3):
        raise ValueError(f"dim must be in (1, 2, 3), got {dim!r}")
    if tol <= 0.0 or tol >= 1.0:
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    if window_kind not in VALID_WINDOW_KINDS:
        raise ValueError(f"Unsupported window_kind={window_kind!r}")
    if kernel_type not in VALID_KERNEL_KINDS:
        raise ValueError(f"Unsupported kernel_type={kernel_type!r}")

    digits = max(2.0, -math.log10(tol))
    # Extra oscillatory/screening margin when param_h > 0
    extra_q = math.ceil(0.35 * abs(param_h)) if param_h > 0.5 else 0

    if window_kind == "gaussian":
        beta = float(special.erfcinv(max(1e-14, 0.25 * tol)))
        if digits <= 3.5:
            r_cut_ratio = 0.85
            q_ord = 8 + extra_q
            poly_deg = 10
            q_far = 4
        elif digits <= 6.5:
            r_cut_ratio = 1.00
            q_ord = 14 + extra_q
            poly_deg = 14
            q_far = 7
        else:
            r_cut_ratio = 1.00
            q_ord = 18 + extra_q
            poly_deg = 20
            q_far = 10
    elif digits <= 3.5:
        r_cut_ratio = 0.85
        q_ord = 8 + extra_q
        beta = 8.0
        poly_deg = 8
        q_far = 4
    elif digits <= 6.5:
        r_cut_ratio = 1.00
        q_ord = 12 + extra_q
        beta = 13.5
        poly_deg = 12
        q_far = 7
    else:
        r_cut_ratio = 1.00
        q_ord = 16 + extra_q
        beta = 20.0
        poly_deg = 18
        q_far = 10

    # For Helmholtz, avoid zeros of hat_rho(k * r_cut): keep k * r_cut <= 2.4
    if kernel_type == "helmholtz" and param_h > 0.0:
        max_rcut = 2.4 / param_h
        if max_rcut < r_cut_ratio:
            r_cut_ratio = max_rcut
            q_ord = max(q_ord, math.ceil(q_ord / max(r_cut_ratio, 0.1)))

    return WindowParameterSelection(
        dim=dim,
        tol=float(tol),
        window_kind=window_kind,
        r_cut_ratio=float(r_cut_ratio),
        q_ord=int(q_ord),
        beta=float(beta),
        poly_deg=int(poly_deg),
        q_far=int(q_far),
    )


def build_window_split(
    *,
    dim: int,
    kernel_type: KernelKind = "laplace",
    r_cut: float,
    window_kind: WindowKind = "pswf0",
    beta: float = 13.5,
    param: float = 0.0,
    poly_deg: int = 12,
    p_rke: int = 5,
) -> WindowSplitSpec:
    """Build an evaluatable leaf-scale kernel split :class:`WindowSplitSpec`.

    Parameters
    ----------
    dim:
        Spatial dimension (``1``, ``2``, or ``3``).
    kernel_type:
        ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
    r_cut:
        Physical cutoff radius :math:`r_{\\mathrm{cut}} > 0`.
    window_kind:
        ``"pswf0"``, ``"kb_i0"``, ``"kb_smooth"``, ``"kb_es"``, or ``"gaussian"``.
    beta:
        Window concentration parameter (:math:`c` for ``pswf0``, :math:`\\beta`
        for Kaiser--Bessel/ES, or :math:`r_{\\mathrm{cut}}/\\sigma` for Gaussian).
    param:
        Screening parameter :math:`\\mu` (Yukawa) or wavenumber :math:`k`
        (Helmholtz).
    poly_deg:
        Monomial Horner degree for the short-range micro-core kernel.
    p_rke:
        Number of windowed heat-kernel channels (Gaussian RKE only).
    """
    if dim not in (1, 2, 3):
        raise ValueError(f"dim must be in (1, 2, 3), got {dim!r}")
    if kernel_type not in VALID_KERNEL_KINDS:
        raise ValueError(f"Unsupported kernel_type={kernel_type!r}")
    if window_kind not in VALID_WINDOW_KINDS:
        raise ValueError(f"Unsupported window_kind={window_kind!r}")
    if r_cut <= 0.0:
        raise ValueError(f"r_cut must be positive, got {r_cut!r}")
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta!r}")

    if window_kind == "gaussian":
        return _build_gaussian_rke_split(
            dim=dim,
            kernel_type=kernel_type,
            r_cut=float(r_cut),
            beta_gauss=float(beta),
            param=float(param),
            poly_deg=int(poly_deg),
            p_rke=int(p_rke),
        )
    return _build_compact_split(
        dim=dim,
        kernel_type=kernel_type,
        r_cut=float(r_cut),
        window_kind=window_kind,
        beta=float(beta),
        param=float(param),
        poly_deg=int(poly_deg),
    )


__all__ = [
    "VALID_KERNEL_KINDS",
    "VALID_WINDOW_KINDS",
    "KernelKind",
    "WindowKind",
    "WindowParameterSelection",
    "WindowSplitSpec",
    "build_window_split",
    "eval_free_space_kernel",
    "select_window_parameters",
]
