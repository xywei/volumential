# SPDX-License-Identifier: MIT
"""Leaf-scale kernel splitting windows for the Wave-13 unified box-code engine."""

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
_GAUSS_TIERS: tuple[tuple[float, int, int, int], ...] = (
    (0.85, 8, 10, 4),
    (1.00, 14, 14, 7),
    (1.00, 18, 20, 10),
)
_COMPACT_TIERS: tuple[tuple[float, int, float, int, int], ...] = (
    (0.85, 8, 8.0, 8, 4),
    (1.00, 12, 13.5, 12, 7),
    (1.00, 16, 20.0, 18, 10),
)


@dataclass(frozen=True)
class WindowParameterSelection:
    """Calibrated window, proxy-grid, and short-range Horner parameters."""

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
    """Evaluatable leaf-scale smooth + short-range kernel split."""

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


def _validate_window_args(dim: int, kernel_type: str, window_kind: str) -> None:
    """Validate ``(dim, kernel_type, window_kind)``."""
    if dim not in (1, 2, 3):
        raise ValueError(f"dim must be in (1, 2, 3), got {dim!r}")
    if kernel_type not in VALID_KERNEL_KINDS:
        raise ValueError(f"Unsupported kernel_type={kernel_type!r}")
    if window_kind not in VALID_WINDOW_KINDS:
        raise ValueError(f"Unsupported window_kind={window_kind!r}")


def _eval_full_real(
    r: np.ndarray | float, *, dim: int, kernel_type: KernelKind, param: float
) -> np.ndarray:
    """Evaluate the real part of :math:`K_\\zeta(r)`."""
    r_arr = np.asarray(r, dtype=np.float64)
    if dim == 1:
        ar = np.abs(r_arr)
        if kernel_type == "laplace":
            return -0.5 * ar
        if kernel_type == "yukawa":
            return np.exp(-param * ar) / (2.0 * param)
        return -np.sin(param * ar) / (2.0 * param)
    if dim == 2:
        if kernel_type == "laplace":
            return -np.log(r_arr) / (2.0 * math.pi)
        if kernel_type == "yukawa":
            return special.k0(param * r_arr) / (2.0 * math.pi)
        return -0.25 * special.y0(param * r_arr)
    inv_4pir = 1.0 / (4.0 * math.pi * r_arr)
    if kernel_type == "laplace":
        return inv_4pir
    return inv_4pir * (
        np.exp(-param * r_arr) if kernel_type == "yukawa" else np.cos(param * r_arr)
    )


def _eval_helmholtz_imag(r: np.ndarray, *, dim: int, param: float) -> np.ndarray:
    """Evaluate the globally smooth imaginary part of the Helmholtz kernel."""
    if dim == 1:
        return np.cos(param * np.abs(r)) / (2.0 * param)
    if dim == 2:
        return 0.25 * special.j0(param * r)
    return (param / (4.0 * math.pi)) * np.sinc(param * r / math.pi)


def eval_free_space_kernel(
    r: np.ndarray | float,
    *,
    dim: int,
    kernel_type: KernelKind,
    param: float = 0.0,
) -> np.ndarray:
    """Evaluate the physical free-space Green's function :math:`K_\\zeta(r)`."""
    if dim not in (1, 2, 3) or kernel_type not in VALID_KERNEL_KINDS:
        raise ValueError(f"Unsupported dim={dim}, kernel_type={kernel_type!r}")
    if dim in (1, 2) and kernel_type in ("yukawa", "helmholtz") and param <= 0.0:
        raise ValueError(f"{dim}D {kernel_type.title()} requires param > 0")
    r_arr = np.asarray(r, dtype=np.float64)
    re = _eval_full_real(r_arr, dim=dim, kernel_type=kernel_type, param=param)
    if kernel_type == "helmholtz":
        return re + 1j * _eval_helmholtz_imag(r_arr, dim=dim, param=param)
    return re


def _fit_cheb2_table(
    a: float, b: float, fn: Callable[[float], float], deg: int = 36
) -> tuple[np.ndarray, float]:
    """Fit a Chebyshev-2 Clenshaw interpolant on ``[a, b]`` via exact DCT-I."""
    z = np.asarray(chebpts2(deg + 1), dtype=np.float64)
    vals = np.array(
        [fn(float(0.5 * (b - a) * x + 0.5 * (a + b))) for x in z], dtype=np.float64
    )
    k = np.arange(deg + 1, dtype=np.float64)
    w = np.ones(deg + 1, dtype=np.float64)
    w[0] = w[-1] = 0.5
    coeffs = (2.0 / deg) * (
        np.cos(k[:, None] * np.arccos(np.clip(z, -1.0, 1.0))[None, :]) @ (w * vals)
    )
    coeffs[0] *= 0.5
    coeffs[-1] *= 0.5
    return coeffs, float(vals[0])


def _cheb_on_unit_to_monomial(cheb_c: np.ndarray, deg: int) -> np.ndarray:
    """Convert Chebyshev coeffs on ``z = 2*u - 1`` to monomials in ``u``."""
    p_u = np.polynomial.Polynomial(cheb2poly(cheb_c))(
        np.polynomial.Polynomial([-1.0, 2.0])
    )
    mono = np.asarray(p_u.coef, dtype=np.float64)
    if len(mono) < deg + 1:
        mono = np.pad(mono, (0, deg + 1 - len(mono)))
    return np.ascontiguousarray(mono[: deg + 1], dtype=np.float64)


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


def _sinhc(x: np.ndarray) -> np.ndarray:
    """Evaluate ``sinh(x) / x`` safely near ``x = 0``."""
    return np.where(
        x < 1e-8, 1.0 + x * x / 6.0, np.sinh(x) / np.where(x < 1e-8, 1.0, x)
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
    """Fit monomial Horner polynomials for fast branchless short-range P2P."""
    u_fit = 0.5 * (np.asarray(chebpts1(poly_deg + 1), dtype=np.float64) + 1.0)
    u_test = np.linspace(1e-4, 1.0 - 1e-4, 300)
    if dim in (1, 3):
        scale = (lambda r: 1.0) if dim == 1 else (lambda r: 4.0 * math.pi * r)
        r_fit, r_test = u_fit * r_cut, u_test * r_cut
        mono = _cheb_on_unit_to_monomial(
            chebfit(
                2.0 * u_fit - 1.0, scale(r_fit) * eval_short_fn(r_fit), poly_deg
            ),
            poly_deg,
        )
        y_true = scale(r_test) * eval_short_fn(r_test)
        return (
            mono,
            None,
            float(np.max(np.abs(y_true - np.polyval(mono[::-1], u_test)))),
        )

    r_fit = r_cut * np.sqrt(u_fit)
    p_log = (
        np.ones_like(u_fit)
        if kernel_type == "laplace"
        else (
            special.i0(param * r_fit)
            if kernel_type == "yukawa"
            else special.j0(param * r_fit)
        )
    )
    p_reg = eval_short_fn(r_fit) + (0.25 / math.pi) * np.log(u_fit) * p_log
    m_log = _cheb_on_unit_to_monomial(
        chebfit(2.0 * u_fit - 1.0, p_log, poly_deg), poly_deg
    )
    m_reg = _cheb_on_unit_to_monomial(
        chebfit(2.0 * u_fit - 1.0, p_reg, poly_deg), poly_deg
    )
    s_t = u_test * u_test
    y_ap = -(0.25 / math.pi) * np.log(s_t) * np.polyval(
        m_log[::-1], s_t
    ) + np.polyval(m_reg[::-1], s_t)
    return m_log, m_reg, float(np.max(np.abs(eval_short_fn(u_test * r_cut) - y_ap)))


def _finalize_window_split(
    *,
    dim: int,
    kernel_type: KernelKind,
    window_kind: WindowKind,
    r_cut: float,
    r_tab: float,
    param: float,
    beta: float,
    poly_deg: int,
    eval_ksmooth_re_scalar: Callable[[float], float],
    cheb_deg: int,
) -> WindowSplitSpec:
    """Tabulate smooth real part, fit short-range Horner envelope, and pack spec."""
    cheb_c, ks_re0 = _fit_cheb2_table(
        0.0, r_tab, eval_ksmooth_re_scalar, deg=cheb_deg
    )
    is_cplx = kernel_type == "helmholtz"
    ks_zero: complex | float = (
        complex(
            ks_re0,
            float(_eval_helmholtz_imag(np.array([0.0]), dim=dim, param=param)[0]),
        )
        if is_cplx
        else ks_re0
    )

    def eval_smooth_fn(r: np.ndarray) -> np.ndarray:
        r_arr = np.abs(np.asarray(r, dtype=np.float64))
        out_re = np.empty_like(r_arr)
        ins = r_arr < r_tab
        if np.any(ins):
            out_re[ins] = chebval((2.0 / r_tab) * r_arr[ins] - 1.0, cheb_c)
        if np.any(~ins):
            out_re[~ins] = _eval_full_real(
                r_arr[~ins], dim=dim, kernel_type=kernel_type, param=param
            )
        return (
            out_re + 1j * _eval_helmholtz_imag(r_arr, dim=dim, param=param)
            if is_cplx
            else out_re
        )

    def eval_short_fn(r: np.ndarray) -> np.ndarray:
        r_arr = np.abs(np.asarray(r, dtype=np.float64))
        out = np.zeros_like(r_arr)
        ins = (r_arr < r_cut) if dim == 1 else ((r_arr > 0.0) & (r_arr < r_cut))
        if np.any(ins):
            ri = r_arr[ins]
            out[ins] = _eval_full_real(
                ri, dim=dim, kernel_type=kernel_type, param=param
            ) - chebval((2.0 / r_tab) * ri - 1.0, cheb_c)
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
        is_complex=is_cplx,
        k_smooth_zero=ks_zero,
        poly_coeffs=poly_c,
        poly_coeffs_aux=poly_aux,
        horner_err=horner_err,
        eval_smooth=eval_smooth_fn,
        eval_short=eval_short_fn,
        eval_full=eval_full_fn,
    )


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
    t01, w01 = 0.5 * (gl_t + 1.0), 0.5 * gl_w
    pr = param * r_cut * t01
    if kernel_type == "laplace":
        fac = np.ones_like(t01)
    elif dim == 1:
        fac = np.cosh(pr) if kernel_type == "yukawa" else np.cos(pr)
    elif dim == 2:
        fac = special.i0(pr) if kernel_type == "yukawa" else special.j0(pr)
    else:
        fac = _sinhc(pr) if kernel_type == "yukawa" else np.sinc(pr / math.pi)
    norm = float(
        np.sum(
            w01
            * (t01 ** (dim - 1))
            * fac
            * _eval_mollifier_unnorm(t01, window_kind, beta)
        )
    )
    if abs(norm) < 1e-12:
        raise ValueError(
            f"Degenerate mollifier Fourier weight hat_rho={norm:.3e} "
            f"at param*r_cut={param * r_cut:.3f}"
        )
    rho_scale = 1.0 / (
        (2.0, 2.0 * math.pi, 4.0 * math.pi)[dim - 1] * (r_cut**dim) * norm
    )

    def rho_fn(s: np.ndarray) -> np.ndarray:
        return rho_scale * _eval_mollifier_unnorm(s / r_cut, window_kind, beta)

    def eval_ksmooth_re_scalar(r: float) -> float:
        r = abs(r)
        if r >= r_cut:
            return float(
                _eval_full_real(r, dim=dim, kernel_type=kernel_type, param=param)
            )
        s_in = 0.5 * r * (gl_t + 1.0)
        w_in = 0.5 * r * gl_w * rho_fn(s_in)
        s_out = 0.5 * (r_cut - r) * gl_t + 0.5 * (r_cut + r)
        w_out = 0.5 * (r_cut - r) * gl_w * rho_fn(s_out)
        if dim == 1:
            if kernel_type == "laplace":
                return -r * float(np.sum(w_in)) - float(np.sum(w_out * s_out))
            if kernel_type == "yukawa":
                return (
                    math.exp(-param * r)
                    * float(np.sum(w_in * np.cosh(param * s_in)))
                    + math.cosh(param * r)
                    * float(np.sum(w_out * np.exp(-param * s_out)))
                ) / param
            return (
                -math.sin(param * r) * float(np.sum(w_in * np.cos(param * s_in)))
                - math.cos(param * r) * float(np.sum(w_out * np.sin(param * s_out)))
            ) / param
        if dim == 2:
            if kernel_type == "laplace":
                t_in = 0.0 if r == 0.0 else -math.log(r) * float(np.sum(w_in * s_in))
                return t_in - float(np.sum(w_out * s_out * np.log(s_out)))
            if kernel_type == "yukawa":
                t_in = (
                    0.0
                    if r == 0.0
                    else float(special.k0(param * r))
                    * float(np.sum(w_in * s_in * special.i0(param * s_in)))
                )
                return t_in + float(special.i0(param * r)) * float(
                    np.sum(w_out * s_out * special.k0(param * s_out))
                )
            t_in = (
                0.0
                if r == 0.0
                else (-0.5 * math.pi * float(special.y0(param * r)))
                * float(np.sum(w_in * s_in * special.j0(param * s_in)))
            )
            return t_in - (0.5 * math.pi * float(special.j0(param * r))) * float(
                np.sum(w_out * s_out * special.y0(param * s_out))
            )
        if kernel_type == "laplace":
            return (
                0.0 if r == 0.0 else float(np.sum(w_in * (s_in**2))) / r
            ) + float(np.sum(w_out * s_out))
        is_yuk = kernel_type == "yukawa"
        if r == 0.0:
            t_in, rad_r = 0.0, 1.0
        elif is_yuk:
            t_in = (math.exp(-param * r) / r) * float(
                np.sum(w_in * (s_in**2) * _sinhc(param * s_in))
            )
            rad_r = math.sinh(param * r) / (param * r)
        else:
            t_in = (math.cos(param * r) / r) * float(
                np.sum(w_in * (s_in**2) * np.sinc((param / math.pi) * s_in))
            )
            rad_r = float(np.sinc(param * r / math.pi))
        out_fac = np.exp(-param * s_out) if is_yuk else np.cos(param * s_out)
        return t_in + rad_r * float(np.sum(w_out * s_out * out_fac))

    return _finalize_window_split(
        dim=dim,
        kernel_type=kernel_type,
        window_kind=window_kind,
        r_cut=r_cut,
        r_tab=r_cut,
        param=param,
        beta=beta,
        poly_deg=poly_deg,
        eval_ksmooth_re_scalar=eval_ksmooth_re_scalar,
        cheb_deg=36,
    )


def _eval_rke_chi_m_scalar(
    r: float, t_w: float, dim: int, m: int, gl_t: np.ndarray, gl_w: np.ndarray
) -> float:
    """Evaluate windowed heat-kernel channel :math:`\\tilde{\\chi}_m(r; t_w)`."""
    sigma = 2.0 * math.sqrt(t_w)
    y = abs(r) / sigma
    if dim == 1:
        u = 0.5 * (gl_t + 1.0)
        val = float(np.sum(0.5 * gl_w * (u ** (2 * m)) * np.exp(-(y * y) / (u * u))))
        return (sigma / (2.0 * math.sqrt(math.pi))) * val
    if dim == 2:
        return float(special.expn(m + 1, y * y) / (4.0 * math.pi))
    if m == 0:
        return float(special.erfc(y) / (4.0 * math.pi * r))
    if y <= 2.5:
        u = 0.5 * (gl_t + 1.0)
        val = float(
            np.sum(0.5 * gl_w * (u ** (2 * m - 2)) * np.exp(-(y * y) / (u * u)))
        )
    else:
        tau = 6.0 * (gl_t + 1.0)
        val = math.exp(-(y * y)) * float(
            np.sum(
                6.0
                * gl_w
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
    cs = [1.0]
    for m in range(1, p_rke):
        cs.append(cs[-1] * (-zeta * t_w) / m)

    def k_smooth_re_zero() -> float:
        if dim == 1:
            if kernel_type == "laplace":
                return -0.5 * sigma / math.sqrt(math.pi)
            base = (1.0 / (2.0 * param)) if kernel_type == "yukawa" else 0.0
            return base - sum(
                cs[m] * (sigma / (2.0 * math.sqrt(math.pi) * (2 * m + 1)))
                for m in range(p_rke)
            )
        if dim == 2:
            if kernel_type == "laplace":
                return _EULER_GAMMA / (4.0 * math.pi) - math.log(sigma) / (
                    2.0 * math.pi
                )
            base = -(math.log(0.5 * param) + _EULER_GAMMA) / (2.0 * math.pi)
            return base - (
                (2.0 * math.log(sigma) - _EULER_GAMMA) / (4.0 * math.pi)
                + sum(cs[m] / (4.0 * math.pi * m) for m in range(1, p_rke))
            )
        if kernel_type == "laplace":
            return 1.0 / (2.0 * (math.pi**1.5) * sigma)
        c0 = (-param / (4.0 * math.pi)) if kernel_type == "yukawa" else 0.0
        return c0 - (
            -1.0 / (2.0 * (math.pi**1.5) * sigma)
            + sum(
                cs[m] / ((2 * m - 1) * 2.0 * (math.pi**1.5) * sigma)
                for m in range(1, p_rke)
            )
        )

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
        k_short = (
            _eval_rke_chi_m_scalar(r, t_w, dim, 0, gl_t, gl_w)
            if kernel_type == "laplace"
            else sum(
                cs[m] * _eval_rke_chi_m_scalar(r, t_w, dim, m, gl_t, gl_w)
                for m in range(p_rke)
            )
        )
        return (
            float(_eval_full_real(r, dim=dim, kernel_type=kernel_type, param=param))
            - k_short
        )

    return _finalize_window_split(
        dim=dim,
        kernel_type=kernel_type,
        window_kind="gaussian",
        r_cut=r_cut,
        r_tab=max(2.0 * r_cut, 6.0 * sigma),
        param=param,
        beta=beta_gauss,
        poly_deg=poly_deg,
        eval_ksmooth_re_scalar=eval_ksmooth_re_scalar,
        cheb_deg=48,
    )


def select_window_parameters(
    dim: int,
    tol: float,
    *,
    kernel_type: KernelKind = "laplace",
    param_h: float = 0.0,
    window_kind: WindowKind = "pswf0",
) -> WindowParameterSelection:
    """Select calibrated ``(r_cut_ratio, q_ord, beta, poly_deg, q_far)``."""
    _validate_window_args(dim, kernel_type, window_kind)
    if tol <= 0.0 or tol >= 1.0:
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    digits = max(2.0, -math.log10(tol))
    tier = 0 if digits <= 3.5 else (1 if digits <= 6.5 else 2)
    extra_q = math.ceil(0.35 * abs(param_h)) if param_h > 0.5 else 0
    if window_kind == "gaussian":
        r_cut_ratio, q_base, poly_deg, q_far = _GAUSS_TIERS[tier]
        beta = float(special.erfcinv(max(1e-14, 0.25 * tol)))
    else:
        r_cut_ratio, q_base, beta, poly_deg, q_far = _COMPACT_TIERS[tier]
    q_ord = q_base + extra_q
    if (
        kernel_type == "helmholtz"
        and param_h > 0.0
        and (2.4 / param_h) < r_cut_ratio
    ):
        r_cut_ratio = 2.4 / param_h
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
    """Build an evaluatable leaf-scale kernel split :class:`WindowSplitSpec`."""
    _validate_window_args(dim, kernel_type, window_kind)
    if r_cut <= 0.0:
        raise ValueError(f"r_cut must be positive, got {r_cut!r}")
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta!r}")
    if window_kind == "gaussian":
        return _build_gaussian_rke_split(
            dim,
            kernel_type,
            float(r_cut),
            float(beta),
            float(param),
            int(poly_deg),
            int(p_rke),
        )
    return _build_compact_split(
        dim,
        kernel_type,
        float(r_cut),
        window_kind,
        float(beta),
        float(param),
        int(poly_deg),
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
