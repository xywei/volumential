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
VALID_WINDOW_KINDS = frozenset({"pswf0", "kb_i0", "kb_smooth", "kb_es", "gaussian"})
VALID_KERNEL_KINDS = frozenset({"laplace", "yukawa", "helmholtz"})
_EG = 0.57721566490153286060651209008240243104215933593992
_GT = ((0.85, 8, 10, 4), (1.00, 14, 14, 7), (1.00, 18, 20, 10))
_CT = ((0.85, 8, 8.0, 8, 4), (1.00, 12, 13.5, 12, 7), (1.00, 16, 20.0, 18, 10))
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
def _validate(dim: int, ktype: str, wkind: str) -> None:
    if (dim not in (1, 2, 3) or ktype not in VALID_KERNEL_KINDS
            or wkind not in VALID_WINDOW_KINDS):
        raise ValueError(f"Unsupported {(dim, ktype, wkind)!r}")
def _eval_full_real(
    r: np.ndarray | float, *, dim: int, kernel_type: KernelKind, param: float
) -> np.ndarray:
    ra = np.asarray(r, float)
    if dim == 1:
        ar = np.abs(ra)
        return (-0.5 * ar if kernel_type == "laplace"
                else (np.exp(-param * ar) if kernel_type == "yukawa"
                      else -np.sin(param * ar)) / (2.0 * param))
    if dim == 2:
        return (-np.log(ra) / (2.0 * math.pi) if kernel_type == "laplace" else (
            special.k0(param * ra) / (2.0 * math.pi) if kernel_type == "yukawa"
            else -0.25 * special.y0(param * ra)))
    inv = 1.0 / (4.0 * math.pi * ra)
    return inv if kernel_type == "laplace" else inv * (
        np.exp(-param * ra) if kernel_type == "yukawa" else np.cos(param * ra)
    )
def _eval_helmholtz_imag(r: np.ndarray, *, dim: int, param: float) -> np.ndarray:
    if dim == 1:
        return np.cos(param * np.abs(r)) / (2.0 * param)
    return (0.25 * special.j0(param * r) if dim == 2
            else (param / (4.0 * math.pi)) * np.sinc(param * r / math.pi))
def eval_free_space_kernel(
    r: np.ndarray | float, *, dim: int, kernel_type: KernelKind, param: float = 0.0
) -> np.ndarray:
    """Evaluate the physical free-space Green's function :math:`K_\\zeta(r)`."""
    if dim not in (1, 2, 3) or kernel_type not in VALID_KERNEL_KINDS:
        raise ValueError(f"Unsupported dim={dim}, kernel_type={kernel_type!r}")
    if dim in (1, 2) and kernel_type in ("yukawa", "helmholtz") and param <= 0.0:
        raise ValueError(f"{dim}D {kernel_type.title()} requires param > 0")
    ra = np.asarray(r, float)
    re = _eval_full_real(ra, dim=dim, kernel_type=kernel_type, param=param)
    return (re + 1j * _eval_helmholtz_imag(ra, dim=dim, param=param)
            if kernel_type == "helmholtz" else re)
def _cheb_on_unit_to_monomial(cheb_c: np.ndarray, deg: int) -> np.ndarray:
    p = np.polynomial.Polynomial
    m = np.asarray(p(cheb2poly(cheb_c))(p([-1.0, 2.0])).coef, float)
    return np.ascontiguousarray(
        np.pad(m, (0, max(0, deg + 1 - len(m))))[: deg + 1], np.float64
    )
def _eval_mollifier_unnorm(u: np.ndarray, kind: str, beta: float) -> np.ndarray:
    ua = np.asarray(u, float)
    out, msk = np.zeros_like(ua), ua < 1.0
    um, s = ua[msk], np.sqrt(np.maximum(0.0, 1.0 - ua[msk] ** 2))
    eb = np.exp(beta * (s - 1.0))
    fns: dict[str, Callable[[], np.ndarray]] = {
        "pswf0": lambda: (special.pro_ang1(0, 0, beta, um)[0]
                          / special.pro_ang1(0, 0, beta, 0.0)[0]),
        "kb_i0": lambda: special.i0e(beta * s) * eb,
        "kb_smooth": lambda: s * special.i1e(beta * s) * eb,
        "kb_es": lambda: eb,
    }
    if kind not in fns:
        raise ValueError(f"Unsupported compact window kind: {kind!r}")
    out[msk] = fns[kind]()
    return out
def _finalize_window_split(
    dim: int, ktype: KernelKind, wkind: WindowKind, r_cut: float, r_tab: float,
    param: float, beta: float, pdeg: int, ks_fn: Callable[[float], float], cdeg: int,
) -> WindowSplitSpec:
    z = np.asarray(chebpts2(cdeg + 1), float)
    vals = np.array([ks_fn(0.5 * r_tab * (x + 1.0)) for x in z])
    w, k = np.ones(cdeg + 1), np.arange(cdeg + 1, dtype=float)
    w[0] = w[-1] = 0.5
    cc = (2.0 / cdeg) * (
        np.cos(k[:, None] * np.arccos(np.clip(z, -1.0, 1.0))[None]) @ (w * vals)
    )
    cc[0], cc[-1], is_c = 0.5 * cc[0], 0.5 * cc[-1], ktype == "helmholtz"
    kz: complex | float = (
        complex(float(vals[0]), float(_eval_helmholtz_imag(
            np.array([0.0]), dim=dim, param=param
        )[0])) if is_c else float(vals[0])
    )
    evr = lambda x: _eval_full_real(x, dim=dim, kernel_type=ktype, param=param)  # noqa: E731
    def ev_sm(r: np.ndarray) -> np.ndarray:
        ra = np.abs(np.asarray(r, float))
        ore, ins = np.empty_like(ra), ra < r_tab
        if np.any(ins):
            ore[ins] = chebval((2.0 / r_tab) * ra[ins] - 1.0, cc)
        if np.any(~ins):
            ore[~ins] = evr(ra[~ins])
        return (ore + 1j * _eval_helmholtz_imag(ra, dim=dim, param=param)
                if is_c else ore)
    def ev_sh(r: np.ndarray) -> np.ndarray:
        ra = np.abs(np.asarray(r, float))
        out, ins = np.zeros_like(ra), (
            (ra < r_cut) if dim == 1 else ((ra > 0.0) & (ra < r_cut))
        )
        if np.any(ins):
            out[ins] = evr(ra[ins]) - chebval((2.0 / r_tab) * ra[ins] - 1.0, cc)
        return out
    uf, ut = (0.5 * (np.asarray(chebpts1(pdeg + 1), float) + 1.0),
              np.linspace(1e-4, 1.0 - 1e-4, 300))
    fit = lambda y: _cheb_on_unit_to_monomial(chebfit(2.0 * uf - 1.0, y, pdeg), pdeg)  # noqa: E731
    if dim in (1, 3):
        sc = (lambda r: 1.0) if dim == 1 else (lambda r: 4.0 * math.pi * r)
        pc, pa = fit(sc(uf * r_cut) * ev_sh(uf * r_cut)), None
        herr = float(np.max(np.abs(
            sc(ut * r_cut) * ev_sh(ut * r_cut) - np.polyval(pc[::-1], ut)
        )))
    else:
        rf = r_cut * np.sqrt(uf)
        pl = (np.ones_like(uf) if ktype == "laplace"
              else (special.i0(param * rf) if ktype == "yukawa"
                    else special.j0(param * rf)))
        pc = fit(pl)
        pa = fit(ev_sh(rf) + (0.25 / math.pi) * np.log(uf) * pl)
        st = ut * ut
        herr = float(np.max(np.abs(
            ev_sh(ut * r_cut) + (0.25 / math.pi) * np.log(st)
            * np.polyval(pc[::-1], st) - np.polyval(pa[::-1], st)
        )))
    return WindowSplitSpec(
        dim, ktype, wkind, float(r_cut), float(param), float(beta), is_c, kz, pc, pa,
        herr, ev_sm, ev_sh,
        lambda r: eval_free_space_kernel(r, dim=dim, kernel_type=ktype, param=param),
    )
def _build_compact_split(
    dim: int, ktype: KernelKind, r_cut: float, wkind: WindowKind,
    beta: float, param: float, pdeg: int, n_quad: int = 96,
) -> WindowSplitSpec:
    gl_t, gl_w = leggauss(n_quad)
    t01, w01, s_d = (0.5 * (gl_t + 1.0), 0.5 * gl_w,
                     (2.0, 2.0 * math.pi, 4.0 * math.pi)[dim - 1])
    def _ri(s: np.ndarray) -> np.ndarray:
        if ktype == "laplace":
            return np.ones_like(s)
        ps = param * s
        if dim == 1:
            return np.cosh(ps) if ktype == "yukawa" else np.cos(ps)
        if dim == 2:
            return special.i0(ps) if ktype == "yukawa" else special.j0(ps)
        return (np.where(ps < 1e-8, 1.0 + ps * ps / 6.0,
                         np.sinh(ps) / np.where(ps < 1e-8, 1.0, ps))
                if ktype == "yukawa" else np.sinc(ps / math.pi))
    norm = float(np.sum(w01 * (t01 ** (dim - 1)) * _ri(r_cut * t01)
                        * _eval_mollifier_unnorm(t01, wkind, beta)))
    if abs(norm) < 1e-12:
        raise ValueError(f"Degenerate mollifier hat_rho={norm:.3e}")
    rsc = 1.0 / (s_d * (r_cut**dim) * norm)
    evr = lambda x: _eval_full_real(x, dim=dim, kernel_type=ktype, param=param)  # noqa: E731
    def _ks(r: float) -> float:
        r = abs(r)
        if r >= r_cut:
            return float(evr(r))
        si, wi, dr = 0.5 * r * (gl_t + 1.0), 0.5 * r * gl_w, 0.5 * (r_cut - r)
        so, wo = dr * gl_t + 0.5 * (r_cut + r), dr * gl_w
        ri_s = lambda s: rsc * _eval_mollifier_unnorm(s / r_cut, wkind, beta)  # noqa: E731
        ti = 0.0 if r == 0.0 else (
            s_d * float(evr(r)) * float(
                np.sum(wi * ri_s(si) * (si ** (dim - 1)) * _ri(si))
            )
        )
        return ti + float(_ri(np.array([r]))[0]) * float(np.sum(
            wo * ri_s(so) * (so ** (dim - 1)) * s_d * evr(so)
        ))
    return _finalize_window_split(
        dim, ktype, wkind, r_cut, r_cut, param, beta, pdeg, _ks, 36
    )
def _eval_rke_chi_m(
    r: float, t_w: float, dim: int, m: int, gt: np.ndarray, gw: np.ndarray
) -> float:
    sig, u = 2.0 * math.sqrt(t_w), 0.5 * (gt + 1.0)
    y = abs(r) / sig
    if dim == 1:
        return (sig / (2.0 * math.sqrt(math.pi))) * float(
            np.sum(0.5 * gw * (u ** (2 * m)) * np.exp(-(y * y) / (u * u)))
        )
    if dim == 2:
        return float(special.expn(m + 1, y * y) / (4.0 * math.pi))
    if m == 0:
        return float(special.erfc(y) / (4.0 * math.pi * r))
    tau = 6.0 * (gt + 1.0)
    val = (float(np.sum(0.5 * gw * (u ** (2 * m - 2)) * np.exp(-(y * y) / (u * u))))
           if y <= 2.5 else math.exp(-(y * y)) * float(np.sum(
               6.0 * gw * (y ** (2 * m - 1)) / ((y + tau) ** (2 * m))
               * np.exp(-2.0 * y * tau - tau * tau)
           )))
    return val / (2.0 * (math.pi**1.5) * sig)
def _build_gaussian_rke_split(
    dim: int, ktype: KernelKind, r_cut: float, beta_g: float,
    param: float, pdeg: int, p_rke: int = 5,
) -> WindowSplitSpec:
    sig, t_w = r_cut / beta_g, 0.25 * (r_cut / beta_g) ** 2
    zeta = (0.0 if ktype == "laplace"
            else (param**2 if ktype == "yukawa" else -param**2))
    gt, gw, cs = *leggauss(64), [1.0]
    for m in range(1, p_rke):
        cs.append(cs[-1] * (-zeta * t_w) / m)
    def _k0() -> float:
        if dim == 1:
            return -0.5 * sig / math.sqrt(math.pi) if ktype == "laplace" else (
                ((1.0 / (2.0 * param)) if ktype == "yukawa" else 0.0) - sum(
                    cs[m] * sig / (2.0 * math.sqrt(math.pi) * (2 * m + 1))
                    for m in range(p_rke)))
        if dim == 2:
            if ktype == "laplace":
                return (_EG - 2.0 * math.log(sig)) / (4.0 * math.pi)
            return (-(math.log(0.5 * param) + _EG) / (2.0 * math.pi)
                    - (2.0 * math.log(sig) - _EG) / (4.0 * math.pi)
                    - sum(cs[m] / (4.0 * math.pi * m) for m in range(1, p_rke)))
        c_s = 1.0 / (2.0 * (math.pi**1.5) * sig)
        return c_s if ktype == "laplace" else (
            ((-param / (4.0 * math.pi)) if ktype == "yukawa" else 0.0)
            + c_s * (1.0 - sum(cs[m] / (2 * m - 1) for m in range(1, p_rke))))
    def _ks(r: float) -> float:
        r = abs(r)
        if r < 1e-12:
            return _k0()
        if dim == 3 and ktype == "laplace":
            return float(special.erf(r / sig) / (4.0 * math.pi * r))
        if dim == 1 and ktype == "laplace":
            y = r / sig
            return -0.5 * (r * float(special.erf(y))
                           + (sig / math.sqrt(math.pi)) * math.exp(-y * y))
        ksh = (_eval_rke_chi_m(r, t_w, dim, 0, gt, gw) if ktype == "laplace"
               else sum(cs[m] * _eval_rke_chi_m(r, t_w, dim, m, gt, gw)
                        for m in range(p_rke)))
        return float(
            _eval_full_real(r, dim=dim, kernel_type=ktype, param=param)
        ) - ksh
    return _finalize_window_split(
        dim, ktype, "gaussian", r_cut, max(2.0 * r_cut, 6.0 * sig),
        param, beta_g, pdeg, _ks, 48,
    )
def select_window_parameters(
    dim: int, tol: float, *, kernel_type: KernelKind = "laplace",
    param_h: float = 0.0, window_kind: WindowKind = "pswf0",
) -> WindowParameterSelection:
    """Select calibrated ``(r_cut_ratio, q_ord, beta, poly_deg, q_far)``."""
    _validate(dim, kernel_type, window_kind)
    if not (0.0 < tol < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    d = max(2.0, -math.log10(tol))
    t = 0 if d <= 3.5 else (1 if d <= 6.5 else 2)
    ex = math.ceil(0.35 * abs(param_h)) if param_h > 0.5 else 0
    if window_kind == "gaussian":
        rr, qb, pd, qf = _GT[t]
        beta = float(special.erfcinv(max(1e-14, 0.25 * tol)))
    else:
        rr, qb, beta, pd, qf = _CT[t]
    qo = qb + ex
    if kernel_type == "helmholtz" and param_h > 0.0 and (2.4 / param_h) < rr:
        rr, qo = 2.4 / param_h, max(qo, math.ceil(qo / max(2.4 / param_h, 0.1)))
    return WindowParameterSelection(
        dim, float(tol), window_kind, float(rr), int(qo), float(beta), int(pd),
        int(qf),
    )
def build_window_split(
    *, dim: int, kernel_type: KernelKind = "laplace", r_cut: float,
    window_kind: WindowKind = "pswf0", beta: float = 13.5, param: float = 0.0,
    poly_deg: int = 12, p_rke: int = 5,
) -> WindowSplitSpec:
    """Build an evaluatable leaf-scale kernel split :class:`WindowSplitSpec`."""
    _validate(dim, kernel_type, window_kind)
    if r_cut <= 0.0 or beta <= 0.0:
        raise ValueError(f"r_cut and beta must be positive, got {(r_cut, beta)!r}")
    if window_kind == "gaussian":
        return _build_gaussian_rke_split(
            dim, kernel_type, float(r_cut), float(beta), float(param),
            int(poly_deg), int(p_rke),
        )
    return _build_compact_split(
        dim, kernel_type, float(r_cut), window_kind, float(beta), float(param),
        int(poly_deg),
    )
__all__ = [
    "VALID_KERNEL_KINDS", "VALID_WINDOW_KINDS", "KernelKind", "WindowKind",
    "WindowParameterSelection", "WindowSplitSpec", "build_window_split",
    "eval_free_space_kernel", "select_window_parameters",
]
