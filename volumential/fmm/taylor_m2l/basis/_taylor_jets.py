# SPDX-License-Identifier: MIT
"""Exact multivariate Taylor derivative jets, direct evaluation, and M2L."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.fmm.taylor_m2l.basis._kernel_parser import (
    ParsedTaylorKernel,
    parse_taylor_kernel,
)
from volumential.fmm.taylor_m2l.basis._polynomial import (
    TaylorBasisSpec,
    _canonical_full_multi_indices,
)


def _dec(idx: tuple[int, ...], ax: int, step: int = 1) -> tuple[int, ...]:
    lst = list(idx)
    lst[ax] -= step
    return tuple(lst)

def _setup_3d_jet(d_arr: Any, md: int, dt: Any = float) -> tuple[Any, ...]:
    dc = [np.ascontiguousarray(d_arr[:, k], float) for k in range(3)]
    r2 = dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]
    f = np.zeros((md + 1,) * 3 + (int(d_arr.shape[0]),), dt)
    return dc, np.sqrt(r2), 1.0 / r2, f

def _iter_3d_mi(md: int) -> Any:
    for idx in _canonical_full_multi_indices(md, dim=3)[1:]:
        k = 0 if idx[0] else (1 if idx[1] else 2)
        yield idx, k, idx[k]

def _sub_tail_3d(
    acc: Any, f: Any, idx: tuple[int, int, int], dc: list[Any], k: int, c: int
) -> Any:
    for j in range(k + 1, 3):
        if idx[j] >= 1:
            acc = acc - (2.0 * c) * dc[j] * f[_dec(idx, j)]
        if idx[j] >= 2:
            acc = acc - float(c) * f[_dec(idx, j, 2)]
    return acc

def _taylor_power_r_batch(d_arr: Any, md: int, ps: float, sc: float) -> np.ndarray:
    dc, r, ir2, f = _setup_3d_jet(d_arr, md)
    f[0, 0, 0], s = sc * (r ** ps), float(ps)
    for idx, k, c in _iter_3d_mi(md):
        acc = (s - 2.0 * (c - 1)) * dc[k] * f[_dec(idx, k)]
        if c >= 2:
            acc = acc + (s - (c - 2)) * f[_dec(idx, k, 2)]
        f[idx] = _sub_tail_3d(acc, f, idx, dc, k, c) * (ir2 / c)
    return f

def _taylor_exp_over_r_batch(d_arr: Any, md: int, al: float | complex) -> np.ndarray:
    dt = np.complex128 if (isinstance(al, complex) and al.imag) else float
    dc, r, ir2, f = _setup_3d_jet(d_arr, md, dt)
    g = np.zeros_like(f)
    g[0, 0, 0] = (0.25 / math.pi) * np.exp(al * r)
    f[0, 0, 0] = g[0, 0, 0] / r
    for idx, k, c in _iter_3d_mi(md):
        t1 = _dec(idx, k)
        ga, acc = dc[k] * f[t1], al * dc[k] * g[t1] - (2 * c - 1) * dc[k] * f[t1]
        if c >= 2:
            t2 = _dec(idx, k, 2)
            ga, acc = ga + f[t2], acc + al * g[t2] - (c - 1) * f[t2]
        g[idx] = (al / c) * ga
        f[idx] = _sub_tail_3d(acc, f, idx, dc, k, c) * (ir2 / c)
    return f

def _deriv1_shift_nd(f_arr: Any, md: int, ax: int) -> np.ndarray:
    d = f_arr.ndim - 1
    sl: list[Any] = [slice(0, md + 1)] * d + [slice(None)]
    sl[ax], sh = slice(1, md + 2), [1] * (d + 1)
    sh[ax] = md + 1
    return np.arange(1, md + 2, dtype=float).reshape(sh) * f_arr[tuple(sl)]

def _deriv_shift_taylor_nd(f_arr: Any, md: int, ax1: int, ax2: int) -> np.ndarray:
    return _deriv1_shift_nd(_deriv1_shift_nd(f_arr, md + 1, ax1), md, ax2)

def _taylor_log_r_2d_batch(d_arr: Any, md: int, be: float) -> np.ndarray:
    m = int(d_arr.shape[0])
    dx, dy = np.ascontiguousarray(d_arr[:, 0]), np.ascontiguousarray(d_arr[:, 1])
    iz, zp, out = 1.0 / (dx + 1j * dy), np.ones(m, np.complex128), np.zeros(
        (md + 1, md + 1, m)
    )
    out[0, 0] = np.log(float(be) * np.hypot(dx, dy))
    for n in range(1, md + 1):
        zp = zp * iz
        base = ((1.0 if (n & 1) else -1.0) / n) * zp
        for a in range(n + 1):
            out[a, n - a] = math.comb(n, a) * np.real((1j ** (n - a)) * base)
    return out

def _taylor_r2_log_r_2d_batch(d_arr: Any, md: int, be: float) -> np.ndarray:
    dx, dy = np.ascontiguousarray(d_arr[:, 0]), np.ascontiguousarray(d_arr[:, 1])
    r2, la = dx * dx + dy * dy, _taylor_log_r_2d_batch(d_arr, md, be)
    out = np.zeros_like(la)
    for a, b in _canonical_full_multi_indices(md, dim=2):
        acc = r2 * la[a, b]
        if a >= 1:
            acc = acc + 2 * dx * la[a - 1, b] + (la[a - 2, b] if a >= 2 else 0)
        if b >= 1:
            acc = acc + 2 * dy * la[a, b - 1] + (la[a, b - 2] if b >= 2 else 0)
        out[a, b] = acc
    return out

def _taylor_bessel_2d_batch(
    d_arr: Any, md: int, pb: float, *, is_helmholtz: bool
) -> np.ndarray:
    from scipy.special import hankel1, k0, k1

    dc = [np.ascontiguousarray(d_arr[:, k], float) for k in range(2)]
    r2 = dc[0] * dc[0] + dc[1] * dc[1]
    r, ir2, kb = np.sqrt(r2), 1.0 / r2, float(pb)
    sig = (-1.0 if is_helmholtz else 1.0) * kb * kb
    dt = np.complex128 if is_helmholtz else float
    f, g = (np.zeros((md + 1, md + 1, int(d_arr.shape[0])), dt) for _ in range(2))
    c0 = 0.25j if is_helmholtz else 0.5 / math.pi
    f[0, 0] = c0 * (hankel1(0, kb * r) if is_helmholtz else k0(kb * r))
    g[0, 0] = (-kb * c0) * (hankel1(1, kb * r) if is_helmholtz else k1(kb * r)) / r
    for a, b in _canonical_full_multi_indices(md, dim=2)[1:]:
        idx, k = (a, b), (0 if a else 1)
        c, t1 = idx[k], _dec(idx, k)
        fa, st, ga = dc[k] * g[t1], dc[k] * f[t1], -2.0 * dc[k] * g[t1]
        if c >= 2:
            t2 = _dec(idx, k, 2)
            fa, st, ga = fa + g[t2], st + f[t2], ga - g[t2]
        f[idx], ga = fa / c, (sig / c) * st + ga
        if k == 0 and b >= 1:
            ga = ga - 2.0 * dc[1] * g[a, b - 1] - (g[a, b - 2] if b >= 2 else 0)
        g[idx] = ga * ir2
    return f

def _eval_sympy_taylor_jet_1d(
    expr: Any, x_sym: Any, dx: Any, md: int, dt: Any
) -> np.ndarray | None:
    import sympy as sp

    m, nt = int(dx.size), md + 1

    def _c(v: Any = 0.0) -> np.ndarray:
        out = np.zeros((nt, m), dt)
        out[0] = v
        return out

    def _wc(a: Any, b: Any, n: int, hi: int = 0) -> Any:
        return sum(k * a[k] * b[n - k] for k in range(1, hi or (n + 1)))

    def _mul(a: Any, b: Any) -> np.ndarray:
        return np.array([sum(a[k] * b[n - k] for k in range(n + 1))
                         for n in range(nt)], dtype=dt)

    def _ev(nd: Any) -> np.ndarray | None:
        if nd == x_sym:
            out = _c(dx)
            if md >= 1:
                out[1] = 1.0
            return out
        if not nd.has(x_sym):
            return _c(complex(nd) if dt == np.complex128 else float(nd))
        if isinstance(nd, (sp.Add, sp.Mul)):
            isa = isinstance(nd, sp.Add)
            acc = _c(0.0 if isa else 1.0)
            for arg in nd.args:
                if (sub := _ev(arg)) is None:
                    return None
                acc = (acc + sub) if isa else _mul(acc, sub)
            return acc
        if (a := _ev(nd.args[0]) if nd.args else None) is None:
            return None
        if isinstance(nd, sp.Pow):
            if nd.args[1].has(x_sym):
                return None
            ev = float(nd.args[1])
            if ev >= 0.0 and float(ni := round(ev)) == ev:
                res, bj = _c(1.0), a
                while ni > 0:
                    res = _mul(res, bj) if (ni & 1) else res
                    ni >>= 1
                    bj = _mul(bj, bj) if ni > 0 else bj
                return res
            if np.any(np.abs(a[0]) < 1e-300):
                return None
            out, i0 = _c(a[0] ** ev), 1.0 / a[0]
            for n in range(1, nt):
                out[n] = (i0 / n) * sum(
                    (ev * k - n + k) * a[k] * out[n - k] for k in range(1, n + 1)
                )
            return out
        if isinstance(nd, sp.exp):
            out = _c(np.exp(a[0]))
            for n in range(1, nt):
                out[n] = _wc(a, out, n) / n
            return out
        if isinstance(nd, sp.log):
            if np.any(np.abs(a[0]) < 1e-300):
                return None
            out, i0 = _c(np.log(a[0])), 1.0 / a[0]
            for n in range(1, nt):
                out[n] = (i0 / n) * (n * a[n] - _wc(out, a, n, n))
            return out
        if isinstance(nd, (sp.sin, sp.cos)):
            sa, ca = _c(np.sin(a[0])), _c(np.cos(a[0]))
            for n in range(1, nt):
                sa[n], ca[n] = _wc(a, ca, n) / n, -_wc(a, sa, n) / n
            return sa if isinstance(nd, sp.sin) else ca
        return None

    return _ev(expr)

def _build_symbolic_expr(
    kernel: Any, dim: int, kkw: tuple[tuple[str, Any], ...], *,
    b_ext: float = 1.0, apply_src_derivs: bool = False,
) -> tuple[tuple[Any, ...], Any]:
    import sympy as sp

    if dim == 1:
        ds, ct = (sp.Symbol("d0", real=True),), sp.Symbol
    else:
        import sumpy.symbolic as sym

        ds, ct = sym.make_sym_vector("d", dim), sym.Symbol
    ex: Any = kernel.postprocess_at_target(
        kernel.get_expression(ds) * kernel.get_global_scaling_const(), ds
    )
    if apply_src_derivs and dim > 1:
        import sumpy.kernel as sk

        cur = kernel
        while isinstance(cur, sk.KernelWrapper):
            if isinstance(cur, sk.AxisSourceDerivative):
                ex = -sp.diff(ex, ds[int(cur.axis)])
            cur = cur.inner_kernel
    if subs := {
        k: kv for kn, kv in kkw for k in (ct(kn), ct(f"_spatial_constant_{kn}"))
    }:
        ex = ex.subs(subs)
    if b_ext != 1.0:
        ex = ex.subs({ds[a]: float(b_ext) * ds[a] for a in range(dim)})
    return tuple(ds[a] for a in range(dim)), ex

def _eval_symbolic_taylor_nd(
    parsed: ParsedTaylorKernel, d_f64: Any, md: int, be: float
) -> np.ndarray:
    import sympy as sp

    d, dt = parsed.dim, (np.complex128 if parsed.is_complex else float)
    ds, ex = _build_symbolic_expr(
        parsed.kernel, d, parsed.kernel_extra_kwargs, b_ext=be, apply_src_derivs=True
    )
    if d == 1:
        dx = np.ascontiguousarray(d_f64[:, 0] if d_f64.ndim == 2 else d_f64.ravel())
        if (jet := _eval_sympy_taylor_jet_1d(ex, ds[0], dx, md, dt)) is not None:
            return jet
        cols: tuple[np.ndarray, ...] = (dx,)
    else:
        cols = tuple(d_f64[:, a] for a in range(d))
    m, cache = int(cols[0].size), {(0,) * d: ex}
    out = np.zeros(((md + 1,) * d) + (m,), dt)
    for key in _canonical_full_multi_indices(md, dim=d):
        if sum(key) > 0:
            ax = next(i for i, v in enumerate(key) if v >= 1)
            cache[key] = sp.diff(cache[_dec(key, ax)], ds[ax]) / key[ax]
        out[key] = np.broadcast_to(
            np.asarray(sp.lambdify(ds, cache[key], "numpy")(*cols), dt), (m,)
        )
    return out

def _try_eval_deriv_chain_taylor(
    parsed: ParsedTaylorKernel, d_f64: Any, md: int, be: float
) -> np.ndarray | None:
    from volumential.fmm.taylor_m2l import _lifting as _lf

    knl, d = parsed.kernel, parsed.dim
    if isinstance(knl, _lf.LiftedKernel):
        bk, terms, sc = knl.base_kernel, knl.diff_op.terms, float(knl.scale)
    elif (unw := _lf._extract_sumpy_axis_deriv_chain(knl)) is not None:
        bk, terms, sc = unw[0], unw[1].terms, 1.0
    else:
        return None
    kkw = dict(parsed.kernel_extra_kwargs)
    bp = parse_taylor_kernel(bk, kernel_extra_kwargs=kkw)
    if bp.kind not in ("laplace", "biharmonic", "yukawa", "helmholtz"):
        return None
    md2 = md + max((sum(a) for a, _ in terms), default=0)
    fb = eval_kernel_taylor_derivatives(bp, d_f64, md2, box_extent=be)
    out = np.zeros(((md + 1,) * d) + (int(d_f64.shape[0]),), fb.dtype)
    idx1 = np.arange(md + 1, dtype=float)
    for alpha, coeff in terms:
        wp: Any = np.float64(float(coeff) * sc / (be ** sum(alpha)))
        slc = [slice(int(alpha[ax]), md + 1 + int(alpha[ax])) for ax in range(d)]
        for ax in range(d):
            if (ka := int(alpha[ax])) > 0:
                sh = [md + 1 if i == ax else 1 for i in range(d + 1)]
                p1 = np.prod([idx1 + j for j in range(1, ka + 1)], axis=0)
                wp = wp * p1.reshape(sh)
        out = out + wp * fb[(*slc, slice(None))]
    return out

def _eval_tensor_taylor_2d3d(
    parsed: ParsedTaylorKernel, df: Any, md: int, be: float
) -> np.ndarray:
    kind, is2 = parsed.kind, (parsed.dim == 2)
    bih = lambda k: (_taylor_r2_log_r_2d_batch(df, k, be) if is2  # noqa: E731
                     else _taylor_power_r_batch(df, k, 1.0, 1.0))
    har = lambda k: (_taylor_log_r_2d_batch(df, k, be) if is2  # noqa: E731
                     else _taylor_power_r_batch(df, k, -1.0, 1.0))
    if kind in ("stokeslet", "elasticity"):
        ic, jc = parsed.tensor_comps
        if is2:
            ne = 0.5 if kind == "stokeslet" else float(parsed.nu)
            out = 0.5 * _deriv_shift_taylor_nd(bih(md + 2), md, ic, jc)
            if ic == jc:
                out = out - (4.0 - 4.0 * ne) * har(md)
                out[0, 0] -= 0.5
            return out * (-1.0 / (8.0 * math.pi * (1.0 - ne) * parsed.mu))
        c = 1.0 if kind == "stokeslet" else 1.0 / (2.0 * (1.0 - parsed.nu))
        out = -c * _deriv_shift_taylor_nd(bih(md + 2), md, ic, jc)
        return (out + 2 * har(md) if ic == jc else out) * (
            -1.0 / (8.0 * math.pi * parsed.mu * be)
        )
    ic, jc, kc = parsed.tensor_comps
    out = (-0.5 if is2 else 1.0) * _deriv1_shift_nd(
        _deriv_shift_taylor_nd(bih(md + 3), md + 1, ic, jc), md, kc
    )
    if len({ic, jc, kc}) < 3:
        fh, sgn = har(md + 1), (1.0 if is2 else -1.0)
        for ax in (([kc] if ic == jc else []) + ([jc] if ic == kc else [])
                   + ([ic] if jc == kc else [])):
            out = out + sgn * _deriv1_shift_nd(fh, md, ax)
    return out * (0.5 / (math.pi * be) if is2 else 0.25 / (math.pi * be * be))

def eval_kernel_taylor_derivatives(
    parsed: ParsedTaylorKernel, d_arr: np.ndarray, max_deg: int, *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Evaluate scaled Taylor derivatives ``D^alpha G_b(d) / alpha!``."""
    df, be, kind = np.ascontiguousarray(d_arr, float), float(box_extent), parsed.kind
    if parsed.dim == 1:
        dx = np.ascontiguousarray(df[:, 0] if df.ndim == 2 else df.ravel())
        m, ax, sx = int(dx.size), np.abs(dx), np.where(dx >= 0.0, 1.0, -1.0)
        if kind in ("laplace", "biharmonic"):
            out, b3 = np.zeros((max_deg + 1, m)), be**3
            vs = (
                (-0.5 * be * ax, -0.5 * be * sx) if kind == "laplace"
                else ((b3 / 12) * (ax**3), (b3 / 4) * sx * ax * ax,
                      (b3 / 4) * ax, (b3 / 12) * sx)
            )
            for k in range(min(len(vs), max_deg + 1)):
                out[k] = vs[k]
            return out
        if kind in ("yukawa", "helmholtz"):
            ih, kb = (kind == "helmholtz"), parsed.param_at_extent(be)
            out = np.zeros((max_deg + 1, m), np.complex128 if ih else float)
            rate = (1j if ih else -1.0) * kb
            out[0] = ((0.5j if ih else 0.5) / parsed.param) * np.exp(rate * ax)
            for a in range(1, max_deg + 1):
                out[a] = out[a - 1] * (sx * rate / a)
            return out
        return _eval_symbolic_taylor_nd(parsed, df, max_deg, be)
    is2 = parsed.dim == 2
    if kind == "laplace":
        return (
            (-0.5 / math.pi) * _taylor_log_r_2d_batch(df, max_deg, be) if is2
            else _taylor_power_r_batch(df, max_deg, -1.0, 0.25 / (math.pi * be))
        )
    if kind == "biharmonic":
        return (
            (be * be / (8.0 * math.pi)) * _taylor_r2_log_r_2d_batch(df, max_deg, be)
            if is2 else _taylor_power_r_batch(df, max_deg, 1.0, -be / (8 * math.pi))
        )
    if kind in ("yukawa", "helmholtz"):
        kb, ih = parsed.param_at_extent(be), (kind == "helmholtz")
        return (
            _taylor_bessel_2d_batch(df, max_deg, kb, is_helmholtz=ih) if is2
            else _taylor_exp_over_r_batch(df, max_deg, 1j * kb if ih else -kb) / be
        )
    if kind in ("stokeslet", "elasticity", "stresslet"):
        return _eval_tensor_taylor_2d3d(parsed, df, max_deg, be)
    if (res := _try_eval_deriv_chain_taylor(parsed, df, max_deg, be)) is not None:
        return res
    return _eval_symbolic_taylor_nd(parsed, df, max_deg, be)

@lru_cache(maxsize=64)
def _symbolic_kernel_callable(
    kernel: Any, dim: int, kkw: tuple[tuple[str, Any], ...],
) -> Any:
    import sympy as sp

    ds, ex = _build_symbolic_expr(kernel, dim, kkw)
    return sp.lambdify(ds, ex, "numpy")

def eval_kernel_direct(parsed: ParsedTaylorKernel, diff: np.ndarray) -> np.ndarray:
    """Evaluate the physical free-space kernel :math:`G(\\mathbf{r})` at *diff*."""
    kind, d, da = parsed.kind, parsed.dim, np.asarray(diff, float)
    pi, prm = math.pi, parsed.param
    if d == 1:
        x = da[..., 0] if (da.ndim >= 1 and da.shape[-1] == 1) else da
        cs: tuple[np.ndarray, ...] = (x,)
        r = np.abs(x)
        if kind in ("laplace", "biharmonic"):
            return -0.5 * r if kind == "laplace" else (1.0 / 12.0) * (r**3)
        if kind in ("yukawa", "helmholtz"):
            h = kind == "helmholtz"
            return ((0.5j if h else 0.5) / prm) * np.exp((1j if h else -1) * prm * r)
    else:
        cs = tuple(da[..., ax] for ax in range(d))
        r2 = sum(c * c for c in cs)
        r = np.sqrt(r2)
        if kind in ("laplace", "biharmonic", "yukawa", "helmholtz"):
            if d == 2:
                from scipy.special import hankel1, k0

                return {
                    "laplace": (-0.5 / pi) * np.log(r),
                    "biharmonic": (0.125 / pi) * r2 * np.log(r),
                    "yukawa": (0.5 / pi) * k0(prm * r),
                    "helmholtz": 0.25j * hankel1(0, prm * r),
                }[kind]
            if kind in ("laplace", "biharmonic"):
                return 0.25 / (pi * r) if kind == "laplace" else -0.125 * r / pi
            ad = (1j if kind == "helmholtz" else -1.0) * prm
            return np.exp(ad * r) / (4.0 * pi * r)
        if kind in ("stokeslet", "elasticity"):
            ic, jc = parsed.tensor_comps
            if d == 2:
                ne = 0.5 if kind == "stokeslet" else float(parsed.nu)
                t0 = -(3.0 - 4.0 * ne) * float(ic == jc) * np.log(r)
                sc = -1.0 / (8.0 * pi * (1.0 - ne) * parsed.mu)
                return sc * (t0 + (cs[ic] * cs[jc]) / r2)
            c = 1.0 if kind == "stokeslet" else 1.0 / (2.0 * (1.0 - parsed.nu))
            t1 = (2.0 - c) * float(ic == jc) / r + c * (cs[ic] * cs[jc]) / (r**3)
            return (-1.0 / (8.0 * pi * parsed.mu)) * t1
        if kind == "stresslet":
            i, j, k = parsed.tensor_comps
            fac = (1.0 / pi) / (r2 * r2) if d == 2 else (0.75 / pi) / (r**5)
            return fac * (cs[i] * cs[j] * cs[k])
    fn = _symbolic_kernel_callable(parsed.kernel, d, parsed.kernel_extra_kwargs)
    return np.asarray(fn(*cs))

def build_taylor_m2l_matrices(
    parsed: ParsedTaylorKernel, basis: TaylorBasisSpec, d_arr: np.ndarray, *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact equilibrated PDE-compressed M2L matrices ``(M, n_m, n_m)``."""
    if parsed.dim != basis.dim:
        raise ValueError(f"parsed.dim={parsed.dim} != basis.dim={basis.dim}")
    d, p = basis.dim, basis.order
    fa = eval_kernel_taylor_derivatives(parsed, d_arr, 2 * p, box_extent=box_extent)
    ci, dg = np.asarray(basis.comp_ids, np.int32), basis.degrees
    ft = np.array([math.factorial(k) for k in range(2 * p + 1)], float)
    ia = tuple(ci[:, ax][:, None] + ci[:, ax][None] for ax in range(d))
    fp = ft[ia[0]]
    for ax in range(1, d):
        fp = fp * ft[ia[ax]]
    mlt = (
        ((-1.0) ** dg[None]) * (basis.rho ** (dg[:, None] + dg[None]))
        * fp * basis.b_norms[:, None] * basis.b_norms[None]
    )
    return np.ascontiguousarray(
        np.transpose(fa[(*ia, slice(None))], (2, 0, 1)) * mlt[None]
    )
