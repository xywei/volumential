# SPDX-License-Identifier: MIT
"""Scalar PDE recurrences: Laplace, Helmholtz/Yukawa, anisotropic, polyharmonic."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.pde_recurrence.symmetry import PDESymmetryResult


SolidHarmonicNormalization = Literal["orthonormal_ball", "schmidt"]
_Arr = np.ndarray
_Out = _Arr | tuple[_Arr, _Arr]
_DiffEntries = tuple[tuple[int, int, float], ...]

def _bind_fn(
    fn: Callable[..., Any], name: str, doc: str, *head: Any,
    param_kw: str | None = None, **tail: Any,
) -> Callable[..., Any]:
    """Bind fixed positional/keyword arguments onto a recurrence helper."""
    def _w(*args: Any, **kwargs: Any) -> Any:
        """Evaluate bound recurrence function."""
        if param_kw is not None and param_kw in kwargs:
            kwargs["param"] = kwargs.pop(param_kw)
        return fn(*head, *args, **tail, **kwargs)
    _w.__name__, _w.__qualname__, _w.__doc__ = name, name, doc
    return _w

def scalar_mode_count(order: int, dim: int) -> int:
    """Return number of harmonic/Helmholtz/Yukawa modes of degree ``<= order``."""
    if (p := int(order)) < 0 or dim not in (2, 3):
        raise ValueError(f"Invalid order={order!r} or dim={dim!r}")
    return (2 * p + 1) if dim == 2 else (p + 1) ** 2

def _harmonic_slice(dim: int, n: int) -> slice:
    """Return column slice of degree-*n* harmonics in *dim* dimensions."""
    return (slice(n * n, (n + 1) ** 2) if dim == 3
            else (slice(0, 1) if n == 0 else slice(2 * n - 1, 2 * n + 1)))

def _mode_degrees(dim: int, order: int) -> _Arr:
    """Return degree ``n`` for every harmonic mode of degree ``<= order``."""
    ns = np.arange(int(order) + 1, dtype=np.int32)
    return np.repeat(ns, np.where(ns == 0, 1, 2) if dim == 2 else 2 * ns + 1)

def _default_radius(dim: int, radius: float | None) -> float:
    """Return circumscribing radius :math:`\\sqrt{d}` of ``[-1, 1]^d`` if None."""
    r = math.sqrt(float(dim)) if radius is None else float(radius)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"radius must be finite and > 0, got {radius!r}")
    return r

def _as_points(pts: _Arr, dim: int) -> _Arr:
    """Validate and coerce point coordinates to contiguous ``(N, dim)`` float64."""
    arr = np.asarray(pts, dtype=np.float64)
    arr = arr[None, :] if arr.ndim == 1 and arr.shape[0] == dim else arr
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise ValueError(f"pts must have shape (N, {dim}), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)

def _column_equilibrate(
    mat: _Arr, grad: _Arr | None = None
) -> tuple[_Arr, _Arr | None, _Arr]:
    """Scale each basis column to unit RMS norm across sample points."""
    sc = np.where((nm := np.linalg.norm(mat, axis=0)) > 1e-300, 1.0 / nm, 1.0)
    return mat * sc[None], None if grad is None else grad * sc[None, :, None], sc

def _finalize_basis_output(
    vals: _Arr, grad: _Arr | None, *, return_grad: bool, equilibrate: bool
) -> _Out:
    """Optionally column-equilibrate and return ``vals`` or ``(vals, grad)``."""
    if equilibrate:
        vals, grad, _ = _column_equilibrate(vals, grad if return_grad else None)
    if not return_grad:
        return vals
    assert grad is not None
    return vals, grad

def _laplace_2d_raw_cs(xh: _Arr, yh: _Arr, order: int) -> tuple[_Arr, _Arr]:
    """Compute unnormalized 2D harmonic ``(c_n, s_n) = Re/Im((xh + i*yh)^n)``."""
    p = int(order)
    c, s = np.empty((xh.shape[0], p + 1)), np.empty((xh.shape[0], p + 1))
    c[:, 0], s[:, 0] = 1.0, 0.0
    for n in range(1, p + 1):
        c[:, n], s[:, n] = (xh * c[:, n - 1] - yh * s[:, n - 1],
                            yh * c[:, n - 1] + xh * s[:, n - 1])
    return c, s

@lru_cache(maxsize=128)
def _laplace_2d_weights(order: int) -> _Arr:
    """Return :math:`L^2(\\hat{B}^2)` orthonormalization weights."""
    p, w = int(order), np.empty(2 * int(order) + 1)
    w[0] = 1.0 / math.sqrt(math.pi)
    if p >= 1:
        w[1::2] = w[2::2] = np.sqrt(2.0 * np.arange(2, p + 2) / math.pi)
    w.setflags(write=False)
    return w

@lru_cache(maxsize=128)
def laplace_3d_recurrence_tables(order: int) -> tuple[_Arr, ...]:
    """Return precomputed 3D real solid-harmonic recurrence coefficients."""
    p, nm = int(order), (int(order) + 1) ** 2
    a_nm, b_nm, mdeg = np.zeros(nm), np.zeros(nm), _mode_degrees(3, p)
    w_nm = np.sqrt((2.0 * mdeg + 1.0) * (2.0 * mdeg + 3.0) / (2.0 * math.pi))
    ns = np.arange(p + 1, dtype=np.int32)
    w_nm[ns * (ns + 1)] *= math.sqrt(0.5)
    sec_c = np.where(
        ns == 0, 1.0, np.sqrt(np.maximum(2 * ns - 1, 0) / np.maximum(2 * ns, 1)))
    sub_c = np.sqrt(2.0 * ns + 1.0)
    for n in range(2, p + 1):
        i0, ms = n * (n + 1), np.arange(n - 1, dtype=np.int32)
        den = np.sqrt((n * n - ms * ms) * 1.0)
        a_nm[i0 + ms] = a_nm[i0 - ms] = (2 * n - 1) / den
        b_nm[i0 + ms] = b_nm[i0 - ms] = np.sqrt(((n - 1) ** 2 - ms * ms) * 1.0) / den
    for arr in (a_nm, b_nm, w_nm, sec_c, sub_c):
        arr.setflags(write=False)
    return a_nm, b_nm, w_nm, sec_c, sub_c

def _laplace_3d_raw_cs(xh: _Arr, yh: _Arr, zh: _Arr, order: int) -> _Arr:
    """Evaluate Schmidt-normalized real solid harmonics ``H_raw``."""
    p, (a_nm, b_nm, _, sec_c, sub_c) = int(order), laplace_3d_recurrence_tables(
        int(order))
    r2, out = xh * xh + yh * yh + zh * zh, np.empty((xh.shape[0], (p + 1) ** 2))
    cm, sm = np.ones(xh.shape[0]), np.zeros(xh.shape[0])
    for m in range(p + 1):
        if m > 0:
            cm, sm = sec_c[m] * (xh * cm - yh * sm), sec_c[m] * (yh * cm + xh * sm)
        p2, p1 = np.zeros_like(xh), np.ones_like(xh)
        for n in range(m, p + 1):
            if n == m + 1:
                p2, p1 = p1, sub_c[m] * zh
            elif n >= m + 2:
                ip = n * (n + 1) + m
                p2, p1 = p1, (a_nm[ip] * zh) * p1 - (b_nm[ip] * r2) * p2
            out[:, n * (n + 1) + m] = p1 * cm
            if m > 0:
                out[:, n * (n + 1) - m] = p1 * sm
    return out

@lru_cache(maxsize=64)
def _laplace_3d_diff_triplets(
    order: int,
) -> tuple[_DiffEntries, _DiffEntries, _DiffEntries]:
    """Return raw sparse ``(row, col, val)`` entries for 3D ``(Dx, Dy, Dz)``."""
    tx, ty, tz = [], [], []
    for n in range(1, int(order) + 1):
        i0, p0 = n * (n + 1), (n - 1) * n
        tz.append((i0, p0, float(n)))
        if n >= 2:
            c = -math.sqrt(n * (n - 1))
            tx.append((i0, p0 + 1, c))
            ty.append((i0, p0 - 1, c))
        for m in range(1, n + 1):
            ic, is_, al = i0 + m, i0 - m, 0.5 * math.sqrt((n + m) * (n + m - 1))
            if m < n:
                cz = math.sqrt(n * n - m * m)
                tz += [(ic, p0 + m, cz), (is_, p0 - m, cz)]
            tx.append((ic, p0 + m - 1, al))
            ty.append((is_, p0 + m - 1, al))
            if m > 1:
                tx.append((is_, p0 - m + 1, al))
                ty.append((ic, p0 - m + 1, -al))
            if m + 1 < n:
                bt = 0.5 * math.sqrt((n - m) * (n - m - 1))
                tx += [(ic, p0 + m + 1, -bt), (is_, p0 - m - 1, -bt)]
                ty += [(ic, p0 - m - 1, -bt), (is_, p0 + m + 1, bt)]
    return tuple(tx), tuple(ty), tuple(tz)

@lru_cache(maxsize=64)
def _laplace_3d_diff_ops_raw(order: int) -> tuple[_Arr, ...]:
    """Build sparse differentiation matrices ``(Dx, Dy, Dz)`` on 3D harmonics."""
    nm = (int(order) + 1) ** 2
    mats = [np.zeros((nm, nm)) for _ in range(3)]
    for mat, ents in zip(mats, _laplace_3d_diff_triplets(int(order)), strict=True):
        for r_i, c_i, val in ents:
            mat[r_i, c_i] += val
        mat.setflags(write=False)
    return tuple(mats)

def _laplace_3d_raw_grad(raw: _Arr, order: int, inv_r: float) -> _Arr:
    """Compute exact Cartesian gradient of raw 3D solid harmonics."""
    return np.stack([raw @ m.T for m in _laplace_3d_diff_ops_raw(order)], -1) * inv_r

@lru_cache(maxsize=128)
def _schmidt_perm_from_orthonormal(order: int) -> _Arr:
    """Return index permutation mapping orthonormal ordering to Schmidt ordering."""
    p, perm = int(order), np.empty((int(order) + 1) ** 2, dtype=np.int32)
    for n in range(p + 1):
        b, i0, ms = n * n, n * (n + 1), np.arange(1, n + 1, dtype=np.int32)
        perm[b], perm[b + 1 : b + 2 * n + 1 : 2] = i0, i0 + ms
        perm[b + 2 : b + 2 * n + 1 : 2] = i0 - ms
    perm.setflags(write=False)
    return perm

@lru_cache(maxsize=128)
def _schmidt_weights_in_schmidt_order(order: int) -> _Arr:
    """Return Schmidt-normalization weights in ``exp_m2l`` ordering."""
    w = np.full((int(order) + 1) ** 2, math.sqrt(2.0))
    w[np.arange(int(order) + 1) ** 2] = 1.0
    w.setflags(write=False)
    return w

def _harmonic_raw_and_grad(
    dim: int, xa: _Arr, p: int, inv_r: float, is_sch: bool, need_grad: bool
) -> tuple[_Arr, _Arr | None]:
    """Evaluate raw 2D/3D solid harmonics and optional Cartesian gradient."""
    if dim == 2:
        c, s = _laplace_2d_raw_cs(xa[:, 0] * inv_r, xa[:, 1] * inv_r, p)
        raw, gr = np.ones((c.shape[0], 2 * p + 1)), (
            np.zeros((c.shape[0], 2 * p + 1, 2)) if need_grad else None)
        if p >= 1:
            raw[:, 1::2], raw[:, 2::2] = c[:, 1:], s[:, 1:]
            if gr is not None:
                nf = (np.arange(1, p + 1, dtype=np.float64) * inv_r)[None]
                gr[:, 1::2, 0], gr[:, 1::2, 1] = nf * c[:, :-1], -nf * s[:, :-1]
                gr[:, 2::2, 0], gr[:, 2::2, 1] = nf * s[:, :-1], nf * c[:, :-1]
        return raw, gr
    raw = _laplace_3d_raw_cs(
        xa[:, 0] * inv_r, xa[:, 1] * inv_r, xa[:, 2] * inv_r, p)
    gr = _laplace_3d_raw_grad(raw, p, inv_r) if need_grad else None
    if not is_sch:
        return raw, gr
    pm = _schmidt_perm_from_orthonormal(p)
    return raw[:, pm], None if gr is None else gr[:, pm, :]

def _eval_laplace_nd(
    dim: int, pts: _Arr, order: int, *, radius: float | None = None,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    return_grad: bool = False, deriv: tuple[int, ...] | None = None,
    equilibrate: bool = False,
) -> _Out:
    """Unified 2D/3D harmonic basis evaluator with exact derivatives."""
    if (p := int(order)) < 0 or normalization not in ("orthonormal_ball", "schmidt"):
        raise ValueError(f"Invalid order={order!r}, norm={normalization!r}")
    xa, is_sch = _as_points(pts, dim), (dim == 3 and normalization == "schmidt")
    inv_r = 1.0 / ((1.0 if is_sch else math.sqrt(float(dim)))
                   if radius is None else _default_radius(dim, radius))
    wt = (_laplace_2d_weights(p) if dim == 2
          else (_schmidt_weights_in_schmidt_order(p) if is_sch
                else laplace_3d_recurrence_tables(p)[2]))
    if deriv is not None:
        ds = tuple(int(d) for d in deriv)
        if len(ds) != dim or min(ds) < 0:
            raise ValueError(f"Invalid derivative multi-index {deriv!r}")
        if (jt := sum(ds)) > p:
            return np.zeros((xa.shape[0], scalar_mode_count(p, dim)))
        if dim == 2:
            if jt == 0:
                return _harmonic_raw_and_grad(2, xa, p, inv_r, False, False)[0] * wt
            c, s = _laplace_2d_raw_cs(xa[:, 0] * inv_r, xa[:, 1] * inv_r, p)
            out, pm, irj = np.zeros((xa.shape[0], 2 * p + 1)), ds[1] & 3, inv_r**jt
            for n in range(max(1, jt), p + 1):
                fac = float(math.factorial(n) // math.factorial(n - jt)) * irj
                cn, sn = c[:, n - jt], s[:, n - jt]
                dc, dsv = ((cn, sn), (-sn, cn), (-cn, -sn), (sn, -cn))[pm]
                out[:, 2 * n - 1 : 2 * n + 1] = np.column_stack(
                    (wt[2 * n - 1] * fac * dc, wt[2 * n] * fac * dsv))
            return out
        cur = _laplace_3d_raw_cs(
            xa[:, 0] * inv_r, xa[:, 1] * inv_r, xa[:, 2] * inv_r, p)
        for cnt, mat in zip(ds, _laplace_3d_diff_ops_raw(p), strict=True):
            for _ in range(cnt):
                cur = cur @ mat.T
        return (cur[:, _schmidt_perm_from_orthonormal(p)] if is_sch else cur) * (
            wt * (inv_r**jt))
    raw, gr = _harmonic_raw_and_grad(dim, xa, p, inv_r, is_sch, return_grad)
    return _finalize_basis_output(
        raw * wt[None], None if gr is None else gr * wt[None, :, None],
        return_grad=return_grad, equilibrate=equilibrate)

eval_laplace_2d = _bind_fn(_eval_laplace_nd, "eval_laplace_2d", "2D Laplace.", 2)
eval_laplace_3d = _bind_fn(_eval_laplace_nd, "eval_laplace_3d", "3D Laplace.", 3)

def _miller_bessel_core(
    order: int, z: _Arr, *, dim: int, modified: bool, exp_shift: float = 0.0
) -> _Arr:
    """Unconditionally stable Miller downward recurrence for 2D/3D Bessel."""
    p, z_arr = int(order), np.asarray(z, dtype=np.float64)
    fz, pad = np.abs(np.ravel(z_arr)), 32 if dim == 2 else 28
    z2, zm = fz * fz, float(np.max(fz)) if fz.size else 0.0
    n_s = max(p + pad, math.ceil(zm + 4.5 * math.sqrt(max(zm, 1.0)) + pad), p + 2)
    n_s += int(dim == 2 and not modified and (n_s & 1) != 0)
    qn, qc, st = np.zeros(fz.size), np.ones(fz.size), np.empty((fz.size, p + 1))
    sign, nsum = 1.0 if modified else -1.0, np.zeros(fz.size) if dim == 2 else None
    w_tab: _Arr | None = None
    if dim == 2:
        nc = n_s if modified else n_s // 2
        w_tab = np.ones((fz.size, nc + 1))
        for k in range(1, nc + 1):
            w_tab[:, k] = w_tab[:, k - 1] * (
                0.5 * fz / k if modified else 0.25 * z2 / ((2 * k - 1) * (2 * k)))
    for n in range(n_s, 0, -1):
        if n <= p:
            st[:, n] = qc
        if nsum is not None and w_tab is not None and (modified or (n & 1) == 0):
            nsum += 2.0 * w_tab[:, n if modified else n // 2] * qc
        cf = 0.25 / (n * (n + 1)) if dim == 2 else 1.0 / ((2 * n + 1) * (2 * n + 3))
        qn, qc = qc, qc + (sign * cf * z2) * qn
        if (n & 31) == 0 and fz.size:
            mag = np.maximum(
                np.abs(qc), np.abs(nsum if (modified and nsum is not None) else qn))
            need = (mag > 1e100) if modified else (
                (mag > 1e100) | ((mag > 0.0) & (mag < 1e-100)))
            if np.any(need):
                sc = np.where(need, 1.0 / np.where(need, mag, 1.0), 1.0)
                qc, qn = qc * sc, qn * sc
                nsum = None if nsum is None else nsum * sc
                if n <= p:
                    st[:, n : p + 1] *= sc[:, None]
    st[:, 0] = qc
    if dim == 2:
        assert nsum is not None
        scale = (np.exp(fz - exp_shift) if modified else 1.0) / (nsum + qc)
    else:
        sm, zs = fz < 0.05, np.where(fz < 0.05, 1.0, fz)
        if modified:
            py = 1 / 120 + z2 * (1 / 5040 + z2 / 362880)
            f0s = np.exp(-exp_shift) * (1 + z2 * (1 / 6 + z2 * py))
            f0l = (np.exp(zs - exp_shift) - np.exp(-zs - exp_shift)) / (2 * zs)
            scale = np.where(sm, f0s, f0l) / st[:, 0]
        else:
            p0 = 1 / 120 - z2 * (1 / 5040 - z2 / 362880)
            p1 = 1 / 280 - z2 * (1 / 15120 - z2 / 1330560)
            f0 = np.where(sm, 1 - z2 * (1 / 6 - z2 * p0), np.sin(zs) / zs)
            f1 = np.where(sm, 1 - z2 * (0.1 - z2 * p1),
                          3 * (np.sin(zs) - zs * np.cos(zs)) / (zs * zs * zs))
            q0, q1 = st[:, 0], (st[:, 1] if p >= 1 else qn)
            u0 = np.abs(q0) >= 0.5 * np.abs(q1)
            scale = np.where(
                u0, f0 / np.where(u0, q0, 1.0), f1 / np.where(u0, 1.0, q1))
    return (st * scale[:, None]).reshape((*z_arr.shape, p + 1))

(reduced_spherical_bessel_j, reduced_spherical_bessel_i,
 reduced_cylindrical_bessel_j, reduced_cylindrical_bessel_i) = (
    _bind_fn(_miller_bessel_core, n, f"{d}D Bessel.", dim=d, modified=m)
    for n, d, m in (
        ("reduced_spherical_bessel_j", 3, False),
        ("reduced_spherical_bessel_i", 3, True),
        ("reduced_cylindrical_bessel_j", 2, False),
        ("reduced_cylindrical_bessel_i", 2, True)))

def _radial_gl_grid(order: int, alpha: float) -> tuple[_Arr, _Arr]:
    """Return Gauss--Legendre radial nodes and weights on ``[0, 1]``."""
    tgl, wgl = leggauss(max(2 * int(order) + 24, math.ceil(2.5 * alpha) + 24))
    return 0.5 * (tgl + 1.0), 0.5 * wgl

@lru_cache(maxsize=256)
def _radial_l2_norms_bessel(dim: int, order: int, kind: str, key: float) -> _Arr:
    """Compute radial :math:`L^2(\\hat{B}^d)` norms for ``n = 0..order``."""
    p, al, mod = int(order), float(key), kind != "helmholtz"
    rh, wr = _radial_gl_grid(p, al)
    fn = _miller_bessel_core(p, al * rh, dim=dim, modified=mod,
                             exp_shift=(al if mod else 0.0))
    rp = rh[:, None] ** (2.0 * np.arange(p + 1)[None] + float(dim - 1))
    norms = np.sqrt(np.maximum(np.sum((wr[:, None] * rp) * (fn * fn), 0), 1e-300))
    norms.setflags(write=False)
    return norms

def _quantize_param(val: float) -> float:
    """Quantize a floating parameter cleanly for LRU norm caching."""
    return float(f"{float(val):.14g}")

def _eval_bessel_nd(
    dim: int, pts: _Arr, order: int, param: float, *, kind: str,
    radius: float | None = None,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    return_grad: bool = False, equilibrate: bool = False,
) -> _Out:
    """Unified 2D/3D Helmholtz & Yukawa :math:`L^2(\\hat{B}^d)` evaluator."""
    if (p := int(order)) < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    xa, is_sch = _as_points(pts, dim), (dim == 3 and normalization == "schmidt")
    r_sc = ((1.0 if is_sch else math.sqrt(float(dim)))
            if radius is None else _default_radius(dim, radius))
    inv_r, al, mod = 1.0 / r_sc, abs(float(param)) * r_sc, kind != "helmholtz"
    rad = np.hypot(xa[:, 0], xa[:, 1]) if dim == 2 else np.linalg.norm(xa, axis=1)
    fn = _miller_bessel_core(
        p + int(return_grad), abs(float(param)) * rad, dim=dim, modified=mod,
        exp_shift=(0.0 if is_sch or not mod else al))
    raw, gr = _harmonic_raw_and_grad(dim, xa, p, inv_r, is_sch, return_grad)
    mdeg = _mode_degrees(dim, p)
    if is_sch:
        mw = _schmidt_weights_in_schmidt_order(p)
    else:
        rn = _radial_l2_norms_bessel(dim, p, kind, _quantize_param(al))
        mw = ((1.0 / math.sqrt(math.pi) if dim == 2
               else np.sqrt((2.0 * mdeg + 1.0) / (2.0 * math.pi))) / rn[mdeg])
        ns = np.arange(p + 1, dtype=np.int32)
        mw[0 if dim == 2 else ns * (ns + 1)] *= math.sqrt(0.5)
    fn_m, vals, grad = fn[:, mdeg], (raw * fn[:, mdeg]) * mw[None], None
    if return_grad:
        assert gr is not None
        rc = ((1.0 if mod else -1.0) * (float(param) ** 2)) / (2.0 * mdeg + dim)
        grad = (gr * fn_m[:, :, None] + (raw * fn[:, mdeg + 1] * rc[None]
                )[:, :, None] * xa[:, None]) * mw[None, :, None]
    return _finalize_basis_output(
        vals, grad, return_grad=return_grad, equilibrate=equilibrate)

(eval_helmholtz_2d, eval_yukawa_2d, eval_helmholtz_3d, eval_yukawa_3d) = (
    _bind_fn(_eval_bessel_nd, n, f"{d}D {k}.", d, param_kw=pk, kind=k)
    for n, d, k, pk in (
        ("eval_helmholtz_2d", 2, "helmholtz", "k"),
        ("eval_yukawa_2d", 2, "yukawa", "kappa"),
        ("eval_helmholtz_3d", 3, "helmholtz", "k"),
        ("eval_yukawa_3d", 3, "yukawa", "kappa")))

def _eval_scalar_iso(
    family: str, dim: int, pts: _Arr, order: int, param: float = 0.0, *,
    radius: float | None = None, return_grad: bool = False,
    equilibrate: bool = False,
) -> _Out:
    """Dispatch isotropic 2D/3D Laplace, Helmholtz, or Yukawa basis evaluation."""
    if family == "laplace":
        return _eval_laplace_nd(dim, pts, order, radius=radius,
                                return_grad=return_grad, equilibrate=equilibrate)
    return _eval_bessel_nd(dim, pts, order, param, kind=family, radius=radius,
                           return_grad=return_grad, equilibrate=equilibrate)

def _apply_affine_and_gauge(
    pts: _Arr, sym: PDESymmetryResult, eval_iso: Callable[[_Arr, float], _Out], *,
    radius: float | None = None, return_grad: bool = False,
    equilibrate: bool = False,
) -> _Out:
    """Apply :math:`\\tilde{\\mathbf{x}} = L^{-1}\\mathbf{x}` and drift gauge."""
    xa, r_sc, am = (
        _as_points(pts, sym.dim), _default_radius(sym.dim, radius),
        sym.affine_matrix)
    l_inv = np.eye(sym.dim) if am is None else np.linalg.inv(am)
    x_t = xa if am is None else xa @ l_inv.T
    r_t = r_sc if am is None else r_sc * float(np.linalg.norm(l_inv, ord=2))
    res = eval_iso(x_t, r_t)
    vv, vg = res if return_grad else (res, None)
    assert isinstance(vv, _Arr)
    if sym.drift_vector is not None:
        bt, g = np.asarray(sym.drift_vector, np.float64), np.exp(
            -(x_t @ np.asarray(sym.drift_vector, np.float64)))
        vv = vv * g[:, None]
        vg = None if vg is None else vg * g[:, None, None] - vv[:, :, None] * bt
    return _finalize_basis_output(
        vv, None if vg is None else np.einsum("nmk,kj->nmj", vg, l_inv),
        return_grad=return_grad, equilibrate=equilibrate)

def eval_anisotropic_elliptic(
    pts: _Arr, order: int, sym: PDESymmetryResult, *, radius: float | None = None,
    return_grad: bool = False, equilibrate: bool = False,
) -> _Out:
    """Evaluate recurrence basis for an anisotropic / convection--diffusion PDE."""
    if sym.family not in ("laplace", "helmholtz", "yukawa"):
        raise ValueError(f"Expected 2nd-order scalar family, got {sym.family!r}")
    prm = (sym.k or 0.0) if sym.family == "helmholtz" else (sym.kappa or 0.0)
    return _apply_affine_and_gauge(
        pts, sym, lambda xt, rt: _eval_scalar_iso(
            sym.family, sym.dim, xt, order, prm, radius=rt, return_grad=return_grad),
        radius=radius, return_grad=return_grad, equilibrate=equilibrate)

def _jacobi_p0_beta(j_max: int, beta: float, t: _Arr) -> tuple[_Arr, _Arr]:
    """Evaluate Jacobi polynomials :math:`P_j^{(0, \\beta)}(t)` and derivatives."""
    pv, dpv = np.empty((t.shape[0], j_max + 1)), np.zeros((t.shape[0], j_max + 1))
    pv[:, 0] = 1.0
    if j_max >= 1:
        pv[:, 1], dpv[:, 1] = 0.5 * ((beta + 2) * t - beta), 0.5 * (beta + 2)
    for j in range(1, j_max):
        jb, j2b = j + beta, 2.0 * j + beta
        a1, a4 = 2 * (j + 1) * (jb + 1) * j2b, 2 * j * jb * (j2b + 2)
        a2, lin = (j2b + 1) * (j2b + 2) * j2b, (j2b + 1) * (
            (j2b + 2) * j2b * t - beta * beta)
        pv[:, j + 1] = (lin * pv[:, j] - a4 * pv[:, j - 1]) / a1
        dpv[:, j + 1] = (a2 * pv[:, j] + lin * dpv[:, j] - a4 * dpv[:, j - 1]) / a1
    return pv, dpv

def eval_polyharmonic(
    pts: _Arr, order: int, *, dim: int = 3, polyharmonic_order: int = 2,
    radius: float | None = None, return_grad: bool = False,
    equilibrate: bool = False,
) -> _Out:
    """Evaluate :math:`L^2(\\hat{B}^d)`-orthonormal Almansi--Jacobi basis."""
    p, m_ord = int(order), int(polyharmonic_order)
    if dim not in (2, 3) or m_ord < 1:
        raise ValueError(f"Invalid dim={dim!r} or polyharmonic_order={m_ord!r}")
    xa, r_sc = _as_points(pts, dim), _default_radius(dim, radius)
    ir2 = 1.0 / (r_sc * r_sc)
    tv = 2.0 * np.sum(xa * xa, axis=1) * ir2 - 1.0
    lr = _eval_laplace_nd(dim, xa, p, radius=r_sc, return_grad=return_grad)
    hv, hg = lr if return_grad else (lr, None)
    assert isinstance(hv, _Arr)
    vb, gb = [], []
    for j in range(m_ord):
        for n in range(p - 2 * j + 1):
            sl = _harmonic_slice(dim, n)
            nf = math.sqrt((4 * j + 2 * n + dim) / (2 * n + dim))
            pj, dpj = _jacobi_p0_beta(j, n + 0.5 * dim - 1.0, tv)
            qj, hn = nf * pj[:, j], hv[:, sl]
            vb.append(hn * qj[:, None])
            if hg is not None:
                gb.append(hg[:, sl] * qj[:, None, None] + (
                    hn * (4.0 * ir2 * nf * dpj[:, j])[:, None]
                )[:, :, None] * xa[:, None])
    return _finalize_basis_output(
        np.concatenate(vb, 1), np.concatenate(gb, 1) if return_grad else None,
        return_grad=return_grad, equilibrate=equilibrate)

def eval_screened_biharmonic(
    pts: _Arr, order: int, kappa: float, *, dim: int = 3,
    radius: float | None = None, return_grad: bool = False,
    equilibrate: bool = False,
) -> _Out:
    """Evaluate :math:`L^2(\\hat{B}^d)` screened-biharmonic basis."""
    p, kap, r_sc = int(order), abs(float(kappa)), _default_radius(dim, radius)
    if kap * r_sc < 1e-5:
        return eval_polyharmonic(pts, p, dim=dim, polyharmonic_order=2, radius=r_sc,
                                 return_grad=return_grad, equilibrate=equilibrate)
    return eval_multi_helmholtz(
        pts, p, ((0.0j, 1), (complex(kap * kap, 0.0), 1)), dim=dim, radius=r_sc,
        return_grad=return_grad, equilibrate=equilibrate)

def eval_multi_helmholtz(
    pts: _Arr, order: int, roots: tuple[tuple[complex, int], ...], *, dim: int = 3,
    radius: float | None = None, return_grad: bool = False,
    equilibrate: bool = False,
) -> _Out:
    """Evaluate recurrence basis for :math:`\\prod_j (\\Delta - r_j)^{m_j} u = 0`."""
    r_sc, p = _default_radius(dim, radius), int(order)
    if (len(roots) == 2 and roots[0][1] == roots[1][1] == 1
            and abs(roots[0][0]) <= 1e-10 and abs(roots[1][0].imag) <= 1e-10
            and 0.0 < roots[1][0].real < (1e-5 / r_sc) ** 2):
        return eval_polyharmonic(pts, p, dim=dim, polyharmonic_order=2, radius=r_sc,
                                 return_grad=return_grad, equilibrate=equilibrate)
    rh, wr = _radial_gl_grid(p, max((math.sqrt(abs(r.real)) * r_sc for r, _ in roots
                                     if abs(r.real) > 1e-10), default=0.0))
    tvq, dmaxs, rprofs, b_vals, b_grads = 2.0 * rh * rh - 1.0, [], [], [], []
    for idx_r, (root, mult) in enumerate(roots):
        if abs(root.imag) > 1e-8:
            raise ValueError(f"Complex roots ({root!r}) are not supported.")
        rr, di = float(root.real), max(p - 2 * idx_r, 0)
        is_poly = abs(rr) <= 1e-10
        if not is_poly and mult != 1:
            raise ValueError(f"Repeated nonzero root {root!r} is unsupported.")
        kind, prm = ("helmholtz" if rr < 0.0 else "yukawa"), math.sqrt(abs(rr))
        res = (eval_polyharmonic(pts, di, dim=dim, polyharmonic_order=mult,
                                 radius=r_sc, return_grad=return_grad) if is_poly
               else _eval_bessel_nd(dim, pts, di, prm, kind=kind, radius=r_sc,
                                    return_grad=return_grad))
        vb, gb = res if return_grad else (res, None)
        assert isinstance(vb, _Arr)
        if is_poly:
            coff = 0
            for j in range(mult):
                if (nm := di - 2 * j) < 0:
                    break
                cnt = scalar_mode_count(nm, dim)
                dmaxs.append(nm)
                rprofs.append(np.column_stack([
                    math.sqrt(4 * j + 2 * n + dim)
                    * _jacobi_p0_beta(j, n + 0.5 * dim - 1.0, tvq)[0][:, j]
                    for n in range(nm + 1)]))
                b_vals.append(vb[:, coff : coff + cnt])
                if gb is not None:
                    b_grads.append(gb[:, coff : coff + cnt])
                coff += cnt
        else:
            al, mod = prm * r_sc, rr > 0.0
            dmaxs.append(di)
            rprofs.append(_miller_bessel_core(
                di, al * rh, dim=dim, modified=mod, exp_shift=al if mod else 0.0
            ) / _radial_l2_norms_bessel(dim, di, kind, _quantize_param(al))[None])
            b_vals.append(vb)
            if gb is not None:
                b_grads.append(gb)
    ov, og = [b.copy() for b in b_vals], [g.copy() for g in b_grads]
    pairs: list[tuple[list[_Arr], list[_Arr], str]] = (
        [(b_vals, ov, "nwk,kj->nwj"), (b_grads, og, "nwdk,kj->nwdj")]
        if return_grad else [(b_vals, ov, "nwk,kj->nwj")])
    for n in range(p + 1):
        if len(act := [bi for bi, dm in enumerate(dmaxs) if n <= dm]) <= 1:
            continue
        sl, sqw = _harmonic_slice(dim, n), np.sqrt(wr * (rh ** (2 * n + dim - 1)))
        _, rm = np.linalg.qr(
            np.column_stack([rprofs[bi][:, n] * sqw for bi in act]), mode="reduced")
        rm_p = rm * np.where(np.diag(rm) < 0.0, -1.0, 1.0)[:, None]
        dg = np.abs(np.diag(rm_p))
        tm = (
            np.triu(np.linalg.solve(rm_p, np.eye(len(act))))
            if (dg.size and float(np.min(dg)) > 1e-14 * float(np.max(dg)))
            else np.linalg.pinv(rm_p, rcond=1e-14)
        )
        for src_l, dst_l, sub in pairs:
            mix = np.einsum(sub, np.stack([src_l[b][:, sl] for b in act], -1), tm)
            for ki, bi in enumerate(act):
                dst_l[bi][:, sl] = mix[..., ki]
    return _finalize_basis_output(
        np.concatenate(ov, 1), np.concatenate(og, 1) if return_grad else None,
        return_grad=return_grad, equilibrate=equilibrate)
