# SPDX-License-Identifier: MIT
"""Unified 3D Green's functions and cached FMM/direct evaluators."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from typing import Any

import numpy as np
from numpy import ndarray as _a
from scipy.special import erfc

from volumential.fmm import classical_kernels_native as _ckn


_INV_4PI, _MAX_FMM_CACHE_ENTRIES = 1.0 / (4.0 * math.pi), 6
_SUPPORTED = frozenset({"laplace", "yukawa", "helmholtz"})
_FMM_CACHE: OrderedDict[str, _ckn.AdaptiveClassicalFMM] = OrderedDict()

def clear_fmm_cache() -> None:
    """Clear cached geometry-only :class:`AdaptiveClassicalFMM` trees."""
    _FMM_CACHE.clear()

def _lam(k: str, p: float) -> float | complex:
    if k in ("yukawa", "helmholtz"):
        return -float(p) if k == "yukawa" else 1j * float(p)
    raise ValueError(f"unsupported kernel {k!r}")

def normalize_kernel_spec(
    kernel: str, k_or_kappa: float = 0.0,
) -> tuple[str, float, np.dtype[Any]]:
    """Validate and normalize ``(kernel, k_or_kappa)``."""
    k, p = str(kernel).lower(), float(k_or_kappa)
    if k not in _SUPPORTED or (k != "laplace" and p < 0.0):
        raise ValueError(f"invalid kernel spec ({kernel!r}, {k_or_kappa!r})")
    dt = np.dtype(np.complex128 if k == "helmholtz" else np.float64)
    return ("laplace", 0.0, dt) if (k == "laplace" or p == 0.0) else (k, p, dt)

def _dist_powers(diff: _a):
    r2 = np.sum(diff * diff, axis=-1)
    z = r2 <= 1e-290
    r2s = np.where(z, 1.0, r2)
    r = np.sqrt(r2s)
    return r, r2s, np.where(z, 0.0, 1.0 / r), np.where(z, 0.0, 1.0 / (r * r2s))

def eval_sl_dl_kernels(
    diff: _a, normals_src: _a | None, kernel: str, k_or_kappa: float = 0.0, *,
    sign: float = 1.0, dmk_sigma: float | None = None,
) -> tuple[_a, _a | None, _a | None, _a | None]:
    """Evaluate single-layer, double-layer, Laplace DL, and regular DL kernels."""
    r, _, ir, ir3 = _dist_powers(diff)
    c4, k = float(sign) * _INV_4PI, kernel.lower()
    if dmk_sigma is not None:
        u = r / float(dmk_sigma)
        eu = erfc(u)
        gv, f1 = c4 * eu * ir, eu + (2 / math.sqrt(math.pi)) * u * np.exp(-u * u)
        reg: Any = None
    elif k == "laplace":
        gv, f1, reg = c4 * ir, 1.0, 0.0
    else:
        z = _lam(k, k_or_kappa) * r
        ez, z2 = np.exp(z), z * z
        gv, f1 = c4 * ez * ir, ez * (1.0 - z)
        reg = np.where(np.abs(z) < 1e-3, -z2 * (0.5 + z / 3 + z2 / 8), f1 - 1.0)
    if normals_src is None:
        return gv, None, None, None
    dgl = c4 * np.sum(diff * normals_src, axis=-1) * ir3
    dg = f1 * dgl
    return gv, dg, dgl, (dg - dgl if reg is None else reg * dgl)

def eval_sl_grad_and_dl_grad(
    diff: _a, normals_src: _a | None, kernel: str, k_or_kappa: float = 0.0, *,
    sign: float = 1.0,
) -> tuple[_a, _a | None]:
    """Return ``(grad_x G, grad_x dG/dn_y)`` with ``diff = x - y``."""
    r, r2s, _, ir3 = _dist_powers(diff)
    c4, k = float(sign) * _INV_4PI, kernel.lower()
    if k == "laplace":
        f1, f2 = 1.0, 3.0
    else:
        z = _lam(k, k_or_kappa) * r
        ez = np.exp(z)
        f1, f2 = ez * (1.0 - z), ez * (3.0 - 3.0 * z + z * z)
    c1 = (c4 * f1 * ir3)[..., None]
    if normals_src is None:
        return -c1 * diff, None
    c2 = (c4 * f2 * np.sum(diff * normals_src, axis=-1) * ir3 / r2s)[..., None]
    return -c1 * diff, c1 * normals_src - c2 * diff

def eval_sl_regular_remainder(
    r: _a, diff: _a | None, kernel: str, k_or_kappa: float, *, sign: float = 1.0,
) -> tuple[_a, _a | None]:
    """Return smooth ``C^2`` remainder ``R(r)`` and optional ``grad R``."""
    k, p, c4 = kernel.lower(), float(k_or_kappa), float(sign) * _INV_4PI
    lam = _lam(k, p)
    z, sm, rs = lam * r, (p * r) < 1e-2, np.where(r > 1e-300, r, 1.0)
    z2, z3 = z * z, z * z * z
    tay = z3 * (1 / 6 + z * (1 / 24 + z * (1 / 120 + z / 720)))
    ez1 = (
        np.expm1(z) if k == "yukawa"
        else -2.0 * np.sin(0.5 * p * r) ** 2 + 1j * np.sin(p * r)
    )
    val = c4 * np.where(r > 1e-300, np.where(sm, tay, ez1 - z - 0.5 * z2) / rs, 0.0)
    if diff is None:
        return val, None
    td = z3 * (1 / 3 + z * (1 / 8 + z * (1 / 30 + z / 144)))
    dn = np.where(sm, td, -ez1 + z * np.exp(z) - 0.5 * z2)
    return val, (c4 * np.where(r > 1e-300, dn / rs**3, lam**3 / 3))[..., None] * diff

def classical_fmm_kwargs(kernel: str, k_or_kappa: float = 0.0) -> dict[str, Any]:
    """Return keyword arguments for :class:`AdaptiveClassicalFMM`."""
    k, p, _ = normalize_kernel_spec(kernel, k_or_kappa)
    return {"kernel": "laplace"} if k == "laplace" else {
        "kernel": k, "kappa" if k == "yukawa" else "helmholtz_k": p,
    }

def eval_global_point_or_dipole(
    src_pts: _a, tgt_pts: _a | None, *, charges: _a | None = None,
    dipoles: _a | None = None, kernel: str = "laplace", k_or_kappa: float = 0.0,
    pg: int = 1, fmm_tol: float = 1e-12, direct_threshold: int = 1_500_000,
    cache_fmm: bool = False,
) -> tuple[_a, _a | None]:
    """Evaluate 3D point/dipole potential (and gradient) via direct or FMM."""
    ns, nt = len(src_pts), len(src_pts if tgt_pts is None else tgt_pts)
    kern, param, _ = normalize_kernel_spec(kernel, k_or_kappa)
    kw = classical_fmm_kwargs(kern, param)
    ta = None if tgt_pts is None else tgt_pts.T
    if ns * nt <= direct_threshold:
        pot, grad, _ = _ckn.classical_direct_eval(
            src_pts.T, targets=ta, charges=charges, dipoles=dipoles,
            normalization="green", pg=pg, **kw,
        )
    else:
        fmm, key = None, None
        if cache_fmm:
            h = hashlib.sha256(f"{kern}:{param:.16g}:{fmm_tol:.16g}".encode())
            for t, x in ((b":s:", src_pts), (b":t:", tgt_pts)):
                if x is None:
                    h.update(t + b"-")
                else:
                    a = np.ascontiguousarray(x, float)
                    h.update(t + f"{a.shape}:".encode() + a.tobytes())
            if (fmm := _FMM_CACHE.get(key := h.hexdigest())) is not None:
                _FMM_CACHE.move_to_end(key)
        if fmm is None:
            fmm = _ckn.AdaptiveClassicalFMM(
                src_pts.T, ta, tol=fmm_tol, normalization="green", **kw
            )
            if key is not None:
                _FMM_CACHE[key] = fmm
                while len(_FMM_CACHE) > _MAX_FMM_CACHE_ENTRIES:
                    _FMM_CACHE.popitem(last=False)
        res = fmm.evaluate(charges=charges, dipoles=dipoles, pg=pg)
        pot, grad = res.pot, res.grad
    return pot, None if grad is None else np.ascontiguousarray(grad.T)

def eval_point_sources_chunked(
    targets: _a, src_pts: _a, src_weights: _a, kernel: str, k_or_kappa: float = 0.0,
    *, sign: float = -1.0, tgt_chunk: int = 128, src_chunk: int = 1024,
    box_mask: _a | None = None, n_per_box: int = 1,
) -> _a:
    """Cancellation-free chunked BLAS evaluation of ``sum_j G(x_i - y_j) w_j``."""
    k, p, dt = normalize_kernel_spec(kernel, k_or_kappa)
    nt, ns, bm = len(targets), len(src_pts), box_mask
    out = np.zeros(nt, dtype=dt)
    if nt == 0 or ns == 0:
        return out
    c4, lam = float(sign) * _INV_4PI, (0.0 if k == "laplace" else _lam(k, p))
    sc = min(int(src_chunk), 1024) if bm is None else int(src_chunk)
    step, nblk = (sc, ns) if bm is None else (max(1, sc // n_per_box), bm.shape[1])
    for t0 in range(0, nt, tgt_chunk):
        tx = targets[t0 : (t1 := min(nt, t0 + tgt_chunk))]
        acc = np.zeros(t1 - t0, dtype=dt)
        for b0 in range(0, nblk, step):
            b1 = min(nblk, b0 + step)
            mb = None if bm is None else np.repeat(bm[t0:t1, b0:b1], n_per_box, 1)
            if mb is not None and not mb.any():
                continue
            s0, s1 = (b0, b1) if bm is None else (b0 * n_per_box, b1 * n_per_box)
            sy = src_pts[s0:s1]
            d2 = sum((tx[:, a : a + 1] - sy[None, :, a]) ** 2 for a in range(3))
            r2 = np.maximum(d2, 1e-300)
            r = np.sqrt(r2 if mb is None else np.where(mb, r2, 1.0))
            km = (c4 / r) if k == "laplace" else (c4 * np.exp(lam * r) / r)
            acc += (km if mb is None else np.where(mb, km, 0.0)) @ src_weights[s0:s1]
        out[t0:t1] = acc
    return out
