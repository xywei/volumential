# SPDX-License-Identifier: MIT
"""Unified 3D Green's functions and FMM/direct evaluators."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import erfc

from volumential.fmm.classical_kernels_native import (
    AdaptiveClassicalFMM,
    classical_direct_eval,
)


_INV_4PI = 1.0 / (4.0 * math.pi)
_SUPPORTED = frozenset({"laplace", "yukawa", "helmholtz"})

def _helm_lam(kern: str, k_or_kappa: float) -> float | complex:
    if kern == "laplace":
        return 0.0
    if kern in ("yukawa", "helmholtz"):
        return -float(k_or_kappa) if kern == "yukawa" else 1j * float(k_or_kappa)
    raise ValueError(f"unsupported kernel {kern!r}")
def normalize_kernel_spec(
    kernel: str, k_or_kappa: float = 0.0
) -> tuple[str, float, np.dtype[Any]]:
    """Validate and normalize ``(kernel, k_or_kappa)``."""
    k, p = str(kernel).lower(), float(k_or_kappa)
    if k not in _SUPPORTED or (k != "laplace" and p < 0.0):
        raise ValueError(f"invalid kernel spec ({kernel!r}, {k_or_kappa!r})")
    dt = np.dtype(np.complex128 if k == "helmholtz" else np.float64)
    return ("laplace", 0.0, dt) if (k == "laplace" or p == 0.0) else (k, p, dt)
def _dist_powers(diff: np.ndarray):
    r2 = np.sum(diff * diff, axis=-1)
    z = r2 <= 1e-290
    r2s = np.where(z, 1.0, r2)
    r = np.sqrt(r2s)
    return r, r2s, np.where(z, 0.0, 1.0 / r), np.where(z, 0.0, 1.0 / (r * r2s))
def eval_sl_dl_kernels(
    diff: np.ndarray, normals_src: np.ndarray | None, kernel: str,
    k_or_kappa: float = 0.0, *, sign: float = 1.0, dmk_sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Evaluate single-layer, double-layer, Laplace DL, and regular DL kernels."""
    r, _, ir, ir3 = _dist_powers(diff)
    c4, k = float(sign) * _INV_4PI, kernel.lower()
    dn = None if normals_src is None else np.sum(diff * normals_src, axis=-1)
    dgl = None if dn is None else (c4 * dn * ir3)
    if dmk_sigma is not None:
        u = r / float(dmk_sigma)
        eu = erfc(u)
        gv = c4 * eu * ir
        if dgl is None or dn is None:
            return gv, None, None, None
        dg = c4 * (eu + 2.0 / math.sqrt(math.pi) * u * np.exp(-u * u)) * dn * ir3
        return gv, dg, dgl, dg - dgl
    if k == "laplace":
        if dgl is None:
            return c4 * ir, None, None, None
        return c4 * ir, dgl, dgl, np.zeros_like(dgl)
    z = _helm_lam(k, k_or_kappa) * r
    ez = np.exp(z)
    gv = c4 * ez * ir
    if dgl is None or dn is None:
        return gv, None, None, None
    f1, z2 = ez * (1.0 - z), z * z
    reg = np.where(np.abs(z) < 1e-3, -0.5 * z2 - z2 * z / 3 - z2 * z2 / 8, f1 - 1)
    return gv, c4 * f1 * dn * ir3, dgl, c4 * reg * dn * ir3
def eval_sl_grad_and_dl_grad(
    diff: np.ndarray, normals_src: np.ndarray | None, kernel: str,
    k_or_kappa: float = 0.0, *, sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(grad_x G, grad_x dG/dn_y)`` with ``diff = x - y``."""
    r, r2s, _, ir3 = _dist_powers(diff)
    ir5, c4, k = ir3 / r2s, float(sign) * _INV_4PI, kernel.lower()
    if k == "laplace":
        f1, f2 = np.ones_like(r), np.full_like(r, 3.0)
    else:
        z = _helm_lam(k, k_or_kappa) * r
        ez = np.exp(z)
        f1, f2 = ez * (1.0 - z), ez * (3.0 - 3.0 * z + z * z)
    gg = (-c4 * f1 * ir3)[..., None] * diff
    if normals_src is None:
        return gg, None
    dn = np.sum(diff * normals_src, axis=-1)
    return gg, (c4 * f1 * ir3)[..., None] * normals_src - (
        c4 * f2 * dn * ir5
    )[..., None] * diff
def eval_sl_regular_remainder(
    r: np.ndarray, diff: np.ndarray | None, kernel: str, k_or_kappa: float,
    *, sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return smooth ``C^2`` remainder ``R(r)`` and optional ``grad R``."""
    k, p, c4 = kernel.lower(), float(k_or_kappa), float(sign) * _INV_4PI
    if k not in ("yukawa", "helmholtz"):
        raise ValueError(f"remainder requires yukawa/helmholtz, got {kernel!r}")
    lam = _helm_lam(k, p)
    z, sm, rs = lam * r, (p * r) < 1e-2, np.where(r > 1e-300, r, 1.0)
    z2, z3 = z * z, z * z * z
    tay = z3 / 6.0 + z2 * z2 / 24.0 + z3 * z2 / 120.0 + z3 * z3 / 720.0
    ez1 = (
        np.expm1(z) if k == "yukawa"
        else (-2.0 * np.sin(0.5 * p * r) ** 2 + 1j * np.sin(p * r))
    )
    val = c4 * np.where(r > 1e-300, np.where(sm, tay, ez1 - z - 0.5 * z2) / rs, 0.0)
    if diff is None:
        return val, None
    td = z3 / 3.0 + z2 * z2 / 8.0 + z3 * z2 / 30.0 + z3 * z3 / 144.0
    dn = np.where(sm, td, -ez1 + z * np.exp(z) - 0.5 * z2)
    return val, (c4 * np.where(r > 1e-300, dn / rs**3, lam**3 / 3))[..., None] * diff
def classical_fmm_kwargs(kernel: str, k_or_kappa: float = 0.0) -> dict[str, Any]:
    """Return keyword arguments for :class:`AdaptiveClassicalFMM`."""
    k, p, _ = normalize_kernel_spec(kernel, k_or_kappa)
    return {"kernel": "laplace"} if k == "laplace" else {
        "kernel": k, "kappa" if k == "yukawa" else "helmholtz_k": p,
    }
def eval_global_point_or_dipole(
    src_pts: np.ndarray, tgt_pts: np.ndarray | None, *,
    charges: np.ndarray | None = None, dipoles: np.ndarray | None = None,
    kernel: str = "laplace", k_or_kappa: float = 0.0,
    pg: int = 1, fmm_tol: float = 1.0e-12, direct_threshold: int = 1_500_000,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate 3D point/dipole potential (and gradient) via direct or FMM."""
    ns, nt = len(src_pts), len(src_pts) if tgt_pts is None else len(tgt_pts)
    kw = classical_fmm_kwargs(kernel, k_or_kappa)
    ta = None if tgt_pts is None else tgt_pts.T
    if ns * nt <= direct_threshold:
        pot, grad, _ = classical_direct_eval(
            src_pts.T, targets=ta, charges=charges, dipoles=dipoles,
            normalization="green", pg=pg, **kw,
        )
    else:
        res = AdaptiveClassicalFMM(
            src_pts.T, ta, tol=fmm_tol, normalization="green", **kw
        ).evaluate(charges=charges, dipoles=dipoles, pg=pg)
        pot, grad = res.pot, res.grad
    return pot, None if grad is None else np.ascontiguousarray(grad.T)
def eval_point_sources_chunked(
    targets: np.ndarray, src_pts: np.ndarray, src_weights: np.ndarray,
    kernel: str, k_or_kappa: float = 0.0, *, sign: float = -1.0,
    tgt_chunk: int = 128, src_chunk: int = 1024,
    box_mask: np.ndarray | None = None, n_per_box: int = 1,
) -> np.ndarray:
    """Cancellation-free chunked BLAS evaluation of ``sum_j G(x_i - y_j) w_j``."""
    k, p, dt = normalize_kernel_spec(kernel, k_or_kappa)
    nt, ns = len(targets), len(src_pts)
    out = np.zeros(nt, dtype=dt)
    if nt == 0 or ns == 0:
        return out
    c4, lam = float(sign) * _INV_4PI, _helm_lam(k, p)
    sc = min(int(src_chunk), 1024) if box_mask is None else int(src_chunk)
    step = max(1, sc // n_per_box) if box_mask is not None else sc
    nblk = box_mask.shape[1] if box_mask is not None else ns
    for t0 in range(0, nt, tgt_chunk):
        t1 = min(nt, t0 + tgt_chunk)
        tx, acc = targets[t0:t1], np.zeros(t1 - t0, dtype=dt)
        for b0 in range(0, nblk, step):
            b1 = min(nblk, b0 + step)
            m = n_per_box
            s0, s1 = (b0, b1) if box_mask is None else (b0 * m, b1 * m)
            mb = (
                None if box_mask is None
                else np.repeat(box_mask[t0:t1, b0:b1], m, axis=1)
            )
            if mb is not None and not np.any(mb):
                continue
            sy = src_pts[s0:s1]
            d2 = sum((tx[:, a : a + 1] - sy[None, :, a]) ** 2 for a in range(3))
            r2 = np.maximum(d2, 1e-300)
            r = np.sqrt(r2 if mb is None else np.where(mb, r2, 1.0))
            km = (c4 / r) if k == "laplace" else (c4 * np.exp(lam * r) / r)
            acc += (km if mb is None else np.where(mb, km, 0.0)) @ src_weights[s0:s1]
        out[t0:t1] = acc
    return out
