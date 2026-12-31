# SPDX-License-Identifier: MIT
"""Unified 3D Green's functions and FMM/direct evaluators for Laplace, Yukawa, and
Helmholtz."""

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
_SUPPORTED_KERNELS = frozenset({"laplace", "yukawa", "helmholtz"})


def normalize_kernel_spec(
    kernel: str, k_or_kappa: float = 0.0
) -> tuple[str, float, np.dtype[Any]]:
    """Validate and normalize ``(kernel, k_or_kappa)`` returning
    ``(kern, param, dtype)``."""
    kern = str(kernel).lower()
    if kern not in _SUPPORTED_KERNELS:
        raise ValueError(
            f"unsupported kernel {kernel!r}; expected "
            f"one of {sorted(_SUPPORTED_KERNELS)}"
        )
    param = float(k_or_kappa)
    if kern != "laplace" and param < 0.0:
        raise ValueError(
            f"k_or_kappa must be non-negative for "
            f"{kern!r}, got {param!r}"
        )
    if kern != "laplace" and param == 0.0:
        return "laplace", 0.0, np.dtype(
            np.complex128 if kern == "helmholtz" else np.float64
        )
    return kern, (0.0 if kern == "laplace" else param), np.dtype(
        np.complex128 if kern == "helmholtz" else np.float64
    )


def _dist_powers(diff: np.ndarray) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    r2 = np.sum(diff * diff, axis=-1)
    z = r2 <= 1e-290
    r2_s = np.where(z, 1.0, r2)
    r = np.sqrt(r2_s)
    inv_r = np.where(z, 0.0, 1.0 / r)
    inv_r3 = np.where(z, 0.0, 1.0 / (r * r2_s))
    return r, r2_s, inv_r, inv_r3


def eval_sl_dl_kernels(
    diff: np.ndarray, normals_src: np.ndarray | None, kernel: str,
    k_or_kappa: float = 0.0,
    *, sign: float = 1.0, dmk_sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Evaluate single-layer ``G``, double-layer ``dG/dn_y``, ``dG_lap/dn_y``, and
    ``dG_reg/dn_y``."""
    r, _, inv_r, inv_r3 = _dist_powers(diff)
    c4 = float(sign) * _INV_4PI
    dot_n = None if normals_src is None else np.sum(diff * normals_src, axis=-1)
    dg_lap = None if dot_n is None else (c4 * dot_n * inv_r3)
    kern = kernel.lower()

    if dmk_sigma is not None:
        u = r / float(dmk_sigma)
        erfc_u = erfc(u)
        g_val = c4 * erfc_u * inv_r
        if dot_n is None or dg_lap is None:
            return g_val, None, None, None
        dg_dn = c4 * (
            erfc_u + (2.0 / math.sqrt(math.pi)) * u * np.exp(-(u * u))
        ) * dot_n * inv_r3
        return g_val, dg_dn, dg_lap, dg_dn - dg_lap

    if kern == "laplace":
        return (c4 * inv_r, None, None, None) if dg_lap is None else (
            c4 * inv_r, dg_lap, dg_lap, np.zeros_like(dg_lap)
        )

    if kern not in ("yukawa", "helmholtz"):
        raise ValueError(f"unsupported kernel {kernel!r}")
    z_arg = (-float(k_or_kappa) if kern == "yukawa" else 1j * float(k_or_kappa)) * r
    ez = np.exp(z_arg)
    g_val = c4 * ez * inv_r
    if dot_n is None or dg_lap is None:
        return g_val, None, None, None
    f1 = ez * (1.0 - z_arg)
    z2 = z_arg * z_arg
    reg_f = np.where(
        np.abs(z_arg) < 1e-3, -0.5 * z2 - (z2 * z_arg) / 3.0 - (z2 * z2) / 8.0,
        f1 - 1.0
    )
    return g_val, c4 * f1 * dot_n * inv_r3, dg_lap, c4 * reg_f * dot_n * inv_r3


def eval_sl_grad_and_dl_grad(
    diff: np.ndarray, normals_src: np.ndarray | None, kernel: str,
    k_or_kappa: float = 0.0, *, sign: float = 1.0
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(grad_x G, grad_x dG/dn_y)`` with ``diff = x - y``."""
    r, r2_s, _, inv_r3 = _dist_powers(diff)
    inv_r5 = inv_r3 / r2_s
    c4, kern = float(sign) * _INV_4PI, kernel.lower()
    if kern == "laplace":
        f1, f2 = np.ones_like(r), np.full_like(r, 3.0)
    elif kern in ("yukawa", "helmholtz"):
        z_arg = (
            -float(k_or_kappa) if kern == "yukawa" else 1j * float(k_or_kappa)
        ) * r
        ez = np.exp(z_arg)
        f1, f2 = ez * (1.0 - z_arg), ez * (3.0 - 3.0 * z_arg + z_arg * z_arg)
    else:
        raise ValueError(f"unsupported kernel {kernel!r}")

    grad_g = (-c4 * f1 * inv_r3)[..., None] * diff
    if normals_src is None:
        return grad_g, None
    dot_n = np.sum(diff * normals_src, axis=-1)
    return grad_g, (c4 * f1 * inv_r3)[
        ..., None
    ] * normals_src - (c4 * f2 * dot_n * inv_r5)[..., None] * diff


def eval_sl_regular_remainder(
    r: np.ndarray, diff: np.ndarray | None, kernel: str, k_or_kappa: float, *,
    sign: float = 1.0
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return smooth ``C^2`` remainder ``R(r) = G - G_Lap - c0 - c2 * (-r/(8*pi))``
    and ``grad R``."""
    kern, param, c4 = kernel.lower(), float(k_or_kappa), float(sign) * _INV_4PI
    if kern not in ("yukawa", "helmholtz"):
        raise ValueError(
            f"remainder only defined for yukawa/helmholtz, "
            f"got {kernel!r}"
        )
    lam = -param if kern == "yukawa" else 1j * param
    z = lam * r
    small = (param * r) < 1e-2
    r_safe = np.where(r > 1e-300, r, 1.0)
    z2 = z * z
    z3 = z2 * z
    tay = z3 / 6.0 + (z2 * z2) / 24.0 + (z3 * z2) / 120.0 + (z3 * z3) / 720.0
    ez_m1 = np.expm1(z) if kern == "yukawa" else (
        -2.0 * (np.sin(0.5 * param * r) ** 2) + 1j * np.sin(param * r)
    )
    val = c4 * np.where(
        r > 1e-300, np.where(small, tay, ez_m1 - z - 0.5 * z2) / r_safe, 0.0
    )
    if diff is None:
        return val, None
    tay_d = z3 / 3.0 + (z2 * z2) / 8.0 + (z3 * z2) / 30.0 + (z3 * z3) / 144.0
    d_num = np.where(small, tay_d, -ez_m1 + z * np.exp(z) - 0.5 * z2)
    fac = c4 * np.where(
        r > 1e-300, d_num / (r_safe * r_safe * r_safe), (lam**3) / 3.0
    )
    return val, fac[..., None] * diff


def classical_fmm_kwargs(kernel: str, k_or_kappa: float = 0.0) -> dict[str, Any]:
    """Return keyword arguments for :class:`AdaptiveClassicalFMM` /
    :func:`classical_direct_eval`."""
    kern = kernel.lower()
    if kern == "laplace" or (
        kern in ("yukawa", "helmholtz") and float(k_or_kappa) == 0.0
    ):
        return {"kernel": "laplace"}
    if kern == "yukawa":
        return {"kernel": "yukawa", "kappa": float(k_or_kappa)}
    if kern == "helmholtz":
        return {"kernel": "helmholtz", "helmholtz_k": float(k_or_kappa)}
    raise ValueError(f"unsupported kernel {kernel!r}")


def eval_global_point_or_dipole(
    src_pts: np.ndarray, tgt_pts: np.ndarray | None, *,
    charges: np.ndarray | None = None,
    dipoles: np.ndarray | None = None, kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    pg: int = 1, fmm_tol: float = 1.0e-12, direct_threshold: int = 1_500_000,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate 3D point/dipole potential (and optional gradient) via direct or FMM.
    """
    n_s, n_t = len(src_pts), len(src_pts) if tgt_pts is None else len(tgt_pts)
    kw, t_arg = classical_fmm_kwargs(
        kernel, k_or_kappa
    ), None if tgt_pts is None else tgt_pts.T
    if n_s * n_t <= direct_threshold:
        pot, grad, _ = classical_direct_eval(
            src_pts.T, targets=t_arg, charges=charges, dipoles=dipoles,
            normalization="green", pg=pg, **kw
        )
        return pot, None if grad is None else np.ascontiguousarray(grad.T)
    res = AdaptiveClassicalFMM(
        src_pts.T, t_arg, tol=fmm_tol, normalization="green", **kw
    ).evaluate(charges=charges, dipoles=dipoles, pg=pg)
    return res.pot, None if res.grad is None else np.ascontiguousarray(res.grad.T)


def eval_point_sources_chunked(
    targets: np.ndarray, src_pts: np.ndarray, src_weights: np.ndarray, kernel: str,
    k_or_kappa: float = 0.0, *, sign: float = -1.0, tgt_chunk: int = 128,
    src_chunk: int = 1024,
) -> np.ndarray:
    """Cancellation-free chunked BLAS evaluation of ``sum_j G(x_i - y_j) w_j``."""
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    n_t, n_s = len(targets), len(src_pts)
    out = np.zeros(n_t, dtype=dtype)
    if n_t == 0 or n_s == 0:
        return out
    c4, sc = float(sign) * _INV_4PI, min(int(src_chunk), 1024)
    lam = 0.0 if kern == "laplace" else (-param if kern == "yukawa" else 1j * param)
    for t0 in range(0, n_t, tgt_chunk):
        tx = targets[t0 : min(n_t, t0 + tgt_chunk)]
        acc = np.zeros(len(tx), dtype=dtype)
        for s0 in range(0, n_s, sc):
            sy = src_pts[s0 : min(n_s, s0 + sc)]
            dx, dy, dz = tx[:, 0:1] - sy[
                None, :, 0
            ], tx[:, 1:2] - sy[None, :, 1], tx[:, 2:3] - sy[None, :, 2]
            r = np.sqrt(np.maximum(dx * dx + dy * dy + dz * dz, 1e-300))
            kmat = (c4 / r) if kern == "laplace" else (c4 * np.exp(lam * r) / r)
            acc += kmat @ src_weights[s0 : min(n_s, s0 + sc)]
        out[t0 : t0 + len(tx)] = acc
    return out
