# SPDX-License-Identifier: MIT
"""Separable Sum-of-Gaussians (SOG) 3D List 1 near-field boxcode tables.

Implements a compact, cache-resident engineering representation of 3D same-level
List 1 volume-potential interactions on Gauss--Legendre tensor-product boxes by
combining published Sum-of-Gaussians kernel approximations (Beylkin & Monzon
2005, 2010; Askham & Cerfon 2017; Greengard & Jiang 2018) with exact 1D
localized Gauss--Legendre box-integral quadrature and a 3-stage separable
tensor sweep.

Mathematical structure
----------------------

For a 3D radial Green's function :math:`G(r)` (Laplace :math:`1/(4\\pi r)`,
Yukawa :math:`e^{-\\kappa r}/(4\\pi r)`, or Helmholtz
:math:`e^{i k r}/(4\\pi r)`) on the List 1 interaction domain
:math:`r \\in (0, 2\\sqrt{3}\\,h]`, we represent :math:`G(r)` as

.. math::

    G(r) \\approx \\sum_{m=1}^{M} w_m\\, e^{-\\alpha_m r^2}
    + \\Delta G_{\\mathrm{tail}}(r),

constructed as follows:

1. **Infinite-line trapezoidal quadrature in log-scale**
   (:math:`t = e^s`, :math:`\\alpha = t^2`): exploits the exact Gaussian
   integral identity

   .. math::

       \\frac{e^{-\\kappa r}}{4\\pi r}
       = \\frac{1}{2\\pi^{3/2}} \\int_{-\\infty}^{\\infty}
         \\exp\\!\\left(-r^2 e^{2s} - \\frac{\\kappa^2}{4} e^{-2s} + s\\right) ds,

   whose Poisson-summation aliasing error decays super-exponentially as
   :math:`O(e^{-\\pi^2 / (2 h_s)})` with zero truncation endpoint error.
2. **Beylkin--Monzon HSVD / Matrix-Pencil compression of smooth tails**:

   - For Laplace and low-screening Yukawa, the infinite small-:math:`\\alpha`
     sum (:math:`\\alpha_k r_{\\max}^2 \\le 1`) is compressed into a handful of
     real Gaussians on :math:`u = r^2 \\in [0, r_{\\max}^2]`.
   - For Helmholtz, the real singular sum for :math:`t \\ge t_0` cancels every
     singular odd power of :math:`r`, leaving an even smooth remainder
     :math:`R(r) = F(r^2)` that HSVD compresses into :math:`\\sim 10\\text{--}20`
     complex Gaussians while keeping all singular terms strictly real.

3. **Exact analytic large-:math:`\\alpha` tail moments**:
   Above :math:`t_{\\max}` chosen so the remaining Gaussians vanish before the
   nearest box face from every Gauss--Legendre node, the 3D box integral of
   :math:`\\Delta G_{\\mathrm{tail}}` equals the full-space Gaussian
   convolution :math:`c_0 f + c_1 \\Delta f + c_2 \\Delta^2 f` to target
   tolerance, where :math:`c_0, c_1, c_2` are exact discrete tail moments and
   :math:`\\Delta` is applied via a single separable 1D second-derivative matrix
   :math:`D_2`.
4. **Separable 1D box integrals, parity folding, and low-rank off-box factors**:
   Each Gaussian factors exactly as
   :math:`e^{-\\alpha_m r^2} = \\prod_{a=1}^{3} e^{-\\alpha_m (x_a - x_a')^2}`.
   Only two 1D :math:`q \\times q` matrices (:math:`\\Delta = 0` and
   :math:`\\Delta = +1`) are needed per term because :math:`\\Delta = -1` is
   the exact index-reversed copy of :math:`\\Delta = +1` and
   :math:`\\Delta = 0` is centrosymmetric (halving storage and FLOPs via
   even/odd parity blocks). Off-box factors :math:`\\Delta = \\pm 1` are
   skipped when negligible (self-only terms) and SVD-factored when
   :math:`2 r < q`.
5. **3-stage separable grid apply**:
   All 27 List 1 interactions for a grid of boxes factor into 3 sequential 1D
   sweeps (Z, Y, X) costing :math:`O(M q^4)` FLOPs per box with
   :math:`O(M q^2)` L1/L2-hot storage, executed by a cached C99 + OpenMP
   kernel with an exact pure-NumPy fallback.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import lstsq, svd

from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


#: Supported constant-coefficient 3D elliptic PDE kernel families.
KernelKind = Literal["laplace", "yukawa", "helmholtz"]

#: Execution backend selector for List 1 SOG application.
ApplyBackend = Literal["auto", "c", "numpy"]

#: Canonical integer box-unit offsets for the 3 non-self 3D List 1 orbits.
CANONICAL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = (
    (-1, 0, 0),
    (-1, -1, 0),
    (-1, -1, -1),
)

#: All 26 non-self 3D same-level List 1 integer offsets.
ALL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)

#: Maximum supported Helmholtz dimensionless wavenumber ``k * h`` for SOG tables.
MAX_HELMHOLTZ_KH: float = 8.0

_MAX_C_Q = 64
_CC_ENV_VARS: tuple[str, ...] = ("VOLUMENTIAL_CC", "LOOPTY_CC", "CC")
_C_LIB_LOCK = threading.Lock()
_C_LIB_STATE: dict[str, Any] = {"probed": False, "lib": None, "cc": None}


def _validate_kernel_and_param(
    kernel: str, param: float
) -> tuple[KernelKind, float, np.dtype[Any]]:
    """Validate *kernel* and *param*, returning ``(kind, param_f, dtype)``."""
    kind = str(kernel).lower().strip()
    p_val = float(param)
    if not math.isfinite(p_val) or p_val < 0.0:
        raise ValueError(f"param must be finite and >= 0, got {param!r}")
    if kind == "laplace":
        if p_val != 0.0:
            raise ValueError(f"laplace kernel requires param=0.0, got {param!r}")
        return "laplace", 0.0, np.dtype(np.float64)
    if kind == "yukawa":
        if p_val <= 0.0:
            raise ValueError(f"yukawa kernel requires param > 0, got {param!r}")
        return "yukawa", p_val, np.dtype(np.float64)
    if kind == "helmholtz":
        if p_val <= 0.0:
            raise ValueError(f"helmholtz kernel requires param > 0, got {param!r}")
        return "helmholtz", p_val, np.dtype(np.complex128)
    raise ValueError(
        f"unsupported kernel={kernel!r}; "
        "expected 'laplace', 'yukawa', or 'helmholtz'"
    )


def _gl_second_derivative_1d(q_order: int) -> np.ndarray:
    """Return exact 1D second-derivative matrix on GL nodes in ``[-0.5, 0.5]``."""
    xi_raw, _ = leggauss(int(q_order))
    xi = 0.5 * xi_raw
    bw = barycentric_lagrange_weights(xi)
    diff = xi[:, None] - xi[None, :]
    np.fill_diagonal(diff, 1.0)
    d1 = (bw[None, :] / bw[:, None]) / diff
    np.fill_diagonal(d1, 0.0)
    np.fill_diagonal(d1, -np.sum(d1, axis=1))
    return np.ascontiguousarray(d1 @ d1, dtype=np.float64)


def _centrosymmetric_parity_blocks(
    mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a centrosymmetric ``(q, q)`` matrix into exact even/odd blocks.

    For any vector :math:`v \\in \\mathbb{K}^q`, letting
    :math:`v_e[j] = v[j] + v[q-1-j]` (and :math:`v_e[h] = v[h]` for odd
    :math:`q`) and :math:`v_o[j] = v[j] - v[q-1-j]`, the matrix-vector product
    satisfies :math:`(M v)[i] = (E v_e)[i] + (O v_o)[i]` and
    :math:`(M v)[q-1-i] = (E v_e)[i] - (O v_o)[i]`.
    """
    q = int(mat.shape[0])
    q_half = q // 2
    q_ev = (q + 1) // 2
    q_od = q_half
    e_blk = np.empty((q_ev, q_ev), dtype=mat.dtype)
    o_blk = np.empty((q_od, q_od), dtype=mat.dtype)
    if q_half > 0:
        e_blk[:, :q_half] = 0.5 * (
            mat[:q_ev, :q_half] + mat[:q_ev, q - 1 : q - 1 - q_half : -1]
        )
        o_blk[:, :] = 0.5 * (
            mat[:q_od, :q_half] - mat[:q_od, q - 1 : q - 1 - q_half : -1]
        )
    if q & 1:
        e_blk[:, q_half] = mat[:q_ev, q_half]
    return np.ascontiguousarray(e_blk), np.ascontiguousarray(o_blk)


def _apply_parity_1d_last(
    arr: np.ndarray, e_blk: np.ndarray, o_blk: np.ndarray
) -> np.ndarray:
    """Apply parity-folded centrosymmetric operator along the last axis."""
    q = int(arr.shape[-1])
    q_half = q // 2
    out_dt = np.result_type(arr.dtype, e_blk.dtype)
    arr_prom = np.asarray(arr, dtype=out_dt)
    out = np.empty(arr_prom.shape, dtype=out_dt)

    if q_half > 0:
        lo = arr_prom[..., :q_half]
        hi = arr_prom[..., q - 1 : q - 1 - q_half : -1]
        ve_head = lo + hi
        vo = lo - hi
        if q & 1:
            ve = np.concatenate(
                [ve_head, arr_prom[..., q_half : q_half + 1]], axis=-1
            )
        else:
            ve = ve_head
        ye = ve @ e_blk.T
        yo = vo @ o_blk.T
        out[..., :q_half] = ye[..., :q_half] + yo
        out[..., q - 1 : q - 1 - q_half : -1] = ye[..., :q_half] - yo
        if q & 1:
            out[..., q_half] = ye[..., q_half]
    else:
        out[..., 0] = arr_prom[..., 0] * e_blk[0, 0]
    return out


def _hsvd_exponential_fit(
    f_samples: np.ndarray,
    u_max: float,
    tol: float,
    *,
    real_only: bool,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit smooth uniform samples ``F(u_n)`` by a compact sum of exponentials.

    Uses the Hankel singular value decomposition / matrix-pencil method of
    Beylkin & Monzon (2005) on uniform samples over ``[0, u_max]``. Clamps the
    singular-value cutoff above the IEEE-754 Hankel noise floor and selects the
    best-conditioned rank around the threshold by minimizing the (optionally
    weighted) residual.
    """
    n = int(f_samples.size)
    l_rows = n // 2
    idx = np.arange(l_rows)[:, None] + np.arange(n - l_rows + 1)[None, :]
    hankel = f_samples[idx]
    u_mat, s_vals, _ = svd(hankel, full_matrices=False)
    if s_vals.size == 0 or float(s_vals[0]) == 0.0:
        dt = np.float64 if real_only else np.complex128
        return np.zeros(0, dtype=dt), np.zeros(0, dtype=dt)

    s0 = float(s_vals[0])
    # Never enter the IEEE-754 Hankel singular-value noise floor (~1e-15).
    eff_tol = max(float(tol), 2.0e-14)
    r0 = int(np.sum(s_vals > s0 * eff_tol))
    r0 = max(1, min(r0, l_rows - 1))
    # Cap candidate ranks to those clearly above numerical noise (~5e-15)
    r_max_clean = max(1, min(int(np.sum(s_vals > s0 * 5.0e-15)), l_rows - 1))
    candidates = sorted(
        {
            max(1, min(r, r_max_clean))
            for r in (r0 - 1, r0, r0 + 1)
            if 1 <= r <= r_max_clean
        }
    )

    du = float(u_max) / float(n - 1)
    u_grid = np.linspace(0.0, float(u_max), n)
    rw = (
        np.asarray(sample_weights, dtype=np.float64)
        if sample_weights is not None
        else np.ones(n, dtype=np.float64)
    )

    best_err = math.inf
    best_coeffs: np.ndarray | None = None
    best_betas: np.ndarray | None = None

    for rank in candidates:
        u_r = u_mat[:, :rank]
        shift_res: Any = lstsq(u_r[:-1, :], u_r[1:, :])
        shift_op = np.asarray(shift_res[0])
        poles = np.linalg.eigvals(shift_op)

        keep = (np.abs(poles) > 1.0e-12) & (np.abs(poles) < 1.05)
        poles = poles[keep]
        betas = -np.log(poles) / du
        if real_only:
            is_real = np.abs(np.imag(betas)) < 1.0e-5 * np.maximum(
                1.0, np.abs(betas)
            )
            betas = np.real(betas[is_real])
            betas = np.clip(betas, 0.0, None)
            betas = np.sort(betas)
            if betas.size > 1:
                unique_b = [float(betas[0])]
                for val in betas[1:]:
                    if abs(float(val) - unique_b[-1]) > 1.0e-7 * max(
                        1.0, abs(unique_b[-1])
                    ):
                        unique_b.append(float(val))
                betas = np.asarray(unique_b, dtype=np.float64)
            else:
                betas = np.asarray(betas, dtype=np.float64)
            if betas.size == 0:
                betas = np.asarray([0.0], dtype=np.float64)
        else:
            betas = np.asarray(betas, dtype=np.complex128)
            if betas.size == 0:
                betas = np.asarray([0.0 + 0.0j], dtype=np.complex128)

        vand = np.exp(-np.outer(u_grid, betas))
        coeff_res: Any = lstsq(vand * rw[:, None], f_samples * rw)
        coeffs = np.asarray(coeff_res[0])
        fit_err = float(np.max(np.abs((vand @ coeffs - f_samples) * rw)))
        if fit_err < best_err:
            best_err = fit_err
            best_coeffs = coeffs
            best_betas = betas

    assert best_coeffs is not None and best_betas is not None
    if real_only:
        return (
            np.ascontiguousarray(np.real(best_coeffs), dtype=np.float64),
            np.ascontiguousarray(np.real(best_betas), dtype=np.float64),
        )
    return (
        np.ascontiguousarray(best_coeffs, dtype=np.complex128),
        np.ascontiguousarray(best_betas, dtype=np.complex128),
    )


@dataclass(frozen=True)
class List1SOGConfig:
    """Configuration for a separable Sum-of-Gaussians 3D List 1 table.

    :arg quad_order: 1D Gauss--Legendre polynomial order :math:`q \\ge 2`.
    :arg kernel: PDE kernel family (``"laplace"``, ``"yukawa"``, or
        ``"helmholtz"``).
    :arg param: Screening :math:`\\kappa > 0` for Yukawa, wavenumber
        :math:`k > 0` for Helmholtz, or ``0.0`` for Laplace.
    :arg box_extent: Physical side length :math:`h > 0` of a leaf box.
    :arg tol: Target relative volume-integral accuracy in ``(0, 1)``
        (e.g. ``1e-10`` or ``1e-12``).
    :arg compress_offbox_svd: If ``True``, SVD-factor off-box 1D matrices
        :math:`G^{(1D)}_{m, +1}` whenever :math:`2 r_m < q` to cut storage
        and FLOPs.
    """

    quad_order: int
    kernel: KernelKind = "laplace"
    param: float = 0.0
    box_extent: float = 1.0
    tol: float = 1.0e-10
    compress_offbox_svd: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.quad_order, bool) or int(self.quad_order) < 2:
            raise ValueError(
                f"quad_order must be an integer >= 2, got {self.quad_order!r}"
            )
        kind, p_val, _ = _validate_kernel_and_param(self.kernel, self.param)
        if (
            not math.isfinite(float(self.box_extent))
            or float(self.box_extent) <= 0.0
        ):
            raise ValueError(
                f"box_extent must be finite and > 0, got {self.box_extent!r}"
            )
        if kind == "helmholtz" and p_val * float(self.box_extent) > MAX_HELMHOLTZ_KH:
            raise ValueError(
                f"helmholtz SOG tables require param * box_extent <= "
                f"{MAX_HELMHOLTZ_KH}, got {p_val * float(self.box_extent)!r}"
            )
        tol_f = float(self.tol)
        if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {self.tol!r}")


@dataclass(frozen=True)
class SOGKernelExpansion:
    """Sum-of-Gaussians expansion of a 3D radial Green's function on a unit box.

    Separates purely real singular/screened Gaussians from complex smooth
    remainder Gaussians (used only by Helmholtz), and carries the exact
    analytic moments ``(c0, c1, c2)`` of the truncated large-:math:`\\alpha`
    tail scaled to the physical box width :math:`h`.
    """

    real_weights: np.ndarray
    real_alphas: np.ndarray
    complex_weights: np.ndarray
    complex_alphas: np.ndarray
    tail_moments: tuple[float, float, float]
    h_s: float
    t_max: float

    @property
    def n_terms(self) -> int:
        """Total number of Gaussian terms (real + complex)."""
        return int(self.real_weights.size + self.complex_weights.size)


@dataclass(frozen=True)
class SOGMemoryReport:
    """Exact storage breakdown of a :class:`List1SOGTable` vs dense tables."""

    quad_order: int
    n_q: int
    n_terms: int
    n_real_terms: int
    n_complex_terms: int
    n_coupled_terms: int
    n_self_only_terms: int
    sog_real_scalars: int
    sog_storage_scalars: int
    sog_total_bytes: int
    dense_26_neighbors_bytes: int
    dense_all_27_bytes: int
    total_compression_ratio: float


@dataclass(frozen=True)
class SOGFlopReport:
    """Exact counted floating-point work per box for 3-stage separable SOG apply."""

    quad_order: int
    n_terms: int
    n_coupled_terms: int
    n_self_only_terms: int
    real_flops_per_box: int
    tail_flops_per_box: int
    total_flops_per_box: int
    dense_27_flops_per_box: int
    flops_speedup_vs_dense: float


def build_sog_kernel_expansion(
    kernel: KernelKind,
    param: float,
    quad_order: int,
    *,
    box_extent: float = 1.0,
    tol: float = 1.0e-10,
) -> SOGKernelExpansion:
    """Construct a compact Sum-of-Gaussians expansion for 3D List 1 integrals.

    Credits published Gaussian-sum representations (Beylkin & Monzon 2005,
    2010; Askham & Cerfon 2017; Greengard & Jiang 2018): discretizes the
    exact log-scale Gaussian integral with Poisson-summation spacing
    :math:`h_s`, compresses smooth low-:math:`\\alpha` or Helmholtz remainder
    tails via HSVD, and sums the large-:math:`\\alpha` tail analytically into
    ``(c0, c1, c2)``.

    :arg kernel: ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
    :arg param: Kernel parameter (:math:`\\kappa > 0` for Yukawa,
        :math:`k > 0` for Helmholtz, ``0.0`` for Laplace).
    :arg quad_order: 1D Gauss--Legendre order :math:`q \\ge 2`.
    :arg box_extent: Physical box width :math:`h > 0`.
    :arg tol: Target relative accuracy in ``(0, 1)``.
    :returns: :class:`SOGKernelExpansion` with weights and tail moments scaled
        to *box_extent*.
    """
    kind, p_val, _ = _validate_kernel_and_param(kernel, param)
    q = int(quad_order)
    if q < 2:
        raise ValueError(f"quad_order must be >= 2, got {quad_order!r}")
    h = float(box_extent)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"box_extent must be finite and > 0, got {box_extent!r}")
    tol_f = float(tol)
    if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")

    scaled_p = p_val * h
    if kind == "helmholtz" and scaled_p > MAX_HELMHOLTZ_KH:
        raise ValueError(
            f"helmholtz SOG tables require param * box_extent <= "
            f"{MAX_HELMHOLTZ_KH}, got {scaled_p!r}"
        )
    r_max = 2.0 * math.sqrt(3.0)
    u_max = r_max * r_max
    xi_raw, _ = leggauss(q)
    d_bdy = 0.5 * (1.0 - float(xi_raw[-1]))

    # Choose log-scale trapezoidal step h_s from Poisson summation bound
    # 2 * exp(-pi^2 / (2 h_s)) <= tol / safety_factor.
    safety = 1000.0 if kind == "helmholtz" else 100.0
    h_s = (math.pi * math.pi) / (2.0 * math.log(safety / tol_f))

    # Choose t_max so tail Gaussians decay below tol before the nearest face
    # from the outermost GL node AND the k=3 Laplacian tail is negligible even
    # at corner nodes of full-degree high-order polynomials.
    x_cut = math.sqrt(math.log(25.0 / tol_f))
    t_max = max(1.6 * x_cut / d_bdy, 50.0 * q)
    k_max = math.ceil(math.log(t_max) / h_s)
    scale_h2 = h * h

    if kind == "laplace":
        k_min = math.floor(math.log(1.0 / r_max) / h_s)
        ks = np.arange(k_min, k_max + 1, dtype=np.float64)
        t_mid = np.exp(ks * h_s)
        a_mid = t_mid * t_mid
        w_mid = (h_s * t_mid) / (2.0 * math.pi**1.5)

        # Compress infinite lower discrete tail k < k_min via real HSVD
        u_grid = np.linspace(0.0, u_max, 121)
        k_lo = np.arange(k_min - 220, k_min, dtype=np.float64)
        t_lo = np.exp(k_lo * h_s)
        w_lo = (h_s * t_lo) / (2.0 * math.pi**1.5)
        f_lo = np.exp(-np.outer(u_grid, t_lo * t_lo)) @ w_lo
        c_lo, b_lo = _hsvd_exponential_fit(
            f_lo, u_max, tol_f * 0.05, real_only=True
        )

        r_alphas = np.ascontiguousarray(
            np.concatenate([b_lo, a_mid]), dtype=np.float64
        )
        r_weights = np.ascontiguousarray(
            scale_h2 * np.concatenate([c_lo, w_mid]), dtype=np.float64
        )
        c_alphas = np.zeros(0, dtype=np.complex128)
        c_weights = np.zeros(0, dtype=np.complex128)

        s_next = (k_max + 1) * h_s
        c0 = 0.5 * h_s * math.exp(-2.0 * s_next) / (1.0 - math.exp(-2.0 * h_s))
        c1 = 0.125 * h_s * math.exp(-4.0 * s_next) / (1.0 - math.exp(-4.0 * h_s))
        c2 = (
            (1.0 / 64.0)
            * h_s
            * math.exp(-6.0 * s_next)
            / (1.0 - math.exp(-6.0 * h_s))
        )
        tail = (scale_h2 * c0, scale_h2 * c1, scale_h2 * c2)
        return SOGKernelExpansion(
            real_weights=r_weights,
            real_alphas=r_alphas,
            complex_weights=c_weights,
            complex_alphas=c_alphas,
            tail_moments=tail,
            h_s=h_s,
            t_max=math.exp(k_max * h_s),
        )

    if kind == "yukawa":
        t_min = scaled_p / math.sqrt(4.0 * math.log(120.0 / tol_f))
        k_split = math.floor(math.log(1.0 / r_max) / h_s)
        k_min = (
            max(math.floor(math.log(t_min) / h_s), k_split - 220)
            if t_min > 0.0
            else k_split - 220
        )
        if k_min < k_split:
            ks = np.arange(k_split, k_max + 1, dtype=np.float64)
            k_lo = np.arange(k_min, k_split, dtype=np.float64)
            t_lo = np.exp(k_lo * h_s)
            a_lo = t_lo * t_lo
            w_lo = (
                (h_s * t_lo)
                * np.exp(-0.25 * (scaled_p * scaled_p) / a_lo)
                / (2.0 * math.pi**1.5)
            )
            u_grid = np.linspace(0.0, u_max, 121)
            f_lo = np.exp(-np.outer(u_grid, a_lo)) @ w_lo
            c_lo, b_lo = _hsvd_exponential_fit(
                f_lo, u_max, tol_f * 0.05, real_only=True
            )
        else:
            ks = np.arange(k_min, k_max + 1, dtype=np.float64)
            c_lo = np.zeros(0, dtype=np.float64)
            b_lo = np.zeros(0, dtype=np.float64)

        t_mid = np.exp(ks * h_s)
        a_mid = t_mid * t_mid
        w_mid = (
            (h_s * t_mid)
            * np.exp(-0.25 * (scaled_p * scaled_p) / a_mid)
            / (2.0 * math.pi**1.5)
        )
        r_alphas = np.ascontiguousarray(
            np.concatenate([b_lo, a_mid]), dtype=np.float64
        )
        r_weights = np.ascontiguousarray(
            scale_h2 * np.concatenate([c_lo, w_mid]), dtype=np.float64
        )
        c_alphas = np.zeros(0, dtype=np.complex128)
        c_weights = np.zeros(0, dtype=np.complex128)

        k_hi = np.arange(k_max + 1, k_max + 221, dtype=np.float64)
        t_hi = np.exp(k_hi * h_s)
        a_hi = t_hi * t_hi
        w_hi = (
            (h_s * t_hi)
            * np.exp(-0.25 * (scaled_p * scaled_p) / a_hi)
            / (2.0 * math.pi**1.5)
        )
        m_base = w_hi * (math.pi / a_hi) ** 1.5
        c0 = float(np.sum(m_base))
        c1 = float(np.sum(m_base / (4.0 * a_hi)))
        c2 = float(np.sum(m_base / (32.0 * a_hi * a_hi)))
        tail = (scale_h2 * c0, scale_h2 * c1, scale_h2 * c2)
        return SOGKernelExpansion(
            real_weights=r_weights,
            real_alphas=r_alphas,
            complex_weights=c_weights,
            complex_alphas=c_alphas,
            tail_moments=tail,
            h_s=h_s,
            t_max=math.exp(k_max * h_s),
        )

    # Helmholtz: keep real singular part for t >= t_min and fit smooth even
    # remainder R_disc(r) = exp(i kh r) / (4 pi r) - G_sing(r) via complex HSVD.
    t_min = max(0.85, 0.72 * scaled_p)
    k_min = math.floor(math.log(t_min) / h_s)
    ks = np.arange(k_min, k_max + 1, dtype=np.float64)
    t_mid = np.exp(ks * h_s)
    a_mid = t_mid * t_mid
    w_mid = (
        (h_s * t_mid)
        * np.exp(0.25 * (scaled_p * scaled_p) / a_mid)
        / (2.0 * math.pi**1.5)
    )

    u_0 = 1.0e-3
    n_samp = max(181, math.ceil(18.0 * t_min * t_min) | 1)
    u_grid = np.linspace(u_0, u_max, n_samp)
    r_grid = np.sqrt(u_grid)
    k_inf = math.ceil(math.log(8.5 / math.sqrt(u_0)) / h_s)
    k_all = np.arange(k_min, k_inf + 1, dtype=np.float64)
    t_all = np.exp(k_all * h_s)
    a_all = t_all * t_all
    w_all = (
        (h_s * t_all)
        * np.exp(0.25 * (scaled_p * scaled_p) / a_all)
        / (2.0 * math.pi**1.5)
    )
    g_sing = np.exp(-np.outer(u_grid, a_all)) @ w_all
    g_exact = np.exp(1j * scaled_p * r_grid) / (4.0 * math.pi * r_grid)
    rem_vals = g_exact - g_sing

    # Weight least-squares by 1/|G(r)| = 4 pi r so relative accuracy holds out
    # to r_max = 2*sqrt(3), while staying above the float64 Hankel noise floor.
    c_rem, b_rem = _hsvd_exponential_fit(
        rem_vals,
        u_max - u_0,
        max(tol_f * 1.0e-2, 2.0e-14),
        real_only=False,
        sample_weights=4.0 * math.pi * r_grid,
    )
    c_rem = c_rem * np.exp(b_rem * u_0)

    k_hi = np.arange(k_max + 1, k_max + 221, dtype=np.float64)
    t_hi = np.exp(k_hi * h_s)
    a_hi = t_hi * t_hi
    w_hi = (
        (h_s * t_hi)
        * np.exp(0.25 * (scaled_p * scaled_p) / a_hi)
        / (2.0 * math.pi**1.5)
    )
    m_base = w_hi * (math.pi / a_hi) ** 1.5
    c0 = float(np.sum(m_base))
    c1 = float(np.sum(m_base / (4.0 * a_hi)))
    c2 = float(np.sum(m_base / (32.0 * a_hi * a_hi)))
    tail = (scale_h2 * c0, scale_h2 * c1, scale_h2 * c2)

    return SOGKernelExpansion(
        real_weights=np.ascontiguousarray(scale_h2 * w_mid, dtype=np.float64),
        real_alphas=np.ascontiguousarray(a_mid, dtype=np.float64),
        complex_weights=np.ascontiguousarray(scale_h2 * c_rem, dtype=np.complex128),
        complex_alphas=np.ascontiguousarray(b_rem, dtype=np.complex128),
        tail_moments=tail,
        h_s=h_s,
        t_max=math.exp(k_max * h_s),
    )


def _build_1d_gaussian_matrices(
    q_order: int, alphas: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 1D box-integral matrices ``(G_0, G_{+1})`` on ``[-0.5, 0.5]``.

    Uses localized adaptive Gauss--Legendre quadrature centered at
    :math:`x_i + \\Delta` with width :math:`O(\\alpha^{-1/2})` so integrals are
    accurate to ~15 digits even for very large :math:`\\alpha`. Exploits exact
    centrosymmetry of ``G_0`` to compute only ``ceil(q/2)`` rows.
    """
    q = int(q_order)
    alphas_arr = np.asarray(alphas)
    is_complex = np.iscomplexobj(alphas_arr)
    dtype = np.complex128 if is_complex else np.float64
    n_m = int(alphas_arr.size)
    g0 = np.zeros((n_m, q, q), dtype=dtype)
    gp = np.zeros((n_m, q, q), dtype=dtype)
    if n_m == 0:
        return g0, gp

    xi_raw, _ = leggauss(q)
    xi = 0.5 * xi_raw
    bary_w = barycentric_lagrange_weights(xi)

    n_sub = max(24, 2 * q + 10)
    gx, gw = leggauss(n_sub)
    # Pre-evaluate Lagrange basis on [-0.5, 0.5] for smooth terms (single panel)
    x_full = 0.5 * gx
    w_full = 0.5 * gw
    l_full = evaluate_lagrange_basis_1d_all(xi, x_full, weights=bary_w)
    half_q = (q + 1) // 2

    for m in range(n_m):
        alpha = alphas_arr[m]
        re_a = float(np.real(alpha))
        im_a = float(np.imag(alpha)) if is_complex else 0.0

        # Smooth terms with moderate |alpha|: vectorized single-panel GL!
        if re_a <= 1.5 and abs(im_a) <= 2.0:
            diff0 = xi[:, None] - x_full[None, :]
            g0[m] = (np.exp(-alpha * (diff0 * diff0)) * w_full[None, :]) @ l_full.T
            diffp = (xi[:, None] + 1.0) - x_full[None, :]
            gp[m] = (np.exp(-alpha * (diffp * diffp)) * w_full[None, :]) @ l_full.T
            continue

        sigma = (1.0 / math.sqrt(re_a)) if re_a > 1.0e-12 else 1.0e6
        r_cut = 6.5 * sigma

        # delta = 0 (first half of rows via centrosymmetry)
        for i in range(half_q):
            c = float(xi[i])
            lo = max(-0.5, c - r_cut)
            hi = min(0.5, c + r_cut)
            if hi <= lo:
                continue
            if re_a > 1.5:
                cuts = [lo]
                for p_cut in (c - 2.0 * sigma, c, c + 2.0 * sigma):
                    if lo < p_cut < hi:
                        cuts.append(p_cut)
                cuts.append(hi)
            else:
                n_pan = max(2, math.ceil(abs(im_a) / 1.5))
                cuts = np.linspace(lo, hi, n_pan + 1).tolist()
            a_arr = np.asarray(cuts[:-1], dtype=np.float64)
            b_arr = np.asarray(cuts[1:], dtype=np.float64)
            mid = 0.5 * (a_arr + b_arr)[:, None]
            half = 0.5 * (b_arr - a_arr)[:, None]
            x_q = (mid + half * gx[None, :]).ravel()
            w_q = (half * gw[None, :]).ravel()
            g_val = np.exp(-alpha * ((x_q - c) ** 2))
            l_vals = evaluate_lagrange_basis_1d_all(xi, x_q, weights=bary_w)
            row = l_vals @ (g_val * w_q)
            g0[m, i, :] = row
            if q - 1 - i != i:
                g0[m, q - 1 - i, :] = row[::-1]

        # delta = +1
        for i in range(q):
            c = float(xi[i]) + 1.0
            lo = max(-0.5, c - r_cut)
            hi = min(0.5, c + r_cut)
            if hi <= lo:
                continue
            if re_a > 1.5:
                cuts = [lo]
                p_cut = hi - 2.0 * sigma
                if lo < p_cut < hi:
                    cuts.append(p_cut)
                cuts.append(hi)
            else:
                n_pan = max(2, math.ceil(abs(im_a) / 1.5))
                cuts = np.linspace(lo, hi, n_pan + 1).tolist()
            a_arr = np.asarray(cuts[:-1], dtype=np.float64)
            b_arr = np.asarray(cuts[1:], dtype=np.float64)
            mid = 0.5 * (a_arr + b_arr)[:, None]
            half = 0.5 * (b_arr - a_arr)[:, None]
            x_q = (mid + half * gx[None, :]).ravel()
            w_q = (half * gw[None, :]).ravel()
            g_val = np.exp(-alpha * ((x_q - c) ** 2))
            l_vals = evaluate_lagrange_basis_1d_all(xi, x_q, weights=bary_w)
            gp[m, i, :] = l_vals @ (g_val * w_q)

    return g0, gp


@dataclass(frozen=True)
class _PackedTermGroup:
    """Packed parity-folded and off-box-compressed 1D factors for one dtype."""

    is_complex: bool
    q: int
    q_ev: int
    q_od: int
    n_terms: int
    weights: np.ndarray  # (M,)
    e_blocks: np.ndarray  # (M, q_ev, q_ev)
    o_blocks: np.ndarray  # (M, q_od, q_od)
    # Off-box representation mode per term:
    # 0 = self-only (G_{+1} == 0), 1 = low-rank (U @ V), 2 = dense G_{+1}
    off_mode: np.ndarray  # (M,) int32
    off_rank: np.ndarray  # (M,) int32
    # Flattened payload for C99 & NumPy:
    # For mode 1: U_flat[off_u_pos[m] : +q*r] (q, r), V_flat[off_v_pos[m] : +r*q]
    # For mode 2: gp_dense[off_d_pos[m] : +q*q] (q, q)
    off_u_pos: np.ndarray  # (M,) int32
    off_v_pos: np.ndarray  # (M,) int32
    off_d_pos: np.ndarray  # (M,) int32
    u_flat: np.ndarray
    v_flat: np.ndarray
    d_flat: np.ndarray

    @property
    def nbytes(self) -> int:
        """Exact NumPy payload size in bytes for this term group."""
        return int(
            self.weights.nbytes
            + self.e_blocks.nbytes
            + self.o_blocks.nbytes
            + self.off_mode.nbytes
            + self.off_rank.nbytes
            + self.off_u_pos.nbytes
            + self.off_v_pos.nbytes
            + self.off_d_pos.nbytes
            + self.u_flat.nbytes
            + self.v_flat.nbytes
            + self.d_flat.nbytes
        )

    @property
    def n_coupled(self) -> int:
        """Number of terms with nonzero off-box coupling."""
        return int(np.sum(self.off_mode > 0))

    @property
    def n_self_only(self) -> int:
        """Number of terms that act only on the self box."""
        return int(np.sum(self.off_mode == 0))


def _pack_term_group(
    q: int,
    weights: np.ndarray,
    g0: np.ndarray,
    gp: np.ndarray,
    *,
    svd_tol: float,
    compress_offbox_svd: bool,
) -> _PackedTermGroup:
    """Pack ``(G_0, G_{+1})`` into parity blocks and compressed off-box factors."""
    is_c = np.iscomplexobj(weights) or np.iscomplexobj(g0)
    dt = np.complex128 if is_c else np.float64
    w_arr = np.ascontiguousarray(weights, dtype=dt)
    n_m = int(w_arr.size)
    q_ev = (q + 1) // 2
    q_od = q // 2

    e_blocks = np.zeros((n_m, q_ev, q_ev), dtype=dt)
    o_blocks = np.zeros((n_m, q_od, q_od), dtype=dt)
    off_mode = np.zeros(n_m, dtype=np.int32)
    off_rank = np.zeros(n_m, dtype=np.int32)
    off_u_pos = np.zeros(n_m, dtype=np.int32)
    off_v_pos = np.zeros(n_m, dtype=np.int32)
    off_d_pos = np.zeros(n_m, dtype=np.int32)

    u_chunks: list[np.ndarray] = []
    v_chunks: list[np.ndarray] = []
    d_chunks: list[np.ndarray] = []
    u_cur = 0
    v_cur = 0
    d_cur = 0

    for m in range(n_m):
        eb, ob = _centrosymmetric_parity_blocks(g0[m])
        e_blocks[m] = eb
        o_blocks[m] = ob

        # Reference scale for off-box truncation
        s0_max = float(np.linalg.norm(g0[m], 2))
        sp_norm = float(np.linalg.norm(gp[m], 2))
        ref_scale = max(s0_max, sp_norm, 1.0e-30)

        if sp_norm <= svd_tol * ref_scale:
            off_mode[m] = 0
            off_rank[m] = 0
            continue

        if compress_offbox_svd:
            u_m, s_m, vh_m = svd(gp[m], full_matrices=False)
            rank = int(np.sum(s_m > svd_tol * ref_scale))
            if rank == 0:
                off_mode[m] = 0
                off_rank[m] = 0
                continue
            if 2 * rank < q:
                sqrt_s = np.sqrt(s_m[:rank])
                u_fac = np.ascontiguousarray(
                    u_m[:, :rank] * sqrt_s[None, :], dtype=dt
                )
                v_fac = np.ascontiguousarray(
                    sqrt_s[:, None] * vh_m[:rank, :], dtype=dt
                )
                off_mode[m] = 1
                off_rank[m] = rank
                off_u_pos[m] = u_cur
                off_v_pos[m] = v_cur
                u_chunks.append(u_fac.ravel())
                v_chunks.append(v_fac.ravel())
                u_cur += q * rank
                v_cur += rank * q
                continue

        off_mode[m] = 2
        off_rank[m] = q
        off_d_pos[m] = d_cur
        d_chunks.append(np.ascontiguousarray(gp[m], dtype=dt).ravel())
        d_cur += q * q

    u_flat = (
        np.ascontiguousarray(np.concatenate(u_chunks), dtype=dt)
        if u_chunks
        else np.zeros(0, dtype=dt)
    )
    v_flat = (
        np.ascontiguousarray(np.concatenate(v_chunks), dtype=dt)
        if v_chunks
        else np.zeros(0, dtype=dt)
    )
    d_flat = (
        np.ascontiguousarray(np.concatenate(d_chunks), dtype=dt)
        if d_chunks
        else np.zeros(0, dtype=dt)
    )
    return _PackedTermGroup(
        is_complex=is_c,
        q=q,
        q_ev=q_ev,
        q_od=q_od,
        n_terms=n_m,
        weights=w_arr,
        e_blocks=np.ascontiguousarray(e_blocks, dtype=dt),
        o_blocks=np.ascontiguousarray(o_blocks, dtype=dt),
        off_mode=off_mode,
        off_rank=off_rank,
        off_u_pos=off_u_pos,
        off_v_pos=off_v_pos,
        off_d_pos=off_d_pos,
        u_flat=u_flat,
        v_flat=v_flat,
        d_flat=d_flat,
    )


# ---------------------------------------------------------------------------
# Compiled C99 + OpenMP 3-stage separable SOG List-1 kernel
# ---------------------------------------------------------------------------

_C99_KERNEL_SOURCE = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_Q 64

static inline void cyclic_transpose_f64(
    int q, const double * restrict src, double * restrict dst
) {
    /* (a, b, c) -> (b, c, a): src[a * q2 + p] -> dst[p * q + a] */
    const int q2 = q * q;
    for (int a = 0; a < q; ++a) {
        const double *sa = src + (size_t)a * (size_t)q2;
        for (int p = 0; p < q2; ++p) {
            dst[(size_t)p * (size_t)q + (size_t)a] = sa[p];
        }
    }
}

static inline void cyclic_accum_f64(
    int q, double w, const double * restrict src, double * restrict out
) {
    /* src[tz, tx, ty] -> out[tx, ty, tz] += w * src */
    const int q2 = q * q;
    for (int tz = 0; tz < q; ++tz) {
        const double *sz = src + (size_t)tz * (size_t)q2;
        for (int p = 0; p < q2; ++p) {
            out[(size_t)p * (size_t)q + (size_t)tz] += w * sz[p];
        }
    }
}

static inline void apply_parity_axis0_f64(
    int q, int q_ev, int q_od,
    const double * restrict E,
    const double * restrict O,
    const double * restrict X,
    double * restrict Y,
    double * restrict ve_buf,
    double * restrict vo_buf
) {
    /* Axis-0 batch-SIMD: X[q, q2] -> Y[q, q2], unit-stride over p=0..q2-1 */
    const int q2 = q * q;
    const int q_half = q >> 1;
    for (int j = 0; j < q_half; ++j) {
        const double *xa = X + (size_t)j * (size_t)q2;
        const double *xb = X + (size_t)(q - 1 - j) * (size_t)q2;
        double *ve = ve_buf + (size_t)j * (size_t)q2;
        double *vo = vo_buf + (size_t)j * (size_t)q2;
        for (int p = 0; p < q2; ++p) {
            const double a = xa[p];
            const double b = xb[p];
            ve[p] = a + b;
            vo[p] = a - b;
        }
    }
    if (q & 1) {
        memcpy(
            ve_buf + (size_t)q_half * (size_t)q2,
            X + (size_t)q_half * (size_t)q2,
            (size_t)q2 * sizeof(double)
        );
    }
    for (int i = 0; i < q_half; ++i) {
        double *ya = Y + (size_t)i * (size_t)q2;
        double *yb = Y + (size_t)(q - 1 - i) * (size_t)q2;
        const double *er = E + (size_t)i * (size_t)q_ev;
        const double *orow = O + (size_t)i * (size_t)q_od;
        const double e0 = er[0];
        const double o0 = orow[0];
        for (int p = 0; p < q2; ++p) {
            ya[p] = e0 * ve_buf[p];
            yb[p] = o0 * vo_buf[p];
        }
        for (int j = 1; j < q_ev; ++j) {
            const double ej = er[j];
            const double *vj = ve_buf + (size_t)j * (size_t)q2;
            for (int p = 0; p < q2; ++p) {
                ya[p] += ej * vj[p];
            }
        }
        for (int j = 1; j < q_od; ++j) {
            const double oj = orow[j];
            const double *wj = vo_buf + (size_t)j * (size_t)q2;
            for (int p = 0; p < q2; ++p) {
                yb[p] += oj * wj[p];
            }
        }
        for (int p = 0; p < q2; ++p) {
            const double ye = ya[p];
            const double yo = yb[p];
            ya[p] = ye + yo;
            yb[p] = ye - yo;
        }
    }
    if (q & 1) {
        double *ym = Y + (size_t)q_half * (size_t)q2;
        const double *er = E + (size_t)q_half * (size_t)q_ev;
        const double e0 = er[0];
        for (int p = 0; p < q2; ++p) {
            ym[p] = e0 * ve_buf[p];
        }
        for (int j = 1; j < q_ev; ++j) {
            const double ej = er[j];
            const double *vj = ve_buf + (size_t)j * (size_t)q2;
            for (int p = 0; p < q2; ++p) {
                ym[p] += ej * vj[p];
            }
        }
    }
}

static inline void add_lowrank_axis0_f64(
    int q, int r,
    const double * restrict U,
    const double * restrict V,
    const double * restrict X,
    double * restrict Y,
    double * restrict tmp
) {
    const int q2 = q * q;
    for (int k = 0; k < r; ++k) {
        double *tk = tmp + (size_t)k * (size_t)q2;
        const double *vr = V + (size_t)k * (size_t)q;
        const double v0 = vr[0];
        for (int p = 0; p < q2; ++p) {
            tk[p] = v0 * X[p];
        }
        for (int j = 1; j < q; ++j) {
            const double vj = vr[j];
            const double *xj = X + (size_t)j * (size_t)q2;
            for (int p = 0; p < q2; ++p) {
                tk[p] += vj * xj[p];
            }
        }
    }
    for (int i = 0; i < q; ++i) {
        double *yi = Y + (size_t)i * (size_t)q2;
        const double *ur = U + (size_t)i * (size_t)r;
        for (int k = 0; k < r; ++k) {
            const double uk = ur[k];
            const double *tk = tmp + (size_t)k * (size_t)q2;
            for (int p = 0; p < q2; ++p) {
                yi[p] += uk * tk[p];
            }
        }
    }
}

static inline void add_dense_axis0_f64(
    int q,
    const double * restrict M,
    const double * restrict X,
    double * restrict Y
) {
    const int q2 = q * q;
    for (int i = 0; i < q; ++i) {
        double *yi = Y + (size_t)i * (size_t)q2;
        const double *mr = M + (size_t)i * (size_t)q;
        for (int j = 0; j < q; ++j) {
            const double mj = mr[j];
            const double *xj = X + (size_t)j * (size_t)q2;
            for (int p = 0; p < q2; ++p) {
                yi[p] += mj * xj[p];
            }
        }
    }
}

static inline void apply_laplacian_box_f64(
    int q, int q_ev, int q_od,
    const double * restrict d2_e,
    const double * restrict d2_o,
    const double * restrict src,
    double * restrict dst,
    double * restrict rot1,
    double * restrict rot2,
    double * restrict ve_buf,
    double * restrict vo_buf
) {
    /* X-axis directly on src[ix, iy, iz] -> dst[ix, iy, iz] */
    apply_parity_axis0_f64(q, q_ev, q_od, d2_e, d2_o, src, dst, ve_buf, vo_buf);
    /* Y-axis: rot1[iy, iz, ix], contract iy -> rot2, scatter back */
    cyclic_transpose_f64(q, src, rot1);
    apply_parity_axis0_f64(q, q_ev, q_od, d2_e, d2_o, rot1, rot2, ve_buf, vo_buf);
    const int q2 = q * q;
    for (int iy = 0; iy < q; ++iy) {
        for (int iz = 0; iz < q; ++iz) {
            const double *r = rot2 + (size_t)(iy * q + iz) * (size_t)q;
            for (int ix = 0; ix < q; ++ix) {
                dst[(size_t)ix * (size_t)q2 + (size_t)(iy * q + iz)] += r[ix];
            }
        }
    }
    /* Z-axis: rot2[iz, ix, iy] from rot1[iy, iz, ix], contract -> rot1, accum */
    cyclic_transpose_f64(q, rot1, rot2);
    apply_parity_axis0_f64(q, q_ev, q_od, d2_e, d2_o, rot2, rot1, ve_buf, vo_buf);
    cyclic_accum_f64(q, 1.0, rot1, dst);
}

int sog_list1_apply_grid_f64(
    int nx, int ny, int nz, int q, int periodic,
    int n_terms,
    const double * restrict weights,
    const double * restrict e_blocks,
    const double * restrict o_blocks,
    const int32_t * restrict off_mode,
    const int32_t * restrict off_rank,
    const int32_t * restrict off_u_pos,
    const int32_t * restrict off_v_pos,
    const int32_t * restrict off_d_pos,
    const double * restrict u_flat,
    const double * restrict v_flat,
    const double * restrict d_flat,
    double c0, double c1, double c2,
    const double * restrict d2_e,
    const double * restrict d2_o,
    const double * restrict f_grid,
    double * restrict out_grid
) {
    if (q <= 0 || q > MAX_Q) {
        return -1;
    }
    const size_t n_boxes = (size_t)nx * (size_t)ny * (size_t)nz;
    const int q2 = q * q;
    const size_t n_q = (size_t)q2 * (size_t)q;
    const int q_ev = (q + 1) >> 1;
    const int q_od = q >> 1;
    const size_t e_stride = (size_t)q_ev * (size_t)q_ev;
    const size_t o_stride = (size_t)q_od * (size_t)q_od;
    const size_t nyz = (size_t)ny * (size_t)nz;

    int has_coupled = 0;
    for (int m = 0; m < n_terms; ++m) {
        if (off_mode[m] > 0) {
            has_coupled = 1;
            break;
        }
    }

    double *t1 = NULL;
    double *t2 = NULL;
    if (has_coupled && n_boxes > 0) {
        t1 = (double *)malloc(n_boxes * n_q * sizeof(double));
        t2 = (double *)malloc(n_boxes * n_q * sizeof(double));
        if (!t1 || !t2) {
            free(t1);
            free(t2);
            return -2;
        }
    }

    int alloc_err = 0;
    #pragma omp parallel if(n_boxes >= 32)
    {
        /* Per-thread L1-resident scratch buffers (6 * n_q doubles) */
        double *ws = (double *)malloc(6 * n_q * sizeof(double));
        if (!ws) {
            #pragma omp atomic write
            alloc_err = 1;
        }
        double *loc1 = ws;
        double *loc2 = ws ? ws + n_q : NULL;
        double *loc3 = ws ? ws + 2 * n_q : NULL;
        double *ybuf = ws ? ws + 3 * n_q : NULL;
        double *ve_b = ws ? ws + 4 * n_q : NULL;
        double *vo_b = ws ? ws + 5 * n_q : NULL;

        /* 1. Fused box-local pass: exact tail moments + all self-only terms */
        #pragma omp for schedule(static)
        for (size_t b = 0; b < n_boxes; ++b) {
            if (!ws) {
                continue;
            }
            const double *fb = f_grid + b * n_q;
            double *ob = out_grid + b * n_q;

            if (c0 != 0.0) {
                for (size_t idx = 0; idx < n_q; ++idx) {
                    ob[idx] += c0 * fb[idx];
                }
            }
            if (c1 != 0.0 || c2 != 0.0) {
                apply_laplacian_box_f64(
                    q, q_ev, q_od, d2_e, d2_o, fb, loc1,
                    loc3, ybuf, ve_b, vo_b
                );
                if (c1 != 0.0) {
                    for (size_t idx = 0; idx < n_q; ++idx) {
                        ob[idx] += c1 * loc1[idx];
                    }
                }
                if (c2 != 0.0) {
                    apply_laplacian_box_f64(
                        q, q_ev, q_od, d2_e, d2_o, loc1, loc2,
                        loc3, ybuf, ve_b, vo_b
                    );
                    for (size_t idx = 0; idx < n_q; ++idx) {
                        ob[idx] += c2 * loc2[idx];
                    }
                }
            }

            for (int m = 0; m < n_terms; ++m) {
                if (off_mode[m] != 0) {
                    continue;
                }
                const double wm = weights[m];
                const double *Em = e_blocks + (size_t)m * e_stride;
                const double *Om = o_blocks + (size_t)m * o_stride;
                /* X -> Y -> Z cyclic axis-0 sweeps */
                apply_parity_axis0_f64(
                    q, q_ev, q_od, Em, Om, fb, ybuf, ve_b, vo_b
                );
                cyclic_transpose_f64(q, ybuf, loc1);
                apply_parity_axis0_f64(
                    q, q_ev, q_od, Em, Om, loc1, ybuf, ve_b, vo_b
                );
                cyclic_transpose_f64(q, ybuf, loc2);
                apply_parity_axis0_f64(
                    q, q_ev, q_od, Em, Om, loc2, ybuf, ve_b, vo_b
                );
                cyclic_accum_f64(q, wm, ybuf, ob);
            }
        }

        /* 2. Coupled 3-stage separable X -> Y -> Z sweep across all boxes */
        if (has_coupled && n_boxes > 0) {
            double u_rev[MAX_Q * MAX_Q];
            double v_rev[MAX_Q * MAX_Q];
            double gm_buf[MAX_Q * MAX_Q];

            for (int m = 0; m < n_terms; ++m) {
                const int mode = off_mode[m];
                if (mode == 0) {
                    continue;
                }
                const double wm = weights[m];
                const double *Em = e_blocks + (size_t)m * e_stride;
                const double *Om = o_blocks + (size_t)m * o_stride;
                const int r = off_rank[m];
                const double *Um = NULL;
                const double *Vm = NULL;
                const double *Gp = NULL;

                if (mode == 1) {
                    Um = u_flat + off_u_pos[m];
                    Vm = v_flat + off_v_pos[m];
                    for (int i = 0; i < q; ++i) {
                        const double *src_u = Um + (q - 1 - i) * r;
                        double *dst_u = u_rev + i * r;
                        for (int k = 0; k < r; ++k) {
                            dst_u[k] = src_u[k];
                        }
                    }
                    for (int k = 0; k < r; ++k) {
                        const double *src_v = Vm + k * q;
                        double *dst_v = v_rev + k * q;
                        for (int j = 0; j < q; ++j) {
                            dst_v[j] = src_v[q - 1 - j];
                        }
                    }
                } else {
                    Gp = d_flat + off_d_pos[m];
                    for (int i = 0; i < q; ++i) {
                        const double *src_g = Gp + (q - 1 - i) * q;
                        double *dst_g = gm_buf + i * q;
                        for (int j = 0; j < q; ++j) {
                            dst_g[j] = src_g[q - 1 - j];
                        }
                    }
                }

                /* Stage 1: X-sweep f[b, sx, sy, sz] -> t1[b, sy, sz, tx] */
                #pragma omp for schedule(static)
                for (size_t b = 0; b < n_boxes; ++b) {
                    if (!ws) {
                        continue;
                    }
                    const int bx = (int)(b / nyz);
                    const int rem = (int)(b - (size_t)bx * nyz);
                    const int by = rem / nz;
                    const int bz = rem - by * nz;
                    const int bx_p = (bx > 0) ? bx - 1 : (periodic ? nx - 1 : -1);
                    const int bx_n = (bx + 1 < nx) ? bx + 1 : (periodic ? 0 : -1);
                    const size_t byz = (size_t)by * (size_t)nz + (size_t)bz;
                    const double *f0 = f_grid + b * n_q;
                    const double *fp = (bx_p >= 0)
                        ? f_grid + ((size_t)bx_p * nyz + byz) * n_q : NULL;
                    const double *fn = (bx_n >= 0)
                        ? f_grid + ((size_t)bx_n * nyz + byz) * n_q : NULL;

                    apply_parity_axis0_f64(
                        q, q_ev, q_od, Em, Om, f0, ybuf, ve_b, vo_b
                    );
                    if (fp) {
                        if (mode == 1) {
                            add_lowrank_axis0_f64(q, r, Um, Vm, fp, ybuf, loc1);
                        } else {
                            add_dense_axis0_f64(q, Gp, fp, ybuf);
                        }
                    }
                    if (fn) {
                        if (mode == 1) {
                            add_lowrank_axis0_f64(
                                q, r, u_rev, v_rev, fn, ybuf, loc1
                            );
                        } else {
                            add_dense_axis0_f64(q, gm_buf, fn, ybuf);
                        }
                    }
                    cyclic_transpose_f64(q, ybuf, t1 + b * n_q);
                }

                /* Stage 2: Y-sweep t1[b, sy, sz, tx] -> t2[b, sz, tx, ty] */
                #pragma omp for schedule(static)
                for (size_t b = 0; b < n_boxes; ++b) {
                    if (!ws) {
                        continue;
                    }
                    const int bx = (int)(b / nyz);
                    const int rem = (int)(b - (size_t)bx * nyz);
                    const int by = rem / nz;
                    const int bz = rem - by * nz;
                    const int by_p = (by > 0) ? by - 1 : (periodic ? ny - 1 : -1);
                    const int by_n = (by + 1 < ny) ? by + 1 : (periodic ? 0 : -1);
                    const size_t bxz = (size_t)bx * nyz + (size_t)bz;
                    const double *s0 = t1 + b * n_q;
                    const double *sp = (by_p >= 0)
                        ? t1 + (bxz + (size_t)by_p * (size_t)nz) * n_q : NULL;
                    const double *sn = (by_n >= 0)
                        ? t1 + (bxz + (size_t)by_n * (size_t)nz) * n_q : NULL;

                    apply_parity_axis0_f64(
                        q, q_ev, q_od, Em, Om, s0, ybuf, ve_b, vo_b
                    );
                    if (sp) {
                        if (mode == 1) {
                            add_lowrank_axis0_f64(q, r, Um, Vm, sp, ybuf, loc1);
                        } else {
                            add_dense_axis0_f64(q, Gp, sp, ybuf);
                        }
                    }
                    if (sn) {
                        if (mode == 1) {
                            add_lowrank_axis0_f64(
                                q, r, u_rev, v_rev, sn, ybuf, loc1
                            );
                        } else {
                            add_dense_axis0_f64(q, gm_buf, sn, ybuf);
                        }
                    }
                    cyclic_transpose_f64(q, ybuf, t2 + b * n_q);
                }

                /* Stage 3: Z-sweep t2[b, sz, tx, ty] -> out[b, tx, ty, tz] */
                #pragma omp for schedule(static)
                for (size_t b = 0; b < n_boxes; ++b) {
                    if (!ws) {
                        continue;
                    }
                    const int bx = (int)(b / nyz);
                    const int rem = (int)(b - (size_t)bx * nyz);
                    const int by = rem / nz;
                    const int bz = rem - by * nz;
                    const int bz_p = (bz > 0) ? bz - 1 : (periodic ? nz - 1 : -1);
                    const int bz_n = (bz + 1 < nz) ? bz + 1 : (periodic ? 0 : -1);
                    const size_t bxy = (size_t)bx * nyz + (size_t)by * (size_t)nz;
                    const double *s0 = t2 + b * n_q;
                    const double *sp = (bz_p >= 0)
                        ? t2 + (bxy + (size_t)bz_p) * n_q : NULL;
                    const double *sn = (bz_n >= 0)
                        ? t2 + (bxy + (size_t)bz_n) * n_q : NULL;

                    apply_parity_axis0_f64(
                        q, q_ev, q_od, Em, Om, s0, ybuf, ve_b, vo_b
                    );
                    if (sp) {
                        if (mode == 1) {
                            add_lowrank_axis0_f64(q, r, Um, Vm, sp, ybuf, loc1);
                        } else {
                            add_dense_axis0_f64(q, Gp, sp, ybuf);
                        }
                    }
                    if (sn) {
                        if (mode == 1) {
                            add_lowrank_axis0_f64(
                                q, r, u_rev, v_rev, sn, ybuf, loc1
                            );
                        } else {
                            add_dense_axis0_f64(q, gm_buf, sn, ybuf);
                        }
                    }
                    cyclic_accum_f64(q, wm, ybuf, out_grid + b * n_q);
                }
            }
        }
        free(ws);
    }

    free(t1);
    free(t2);
    return alloc_err ? -2 : 0;
}

/* ---------------- Complex128 kernel (Helmholtz smooth terms) --------------- */

static inline void cyclic_transpose_c128(
    int q, const double * restrict src, double * restrict dst
) {
    const int q2 = q * q;
    for (int a = 0; a < q; ++a) {
        const double *sa = src + 2 * (size_t)a * (size_t)q2;
        for (int p = 0; p < q2; ++p) {
            const size_t di = 2 * ((size_t)p * (size_t)q + (size_t)a);
            dst[di] = sa[2 * p];
            dst[di + 1] = sa[2 * p + 1];
        }
    }
}

static inline void cyclic_accum_c128(
    int q, double wr, double wi,
    const double * restrict src, double * restrict out
) {
    const int q2 = q * q;
    for (int tz = 0; tz < q; ++tz) {
        const double *sz = src + 2 * (size_t)tz * (size_t)q2;
        for (int p = 0; p < q2; ++p) {
            const double yr = sz[2 * p];
            const double yi = sz[2 * p + 1];
            const size_t di = 2 * ((size_t)p * (size_t)q + (size_t)tz);
            out[di] += wr * yr - wi * yi;
            out[di + 1] += wr * yi + wi * yr;
        }
    }
}

static inline void apply_parity_axis0_c128(
    int q, int q_ev, int q_od,
    const double * restrict E,
    const double * restrict O,
    const double * restrict X,
    double * restrict Y,
    double * restrict ve_buf,
    double * restrict vo_buf
) {
    const int q2 = q * q;
    const int q2_2 = 2 * q2;
    const int q_half = q >> 1;
    for (int j = 0; j < q_half; ++j) {
        const double *xa = X + (size_t)j * (size_t)q2_2;
        const double *xb = X + (size_t)(q - 1 - j) * (size_t)q2_2;
        double *ve = ve_buf + (size_t)j * (size_t)q2_2;
        double *vo = vo_buf + (size_t)j * (size_t)q2_2;
        for (int p = 0; p < q2_2; ++p) {
            const double a = xa[p];
            const double b = xb[p];
            ve[p] = a + b;
            vo[p] = a - b;
        }
    }
    if (q & 1) {
        memcpy(
            ve_buf + (size_t)q_half * (size_t)q2_2,
            X + (size_t)q_half * (size_t)q2_2,
            (size_t)q2_2 * sizeof(double)
        );
    }
    for (int i = 0; i < q_half; ++i) {
        double *ya = Y + (size_t)i * (size_t)q2_2;
        double *yb = Y + (size_t)(q - 1 - i) * (size_t)q2_2;
        const double *er = E + 2 * (size_t)i * (size_t)q_ev;
        const double *orow = O + 2 * (size_t)i * (size_t)q_od;
        const double e0r = er[0], e0i = er[1];
        const double o0r = orow[0], o0i = orow[1];
        for (int p = 0; p < q2; ++p) {
            const double vr = ve_buf[2 * p], vi = ve_buf[2 * p + 1];
            const double wr = vo_buf[2 * p], wi = vo_buf[2 * p + 1];
            ya[2 * p] = e0r * vr - e0i * vi;
            ya[2 * p + 1] = e0r * vi + e0i * vr;
            yb[2 * p] = o0r * wr - o0i * wi;
            yb[2 * p + 1] = o0r * wi + o0i * wr;
        }
        for (int j = 1; j < q_ev; ++j) {
            const double ejr = er[2 * j], eji = er[2 * j + 1];
            const double *vj = ve_buf + (size_t)j * (size_t)q2_2;
            for (int p = 0; p < q2; ++p) {
                const double vr = vj[2 * p], vi = vj[2 * p + 1];
                ya[2 * p] += ejr * vr - eji * vi;
                ya[2 * p + 1] += ejr * vi + eji * vr;
            }
        }
        for (int j = 1; j < q_od; ++j) {
            const double ojr = orow[2 * j], oji = orow[2 * j + 1];
            const double *wj = vo_buf + (size_t)j * (size_t)q2_2;
            for (int p = 0; p < q2; ++p) {
                const double wr = wj[2 * p], wi = wj[2 * p + 1];
                yb[2 * p] += ojr * wr - oji * wi;
                yb[2 * p + 1] += ojr * wi + oji * wr;
            }
        }
        for (int p = 0; p < q2_2; ++p) {
            const double ye = ya[p];
            const double yo = yb[p];
            ya[p] = ye + yo;
            yb[p] = ye - yo;
        }
    }
    if (q & 1) {
        double *ym = Y + (size_t)q_half * (size_t)q2_2;
        const double *er = E + 2 * (size_t)q_half * (size_t)q_ev;
        const double e0r = er[0], e0i = er[1];
        for (int p = 0; p < q2; ++p) {
            const double vr = ve_buf[2 * p], vi = ve_buf[2 * p + 1];
            ym[2 * p] = e0r * vr - e0i * vi;
            ym[2 * p + 1] = e0r * vi + e0i * vr;
        }
        for (int j = 1; j < q_ev; ++j) {
            const double ejr = er[2 * j], eji = er[2 * j + 1];
            const double *vj = ve_buf + (size_t)j * (size_t)q2_2;
            for (int p = 0; p < q2; ++p) {
                const double vr = vj[2 * p], vi = vj[2 * p + 1];
                ym[2 * p] += ejr * vr - eji * vi;
                ym[2 * p + 1] += ejr * vi + eji * vr;
            }
        }
    }
}

static inline void add_lowrank_axis0_c128(
    int q, int r,
    const double * restrict U,
    const double * restrict V,
    const double * restrict X,
    double * restrict Y,
    double * restrict tmp
) {
    const int q2 = q * q;
    const int q2_2 = 2 * q2;
    for (int k = 0; k < r; ++k) {
        double *tk = tmp + (size_t)k * (size_t)q2_2;
        const double *vr = V + 2 * (size_t)k * (size_t)q;
        const double v0r = vr[0], v0i = vr[1];
        for (int p = 0; p < q2; ++p) {
            const double xr = X[2 * p], xi = X[2 * p + 1];
            tk[2 * p] = v0r * xr - v0i * xi;
            tk[2 * p + 1] = v0r * xi + v0i * xr;
        }
        for (int j = 1; j < q; ++j) {
            const double vjr = vr[2 * j], vji = vr[2 * j + 1];
            const double *xj = X + (size_t)j * (size_t)q2_2;
            for (int p = 0; p < q2; ++p) {
                const double xr = xj[2 * p], xi = xj[2 * p + 1];
                tk[2 * p] += vjr * xr - vji * xi;
                tk[2 * p + 1] += vjr * xi + vji * xr;
            }
        }
    }
    for (int i = 0; i < q; ++i) {
        double *yi = Y + (size_t)i * (size_t)q2_2;
        const double *ur = U + 2 * (size_t)i * (size_t)r;
        for (int k = 0; k < r; ++k) {
            const double ukr = ur[2 * k], uki = ur[2 * k + 1];
            const double *tk = tmp + (size_t)k * (size_t)q2_2;
            for (int p = 0; p < q2; ++p) {
                const double tr = tk[2 * p], ti = tk[2 * p + 1];
                yi[2 * p] += ukr * tr - uki * ti;
                yi[2 * p + 1] += ukr * ti + uki * tr;
            }
        }
    }
}

static inline void add_dense_axis0_c128(
    int q,
    const double * restrict M,
    const double * restrict X,
    double * restrict Y
) {
    const int q2 = q * q;
    const int q2_2 = 2 * q2;
    for (int i = 0; i < q; ++i) {
        double *yi = Y + (size_t)i * (size_t)q2_2;
        const double *mr = M + 2 * (size_t)i * (size_t)q;
        for (int j = 0; j < q; ++j) {
            const double mjr = mr[2 * j], mji = mr[2 * j + 1];
            const double *xj = X + (size_t)j * (size_t)q2_2;
            for (int p = 0; p < q2; ++p) {
                const double xr = xj[2 * p], xi = xj[2 * p + 1];
                yi[2 * p] += mjr * xr - mji * xi;
                yi[2 * p + 1] += mjr * xi + mji * xr;
            }
        }
    }
}

int sog_list1_apply_grid_c128(
    int nx, int ny, int nz, int q, int periodic,
    int n_terms,
    const double * restrict weights,
    const double * restrict e_blocks,
    const double * restrict o_blocks,
    const int32_t * restrict off_mode,
    const int32_t * restrict off_rank,
    const int32_t * restrict off_u_pos,
    const int32_t * restrict off_v_pos,
    const int32_t * restrict off_d_pos,
    const double * restrict u_flat,
    const double * restrict v_flat,
    const double * restrict d_flat,
    const double * restrict f_grid,
    double * restrict out_grid
) {
    if (q <= 0 || q > MAX_Q) {
        return -1;
    }
    if (n_terms <= 0) {
        return 0;
    }
    const size_t n_boxes = (size_t)nx * (size_t)ny * (size_t)nz;
    if (n_boxes == 0) {
        return 0;
    }
    const int q2 = q * q;
    const size_t n_q = (size_t)q2 * (size_t)q;
    const size_t n_q2 = 2 * n_q;
    const int q_ev = (q + 1) >> 1;
    const int q_od = q >> 1;
    const size_t e_stride = 2 * (size_t)q_ev * (size_t)q_ev;
    const size_t o_stride = 2 * (size_t)q_od * (size_t)q_od;
    const size_t nyz = (size_t)ny * (size_t)nz;

    double *t1 = (double *)malloc(n_boxes * n_q2 * sizeof(double));
    double *t2 = (double *)malloc(n_boxes * n_q2 * sizeof(double));
    if (!t1 || !t2) {
        free(t1);
        free(t2);
        return -2;
    }

    int alloc_err = 0;
    #pragma omp parallel if(n_boxes >= 32)
    {
        double *ws = (double *)malloc(4 * n_q2 * sizeof(double));
        if (!ws) {
            #pragma omp atomic write
            alloc_err = 1;
        }
        double *loc1 = ws;
        double *ybuf = ws ? ws + n_q2 : NULL;
        double *ve_b = ws ? ws + 2 * n_q2 : NULL;
        double *vo_b = ws ? ws + 3 * n_q2 : NULL;
        double u_rev[2 * MAX_Q * MAX_Q];
        double v_rev[2 * MAX_Q * MAX_Q];
        double gm_buf[2 * MAX_Q * MAX_Q];

        for (int m = 0; m < n_terms; ++m) {
            const int mode = off_mode[m];
            const double wr = weights[2 * m];
            const double wi = weights[2 * m + 1];
            const double *Em = e_blocks + (size_t)m * e_stride;
            const double *Om = o_blocks + (size_t)m * o_stride;
            const int r = off_rank[m];
            const double *Um = NULL;
            const double *Vm = NULL;
            const double *Gp = NULL;

            if (mode == 1) {
                Um = u_flat + 2 * (size_t)off_u_pos[m];
                Vm = v_flat + 2 * (size_t)off_v_pos[m];
                for (int i = 0; i < q; ++i) {
                    const double *src_u = Um + 2 * (q - 1 - i) * r;
                    double *dst_u = u_rev + 2 * i * r;
                    for (int k = 0; k < 2 * r; ++k) {
                        dst_u[k] = src_u[k];
                    }
                }
                for (int k = 0; k < r; ++k) {
                    const double *src_v = Vm + 2 * k * q;
                    double *dst_v = v_rev + 2 * k * q;
                    for (int j = 0; j < q; ++j) {
                        dst_v[2 * j] = src_v[2 * (q - 1 - j)];
                        dst_v[2 * j + 1] = src_v[2 * (q - 1 - j) + 1];
                    }
                }
            } else if (mode == 2) {
                Gp = d_flat + 2 * (size_t)off_d_pos[m];
                for (int i = 0; i < q; ++i) {
                    const double *src_g = Gp + 2 * (q - 1 - i) * q;
                    double *dst_g = gm_buf + 2 * i * q;
                    for (int j = 0; j < q; ++j) {
                        dst_g[2 * j] = src_g[2 * (q - 1 - j)];
                        dst_g[2 * j + 1] = src_g[2 * (q - 1 - j) + 1];
                    }
                }
            }

            /* Stage 1: X-sweep f[b, sx, sy, sz] -> t1[b, sy, sz, tx] */
            #pragma omp for schedule(static)
            for (size_t b = 0; b < n_boxes; ++b) {
                if (!ws) {
                    continue;
                }
                const int bx = (int)(b / nyz);
                const int rem = (int)(b - (size_t)bx * nyz);
                const int by = rem / nz;
                const int bz = rem - by * nz;
                const int bx_p = (mode > 0)
                    ? ((bx > 0) ? bx - 1 : (periodic ? nx - 1 : -1))
                    : -1;
                const int bx_n = (mode > 0)
                    ? ((bx + 1 < nx) ? bx + 1 : (periodic ? 0 : -1))
                    : -1;
                const size_t byz = (size_t)by * (size_t)nz + (size_t)bz;
                const double *f0 = f_grid + b * n_q2;
                const double *fp = (bx_p >= 0)
                    ? f_grid + ((size_t)bx_p * nyz + byz) * n_q2 : NULL;
                const double *fn = (bx_n >= 0)
                    ? f_grid + ((size_t)bx_n * nyz + byz) * n_q2 : NULL;

                apply_parity_axis0_c128(
                    q, q_ev, q_od, Em, Om, f0, ybuf, ve_b, vo_b
                );
                if (fp) {
                    if (mode == 1) {
                        add_lowrank_axis0_c128(q, r, Um, Vm, fp, ybuf, loc1);
                    } else {
                        add_dense_axis0_c128(q, Gp, fp, ybuf);
                    }
                }
                if (fn) {
                    if (mode == 1) {
                        add_lowrank_axis0_c128(
                            q, r, u_rev, v_rev, fn, ybuf, loc1
                        );
                    } else {
                        add_dense_axis0_c128(q, gm_buf, fn, ybuf);
                    }
                }
                cyclic_transpose_c128(q, ybuf, t1 + b * n_q2);
            }

            /* Stage 2: Y-sweep t1[b, sy, sz, tx] -> t2[b, sz, tx, ty] */
            #pragma omp for schedule(static)
            for (size_t b = 0; b < n_boxes; ++b) {
                if (!ws) {
                    continue;
                }
                const int bx = (int)(b / nyz);
                const int rem = (int)(b - (size_t)bx * nyz);
                const int by = rem / nz;
                const int bz = rem - by * nz;
                const int by_p = (mode > 0)
                    ? ((by > 0) ? by - 1 : (periodic ? ny - 1 : -1))
                    : -1;
                const int by_n = (mode > 0)
                    ? ((by + 1 < ny) ? by + 1 : (periodic ? 0 : -1))
                    : -1;
                const size_t bxz = (size_t)bx * nyz + (size_t)bz;
                const double *s0 = t1 + b * n_q2;
                const double *sp = (by_p >= 0)
                    ? t1 + (bxz + (size_t)by_p * (size_t)nz) * n_q2 : NULL;
                const double *sn = (by_n >= 0)
                    ? t1 + (bxz + (size_t)by_n * (size_t)nz) * n_q2 : NULL;

                apply_parity_axis0_c128(
                    q, q_ev, q_od, Em, Om, s0, ybuf, ve_b, vo_b
                );
                if (sp) {
                    if (mode == 1) {
                        add_lowrank_axis0_c128(q, r, Um, Vm, sp, ybuf, loc1);
                    } else {
                        add_dense_axis0_c128(q, Gp, sp, ybuf);
                    }
                }
                if (sn) {
                    if (mode == 1) {
                        add_lowrank_axis0_c128(
                            q, r, u_rev, v_rev, sn, ybuf, loc1
                        );
                    } else {
                        add_dense_axis0_c128(q, gm_buf, sn, ybuf);
                    }
                }
                cyclic_transpose_c128(q, ybuf, t2 + b * n_q2);
            }

            /* Stage 3: Z-sweep t2[b, sz, tx, ty] -> out[b, tx, ty, tz] */
            #pragma omp for schedule(static)
            for (size_t b = 0; b < n_boxes; ++b) {
                if (!ws) {
                    continue;
                }
                const int bx = (int)(b / nyz);
                const int rem = (int)(b - (size_t)bx * nyz);
                const int by = rem / nz;
                const int bz = rem - by * nz;
                const int bz_p = (mode > 0)
                    ? ((bz > 0) ? bz - 1 : (periodic ? nz - 1 : -1))
                    : -1;
                const int bz_n = (mode > 0)
                    ? ((bz + 1 < nz) ? bz + 1 : (periodic ? 0 : -1))
                    : -1;
                const size_t bxy = (size_t)bx * nyz + (size_t)by * (size_t)nz;
                const double *s0 = t2 + b * n_q2;
                const double *sp = (bz_p >= 0)
                    ? t2 + (bxy + (size_t)bz_p) * n_q2 : NULL;
                const double *sn = (bz_n >= 0)
                    ? t2 + (bxy + (size_t)bz_n) * n_q2 : NULL;

                apply_parity_axis0_c128(
                    q, q_ev, q_od, Em, Om, s0, ybuf, ve_b, vo_b
                );
                if (sp) {
                    if (mode == 1) {
                        add_lowrank_axis0_c128(q, r, Um, Vm, sp, ybuf, loc1);
                    } else {
                        add_dense_axis0_c128(q, Gp, sp, ybuf);
                    }
                }
                if (sn) {
                    if (mode == 1) {
                        add_lowrank_axis0_c128(
                            q, r, u_rev, v_rev, sn, ybuf, loc1
                        );
                    } else {
                        add_dense_axis0_c128(q, gm_buf, sn, ybuf);
                    }
                }
                cyclic_accum_c128(q, wr, wi, ybuf, out_grid + b * n_q2);
            }
        }
        free(ws);
    }

    free(t1);
    free(t2);
    return alloc_err ? -2 : 0;
}
"""


def _find_c_compiler() -> str | None:
    """Locate a C99 compiler on the host, or return ``None``."""
    for env_name in _CC_ENV_VARS:
        val = os.environ.get(env_name)
        if val:
            found = shutil.which(val)
            if found:
                return found
    for cand in ("gcc", "clang", "cc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _is_trusted_path(path: Path, *, expect_dir: bool) -> bool:
    """Return ``True`` if *path* is user-owned and not group/world-writable."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    import stat

    if stat.S_ISLNK(st.st_mode):
        return False
    if expect_dir and not stat.S_ISDIR(st.st_mode):
        return False
    if not expect_dir and not stat.S_ISREG(st.st_mode):
        return False
    if hasattr(os, "getuid"):
        if st.st_uid != os.getuid():
            return False
        if (st.st_mode & 0o022) != 0:
            return False
    return True


def _resolve_cache_root() -> Path | None:
    """Create or validate a private per-user directory for cached C99 libraries."""
    override = os.environ.get(
        "VOLUMENTIAL_SOG_CACHE_DIR",
        os.environ.get("VOLUMENTIAL_NATIVE_C_CACHE_DIR"),
    )
    if override:
        cache_root = Path(override)
    else:
        uid_suffix = f"_{os.getuid()}" if hasattr(os, "getuid") else ""
        cache_root = Path(tempfile.gettempdir()) / f"volumential_sog_c{uid_suffix}"

    try:
        if not cache_root.exists():
            cache_root.mkdir(parents=True, mode=0o700, exist_ok=True)
            if hasattr(os, "chmod"):
                os.chmod(cache_root, 0o700)
    except OSError:
        return None
    if not _is_trusted_path(cache_root, expect_dir=True):
        return None
    return cache_root


def _get_sog_c_library() -> ctypes.CDLL | None:
    """Compile (once, disk-cached) and load the C99 + OpenMP SOG library."""
    with _C_LIB_LOCK:
        if _C_LIB_STATE["probed"]:
            return _C_LIB_STATE["lib"]
        _C_LIB_STATE["probed"] = True

        cc = _find_c_compiler()
        if cc is None:
            return None

        cache_root = _resolve_cache_root()
        if cache_root is None:
            return None

        key = hashlib.sha256(
            f"{cc}|{_C99_KERNEL_SOURCE}".encode()
        ).hexdigest()[:16]
        so_path = cache_root / f"liblist1_sog_{key}.so"

        if so_path.exists():
            if not _is_trusted_path(so_path, expect_dir=False):
                return None
        else:
            flag_sets = (
                ["-O3", "-std=c99", "-fPIC", "-shared", "-fopenmp", "-march=native"],
                ["-O3", "-std=c99", "-fPIC", "-shared", "-fopenmp"],
                ["-O3", "-std=c99", "-fPIC", "-shared"],
            )
            compiled = False
            pid = os.getpid()
            tid = threading.get_ident()
            c_tmp = cache_root / f"_tmp_sog_{key}_{pid}_{tid}.c"
            so_tmp = cache_root / f"_tmp_sog_{key}_{pid}_{tid}.so"
            try:
                c_tmp.write_text(_C99_KERNEL_SOURCE, encoding="utf-8")
                for flags in flag_sets:
                    cmd = [cc, *flags, str(c_tmp), "-o", str(so_tmp)]
                    res = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if res.returncode == 0 and so_tmp.exists():
                        if hasattr(os, "chmod"):
                            os.chmod(so_tmp, 0o700)
                        os.replace(so_tmp, so_path)
                        compiled = True
                        break
            except OSError:
                return None
            finally:
                for p in (c_tmp, so_tmp):
                    try:
                        if p.exists():
                            p.unlink(missing_ok=True)
                    except OSError:
                        pass
            if not compiled or not _is_trusted_path(so_path, expect_dir=False):
                return None

        try:
            lib = ctypes.CDLL(str(so_path))
        except OSError:
            return None

        dbl_p = ctypes.POINTER(ctypes.c_double)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        c_int = ctypes.c_int
        c_dbl = ctypes.c_double

        lib.sog_list1_apply_grid_f64.argtypes = [
            c_int, c_int, c_int, c_int, c_int,
            c_int,
            dbl_p, dbl_p, dbl_p,
            i32_p, i32_p, i32_p, i32_p, i32_p,
            dbl_p, dbl_p, dbl_p,
            c_dbl, c_dbl, c_dbl,
            dbl_p, dbl_p,
            dbl_p, dbl_p,
        ]
        lib.sog_list1_apply_grid_f64.restype = c_int

        lib.sog_list1_apply_grid_c128.argtypes = [
            c_int, c_int, c_int, c_int, c_int,
            c_int,
            dbl_p, dbl_p, dbl_p,
            i32_p, i32_p, i32_p, i32_p, i32_p,
            dbl_p, dbl_p, dbl_p,
            dbl_p, dbl_p,
        ]
        lib.sog_list1_apply_grid_c128.restype = c_int

        _C_LIB_STATE["lib"] = lib
        _C_LIB_STATE["cc"] = cc
        return lib


def sog_native_c_available() -> bool:
    """Return ``True`` when the compiled C99 + OpenMP SOG kernel is usable."""
    return _get_sog_c_library() is not None


def _as_dbl_ptr(arr: np.ndarray) -> Any:
    """Return a ``double *`` pointer for a contiguous ``float64``/``complex128``."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _as_i32_ptr(arr: np.ndarray) -> Any:
    """Return an ``int32_t *`` pointer for a contiguous ``int32`` array."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


class List1SOGTable:
    """Separable Sum-of-Gaussians 3D List 1 near-field interaction table.

    Stores only :math:`O(M q^2)` 1D factor scalars shared across all 27 3D
    colleague box offsets (via parity-folded :math:`\\Delta = 0` matrices,
    compressed :math:`\\Delta = +1` factors reused for :math:`\\Delta = -1`
    by index reversal, and an exact analytic large-:math:`\\alpha` Laplacian
    tail correction).

    Construct via :func:`build_list1_sog_table`.
    """

    def __init__(
        self,
        *,
        config: List1SOGConfig,
        dtype: np.dtype[Any],
        expansion: SOGKernelExpansion,
        real_group: _PackedTermGroup,
        complex_group: _PackedTermGroup,
        d2_e: np.ndarray,
        d2_o: np.ndarray,
    ) -> None:
        self.config = config
        self.dtype = np.dtype(dtype)
        self.quad_order = int(config.quad_order)
        self.n_q = self.quad_order**3
        self.expansion = expansion
        self._real_group = real_group
        self._complex_group = complex_group
        self._d2_e = np.ascontiguousarray(d2_e, dtype=np.float64)
        self._d2_o = np.ascontiguousarray(d2_o, dtype=np.float64)

    @property
    def n_terms(self) -> int:
        """Total number of Gaussian terms (real + complex)."""
        return self._real_group.n_terms + self._complex_group.n_terms

    def _apply_offbox_1d_last(
        self,
        grp: _PackedTermGroup,
        m: int,
        delta_1d: int,
        arr: np.ndarray,
    ) -> np.ndarray:
        """Apply 1D off-box factor ``delta_1d in (-1, +1)`` along the last axis."""
        q = grp.q
        mode = int(grp.off_mode[m])
        if mode == 1:
            r = int(grp.off_rank[m])
            u_m = grp.u_flat[
                int(grp.off_u_pos[m]) : int(grp.off_u_pos[m]) + q * r
            ].reshape(q, r)
            v_m = grp.v_flat[
                int(grp.off_v_pos[m]) : int(grp.off_v_pos[m]) + r * q
            ].reshape(r, q)
            if delta_1d == 1:
                return (arr @ v_m.T) @ u_m.T
            # delta_1d == -1: exact index reversal on both input and output
            return ((arr[..., ::-1] @ v_m.T) @ u_m.T)[..., ::-1]
        gp_m = grp.d_flat[
            int(grp.off_d_pos[m]) : int(grp.off_d_pos[m]) + q * q
        ].reshape(q, q)
        if delta_1d == 1:
            return arr @ gp_m.T
        return (arr[..., ::-1] @ gp_m.T)[..., ::-1]

    def _apply_1d_axis_last(
        self,
        grp: _PackedTermGroup,
        m: int,
        delta_1d: int,
        arr: np.ndarray,
    ) -> np.ndarray | None:
        """Apply 1D operator for ``delta_1d in (-1, 0, +1)`` on the last axis."""
        if delta_1d == 0:
            return _apply_parity_1d_last(arr, grp.e_blocks[m], grp.o_blocks[m])
        if int(grp.off_mode[m]) == 0:
            return None
        return self._apply_offbox_1d_last(grp, m, delta_1d, arr)

    def _apply_laplacian_3d_numpy(self, arr_3d: np.ndarray) -> np.ndarray:
        """Apply 3D Laplacian ``(D2 x I x I + I x D2 x I + I x I x D2)``."""
        # arr_3d has shape (..., q, q, q)
        out = _apply_parity_1d_last(arr_3d, self._d2_e, self._d2_o)
        y_sw = np.swapaxes(arr_3d, -2, -1)
        out = out + np.swapaxes(
            _apply_parity_1d_last(y_sw, self._d2_e, self._d2_o), -2, -1
        )
        x_sw = np.swapaxes(arr_3d, -3, -1)
        out = out + np.swapaxes(
            _apply_parity_1d_last(x_sw, self._d2_e, self._d2_o), -3, -1
        )
        return out

    def _apply_group_grid_numpy(
        self,
        grp: _PackedTermGroup,
        f_4d: np.ndarray,
        out_4d: np.ndarray,
        *,
        periodic: bool,
    ) -> None:
        """Pure-NumPy 3-stage separable grid sweep for one term group."""
        if grp.n_terms == 0:
            return

        def _sweep_axis(
            src: np.ndarray, axis_box: int, m: int
        ) -> np.ndarray:
            """Apply 1D stencil along box axis *axis_box* and last node axis."""
            res = _apply_parity_1d_last(src, grp.e_blocks[m], grp.o_blocks[m])
            if int(grp.off_mode[m]) == 0:
                return res
            # delta = +1 => target_b = source_b + 1 => source_b = target_b - 1
            if periodic:
                s_prev = np.roll(src, 1, axis=axis_box)
                s_next = np.roll(src, -1, axis=axis_box)
                res = res + self._apply_offbox_1d_last(grp, m, 1, s_prev)
                res = res + self._apply_offbox_1d_last(grp, m, -1, s_next)
            else:
                n_ax = src.shape[axis_box]
                if n_ax > 1:
                    sl_t_p = [slice(None)] * 6
                    sl_s_p = [slice(None)] * 6
                    sl_t_p[axis_box] = slice(1, n_ax)
                    sl_s_p[axis_box] = slice(0, n_ax - 1)
                    res[tuple(sl_t_p)] += self._apply_offbox_1d_last(
                        grp, m, 1, src[tuple(sl_s_p)]
                    )
                    sl_t_n = [slice(None)] * 6
                    sl_s_n = [slice(None)] * 6
                    sl_t_n[axis_box] = slice(0, n_ax - 1)
                    sl_s_n[axis_box] = slice(1, n_ax)
                    res[tuple(sl_t_n)] += self._apply_offbox_1d_last(
                        grp, m, -1, src[tuple(sl_s_n)]
                    )
            return res

        for m in range(grp.n_terms):
            # Stage 1: Z-sweep on f_4d (nx, ny, nz, ix, iy, sz) -> (..., ix, iy, tz)
            t1 = _sweep_axis(f_4d, 2, m)
            # Stage 2: Y-sweep: move sy to last -> (..., ix, tz, sy)
            t2 = _sweep_axis(np.swapaxes(t1, 4, 5), 1, m)
            # Stage 3: X-sweep: move sx to last -> (..., ty, tz, sx)
            t3 = _sweep_axis(np.swapaxes(t2, 3, 5), 0, m)
            # Restore (nx, ny, nz, tx, ty, tz):
            # swap(4,5) -> (..., ix, tz, ty); swap(3,5) -> (..., ty, tz, ix);
            # contract last -> (..., ty, tz, tx); transpose -> (..., tx, ty, tz)
            out_4d += grp.weights[m] * np.transpose(t3, (0, 1, 2, 5, 3, 4))

    def _apply_grid_numpy(
        self, f_grid: np.ndarray, *, periodic: bool
    ) -> np.ndarray:
        """Pure-NumPy 3-stage separable List 1 grid evaluation."""
        nx, ny, nz, _ = f_grid.shape
        q = self.quad_order
        out_dt = np.result_type(f_grid.dtype, self.dtype)
        f6 = f_grid.reshape(nx, ny, nz, q, q, q)
        out6 = np.zeros((nx, ny, nz, q, q, q), dtype=out_dt)

        # Analytic large-alpha tail correction (c0, c1, c2)
        c0, c1, c2 = self.expansion.tail_moments
        if c0 != 0.0:
            out6 += c0 * f6
        if c1 != 0.0 or c2 != 0.0:
            lap1 = self._apply_laplacian_3d_numpy(f6)
            if c1 != 0.0:
                out6 += c1 * lap1
            if c2 != 0.0:
                out6 += c2 * self._apply_laplacian_3d_numpy(lap1)

        self._apply_group_grid_numpy(
            self._real_group, f6, out6, periodic=periodic
        )
        if self._complex_group.n_terms > 0:
            self._apply_group_grid_numpy(
                self._complex_group, f6, out6, periodic=periodic
            )
        return np.ascontiguousarray(out6.reshape(nx, ny, nz, self.n_q), dtype=out_dt)

    def _apply_grid_c(
        self,
        lib: ctypes.CDLL,
        f_grid: np.ndarray,
        *,
        periodic: bool,
    ) -> np.ndarray:
        """Compiled C99 + OpenMP 3-stage separable List 1 grid evaluation."""
        nx, ny, nz, _ = f_grid.shape
        q = self.quad_order
        per_i = 1 if periodic else 0
        out_dt = np.result_type(f_grid.dtype, self.dtype)
        rg = self._real_group
        cg = self._complex_group
        c0, c1, c2 = self.expansion.tail_moments

        def _call_f64(f_real: np.ndarray, out_real: np.ndarray) -> None:
            rc = lib.sog_list1_apply_grid_f64(
                nx, ny, nz, q, per_i,
                rg.n_terms,
                _as_dbl_ptr(rg.weights),
                _as_dbl_ptr(rg.e_blocks),
                _as_dbl_ptr(rg.o_blocks),
                _as_i32_ptr(rg.off_mode),
                _as_i32_ptr(rg.off_rank),
                _as_i32_ptr(rg.off_u_pos),
                _as_i32_ptr(rg.off_v_pos),
                _as_i32_ptr(rg.off_d_pos),
                _as_dbl_ptr(rg.u_flat),
                _as_dbl_ptr(rg.v_flat),
                _as_dbl_ptr(rg.d_flat),
                float(c0), float(c1), float(c2),
                _as_dbl_ptr(self._d2_e),
                _as_dbl_ptr(self._d2_o),
                _as_dbl_ptr(f_real),
                _as_dbl_ptr(out_real),
            )
            if rc != 0:
                raise RuntimeError(
                    f"sog_list1_apply_grid_f64 failed with error code {rc}"
                )

        if np.iscomplexobj(f_grid):
            f_c = np.ascontiguousarray(f_grid, dtype=np.complex128)
            f_re = np.ascontiguousarray(f_c.real, dtype=np.float64)
            f_im = np.ascontiguousarray(f_c.imag, dtype=np.float64)
            out_re = np.zeros_like(f_re)
            out_im = np.zeros_like(f_im)
            _call_f64(f_re, out_re)
            _call_f64(f_im, out_im)
            out_c = np.ascontiguousarray(out_re + 1j * out_im, dtype=np.complex128)
            if cg.n_terms > 0:
                rc = lib.sog_list1_apply_grid_c128(
                    nx, ny, nz, q, per_i,
                    cg.n_terms,
                    _as_dbl_ptr(cg.weights),
                    _as_dbl_ptr(cg.e_blocks),
                    _as_dbl_ptr(cg.o_blocks),
                    _as_i32_ptr(cg.off_mode),
                    _as_i32_ptr(cg.off_rank),
                    _as_i32_ptr(cg.off_u_pos),
                    _as_i32_ptr(cg.off_v_pos),
                    _as_i32_ptr(cg.off_d_pos),
                    _as_dbl_ptr(cg.u_flat),
                    _as_dbl_ptr(cg.v_flat),
                    _as_dbl_ptr(cg.d_flat),
                    _as_dbl_ptr(f_c),
                    _as_dbl_ptr(out_c),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"sog_list1_apply_grid_c128 failed with error code {rc}"
                    )
            return out_c

        f_r = np.ascontiguousarray(f_grid, dtype=np.float64)
        out_r = np.zeros_like(f_r)
        _call_f64(f_r, out_r)
        if cg.n_terms == 0:
            return out_r.astype(out_dt, copy=False)

        f_c = np.ascontiguousarray(f_r, dtype=np.complex128)
        out_c = np.ascontiguousarray(out_r, dtype=np.complex128)
        rc = lib.sog_list1_apply_grid_c128(
            nx, ny, nz, q, per_i,
            cg.n_terms,
            _as_dbl_ptr(cg.weights),
            _as_dbl_ptr(cg.e_blocks),
            _as_dbl_ptr(cg.o_blocks),
            _as_i32_ptr(cg.off_mode),
            _as_i32_ptr(cg.off_rank),
            _as_i32_ptr(cg.off_u_pos),
            _as_i32_ptr(cg.off_v_pos),
            _as_i32_ptr(cg.off_d_pos),
            _as_dbl_ptr(cg.u_flat),
            _as_dbl_ptr(cg.v_flat),
            _as_dbl_ptr(cg.d_flat),
            _as_dbl_ptr(f_c),
            _as_dbl_ptr(out_c),
        )
        if rc != 0:
            raise RuntimeError(
                f"sog_list1_apply_grid_c128 failed with error code {rc}"
            )
        return out_c

    def apply_grid(
        self,
        f_grid: np.ndarray,
        *,
        periodic: bool = False,
        backend: ApplyBackend = "auto",
    ) -> np.ndarray:
        """Apply the 3D List 1 operator to a uniform ``(nx, ny, nz, q^3)`` grid.

        Executes the 3-stage separable Z/Y/X sweep across all colleague boxes
        using the compiled C99 + OpenMP kernel when available (or the exact
        pure-NumPy fallback).

        :arg f_grid: Nodal source densities of shape ``(nx, ny, nz, q^3)``.
        :arg periodic: If ``True``, wrap neighbor indices periodically;
            otherwise use free-space open boundaries.
        :arg backend: ``"auto"`` (C99 if available, else NumPy), ``"c"``
            (require C99), or ``"numpy"`` (pure NumPy).
        :returns: List 1 potentials of shape ``(nx, ny, nz, q^3)``.
        """
        arr = np.asarray(f_grid)
        if arr.ndim != 4 or arr.shape[3] != self.n_q:
            raise ValueError(
                f"Expected f_grid shape (nx, ny, nz, {self.n_q}), got {arr.shape}"
            )
        if backend not in ("auto", "c", "numpy"):
            raise ValueError(
                f"backend must be 'auto', 'c', or 'numpy', got {backend!r}"
            )
        if backend != "numpy" and self.quad_order <= _MAX_C_Q:
            lib = _get_sog_c_library()
            if lib is not None:
                return self._apply_grid_c(lib, arr, periodic=periodic)
            if backend == "c":
                raise RuntimeError(
                    "C99 backend requested but no C99 compiler is available"
                )
        elif backend == "c":
            raise RuntimeError(
                f"C99 backend supports quad_order <= {_MAX_C_Q}, "
                f"got {self.quad_order}"
            )
        return self._apply_grid_numpy(arr, periodic=periodic)

    def apply_offset(
        self, delta: tuple[int, int, int], f_boxes: np.ndarray
    ) -> np.ndarray:
        """Apply a single 3D List 1 offset ``delta`` to ``(..., q^3)`` boxes.

        :arg delta: Integer offset ``target_box - source_box`` in
            ``{-1, 0, 1}^3``.
        :arg f_boxes: Nodal source densities with trailing dimension ``q^3``.
        :returns: Target potentials of the same shape as *f_boxes*.
        """
        dx, dy, dz = int(delta[0]), int(delta[1]), int(delta[2])
        if max(abs(dx), abs(dy), abs(dz)) > 1:
            raise ValueError(
                f"delta must lie in {{-1, 0, 1}}^3, got {delta!r}"
            )
        arr = np.asarray(f_boxes)
        if arr.shape[-1] != self.n_q:
            raise ValueError(
                f"Expected trailing axis {self.n_q}, got shape {arr.shape}"
            )
        lead = arr.shape[:-1]
        q = self.quad_order
        out_dt = np.result_type(arr.dtype, self.dtype)
        f3 = arr.reshape(*lead, q, q, q)
        out3 = np.zeros((*lead, q, q, q), dtype=out_dt)

        for grp in (self._real_group, self._complex_group):
            for m in range(grp.n_terms):
                t1 = self._apply_1d_axis_last(grp, m, dz, f3)
                if t1 is None:
                    continue
                t2 = self._apply_1d_axis_last(grp, m, dy, np.swapaxes(t1, -2, -1))
                if t2 is None:
                    continue
                t3 = self._apply_1d_axis_last(grp, m, dx, np.swapaxes(t2, -3, -1))
                if t3 is None:
                    continue
                # Move axes back: (..., ty, tz, tx) -> (..., tx, ty, tz)
                n_lead = len(lead)
                perm = [*range(n_lead), n_lead + 2, n_lead, n_lead + 1]
                out3 += grp.weights[m] * np.transpose(t3, perm)

        if (dx, dy, dz) == (0, 0, 0):
            c0, c1, c2 = self.expansion.tail_moments
            if c0 != 0.0:
                out3 += c0 * f3
            if c1 != 0.0 or c2 != 0.0:
                lap1 = self._apply_laplacian_3d_numpy(f3)
                if c1 != 0.0:
                    out3 += c1 * lap1
                if c2 != 0.0:
                    out3 += c2 * self._apply_laplacian_3d_numpy(lap1)

        return np.ascontiguousarray(out3.reshape(*lead, self.n_q), dtype=out_dt)

    def apply_stencil_27(
        self,
        f_stencil: Mapping[tuple[int, int, int], np.ndarray] | np.ndarray,
        *,
        backend: ApplyBackend = "auto",
    ) -> np.ndarray:
        """Evaluate the 27-box List 1 potential on the center target box.

        :arg f_stencil: Either a mapping ``offset -> f_box (q^3,)`` where
            ``offset = target_box - source_box`` in ``{-1, 0, 1}^3``, or an
            array of shape ``(3, 3, 3, q^3)`` indexed by
            ``(sx + 1, sy + 1, sz + 1)`` for ``source_offset = (sx, sy, sz)``
            relative to the target box.
        :arg backend: Execution backend (``"auto"``, ``"c"``, or ``"numpy"``).
        :returns: Target potential at the center box's ``q^3`` nodes.
        """
        if isinstance(f_stencil, Mapping):
            first = next(iter(f_stencil.values()), None)
            if first is None:
                return np.zeros(self.n_q, dtype=self.dtype)
            dt = np.result_type(
                *(np.asarray(v).dtype for v in f_stencil.values()), self.dtype
            )
            grid = np.zeros((3, 3, 3, self.n_q), dtype=dt)
            for off, vec in f_stencil.items():
                dx, dy, dz = int(off[0]), int(off[1]), int(off[2])
                if max(abs(dx), abs(dy), abs(dz)) > 1:
                    raise ValueError(f"offset out of range: {off!r}")
                # target_box = (1, 1, 1), source_box = (1 - dx, 1 - dy, 1 - dz)
                grid[1 - dx, 1 - dy, 1 - dz, :] = np.asarray(vec)
            return self.apply_grid(grid, periodic=False, backend=backend)[
                1, 1, 1, :
            ].copy()

        arr = np.asarray(f_stencil)
        if arr.shape != (3, 3, 3, self.n_q):
            raise ValueError(
                f"Expected f_stencil shape (3, 3, 3, {self.n_q}), got {arr.shape}"
            )
        return self.apply_grid(arr, periodic=False, backend=backend)[
            1, 1, 1, :
        ].copy()

    def reconstruct_block_matrix(
        self, delta: tuple[int, int, int]
    ) -> np.ndarray:
        """Materialize the dense ``(q^3, q^3)`` matrix for offset *delta*."""
        eye = np.eye(self.n_q, dtype=np.float64)
        return np.ascontiguousarray(self.apply_offset(delta, eye).T)

    def memory_report(self) -> SOGMemoryReport:
        """Return exact byte- and scalar-level storage vs dense List 1 tables."""
        itemsize = int(self.dtype.itemsize)
        dense_one = self.n_q * self.n_q * itemsize
        dense_26 = 26 * dense_one
        dense_27 = 27 * dense_one

        tail_bytes = int(self._d2_e.nbytes + self._d2_o.nbytes) + 3 * 8
        alpha_bytes = int(
            self.expansion.real_alphas.nbytes
            + self.expansion.complex_alphas.nbytes
        )
        total_bytes = (
            self._real_group.nbytes
            + self._complex_group.nbytes
            + alpha_bytes
            + tail_bytes
        )
        n_coupled = self._real_group.n_coupled + self._complex_group.n_coupled
        n_self_only = (
            self._real_group.n_self_only + self._complex_group.n_self_only
        )
        return SOGMemoryReport(
            quad_order=self.quad_order,
            n_q=self.n_q,
            n_terms=self.n_terms,
            n_real_terms=self._real_group.n_terms,
            n_complex_terms=self._complex_group.n_terms,
            n_coupled_terms=n_coupled,
            n_self_only_terms=n_self_only,
            sog_real_scalars=total_bytes // 8,
            sog_storage_scalars=total_bytes // itemsize,
            sog_total_bytes=total_bytes,
            dense_26_neighbors_bytes=dense_26,
            dense_all_27_bytes=dense_27,
            total_compression_ratio=dense_27 / max(total_bytes, 1),
        )

    def flop_report(self, *, input_is_complex: bool = False) -> SOGFlopReport:
        """Return exact counted real FLOPs per box for 3-stage grid apply.

        Counts every real multiply-add as 2 FLOPs and every complex
        multiply-add as 8 real FLOPs (real kernel on complex input = 4 real
        FLOPs per multiply-add).
        """
        q = self.quad_order
        q2 = q * q
        q3 = q2 * q
        q_ev = (q + 1) // 2
        q_od = q // 2
        q_half = q_od
        # Parity fold cost per 1D vector:
        # (q_ev^2 + q_od^2) FMAs + 4*q_half fold/unfold scalar adds/subs
        parity_fma = q_ev * q_ev + q_od * q_od
        parity_add = 4 * q_half

        def _group_flops(
            grp: _PackedTermGroup, mul_add_flops: int, add_flops: int
        ) -> int:
            acc = 0
            for m in range(grp.n_terms):
                # Self-axis parity block across q^2 lanes per axis
                axis_fma = q2 * parity_fma
                mode = int(grp.off_mode[m])
                if mode == 1:
                    r = int(grp.off_rank[m])
                    # Two off-box neighbors (+/-1), each (r*q + q*r) FMAs per lane
                    axis_fma += 2 * q2 * (2 * r * q)
                elif mode == 2:
                    axis_fma += 2 * q2 * q2
                # 3 axes (FMAs + fold/unfold adds) + final weight scale/accumulate
                acc += (
                    (3 * axis_fma + q3) * mul_add_flops
                    + (3 * q2 * parity_add) * add_flops
                )
            return acc

        real_fma_flops = 4 if input_is_complex else 2
        real_add_flops = 2 if input_is_complex else 1
        complex_fma_flops = 8
        complex_add_flops = 2

        real_flops = _group_flops(
            self._real_group, real_fma_flops, real_add_flops
        )
        complex_flops = _group_flops(
            self._complex_group, complex_fma_flops, complex_add_flops
        )

        # Tail correction: c0*f + c1*Delta(f) + c2*Delta^2(f)
        c0, c1, c2 = self.expansion.tail_moments
        tail_fma = 0
        tail_add = 0
        if c0 != 0.0:
            tail_fma += q3
        if c1 != 0.0 or c2 != 0.0:
            tail_fma += 3 * q2 * parity_fma + q3
            tail_add += 3 * q2 * parity_add + 2 * q3
        if c2 != 0.0:
            tail_fma += 3 * q2 * parity_fma + q3
            tail_add += 3 * q2 * parity_add + 2 * q3
        tail_flops = tail_fma * real_fma_flops + tail_add * real_add_flops

        total_flops = real_flops + complex_flops + tail_flops

        # Dense 27-box baseline in the same arithmetic type
        dense_fma_flops = (
            8
            if self.dtype == np.complex128
            else (4 if input_is_complex else 2)
        )
        dense_27_flops = 27 * self.n_q * self.n_q * dense_fma_flops

        return SOGFlopReport(
            quad_order=q,
            n_terms=self.n_terms,
            n_coupled_terms=(
                self._real_group.n_coupled + self._complex_group.n_coupled
            ),
            n_self_only_terms=(
                self._real_group.n_self_only + self._complex_group.n_self_only
            ),
            real_flops_per_box=real_flops + complex_flops,
            tail_flops_per_box=tail_flops,
            total_flops_per_box=total_flops,
            dense_27_flops_per_box=dense_27_flops,
            flops_speedup_vs_dense=dense_27_flops / max(total_flops, 1),
        )


def build_list1_sog_table(config: List1SOGConfig) -> List1SOGTable:
    """Build a separable Sum-of-Gaussians 3D List 1 table from *config*.

    :arg config: :class:`List1SOGConfig` specifying order, kernel, parameter,
        box extent, and accuracy tolerance.
    :returns: Ready-to-apply :class:`List1SOGTable`.
    """
    kind, p_val, dtype = _validate_kernel_and_param(config.kernel, config.param)
    q = int(config.quad_order)
    expansion = build_sog_kernel_expansion(
        kind,
        p_val,
        q,
        box_extent=config.box_extent,
        tol=config.tol,
    )
    svd_tol = 0.001 * float(config.tol)

    g0_r, gp_r = _build_1d_gaussian_matrices(q, expansion.real_alphas)
    real_group = _pack_term_group(
        q,
        expansion.real_weights,
        g0_r,
        gp_r,
        svd_tol=svd_tol,
        compress_offbox_svd=config.compress_offbox_svd,
    )

    g0_c, gp_c = _build_1d_gaussian_matrices(q, expansion.complex_alphas)
    complex_group = _pack_term_group(
        q,
        expansion.complex_weights,
        g0_c,
        gp_c,
        svd_tol=svd_tol,
        compress_offbox_svd=config.compress_offbox_svd,
    )

    d2 = _gl_second_derivative_1d(q)
    d2_e, d2_o = _centrosymmetric_parity_blocks(d2)

    return List1SOGTable(
        config=config,
        dtype=dtype,
        expansion=expansion,
        real_group=real_group,
        complex_group=complex_group,
        d2_e=d2_e,
        d2_o=d2_o,
    )


__all__ = [
    "ALL_NONSELF_OFFSETS_3D",
    "CANONICAL_NONSELF_OFFSETS_3D",
    "MAX_HELMHOLTZ_KH",
    "ApplyBackend",
    "KernelKind",
    "List1SOGConfig",
    "List1SOGTable",
    "SOGFlopReport",
    "SOGKernelExpansion",
    "SOGMemoryReport",
    "build_list1_sog_table",
    "build_sog_kernel_expansion",
    "sog_native_c_available",
]
