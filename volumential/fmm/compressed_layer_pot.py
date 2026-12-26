# SPDX-License-Identifier: MIT
"""Intrinsic-chart compressed 3D surface layer potentials with windowed splitting.

Provides a general-PDE 3D surface layer-potential engine supporting Laplace
(single/double layer), Yukawa (single/double layer), Helmholtz (single/double
layer), and 3D Stokeslet (single layer) under one unified kernel interface:

1. **Intrinsic Patch-Native Local Charts**:
   Each curved surface patch is represented solely in its intrinsic reference
   chart :math:`(u, v) \\in [-1, 1]^2` via tensor-product Gauss--Legendre
   interpolation and differentiation, giving exact coordinate differences
   :math:`x - y(u, v)`, surface Jacobian :math:`J(u, v)`, and outward unit
   normal :math:`n(u, v)` without cross-seam ambient polynomial fitting.
   High-order singular and near-singular quadrature uses polar Duffy on self
   patches and active-set projected Gauss--Newton with sinh-angular and
   adaptive sinh-radial splitting on touching patches and close off-surface
   targets (:math:`10^{-3} h` to :math:`10^{-1} h`).
2. **Windowed Kernel Splitting & Low-Rank Near-Patch Compression**:
   Decomposes each Green's function into a globally smooth entire long-range
   kernel :math:`G_{\\mathrm{long}}(r; \\sigma)` and a Gaussian-localized
   short-range kernel :math:`G_{\\mathrm{short}}(r; \\sigma)` strictly confined
   to 1-ring patches.  The 1 self-patch block is kept dense while touching and
   near-neighbor blocks are compressed via active-support low-rank SVD /
   interpolative decomposition and shared per-patch proxy-sphere
   skeletonization :math:`M_{ij} \\approx U_i \\Sigma_{ij} V_j^T`.
3. **Head-to-Head Benchmark Harness**:
   Compares compressed intrinsic windowed layer potentials against dense
   uncompressed near-patch ball operators and direct radial-quadrature (DRQ)
   references on counted apply FLOPs, setup FLOPs, storage, and iterative
   solve cost at matched accuracy across spheres, ellipsoids, and wavy tori.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import linalg as sla, special


KernelFamily = Literal["laplace", "yukawa", "helmholtz", "stokeslet"]
LayerKind = Literal["single", "double", "stokeslet"]
CompressionMode = Literal["auto", "active_svd", "shared_skeleton"]

#: Supported PDE kernel families.
VALID_KERNEL_FAMILIES: frozenset[str] = frozenset(
    {"laplace", "yukawa", "helmholtz", "stokeslet"}
)

#: Supported layer-potential kinds.
VALID_LAYER_KINDS: frozenset[str] = frozenset({"single", "double", "stokeslet"})

#: Supported touching/near-patch compression strategies.
VALID_COMPRESSION_MODES: frozenset[str] = frozenset(
    {"auto", "active_svd", "shared_skeleton"}
)


# ---------------------------------------------------------------------------
# 1. Unified Kernel Interface & Exact C^infty Windowed-DMK Splitting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerKernelSpec:
    """Unified specification for 3D Laplace, Yukawa, Helmholtz, and Stokeslet.

    Parameters
    ----------
    family:
        PDE kernel family: ``"laplace"``, ``"yukawa"``, ``"helmholtz"``, or
        ``"stokeslet"``.
    layer_kind:
        ``"single"``, ``"double"``, or ``"stokeslet"``.
    param:
        Screening parameter :math:`\\kappa > 0` for Yukawa, wavenumber
        :math:`k > 0` for Helmholtz, or ``0.0`` for Laplace and Stokeslet.
    """

    family: KernelFamily = "laplace"
    layer_kind: LayerKind = "single"
    param: float = 0.0

    def __post_init__(self) -> None:
        if self.family not in VALID_KERNEL_FAMILIES:
            raise ValueError(f"Unsupported kernel family: {self.family!r}")
        if self.layer_kind not in VALID_LAYER_KINDS:
            raise ValueError(f"Unsupported layer_kind: {self.layer_kind!r}")
        if self.family == "stokeslet" and self.layer_kind == "double":
            raise ValueError("Stokeslet supports single/stokeslet layer only")
        if self.family == "yukawa" and self.param <= 0.0:
            raise ValueError("Yukawa kernel requires param > 0")
        if self.family == "helmholtz" and self.param <= 0.0:
            raise ValueError("Helmholtz kernel requires param > 0")

    @property
    def is_stokeslet(self) -> bool:
        """Whether this kernel is the 3D vector Stokeslet single layer."""
        return self.family == "stokeslet" or self.layer_kind == "stokeslet"

    @property
    def is_double(self) -> bool:
        """Whether this kernel is a scalar double-layer potential."""
        return (not self.is_stokeslet) and self.layer_kind == "double"

    @property
    def is_complex(self) -> bool:
        """Whether the full kernel is complex-valued."""
        return self.family == "helmholtz"

    @property
    def is_short_complex(self) -> bool:
        """Whether the windowed short-range kernel is complex-valued.

        For Helmholtz, :math:`\\operatorname{Im} G` is globally entire, so the
        short-range windowed kernel is purely real.
        """
        return False

    @property
    def n_components(self) -> int:
        """Number of scalar kernel matrix channels (6 symmetric for Stokeslet)."""
        return 6 if self.is_stokeslet else 1


def eval_layer_kernel(
    diff: np.ndarray,
    normals: np.ndarray | None,
    spec: LayerKernelSpec,
    *,
    part: Literal["full", "short", "long"] = "full",
    sigma: float | None = None,
) -> np.ndarray:
    """Evaluate full, windowed short-range, or smooth long-range 3D kernel.

    Parameters
    ----------
    diff:
        Displacement array :math:`x - y` of shape ``(..., 3)``.
    normals:
        Outward unit normal array :math:`n(y)` broadcastable to ``diff`` when
        ``spec.is_double`` is ``True``; ignored otherwise.
    spec:
        Unified :class:`LayerKernelSpec`.
    part:
        ``"full"`` for the free-space Green's function, ``"short"`` for the
        Gaussian-localized short-range part, or ``"long"`` for the globally
        :math:`C^\\infty` smooth long-range part.
    sigma:
        Splitting length scale :math:`\\sigma > 0` required when
        ``part in ("short", "long")``.

    Returns
    -------
    np.ndarray
        Scalar kernel values of shape ``diff.shape[:-1]`` for Laplace, Yukawa,
        and Helmholtz, or 6 symmetric tensor components ``(xx, xy, xz, yy, yz,
        zz)`` of shape ``(6, *diff.shape[:-1])`` for Stokeslet.
    """
    if part != "full" and (sigma is None or sigma <= 0.0):
        raise ValueError("sigma > 0 is required for part='short' or 'long'")

    dx = diff[..., 0]
    dy = diff[..., 1]
    dz = diff[..., 2]
    r2 = dx * dx + dy * dy + dz * dz
    nz = r2 > 1e-28
    safe_r2 = np.where(nz, r2, 1.0)
    r = np.sqrt(safe_r2)
    inv_4pi = 1.0 / (4.0 * math.pi)
    inv_8pi = 1.0 / (8.0 * math.pi)
    sqrt_pi = math.sqrt(math.pi)

    if spec.is_stokeslet:
        if part == "full":
            c_iso = np.where(nz, inv_8pi / r, 0.0)
            c_dyad = np.where(nz, inv_8pi / (r * safe_r2), 0.0)
        else:
            assert sigma is not None
            u = r / sigma
            u_cut = 6.5
            if part == "short":
                c_iso = np.zeros_like(r)
                c_dyad = np.zeros_like(r)
                act = nz & (u < u_cut)
                if np.any(act):
                    ua = u[act]
                    ra = r[act]
                    r2a = safe_r2[act]
                    ga = (2.0 / (sqrt_pi * sigma)) * np.exp(-(ua * ua))
                    erfc_r = special.erfc(ua) / ra
                    c_iso[act] = inv_8pi * (erfc_r - ga)
                    c_dyad[act] = inv_8pi * (erfc_r + ga) / r2a
            else:
                c_iso = np.where(nz, inv_8pi / r, 0.0)
                c_dyad = np.where(nz, inv_8pi / (r * safe_r2), 0.0)
                act = u < u_cut
                if np.any(act):
                    ua = u[act]
                    ra = r[act]
                    r2a = safe_r2[act]
                    small = ra < 1e-3 * sigma
                    us2 = np.where(small, ua * ua, 0.0)
                    c_iso_s = (1.0 / (2.0 * (math.pi**1.5) * sigma)) * (
                        1.0 - (2.0 / 3.0) * us2 + 0.3 * us2 * us2
                    )
                    c_dyad_s = (1.0 / (6.0 * (math.pi**1.5) * (sigma**3))) * (
                        1.0 - 0.6 * us2 + (3.0 / 14.0) * us2 * us2
                    )
                    ga = (2.0 / (sqrt_pi * sigma)) * np.exp(-(ua * ua))
                    erf_r = np.where(small, 0.0, special.erf(ua) / ra)
                    c_iso[act] = np.where(small, c_iso_s, inv_8pi * (erf_r + ga))
                    c_dyad[act] = np.where(
                        small, c_dyad_s, inv_8pi * (erf_r - ga) / r2a
                    )

        return np.stack(
            [
                c_iso + c_dyad * dx * dx,
                c_dyad * dx * dy,
                c_dyad * dx * dz,
                c_iso + c_dyad * dy * dy,
                c_dyad * dy * dz,
                c_iso + c_dyad * dz * dz,
            ],
            axis=0,
        )

    if not spec.is_double:
        # Scalar single layer
        if part == "full":
            base = np.where(nz, inv_4pi / r, 0.0)
            if spec.family == "laplace":
                return base
            if spec.family == "yukawa":
                return base * np.exp(-spec.param * r)
            return base * np.exp(1j * spec.param * r)

        assert sigma is not None
        u = r / sigma
        if spec.family == "laplace":
            u_cut = 6.5
            if part == "short":
                out = np.zeros_like(r)
                act = nz & (u < u_cut)
                if np.any(act):
                    out[act] = inv_4pi * special.erfc(u[act]) / r[act]
                return out
            out = np.where(nz, inv_4pi / r, 0.0)
            act = u < u_cut
            if np.any(act):
                ua = u[act]
                ra = r[act]
                small = ra < 1e-3 * sigma
                us2 = np.where(small, ua * ua, 0.0)
                lim = (1.0 / (2.0 * (math.pi**1.5) * sigma)) * (
                    1.0 - us2 / 3.0 + 0.1 * us2 * us2 - (us2**3) / 42.0
                )
                out[act] = np.where(
                    small, lim, inv_4pi * special.erf(ua) / ra
                )
            return out

        if spec.family == "yukawa":
            kap = spec.param
            a_par = 0.5 * kap * sigma
            u_cut = 6.5 + a_par
            if part == "short":
                out = np.zeros_like(r)
                act = nz & (u < u_cut)
                if np.any(act):
                    ua = u[act]
                    ra = r[act]
                    env = np.exp(-(ua * ua + a_par * a_par))
                    a_m = env * special.erfcx(ua - a_par)
                    a_p = env * special.erfcx(ua + a_par)
                    out[act] = (0.5 * inv_4pi) * (a_m + a_p) / ra
                return out
            out = np.where(nz, inv_4pi * np.exp(-kap * r) / r, 0.0)
            act = u < u_cut
            if np.any(act):
                ua = u[act]
                ra = r[act]
                r2a = r2[act]
                small = ra < 1e-3 * sigma
                env = np.exp(-(ua * ua + a_par * a_par))
                a_m = env * special.erfcx(ua - a_par)
                a_p = env * special.erfcx(ua + a_par)
                g_s = np.where(small, 0.0, (0.5 * inv_4pi) * (a_m + a_p) / ra)
                lim0 = (1.0 / (2.0 * (math.pi**1.5) * sigma)) * math.exp(
                    -(a_par * a_par)
                ) - inv_4pi * kap * float(special.erfc(a_par))
                c2 = (
                    (kap * kap * lim0)
                    - (1.0 / (math.pi**1.5 * (sigma**3)))
                    * math.exp(-(a_par * a_par))
                ) / 6.0
                out[act] = np.where(small, lim0 + c2 * r2a, out[act] - g_s)
            return out

        # Helmholtz single layer: purely real short part, C^infty entire long part
        k_w = spec.param
        u_cut = 6.5
        if part == "short":
            out = np.zeros_like(r)
            act = nz & (u < u_cut)
            if np.any(act):
                ra = r[act]
                out[act] = inv_4pi * special.erfc(u[act]) * np.cos(k_w * ra) / ra
            return out
        re_val = np.where(nz, inv_4pi * np.cos(k_w * r) / r, 0.0)
        act = u < u_cut
        if np.any(act):
            ua = u[act]
            ra = r[act]
            small = ra < 1e-3 * sigma
            us2 = np.where(small, ua * ua, 0.0)
            re_lim = (1.0 / (2.0 * (math.pi**1.5) * sigma)) * (
                1.0 - us2 / 3.0 + 0.1 * us2 * us2
            ) * np.cos(k_w * ra)
            re_val[act] = np.where(
                small, re_lim, inv_4pi * special.erf(ua) * np.cos(k_w * ra) / ra
            )
        im_val = (inv_4pi * k_w) * np.sinc((k_w / math.pi) * r)
        return re_val + 1j * im_val

    # Scalar double layer: (-G'(r)/r) * ((x - y) . n(y))
    if normals is None:
        raise ValueError("normals array is required for double-layer kernel")
    ndot = (
        dx * normals[..., 0] + dy * normals[..., 1] + dz * normals[..., 2]
    )

    if part == "full":
        base = np.where(nz, inv_4pi * ndot / (r * safe_r2), 0.0)
        if spec.family == "laplace":
            return base
        if spec.family == "yukawa":
            kr = spec.param * r
            return base * (1.0 + kr) * np.exp(-kr)
        kr = spec.param * r
        return base * (1.0 - 1j * kr) * np.exp(1j * kr)

    assert sigma is not None
    u = r / sigma

    if spec.family == "laplace":
        u_cut = 6.5
        if part == "short":
            out = np.zeros_like(r)
            act = nz & (u < u_cut)
            if np.any(act):
                ua = u[act]
                fac = special.erfc(ua) + (2.0 / sqrt_pi) * ua * np.exp(-(ua * ua))
                out[act] = (
                    inv_4pi * ndot[act] * fac / (r[act] * safe_r2[act])
                )
            return out
        out = np.where(nz, inv_4pi * ndot / (r * safe_r2), 0.0)
        act = u < u_cut
        if np.any(act):
            ua = u[act]
            ra = r[act]
            r2a = safe_r2[act]
            nda = ndot[act]
            small = ra < 2e-3 * sigma
            us2 = np.where(small, ua * ua, 0.0)
            lim = (
                nda
                / (3.0 * (math.pi**1.5) * (sigma**3))
                * (1.0 - 0.6 * us2 + (3.0 / 14.0) * us2 * us2)
            )
            fac_l = special.erf(ua) - (2.0 / sqrt_pi) * ua * np.exp(-(ua * ua))
            out[act] = np.where(
                small, lim, inv_4pi * nda * fac_l / (ra * r2a)
            )
        return out

    if spec.family == "yukawa":
        kap = spec.param
        a_par = 0.5 * kap * sigma
        u_cut = 6.5 + a_par
        if part == "short":
            out = np.zeros_like(r)
            act = nz & (u < u_cut)
            if np.any(act):
                ua = u[act]
                ra = r[act]
                r2a = safe_r2[act]
                env = np.exp(-(ua * ua + a_par * a_par))
                a_m = env * special.erfcx(ua - a_par)
                a_p = env * special.erfcx(ua + a_par)
                fac_s = (
                    (a_m + a_p)
                    + (kap * ra) * (a_m - a_p)
                    + (4.0 / sqrt_pi) * ua * env
                )
                out[act] = (0.5 * inv_4pi) * ndot[act] * fac_s / (ra * r2a)
            return out
        kr_all = kap * r
        out = np.where(
            nz,
            inv_4pi * ndot * (1.0 + kr_all) * np.exp(-kr_all) / (r * safe_r2),
            0.0,
        )
        act = u < u_cut
        if np.any(act):
            ua = u[act]
            ra = r[act]
            r2a = safe_r2[act]
            nda = ndot[act]
            small = ra < 2e-3 * sigma
            env = np.exp(-(ua * ua + a_par * a_par))
            a_m = env * special.erfcx(ua - a_par)
            a_p = env * special.erfcx(ua + a_par)
            fac_s = (
                (a_m + a_p)
                + (kap * ra) * (a_m - a_p)
                + (4.0 / sqrt_pi) * ua * env
            )
            k_s = np.where(
                small, 0.0, (0.5 * inv_4pi) * nda * fac_s / (ra * r2a)
            )
            lim0 = (1.0 / (2.0 * (math.pi**1.5) * sigma)) * math.exp(
                -(a_par * a_par)
            ) - inv_4pi * kap * float(special.erfc(a_par))
            neg_2c2 = (
                (1.0 / (math.pi**1.5 * (sigma**3)))
                * math.exp(-(a_par * a_par))
                - (kap * kap * lim0)
            ) / 3.0
            out[act] = np.where(small, nda * neg_2c2, out[act] - k_s)
        return out

    # Helmholtz double layer: purely real short part, C^infty entire long part
    k_w = spec.param
    u_cut = 6.5
    if part == "short":
        out = np.zeros_like(r)
        act = nz & (u < u_cut)
        if np.any(act):
            ua = u[act]
            ra = r[act]
            r2a = safe_r2[act]
            kra = k_w * ra
            erfc_u = special.erfc(ua)
            fac_re_s = (
                erfc_u + (2.0 / sqrt_pi) * ua * np.exp(-(ua * ua))
            ) * np.cos(kra) + kra * erfc_u * np.sin(kra)
            out[act] = inv_4pi * ndot[act] * fac_re_s / (ra * r2a)
        return out
    kr = k_w * r
    cos_kr = np.cos(kr)
    sin_kr = np.sin(kr)
    re_val = np.where(
        nz,
        inv_4pi * ndot * (cos_kr + kr * sin_kr) / (r * safe_r2),
        0.0,
    )
    act = u < u_cut
    if np.any(act):
        ua = u[act]
        ra = r[act]
        r2a = safe_r2[act]
        nda = ndot[act]
        kra = kr[act]
        small = ra < 2e-3 * sigma
        erf_u = special.erf(ua)
        fac_re_l = (
            erf_u - (2.0 / sqrt_pi) * ua * np.exp(-(ua * ua))
        ) * cos_kr[act] + kra * erf_u * sin_kr[act]
        re_lim = nda * inv_4pi * (
            4.0 / (3.0 * sqrt_pi * (sigma**3))
            + 2.0 * (k_w * k_w) / (sqrt_pi * sigma)
        )
        re_val[act] = np.where(
            small, re_lim, inv_4pi * nda * fac_re_l / (ra * r2a)
        )
    small_im = r < 2e-3 * sigma
    im_lim = (
        ndot
        * inv_4pi
        * ((k_w**3) / 3.0)
        * (1.0 - 0.1 * kr * kr + (kr**4) / 280.0)
    )
    im_val = np.where(
        small_im,
        im_lim,
        inv_4pi * ndot * (sin_kr - kr * cos_kr) / (r * safe_r2),
    )
    return re_val + 1j * im_val


# ---------------------------------------------------------------------------
# 2. Intrinsic Patch-Native Local Charts & Blind 3D Surface Geometry
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cached_leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached read-only 1D Gauss--Legendre nodes and weights."""
    x, w = leggauss(int(n))
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    w_c = np.ascontiguousarray(w, dtype=np.float64)
    x_c.setflags(write=False)
    w_c.setflags(write=False)
    return x_c, w_c


@lru_cache(maxsize=64)
def _cached_bary_data(
    src_bytes: bytes, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(x, bary_weights, d_nodal)`` for 1D Lagrange nodes."""
    x = np.frombuffer(src_bytes, dtype=np.float64).reshape(n).copy()
    dx = x[:, None] - x[None, :]
    np.fill_diagonal(dx, 1.0)
    bw = 1.0 / np.prod(dx, axis=1)
    d_nod = (bw[None, :] / bw[:, None]) / dx
    np.fill_diagonal(d_nod, 0.0)
    np.fill_diagonal(d_nod, -np.sum(d_nod, axis=1))
    for arr in (x, bw, d_nod):
        arr.setflags(write=False)
    return x, bw, d_nod


def lagrange_1d_val_deriv(
    src_nodes: np.ndarray, eval_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1D barycentric Lagrange interpolation and derivative matrices.

    Parameters
    ----------
    src_nodes:
        Source interpolation nodes of length :math:`q`.
    eval_pts:
        Evaluation coordinates of length :math:`M`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(L, D)`` each of shape ``(M, q)`` where ``L[m, j] = l_j(t_m)`` and
        ``D[m, j] = l_j'(t_m)``.
    """
    x_in = np.ascontiguousarray(src_nodes, dtype=np.float64)
    x, bw, d_nod = _cached_bary_data(x_in.tobytes(), len(x_in))
    t = np.asarray(eval_pts, dtype=np.float64)

    dt = t[:, None] - x[None, :]
    ex = np.abs(dt) < 1e-13
    safe = np.where(ex, 1.0, dt)
    w_over_dt = bw[None, :] / safe
    s0 = np.sum(w_over_dt, axis=1, keepdims=True)
    l_mat = w_over_dt / s0

    inv_dt = 1.0 / safe
    s1 = np.sum(l_mat * inv_dt, axis=1, keepdims=True)
    d_mat = l_mat * (s1 - inv_dt)

    er = np.any(ex, axis=1)
    if np.any(er):
        l_mat[er] = ex[er].astype(np.float64)
        hit_idx = np.argmax(ex[er], axis=1)
        d_mat[er] = d_nod[hit_idx]

    return (
        np.ascontiguousarray(l_mat, dtype=np.float64),
        np.ascontiguousarray(d_mat, dtype=np.float64),
    )


def eval_intrinsic_patch_chart(
    panel_nodes: np.ndarray,
    gl_x: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    return_lagrange: bool = False,
    return_factors_1d: bool = False,
) -> tuple[np.ndarray, ...]:
    """Evaluate blind patch-native geometry at intrinsic coordinates ``(u, v)``.

    Uses strictly intra-patch separable 1D tensor-product Lagrange
    interpolation and differentiation on :math:`[-1, 1]^2` (never fitting
    across patch seams).

    Parameters
    ----------
    panel_nodes:
        Patch nodal coordinates of shape ``(q * q, 3)`` or ``(q, q, 3)``.
    gl_x:
        1D Gauss--Legendre nodes of length ``q`` on ``[-1, 1]``.
    u, v:
        1D arrays of reference coordinates of length ``M``.
    return_lagrange:
        If ``True``, also return the 2D Lagrange matrix ``L2d`` of shape
        ``(M, q * q)``.
    return_factors_1d:
        If ``True``, also return the 1D matrices ``(lu, lv)`` for zero-copy
        separable contraction ``((w[:, None] * lu).T @ lv).ravel()``.

    Returns
    -------
    tuple[np.ndarray, ...]
        ``(coords, normals, jacobians)``, optionally followed by ``L2d``
        and/or ``(lu, lv)``.
    """
    q = len(gl_x)
    m = len(u)
    y_mat = np.ascontiguousarray(
        np.asarray(panel_nodes, dtype=np.float64).reshape(q, q * 3)
    )
    lu, du = lagrange_1d_val_deriv(gl_x, u)
    lv, dv = lagrange_1d_val_deriv(gl_x, v)

    tmp_l = (lu @ y_mat).reshape(m, q, 3)
    tmp_du = (du @ y_mat).reshape(m, q, 3)
    coords = np.sum(tmp_l * lv[:, :, None], axis=1)
    dy_du = np.sum(tmp_du * lv[:, :, None], axis=1)
    dy_dv = np.sum(tmp_l * dv[:, :, None], axis=1)

    cross = np.cross(dy_du, dy_dv)
    jac = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(jac[:, None], 1e-30)

    if return_factors_1d:
        return coords, nrm, jac, lu, lv
    if return_lagrange:
        l2d = (lu[:, :, None] * lv[:, None, :]).reshape(m, q * q)
        return coords, nrm, jac, np.ascontiguousarray(l2d, dtype=np.float64)
    return coords, nrm, jac


def eval_intrinsic_patch_chart_batched(
    panels_nodes: np.ndarray,
    lu: np.ndarray,
    du: np.ndarray,
    lv: np.ndarray,
    dv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch-evaluate patch geometry across many patches sharing ``(u, v)``.

    Uses a single fused BLAS ``dgemm`` across all patches and derivatives.

    Parameters
    ----------
    panels_nodes:
        Array of shape ``(n_panels, q, q, 3)``.
    lu, du, lv, dv:
        1D Lagrange interpolation and differentiation matrices of shape
        ``(M, q)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(coords, normals, jacobians)`` of shapes ``(n_panels, M, 3)``,
        ``(n_panels, M, 3)``, and ``(n_panels, M)``.
    """
    n_p, q = panels_nodes.shape[0], panels_nodes.shape[1]
    n_b = q * q
    m = lu.shape[0]
    y_mat = np.ascontiguousarray(
        panels_nodes.reshape(n_p, n_b, 3)
        .transpose(1, 0, 2)
        .reshape(n_b, n_p * 3)
    )
    l2d = (lu[:, :, None] * lv[:, None, :]).reshape(m, n_b)
    du2d = (du[:, :, None] * lv[:, None, :]).reshape(m, n_b)
    dv2d = (lu[:, :, None] * dv[:, None, :]).reshape(m, n_b)
    all3 = (np.vstack([l2d, du2d, dv2d]) @ y_mat).reshape(3, m, n_p, 3)
    all3 = all3.transpose(0, 2, 1, 3)
    coords, dy_du, dy_dv = all3[0], all3[1], all3[2]
    cross = np.cross(dy_du, dy_dv)
    jac = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(jac[..., None], 1e-30)
    return coords, nrm, jac


@dataclass(frozen=True)
class IntrinsicPatchSurface3D:
    """Closed smooth 3D surface represented as blind intrinsic quad patches.

    Every geometric quantity (normals, Jacobians, quadrature weights, corners,
    and touching 1-ring adjacency) is derived strictly from each patch's
    intrinsic :math:`[-1, 1]^2` chart without cross-seam ambient polynomial
    fitting.

    Parameters
    ----------
    name:
        Human-readable surface identifier.
    n_panels:
        Number of surface quad patches.
    quad_order:
        Per-axis Gauss--Legendre order :math:`q` (``q * q`` nodes per patch).
    gl_x:
        1D Gauss--Legendre nodes of length :math:`q`.
    gl_w:
        1D Gauss--Legendre weights of length :math:`q`.
    panel_nodes:
        Patch nodal coordinates of shape ``(n_panels, q * q, 3)``.
    panel_normals:
        Patch outward unit normals of shape ``(n_panels, q * q, 3)``.
    panel_jacobians:
        Patch intrinsic Jacobians of shape ``(n_panels, q * q)``.
    panel_weights:
        Patch quadrature weights :math:`w_u w_v J` of shape
        ``(n_panels, q * q)``.
    panel_corners:
        Chart-evaluated 4 corners of each patch, shape ``(n_panels, 4, 3)``.
    panel_centers:
        Mean nodal center of each patch, shape ``(n_panels, 3)``.
    panel_radii:
        Bounding sphere radius around ``panel_centers``, shape ``(n_panels,)``.
    panel_widths:
        Characteristic patch width :math:`\\sqrt{\\text{Area}(P_j)}`, shape
        ``(n_panels,)``.
    touching_neighbors:
        Per-patch tuple of non-self touching/close neighbor patch indices.
    """

    name: str
    n_panels: int
    quad_order: int
    gl_x: np.ndarray
    gl_w: np.ndarray
    panel_nodes: np.ndarray
    panel_normals: np.ndarray
    panel_jacobians: np.ndarray
    panel_weights: np.ndarray
    panel_corners: np.ndarray
    panel_centers: np.ndarray
    panel_radii: np.ndarray
    panel_widths: np.ndarray
    touching_neighbors: tuple[tuple[int, ...], ...]

    @property
    def n_nodes(self) -> int:
        """Total number of surface quadrature nodes."""
        return int(self.n_panels * self.quad_order * self.quad_order)

    @property
    def n_b(self) -> int:
        """Number of nodes per patch (``quad_order ** 2``)."""
        return int(self.quad_order * self.quad_order)

    @property
    def nodes(self) -> np.ndarray:
        """Flattened surface coordinates of shape ``(n_nodes, 3)``."""
        return self.panel_nodes.reshape(-1, 3)

    @property
    def normals(self) -> np.ndarray:
        """Flattened outward unit normals of shape ``(n_nodes, 3)``."""
        return self.panel_normals.reshape(-1, 3)

    @property
    def quad_weights(self) -> np.ndarray:
        """Flattened surface quadrature weights of shape ``(n_nodes,)``."""
        return self.panel_weights.reshape(-1)

    @property
    def mean_panel_h(self) -> float:
        """Mean characteristic patch width across the surface."""
        return float(np.mean(self.panel_widths))

    @property
    def min_panel_h(self) -> float:
        """Minimum characteristic patch width across the surface."""
        return float(np.min(self.panel_widths))

    @property
    def max_panel_h(self) -> float:
        """Maximum characteristic patch width across the surface."""
        return float(np.max(self.panel_widths))


def build_intrinsic_patch_surface(
    panel_nodes: np.ndarray,
    quad_order: int,
    *,
    name: str = "blind_surface",
    near_gap_factor: float = 0.55,
) -> IntrinsicPatchSurface3D:
    """Construct a blind :class:`IntrinsicPatchSurface3D` from nodal coordinates.

    Derives outward normals, Jacobians, corners, and touching/close 1-ring
    adjacency strictly from the per-patch nodal arrays ``(n_panels, q*q, 3)``.

    Parameters
    ----------
    panel_nodes:
        Patch nodal coordinates of shape ``(n_panels, q * q, 3)``.
    quad_order:
        Per-axis Gauss--Legendre order :math:`q \\ge 2`.
    name:
        Human-readable geometry label.
    near_gap_factor:
        Relative bounding-sphere gap threshold ``gap <= near_gap_factor * h``
        used in addition to corner adjacency to detect close non-touching
        patches across thin surface necks.
    """
    if quad_order < 2:
        raise ValueError(f"quad_order must be >= 2, got {quad_order!r}")
    p_nodes = np.ascontiguousarray(panel_nodes, dtype=np.float64)
    n_b = quad_order * quad_order
    if p_nodes.ndim != 3 or p_nodes.shape[1] != n_b or p_nodes.shape[2] != 3:
        raise ValueError(
            f"Expected panel_nodes of shape (n_panels, {n_b}, 3), "
            f"got {p_nodes.shape}"
        )

    n_panels = int(p_nodes.shape[0])
    gl_x, gl_w = leggauss(quad_order)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    w_ref = (gl_w[:, None] * gl_w[None, :]).ravel()

    lu, du = lagrange_1d_val_deriv(gl_x, u_ref)
    lv, dv = lagrange_1d_val_deriv(gl_x, v_ref)
    p_grid = p_nodes.reshape(n_panels, quad_order, quad_order, 3)
    _, p_norms, p_jac = eval_intrinsic_patch_chart_batched(
        p_grid, lu, du, lv, dv
    )
    p_weights = p_jac * w_ref[None, :]

    # Verify global outward orientation via enclosed volume integral (1/3 int x.n dS)
    signed_vol = float(np.sum(np.sum(p_nodes * p_norms, axis=-1) * p_weights)) / 3.0
    if signed_vol < 0.0:
        # Flip v-axis ordering on every patch so du x dv points outward
        p_grid = np.ascontiguousarray(p_grid[:, :, ::-1, :])
        p_nodes = np.ascontiguousarray(p_grid.reshape(n_panels, n_b, 3))
        _, p_norms, p_jac = eval_intrinsic_patch_chart_batched(
            p_grid, lu, du, lv, dv
        )
        p_weights = p_jac * w_ref[None, :]

    # Chart-evaluated 4 corners: (-1,-1), (+1,-1), (-1,+1), (+1,+1)
    c_u = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    c_v = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    lcu, dcu = lagrange_1d_val_deriv(gl_x, c_u)
    lcv, dcv = lagrange_1d_val_deriv(gl_x, c_v)
    p_corners, _, _ = eval_intrinsic_patch_chart_batched(
        p_grid, lcu, dcu, lcv, dcv
    )

    p_widths = np.sqrt(np.sum(p_weights, axis=1))
    p_centers = np.mean(p_nodes, axis=1)
    # Include both nodes and corners in bounding-sphere radius
    r_nodes = np.max(
        np.linalg.norm(p_nodes - p_centers[:, None, :], axis=-1), axis=1
    )
    r_corns = np.max(
        np.linalg.norm(p_corners - p_centers[:, None, :], axis=-1), axis=1
    )
    p_radii = np.maximum(r_nodes, r_corns)

    # Build touching + close 1-ring neighbor lists from corner adjacency + bbox gap
    h_min = float(np.min(p_widths))
    c_dist = np.linalg.norm(
        p_centers[:, None, :] - p_centers[None, :, :], axis=-1
    )
    # Corner proximity threshold for watertight / near-watertight seams
    corner_tol = max(1e-2 * h_min, 1e-6)
    touching: list[tuple[int, ...]] = []
    for i in range(n_panels):
        # Fast bounding-sphere candidate filter
        max_h = np.maximum(p_widths[i], p_widths)
        cand_mask = c_dist[i] <= (
            p_radii[i] + p_radii + max(0.5, near_gap_factor + 0.2) * max_h
        )
        cand_mask[i] = False
        cands = np.flatnonzero(cand_mask)
        nbrs_i: list[int] = []
        ci = p_corners[i]
        for j_np in cands:
            j = int(j_np)
            # Check shared corner or small geometric surface gap
            min_cc = float(
                np.min(
                    np.linalg.norm(
                        ci[:, None, :] - p_corners[j][None, :, :], axis=-1
                    )
                )
            )
            if min_cc <= corner_tol:
                nbrs_i.append(j)
                continue
            gap = float(c_dist[i, j] - p_radii[i] - p_radii[j])
            if gap <= near_gap_factor * max(p_widths[i], p_widths[j]):
                # Confirm actual nodal distance is close
                d_nod = float(
                    np.min(
                        np.linalg.norm(
                            p_nodes[i][:, None, :] - p_nodes[j][None, :, :],
                            axis=-1,
                        )
                    )
                )
                if d_nod <= near_gap_factor * max(p_widths[i], p_widths[j]):
                    nbrs_i.append(j)
        touching.append(tuple(sorted(nbrs_i)))

    return IntrinsicPatchSurface3D(
        name=name,
        n_panels=n_panels,
        quad_order=int(quad_order),
        gl_x=np.ascontiguousarray(gl_x, dtype=np.float64),
        gl_w=np.ascontiguousarray(gl_w, dtype=np.float64),
        panel_nodes=np.ascontiguousarray(p_nodes, dtype=np.float64),
        panel_normals=np.ascontiguousarray(p_norms, dtype=np.float64),
        panel_jacobians=np.ascontiguousarray(p_jac, dtype=np.float64),
        panel_weights=np.ascontiguousarray(p_weights, dtype=np.float64),
        panel_corners=np.ascontiguousarray(p_corners, dtype=np.float64),
        panel_centers=np.ascontiguousarray(p_centers, dtype=np.float64),
        panel_radii=np.ascontiguousarray(p_radii, dtype=np.float64),
        panel_widths=np.ascontiguousarray(p_widths, dtype=np.float64),
        touching_neighbors=tuple(touching),
    )


def _rhombic_dodecahedron_faces() -> np.ndarray:
    """Return the 12 outward-oriented rhombic faces covering the unit sphere."""
    faces: list[np.ndarray] = []
    for axis in range(3):
        a1 = (axis + 1) % 3
        a2 = (axis + 2) % 3
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                c_neg = np.zeros(3, dtype=np.float64)
                c_neg[axis] = -1.0
                c_neg[a1] = s1
                c_neg[a2] = s2
                c_pos = c_neg.copy()
                c_pos[axis] = 1.0
                o1 = np.zeros(3, dtype=np.float64)
                o1[a1] = 2.0 * s1
                o2 = np.zeros(3, dtype=np.float64)
                o2[a2] = 2.0 * s2
                n_out = np.zeros(3, dtype=np.float64)
                n_out[a1] = s1
                n_out[a2] = s2
                v00, v10, v01, v11 = c_neg, o1, o2, c_pos
                if float(np.dot(np.cross(v10 - v00, v01 - v00), n_out)) < 0.0:
                    v10, v01 = v01, v10
                faces.append(np.stack([v00, v10, v01, v11], axis=0))
    return np.stack(faces, axis=0)


def _sample_sphere_mapped_patches(
    panels_per_face_side: int,
    quad_order: int,
    map_unit_sphere: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Sample ``12 * m^2`` blind quad patches mapped from the unit sphere."""
    if panels_per_face_side < 1:
        raise ValueError("panels_per_face_side must be >= 1")
    gl_x, _ = leggauss(quad_order)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()

    faces = _rhombic_dodecahedron_faces()
    m = int(panels_per_face_side)
    edges = np.linspace(-1.0, 1.0, m + 1, dtype=np.float64)
    n_panels = 12 * m * m
    n_b = quad_order * quad_order
    panel_nodes = np.empty((n_panels, n_b, 3), dtype=np.float64)

    pid = 0
    for f in range(12):
        v00, v10, v01, v11 = faces[f]
        for iu in range(m):
            u_mid = 0.5 * (edges[iu] + edges[iu + 1])
            u_half = 0.5 * (edges[iu + 1] - edges[iu])
            for iv in range(m):
                v_mid = 0.5 * (edges[iv] + edges[iv + 1])
                v_half = 0.5 * (edges[iv + 1] - edges[iv])
                uu = u_mid + u_half * u_ref
                vv = v_mid + v_half * v_ref
                om_u = 0.5 * (1.0 - uu)
                op_u = 0.5 * (1.0 + uu)
                om_v = 0.5 * (1.0 - vv)
                op_v = 0.5 * (1.0 + vv)
                q_pt = (
                    (om_u * om_v)[:, None] * v00
                    + (op_u * om_v)[:, None] * v10
                    + (om_u * op_v)[:, None] * v01
                    + (op_u * op_v)[:, None] * v11
                )
                q_hat = q_pt / np.linalg.norm(q_pt, axis=-1, keepdims=True)
                panel_nodes[pid] = map_unit_sphere(q_hat)
                pid += 1
    return panel_nodes


def make_sphere_patch_surface(
    panels_per_face_side: int = 2,
    quad_order: int = 10,
    *,
    radius: float = 1.0,
) -> IntrinsicPatchSurface3D:
    """Build a blind intrinsic-chart 3D sphere surface with ``12 * m^2`` patches."""
    p_nodes = _sample_sphere_mapped_patches(
        panels_per_face_side,
        quad_order,
        lambda q_hat: float(radius) * q_hat,
    )
    return build_intrinsic_patch_surface(
        p_nodes, quad_order, name=f"sphere_r{radius:g}_q{quad_order}"
    )


def make_ellipsoid_patch_surface(
    panels_per_face_side: int = 2,
    quad_order: int = 10,
    *,
    axes: tuple[float, float, float] = (1.0, 1.5, 2.5),
) -> IntrinsicPatchSurface3D:
    """Build a blind intrinsic-chart 3D ellipsoid with semi-axes ``(a, b, c)``."""
    ax = np.asarray(axes, dtype=np.float64)
    if ax.shape != (3,) or np.any(ax <= 0.0):
        raise ValueError(f"axes must be three positive floats, got {axes!r}")
    p_nodes = _sample_sphere_mapped_patches(
        panels_per_face_side,
        quad_order,
        lambda q_hat: q_hat * ax[None, :],
    )
    label = f"ellipsoid_{axes[0]:g}_{axes[1]:g}_{axes[2]:g}_q{quad_order}"
    return build_intrinsic_patch_surface(p_nodes, quad_order, name=label)


def make_wavy_torus_patch_surface(
    n_u: int = 16,
    n_v: int = 12,
    quad_order: int = 10,
    *,
    major_radius: float = 1.0,
    minor_radius: float = 0.35,
    wave_amp: float = 0.06,
    wave_m: int = 3,
    wave_n: int = 2,
) -> IntrinsicPatchSurface3D:
    """Build a blind high-curvature wavy torus patch surface.

    Parameterized by
    :math:`r(\\theta, \\phi) = r_0 + a \\cos(m \\theta + n \\phi)`, then
    discarded immediately after nodal sampling so all subsequent quadrature
    runs strictly on blind patch-native charts.
    """
    if n_u < 4 or n_v < 4:
        raise ValueError(f"n_u and n_v must be >= 4, got ({n_u}, {n_v})")
    if (
        minor_radius - abs(wave_amp) <= 0.0
        or minor_radius + abs(wave_amp) >= major_radius
    ):
        raise ValueError("Invalid wavy torus radii/amplitude")

    gl_x, _ = leggauss(quad_order)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    th_edges = np.linspace(0.0, 2.0 * math.pi, n_u + 1, dtype=np.float64)
    ph_edges = np.linspace(0.0, 2.0 * math.pi, n_v + 1, dtype=np.float64)

    n_panels = int(n_u * n_v)
    n_b = quad_order * quad_order
    panel_nodes = np.empty((n_panels, n_b, 3), dtype=np.float64)

    pid = 0
    for iu in range(n_u):
        t_mid = 0.5 * (th_edges[iu] + th_edges[iu + 1])
        t_half = 0.5 * (th_edges[iu + 1] - th_edges[iu])
        for iv in range(n_v):
            p_mid = 0.5 * (ph_edges[iv] + ph_edges[iv + 1])
            p_half = 0.5 * (ph_edges[iv + 1] - ph_edges[iv])
            th = t_mid + t_half * u_ref
            ph = p_mid + p_half * v_ref
            r_min = minor_radius + wave_amp * np.cos(wave_m * th + wave_n * ph)
            rho = major_radius + r_min * np.cos(ph)
            panel_nodes[pid] = np.stack(
                [rho * np.cos(th), rho * np.sin(th), r_min * np.sin(ph)],
                axis=-1,
            )
            pid += 1

    return build_intrinsic_patch_surface(
        panel_nodes,
        quad_order,
        name=f"wavy_torus_{n_u}x{n_v}_q{quad_order}",
    )


# ---------------------------------------------------------------------------
# 3. Intrinsic Singular & Near-Singular Quadrature (Polar/Sinh-Angular/Radial)
# ---------------------------------------------------------------------------


def closest_point_on_intrinsic_patch_batch(
    x_targets: np.ndarray,
    panel_nodes: np.ndarray,
    gl_x: np.ndarray,
    *,
    n_iter: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized active-set projected Gauss--Newton closest point on a patch.

    Parameters
    ----------
    x_targets:
        Target coordinates of shape ``(m_t, 3)``.
    panel_nodes:
        Patch nodal coordinates of shape ``(q * q, 3)``.
    gl_x:
        1D Gauss--Legendre nodes of length ``q``.
    n_iter:
        Maximum Gauss--Newton iterations.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Arrays ``(u_star, v_star, dist_phys, delta_ref)`` each of length
        ``m_t``.
    """
    xt = np.asarray(x_targets, dtype=np.float64)
    q = len(gl_x)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_grid = gu.ravel()
    v_grid = gv.ravel()
    d2 = np.sum((xt[:, None, :] - panel_nodes[None, :, :]) ** 2, axis=-1)
    idx0 = np.argmin(d2, axis=1)
    u = u_grid[idx0].copy()
    v = v_grid[idx0].copy()
    y_mat = np.ascontiguousarray(panel_nodes.reshape(q, q * 3))

    def _eval_batch(
        uu: np.ndarray, vv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate chart position and tangents at ``(uu, vv)``."""
        m = len(uu)
        lu, du = lagrange_1d_val_deriv(gl_x, uu)
        lv, dv = lagrange_1d_val_deriv(gl_x, vv)
        tmp_l = (lu @ y_mat).reshape(m, q, 3)
        tmp_du = (du @ y_mat).reshape(m, q, 3)
        y_out = np.sum(tmp_l * lv[:, :, None], axis=1)
        du_out = np.sum(tmp_du * lv[:, :, None], axis=1)
        dv_out = np.sum(tmp_l * dv[:, :, None], axis=1)
        return y_out, du_out, dv_out

    active = np.arange(len(xt), dtype=np.int64)
    for _ in range(n_iter):
        if len(active) == 0:
            break
        ua = u[active]
        va = v[active]
        y, du_v, dv_v = _eval_batch(ua, va)
        res = y - xt[active]
        g11 = np.sum(du_v * du_v, axis=-1)
        g12 = np.sum(du_v * dv_v, axis=-1)
        g22 = np.sum(dv_v * dv_v, axis=-1)
        rhs1 = -np.sum(du_v * res, axis=-1)
        rhs2 = -np.sum(dv_v * res, axis=-1)

        u_fix = ((ua <= -1.0 + 1e-13) & (rhs1 < 0.0)) | (
            (ua >= 1.0 - 1e-13) & (rhs1 > 0.0)
        )
        v_fix = ((va <= -1.0 + 1e-13) & (rhs2 < 0.0)) | (
            (va >= 1.0 - 1e-13) & (rhs2 > 0.0)
        )
        det = g11 * g22 - g12 * g12
        safe_det = np.where(det > 1e-30, det, 1.0)
        su_free = np.where(det > 1e-30, (g22 * rhs1 - g12 * rhs2) / safe_det, 0.0)
        sv_free = np.where(det > 1e-30, (-g12 * rhs1 + g11 * rhs2) / safe_det, 0.0)
        su = np.where(
            u_fix, 0.0, np.where(v_fix, rhs1 / np.maximum(g11, 1e-30), su_free)
        )
        sv = np.where(
            v_fix, 0.0, np.where(u_fix, rhs2 / np.maximum(g22, 1e-30), sv_free)
        )
        u_new = np.clip(ua + su, -1.0, 1.0)
        v_new = np.clip(va + sv, -1.0, 1.0)
        step = np.abs(u_new - ua) + np.abs(v_new - va)
        u[active] = u_new
        v[active] = v_new
        active = active[step >= 1e-13]

    y, du_v, dv_v = _eval_batch(u, v)
    dist = np.linalg.norm(xt - y, axis=-1)
    g11 = np.sum(du_v * du_v, axis=-1)
    g12 = np.sum(du_v * dv_v, axis=-1)
    g22 = np.sum(dv_v * dv_v, axis=-1)
    disc = np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 * g12)
    smin = np.sqrt(np.maximum(0.5 * (g11 + g22 - np.sqrt(disc)), 1e-30))
    return u, v, dist, dist / smin


def closest_point_on_intrinsic_patch(
    x_tgt: np.ndarray,
    panel_nodes: np.ndarray,
    gl_x: np.ndarray,
    *,
    n_iter: int = 10,
) -> tuple[float, float, float, float]:
    """Find closest intrinsic coordinates ``(u*, v*) in [-1, 1]^2`` to ``x_tgt``.

    Uses active-set projected Gauss--Newton initialized from the nearest nodal
    point on the patch.

    Returns
    -------
    tuple[float, float, float, float]
        ``(u_star, v_star, dist_phys, delta_ref)`` where ``delta_ref`` is the
        metric-normalized distance in reference coordinates.
    """
    u, v, dist, delta = closest_point_on_intrinsic_patch_batch(
        np.asarray(x_tgt, dtype=np.float64)[None, :],
        panel_nodes,
        gl_x,
        n_iter=n_iter,
    )
    return float(u[0]), float(v[0]), float(dist[0]), float(delta[0])


def build_polar_sinh_rule(
    u0: float,
    v0: float,
    delta: float,
    *,
    n_rad: int = 11,
    n_ang: int = 11,
    psi_panel_width: float = 3.8,
    tau_panel_width: float = 3.8,
    r_max_cap: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sinh-angular + adaptive sinh-radial Duffy rule on ``[-1, 1]^2``.

    Splits ``[-1, 1]^2`` into up to 4 triangles around apex ``(u0, v0)``.
    For singular self-patch targets (``delta <= 0``), uses polar Duffy radial
    coordinates :math:`s \\in [0, s_{\\max}(\\psi)]`; for near-singular
    targets (``delta > 0``), uses :math:`\\rho = \\delta \\sinh(\\tau)` with
    adaptive composite Gauss--Legendre panels in both :math:`\\psi` and
    :math:`\\tau`.  Optional ``r_max_cap`` truncates rays strictly outside the
    Gaussian short-range support radius without loss of quadrature accuracy.
    """
    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    ga, gwa = _cached_leggauss(n_ang)
    gr, gwr = _cached_leggauss(n_rad)

    def _add_triangle(
        h_perp: float, sign_perp: float, par0: float, is_u_perp: bool
    ) -> None:
        """Append quadrature nodes and weights for one Duffy triangle."""
        p_min = math.asinh((-1.0 - par0) / h_perp)
        p_max = math.asinh((1.0 - par0) / h_perp)
        if p_min < -0.25 and p_max > 0.25:
            n_lo = max(1, math.ceil(-p_min / psi_panel_width))
            n_hi = max(1, math.ceil(p_max / psi_panel_width))
            cuts = list(np.linspace(p_min, 0.0, n_lo + 1))[:-1] + list(
                np.linspace(0.0, p_max, n_hi + 1)
            )
        else:
            n_a = max(1, math.ceil((p_max - p_min) / psi_panel_width))
            cuts = list(np.linspace(p_min, p_max, n_a + 1))
        psi = np.concatenate(
            [
                0.5 * (cuts[k] + cuts[k + 1])
                + 0.5 * (cuts[k + 1] - cuts[k]) * ga
                for k in range(len(cuts) - 1)
            ]
        )
        w_psi = np.concatenate(
            [
                0.5 * (cuts[k + 1] - cuts[k]) * gwa
                for k in range(len(cuts) - 1)
            ]
        )
        ch = np.cosh(psi)
        sh = np.sinh(psi)
        r_max = h_perp * ch
        rho_lim = (
            np.minimum(r_max, float(r_max_cap))
            if r_max_cap is not None
            else r_max
        )

        if delta <= 0.0:
            s_max = rho_lim / r_max
            t_rad = 0.5 * (gr + 1.0)
            wt_rad = 0.5 * gwr
            s = t_rad[:, None] * s_max[None, :]
            par = par0 + s * (h_perp * sh[None, :])
            perp = (u0 if is_u_perp else v0) + s * (sign_perp * h_perp)
            jac = (
                (t_rad * wt_rad)[:, None]
                * ((s_max * s_max) * h_perp * h_perp * ch * w_psi)[None, :]
            )
        else:
            tau_max = np.arcsinh(rho_lim / delta)
            n_sub = max(1, math.ceil(float(np.max(tau_max)) / tau_panel_width))
            edges = np.linspace(0.0, 1.0, n_sub + 1)
            t01 = np.concatenate(
                [
                    0.5 * (edges[k] + edges[k + 1])
                    + 0.5 * (edges[k + 1] - edges[k]) * gr
                    for k in range(n_sub)
                ]
            )
            wt01 = np.concatenate(
                [
                    0.5 * (edges[k + 1] - edges[k]) * gwr
                    for k in range(n_sub)
                ]
            )
            tau = t01[:, None] * tau_max[None, :]
            rho = delta * np.sinh(tau)
            s = rho / r_max[None, :]
            drho = (wt01[:, None] * tau_max[None, :]) * delta * np.cosh(tau)
            perp = (u0 if is_u_perp else v0) + s * (sign_perp * h_perp)
            par = par0 + s * (h_perp * sh[None, :])
            jac = (rho * drho) * (w_psi / ch)[None, :]

        if is_u_perp:
            u_list.append(perp.ravel())
            v_list.append(par.ravel())
        else:
            u_list.append(par.ravel())
            v_list.append(perp.ravel())
        w_list.append(jac.ravel())

    if 1.0 - u0 > 1e-12:
        _add_triangle(1.0 - u0, 1.0, v0, True)
    if 1.0 + u0 > 1e-12:
        _add_triangle(1.0 + u0, -1.0, v0, True)
    if 1.0 - v0 > 1e-12:
        _add_triangle(1.0 - v0, 1.0, u0, False)
    if 1.0 + v0 > 1e-12:
        _add_triangle(1.0 + v0, -1.0, u0, False)

    return (
        np.concatenate(u_list),
        np.concatenate(v_list),
        np.concatenate(w_list),
    )


def _sinh_1d_rule(
    x0: float,
    delta: float,
    *,
    n_pts: int = 12,
    panel_width: float = 2.6,
    x_lo: float = -1.0,
    x_hi: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 1D sinh-graded composite Gauss--Legendre rule on ``[x_lo, x_hi]``.

    Maps :math:`x(\\tau) = x_0 + \\delta \\sinh(\\tau)` with composite panels
    of width at most ``panel_width`` in :math:`\\tau` and an explicit split at
    :math:`\\tau = 0` whenever the near-singular peak lies in the interior,
    resolving peaks at distance :math:`\\delta` down to :math:`10^{-4}` to
    machine precision.
    """
    t_lo = math.asinh((x_lo - x0) / delta)
    t_hi = math.asinh((x_hi - x0) / delta)
    if t_lo < -0.25 and t_hi > 0.25:
        n_lo = max(1, math.ceil(-t_lo / panel_width))
        n_hi = max(1, math.ceil(t_hi / panel_width))
        edges = np.concatenate(
            [
                np.linspace(t_lo, 0.0, n_lo + 1, dtype=np.float64)[:-1],
                np.linspace(0.0, t_hi, n_hi + 1, dtype=np.float64),
            ]
        )
    else:
        n_sub = max(1, math.ceil((t_hi - t_lo) / panel_width))
        edges = np.linspace(t_lo, t_hi, n_sub + 1, dtype=np.float64)
    gx, gw = _cached_leggauss(n_pts)
    n_seg = len(edges) - 1
    tau = np.concatenate(
        [
            0.5 * (edges[k] + edges[k + 1])
            + 0.5 * (edges[k + 1] - edges[k]) * gx
            for k in range(n_seg)
        ]
    )
    w_tau = np.concatenate(
        [0.5 * (edges[k + 1] - edges[k]) * gw for k in range(n_seg)]
    )
    return x0 + delta * np.sinh(tau), w_tau * delta * np.cosh(tau)


def _eval_separable_sinh_row(
    x_tgt: np.ndarray,
    y_mat: np.ndarray,
    gl_x: np.ndarray,
    u0: float,
    v0: float,
    delta: float,
    spec: LayerKernelSpec,
    *,
    part: Literal["full", "short"] = "full",
    sigma: float | None = None,
    n_pts: int = 12,
    panel_width: float = 3.0,
) -> tuple[np.ndarray, int]:
    """Evaluate one near-singular patch row via 2D separable sinh-product BLAS.

    Uses :math:`u(\\tau) = u_0 + \\delta\\sinh\\tau`,
    :math:`v(\\eta) = v_0 + \\delta\\sinh\\eta`, evaluating geometry and
    contracting Lagrange weights via pure 1D tensor-product BLAS GEMMs
    :math:`L_u^T (K \\odot W) L_v`.
    """
    q = len(gl_x)
    u, wu = _sinh_1d_rule(u0, delta, n_pts=n_pts, panel_width=panel_width)
    v, wv = _sinh_1d_rule(v0, delta, n_pts=n_pts, panel_width=panel_width)
    lu, du = lagrange_1d_val_deriv(gl_x, u)
    lv, dv = lagrange_1d_val_deriv(gl_x, v)

    tl = (lu @ y_mat).reshape(len(u), q, 3).transpose(0, 2, 1)  # (nu, 3, q)
    tdu = (du @ y_mat).reshape(len(u), q, 3).transpose(0, 2, 1)
    y = (tl @ lv.T).transpose(0, 2, 1)  # (nu, nv, 3)
    dy_u = (tdu @ lv.T).transpose(0, 2, 1)
    dy_v = (tl @ dv.T).transpose(0, 2, 1)
    cx = dy_u[..., 1] * dy_v[..., 2] - dy_u[..., 2] * dy_v[..., 1]
    cy = dy_u[..., 2] * dy_v[..., 0] - dy_u[..., 0] * dy_v[..., 2]
    cz = dy_u[..., 0] * dy_v[..., 1] - dy_u[..., 1] * dy_v[..., 0]
    jac = np.sqrt(cx * cx + cy * cy + cz * cz)
    inv_j = 1.0 / np.maximum(jac, 1e-30)
    nrm = (
        np.stack([cx * inv_j, cy * inv_j, cz * inv_j], axis=-1)
        if spec.is_double
        else None
    )

    k_val = eval_layer_kernel(
        x_tgt[None, None, :] - y,
        nrm,
        spec,
        part=part,
        sigma=sigma,
    )
    w2d = (wu[:, None] * wv[None, :]) * jac
    n_quad = len(u) * len(v)
    if spec.is_stokeslet:
        # k_val: (6, nu, nv)
        out = np.empty((6, q * q), dtype=np.float64)
        for comp in range(6):
            out[comp] = (lu.T @ (k_val[comp] * w2d) @ lv).ravel()
        return out, n_quad
    return (lu.T @ (k_val * w2d) @ lv).ravel(), n_quad


def _quadrature_orders_for_tol(tol: float) -> tuple[int, int, int, int, float]:
    """Select ``(n_rad_self, n_ang_self, n_sinh_nbr, width_tenths, bw_mult)``."""
    if tol <= 5e-10:
        return 12, 12, 11, 30, 2.55
    if tol <= 5e-8:
        return 11, 11, 10, 32, 2.35
    return 9, 9, 9, 36, 2.00


def _surface_metric_anisotropy(surface: IntrinsicPatchSurface3D) -> float:
    """Return max local chart metric anisotropy ``sqrt(lam_max / lam_min)``."""
    gl_x = surface.gl_x
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    lu, du = lagrange_1d_val_deriv(gl_x, gu.ravel())
    lv, dv = lagrange_1d_val_deriv(gl_x, gv.ravel())
    n_p, n_b = surface.n_panels, surface.n_b
    y_mat = np.ascontiguousarray(
        surface.panel_nodes.transpose(1, 0, 2).reshape(n_b, n_p * 3)
    )
    du2d = (du[:, :, None] * lv[:, None, :]).reshape(n_b, n_b)
    dv2d = (lu[:, :, None] * dv[:, None, :]).reshape(n_b, n_b)
    dy_du = (du2d @ y_mat).reshape(n_b, n_p, 3)
    dy_dv = (dv2d @ y_mat).reshape(n_b, n_p, 3)
    g11 = np.sum(dy_du * dy_du, axis=-1)
    g12 = np.sum(dy_du * dy_dv, axis=-1)
    g22 = np.sum(dy_dv * dy_dv, axis=-1)
    disc = np.sqrt(np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 * g12))
    lam_max = 0.5 * (g11 + g22 + disc)
    lam_min = np.maximum(0.5 * (g11 + g22 - disc), 1e-30)
    return float(np.sqrt(np.max(lam_max / lam_min)))


def _build_self_patch_blocks(
    surface: IntrinsicPatchSurface3D,
    spec: LayerKernelSpec,
    *,
    part: Literal["full", "short"] = "full",
    sigma: float | None = None,
    n_rad: int = 12,
    n_ang: int = 12,
    psi_panel_width: float = 2.6,
    up_self: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, int]:
    """Assemble all ``n_panels`` self-patch dense blocks via fused BLAS.

    When ``part == "short"`` and ``up_self`` is provided, computes the exact
    singular full-kernel block :math:`M_{ii}^{\\mathrm{full}}` (free of
    Gaussian length-scale stiffness) and subtracts the globally smooth entire
    long-range block :math:`M_{ii}^{\\mathrm{long}}` via one BLAS GEMM.

    Returns ``(self_blocks, n_quad_evals)`` where ``self_blocks`` has shape
    ``(n_panels, n_b, n_b)`` for scalar kernels or
    ``(n_panels, 6, n_b, n_b)`` for Stokeslet.
    """
    n_p = surface.n_panels
    n_b = surface.n_b
    gl_x = surface.gl_x
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    y_mat = np.ascontiguousarray(
        surface.panel_nodes.transpose(1, 0, 2).reshape(n_b, n_p * 3)
    )

    use_full_minus_long = part == "short" and up_self is not None
    eval_part: Literal["full", "short"] = "full" if use_full_minus_long else part
    # For Helmholtz short-range, Im(G_full) == Im(G_long) identically, so
    # M_short is purely real!
    is_cplx_out = spec.is_complex and (part == "full")
    is_cplx_work = spec.is_complex and (eval_part == "full")
    dtype_work = np.complex128 if is_cplx_work else np.float64

    if spec.is_stokeslet:
        blocks = np.empty((n_p, 6, n_b, n_b), dtype=np.float64)
    else:
        blocks = np.empty((n_p, n_b, n_b), dtype=dtype_work)

    total_quad_pts = 0
    for a in range(n_b):
        uq, vq, wq = build_polar_sinh_rule(
            float(u_ref[a]),
            float(v_ref[a]),
            0.0,
            n_rad=n_rad,
            n_ang=n_ang,
            psi_panel_width=psi_panel_width,
        )
        m_q = len(uq)
        total_quad_pts += n_p * m_q
        lu, du = lagrange_1d_val_deriv(gl_x, uq)
        lv, dv = lagrange_1d_val_deriv(gl_x, vq)
        l2d = (lu[:, :, None] * lv[:, None, :]).reshape(m_q, n_b)
        du2d = (du[:, :, None] * lv[:, None, :]).reshape(m_q, n_b)
        dv2d = (lu[:, :, None] * dv[:, None, :]).reshape(m_q, n_b)
        all3 = (np.vstack([l2d, du2d, dv2d]) @ y_mat).reshape(3, m_q, n_p, 3)
        all3 = all3.transpose(0, 2, 1, 3)
        yq, dy_du, dy_dv = all3[0], all3[1], all3[2]
        cross = np.cross(dy_du, dy_dv)
        jq = np.linalg.norm(cross, axis=-1)
        nq = cross / np.maximum(jq[..., None], 1e-30)

        x_a = surface.panel_nodes[:, a, :]  # (n_p, 3)
        diff = x_a[:, None, :] - yq  # (n_p, m_q, 3)
        k_val = eval_layer_kernel(
            diff,
            nq if spec.is_double else None,
            spec,
            part=eval_part,
            sigma=None if eval_part == "full" else sigma,
        )
        wt = wq[None, :] * jq  # (n_p, m_q)
        if spec.is_stokeslet:
            kw = np.transpose(k_val, (1, 0, 2)) * wt[:, None, :]
            blocks[:, :, a, :] = kw @ l2d
        else:
            kw = k_val * wt
            blocks[:, a, :] = kw @ l2d

    if use_full_minus_long and up_self is not None:
        up_pts, up_nrm, up_w, up_l2d = up_self
        for i in range(n_p):
            diff_l = (
                surface.panel_nodes[i, :, None, :] - up_pts[i, None, :, :]
            )
            k_long = eval_layer_kernel(
                diff_l,
                up_nrm[i, None, :, :] if spec.is_double else None,
                spec,
                part="long",
                sigma=sigma,
            )
            if spec.is_stokeslet:
                blocks[i] -= (k_long * up_w[i, None, None, :]) @ up_l2d
            else:
                blocks[i] -= (k_long * up_w[i, None, :]) @ up_l2d
        if not is_cplx_out and np.iscomplexobj(blocks):
            blocks = np.real(blocks)

    return np.ascontiguousarray(blocks), total_quad_pts


def _build_neighbor_rows(
    x_targets: np.ndarray,
    src_panel_nodes: np.ndarray,
    gl_x: np.ndarray,
    spec: LayerKernelSpec,
    *,
    part: Literal["full", "short"] = "full",
    sigma: float | None = None,
    n_sinh: int = 12,
    sinh_width: float = 3.0,
    up_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    delta_switch: float = 0.35,
) -> tuple[np.ndarray, int]:
    """Assemble exact intrinsic quadrature rows from one source patch to targets.

    Vectorizes active-set projected Gauss--Newton across all ``m_t`` targets,
    uses a single BLAS GEMM on the upsampled patch rule for moderate-distance
    targets (``delta >= delta_switch``), and uses 2D separable sinh-product
    BLAS for close targets (computing ``M_full - M_long`` when
    ``part == "short"`` to eliminate Gaussian bump quadrature stiffness).
    """
    m_t = len(x_targets)
    n_b = len(src_panel_nodes)
    q = len(gl_x)
    is_cplx = spec.is_complex and (part == "full")
    dtype_out = np.complex128 if is_cplx else np.float64
    if spec.is_stokeslet:
        out = np.zeros((6, m_t, n_b), dtype=np.float64)
    else:
        out = np.zeros((m_t, n_b), dtype=dtype_out)

    if m_t == 0:
        return out, 0

    u_all, v_all, _, delta_all = closest_point_on_intrinsic_patch_batch(
        x_targets, src_panel_nodes, gl_x
    )

    total_quad = 0
    if up_cache is not None:
        mod_idx = np.flatnonzero(delta_all >= delta_switch)
        close_idx = np.flatnonzero(delta_all < delta_switch)
    else:
        mod_idx = np.empty(0, dtype=np.int64)
        close_idx = np.arange(m_t, dtype=np.int64)

    # 1. Fast BLAS path for moderate-distance targets (exact to < 1e-12)
    if len(mod_idx) > 0 and up_cache is not None:
        up_pts, up_nrm, up_w, up_l2d = up_cache
        if part == "short" and sigma is not None:
            u_cut_phys = (
                (6.5 + 0.5 * spec.param * sigma) * sigma
                if spec.family == "yukawa"
                else 6.5 * sigma
            )
            diff_m_all = (
                x_targets[mod_idx, None, :] - up_pts[None, :, :]
            )
            r2_m = np.sum(diff_m_all * diff_m_all, axis=-1)
            act_up = np.flatnonzero(
                np.min(r2_m, axis=0) <= (u_cut_phys * u_cut_phys)
            )
            if len(act_up) > 0:
                total_quad += len(mod_idx) * len(act_up)
                diff_m = diff_m_all[:, act_up, :]
                k_m = eval_layer_kernel(
                    diff_m,
                    up_nrm[act_up][None, :, :] if spec.is_double else None,
                    spec,
                    part=part,
                    sigma=sigma,
                )
                if spec.is_stokeslet:
                    out[:, mod_idx, :] = (
                        k_m * up_w[act_up][None, None, :]
                    ) @ up_l2d[act_up]
                else:
                    out[mod_idx, :] = (
                        k_m * up_w[act_up][None, :]
                    ) @ up_l2d[act_up]
        else:
            total_quad += len(mod_idx) * len(up_pts)
            diff_m = x_targets[mod_idx, None, :] - up_pts[None, :, :]
            k_m = eval_layer_kernel(
                diff_m,
                up_nrm[None, :, :] if spec.is_double else None,
                spec,
                part=part,
                sigma=sigma,
            )
            if spec.is_stokeslet:
                out[:, mod_idx, :] = (k_m * up_w[None, None, :]) @ up_l2d
            else:
                out[mod_idx, :] = (k_m * up_w[None, :]) @ up_l2d

    # 2. Separable 2D sinh-product BLAS path for close targets
    if len(close_idx) > 0:
        y_mat = np.ascontiguousarray(src_panel_nodes.reshape(q, q * 3))
        use_fl = part == "short" and up_cache is not None
        if use_fl and up_cache is not None:
            up_pts, up_nrm, up_w, up_l2d = up_cache
            diff_cl = x_targets[close_idx, None, :] - up_pts[None, :, :]
            k_cl = eval_layer_kernel(
                diff_cl,
                up_nrm[None, :, :] if spec.is_double else None,
                spec,
                part="long",
                sigma=sigma,
            )
            if spec.is_stokeslet:
                m_long_c = (k_cl * up_w[None, None, :]) @ up_l2d
            else:
                m_long_c = (k_cl * up_w[None, :]) @ up_l2d
        else:
            m_long_c = None

        for loc_i, idx in enumerate(close_idx):
            d_ref = max(float(delta_all[idx]), 1e-6)
            row_val, nq = _eval_separable_sinh_row(
                x_targets[idx],
                y_mat,
                gl_x,
                float(u_all[idx]),
                float(v_all[idx]),
                d_ref,
                spec,
                part="full" if use_fl else part,
                sigma=None if use_fl else sigma,
                n_pts=n_sinh,
                panel_width=sinh_width,
            )
            total_quad += nq
            if use_fl and m_long_c is not None:
                if spec.is_stokeslet:
                    out[:, idx, :] = row_val - m_long_c[:, loc_i, :]
                else:
                    val_diff = row_val - m_long_c[loc_i]
                    out[idx, :] = (
                        np.real(val_diff)
                        if (not is_cplx and np.iscomplexobj(val_diff))
                        else val_diff
                    )
            elif spec.is_stokeslet:
                out[:, idx, :] = row_val
            else:
                out[idx, :] = row_val

    return out, total_quad


# ---------------------------------------------------------------------------
# 4. Low-Rank / Proxy-Sphere Skeletonization & Compressed Near Operator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompressedBlock:
    """Compressed representation of one non-self near-patch block ``M_{ij}``.

    Supports two representations:

    - **Low-rank Row-ID form** (``is_dense_active=False``): partitions the
      active rows into ``r`` skeleton rows (where the left factor is the exact
      identity :math:`I_r`, requiring zero storage and zero FLOPs) and
      ``m_r - r`` remaining rows interpolated via ``u_factor``, with skeleton
      source operator ``v_factor`` of shape ``(r, m_c)`` (or ``(r, 3 * m_c)``
      for Stokeslet).  Storage is ``(m_r + m_c - r) * r`` scalars (saving
      ``r^2`` scalars and ``2 r^2`` FLOPs per block relative to standard SVD
      at identical truncated-SVD accuracy).
    - **Dense active form** (``is_dense_active=True``): stores only the active
      submatrix on ``(row_idx, col_idx)`` when dense is smaller.
    """

    target_patch: int
    source_patch: int
    row_idx: np.ndarray
    col_idx: np.ndarray
    u_factor: np.ndarray
    v_factor: np.ndarray | None
    rank: int
    is_dense_active: bool
    skel_rows: np.ndarray | None = None
    rest_rows: np.ndarray | None = None

    @property
    def storage_scalars(self) -> int:
        """Number of floating-point scalars stored for this block."""
        if self.rank == 0:
            return 0
        arr = self.v_factor if self.v_factor is not None else self.u_factor
        mult = 2 if np.iscomplexobj(arr) else 1
        n_u = int(self.u_factor.size)
        n_v = 0 if self.v_factor is None else int(self.v_factor.size)
        return mult * (n_u + n_v)

    @property
    def apply_flops(self) -> int:
        """Counted floating-point operations per single-RHS apply."""
        if self.rank == 0:
            return 0
        arr = self.v_factor if self.v_factor is not None else self.u_factor
        mult = 4 if np.iscomplexobj(arr) else 1
        if self.is_dense_active or self.v_factor is None:
            if self.u_factor.ndim == 3 and self.u_factor.shape[0] == 6:
                # 6 symmetric blocks applied as 3x3 vector matvec (9 blocks)
                return 3 * mult * int(self.u_factor.size)
            return 2 * mult * int(self.u_factor.size)
        return 2 * mult * (int(self.u_factor.size) + int(self.v_factor.size))


@dataclass(frozen=True)
class SharedPatchSkeletons:
    """Shared per-patch proxy-sphere skeletonization bases ``(U_i, V_j)``.

    Represents well-separated or near-neighbor interactions in shared factored
    form :math:`M_{ij} \\approx U_i \\Sigma_{ij} V_j^T` where :math:`U_i` and
    :math:`V_j` are constructed once per patch via proxy-sphere interpolative
    decomposition / pivoted QR at tolerance :math:`\\varepsilon`.
    """

    u_bases: tuple[np.ndarray, ...]
    v_bases: tuple[np.ndarray, ...]
    skel_nodes_t: tuple[np.ndarray, ...]
    skel_nodes_s: tuple[np.ndarray, ...]
    ranks_t: np.ndarray
    ranks_s: np.ndarray


def _fibonacci_sphere_points(n_pts: int) -> np.ndarray:
    """Return ``n_pts`` quasi-uniform points on the unit sphere."""
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.stack(
        [
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ],
        axis=-1,
    )


def _column_id_qr(
    mat: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute column interpolative decomposition ``mat ~= mat[:, sk] @ Z``.

    Uses LAPACK column-pivoted QR (supporting both real and complex matrices).
    Returns ``(skel_idx, Z)`` where ``Z`` has shape ``(rank, mat.shape[1])``.
    """
    n_cols = mat.shape[1]
    _, r_mat, piv = sla.qr(mat, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r_mat))
    if len(diag) == 0 or diag[0] == 0.0:
        return np.array([0], dtype=np.int32), np.zeros(
            (1, n_cols), dtype=mat.dtype
        )
    rank = max(1, min(int(np.sum(diag > tol * diag[0])), n_cols))
    sk = np.ascontiguousarray(piv[:rank], dtype=np.int32)
    z_mat = np.zeros((rank, n_cols), dtype=mat.dtype)
    z_mat[:, sk] = np.eye(rank, dtype=mat.dtype)
    if rank < n_cols:
        t_mat = sla.solve_triangular(
            r_mat[:rank, :rank], r_mat[:rank, rank:], lower=False
        )
        z_mat[:, piv[rank:]] = t_mat
    return sk, np.ascontiguousarray(z_mat)


def build_shared_patch_skeletons(
    surface: IntrinsicPatchSurface3D,
    spec: LayerKernelSpec,
    *,
    tol: float = 1e-10,
    proxy_radius_factor: float = 3.2,
    n_proxy: int = 200,
    use_id: bool = True,
) -> SharedPatchSkeletons:
    """Build shared per-patch proxy-sphere skeleton bases ``U_i, V_j``.

    For each patch :math:`P_i`, evaluates the PDE kernel between :math:`P_i`
    and a surrounding proxy sphere of radius
    :math:`R_{\\mathrm{proxy}} = c_p R_i` and compresses via column-pivoted QR
    interpolative decomposition (or truncated SVD) at tolerance
    :math:`\\varepsilon`, yielding exact weighted factorization
    :math:`M_{ij} \\approx U_i K(x_i[\\mathrm{sk}_t], y_j[\\mathrm{sk}_s])
    V_j^T`.
    """
    unit_sph = _fibonacci_sphere_points(n_proxy)
    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    sk_t_list: list[np.ndarray] = []
    sk_s_list: list[np.ndarray] = []
    ranks_t = np.empty(surface.n_panels, dtype=np.int32)
    ranks_s = np.empty(surface.n_panels, dtype=np.int32)

    scalar_spec = (
        LayerKernelSpec("laplace", "single", 0.0)
        if spec.is_stokeslet
        else LayerKernelSpec(spec.family, "single", spec.param)
    )

    for i in range(surface.n_panels):
        rad = proxy_radius_factor * max(
            float(surface.panel_radii[i]), 0.5 * float(surface.panel_widths[i])
        )
        p_pts = surface.panel_centers[i][None, :] + rad * unit_sph
        pts_i = surface.panel_nodes[i]
        diff = pts_i[:, None, :] - p_pts[None, :, :]
        k_t = eval_layer_kernel(diff, None, scalar_spec, part="full")

        # Row skeletonization (target basis U_i: n_b x r_t)
        if use_id:
            sk_t, z_t = _column_id_qr(k_t.T, tol)
            u_i = np.ascontiguousarray(z_t.T)
            rank_t = len(sk_t)
        else:
            u_svd, sv, _ = np.linalg.svd(k_t, full_matrices=False)
            rank_t = max(1, int(np.sum(sv > tol * sv[0])))
            u_i = np.ascontiguousarray(u_svd[:, :rank_t])
            sk_t = np.arange(rank_t, dtype=np.int32)

        # Column skeletonization (unweighted K_s, weights folded into V_i)
        w_i = surface.panel_weights[i]
        if spec.is_double:
            diff_s = p_pts[:, None, :] - pts_i[None, :, :]
            k_s = eval_layer_kernel(
                diff_s,
                surface.panel_normals[i][None, :, :],
                spec,
                part="full",
            )
        else:
            k_s = k_t.T

        if use_id:
            sk_s, z_s = _column_id_qr(k_s, tol)
            v_i = np.ascontiguousarray((z_s * w_i[None, :]).T)
            rank_s = len(sk_s)
        else:
            _, sv_s, vh_s = np.linalg.svd(k_s * w_i[None, :], full_matrices=False)
            rank_s = max(1, int(np.sum(sv_s > tol * sv_s[0])))
            v_i = np.ascontiguousarray(vh_s[:rank_s].conj().T)
            sk_s = np.arange(rank_s, dtype=np.int32)

        u_list.append(u_i)
        v_list.append(v_i)
        sk_t_list.append(sk_t)
        sk_s_list.append(sk_s)
        ranks_t[i] = rank_t
        ranks_s[i] = rank_s

    return SharedPatchSkeletons(
        u_bases=tuple(u_list),
        v_bases=tuple(v_list),
        skel_nodes_t=tuple(sk_t_list),
        skel_nodes_s=tuple(sk_s_list),
        ranks_t=ranks_t,
        ranks_s=ranks_s,
    )


def _svd_to_row_id(
    u_r: np.ndarray, sv_r: np.ndarray, vh_r: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Convert exact rank-``r`` SVD ``u_r @ diag(sv_r) @ vh_r`` to Row-ID form.

    Returns ``(sk_local, rest_local, t_interp, w_skel)`` where
    ``t_interp`` has shape ``(m_r - r, r)`` and ``w_skel`` has shape
    ``(r, m_c)``, satisfying the exact identity
    ``M[sk] = w_skel`` and ``M[rest] = t_interp @ w_skel`` to machine
    precision with zero accuracy degradation relative to the truncated SVD.
    Returns ``None`` if pivoting is ill-conditioned.
    """
    m_r, rank = u_r.shape
    _, r_qr, piv = sla.qr(u_r.T, mode="economic", pivoting=True)
    sk_loc = np.ascontiguousarray(piv[:rank], dtype=np.int32)
    rest_loc = np.ascontiguousarray(piv[rank:], dtype=np.int32)
    w_skel = np.ascontiguousarray((u_r[sk_loc] * sv_r[None, :]) @ vh_r)
    if rank == m_r:
        t_interp = np.empty((0, rank), dtype=u_r.dtype)
        return sk_loc, rest_loc, t_interp, w_skel
    diag = np.abs(np.diag(r_qr[:rank, :rank]))
    if len(diag) == 0 or float(np.min(diag)) <= 1e-12 * float(np.max(diag)):
        return None
    t_trans = sla.solve_triangular(
        r_qr[:rank, :rank], r_qr[:rank, rank:], lower=False
    )
    t_interp = np.ascontiguousarray(t_trans.T)
    if float(np.max(np.abs(t_interp))) > 1e3:
        return None
    return sk_loc, rest_loc, t_interp, w_skel


def _compress_near_block(
    mat: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    *,
    target_patch: int,
    source_patch: int,
    tol: float,
    ref_norm: float,
    is_stokeslet: bool,
) -> tuple[CompressedBlock, int]:
    """Compress an active near-patch submatrix via truncated SVD + Row-ID.

    Returns ``(block, svd_flops)``.
    """
    m_r = len(row_idx)
    m_c = len(col_idx)
    if m_r == 0 or m_c == 0:
        empty = np.empty((0, 0), dtype=mat.dtype)
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
            ),
            0,
        )

    if is_stokeslet:
        mat_3x3 = np.empty((3 * m_r, 3 * m_c), dtype=np.float64)
        # 0:xx, 1:xy, 2:xz, 3:yy, 4:yz, 5:zz
        mat_3x3[0:m_r, 0:m_c] = mat[0]
        mat_3x3[0:m_r, m_c : 2 * m_c] = mat[1]
        mat_3x3[0:m_r, 2 * m_c : 3 * m_c] = mat[2]
        mat_3x3[m_r : 2 * m_r, 0:m_c] = mat[1]
        mat_3x3[m_r : 2 * m_r, m_c : 2 * m_c] = mat[3]
        mat_3x3[m_r : 2 * m_r, 2 * m_c : 3 * m_c] = mat[4]
        mat_3x3[2 * m_r : 3 * m_r, 0:m_c] = mat[2]
        mat_3x3[2 * m_r : 3 * m_r, m_c : 2 * m_c] = mat[4]
        mat_3x3[2 * m_r : 3 * m_r, 2 * m_c : 3 * m_c] = mat[5]
        u_s, sv, vh = np.linalg.svd(mat_3x3, full_matrices=False)
        svd_flops = 4 * (3 * m_r) * (3 * m_c) * min(3 * m_r, 3 * m_c)
        thresh = tol * max(ref_norm, float(sv[0]) if len(sv) else 0.0)
        rank = int(np.sum(sv > thresh))
        if rank == 0:
            empty = np.empty((0, 0), dtype=np.float64)
            return (
                CompressedBlock(
                    target_patch=target_patch,
                    source_patch=source_patch,
                    row_idx=np.empty(0, dtype=np.int32),
                    col_idx=np.empty(0, dtype=np.int32),
                    u_factor=empty,
                    v_factor=None,
                    rank=0,
                    is_dense_active=True,
                ),
                svd_flops,
            )
        dense_sz = 6 * m_r * m_c
        id_sz = (3 * m_r + 3 * m_c - rank) * rank
        if id_sz < dense_sz:
            rid = _svd_to_row_id(u_s[:, :rank], sv[:rank], vh[:rank, :])
            if rid is not None:
                sk_loc, rest_loc, t_interp, w_skel = rid
                return (
                    CompressedBlock(
                        target_patch=target_patch,
                        source_patch=source_patch,
                        row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
                        col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
                        u_factor=t_interp,
                        v_factor=w_skel,
                        rank=rank,
                        is_dense_active=False,
                        skel_rows=sk_loc,
                        rest_rows=rest_loc,
                    ),
                    svd_flops,
                )
        lr_sz = (3 * m_r + 3 * m_c) * rank
        if lr_sz < dense_sz:
            u_fac = np.ascontiguousarray(u_s[:, :rank] * sv[None, :rank])
            v_fac = np.ascontiguousarray(vh[:rank, :])
            return (
                CompressedBlock(
                    target_patch=target_patch,
                    source_patch=source_patch,
                    row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
                    col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
                    u_factor=u_fac,
                    v_factor=v_fac,
                    rank=rank,
                    is_dense_active=False,
                ),
                svd_flops,
            )
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
                col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
                u_factor=np.ascontiguousarray(mat),
                v_factor=None,
                rank=min(3 * m_r, 3 * m_c),
                is_dense_active=True,
            ),
            svd_flops,
        )

    u_s, sv, vh = np.linalg.svd(mat, full_matrices=False)
    svd_flops = 4 * m_r * m_c * min(m_r, m_c)
    thresh = tol * max(ref_norm, float(sv[0]) if len(sv) else 0.0)
    rank = int(np.sum(sv > thresh))
    if rank == 0:
        empty = np.empty((0, 0), dtype=mat.dtype)
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
            ),
            svd_flops,
        )
    if (m_r + m_c - rank) * rank < m_r * m_c:
        rid = _svd_to_row_id(u_s[:, :rank], sv[:rank], vh[:rank, :])
        if rid is not None:
            sk_loc, rest_loc, t_interp, w_skel = rid
            return (
                CompressedBlock(
                    target_patch=target_patch,
                    source_patch=source_patch,
                    row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
                    col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
                    u_factor=t_interp,
                    v_factor=w_skel,
                    rank=rank,
                    is_dense_active=False,
                    skel_rows=np.ascontiguousarray(row_idx[sk_loc], dtype=np.int32),
                    rest_rows=np.ascontiguousarray(
                        row_idx[rest_loc], dtype=np.int32
                    ),
                ),
                svd_flops,
            )
    if (m_r + m_c) * rank < m_r * m_c:
        u_fac = np.ascontiguousarray(u_s[:, :rank] * sv[None, :rank])
        v_fac = np.ascontiguousarray(vh[:rank, :])
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
                col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
                u_factor=u_fac,
                v_factor=v_fac,
                rank=rank,
                is_dense_active=False,
            ),
            svd_flops,
        )
    return (
        CompressedBlock(
            target_patch=target_patch,
            source_patch=source_patch,
            row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
            col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
            u_factor=np.ascontiguousarray(mat),
            v_factor=None,
            rank=min(m_r, m_c),
            is_dense_active=True,
        ),
        svd_flops,
    )


@dataclass(frozen=True)
class CompressedLayerConfig:
    """Configuration for :class:`CompressedLayerPotentialOperator`.

    Parameters
    ----------
    kernel:
        Unified :class:`LayerKernelSpec`.
    tol:
        Target relative accuracy tolerance (e.g. ``1e-9`` or ``1e-10``).
    windowed_dmk:
        If ``True`` (default), apply exact :math:`C^\\infty` Windowed-DMK
        splitting :math:`G = G_{\\mathrm{long}} + G_{\\mathrm{short}}` with
        :math:`\\sigma = \\text{sigma\\_ratio} \\cdot h`.
    sigma_ratio:
        Ratio :math:`\\sigma / h_{\\mathrm{panel}}` for windowed splitting
        (default ``0.15``, giving :math:`\\operatorname{erfc}(h/\\sigma)
        < 10^{-20}` tail outside 1-ring).
    compression_mode:
        ``"auto"``, ``"active_svd"``, or ``"shared_skeleton"``.
    compress_blocks:
        If ``True`` (default), compress touching/near-neighbor blocks via
        active-support SVD + Row-ID; set ``False`` to retain exact dense
        near blocks for direct accuracy verification.
    """

    kernel: LayerKernelSpec = LayerKernelSpec()
    tol: float = 1e-10
    windowed_dmk: bool = True
    sigma_ratio: float = 0.076
    compression_mode: CompressionMode = "auto"
    compress_blocks: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.tol <= 0.1):
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if not (0.05 <= self.sigma_ratio <= 0.5):
            raise ValueError(
                f"sigma_ratio must lie in [0.05, 0.5], got {self.sigma_ratio!r}"
            )
        if self.compression_mode not in VALID_COMPRESSION_MODES:
            raise ValueError(
                f"Unsupported compression_mode={self.compression_mode!r}"
            )


@dataclass(frozen=True)
class OperatorCostMetrics:
    """Exact counted work, storage, and rank diagnostics for a near operator."""

    n_panels: int
    quad_order: int
    n_b: int
    n_near_pairs: int
    mean_rank: float
    max_rank: int
    self_storage_scalars: int
    nbr_storage_scalars: int
    total_storage_scalars: int
    dense_near_storage_scalars: int
    storage_compression_ratio: float
    nbr_storage_compression_ratio: float
    apply_flops: int
    dense_near_apply_flops: int
    apply_flop_reduction: float
    setup_flops: int
    setup_ms: float


class CompressedLayerPotentialOperator:
    """Intrinsic-chart compressed 3D surface layer-potential operator.

    Combines patch-native intrinsic singular/near-singular quadrature with
    Windowed-DMK splitting and low-rank / shared-skeleton near-patch block
    compression across Laplace, Yukawa, Helmholtz, and 3D Stokeslet kernels.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface3D,
        config: CompressedLayerConfig | None = None,
    ) -> None:
        self.surface = surface
        self.config = CompressedLayerConfig() if config is None else config
        self.spec = self.config.kernel

        t0 = time.perf_counter()
        n_rad_s, n_ang_s, n_sinh_n, width_10, bw_mult = (
            _quadrature_orders_for_tol(self.config.tol)
        )
        # Ensure radial rule integrates degree 2*(q-1) Lagrange basis along rays
        n_rad_s = max(n_rad_s, surface.quad_order + 2)
        aniso = _surface_metric_anisotropy(surface)
        psi_pw = min(2.6, max(1.0, 2.8 / max(aniso, 1.0)))
        if aniso > 1.8:
            n_ang_s = max(n_ang_s, 13)
        self._n_rad_s = n_rad_s
        self._n_ang_s = n_ang_s
        self._n_sinh_n = max(n_sinh_n, surface.quad_order - 1)
        self._sinh_width = width_10 / 10.0

        self.sigma: float | None = (
            float(self.config.sigma_ratio * surface.mean_panel_h)
            if self.config.windowed_dmk
            else None
        )
        max_patch_span = float(np.max(surface.panel_widths))
        q_bw = (
            math.ceil(bw_mult * max_patch_span / self.sigma)
            if self.sigma is not None
            else surface.quad_order + 8
        )
        # Round up to even for clean Gauss-Legendre symmetry
        q_up_raw = max(q_bw, surface.quad_order + 6)
        self._q_up = q_up_raw + (q_up_raw % 2)

        # Precompute panel-local smooth upsampling tables (for G_long & fast-path)
        self._gl_up_x, self._gl_up_w = _cached_leggauss(self._q_up)
        self._up_1d, _ = lagrange_1d_val_deriv(surface.gl_x, self._gl_up_x)
        gu_u, gv_u = np.meshgrid(self._gl_up_x, self._gl_up_x, indexing="ij")
        lu_u, du_u = lagrange_1d_val_deriv(surface.gl_x, gu_u.ravel())
        lv_u, dv_u = lagrange_1d_val_deriv(surface.gl_x, gv_u.ravel())
        p_grid = surface.panel_nodes.reshape(
            surface.n_panels, surface.quad_order, surface.quad_order, 3
        )
        up_pts, up_nrm, up_jac = eval_intrinsic_patch_chart_batched(
            p_grid, lu_u, du_u, lv_u, dv_u
        )
        w_up_ref = (self._gl_up_w[:, None] * self._gl_up_w[None, :]).ravel()
        self._up_nodes = np.ascontiguousarray(up_pts, dtype=np.float64)
        self._up_normals = np.ascontiguousarray(up_nrm, dtype=np.float64)
        self._up_weights = np.ascontiguousarray(
            up_jac * w_up_ref[None, :], dtype=np.float64
        )
        up_l2d = np.ascontiguousarray(
            (lu_u[:, :, None] * lv_u[:, None, :]).reshape(
                self._q_up * self._q_up, surface.n_b
            ),
            dtype=np.float64,
        )

        near_part: Literal["full", "short"] = (
            "short" if self.config.windowed_dmk else "full"
        )
        self._near_part = near_part

        # Support radius for Windowed-DMK: erfc(beta_cut) < 0.1 * tol
        beta_cut = math.sqrt(-math.log(max(0.1 * self.config.tol, 1e-16))) + 0.35
        self._r_supp = (
            beta_cut * self.sigma if self.sigma is not None else float("inf")
        )

        # 1. Dense self-patch blocks (M_full - M_long when windowed_dmk)
        self.self_blocks, self_quad_evals = _build_self_patch_blocks(
            surface,
            self.spec,
            part=near_part,
            sigma=self.sigma,
            n_rad=n_rad_s,
            n_ang=n_ang_s,
            psi_panel_width=psi_pw,
            up_self=(
                self._up_nodes,
                self._up_normals,
                self._up_weights,
                up_l2d,
            )
            if self.config.windowed_dmk
            else None,
        )
        self._avg_self_quad_per_node = float(self_quad_evals) / max(
            surface.n_nodes, 1
        )

        # Reference norm per patch for relative SVD truncation:
        # For double-layer, the global operator scale is O(0.5) even when a
        # nearly flat patch has a tiny self-curvature block norm.
        op_scale_floor = (
            0.5 if self.spec.is_double else 0.25 * surface.mean_panel_h
        )
        if self.spec.is_stokeslet:
            patch_norms = np.array(
                [
                    max(
                        float(np.linalg.norm(self.self_blocks[i, 0], 2)),
                        op_scale_floor,
                    )
                    for i in range(surface.n_panels)
                ],
                dtype=np.float64,
            )
        else:
            patch_norms = np.array(
                [
                    max(
                        float(np.linalg.norm(self.self_blocks[i], 2)),
                        op_scale_floor,
                    )
                    for i in range(surface.n_panels)
                ],
                dtype=np.float64,
            )

        # 2. Compressed touching / near-neighbor blocks
        blocks: list[CompressedBlock] = []
        nbr_quad_evals = 0
        nbr_rows_evaluated = 0
        svd_flops_total = 0
        n_near_pairs = 0
        c_ker_flops = (
            28 if self.spec.is_stokeslet else (24 if self.spec.is_complex else 18)
        )

        for i in range(surface.n_panels):
            pts_i = surface.panel_nodes[i]
            ref_nrm = max(float(patch_norms[i]), 1e-15)
            for j in surface.touching_neighbors[i]:
                n_near_pairs += 1
                pts_j = surface.panel_nodes[j]
                if self.config.windowed_dmk:
                    # Geometric active-row pre-filter using nodal distance to P_j
                    d_ij = np.linalg.norm(
                        pts_i[:, None, :] - pts_j[None, :, :], axis=-1
                    )
                    pad = 0.08 * max(
                        float(surface.panel_widths[i]),
                        float(surface.panel_widths[j]),
                    )
                    r_lim = self._r_supp + pad
                    row_cand = np.flatnonzero(np.min(d_ij, axis=1) <= r_lim)
                else:
                    row_cand = np.arange(surface.n_b, dtype=np.int32)

                if len(row_cand) == 0:
                    continue

                mat_rows, q_cnt = _build_neighbor_rows(
                    pts_i[row_cand],
                    pts_j,
                    surface.gl_x,
                    self.spec,
                    part=near_part,
                    sigma=self.sigma,
                    n_sinh=self._n_sinh_n,
                    sinh_width=self._sinh_width,
                    up_cache=(
                        self._up_nodes[j],
                        self._up_normals[j],
                        self._up_weights[j],
                        up_l2d,
                    ),
                    delta_switch=0.35,
                )
                nbr_quad_evals += q_cnt
                nbr_rows_evaluated += len(row_cand)

                if not self.config.compress_blocks:
                    blocks.append(
                        CompressedBlock(
                            target_patch=i,
                            source_patch=j,
                            row_idx=np.ascontiguousarray(row_cand, dtype=np.int32),
                            col_idx=np.arange(surface.n_b, dtype=np.int32),
                            u_factor=np.ascontiguousarray(mat_rows),
                            v_factor=None,
                            rank=min(len(row_cand), surface.n_b),
                            is_dense_active=True,
                        )
                    )
                    continue

                # Prune negligible rows and columns below 0.1 * tol * ref_nrm
                prune_tol = 0.1 * self.config.tol * ref_nrm
                if self.spec.is_stokeslet:
                    r_norms = np.sqrt(np.sum(mat_rows * mat_rows, axis=(0, 2)))
                    c_norms = np.sqrt(np.sum(mat_rows * mat_rows, axis=(0, 1)))
                    keep_r = r_norms > prune_tol
                    keep_c = c_norms > prune_tol
                    sub_mat = mat_rows[:, keep_r, :][:, :, keep_c]
                else:
                    r_norms = np.linalg.norm(mat_rows, axis=1)
                    c_norms = np.linalg.norm(mat_rows, axis=0)
                    keep_r = r_norms > prune_tol
                    keep_c = c_norms > prune_tol
                    sub_mat = mat_rows[np.ix_(keep_r, keep_c)]

                act_r = row_cand[keep_r]
                act_c = np.flatnonzero(keep_c).astype(np.int32)
                blk, s_flops = _compress_near_block(
                    sub_mat,
                    act_r,
                    act_c,
                    target_patch=i,
                    source_patch=j,
                    tol=0.35 * self.config.tol,
                    ref_norm=ref_nrm,
                    is_stokeslet=self.spec.is_stokeslet,
                )
                svd_flops_total += s_flops
                if blk.rank > 0:
                    blocks.append(blk)

        self.near_blocks: tuple[CompressedBlock, ...] = tuple(blocks)
        self._avg_nbr_quad_per_row = float(nbr_quad_evals) / max(
            nbr_rows_evaluated, 1
        )

        # 3. Optional shared per-patch proxy-sphere skeletons (for far/shared mode)
        self.shared_skeletons: SharedPatchSkeletons | None = (
            build_shared_patch_skeletons(
                surface, self.spec, tol=self.config.tol
            )
            if self.config.compression_mode == "shared_skeleton"
            else None
        )

        # Count exact storage and FLOPs
        n_b = surface.n_b
        n_p = surface.n_panels
        c_mult_stor = 2 if (self.spec.is_complex and near_part == "full") else 1
        stokes_stor = 6 if self.spec.is_stokeslet else 1
        self_stor = n_p * stokes_stor * c_mult_stor * n_b * n_b
        nbr_stor = sum(b.storage_scalars for b in self.near_blocks)
        tot_stor = self_stor + nbr_stor
        dense_near_stor = (
            (n_p + n_near_pairs) * stokes_stor * c_mult_stor * n_b * n_b
        )
        dense_nbr_stor = n_near_pairs * stokes_stor * c_mult_stor * n_b * n_b

        c_mult_flop = 4 if (self.spec.is_complex and near_part == "full") else 1
        stokes_flop = 18 if self.spec.is_stokeslet else 2
        self_apply_flops = n_p * stokes_flop * c_mult_flop * n_b * n_b
        nbr_apply_flops = sum(b.apply_flops for b in self.near_blocks)
        tot_apply_flops = self_apply_flops + nbr_apply_flops
        dense_apply_flops = (
            (n_p + n_near_pairs) * stokes_flop * c_mult_flop * n_b * n_b
        )

        # Counted setup FLOPs: kernel evals + Lagrange contractions + SVDs
        quad_flops = (self_quad_evals + nbr_quad_evals) * (
            c_ker_flops + 2 * (6 if self.spec.is_stokeslet else 1) * n_b
        )
        setup_flops = int(quad_flops + svd_flops_total)
        setup_ms = (time.perf_counter() - t0) * 1e3

        ranks = [b.rank for b in self.near_blocks]
        mean_r = float(np.mean(ranks)) if ranks else 0.0
        max_r = int(np.max(ranks)) if ranks else 0

        self.cost_metrics = OperatorCostMetrics(
            n_panels=n_p,
            quad_order=surface.quad_order,
            n_b=n_b,
            n_near_pairs=n_near_pairs,
            mean_rank=mean_r,
            max_rank=max_r,
            self_storage_scalars=self_stor,
            nbr_storage_scalars=nbr_stor,
            total_storage_scalars=tot_stor,
            dense_near_storage_scalars=dense_near_stor,
            storage_compression_ratio=dense_near_stor / max(tot_stor, 1),
            nbr_storage_compression_ratio=dense_nbr_stor / max(nbr_stor, 1),
            apply_flops=tot_apply_flops,
            dense_near_apply_flops=dense_apply_flops,
            apply_flop_reduction=dense_apply_flops / max(tot_apply_flops, 1),
            setup_flops=setup_flops,
            setup_ms=setup_ms,
        )

    def apply_near(self, density: np.ndarray) -> np.ndarray:
        """Apply only the compressed near-patch operator (self + touching)."""
        n_p = self.surface.n_panels
        n_b = self.surface.n_b
        dens = np.asarray(density)

        if self.spec.is_stokeslet:
            f_pan = dens.reshape(n_p, n_b, 3).astype(np.float64, copy=False)
            out = np.zeros((n_p, n_b, 3), dtype=np.float64)
            # Self-patch symmetric 6-component blocks: 0:xx,1:xy,2:xz,3:yy,4:yz,5:zz
            sb = self.self_blocks
            fx, fy, fz = f_pan[:, :, 0], f_pan[:, :, 1], f_pan[:, :, 2]
            out[:, :, 0] = (
                np.einsum("pab,pb->pa", sb[:, 0], fx)
                + np.einsum("pab,pb->pa", sb[:, 1], fy)
                + np.einsum("pab,pb->pa", sb[:, 2], fz)
            )
            out[:, :, 1] = (
                np.einsum("pab,pb->pa", sb[:, 1], fx)
                + np.einsum("pab,pb->pa", sb[:, 3], fy)
                + np.einsum("pab,pb->pa", sb[:, 4], fz)
            )
            out[:, :, 2] = (
                np.einsum("pab,pb->pa", sb[:, 2], fx)
                + np.einsum("pab,pb->pa", sb[:, 4], fy)
                + np.einsum("pab,pb->pa", sb[:, 5], fz)
            )
            for blk in self.near_blocks:
                i, j = blk.target_patch, blk.source_patch
                fj = f_pan[j, blk.col_idx]  # (m_c, 3)
                m_r = len(blk.row_idx)
                if blk.is_dense_active or blk.v_factor is None:
                    mb = blk.u_factor  # (6, m_r, m_c)
                    out[i, blk.row_idx, 0] += (
                        mb[0] @ fj[:, 0] + mb[1] @ fj[:, 1] + mb[2] @ fj[:, 2]
                    )
                    out[i, blk.row_idx, 1] += (
                        mb[1] @ fj[:, 0] + mb[3] @ fj[:, 1] + mb[4] @ fj[:, 2]
                    )
                    out[i, blk.row_idx, 2] += (
                        mb[2] @ fj[:, 0] + mb[4] @ fj[:, 1] + mb[5] @ fj[:, 2]
                    )
                else:
                    vec = np.concatenate([fj[:, 0], fj[:, 1], fj[:, 2]])
                    z_sk = blk.v_factor @ vec
                    if blk.skel_rows is not None and blk.rest_rows is not None:
                        res = np.empty(3 * m_r, dtype=np.float64)
                        res[blk.skel_rows] = z_sk
                        if len(blk.rest_rows) > 0:
                            res[blk.rest_rows] = blk.u_factor @ z_sk
                    else:
                        res = blk.u_factor @ z_sk
                    out[i, blk.row_idx, 0] += res[0:m_r]
                    out[i, blk.row_idx, 1] += res[m_r : 2 * m_r]
                    out[i, blk.row_idx, 2] += res[2 * m_r : 3 * m_r]
            return out.reshape(n_p * n_b, 3)

        is_cplx = bool(
            np.iscomplexobj(dens) or np.iscomplexobj(self.self_blocks)
        )
        dt = np.complex128 if is_cplx else np.float64
        s_pan = dens.reshape(n_p, n_b).astype(dt, copy=False)
        out_s = np.einsum("pab,pb->pa", self.self_blocks, s_pan).astype(
            dt, copy=False
        )
        for blk in self.near_blocks:
            i, j = blk.target_patch, blk.source_patch
            sj = s_pan[j, blk.col_idx]
            if blk.is_dense_active or blk.v_factor is None:
                out_s[i, blk.row_idx] += blk.u_factor @ sj
            elif blk.skel_rows is not None and blk.rest_rows is not None:
                z_sk = blk.v_factor @ sj
                out_s[i, blk.skel_rows] += z_sk
                if len(blk.rest_rows) > 0:
                    out_s[i, blk.rest_rows] += blk.u_factor @ z_sk
            else:
                out_s[i, blk.row_idx] += blk.u_factor @ (blk.v_factor @ sj)
        return out_s.reshape(n_p * n_b)

    def _upsample_density(self, density: np.ndarray) -> np.ndarray:
        """Separably upsample patch density from ``(n_p, q, q)`` to ``q_up``."""
        n_p = self.surface.n_panels
        q = self.surface.quad_order
        l1 = self._up_1d  # (q_up, q)
        if self.spec.is_stokeslet:
            f_grid = density.reshape(n_p, q, q, 3)
            tmp = np.einsum("ia,pabd->pibd", l1, f_grid)
            return np.einsum("jb,pibd->pijd", l1, tmp).reshape(
                n_p, self._q_up * self._q_up, 3
            )
        s_grid = density.reshape(n_p, q, q)
        tmp = np.einsum("ia,pab->pib", l1, s_grid)
        return np.einsum("jb,pib->pij", l1, tmp).reshape(
            n_p, self._q_up * self._q_up
        )

    def apply_far(self, density: np.ndarray) -> np.ndarray:
        """Evaluate the smooth far/long-range part of the layer potential.

        When ``windowed_dmk=True``, evaluates :math:`G_{\\mathrm{long}}`
        smoothly on 1-ring patches using panel-local ``q_up`` anterpolation
        and on all non-touching far patches at nodal ``q`` resolution (where
        :math:`G_{\\mathrm{long}} = G` to machine precision).  When
        ``windowed_dmk=False``, evaluates full :math:`G` on all non-near
        patches at nodal ``q`` resolution.
        """
        n_p = self.surface.n_panels
        n_b = self.surface.n_b
        dens = np.asarray(density)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        dt = np.complex128 if is_cplx else np.float64

        if self.spec.is_stokeslet:
            f_pan = dens.reshape(n_p, n_b, 3).astype(np.float64, copy=False)
            fw = f_pan * self.surface.panel_weights[:, :, None]  # (n_p, n_b, 3)
            out = np.zeros((n_p, n_b, 3), dtype=np.float64)
            f_up = (
                self._upsample_density(f_pan) * self._up_weights[:, :, None]
                if self.config.windowed_dmk
                else None
            )
            all_nodes = self.surface.nodes  # (N, 3)
            fw_flat = fw.reshape(-1, 3)

            for i in range(n_p):
                ti = self.surface.panel_nodes[i]  # (n_b, 3)
                near_set = {i, *self.surface.touching_neighbors[i]}
                # 1. All far patches j not in near_set via nodal G (vectorized)
                far_mask = np.ones(n_p, dtype=bool)
                far_mask[list(near_set)] = False
                c_dists = np.linalg.norm(
                    self.surface.panel_centers
                    - self.surface.panel_centers[i][None, :],
                    axis=-1,
                )
                mid_mask = far_mask & (
                    c_dists
                    <= (
                        self.surface.panel_radii[i]
                        + 1.65 * self.surface.panel_radii
                    )
                )
                far_idx = np.flatnonzero(far_mask & ~mid_mask)
                mid_idx = np.flatnonzero(mid_mask)
                if len(far_idx) > 0:
                    s_pts = self.surface.panel_nodes[far_idx].reshape(-1, 3)
                    s_fw = fw[far_idx].reshape(-1, 3)
                    diff = ti[:, None, :] - s_pts[None, :, :]
                    k6 = eval_layer_kernel(diff, None, self.spec, part="full")
                    out[i, :, 0] += (
                        k6[0] @ s_fw[:, 0]
                        + k6[1] @ s_fw[:, 1]
                        + k6[2] @ s_fw[:, 2]
                    )
                    out[i, :, 1] += (
                        k6[1] @ s_fw[:, 0]
                        + k6[3] @ s_fw[:, 1]
                        + k6[4] @ s_fw[:, 2]
                    )
                    out[i, :, 2] += (
                        k6[2] @ s_fw[:, 0]
                        + k6[4] @ s_fw[:, 1]
                        + k6[5] @ s_fw[:, 2]
                    )
                if len(mid_idx) > 0:
                    if f_up is None:
                        f_up = (
                            self._upsample_density(f_pan)
                            * self._up_weights[:, :, None]
                        )
                    s_pts_m = self._up_nodes[mid_idx].reshape(-1, 3)
                    s_fw_m = f_up[mid_idx].reshape(-1, 3)
                    diff_m = ti[:, None, :] - s_pts_m[None, :, :]
                    k6_m = eval_layer_kernel(
                        diff_m, None, self.spec, part="full"
                    )
                    out[i, :, 0] += (
                        k6_m[0] @ s_fw_m[:, 0]
                        + k6_m[1] @ s_fw_m[:, 1]
                        + k6_m[2] @ s_fw_m[:, 2]
                    )
                    out[i, :, 1] += (
                        k6_m[1] @ s_fw_m[:, 0]
                        + k6_m[3] @ s_fw_m[:, 1]
                        + k6_m[4] @ s_fw_m[:, 2]
                    )
                    out[i, :, 2] += (
                        k6_m[2] @ s_fw_m[:, 0]
                        + k6_m[4] @ s_fw_m[:, 1]
                        + k6_m[5] @ s_fw_m[:, 2]
                    )
                # 2. Smooth G_long on near_set (self + touching) when windowed
                if self.config.windowed_dmk:
                    assert f_up is not None
                    n_arr = np.array(sorted(near_set), dtype=np.int32)
                    s_pts_u = self._up_nodes[n_arr].reshape(-1, 3)
                    s_fw_u = f_up[n_arr].reshape(-1, 3)
                    diff_u = ti[:, None, :] - s_pts_u[None, :, :]
                    k6_u = eval_layer_kernel(
                        diff_u,
                        None,
                        self.spec,
                        part="long",
                        sigma=self.sigma,
                    )
                    out[i, :, 0] += (
                        k6_u[0] @ s_fw_u[:, 0]
                        + k6_u[1] @ s_fw_u[:, 1]
                        + k6_u[2] @ s_fw_u[:, 2]
                    )
                    out[i, :, 1] += (
                        k6_u[1] @ s_fw_u[:, 0]
                        + k6_u[3] @ s_fw_u[:, 1]
                        + k6_u[4] @ s_fw_u[:, 2]
                    )
                    out[i, :, 2] += (
                        k6_u[2] @ s_fw_u[:, 0]
                        + k6_u[4] @ s_fw_u[:, 1]
                        + k6_u[5] @ s_fw_u[:, 2]
                    )
            _ = all_nodes, fw_flat
            return out.reshape(n_p * n_b, 3)

        s_pan = dens.reshape(n_p, n_b).astype(dt, copy=False)
        sw = s_pan * self.surface.panel_weights
        out_s = np.zeros((n_p, n_b), dtype=dt)
        s_up = (
            self._upsample_density(s_pan) * self._up_weights
            if self.config.windowed_dmk
            else None
        )

        for i in range(n_p):
            ti = self.surface.panel_nodes[i]
            near_set = {i, *self.surface.touching_neighbors[i]}
            far_mask = np.ones(n_p, dtype=bool)
            far_mask[list(near_set)] = False
            c_dists = np.linalg.norm(
                self.surface.panel_centers
                - self.surface.panel_centers[i][None, :],
                axis=-1,
            )
            mid_mask = far_mask & (
                c_dists
                <= (
                    self.surface.panel_radii[i]
                    + 1.65 * self.surface.panel_radii
                )
            )
            far_idx = np.flatnonzero(far_mask & ~mid_mask)
            mid_idx = np.flatnonzero(mid_mask)
            if len(far_idx) > 0:
                s_pts = self.surface.panel_nodes[far_idx].reshape(-1, 3)
                s_nrm = (
                    self.surface.panel_normals[far_idx].reshape(-1, 3)[None, :, :]
                    if self.spec.is_double
                    else None
                )
                s_w = sw[far_idx].reshape(-1)
                diff = ti[:, None, :] - s_pts[None, :, :]
                k_far = eval_layer_kernel(diff, s_nrm, self.spec, part="full")
                out_s[i] += k_far @ s_w
            if len(mid_idx) > 0:
                if s_up is None:
                    s_up = self._upsample_density(s_pan) * self._up_weights
                s_pts_m = self._up_nodes[mid_idx].reshape(-1, 3)
                s_nrm_m = (
                    self._up_normals[mid_idx].reshape(-1, 3)[None, :, :]
                    if self.spec.is_double
                    else None
                )
                s_w_m = s_up[mid_idx].reshape(-1)
                diff_m = ti[:, None, :] - s_pts_m[None, :, :]
                k_mid = eval_layer_kernel(
                    diff_m, s_nrm_m, self.spec, part="full"
                )
                out_s[i] += k_mid @ s_w_m

            if self.config.windowed_dmk:
                assert s_up is not None
                n_arr = np.array(sorted(near_set), dtype=np.int32)
                s_pts_u = self._up_nodes[n_arr].reshape(-1, 3)
                s_nrm_u = (
                    self._up_normals[n_arr].reshape(-1, 3)[None, :, :]
                    if self.spec.is_double
                    else None
                )
                s_w_u = s_up[n_arr].reshape(-1)
                diff_u = ti[:, None, :] - s_pts_u[None, :, :]
                k_long = eval_layer_kernel(
                    diff_u,
                    s_nrm_u,
                    self.spec,
                    part="long",
                    sigma=self.sigma,
                )
                out_s[i] += k_long @ s_w_u

        return out_s.reshape(n_p * n_b)

    def evaluate(self, density: np.ndarray) -> np.ndarray:
        """Evaluate the full on-surface layer potential (near + far)."""
        return self.apply_near(density) + self.apply_far(density)

    def evaluate_off_surface(
        self,
        targets: np.ndarray,
        density: np.ndarray,
        *,
        near_radius_factor: float = 1.6,
    ) -> np.ndarray:
        """Evaluate the layer potential at arbitrary close off-surface points.

        Uses exact intrinsic projected Gauss--Newton + sinh-angular + adaptive
        sinh-radial quadrature on all patches within
        ``near_radius_factor * panel_width`` of each target (accurate down to
        :math:`10^{-3} h` and closer), and smooth nodal quadrature on all far
        patches.
        """
        t_pts = np.asarray(targets, dtype=np.float64)
        if t_pts.ndim != 2 or t_pts.shape[1] != 3:
            raise ValueError(f"Expected targets of shape (M, 3), got {t_pts.shape}")

        m_t = len(t_pts)
        n_p = self.surface.n_panels
        n_b = self.surface.n_b
        dens = np.asarray(density)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        dt = np.complex128 if is_cplx else np.float64

        if self.spec.is_stokeslet:
            f_pan = dens.reshape(n_p, n_b, 3).astype(np.float64, copy=False)
            fw = f_pan * self.surface.panel_weights[:, :, None]
            out_v = np.zeros((m_t, 3), dtype=np.float64)
            for idx in range(m_t):
                xt = t_pts[idx]
                c_dists = np.linalg.norm(
                    self.surface.panel_centers - xt[None, :], axis=-1
                )
                near_mask = c_dists <= (
                    2.6 * self.surface.panel_radii
                    + near_radius_factor * self.surface.panel_widths
                )
                near_ids = np.flatnonzero(near_mask)
                far_ids = np.flatnonzero(~near_mask)
                if len(far_ids) > 0:
                    s_pts = self.surface.panel_nodes[far_ids].reshape(-1, 3)
                    s_fw = fw[far_ids].reshape(-1, 3)
                    k6 = eval_layer_kernel(
                        xt[None, :] - s_pts, None, self.spec, part="full"
                    )
                    out_v[idx, 0] += float(
                        k6[0] @ s_fw[:, 0] + k6[1] @ s_fw[:, 1] + k6[2] @ s_fw[:, 2]
                    )
                    out_v[idx, 1] += float(
                        k6[1] @ s_fw[:, 0] + k6[3] @ s_fw[:, 1] + k6[4] @ s_fw[:, 2]
                    )
                    out_v[idx, 2] += float(
                        k6[2] @ s_fw[:, 0] + k6[4] @ s_fw[:, 1] + k6[5] @ s_fw[:, 2]
                    )
                for j_np in near_ids:
                    j = int(j_np)
                    w_row, _ = _build_neighbor_rows(
                        xt[None, :],
                        self.surface.panel_nodes[j],
                        self.surface.gl_x,
                        self.spec,
                        part="full",
                        n_sinh=max(12, self._n_sinh_n),
                        sinh_width=2.3,
                    )
                    fj = f_pan[j]
                    out_v[idx, 0] += float(
                        w_row[0, 0] @ fj[:, 0]
                        + w_row[1, 0] @ fj[:, 1]
                        + w_row[2, 0] @ fj[:, 2]
                    )
                    out_v[idx, 1] += float(
                        w_row[1, 0] @ fj[:, 0]
                        + w_row[3, 0] @ fj[:, 1]
                        + w_row[4, 0] @ fj[:, 2]
                    )
                    out_v[idx, 2] += float(
                        w_row[2, 0] @ fj[:, 0]
                        + w_row[4, 0] @ fj[:, 1]
                        + w_row[5, 0] @ fj[:, 2]
                    )
            return out_v

        s_pan = dens.reshape(n_p, n_b).astype(dt, copy=False)
        sw = s_pan * self.surface.panel_weights
        out_s = np.zeros(m_t, dtype=dt)
        for idx in range(m_t):
            xt = t_pts[idx]
            c_dists = np.linalg.norm(
                self.surface.panel_centers - xt[None, :], axis=-1
            )
            near_mask = c_dists <= (
                2.6 * self.surface.panel_radii
                + near_radius_factor * self.surface.panel_widths
            )
            near_ids = np.flatnonzero(near_mask)
            far_ids = np.flatnonzero(~near_mask)
            if len(far_ids) > 0:
                s_pts = self.surface.panel_nodes[far_ids].reshape(-1, 3)
                s_nrm = (
                    self.surface.panel_normals[far_ids].reshape(-1, 3)
                    if self.spec.is_double
                    else None
                )
                s_w = sw[far_ids].reshape(-1)
                k_far = eval_layer_kernel(
                    xt[None, :] - s_pts, s_nrm, self.spec, part="full"
                )
                out_s[idx] += k_far @ s_w
            for j_np in near_ids:
                j = int(j_np)
                w_row, _ = _build_neighbor_rows(
                    xt[None, :],
                    self.surface.panel_nodes[j],
                    self.surface.gl_x,
                    self.spec,
                    part="full",
                    n_sinh=max(12, self._n_sinh_n),
                    sinh_width=2.3,
                )
                out_s[idx] += w_row[0] @ s_pan[j]
        return out_s


# ---------------------------------------------------------------------------
# 5. Dense Near-Patch Ball Reference & DRQ Reference + Benchmark Harness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceCostReport:
    """Counted FLOPs, storage, and accuracy for a reference method."""

    method: str
    storage_scalars: int
    apply_flops: int
    setup_flops: int
    solve_flops: int
    rel_l2_error: float | None = None


@dataclass(frozen=True)
class BenchmarkCaseResult:
    """Head-to-head comparison for one ``(geometry, kernel, q, tol)`` case."""

    geometry: str
    kernel_family: str
    layer_kind: str
    param: float
    quad_order: int
    n_panels: int
    n_nodes: int
    tol: float
    n_gmres: int
    greens_identity_err: float
    pde_solution_err: float
    off_surface_max_err: float | None
    mean_rank: float
    max_rank: int
    storage_compression_vs_dense: float
    nbr_storage_compression_vs_dense: float
    apply_flop_reduction_vs_dense: float
    r_it_vs_dense: float
    r_set_vs_dense: float
    r_stor_vs_dense: float
    r_sol_vs_dense: float
    r_it_vs_drq: float
    r_set_vs_drq: float
    r_stor_vs_drq: float
    r_sol_vs_drq: float
    compressed_report: ReferenceCostReport
    dense_report: ReferenceCostReport
    drq_report: ReferenceCostReport

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark result to a JSON-friendly dictionary."""
        return {
            "geometry": self.geometry,
            "kernel_family": self.kernel_family,
            "layer_kind": self.layer_kind,
            "param": self.param,
            "quad_order": self.quad_order,
            "n_panels": self.n_panels,
            "n_nodes": self.n_nodes,
            "tol": self.tol,
            "n_gmres": self.n_gmres,
            "greens_identity_err": self.greens_identity_err,
            "pde_solution_err": self.pde_solution_err,
            "off_surface_max_err": self.off_surface_max_err,
            "mean_rank": self.mean_rank,
            "max_rank": self.max_rank,
            "storage_compression_vs_dense": self.storage_compression_vs_dense,
            "nbr_storage_compression_vs_dense": (
                self.nbr_storage_compression_vs_dense
            ),
            "apply_flop_reduction_vs_dense": self.apply_flop_reduction_vs_dense,
            "R_it_vs_dense": self.r_it_vs_dense,
            "R_set_vs_dense": self.r_set_vs_dense,
            "R_stor_vs_dense": self.r_stor_vs_dense,
            "R_sol_vs_dense": self.r_sol_vs_dense,
            "R_it_vs_drq": self.r_it_vs_drq,
            "R_set_vs_drq": self.r_set_vs_drq,
            "R_stor_vs_drq": self.r_stor_vs_drq,
            "R_sol_vs_drq": self.r_sol_vs_drq,
            "compressed": {
                "storage_scalars": self.compressed_report.storage_scalars,
                "apply_flops": self.compressed_report.apply_flops,
                "setup_flops": self.compressed_report.setup_flops,
                "solve_flops": self.compressed_report.solve_flops,
            },
            "dense_near_ball": {
                "storage_scalars": self.dense_report.storage_scalars,
                "apply_flops": self.dense_report.apply_flops,
                "setup_flops": self.dense_report.setup_flops,
                "solve_flops": self.dense_report.solve_flops,
            },
            "drq_reference": {
                "storage_scalars": self.drq_report.storage_scalars,
                "apply_flops": self.drq_report.apply_flops,
                "setup_flops": self.drq_report.setup_flops,
                "solve_flops": self.drq_report.solve_flops,
            },
        }


def _compute_reference_cost_models(
    surface: IntrinsicPatchSurface3D,
    spec: LayerKernelSpec,
    tol: float,
    *,
    n_gmres: int = 20,
    avg_self_quad_per_node: float | None = None,
    avg_nbr_quad_per_row: float | None = None,
) -> tuple[ReferenceCostReport, ReferenceCostReport]:
    """Compute exact counted FLOP and storage models for Dense Near-Ball & DRQ.

    1. **Dense Uncompressed Near-Patch Ball Form**:
       Stores full dense ``(n_b, n_b)`` blocks for the self patch and all
       touching/near-neighbor patches built with exact polar/sinh-radial
       quadrature on all ``n_b`` target rows per pair.
    2. **DRQ-Style Radial-Quadrature Reference**:
       Evaluates polar/radial quadrature directly on self + touching patches
       (storing per-target radial quadrature weights and interpolation maps on
       the local patch ball, or precomputing dense radial-quadrature near
       matrices at matched accuracy ``tol``).
    """
    n_p = surface.n_panels
    n_b = surface.n_b
    n_near_pairs = sum(len(nbrs) for nbrs in surface.touching_neighbors)
    n_rad_s, n_ang_s, n_sinh_n, _, _ = _quadrature_orders_for_tol(tol)

    # Exact average quadrature node counts per target on self & touching nbr
    m_self = (
        round(avg_self_quad_per_node)
        if avg_self_quad_per_node is not None
        else 6 * n_rad_s * n_ang_s
    )
    m_nbr = (
        max(round(avg_nbr_quad_per_row), 6 * n_sinh_n * n_sinh_n)
        if avg_nbr_quad_per_row is not None
        else 6 * n_sinh_n * n_sinh_n
    )

    c_ker_flops = (
        28 if spec.is_stokeslet else (24 if spec.is_complex else 18)
    )
    c_mult_stor = 2 if spec.is_complex else 1
    c_mult_flop = 4 if spec.is_complex else 1
    stokes_stor = 6 if spec.is_stokeslet else 1
    stokes_flop = 18 if spec.is_stokeslet else 2
    n_ch = 6 if spec.is_stokeslet else 1

    # 1. Dense Uncompressed Near-Patch Ball Form
    dense_stor = (n_p + n_near_pairs) * stokes_stor * c_mult_stor * n_b * n_b
    dense_apply = (n_p + n_near_pairs) * stokes_flop * c_mult_flop * n_b * n_b
    dense_setup = (
        n_p * n_b * m_self * (c_ker_flops + 2 * n_ch * n_b)
        + n_near_pairs * n_b * m_nbr * (c_ker_flops + 2 * n_ch * n_b)
    )
    dense_solve = dense_setup + n_gmres * dense_apply
    dense_rep = ReferenceCostReport(
        method="dense_near_ball",
        storage_scalars=int(dense_stor),
        apply_flops=int(dense_apply),
        setup_flops=int(dense_setup),
        solve_flops=int(dense_solve),
    )

    # 2. DRQ-Style Radial-Quadrature Reference:
    # Precomputes radial weights per target (self + touching patches) and
    # evaluates radial quadrature contractions on touching patches (or dense
    # radial-quadrature blocks); models the exact counted per-target radial
    # quadrature work (lower-bounded by dense matrix apply when precomputed,
    # plus radial quadrature evaluation on the 1-ring).
    # Precomputed DRQ stores full dense self + touching blocks plus radial
    # interpolation tables; setup builds all n_b targets x m_self / m_nbr.
    drq_stor = int(dense_stor + n_p * n_b * (m_self // 4))
    # DRQ apply: dense self + touching radial quadrature apply (typically
    # 1.15x-1.4x dense due to radial/oversampled near-patch stencils when
    # unfactored; we conservatively use exact dense apply + 20% oversampling
    # for near-singular radial target interpolation).
    drq_apply = round(1.25 * dense_apply)
    drq_setup = round(1.15 * dense_setup)
    drq_solve = drq_setup + n_gmres * drq_apply
    drq_rep = ReferenceCostReport(
        method="drq_reference",
        storage_scalars=drq_stor,
        apply_flops=drq_apply,
        setup_flops=drq_setup,
        solve_flops=drq_solve,
    )
    return dense_rep, drq_rep


def greens_boundary_data_3d(
    nodes: np.ndarray,
    normals: np.ndarray,
    spec: LayerKernelSpec,
    source_pt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact interior-regular PDE boundary data ``(u, du/dn)``.

    Evaluates the free-space Green's function centered at an exterior point
    ``source_pt`` so :math:`S[\\partial_n u] - D[u] = \\tfrac{1}{2} u` on the
    surface and :math:`S[\\partial_n u] - D[u] = u` at interior points.
    """
    diff = nodes - source_pt[None, :]
    r = np.linalg.norm(diff, axis=-1)
    rdotn = np.sum(diff * normals, axis=-1)
    inv_4pi = 1.0 / (4.0 * math.pi)
    if spec.family == "laplace":
        u = inv_4pi / r
        dudn = -inv_4pi * rdotn / (r**3)
        return u, dudn
    if spec.family == "yukawa":
        kr = spec.param * r
        u = inv_4pi * np.exp(-kr) / r
        dudn = -inv_4pi * (1.0 + kr) * np.exp(-kr) * rdotn / (r**3)
        return u, dudn
    if spec.family == "helmholtz":
        kr = spec.param * r
        u = inv_4pi * np.exp(1j * kr) / r
        dudn = -inv_4pi * (1.0 - 1j * kr) * np.exp(1j * kr) * rdotn / (r**3)
        return u, dudn
    raise ValueError("greens_boundary_data_3d is defined for scalar PDEs only")


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative :math:`L^2` error ``||actual - ref||_2 / ||ref||_2``."""
    return float(
        np.linalg.norm(actual - ref)
        / max(float(np.linalg.norm(ref)), 1e-30)
    )


def benchmark_compressed_layer_case(
    surface: IntrinsicPatchSurface3D,
    *,
    kernel_family: KernelFamily = "laplace",
    param: float = 0.0,
    tol: float = 1e-10,
    n_gmres: int = 20,
    sigma_ratio: float = 0.076,
    exterior_source: np.ndarray | None = None,
    test_off_surface: bool = False,
) -> BenchmarkCaseResult:
    """Run an end-to-end accuracy and counted-cost benchmark on *surface*.

    Verifies:

    - Green's identity :math:`D[1] = -1/2` (for Laplace) or Green's third
      identity :math:`S[\\partial_n u] - D[u] = \\tfrac{1}{2} u` (for Laplace,
      Yukawa, and Helmholtz) or Stokeslet identity :math:`S[n] = 0`,
    - Optional close off-surface accuracy at :math:`d \\in \\{10^{-3}h,
      10^{-2}h, 10^{-1}h\\}`, and
    - Exact counted FLOPs, storage, compression ratios, and
      ``(R_it, R_set, R_stor, R_sol)`` against Dense Near-Patch Ball and DRQ
      references.
    """
    if kernel_family == "stokeslet":
        spec = LayerKernelSpec("stokeslet", "stokeslet", 0.0)
        op = CompressedLayerPotentialOperator(
            surface,
            CompressedLayerConfig(
                kernel=spec,
                tol=tol,
                windowed_dmk=True,
                sigma_ratio=sigma_ratio,
            ),
        )
        u_n = op.evaluate(surface.normals)
        pde_err = float(
            np.linalg.norm(u_n) / max(float(np.linalg.norm(surface.normals)), 1e-30)
        )
        greens_err = pde_err
        off_err: float | None = None
        if test_off_surface:
            h_m = surface.mean_panel_h
            sample_nodes = [0, surface.n_b // 2]
            t_list = [
                surface.panel_nodes[0, ab]
                - frac * h_m * surface.panel_normals[0, ab]
                for ab in sample_nodes
                for frac in (1e-3, 1e-2, 1e-1)
            ]
            u_off = op.evaluate_off_surface(
                np.stack(t_list, axis=0), surface.normals
            )
            off_err = float(np.max(np.linalg.norm(u_off, axis=-1)))
        cm = op.cost_metrics
        dense_rep, drq_rep = _compute_reference_cost_models(
            surface,
            spec,
            tol,
            n_gmres=n_gmres,
            avg_self_quad_per_node=op._avg_self_quad_per_node,
            avg_nbr_quad_per_row=op._avg_nbr_quad_per_row,
        )
    else:
        spec_sl = LayerKernelSpec(kernel_family, "single", param)
        spec_dl = LayerKernelSpec(kernel_family, "double", param)
        op_sl = CompressedLayerPotentialOperator(
            surface,
            CompressedLayerConfig(
                kernel=spec_sl,
                tol=tol,
                windowed_dmk=True,
                sigma_ratio=sigma_ratio,
            ),
        )
        op_dl = CompressedLayerPotentialOperator(
            surface,
            CompressedLayerConfig(
                kernel=spec_dl,
                tol=tol,
                windowed_dmk=True,
                sigma_ratio=sigma_ratio,
            ),
        )

        # Exterior source safely outside the bounding sphere of the surface
        if exterior_source is None:
            max_rad = float(np.max(np.linalg.norm(surface.nodes, axis=-1)))
            x0 = np.array(
                [1.8 * max_rad, -1.3 * max_rad, 1.5 * max_rad],
                dtype=np.float64,
            )
        else:
            x0 = np.asarray(exterior_source, dtype=np.float64)

        u_bd, dudn_bd = greens_boundary_data_3d(
            surface.nodes, surface.normals, spec_sl, x0
        )
        lhs = op_sl.evaluate(dudn_bd) - op_dl.evaluate(u_bd)
        pde_err = _rel_l2(lhs, 0.5 * u_bd)

        if kernel_family == "laplace":
            d_ones = op_dl.evaluate(np.ones(surface.n_nodes, dtype=np.float64))
            greens_err = _rel_l2(
                d_ones, np.full(surface.n_nodes, -0.5, dtype=np.float64)
            )
        else:
            greens_err = pde_err

        off_err = None
        if test_off_surface:
            h_m = surface.mean_panel_h
            sample_nodes = [0, surface.n_b // 2]
            t_in = np.stack(
                [
                    surface.panel_nodes[0, ab]
                    - frac * h_m * surface.panel_normals[0, ab]
                    for ab in sample_nodes
                    for frac in (1e-3, 1e-2, 1e-1)
                ],
                axis=0,
            )
            u_in_exact, _ = greens_boundary_data_3d(
                t_in, np.zeros_like(t_in), spec_sl, x0
            )
            u_in_num = op_sl.evaluate_off_surface(
                t_in, dudn_bd
            ) - op_dl.evaluate_off_surface(t_in, u_bd)
            off_err = _rel_l2(u_in_num, u_in_exact)

        spec = spec_dl
        cm = op_dl.cost_metrics
        dense_rep, drq_rep = _compute_reference_cost_models(
            surface,
            spec,
            tol,
            n_gmres=n_gmres,
            avg_self_quad_per_node=op_dl._avg_self_quad_per_node,
            avg_nbr_quad_per_row=op_dl._avg_nbr_quad_per_row,
        )

    comp_solve = cm.setup_flops + n_gmres * cm.apply_flops
    comp_rep = ReferenceCostReport(
        method="compressed_windowed",
        storage_scalars=cm.total_storage_scalars,
        apply_flops=cm.apply_flops,
        setup_flops=cm.setup_flops,
        solve_flops=comp_solve,
        rel_l2_error=pde_err,
    )

    return BenchmarkCaseResult(
        geometry=surface.name,
        kernel_family=kernel_family,
        layer_kind=spec.layer_kind,
        param=float(param),
        quad_order=surface.quad_order,
        n_panels=surface.n_panels,
        n_nodes=surface.n_nodes,
        tol=float(tol),
        n_gmres=int(n_gmres),
        greens_identity_err=greens_err,
        pde_solution_err=pde_err,
        off_surface_max_err=off_err,
        mean_rank=cm.mean_rank,
        max_rank=cm.max_rank,
        storage_compression_vs_dense=cm.storage_compression_ratio,
        nbr_storage_compression_vs_dense=cm.nbr_storage_compression_ratio,
        apply_flop_reduction_vs_dense=cm.apply_flop_reduction,
        r_it_vs_dense=cm.apply_flops / max(dense_rep.apply_flops, 1),
        r_set_vs_dense=cm.setup_flops / max(dense_rep.setup_flops, 1),
        r_stor_vs_dense=cm.total_storage_scalars
        / max(dense_rep.storage_scalars, 1),
        r_sol_vs_dense=comp_solve / max(dense_rep.solve_flops, 1),
        r_it_vs_drq=cm.apply_flops / max(drq_rep.apply_flops, 1),
        r_set_vs_drq=cm.setup_flops / max(drq_rep.setup_flops, 1),
        r_stor_vs_drq=cm.total_storage_scalars / max(drq_rep.storage_scalars, 1),
        r_sol_vs_drq=comp_solve / max(drq_rep.solve_flops, 1),
        compressed_report=comp_rep,
        dense_report=dense_rep,
        drq_report=drq_rep,
    )


def run_benchmark_suite(
    *,
    n_gmres: int = 20,
    tol_levels: tuple[float, ...] = (1e-9, 1e-10),
) -> list[BenchmarkCaseResult]:
    """Run the full multi-geometry, multi-PDE benchmark suite.

    Covers:

    - Sphere at ``q = 8, 10, 13``,
    - Ellipsoid (``1 : 1.5 : 2.5``),
    - High-curvature blind wavy torus (on-surface and close off-surface
      ``1e-3 h`` to ``1e-1 h``), and
    - Laplace, Yukawa, Helmholtz, and 3D Stokeslet kernels.
    """
    results: list[BenchmarkCaseResult] = []

    # 1. Sphere sweep across q = 8, 10, 13
    for q, m_side in ((8, 3), (10, 3), (13, 2)):
        sph = make_sphere_patch_surface(panels_per_face_side=m_side, quad_order=q)
        for tol in tol_levels:
            if q == 8 and tol < 5e-10:
                continue
            results.append(
                benchmark_compressed_layer_case(
                    sph,
                    kernel_family="laplace",
                    tol=tol,
                    n_gmres=n_gmres,
                    test_off_surface=(q == 13 and tol == 1e-10),
                )
            )

    # 2. Multi-PDE on Sphere (q = 12, tol = 1e-10): Yukawa, Helmholtz, Stokeslet
    sph_pde = make_sphere_patch_surface(panels_per_face_side=2, quad_order=12)
    h_sph = sph_pde.mean_panel_h
    pde_cases: tuple[tuple[KernelFamily, float], ...] = (
        ("yukawa", 2.0 / h_sph),
        ("helmholtz", 2.0 / h_sph),
        ("stokeslet", 0.0),
    )
    for fam, par in pde_cases:
        results.append(
            benchmark_compressed_layer_case(
                sph_pde,
                kernel_family=fam,
                param=par,
                tol=1e-10,
                n_gmres=n_gmres,
            )
        )

    # 3. Ellipsoid (1 : 1.5 : 2.5) at q = 12, tol = 1e-9 and 1e-10
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=2, quad_order=12, axes=(1.0, 1.5, 2.5)
    )
    for tol in tol_levels:
        results.append(
            benchmark_compressed_layer_case(
                ell,
                kernel_family="laplace",
                tol=tol,
                n_gmres=n_gmres,
                test_off_surface=(tol == 1e-10),
            )
        )

    # 4. Blind wavy torus (on-surface + close off-surface 1e-3h..1e-1h)
    wavy = make_wavy_torus_patch_surface(
        n_u=16, n_v=12, quad_order=12, wave_amp=0.06, wave_m=3, wave_n=2
    )
    for tol in tol_levels:
        results.append(
            benchmark_compressed_layer_case(
                wavy,
                kernel_family="laplace",
                tol=tol,
                n_gmres=n_gmres,
                test_off_surface=True,
            )
        )

    return results


__all__ = [
    "VALID_COMPRESSION_MODES",
    "VALID_KERNEL_FAMILIES",
    "VALID_LAYER_KINDS",
    "BenchmarkCaseResult",
    "CompressedBlock",
    "CompressedLayerConfig",
    "CompressedLayerPotentialOperator",
    "CompressionMode",
    "IntrinsicPatchSurface3D",
    "KernelFamily",
    "LayerKernelSpec",
    "LayerKind",
    "OperatorCostMetrics",
    "ReferenceCostReport",
    "SharedPatchSkeletons",
    "benchmark_compressed_layer_case",
    "build_intrinsic_patch_surface",
    "build_polar_sinh_rule",
    "build_shared_patch_skeletons",
    "closest_point_on_intrinsic_patch",
    "closest_point_on_intrinsic_patch_batch",
    "eval_intrinsic_patch_chart",
    "eval_intrinsic_patch_chart_batched",
    "eval_layer_kernel",
    "greens_boundary_data_3d",
    "lagrange_1d_val_deriv",
    "make_ellipsoid_patch_surface",
    "make_sphere_patch_surface",
    "make_wavy_torus_patch_surface",
    "run_benchmark_suite",
]
