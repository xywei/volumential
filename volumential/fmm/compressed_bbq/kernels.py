# SPDX-License-Identifier: MIT
"""Unified PDE kernel specification and exact C^infty Windowed-DMK splitting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import special


KernelFamily = Literal["laplace", "yukawa", "helmholtz", "stokeslet"]
LayerKind = Literal["single", "double", "stokeslet"]
SetupMode = Literal["proxy_row_id", "full_dense_svd"]
PairKind = Literal["edge_sharing", "vertex_sharing", "near_non_touching"]

#: Supported PDE kernel families.
VALID_KERNEL_FAMILIES: frozenset[str] = frozenset(
    {"laplace", "yukawa", "helmholtz", "stokeslet"}
)

#: Supported layer-potential kinds.
VALID_LAYER_KINDS: frozenset[str] = frozenset({"single", "double", "stokeslet"})

#: Supported touching-block assembly modes.
VALID_SETUP_MODES: frozenset[str] = frozenset({"proxy_row_id", "full_dense_svd"})

#: Supported near-neighbor pair geometric classifications.
VALID_PAIR_KINDS: frozenset[str] = frozenset(
    {"edge_sharing", "vertex_sharing", "near_non_touching"}
)


# ---------------------------------------------------------------------------
# 1. Unified Kernel Interface & Exact C^infty Windowed-DMK Splitting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BBQKernelSpec:
    """Unified PDE kernel specification for 3D Compressed BBQ layer potentials.

    Parameters
    ----------
    family:
        PDE family: ``"laplace"``, ``"yukawa"``, ``"helmholtz"``, or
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
        if self.family in ("yukawa", "helmholtz") and self.param <= 0.0:
            raise ValueError(f"{self.family} kernel requires param > 0")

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
        """Whether the full free-space kernel is complex-valued."""
        return self.family == "helmholtz"

    @property
    def is_short_complex(self) -> bool:
        """Whether the windowed short-range kernel is complex-valued.

        Always ``False`` because :math:`\\operatorname{Im} G_k` is entire for
        3D Helmholtz.
        """
        return False

    @property
    def n_components(self) -> int:
        """Number of scalar kernel matrix channels (6 symmetric for Stokeslet)."""
        return 6 if self.is_stokeslet else 1


def eval_windowed_kernel(
    diff: np.ndarray,
    normals: np.ndarray | None,
    spec: BBQKernelSpec,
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
        Unified :class:`BBQKernelSpec`.
    part:
        ``"full"`` for the free-space Green's function, ``"short"`` for the
        purely real Gaussian-localized short-range kernel, or ``"long"`` for
        the globally :math:`C^\\infty` smooth long-range kernel.
    sigma:
        Splitting length scale :math:`\\sigma > 0` required when
        ``part in ("short", "long")``.

    Returns
    -------
    np.ndarray
        Scalar kernel values of shape ``diff.shape[:-1]`` for Laplace, Yukawa,
        and Helmholtz, or 6 symmetric tensor components
        ``(xx, xy, xz, yy, yz, zz)`` of shape ``(6, *diff.shape[:-1])`` for
        3D Stokeslet.
    """
    if part != "full" and (sigma is None or sigma <= 0.0):
        raise ValueError("sigma > 0 is required for part='short' or 'long'")

    dx = diff[..., 0]
    dy = diff[..., 1]
    dz = diff[..., 2]
    r2 = dx * dx + dy * dy + dz * dz
    nz = r2 > 1e-28
    r_true = np.sqrt(r2)
    safe_r2 = np.where(nz, r2, 1.0)
    r = np.where(nz, r_true, 1.0)
    inv_4pi = 1.0 / (4.0 * math.pi)
    inv_8pi = 1.0 / (8.0 * math.pi)
    sqrt_pi = math.sqrt(math.pi)

    if spec.is_stokeslet:
        if part == "full":
            c_iso = np.where(nz, inv_8pi / r, 0.0)
            c_dyad = np.where(nz, inv_8pi / (r * safe_r2), 0.0)
        else:
            assert sigma is not None
            u = r_true / sigma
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
                    ra = r_true[act]
                    sra = r[act]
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
                    erf_r = np.where(small, 0.0, special.erf(ua) / sra)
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
        if part == "full":
            base = np.where(nz, inv_4pi / r, 0.0)
            if spec.family == "laplace":
                return base
            if spec.family == "yukawa":
                return base * np.exp(-spec.param * r)
            return base * np.exp(1j * spec.param * r)

        assert sigma is not None
        u = r_true / sigma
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
                ra = r_true[act]
                sra = r[act]
                small = ra < 1e-3 * sigma
                us2 = np.where(small, ua * ua, 0.0)
                lim = (1.0 / (2.0 * (math.pi**1.5) * sigma)) * (
                    1.0 - us2 / 3.0 + 0.1 * us2 * us2 - (us2**3) / 42.0
                )
                out[act] = np.where(
                    small, lim, inv_4pi * special.erf(ua) / sra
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
                ra = r_true[act]
                sra = r[act]
                r2a = r2[act]
                small = ra < 1e-3 * sigma
                env = np.exp(-(ua * ua + a_par * a_par))
                a_m = env * special.erfcx(ua - a_par)
                a_p = env * special.erfcx(ua + a_par)
                g_s = np.where(small, 0.0, (0.5 * inv_4pi) * (a_m + a_p) / sra)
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
            ra = r_true[act]
            sra = r[act]
            small = ra < 1e-3 * sigma
            us2 = np.where(small, ua * ua, 0.0)
            re_lim = (
                (1.0 / (2.0 * (math.pi**1.5) * sigma))
                * (1.0 - us2 / 3.0 + 0.1 * us2 * us2)
                * np.cos(k_w * ra)
            )
            re_val[act] = np.where(
                small,
                re_lim,
                inv_4pi * special.erf(ua) * np.cos(k_w * ra) / sra,
            )
        im_val = (inv_4pi * k_w) * np.sinc((k_w / math.pi) * r_true)
        return re_val + 1j * im_val

    # Scalar double layer: (-G'(r)/r) * ((x - y) . n(y))
    if normals is None:
        raise ValueError("normals array is required for double-layer kernel")
    ndot = dx * normals[..., 0] + dy * normals[..., 1] + dz * normals[..., 2]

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
    u = r_true / sigma

    if spec.family == "laplace":
        u_cut = 6.5
        if part == "short":
            out = np.zeros_like(r)
            act = nz & (u < u_cut)
            if np.any(act):
                ua = u[act]
                fac = special.erfc(ua) + (2.0 / sqrt_pi) * ua * np.exp(-(ua * ua))
                out[act] = inv_4pi * ndot[act] * fac / (r[act] * safe_r2[act])
            return out
        out = np.where(nz, inv_4pi * ndot / (r * safe_r2), 0.0)
        act = u < u_cut
        if np.any(act):
            ua = u[act]
            ra = r_true[act]
            sra = r[act]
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
                small, lim, inv_4pi * nda * fac_l / (sra * r2a)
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
            ra = r_true[act]
            sra = r[act]
            r2a = safe_r2[act]
            nda = ndot[act]
            small = ra < 2e-3 * sigma
            env = np.exp(-(ua * ua + a_par * a_par))
            a_m = env * special.erfcx(ua - a_par)
            a_p = env * special.erfcx(ua + a_par)
            fac_s = (
                (a_m + a_p)
                + (kap * sra) * (a_m - a_p)
                + (4.0 / sqrt_pi) * ua * env
            )
            k_s = np.where(
                small, 0.0, (0.5 * inv_4pi) * nda * fac_s / (sra * r2a)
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
    kr = k_w * r_true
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
        ra = r_true[act]
        sra = r[act]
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
            small, re_lim, inv_4pi * nda * fac_re_l / (sra * r2a)
        )
    small_im = r_true < 2e-3 * sigma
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


def greens_boundary_data_3d(
    nodes: np.ndarray,
    normals: np.ndarray,
    spec: BBQKernelSpec,
    source_pt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact interior-regular PDE boundary data ``(u, du/dn)``."""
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
