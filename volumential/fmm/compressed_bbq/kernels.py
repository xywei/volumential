# SPDX-License-Identifier: MIT
"""Unified PDE kernel specification and exact C^infty Windowed-DMK splitting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import special

from volumential.kernels.registry import (
    KernelSpec as CanonicalKernelSpec,
    resolve_kernel,
)


KernelFamily = str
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

_INV_4PI: float = 1.0 / (4.0 * math.pi)
_INV_8PI: float = 1.0 / (8.0 * math.pi)
_SQRT_PI: float = math.sqrt(math.pi)
_PI_32: float = math.pi**1.5


@dataclass(frozen=True)
class BBQKernelSpec:
    """Unified PDE kernel specification for 3D Compressed BBQ layer potentials."""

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

    def canonical_spec(self) -> CanonicalKernelSpec:
        """Return canonical :class:`~volumential.kernels.registry.KernelSpec`."""
        return resolve_kernel("stokes" if self.is_stokeslet else str(self.family))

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
        """Whether the windowed short-range kernel is complex (always False)."""
        return False

    @property
    def n_components(self) -> int:
        """Number of scalar kernel matrix channels (6 symmetric for Stokeslet)."""
        return 6 if self.is_stokeslet else 1


def _yukawa_erfc_terms(
    ua: np.ndarray, a_par: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(env, a_minus, a_plus)`` for Yukawa Ewald splitting."""
    env = np.exp(-(ua * ua + a_par * a_par))
    return env, env * special.erfcx(ua - a_par), env * special.erfcx(ua + a_par)


def _yukawa_lim0(sigma: float, kap: float, a_par: float) -> float:
    """Return the smooth ``r -> 0`` limit of ``G_long`` for Yukawa."""
    return (1.0 / (2.0 * _PI_32 * sigma)) * math.exp(
        -(a_par * a_par)
    ) - _INV_4PI * kap * float(special.erfc(a_par))


def _eval_stokeslet_window(
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    r_true: np.ndarray,
    r: np.ndarray,
    safe_r2: np.ndarray,
    nz: np.ndarray,
    part: str,
    sigma: float | None,
) -> np.ndarray:
    """Evaluate full, short, or long 6-channel symmetric 3D Stokeslet tensor."""
    if part == "full":
        c_iso = np.where(nz, _INV_8PI / r, 0.0)
        c_dyad = np.where(nz, _INV_8PI / (r * safe_r2), 0.0)
    else:
        assert sigma is not None
        u = r_true / sigma
        if part == "short":
            c_iso, c_dyad = np.zeros_like(r), np.zeros_like(r)
            act = nz & (u < 6.5)
            if np.any(act):
                ua = u[act]
                ga = (2.0 / (_SQRT_PI * sigma)) * np.exp(-(ua * ua))
                erfc_r = special.erfc(ua) / r[act]
                c_iso[act] = _INV_8PI * (erfc_r - ga)
                c_dyad[act] = _INV_8PI * (erfc_r + ga) / safe_r2[act]
        else:
            c_iso = np.where(nz, _INV_8PI / r, 0.0)
            c_dyad = np.where(nz, _INV_8PI / (r * safe_r2), 0.0)
            act = u < 6.5
            if np.any(act):
                ua, ra = u[act], r_true[act]
                small = ra < 1e-3 * sigma
                us2 = np.where(small, ua * ua, 0.0)
                c_iso_s = (1.0 / (2.0 * _PI_32 * sigma)) * (
                    1.0 - (2.0 / 3.0) * us2 + 0.3 * us2 * us2
                )
                c_dyad_s = (1.0 / (6.0 * _PI_32 * sigma**3)) * (
                    1.0 - 0.6 * us2 + (3.0 / 14.0) * us2 * us2
                )
                ga = (2.0 / (_SQRT_PI * sigma)) * np.exp(-(ua * ua))
                erf_r = np.where(small, 0.0, special.erf(ua) / r[act])
                c_iso[act] = np.where(small, c_iso_s, _INV_8PI * (erf_r + ga))
                c_dyad[act] = np.where(
                    small, c_dyad_s, _INV_8PI * (erf_r - ga) / safe_r2[act]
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


def _eval_scalar_sl_window(
    spec: BBQKernelSpec,
    r_true: np.ndarray,
    r: np.ndarray,
    r2: np.ndarray,
    nz: np.ndarray,
    part: str,
    sigma: float | None,
) -> np.ndarray:
    """Evaluate full, short, or long scalar single-layer kernel."""
    if part == "full":
        base = np.where(nz, _INV_4PI / r, 0.0)
        if spec.family == "laplace":
            return base
        return base * np.exp(
            (-spec.param if spec.family == "yukawa" else 1j * spec.param) * r
        )

    assert sigma is not None
    u = r_true / sigma
    if spec.family == "laplace":
        if part == "short":
            out = np.zeros_like(r)
            act = nz & (u < 6.5)
            if np.any(act):
                out[act] = _INV_4PI * special.erfc(u[act]) / r[act]
            return out
        out = np.where(nz, _INV_4PI / r, 0.0)
        act = u < 6.5
        if np.any(act):
            ua, small = u[act], r_true[act] < 1e-3 * sigma
            us2 = np.where(small, ua * ua, 0.0)
            lim = (1.0 / (2.0 * _PI_32 * sigma)) * (
                1.0 - us2 / 3.0 + 0.1 * us2 * us2 - (us2**3) / 42.0
            )
            out[act] = np.where(small, lim, _INV_4PI * special.erf(ua) / r[act])
        return out

    if spec.family == "yukawa":
        kap, a_par = spec.param, 0.5 * spec.param * sigma
        u_cut = 6.5 + a_par
        if part == "short":
            out = np.zeros_like(r)
            act = nz & (u < u_cut)
            if np.any(act):
                _, am, ap = _yukawa_erfc_terms(u[act], a_par)
                out[act] = (0.5 * _INV_4PI) * (am + ap) / r[act]
            return out
        out = np.where(nz, _INV_4PI * np.exp(-kap * r) / r, 0.0)
        act = u < u_cut
        if np.any(act):
            ua, small = u[act], r_true[act] < 1e-3 * sigma
            _, am, ap = _yukawa_erfc_terms(ua, a_par)
            g_s = np.where(small, 0.0, (0.5 * _INV_4PI) * (am + ap) / r[act])
            lim0 = _yukawa_lim0(sigma, kap, a_par)
            c2 = (
                kap * kap * lim0 - math.exp(-(a_par * a_par)) / (_PI_32 * sigma**3)
            ) / 6.0
            out[act] = np.where(small, lim0 + c2 * r2[act], out[act] - g_s)
        return out

    k_w = spec.param
    if part == "short":
        out = np.zeros_like(r)
        act = nz & (u < 6.5)
        if np.any(act):
            ra = r[act]
            out[act] = _INV_4PI * special.erfc(u[act]) * np.cos(k_w * ra) / ra
        return out
    re_val = np.where(nz, _INV_4PI * np.cos(k_w * r) / r, 0.0)
    act = u < 6.5
    if np.any(act):
        ua, ra = u[act], r_true[act]
        small = ra < 1e-3 * sigma
        us2 = np.where(small, ua * ua, 0.0)
        re_lim = (
            (1.0 / (2.0 * _PI_32 * sigma))
            * (1.0 - us2 / 3.0 + 0.1 * us2 * us2)
            * np.cos(k_w * ra)
        )
        re_val[act] = np.where(
            small, re_lim, _INV_4PI * special.erf(ua) * np.cos(k_w * ra) / r[act]
        )
    return re_val + 1j * (_INV_4PI * k_w) * np.sinc((k_w / math.pi) * r_true)


def _eval_scalar_dl_window(
    spec: BBQKernelSpec,
    ndot: np.ndarray,
    r_true: np.ndarray,
    r: np.ndarray,
    safe_r2: np.ndarray,
    nz: np.ndarray,
    part: str,
    sigma: float | None,
) -> np.ndarray:
    """Evaluate full, short, or long scalar double-layer kernel."""
    if part == "full":
        base = np.where(nz, _INV_4PI * ndot / (r * safe_r2), 0.0)
        if spec.family == "laplace":
            return base
        kr = spec.param * r
        return base * (
            (1.0 + kr) * np.exp(-kr)
            if spec.family == "yukawa"
            else (1.0 - 1j * kr) * np.exp(1j * kr)
        )

    assert sigma is not None
    u = r_true / sigma
    if spec.family == "laplace":
        if part == "short":
            out = np.zeros_like(r)
            act = nz & (u < 6.5)
            if np.any(act):
                ua = u[act]
                fac = special.erfc(ua) + (2.0 / _SQRT_PI) * ua * np.exp(-(ua * ua))
                out[act] = _INV_4PI * ndot[act] * fac / (r[act] * safe_r2[act])
            return out
        out = np.where(nz, _INV_4PI * ndot / (r * safe_r2), 0.0)
        act = u < 6.5
        if np.any(act):
            ua, nda, small = u[act], ndot[act], r_true[act] < 2e-3 * sigma
            us2 = np.where(small, ua * ua, 0.0)
            lim = (
                nda
                / (3.0 * _PI_32 * sigma**3)
                * (1.0 - 0.6 * us2 + (3.0 / 14.0) * us2 * us2)
            )
            fac_l = special.erf(ua) - (2.0 / _SQRT_PI) * ua * np.exp(-(ua * ua))
            out[act] = np.where(
                small, lim, _INV_4PI * nda * fac_l / (r[act] * safe_r2[act])
            )
        return out

    if spec.family == "yukawa":
        kap, a_par = spec.param, 0.5 * spec.param * sigma
        u_cut = 6.5 + a_par
        if part == "short":
            out = np.zeros_like(r)
            act = nz & (u < u_cut)
            if np.any(act):
                ua, ra = u[act], r[act]
                env, am, ap = _yukawa_erfc_terms(ua, a_par)
                fac_s = (
                    (am + ap) + (kap * ra) * (am - ap) + (4.0 / _SQRT_PI) * ua * env
                )
                out[act] = (0.5 * _INV_4PI) * ndot[act] * fac_s / (ra * safe_r2[act])
            return out
        kr_all = kap * r
        out = np.where(
            nz,
            _INV_4PI * ndot * (1.0 + kr_all) * np.exp(-kr_all) / (r * safe_r2),
            0.0,
        )
        act = u < u_cut
        if np.any(act):
            ua, sra, nda, small = (
                u[act],
                r[act],
                ndot[act],
                r_true[act] < 2e-3 * sigma,
            )
            env, am, ap = _yukawa_erfc_terms(ua, a_par)
            fac_s = (am + ap) + (kap * sra) * (am - ap) + (4.0 / _SQRT_PI) * ua * env
            k_s = np.where(
                small, 0.0, (0.5 * _INV_4PI) * nda * fac_s / (sra * safe_r2[act])
            )
            lim0 = _yukawa_lim0(sigma, kap, a_par)
            neg_2c2 = (
                math.exp(-(a_par * a_par)) / (_PI_32 * sigma**3) - kap * kap * lim0
            ) / 3.0
            out[act] = np.where(small, nda * neg_2c2, out[act] - k_s)
        return out

    k_w = spec.param
    if part == "short":
        out = np.zeros_like(r)
        act = nz & (u < 6.5)
        if np.any(act):
            ua, ra = u[act], r[act]
            kra, erfc_u = k_w * ra, special.erfc(ua)
            fac_s = (erfc_u + (2.0 / _SQRT_PI) * ua * np.exp(-(ua * ua))) * np.cos(
                kra
            ) + kra * erfc_u * np.sin(kra)
            out[act] = _INV_4PI * ndot[act] * fac_s / (ra * safe_r2[act])
        return out
    kr = k_w * r_true
    cos_kr, sin_kr = np.cos(kr), np.sin(kr)
    re_val = np.where(
        nz, _INV_4PI * ndot * (cos_kr + kr * sin_kr) / (r * safe_r2), 0.0
    )
    act = u < 6.5
    if np.any(act):
        ua, nda, small = u[act], ndot[act], r_true[act] < 2e-3 * sigma
        erf_u = special.erf(ua)
        fac_l = (erf_u - (2.0 / _SQRT_PI) * ua * np.exp(-(ua * ua))) * cos_kr[
            act
        ] + kr[act] * erf_u * sin_kr[act]
        re_lim = (
            nda
            * _INV_4PI
            * (
                4.0 / (3.0 * _SQRT_PI * sigma**3)
                + 2.0 * k_w * k_w / (_SQRT_PI * sigma)
            )
        )
        re_val[act] = np.where(
            small, re_lim, _INV_4PI * nda * fac_l / (r[act] * safe_r2[act])
        )
    im_lim = ndot * _INV_4PI * (k_w**3 / 3.0) * (1.0 - 0.1 * kr * kr + kr**4 / 280.0)
    im_val = np.where(
        r_true < 2e-3 * sigma,
        im_lim,
        _INV_4PI * ndot * (sin_kr - kr * cos_kr) / (r * safe_r2),
    )
    return re_val + 1j * im_val


def eval_windowed_kernel(
    diff: np.ndarray,
    normals: np.ndarray | None,
    spec: BBQKernelSpec,
    *,
    part: Literal["full", "short", "long"] = "full",
    sigma: float | None = None,
) -> np.ndarray:
    """Evaluate full, windowed short-range, or smooth long-range 3D kernel."""
    if part != "full" and (sigma is None or sigma <= 0.0):
        raise ValueError("sigma > 0 is required for part='short' or 'long'")
    dx, dy, dz = diff[..., 0], diff[..., 1], diff[..., 2]
    r2 = dx * dx + dy * dy + dz * dz
    nz = r2 > 1e-28
    r_true = np.sqrt(r2)
    safe_r2 = np.where(nz, r2, 1.0)
    r = np.where(nz, r_true, 1.0)
    if spec.is_stokeslet:
        return _eval_stokeslet_window(
            dx, dy, dz, r_true, r, safe_r2, nz, part, sigma
        )
    if not spec.is_double:
        return _eval_scalar_sl_window(spec, r_true, r, r2, nz, part, sigma)
    if normals is None:
        raise ValueError("normals array is required for double-layer kernel")
    ndot = dx * normals[..., 0] + dy * normals[..., 1] + dz * normals[..., 2]
    return _eval_scalar_dl_window(spec, ndot, r_true, r, safe_r2, nz, part, sigma)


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
    if spec.family == "laplace":
        return _INV_4PI / r, -_INV_4PI * rdotn / (r**3)
    if spec.family == "yukawa":
        kr = spec.param * r
        em = _INV_4PI * np.exp(-kr) / r
        return em, -em * (1.0 + kr) * rdotn / (r * r)
    if spec.family == "helmholtz":
        kr = spec.param * r
        ep = _INV_4PI * np.exp(1j * kr) / r
        return ep, -ep * (1.0 - 1j * kr) * rdotn / (r * r)
    raise ValueError("greens_boundary_data_3d is defined for scalar PDEs only")
