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

VALID_KERNEL_FAMILIES: frozenset[str] = frozenset(
    {"laplace", "yukawa", "helmholtz", "stokeslet"}
)
VALID_LAYER_KINDS: frozenset[str] = frozenset({"single", "double", "stokeslet"})
VALID_SETUP_MODES: frozenset[str] = frozenset({"proxy_row_id", "full_dense_svd"})
VALID_PAIR_KINDS: frozenset[str] = frozenset(
    {"edge_sharing", "vertex_sharing", "near_non_touching"}
)
_I4P, _I8P = 1.0 / (4.0 * math.pi), 1.0 / (8.0 * math.pi)
_SPI, _P32 = math.sqrt(math.pi), math.pi**1.5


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


def _yuk_ewald(
    ua: np.ndarray, ap: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(env, a_minus, a_plus)`` for Yukawa Ewald splitting."""
    env = np.exp(-(ua * ua + ap * ap))
    return env, env * special.erfcx(ua - ap), env * special.erfcx(ua + ap)


def _eval_stokeslet_window(
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, rt: np.ndarray,
    r: np.ndarray, sr2: np.ndarray, nz: np.ndarray, part: str, sig: float | None,
) -> np.ndarray:
    """Evaluate full, short, or long 6-channel symmetric 3D Stokeslet tensor."""
    if part == "short":
        assert sig is not None
        u, ci, cd = rt / sig, np.zeros_like(r), np.zeros_like(r)
        act = nz & (u < 6.5)
        if np.any(act):
            ua = u[act]
            ga = (2.0 / (_SPI * sig)) * np.exp(-(ua * ua))
            er = special.erfc(ua) / r[act]
            ci[act], cd[act] = _I8P * (er - ga), _I8P * (er + ga) / sr2[act]
    else:
        ci, cd = np.where(nz, _I8P / r, 0.0), np.where(nz, _I8P / (r * sr2), 0.0)
        if part == "long":
            assert sig is not None
            u = rt / sig
            act = u < 6.5
            if np.any(act):
                ua, sm = u[act], rt[act] < 1e-3 * sig
                u2 = np.where(sm, ua * ua, 0.0)
                cis = (1.0 - (2 / 3) * u2 + 0.3 * u2 * u2) / (2.0 * _P32 * sig)
                cds = (1.0 - 0.6 * u2 + (3 / 14) * u2 * u2) / (6.0 * _P32 * sig**3)
                ga = (2.0 / (_SPI * sig)) * np.exp(-(ua * ua))
                er = np.where(sm, 0.0, special.erf(ua) / r[act])
                ci[act] = np.where(sm, cis, _I8P * (er + ga))
                cd[act] = np.where(sm, cds, _I8P * (er - ga) / sr2[act])
    return np.stack([
        ci + cd * dx * dx, cd * dx * dy, cd * dx * dz,
        ci + cd * dy * dy, cd * dy * dz, ci + cd * dz * dz,
    ], axis=0)


def _eval_scalar_window(
    spec: BBQKernelSpec, nd: np.ndarray | None, rt: np.ndarray, r: np.ndarray,
    r2: np.ndarray, sr2: np.ndarray, nz: np.ndarray, part: str, sig: float | None,
) -> np.ndarray:
    """Evaluate full, short, or long scalar single- or double-layer kernel."""
    fam, par, dl = spec.family, spec.param, spec.is_double
    ih, iy, ir3 = fam == "helmholtz", fam == "yukawa", 1.0 / (r * sr2)
    if part == "full":
        if not dl:
            b = np.where(nz, _I4P / r, 0.0)
            if fam == "laplace":
                return b
            return b * np.exp((-par if iy else 1j * par) * r)
        assert nd is not None
        b = np.where(nz, _I4P * nd * ir3, 0.0)
        if fam == "laplace":
            return b
        kr = par * r
        return b * (
            (1.0 + kr) * np.exp(-kr) if iy else (1.0 - 1j * kr) * np.exp(1j * kr)
        )
    assert sig is not None
    u = rt / sig
    if iy:
        ap, uc, kr = 0.5 * par * sig, 6.5 + 0.5 * par * sig, par * r
        if part == "short":
            out = np.zeros_like(r)
        elif not dl:
            out = np.where(nz, _I4P * np.exp(-kr) / r, 0.0)
        else:
            assert nd is not None
            out = np.where(nz, _I4P * nd * (1.0 + kr) * np.exp(-kr) * ir3, 0.0)
        act = (nz & (u < uc)) if part == "short" else (u < uc)
        if np.any(act):
            ua, ra = u[act], r[act]
            env, am, ap_ = _yuk_ewald(ua, ap)
            eap = math.exp(-(ap * ap))
            l0 = eap / (2.0 * _P32 * sig) - _I4P * par * float(special.erfc(ap))
            d3 = eap / (_P32 * sig**3) - par * par * l0
            if not dl:
                gs = (0.5 * _I4P) * (am + ap_) / ra
                out[act] = gs if part == "short" else np.where(
                    rt[act] < 1e-3 * sig, l0 - (d3 / 6.0) * r2[act], out[act] - gs
                )
            else:
                assert nd is not None
                nda = nd[act]
                fs = (am + ap_) + (par * ra) * (am - ap_) + (4.0 / _SPI) * ua * env
                ks = (0.5 * _I4P) * nda * fs * ir3[act]
                out[act] = ks if part == "short" else np.where(
                    rt[act] < 2e-3 * sig, nda * (d3 / 3.0), out[act] - ks
                )
        return out
    if part == "short":
        out, act = np.zeros_like(r), nz & (u < 6.5)
        if np.any(act):
            ua, ra = u[act], r[act]
            eu = special.erfc(ua)
            if not dl:
                v = _I4P * eu / ra
                out[act] = v * np.cos(par * ra) if ih else v
            else:
                assert nd is not None
                f0 = eu + (2.0 / _SPI) * ua * np.exp(-(ua * ua))
                fac = (
                    f0 * np.cos(par * ra) + (par * ra) * eu * np.sin(par * ra)
                    if ih else f0
                )
                out[act] = _I4P * nd[act] * fac * ir3[act]
        return out
    if not dl:
        rv = np.where(nz, _I4P * (np.cos(par * r) if ih else 1.0) / r, 0.0)
        act = u < 6.5
        if np.any(act):
            ua, ra, sm = u[act], rt[act], rt[act] < 1e-3 * sig
            u2 = np.where(sm, ua * ua, 0.0)
            poly = 1.0 - u2 / 3.0 + 0.1 * u2 * u2 - (0.0 if ih else (u2**3) / 42.0)
            lim, ev = poly / (2.0 * _P32 * sig), _I4P * special.erf(ua) / r[act]
            if ih:
                ck = np.cos(par * ra)
                lim, ev = lim * ck, ev * ck
            rv[act] = np.where(sm, lim, ev)
        return rv + 1j * (_I4P * par) * np.sinc((par / math.pi) * rt) if ih else rv
    assert nd is not None
    kr = par * rt
    ck, sk = (np.cos(kr), np.sin(kr)) if ih else (None, None)
    rv = np.where(
        nz,
        _I4P * nd * ((ck + kr * sk) if ih else 1.0) * ir3,  # type: ignore[operator]
        0.0,
    )
    act = u < 6.5
    if np.any(act):
        ua, nda, sm = u[act], nd[act], rt[act] < 2e-3 * sig
        eu = special.erf(ua)
        f0 = eu - (2.0 / _SPI) * ua * np.exp(-(ua * ua))
        if ih:
            assert ck is not None and sk is not None
            fl = f0 * ck[act] + kr[act] * eu * sk[act]
            lim = nda * _I4P * (
                4.0 / (3.0 * _SPI * sig**3) + 2.0 * par * par / (_SPI * sig)
            )
        else:
            u2 = np.where(sm, ua * ua, 0.0)
            fl = f0
            lim = (nda / (3.0 * _P32 * sig**3)) * (
                1.0 - 0.6 * u2 + (3.0 / 14.0) * u2 * u2
            )
        rv[act] = np.where(sm, lim, _I4P * nda * fl * ir3[act])
    if not ih:
        return rv
    assert ck is not None and sk is not None
    iml = nd * _I4P * (par**3 / 3.0) * (1.0 - 0.1 * kr * kr + kr**4 / 280.0)
    return rv + 1j * np.where(rt < 2e-3 * sig, iml, _I4P * nd * (sk - kr * ck) * ir3)


def eval_windowed_kernel(
    diff: np.ndarray, normals: np.ndarray | None, spec: BBQKernelSpec,
    *, part: Literal["full", "short", "long"] = "full", sigma: float | None = None,
) -> np.ndarray:
    """Evaluate full, windowed short-range, or smooth long-range 3D kernel."""
    if part != "full" and (sigma is None or sigma <= 0.0):
        raise ValueError("sigma > 0 is required for part='short' or 'long'")
    dx, dy, dz = diff[..., 0], diff[..., 1], diff[..., 2]
    r2 = dx * dx + dy * dy + dz * dz
    nz, rt = r2 > 1e-28, np.sqrt(r2)
    sr2, r = np.where(nz, r2, 1.0), np.where(nz, rt, 1.0)
    if spec.is_stokeslet:
        return _eval_stokeslet_window(dx, dy, dz, rt, r, sr2, nz, part, sigma)
    nd: np.ndarray | None = None
    if spec.is_double:
        if normals is None:
            raise ValueError("normals array is required for double-layer kernel")
        nd = dx * normals[..., 0] + dy * normals[..., 1] + dz * normals[..., 2]
    return _eval_scalar_window(spec, nd, rt, r, r2, sr2, nz, part, sigma)


def greens_boundary_data_3d(
    nodes: np.ndarray, normals: np.ndarray, spec: BBQKernelSpec, src: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact interior-regular PDE boundary data ``(u, du/dn)``."""
    df = nodes - src[None]
    r, rn = np.linalg.norm(df, axis=-1), np.sum(df * normals, axis=-1)
    if spec.family == "laplace":
        return _I4P / r, -_I4P * rn / (r**3)
    if spec.family in ("yukawa", "helmholtz"):
        kr, sg = spec.param * r, (-1.0 if spec.family == "yukawa" else 1j)
        v = _I4P * np.exp(sg * kr) / r
        return v, -v * (1.0 - sg * kr) * rn / (r * r)
    raise ValueError("greens_boundary_data_3d is defined for scalar PDEs only")
