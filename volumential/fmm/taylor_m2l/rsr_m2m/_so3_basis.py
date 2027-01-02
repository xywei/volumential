# SPDX-License-Identifier: MIT
"""Orthonormal (L^2, L_z) spherical-Legendre basis for 3D isotropic PDEs."""

from __future__ import annotations

import math
from dataclasses import make_dataclass
from typing import Any

import numpy as np
from scipy.special import spherical_in, spherical_jn

from volumential.fmm.taylor_m2l import basis as _tb
from volumential.fmm.taylor_m2l.basis._polynomial import _unpack_coords


R_CUBE_CIRCUM: float = math.sqrt(3.0) / 2.0
R_DIAG_SHIFT: float = math.sqrt(3.0) / 4.0
BETA_BODY_DIAG: float = math.acos(1.0 / math.sqrt(3.0))
_COLLOC_RADII: tuple[float, float] = (0.72, 0.48)
_SHIFT_RADII: tuple[float, float] = (0.50, 0.37)
_SHIFT_RADII_ORDER4: tuple[float, float] = (0.82, 0.55)
AXIAL_OCTANT_SHIFT: float = 0.25
RSR_SUPPORTED_KINDS: tuple[str, ...] = (
    "laplace", "yukawa", "helmholtz", "biharmonic", "modified_biharmonic",
)
AUTO_RSR_ORDER_THRESHOLD: int = 10
AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD: int = 8
_SO3_CACHE: dict[tuple[Any, ...], Any] = {}

class SO3BasisSpec(make_dataclass("_SO3Base", [
    ("order", int), ("pde_order", int), ("kind", str), ("param_b", float),
    ("radial_c0", np.ndarray), ("radial_c10", np.ndarray | None),
    ("radial_c11", np.ndarray | None),
    *((n, np.ndarray) for n in (
        "mode_ell", "mode_m", "mode_cs", "mode_branch",
        "parities", "degrees", "b_norms",
    )),
    ("rho", float, _tb.DEFAULT_RHO), ("dim", int, 3),
    ("basis_kind", str, "legendre"), ("is_complex", bool, False),
    ("is_so3", bool, True),
], frozen=True)):
    """Strictly :math:`SO(3)`-covariant :math:`(L^2, L_z)` basis for 3D PDEs."""

    @property
    def n_modes(self) -> int:
        """Total number of PDE-conforming :math:`(L^2, L_z)` basis modes."""
        return int(self.mode_ell.size)
    @property
    def has_full_orthant_parity(self) -> bool:
        """Always ``True`` for 3D isotropic :math:`(L^2, L_z)` bases."""
        return True

def _so3_branches(p: int, po: int) -> tuple[tuple[int, int], ...]:
    return ((0, p), (1, p - 2)) if (po == 4 and p >= 2) else ((0, p),)

def _eval_raw_radial(
    branch: int, ell: int, r: np.ndarray, kind: str, param_b: float
) -> np.ndarray:
    if branch == 0:
        if kind in ("laplace", "biharmonic", "modified_biharmonic") or (
            kind in ("helmholtz", "yukawa") and param_b <= 1e-14
        ):
            return np.asarray((r / R_CUBE_CIRCUM) ** ell, float)
        if kind in ("helmholtz", "yukawa"):
            fn = spherical_jn if kind == "helmholtz" else spherical_in
            return np.asarray(fn(ell, param_b * r), float)
        raise ValueError(f"unsupported SO(3) PDE kind={kind!r}")
    if kind == "biharmonic" or (kind == "modified_biharmonic" and param_b <= 1e-3):
        return np.asarray((r / R_CUBE_CIRCUM) ** (ell + 2), float)
    if kind == "modified_biharmonic":
        return np.asarray(spherical_in(ell, param_b * r), float)
    raise ValueError(f"branch 1 only defined for 4th-order PDEs, got {kind!r}")

def _eval_basis_radial(
    basis: SO3BasisSpec, ell: int, branch: int, r: np.ndarray
) -> np.ndarray:
    f0 = _eval_raw_radial(0, ell, r, basis.kind, basis.param_b)
    if branch == 0:
        return float(basis.radial_c0[ell]) * f0
    assert basis.radial_c10 is not None and basis.radial_c11 is not None
    return (
        float(basis.radial_c10[ell]) * f0
        + float(basis.radial_c11[ell])
        * _eval_raw_radial(1, ell, r, basis.kind, basis.param_b)
    )

def _radial_gram_inverses(
    basis: SO3BasisSpec, radii: np.ndarray, is_order4: bool
) -> dict[int, np.ndarray]:
    out, p = {}, basis.order
    for ell in range(p + 1):
        v0 = _eval_basis_radial(basis, ell, 0, radii)
        if not is_order4 or ell > p - 2:
            out[ell] = np.array([[1.0 / max(float(v0 @ v0), 1e-300)]])
        else:
            v1 = _eval_basis_radial(basis, ell, 1, radii)
            d01 = float(v0 @ v1)
            out[ell] = np.linalg.inv(
                np.array([[float(v0 @ v0), d01], [d01, float(v1 @ v1)]])
            )
    return out

def _quantize_param(val: float) -> float:
    return _tb._quantize(val, eps=1e-14, sig=12)

def build_so3_basis(
    order: int, *, kind: str = "laplace", param_b: float = 0.0
) -> SO3BasisSpec:
    """Return cached strictly :math:`SO(3)`-covariant :class:`SO3BasisSpec`."""
    p, kn, pk = int(order), str(kind).strip().lower(), _quantize_param(param_b)
    if p < 1 or kn not in RSR_SUPPORTED_KINDS:
        raise ValueError(f"invalid SO(3) basis: order={order!r}, kind={kind!r}")
    if (hit := _SO3_CACHE.get((p, kn, pk))) is not None:
        return hit
    po = 4 if kn in ("biharmonic", "modified_biharmonic") else 2
    r_ref, rc0 = np.array([R_CUBE_CIRCUM, 0.5]), np.empty(p + 1)
    rc10 = np.zeros(max(p - 1, 0)) if po == 4 else None
    rc11 = np.zeros(max(p - 1, 0)) if po == 4 else None
    for ell in range(p + 1):
        v0 = _eval_raw_radial(0, ell, r_ref, kn, pk)
        rc0[ell] = 1.0 / max(float(np.linalg.norm(v0)), 1e-300)
        if po == 4 and ell <= p - 2:
            assert rc10 is not None and rc11 is not None
            q0, v1 = rc0[ell] * v0, _eval_raw_radial(1, ell, r_ref, kn, pk)
            proj = float(q0 @ v1)
            in1 = 1.0 / max(float(np.linalg.norm(v1 - proj * q0)), 1e-300)
            rc10[ell], rc11[ell] = -proj * rc0[ell] * in1, in1
    rows = []
    for br, max_l in _so3_branches(p, po):
        for ell in range(max_l + 1):
            deg = ell + 2 * br
            rows.append((ell, 0, 0, br, (ell & 1) << 2, deg))
            for m in range(1, ell + 1):
                pz = (ell - m) & 1
                rows.append((ell, m, 0, br, (m & 1) | (pz << 2), deg))
                rows.append((ell, m, 1, br, ((m - 1) & 1) | 2 | (pz << 2), deg))
    cols = tuple(np.ascontiguousarray([r[i] for r in rows], np.int32)
                 for i in range(6))
    bn = np.ones(len(rows))
    _tb._freeze(rc0, rc10, rc11, *cols, bn)
    res = SO3BasisSpec(p, po, kn, pk, rc0, rc10, rc11, *cols, bn)
    return _tb._cache_put(_SO3_CACHE, (p, kn, pk), res)

def _eval_real_ylm_table(
    max_order: int, theta: np.ndarray, phi: np.ndarray
) -> list[np.ndarray]:
    from volumential.fmm.pde_recurrence import eval_laplace_3d

    p, st = int(max_order), np.sin(theta)
    pts = np.column_stack((st * np.cos(phi), st * np.sin(phi), np.cos(theta)))
    sh = eval_laplace_3d(pts, p, radius=1.0, normalization="schmidt")
    assert isinstance(sh, np.ndarray)
    out = []
    for ell in range(p + 1):
        nl = math.sqrt((2.0 * ell + 1.0) / (4.0 * math.pi))
        sgn = np.full(2 * ell + 1, nl)
        for m in range(1, ell + 1, 2):
            sgn[2 * m - 1 : 2 * m + 1] = -nl
        out.append(np.array(sh[:, ell * ell : (ell + 1) ** 2], float) * sgn[None])
    return out

def eval_so3_basis(
    basis: SO3BasisSpec, x: np.ndarray, y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate :class:`SO3BasisSpec` at 3D box coordinates in ``[-1/2, 1/2]^3``."""
    xc, yc, zc = _unpack_coords(3, x, y, z, label="eval_so3_basis")
    r = np.sqrt(xc * xc + yc * yc + zc * zc)
    th = np.arccos(np.clip(zc / np.maximum(r, 1e-300), -1.0, 1.0))
    yl = _eval_real_ylm_table(basis.order, th, np.arctan2(yc, xc))
    out, col = np.empty((int(xc.size), basis.n_modes)), 0
    for br, max_l in _so3_branches(basis.order, basis.pde_order):
        for ell in range(max_l + 1):
            sz = 2 * ell + 1
            out[:, col : col + sz] = (
                _eval_basis_radial(basis, ell, br, r)[:, None] * yl[ell]
            )
            col += sz
    return np.ascontiguousarray(out, float)
