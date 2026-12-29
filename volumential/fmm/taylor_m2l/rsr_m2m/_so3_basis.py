# SPDX-License-Identifier: MIT
"""Orthonormal (L^2, L_z) spherical-Legendre basis for 3D isotropic PDEs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import spherical_in, spherical_jn

from volumential.fmm.taylor_m2l.basis import DEFAULT_RHO


#: Circumradius of the unit cube ``[-1/2, 1/2]^3`` (:math:`\\sqrt{3}/2`).
R_CUBE_CIRCUM: float = math.sqrt(3.0) / 2.0

#: Canonical child-to-parent radial distance along body diagonal
#: (:math:`\\sqrt{3}/4`).
R_DIAG_SHIFT: float = math.sqrt(3.0) / 4.0

#: Polar angle :math:`\\beta_0 = \\arccos(1/\\sqrt{3})` of ``(1, 1, 1)/sqrt(3)``.
BETA_BODY_DIAG: float = math.acos(1.0 / math.sqrt(3.0))

#: Two concentric collocation radii inside ``[-1/2, 1/2]^3`` (strictly disjoint
#: for List 2, List 3, and List 4, resonance-free for Helmholtz).
_COLLOC_RADII: tuple[float, float] = (0.72, 0.48)

#: Two concentric normalization/projection radii for 2nd-order radial modes
#: and axial :math:`z`-shifts.
_SHIFT_RADII: tuple[float, float] = (0.50, 0.37)

#: Well-conditioned concentric radii for 4th-order (biharmonic / modified
#: biharmonic) radial Gram solves under unit-scale axial shifts.
_SHIFT_RADII_ORDER4: tuple[float, float] = (0.82, 0.55)

#: Canonical axial shift distance :math:`a = 1/4` along each coordinate axis
#: in the :math:`8 \\to 4 \\to 2 \\to 1` cyclic ``C · T_z`` collapse.
AXIAL_OCTANT_SHIFT: float = 0.25

#: Supported 3D isotropic PDE families for :class:`SO3BasisSpec` and RSR M2M/L2L.
RSR_SUPPORTED_KINDS: tuple[str, ...] = (
    "laplace",
    "yukawa",
    "helmholtz",
    "biharmonic",
    "modified_biharmonic",
)

#: Empirical breakeven order :math:`p^*` for real 3D isotropic PDEs above which
#: ``m2m_mode="auto"`` selects :math:`O(p^3)` ``"rotate_shift_rotate"`` over
#: :math:`O(p^4)` ``"dense_wh"`` (calibrated on 32 AVX-512 threads: 1.34x--1.49x
#: faster and 13.5x smaller tables at :math:`p = 10`, up to 39.7x faster and
#: 80.4x smaller tables at :math:`p = 48`).
AUTO_RSR_ORDER_THRESHOLD: int = 10

#: Empirical breakeven order :math:`p^*` for complex 3D Helmholtz above which
#: ``m2m_mode="auto"`` selects :math:`O(p^3)` ``"rotate_shift_rotate"``
#: (calibrated on 32 AVX-512 threads: 1.05x--1.25x faster and 10.4x smaller
#: tables at :math:`p = 8`, up to 48.8x faster at :math:`p = 48`).
AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD: int = 8


# ---------------------------------------------------------------------------
# 1. Orthonormal (L^2, L_z) Spherical-Legendre Basis for 3D Isotropic PDEs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SO3BasisSpec:
    """Strictly :math:`SO(3)`-covariant :math:`(L^2, L_z)` basis for a 3D
    isotropic constant-coefficient PDE.

    Mode ordering:

    - Branch ``0`` (``ell = 0..order``): ``(order + 1)**2`` modes ordered by
      ``ell`` and within each ``ell`` as ``[m=0, (1, cos), (1, sin), ...,
      (ell, cos), (ell, sin)]``.
    - Branch ``1`` (only when ``pde_order == 4``, ``ell = 0..order - 2``):
      ``(order - 1)**2`` orthogonalized second radial branch modes in the same
      ``(ell, m, cs)`` order.

    Every mode has exact :math:`B_3` octant parity ``parities`` and exact
    spatial inversion parity ``(-1)**mode_ell``.
    """

    order: int
    pde_order: int
    kind: str
    param_b: float
    # Radial coefficients:
    # - pde_order == 2: radial_c0 of shape (order + 1,)
    # - pde_order == 4: branch 0 uses radial_c0[l] * f0_l(r);
    #   branch 1 (l <= order-2) uses
    #   radial_c10[l] * f0_l(r) + radial_c11[l] * f1_l(r)
    radial_c0: np.ndarray
    radial_c10: np.ndarray | None
    radial_c11: np.ndarray | None
    mode_ell: np.ndarray
    mode_m: np.ndarray
    mode_cs: np.ndarray
    mode_branch: np.ndarray
    parities: np.ndarray
    degrees: np.ndarray
    b_norms: np.ndarray
    rho: float = DEFAULT_RHO
    dim: int = 3
    basis_kind: str = "legendre"
    is_complex: bool = False
    is_so3: bool = True

    @property
    def n_modes(self) -> int:
        """Total number of PDE-conforming :math:`(L^2, L_z)` basis modes."""
        return int(self.mode_ell.size)

    @property
    def has_full_orthant_parity(self) -> bool:
        """Always ``True`` for 3D isotropic :math:`(L^2, L_z)` bases."""
        return True


def _eval_raw_radial_branch0(
    ell: int, r: np.ndarray, kind: str, param_b: float
) -> np.ndarray:
    """Evaluate raw branch-0 radial function for angular momentum *ell*."""
    if kind in ("laplace", "biharmonic", "modified_biharmonic"):
        return np.asarray((r / R_CUBE_CIRCUM) ** ell, dtype=np.float64)
    if kind == "helmholtz":
        if param_b <= 1e-14:
            return np.asarray((r / R_CUBE_CIRCUM) ** ell, dtype=np.float64)
        return np.asarray(spherical_jn(ell, param_b * r), dtype=np.float64)
    if kind == "yukawa":
        if param_b <= 1e-14:
            return np.asarray((r / R_CUBE_CIRCUM) ** ell, dtype=np.float64)
        return np.asarray(spherical_in(ell, param_b * r), dtype=np.float64)
    raise ValueError(f"unsupported SO(3) PDE kind={kind!r}")


def _eval_raw_radial_branch1(
    ell: int, r: np.ndarray, kind: str, param_b: float
) -> np.ndarray:
    """Evaluate raw branch-1 radial function for 4th-order PDEs."""
    if kind == "biharmonic":
        return np.asarray((r / R_CUBE_CIRCUM) ** (ell + 2), dtype=np.float64)
    if kind == "modified_biharmonic":
        if param_b <= 1e-3:
            return np.asarray((r / R_CUBE_CIRCUM) ** (ell + 2), dtype=np.float64)
        return np.asarray(spherical_in(ell, param_b * r), dtype=np.float64)
    raise ValueError(f"branch 1 is only defined for 4th-order PDEs, got {kind!r}")


def _eval_basis_radial(
    basis: SO3BasisSpec, ell: int, branch: int, r: np.ndarray
) -> np.ndarray:
    """Evaluate normalized radial profile of mode ``(ell, branch)`` at radii *r*."""
    f0 = _eval_raw_radial_branch0(ell, r, basis.kind, basis.param_b)
    if branch == 0:
        return float(basis.radial_c0[ell]) * f0
    assert basis.radial_c10 is not None and basis.radial_c11 is not None
    f1 = _eval_raw_radial_branch1(ell, r, basis.kind, basis.param_b)
    return float(basis.radial_c10[ell]) * f0 + float(basis.radial_c11[ell]) * f1


def _quantize_param(val: float) -> float:
    """Quantize scalar PDE parameter for deterministic LRU caching."""
    v = float(val)
    if abs(v) < 1e-14:
        return 0.0
    return float(f"{v:.12g}")


@lru_cache(maxsize=256)
def _build_so3_basis_cached(
    order: int, kind: str, param_b_key: float
) -> SO3BasisSpec:
    """Build and cache an :class:`SO3BasisSpec`."""
    p = int(order)
    if p < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if kind not in RSR_SUPPORTED_KINDS:
        raise ValueError(
            f"unsupported kind={kind!r}; expected one of {RSR_SUPPORTED_KINDS}"
        )
    pde_order = 4 if kind in ("biharmonic", "modified_biharmonic") else 2
    r_ref_arr = np.array([R_CUBE_CIRCUM, 0.5], dtype=np.float64)

    radial_c0 = np.empty(p + 1, dtype=np.float64)
    radial_c10: np.ndarray | None = (
        np.zeros(max(p - 1, 0), dtype=np.float64) if pde_order == 4 else None
    )
    radial_c11: np.ndarray | None = (
        np.zeros(max(p - 1, 0), dtype=np.float64) if pde_order == 4 else None
    )

    for ell in range(p + 1):
        v0 = _eval_raw_radial_branch0(ell, r_ref_arr, kind, param_b_key)
        n0 = float(np.linalg.norm(v0))
        radial_c0[ell] = 1.0 / max(n0, 1e-300)
        if pde_order == 4 and ell <= p - 2:
            assert radial_c10 is not None and radial_c11 is not None
            q0 = radial_c0[ell] * v0
            v1 = _eval_raw_radial_branch1(ell, r_ref_arr, kind, param_b_key)
            proj = float(np.dot(q0, v1))
            w1 = v1 - proj * q0
            n1 = float(np.linalg.norm(w1))
            inv_n1 = 1.0 / max(n1, 1e-300)
            radial_c10[ell] = -proj * radial_c0[ell] * inv_n1
            radial_c11[ell] = inv_n1

    ells: list[int] = []
    ms: list[int] = []
    css: list[int] = []
    branches: list[int] = []
    pars: list[int] = []
    degs: list[int] = []

    def _append_branch(max_l: int, br: int) -> None:
        for ell in range(max_l + 1):
            deg_val = ell + (2 * br)
            # m = 0 (cos)
            ells.append(ell)
            ms.append(0)
            css.append(0)
            branches.append(br)
            pars.append((ell & 1) << 2)
            degs.append(deg_val)
            for m in range(1, ell + 1):
                pz = (ell - m) & 1
                # cos(m phi)
                ells.append(ell)
                ms.append(m)
                css.append(0)
                branches.append(br)
                pars.append((m & 1) | (0 << 1) | (pz << 2))
                degs.append(deg_val)
                # sin(m phi)
                ells.append(ell)
                ms.append(m)
                css.append(1)
                branches.append(br)
                pars.append(((m - 1) & 1) | (1 << 1) | (pz << 2))
                degs.append(deg_val)

    _append_branch(p, 0)
    if pde_order == 4 and p >= 2:
        _append_branch(p - 2, 1)

    mode_ell = np.ascontiguousarray(ells, dtype=np.int32)
    mode_m = np.ascontiguousarray(ms, dtype=np.int32)
    mode_cs = np.ascontiguousarray(css, dtype=np.int32)
    mode_branch = np.ascontiguousarray(branches, dtype=np.int32)
    parities = np.ascontiguousarray(pars, dtype=np.int32)
    degrees = np.ascontiguousarray(degs, dtype=np.int32)
    b_norms = np.ones(mode_ell.size, dtype=np.float64)

    for arr in (
        radial_c0,
        mode_ell,
        mode_m,
        mode_cs,
        mode_branch,
        parities,
        degrees,
        b_norms,
    ):
        arr.setflags(write=False)
    if radial_c10 is not None and radial_c11 is not None:
        radial_c10.setflags(write=False)
        radial_c11.setflags(write=False)

    return SO3BasisSpec(
        order=p,
        pde_order=pde_order,
        kind=kind,
        param_b=param_b_key,
        radial_c0=radial_c0,
        radial_c10=radial_c10,
        radial_c11=radial_c11,
        mode_ell=mode_ell,
        mode_m=mode_m,
        mode_cs=mode_cs,
        mode_branch=mode_branch,
        parities=parities,
        degrees=degrees,
        b_norms=b_norms,
    )


def build_so3_basis(
    order: int,
    *,
    kind: str = "laplace",
    param_b: float = 0.0,
) -> SO3BasisSpec:
    """Return cached strictly :math:`SO(3)`-covariant :class:`SO3BasisSpec`."""
    return _build_so3_basis_cached(
        int(order), str(kind).strip().lower(), _quantize_param(param_b)
    )


def _eval_real_ylm_table(
    max_order: int, theta: np.ndarray, phi: np.ndarray
) -> list[np.ndarray]:
    """Evaluate real normalized spherical harmonics ``Y_l`` for ``l = 0..max_order``.

    Backed by Wave-14d's trig-free Cartesian 3-term solid-harmonic recurrence
    (:func:`~volumential.fmm.pde_recurrence.recurrences.eval_laplace_3d` with
    ``normalization="schmidt"``), avoiding slow ``sph_harm_y`` calls while
    preserving exact Condon--Shortley phases and orthonormal scaling.

    Returns a list of arrays where entry ``l`` has shape ``(N, 2*l + 1)`` in
    canonical ``[m=0, (1,cos), (1,sin), ..., (l,cos), (l,sin)]`` order.
    """
    from volumential.fmm.pde_recurrence import eval_laplace_3d

    p = int(max_order)
    sin_th = np.sin(theta)
    unit_pts = np.column_stack(
        (sin_th * np.cos(phi), sin_th * np.sin(phi), np.cos(theta))
    )
    sh = eval_laplace_3d(unit_pts, p, radius=1.0, normalization="schmidt")
    assert isinstance(sh, np.ndarray)
    out: list[np.ndarray] = []
    for ell in range(p + 1):
        sz = 2 * ell + 1
        base = ell * ell
        norm_l = math.sqrt((2.0 * ell + 1.0) / (4.0 * math.pi))
        blk = np.array(sh[:, base : base + sz], dtype=np.float64, copy=True)
        blk[:, 0] *= norm_l
        for m in range(1, ell + 1):
            sc = norm_l if (m & 1) == 0 else -norm_l
            blk[:, 2 * m - 1] *= sc
            blk[:, 2 * m] *= sc
        out.append(blk)
    return out


def eval_so3_basis(
    basis: SO3BasisSpec,
    x: np.ndarray,
    y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate :class:`SO3BasisSpec` at 3D box coordinates in
    :math:`[-\\tfrac{1}{2}, \\tfrac{1}{2}]^3`.
    """
    if y is None or z is None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("eval_so3_basis requires (x, y, z) or (N, 3)")
        xc, yc, zc = arr[:, 0], arr[:, 1], arr[:, 2]
    else:
        xc = np.asarray(x, dtype=np.float64).ravel()
        yc = np.asarray(y, dtype=np.float64).ravel()
        zc = np.asarray(z, dtype=np.float64).ravel()

    n_pts = int(xc.size)
    r = np.sqrt(xc * xc + yc * yc + zc * zc)
    theta = np.arccos(np.clip(zc / np.maximum(r, 1e-300), -1.0, 1.0))
    phi = np.arctan2(yc, xc)
    y_by_l = _eval_real_ylm_table(basis.order, theta, phi)

    out = np.empty((n_pts, basis.n_modes), dtype=np.float64)
    col = 0
    for ell in range(basis.order + 1):
        sz = 2 * ell + 1
        rv = _eval_basis_radial(basis, ell, 0, r)
        out[:, col : col + sz] = rv[:, None] * y_by_l[ell]
        col += sz
    if basis.pde_order == 4 and basis.order >= 2:
        for ell in range(basis.order - 1):
            sz = 2 * ell + 1
            rv = _eval_basis_radial(basis, ell, 1, r)
            out[:, col : col + sz] = rv[:, None] * y_by_l[ell]
            col += sz
    return np.ascontiguousarray(out, dtype=np.float64)
