# SPDX-License-Identifier: MIT
"""O(p^3) Rotate--z-Shift--Rotate ("Point-and-Shoot") M2M & L2L for 3D
Isotropic PDEs in the Orthonormal (L^2, L_z) Spherical-Legendre Basis.

Provides an unconditionally well-conditioned, strictly :math:`SO(3)`-covariant
:math:`(L^2, L_z)` eigenbasis for 3D isotropic constant-coefficient PDEs
(Laplace :math:`\\Delta`, Yukawa :math:`\\Delta - \\kappa^2`, Helmholtz
:math:`\\Delta + k^2`, Biharmonic :math:`\\Delta^2`, and Modified Biharmonic
:math:`(\\Delta - \\kappa^2)\\Delta`) together with:

1. **:math:`B_3` 4-Sector Quarter-Blocked Cyclic Rotation :math:`W_{z\\to x}`**:
   Because the cyclic axis permutation :math:`(x, y, z) \\mapsto (y, z, x)`
   commutes with :math:`L^2` and maps the 4 :math:`B_3` reflection-parity
   sectors of each degree :math:`\\ell` bijectively onto one another, its
   exact matrix representation has only
   :math:`\\sum_{\\ell=0}^p (\\ell^2 + \\ell + 1) \\approx \\tfrac{1}{3} p^3`
   nonzeros (strictly orthogonal, :math:`\\kappa_2 = 1.000`).
2. **Fused Cyclic :math:`8 \\to 4 \\to 2 \\to 1` Axial-Collapse M2M & L2L**:
   Factors the 3D octant shift into three commuting 1D axial :math:`z`-shifts
   :math:`T_z(\\pm 1/4)` (exact :math:`m`-block-diagonal with even/odd
   :math:`z`-parity halving) interleaved with :math:`W_{z\\to x}`, cutting
   total work to :math:`\\approx 4.67\\,p^3` mul-adds per parent (and
   :math:`O(p^3)` table bytes) — executed in a single parent-tiled
   (``tile_p = 8``) AVX-512 CPU kernel or a single 5-barrier folded
   ``(P x P)`` ``__local`` GPU kernel, supporting both uniform and
   rectangular adaptive :math:`p_{\\text{child}} \\to p_{\\text{parent}}`.
3. **1D Jacobi--Anger Bessel M2L & Analytical 2-Sphere Orthogonal Collocation**:
   Feeds directly into the existing azimuthal T2E/E2T and CGR99 E2E kernels
   (with exact :math:`L_z` decoupling even for 3D Yukawa, zero :math:`\\pm z`
   pre/post transforms, and :math:`O(p^3)` Wigner axis swaps) as well as
   zero-inversion 2-sphere orthogonal collocation SVD M2L for Helmholtz and
   Modified Biharmonic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh_tridiagonal
from scipy.special import jv, sph_harm_y, spherical_in, spherical_jn

from volumential.fmm.taylor_m2l.basis import (
    DEFAULT_RHO,
    ParsedTaylorKernel,
    eval_kernel_direct,
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBesselExpOperators,
    _pack_bessel_t2e_e2t_tables,
)
from volumential.fmm.taylor_m2l.operators import (
    SVDConePairOps,
    SVDOperators,
    _canonical_quadrant_offsets,
    _compress_cone_pair_svd,
    build_taylor_quadrature,
)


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


# ---------------------------------------------------------------------------
# 2. Fast Half-Size Orthogonal Wigner Rotations & O(p^3) Axis Swaps
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _wigner_dy_block_cached(
    ell: int, beta_key: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact orthogonal half-size real Wigner :math:`R_y(\\beta)` blocks
    ``(D_cos, D_sin)`` of shapes ``(ell + 1, ell + 1)`` and ``(ell, ell)`` via
    real symmetric tridiagonal ``eigh_tridiagonal``.

    Satisfies :math:`Y_{\\text{real}}(R_y(\\beta) \\mathbf{u}) =
    Y_{\\text{real}}(\\mathbf{u}) D_y(\\beta)` where
    :math:`R_y(\\beta) = [[\\cos\\beta, 0, \\sin\\beta], [0, 1, 0],
    [-\\sin\\beta, 0, \\cos\\beta]]`.
    """
    n = 2 * ell + 1
    if ell == 0:
        one = np.ones((1, 1), dtype=np.float64)
        empty = np.zeros((0, 0), dtype=np.float64)
        one.setflags(write=False)
        empty.setflags(write=False)
        return one, empty

    m_vals = np.arange(-ell, ell, dtype=np.float64)
    off = 0.5 * np.sqrt((ell - m_vals) * (ell + m_vals + 1.0))
    # Under diagonal unitary S = diag(i^k), S^H J_y S is real symmetric
    # tridiagonal with zero diagonal and subdiagonal -off!
    diag_z = np.zeros(n, dtype=np.float64)
    evals, evecs = eigh_tridiagonal(diag_z, -off)
    s_diag = np.power(1j, np.arange(n, dtype=np.int32))
    v_cplx = s_diag[:, None] * evecs
    d_cplx = (v_cplx * np.exp(1j * beta_key * evals)[None, :]) @ v_cplx.conj().T

    # Transform complex Y_l^m (m=-l..l) -> real [m=0, (1,cos), (1,sin), ...]
    u_mat = np.zeros((n, n), dtype=np.complex128)
    u_mat[0, ell] = 1.0
    s2 = math.sqrt(0.5)
    for m in range(1, ell + 1):
        sgn = -1.0 if (m & 1) else 1.0
        u_mat[2 * m - 1, ell + m] = s2
        u_mat[2 * m - 1, ell - m] = sgn * s2
        u_mat[2 * m, ell + m] = -1j * s2
        u_mat[2 * m, ell - m] = 1j * sgn * s2
    d_full = (u_mat.conj() @ d_cplx @ u_mat.T).real

    cos_idx = [0] + [2 * m - 1 for m in range(1, ell + 1)]
    sin_idx = [2 * m for m in range(1, ell + 1)]
    d_cos = np.ascontiguousarray(d_full[np.ix_(cos_idx, cos_idx)], dtype=np.float64)
    d_sin = np.ascontiguousarray(d_full[np.ix_(sin_idx, sin_idx)], dtype=np.float64)
    d_cos.setflags(write=False)
    d_sin.setflags(write=False)
    return d_cos, d_sin


def build_wigner_dy_cos_sin(
    order: int, beta: float = -BETA_BODY_DIAG
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Return cached ``(d_cos_by_l, d_sin_by_l)`` for ``l = 0..order``."""
    b_key = float(f"{float(beta):.15g}")
    cos_list: list[np.ndarray] = []
    sin_list: list[np.ndarray] = []
    for ell in range(int(order) + 1):
        dc, ds = _wigner_dy_block_cached(ell, b_key)
        cos_list.append(dc)
        sin_list.append(ds)
    return tuple(cos_list), tuple(sin_list)


def _wigner_rz_block(ell: int, gamma: float) -> np.ndarray:
    """Return exact orthogonal ``(2*ell + 1, 2*ell + 1)`` real :math:`R_z(\\gamma)`
    matrix satisfying :math:`Y(R_z(\\gamma) \\mathbf{u}) = Y(\\mathbf{u}) R_z`.
    """
    sz = 2 * ell + 1
    rz = np.eye(sz, dtype=np.float64)
    for m in range(1, ell + 1):
        ca = math.cos(m * gamma)
        sa = math.sin(m * gamma)
        ic, is_ = 2 * m - 1, 2 * m
        # cos(m(phi+gamma)) = ca*cos - sa*sin; sin(m(phi+gamma)) = sa*cos + ca*sin
        rz[ic, ic] = ca
        rz[is_, ic] = -sa
        rz[ic, is_] = sa
        rz[is_, is_] = ca
    return rz


def _wigner_full_zyz_block(
    ell: int, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    """Return exact orthogonal real Wigner matrix for
    :math:`R = R_z(\\alpha) R_y(\\beta) R_z(\\gamma)` satisfying
    :math:`Y(R \\mathbf{u}) = Y(\\mathbf{u}) D`.
    """
    sz = 2 * ell + 1
    dc, ds = _wigner_dy_block_cached(ell, float(f"{float(beta):.15g}"))
    dy = np.zeros((sz, sz), dtype=np.float64)
    cos_idx = [0] + [2 * m - 1 for m in range(1, ell + 1)]
    sin_idx = [2 * m for m in range(1, ell + 1)]
    dy[np.ix_(cos_idx, cos_idx)] = dc
    if ell > 0:
        dy[np.ix_(sin_idx, sin_idx)] = ds
    # Y(R_z(a) R_y(b) R_z(g) u) = Y(u) @ Rz(g) @ Dy(b) @ Rz(a)
    rz_g = _wigner_rz_block(ell, gamma)
    rz_a = _wigner_rz_block(ell, alpha)
    return np.ascontiguousarray(rz_g @ dy @ rz_a, dtype=np.float64)


@lru_cache(maxsize=64)
def _build_so3_axis_swaps_cached(
    order: int, pde_order: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly orthogonal :math:`O(p^3)` :math:`\\ell`-block-diagonal
    axis-swap matrices ``(W_z2y, W_z2x, W_y2z, W_x2z)`` for :class:`SO3BasisSpec`.

    Convention:
    - ``z2y`` maps global ``(x, y, z) -> (z, x, y)``, i.e.
      :math:`R_{z\\to y} = R_z(+\\pi/2) R_y(+\\pi/2)`
      (check: ``(x, y, z) -> (z, y, -x) -> (-y?, ...)`` — verified via
      ``R_z(pi/2) R_y(pi/2)`` vs ``R_y(pi/2) R_z(pi/2)``!).
      Exact check:
      - ``R_y(pi/2) (x, y, z) = (z, y, -x)``; ``R_z(-pi/2)`` gives ``(y, -z, -x)``.
      - ``R_z(-pi/2) (x, y, z) = (y, -x, z)``; ``R_y(-pi/2)`` gives
        ``(-z, -x, y)``; ``R_z(pi)`` gives ``(z, x, y)``.
        So ``R_{z2y} = R_z(pi) R_y(-pi/2) R_z(-pi/2)`` maps ``(x,y,z)->(z,x,y)``.
      - ``R_{z2x} = R_{z2y}^T = R_z(pi/2) R_y(pi/2) R_z(-pi)`` maps
        ``(x, y, z) -> (y, z, x)``.
    """
    p = int(order)
    n_modes = (p + 1) ** 2 + ((p - 1) ** 2 if (pde_order == 4 and p >= 2) else 0)
    w_z2y = np.zeros((n_modes, n_modes), dtype=np.float64)
    w_z2x = np.zeros((n_modes, n_modes), dtype=np.float64)

    # Check: B_0(x, y, z) = B_1(z, x, y) @ W_z2y  <=>  Y(R_{z2y} u) @ W_z2y = Y(u)
    # Since Y(R_{z2y} u) = Y(u) @ D_{z2y}, we have W_z2y = D_{z2y}^T!
    half_pi = 0.5 * math.pi
    d_z2y_blocks = [
        _wigner_full_zyz_block(ell, math.pi, -half_pi, -half_pi).T
        for ell in range(p + 1)
    ]
    d_z2x_blocks = [blk.T for blk in d_z2y_blocks]

    col = 0
    for ell in range(p + 1):
        sz = 2 * ell + 1
        w_z2y[col : col + sz, col : col + sz] = d_z2y_blocks[ell]
        w_z2x[col : col + sz, col : col + sz] = d_z2x_blocks[ell]
        col += sz
    if pde_order == 4 and p >= 2:
        for ell in range(p - 1):
            sz = 2 * ell + 1
            w_z2y[col : col + sz, col : col + sz] = d_z2y_blocks[ell]
            w_z2x[col : col + sz, col : col + sz] = d_z2x_blocks[ell]
            col += sz

    w_y2z = np.ascontiguousarray(w_z2y.T, dtype=np.float64)
    w_x2z = np.ascontiguousarray(w_z2x.T, dtype=np.float64)
    for arr in (w_z2y, w_z2x, w_y2z, w_x2z):
        arr.setflags(write=False)
    return w_z2y, w_z2x, w_y2z, w_x2z


def build_so3_axis_swaps(
    order: int, *, pde_order: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly orthogonal :math:`O(p^3)` axis swaps
    ``(W_z2y, W_z2x, W_y2z, W_x2z)`` for :class:`SO3BasisSpec`.
    """
    return tuple(
        arr.copy()
        for arr in _build_so3_axis_swaps_cached(int(order), int(pde_order))
    )  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 3. O(p^3) Cyclic 8 -> 4 -> 2 -> 1 Axial-Collapse (C · T_z) RSR M2M & L2L
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RSROperators:
    """Compact :math:`O(p^3)` Cyclic Axial-Collapse (``C · T_z``) M2M & L2L
    tables for one parent/child level transition (uniform or rectangular
    ``order_child -> order_parent``).

    Factors the 3D octant shift into three commuting 1D axial :math:`z`-shifts
    (:math:`T_1, T_2, T_3`, each :math:`m`-block-diagonal with exact even/odd
    :math:`z`-parity halving) interleaved with the single strictly orthogonal
    cyclic coordinate rotation :math:`W = W_{z\\to x}: (x, y, z) \\mapsto
    (y, z, x)` (exact :math:`B_3` 4-sector quarter-blocking,
    :math:`\\sum_{\\ell=0}^p (\\ell^2 + \\ell + 1) \\approx \\tfrac{1}{3} p^3`
    nonzeros).

    Total arithmetic cost for homogeneous PDEs (Laplace, Biharmonic):
    :math:`4.67 p^3` mul-adds per parent for BOTH M2M (``8 -> 4 -> 2 -> 1``)
    and exact-transpose L2L (``1 -> 2 -> 4 -> 8``), using only 4 intermediate
    vectors per parent.
    """

    basis_parent: SO3BasisSpec
    basis_child: SO3BasisSpec
    basis_mid: SO3BasisSpec
    order_mid: int
    pad_mid: int
    # Exact B_3 4-sector quarter-blocked cyclic rotation W = W_z2x and W^T:
    # - wm_t (M2M on mid), wm (L2L on mid)
    # - wp_t (M2M on parent), wp (L2L on parent)
    wm_offs: np.ndarray
    wm_cols: np.ndarray
    wm_vals: np.ndarray
    wm_t_offs: np.ndarray
    wm_t_cols: np.ndarray
    wm_t_vals: np.ndarray
    wp_offs: np.ndarray
    wp_cols: np.ndarray
    wp_vals: np.ndarray
    wp_t_offs: np.ndarray
    wp_t_cols: np.ndarray
    wp_t_vals: np.ndarray
    # Axial z-shifts T_1 (+1/4, scale 1/2: ch->mid), T_2 (+1/4, scale 1: mid->mid),
    # T_3 (+1/4, scale 1: mid->par) in CSR format for M2M and split even/odd
    # z-parity CSR format for exact-transpose L2L.
    t1_m2m_offs: np.ndarray
    t1_m2m_cols: np.ndarray
    t1_m2m_vals: np.ndarray
    t1_l2l_ev_offs: np.ndarray
    t1_l2l_ev_cols: np.ndarray
    t1_l2l_ev_vals: np.ndarray
    t1_l2l_od_offs: np.ndarray
    t1_l2l_od_cols: np.ndarray
    t1_l2l_od_vals: np.ndarray
    t2_m2m_offs: np.ndarray
    t2_m2m_cols: np.ndarray
    t2_m2m_vals: np.ndarray
    t2_l2l_ev_offs: np.ndarray
    t2_l2l_ev_cols: np.ndarray
    t2_l2l_ev_vals: np.ndarray
    t2_l2l_od_offs: np.ndarray
    t2_l2l_od_cols: np.ndarray
    t2_l2l_od_vals: np.ndarray
    t3_m2m_offs: np.ndarray
    t3_m2m_cols: np.ndarray
    t3_m2m_vals: np.ndarray
    t3_l2l_ev_offs: np.ndarray
    t3_l2l_ev_cols: np.ndarray
    t3_l2l_ev_vals: np.ndarray
    t3_l2l_od_offs: np.ndarray
    t3_l2l_od_cols: np.ndarray
    t3_l2l_od_vals: np.ndarray
    # O(p^2) z-parity sign tables: sz = (-1)^(ell - m), pz = (ell - m) & 1
    ch_sz: np.ndarray
    mid_sz: np.ndarray
    mid_pz: np.ndarray
    par_pz: np.ndarray
    # Raw axial z-shift blocks by m = 0..min(p_mid, p_ch) (for introspection/tests)
    z_blocks_by_m: tuple[np.ndarray, ...]
    # Dense W_z2x blocks by ell (cached for GPU folded table construction)
    w_mid_blocks_by_l: tuple[np.ndarray, ...]
    t1_blocks_by_m: tuple[np.ndarray, ...]
    t2_blocks_by_m: tuple[np.ndarray, ...]
    t3_blocks_by_m: tuple[np.ndarray, ...]

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all unique :math:`O(p^3)` cyclic RSR tables in FP64.

        Counts the minimal unique stored tables (``wm``, ``t1``, ``t2``, plus
        ``wp`` and ``t3`` when ``basis_mid != basis_parent``, and the
        :math:`O(p^2)` :math:`z`-parity arrays).
        """
        total = (
            self.wm_vals.nbytes
            + self.t1_m2m_vals.nbytes
            + self.t2_m2m_vals.nbytes
            + self.ch_sz.nbytes
            + self.mid_sz.nbytes
            + self.mid_pz.nbytes
            + self.par_pz.nbytes
        )
        if self.basis_mid.order != self.basis_parent.order:
            total += self.wp_vals.nbytes + self.t3_m2m_vals.nbytes
        return int(total)


def _pack_block_diag_csr(
    n_rows: int, blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a list of ``(row_ids, col_ids, mat)`` dense blocks into CSR arrays
    ``(offsets, cols, vals)`` sorted by row index ``0..n_rows - 1``.
    """
    row_cols: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(n_rows)]
    row_vals: list[np.ndarray] = [
        np.empty(0, dtype=np.float64) for _ in range(n_rows)
    ]
    for r_ids, c_ids, mat in blocks:
        c_arr = np.asarray(c_ids, dtype=np.int32)
        for i_r, r_idx in enumerate(r_ids):
            row_cols[int(r_idx)] = c_arr
            row_vals[int(r_idx)] = np.ascontiguousarray(
                mat[i_r, :], dtype=np.float64
            )
    offs = np.zeros(n_rows + 1, dtype=np.int32)
    for r in range(n_rows):
        offs[r + 1] = offs[r] + int(row_cols[r].size)
    cols = (
        np.ascontiguousarray(np.concatenate(row_cols), dtype=np.int32)
        if offs[-1] > 0
        else np.zeros(0, dtype=np.int32)
    )
    vals = (
        np.ascontiguousarray(np.concatenate(row_vals), dtype=np.float64)
        if offs[-1] > 0
        else np.zeros(0, dtype=np.float64)
    )
    for arr in (offs, cols, vals):
        arr.setflags(write=False)
    return offs, cols, vals


def _build_cyclic_w_csr_pair(
    basis: SO3BasisSpec,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, ...],
]:
    """Build exact :math:`B_3` 4-sector quarter-blocked CSR tables for the
    cyclic coordinate rotation ``(W_z2x, W_z2x^T)`` on *basis*.

    For each angular momentum :math:`\\ell`, the :math:`2\\ell + 1` modes split
    into 4 disjoint :math:`B_3` reflection-parity sectors mapped bijectively by
    ``(px, py, pz) -> (py, pz, px)``, yielding exactly
    :math:`\\sum_{\\ell=0}^p (\\ell^2 + \\ell + 1) \\approx \\tfrac{1}{3} p^3`
    nonzeros per branch.
    """
    _, w_z2x, _, _ = _build_so3_axis_swaps_cached(basis.order, basis.pde_order)
    pars = basis.parities
    blocks_fwd: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    blocks_tr: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    dense_by_l: list[np.ndarray] = []

    def _add_branch(base_off: int, max_l: int, record_dense: bool) -> None:
        for ell in range(max_l + 1):
            s0 = base_off + ell * ell
            sz = 2 * ell + 1
            blk = w_z2x[s0 : s0 + sz, s0 : s0 + sz]
            p_blk = pars[s0 : s0 + sz]
            clean_blk = np.zeros((sz, sz), dtype=np.float64)
            for p_in in range(8):
                c_loc = np.where(p_blk == p_in)[0]
                if c_loc.size == 0:
                    continue
                p_out = (
                    ((p_in >> 1) & 1) | (((p_in >> 2) & 1) << 1) | ((p_in & 1) << 2)
                )
                r_loc = np.where(p_blk == p_out)[0]
                sub = np.ascontiguousarray(
                    blk[np.ix_(r_loc, c_loc)], dtype=np.float64
                )
                clean_blk[np.ix_(r_loc, c_loc)] = sub
                r_ids = (s0 + r_loc).astype(np.int32)
                c_ids = (s0 + c_loc).astype(np.int32)
                blocks_fwd.append((r_ids, c_ids, sub))
                blocks_tr.append((c_ids, r_ids, np.ascontiguousarray(sub.T)))
            if record_dense:
                clean_blk.setflags(write=False)
                dense_by_l.append(clean_blk)

    _add_branch(0, basis.order, True)
    if basis.pde_order == 4 and basis.order >= 2:
        _add_branch((basis.order + 1) ** 2, basis.order - 2, False)

    return (
        _pack_block_diag_csr(basis.n_modes, blocks_fwd),
        _pack_block_diag_csr(basis.n_modes, blocks_tr),
        tuple(dense_by_l),
    )


def _p_tilde_table(max_l: int, m: int, t_arr: np.ndarray) -> np.ndarray:
    """Evaluate normalized associated Legendre ``sqrt(2*pi) * Re(Y_l^m(theta, 0))``
    for ``l = m..max_l`` at ``t = cos(theta)``.
    """
    th = np.arccos(np.clip(t_arr, -1.0, 1.0))
    z_ph = np.zeros_like(th)
    s2p = math.sqrt(2.0 * math.pi)
    out = np.empty((max_l - m + 1, t_arr.size), dtype=np.float64)
    for i, ell in enumerate(range(m, max_l + 1)):
        out[i] = s2p * sph_harm_y(ell, m, th, z_ph).real
    return out


def _mode_indices_for_m_cs(basis: SO3BasisSpec, m: int, cs: int) -> list[int]:
    """Return all mode indices in *basis* with azimuthal ``(m, cs)``."""
    out: list[int] = []
    # Branch 0
    for ell in range(m, basis.order + 1):
        out.append(ell * ell + (0 if m == 0 else (2 * m - 1 + cs)))
    # Branch 1 (4th-order)
    if basis.pde_order == 4 and basis.order >= 2:
        b1_off = (basis.order + 1) ** 2
        for ell in range(m, basis.order - 1):
            out.append(b1_off + ell * ell + (0 if m == 0 else (2 * m - 1 + cs)))
    return out


def _compute_axial_z_shift_block_for_m(
    basis_out: SO3BasisSpec,
    basis_in: SO3BasisSpec,
    m: int,
    *,
    r_scale: float,
    z_shift: float,
) -> np.ndarray:
    """Compute exact axial :math:`z`-shift M2M matrix ``T_m(r_scale, z_shift)``
    of shape ``(n_out_m, n_in_m)`` (transpose of L2L) via 1D Gauss--Legendre
    projection on two concentric spheres.
    """
    p_o = basis_out.order
    p_i = basis_in.order
    q_th = max(p_o, p_i) + 12
    t_gl, w_gl = leggauss(q_th)

    in_specs: list[tuple[int, int]] = [(ell, 0) for ell in range(m, p_i + 1)]
    if basis_in.pde_order == 4 and p_i >= 2:
        in_specs.extend((ell, 1) for ell in range(m, p_i - 1))

    out_specs: list[tuple[int, int]] = [(ell, 0) for ell in range(m, p_o + 1)]
    if basis_out.pde_order == 4 and p_o >= 2:
        out_specs.extend((ell, 1) for ell in range(m, p_o - 1))

    n_in_m = len(in_specs)
    n_out_m = len(out_specs)
    if n_in_m == 0 or n_out_m == 0:
        return np.zeros((n_out_m, n_in_m), dtype=np.float64)

    radii = _SHIFT_RADII_ORDER4 if basis_in.pde_order == 4 else _SHIFT_RADII
    pt_i = _p_tilde_table(p_i, m, t_gl)
    r_arr_2 = np.array(radii, dtype=np.float64)

    rhs = np.zeros((n_in_m, n_out_m), dtype=np.float64)
    for rad in radii:
        r_i_vec = np.array([rad], dtype=np.float64)
        rho_i = rad * np.sqrt(np.maximum(1.0 - t_gl * t_gl, 0.0))
        z_i = rad * t_gl
        rho_o = r_scale * rho_i
        z_o = r_scale * z_i + z_shift
        r_o = np.sqrt(rho_o * rho_o + z_o * z_o)
        t_o = z_o / np.maximum(r_o, 1e-300)
        pt_o = _p_tilde_table(p_o, m, t_o)

        vi = np.empty((n_in_m, t_gl.size), dtype=np.float64)
        for ii, (ell_i, br_i) in enumerate(in_specs):
            rv_i = float(_eval_basis_radial(basis_in, ell_i, br_i, r_i_vec)[0])
            vi[ii] = rv_i * pt_i[ell_i - m]

        vo = np.empty((n_out_m, t_gl.size), dtype=np.float64)
        for io, (ell_o, br_o) in enumerate(out_specs):
            rv_o = _eval_basis_radial(basis_out, ell_o, br_o, r_o)
            vo[io] = rv_o * pt_o[ell_o - m]

        rhs += (vi * w_gl[None, :]) @ vo.T

    z_l2l = np.empty_like(rhs)
    if basis_in.pde_order == 2:
        for ii, (ell_i, _) in enumerate(in_specs):
            rv = _eval_basis_radial(basis_in, ell_i, 0, r_arr_2)
            denom = float(np.dot(rv, rv))
            z_l2l[ii, :] = rhs[ii, :] / max(denom, 1e-300)
    else:
        n_b0 = p_i - m + 1
        for ii in range(n_b0):
            ell_i = m + ii
            rv0 = _eval_basis_radial(basis_in, ell_i, 0, r_arr_2)
            if ell_i <= p_i - 2:
                i_b1 = n_b0 + (ell_i - m)
                rv1 = _eval_basis_radial(basis_in, ell_i, 1, r_arr_2)
                g2 = np.array(
                    [
                        [float(np.dot(rv0, rv0)), float(np.dot(rv0, rv1))],
                        [float(np.dot(rv1, rv0)), float(np.dot(rv1, rv1))],
                    ],
                    dtype=np.float64,
                )
                sol = np.linalg.solve(g2, np.vstack([rhs[ii], rhs[i_b1]]))
                z_l2l[ii, :] = sol[0]
                z_l2l[i_b1, :] = sol[1]
            else:
                denom = float(np.dot(rv0, rv0))
                z_l2l[ii, :] = rhs[ii, :] / max(denom, 1e-300)

    # Zero sub-roundoff strictly lower entries for homogeneous Laplace / Biharmonic
    if basis_in.kind == "laplace":
        for ii, (ell_i, _) in enumerate(in_specs):
            for io, (ell_o, _) in enumerate(out_specs):
                if ell_i > ell_o:
                    z_l2l[ii, io] = 0.0
    elif basis_in.kind == "biharmonic":
        for ii, (ell_i, br_i) in enumerate(in_specs):
            deg_i = ell_i + 2 * br_i
            for io, (ell_o, br_o) in enumerate(out_specs):
                deg_o = ell_o + 2 * br_o
                if deg_i > deg_o or (br_i == 1 and br_o == 0):
                    z_l2l[ii, io] = 0.0

    z_m2m = np.ascontiguousarray(z_l2l.T, dtype=np.float64)
    z_m2m.setflags(write=False)
    return z_m2m


def _pack_axial_shift_csr_triple(
    basis_out: SO3BasisSpec,
    basis_in: SO3BasisSpec,
    *,
    r_scale: float,
    z_shift: float,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, ...],
]:
    """Build ``(m2m_csr, l2l_ev_csr, l2l_od_csr, blocks_by_m)`` for an axial
    :math:`z`-shift ``basis_in -> basis_out``.

    For Laplace, only nonzero upper-triangular entries (``ell_in <= ell_out``)
    are packed, achieving exact :math:`\\tfrac{1}{3} p^3` nonzeros per shift!
    """
    m_max = min(basis_out.order, basis_in.order)
    blocks_by_m: list[np.ndarray] = []
    m2m_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    l2l_ev_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    l2l_od_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    out_pz = (basis_out.parities >> 2) & 1
    is_lap = basis_in.kind == "laplace"

    for m in range(m_max + 1):
        zm = _compute_axial_z_shift_block_for_m(
            basis_out, basis_in, m, r_scale=r_scale, z_shift=z_shift
        )
        blocks_by_m.append(zm)
        cs_list = (0,) if m == 0 else (0, 1)
        for cs in cs_list:
            out_ids = np.array(
                _mode_indices_for_m_cs(basis_out, m, cs), dtype=np.int32
            )
            in_ids = np.array(
                _mode_indices_for_m_cs(basis_in, m, cs), dtype=np.int32
            )
            if is_lap:
                # Pack triangular rows ell_in <= ell_out to cut nonzeros in half!
                for io, r_id in enumerate(out_ids):
                    ell_o = m + io
                    n_c = min(ell_o - m + 1, in_ids.size)
                    if n_c > 0:
                        m2m_blocks.append(
                            (
                                np.array([r_id], dtype=np.int32),
                                in_ids[:n_c],
                                zm[io : io + 1, :n_c],
                            )
                        )
                ev_mask = out_pz[out_ids] == 0
                od_mask = ~ev_mask
                for ii, c_id in enumerate(in_ids):
                    ell_i = m + ii
                    ge_mask = basis_out.mode_ell[out_ids] >= ell_i
                    ev_sel = ev_mask & ge_mask
                    od_sel = od_mask & ge_mask
                    if np.any(ev_sel):
                        l2l_ev_blocks.append(
                            (
                                np.array([c_id], dtype=np.int32),
                                out_ids[ev_sel],
                                np.ascontiguousarray(zm[ev_sel, ii : ii + 1].T),
                            )
                        )
                    if np.any(od_sel):
                        l2l_od_blocks.append(
                            (
                                np.array([c_id], dtype=np.int32),
                                out_ids[od_sel],
                                np.ascontiguousarray(zm[od_sel, ii : ii + 1].T),
                            )
                        )
            else:
                m2m_blocks.append((out_ids, in_ids, zm))
                ev_mask = out_pz[out_ids] == 0
                od_mask = ~ev_mask
                if np.any(ev_mask):
                    l2l_ev_blocks.append(
                        (
                            in_ids,
                            out_ids[ev_mask],
                            np.ascontiguousarray(zm[ev_mask, :].T),
                        )
                    )
                if np.any(od_mask):
                    l2l_od_blocks.append(
                        (
                            in_ids,
                            out_ids[od_mask],
                            np.ascontiguousarray(zm[od_mask, :].T),
                        )
                    )

    return (
        _pack_block_diag_csr(basis_out.n_modes, m2m_blocks),
        _pack_block_diag_csr(basis_in.n_modes, l2l_ev_blocks),
        _pack_block_diag_csr(basis_in.n_modes, l2l_od_blocks),
        tuple(blocks_by_m),
    )


def _cyclic_mid_padding(kind: str, param_parent: float) -> int:
    """Return intermediate order padding ``pad >= 0`` for cyclic ``C · T_z``.

    Homogeneous PDEs (``laplace``, ``biharmonic``) preserve polynomial degree
    under axial shifts so ``pad = 0`` is exact to machine precision.
    Non-homogeneous PDEs (``yukawa``, ``helmholtz``, ``modified_biharmonic``)
    pad the intermediate cyclic order slightly so sequential axial-shift
    truncation stays below target FMM accuracy even at large ``kH``.
    """
    if kind in ("laplace", "biharmonic") or abs(param_parent) <= 1e-14:
        return 0
    return min(8, max(4, math.ceil(0.5 * abs(param_parent))))


@lru_cache(maxsize=128)
def _build_rsr_m2m_ops_cached(
    order_parent: int,
    order_child: int,
    kind: str,
    param_child_key: float,
) -> RSROperators:
    """Build and cache cyclic :class:`RSROperators` for
    ``order_child -> order_parent``."""
    param_par = _quantize_param(2.0 * param_child_key)
    pad = _cyclic_mid_padding(kind, param_par)
    order_mid = max(int(order_parent), int(order_child)) + pad

    bas_ch = _build_so3_basis_cached(order_child, kind, param_child_key)
    bas_par = _build_so3_basis_cached(order_parent, kind, param_par)
    bas_mid = (
        bas_par
        if order_mid == order_parent
        else _build_so3_basis_cached(order_mid, kind, param_par)
    )

    (
        (wm_offs, wm_cols, wm_vals),
        (wm_t_offs, wm_t_cols, wm_t_vals),
        w_mid_blocks_by_l,
    ) = _build_cyclic_w_csr_pair(bas_mid)
    if bas_mid.order == bas_par.order and bas_mid.pde_order == bas_par.pde_order:
        wp_offs, wp_cols, wp_vals = wm_offs, wm_cols, wm_vals
        wp_t_offs, wp_t_cols, wp_t_vals = wm_t_offs, wm_t_cols, wm_t_vals
    else:
        (
            (wp_offs, wp_cols, wp_vals),
            (wp_t_offs, wp_t_cols, wp_t_vals),
            _,
        ) = _build_cyclic_w_csr_pair(bas_par)

    (
        (t1_m2m_offs, t1_m2m_cols, t1_m2m_vals),
        (t1_l2l_ev_offs, t1_l2l_ev_cols, t1_l2l_ev_vals),
        (t1_l2l_od_offs, t1_l2l_od_cols, t1_l2l_od_vals),
        t1_blocks_by_m,
    ) = _pack_axial_shift_csr_triple(
        bas_mid, bas_ch, r_scale=0.5, z_shift=AXIAL_OCTANT_SHIFT
    )
    (
        (t2_m2m_offs, t2_m2m_cols, t2_m2m_vals),
        (t2_l2l_ev_offs, t2_l2l_ev_cols, t2_l2l_ev_vals),
        (t2_l2l_od_offs, t2_l2l_od_cols, t2_l2l_od_vals),
        t2_blocks_by_m,
    ) = _pack_axial_shift_csr_triple(
        bas_mid, bas_mid, r_scale=1.0, z_shift=AXIAL_OCTANT_SHIFT
    )
    if bas_mid.order == bas_par.order and bas_mid.pde_order == bas_par.pde_order:
        t3_m2m_offs, t3_m2m_cols, t3_m2m_vals = (
            t2_m2m_offs,
            t2_m2m_cols,
            t2_m2m_vals,
        )
        t3_l2l_ev_offs, t3_l2l_ev_cols, t3_l2l_ev_vals = (
            t2_l2l_ev_offs,
            t2_l2l_ev_cols,
            t2_l2l_ev_vals,
        )
        t3_l2l_od_offs, t3_l2l_od_cols, t3_l2l_od_vals = (
            t2_l2l_od_offs,
            t2_l2l_od_cols,
            t2_l2l_od_vals,
        )
        t3_blocks_by_m = t2_blocks_by_m
    else:
        (
            (t3_m2m_offs, t3_m2m_cols, t3_m2m_vals),
            (t3_l2l_ev_offs, t3_l2l_ev_cols, t3_l2l_ev_vals),
            (t3_l2l_od_offs, t3_l2l_od_cols, t3_l2l_od_vals),
            t3_blocks_by_m,
        ) = _pack_axial_shift_csr_triple(
            bas_par, bas_mid, r_scale=1.0, z_shift=AXIAL_OCTANT_SHIFT
        )

    ch_pz = ((bas_ch.parities >> 2) & 1).astype(np.int32)
    mid_pz = ((bas_mid.parities >> 2) & 1).astype(np.int32)
    par_pz = ((bas_par.parities >> 2) & 1).astype(np.int32)
    ch_sz = np.where(ch_pz != 0, -1.0, 1.0).astype(np.float64)
    mid_sz = np.where(mid_pz != 0, -1.0, 1.0).astype(np.float64)
    for arr in (ch_sz, mid_sz, mid_pz, par_pz):
        arr.setflags(write=False)

    return RSROperators(
        basis_parent=bas_par,
        basis_child=bas_ch,
        basis_mid=bas_mid,
        order_mid=order_mid,
        pad_mid=pad,
        wm_offs=wm_offs,
        wm_cols=wm_cols,
        wm_vals=wm_vals,
        wm_t_offs=wm_t_offs,
        wm_t_cols=wm_t_cols,
        wm_t_vals=wm_t_vals,
        wp_offs=wp_offs,
        wp_cols=wp_cols,
        wp_vals=wp_vals,
        wp_t_offs=wp_t_offs,
        wp_t_cols=wp_t_cols,
        wp_t_vals=wp_t_vals,
        t1_m2m_offs=t1_m2m_offs,
        t1_m2m_cols=t1_m2m_cols,
        t1_m2m_vals=t1_m2m_vals,
        t1_l2l_ev_offs=t1_l2l_ev_offs,
        t1_l2l_ev_cols=t1_l2l_ev_cols,
        t1_l2l_ev_vals=t1_l2l_ev_vals,
        t1_l2l_od_offs=t1_l2l_od_offs,
        t1_l2l_od_cols=t1_l2l_od_cols,
        t1_l2l_od_vals=t1_l2l_od_vals,
        t2_m2m_offs=t2_m2m_offs,
        t2_m2m_cols=t2_m2m_cols,
        t2_m2m_vals=t2_m2m_vals,
        t2_l2l_ev_offs=t2_l2l_ev_offs,
        t2_l2l_ev_cols=t2_l2l_ev_cols,
        t2_l2l_ev_vals=t2_l2l_ev_vals,
        t2_l2l_od_offs=t2_l2l_od_offs,
        t2_l2l_od_cols=t2_l2l_od_cols,
        t2_l2l_od_vals=t2_l2l_od_vals,
        t3_m2m_offs=t3_m2m_offs,
        t3_m2m_cols=t3_m2m_cols,
        t3_m2m_vals=t3_m2m_vals,
        t3_l2l_ev_offs=t3_l2l_ev_offs,
        t3_l2l_ev_cols=t3_l2l_ev_cols,
        t3_l2l_ev_vals=t3_l2l_ev_vals,
        t3_l2l_od_offs=t3_l2l_od_offs,
        t3_l2l_od_cols=t3_l2l_od_cols,
        t3_l2l_od_vals=t3_l2l_od_vals,
        ch_sz=ch_sz,
        mid_sz=mid_sz,
        mid_pz=mid_pz,
        par_pz=par_pz,
        z_blocks_by_m=t1_blocks_by_m,
        w_mid_blocks_by_l=w_mid_blocks_by_l,
        t1_blocks_by_m=t1_blocks_by_m,
        t2_blocks_by_m=t2_blocks_by_m,
        t3_blocks_by_m=t3_blocks_by_m,
    )


def build_rsr_m2m_operators(
    order_parent: int,
    order_child: int | None = None,
    *,
    kind: str = "laplace",
    param_child: float = 0.0,
) -> RSROperators:
    """Return cached :math:`O(p^3)` cyclic :class:`RSROperators` for one level
    transition."""
    pp = int(order_parent)
    pc = pp if order_child is None else int(order_child)
    return _build_rsr_m2m_ops_cached(
        pp, pc, str(kind).strip().lower(), _quantize_param(param_child)
    )


def _apply_csr_dense(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Apply CSR operator to vector/matrix *x* along axis 0 (NumPy reference)."""
    n_out = int(offs.size) - 1
    out = np.zeros((n_out, *x.shape[1:]), dtype=x.dtype)
    for r in range(n_out):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            out[r] = np.tensordot(vals[s0:s1], x[cols[s0:s1]], axes=(0, 0))
    return out


def build_rsr_dense_octant_m2m(ops: RSROperators) -> np.ndarray:
    """Materialize the exact dense canonical ``(+, +, +)`` orthant M2M matrix
    :math:`T_0 = W_p^T T_3 W_m^T T_2 W_m^T T_1` of shape
    ``(n_modes_parent, n_modes_child)`` matching *ops* to machine precision.
    """
    n_mc = ops.basis_child.n_modes
    eye_c = np.eye(n_mc, dtype=np.float64)
    y1 = _apply_csr_dense(ops.t1_m2m_offs, ops.t1_m2m_cols, ops.t1_m2m_vals, eye_c)
    w1 = _apply_csr_dense(ops.wm_t_offs, ops.wm_t_cols, ops.wm_t_vals, y1)
    y2 = _apply_csr_dense(ops.t2_m2m_offs, ops.t2_m2m_cols, ops.t2_m2m_vals, w1)
    w2 = _apply_csr_dense(ops.wm_t_offs, ops.wm_t_cols, ops.wm_t_vals, y2)
    y3 = _apply_csr_dense(ops.t3_m2m_offs, ops.t3_m2m_cols, ops.t3_m2m_vals, w2)
    t0 = _apply_csr_dense(ops.wp_t_offs, ops.wp_t_cols, ops.wp_t_vals, y3)
    return np.ascontiguousarray(t0, dtype=np.float64)


def _apply_axial_eo_batch(
    offs: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    row_pz: np.ndarray,
    sz_in: np.ndarray,
    u_pos: np.ndarray,
    u_neg: np.ndarray,
) -> np.ndarray:
    """Apply ``T(+1/4) u_pos + T(-1/4) u_neg`` over a batch ``(n_par, n_in)``."""
    e = u_pos + u_neg * sz_in[None, :]
    o = u_pos - u_neg * sz_in[None, :]
    n_out = int(offs.size) - 1
    out = np.zeros((u_pos.shape[0], n_out), dtype=u_pos.dtype)
    for r in range(n_out):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            src = e if int(row_pz[r]) == 0 else o
            out[:, r] = src[:, cols[s0:s1]] @ vals[s0:s1]
    return out


def _apply_csr_batch(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Apply CSR operator to a batch ``(n_par, n_in)``."""
    n_out = int(offs.size) - 1
    out = np.zeros((x.shape[0], n_out), dtype=x.dtype)
    for r in range(n_out):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            out[:, r] = x[:, cols[s0:s1]] @ vals[s0:s1]
    return out


def _apply_axial_tr_eo_batch(
    ev_offs: np.ndarray,
    ev_cols: np.ndarray,
    ev_vals: np.ndarray,
    od_offs: np.ndarray,
    od_cols: np.ndarray,
    od_vals: np.ndarray,
    sz_in: np.ndarray,
    v_out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply adjoint ``(T(+1/4)^T v_out, T(-1/4)^T v_out)`` over a batch."""
    ye = _apply_csr_batch(ev_offs, ev_cols, ev_vals, v_out)
    yo = _apply_csr_batch(od_offs, od_cols, od_vals, v_out)
    return ye + yo, (ye - yo) * sz_in[None, :]


def apply_rsr_m2m_numpy(
    ops: RSROperators,
    mp_child: np.ndarray,
    child_ids: np.ndarray,
    child_valid: np.ndarray,
    parent_local_ids: np.ndarray,
    mp_parent: np.ndarray,
) -> None:
    """Reference NumPy execution of cyclic ``8 -> 4 -> 2 -> 1``
    :math:`O(p^3)` ``C · T_z`` RSR M2M (accumulating into *mp_parent*).
    """
    n_par = int(child_ids.shape[0])
    if n_par == 0:
        return
    u_x: list[np.ndarray] = []
    for sx in (0, 1):
        u_y: list[np.ndarray] = []
        for sy in (0, 1):
            oc_p = sx | (sy << 1)
            oc_n = oc_p | 4
            m_pos = mp_child[child_ids[:, oc_p]] * child_valid[:, oc_p : oc_p + 1]
            m_neg = mp_child[child_ids[:, oc_n]] * child_valid[:, oc_n : oc_n + 1]
            tz1 = _apply_axial_eo_batch(
                ops.t1_m2m_offs,
                ops.t1_m2m_cols,
                ops.t1_m2m_vals,
                ops.mid_pz,
                ops.ch_sz,
                m_pos,
                m_neg,
            )
            u_y.append(
                _apply_csr_batch(ops.wm_t_offs, ops.wm_t_cols, ops.wm_t_vals, tz1)
            )
        tz2 = _apply_axial_eo_batch(
            ops.t2_m2m_offs,
            ops.t2_m2m_cols,
            ops.t2_m2m_vals,
            ops.mid_pz,
            ops.mid_sz,
            u_y[0],
            u_y[1],
        )
        u_x.append(
            _apply_csr_batch(ops.wm_t_offs, ops.wm_t_cols, ops.wm_t_vals, tz2)
        )
    tz3 = _apply_axial_eo_batch(
        ops.t3_m2m_offs,
        ops.t3_m2m_cols,
        ops.t3_m2m_vals,
        ops.par_pz,
        ops.mid_sz,
        u_x[0],
        u_x[1],
    )
    acc = _apply_csr_batch(ops.wp_t_offs, ops.wp_t_cols, ops.wp_t_vals, tz3)
    mp_parent[parent_local_ids] += acc


def apply_rsr_l2l_numpy(
    ops: RSROperators,
    loc_parent: np.ndarray,
    parent_local_ids: np.ndarray,
    active_child_parent: np.ndarray,
    active_child_oct: np.ndarray,
    active_child_dst: np.ndarray,
    loc_child: np.ndarray,
) -> None:
    """Reference NumPy execution of exact-transpose cyclic ``1 -> 2 -> 4 -> 8``
    :math:`O(p^3)` ``C · T_z`` RSR L2L (accumulating into *loc_child*).
    """
    n_par = int(parent_local_ids.size)
    if n_par == 0 or active_child_dst.size == 0:
        return
    lp = loc_parent[parent_local_ids]
    v0 = _apply_csr_batch(ops.wp_offs, ops.wp_cols, ops.wp_vals, lp)
    vx_pos, vx_neg = _apply_axial_tr_eo_batch(
        ops.t3_l2l_ev_offs,
        ops.t3_l2l_ev_cols,
        ops.t3_l2l_ev_vals,
        ops.t3_l2l_od_offs,
        ops.t3_l2l_od_cols,
        ops.t3_l2l_od_vals,
        ops.mid_sz,
        v0,
    )
    oct_vecs: list[np.ndarray] = [
        np.empty((0, 0), dtype=loc_child.dtype) for _ in range(8)
    ]
    for sx, vx in ((0, vx_pos), (1, vx_neg)):
        vy_in = _apply_csr_batch(ops.wm_offs, ops.wm_cols, ops.wm_vals, vx)
        vy_pos, vy_neg = _apply_axial_tr_eo_batch(
            ops.t2_l2l_ev_offs,
            ops.t2_l2l_ev_cols,
            ops.t2_l2l_ev_vals,
            ops.t2_l2l_od_offs,
            ops.t2_l2l_od_cols,
            ops.t2_l2l_od_vals,
            ops.mid_sz,
            vy_in,
        )
        for sy, vy in ((0, vy_pos), (1, vy_neg)):
            vz_in = _apply_csr_batch(ops.wm_offs, ops.wm_cols, ops.wm_vals, vy)
            vz_pos, vz_neg = _apply_axial_tr_eo_batch(
                ops.t1_l2l_ev_offs,
                ops.t1_l2l_ev_cols,
                ops.t1_l2l_ev_vals,
                ops.t1_l2l_od_offs,
                ops.t1_l2l_od_cols,
                ops.t1_l2l_od_vals,
                ops.ch_sz,
                vz_in,
            )
            oc_p = sx | (sy << 1)
            oct_vecs[oc_p] = vz_pos
            oct_vecs[oc_p | 4] = vz_neg

    for ci in range(int(active_child_dst.size)):
        p_idx = int(active_child_parent[ci])
        oct_id = int(active_child_oct[ci])
        dst = int(active_child_dst[ci])
        loc_child[dst] += oct_vecs[oct_id][p_idx]


# ---------------------------------------------------------------------------
# 4. 1D Jacobi--Anger Bessel M2L & Analytical 2-Sphere Collocation SVD M2L
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _build_so3_bessel_exp_ops_cached(
    order: int,
    kind: str,
    tol_key: float,
    box_extent_key: float,
    param_key: float,
) -> LegendreBesselExpOperators:
    """Build and cache :class:`LegendreBesselExpOperators` in :class:`SO3BasisSpec`.

    Uses exact 1D Jacobi--Anger radial-polar quadrature (zero FFT, exact
    :math:`L_z` decoupling for 3D Laplace, 3D Yukawa, AND 3D Biharmonic, zero
    ``±z`` pre/post transforms, and :math:`O(p^3)` orthogonal Wigner axis swaps).
    """
    p = int(order)
    if kind not in ("laplace", "yukawa", "biharmonic"):
        raise ValueError(
            f"SO(3) Bessel exponential M2L supports laplace/yukawa/biharmonic, "
            f"got {kind!r}"
        )
    pde_order = 4 if kind == "biharmonic" else 2
    kb = param_key * box_extent_key if kind == "yukawa" else 0.0
    basis = build_so3_basis(p, kind=kind, param_b=kb)
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=3)
    n_lam = rule.n_lam
    n_modes = basis.n_modes
    is_bih = kind == "biharmonic"
    n_m = p + 1
    n_ch_p = 2 * n_m

    q_th = p + 14
    t_gl, w_gl = leggauss(q_th)
    r_arr_2 = np.array(_SHIFT_RADII, dtype=np.float64)

    r0 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64)
    r1 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64) if is_bih else None

    # Precompute P_tilde(l, m, t_gl) for each m
    pt_by_m = [_p_tilde_table(p, m, t_gl) for m in range(p + 1)]

    # Precompute radial basis values at _SHIFT_RADII and exact 1x1 / 2x2 inverses
    radial_inv: dict[int, np.ndarray] = {}
    for ell in range(p + 1):
        rv0 = _eval_basis_radial(basis, ell, 0, r_arr_2)
        if not is_bih or ell > p - 2:
            radial_inv[ell] = np.array(
                [[1.0 / max(float(np.dot(rv0, rv0)), 1e-300)]]
            )
        else:
            rv1 = _eval_basis_radial(basis, ell, 1, r_arr_2)
            g2 = np.array(
                [
                    [float(np.dot(rv0, rv0)), float(np.dot(rv0, rv1))],
                    [float(np.dot(rv1, rv0)), float(np.dot(rv1, rv1))],
                ],
                dtype=np.float64,
            )
            radial_inv[ell] = np.linalg.inv(g2)

    for j in range(n_lam):
        lj = float(rule.lam[j])
        sj = float(rule.s_decay[j])
        for m in range(p + 1):
            fac_m = (
                math.sqrt(2.0 * math.pi) if m == 0 else (2.0 * math.sqrt(math.pi))
            )
            sgn_m = (
                (1.0 if ((m >> 1) & 1) == 0 else -1.0)
                if (m & 1) == 0
                else (-1.0 if (((m - 1) >> 1) & 1) == 0 else 1.0)
            )
            scale_m = fac_m * sgn_m
            pt_m = pt_by_m[m]

            n_b0 = p - m + 1
            n_b1 = max(p - 2 - m + 1, 0) if is_bih else 0
            rhs0 = np.zeros(n_b0 + n_b1, dtype=np.float64)
            rhs1 = np.zeros(n_b0 + n_b1, dtype=np.float64) if is_bih else None

            for rad in _SHIFT_RADII:
                r_vec = np.array([rad], dtype=np.float64)
                rho = rad * np.sqrt(np.maximum(1.0 - t_gl * t_gl, 0.0))
                z = rad * t_gl
                exp_z = np.exp(sj * z)
                jm_rho = jv(m, lj * rho)
                pw0 = exp_z * jm_rho * w_gl
                pw1 = ((-sj * z) * pw0) if is_bih else None

                for i_l, ell in enumerate(range(m, p + 1)):
                    v0 = (
                        float(_eval_basis_radial(basis, ell, 0, r_vec)[0])
                        * pt_m[i_l]
                    )
                    rhs0[i_l] += float(np.dot(v0, pw0))
                    if is_bih and rhs1 is not None and pw1 is not None:
                        rhs1[i_l] += float(np.dot(v0, pw1))
                    if is_bih and ell <= p - 2:
                        v1 = (
                            float(_eval_basis_radial(basis, ell, 1, r_vec)[0])
                            * pt_m[i_l]
                        )
                        i_b1 = n_b0 + (ell - m)
                        rhs0[i_b1] += float(np.dot(v1, pw0))
                        if rhs1 is not None and pw1 is not None:
                            rhs1[i_b1] += float(np.dot(v1, pw1))

            # Solve per-ell radial Gram system and scatter to cos/sin channels
            sol0 = np.empty(n_b0 + n_b1, dtype=np.float64)
            sol1 = np.empty(n_b0 + n_b1, dtype=np.float64) if is_bih else None
            for i_l, ell in enumerate(range(m, p + 1)):
                ginv = radial_inv[ell]
                if not is_bih or ell > p - 2:
                    sol0[i_l] = scale_m * float(ginv[0, 0]) * rhs0[i_l]
                    if is_bih and sol1 is not None and rhs1 is not None:
                        sol1[i_l] = scale_m * float(ginv[0, 0]) * rhs1[i_l]
                else:
                    i_b1 = n_b0 + (ell - m)
                    vec0 = ginv @ np.array([rhs0[i_l], rhs0[i_b1]])
                    sol0[i_l] = scale_m * float(vec0[0])
                    sol0[i_b1] = scale_m * float(vec0[1])
                    if is_bih and sol1 is not None and rhs1 is not None:
                        vec1 = ginv @ np.array([rhs1[i_l], rhs1[i_b1]])
                        sol1[i_l] = scale_m * float(vec1[0])
                        sol1[i_b1] = scale_m * float(vec1[1])

            for cs in (0,) if m == 0 else (0, 1):
                ch = cs * n_m + m
                ids_mc = _mode_indices_for_m_cs(basis, m, cs)
                r0[j, ch, ids_mc] = sol0
                if is_bih and r1 is not None and sol1 is not None:
                    r1[j, ch, ids_mc] = sol1

    mode_pz = ((basis.parities >> 2) & 1).astype(np.int32)
    mode_channels = [
        [int(basis.mode_cs[mu]) * n_m + int(basis.mode_m[mu])]
        for mu in range(n_modes)
    ]
    (
        w_ev0,
        w_od0,
        w_ev1,
        w_od1,
        idx_ev,
        idx_od,
        e2t_w0,
        e2t_w1,
        e2t_ch,
        e2t_pz_sgn,
    ) = _pack_bessel_t2e_e2t_tables(r0, r1, mode_pz, mode_channels, n_ch_p, n_modes)

    # Zero pre/post transform on +-z; orthogonal O(p^3) Wigner swaps on +-y, +-x!
    w_z2y, w_z2x, _, _ = _build_so3_axis_swaps_cached(p, pde_order)
    pre_mats: tuple[np.ndarray | None, ...] = (None, w_z2y, w_z2x)
    post_mats: tuple[np.ndarray | None, ...] = (None, w_z2y.T, w_z2x.T)
    pre_vals: list[np.ndarray | None] = []
    pre_cols: list[np.ndarray | None] = []
    post_vals: list[np.ndarray | None] = []
    post_cols: list[np.ndarray | None] = []
    for ax, (pm, qm) in enumerate(zip(pre_mats, post_mats, strict=True)):
        if pm is None:
            pre_vals.append(None)
            pre_cols.append(None)
        else:
            pv, pc = pack_sparse_block_verified(
                pm,
                tol=1e-14,
                mode="relative",
                allow_dropped_columns=False,
                name=f"so3_pre_ax{ax}",
            )
            pv.setflags(write=False)
            pc.setflags(write=False)
            pre_vals.append(pv)
            pre_cols.append(pc)
        if qm is None:
            post_vals.append(None)
            post_cols.append(None)
        else:
            qv, qc = pack_sparse_block_verified(
                qm,
                tol=1e-14,
                mode="relative",
                allow_dropped_columns=False,
                name=f"so3_post_ax{ax}",
            )
            qv.setflags(write=False)
            qc.setflags(write=False)
            post_vals.append(qv)
            post_cols.append(qc)

    if kind in ("laplace", "yukawa"):
        global_scale = 1.0 / (4.0 * math.pi * box_extent_key)
        monopole_const = 0.0
    else:
        global_scale = -box_extent_key / (8.0 * math.pi)
        monopole_const = rule.bih_const_c

    # Monopole mode 0 is B_0(u) = val0 = c0[0] / sqrt(4*pi). Engine multiplies
    # by global_scale * monopole_const * (monopole_b_norm**2); we need
    # B_0(v) * L_0 = global_scale * C * sum(w), i.e., L_0 = C * M_0 / val0^2,
    # hence monopole_b_norm = 1 / val0.
    val0 = float(basis.radial_c0[0]) / math.sqrt(4.0 * math.pi)
    monopole_b_norm = 1.0 / max(val0, 1e-300)

    for arr in (w_ev0, w_od0, idx_ev, idx_od, e2t_w0, e2t_ch, e2t_pz_sgn):
        arr.setflags(write=False)
    for arr_opt in (w_ev1, w_od1, e2t_w1):
        if arr_opt is not None:
            arr_opt.setflags(write=False)

    return LegendreBesselExpOperators(
        basis=basis,  # type: ignore[arg-type]
        rule=rule,
        n_gamma=pde_order,
        n_m=n_m,
        use_lz_decoupling=True,
        w_ev0=w_ev0,
        w_od0=w_od0,
        w_ev1=w_ev1,
        w_od1=w_od1,
        idx_ev=idx_ev,
        idx_od=idx_od,
        e2t_w0=e2t_w0,
        e2t_w1=e2t_w1,
        e2t_ch=e2t_ch,
        e2t_pz_sgn=e2t_pz_sgn,
        pre_val_by_axis=tuple(pre_vals),
        pre_col_by_axis=tuple(pre_cols),
        post_val_by_axis=tuple(post_vals),
        post_col_by_axis=tuple(post_cols),
        global_scale=global_scale,
        monopole_b_norm=monopole_b_norm,
        monopole_const=float(monopole_const),
        dim=3,
    )


def build_so3_bessel_exp_operators(
    order: int,
    *,
    kind: str = "laplace",
    tol: float = 1e-9,
    box_extent: float = 1.0,
    kappa: float = 0.0,
) -> LegendreBesselExpOperators:
    """Return cached 3D
    :class:`~volumential.fmm.taylor_m2l.legendre_basis.LegendreBesselExpOperators`
    in :class:`SO3BasisSpec`.
    """
    return _build_so3_bessel_exp_ops_cached(
        int(order),
        str(kind).strip().lower(),
        float(f"{float(tol):.6g}"),
        float(f"{float(box_extent):.12g}"),
        0.0 if abs(float(kappa)) < 1e-14 else float(f"{float(kappa):.10g}"),
    )


@lru_cache(maxsize=128)
def _so3_collocation_nodes_and_pinv(
    order: int, kind: str, param_b_key: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build analytical orthogonal 2-sphere collocation nodes and exact
    pseudoinverse ``(pts, V_pinv)`` for :class:`SO3BasisSpec` (zero ``pinv``
    inversion, resonance-free for Helmholtz, strictly disjoint for List 2/3/4).
    """
    basis = _build_so3_basis_cached(order, kind, param_b_key)
    p = basis.order
    qt = p + 3
    qp = 2 * p + 3
    t_gl, wt = leggauss(qt)
    phi = np.arange(qp, dtype=np.float64) * (2.0 * math.pi / float(qp))
    wp = (2.0 * math.pi) / float(qp)
    tt, pp = np.meshgrid(t_gl, phi, indexing="ij")
    st = np.sqrt(np.maximum(1.0 - tt * tt, 0.0))
    u_sph = np.stack([st * np.cos(pp), st * np.sin(pp), tt], axis=-1).reshape(-1, 3)
    w_sph = (np.broadcast_to(wt[:, None], tt.shape) * wp).ravel()

    r1, r2 = _COLLOC_RADII
    pts = np.ascontiguousarray(np.vstack([r1 * u_sph, r2 * u_sph]), dtype=np.float64)
    w_all = np.concatenate([w_sph, w_sph])
    v_mat = eval_so3_basis(basis, pts)
    r_arr_2 = np.array(_COLLOC_RADII, dtype=np.float64)

    # Analytical V_pinv via exact spherical harmonic orthogonality!
    vw = v_mat.T * w_all[None, :]  # (n_modes, n_pts)
    v_pinv = np.empty_like(vw)
    if basis.pde_order == 2:
        for ell in range(p + 1):
            rv = _eval_basis_radial(basis, ell, 0, r_arr_2)
            inv_d = 1.0 / max(float(np.dot(rv, rv)), 1e-300)
            s0, s1 = ell * ell, (ell + 1) ** 2
            v_pinv[s0:s1] = inv_d * vw[s0:s1]
    else:
        b1_off = (p + 1) ** 2
        for ell in range(p + 1):
            rv0 = _eval_basis_radial(basis, ell, 0, r_arr_2)
            s0, s1 = ell * ell, (ell + 1) ** 2
            if ell <= p - 2:
                rv1 = _eval_basis_radial(basis, ell, 1, r_arr_2)
                g2 = np.array(
                    [
                        [float(np.dot(rv0, rv0)), float(np.dot(rv0, rv1))],
                        [float(np.dot(rv1, rv0)), float(np.dot(rv1, rv1))],
                    ],
                    dtype=np.float64,
                )
                ginv = np.linalg.inv(g2)
                t0, t1 = b1_off + ell * ell, b1_off + (ell + 1) ** 2
                v_pinv[s0:s1] = ginv[0, 0] * vw[s0:s1] + ginv[0, 1] * vw[t0:t1]
                v_pinv[t0:t1] = ginv[1, 0] * vw[s0:s1] + ginv[1, 1] * vw[t0:t1]
            else:
                inv_d = 1.0 / max(float(np.dot(rv0, rv0)), 1e-300)
                v_pinv[s0:s1] = inv_d * vw[s0:s1]

    v_pinv = np.ascontiguousarray(v_pinv, dtype=np.float64)
    pts.setflags(write=False)
    v_pinv.setflags(write=False)
    return pts, v_pinv


def build_so3_m2l_matrices(
    parsed: ParsedTaylorKernel,
    basis: SO3BasisSpec,
    d_arr: np.ndarray,
    *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact 3D M2L matrices ``T_all (M, n_modes, n_modes)`` in
    :class:`SO3BasisSpec` via analytical orthogonal 2-sphere collocation.
    """
    if parsed.dim != 3:
        raise ValueError(f"build_so3_m2l_matrices requires dim=3, got {parsed.dim}")
    d_f64 = np.ascontiguousarray(d_arr, dtype=np.float64)
    m_offs = int(d_f64.shape[0])
    pts, v_pinv = _so3_collocation_nodes_and_pinv(
        basis.order, basis.kind, _quantize_param(basis.param_b)
    )
    dt = np.complex128 if parsed.is_complex else np.float64
    t_all = np.empty((m_offs, basis.n_modes, basis.n_modes), dtype=dt)
    b_ext = float(box_extent)
    delta_pts = pts[:, None, :] - pts[None, :, :]
    v_pinv_t = v_pinv.T
    for m_i in range(m_offs):
        disp = b_ext * (d_f64[m_i][None, None, :] + delta_pts)
        g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
        t_all[m_i] = (v_pinv @ g_mat) @ v_pinv_t
    return np.ascontiguousarray(t_all)


def eval_so3_m2p_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: SO3BasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free M2P matrix ``(N_pts, n_modes)`` in
    :class:`SO3BasisSpec`.
    """
    pts, v_pinv = _so3_collocation_nodes_and_pinv(
        basis.order, basis.kind, _quantize_param(basis.param_b)
    )
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (w_f64[:, None, :] - pts[None, :, :])
    dt = np.complex128 if parsed.is_complex else np.float64
    g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    return np.ascontiguousarray(g_mat @ v_pinv.T)


def eval_so3_p2l_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: SO3BasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free P2L matrix ``(n_modes, N_pts)`` in
    :class:`SO3BasisSpec`.
    """
    pts, v_pinv = _so3_collocation_nodes_and_pinv(
        basis.order, basis.kind, _quantize_param(basis.param_b)
    )
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (pts[:, None, :] - w_f64[None, :, :])
    dt = np.complex128 if parsed.is_complex else np.float64
    g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    return np.ascontiguousarray(v_pinv @ g_mat)


@lru_cache(maxsize=64)
def _build_so3_svd_ops_cached(
    order: int,
    parsed: ParsedTaylorKernel,
    tol_key: float,
    box_extent_key: float,
) -> SVDOperators:
    """Build and cache 3D :class:`SVDOperators` in :class:`SO3BasisSpec`."""
    p = int(order)
    kb = parsed.param_at_extent(box_extent_key)
    basis = build_so3_basis(p, kind=parsed.kind, param_b=kb)
    q_offs = _canonical_quadrant_offsets(3)
    t_quad = build_so3_m2l_matrices(
        parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
    )
    cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)  # type: ignore[arg-type]
    cone_pairs: tuple[SVDConePairOps, ...] = (cp0, cp0, cp0)

    w_z2y, w_z2x, _, _ = _build_so3_axis_swaps_cached(p, basis.pde_order)
    sw_z2y_v, sw_z2y_c = pack_sparse_block_verified(
        w_z2y,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="so3_svd_z2y",
    )
    sw_z2x_v, sw_z2x_c = pack_sparse_block_verified(
        w_z2x,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="so3_svd_z2x",
    )
    sw_y2z_tv, sw_y2z_tc = pack_sparse_block_verified(
        w_z2y.T,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="so3_svd_y2z_t",
    )
    sw_x2z_tv, sw_x2z_tc = pack_sparse_block_verified(
        w_z2x.T,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="so3_svd_x2z_t",
    )
    for arr in (
        q_offs,
        sw_z2y_v,
        sw_z2y_c,
        sw_z2x_v,
        sw_z2x_c,
        sw_y2z_tv,
        sw_y2z_tc,
        sw_x2z_tv,
        sw_x2z_tc,
    ):
        arr.setflags(write=False)

    return SVDOperators(
        basis=basis,  # type: ignore[arg-type]
        parsed=parsed,
        tol=tol_key,
        is_complex=parsed.is_complex,
        cone_pair_ops=cone_pairs,
        swap_z2y_val=sw_z2y_v,
        swap_z2y_col=sw_z2y_c,
        swap_z2x_val=sw_z2x_v,
        swap_z2x_col=sw_z2x_c,
        swap_y2z_t_val=sw_y2z_tv,
        swap_y2z_t_col=sw_y2z_tc,
        swap_x2z_t_val=sw_x2z_tv,
        swap_x2z_t_col=sw_x2z_tc,
        quad_offsets=q_offs,
        dim=3,
        full_signed_cones=False,
    )


def build_so3_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
) -> SVDOperators:
    """Return cached 3D
    :class:`~volumential.fmm.taylor_m2l.operators.SVDOperators` in
    :class:`SO3BasisSpec`.
    """
    eff_ext = 1.0 if parsed.is_homogeneous else float(f"{float(box_extent):.12g}")
    return _build_so3_svd_ops_cached(
        int(order), parsed, float(f"{float(tol):.6g}"), eff_ext
    )


# ---------------------------------------------------------------------------
# 5. M2M Mode Auto-Dispatch Policy
# ---------------------------------------------------------------------------


def rsr_cyclic_gpu_local_mem_bytes(
    order_mid: int,
    order_par: int | None = None,
    *,
    dtype: Any = np.float64,
) -> int:
    """Return ``__local`` shared-memory bytes per work-group for GPU Cyclic RSR."""
    p_mid = int(order_mid) + 1
    p_par = p_mid if order_par is None else int(order_par) + 1
    itemsize = int(np.dtype(dtype).itemsize)
    return (12 * p_mid * p_mid + p_par * p_par) * itemsize


def resolve_m2m_mode(
    m2m_mode: str,
    *,
    basis_kind: str,
    dim: int,
    kernel_kind: str,
    max_order: int,
    has_custom_pde: bool = False,
    device_kind: str | None = None,
    local_mem_size: int | None = None,
    work_dtype: Any = np.float64,
    param_child: float = 0.0,
) -> str:
    """Resolve ``m2m_mode in ('auto', 'dense_wh', 'rotate_shift_rotate')``.

    On CPU (including ``backend='loopty-c'``), ``'auto'`` selects
    ``'rotate_shift_rotate'`` at ``max_order >= AUTO_RSR_ORDER_THRESHOLD``
    (or ``AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD`` for Helmholtz). On OpenCL GPUs
    when *local_mem_size* is known, ``'auto'`` additionally requires the
    ``__local`` shared-memory footprint of the fused cyclic kernel (including
    intermediate-order padding for nonzero *param_child*) to fit within
    ``local_mem_size // 2`` so 48 KiB GPUs retain at least 2 work-groups
    per multiprocessor. Explicit ``m2m_mode='rotate_shift_rotate'`` is always
    honored for eligible 3D isotropic PDEs.
    """
    mode = str(m2m_mode).strip().lower()
    if mode not in ("auto", "dense_wh", "rotate_shift_rotate"):
        raise ValueError(
            f"unknown m2m_mode={m2m_mode!r}; expected 'auto', 'dense_wh', "
            "or 'rotate_shift_rotate'"
        )
    eligible = (
        int(dim) == 3
        and str(basis_kind).strip().lower() in ("legendre", "recurrence")
        and not has_custom_pde
        and str(kernel_kind).strip().lower()
        in ("laplace", "yukawa", "helmholtz", "biharmonic")
    )
    if mode == "dense_wh":
        return "dense_wh"
    if mode == "rotate_shift_rotate":
        if not eligible:
            raise ValueError(
                "m2m_mode='rotate_shift_rotate' requires dim=3, "
                "basis in ('legendre', 'recurrence'), and an isotropic 3D PDE "
                f"(laplace/yukawa/helmholtz/biharmonic); got dim={dim}, "
                f"basis_kind={basis_kind!r}, kind={kernel_kind!r}"
            )
        return "rotate_shift_rotate"
    if not eligible:
        return "dense_wh"
    thresh = (
        AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD
        if str(kernel_kind).strip().lower() == "helmholtz"
        else AUTO_RSR_ORDER_THRESHOLD
    )
    if int(max_order) < thresh:
        return "dense_wh"
    if (
        device_kind is not None
        and str(device_kind).strip().lower() == "gpu"
        and local_mem_size is not None
        and int(local_mem_size) > 0
    ):
        pad = _cyclic_mid_padding(
            str(kernel_kind).strip().lower(),
            _quantize_param(2.0 * float(param_child)),
        )
        smem_bytes = rsr_cyclic_gpu_local_mem_bytes(
            int(max_order) + pad, int(max_order), dtype=work_dtype
        )
        if smem_bytes > int(local_mem_size) // 2:
            return "dense_wh"
    return "rotate_shift_rotate"


__all__ = [
    "AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD",
    "AUTO_RSR_ORDER_THRESHOLD",
    "BETA_BODY_DIAG",
    "RSR_SUPPORTED_KINDS",
    "R_CUBE_CIRCUM",
    "R_DIAG_SHIFT",
    "RSROperators",
    "SO3BasisSpec",
    "apply_rsr_l2l_numpy",
    "apply_rsr_m2m_numpy",
    "build_rsr_dense_octant_m2m",
    "build_rsr_m2m_operators",
    "build_so3_axis_swaps",
    "build_so3_basis",
    "build_so3_bessel_exp_operators",
    "build_so3_m2l_matrices",
    "build_so3_svd_operators",
    "build_wigner_dy_cos_sin",
    "eval_so3_basis",
    "eval_so3_m2p_kernel_mat",
    "eval_so3_p2l_kernel_mat",
    "resolve_m2m_mode",
    "rsr_cyclic_gpu_local_mem_bytes",
]
