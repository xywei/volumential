# SPDX-License-Identifier: MIT
"""Two-Regime Symbolic Wideband FMM Engine with Sub-Wavelength Crossover Bridge.

Combines every Wave-14c component into an end-to-end 2D/3D wideband FMM
supporting arbitrary uniform/sparse particle clouds across:

* **3D / 2D Helmholtz** (potential, potential + gradient, double-layer, and
  arbitrary symbolic mixed derivatives),
* **3D Time-Harmonic Maxwell** (:math:`\\mathbf{E}, \\mathbf{H}` from 2
  tangential signatures), and
* **3D Time-Harmonic Navier Elastodynamics**
  (:math:`\\mathbf{u}, \\boldsymbol{\\sigma}` from 1 :math:`P`-wave + 2
  :math:`S`-wave signatures).

Tree levels partition automatically per wave branch :math:`k_\\alpha` at
:math:`k_\\alpha H_{\\mathrm{switch}}`:

* **Super-wavelength levels**
  (:math:`k_\\alpha H_\\ell \\ge k H_{\\mathrm{switch}}`):
  Zero-Table L1-resident Clenshaw :math:`T_L` M2L (or optional classical
  dense :math:`T_L` baseline) + compact ``pswf0`` local spherical interpolation
  + ``8x`` octant phase butterfly M2M/L2L.
* **Sub-wavelength levels** (:math:`k_\\alpha H_\\ell < k H_{\\mathrm{switch}}`):
  Orthonormal PDE-conforming tensor-Legendre expansions connected seamlessly
  at :math:`\\ell_{\\mathrm{switch}}` via the exact closed-form spherical
  Bessel :math:`j_n(k_\\alpha H / 2)` ``T2S`` / ``S2T`` projection bridge
  (:class:`T2SS2TBridge`, :func:`build_t2s_s2t_bridge`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy import special

from volumential.fmm.directional_fmm.envelope_basis import (
    IsotropicPDEBasis,
    build_isotropic_pde_basis,
    eval_isotropic_pde_basis,
)
from volumential.fmm.wideband_fmm.clenshaw_m2l import (
    CousinGroupedM2LPlan,
    DenseTLTable,
    M2LBackend,
    apply_clenshaw_m2l,
    apply_dense_m2l,
    build_cousin_grouped_m2l_plan,
    build_dense_tl_table,
    expand_plan_for_channels,
)
from volumential.fmm.wideband_fmm.pswf_interp import (
    InterpBackend,
    PSWFLevelTransferPlan,
    apply_pswf_octant_l2l,
    apply_pswf_octant_m2m,
    build_pswf_level_transfer_plan,
)
from volumential.fmm.wideband_fmm.signature_grid import (
    RokhlinCoefficientTable,
    SignatureGrid,
    build_rokhlin_coefficient_table,
    build_signature_grid,
    select_rokhlin_bandwidth,
    table_compression_metrics,
)
from volumential.fmm.wideband_fmm.symbolic_lift import (
    SymbolicPDESpec,
    compile_helmholtz_spec,
    direct_helmholtz_potential,
    direct_maxwell_fields,
    direct_navier_elastodynamics,
    l2p_symbolic_box,
    p2m_symbolic_box,
    rokhlin_l2p_prefactor,
)


M2LMode = Literal["clenshaw", "dense"]


@dataclass(frozen=True)
class WidebandFMMConfig:
    """Configuration for :class:`WidebandFMMEngine`.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar pde_spec: Compiled
        :class:`~volumential.fmm.wideband_fmm.symbolic_lift.SymbolicPDESpec`.
        If ``None``, a scalar Helmholtz spec is constructed from ``wavenumber``.
    :ivar wavenumber: Fallback Helmholtz wavenumber when ``pde_spec`` is ``None``.
    :ivar n_levels: Finest tree level :math:`L_{\\max} \\ge 2`.
    :ivar domain_size: Root bounding-box side length :math:`D > 0`.
    :ivar domain_min: Optional lower corner of length ``dim`` (defaults to
        ``(-D/2, ..., -D/2)``).
    :ivar tol: Target relative accuracy tolerance (default ``1e-6``).
    :ivar kh_switch: Crossover electrical box size :math:`k H_{\\mathrm{switch}}`
        below which levels switch to sub-wavelength PDE-conforming Legendre
        (default ``4.0``).
    :ivar oversample_theta: Polar oversampling factor :math:`\\beta \\ge 1.0`
        (default ``1.3``).
    :ivar pswf_half_width: Half-width :math:`w` of compact ``pswf0`` polar
        interpolation stencil (default ``8``, i.e. 16 taps).
    :ivar subwavelength_order: Polynomial order :math:`p` for sub-wavelength
        orthonormal Legendre levels (default ``6``).
    :ivar m2l_mode: ``"clenshaw"`` (zero-table L1-resident Clenshaw :math:`T_L`)
        or ``"dense"`` (classical precomputed dense :math:`T_L` baseline).
    :ivar backend: Execution backend: ``"loopty-c"`` (AVX-512 OpenMP Native-C)
        or ``"numpy"`` (reference NumPy).
    :ivar strict_below_turning_point: If ``True``, strictly cap Rokhlin order
        :math:`L < 2 k H`.
    :ivar include_near_field: Whether :meth:`WidebandFMMEngine.evaluate`
        includes List-1 direct near-field interactions by default.
    """

    dim: int = 3
    pde_spec: SymbolicPDESpec | None = None
    wavenumber: float = 1.0
    n_levels: int = 3
    domain_size: float = 1.0
    domain_min: tuple[float, ...] | None = None
    tol: float = 1e-6
    kh_switch: float = 4.0
    oversample_theta: float = 1.3
    pswf_half_width: int = 8
    subwavelength_order: int = 6
    m2l_mode: M2LMode = "clenshaw"
    backend: M2LBackend = "loopty-c"
    strict_below_turning_point: bool = False
    include_near_field: bool = True


@dataclass(frozen=True)
class T2SS2TBridge:
    """Exact closed-form spherical Bessel :math:`j_n(k H / 2)` crossover bridge.

    Converts orthonormal PDE-conforming tensor-Legendre multipoles on a
    sub-wavelength box of side :math:`H` to outgoing :math:`S^{d-1}` signatures
    (``T2S``) and converts quadrature-weighted local :math:`S^{d-1}` signatures
    back to orthonormal Legendre local expansions (``S2T``) with zero
    re-discretization and exact parity preservation.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar wavenumber: Wavenumber :math:`k`.
    :ivar box_size: Sub-wavelength box side length :math:`H`.
    :ivar order: Legendre polynomial degree :math:`p`.
    :ivar basis: Orthonormal
        :class:`~volumential.fmm.directional_fmm.envelope_basis.IsotropicPDEBasis`
        on :math:`[-1/2, 1/2]^d`.
    :ivar t2s_mat: Matrix ``(n_dir, n_modes)`` mapping Legendre multipole
        coefficients to outgoing :math:`S^{d-1}` signature point values.
    :ivar s2t_mat: Matrix ``(n_modes, n_dir)`` mapping quadrature-weighted
        local :math:`S^{d-1}` signatures to orthonormal Legendre local
        coefficients.
    """

    dim: int
    wavenumber: float
    box_size: float
    order: int
    basis: IsotropicPDEBasis
    t2s_mat: np.ndarray
    s2t_mat: np.ndarray


@dataclass(frozen=True)
class WidebandFMMResult:
    """Evaluation output and stage-level telemetry from :class:`WidebandFMMEngine`.

    :ivar potential: Target field values ``(n_tgt, n_output_components)``.
    :ivar timings: Per-stage wall times in seconds (``p2m_s``, ``m2m_s``,
        ``m2l_s``, ``l2l_s``, ``l2p_s``, ``bridge_s``, ``near_field_s``,
        ``far_field_s``, ``total_s``).
    :ivar level_stats: Per-branch, per-level regime and memory compression stats.
    """

    potential: np.ndarray
    timings: dict[str, float]
    level_stats: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class _TreeLevel:
    """Active occupied boxes at one level of the uniform octree/quadtree."""

    level: int
    box_size: float
    coords: np.ndarray  # (n_boxes, dim) int32
    centers: np.ndarray  # (n_boxes, dim) float64
    coord_to_idx: dict[tuple[int, ...], int]
    child_slots: np.ndarray  # (n_boxes, 2^d) int32 into level+1 (0 if empty)
    child_mask: np.ndarray  # (n_boxes, 2^d) float64 in {0.0, 1.0}
    parent_idx: np.ndarray  # (n_boxes,) int32 into level-1
    child_octant: np.ndarray  # (n_boxes,) int32 in 0..2^d-1
    base_m2l_plan: CousinGroupedM2LPlan


@dataclass
class _SubwavelengthLevelOps:
    """Orthonormal PDE-conforming Legendre operators for a sub-wavelength level."""

    level: int
    box_size: float
    basis: IsotropicPDEBasis
    m2l_ops: np.ndarray  # (n_active_cousins, n_modes, n_modes) complex128
    m2m_ops: np.ndarray  # (2^d, n_modes_parent, n_modes_child) complex128
    l2l_ops: np.ndarray  # (2^d, n_modes_child, n_modes_parent) complex128


@dataclass
class _BranchPlan:
    """Precomputed two-regime operators for one symbolic PDE wave branch."""

    branch_index: int
    wavenumber: float
    n_channels: int
    polar_sign: int
    switch_level: int  # Finest super-wavelength level (or 1 if all sub-wavelength)
    grids: dict[int, SignatureGrid]
    coeff_tables: dict[int, RokhlinCoefficientTable]
    m2l_plans: dict[int, CousinGroupedM2LPlan]
    dense_tables: dict[int, DenseTLTable]
    pswf_transfers: dict[int, PSWFLevelTransferPlan]  # keyed by child level ell
    sub_ops: dict[int, _SubwavelengthLevelOps]
    bridge: T2SS2TBridge | None
    bridge_child_phases: np.ndarray | None  # (2^d, n_dir_switch) for T2S/S2T shift


def _eval_tensor_legendre_fourier_1d(
    order: int,
    z: np.ndarray,
    *,
    sign: int,
) -> np.ndarray:
    """Evaluate :math:`\\int_{-1}^{1} e^{\\mathrm{sign}\\cdot i z u}
    \\tilde{P}_n(u)\\, du = \\sqrt{2(2n+1)} (\\mathrm{sign}\\cdot i)^n j_n(z)`.

    Returns array of shape ``(order + 1, z.size)`` (``complex128``).
    """
    z_arr = np.asarray(z, dtype=np.float64).ravel()
    out = np.empty((order + 1, z_arr.size), dtype=np.complex128)
    s_i = 1j if sign >= 0 else -1j
    for n in range(order + 1):
        scale = math.sqrt(2.0 * (2 * n + 1)) * (s_i**n)
        out[n, :] = scale * special.spherical_jn(n, z_arr)
    return out


def build_t2s_s2t_bridge(
    wavenumber: float,
    box_size: float,
    order: int,
    grid: SignatureGrid,
) -> T2SS2TBridge:
    """Build the exact closed-form :math:`j_n(k H / 2)` ``T2S`` / ``S2T`` bridge.

    Projects orthonormal PDE-conforming tensor-Legendre basis functions on
    :math:`[-H/2, H/2]^d` directly onto plane waves :math:`e^{\\pm i k
    \\hat{\\mathbf{s}}\\cdot\\mathbf{r}}`
    on ``grid`` using the exact Gegenbauer--Rayleigh identity
    :math:`\\int_{-1}^1 e^{\\pm i z u} \\tilde{P}_n(u)\\, du = \\sqrt{2(2n+1)}(\\pm
    i)^n j_n(z)`.
    """
    dim = grid.dim
    k = float(wavenumber)
    h = float(box_size)
    react = (k * h) ** 2
    basis = build_isotropic_pde_basis(dim, order, react)

    half_kh = 0.5 * k * h
    fx_m = _eval_tensor_legendre_fourier_1d(order, half_kh * grid.sx, sign=-1)
    fy_m = _eval_tensor_legendre_fourier_1d(order, half_kh * grid.sy, sign=-1)
    fx_p = np.conj(fx_m)
    fy_p = np.conj(fy_m)

    mi = basis.multi_indices
    if dim == 2:
        phi_m = fx_m[mi[:, 0], :] * fy_m[mi[:, 1], :]
        phi_p = fx_p[mi[:, 0], :] * fy_p[mi[:, 1], :]
    else:
        fz_m = _eval_tensor_legendre_fourier_1d(order, half_kh * grid.sz, sign=-1)
        fz_p = np.conj(fz_m)
        phi_m = fx_m[mi[:, 0], :] * fy_m[mi[:, 1], :] * fz_m[mi[:, 2], :]
        phi_p = fx_p[mi[:, 0], :] * fy_p[mi[:, 1], :] * fz_p[mi[:, 2], :]

    # Rescale by (1/2)^d because basis.Q_loc / Q_src are orthonormal on [-1/2, 1/2]^d
    # (norm_u = sqrt(2) * P_tilde(2*u) -> integral on [-1/2, 1/2] = (1/sqrt(2)) *
    # integral on [-1, 1]).
    # Wait: check normalization!
    # eval_isotropic_pde_basis evaluates P_hat_n(u) = sqrt(2n+1) P_n(2u) on u in
    # [-1/2, 1/2],
    # which satisfies int_{-1/2}^{1/2} P_hat_m(u) P_hat_n(u) du = delta_mn!
    # Check: int_{-1/2}^{1/2} e^{i k H s u} sqrt(2n+1) P_n(2u) du
    #   = (1/2) int_{-1}^{1} e^{i (kH/2) s v} sqrt(2n+1) P_n(v) dv
    #   = (1/2) * sqrt(2n+1) * 2 * i^n j_n(kH s / 2)
    #   = sqrt(2n+1) i^n j_n(kH s / 2) = (1 / sqrt(2)) *
    # _eval_tensor_legendre_fourier_1d!
    # Let's include exact factor (1 / sqrt(2))**dim!
    norm_fac = (1.0 / math.sqrt(2.0)) ** dim
    phi_m = phi_m * norm_fac
    phi_p = phi_p * norm_fac

    # Note: e^{-i k s . (y - c)} = sum_n phi_m[n, s] * P_hat_n((y - c)/H)
    # IsotropicPDEBasis is self-adjoint (real orthonormal Q on [-1/2, 1/2]^d),
    # so for multipole m_src = Q^T @ sum_p q_p P_hat((y_p - c)/H):
    #   M(s) = phi_m^T @ (Q @ m_src)  =>  t2s_mat = phi_m.T @ Q!
    t2s_mat = np.ascontiguousarray(phi_m.T @ basis.Q, dtype=np.complex128)

    # For local expansion phi(x) = pref * sum_s exp(+i k s . (x - c)) L_tilde(s):
    #   coeff_tensor = pref * phi_p @ L_tilde
    #   b_loc = Q^T @ coeff_tensor = (pref * Q^T @ phi_p) @ L_tilde!
    pref = rokhlin_l2p_prefactor(dim, k)
    s2t_mat = np.ascontiguousarray(pref * (basis.Q.T @ phi_p), dtype=np.complex128)

    return T2SS2TBridge(
        dim=dim,
        wavenumber=k,
        box_size=h,
        order=order,
        basis=basis,
        t2s_mat=t2s_mat,
        s2t_mat=s2t_mat,
    )


def _tensor_gl_points_weights(dim: int, n_1d: int) -> tuple[np.ndarray, np.ndarray]:
    """Return tensor Gauss--Legendre points on ``[-1/2, 1/2]^dim`` and weights."""
    x1, w1 = np.polynomial.legendre.leggauss(n_1d)
    u1 = 0.5 * x1
    wu1 = 0.5 * w1
    if dim == 2:
        gx, gy = np.meshgrid(u1, u1, indexing="ij")
        gw = wu1[:, None] * wu1[None, :]
        return np.column_stack([gx.ravel(), gy.ravel()]), gw.ravel()
    gx, gy, gz = np.meshgrid(u1, u1, u1, indexing="ij")
    gw = wu1[:, None, None] * wu1[None, :, None] * wu1[None, None, :]
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]), gw.ravel()


def _build_subwavelength_level_ops(
    level: int,
    box_size: float,
    wavenumber: float,
    order: int,
    m2l_plan: CousinGroupedM2LPlan,
    parent_basis: IsotropicPDEBasis | None,
) -> _SubwavelengthLevelOps:
    """Build orthonormal PDE-conforming Legendre M2L, M2M, and L2L operators."""
    dim = m2l_plan.dim
    k = float(wavenumber)
    h = float(box_size)
    basis = build_isotropic_pde_basis(dim, order, (k * h) ** 2)

    # Exact quadrature projection on [-1/2, 1/2]^dim (n_1d = order + 2 gives exact
    # polynomial integration up to degree 2*order + 3).
    n_q = order + 2
    pts_u, w_u = _tensor_gl_points_weights(dim, n_q)
    # Basis values at quadrature points: (n_q^d, n_modes)
    v_basis = eval_isotropic_pde_basis(basis, pts_u)
    # Weighted projection matrices: since Q^T (V^T W V) Q = I,
    # b_loc = v_basis^T @ diag(w_u) @ f_vals!
    proj_loc = (v_basis * w_u[:, None]).T  # (n_modes, n_quad)
    proj_src = v_basis * w_u[:, None]  # (n_quad, n_modes)

    # Canonical List-2 M2L matrices for active cousin offsets:
    # M2L_c[m, n] = int_tgt int_src phi_m(u_t) G_k(d_c + H*(u_t - u_s))
    # phi_n(u_s) du_s du_t.
    # Exploit exact hyperoctahedral symmetry (O_h in 3D: 316 offsets -> 16
    # canonical orbits; D_4 in 2D: 40 offsets -> 7 orbits) so quadrature
    # Green's matrices are built only once per canonical orbit!
    nc = m2l_plan.n_active_cousins
    n_m = basis.n_modes
    m2l_ops = np.zeros((nc, n_m, n_m), dtype=np.complex128)
    pts_phys = pts_u * h
    diff_base = pts_phys[:, None, :] - pts_phys[None, :, :]
    mi = basis.multi_indices
    mi_map = {tuple(int(v) for v in row): i for i, row in enumerate(mi)}
    q_mat = basis.Q

    orbit_mats: dict[tuple[int, ...], np.ndarray] = {}
    u_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], np.ndarray] = {}

    for c_idx in range(nc):
        d = m2l_plan.active_offsets[c_idx]
        abs_d = np.abs(d)
        ord_idx = np.argsort(abs_d, kind="stable")
        d_orb = tuple(int(abs_d[int(r)]) for r in ord_idx)
        pi = [0] * dim
        for r in range(dim):
            pi[int(ord_idx[r])] = r
        sigma = tuple(-1 if int(d[a]) < 0 else 1 for a in range(dim))

        if d_orb not in orbit_mats:
            d_vec = np.asarray(d_orb, dtype=np.float64) * h
            r_mat = np.linalg.norm(diff_base + d_vec[None, None, :], axis=2)
            if dim == 3:
                g_mat = np.exp(1j * k * r_mat) / (4.0 * math.pi * r_mat)
            else:
                g_mat = (0.25j) * special.hankel1(0, k * r_mat)
            orbit_mats[d_orb] = (proj_loc @ g_mat) @ proj_src

        g_key = (sigma, tuple(pi))
        u_g = u_cache.get(g_key)
        if u_g is None:
            perm_idx = np.empty(mi.shape[0], dtype=np.int32)
            sgn = np.ones(mi.shape[0], dtype=np.float64)
            for row_i, al in enumerate(mi):
                beta = [0] * dim
                s_val = 1.0
                for a in range(dim):
                    beta[pi[a]] = int(al[a])
                    if sigma[a] < 0 and (int(al[a]) & 1):
                        s_val = -s_val
                perm_idx[row_i] = mi_map[tuple(beta)]
                sgn[row_i] = s_val
            u_g = np.ascontiguousarray(q_mat.T @ (sgn[:, None] * q_mat[perm_idx, :]))
            u_cache[g_key] = u_g
        m2l_ops[c_idx] = (u_g @ orbit_mats[d_orb]) @ u_g.T

    # Child <-> Parent M2M / L2L operators (2^d octants)
    n_oct = 1 << dim
    if parent_basis is not None:
        n_mp = parent_basis.n_modes
        m2m_ops = np.zeros((n_oct, n_mp, n_m), dtype=np.complex128)
        l2l_ops = np.zeros((n_oct, n_m, n_mp), dtype=np.complex128)
        for oct_id in range(n_oct):
            shift = np.array(
                [0.25 if ((oct_id >> a) & 1) else -0.25 for a in range(dim)],
                dtype=np.float64,
            )
            pts_in_par = 0.5 * pts_u + shift[None, :]
            v_par = eval_isotropic_pde_basis(parent_basis, pts_in_par)
            # L2L: project parent basis restricted to child box onto child basis
            l2l_ops[oct_id] = proj_loc @ v_par
            # M2M: exact transpose of L2L for self-adjoint isotropic basis!
            m2m_ops[oct_id] = (v_par * w_u[:, None]).T @ v_basis
    else:
        m2m_ops = np.zeros((n_oct, 0, n_m), dtype=np.complex128)
        l2l_ops = np.zeros((n_oct, n_m, 0), dtype=np.complex128)

    return _SubwavelengthLevelOps(
        level=level,
        box_size=h,
        basis=basis,
        m2l_ops=m2l_ops,
        m2m_ops=m2m_ops,
        l2l_ops=l2l_ops,
    )


def _build_uniform_active_tree(
    points: np.ndarray,
    *,
    dim: int,
    n_levels: int,
    domain_size: float,
    domain_min: np.ndarray,
) -> tuple[list[_TreeLevel], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build active-box octree/quadtree hierarchy and leaf point CSR buckets.

    Returns ``(levels, leaf_pt_ptr, leaf_pt_order, leaf_box_of_pt, list1_pairs)``.
    """
    h_leaf = domain_size / float(1 << n_levels)
    n_grid = 1 << n_levels

    # Map every point to its leaf integer box coordinate
    rel = (points - domain_min[None, :]) / h_leaf
    pt_coords = np.floor(rel).astype(np.int32)
    pt_coords = np.clip(pt_coords, 0, n_grid - 1)

    # Deduplicate occupied leaf boxes in deterministic lexicographic order
    unique_leaf, inv = np.unique(pt_coords, axis=0, return_inverse=True)
    inv = inv.astype(np.int32).ravel()
    n_leaves = int(unique_leaf.shape[0])

    # Sort points by leaf box for contiguous CSR buckets
    order = np.argsort(inv, kind="mergesort").astype(np.int32)
    counts = np.bincount(inv, minlength=n_leaves).astype(np.int32)
    leaf_ptr = np.zeros((n_leaves + 1,), dtype=np.int32)
    np.cumsum(counts, out=leaf_ptr[1:])

    # Build active boxes bottom-up from n_levels down to 0
    coords_by_level: list[np.ndarray] = [np.empty((0, dim), dtype=np.int32)] * (
        n_levels + 1
    )
    coords_by_level[n_levels] = unique_leaf.astype(np.int32)
    for ell in range(n_levels - 1, -1, -1):
        par_coords = coords_by_level[ell + 1] >> 1
        coords_by_level[ell] = np.unique(par_coords, axis=0).astype(np.int32)

    n_oct = 1 << dim
    levels: list[_TreeLevel] = []
    coord_maps: list[dict[tuple[int, ...], int]] = []
    for ell in range(n_levels + 1):
        c_arr = coords_by_level[ell]
        cmap = {tuple(int(v) for v in row): i for i, row in enumerate(c_arr)}
        coord_maps.append(cmap)

    for ell in range(n_levels + 1):
        c_arr = coords_by_level[ell]
        n_b = int(c_arr.shape[0])
        h_ell = domain_size / float(1 << ell)
        centers = domain_min[None, :] + (c_arr.astype(np.float64) + 0.5) * h_ell

        if ell > 0:
            par_map = coord_maps[ell - 1]
            par_idx = np.empty(n_b, dtype=np.int32)
            ch_oct = np.empty(n_b, dtype=np.int32)
            for i, row in enumerate(c_arr):
                p_key = tuple(int(v >> 1) for v in row)
                par_idx[i] = par_map[p_key]
                oct_id = 0
                for a in range(dim):
                    if int(row[a]) & 1:
                        oct_id |= 1 << a
                ch_oct[i] = oct_id
        else:
            par_idx = np.zeros(n_b, dtype=np.int32)
            ch_oct = np.zeros(n_b, dtype=np.int32)

        ch_slots = np.zeros((n_b, n_oct), dtype=np.int32)
        ch_mask = np.zeros((n_b, n_oct), dtype=np.float64)
        if ell < n_levels:
            ch_arr = coords_by_level[ell + 1]
            for ch_i, row in enumerate(ch_arr):
                p_key = tuple(int(v >> 1) for v in row)
                p_i = coord_maps[ell][p_key]
                oct_id = 0
                for a in range(dim):
                    if int(row[a]) & 1:
                        oct_id |= 1 << a
                ch_slots[p_i, oct_id] = ch_i
                ch_mask[p_i, oct_id] = 1.0

        m2l_plan = (
            build_cousin_grouped_m2l_plan(c_arr, dim=dim, n_channels=1)
            if ell >= 2
            else build_cousin_grouped_m2l_plan(
                np.zeros((0, dim), dtype=np.int32), dim=dim, n_channels=1
            )
        )
        levels.append(
            _TreeLevel(
                level=ell,
                box_size=h_ell,
                coords=c_arr,
                centers=centers,
                coord_to_idx=coord_maps[ell],
                child_slots=ch_slots,
                child_mask=ch_mask,
                parent_idx=par_idx,
                child_octant=ch_oct,
                base_m2l_plan=m2l_plan,
            )
        )

    # Build exact List-1 colleague pairs at leaf level (including self): |c_t -
    # c_s|_inf <= 1
    leaf_map = coord_maps[n_levels]
    l1_pairs: list[tuple[int, int]] = []
    if dim == 2:
        nbr_offsets = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    else:
        nbr_offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        ]
    for t_i, row in enumerate(unique_leaf):
        for off in nbr_offsets:
            key = tuple(int(row[a]) + off[a] for a in range(dim))
            s_i = leaf_map.get(key)
            if s_i is not None:
                l1_pairs.append((t_i, s_i))
    list1_arr = np.asarray(l1_pairs, dtype=np.int32).reshape(-1, 2)
    return levels, leaf_ptr, order, inv, list1_arr


class WidebandFMMEngine:
    """Two-regime symbolic wideband FMM engine (Wave-14c).

    Executes:

    1. **Super-wavelength levels**
       (:math:`k_\\alpha H_\\ell \\ge k H_{\\mathrm{switch}}`):
       L1-resident 15-radius (3D) / 7-radius (2D) Clenshaw-tiled :math:`T_L` M2L
       + compact ``pswf0`` local spherical interpolation + ``8x`` octant phase
       butterfly M2M/L2L.
    2. **Sub-wavelength levels**
       (:math:`k_\\alpha H_\\ell < k H_{\\mathrm{switch}}`):
       Orthonormal PDE-conforming tensor-Legendre expansions connected via the
       exact closed-form spherical Bessel :math:`j_n(k_\\alpha H / 2)` ``T2S`` /
       ``S2T`` crossover bridge.
    3. **Symbolic polarization compression**: reuses the exact same scalar
       Clenshaw M2L across 3D Helmholtz+grad (1 channel -> 4 outputs), 3D
       Maxwell (2 tangential channels -> 6 outputs), and 3D Navier
       elastodynamics (1 P + 2 S channels -> 9 outputs).
    """

    def __init__(
        self,
        config: WidebandFMMConfig,
        sources: np.ndarray,
        targets: np.ndarray | None = None,
    ) -> None:
        """Build tree hierarchy, Rokhlin tables, ``pswf0`` stencils, and crossover
        bridges."""
        self.config = config
        self.spec = (
            compile_helmholtz_spec(config.wavenumber, dim=config.dim)
            if config.pde_spec is None
            else config.pde_spec
        )
        if self.spec.dim != config.dim:
            raise ValueError(
                f"config.dim={config.dim} does not match "
                f"pde_spec.dim={self.spec.dim}"
            )
        if config.n_levels < 2:
            raise ValueError(f"n_levels must be >= 2, got {config.n_levels}")

        self.dim = config.dim
        self.sources = np.ascontiguousarray(sources, dtype=np.float64)
        self.same_src_tgt = targets is None
        self.targets = (
            self.sources
            if targets is None
            else np.ascontiguousarray(targets, dtype=np.float64)
        )
        if self.sources.ndim != 2 or self.sources.shape[1] != self.dim:
            raise ValueError(
                f"sources must have shape (n_src, {self.dim}), "
                f"got {self.sources.shape}"
            )
        if self.targets.ndim != 2 or self.targets.shape[1] != self.dim:
            raise ValueError(
                f"targets must have shape (n_tgt, {self.dim}), "
                f"got {self.targets.shape}"
            )

        if config.domain_min is None:
            self.domain_min = np.full(
                self.dim, -0.5 * config.domain_size, dtype=np.float64
            )
        else:
            self.domain_min = np.asarray(config.domain_min, dtype=np.float64).copy()

        t_setup0 = time.perf_counter()

        # Build joint active tree covering both sources and targets.
        all_pts = (
            self.sources
            if self.same_src_tgt
            else np.vstack([self.sources, self.targets])
        )
        (
            self.levels,
            _,
            _,
            all_leaf_ids,
            self.list1_pairs,
        ) = _build_uniform_active_tree(
            all_pts,
            dim=self.dim,
            n_levels=config.n_levels,
            domain_size=config.domain_size,
            domain_min=self.domain_min,
        )
        n_leaves = int(self.levels[config.n_levels].coords.shape[0])
        n_src = int(self.sources.shape[0])

        src_leaf_ids = all_leaf_ids[:n_src]
        self.src_order = np.argsort(src_leaf_ids, kind="mergesort").astype(np.int32)
        src_counts = np.bincount(src_leaf_ids, minlength=n_leaves).astype(np.int32)
        self.src_ptr = np.zeros((n_leaves + 1,), dtype=np.int32)
        np.cumsum(src_counts, out=self.src_ptr[1:])
        self.src_sorted = np.ascontiguousarray(self.sources[self.src_order])

        if self.same_src_tgt:
            self.tgt_order = self.src_order
            self.tgt_ptr = self.src_ptr
            self.tgt_sorted = self.src_sorted
        else:
            tgt_leaf_ids = all_leaf_ids[n_src:]
            self.tgt_order = np.argsort(tgt_leaf_ids, kind="mergesort").astype(
                np.int32
            )
            tgt_counts = np.bincount(tgt_leaf_ids, minlength=n_leaves).astype(
                np.int32
            )
            self.tgt_ptr = np.zeros((n_leaves + 1,), dtype=np.int32)
            np.cumsum(tgt_counts, out=self.tgt_ptr[1:])
            self.tgt_sorted = np.ascontiguousarray(self.targets[self.tgt_order])

        # Precompute branch-specific grids, 15-radius Hankel tables, pswf0 plans,
        # and sub-wavelength Legendre + T2S/S2T crossover bridges.
        self.branch_plans: list[_BranchPlan] = []
        self.level_stats: list[dict[str, Any]] = []
        extra_pad = 1 if self.spec.kind in ("maxwell", "navier") else 0

        for b_idx, branch in enumerate(self.spec.branches):
            k_b = branch.wavenumber
            # Determine switch_level: finest level >= 2 with k_b * H_ell >=
            # kh_switch.
            # Sub-wavelength Legendre crossover is supported directly for scalar
            # Helmholtz (single-channel); for vector Maxwell/Navier (which lift
            # vector sources onto tangential S^2 bundles), run Rokhlin down to leaf.
            can_sub = self.spec.kind in (
                "helmholtz",
                "helmholtz_grad",
                "helmholtz_deriv",
            )
            switch_level = 1
            for ell in range(2, config.n_levels + 1):
                kh_ell = k_b * self.levels[ell].box_size
                if kh_ell >= config.kh_switch or not can_sub:
                    switch_level = ell

            grids: dict[int, SignatureGrid] = {}
            coeff_tables: dict[int, RokhlinCoefficientTable] = {}
            m2l_plans: dict[int, CousinGroupedM2LPlan] = {}
            dense_tables: dict[int, DenseTLTable] = {}
            pswf_transfers: dict[int, PSWFLevelTransferPlan] = {}
            sub_ops: dict[int, _SubwavelengthLevelOps] = {}

            # Super-wavelength Rokhlin levels: 2 .. switch_level
            for ell in range(2, switch_level + 1):
                h_ell = self.levels[ell].box_size
                kh_ell = k_b * h_ell
                bw = select_rokhlin_bandwidth(
                    kh_ell,
                    config.tol,
                    dim=self.dim,
                    strict_below_turning_point=config.strict_below_turning_point,
                    extra_pad=extra_pad,
                )
                grid = build_signature_grid(
                    bw, dim=self.dim, oversample_theta=config.oversample_theta
                )
                ctab = build_rokhlin_coefficient_table(k_b, h_ell, bw, dim=self.dim)
                base_plan = self.levels[ell].base_m2l_plan
                ch_plan = expand_plan_for_channels(base_plan, branch.n_channels)
                grids[ell] = grid
                coeff_tables[ell] = ctab
                m2l_plans[ell] = ch_plan
                if config.m2l_mode == "dense":
                    dense_tables[ell] = build_dense_tl_table(ch_plan, grid, ctab)

                comp = table_compression_metrics(
                    grid, ctab, n_active_cousins=ch_plan.n_active_cousins
                )
                self.level_stats.append(
                    {
                        "branch": branch.name,
                        "level": ell,
                        "regime": "rokhlin_clenshaw"
                        if config.m2l_mode == "clenshaw"
                        else "rokhlin_dense",
                        "kh": kh_ell,
                        "bandwidth": bw,
                        "n_dir": grid.n_dir,
                        "n_boxes": int(self.levels[ell].coords.shape[0]),
                        "n_m2l_pairs": ch_plan.n_pairs,
                        "n_channels": branch.n_channels,
                        "clenshaw_table_bytes": comp["clenshaw_table_bytes"],
                        "dense_classical_table_bytes": comp[
                            "dense_classical_table_bytes"
                        ],
                        "compression_ratio_classical": comp[
                            "compression_ratio_classical"
                        ],
                    }
                )

            # PSWF0 + octant butterfly transfers between consecutive Rokhlin levels
            for ell in range(3, switch_level + 1):
                pswf_transfers[ell] = build_pswf_level_transfer_plan(
                    grids[ell],
                    grids[ell - 1],
                    k_b,
                    self.levels[ell - 1].box_size,
                    half_width=config.pswf_half_width,
                    polar_sign=branch.polar_sign,
                )

            # Sub-wavelength Legendre levels: (switch_level + 1) .. n_levels
            bridge: T2SS2TBridge | None = None
            bridge_child_phases: np.ndarray | None = None
            if switch_level < config.n_levels:
                sub_start = max(2, switch_level + 1)
                for ell in range(sub_start, config.n_levels + 1):
                    h_ell = self.levels[ell].box_size
                    par_basis = (
                        sub_ops[ell - 1].basis if (ell - 1) in sub_ops else None
                    )
                    sub_ops[ell] = _build_subwavelength_level_ops(
                        ell,
                        h_ell,
                        k_b,
                        config.subwavelength_order,
                        self.levels[ell].base_m2l_plan,
                        par_basis,
                    )
                    self.level_stats.append(
                        {
                            "branch": branch.name,
                            "level": ell,
                            "regime": "subwavelength_legendre",
                            "kh": k_b * h_ell,
                            "order": config.subwavelength_order,
                            "n_modes": sub_ops[ell].basis.n_modes,
                            "n_boxes": int(self.levels[ell].coords.shape[0]),
                            "n_m2l_pairs": self.levels[ell].base_m2l_plan.n_pairs,
                            "n_channels": branch.n_channels,
                        }
                    )

                if switch_level >= 2:
                    # Crossover bridge between sub_start (Legendre) and switch_level
                    # (Rokhlin S^2)
                    g_sw = grids[switch_level]
                    h_sub = self.levels[sub_start].box_size
                    bridge = build_t2s_s2t_bridge(
                        k_b, h_sub, config.subwavelength_order, g_sw
                    )
                    n_oct = 1 << self.dim
                    h_shift = 0.25 * self.levels[switch_level].box_size
                    phases = np.empty((n_oct, g_sw.n_dir), dtype=np.complex128)
                    for oct_id in range(n_oct):
                        ex = 1.0 if (oct_id & 1) else -1.0
                        ey = 1.0 if (oct_id & 2) else -1.0
                        if self.dim == 2:
                            dot = h_shift * (ex * g_sw.sx + ey * g_sw.sy)
                        else:
                            ez = 1.0 if (oct_id & 4) else -1.0
                            dot = h_shift * (
                                ex * g_sw.sx + ey * g_sw.sy + ez * g_sw.sz
                            )
                        phases[oct_id] = np.exp(-1j * k_b * dot)
                    bridge_child_phases = phases

            self.branch_plans.append(
                _BranchPlan(
                    branch_index=b_idx,
                    wavenumber=k_b,
                    n_channels=branch.n_channels,
                    polar_sign=branch.polar_sign,
                    switch_level=switch_level,
                    grids=grids,
                    coeff_tables=coeff_tables,
                    m2l_plans=m2l_plans,
                    dense_tables=dense_tables,
                    pswf_transfers=pswf_transfers,
                    sub_ops=sub_ops,
                    bridge=bridge,
                    bridge_child_phases=bridge_child_phases,
                )
            )

        self.setup_s = time.perf_counter() - t_setup0

    def _eval_branch_far_field(
        self,
        bp: _BranchPlan,
        charges_sorted: np.ndarray,
        dipole_normals_sorted: np.ndarray | None,
        timings: dict[str, float],
    ) -> np.ndarray:
        """Evaluate far-field (List-2 across all levels) for one wave branch."""
        n_levels = self.config.n_levels
        n_tgt = int(self.targets.shape[0])
        n_out = self.spec.n_output_components
        out_sorted = np.zeros((n_tgt, n_out), dtype=np.complex128)
        leaf_lvl = self.levels[n_levels]
        n_leaves = int(leaf_lvl.coords.shape[0])

        mp_rok: dict[int, np.ndarray] = {}  # (n_boxes, n_ch, n_dir)
        loc_rok: dict[int, np.ndarray] = {}  # weighted (n_boxes, n_ch, n_dir)
        mp_sub: dict[int, np.ndarray] = {}  # (n_boxes, n_modes)
        loc_sub: dict[int, np.ndarray] = {}  # (n_boxes, n_modes)

        # ---- 1. P2M at leaf level ----
        t0 = time.perf_counter()
        if bp.switch_level == n_levels:
            g_leaf = bp.grids[n_levels]
            mp_leaf = np.zeros(
                (n_leaves, bp.n_channels, g_leaf.n_dir), dtype=np.complex128
            )
            for b in range(n_leaves):
                p0 = int(self.src_ptr[b])
                p1 = int(self.src_ptr[b + 1])
                if p0 == p1:
                    continue
                dn_b = (
                    None
                    if dipole_normals_sorted is None
                    else dipole_normals_sorted[p0:p1]
                )
                mp_leaf[b] = p2m_symbolic_box(
                    self.spec,
                    bp.branch_index,
                    g_leaf,
                    self.src_sorted[p0:p1],
                    charges_sorted[p0:p1],
                    leaf_lvl.centers[b],
                    dipole_normals=dn_b,
                )
            mp_rok[n_levels] = mp_leaf
        else:
            # Sub-wavelength Legendre leaf P2M (Helmholtz)
            s_ops = bp.sub_ops[n_levels]
            n_m = s_ops.basis.n_modes
            mp_leaf_sub = np.zeros((n_leaves, n_m), dtype=np.complex128)
            h_leaf = leaf_lvl.box_size
            q_flat = charges_sorted.reshape(-1)
            for b in range(n_leaves):
                p0 = int(self.src_ptr[b])
                p1 = int(self.src_ptr[b + 1])
                if p0 == p1:
                    continue
                u_pts = (
                    self.src_sorted[p0:p1] - leaf_lvl.centers[b][None, :]
                ) / h_leaf
                v_src = eval_isotropic_pde_basis(s_ops.basis, u_pts)
                mp_leaf_sub[b] = v_src.T @ q_flat[p0:p1]
            mp_sub[n_levels] = mp_leaf_sub
        timings["p2m_s"] += time.perf_counter() - t0

        # ---- 2. Upward M2M (sub-wavelength Legendre -> T2S bridge -> Rokhlin pswf0)
        # ----
        t0 = time.perf_counter()
        sub_start = max(2, bp.switch_level + 1)
        for ell in range(n_levels, sub_start, -1):
            lvl_c = self.levels[ell]
            lvl_p = self.levels[ell - 1]
            ops_c = bp.sub_ops[ell]
            n_p = int(lvl_p.coords.shape[0])
            n_mp = bp.sub_ops[ell - 1].basis.n_modes
            par_mp = np.zeros((n_p, n_mp), dtype=np.complex128)
            mc = mp_sub[ell]
            for oct_id in range(1 << self.dim):
                idx = np.nonzero(lvl_c.child_octant == oct_id)[0]
                if idx.size == 0:
                    continue
                contrib = mc[idx] @ ops_c.m2m_ops[oct_id].T
                np.add.at(par_mp, lvl_c.parent_idx[idx], contrib)
            mp_sub[ell - 1] = par_mp
        timings["m2m_s"] += time.perf_counter() - t0

        # T2S Crossover Bridge (sub_start Legendre -> switch_level Rokhlin S^2)
        if bp.bridge is not None and bp.bridge_child_phases is not None:
            t0 = time.perf_counter()
            lvl_sub = self.levels[sub_start]
            lvl_sw = self.levels[bp.switch_level]
            g_sw = bp.grids[bp.switch_level]
            # Project every sub-wavelength multipole to S^2 via j_n(kH/2)
            ch_sigs = mp_sub[sub_start] @ bp.bridge.t2s_mat.T  # (n_sub, n_dir_sw)
            n_sw = int(lvl_sw.coords.shape[0])
            par_sig = np.zeros((n_sw, 1, g_sw.n_dir), dtype=np.complex128)
            for oct_id in range(1 << self.dim):
                idx = np.nonzero(lvl_sub.child_octant == oct_id)[0]
                if idx.size == 0:
                    continue
                shifted = ch_sigs[idx] * bp.bridge_child_phases[oct_id][None, :]
                np.add.at(par_sig[:, 0, :], lvl_sub.parent_idx[idx], shifted)
            mp_rok[bp.switch_level] = par_sig
            timings["bridge_s"] += time.perf_counter() - t0

        interp_backend: InterpBackend = (
            "numpy" if self.config.backend == "numpy" else "loopty-c"
        )
        # Rokhlin M2M (pswf0 + 8x octant phase butterfly)
        t0 = time.perf_counter()
        for ell in range(bp.switch_level, 2, -1):
            lvl_p = self.levels[ell - 1]
            tplan = bp.pswf_transfers[ell]
            mc = mp_rok[ell]  # (n_ch, n_ch_pol, n_dir_c)
            n_p = int(lvl_p.coords.shape[0])
            par_sig = np.empty(
                (n_p, bp.n_channels, tplan.parent_grid.n_dir), dtype=np.complex128
            )
            for ch_idx in range(bp.n_channels):
                par_sig[:, ch_idx, :] = apply_pswf_octant_m2m(
                    tplan,
                    mc[:, ch_idx, :],
                    lvl_p.child_slots,
                    lvl_p.child_mask,
                    backend=interp_backend,
                )
            mp_rok[ell - 1] = par_sig
        timings["m2m_s"] += time.perf_counter() - t0

        # ---- 3. M2L across all active levels ----
        t0 = time.perf_counter()
        for ell in range(2, bp.switch_level + 1):
            plan_ell = bp.m2l_plans[ell]
            g_ell = bp.grids[ell]
            if self.config.m2l_mode == "dense":
                loc_rok[ell] = apply_dense_m2l(
                    plan_ell,
                    g_ell,
                    bp.dense_tables[ell],
                    mp_rok[ell],
                    backend=interp_backend,
                    apply_quadrature_weights=True,
                )
            else:
                loc_rok[ell] = apply_clenshaw_m2l(
                    plan_ell,
                    g_ell,
                    bp.coeff_tables[ell],
                    mp_rok[ell],
                    backend=self.config.backend,
                    apply_quadrature_weights=True,
                )

        for ell in range(sub_start, n_levels + 1):
            ops_ell = bp.sub_ops[ell]
            plan_ell = self.levels[ell].base_m2l_plan
            mc = mp_sub[ell]
            loc_ell = np.zeros_like(mc)
            for c_idx in range(plan_ell.n_active_cousins):
                p0 = int(plan_ell.cousin_ptr[c_idx])
                p1 = int(plan_ell.cousin_ptr[c_idx + 1])
                if p0 == p1:
                    continue
                s_ids = plan_ell.pair_src[p0:p1]
                t_ids = plan_ell.pair_tgt[p0:p1]
                contrib = mc[s_ids] @ ops_ell.m2l_ops[c_idx].T
                np.add.at(loc_ell, t_ids, contrib)
            loc_sub[ell] = loc_ell
        timings["m2l_s"] += time.perf_counter() - t0

        # ---- 4. Downward L2L (Rokhlin octant+pswf0 -> S2T bridge -> Legendre L2L)
        # ----
        t0 = time.perf_counter()
        for ell in range(2, bp.switch_level):
            lvl_c = self.levels[ell + 1]
            tplan = bp.pswf_transfers[ell + 1]
            lp = loc_rok[ell]
            for ch_idx in range(bp.n_channels):
                loc_rok[ell + 1][:, ch_idx, :] += apply_pswf_octant_l2l(
                    tplan,
                    lp[:, ch_idx, :],
                    lvl_c.parent_idx,
                    lvl_c.child_octant,
                    backend=interp_backend,
                )
        timings["l2l_s"] += time.perf_counter() - t0

        # S2T Crossover Bridge (switch_level Rokhlin S^2 -> sub_start Legendre)
        if bp.bridge is not None and bp.bridge_child_phases is not None:
            t0 = time.perf_counter()
            lvl_sub = self.levels[sub_start]
            lp_sw = loc_rok[bp.switch_level][:, 0, :]
            # Conjugate M2M phase exp(-i k s.dx) -> L2L phase exp(+i k s.dx)
            l2l_phases = np.conj(bp.bridge_child_phases)
            for oct_id in range(1 << self.dim):
                idx = np.nonzero(lvl_sub.child_octant == oct_id)[0]
                if idx.size == 0:
                    continue
                shifted = (
                    lp_sw[lvl_sub.parent_idx[idx]] * l2l_phases[oct_id][None, :]
                )
                loc_sub[sub_start][idx] += shifted @ bp.bridge.s2t_mat.T
            timings["bridge_s"] += time.perf_counter() - t0

        # Sub-wavelength Legendre L2L
        t0 = time.perf_counter()
        for ell in range(sub_start, n_levels):
            lvl_c = self.levels[ell + 1]
            ops_c = bp.sub_ops[ell + 1]
            lp = loc_sub[ell]
            for oct_id in range(1 << self.dim):
                idx = np.nonzero(lvl_c.child_octant == oct_id)[0]
                if idx.size == 0:
                    continue
                loc_sub[ell + 1][idx] += (
                    lp[lvl_c.parent_idx[idx]] @ ops_c.l2l_ops[oct_id].T
                )
        timings["l2l_s"] += time.perf_counter() - t0

        # ---- 5. L2P at leaf level ----
        t0 = time.perf_counter()
        if bp.switch_level == n_levels:
            g_leaf = bp.grids[n_levels]
            loc_leaf = loc_rok[n_levels]
            for b in range(n_leaves):
                p0 = int(self.tgt_ptr[b])
                p1 = int(self.tgt_ptr[b + 1])
                if p0 == p1:
                    continue
                out_sorted[p0:p1] = l2p_symbolic_box(
                    self.spec,
                    bp.branch_index,
                    g_leaf,
                    self.tgt_sorted[p0:p1],
                    loc_leaf[b],
                    leaf_lvl.centers[b],
                )
        else:
            s_ops = bp.sub_ops[n_levels]
            loc_leaf_sub = loc_sub[n_levels]
            h_leaf = leaf_lvl.box_size
            for b in range(n_leaves):
                p0 = int(self.tgt_ptr[b])
                p1 = int(self.tgt_ptr[b + 1])
                if p0 == p1:
                    continue
                u_pts = (
                    self.tgt_sorted[p0:p1] - leaf_lvl.centers[b][None, :]
                ) / h_leaf
                v_loc = eval_isotropic_pde_basis(s_ops.basis, u_pts)
                out_sorted[p0:p1, 0] = v_loc @ loc_leaf_sub[b]
                if self.spec.kind == "helmholtz_grad":
                    eps = 1e-6 * h_leaf
                    for ax in range(self.dim):
                        du = np.zeros_like(u_pts)
                        du[:, ax] = eps / h_leaf
                        vp = eval_isotropic_pde_basis(s_ops.basis, u_pts + du)
                        vm = eval_isotropic_pde_basis(s_ops.basis, u_pts - du)
                        out_sorted[p0:p1, 1 + ax] = ((vp - vm) @ loc_leaf_sub[b]) / (
                            2.0 * eps
                        )
        timings["l2p_s"] += time.perf_counter() - t0

        return out_sorted

    def _eval_direct_subset(
        self,
        tgt_pts: np.ndarray,
        src_pts: np.ndarray,
        charges: np.ndarray,
        dipole_normals: np.ndarray | None,
    ) -> np.ndarray:
        """Evaluate exact direct Green's tensor for List-1 or reference checks."""
        if self.spec.kind == "helmholtz":
            return direct_helmholtz_potential(
                tgt_pts,
                src_pts,
                charges,
                self.spec.params["k"],
                include_gradient=False,
                dipole_normals=dipole_normals,
            )
        if self.spec.kind == "helmholtz_grad":
            return direct_helmholtz_potential(
                tgt_pts,
                src_pts,
                charges,
                self.spec.params["k"],
                include_gradient=True,
                dipole_normals=dipole_normals,
            )
        if self.spec.kind == "maxwell":
            return direct_maxwell_fields(
                tgt_pts,
                src_pts,
                charges,
                self.spec.params["k"],
                omega_mu=self.spec.params["omega_mu"],
                include_magnetic=(self.spec.n_output_components == 6),
            )
        if self.spec.kind == "navier":
            return direct_navier_elastodynamics(
                tgt_pts,
                src_pts,
                charges,
                self.spec.params["omega"],
                self.spec.params["lam"],
                self.spec.params["mu"],
                self.spec.params["rho"],
                include_stress=(self.spec.n_output_components == 9),
            )
        raise ValueError(
            f"Direct near-field evaluation is not implemented for {self.spec.kind!r}"
        )

    def _eval_list1_near_field(
        self,
        charges_sorted: np.ndarray,
        dipole_normals_sorted: np.ndarray | None,
    ) -> np.ndarray:
        """Evaluate exact direct List-1 colleague interactions on leaf boxes."""
        n_tgt = int(self.targets.shape[0])
        out_sorted = np.zeros(
            (n_tgt, self.spec.n_output_components), dtype=np.complex128
        )
        for t_box, s_box in self.list1_pairs:
            tp0 = int(self.tgt_ptr[t_box])
            tp1 = int(self.tgt_ptr[t_box + 1])
            sp0 = int(self.src_ptr[s_box])
            sp1 = int(self.src_ptr[s_box + 1])
            if tp0 == tp1 or sp0 == sp1:
                continue
            dn_s = (
                None
                if dipole_normals_sorted is None
                else dipole_normals_sorted[sp0:sp1]
            )
            out_sorted[tp0:tp1] += self._eval_direct_subset(
                self.tgt_sorted[tp0:tp1],
                self.src_sorted[sp0:sp1],
                charges_sorted[sp0:sp1],
                dn_s,
            )
        return out_sorted

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        dipole_normals: np.ndarray | None = None,
        include_near_field: bool | None = None,
    ) -> WidebandFMMResult:
        """Evaluate the wideband FMM potential (and optional gradient/fields).

        :param charges: Source strengths ``(n_src,)`` (Helmholtz) or
            ``(n_src, 3)`` (Maxwell / Navier).
        :param dipole_normals: Optional unit normals ``(n_src, dim)`` for
            Helmholtz double-layer potentials.
        :param include_near_field: Override ``config.include_near_field``;
            set to ``False`` to measure pure far-field FMM timings.
        :returns: :class:`WidebandFMMResult` with target fields and stage timings.
        """
        t_all0 = time.perf_counter()
        q_arr = np.asarray(charges, dtype=np.complex128)
        q_sorted = np.ascontiguousarray(q_arr[self.src_order])
        dn_sorted = (
            None
            if dipole_normals is None
            else np.ascontiguousarray(
                np.asarray(dipole_normals, dtype=np.float64)[self.src_order]
            )
        )

        timings: dict[str, float] = {
            "p2m_s": 0.0,
            "m2m_s": 0.0,
            "m2l_s": 0.0,
            "l2l_s": 0.0,
            "l2p_s": 0.0,
            "bridge_s": 0.0,
            "near_field_s": 0.0,
            "far_field_s": 0.0,
            "total_s": 0.0,
        }

        t_far0 = time.perf_counter()
        out_sorted = np.zeros(
            (self.targets.shape[0], self.spec.n_output_components),
            dtype=np.complex128,
        )
        for bp in self.branch_plans:
            out_sorted += self._eval_branch_far_field(
                bp, q_sorted, dn_sorted, timings
            )
        timings["far_field_s"] = time.perf_counter() - t_far0

        do_near = (
            self.config.include_near_field
            if include_near_field is None
            else bool(include_near_field)
        )
        if do_near:
            t_nf0 = time.perf_counter()
            out_sorted += self._eval_list1_near_field(q_sorted, dn_sorted)
            timings["near_field_s"] = time.perf_counter() - t_nf0

        # Scatter back to caller's original target ordering
        out = np.empty_like(out_sorted)
        out[self.tgt_order] = out_sorted
        timings["total_s"] = time.perf_counter() - t_all0

        return WidebandFMMResult(
            potential=out,
            timings=timings,
            level_stats=list(self.level_stats),
        )

    def evaluate_direct_reference(
        self,
        charges: np.ndarray,
        *,
        target_indices: np.ndarray | None = None,
        dipole_normals: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate exact direct analytical reference on all or sampled targets."""
        tgt = (
            self.targets
            if target_indices is None
            else self.targets[np.asarray(target_indices, dtype=np.int64)]
        )
        return self._eval_direct_subset(tgt, self.sources, charges, dipole_normals)


__all__ = [
    "M2LMode",
    "T2SS2TBridge",
    "WidebandFMMConfig",
    "WidebandFMMEngine",
    "WidebandFMMResult",
    "build_t2s_s2t_bridge",
]
