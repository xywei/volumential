# SPDX-License-Identifier: MIT
"""Directional and isotropic FMM operators for the Parabolic Directional FMM.

Constructs all level-dependent operators for 2D and 3D Helmholtz and Yukawa
potentials in the orthonormal shifted-PDE Legendre basis:

* Direct free-space kernel evaluators (:func:`eval_direct_kernel`,
  :func:`direct_reference_potential`),
* High-frequency directional canonical M2L operators exploiting exact
  :math:`C_4` (2D) / chiral octahedral :math:`O` (3D) cone equivalence with
  optional SVD compression (:class:`DirectionalLevelOperators`),
* Low-frequency isotropic PDE-conforming M2L, M2M, and L2L operators
  (:class:`IsotropicLevelOperators`),
* Directional M2M / L2L smooth phase re-modulation operators and seamless
  low-to-high crossover operators ``Iso2Dir`` / ``Dir2Iso`` at
  :math:`L_{\\mathrm{switch}}` (:class:`TransferOperators`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.special import hankel1, k0

from volumential.fmm.directional_fmm.cone_tree import (
    ConeLevelSpec,
    ParabolicConeTree,
)
from volumential.fmm.directional_fmm.envelope_basis import (
    IsotropicPDEBasis,
    ShiftedPDEBasis,
    build_isotropic_pde_basis,
    build_shifted_pde_basis,
    eval_isotropic_pde_basis,
    eval_shifted_pde_basis,
)


KernelType = Literal["helmholtz", "yukawa"]


def eval_direct_kernel(
    dim: int,
    kernel_type: KernelType,
    wavenumber: float,
    dist: np.ndarray,
    *,
    zero_self: bool = True,
) -> np.ndarray:
    """Evaluate the free-space 2D or 3D Helmholtz or Yukawa Green's function.

    * 2D Helmholtz: :math:`\\frac{i}{4} H_0^{(1)}(k r)`
    * 3D Helmholtz: :math:`\\frac{e^{i k r}}{4 \\pi r}`
    * 2D Yukawa: :math:`\\frac{1}{2 \\pi} K_0(\\kappa r)`
    * 3D Yukawa: :math:`\\frac{e^{-\\kappa r}}{4 \\pi r}`

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg kernel_type: ``"helmholtz"`` or ``"yukawa"``.
    :arg wavenumber: Positive frequency :math:`k` or Yukawa
        parameter :math:`\\kappa`.
    :arg dist: Pairwise Euclidean distance array of arbitrary shape.
    :arg zero_self: If ``True``, set entries with ``dist == 0`` to ``0``.
    :returns: Array of Green's function values (``complex128`` for Helmholtz,
        ``float64`` for Yukawa).
    """
    r = np.asarray(dist, dtype=np.float64)
    safe_r = np.where(r > 0.0, r, 1.0) if zero_self else r
    if kernel_type == "helmholtz":
        if dim == 2:
            out = 0.25j * hankel1(0, wavenumber * safe_r)
        elif dim == 3:
            out = np.exp(1j * wavenumber * safe_r) / (4.0 * math.pi * safe_r)
        else:
            raise ValueError(f"dim must be 2 or 3, got {dim}")
        if zero_self:
            out = np.where(r > 0.0, out, 0.0j)
        return np.asarray(out, dtype=np.complex128)
    if kernel_type == "yukawa":
        if dim == 2:
            out = k0(wavenumber * safe_r) / (2.0 * math.pi)
        elif dim == 3:
            out = np.exp(-wavenumber * safe_r) / (4.0 * math.pi * safe_r)
        else:
            raise ValueError(f"dim must be 2 or 3, got {dim}")
        if zero_self:
            out = np.where(r > 0.0, out, 0.0)
        return np.asarray(out, dtype=np.float64)
    raise ValueError(f"unknown kernel_type={kernel_type!r}")


def _eval_demodulated_kernel_stable(
    dim: int,
    kernel_type: KernelType,
    wavenumber: float,
    diff: np.ndarray,
    u_hat: np.ndarray,
) -> np.ndarray:
    """Evaluate :math:`e^{-a \\hat{\\mathbf{u}} \\cdot \\mathbf{r}} G(\\mathbf{r})`.

    Uses the cancellation-free parabolic identity
    :math:`\\|\\mathbf{r}\\| - \\hat{\\mathbf{u}} \\cdot \\mathbf{r}
    = \\|\\mathbf{r}_\\perp\\|^2
    / (\\|\\mathbf{r}\\| + \\hat{\\mathbf{u}} \\cdot \\mathbf{r})`
    whenever :math:`\\hat{\\mathbf{u}} \\cdot \\mathbf{r} > 0`.
    """
    if dim == 3:
        dx = diff[..., 0]
        dy = diff[..., 1]
        dz = diff[..., 2]
        r_sq = dx * dx + dy * dy + dz * dz
        dist = np.sqrt(r_sq)
        proj = dx * float(u_hat[0]) + dy * float(u_hat[1]) + dz * float(u_hat[2])
    else:
        dx = diff[..., 0]
        dy = diff[..., 1]
        r_sq = dx * dx + dy * dy
        dist = np.sqrt(r_sq)
        proj = dx * float(u_hat[0]) + dy * float(u_hat[1])
    r_perp_sq = np.maximum(r_sq - proj * proj, 0.0)
    excess = np.where(
        proj > 0.0,
        r_perp_sq / np.maximum(dist + proj, 1e-300),
        dist - proj,
    )
    if kernel_type == "helmholtz":
        if dim == 3:
            inv_4pi_r = (1.0 / (4.0 * math.pi)) / dist
            phase = wavenumber * excess
            out = np.empty(dist.shape, dtype=np.complex128)
            out.real = np.cos(phase) * inv_4pi_r
            out.imag = np.sin(phase) * inv_4pi_r
            return out
        from scipy.special import hankel1e

        return (
            0.25j * hankel1e(0, wavenumber * dist) * np.exp(1j * wavenumber * excess)
        )
    if kernel_type == "yukawa":
        if dim == 3:
            return np.exp(-wavenumber * excess) / ((4.0 * math.pi) * dist)
        from scipy.special import k0e

        return (k0e(wavenumber * dist) / (2.0 * math.pi)) * np.exp(
            -wavenumber * excess
        )
    raise ValueError(f"unknown kernel_type={kernel_type!r}")


def direct_reference_potential(
    sources: np.ndarray,
    charges: np.ndarray,
    targets: np.ndarray | None = None,
    *,
    kernel_type: KernelType = "helmholtz",
    wavenumber: float = 1.0,
    chunk_targets: int = 512,
) -> np.ndarray:
    """Compute exact direct :math:`O(N_{\\mathrm{src}} N_{\\mathrm{tgt}})` potential.

    :arg sources: Source point coordinates of shape ``(n_src, dim)``.
    :arg charges: Source strengths of shape ``(n_src,)``.
    :arg targets: Target coordinates ``(n_tgt, dim)`` (defaults to *sources*).
    :arg kernel_type: ``"helmholtz"`` or ``"yukawa"``.
    :arg wavenumber: Positive frequency :math:`k` or Yukawa
        parameter :math:`\\kappa`.
    :arg chunk_targets: Target block size to bound peak memory.
    :returns: Potential array of shape ``(n_tgt,)``.
    """
    src = np.asarray(sources, dtype=np.float64)
    tgt = src if targets is None else np.asarray(targets, dtype=np.float64)
    dim = src.shape[1]
    is_complex = kernel_type == "helmholtz" or np.iscomplexobj(charges)
    q = np.asarray(charges, dtype=np.complex128 if is_complex else np.float64)
    out = np.zeros(tgt.shape[0], dtype=np.complex128 if is_complex else np.float64)
    for t0 in range(0, tgt.shape[0], chunk_targets):
        t1 = min(t0 + chunk_targets, tgt.shape[0])
        diff = tgt[t0:t1, None, :] - src[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        g_mat = eval_direct_kernel(
            dim, kernel_type, wavenumber, dist, zero_self=True
        )
        out[t0:t1] = g_mat @ q
    return out


@lru_cache(maxsize=64)
def _cube_collocation_nodes(dim: int, order: int) -> np.ndarray:
    """Return symmetric cube-boundary + interior points on ``[-1/2, 1/2]^d``.

    Invariant under all cube rotations (:math:`C_4` in 2D, :math:`O` in 3D) so
    that canonicalized cones share identical collocation matrices.
    """
    if dim == 2:
        n_edge = max(2 * order + 1, 7)
        t = 0.5 * np.cos(
            math.pi
            * (2.0 * np.arange(n_edge, dtype=np.float64) + 1.0)
            / (2.0 * n_edge)
        )
        half = np.full_like(t, 0.5)
        edges = [
            np.column_stack([half, t]),
            np.column_stack([-half, t]),
            np.column_stack([t, half]),
            np.column_stack([t, -half]),
        ]
        # Interior ring to eliminate any interior Helmholtz Dirichlet resonance
        ti = np.array([-0.25, 0.0, 0.25], dtype=np.float64)
        gx, gy = np.meshgrid(ti, ti, indexing="ij")
        interior = np.column_stack([gx.ravel(), gy.ravel()])
        pts = np.vstack([*edges, interior])
    elif dim == 3:
        # Balanced ~2.5-3x oversampling on 6 faces + 8 interior points to
        # prevent any Dirichlet resonance while keeping 3D M2L setup fast.
        n_face = max(math.ceil(0.68 * (order + 1)), 3)
        t = 0.5 * np.cos(
            math.pi
            * (2.0 * np.arange(n_face, dtype=np.float64) + 1.0)
            / (2.0 * n_face)
        )
        g1, g2 = np.meshgrid(t, t, indexing="ij")
        g1f, g2f = g1.ravel(), g2.ravel()
        half = np.full_like(g1f, 0.5)
        faces = [
            np.column_stack([half, g1f, g2f]),
            np.column_stack([-half, g1f, g2f]),
            np.column_stack([g1f, half, g2f]),
            np.column_stack([g1f, -half, g2f]),
            np.column_stack([g1f, g2f, half]),
            np.column_stack([g1f, g2f, -half]),
        ]
        ti = np.array([-0.25, 0.25], dtype=np.float64)
        gx, gy, gz = np.meshgrid(ti, ti, ti, indexing="ij")
        interior = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        pts = np.vstack([*faces, interior])
    else:
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    pts.setflags(write=False)
    return pts


def _child_orthant_shift_unit(dim: int, orthant: int) -> np.ndarray:
    """Return unit child offset in ``{-1/4, +1/4}^d`` relative to parent ``H_p``."""
    if dim == 2:
        dx = -0.25 if ((orthant >> 1) & 1) == 0 else 0.25
        dy = -0.25 if (orthant & 1) == 0 else 0.25
        return np.array([dx, dy], dtype=np.float64)
    dx = -0.25 if ((orthant >> 2) & 1) == 0 else 0.25
    dy = -0.25 if ((orthant >> 1) & 1) == 0 else 0.25
    dz = -0.25 if (orthant & 1) == 0 else 0.25
    return np.array([dx, dy, dz], dtype=np.float64)


def _rotate_child_orthant(dim: int, rot_t: np.ndarray, orthant: int) -> int:
    """Map child orthant *orthant* by ``rot_t`` (transpose of cube rotation)."""
    vec = np.array(
        [1 if ((orthant >> (dim - 1 - ax)) & 1) else -1 for ax in range(dim)],
        dtype=np.int32,
    )
    rot_vec = rot_t @ vec
    out = 0
    for ax in range(dim):
        bit = 1 if int(rot_vec[ax]) > 0 else 0
        out = (out << 1) | bit
    return out


@dataclass(frozen=True)
class SVDCompressedM2L:
    """Optional SVD-compressed representation of canonical M2L matrices.

    Stores stacked factors ``U_scaled`` of shape ``(n_ops, r_out, max_rank)``
    and ``Vh`` of shape ``(n_ops, max_rank, r_in)`` along with per-operator
    effective ranks ``ranks`` of shape ``(n_ops,)``.

    :ivar ranks: Effective numerical rank per canonical operator.
    :ivar max_rank: Maximum rank across all canonical operators at this level.
    :ivar mean_rank: Mean effective rank across canonical operators.
    :ivar u_scaled: Left factors ``U * sigma`` of shape ``(n_ops, r_out, max_rank)``.
    :ivar vh: Right factors ``V^H`` of shape ``(n_ops, max_rank, r_in)``.
    """

    ranks: np.ndarray
    max_rank: int
    mean_rank: float
    u_scaled: np.ndarray
    vh: np.ndarray


@dataclass(frozen=True)
class DirectionalLevelOperators:
    """Precomputed directional shifted-PDE basis and M2L operators for one level.

    :ivar level: Tree level index.
    :ivar box_size: Box side length :math:`H_\\ell`.
    :ivar h_eff: Circumscribing rotated box scale :math:`\\sqrt{d} H_\\ell`.
    :ivar basis:
        :class:`~volumential.fmm.directional_fmm.envelope_basis.ShiftedPDEBasis`
        shared across every cone at this level.
    :ivar cone_spec:
        :class:`~volumential.fmm.directional_fmm.cone_tree.ConeLevelSpec`
        at this level.
    :ivar m2l_mats: Dense canonical M2L matrices of shape
        ``(n_canon_ops, n_modes, n_modes)``.
    :ivar m2l_svd: Optional :class:`SVDCompressedM2L` when SVD compression is
        enabled and reduces FLOPs.
    """

    level: int
    box_size: float
    h_eff: float
    basis: ShiftedPDEBasis
    cone_spec: ConeLevelSpec
    m2l_mats: np.ndarray
    m2l_svd: SVDCompressedM2L | None


@dataclass(frozen=True)
class IsotropicLevelOperators:
    """Precomputed isotropic PDE-conforming basis and M2L operators for one level.

    :ivar level: Tree level index.
    :ivar box_size: Box side length :math:`H_\\ell`.
    :ivar basis:
        :class:`~volumential.fmm.directional_fmm.envelope_basis.IsotropicPDEBasis`
        at this level.
    :ivar m2l_mats: Dense canonical isotropic M2L matrices of shape
        ``(n_canon_ops, n_modes, n_modes)``.
    :ivar m2l_svd: Optional :class:`SVDCompressedM2L` when SVD compression is
        enabled and reduces FLOPs.
    """

    level: int
    box_size: float
    basis: IsotropicPDEBasis
    m2l_mats: np.ndarray
    m2l_svd: SVDCompressedM2L | None


@dataclass(frozen=True)
class TransferOperators:
    """Child-to-parent (M2M) and parent-to-child (L2L) matrices between levels.

    Covers all three regime transitions:

    * ``kind == "iso_to_iso"``: both child and parent are isotropic
      (shapes ``(2**d, r_p, r_c)`` and ``(2**d, r_c, r_p)``).
    * ``kind == "iso_to_dir"``: crossover at ``L_switch`` from isotropic child
      to directional parent (shapes ``(2**d, n_cones_p, r_p, r_c)`` and
      ``(2**d, n_cones_p, r_c, r_p)``).
    * ``kind == "dir_to_dir"``: directional child cone ``c_c = coarsen[c_p]``
      to narrower directional parent cone ``c_p`` (stored canonicalized by
      ``canon_m2m[canon_op_id]`` with lookup table ``pair_to_op[octant, c_p]``).

    :ivar parent_level: Coarser parent level :math:`\\ell_p`.
    :ivar child_level: Finer child level :math:`\\ell_c = \\ell_p + 1`.
    :ivar kind: One of ``"iso_to_iso"``, ``"iso_to_dir"``, ``"dir_to_dir"``.
    :ivar m2m_mats: Array of M2M matrices.
    :ivar l2l_mats: Array of L2L matrices.
    :ivar parent_cone_to_child_cone: For ``"dir_to_dir"``, array of length
        ``n_cones_p`` mapping parent cone to enclosing child cone.
    :ivar pair_to_canon_op: For ``"dir_to_dir"``, array of shape
        ``(2**d, n_cones_p)`` mapping ``(child_octant, parent_cone)`` to its
        canonical transfer operator index.
    """

    parent_level: int
    child_level: int
    kind: Literal["iso_to_iso", "iso_to_dir", "dir_to_dir"]
    m2m_mats: np.ndarray
    l2l_mats: np.ndarray
    parent_cone_to_child_cone: np.ndarray | None = None
    pair_to_canon_op: np.ndarray | None = None


def _maybe_compress_m2l_svd(
    m2l_mats: np.ndarray,
    svd_tol: float | None,
) -> SVDCompressedM2L | None:
    """Optionally SVD-compress canonical M2L matrices if it reduces FLOPs."""
    if svd_tol is None or svd_tol <= 0.0 or m2l_mats.shape[0] == 0:
        return None
    n_ops, r_out, r_in = m2l_mats.shape
    ranks = np.empty(n_ops, dtype=np.int32)
    u_list: list[np.ndarray] = []
    vh_list: list[np.ndarray] = []
    for k in range(n_ops):
        u, s, vh = np.linalg.svd(m2l_mats[k], full_matrices=False)
        s0 = float(s[0]) if len(s) > 0 else 0.0
        rk = 1 if s0 == 0.0 else max(1, int(np.sum(s > svd_tol * s0)))
        ranks[k] = rk
        u_list.append(u[:, :rk] * s[None, :rk])
        vh_list.append(vh[:rk, :])
    max_rk = int(ranks.max())
    mean_rk = float(ranks.mean())
    # Activate padded SVD path only when max_rank genuinely reduces FLOPs:
    # padded SVD costs 2 * max_rk * r vs dense r * r.
    if 2.0 * max_rk >= 0.85 * min(r_out, r_in):
        return None
    u_pad = np.zeros((n_ops, r_out, max_rk), dtype=m2l_mats.dtype)
    vh_pad = np.zeros((n_ops, max_rk, r_in), dtype=m2l_mats.dtype)
    for k in range(n_ops):
        rk = int(ranks[k])
        u_pad[k, :, :rk] = u_list[k]
        vh_pad[k, :rk, :] = vh_list[k]
    return SVDCompressedM2L(
        ranks=ranks,
        max_rank=max_rk,
        mean_rank=mean_rk,
        u_scaled=np.ascontiguousarray(u_pad),
        vh=np.ascontiguousarray(vh_pad),
    )


def _compute_canonical_directional_projectors(
    basis: ShiftedPDEBasis,
    spec: ConeLevelSpec,
    x_cube: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute pseudoinverse projectors ``(P_loc, P_src)`` per canonical cone."""
    inv_sqrt_d = 1.0 / math.sqrt(basis.dim)
    p_loc_list: list[np.ndarray] = []
    p_src_list: list[np.ndarray] = []
    for canon_c in spec.canon_cone_ids:
        r_mat = spec.frames[canon_c]
        xi_rot = (x_cube @ r_mat) * inv_sqrt_d
        e_loc = eval_shifted_pde_basis(basis, xi_rot, role="loc")
        e_src = eval_shifted_pde_basis(basis, xi_rot, role="src")
        p_loc_list.append(np.linalg.pinv(e_loc, rcond=1e-12))
        p_src_list.append(np.linalg.pinv(e_src, rcond=1e-12))
    return p_loc_list, p_src_list


@dataclass(frozen=True)
class ParabolicFMMOperators:
    """Complete multilevel operator hierarchy for a parabolic cone tree.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar kernel_type: ``"helmholtz"`` or ``"yukawa"``.
    :ivar wavenumber: Positive wavenumber :math:`k` or Yukawa
        parameter :math:`\\kappa`.
    :ivar a_param: Complex or real shift parameter (:math:`i k` or :math:`-\\kappa`).
    :ivar order_dir: Directional shifted-PDE order :math:`p_{\\mathrm{dir}}`.
    :ivar order_iso: Isotropic low-frequency order :math:`p_{\\mathrm{iso}}`.
    :ivar dtype: Scalar dtype (``complex128`` for Helmholtz, ``float64`` for Yukawa).
    :ivar min_active_level: Coarsest level with nonzero M2L interactions (levels
        coarser than ``min_active_level`` carry ``None`` and are skipped).
    :ivar level_ops: Tuple of :class:`DirectionalLevelOperators`,
        :class:`IsotropicLevelOperators`, or ``None`` for levels ``0..n_levels``.
    :ivar transfers: Tuple of :class:`TransferOperators` or ``None`` indexed by
        parent level ``0 .. n_levels - 1``.
    """

    dim: int
    kernel_type: KernelType
    wavenumber: float
    a_param: complex | float
    order_dir: int
    order_iso: int
    dtype: np.dtype
    min_active_level: int
    level_ops: tuple[DirectionalLevelOperators | IsotropicLevelOperators | None, ...]
    transfers: tuple[TransferOperators | None, ...]


def build_parabolic_fmm_operators(
    tree: ParabolicConeTree,
    *,
    kernel_type: KernelType = "helmholtz",
    order: int = 6,
    order_iso: int | None = None,
    m2l_svd_tol: float | None = None,
    total_degree: bool = False,
) -> ParabolicFMMOperators:
    """Assemble shifted-PDE bases, canonical M2L, M2M, L2L, and crossover ops.

    :arg tree: Precomputed
        :class:`~volumential.fmm.directional_fmm.cone_tree.ParabolicConeTree`.
    :arg kernel_type: ``"helmholtz"`` or ``"yukawa"``.
    :arg order: Polynomial order :math:`p` for directional shifted-PDE cones.
    :arg order_iso: Optional polynomial order for low-frequency isotropic levels
        (defaults to ``order + 2`` so low-frequency levels never bottleneck
        high-frequency accuracy).
    :arg m2l_svd_tol: Optional relative singular-value truncation tolerance for
        SVD compression of canonical M2L operators (``None`` keeps dense
        ``(r, r)`` shifted-PDE matrices).
    :arg total_degree: If ``True``, use total-degree :math:`\\le p` directional
        shifted-PDE bases instead of tensor-degree bases.
    :returns: :class:`ParabolicFMMOperators`.
    """
    dim = tree.dim
    k_val = tree.wavenumber
    if kernel_type == "helmholtz":
        a_param: complex | float = 1j * k_val
        dtype = np.dtype(np.complex128)
        reaction_sign = 1.0  # (Delta + k^2) u = 0
    elif kernel_type == "yukawa":
        a_param = -float(k_val)
        dtype = np.dtype(np.float64)
        reaction_sign = -1.0  # (Delta - kappa^2) u = 0
    else:
        raise ValueError(f"unknown kernel_type={kernel_type!r}")

    p_dir = int(order)
    p_iso = int(order + 2) if order_iso is None else int(order_iso)
    x_cube_dir = _cube_collocation_nodes(dim, p_dir)
    x_cube_iso = _cube_collocation_nodes(dim, p_iso)
    sqrt_d = math.sqrt(dim)

    active_levels = [
        ell for ell in range(tree.n_levels + 1) if tree.level_lists[ell].n_pairs > 0
    ]
    min_active_level = min(active_levels) if active_levels else tree.n_levels

    level_ops: list[DirectionalLevelOperators | IsotropicLevelOperators | None] = []
    # Cache per-level collocation projectors for fast M2M / L2L construction
    dir_proj_cache: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    iso_proj_cache: dict[int, np.ndarray] = {}

    for ell in range(tree.n_levels + 1):
        if ell < min_active_level:
            level_ops.append(None)
            continue
        h_ell = tree.level_box_sizes[ell]
        lst = tree.level_lists[ell]
        if tree.level_is_high_freq[ell]:
            spec = tree.cone_specs[ell]
            assert spec is not None
            h_eff = sqrt_d * h_ell
            basis = build_shifted_pde_basis(
                dim, p_dir, a_param * h_eff, total_degree=total_degree
            )
            p_loc_list, p_src_list = _compute_canonical_directional_projectors(
                basis, spec, x_cube_dir
            )
            dir_proj_cache[ell] = (p_loc_list, p_src_list)

            n_ops = lst.n_canon_ops
            r_m = basis.n_modes
            m2l_mats = np.zeros((n_ops, r_m, r_m), dtype=dtype)
            pts_phys = h_ell * x_cube_dir  # (n_eq, dim)
            diff_pts = (
                pts_phys[:, None, :] - pts_phys[None, :, :]
            )  # (n_eq, n_eq, dim)
            p_src_t_list = [np.ascontiguousarray(p_s.T) for p_s in p_src_list]

            # Group canonical ops by canon_cone_idx and evaluate in BLAS-batched
            # chunks (zero Python/BLAS thread oversubscription).
            ops_by_cone: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
            for op_idx, (canon_cidx, canon_off) in enumerate(lst.canon_keys):
                ops_by_cone.setdefault(canon_cidx, []).append((op_idx, canon_off))

            batch_sz = 16
            for canon_cidx, items in ops_by_cone.items():
                canon_c = spec.canon_cone_ids[canon_cidx]
                u_hat = spec.axes[canon_c]
                p_l = p_loc_list[canon_cidx]
                p_st = p_src_t_list[canon_cidx]
                for b0 in range(0, len(items), batch_sz):
                    chunk = items[b0 : b0 + batch_sz]
                    idxs = [it[0] for it in chunk]
                    d_vecs = h_ell * np.asarray(
                        [it[1] for it in chunk], dtype=np.float64
                    )  # (B, dim)
                    r_batch = d_vecs[:, None, None, :] + diff_pts[None, :, :, :]
                    k_batch = _eval_demodulated_kernel_stable(
                        dim, kernel_type, k_val, r_batch, u_hat
                    )
                    # Batched GEMM: (B, r_m, n_eq) @ (n_eq, r_m)
                    tmp = np.matmul(p_l[None, :, :], k_batch)
                    m_batch = np.matmul(tmp, p_st[None, :, :])
                    phases = np.exp(a_param * (d_vecs @ u_hat))
                    m2l_mats[idxs] = phases[:, None, None] * m_batch

            m2l_svd = _maybe_compress_m2l_svd(m2l_mats, m2l_svd_tol)
            level_ops.append(
                DirectionalLevelOperators(
                    level=ell,
                    box_size=h_ell,
                    h_eff=h_eff,
                    basis=basis,
                    cone_spec=spec,
                    m2l_mats=np.ascontiguousarray(m2l_mats),
                    m2l_svd=m2l_svd,
                )
            )
        else:
            react = reaction_sign * (k_val * h_ell) ** 2
            iso_basis = build_isotropic_pde_basis(dim, p_iso, react)
            e_iso = eval_isotropic_pde_basis(iso_basis, x_cube_iso)
            p_iso_mat = np.linalg.pinv(e_iso, rcond=1e-12)
            iso_proj_cache[ell] = p_iso_mat

            n_ops = lst.n_canon_ops
            r_m = iso_basis.n_modes
            m2l_mats = np.zeros((n_ops, r_m, r_m), dtype=dtype)
            pts_phys = h_ell * x_cube_iso
            diff_pts = pts_phys[:, None, :] - pts_phys[None, :, :]
            p_iso_t = np.ascontiguousarray(p_iso_mat.T)

            batch_sz = 16
            for b0 in range(0, n_ops, batch_sz):
                b1 = min(b0 + batch_sz, n_ops)
                d_vecs = h_ell * np.asarray(
                    [lst.canon_keys[i][1] for i in range(b0, b1)],
                    dtype=np.float64,
                )
                r_batch = d_vecs[:, None, None, :] + diff_pts[None, :, :, :]
                dist = np.sqrt(np.sum(r_batch * r_batch, axis=-1))
                g_batch = eval_direct_kernel(
                    dim, kernel_type, k_val, dist, zero_self=False
                )
                tmp = np.matmul(p_iso_mat[None, :, :], g_batch)
                m2l_mats[b0:b1] = np.matmul(tmp, p_iso_t[None, :, :])

            m2l_svd = _maybe_compress_m2l_svd(m2l_mats, m2l_svd_tol)
            level_ops.append(
                IsotropicLevelOperators(
                    level=ell,
                    box_size=h_ell,
                    basis=iso_basis,
                    m2l_mats=np.ascontiguousarray(m2l_mats),
                    m2l_svd=m2l_svd,
                )
            )

    # Build M2M / L2L transfer operators between every pair of active adjacent levels
    n_ch = 1 << dim
    transfers: list[TransferOperators | None] = []
    for lp in range(tree.n_levels):
        if lp < min_active_level:
            transfers.append(None)
            continue
        lc = lp + 1
        op_p = level_ops[lp]
        op_c = level_ops[lc]
        assert op_p is not None and op_c is not None
        h_p = tree.level_box_sizes[lp]
        h_c = tree.level_box_sizes[lc]

        if isinstance(op_p, IsotropicLevelOperators) and isinstance(
            op_c, IsotropicLevelOperators
        ):
            r_p = op_p.basis.n_modes
            r_c = op_c.basis.n_modes
            p_iso_c = iso_proj_cache[lc]
            l2l_mats = np.zeros((n_ch, r_c, r_p), dtype=np.float64)
            m2m_mats = np.zeros((n_ch, r_p, r_c), dtype=np.float64)
            for oc in range(n_ch):
                shift_unit = _child_orthant_shift_unit(dim, oc)
                xi_p = 0.5 * x_cube_iso + shift_unit[None, :]
                phi_p = eval_isotropic_pde_basis(op_p.basis, xi_p)
                l_mat = p_iso_c @ phi_p
                l2l_mats[oc] = l_mat
                m2m_mats[oc] = l_mat.T
            transfers.append(
                TransferOperators(
                    parent_level=lp,
                    child_level=lc,
                    kind="iso_to_iso",
                    m2m_mats=np.ascontiguousarray(m2m_mats),
                    l2l_mats=np.ascontiguousarray(l2l_mats),
                )
            )

        elif isinstance(op_p, DirectionalLevelOperators) and isinstance(
            op_c, IsotropicLevelOperators
        ):
            # Seamless crossover at L_switch: Iso2Dir (M2M) and Dir2Iso (L2L)
            r_p = op_p.basis.n_modes
            r_c = op_c.basis.n_modes
            n_cones_p = op_p.cone_spec.n_cones
            p_iso_c = iso_proj_cache[lc]
            t_phys = h_c * x_cube_iso  # (n_eq, dim)

            m2m_mats = np.zeros((n_ch, n_cones_p, r_p, r_c), dtype=dtype)
            l2l_mats = np.zeros((n_ch, n_cones_p, r_c, r_p), dtype=dtype)
            for cp in range(n_cones_p):
                u_p = op_p.cone_spec.axes[cp]
                r_frame_p = op_p.cone_spec.frames[cp]
                for oc in range(n_ch):
                    delta = h_p * _child_orthant_shift_unit(dim, oc)
                    pos_p = t_phys + delta[None, :]  # x - c_p
                    xi_p = (pos_p @ r_frame_p) / op_p.h_eff
                    phase_pos = np.exp(a_param * (pos_p @ u_p))
                    phase_neg = np.exp(-a_param * (pos_p @ u_p))

                    phi_loc_p = eval_shifted_pde_basis(op_p.basis, xi_p, role="loc")
                    phi_src_p = eval_shifted_pde_basis(op_p.basis, xi_p, role="src")
                    l2l_mats[oc, cp] = p_iso_c @ (phase_pos[:, None] * phi_loc_p)
                    m2m_mats[oc, cp] = (p_iso_c @ (phase_neg[:, None] * phi_src_p)).T

            transfers.append(
                TransferOperators(
                    parent_level=lp,
                    child_level=lc,
                    kind="iso_to_dir",
                    m2m_mats=np.ascontiguousarray(m2m_mats),
                    l2l_mats=np.ascontiguousarray(l2l_mats),
                )
            )

        else:
            # Both parent and child are directional high-frequency levels!
            assert isinstance(op_p, DirectionalLevelOperators)
            assert isinstance(op_c, DirectionalLevelOperators)
            spec_p = op_p.cone_spec
            spec_c = op_c.cone_spec
            assert spec_p.coarsen_map is not None
            coarsen = spec_p.coarsen_map
            r_p = op_p.basis.n_modes
            r_c = op_c.basis.n_modes
            n_cones_p = spec_p.n_cones
            n_canon_p = len(spec_p.canon_cone_ids)

            # Build only canonical (octant_0, canon_parent_cone) operators
            # exploiting exact C_4 (2D) / O (3D) equivariance!
            p_loc_c_canon, p_src_c_canon = dir_proj_cache[lc]
            t_phys = h_c * x_cube_dir  # (n_eq, dim)

            n_canon_ops = n_ch * n_canon_p
            m2m_canon = np.zeros((n_canon_ops, r_p, r_c), dtype=dtype)
            l2l_canon = np.zeros((n_canon_ops, r_c, r_p), dtype=dtype)

            for c_idx_p, cp0 in enumerate(spec_p.canon_cone_ids):
                cc0 = int(coarsen[cp0])
                u_p = spec_p.axes[cp0]
                u_c = spec_c.axes[cc0]
                r_frame_p = spec_p.frames[cp0]
                # Projectors for child cone cc0: since cc0 may not be a canonical
                # child cone if cone_refinement_shift shifts quadrant, build it
                # using spec_c's canonical frame when cc0 is canonical, else compute!
                r_frame_c = spec_c.frames[cc0]
                xi_c0 = (t_phys @ r_frame_c) / op_c.h_eff
                if cc0 in spec_c.canon_cone_ids:
                    c_idx_c = spec_c.canon_cone_ids.index(cc0)
                    p_loc_c = p_loc_c_canon[c_idx_c]
                    p_src_c = p_src_c_canon[c_idx_c]
                else:
                    e_loc_c = eval_shifted_pde_basis(op_c.basis, xi_c0, role="loc")
                    e_src_c = eval_shifted_pde_basis(op_c.basis, xi_c0, role="src")
                    p_loc_c = np.linalg.pinv(e_loc_c, rcond=1e-12)
                    p_src_c = np.linalg.pinv(e_src_c, rcond=1e-12)

                # Smooth residual phase across child box: exp(a * (u_p - u_c) . t)
                du = u_p - u_c
                res_phase_l2l = np.exp(a_param * (t_phys @ du))
                res_phase_m2m = np.exp(-a_param * (t_phys @ du))

                for oc0 in range(n_ch):
                    delta = h_p * _child_orthant_shift_unit(dim, oc0)
                    pos_p = t_phys + delta[None, :]
                    xi_p = (pos_p @ r_frame_p) / op_p.h_eff

                    shift_l2l = np.exp(a_param * float(np.dot(u_p, delta)))
                    shift_m2m = np.exp(-a_param * float(np.dot(u_p, delta)))

                    phi_loc_p = eval_shifted_pde_basis(op_p.basis, xi_p, role="loc")
                    phi_src_p = eval_shifted_pde_basis(op_p.basis, xi_p, role="src")

                    op_id = oc0 * n_canon_p + c_idx_p
                    l2l_canon[op_id] = shift_l2l * (
                        p_loc_c @ (res_phase_l2l[:, None] * phi_loc_p)
                    )
                    m2m_canon[op_id] = (
                        shift_m2m
                        * (p_src_c @ (res_phase_m2m[:, None] * phi_src_p)).T
                    )

            # Map every (octant, parent_cone) -> canonical op_id via g_cp^T!
            # Wait: verify g_cp preserves child cone frame:
            # Since g_cp in C_4 (2D) or O (3D) maps cp0 -> cp AND maps cc0 -> cc
            # with R_cc = g_cp R_cc0 (check! Because spec_c's rotation on face f
            # and quadrant q_rot matches spec_p's rotation identically when m_c >= 2,
            # and when m_c == 1 in 3D, cc0 = face 0 has R_{z, q_rot} symmetry only
            # up to z-rotation of frame R_cc0!).
            # Check exact frame equivariance g_cp @ R_cc0 == R_cc; if m_c == 1 in 3D
            # (6 child cones -> 24 parent cones), R_{z, q_rot} rotates the 1 face-0
            # child frame, so build all (octant, cp) directly when m_c == 1!
            if dim == 3 and spec_c.n_per_face == 1:
                # 6 child cones, 24 parent cones -> 4 canonical (z-quadrant) parent
                # cones per face, all 6 faces equivalent under G_face!
                n_canon_ops_f = n_ch * 4
                m2m_face = np.zeros((n_canon_ops_f, r_p, r_c), dtype=dtype)
                l2l_face = np.zeros((n_canon_ops_f, r_c, r_p), dtype=dtype)
                # Canonical face 0 (+z): child cone 0, parent cones 0, 1, 2, 3
                u_c0 = spec_c.axes[0]
                p_loc_c0 = p_loc_c_canon[0]
                p_src_c0 = p_src_c_canon[0]
                for cp_loc in range(4):
                    u_p = spec_p.axes[cp_loc]
                    r_frame_p = spec_p.frames[cp_loc]
                    du = u_p - u_c0
                    res_l2l = np.exp(a_param * (t_phys @ du))
                    res_m2m = np.exp(-a_param * (t_phys @ du))
                    for oc0 in range(n_ch):
                        delta = h_p * _child_orthant_shift_unit(dim, oc0)
                        pos_p = t_phys + delta[None, :]
                        xi_p = (pos_p @ r_frame_p) / op_p.h_eff
                        sh_l = np.exp(a_param * float(np.dot(u_p, delta)))
                        sh_m = np.exp(-a_param * float(np.dot(u_p, delta)))
                        phi_lp = eval_shifted_pde_basis(op_p.basis, xi_p, role="loc")
                        phi_sp = eval_shifted_pde_basis(op_p.basis, xi_p, role="src")
                        oid = oc0 * 4 + cp_loc
                        l2l_face[oid] = sh_l * (
                            p_loc_c0 @ (res_l2l[:, None] * phi_lp)
                        )
                        m2m_face[oid] = (
                            sh_m * (p_src_c0 @ (res_m2m[:, None] * phi_sp)).T
                        )

                pair_to_op = np.zeros((n_ch, n_cones_p), dtype=np.int32)
                for cp in range(n_cones_p):
                    face = cp // 4
                    cp_loc = cp % 4
                    g_face_t = spec_c.cone_rotations[face].T
                    for oc in range(n_ch):
                        oc0 = _rotate_child_orthant(dim, g_face_t, oc)
                        pair_to_op[oc, cp] = oc0 * 4 + cp_loc
                m2m_store = m2m_face
                l2l_store = l2l_face
            else:
                pair_to_op = np.zeros((n_ch, n_cones_p), dtype=np.int32)
                for cp in range(n_cones_p):
                    c_idx_p = int(spec_p.cone_to_canon_idx[cp])
                    g_t = spec_p.cone_rotations[cp].T
                    for oc in range(n_ch):
                        oc0 = _rotate_child_orthant(dim, g_t, oc)
                        pair_to_op[oc, cp] = oc0 * n_canon_p + c_idx_p
                m2m_store = m2m_canon
                l2l_store = l2l_canon

            transfers.append(
                TransferOperators(
                    parent_level=lp,
                    child_level=lc,
                    kind="dir_to_dir",
                    m2m_mats=np.ascontiguousarray(m2m_store),
                    l2l_mats=np.ascontiguousarray(l2l_store),
                    parent_cone_to_child_cone=coarsen,
                    pair_to_canon_op=pair_to_op,
                )
            )

    return ParabolicFMMOperators(
        dim=dim,
        kernel_type=kernel_type,
        wavenumber=k_val,
        a_param=a_param,
        order_dir=p_dir,
        order_iso=p_iso,
        dtype=dtype,
        min_active_level=min_active_level,
        level_ops=tuple(level_ops),
        transfers=tuple(transfers),
    )
