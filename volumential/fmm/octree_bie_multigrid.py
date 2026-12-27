# SPDX-License-Identifier: MIT
"""Mesh-generic, PDE-generic, RCIP-compatible octree BIE V-cycle multigrid.

Implements an :math:`O(N)` algebraic-geometric V-cycle multigrid preconditioner
for second-kind boundary integral equations
:math:`(\\alpha I + K)\\sigma = b` built directly on a sparse occupied 2D
quadtree or 3D octree without any coarse surface remeshing:

1. **Mesh-Generic Sparse Occupied Box Tree** (:class:`OccupiedBoxTree`):
   Partitions arbitrary boundary quadrature nodes (quad patches, unstructured
   triangles, 2D graded corner meshes, or general surface point clouds) into
   occupied Cartesian boxes with exact PDE admissibility near-neighbor
   (List-1) and well-separated interaction (List-2) lists.
2. **Exact Nested :math:`L^2`-Orthonormal Box Bases**
   (:class:`OrthonormalBoxLevel`):
   Constructs per-box :math:`W^{1/2}`-orthonormal polynomial bases
   :math:`Q_B` (:math:`Q_B^H Q_B = I`) at the leaf level and propagates them
   recursively up the tree via exact child-to-parent Legendre shifts.
   Consequently:

   - :math:`R_\\ell P_\\ell = Q_\\ell^H Q_\\ell = I` holds to machine
     precision at every level,
   - the second-kind identity :math:`\\alpha I` is preserved exactly
     (:math:`R_\\ell (\\alpha I) P_\\ell = \\alpha I`), and
   - coarse hierarchical operators satisfy exact Galerkin nesting
     :math:`A_{\\ell+1} = R_\\ell A_\\ell P_\\ell` across all coarse levels
     while storing only :math:`O(N)` List-1 and List-2 blocks plus a tiny
     bottom-level dense LU (:math:`N_{\\mathrm{bot}} \\le N_{\\max}`).
3. **Dipole-Separated Skeleton List-2 Interactions**:
   Double-layer kernels :math:`\\nabla_y G(\\mathbf{x}-\\mathbf{y}) \\cdot
   \\mathbf{n}(\\mathbf{y})` are factored into smooth coordinate-gradient
   components multiplied by per-box dipole moment matrices, remaining accurate
   even when a coarse box straddles a sharp corner, edge, or vertex.
4. **PDE-Genericity & RCIP Corner/Edge/Vertex Coupling**:
   Supports Laplace, Yukawa, Helmholtz CFIE, and non-classical 3D rotated
   anisotropic diffusion (:mod:`volumential.fmm.nonclassical_pde_fmm`), and
   couples directly to RCIP-compressed corner, curved-edge, and vertex systems
   (:mod:`volumential.fmm.recursive_3d_rcip`) to restore mesh-independent
   :math:`O(1)` GMRES iterations on non-smooth domains.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy import linalg as sla, sparse as sps
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import hankel1, kn

from volumential.fmm.compressed_bbq import (
    CompressedBBQOperator,
    CompressedBlock,
    IntrinsicPatchSurface,
    build_polar_sinh_rule,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm.fast_surface_bie import (
    _FAMILY_TO_CODE as _FAST_FAMILY_TO_CODE,
    _as_f64_ptr as _fast_f64_ptr,
    _as_i32_ptr as _fast_i32_ptr,
    _get_compiled_lib as _fast_compiled_lib,
)
from volumential.fmm.nonclassical_pde_fmm import (
    NonClassicalPDESpec,
    make_anisotropic_diffusion_pde,
)
from volumential.fmm.recursive_3d_rcip import (
    PolygonCurve2D,
    RecursiveVertexDomain3D,
    SphericalLens3D,
    _build_2side_step_ops,
    _compress_cluster_3d,
    _compress_single_corner_2d_fast,
    _dlp_axi_3d,
    _eval_corner_shell_2d,
    _eval_face_quad_block,
    _eval_face_quad_nodes,
    _solve_3d_lens_recursive_rcip,
    dlp_kernel_2d,
    free_space_green_2d,
    free_space_green_3d,
    gl_panel,
    make_2d_lshape,
    make_2d_sharp_wedge,
    make_recursive_cube_domain,
    schur_rcip_step,
)


MGKernelFamily = Literal["laplace", "yukawa", "helmholtz", "anisotropic_diffusion"]
CycleType = Literal["V", "W"]
TopLevelMode = Literal["additive", "multiplicative"]
List2BuildMode = Literal["skeleton", "exact_galerkin"]

_VALID_MG_FAMILIES: frozenset[str] = frozenset(
    {"laplace", "yukawa", "helmholtz", "anisotropic_diffusion"}
)


# ---------------------------------------------------------------------------
# 1. PDE-Generic Kernel Specification & Evaluators (2D & 3D)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultigridKernelSpec:
    """Unified 2D/3D PDE kernel specification for :class:`OctreeBIEMultigrid`.

    Parameters
    ----------
    family:
        One of ``"laplace"``, ``"yukawa"``, ``"helmholtz"``, or
        ``"anisotropic_diffusion"``.
    dim:
        Ambient spatial dimension (``2`` or ``3``).
    param:
        Screening parameter :math:`\\kappa > 0` for Yukawa, wavenumber
        :math:`k > 0` for Helmholtz, or ``0.0`` for Laplace and anisotropic
        diffusion.
    aniso_pde:
        Optional :class:`~volumential.fmm.nonclassical_pde_fmm.NonClassicalPDESpec`
        for 3D rotated anisotropic diffusion; defaults to
        :func:`~volumential.fmm.nonclassical_pde_fmm.make_anisotropic_diffusion_pde`.
    """

    family: MGKernelFamily = "laplace"
    dim: Literal[2, 3] = 3
    param: float = 0.0
    aniso_pde: NonClassicalPDESpec | None = None

    def __post_init__(self) -> None:
        if self.family not in _VALID_MG_FAMILIES:
            raise ValueError(f"Unsupported kernel family: {self.family!r}")
        if self.dim not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {self.dim!r}")
        if self.family in ("yukawa", "helmholtz") and self.param <= 0.0:
            raise ValueError(f"{self.family} kernel requires param > 0")
        if self.family == "anisotropic_diffusion" and self.dim != 3:
            raise ValueError("anisotropic_diffusion is supported in 3D only")

    @property
    def is_complex(self) -> bool:
        """Whether the free-space kernel is complex-valued."""
        return self.family == "helmholtz"

    @property
    def resolved_aniso_pde(self) -> NonClassicalPDESpec:
        """Return the resolved 3D anisotropic diffusion PDE descriptor."""
        if self.family != "anisotropic_diffusion":
            raise ValueError(
                "resolved_aniso_pde is only valid for anisotropic_diffusion"
            )
        if self.aniso_pde is not None:
            return self.aniso_pde
        return make_anisotropic_diffusion_pde()


def _aniso_inv_and_pref(spec: MultigridKernelSpec) -> tuple[np.ndarray, float]:
    """Return ``(A_inv, 1 / (4*pi*sqrt(det A)))`` for anisotropic diffusion."""
    pde = spec.resolved_aniso_pde
    assert pde.metric_inv is not None
    a_inv = np.asarray(pde.metric_inv, dtype=np.float64)
    det_a_inv = float(np.linalg.det(a_inv))
    inv_pref = math.sqrt(det_a_inv) / (4.0 * math.pi)
    return a_inv, inv_pref


def eval_multigrid_sl_kernel(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate single-layer kernel :math:`G(\\mathbf{x} - \\mathbf{y})`.

    Parameters
    ----------
    x_tgt:
        Target coordinates of shape ``(..., nt, d)``.
    y_src:
        Source coordinates of shape ``(..., ns, d)``.
    spec:
        :class:`MultigridKernelSpec`.

    Returns
    -------
    np.ndarray
        Kernel array of shape ``(..., nt, ns)`` with zero on exact diagonals.
    """
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    nz = r2 > 1e-28
    r = np.sqrt(np.where(nz, r2, 1.0))

    if spec.dim == 3:
        if spec.family == "anisotropic_diffusion":
            a_inv, inv_pref = _aniso_inv_and_pref(spec)
            quad = np.einsum("...i,ij,...j->...", diff, a_inv, diff)
            q_nz = quad > 1e-28
            return np.where(q_nz, inv_pref / np.sqrt(np.where(q_nz, quad, 1.0)), 0.0)
        inv_4pi = 1.0 / (4.0 * math.pi)
        base = np.where(nz, inv_4pi / r, 0.0)
        if spec.family == "laplace":
            return base
        if spec.family == "yukawa":
            return base * np.exp(-spec.param * r)
        return base * np.exp(1j * spec.param * r)

    # 2D kernels
    if spec.family == "laplace":
        return np.where(nz, -np.log(r) / (2.0 * math.pi), 0.0)
    if spec.family == "yukawa":
        return np.where(nz, kn(0, spec.param * r) / (2.0 * math.pi), 0.0)
    return np.where(nz, 0.25j * hankel1(0, spec.param * r), 0.0 + 0.0j)


def eval_multigrid_dl_grad_y(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate dipole gradient :math:`\\nabla_y G` (or conormal gradient).

    Dotting the returned array along its last axis with outward source unit
    normals :math:`\\mathbf{n}(\\mathbf{y})` yields the exact double-layer
    kernel :math:`\\partial_{\\nu_y} G(\\mathbf{x} - \\mathbf{y})`.

    Parameters
    ----------
    x_tgt:
        Target coordinates of shape ``(..., nt, d)``.
    y_src:
        Source coordinates of shape ``(..., ns, d)``.
    spec:
        :class:`MultigridKernelSpec`.

    Returns
    -------
    np.ndarray
        Gradient array of shape ``(..., nt, ns, d)``.
    """
    diff = x_tgt[..., :, None, :] - y_src[..., None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    nz = r2 > 1e-28
    safe_r2 = np.where(nz, r2, 1.0)
    r = np.sqrt(safe_r2)

    if spec.dim == 3:
        if spec.family == "anisotropic_diffusion":
            a_inv, inv_pref = _aniso_inv_and_pref(spec)
            quad = np.einsum("...i,ij,...j->...", diff, a_inv, diff)
            q_nz = quad > 1e-28
            safe_q = np.where(q_nz, quad, 1.0)
            fac = np.where(q_nz, inv_pref / (safe_q * np.sqrt(safe_q)), 0.0)
            return diff * fac[..., None]
        inv_4pi = 1.0 / (4.0 * math.pi)
        base = np.where(nz, inv_4pi / (r * safe_r2), 0.0)
        if spec.family == "laplace":
            fac = base
        elif spec.family == "yukawa":
            kr = spec.param * r
            fac = base * (1.0 + kr) * np.exp(-kr)
        else:
            kr = spec.param * r
            fac = base * (1.0 - 1j * kr) * np.exp(1j * kr)
        return diff * fac[..., None]

    # 2D kernels
    if spec.family == "laplace":
        fac = np.where(nz, 1.0 / (2.0 * math.pi * safe_r2), 0.0)
    elif spec.family == "yukawa":
        kr = np.where(nz, spec.param * r, 1.0)
        fac = np.where(nz, spec.param * kn(1, kr) / (2.0 * math.pi * r), 0.0)
    else:
        kr = np.where(nz, spec.param * r, 1.0)
        fac = np.where(nz, 0.25j * spec.param * hankel1(1, kr) / r, 0.0 + 0.0j)
    return diff * fac[..., None]


def eval_multigrid_dl_kernel(
    x_tgt: np.ndarray,
    y_src: np.ndarray,
    n_src: np.ndarray,
    spec: MultigridKernelSpec,
) -> np.ndarray:
    """Evaluate the double-layer kernel ``dG(x - y) / d(nu_y)``."""
    grad_y = eval_multigrid_dl_grad_y(x_tgt, y_src, spec)
    return np.sum(grad_y * n_src[..., None, :, :], axis=-1)


# ---------------------------------------------------------------------------
# 2. Polynomial Basis & Exact Child-to-Parent Legendre Shifts
# ---------------------------------------------------------------------------


def _total_degree_multi_indices(
    dim: int, degree: int
) -> tuple[tuple[int, ...], ...]:
    """Return canonical total-degree multi-indices ``|alpha| <= degree``."""
    out: list[tuple[int, ...]] = []
    if dim == 2:
        for deg in range(degree + 1):
            for i in range(deg + 1):
                out.append((deg - i, i))
    else:
        for deg in range(degree + 1):
            for i in range(deg + 1):
                for j in range(deg - i + 1):
                    out.append((deg - i - j, j, i))
    return tuple(out)


def _eval_legendre_poly_basis(
    local_coords: np.ndarray,
    multi_indices: tuple[tuple[int, ...], ...],
    degree: int,
) -> np.ndarray:
    """Evaluate orthonormalized tensor-product Legendre basis on ``[-1, 1]^d``."""
    pts = np.asarray(local_coords, dtype=np.float64)
    n_pts, dim = pts.shape
    scale_1d = np.sqrt(0.5 * (2.0 * np.arange(degree + 1, dtype=np.float64) + 1.0))
    v_axes = [legvander(pts[:, a], degree) * scale_1d[None, :] for a in range(dim)]
    n_cols = len(multi_indices)
    out = np.empty((n_pts, n_cols), dtype=np.float64)
    if dim == 2:
        for c, (ix, iy) in enumerate(multi_indices):
            out[:, c] = v_axes[0][:, ix] * v_axes[1][:, iy]
    else:
        for c, (ix, iy, iz) in enumerate(multi_indices):
            out[:, c] = v_axes[0][:, ix] * v_axes[1][:, iy] * v_axes[2][:, iz]
    return out


def _legendre_child_to_parent_shift_1d(degree: int, sign: float) -> np.ndarray:
    """Build 1D shift ``S`` with ``P_parent(0.5*t + 0.5*sign) = P_child(t) @ S``."""
    q = degree + 2
    t, w = leggauss(q)
    scale = np.sqrt(0.5 * (2.0 * np.arange(degree + 1, dtype=np.float64) + 1.0))
    v_child = legvander(t, degree) * scale[None, :]
    v_parent = legvander(0.5 * t + 0.5 * sign, degree) * scale[None, :]
    return np.ascontiguousarray(
        v_child.T @ (w[:, None] * v_parent), dtype=np.float64
    )


def _build_child_to_parent_shifts(
    dim: int,
    degree: int,
    multi_indices: tuple[tuple[int, ...], ...],
) -> dict[tuple[int, ...], np.ndarray]:
    """Build exact child-to-parent polynomial shift matrices for all orthants."""
    s_neg = _legendre_child_to_parent_shift_1d(degree, -1.0)
    s_pos = _legendre_child_to_parent_shift_1d(degree, +1.0)
    s_by_bit = {0: s_neg, 1: s_pos}
    m = len(multi_indices)
    shifts: dict[tuple[int, ...], np.ndarray] = {}

    if dim == 2:
        for ox in (0, 1):
            for oy in (0, 1):
                sx = s_by_bit[ox]
                sy = s_by_bit[oy]
                mat = np.zeros((m, m), dtype=np.float64)
                for r, (rx, ry) in enumerate(multi_indices):
                    for c, (cx, cy) in enumerate(multi_indices):
                        if rx <= cx and ry <= cy:
                            mat[r, c] = sx[rx, cx] * sy[ry, cy]
                shifts[(ox, oy)] = mat
    else:
        for ox in (0, 1):
            for oy in (0, 1):
                for oz in (0, 1):
                    sx = s_by_bit[ox]
                    sy = s_by_bit[oy]
                    sz = s_by_bit[oz]
                    mat = np.zeros((m, m), dtype=np.float64)
                    for r, (rx, ry, rz) in enumerate(multi_indices):
                        for c, (cx, cy, cz) in enumerate(multi_indices):
                            if rx <= cx and ry <= cy and rz <= cz:
                                mat[r, c] = sx[rx, cx] * sy[ry, cy] * sz[rz, cz]
                    shifts[(ox, oy, oz)] = mat
    return shifts


def _rank_revealing_orthonormal_basis(
    mat: np.ndarray,
    *,
    tol: float = 1e-10,
    max_rank: int | None = None,
) -> np.ndarray:
    """Compute thin orthonormal basis ``Q`` (``Q.T @ Q = I``) via SVD truncation."""
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    u, s, _ = sla.svd(mat, full_matrices=False, check_finite=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    rank = int(np.sum(s > tol * s[0]))
    rank = max(1, rank)
    if max_rank is not None:
        rank = min(rank, int(max_rank))
    rank = min(rank, u.shape[1])
    return np.ascontiguousarray(u[:, :rank], dtype=np.float64)


def _select_qr_skeletons(u_basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select well-conditioned skeleton rows of orthonormal ``u_basis``.

    Returns ``(skel_rows, u_skel_inv)`` where ``u_basis[skel_rows, :]`` is
    invertible and ``u_basis @ u_skel_inv`` is the stable interpolation matrix
    from the skeleton nodes to all rows of ``u_basis``.
    """
    n_pts, r = u_basis.shape
    if r == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float64)
    if r >= n_pts:
        idx = np.arange(n_pts, dtype=np.int64)
        inv_u = sla.pinv(u_basis, check_finite=False)
        return idx, np.ascontiguousarray(inv_u, dtype=np.float64)
    qr_res: Any = sla.qr(
        u_basis.T, pivoting=True, mode="economic", check_finite=False
    )
    piv = qr_res[2]
    skel = np.asarray(piv[:r], dtype=np.int64)
    u_sub = u_basis[skel, :]
    try:
        inv_sub = sla.inv(u_sub, check_finite=False)
    except sla.LinAlgError:
        inv_sub = sla.pinv(u_sub, check_finite=False)
    return skel, np.ascontiguousarray(inv_sub, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Sparse Occupied 2D Quadtree / 3D Octree Hierarchy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoxTreeLevel:
    """One level of a sparse occupied Cartesian box tree (2D or 3D).

    Level ``0`` is the finest leaf-box level; increasing level index moves
    coarser toward the root.
    """

    level: int
    tree_depth: int
    box_extent: float
    grid_coords: np.ndarray
    centers: np.ndarray
    parent_of: np.ndarray | None
    child_orthants: np.ndarray | None
    children_ptr: np.ndarray | None
    children_ids: np.ndarray | None
    list1_tgt: np.ndarray
    list1_src: np.ndarray
    list2_tgt: np.ndarray
    list2_src: np.ndarray

    @property
    def n_boxes(self) -> int:
        """Number of occupied boxes at this level."""
        return int(self.grid_coords.shape[0])

    @property
    def n_list1_pairs(self) -> int:
        """Number of near-neighbor (List-1) ordered box pairs."""
        return int(self.list1_tgt.size)

    @property
    def n_list2_pairs(self) -> int:
        """Number of well-separated interaction (List-2) ordered box pairs."""
        return int(self.list2_tgt.size)


@dataclass(frozen=True)
class OccupiedBoxTree:
    """Sparse occupied 2D quadtree or 3D octree over surface quadrature nodes."""

    dim: Literal[2, 3]
    root_center: np.ndarray
    root_extent: float
    n_nodes: int
    leaf_depth: int
    perm: np.ndarray
    inv_perm: np.ndarray
    leaf_starts: np.ndarray
    leaf_ends: np.ndarray
    levels: tuple[BoxTreeLevel, ...]

    @property
    def n_levels(self) -> int:
        """Number of box-tree levels (from finest leaf level ``0`` to coarsest)."""
        return len(self.levels)


def _near_offsets_for_spec(spec: MultigridKernelSpec) -> np.ndarray:
    """Return integer near-neighbor offsets respecting PDE admissibility."""
    if spec.dim == 2:
        return np.array(
            [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)],
            dtype=np.int64,
        )
    if spec.family != "anisotropic_diffusion":
        return np.array(
            [
                (dx, dy, dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ],
            dtype=np.int64,
        )
    pde = spec.resolved_aniso_pde
    assert pde.metric_inv is not None
    r_a = pde.box_circumradius_metric()
    eig_min_inv = float(np.min(np.linalg.eigvalsh(pde.metric_inv)))
    max_k = max(2, math.ceil(pde.mac_ratio * r_a / math.sqrt(eig_min_inv)) + 1)
    near: list[tuple[int, int, int]] = []
    for dx in range(-max_k, max_k + 1):
        for dy in range(-max_k, max_k + 1):
            for dz in range(-max_k, max_k + 1):
                if not pde.is_well_separated(
                    np.array([dx, dy, dz], dtype=np.float64)
                ):
                    near.append((dx, dy, dz))
    return np.asarray(near, dtype=np.int64)


def _choose_leaf_depth(
    pts: np.ndarray,
    origin: np.ndarray,
    root_extent: float,
    *,
    max_leaf_nodes: int,
    max_tree_depth: int,
    min_leaf_depth: int = 1,
) -> int:
    """Choose the coarsest uniform depth whose average leaf occupancy fits target."""
    n_pts = pts.shape[0]
    best_depth = min_leaf_depth
    for depth in range(min_leaf_depth, max_tree_depth + 1):
        n_side = 1 << depth
        h = root_extent / float(n_side)
        ijk = np.clip(
            np.floor((pts - origin[None, :]) / h).astype(np.int64),
            0,
            n_side - 1,
        )
        # Lexicographic box hash
        if pts.shape[1] == 2:
            keys = ijk[:, 0] * n_side + ijk[:, 1]
        else:
            keys = (ijk[:, 0] * n_side + ijk[:, 1]) * n_side + ijk[:, 2]
        n_occ = int(np.unique(keys).size)
        best_depth = depth
        if n_occ > 0 and (float(n_pts) / float(n_occ)) <= float(max_leaf_nodes):
            break
    return best_depth


def build_occupied_box_tree(
    nodes: np.ndarray,
    spec: MultigridKernelSpec,
    *,
    max_leaf_nodes: int = 64,
    max_bottom_boxes: int = 64,
    max_tree_depth: int = 8,
    leaf_depth: int | None = None,
    min_coarse_levels: int = 1,
) -> OccupiedBoxTree:
    """Build a sparse occupied 2D quadtree or 3D octree over boundary *nodes*.

    Parameters
    ----------
    nodes:
        Surface/curve node coordinates of shape ``(N, dim)``.
    spec:
        :class:`MultigridKernelSpec` governing dimension and near-field
        admissibility (including rotated anisotropic diffusion metric).
    max_leaf_nodes:
        Target maximum average number of nodes per occupied leaf box.
    max_bottom_boxes:
        Stop coarsening once the number of occupied boxes is at most this cap.
    max_tree_depth:
        Upper bound on uniform octree/quadtree leaf depth.
    leaf_depth:
        Optional explicit leaf depth override.
    min_coarse_levels:
        Minimum number of box-tree levels (``>= 1``).

    Returns
    -------
    OccupiedBoxTree
        Sparse occupied tree with exact List-1 and List-2 box pairs per level.
    """
    pts = np.ascontiguousarray(nodes, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != spec.dim:
        raise ValueError(f"nodes must have shape (N, {spec.dim}), got {pts.shape}")
    n_nodes = int(pts.shape[0])
    if n_nodes == 0:
        raise ValueError("nodes must be non-empty")

    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    root_center = 0.5 * (lo + hi)
    span = float(np.max(hi - lo))
    root_extent = max(span * (1.0 + 1e-5), 1e-12)
    origin = root_center - 0.5 * root_extent

    max_safe_depth = 30 if spec.dim == 2 else 20
    if int(max_tree_depth) > max_safe_depth:
        raise ValueError(
            f"max_tree_depth={max_tree_depth} exceeds int64 key limit "
            f"({max_safe_depth}) for dim={spec.dim}"
        )
    if leaf_depth is None:
        d_leaf = _choose_leaf_depth(
            pts,
            origin,
            root_extent,
            max_leaf_nodes=max(4, int(max_leaf_nodes)),
            max_tree_depth=max(1, int(max_tree_depth)),
            min_leaf_depth=max(1, int(min_coarse_levels)),
        )
    else:
        d_leaf = int(leaf_depth)
        if d_leaf < 0 or d_leaf > max_safe_depth:
            raise ValueError(
                f"leaf_depth={leaf_depth} out of supported range "
                f"[0, {max_safe_depth}] for dim={spec.dim}"
            )

    n_side = 1 << d_leaf
    h_leaf = root_extent / float(n_side)
    ijk_leaf = np.clip(
        np.floor((pts - origin[None, :]) / h_leaf).astype(np.int64),
        0,
        n_side - 1,
    )
    if spec.dim == 2:
        leaf_keys = ijk_leaf[:, 0] * n_side + ijk_leaf[:, 1]
    else:
        leaf_keys = (ijk_leaf[:, 0] * n_side + ijk_leaf[:, 1]) * n_side + ijk_leaf[
            :, 2
        ]

    perm = np.argsort(leaf_keys, kind="stable").astype(np.int64)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n_nodes, dtype=np.int64)
    keys_sorted = leaf_keys[perm]
    _, first_idx, counts = np.unique(
        keys_sorted, return_index=True, return_counts=True
    )
    leaf_starts = np.ascontiguousarray(first_idx, dtype=np.int64)
    leaf_ends = np.ascontiguousarray(first_idx + counts, dtype=np.int64)
    grid_cur = np.ascontiguousarray(ijk_leaf[perm[first_idx]], dtype=np.int64)

    # Coarsen occupied boxes level-by-level until box count <= max_bottom_boxes
    level_grids: list[np.ndarray] = [grid_cur]
    level_depths: list[int] = [d_leaf]
    parent_maps: list[np.ndarray] = []
    orthant_maps: list[np.ndarray] = []
    children_ptrs: list[np.ndarray] = []
    children_id_lists: list[np.ndarray] = []

    depth_cur = d_leaf
    while depth_cur > 0 and (
        grid_cur.shape[0] > max_bottom_boxes or len(level_grids) < min_coarse_levels
    ):
        parent_grid_raw = grid_cur >> 1
        child_orth = (grid_cur & 1).astype(np.int64)
        p_side = 1 << (depth_cur - 1)
        if spec.dim == 2:
            p_keys = parent_grid_raw[:, 0] * p_side + parent_grid_raw[:, 1]
        else:
            p_keys = (
                parent_grid_raw[:, 0] * p_side + parent_grid_raw[:, 1]
            ) * p_side + parent_grid_raw[:, 2]
        uniq_p, first_p, inv_p = np.unique(
            p_keys, return_index=True, return_inverse=True
        )
        n_parents = int(uniq_p.size)
        parent_of = np.ascontiguousarray(inv_p, dtype=np.int64)

        # Build CSR of children per parent
        order_c = np.argsort(parent_of, kind="stable").astype(np.int64)
        c_counts = np.bincount(parent_of, minlength=n_parents)
        c_ptr = np.zeros(n_parents + 1, dtype=np.int64)
        np.cumsum(c_counts, out=c_ptr[1:])

        parent_maps.append(parent_of)
        orthant_maps.append(child_orth)
        children_ptrs.append(c_ptr)
        children_id_lists.append(order_c)

        grid_cur = np.ascontiguousarray(parent_grid_raw[first_p], dtype=np.int64)
        depth_cur -= 1
        level_grids.append(grid_cur)
        level_depths.append(depth_cur)

    n_levs = len(level_grids)
    near_offs = _near_offsets_for_spec(spec)

    # Compute exact List-1 near neighbors per level
    list1_sets: list[list[set[int]]] = []
    list1_arrays: list[tuple[np.ndarray, np.ndarray]] = []
    for lev in range(n_levs):
        g = level_grids[lev]
        n_b = int(g.shape[0])
        coord_to_id: dict[tuple[int, ...], int] = {
            tuple(int(v) for v in g[b]): b for b in range(n_b)
        }
        tgts: list[int] = []
        srcs: list[int] = []
        neigh_sets: list[set[int]] = []
        for b in range(n_b):
            gb = g[b]
            nset: set[int] = set()
            for off in near_offs:
                key = tuple(int(gb[a] + off[a]) for a in range(spec.dim))
                nb = coord_to_id.get(key)
                if nb is not None:
                    nset.add(nb)
                    tgts.append(b)
                    srcs.append(nb)
            neigh_sets.append(nset)
        list1_sets.append(neigh_sets)
        list1_arrays.append(
            (np.asarray(tgts, dtype=np.int64), np.asarray(srcs, dtype=np.int64))
        )

    # Compute exact List-2 pairs per level (children of near parents not in List-1)
    levels_out: list[BoxTreeLevel] = []
    for lev in range(n_levs):
        g = level_grids[lev]
        d_cur = level_depths[lev]
        h_cur = root_extent / float(1 << d_cur)
        centers = np.ascontiguousarray(
            origin[None, :] + (g.astype(np.float64) + 0.5) * h_cur,
            dtype=np.float64,
        )
        l1_t, l1_s = list1_arrays[lev]

        if lev < n_levs - 1:
            p_of = parent_maps[lev]
            c_orth = orthant_maps[lev]
            p_list1 = list1_sets[lev + 1]
            c_ptr = children_ptrs[lev]
            c_ids = children_id_lists[lev]
            l2_t_list: list[int] = []
            l2_s_list: list[int] = []
            for b in range(g.shape[0]):
                pb = int(p_of[b])
                near_b = list1_sets[lev][b]
                for p_nb in p_list1[pb]:
                    for idx_c in range(int(c_ptr[p_nb]), int(c_ptr[p_nb + 1])):
                        nb = int(c_ids[idx_c])
                        if nb not in near_b:
                            l2_t_list.append(b)
                            l2_s_list.append(nb)
            l2_t = np.asarray(l2_t_list, dtype=np.int64)
            l2_s = np.asarray(l2_s_list, dtype=np.int64)
        else:
            p_of = None
            c_orth = None
            # Bottom level: every non-List-1 pair is in bottom List-2
            n_b = int(g.shape[0])
            l2_t_list = []
            l2_s_list = []
            for b in range(n_b):
                near_b = list1_sets[lev][b]
                for nb in range(n_b):
                    if nb not in near_b:
                        l2_t_list.append(b)
                        l2_s_list.append(nb)
            l2_t = np.asarray(l2_t_list, dtype=np.int64)
            l2_s = np.asarray(l2_s_list, dtype=np.int64)

        levels_out.append(
            BoxTreeLevel(
                level=lev,
                tree_depth=d_cur,
                box_extent=h_cur,
                grid_coords=g,
                centers=centers,
                parent_of=p_of,
                child_orthants=c_orth,
                children_ptr=children_ptrs[lev - 1] if lev > 0 else None,
                children_ids=children_id_lists[lev - 1] if lev > 0 else None,
                list1_tgt=l1_t,
                list1_src=l1_s,
                list2_tgt=l2_t,
                list2_src=l2_s,
            )
        )

    return OccupiedBoxTree(
        dim=spec.dim,
        root_center=root_center,
        root_extent=root_extent,
        n_nodes=n_nodes,
        leaf_depth=d_leaf,
        perm=perm,
        inv_perm=inv_perm,
        leaf_starts=leaf_starts,
        leaf_ends=leaf_ends,
        levels=tuple(levels_out),
    )


# ---------------------------------------------------------------------------
# 4. Multilevel Orthonormal Bases, Hierarchical Operators & OctreeBIEMultigrid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OctreeMultigridConfig:
    """Configuration for :class:`OctreeBIEMultigrid`.

    Parameters
    ----------
    poly_degree:
        Total degree :math:`p` of the per-box orthonormal polynomial basis
        (default ``2``: up to 6--10 surface modes/box in 3D, 3--6 in 2D).
    skel_degree:
        Polynomial degree for well-separated List-2 skeleton quadrature
        (defaults to ``poly_degree`` when ``None``).
    max_leaf_nodes:
        Target average number of fine nodes per occupied leaf box.
    max_bottom_dofs:
        Stop coarsening once total coarse DOFs drop to or below this bound so
        the bottom dense LU remains fast (:math:`< 5\\,\\mathrm{ms}`).
    max_tree_depth:
        Maximum octree/quadtree leaf depth.
    leaf_depth:
        Optional fixed leaf depth override.
    min_coarse_levels:
        Minimum number of coarse box levels (``1`` gives a 2-level hierarchy;
        ``>= 2`` enforces a genuine 3+ level V-cycle when boxes permit).
    cycle_type:
        ``"V"`` (default) or ``"W"`` cycle on coarse levels.
    n_pre_smooth:
        Pre-smoothing iterations per coarse level (default ``1``).
    n_post_smooth:
        Post-smoothing iterations per coarse level (default ``1``).
    omega:
        Block-Jacobi smoother damping factor (default ``1.0``).
    top_level_mode:
        ``"additive"`` (default; zero fine matvecs inside preconditioner apply)
        or ``"multiplicative"`` (full V-cycle starting from level 0).
    use_weight_scaling:
        Use :math:`W^{1/2}`-weighted :math:`L^2(\\Gamma)`-orthonormal bases.
    basis_tol:
        Relative singular-value cutoff for rank-revealing per-box SVD.
    list2_mode:
        ``"skeleton"`` (true :math:`O(N)` dipole/monopole skeleton evaluation)
        or ``"exact_galerkin"`` (for explicit matrix inputs).
    """

    poly_degree: int = 2
    skel_degree: int | None = None
    max_leaf_nodes: int = 64
    max_bottom_dofs: int = 512
    max_tree_depth: int = 8
    leaf_depth: int | None = None
    min_coarse_levels: int = 1
    cycle_type: CycleType = "V"
    n_pre_smooth: int = 1
    n_post_smooth: int = 1
    omega: float = 1.0
    top_level_mode: TopLevelMode = "additive"
    use_weight_scaling: bool = True
    basis_tol: float = 1e-10
    list2_mode: List2BuildMode = "skeleton"

    def __post_init__(self) -> None:
        if self.poly_degree < 0:
            raise ValueError(f"poly_degree must be >= 0, got {self.poly_degree!r}")
        if self.max_leaf_nodes < 2:
            raise ValueError(
                f"max_leaf_nodes must be >= 2, got {self.max_leaf_nodes!r}"
            )
        if self.max_bottom_dofs < 4:
            raise ValueError(
                f"max_bottom_dofs must be >= 4, got {self.max_bottom_dofs!r}"
            )
        if self.cycle_type not in ("V", "W"):
            raise ValueError(
                f"cycle_type must be 'V' or 'W', got {self.cycle_type!r}"
            )
        if self.top_level_mode not in ("additive", "multiplicative"):
            raise ValueError(f"Unsupported top_level_mode: {self.top_level_mode!r}")
        if self.n_pre_smooth < 1:
            raise ValueError("n_pre_smooth must be >= 1")
        if self.n_post_smooth < 0:
            raise ValueError("n_post_smooth must be >= 0")


@dataclass
class OrthonormalBoxLevel:
    """Per-level orthonormal bases, sparse List-1/List-2 blocks, and smoothers.

    Indexing matches :class:`OccupiedBoxTree`: ``level = 0`` is the finest
    compressed box level (one box per occupied leaf box, with ``r_pad`` modal
    DOFs per box), and ``level = n_levels - 1`` is the coarsest bottom level.
    """

    level: int
    n_boxes: int
    r_pad: int
    ranks: np.ndarray
    dof_starts: np.ndarray
    dof_ends: np.ndarray
    total_dofs: int
    # Transfer from this level's children (level - 1) to this level:
    # For level > 0: shape (n_children, r_pad_parent, r_pad_child)
    transfer_to_parent: np.ndarray | None
    # Skeleton geometry & moments for O(N) List-2 evaluation
    s_pad: int
    skel_counts: np.ndarray
    skel_coords: np.ndarray
    monopole_m: np.ndarray
    dipole_m: np.ndarray
    # Sparse List-1 and List-2 operator blocks: shape (n_pairs, r_pad, r_pad)
    list1_tgt: np.ndarray
    list1_src: np.ndarray
    list1_blocks: np.ndarray
    list2_tgt: np.ndarray
    list2_src: np.ndarray
    list2_blocks: np.ndarray
    # Compiled SciPy BSR views for O(N) C++-speed matvecs & transfers
    list1_bsr: sps.bsr_matrix
    list2_bsr: sps.bsr_matrix
    restrict_bsr: sps.bsr_matrix | None
    prolong_bsr: sps.bsr_matrix | None
    # Exact per-box diagonal smoother inverses: shape (n_boxes, r_pad, r_pad)
    diag_box_inv: np.ndarray


@dataclass(frozen=True)
class OctreeMultigridStats:
    """Setup timing, hierarchy profile, and exact algebraic diagnostics."""

    n_fine_dofs: int
    n_coarse_levels: int
    level_n_boxes: tuple[int, ...]
    level_n_dofs: tuple[int, ...]
    level_n_list1_pairs: tuple[int, ...]
    level_n_list2_pairs: tuple[int, ...]
    bottom_dofs: int
    dof_reduction_ratio: float
    tree_setup_ms: float
    basis_setup_ms: float
    near_project_ms: float
    list2_setup_ms: float
    bottom_lu_ms: float
    smoother_setup_ms: float
    total_setup_ms: float
    orthonormality_max_err: float
    galerkin_nesting_err: float
    coarse_storage_mb: float


def _safe_invert_small_block(mat: np.ndarray) -> np.ndarray:
    """Invert a small dense block with SVD pseudoinverse fallback if singular."""
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    try:
        inv = sla.inv(mat, check_finite=False)
        if np.all(np.isfinite(inv)):
            return inv
    except sla.LinAlgError:
        pass
    return np.asarray(sla.pinv(mat, rtol=1e-12, check_finite=False))


def _build_bsr_from_box_pairs(
    blocks: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    n_row_boxes: int,
    n_col_boxes: int,
    r_row: int,
    r_col: int,
) -> sps.bsr_matrix:
    """Pack block list ``(P, r_row, r_col)`` into a compiled SciPy BSR matrix."""
    n_rows = n_row_boxes * r_row
    n_cols = n_col_boxes * r_col
    n_pairs = int(tgt_idx.size)
    if n_pairs == 0:
        return sps.bsr_matrix(
            (
                np.zeros((0, r_row, r_col), dtype=blocks.dtype),
                np.zeros(0, dtype=np.int32),
                np.zeros(n_row_boxes + 1, dtype=np.int32),
            ),
            shape=(n_rows, n_cols),
        )
    order = np.lexsort((src_idx, tgt_idx))
    t_sorted = tgt_idx[order]
    s_sorted = np.ascontiguousarray(src_idx[order], dtype=np.int32)
    b_sorted = np.ascontiguousarray(blocks[order])
    counts = np.bincount(t_sorted, minlength=n_row_boxes)
    indptr = np.zeros(n_row_boxes + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    return sps.bsr_matrix((b_sorted, s_sorted, indptr), shape=(n_rows, n_cols))


def _eval_list2_blocks_batched(
    skel_coords: np.ndarray,
    monopole_tgt_m: np.ndarray,
    monopole_src_m: np.ndarray,
    dipole_m: np.ndarray,
    tgt_idx: np.ndarray,
    src_idx: np.ndarray,
    spec: MultigridKernelSpec,
    beta: complex,
    gamma: complex,
    dt: np.dtype[Any],
    *,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Evaluate List-2 blocks ``(P, r_pad, r_pad)`` in vectorized chunks."""
    n_pairs = int(tgt_idx.size)
    r_pad = int(monopole_tgt_m.shape[1])
    out = np.zeros((n_pairs, r_pad, r_pad), dtype=dt)
    if n_pairs == 0 or (abs(beta) == 0.0 and abs(gamma) == 0.0):
        return out

    use_dl = abs(beta) > 0.0
    use_sl = abs(gamma) > 0.0
    b_val: Any = beta if np.issubdtype(dt, np.complexfloating) else float(beta.real)
    g_val: Any = (
        gamma if np.issubdtype(dt, np.complexfloating) else float(gamma.real)
    )
    dim = spec.dim

    for c0 in range(0, n_pairs, chunk_size):
        c1 = min(n_pairs, c0 + chunk_size)
        ti = tgt_idx[c0:c1]
        si = src_idx[c0:c1]
        xt = skel_coords[ti]  # (C, s_pad, d)
        ys = skel_coords[si]  # (C, s_pad, d)
        mt = monopole_tgt_m[ti]  # (C, r_pad, s_pad)

        acc = np.zeros((c1 - c0, r_pad, r_pad), dtype=dt)
        if use_sl:
            k_sl = eval_multigrid_sl_kernel(xt, ys, spec)  # (C, s_pad, s_pad)
            ms = monopole_src_m[si]  # (C, r_pad, s_pad)
            # mt @ k_sl @ ms^T
            tmp = np.matmul(mt, k_sl)
            acc += g_val * np.matmul(tmp, np.swapaxes(ms, -1, -2))
        if use_dl:
            grad_y = eval_multigrid_dl_grad_y(xt, ys, spec)  # (C, s_pad, s_pad, d)
            dm_s = dipole_m[si]  # (C, d, r_pad, s_pad)
            for a in range(dim):
                tmp = np.matmul(mt, grad_y[..., a])
                acc += b_val * np.matmul(tmp, np.swapaxes(dm_s[:, a, :, :], -1, -2))
        out[c0:c1] = acc
    return out


class OctreeBIEMultigrid:
    """Mesh-generic, PDE-generic, RCIP-compatible octree BIE V-cycle preconditioner.

    Constructs an :math:`O(N)` multilevel hierarchy over an occupied 2D quadtree
    or 3D octree using :math:`L^2`-orthonormal per-box polynomial bases
    :math:`Q_B` (:math:`Q_B^H Q_B = I`), exact Galerkin List-1 near blocks,
    dipole-separated skeleton List-2 far blocks, local per-box diagonal
    smoothers, and a small bottom-level dense LU factorization.
    """

    def __init__(
        self,
        *,
        nodes: np.ndarray,
        normals: np.ndarray | None,
        weights: np.ndarray,
        spec: MultigridKernelSpec,
        alpha: complex | float,
        beta: complex | float,
        gamma: complex | float,
        config: OctreeMultigridConfig,
        tree: OccupiedBoxTree,
        leaf_q_list: list[np.ndarray],
        leaf_d0_inv: list[np.ndarray],
        levels: list[OrthonormalBoxLevel],
        bottom_lu: tuple[np.ndarray, np.ndarray],
        bottom_active_map: tuple[np.ndarray, np.ndarray],
        stats: OctreeMultigridStats,
        is_complex: bool,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.nodes = nodes
        self.normals = normals
        self.weights = weights
        self.spec = spec
        self.alpha = complex(alpha)
        self.beta = complex(beta)
        self.gamma = complex(gamma)
        self.config = config
        self.tree = tree
        self.n_fine_dofs = int(nodes.shape[0])
        self.is_complex = bool(is_complex)
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self._leaf_q_list = leaf_q_list
        self._leaf_d0_inv = leaf_d0_inv
        self.levels = tuple(levels)
        self._bottom_lu = bottom_lu
        self._bottom_box_idx, self._bottom_mode_idx = bottom_active_map
        self.stats = stats
        self._fine_matvec = fine_matvec

        if config.use_weight_scaling:
            w_safe = np.maximum(np.asarray(weights, dtype=np.float64), 1e-30)
            self._sqrt_w = np.sqrt(w_safe)
            self._inv_sqrt_w = 1.0 / self._sqrt_w
        else:
            self._sqrt_w = np.ones(self.n_fine_dofs, dtype=np.float64)
            self._inv_sqrt_w = np.ones(self.n_fine_dofs, dtype=np.float64)
        self._sqrt_w_perm = self._sqrt_w[self.tree.perm]

        self.total_apply_ms: float = 0.0
        self.n_applies: int = 0

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms = 0.0
        self.n_applies = 0

    # ---- Transfer & level-operator primitives ----

    def _restrict_fine_to_level0(self, v_tilde_perm: np.ndarray) -> np.ndarray:
        """Restrict fine permuted vector ``v_tilde_perm`` to coarse level 0."""
        lev0 = self.levels[0]
        dt = v_tilde_perm.dtype
        out = np.zeros((lev0.n_boxes, lev0.r_pad), dtype=dt)
        starts = self.tree.leaf_starts
        ends = self.tree.leaf_ends
        for b in range(lev0.n_boxes):
            q_b = self._leaf_q_list[b]
            r_b = q_b.shape[1]
            if r_b > 0:
                out[b, :r_b] = q_b.T @ v_tilde_perm[starts[b] : ends[b]]
        return out

    def _prolongate_level0_to_fine(self, u0: np.ndarray) -> np.ndarray:
        """Prolongate coarse level-0 modal vector ``u0`` to fine permuted nodes."""
        lev0 = self.levels[0]
        dt = u0.dtype
        out = np.zeros(self.n_fine_dofs, dtype=dt)
        starts = self.tree.leaf_starts
        ends = self.tree.leaf_ends
        for b in range(lev0.n_boxes):
            q_b = self._leaf_q_list[b]
            r_b = q_b.shape[1]
            if r_b > 0:
                out[starts[b] : ends[b]] = q_b @ u0[b, :r_b]
        return out

    def _restrict_coarse(self, lev: int, u_child: np.ndarray) -> np.ndarray:
        """Restrict modal vector from coarse level ``lev`` to ``lev + 1``."""
        parent_lev = self.levels[lev + 1]
        r_bsr = parent_lev.restrict_bsr
        assert r_bsr is not None
        out_flat = r_bsr @ u_child.ravel()
        return out_flat.reshape(parent_lev.n_boxes, parent_lev.r_pad)

    def _prolongate_coarse(self, lev: int, u_parent: np.ndarray) -> np.ndarray:
        """Prolongate modal vector from coarse level ``lev + 1`` to ``lev``."""
        parent_lev = self.levels[lev + 1]
        child_lev = self.levels[lev]
        p_bsr = parent_lev.prolong_bsr
        assert p_bsr is not None
        out_flat = p_bsr @ u_parent.ravel()
        return out_flat.reshape(child_lev.n_boxes, child_lev.r_pad)

    def apply_level_operator(self, lev: int, u_lev: np.ndarray) -> np.ndarray:
        """Apply the exact hierarchical :math:`O(N_\\ell)` operator :math:`A_\\ell`.

        Parameters
        ----------
        lev:
            Coarse level index in ``0 .. n_coarse_levels - 1``.
        u_lev:
            Modal array of shape ``(n_boxes_lev, r_pad_lev)``.

        Returns
        -------
        np.ndarray
            Result of shape ``(n_boxes_lev, r_pad_lev)``.
        """
        n_levs = len(self.levels)
        # 1. Upward M2M pass from lev to n_levs - 1
        up: list[np.ndarray] = [u_lev]
        cur = u_lev
        for k in range(lev, n_levs - 1):
            cur = self._restrict_coarse(k, cur)
            up.append(cur)

        # 2. Interaction pass (List-2 M2L) + downward L2L pass
        top_lev = self.levels[n_levs - 1]
        loc = (top_lev.list2_bsr @ up[-1].ravel()).reshape(
            top_lev.n_boxes, top_lev.r_pad
        )
        for k in range(n_levs - 2, lev - 1, -1):
            lk = self.levels[k]
            loc = self._prolongate_coarse(k, loc) + (
                lk.list2_bsr @ up[k - lev].ravel()
            ).reshape(lk.n_boxes, lk.r_pad)

        # 3. Add local List-1 near-field at level lev
        l_base = self.levels[lev]
        near = (l_base.list1_bsr @ u_lev.ravel()).reshape(
            l_base.n_boxes, l_base.r_pad
        )
        return near + loc

    def _solve_bottom(self, f_bot: np.ndarray) -> np.ndarray:
        """Solve the coarsest bottom-level dense system via cached LU."""
        rhs_active = f_bot[self._bottom_box_idx, self._bottom_mode_idx]
        is_cplx_vec = bool(np.iscomplexobj(rhs_active))
        if is_cplx_vec and not self.is_complex:
            sol_active = sla.lu_solve(
                self._bottom_lu, np.real(rhs_active), check_finite=False
            ) + 1j * sla.lu_solve(
                self._bottom_lu, np.imag(rhs_active), check_finite=False
            )
        else:
            sol_active = sla.lu_solve(
                self._bottom_lu,
                rhs_active.astype(self.dtype, copy=False),
                check_finite=False,
            )
        out = np.zeros_like(f_bot, dtype=sol_active.dtype)
        out[self._bottom_box_idx, self._bottom_mode_idx] = sol_active
        return out

    def _apply_coarse_smoother(self, lev: int, r_lev: np.ndarray) -> np.ndarray:
        """Apply exact per-box block-diagonal smoother inverse at level ``lev``."""
        d_inv = self.levels[lev].diag_box_inv
        return np.einsum("bij,bj->bi", d_inv, r_lev, optimize=True)

    def _apply_leaf_smoother(self, r_tilde_perm: np.ndarray) -> np.ndarray:
        """Apply exact per-leaf-box block inverse in scaled permuted variables."""
        out = np.empty_like(r_tilde_perm)
        starts = self.tree.leaf_starts
        ends = self.tree.leaf_ends
        for b, inv_b in enumerate(self._leaf_d0_inv):
            s0, s1 = int(starts[b]), int(ends[b])
            out[s0:s1] = inv_b @ r_tilde_perm[s0:s1]
        return out

    def _vcycle_coarse(self, lev: int, f_lev: np.ndarray) -> np.ndarray:
        """Recursive V-cycle or W-cycle on coarse levels ``lev .. L_bot``."""
        if lev == len(self.levels) - 1:
            return self._solve_bottom(f_lev)

        omega = self.config.omega
        # Pre-smooth starting from u = 0 (first step needs zero matvec)
        u = omega * self._apply_coarse_smoother(lev, f_lev)
        for _ in range(self.config.n_pre_smooth - 1):
            r = f_lev - self.apply_level_operator(lev, u)
            u = u + omega * self._apply_coarse_smoother(lev, r)

        # Residual & restrict
        r = f_lev - self.apply_level_operator(lev, u)
        f_next = self._restrict_coarse(lev, r)

        # Coarse-grid solve
        e_next = self._vcycle_coarse(lev + 1, f_next)
        if self.config.cycle_type == "W" and lev + 1 < len(self.levels) - 1:
            r_next = f_next - self.apply_level_operator(lev + 1, e_next)
            e_next = e_next + self._vcycle_coarse(lev + 1, r_next)

        # Prolongate & update
        u = u + self._prolongate_coarse(lev, e_next)

        # Post-smooth
        for _ in range(self.config.n_post_smooth):
            r = f_lev - self.apply_level_operator(lev, u)
            u = u + omega * self._apply_coarse_smoother(lev, r)
        return u

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the octree BIE V-cycle preconditioner :math:`M^{-1} r`.

        Parameters
        ----------
        r:
            Residual vector of length ``n_fine_dofs``.

        Returns
        -------
        np.ndarray
            Preconditioned vector :math:`M^{-1} r` of length ``n_fine_dofs``.
        """
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_cplx else np.float64
        v_in = vec.astype(dt, copy=False)

        # Scale & permute into leaf-box order
        r_tilde_perm = (self._sqrt_w * v_in)[self.tree.perm]

        if self.config.top_level_mode == "additive" or self._fine_matvec is None:
            r_c = self._restrict_fine_to_level0(r_tilde_perm)
            z_c = self._vcycle_coarse(0, r_c)
            z_coarse_perm = self._prolongate_level0_to_fine(z_c)
            r_hi_perm = r_tilde_perm - self._prolongate_level0_to_fine(r_c)
            z_hi_perm = self._apply_leaf_smoother(r_hi_perm)
            z_tilde_perm = z_coarse_perm + z_hi_perm
        else:
            omega = self.config.omega
            u_tilde_perm = omega * self._apply_leaf_smoother(r_tilde_perm)
            # Compute fine residual in original unscaled coordinates
            u_orig = self._inv_sqrt_w * u_tilde_perm[self.tree.inv_perm]
            r_orig = v_in - self._fine_matvec(u_orig)
            res_tilde_perm = (self._sqrt_w * r_orig)[self.tree.perm]
            e_c = self._vcycle_coarse(
                0, self._restrict_fine_to_level0(res_tilde_perm)
            )
            u_tilde_perm = u_tilde_perm + self._prolongate_level0_to_fine(e_c)
            if self.config.n_post_smooth > 0:
                u_orig = self._inv_sqrt_w * u_tilde_perm[self.tree.inv_perm]
                r_orig = v_in - self._fine_matvec(u_orig)
                res_tilde_perm = (self._sqrt_w * r_orig)[self.tree.perm]
                u_tilde_perm = u_tilde_perm + omega * self._apply_leaf_smoother(
                    res_tilde_perm
                )
            z_tilde_perm = u_tilde_perm

        out = self._inv_sqrt_w * z_tilde_perm[self.tree.inv_perm]
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out

    # ---- Mathematical verification helpers ----

    def verify_orthonormality(self) -> float:
        """Return max ``||R_l P_l - I||_inf`` across all transfer levels."""
        max_err = 0.0
        for q_b in self._leaf_q_list:
            r_b = q_b.shape[1]
            if r_b > 0:
                err = float(np.max(np.abs(q_b.T @ q_b - np.eye(r_b))))
                max_err = max(max_err, err)
        for lev in range(len(self.levels) - 1):
            p_lev = self.levels[lev + 1]
            t_mat = p_lev.transfer_to_parent
            assert t_mat is not None
            c_ptr = self.tree.levels[lev + 1].children_ptr
            c_ids = self.tree.levels[lev + 1].children_ids
            assert c_ptr is not None and c_ids is not None
            for p in range(p_lev.n_boxes):
                rp = int(p_lev.ranks[p])
                if rp == 0:
                    continue
                gram = np.zeros((rp, rp), dtype=np.float64)
                for idx in range(int(c_ptr[p]), int(c_ptr[p + 1])):
                    c = int(c_ids[idx])
                    rc = int(self.levels[lev].ranks[c])
                    tc = t_mat[c, :rp, :rc]
                    gram += tc @ tc.T
                err = float(np.max(np.abs(gram - np.eye(rp))))
                max_err = max(max_err, err)
        return max_err

    def verify_galerkin_nesting(self, seed: int = 0) -> float:
        """Verify ``A_{l+1} u == R_l A_l P_l u`` across all coarse levels."""
        if len(self.levels) < 2:
            return 0.0
        rng = np.random.default_rng(seed)
        max_rel = 0.0
        for lev in range(len(self.levels) - 1):
            p_lev = self.levels[lev + 1]
            u_p = np.zeros((p_lev.n_boxes, p_lev.r_pad), dtype=self.dtype)
            for b in range(p_lev.n_boxes):
                rb = int(p_lev.ranks[b])
                if rb > 0:
                    v = rng.standard_normal(rb)
                    if self.is_complex:
                        v = v + 1j * rng.standard_normal(rb)
                    u_p[b, :rb] = v
            lhs = self.apply_level_operator(lev + 1, u_p)
            rhs = self._restrict_coarse(
                lev,
                self.apply_level_operator(lev, self._prolongate_coarse(lev, u_p)),
            )
            rel = float(
                np.linalg.norm(lhs - rhs) / max(float(np.linalg.norm(lhs)), 1e-30)
            )
            max_rel = max(max_rel, rel)
        return max_rel

    # ---- Unified hierarchy assembly ----

    @classmethod
    def _assemble_from_leaf_near_blocks(
        cls,
        *,
        nodes: np.ndarray,
        normals: np.ndarray | None,
        weights: np.ndarray,
        spec: MultigridKernelSpec,
        alpha: complex | float,
        beta: complex | float,
        gamma: complex | float,
        config: OctreeMultigridConfig,
        tree: OccupiedBoxTree,
        t_tree_ms: float,
        leaf_near_builder: Callable[
            [
                OccupiedBoxTree,
                list[np.ndarray],
                np.ndarray,
                np.ndarray,
                int,
                np.dtype[Any],
            ],
            tuple[np.ndarray, list[np.ndarray]],
        ],
        is_complex: bool,
        r_rcip_leaf_blocks: list[np.ndarray] | None = None,
        exact_galerkin_matrix: np.ndarray | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> OctreeBIEMultigrid:
        """Build the complete multilevel orthonormal hierarchy and bottom LU."""
        t_all0 = time.perf_counter()
        dt = np.dtype(np.complex128 if is_complex else np.float64)
        dim = spec.dim
        deg = config.poly_degree
        s_deg = (
            deg if config.skel_degree is None else max(deg, int(config.skel_degree))
        )
        m_idx = _total_degree_multi_indices(dim, deg)
        s_idx = _total_degree_multi_indices(dim, s_deg)
        n_poly = len(m_idx)
        n_skel_poly = len(s_idx)
        shifts = _build_child_to_parent_shifts(dim, deg, m_idx)

        pts = np.ascontiguousarray(nodes, dtype=np.float64)
        nrms = (
            None
            if normals is None
            else np.ascontiguousarray(normals, dtype=np.float64)
        )
        wts = np.ascontiguousarray(weights, dtype=np.float64)
        sqrt_w = (
            np.sqrt(np.maximum(wts, 1e-30))
            if config.use_weight_scaling
            else np.ones_like(wts)
        )
        inv_sqrt_w = 1.0 / sqrt_w

        pts_p = pts[tree.perm]
        nrms_p = None if nrms is None else nrms[tree.perm]
        wts_p = wts[tree.perm]
        sqrt_w_p = sqrt_w[tree.perm]
        inv_sqrt_w_p = inv_sqrt_w[tree.perm]

        # ------------------------------------------------------------------
        # Stage 1: Exact nested orthonormal bases & skeleton moments
        # ------------------------------------------------------------------
        t_basis0 = time.perf_counter()
        lev0_tree = tree.levels[0]
        n_leaves = lev0_tree.n_boxes
        h0_half = 0.5 * lev0_tree.box_extent

        leaf_q_list: list[np.ndarray] = []
        leaf_m_poly: list[
            np.ndarray
        ] = []  # Q_b^T (W_b^{1/2} V_b), shape (r_b, n_poly)
        leaf_ranks = np.zeros(n_leaves, dtype=np.int64)

        leaf_skel_coords_list: list[np.ndarray] = []
        leaf_mono_list: list[np.ndarray] = []
        leaf_mono_src_list: list[np.ndarray] = []
        leaf_dip_list: list[np.ndarray] = []
        leaf_skel_counts = np.zeros(n_leaves, dtype=np.int64)

        for b in range(n_leaves):
            s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
            xb = pts_p[s0:s1]
            swb = sqrt_w_p[s0:s1]
            wb = wts_p[s0:s1]
            xi_b = (xb - lev0_tree.centers[b][None, :]) / h0_half
            v_b = _eval_legendre_poly_basis(xi_b, m_idx, deg)
            wv_b = swb[:, None] * v_b
            q_b = _rank_revealing_orthonormal_basis(wv_b, tol=config.basis_tol)
            r_b = int(q_b.shape[1])
            leaf_q_list.append(q_b)
            leaf_ranks[b] = r_b
            leaf_m_poly.append(q_b.T @ wv_b)

            # Skeleton quadrature basis for List-2 far interactions
            if s_deg == deg:
                v_s = v_b
            else:
                v_s = _eval_legendre_poly_basis(xi_b, s_idx, s_deg)
            u_s = _rank_revealing_orthonormal_basis(v_s, tol=config.basis_tol)
            skel_idx, u_sub_inv = _select_qr_skeletons(u_s)
            interp_b = u_s @ u_sub_inv  # (n_b, s_b)
            s_b = int(skel_idx.size)
            leaf_skel_counts[b] = s_b
            leaf_skel_coords_list.append(xb[skel_idx])

            # Target-side monopole moment (Q_b^T W^{1/2} interp_b when weight-scaled,
            # or Q_b^T interp_b when unscaled) and source-side weighted monopole
            # moment (always carries quadrature weights W, and R_RCIP if supplied).
            q_w_tgt = (q_b.T * swb[None, :]) if config.use_weight_scaling else q_b.T
            mono_b = q_w_tgt @ interp_b  # (r_b, s_b)
            leaf_mono_list.append(mono_b)

            if r_rcip_leaf_blocks is not None:
                r_blk = r_rcip_leaf_blocks[b]
                p_unscaled = inv_sqrt_w_p[s0:s1, None] * q_b
                rp = r_blk @ p_unscaled  # (n_b, r_b)
                mono_src_b = (rp.T * wb[None, :]) @ interp_b
            elif config.use_weight_scaling:
                mono_src_b = mono_b.astype(dt, copy=False)
            else:
                mono_src_b = ((q_b.T * wb[None, :]) @ interp_b).astype(
                    dt, copy=False
                )
            leaf_mono_src_list.append(mono_src_b)

            dip_b = np.zeros((dim, r_b, s_b), dtype=dt)
            if nrms_p is not None:
                nb = nrms_p[s0:s1]
                if r_rcip_leaf_blocks is not None:
                    r_blk = r_rcip_leaf_blocks[b]
                    p_unscaled = inv_sqrt_w_p[s0:s1, None] * q_b
                    rp = r_blk @ p_unscaled  # (n_b, r_b)
                    for a in range(dim):
                        dip_b[a] = (rp.T * (wb * nb[:, a])[None, :]) @ interp_b
                else:
                    for a in range(dim):
                        q_wa = (
                            q_b.T * (swb * nb[:, a])[None, :]
                            if config.use_weight_scaling
                            else q_b.T * (wb * nb[:, a])[None, :]
                        )
                        dip_b[a] = q_wa @ interp_b
            leaf_dip_list.append(dip_b)

        # Pack level-0 padded skeleton & moment arrays
        r_pad_list: list[int] = [max(1, int(np.max(leaf_ranks)))]
        s_pad_list: list[int] = [max(1, int(np.max(leaf_skel_counts)))]
        ranks_list: list[np.ndarray] = [leaf_ranks]
        skel_counts_list: list[np.ndarray] = [leaf_skel_counts]

        skel_coords_0 = np.zeros((n_leaves, s_pad_list[0], dim), dtype=np.float64)
        mono_0 = np.zeros((n_leaves, r_pad_list[0], s_pad_list[0]), dtype=np.float64)
        mono_src_0 = np.zeros((n_leaves, r_pad_list[0], s_pad_list[0]), dtype=dt)
        dip_0 = np.zeros((n_leaves, dim, r_pad_list[0], s_pad_list[0]), dtype=dt)
        for b in range(n_leaves):
            rb = int(leaf_ranks[b])
            sb = int(leaf_skel_counts[b])
            skel_coords_0[b, :sb, :] = leaf_skel_coords_list[b]
            mono_0[b, :rb, :sb] = leaf_mono_list[b]
            mono_src_0[b, :rb, :sb] = leaf_mono_src_list[b]
            dip_0[b, :, :rb, :sb] = leaf_dip_list[b]

        skel_coords_levels: list[np.ndarray] = [skel_coords_0]
        mono_levels: list[np.ndarray] = [mono_0]
        mono_src_levels: list[np.ndarray] = [mono_src_0]
        dip_levels: list[np.ndarray] = [dip_0]
        transfer_levels: list[np.ndarray | None] = [None]
        cur_m_poly = leaf_m_poly

        # Propagate orthonormal bases & skeleton moments upward level-by-level
        for lev in range(1, tree.n_levels):
            t_lev = tree.levels[lev]
            c_lev = tree.levels[lev - 1]
            n_p = t_lev.n_boxes
            n_c = c_lev.n_boxes
            c_ptr = t_lev.children_ptr
            c_ids = t_lev.children_ids
            c_orth = c_lev.child_orthants
            assert c_ptr is not None and c_ids is not None and c_orth is not None

            c_ranks = ranks_list[lev - 1]
            r_pad_c = r_pad_list[lev - 1]
            h_p_half = 0.5 * t_lev.box_extent

            p_ranks = np.zeros(n_p, dtype=np.int64)
            p_skel_counts = np.zeros(n_p, dtype=np.int64)
            next_m_poly: list[np.ndarray] = []
            p_q_blocks: list[tuple[np.ndarray, np.ndarray]] = []
            p_skel_coords_l: list[np.ndarray] = []
            p_mono_l: list[np.ndarray] = []
            p_mono_src_l: list[np.ndarray] = []
            p_dip_l: list[np.ndarray] = []

            prev_sc = skel_coords_levels[lev - 1]
            prev_skc = skel_counts_list[lev - 1]
            prev_mono = mono_levels[lev - 1]
            prev_mono_src = mono_src_levels[lev - 1]
            prev_dip = dip_levels[lev - 1]

            for p in range(n_p):
                kids = c_ids[int(c_ptr[p]) : int(c_ptr[p + 1])]
                # Stack child shifted moment matrices M_c @ S_o
                blocks_h: list[np.ndarray] = []
                kid_offsets: list[tuple[int, int, int]] = []
                off = 0
                for c in kids:
                    rc = int(c_ranks[c])
                    orth_key = tuple(int(v) for v in c_orth[c])
                    blocks_h.append(cur_m_poly[c] @ shifts[orth_key])
                    kid_offsets.append((int(c), off, off + rc))
                    off += rc
                h_mat = np.vstack(blocks_h) if blocks_h else np.zeros((0, n_poly))
                q_p = _rank_revealing_orthonormal_basis(h_mat, tol=config.basis_tol)
                rp = int(q_p.shape[1])
                p_ranks[p] = rp
                next_m_poly.append(q_p.T @ h_mat)
                p_q_blocks.append((kids, q_p))

                # Select parent skeletons from union of children's skeletons
                kid_pts = [prev_sc[int(c), : int(prev_skc[c]), :] for c in kids]
                all_c_pts = np.vstack(kid_pts)
                xi_p = (all_c_pts - t_lev.centers[p][None, :]) / h_p_half
                v_ps = _eval_legendre_poly_basis(xi_p, s_idx, s_deg)
                u_ps = _rank_revealing_orthonormal_basis(
                    v_ps, tol=config.basis_tol, max_rank=n_skel_poly
                )
                sk_idx, u_ps_inv = _select_qr_skeletons(u_ps)
                j_all = u_ps @ u_ps_inv  # (sum s_c, s_p)
                sp = int(sk_idx.size)
                p_skel_counts[p] = sp
                p_skel_coords_l.append(all_c_pts[sk_idx])

                mono_p = np.zeros((rp, sp), dtype=np.float64)
                mono_src_p = np.zeros((rp, sp), dtype=dt)
                dip_p = np.zeros((dim, rp, sp), dtype=dt)
                s_off = 0
                for c, r0, r1 in kid_offsets:
                    sc = int(prev_skc[c])
                    rc = r1 - r0
                    q_pc = q_p[r0:r1, :]  # (rc, rp)
                    j_c = j_all[s_off : s_off + sc, :]  # (sc, sp)
                    mono_p += q_pc.T @ prev_mono[c, :rc, :sc] @ j_c
                    mono_src_p += q_pc.T @ prev_mono_src[c, :rc, :sc] @ j_c
                    for a in range(dim):
                        dip_p[a] += q_pc.T @ prev_dip[c, a, :rc, :sc] @ j_c
                    s_off += sc
                p_mono_l.append(mono_p)
                p_mono_src_l.append(mono_src_p)
                p_dip_l.append(dip_p)

            r_pad_p = max(1, int(np.max(p_ranks)))
            s_pad_p = max(1, int(np.max(p_skel_counts)))
            t_mat = np.zeros((n_c, r_pad_p, r_pad_c), dtype=np.float64)
            for p in range(n_p):
                kids, q_p = p_q_blocks[p]
                rp = int(p_ranks[p])
                off = 0
                for c in kids:
                    rc = int(c_ranks[c])
                    t_mat[int(c), :rp, :rc] = q_p[off : off + rc, :].T
                    off += rc

            sc_p = np.zeros((n_p, s_pad_p, dim), dtype=np.float64)
            mp_arr = np.zeros((n_p, r_pad_p, s_pad_p), dtype=np.float64)
            mps_arr = np.zeros((n_p, r_pad_p, s_pad_p), dtype=dt)
            dp_arr = np.zeros((n_p, dim, r_pad_p, s_pad_p), dtype=dt)
            for p in range(n_p):
                rp = int(p_ranks[p])
                sp = int(p_skel_counts[p])
                sc_p[p, :sp, :] = p_skel_coords_l[p]
                mp_arr[p, :rp, :sp] = p_mono_l[p]
                mps_arr[p, :rp, :sp] = p_mono_src_l[p]
                dp_arr[p, :, :rp, :sp] = p_dip_l[p]

            r_pad_list.append(r_pad_p)
            s_pad_list.append(s_pad_p)
            ranks_list.append(p_ranks)
            skel_counts_list.append(p_skel_counts)
            skel_coords_levels.append(sc_p)
            mono_levels.append(mp_arr)
            mono_src_levels.append(mps_arr)
            dip_levels.append(dp_arr)
            transfer_levels.append(t_mat)
            cur_m_poly = next_m_poly

        # Determine effective top level where total DOFs <= max_bottom_dofs
        # (respecting min_coarse_levels)
        n_eff_levels = tree.n_levels
        for lev in range(tree.n_levels):
            dofs_l = int(np.sum(ranks_list[lev]))
            if (
                dofs_l <= config.max_bottom_dofs
                and (lev + 1) >= config.min_coarse_levels
            ):
                n_eff_levels = lev + 1
                break

        # If we stopped early, recompute bottom level's List-2 to include all
        # non-List-1 pairs at n_eff_levels - 1
        eff_tree_levels = list(tree.levels[:n_eff_levels])
        if n_eff_levels < tree.n_levels:
            last = eff_tree_levels[-1]
            near_map: dict[int, set[int]] = {b: set() for b in range(last.n_boxes)}
            for ti, si in zip(last.list1_tgt, last.list1_src, strict=True):
                near_map[int(ti)].add(int(si))
            l2_t_all: list[int] = []
            l2_s_all: list[int] = []
            for b in range(last.n_boxes):
                nb_set = near_map[b]
                for nb in range(last.n_boxes):
                    if nb not in nb_set:
                        l2_t_all.append(b)
                        l2_s_all.append(nb)
            eff_tree_levels[-1] = BoxTreeLevel(
                level=last.level,
                tree_depth=last.tree_depth,
                box_extent=last.box_extent,
                grid_coords=last.grid_coords,
                centers=last.centers,
                parent_of=None,
                child_orthants=None,
                children_ptr=last.children_ptr,
                children_ids=last.children_ids,
                list1_tgt=last.list1_tgt,
                list1_src=last.list1_src,
                list2_tgt=np.asarray(l2_t_all, dtype=np.int64),
                list2_src=np.asarray(l2_s_all, dtype=np.int64),
            )
            tree = OccupiedBoxTree(
                dim=tree.dim,
                root_center=tree.root_center,
                root_extent=tree.root_extent,
                n_nodes=tree.n_nodes,
                leaf_depth=tree.leaf_depth,
                perm=tree.perm,
                inv_perm=tree.inv_perm,
                leaf_starts=tree.leaf_starts,
                leaf_ends=tree.leaf_ends,
                levels=tuple(eff_tree_levels),
            )

        basis_ms = (time.perf_counter() - t_basis0) * 1e3

        # ------------------------------------------------------------------
        # Stage 2: Exact Galerkin projection of Level-0 near blocks + D_box_0
        # ------------------------------------------------------------------
        t_near0 = time.perf_counter()
        list1_blocks_0, leaf_d0_blocks = leaf_near_builder(
            tree, leaf_q_list, sqrt_w_p, inv_sqrt_w_p, r_pad_list[0], dt
        )
        near_ms = (time.perf_counter() - t_near0) * 1e3

        # ------------------------------------------------------------------
        # Stage 3: List-2 M2L blocks + upward exact Galerkin near assembly
        # ------------------------------------------------------------------
        t_l2_0 = time.perf_counter()
        list1_blocks_levels: list[np.ndarray] = [list1_blocks_0]
        list2_blocks_levels: list[np.ndarray] = []

        # Helper for exact_galerkin mode when explicit matrix is supplied
        a_tilde_perm: np.ndarray | None = None
        if (
            exact_galerkin_matrix is not None
            and config.list2_mode == "exact_galerkin"
        ):
            a_p = exact_galerkin_matrix[np.ix_(tree.perm, tree.perm)].astype(
                dt, copy=False
            )
            if config.use_weight_scaling:
                a_tilde_perm = (sqrt_w_p[:, None] * a_p) * inv_sqrt_w_p[None, :]
            else:
                a_tilde_perm = a_p

        # Track composite fine-to-level basis for exact_galerkin List-2 if requested
        fine_to_lev_q: list[list[np.ndarray]] | None = None
        if a_tilde_perm is not None:
            fine_to_lev_q = [leaf_q_list]
            # Keep node index slices per box at each level
            box_node_idx: list[list[np.ndarray]] = [
                [
                    np.arange(int(tree.leaf_starts[b]), int(tree.leaf_ends[b]))
                    for b in range(n_leaves)
                ]
            ]

        for lev in range(n_eff_levels):
            t_lev = tree.levels[lev]
            if lev > 0:
                # Project child List-1 + child List-2 into parent List-1 blocks!
                c_lev = tree.levels[lev - 1]
                p_of = c_lev.parent_of
                assert p_of is not None
                t_mat = transfer_levels[lev]
                assert t_mat is not None
                r_p = r_pad_list[lev]

                # Map (parent_tgt, parent_src) -> index in t_lev.list1
                pair_to_idx: dict[tuple[int, int], int] = {
                    (int(ti), int(si)): idx
                    for idx, (ti, si) in enumerate(
                        zip(t_lev.list1_tgt, t_lev.list1_src, strict=True)
                    )
                }
                p_l1 = np.zeros((t_lev.n_list1_pairs, r_p, r_p), dtype=dt)

                for c_tgts, c_srcs, c_blks in (
                    (c_lev.list1_tgt, c_lev.list1_src, list1_blocks_levels[lev - 1]),
                    (c_lev.list2_tgt, c_lev.list2_src, list2_blocks_levels[lev - 1]),
                ):
                    if c_tgts.size == 0:
                        continue
                    pt = p_of[c_tgts]
                    ps = p_of[c_srcs]
                    # Batched Galerkin projection: T_ct @ B @ T_cs^T
                    proj = np.matmul(
                        np.matmul(t_mat[c_tgts], c_blks),
                        np.swapaxes(t_mat[c_srcs], -1, -2),
                    )
                    for k_p in range(c_tgts.size):
                        pidx = pair_to_idx[(int(pt[k_p]), int(ps[k_p]))]
                        p_l1[pidx] += proj[k_p]
                list1_blocks_levels.append(p_l1)

                if fine_to_lev_q is not None:
                    prev_q = fine_to_lev_q[lev - 1]
                    prev_idx = box_node_idx[lev - 1]
                    c_ptr = t_lev.children_ptr
                    c_ids = t_lev.children_ids
                    assert c_ptr is not None and c_ids is not None
                    cur_q_list: list[np.ndarray] = []
                    cur_idx_list: list[np.ndarray] = []
                    for p in range(t_lev.n_boxes):
                        kids = c_ids[int(c_ptr[p]) : int(c_ptr[p + 1])]
                        rp = int(ranks_list[lev][p])
                        idx_cat = np.concatenate([prev_idx[int(c)] for c in kids])
                        q_pieces = [
                            prev_q[int(c)]
                            @ t_mat[
                                int(c), :rp, : int(ranks_list[lev - 1][int(c)])
                            ].T
                            for c in kids
                        ]
                        cur_idx_list.append(idx_cat)
                        cur_q_list.append(np.vstack(q_pieces))
                    fine_to_lev_q.append(cur_q_list)
                    box_node_idx.append(cur_idx_list)

            # Build List-2 blocks at this level
            if a_tilde_perm is not None and fine_to_lev_q is not None:
                r_cur = r_pad_list[lev]
                l2_blks = np.zeros((t_lev.n_list2_pairs, r_cur, r_cur), dtype=dt)
                cur_q = fine_to_lev_q[lev]
                cur_idx = box_node_idx[lev]
                for k_p in range(t_lev.n_list2_pairs):
                    bt = int(t_lev.list2_tgt[k_p])
                    bs = int(t_lev.list2_src[k_p])
                    qt = cur_q[bt]
                    qs = cur_q[bs]
                    rt = qt.shape[1]
                    rs = qs.shape[1]
                    sub = a_tilde_perm[np.ix_(cur_idx[bt], cur_idx[bs])]
                    l2_blks[k_p, :rt, :rs] = qt.T @ sub @ qs
                list2_blocks_levels.append(l2_blks)
            else:
                l2_blks = _eval_list2_blocks_batched(
                    skel_coords_levels[lev],
                    mono_levels[lev],
                    mono_src_levels[lev],
                    dip_levels[lev],
                    t_lev.list2_tgt,
                    t_lev.list2_src,
                    spec,
                    complex(beta),
                    complex(gamma),
                    dt,
                )
                list2_blocks_levels.append(l2_blks)

        list2_ms = (time.perf_counter() - t_l2_0) * 1e3

        # ------------------------------------------------------------------
        # Stage 4: Local per-box diagonal smoothers (leaf + coarse levels)
        # ------------------------------------------------------------------
        t_sm0 = time.perf_counter()
        leaf_d0_inv = [_safe_invert_small_block(blk) for blk in leaf_d0_blocks]

        ortho_levels: list[OrthonormalBoxLevel] = []
        for lev in range(n_eff_levels):
            t_lev = tree.levels[lev]
            n_b = t_lev.n_boxes
            r_p = r_pad_list[lev]
            ranks = ranks_list[lev]
            ends = np.cumsum(ranks, dtype=np.int64)
            starts = ends - ranks
            l1_blks = list1_blocks_levels[lev]
            d_inv = np.zeros((n_b, r_p, r_p), dtype=dt)
            for k_p in range(t_lev.n_list1_pairs):
                bt = int(t_lev.list1_tgt[k_p])
                bs = int(t_lev.list1_src[k_p])
                if bt == bs:
                    rb = int(ranks[bt])
                    if rb > 0:
                        d_inv[bt, :rb, :rb] = _safe_invert_small_block(
                            l1_blks[k_p, :rb, :rb]
                        )

            l1_bsr = _build_bsr_from_box_pairs(
                l1_blks, t_lev.list1_tgt, t_lev.list1_src, n_b, n_b, r_p, r_p
            )
            l2_bsr = _build_bsr_from_box_pairs(
                list2_blocks_levels[lev],
                t_lev.list2_tgt,
                t_lev.list2_src,
                n_b,
                n_b,
                r_p,
                r_p,
            )
            r_bsr: sps.bsr_matrix | None = None
            p_bsr: sps.bsr_matrix | None = None
            if lev > 0:
                t_mat = transfer_levels[lev]
                assert t_mat is not None
                c_lev_t = tree.levels[lev - 1]
                p_of_c = c_lev_t.parent_of
                assert p_of_c is not None
                n_c = c_lev_t.n_boxes
                r_c = r_pad_list[lev - 1]
                c_idx = np.arange(n_c, dtype=np.int64)
                r_bsr = _build_bsr_from_box_pairs(
                    t_mat, p_of_c, c_idx, n_b, n_c, r_p, r_c
                )
                p_bsr = _build_bsr_from_box_pairs(
                    np.swapaxes(t_mat, -1, -2), c_idx, p_of_c, n_c, n_b, r_c, r_p
                )

            ortho_levels.append(
                OrthonormalBoxLevel(
                    level=lev,
                    n_boxes=n_b,
                    r_pad=r_p,
                    ranks=ranks,
                    dof_starts=starts,
                    dof_ends=ends,
                    total_dofs=int(ends[-1]) if n_b > 0 else 0,
                    transfer_to_parent=transfer_levels[lev],
                    s_pad=s_pad_list[lev],
                    skel_counts=skel_counts_list[lev],
                    skel_coords=skel_coords_levels[lev],
                    monopole_m=mono_levels[lev],
                    dipole_m=dip_levels[lev],
                    list1_tgt=t_lev.list1_tgt,
                    list1_src=t_lev.list1_src,
                    list1_blocks=l1_blks,
                    list2_tgt=t_lev.list2_tgt,
                    list2_src=t_lev.list2_src,
                    list2_blocks=list2_blocks_levels[lev],
                    list1_bsr=l1_bsr,
                    list2_bsr=l2_bsr,
                    restrict_bsr=r_bsr,
                    prolong_bsr=p_bsr,
                    diag_box_inv=d_inv,
                )
            )
        smoother_ms = (time.perf_counter() - t_sm0) * 1e3

        # ------------------------------------------------------------------
        # Stage 5: Dense LU at coarsest bottom level
        # ------------------------------------------------------------------
        t_lu0 = time.perf_counter()
        bot = ortho_levels[-1]
        n_bot = bot.total_dofs
        a_bot = np.zeros((n_bot, n_bot), dtype=dt)
        box_idx_list: list[int] = []
        mode_idx_list: list[int] = []
        for b in range(bot.n_boxes):
            for m in range(int(bot.ranks[b])):
                box_idx_list.append(b)
                mode_idx_list.append(m)
        bot_box_idx = np.asarray(box_idx_list, dtype=np.int64)
        bot_mode_idx = np.asarray(mode_idx_list, dtype=np.int64)

        for tgts, srcs, blks in (
            (bot.list1_tgt, bot.list1_src, bot.list1_blocks),
            (bot.list2_tgt, bot.list2_src, bot.list2_blocks),
        ):
            for k_p in range(tgts.size):
                bt = int(tgts[k_p])
                bs = int(srcs[k_p])
                rt = int(bot.ranks[bt])
                rs = int(bot.ranks[bs])
                i0, i1 = int(bot.dof_starts[bt]), int(bot.dof_ends[bt])
                j0, j1 = int(bot.dof_starts[bs]), int(bot.dof_ends[bs])
                a_bot[i0:i1, j0:j1] += blks[k_p, :rt, :rs]

        bot_lu = sla.lu_factor(a_bot, overwrite_a=True, check_finite=False)
        bottom_lu_ms = (time.perf_counter() - t_lu0) * 1e3

        total_setup_ms = t_tree_ms + (time.perf_counter() - t_all0) * 1e3

        # Compute storage in MB
        storage_bytes = (
            sum(
                lv.list1_blocks.nbytes
                + lv.list2_blocks.nbytes
                + lv.diag_box_inv.nbytes
                + (
                    0
                    if lv.transfer_to_parent is None
                    else lv.transfer_to_parent.nbytes
                )
                for lv in ortho_levels
            )
            + sum(blk.nbytes for blk in leaf_d0_inv)
            + a_bot.nbytes
        )

        dummy_stats = OctreeMultigridStats(
            n_fine_dofs=int(pts.shape[0]),
            n_coarse_levels=len(ortho_levels),
            level_n_boxes=tuple(lv.n_boxes for lv in ortho_levels),
            level_n_dofs=tuple(lv.total_dofs for lv in ortho_levels),
            level_n_list1_pairs=tuple(int(lv.list1_tgt.size) for lv in ortho_levels),
            level_n_list2_pairs=tuple(int(lv.list2_tgt.size) for lv in ortho_levels),
            bottom_dofs=n_bot,
            dof_reduction_ratio=float(pts.shape[0]) / max(float(n_bot), 1.0),
            tree_setup_ms=float(t_tree_ms),
            basis_setup_ms=float(basis_ms),
            near_project_ms=float(near_ms),
            list2_setup_ms=float(list2_ms),
            bottom_lu_ms=float(bottom_lu_ms),
            smoother_setup_ms=float(smoother_ms),
            total_setup_ms=float(total_setup_ms),
            orthonormality_max_err=0.0,
            galerkin_nesting_err=0.0,
            coarse_storage_mb=float(storage_bytes) / (1024.0 * 1024.0),
        )

        obj = cls(
            nodes=pts,
            normals=nrms,
            weights=wts,
            spec=spec,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            config=config,
            tree=tree,
            leaf_q_list=leaf_q_list,
            leaf_d0_inv=leaf_d0_inv,
            levels=ortho_levels,
            bottom_lu=bot_lu,
            bottom_active_map=(bot_box_idx, bot_mode_idx),
            stats=dummy_stats,
            is_complex=is_complex,
            fine_matvec=fine_matvec,
        )
        ortho_err = obj.verify_orthonormality()
        nest_err = obj.verify_galerkin_nesting()
        obj.stats = OctreeMultigridStats(
            **{
                **dummy_stats.__dict__,
                "orthonormality_max_err": float(ortho_err),
                "galerkin_nesting_err": float(nest_err),
            }
        )
        return obj

    # ---- Mesh-Generic Factory Methods ----

    @classmethod
    def from_compressed_bbq(
        cls,
        *,
        alpha: complex | float = -0.5,
        op_dl: CompressedBBQOperator | None = None,
        beta: complex | float = 1.0,
        op_sl: CompressedBBQOperator | None = None,
        gamma: complex | float = 0.0,
        config: OctreeMultigridConfig | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` from a compressed BBQ operator.

        Requires zero coarse surface remeshing: operates solely on the fine
        quadrature nodes, normals, weights, and local near-field blocks of
        :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator`.
        """
        ref_op = op_dl if op_dl is not None else op_sl
        if ref_op is None:
            raise ValueError("At least one of op_dl or op_sl must be provided")
        if ref_op.config.windowed_dmk:
            raise ValueError(
                "OctreeBIEMultigrid requires direct-G_full mode (windowed_dmk=False)"
            )
        if ref_op.spec.is_stokeslet:
            raise ValueError(
                "OctreeBIEMultigrid supports scalar kernels (laplace, yukawa, "
                "helmholtz, anisotropic_diffusion) only"
            )

        cfg = OctreeMultigridConfig() if config is None else config
        surf = ref_op.surface
        spec = MultigridKernelSpec(
            family=ref_op.spec.family,  # type: ignore[arg-type]
            dim=3,
            param=float(ref_op.spec.param),
        )
        alpha_c = complex(alpha)
        beta_c = complex(beta) if op_dl is not None else 0.0j
        gamma_c = complex(gamma) if op_sl is not None else 0.0j
        is_cplx = bool(
            spec.is_complex
            or alpha_c.imag != 0.0
            or beta_c.imag != 0.0
            or gamma_c.imag != 0.0
        )

        # Estimate box cap from max_bottom_dofs
        m_poly = len(_total_degree_multi_indices(3, cfg.poly_degree))
        est_r = max(
            3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2)
        )
        max_bot_boxes = max(4, cfg.max_bottom_dofs // est_r)

        t_tr0 = time.perf_counter()
        tree = build_occupied_box_tree(
            surf.nodes,
            spec,
            max_leaf_nodes=cfg.max_leaf_nodes,
            max_bottom_boxes=max_bot_boxes,
            max_tree_depth=cfg.max_tree_depth,
            leaf_depth=cfg.leaf_depth,
            min_coarse_levels=cfg.min_coarse_levels,
        )
        t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

        ops_with_coeff: list[tuple[CompressedBBQOperator, complex]] = []
        if op_dl is not None and abs(beta_c) > 0.0:
            ops_with_coeff.append((op_dl, beta_c))
        if op_sl is not None and abs(gamma_c) > 0.0:
            ops_with_coeff.append((op_sl, gamma_c))

        # Group ALL near blocks by (target_patch, source_patch) per operator
        # so multi-strip split pairs (seam_strip_split=True) accumulate cleanly.
        near_maps: list[dict[tuple[int, int], list[CompressedBlock]]] = []
        for op_cur, _ in ops_with_coeff:
            grouped: dict[tuple[int, int], list[CompressedBlock]] = {}
            for blk in op_cur.near_blocks:
                if blk.rank > 0:
                    grouped.setdefault(
                        (int(blk.target_patch), int(blk.source_patch)), []
                    ).append(blk)
            near_maps.append(grouped)

        n_b = surf.n_b
        nodes_all = surf.nodes
        nrms_all = surf.normals
        wts_all = surf.quad_weights

        def _build_leaf_near(
            tr: OccupiedBoxTree,
            q_list: list[np.ndarray],
            sw_p: np.ndarray,
            isw_p: np.ndarray,
            r_pad: int,
            dt_use: np.dtype[Any],
        ) -> tuple[np.ndarray, list[np.ndarray]]:
            lev0 = tr.levels[0]
            n_leaves = lev0.n_boxes
            a_val: Any = (
                alpha_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(alpha_c.real)
            )
            b_val: Any = (
                beta_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(beta_c.real)
            )
            g_val: Any = (
                gamma_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(gamma_c.real)
            )

            # Group each leaf box's nodes by fine patch id
            box_patch_groups: list[
                list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]
            ] = []
            for b in range(n_leaves):
                s0, s1 = int(tr.leaf_starts[b]), int(tr.leaf_ends[b])
                orig_idx = tr.perm[s0:s1]
                p_ids = orig_idx // n_b
                loc_ids = orig_idx - p_ids * n_b
                uniq_p = np.unique(p_ids)
                groups: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
                for p in uniq_p:
                    mask = p_ids == p
                    b_pos = np.nonzero(mask)[0]
                    groups.append((int(p), b_pos, loc_ids[mask], orig_idx[mask]))
                box_patch_groups.append(groups)

            # Cache materialized full patch blocks once per (op_idx, pt, ps)
            blk_cache: dict[tuple[int, int, int], np.ndarray] = {}

            def _get_cached_near(
                op_idx: int, blks: Sequence[CompressedBlock], pt: int, ps: int
            ) -> np.ndarray:
                key = (op_idx, pt, ps)
                arr = blk_cache.get(key)
                if arr is None:
                    full = np.zeros((n_b, n_b), dtype=dt_use)
                    for blk in blks:
                        if blk.is_dense_active or blk.v_factor is None:
                            full[np.ix_(blk.row_idx, blk.col_idx)] += (
                                blk.u_factor.astype(dt_use, copy=False)
                            )
                        else:
                            v = blk.v_factor.astype(dt_use, copy=False)
                            if (
                                blk.skel_rows is not None
                                and blk.rest_rows is not None
                            ):
                                full[np.ix_(blk.skel_rows, blk.col_idx)] += v
                                if len(blk.rest_rows) > 0:
                                    full[np.ix_(blk.rest_rows, blk.col_idx)] += (
                                        blk.u_factor.astype(dt_use, copy=False) @ v
                                    )
                            else:
                                full[np.ix_(blk.row_idx, blk.col_idx)] += (
                                    blk.u_factor.astype(dt_use, copy=False) @ v
                                )
                    blk_cache[key] = full
                    arr = full
                return arr

            l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
            d0_list: list[np.ndarray] = [
                np.zeros(
                    (
                        int(tr.leaf_ends[b] - tr.leaf_starts[b]),
                        int(tr.leaf_ends[b] - tr.leaf_starts[b]),
                    ),
                    dtype=dt_use,
                )
                for b in range(n_leaves)
            ]

            for k_p in range(lev0.n_list1_pairs):
                bt = int(lev0.list1_tgt[k_p])
                bs = int(lev0.list1_src[k_p])
                s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
                s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
                orig_t = tr.perm[s0_t:s1_t]
                orig_s = tr.perm[s0_s:s1_s]

                # Check if any patch pair inside (bt, bs) needs smooth far-field eval
                grp_t = box_patch_groups[bt]
                grp_s = box_patch_groups[bs]
                has_smooth = False
                for pt, _, _, _ in grp_t:
                    for ps, _, _, _ in grp_s:
                        if pt != ps and all((pt, ps) not in nm for nm in near_maps):
                            has_smooth = True
                            break
                    if has_smooth:
                        break

                if has_smooth:
                    mat = np.zeros((orig_t.size, orig_s.size), dtype=dt_use)
                    if abs(beta_c) > 0.0:
                        mat += b_val * (
                            eval_multigrid_dl_kernel(
                                nodes_all[orig_t],
                                nodes_all[orig_s],
                                nrms_all[orig_s],
                                spec,
                            )
                            * wts_all[orig_s][None, :]
                        )
                    if abs(gamma_c) > 0.0:
                        mat += g_val * (
                            eval_multigrid_sl_kernel(
                                nodes_all[orig_t], nodes_all[orig_s], spec
                            )
                            * wts_all[orig_s][None, :]
                        )
                else:
                    mat = np.zeros((orig_t.size, orig_s.size), dtype=dt_use)

                # Overwrite exact self-patch and compressed near-patch blocks
                for pt, bt_pos, pt_loc, _ in grp_t:
                    for ps, bs_pos, ps_loc, _ in grp_s:
                        if pt == ps:
                            sub = np.zeros((bt_pos.size, bs_pos.size), dtype=dt_use)
                            for op_cur, coeff in ops_with_coeff:
                                c_v: Any = (
                                    coeff
                                    if np.issubdtype(dt_use, np.complexfloating)
                                    else float(coeff.real)
                                )
                                sub += c_v * op_cur.self_blocks[pt][
                                    np.ix_(pt_loc, ps_loc)
                                ].astype(dt_use, copy=False)
                            mat[np.ix_(bt_pos, bs_pos)] = sub
                        else:
                            is_near = False
                            sub = np.zeros((bt_pos.size, bs_pos.size), dtype=dt_use)
                            for op_idx, ((_, coeff), nmap) in enumerate(
                                zip(ops_with_coeff, near_maps, strict=True)
                            ):
                                blks_pair = nmap.get((pt, ps))
                                if blks_pair:
                                    is_near = True
                                    c_v = (
                                        coeff
                                        if np.issubdtype(dt_use, np.complexfloating)
                                        else float(coeff.real)
                                    )
                                    full_b = _get_cached_near(
                                        op_idx, blks_pair, pt, ps
                                    )
                                    sub += c_v * full_b[np.ix_(pt_loc, ps_loc)]
                            if is_near:
                                mat[np.ix_(bt_pos, bs_pos)] = sub

                if bt == bs:
                    np.fill_diagonal(mat, mat.diagonal() + a_val)

                # Similarity scale W_t^{1/2} @ mat @ W_s^{-1/2}
                if cfg.use_weight_scaling:
                    mat_s = (sw_p[s0_t:s1_t, None] * mat) * isw_p[None, s0_s:s1_s]
                else:
                    mat_s = mat
                if bt == bs:
                    d0_list[bt] = mat_s
                qt = q_list[bt]
                qs = q_list[bs]
                rt = qt.shape[1]
                rs = qs.shape[1]
                l1_out[k_p, :rt, :rs] = qt.T @ mat_s @ qs

            return l1_out, d0_list

        return cls._assemble_from_leaf_near_blocks(
            nodes=nodes_all,
            normals=nrms_all,
            weights=wts_all,
            spec=spec,
            alpha=alpha_c,
            beta=beta_c,
            gamma=gamma_c,
            config=cfg,
            tree=tree,
            t_tree_ms=t_tree_ms,
            leaf_near_builder=_build_leaf_near,
            is_complex=is_cplx,
            fine_matvec=fine_matvec,
        )

    @classmethod
    def from_element_operator(
        cls,
        *,
        nodes: np.ndarray,
        normals: np.ndarray,
        weights: np.ndarray,
        spec: MultigridKernelSpec,
        alpha: complex | float,
        beta: complex | float,
        gamma: complex | float,
        element_offsets: np.ndarray,
        self_blocks: Sequence[np.ndarray],
        near_blocks: dict[tuple[int, int], np.ndarray],
        config: OctreeMultigridConfig | None = None,
        fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
        delta_near_bsr: sps.bsr_matrix | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` from any element-based BIE operator.

        Works identically for unstructured triangular meshes, anisotropic
        quad-patch operators, or arbitrary element discretizations without any
        surface remeshing.
        """
        cfg = OctreeMultigridConfig() if config is None else config
        alpha_c = complex(alpha)
        beta_c = complex(beta)
        gamma_c = complex(gamma)
        is_cplx = bool(
            spec.is_complex
            or alpha_c.imag != 0.0
            or beta_c.imag != 0.0
            or gamma_c.imag != 0.0
        )
        pts = np.ascontiguousarray(nodes, dtype=np.float64)
        nrms = np.ascontiguousarray(normals, dtype=np.float64)
        wts = np.ascontiguousarray(weights, dtype=np.float64)
        elem_off = np.asarray(element_offsets, dtype=np.int64)
        n_elems = int(elem_off.size - 1)
        node_elem = np.empty(pts.shape[0], dtype=np.int64)
        node_loc = np.empty(pts.shape[0], dtype=np.int64)
        for e in range(n_elems):
            e0, e1 = int(elem_off[e]), int(elem_off[e + 1])
            node_elem[e0:e1] = e
            node_loc[e0:e1] = np.arange(e1 - e0, dtype=np.int64)

        m_poly = len(_total_degree_multi_indices(spec.dim, cfg.poly_degree))
        est_r = max(
            3, min(m_poly, (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2)
        )
        max_bot_boxes = max(4, cfg.max_bottom_dofs // est_r)

        t_tr0 = time.perf_counter()
        tree = build_occupied_box_tree(
            pts,
            spec,
            max_leaf_nodes=cfg.max_leaf_nodes,
            max_bottom_boxes=max_bot_boxes,
            max_tree_depth=cfg.max_tree_depth,
            leaf_depth=cfg.leaf_depth,
            min_coarse_levels=cfg.min_coarse_levels,
        )
        t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

        def _build_leaf_near(
            tr: OccupiedBoxTree,
            q_list: list[np.ndarray],
            sw_p: np.ndarray,
            isw_p: np.ndarray,
            r_pad: int,
            dt_use: np.dtype[Any],
        ) -> tuple[np.ndarray, list[np.ndarray]]:
            lev0 = tr.levels[0]
            n_leaves = lev0.n_boxes
            a_val: Any = (
                alpha_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(alpha_c.real)
            )
            b_val: Any = (
                beta_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(beta_c.real)
            )
            g_val: Any = (
                gamma_c
                if np.issubdtype(dt_use, np.complexfloating)
                else float(gamma_c.real)
            )

            delta_perm_csr: sps.csr_matrix | None = None
            box_groups: list[
                list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]
            ] = []
            if delta_near_bsr is not None:
                d_csr = delta_near_bsr.tocsr()
                delta_perm_csr = d_csr[tr.perm][:, tr.perm].tocsr()
            else:
                for b in range(n_leaves):
                    s0, s1 = int(tr.leaf_starts[b]), int(tr.leaf_ends[b])
                    orig_idx = tr.perm[s0:s1]
                    e_ids = node_elem[orig_idx]
                    l_ids = node_loc[orig_idx]
                    uniq_e = np.unique(e_ids)
                    grp: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
                    for e in uniq_e:
                        mask = e_ids == e
                        grp.append(
                            (
                                int(e),
                                np.nonzero(mask)[0],
                                l_ids[mask],
                                orig_idx[mask],
                            )
                        )
                    box_groups.append(grp)

            l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
            d0_list: list[np.ndarray] = [
                np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)
            ]

            for k_p in range(lev0.n_list1_pairs):
                bt = int(lev0.list1_tgt[k_p])
                bs = int(lev0.list1_src[k_p])
                s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
                s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
                orig_t = tr.perm[s0_t:s1_t]
                orig_s = tr.perm[s0_s:s1_s]

                # Vectorized smooth baseline for the entire leaf-box pair
                mat = np.zeros((orig_t.size, orig_s.size), dtype=dt_use)
                if abs(beta_c) > 0.0:
                    mat += b_val * (
                        eval_multigrid_dl_kernel(
                            pts[orig_t], pts[orig_s], nrms[orig_s], spec
                        )
                        * wts[orig_s][None, :]
                    )
                if abs(gamma_c) > 0.0:
                    mat += g_val * (
                        eval_multigrid_sl_kernel(pts[orig_t], pts[orig_s], spec)
                        * wts[orig_s][None, :]
                    )

                if delta_perm_csr is not None:
                    mat += (
                        delta_perm_csr[s0_t:s1_t, s0_s:s1_s]
                        .toarray()
                        .astype(dt_use, copy=False)
                    )
                else:
                    # Overwrite exact self-element & touching-element blocks
                    for et, bt_pos, et_loc, _ in box_groups[bt]:
                        for es, bs_pos, es_loc, _ in box_groups[bs]:
                            if et == es:
                                mat[np.ix_(bt_pos, bs_pos)] = self_blocks[et][
                                    np.ix_(et_loc, es_loc)
                                ].astype(dt_use, copy=False)
                            else:
                                nb = near_blocks.get((et, es))
                                if nb is not None:
                                    mat[np.ix_(bt_pos, bs_pos)] = nb[
                                        np.ix_(et_loc, es_loc)
                                    ].astype(dt_use, copy=False)

                if bt == bs:
                    np.fill_diagonal(mat, mat.diagonal() + a_val)

                if cfg.use_weight_scaling:
                    mat_s = (sw_p[s0_t:s1_t, None] * mat) * isw_p[None, s0_s:s1_s]
                else:
                    mat_s = mat
                if bt == bs:
                    d0_list[bt] = mat_s
                qt = q_list[bt]
                qs = q_list[bs]
                l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ mat_s @ qs

            return l1_out, d0_list

        return cls._assemble_from_leaf_near_blocks(
            nodes=pts,
            normals=nrms,
            weights=wts,
            spec=spec,
            alpha=alpha_c,
            beta=beta_c,
            gamma=gamma_c,
            config=cfg,
            tree=tree,
            t_tree_ms=t_tree_ms,
            leaf_near_builder=_build_leaf_near,
            is_complex=is_cplx,
            fine_matvec=fine_matvec,
        )

    @classmethod
    def from_matrix(
        cls,
        matrix: np.ndarray,
        *,
        nodes: np.ndarray,
        normals: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        spec: MultigridKernelSpec | None = None,
        alpha: complex | float = 1.0,
        beta: complex | float = 1.0,
        gamma: complex | float = 0.0,
        config: OctreeMultigridConfig | None = None,
        r_rcip_blocks: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> OctreeBIEMultigrid:
        """Build :class:`OctreeBIEMultigrid` from an explicit BIE matrix.

        Supports both uncompressed graded BIE matrices and RCIP-compressed
        operators :math:`I + K_{\\circ} R_{\\mathrm{RCIP}}` in 2D and 3D.
        """
        mat = np.asarray(matrix)
        pts = np.ascontiguousarray(nodes, dtype=np.float64)
        n = int(pts.shape[0])
        if mat.shape != (n, n):
            raise ValueError(f"matrix shape {mat.shape} != ({n}, {n})")
        dim: Literal[2, 3] = 2 if pts.shape[1] == 2 else 3
        k_spec = (
            MultigridKernelSpec(family="laplace", dim=dim, param=0.0)
            if spec is None
            else spec
        )
        wts = (
            np.ones(n, dtype=np.float64)
            if weights is None
            else np.ascontiguousarray(weights, dtype=np.float64)
        )
        cfg = OctreeMultigridConfig() if config is None else config
        is_cplx = bool(np.iscomplexobj(mat) or k_spec.is_complex)

        m_poly = len(_total_degree_multi_indices(dim, cfg.poly_degree))
        est_r = max(
            2,
            min(
                m_poly,
                cfg.poly_degree + 1
                if dim == 2
                else (cfg.poly_degree + 1) * (cfg.poly_degree + 2) // 2,
            ),
        )
        max_bot_boxes = max(4, cfg.max_bottom_dofs // est_r)

        t_tr0 = time.perf_counter()
        tree = build_occupied_box_tree(
            pts,
            k_spec,
            max_leaf_nodes=cfg.max_leaf_nodes,
            max_bottom_boxes=max_bot_boxes,
            max_tree_depth=cfg.max_tree_depth,
            leaf_depth=cfg.leaf_depth,
            min_coarse_levels=cfg.min_coarse_levels,
        )
        t_tree_ms = (time.perf_counter() - t_tr0) * 1e3

        # Map optional RCIP block-diagonal operator into leaf-box slices if provided.
        # If any RCIP block spans multiple leaf boxes, preserve cross-leaf couplings
        # exactly via exact_galerkin List-2 projection of `mat`.
        r_leaf_blocks: list[np.ndarray] | None = None
        rcip_crosses_leaves = False
        if r_rcip_blocks is not None:
            node_to_leaf = np.empty(n, dtype=np.int64)
            for b in range(tree.levels[0].n_boxes):
                s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                node_to_leaf[tree.perm[s0:s1]] = b
            for idx_arr, _ in r_rcip_blocks:
                if np.unique(node_to_leaf[idx_arr]).size > 1:
                    rcip_crosses_leaves = True
                    break
            if not rcip_crosses_leaves:
                dt_r = np.complex128 if is_cplx else np.float64
                r_full = np.eye(n, dtype=dt_r)
                for idx_arr, blk_r in r_rcip_blocks:
                    r_full[np.ix_(idx_arr, idx_arr)] = blk_r
                r_leaf_blocks = []
                for b in range(tree.levels[0].n_boxes):
                    s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
                    idx_b = tree.perm[s0:s1]
                    r_leaf_blocks.append(r_full[np.ix_(idx_b, idx_b)])

        use_exact_l2 = cfg.list2_mode == "exact_galerkin" or rcip_crosses_leaves

        def _build_leaf_near(
            tr: OccupiedBoxTree,
            q_list: list[np.ndarray],
            sw_p: np.ndarray,
            isw_p: np.ndarray,
            r_pad: int,
            dt_use: np.dtype[Any],
        ) -> tuple[np.ndarray, list[np.ndarray]]:
            lev0 = tr.levels[0]
            n_leaves = lev0.n_boxes
            l1_out = np.zeros((lev0.n_list1_pairs, r_pad, r_pad), dtype=dt_use)
            d0_list: list[np.ndarray] = [
                np.zeros((0, 0), dtype=dt_use) for _ in range(n_leaves)
            ]
            for k_p in range(lev0.n_list1_pairs):
                bt = int(lev0.list1_tgt[k_p])
                bs = int(lev0.list1_src[k_p])
                s0_t, s1_t = int(tr.leaf_starts[bt]), int(tr.leaf_ends[bt])
                s0_s, s1_s = int(tr.leaf_starts[bs]), int(tr.leaf_ends[bs])
                idx_t = tr.perm[s0_t:s1_t]
                idx_s = tr.perm[s0_s:s1_s]
                sub = mat[np.ix_(idx_t, idx_s)].astype(dt_use, copy=False)
                if cfg.use_weight_scaling:
                    sub_s = (sw_p[s0_t:s1_t, None] * sub) * isw_p[None, s0_s:s1_s]
                else:
                    sub_s = sub
                if bt == bs:
                    d0_list[bt] = sub_s
                qt = q_list[bt]
                qs = q_list[bs]
                l1_out[k_p, : qt.shape[1], : qs.shape[1]] = qt.T @ sub_s @ qs
            return l1_out, d0_list

        return cls._assemble_from_leaf_near_blocks(
            nodes=pts,
            normals=normals,
            weights=wts,
            spec=k_spec,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            config=cfg,
            tree=tree,
            t_tree_ms=t_tree_ms,
            leaf_near_builder=_build_leaf_near,
            is_complex=is_cplx,
            r_rcip_leaf_blocks=r_leaf_blocks,
            exact_galerkin_matrix=mat if use_exact_l2 else None,
            fine_matvec=lambda v: mat @ v,
        )


# ---------------------------------------------------------------------------
# 5. Unified Right-Preconditioned GMRES Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OctreeMGResult:
    """Result and timing breakdown from :func:`solve_bie_gmres_mg`."""

    converged: bool
    n_iterations: int
    final_rel_residual: float
    precond_setup_ms: float
    gmres_solve_ms: float
    total_ms: float
    precond_apply_ms: float
    n_matvecs: int
    residual_history: tuple[float, ...]
    solution: np.ndarray


def solve_bie_gmres_mg(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    preconditioner: Any | None = None,
    tol: float = 1e-10,
    restart: int = 50,
    maxiter: int = 200,
) -> OctreeMGResult:
    """Solve any linear BIE system via right-preconditioned GMRES.

    Monitors the true unpreconditioned relative residual
    :math:`\\|b - A x\\|_2 / \\|b\\|_2` identically for unpreconditioned and
    preconditioned solves.
    """
    b_raw = np.asarray(rhs).ravel()
    n = int(b_raw.size)
    op_owner = getattr(matvec, "__self__", None)
    is_cplx = bool(
        np.iscomplexobj(b_raw)
        or getattr(op_owner, "is_complex", False)
        or (
            preconditioner is not None
            and getattr(preconditioner, "is_complex", False)
        )
    )
    if not is_cplx and op_owner is None and n > 0:
        # Probe operator output dtype on a zero vector when matvec is a raw callable
        probe = np.asarray(matvec(np.zeros(n, dtype=np.float64)))
        is_cplx = bool(np.iscomplexobj(probe))
    dt = np.dtype(np.complex128 if is_cplx else np.float64)
    b = np.ascontiguousarray(b_raw, dtype=dt)
    b_norm = max(float(np.linalg.norm(b)), 1e-30)

    if preconditioner is not None and hasattr(preconditioner, "reset_timers"):
        preconditioner.reset_timers()

    n_mv = [0]

    def _mv(v: np.ndarray) -> np.ndarray:
        n_mv[0] += 1
        if preconditioner is not None:
            res = np.asarray(matvec(preconditioner.apply(v)))
        else:
            res = np.asarray(matvec(v))
        if np.iscomplexobj(res) and not is_cplx:
            raise TypeError(
                "Operator returned complex output during a real-valued GMRES solve"
            )
        return res.astype(dt, copy=False)

    linop_cls: Any = LinearOperator
    linop = linop_cls((n, n), matvec=_mv, dtype=dt)
    history: list[float] = []

    def _cb(pr_norm: float) -> None:
        history.append(float(pr_norm))

    t0 = time.perf_counter()
    y_sol, info = gmres(
        linop,
        b,
        rtol=float(tol),
        atol=0.0,
        restart=min(int(restart), n),
        maxiter=int(maxiter),
        callback=_cb,
        callback_type="pr_norm",
    )
    if preconditioner is not None:
        x_sol = np.asarray(preconditioner.apply(y_sol), dtype=dt)
    else:
        x_sol = np.asarray(y_sol, dtype=dt)
    gmres_ms = (time.perf_counter() - t0) * 1e3

    precond_apply_ms = (
        float(getattr(preconditioner, "total_apply_ms", 0.0))
        if preconditioner is not None
        else 0.0
    )
    precond_setup_ms = (
        float(preconditioner.stats.total_setup_ms)
        if preconditioner is not None and hasattr(preconditioner, "stats")
        else 0.0
    )

    r_true = b - np.asarray(matvec(x_sol))
    final_rel = float(np.linalg.norm(r_true) / b_norm)
    return OctreeMGResult(
        converged=(int(info) == 0 and final_rel <= max(10.0 * tol, 1e-13)),
        n_iterations=len(history),
        final_rel_residual=final_rel,
        precond_setup_ms=precond_setup_ms,
        gmres_solve_ms=float(gmres_ms),
        total_ms=float(precond_setup_ms + gmres_ms),
        precond_apply_ms=precond_apply_ms,
        n_matvecs=int(n_mv[0]),
        residual_history=tuple(history),
        solution=x_sol,
    )


# ---------------------------------------------------------------------------
# 6. Unstructured Triangular Surface Meshes & High-Order Duffy BIE Operator
# ---------------------------------------------------------------------------


def _triangle_dunavant_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return symmetric Gauss quadrature ``(uv, weights)`` on reference triangle.

    Reference triangle is ``{(u, v) : u >= 0, v >= 0, u + v <= 1}`` with area
    ``0.5``; returned weights sum to ``0.5``.
    """
    if order == 1:
        return np.array([[1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64), np.array(
            [0.5], dtype=np.float64
        )
    if order == 2:
        a = 1.0 / 6.0
        b = 2.0 / 3.0
        uv = np.array([[a, a], [b, a], [a, b]], dtype=np.float64)
        w = np.full(3, 1.0 / 6.0, dtype=np.float64)
        return uv, w
    if order == 4:
        a1 = 0.44594849091596489
        b1 = 1.0 - 2.0 * a1
        w1 = 0.22338158967801147 * 0.5
        a2 = 0.09157621350977074
        b2 = 1.0 - 2.0 * a2
        w2 = 0.10995174365532187 * 0.5
        uv = np.array(
            [[a1, a1], [b1, a1], [a1, b1], [a2, a2], [b2, a2], [a2, b2]],
            dtype=np.float64,
        )
        w = np.array([w1, w1, w1, w2, w2, w2], dtype=np.float64)
        return uv, w
    raise ValueError(
        f"Unsupported triangle quadrature order: {order!r} (use 1, 2, or 4)"
    )


def _triangle_duffy_self_nodes(
    u0: float, v0: float, n_gl: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3-subtriangle Duffy singular quadrature around ``(u0, v0)``.

    Splits the reference triangle ``(0,0)-(1,0)-(0,1)`` into 3 sub-triangles
    meeting at ``(u0, v0)`` and applies Duffy collapse on each sub-triangle so
    ``1/r`` singularities become smooth bounded integrands.
    """
    t, w = leggauss(n_gl)
    s = 0.5 * (t + 1.0)
    ws = 0.5 * w
    ss, tt = np.meshgrid(s, s, indexing="ij")
    ww = (ws[:, None] * ws[None, :]).ravel()
    sf = ss.ravel()
    tf = tt.ravel()

    verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    p0 = np.array([u0, v0], dtype=np.float64)
    uv_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    for k in range(3):
        va = verts[k]
        vb = verts[(k + 1) % 3]
        # Area Jacobian |det([va - p0, vb - p0])|
        da = va - p0
        db = vb - p0
        jac = abs(float(da[0] * db[1] - da[1] * db[0]))
        if jac < 1e-15:
            continue
        # Duffy map: p(s, t) = p0 + s * ((1 - t) * da + t * db), dA = jac * s ds dt
        uv_k = p0[None, :] + sf[:, None] * (
            (1.0 - tf)[:, None] * da[None, :] + tf[:, None] * db[None, :]
        )
        w_k = (jac * sf) * ww
        uv_parts.append(uv_k)
        w_parts.append(w_k)
    return np.vstack(uv_parts), np.concatenate(w_parts)


def _triangle_lagrange_eval(uv_nodes: np.ndarray, uv_eval: np.ndarray) -> np.ndarray:
    """Evaluate 2D Lagrange basis for 1-, 3-, or 6-node reference triangle."""
    n_n = uv_nodes.shape[0]
    u = uv_eval[:, 0]
    v = uv_eval[:, 1]
    if n_n == 1:
        return np.ones((uv_eval.shape[0], 1), dtype=np.float64)
    if n_n == 3:
        v_n = np.column_stack([np.ones(3), uv_nodes[:, 0], uv_nodes[:, 1]])
        v_e = np.column_stack([np.ones_like(u), u, v])
        return np.linalg.solve(v_n.T, v_e.T).T
    if n_n == 6:
        un = uv_nodes[:, 0]
        vn = uv_nodes[:, 1]
        v_n = np.column_stack([np.ones(6), un, vn, un * un, un * vn, vn * vn])
        v_e = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
        return np.linalg.solve(v_n.T, v_e.T).T
    raise ValueError(f"Unsupported triangle node count: {n_n}")


@dataclass(frozen=True)
class TriangularSurfaceMesh:
    """Unstructured curved/projected triangular 3D surface mesh.

    Stores triangle vertices, connectivity, exact smooth surface projection
    callable, quadrature nodes, outward unit normals, area weights, and
    touching-triangle adjacency lists.
    """

    name: str
    vertices: np.ndarray
    triangles: np.ndarray
    quad_order: int
    ref_uv: np.ndarray
    ref_weights: np.ndarray
    nodes: np.ndarray
    normals: np.ndarray
    quad_weights: np.ndarray
    touching_neighbors: tuple[tuple[int, ...], ...]
    eval_curved_tri: Callable[
        [int, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ]

    @property
    def n_triangles(self) -> int:
        """Number of surface triangles."""
        return int(self.triangles.shape[0])

    @property
    def n_q(self) -> int:
        """Number of quadrature nodes per triangle."""
        return int(self.ref_uv.shape[0])

    @property
    def n_nodes(self) -> int:
        """Total number of surface quadrature nodes."""
        return int(self.nodes.shape[0])

    @property
    def mean_tri_h(self) -> float:
        """Mean characteristic triangle diameter ``sqrt(2 * area_mean)``."""
        area = float(np.sum(self.quad_weights))
        return math.sqrt(2.0 * area / max(self.n_triangles, 1))


def _build_touching_tri_neighbors(
    triangles: np.ndarray,
) -> tuple[tuple[int, ...], ...]:
    """Return touching (vertex- or edge-sharing) neighbors per triangle."""
    n_tri = int(triangles.shape[0])
    v_to_tris: dict[int, list[int]] = {}
    for t_idx in range(n_tri):
        for v in triangles[t_idx]:
            v_to_tris.setdefault(int(v), []).append(t_idx)
    neigh: list[tuple[int, ...]] = []
    for t_idx in range(n_tri):
        s: set[int] = set()
        for v in triangles[t_idx]:
            s.update(v_to_tris[int(v)])
        s.discard(t_idx)
        neigh.append(tuple(sorted(s)))
    return tuple(neigh)


def make_icosphere_tri_mesh(
    subdivisions: int = 2,
    *,
    quad_order: int = 4,
    axes: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> TriangularSurfaceMesh:
    """Build an unstructured subdivided icosphere (or ellipsoid) triangular mesh.

    Projects every quadrature point radially onto the exact ellipsoid surface
    ``(x/a)^2 + (y/b)^2 + (z/c)^2 = 1`` with exact analytic surface Jacobian
    and outward unit normal, giving high-order geometric accuracy.
    """
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    tris = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )

    for _ in range(int(subdivisions)):
        v_list = list(verts)
        mid_cache: dict[tuple[int, int], int] = {}

        def _mid(
            i: int,
            j: int,
            _v_list: list[np.ndarray] = v_list,
            _mid_cache: dict[tuple[int, int], int] = mid_cache,
        ) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in _mid_cache:
                m = 0.5 * (_v_list[i] + _v_list[j])
                m = m / np.linalg.norm(m)
                _mid_cache[key] = len(_v_list)
                _v_list.append(m)
            return _mid_cache[key]

        new_tris: list[list[int]] = []
        for a, b, c in tris:
            ab = _mid(int(a), int(b))
            bc = _mid(int(b), int(c))
            ca = _mid(int(c), int(a))
            new_tris.append([int(a), ab, ca])
            new_tris.append([int(b), bc, ab])
            new_tris.append([int(c), ca, bc])
            new_tris.append([ab, bc, ca])
        verts = np.asarray(v_list, dtype=np.float64)
        tris = np.asarray(new_tris, dtype=np.int64)

    # Ensure every triangle is oriented outward
    for t_idx in range(tris.shape[0]):
        v0, v1, v2 = verts[tris[t_idx]]
        if float(np.dot(np.cross(v1 - v0, v2 - v0), v0 + v1 + v2)) < 0.0:
            tris[t_idx, 1], tris[t_idx, 2] = tris[t_idx, 2], tris[t_idx, 1]

    ax = np.asarray(axes, dtype=np.float64)
    unit_verts = verts.copy()
    phys_verts = verts * ax[None, :]

    def _eval_tri(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v0, v1, v2 = unit_verts[tris[t_idx]]
        e1 = v1 - v0
        e2 = v2 - v0
        u = uv[:, 0:1]
        v = uv[:, 1:2]
        p = v0[None, :] + u * e1[None, :] + v * e2[None, :]
        r = np.linalg.norm(p, axis=1, keepdims=True)
        q = p / r
        # Exact tangent derivatives d(q)/du, d(q)/dv on unit sphere, then scale by ax
        dq_du = (
            e1[None, :] - q * np.sum(q * e1[None, :], axis=1, keepdims=True)
        ) / r
        dq_dv = (
            e2[None, :] - q * np.sum(q * e2[None, :], axis=1, keepdims=True)
        ) / r
        x_phys = q * ax[None, :]
        dx_du = dq_du * ax[None, :]
        dx_dv = dq_dv * ax[None, :]
        cr = np.cross(dx_du, dx_dv)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        return x_phys, nrm, jac

    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t = tris.shape[0]
    n_q = ref_uv.shape[0]
    nodes = np.empty((n_t * n_q, 3), dtype=np.float64)
    normals = np.empty((n_t * n_q, 3), dtype=np.float64)
    weights = np.empty(n_t * n_q, dtype=np.float64)
    for t_idx in range(n_t):
        x_t, n_t_arr, j_t = _eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl] = x_t
        normals[sl] = n_t_arr
        weights[sl] = j_t * ref_w

    return TriangularSurfaceMesh(
        name=f"icosphere_sub{subdivisions}_q{quad_order}_ax{axes[0]:g}_{axes[1]:g}_{axes[2]:g}",
        vertices=phys_verts,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes,
        normals=normals,
        quad_weights=weights,
        touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=_eval_tri,
    )


def make_triangulated_wavy_torus_mesh(
    n_u: int = 12,
    n_v: int = 8,
    *,
    quad_order: int = 4,
    major_radius: float = 1.0,
    minor_radius: float = 0.45,
    wave_amp: float = 0.06,
    wave_m: int = 3,
    wave_n: int = 2,
    jitter: float = 0.12,
    seed: int = 7,
) -> TriangularSurfaceMesh:
    """Build an unstructured jittered triangulated wavy torus surface mesh.

    Evaluates exact analytic surface coordinates, normals, and Jacobians on
    each parameter-space triangle so the triangulated surface is smooth to
    machine precision while having non-uniform unstructured triangle shapes.
    """
    rng = np.random.default_rng(seed)
    du = 2.0 * math.pi / float(n_u)
    dv = 2.0 * math.pi / float(n_v)
    u_grid = np.arange(n_u, dtype=np.float64)[:, None] * du
    v_grid = np.arange(n_v, dtype=np.float64)[None, :] * dv
    u_pts = np.broadcast_to(u_grid, (n_u, n_v)).copy()
    v_pts = np.broadcast_to(v_grid, (n_u, n_v)).copy()
    if jitter > 0.0:
        u_pts += rng.uniform(-jitter * du, jitter * du, size=(n_u, n_v))
        v_pts += rng.uniform(-jitter * dv, jitter * dv, size=(n_u, n_v))

    def _torus_map(
        theta: np.ndarray, phi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_loc = minor_radius + wave_amp * np.cos(wave_m * theta + wave_n * phi)
        dr_dt = -wave_amp * wave_m * np.sin(wave_m * theta + wave_n * phi)
        dr_dp = -wave_amp * wave_n * np.sin(wave_m * theta + wave_n * phi)

        ct, st = np.cos(theta), np.sin(theta)
        cp, sp = np.cos(phi), np.sin(phi)
        rad = major_radius + r_loc * cp
        drad_dt = dr_dt * cp
        drad_dp = dr_dp * cp - r_loc * sp

        x = rad * ct
        y = rad * st
        z = r_loc * sp
        pts_3d = np.column_stack([x, y, z])

        dx_dt = np.column_stack(
            [drad_dt * ct - rad * st, drad_dt * st + rad * ct, dr_dt * sp]
        )
        dx_dp = np.column_stack(
            [drad_dp * ct, drad_dp * st, dr_dp * sp + r_loc * cp]
        )
        return pts_3d, dx_dt, dx_dp

    verts_uv = np.column_stack([u_pts.ravel(), v_pts.ravel()])
    verts_3d, _, _ = _torus_map(verts_uv[:, 0], verts_uv[:, 1])

    # Alternating-diagonal triangles with per-triangle periodic wrap shifts
    tri_list: list[list[int]] = []
    tri_uv_corners: list[np.ndarray] = []
    for i in range(n_u):
        i_next = (i + 1) % n_u
        u_wrap = 2.0 * math.pi if i_next == 0 else 0.0
        for j in range(n_v):
            j_next = (j + 1) % n_v
            v_wrap = 2.0 * math.pi if j_next == 0 else 0.0
            i00 = i * n_v + j
            i10 = i_next * n_v + j
            i11 = i_next * n_v + j_next
            i01 = i * n_v + j_next
            p00 = np.array([u_pts[i, j], v_pts[i, j]])
            p10 = np.array([u_pts[i_next, j] + u_wrap, v_pts[i_next, j]])
            p11 = np.array(
                [u_pts[i_next, j_next] + u_wrap, v_pts[i_next, j_next] + v_wrap]
            )
            p01 = np.array([u_pts[i, j_next], v_pts[i, j_next] + v_wrap])
            if (i + j) % 2 == 0:
                tri_list.append([i00, i10, i11])
                tri_uv_corners.append(np.vstack([p00, p10, p11]))
                tri_list.append([i00, i11, i01])
                tri_uv_corners.append(np.vstack([p00, p11, p01]))
            else:
                tri_list.append([i00, i10, i01])
                tri_uv_corners.append(np.vstack([p00, p10, p01]))
                tri_list.append([i10, i11, i01])
                tri_uv_corners.append(np.vstack([p10, p11, p01]))

    tris = np.asarray(tri_list, dtype=np.int64)
    uv_corners = np.asarray(tri_uv_corners, dtype=np.float64)

    def _eval_tri(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c0, c1, c2 = uv_corners[t_idx]
        e1 = c1 - c0
        e2 = c2 - c0
        tp = c0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
        pts_3d, dx_dt, dx_dp = _torus_map(tp[:, 0], tp[:, 1])
        dx_du = e1[0] * dx_dt + e1[1] * dx_dp
        dx_dv = e2[0] * dx_dt + e2[1] * dx_dp
        # Torus (theta, phi): dx_dt x dx_dp points inward; flip to outward
        cr = np.cross(dx_dv, dx_du)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        return pts_3d, nrm, jac

    # Ensure normal sign is outward by testing enclosed volume
    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t = tris.shape[0]
    n_q = ref_uv.shape[0]
    nodes = np.empty((n_t * n_q, 3), dtype=np.float64)
    normals = np.empty((n_t * n_q, 3), dtype=np.float64)
    weights = np.empty(n_t * n_q, dtype=np.float64)
    for t_idx in range(n_t):
        x_t, n_t_arr, j_t = _eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl] = x_t
        normals[sl] = n_t_arr
        weights[sl] = j_t * ref_w

    vol_sign = float(np.sum(np.sum(nodes * normals, axis=1) * weights))
    if vol_sign < 0.0:
        normals = -normals
        orig_eval = _eval_tri

        def _eval_tri_flipped(
            t_idx: int, uv: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            p, n, j = orig_eval(t_idx, uv)
            return p, -n, j

        eval_fn = _eval_tri_flipped
    else:
        eval_fn = _eval_tri

    return TriangularSurfaceMesh(
        name=f"tri_wavy_torus_{n_u}x{n_v}_q{quad_order}",
        vertices=verts_3d,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes,
        normals=normals,
        quad_weights=weights,
        touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=eval_fn,
    )


class TriangularSurfaceBIEOperator:
    """High-order second-kind BIE operator on an unstructured triangular mesh.

    Assembles exact 3-subtriangle Duffy singular self-triangle blocks and
    upsampled touching-triangle blocks, and evaluates smooth far interactions
    across Laplace, Yukawa, Helmholtz CFIE, and 3D rotated anisotropic
    diffusion.
    """

    def __init__(
        self,
        mesh: TriangularSurfaceMesh,
        spec: MultigridKernelSpec,
        *,
        alpha: complex | float = -0.5,
        beta: complex | float = 1.0,
        gamma: complex | float = 0.0,
        n_duffy_gl: int = 8,
        near_subdiv_gl: int = 6,
    ) -> None:
        self.mesh = mesh
        self.spec = spec
        self.alpha = complex(alpha)
        self.beta = complex(beta)
        self.gamma = complex(gamma)
        self.is_complex = bool(
            spec.is_complex
            or self.alpha.imag != 0.0
            or self.beta.imag != 0.0
            or self.gamma.imag != 0.0
        )
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.n_nodes = mesh.n_nodes
        self.n_triangles = mesh.n_triangles
        self.n_q = mesh.n_q

        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)

        # Precompute 3-subtriangle Duffy rules and Lagrange eval per local node
        duffy_rules: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for a in range(self.n_q):
            u0, v0 = float(mesh.ref_uv[a, 0]), float(mesh.ref_uv[a, 1])
            uv_d, w_d = _triangle_duffy_self_nodes(u0, v0, n_duffy_gl)
            l_d = _triangle_lagrange_eval(mesh.ref_uv, uv_d)
            duffy_rules.append((uv_d, w_d, l_d))

        # Upsampled Duffy rule on the reference triangle for touching neighbors
        t_gl, w_gl = leggauss(near_subdiv_gl)
        s_gl = 0.5 * (t_gl + 1.0)
        ws_gl = 0.5 * w_gl
        ss, tt = np.meshgrid(s_gl, s_gl, indexing="ij")
        uv_hi = np.column_stack([ss.ravel(), ((1.0 - ss) * tt).ravel()])
        w_hi = ((1.0 - ss) * (ws_gl[:, None] * ws_gl[None, :])).ravel()
        l_hi = _triangle_lagrange_eval(mesh.ref_uv, uv_hi)

        # Pre-evaluate upsampled source geometry on each triangle
        tri_hi_geom: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for t_idx in range(self.n_triangles):
            xh, nh, jh = mesh.eval_curved_tri(t_idx, uv_hi)
            tri_hi_geom.append((xh, nh, jh * w_hi))

        # Assemble exact self-triangle singular blocks
        self.self_blocks: list[np.ndarray] = []
        for t_idx in range(self.n_triangles):
            sl = slice(t_idx * self.n_q, (t_idx + 1) * self.n_q)
            xt_nodes = mesh.nodes[sl]
            blk = np.zeros((self.n_q, self.n_q), dtype=self.dtype)
            for a in range(self.n_q):
                uv_d, w_d, l_d = duffy_rules[a]
                xs, ns, js = mesh.eval_curved_tri(t_idx, uv_d)
                ws = js * w_d
                xt_a = xt_nodes[a : a + 1]
                row_k = np.zeros(xs.shape[0], dtype=self.dtype)
                if abs(self.beta) > 0.0:
                    row_k += b_val * eval_multigrid_dl_kernel(xt_a, xs, ns, spec)[0]
                if abs(self.gamma) > 0.0:
                    row_k += g_val * eval_multigrid_sl_kernel(xt_a, xs, spec)[0]
                blk[a, :] = (row_k * ws) @ l_d
            self.self_blocks.append(blk)

        # Assemble upsampled touching-triangle near blocks
        self.near_blocks: dict[tuple[int, int], np.ndarray] = {}
        for ti in range(self.n_triangles):
            sl_t = slice(ti * self.n_q, (ti + 1) * self.n_q)
            xt = mesh.nodes[sl_t]
            for tj in mesh.touching_neighbors[ti]:
                xh, nh, wh = tri_hi_geom[tj]
                k_tot = np.zeros((self.n_q, xh.shape[0]), dtype=self.dtype)
                if abs(self.beta) > 0.0:
                    k_tot += b_val * eval_multigrid_dl_kernel(xt, xh, nh, spec)
                if abs(self.gamma) > 0.0:
                    k_tot += g_val * eval_multigrid_sl_kernel(xt, xh, spec)
                self.near_blocks[(ti, tj)] = (k_tot * wh[None, :]) @ l_hi

        self.element_offsets = (
            np.arange(self.n_triangles + 1, dtype=np.int64) * self.n_q
        )
        # Cache full dense matrix for fast matvec when N <= 4096, else BSR near delta
        self._dense_mat: np.ndarray | None = None
        self._delta_near_bsr: sps.bsr_matrix | None = None
        self._x_c = np.ascontiguousarray(mesh.nodes[:, 0], dtype=np.float64)
        self._y_c = np.ascontiguousarray(mesh.nodes[:, 1], dtype=np.float64)
        self._z_c = np.ascontiguousarray(mesh.nodes[:, 2], dtype=np.float64)
        self._nx_c = np.ascontiguousarray(mesh.normals[:, 0], dtype=np.float64)
        self._ny_c = np.ascontiguousarray(mesh.normals[:, 1], dtype=np.float64)
        self._nz_c = np.ascontiguousarray(mesh.normals[:, 2], dtype=np.float64)
        self._all_row_ptr = np.array([0, 1], dtype=np.int32)
        self._all_src = np.array([0], dtype=np.int32)
        if self.n_nodes <= 4096:
            self._dense_mat = self._assemble_dense_matrix()
        else:
            self._delta_near_bsr = self._build_delta_near_bsr()

    def _build_delta_near_bsr(self) -> sps.bsr_matrix:
        """Pack exact ``(singular_near - smooth_near)`` blocks into BSR."""
        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        nq = self.n_q
        tgts: list[int] = []
        srcs: list[int] = []
        blks: list[np.ndarray] = []
        for ti in range(self.n_triangles):
            sl_i = slice(ti * nq, (ti + 1) * nq)
            xt = self.mesh.nodes[sl_i]
            # Self correction
            k_sm = np.zeros((nq, nq), dtype=self.dtype)
            if abs(self.beta) > 0.0:
                k_sm += b_val * eval_multigrid_dl_kernel(
                    xt, xt, self.mesh.normals[sl_i], self.spec
                )
            if abs(self.gamma) > 0.0:
                k_sm += g_val * eval_multigrid_sl_kernel(xt, xt, self.spec)
            tgts.append(ti)
            srcs.append(ti)
            blks.append(
                self.self_blocks[ti] - k_sm * self.mesh.quad_weights[sl_i][None, :]
            )
            for tj in self.mesh.touching_neighbors[ti]:
                sl_j = slice(tj * nq, (tj + 1) * nq)
                xs = self.mesh.nodes[sl_j]
                ns = self.mesh.normals[sl_j]
                k_sm = np.zeros((nq, nq), dtype=self.dtype)
                if abs(self.beta) > 0.0:
                    k_sm += b_val * eval_multigrid_dl_kernel(xt, xs, ns, self.spec)
                if abs(self.gamma) > 0.0:
                    k_sm += g_val * eval_multigrid_sl_kernel(xt, xs, self.spec)
                tgts.append(ti)
                srcs.append(tj)
                blks.append(
                    self.near_blocks[(ti, tj)]
                    - k_sm * self.mesh.quad_weights[sl_j][None, :]
                )
        return _build_bsr_from_box_pairs(
            np.asarray(blks, dtype=self.dtype),
            np.asarray(tgts, dtype=np.int64),
            np.asarray(srcs, dtype=np.int64),
            self.n_triangles,
            self.n_triangles,
            nq,
            nq,
        )

    def _assemble_dense_matrix(self) -> np.ndarray:
        """Assemble exact dense operator matrix for fast matvecs at moderate N."""
        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        mat = np.zeros((self.n_nodes, self.n_nodes), dtype=self.dtype)
        if abs(self.beta) > 0.0:
            mat += b_val * (
                eval_multigrid_dl_kernel(
                    self.mesh.nodes, self.mesh.nodes, self.mesh.normals, self.spec
                )
                * self.mesh.quad_weights[None, :]
            )
        if abs(self.gamma) > 0.0:
            mat += g_val * (
                eval_multigrid_sl_kernel(self.mesh.nodes, self.mesh.nodes, self.spec)
                * self.mesh.quad_weights[None, :]
            )
        nq = self.n_q
        for ti in range(self.n_triangles):
            sl_i = slice(ti * nq, (ti + 1) * nq)
            mat[sl_i, sl_i] = self.self_blocks[ti]
            for tj in self.mesh.touching_neighbors[ti]:
                sl_j = slice(tj * nq, (tj + 1) * nq)
                mat[sl_i, sl_j] = self.near_blocks[(ti, tj)]
        idx = np.arange(self.n_nodes)
        mat[idx, idx] += a_val
        return mat

    def matvec(self, x: np.ndarray, *, n_threads: int = 0) -> np.ndarray:
        """Apply ``(alpha I + beta D + gamma S) x`` on the triangular mesh."""
        arr = np.asarray(x).reshape(self.n_nodes)
        if np.iscomplexobj(arr) and not self.is_complex:
            return self.matvec(np.real(arr), n_threads=n_threads) + 1j * self.matvec(
                np.imag(arr), n_threads=n_threads
            )
        vec = arr.astype(self.dtype, copy=False)
        if self._dense_mat is not None:
            return self._dense_mat @ vec

        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        b_val: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
        sw = vec * self.mesh.quad_weights

        lib = (
            _fast_compiled_lib()
            if self.spec.family in _FAST_FAMILY_TO_CODE
            else None
        )
        if lib is not None and not self.is_complex:
            sw_f64 = np.ascontiguousarray(sw, dtype=np.float64)
            out_far = np.empty(self.n_nodes, dtype=np.float64)
            lib.apply_far_direct_f64(
                1,
                int(self.n_nodes),
                int(_FAST_FAMILY_TO_CODE[self.spec.family]),
                float(self.spec.param),
                float(self.beta.real),
                float(self.gamma.real),
                _fast_i32_ptr(self._all_row_ptr),
                _fast_i32_ptr(self._all_src),
                _fast_f64_ptr(self._x_c),
                _fast_f64_ptr(self._y_c),
                _fast_f64_ptr(self._z_c),
                _fast_f64_ptr(self._nx_c),
                _fast_f64_ptr(self._ny_c),
                _fast_f64_ptr(self._nz_c),
                _fast_f64_ptr(sw_f64),
                _fast_f64_ptr(out_far),
                int(n_threads),
            )
            out = a_val * vec + out_far
        elif lib is not None and self.spec.family == "helmholtz":
            sw_re = np.ascontiguousarray(sw.real, dtype=np.float64)
            sw_im = np.ascontiguousarray(sw.imag, dtype=np.float64)
            out_re = np.empty(self.n_nodes, dtype=np.float64)
            out_im = np.empty(self.n_nodes, dtype=np.float64)
            lib.apply_far_direct_c128_split(
                1,
                int(self.n_nodes),
                float(self.spec.param),
                float(self.beta.real),
                float(self.beta.imag),
                float(self.gamma.real),
                float(self.gamma.imag),
                _fast_i32_ptr(self._all_row_ptr),
                _fast_i32_ptr(self._all_src),
                _fast_f64_ptr(self._x_c),
                _fast_f64_ptr(self._y_c),
                _fast_f64_ptr(self._z_c),
                _fast_f64_ptr(self._nx_c),
                _fast_f64_ptr(self._ny_c),
                _fast_f64_ptr(self._nz_c),
                _fast_f64_ptr(sw_re),
                _fast_f64_ptr(sw_im),
                _fast_f64_ptr(out_re),
                _fast_f64_ptr(out_im),
                int(n_threads),
            )
            out = a_val * vec + (out_re + 1j * out_im)
        else:
            out = a_val * vec
            chunk = 512
            for i0 in range(0, self.n_nodes, chunk):
                i1 = min(self.n_nodes, i0 + chunk)
                xt = self.mesh.nodes[i0:i1]
                if abs(self.beta) > 0.0:
                    out[i0:i1] += b_val * (
                        eval_multigrid_dl_kernel(
                            xt, self.mesh.nodes, self.mesh.normals, self.spec
                        )
                        @ sw
                    )
                if abs(self.gamma) > 0.0:
                    out[i0:i1] += g_val * (
                        eval_multigrid_sl_kernel(xt, self.mesh.nodes, self.spec) @ sw
                    )
        # Add exact (Duffy/upsampled - smooth) near correction via compiled BSR
        assert self._delta_near_bsr is not None
        out = out + self._delta_near_bsr @ vec
        return out

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None
    ) -> OctreeBIEMultigrid:
        """Build the mesh-generic :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_element_operator(
            nodes=self.mesh.nodes,
            normals=self.mesh.normals,
            weights=self.mesh.quad_weights,
            spec=self.spec,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            element_offsets=self.element_offsets,
            self_blocks=self.self_blocks,
            near_blocks=self.near_blocks,
            config=config,
            fine_matvec=self.matvec,
            delta_near_bsr=self._delta_near_bsr,
        )


# ---------------------------------------------------------------------------
# 7. Non-Classical 3D Rotated Anisotropic Diffusion Quad-Patch BIE Operator
# ---------------------------------------------------------------------------


class AnisotropicPatchBIEOperator:
    """High-order 2nd-kind conormal DLP BIE operator for 3D anisotropic diffusion.

    Solves :math:`-\\nabla \\cdot (A \\nabla u) = 0` inside any smooth
    :class:`~volumential.fmm.compressed_bbq.IntrinsicPatchSurface` using exact
    polar-sinh Duffy self-patch integration, upsampled touching-patch
    quadrature, and rotated metric admissibility from
    :func:`~volumential.fmm.nonclassical_pde_fmm.make_anisotropic_diffusion_pde`.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        *,
        aniso_pde: NonClassicalPDESpec | None = None,
        alpha: float = -0.5,
        beta: float = 1.0,
        n_polar_r: int = 12,
        n_polar_theta: int = 12,
        q_near_upsample: int | None = None,
    ) -> None:
        self.surface = surface
        self.aniso_pde = (
            make_anisotropic_diffusion_pde() if aniso_pde is None else aniso_pde
        )
        self.spec = MultigridKernelSpec(
            family="anisotropic_diffusion",
            dim=3,
            param=0.0,
            aniso_pde=self.aniso_pde,
        )
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.is_complex = False
        self.n_nodes = surface.n_nodes
        self.n_panels = surface.n_panels
        self.n_b = surface.n_b
        q = surface.quad_order
        q_up = max(q + 4, 10) if q_near_upsample is None else int(q_near_upsample)

        p_grid = surface.panel_nodes.reshape(self.n_panels, q, q, 3)

        # Precompute polar-sinh Duffy self-quadrature on each reference node
        gu, gv = np.meshgrid(surface.gl_x, surface.gl_x, indexing="ij")
        u_nodes = gu.ravel()
        v_nodes = gv.ravel()

        self.self_blocks: list[np.ndarray] = [
            np.zeros((self.n_b, self.n_b), dtype=np.float64)
            for _ in range(self.n_panels)
        ]
        for a in range(self.n_b):
            u_q, v_q, w_q = build_polar_sinh_rule(
                float(u_nodes[a]),
                float(v_nodes[a]),
                0.0,
                n_rad=n_polar_r,
                n_ang=n_polar_theta,
            )
            lu, du = lagrange_1d_val_deriv(surface.gl_x, u_q)
            lv, dv = lagrange_1d_val_deriv(surface.gl_x, v_q)
            coords_q, nrms_q, jac_q = eval_intrinsic_patch_chart_batched(
                p_grid, lu, du, lv, dv
            )
            # Basis evaluation at (u_q, v_q): shape (n_q_pts, n_b)
            l_2d = (lu[:, :, None] * lv[:, None, :]).reshape(u_q.size, self.n_b)
            for p_idx in range(self.n_panels):
                xt = surface.panel_nodes[p_idx, a : a + 1, :]
                xs = coords_q[p_idx]
                ns = nrms_q[p_idx]
                ws = jac_q[p_idx] * w_q
                k_row = eval_multigrid_dl_kernel(xt, xs, ns, self.spec)[0]
                self.self_blocks[p_idx][a, :] = self.beta * ((k_row * ws) @ l_2d)

        # Upsampled touching-patch quadrature
        xu, wu = leggauss(q_up)
        gu_u, gv_u = np.meshgrid(xu, xu, indexing="ij")
        u_hi = gu_u.ravel()
        v_hi = gv_u.ravel()
        w2_hi = (wu[:, None] * wu[None, :]).ravel()
        lu_h, du_h = lagrange_1d_val_deriv(surface.gl_x, u_hi)
        lv_h, dv_h = lagrange_1d_val_deriv(surface.gl_x, v_hi)
        coords_h, nrms_h, jac_h = eval_intrinsic_patch_chart_batched(
            p_grid, lu_h, du_h, lv_h, dv_h
        )
        l2_hi = (lu_h[:, :, None] * lv_h[:, None, :]).reshape(u_hi.size, self.n_b)
        wts_h = jac_h * w2_hi[None, :]

        self.near_blocks: dict[tuple[int, int], np.ndarray] = {}
        for pi in range(self.n_panels):
            xt = surface.panel_nodes[pi]
            for pj in surface.touching_neighbors[pi]:
                k_ij = eval_multigrid_dl_kernel(
                    xt, coords_h[pj], nrms_h[pj], self.spec
                )
                self.near_blocks[(pi, pj)] = self.beta * (
                    (k_ij * wts_h[pj][None, :]) @ l2_hi
                )

        self.element_offsets = (
            np.arange(self.n_panels + 1, dtype=np.int64) * self.n_b
        )
        self._dense_mat: np.ndarray | None = None
        if self.n_nodes <= 4096:
            mat = self.beta * (
                eval_multigrid_dl_kernel(
                    surface.nodes, surface.nodes, surface.normals, self.spec
                )
                * surface.quad_weights[None, :]
            )
            for pi in range(self.n_panels):
                sl_i = slice(pi * self.n_b, (pi + 1) * self.n_b)
                mat[sl_i, sl_i] = self.self_blocks[pi]
                for pj in surface.touching_neighbors[pi]:
                    sl_j = slice(pj * self.n_b, (pj + 1) * self.n_b)
                    mat[sl_i, sl_j] = self.near_blocks[(pi, pj)]
            idx = np.arange(self.n_nodes)
            mat[idx, idx] += self.alpha
            self._dense_mat = mat

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply ``(alpha I + beta K_A^DL) x``."""
        arr = np.asarray(x).reshape(self.n_nodes)
        if np.iscomplexobj(arr):
            return self.matvec(np.real(arr)) + 1j * self.matvec(np.imag(arr))
        vec = arr.astype(np.float64, copy=False)
        if self._dense_mat is not None:
            return self._dense_mat @ vec
        out = self.alpha * vec
        sw = vec * self.surface.quad_weights
        chunk = 512
        for i0 in range(0, self.n_nodes, chunk):
            i1 = min(self.n_nodes, i0 + chunk)
            out[i0:i1] += self.beta * (
                eval_multigrid_dl_kernel(
                    self.surface.nodes[i0:i1],
                    self.surface.nodes,
                    self.surface.normals,
                    self.spec,
                )
                @ sw
            )
        nb = self.n_b
        for pi in range(self.n_panels):
            sl_i = slice(pi * nb, (pi + 1) * nb)
            xt = self.surface.nodes[sl_i]
            k_sm = self.beta * eval_multigrid_dl_kernel(
                xt, xt, self.surface.normals[sl_i], self.spec
            )
            out[sl_i] += self.self_blocks[pi] @ vec[sl_i] - k_sm @ sw[sl_i]
            for pj in self.surface.touching_neighbors[pi]:
                sl_j = slice(pj * nb, (pj + 1) * nb)
                k_sm = self.beta * eval_multigrid_dl_kernel(
                    xt,
                    self.surface.nodes[sl_j],
                    self.surface.normals[sl_j],
                    self.spec,
                )
                out[sl_i] += self.near_blocks[(pi, pj)] @ vec[sl_j] - k_sm @ sw[sl_j]
        return out

    def build_multigrid(
        self, config: OctreeMultigridConfig | None = None
    ) -> OctreeBIEMultigrid:
        """Build the mesh-generic :class:`OctreeBIEMultigrid` preconditioner."""
        return OctreeBIEMultigrid.from_element_operator(
            nodes=self.surface.nodes,
            normals=self.surface.normals,
            weights=self.surface.quad_weights,
            spec=self.spec,
            alpha=self.alpha,
            beta=self.beta,
            gamma=0.0,
            element_offsets=self.element_offsets,
            self_blocks=self.self_blocks,
            near_blocks=self.near_blocks,
            config=config,
            fine_matvec=self.matvec,
        )


# ---------------------------------------------------------------------------
# 8. RCIP-Coupled Corner, Curved-Edge & Vertex Multigrid Adapters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CornerVCycleComparisonResult:
    """Head-to-head comparison of naive vs. RCIP-coupled octree V-cycle."""

    geometry: str
    pde: str
    param: float
    n_sub: int
    n_fine_dofs: int
    n_rcip_dofs: int
    naive_unprecond_iters: int
    naive_vcycle_iters: int
    naive_vcycle_converged: bool
    rcip_unprecond_iters: int
    rcip_vcycle_iters: int
    rcip_vcycle_converged: bool
    rcip_vcycle_levels: int
    rcip_err_interior: float
    naive_vcycle_setup_ms: float
    rcip_vcycle_setup_ms: float


def build_2d_graded_corner_bie(
    curve: PolygonCurve2D,
    *,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 8,
    n_sub: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble the uncompressed fine graded-mesh 2D corner DLP system.

    Returns ``(A_fine, rhs, nodes, normals, weights)`` where ``A_fine = I - 2 K``
    on all ``n_sub + 1`` dyadic shells around every corner of *curve*.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    wt_list: list[np.ndarray] = []
    curv_list: list[np.ndarray] = []

    edges = [0.0] + [2.0 ** (-k) for k in range(n_sub, -1, -1)]
    for corner in curve.corners:
        for sa, sb in pairwise(edges):
            p_sh, n_sh, w_sh, c_sh = _eval_corner_shell_2d(corner, sa, sb, order)
            pts_list.append(p_sh)
            nrm_list.append(n_sh)
            wt_list.append(w_sh)
            curv_list.append(c_sh)

    nodes = np.vstack(pts_list)
    normals = np.vstack(nrm_list)
    weights = np.concatenate(wt_list)
    curv = np.concatenate(curv_list)
    n_tot = int(nodes.shape[0])

    k_mat = dlp_kernel_2d(
        nodes, nodes, normals, pde=pde, param=param, curvature_diag=curv
    )
    a_fine = np.eye(n_tot, dtype=dtype) - 2.0 * (k_mat * weights[None, :])
    rhs = -2.0 * free_space_green_2d(
        nodes, curve.exterior_source, pde=pde, param=param
    )
    return a_fine, rhs, nodes, normals, weights


def build_2d_rcip_compressed_bie(
    curve: PolygonCurve2D,
    *,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 12,
    n_sub: int = 16,
    use_doubling: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[np.ndarray, np.ndarray]],
]:
    """Assemble the 2D RCIP-compressed system ``I + K_circ R_RCIP``.

    Returns ``(A_comp, rhs, nodes, normals, weights, r_rcip_blocks)``.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_corners = len(curve.corners)
    n_sh = 2 * order
    n_c_per = 2 * n_sh
    n_coarse = n_corners * n_c_per

    comp_list = []
    coarse_pos: list[np.ndarray] = []
    coarse_nrm: list[np.ndarray] = []
    coarse_wts: list[np.ndarray] = []
    r_blocks: list[tuple[np.ndarray, np.ndarray]] = []

    for cid, corner in enumerate(curve.corners):
        comp = _compress_single_corner_2d_fast(
            corner, order, n_sub, pde, param, use_doubling=use_doubling
        )
        comp_list.append(comp)
        pc, nc, wc, _ = _eval_corner_shell_2d(corner, 0.0, 0.5, order)
        pb, nb, wb, _ = _eval_corner_shell_2d(corner, 0.5, 1.0, order)
        coarse_pos.append(np.vstack([pc, pb]))
        coarse_nrm.append(np.vstack([nc, nb]))
        coarse_wts.append(np.concatenate([wc, wb]))
        sl_idx = np.arange(cid * n_c_per, (cid + 1) * n_c_per, dtype=np.int64)
        r_blocks.append((sl_idx, comp.r_cb))

    k_circ = np.zeros((n_coarse, n_coarse), dtype=dtype)
    for i in range(n_corners):
        sl_i = slice(i * n_c_per, (i + 1) * n_c_per)
        for j in range(n_corners):
            if i == j:
                continue
            sl_j = slice(j * n_c_per, (j + 1) * n_c_per)
            k_circ[sl_i, sl_j] = -2.0 * (
                dlp_kernel_2d(
                    coarse_pos[i], coarse_pos[j], coarse_nrm[j], pde, param
                )
                * coarse_wts[j][None, :]
            )

    a_comp = np.eye(n_coarse, dtype=dtype)
    for j in range(n_corners):
        sl_j = slice(j * n_c_per, (j + 1) * n_c_per)
        a_comp[:, sl_j] += k_circ[:, sl_j] @ comp_list[j].r_cb

    nodes = np.vstack(coarse_pos)
    normals = np.vstack(coarse_nrm)
    weights = np.concatenate(coarse_wts)
    rhs = -2.0 * free_space_green_2d(
        nodes, curve.exterior_source, pde=pde, param=param
    )
    return a_comp, rhs, nodes, normals, weights, r_blocks


def run_2d_corner_vcycle_comparison(
    geometry: Literal["lshape", "wedge20"] = "lshape",
    *,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 8,
    n_sub: int = 8,
    tol: float = 1e-10,
    maxiter: int = 200,
) -> CornerVCycleComparisonResult:
    """Compare naive uncompressed vs. RCIP-coupled 2D quadtree V-cycle.

    On graded corner meshes, the naive uncompressed V-cycle operates on
    fixed-capacity quadtree leaf boxes (without inverting the entire corner in
    a single smoother block), exposing how non-compact corner spectra cause
    iteration growth with ``n_sub``, whereas RCIP-coupled octree V-cycle
    achieves mesh-independent :math:`O(1)` GMRES iterations.
    """
    curve = make_2d_lshape() if geometry == "lshape" else make_2d_sharp_wedge(20.0)
    spec = MultigridKernelSpec(
        family=pde,  # type: ignore[arg-type]
        dim=2,
        param=float(param),
    )

    # 1. Naive uncompressed graded fine system
    a_fine, rhs_fine, pts_f, nrm_f, wts_f = build_2d_graded_corner_bie(
        curve, pde=pde, param=param, order=order, n_sub=n_sub
    )
    res_naive_unp = solve_bie_gmres_mg(
        lambda v: a_fine @ v, rhs_fine, tol=tol, maxiter=maxiter
    )

    # Naive V-cycle uses bounded leaf boxes (fixed depth cap <= 4 so we do not
    # put a single-box direct solver around all n_sub graded shells, and fixed
    # poly degree p=2)
    cfg_naive = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=2 * order,
        max_bottom_dofs=64,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="exact_galerkin",
    )
    mg_naive = OctreeBIEMultigrid.from_matrix(
        a_fine,
        nodes=pts_f,
        normals=nrm_f,
        weights=wts_f,
        spec=spec,
        alpha=1.0,
        beta=-2.0,
        config=cfg_naive,
    )
    res_naive_mg = solve_bie_gmres_mg(
        lambda v: a_fine @ v,
        rhs_fine,
        preconditioner=mg_naive,
        tol=tol,
        maxiter=maxiter,
    )

    # 2. RCIP-compressed system + Octree V-cycle
    a_comp, rhs_comp, pts_c, nrm_c, wts_c, r_blocks = build_2d_rcip_compressed_bie(
        curve, pde=pde, param=param, order=order, n_sub=n_sub
    )
    res_rcip_unp = solve_bie_gmres_mg(
        lambda v: a_comp @ v, rhs_comp, tol=tol, maxiter=maxiter
    )
    cfg_rcip = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=2 * order,
        max_bottom_dofs=64,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="skeleton",
    )
    mg_rcip = OctreeBIEMultigrid.from_matrix(
        a_comp,
        nodes=pts_c,
        normals=nrm_c,
        weights=wts_c,
        spec=spec,
        alpha=1.0,
        beta=-2.0,
        config=cfg_rcip,
        r_rcip_blocks=r_blocks,
    )
    res_rcip_mg = solve_bie_gmres_mg(
        lambda v: a_comp @ v,
        rhs_comp,
        preconditioner=mg_rcip,
        tol=tol,
        maxiter=maxiter,
    )

    # Evaluate interior potential from RCIP solution to confirm PDE accuracy
    sig_eff = np.empty_like(res_rcip_mg.solution)
    for idx_arr, blk_r in r_blocks:
        sig_eff[idx_arr] = blk_r @ res_rcip_mg.solution[idx_arr]
    x_int = curve.interior_target[None, :]
    u_num = float(
        np.real(
            (
                dlp_kernel_2d(x_int, pts_c, nrm_c, pde=pde, param=param)
                * wts_c[None, :]
            )
            @ sig_eff
        )[0]
    )
    u_ex = float(
        np.real(
            free_space_green_2d(x_int, curve.exterior_source, pde=pde, param=param)
        )[0]
    )
    err_int = abs(u_num - u_ex) / max(abs(u_ex), 1e-30)

    return CornerVCycleComparisonResult(
        geometry=curve.name,
        pde=pde,
        param=float(param),
        n_sub=int(n_sub),
        n_fine_dofs=int(a_fine.shape[0]),
        n_rcip_dofs=int(a_comp.shape[0]),
        naive_unprecond_iters=int(res_naive_unp.n_iterations),
        naive_vcycle_iters=int(res_naive_mg.n_iterations),
        naive_vcycle_converged=bool(res_naive_mg.converged),
        rcip_unprecond_iters=int(res_rcip_unp.n_iterations),
        rcip_vcycle_iters=int(res_rcip_mg.n_iterations),
        rcip_vcycle_converged=bool(res_rcip_mg.converged),
        rcip_vcycle_levels=int(mg_rcip.stats.n_coarse_levels),
        rcip_err_interior=float(err_int),
        naive_vcycle_setup_ms=float(mg_naive.stats.total_setup_ms),
        rcip_vcycle_setup_ms=float(mg_rcip.stats.total_setup_ms),
    )


def run_3d_lens_rcip_vcycle(
    *,
    dihedral_deg: float = 60.0,
    pde: str = "laplace",
    param: float = 0.0,
    n_phi: int = 16,
    p_u: int = 6,
    n_sub: int = 8,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Run 3D Octree V-cycle on the physical-space RCIP 3D curved lens system.

    Builds the physical 3D coupled RCIP-compressed system on a ``dihedral_deg``
    :class:`~volumential.fmm.recursive_3d_rcip.SphericalLens3D` and solves it
    with our mesh-generic 3D octree V-cycle (zero awareness of axisymmetry!),
    comparing against unpreconditioned GMRES and verifying interior potential
    accuracy.
    """
    lens = SphericalLens3D(half_angle_deg=0.5 * float(dihedral_deg))
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    u_edge = 0.5
    caps_u = ((0.5, 0.75), (0.75, 1.0))
    x_src = np.array([1.25, -0.75, 0.95], dtype=np.float64)

    n_sh = 2 * p_u
    n_modes = n_phi // 2 + 1
    p2, pw2 = _build_2side_step_ops(p_u)

    def _axi_modal_block(
        t_iv: tuple[float, float], s_iv: tuple[float, float]
    ) -> np.ndarray:
        """Assemble modal blocks ``(n_modes, n_sh, n_sh)`` via azimuthal FFT."""
        ut, _ = gl_panel(p_u, t_iv[0], t_iv[1])
        us, ws = gl_panel(p_u, s_iv[0], s_iv[1])
        n_q_phi = max(2 * n_phi, 48)
        dphi = 2.0 * math.pi * np.arange(n_q_phi) / n_q_phi
        wphi = 2.0 * math.pi / n_q_phi
        # Shift by half-step for self-interval smoothness when t_iv == s_iv
        if abs(t_iv[0] - s_iv[0]) < 1e-14 and abs(t_iv[1] - s_iv[1]) < 1e-14:
            dphi = dphi + 0.5 * wphi
        block_phi = np.zeros((n_q_phi, n_sh, n_sh), dtype=dtype)
        for it_c, c_t in enumerate((+1, -1)):
            rt, zt, _, _, _ = lens.eval_meridian(c_t, ut)
            for is_c, c_s in enumerate((+1, -1)):
                rs, zs, nrs, nzs, js = lens.eval_meridian(c_s, us)
                # (n_q_phi, p_u, p_u)
                kv = _dlp_axi_3d(
                    rt[None, :, None],
                    zt[None, :, None],
                    rs[None, None, :],
                    zs[None, None, :],
                    nrs[None, None, :],
                    nzs[None, None, :],
                    dphi[:, None, None],
                    pde,
                    param,
                )
                sl_t = slice(it_c * p_u, (it_c + 1) * p_u)
                sl_s = slice(is_c * p_u, (is_c + 1) * p_u)
                block_phi[:, sl_t, sl_s] = kv * (js * ws)[None, None, :] * wphi
        # Fourier coefficients for m = 0 .. n_modes - 1
        phase = np.exp(
            -1j * np.arange(n_modes)[:, None] * dphi[None, :]
        )  # (n_modes, n_q_phi)
        modes = np.tensordot(phase, block_phi, axes=([1], [0]))
        if dtype is np.float64:
            return np.real(modes)
        return modes

    # Recursive RCIP per azimuthal mode m = 0 .. n_modes - 1
    h0 = u_edge * (2.0 ** (-n_sub))
    r_cb = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
    eye_2s = np.eye(2 * n_sh, dtype=dtype)
    eye_1s = np.eye(n_sh, dtype=dtype)

    k_base = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
    k_base[:, :n_sh, :n_sh] = _axi_modal_block((0.0, h0), (0.0, h0))
    k_base[:, :n_sh, n_sh:] = _axi_modal_block((0.0, h0), (h0, 2.0 * h0))
    k_base[:, n_sh:, :n_sh] = _axi_modal_block((h0, 2.0 * h0), (0.0, h0))
    k_base[:, n_sh:, n_sh:] = _axi_modal_block((h0, 2.0 * h0), (h0, 2.0 * h0))
    for m in range(n_modes):
        r_cb[m] = sla.inv(eye_2s - 2.0 * k_base[m], check_finite=False)

    rad = h0
    for _ in range(n_sub - 1):
        # 3-shell block: [0, rad], [rad, 2*rad], [2*rad, 4*rad]
        iv0 = (0.0, rad)
        iv1 = (rad, 2.0 * rad)
        iv2 = (2.0 * rad, 4.0 * rad)
        k_cb_o = np.zeros((n_modes, 2 * n_sh, n_sh), dtype=dtype)
        k_o_cb = np.zeros((n_modes, n_sh, 2 * n_sh), dtype=dtype)
        k_cb_o[:, :n_sh, :] = -2.0 * _axi_modal_block(iv0, iv2)
        k_cb_o[:, n_sh:, :] = -2.0 * _axi_modal_block(iv1, iv2)
        k_o_cb[:, :, :n_sh] = -2.0 * _axi_modal_block(iv2, iv0)
        k_o_cb[:, :, n_sh:] = -2.0 * _axi_modal_block(iv2, iv1)
        m_oo = eye_1s[None, :, :] - 2.0 * _axi_modal_block(iv2, iv2)
        for m in range(n_modes):
            r_cb[m] = schur_rcip_step(
                r_cb[m], k_cb_o[m], k_o_cb[m], m_oo[m], p2, pw2
            )[0]
        rad *= 2.0

    # Assemble coupled modal system (edge + caps) and map to 3D physical space
    n_cap = len(caps_u)
    n_c_mode = (2 + n_cap) * n_sh
    a_modes = np.zeros((n_modes, n_c_mode, n_c_mode), dtype=dtype)
    eye_cap = np.eye(n_cap * n_sh, dtype=dtype)
    edge_ivs = [(0.0, 0.5 * u_edge), (0.5 * u_edge, u_edge)]

    d_ec = np.zeros((n_modes, 2 * n_sh, n_cap * n_sh), dtype=dtype)
    d_ce = np.zeros((n_modes, n_cap * n_sh, 2 * n_sh), dtype=dtype)
    d_cap = np.zeros((n_modes, n_cap * n_sh, n_cap * n_sh), dtype=dtype)
    for ie, eiv in enumerate(edge_ivs):
        for ic, civ in enumerate(caps_u):
            d_ec[:, ie * n_sh : (ie + 1) * n_sh, ic * n_sh : (ic + 1) * n_sh] = (
                _axi_modal_block(eiv, civ)
            )
            d_ce[:, ic * n_sh : (ic + 1) * n_sh, ie * n_sh : (ie + 1) * n_sh] = (
                _axi_modal_block(civ, eiv)
            )
    for ia, civ_a in enumerate(caps_u):
        for ib, civ_b in enumerate(caps_u):
            d_cap[:, ia * n_sh : (ia + 1) * n_sh, ib * n_sh : (ib + 1) * n_sh] = (
                _axi_modal_block(civ_a, civ_b)
            )
    for m in range(n_modes):
        a_modes[m] = np.block(
            [
                [eye_2s, -2.0 * d_ec[m]],
                [-2.0 * (d_ce[m] @ r_cb[m]), eye_cap - 2.0 * d_cap[m]],
            ]
        )

    # Map block-circulant modal operator to 3D physical space (N = n_phi * n_c_mode)
    phi_nodes = 2.0 * math.pi * np.arange(n_phi) / n_phi
    coarse_ivs = [*edge_ivs, *caps_u]
    n_phys = n_phi * n_c_mode
    pts_phys = np.zeros((n_phi, n_c_mode, 3), dtype=np.float64)
    nrm_phys = np.zeros((n_phi, n_c_mode, 3), dtype=np.float64)
    wts_phys = np.zeros((n_phi, n_c_mode), dtype=np.float64)
    rhs_phys = np.zeros((n_phi, n_c_mode), dtype=dtype)
    dphi_w = 2.0 * math.pi / n_phi

    for idx_iv, (ua, ub) in enumerate(coarse_ivs):
        un, wn = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
        p_pos, n_pos, j_pos = lens.eval_surface(+1, pp, uu)
        p_neg, n_neg, j_neg = lens.eval_surface(-1, pp, uu)
        sl = slice(idx_iv * n_sh, (idx_iv + 1) * n_sh)
        pts_phys[:, sl, :] = np.concatenate([p_pos, p_neg], axis=1)
        nrm_phys[:, sl, :] = np.concatenate([n_pos, n_neg], axis=1)
        wts_phys[:, sl] = (
            np.hstack([j_pos * wn[None, :], j_neg * wn[None, :]]) * dphi_w
        )
        rhs_phys[:, sl] = -2.0 * np.hstack(
            [
                free_space_green_3d(p_pos, x_src, pde, param),
                free_space_green_3d(p_neg, x_src, pde, param),
            ]
        )

    # Physical matrix A_phys via unitary DFT F^* diag(a_modes) F
    f_dft = np.fft.fft(np.eye(n_phi), axis=0) / math.sqrt(n_phi)
    a_full_modes = np.array(
        [a_modes[min(k, n_phi - k)] for k in range(n_phi)], dtype=np.complex128
    )
    a_phys_c = np.einsum(
        "ik,kab,kj->iajb", f_dft.conj().T, a_full_modes, f_dft, optimize=True
    ).reshape(n_phys, n_phys)
    a_phys = a_phys_c.real if dtype is np.float64 else a_phys_c

    pts_flat = pts_phys.reshape(n_phys, 3)
    nrm_flat = nrm_phys.reshape(n_phys, 3)
    wts_flat = wts_phys.reshape(n_phys)
    rhs_flat = rhs_phys.reshape(n_phys)

    res_unp = solve_bie_gmres_mg(
        lambda v: a_phys @ v, rhs_flat, tol=tol, maxiter=150
    )

    cfg = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=48,
        max_bottom_dofs=192,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="exact_galerkin",
    )
    mg = OctreeBIEMultigrid.from_matrix(
        a_phys,
        nodes=pts_flat,
        normals=nrm_flat,
        weights=wts_flat,
        spec=MultigridKernelSpec(family=pde, dim=3, param=float(param)),  # type: ignore[arg-type]
        alpha=1.0,
        beta=-2.0,
        config=cfg,
    )
    res_mg = solve_bie_gmres_mg(
        lambda v: a_phys @ v, rhs_flat, preconditioner=mg, tol=tol, maxiter=150
    )

    # Evaluate interior potential directly from the V-cycle solution res_mg.solution
    # using exact Fourier/trigonometric azimuthal upsampling so close-to-cap targets
    # reflect the true solution accuracy of res_mg.solution rather than coarse n_phi.
    sol_mg_2d = res_mg.solution.reshape(n_phi, n_c_mode)
    sol_hat = np.fft.fft(sol_mg_2d, axis=0)
    sig_hat = sol_hat.copy()
    for k_freq in range(n_phi):
        m_idx = min(k_freq, n_phi - k_freq)
        sig_hat[k_freq, : 2 * n_sh] = r_cb[m_idx] @ sol_hat[k_freq, : 2 * n_sh]
    n_phi_eval = max(4 * n_phi, 48)
    sig_hat_pad = np.zeros((n_phi_eval, n_c_mode), dtype=np.complex128)
    half_pos = (n_phi + 1) // 2
    half_neg = n_phi // 2
    sig_hat_pad[:half_pos] = sig_hat[:half_pos]
    if half_neg > 0:
        sig_hat_pad[-half_neg:] = sig_hat[-half_neg:]
    if n_phi % 2 == 0:
        # Split Nyquist mode symmetrically
        sig_hat_pad[half_pos] = 0.5 * sig_hat[half_pos]
        sig_hat_pad[-half_neg] = 0.5 * sig_hat[half_pos]
    sig_eval_2d = np.fft.ifft(sig_hat_pad, axis=0) * (
        float(n_phi_eval) / float(n_phi)
    )
    if dtype is np.float64:
        sig_eval_2d = np.real(sig_eval_2d)

    phi_eval = 2.0 * math.pi * np.arange(n_phi_eval) / n_phi_eval
    dphi_ev = 2.0 * math.pi / n_phi_eval
    pts_ev = np.zeros((n_phi_eval, n_c_mode, 3), dtype=np.float64)
    nrm_ev = np.zeros((n_phi_eval, n_c_mode, 3), dtype=np.float64)
    wts_ev = np.zeros((n_phi_eval, n_c_mode), dtype=np.float64)
    for idx_iv, (ua, ub) in enumerate(coarse_ivs):
        un, wn = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_eval, un, indexing="ij")
        p_pos, n_pos, j_pos = lens.eval_surface(+1, pp, uu)
        p_neg, n_neg, j_neg = lens.eval_surface(-1, pp, uu)
        sl = slice(idx_iv * n_sh, (idx_iv + 1) * n_sh)
        pts_ev[:, sl, :] = np.concatenate([p_pos, p_neg], axis=1)
        nrm_ev[:, sl, :] = np.concatenate([n_pos, n_neg], axis=1)
        wts_ev[:, sl] = (
            np.hstack([j_pos * wn[None, :], j_neg * wn[None, :]]) * dphi_ev
        )

    x_int = np.array([[0.12, -0.08, 0.03]], dtype=np.float64)
    ks_lens = MultigridKernelSpec(family=pde, dim=3, param=float(param))  # type: ignore[arg-type]
    u_int_mg = (
        eval_multigrid_dl_kernel(
            x_int,
            pts_ev.reshape(-1, 3),
            nrm_ev.reshape(-1, 3),
            ks_lens,
        )
        @ (sig_eval_2d.reshape(-1) * wts_ev.reshape(-1))
    )[0]
    u_int_ex = free_space_green_3d(x_int, x_src, pde=pde, param=param)[0]
    err_int_mg = float(abs(u_int_mg - u_int_ex) / max(abs(u_int_ex), 1e-30))

    # Verify accuracy against reference recursive_3d_rcip solve
    ref_res = _solve_3d_lens_recursive_rcip(
        lens,
        pde=pde,
        param=param,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        u_edge=u_edge,
        caps_u=caps_u,
        near_edge_distance=1e-4,
        x_src=x_src,
        rtol=tol,
    )

    return {
        "geometry": f"spherical_lens_{dihedral_deg:g}deg",
        "pde": pde,
        "param": float(param),
        "n_sub": int(n_sub),
        "n_phys_dofs": int(n_phys),
        "n_fine_equiv_dofs": int(ref_res.n_fine),
        "unprecond_iters": int(res_unp.n_iterations),
        "rcip_vcycle_iters": int(res_mg.n_iterations),
        "rcip_vcycle_converged": bool(res_mg.converged),
        "rcip_vcycle_levels": int(mg.stats.n_coarse_levels),
        "rcip_vcycle_setup_ms": float(mg.stats.total_setup_ms),
        "rcip_vcycle_rel_res": float(res_mg.final_rel_residual),
        "err_interior": err_int_mg,
        "reference_err_interior": float(ref_res.err_interior),
    }


def run_3d_cube_vertex_rcip_vcycle(
    *,
    domain: RecursiveVertexDomain3D | None = None,
    pde: str = "laplace",
    param: float = 0.0,
    p_shell: int = 4,
    n_sub: int = 8,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Run 3D Octree V-cycle on the RCIP-compressed 3D cube vertex system.

    Reuses ``_compress_cluster_3d`` from :mod:`volumential.fmm.recursive_3d_rcip`
    to construct the compressed 3D vertex/edge/smooth-face operator
    :math:`I + K_{\\circ} R_{\\mathrm{RCIP}}` and solves it with our
    mesh-generic 3D octree V-cycle.
    """
    dom = make_recursive_cube_domain() if domain is None else domain
    dtype = np.complex128 if pde == "helmholtz" else np.float64

    cache: dict[str, Any] = {}
    comps = []
    for cl in dom.clusters:
        cl_pc = max(p_shell + 2, 6) if cl.kind == "smooth" else p_shell
        if cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
        else:
            comp = _compress_cluster_3d(
                cl,
                p_shell=p_shell,
                n_sub=n_sub,
                edge_cuts=dom.edge_cuts,
                pde=pde,
                param=param,
                use_doubling=True,
                p_core=cl_pc,
            )
            comps.append(comp)
            cache[cl.congruence_key] = comp

    offsets: list[int] = []
    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    wts_list: list[np.ndarray] = []
    quad_offsets: list[int] = []
    quad_sizes: list[int] = []
    quad_planes: list[int] = []
    quad_cluster_id: list[int] = []
    cur_off = 0

    for cid, (cl, comp) in enumerate(zip(dom.clusters, comps, strict=True)):
        offsets.append(cur_off)
        for fi, ua, ub, va, vb, qo in comp.outer_quads:
            p_q, n_q, w_q = _eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)
            pts_list.append(p_q)
            nrm_list.append(n_q)
            wts_list.append(w_q)
            quad_offsets.append(cur_off)
            quad_sizes.append(qo * qo)
            quad_planes.append(cl.faces[fi].plane_id)
            quad_cluster_id.append(cid)
            cur_off += qo * qo

    n_outer = cur_off
    n_fine = int(sum(c.n_fine_cluster for c in comps))
    all_pts = np.vstack(pts_list)
    all_nrm = np.vstack(nrm_list)
    all_wts = np.concatenate(wts_list)

    k_circ = np.zeros((n_outer, n_outer), dtype=dtype)
    n_quads_tot = len(quad_planes)
    for cj, (cl_s, comp_s) in enumerate(zip(dom.clusters, comps, strict=True)):
        col_cur = offsets[cj]
        for fs, ua, ub, va, vb, qo_s in comp_s.outer_quads:
            face_s = cl_s.faces[fs]
            n_col = qo_s * qo_s
            col_sl = slice(col_cur, col_cur + n_col)
            col_cur += n_col
            active_q = [
                qi
                for qi in range(n_quads_tot)
                if quad_cluster_id[qi] != cj
                and not (face_s.plane_id >= 0 and quad_planes[qi] == face_s.plane_id)
            ]
            if not active_q:
                continue
            idx_rows = np.concatenate(
                [
                    np.arange(quad_offsets[qi], quad_offsets[qi] + quad_sizes[qi])
                    for qi in active_q
                ]
            )
            blk = _eval_face_quad_block(
                all_pts[idx_rows],
                face_s,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=False,
            )
            k_circ[idx_rows, col_sl] = -2.0 * blk

    a_comp = np.eye(n_outer, dtype=dtype)
    for cid, comp in enumerate(comps):
        sl = slice(offsets[cid], offsets[cid] + comp.n_per)
        a_comp[:, sl] += k_circ[:, sl] @ comp.r_loc

    rhs = -2.0 * free_space_green_3d(
        all_pts, dom.exterior_source, pde=pde, param=param
    )

    res_unp = solve_bie_gmres_mg(lambda v: a_comp @ v, rhs, tol=tol, maxiter=150)

    cfg = OctreeMultigridConfig(
        poly_degree=2,
        max_leaf_nodes=64,
        max_bottom_dofs=256,
        max_tree_depth=5,
        min_coarse_levels=2,
        list2_mode="exact_galerkin",
    )
    mg = OctreeBIEMultigrid.from_matrix(
        a_comp,
        nodes=all_pts,
        normals=all_nrm,
        weights=all_wts,
        spec=MultigridKernelSpec(family=pde, dim=3, param=float(param)),  # type: ignore[arg-type]
        alpha=1.0,
        beta=-2.0,
        config=cfg,
    )
    res_mg = solve_bie_gmres_mg(
        lambda v: a_comp @ v, rhs, preconditioner=mg, tol=tol, maxiter=150
    )

    # Verify interior potential accuracy
    u_num = dtype(0.0)
    tgt = dom.interior_target[None, :]
    for cid, (cl, comp) in enumerate(zip(dom.clusters, comps, strict=True)):
        sl = slice(offsets[cid], offsets[cid] + comp.n_per)
        sig_c = comp.r_loc @ res_mg.solution[sl]
        off_s = 0
        for fs, ua, ub, va, vb, qo in comp.outer_quads:
            n_q = qo * qo
            blk = _eval_face_quad_block(
                tgt, cl.faces[fs], ua, ub, va, vb, qo, pde, param, nq_hi=16
            )
            u_num += (blk @ sig_c[off_s : off_s + n_q])[0]
            off_s += n_q
    u_ex = free_space_green_3d(tgt, dom.exterior_source, pde=pde, param=param)[0]
    err_int = float(abs(u_num - u_ex) / max(abs(u_ex), 1e-30))

    return {
        "geometry": dom.name,
        "pde": pde,
        "param": float(param),
        "n_sub": int(n_sub),
        "n_rcip_dofs": int(n_outer),
        "n_fine_equiv_dofs": int(n_fine),
        "unprecond_iters": int(res_unp.n_iterations),
        "rcip_vcycle_iters": int(res_mg.n_iterations),
        "rcip_vcycle_converged": bool(res_mg.converged),
        "rcip_vcycle_levels": int(mg.stats.n_coarse_levels),
        "rcip_vcycle_setup_ms": float(mg.stats.total_setup_ms),
        "rcip_vcycle_rel_res": float(res_mg.final_rel_residual),
        "err_interior": err_int,
    }
