# SPDX-License-Identifier: MIT
"""End-to-End Adaptive 3D Wideband Surface FMM Engine (Low-Freq <-> High-Freq).

Exercises **one** 2:1-balanced adaptive 3D surface octree spanning:

1. **Sub-wavelength adaptive leaf levels**
   (:math:`k H_\\ell < k H_{\\mathrm{switch}}`): orthonormal PDE-conforming
   tensor-Legendre expansions
   (:class:`~volumential.fmm.directional_fmm.envelope_basis.IsotropicPDEBasis`)
   with vectorized batched P2M/L2P, duplicate-free BLAS ZGEMM List-2 M2L /
   M2M / L2L, and exact 2:1-balanced cross-level List-3 / List-4 coupling.
2. **Transition bridge** (``switch_level``): exact closed-form spherical Bessel
   :math:`j_n(k H / 2)` multipole-to-far-field-signature (``M2S`` / ``T2S``)
   and incoming-signature-to-local (``S2L`` / ``S2T``) handoff executed in
   memory-bounded slabs.
3. **Optically large super-wavelength coarse levels**
   (:math:`k H_\\ell \\ge k H_{\\mathrm{switch}}`): Wave-14c zero-table
   L1-resident 15-radius Clenshaw :math:`T_L` diagonal M2L (CPU AVX-512
   Native-C or GPU OpenCL/CUDA) + compact ``pswf0`` local spherical
   interpolation/anterpolation + ``8x`` octant phase butterfly M2M/L2L.

Designed to scale cleanly across :math:`16\\lambda, 32\\lambda, 64\\lambda,
128\\lambda` 3D curved surfaces in :math:`O(N \\log N)` time while keeping
total Clenshaw :math:`T_L` coefficient storage below ``250 KB`` even at
:math:`128\\lambda`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from volumential.fmm.directional_fmm.envelope_basis import (
    IsotropicPDEBasis,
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
)
from volumential.fmm.wideband_fmm.engine import (
    M2LMode,
    T2SS2TBridge,
    _build_subwavelength_level_ops,
    _SubwavelengthLevelOps,
    build_t2s_s2t_bridge,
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
from volumential.fmm.wideband_fmm.symbolic_lift import direct_helmholtz_potential


# ---------------------------------------------------------------------------
# 1. Curved 3D Adaptive Surface Sampling Helper
# ---------------------------------------------------------------------------


def sample_adaptive_sphere_surface(
    n_points: int,
    *,
    radius: float = 0.48,
    center: tuple[float, ...] = (0.0, 0.0, 0.0),
    cluster_fraction: float = 0.15,
    cluster_half_angle: float = 0.28,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a 3D sphere with a smooth locally refined polar cap.

    Combines quasi-uniform Fibonacci sphere points with a smooth locally
    clustered cap around the north pole so an adaptive octree naturally refines
    extra sub-wavelength levels in the clustered region while leaving the bulk
    of the sphere at a coarser sub-wavelength leaf level.

    :param n_points: Total number of surface points (:math:`\\ge 16`).
    :param radius: Sphere radius :math:`R > 0` (default ``0.48`` inside
        ``[-0.5, 0.5]^3``).
    :param center: Sphere center ``(cx, cy, cz)``.
    :param cluster_fraction: Fraction of points placed in the locally refined
        cap (in ``[0.0, 0.5]``).
    :param cluster_half_angle: Polar half-angle (radians) of the refined cap.
    :param seed: Deterministic random seed for azimuthal jitter in the cap.
    :returns: ``(points, normals)`` of shape ``(n_points, 3)`` (``float64``).
    """
    if n_points < 16:
        raise ValueError(f"n_points must be >= 16, got {n_points}")
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}")
    if not (0.0 <= cluster_fraction <= 0.5):
        raise ValueError(
            f"cluster_fraction must lie in [0.0, 0.5], got {cluster_fraction}"
        )

    n_cluster = round(n_points * cluster_fraction)
    n_base = n_points - n_cluster

    # Quasi-uniform Fibonacci sphere sampling
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    idx_b = np.arange(n_base, dtype=np.float64)
    z_b = 1.0 - 2.0 * (idx_b + 0.5) / float(n_base)
    r_xy_b = np.sqrt(np.maximum(0.0, 1.0 - z_b * z_b))
    phi_b = golden_angle * idx_b
    nrm_base = np.column_stack([r_xy_b * np.cos(phi_b), r_xy_b * np.sin(phi_b), z_b])

    if n_cluster > 0:
        rng = np.random.default_rng(seed)
        cos_min = math.cos(float(cluster_half_angle))
        idx_c = np.arange(n_cluster, dtype=np.float64)
        # Smooth graded density inside the north polar cap
        u_c = (idx_c + 0.5) / float(n_cluster)
        z_c = 1.0 - (1.0 - cos_min) * (u_c**1.35)
        r_xy_c = np.sqrt(np.maximum(0.0, 1.0 - z_c * z_c))
        phi_c = golden_angle * idx_c + rng.uniform(
            0.0, 2.0 * math.pi, size=n_cluster
        )
        nrm_cap = np.column_stack(
            [r_xy_c * np.cos(phi_c), r_xy_c * np.sin(phi_c), z_c]
        )
        normals = np.vstack([nrm_base, nrm_cap])
    else:
        normals = nrm_base

    normals = np.ascontiguousarray(normals, dtype=np.float64)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(norms, 1e-30)
    c_arr = np.asarray(center, dtype=np.float64)
    points = np.ascontiguousarray(c_arr[None, :] + float(radius) * normals)
    return points, normals


# ---------------------------------------------------------------------------
# 2. Vectorized Packed-Key Helpers & 2:1-Balanced Adaptive Octree
# ---------------------------------------------------------------------------


def _pack_coords_3d(coords: np.ndarray) -> np.ndarray:
    """Pack non-negative 3D integer box coordinates into unique ``int64`` keys."""
    return (
        (coords[:, 0].astype(np.int64) << 40)
        | (coords[:, 1].astype(np.int64) << 20)
        | coords[:, 2].astype(np.int64)
    )


def _lookup_packed_keys(
    sorted_keys: np.ndarray,
    key_order: np.ndarray,
    query_keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(hit_mask, target_indices)`` for vectorized ``int64`` key lookup."""
    n = int(sorted_keys.shape[0])
    if n == 0 or query_keys.size == 0:
        return (
            np.zeros(query_keys.shape, dtype=np.bool_),
            np.zeros(query_keys.shape, dtype=np.int32),
        )
    pos = np.searchsorted(sorted_keys, query_keys)
    pos_safe = np.minimum(pos, n - 1)
    hit = (pos < n) & (sorted_keys[pos_safe] == query_keys)
    idx = np.zeros(query_keys.shape, dtype=np.int32)
    idx[hit] = key_order[pos_safe[hit]].astype(np.int32, copy=False)
    return hit, idx


@dataclass(frozen=True)
class _AdaptiveOctreeLevel:
    """Active boxes and CSR leaf-point buckets at one adaptive octree level."""

    level: int
    box_size: float
    coords: np.ndarray  # (n_boxes, 3) int32
    centers: np.ndarray  # (n_boxes, 3) float64
    sorted_keys: np.ndarray  # (n_boxes,) int64
    key_order: np.ndarray  # (n_boxes,) int32
    is_leaf: np.ndarray  # (n_boxes,) bool
    parent_idx: np.ndarray  # (n_boxes,) int32 into level - 1
    child_octant: np.ndarray  # (n_boxes,) int32 in 0..7
    child_slots: np.ndarray  # (n_boxes, 8) int32 into level + 1 (0 if empty)
    child_mask: np.ndarray  # (n_boxes, 8) float64 in {0.0, 1.0}
    leaf_pt_ptr: np.ndarray  # (n_boxes + 1,) int32 into leaf_pt_ids
    leaf_pt_ids: np.ndarray  # (n_pts_at_level,) int32 original point indices
    m2l_plan: CousinGroupedM2LPlan


@dataclass(frozen=True)
class AdaptiveWidebandSurfaceConfig:
    """Configuration for :class:`AdaptiveWidebandSurfaceEngine`.

    :ivar wavenumber: Positive Helmholtz wavenumber :math:`k`.
    :ivar domain_size: Root bounding-box side length :math:`D > 0`.
    :ivar domain_min: Lower corner ``(x0, y0, z0)`` of the root domain.
    :ivar tol: Target relative accuracy tolerance (default ``1e-6``).
    :ivar kh_switch: Crossover electrical box size :math:`k H_{\\mathrm{switch}}`
        below which levels use orthonormal PDE-conforming Legendre expansions
        (default ``4.0``).
    :ivar max_leaf_points: Maximum point count per sub-wavelength leaf before
        adaptive subdivision (default ``32``).
    :ivar max_subwavelength_depth: Maximum number of adaptive sub-wavelength
        levels below ``switch_level`` (default ``2``).
    :ivar oversample_theta: Polar oversampling factor :math:`\\beta \\ge 1.0`.
    :ivar pswf_half_width: Half-width :math:`w` of compact ``pswf0`` polar
        interpolation stencil.
    :ivar subwavelength_order: Polynomial order :math:`p` for sub-wavelength
        orthonormal Legendre levels (default ``6``).
    :ivar m2l_mode: ``"clenshaw"`` (zero-table 15-radius Clenshaw :math:`T_L`)
        or ``"dense"`` (classical precomputed dense :math:`T_L` baseline).
    :ivar backend: Execution backend (``"loopty-c"``, ``"numpy"``, ``"opencl"``,
        ``"cuda"``, or ``"auto"``).
    :ivar strict_below_turning_point: Enforce :math:`L < 2 k H` strictly.
    :ivar include_near_field: Include direct List-1 near-field interactions by
        default in :meth:`AdaptiveWidebandSurfaceEngine.evaluate`.
    :ivar queue: Optional OpenCL command queue when ``backend`` is ``"opencl"``
        or ``"cuda"``.
    :ivar gpu_dtype: Floating-point dtype for GPU Clenshaw M2L.
    :ivar bridge_chunk_boxes: Slab size for memory-bounded ``T2S``/``S2T``
        crossover matrix products.
    """

    wavenumber: float
    domain_size: float = 1.0
    domain_min: tuple[float, ...] = (-0.5, -0.5, -0.5)
    tol: float = 1e-6
    kh_switch: float = 4.0
    max_leaf_points: int = 32
    max_subwavelength_depth: int = 2
    oversample_theta: float = 1.3
    pswf_half_width: int = 8
    subwavelength_order: int = 6
    m2l_mode: M2LMode = "clenshaw"
    backend: M2LBackend = "loopty-c"
    strict_below_turning_point: bool = False
    include_near_field: bool = True
    queue: Any = None
    gpu_dtype: Any = "float64"
    bridge_chunk_boxes: int = 2048


@dataclass(frozen=True)
class AdaptiveWidebandSurfaceResult:
    """Evaluation output and comprehensive telemetry for an adaptive 3D surface.

    :ivar potential: Target potential array ``(n_pts,)`` (``complex128``).
    :ivar timings: Per-stage wall times in seconds (``setup_s``, ``p2m_s``,
        ``m2m_s``, ``m2l_rokhlin_s``, ``m2l_subwavelength_s``, ``m2l_total_s``,
        ``l2l_s``, ``bridge_s``, ``list34_s``, ``l2p_s``, ``near_field_s``,
        ``far_field_s``, ``total_s``).
    :ivar m2l_rokhlin_flops: Total Rokhlin Clenshaw M2L FLOPs (synthesis +
        pair accumulations) across all super-wavelength levels.
    :ivar m2l_rokhlin_gflops_per_s: Sustained Rokhlin Clenshaw M2L throughput.
    :ivar total_clenshaw_table_bytes: Sum of 15-radius Clenshaw table bytes
        across all super-wavelength levels.
    :ivar total_dense_classical_table_bytes: Equivalent classical 189-cousin
        dense :math:`T_L` table bytes across all super-wavelength levels.
    :ivar level_stats: Per-level box counts, regimes, bandwidths, and table
        compression stats.
    """

    potential: np.ndarray
    timings: dict[str, float]
    m2l_rokhlin_flops: int
    m2l_rokhlin_gflops_per_s: float
    total_clenshaw_table_bytes: int
    total_dense_classical_table_bytes: int
    level_stats: list[dict[str, Any]] = field(default_factory=list)


_NBR_OFFSETS_3D: np.ndarray = np.asarray(
    [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    ],
    dtype=np.int32,
)

# All 216 relative offsets delta = c_fine - 2 * c_coarse where floor(c_fine / 2)
# is a colleague of c_coarse (excluding c_coarse itself):
# 26 non-zero parent colleague offsets * 8 child octants = 208 offsets.
_CROSS_OFFSETS_L1: list[tuple[int, int, int]] = []
_CROSS_OFFSETS_L34: list[tuple[int, int, int]] = []
for _pdx in (-1, 0, 1):
    for _pdy in (-1, 0, 1):
        for _pdz in (-1, 0, 1):
            if _pdx == 0 and _pdy == 0 and _pdz == 0:
                continue
            for _ox in (0, 1):
                for _oy in (0, 1):
                    for _oz in (0, 1):
                        _dx = 2 * _pdx + _ox
                        _dy = 2 * _pdy + _oy
                        _dz = 2 * _pdz + _oz
                        if -1 <= _dx <= 2 and -1 <= _dy <= 2 and -1 <= _dz <= 2:
                            _CROSS_OFFSETS_L1.append((_dx, _dy, _dz))
                        else:
                            _CROSS_OFFSETS_L34.append((_dx, _dy, _dz))


def _build_adaptive_balanced_octree(
    points: np.ndarray,
    *,
    domain_size: float,
    domain_min: np.ndarray,
    switch_level: int,
    max_leaf_points: int,
    max_subwavelength_depth: int,
) -> tuple[
    list[_AdaptiveOctreeLevel],
    dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
]:
    """Build a 2:1-balanced adaptive 3D octree and exact interaction lists.

    All leaves reside at sub-wavelength levels
    ``ell in [sub_root, max_level]`` where ``sub_root = max(2, switch_level + 1)``,
    guaranteeing that every super-wavelength level ``2 .. switch_level`` has
    only non-leaf boxes and pure same-level List-2 Rokhlin interactions.

    Returns ``(levels, list1_pairs, list3_pairs, list4_pairs)`` where each
    pair dict maps ``(tgt_level, src_level) -> (tgt_box_ids, src_box_ids)``.
    """
    n_pts = int(points.shape[0])
    sub_root = max(2, int(switch_level) + 1)
    depth = max(1, int(max_subwavelength_depth))
    max_level = sub_root + depth - 1

    # Step 1: Map every point to its sub_root integer coordinate.
    h_sub = domain_size / float(1 << sub_root)
    n_grid_sub = 1 << sub_root
    rel = (points - domain_min[None, :]) / h_sub
    pt_coords = np.clip(np.floor(rel).astype(np.int32), 0, n_grid_sub - 1)

    # Active coordinate sets and point-to-leaf assignments across sub levels.
    # Start with all points assigned to leaves at sub_root.
    pt_level = np.full(n_pts, sub_root, dtype=np.int32)
    leaf_coords_by_lvl: dict[int, np.ndarray] = {}
    all_coords_by_lvl: dict[int, np.ndarray] = {}

    # Iteratively subdivide any sub-wavelength leaf with > max_leaf_points.
    cur_pts = np.arange(n_pts, dtype=np.int32)
    cur_coords = pt_coords
    for ell in range(sub_root, max_level):
        if cur_pts.size == 0:
            all_coords_by_lvl[ell] = np.zeros((0, 3), dtype=np.int32)
            leaf_coords_by_lvl[ell] = np.zeros((0, 3), dtype=np.int32)
            continue
        keys = _pack_coords_3d(cur_coords)
        order = np.argsort(keys, kind="mergesort")
        s_keys = keys[order]
        uniq_k, first_idx, counts = np.unique(
            s_keys, return_index=True, return_counts=True
        )
        uniq_coords = cur_coords[order[first_idx]]
        all_coords_by_lvl[ell] = uniq_coords

        split_box = counts > int(max_leaf_points)
        leaf_coords_by_lvl[ell] = uniq_coords[~split_box]

        if not np.any(split_box):
            cur_pts = np.zeros((0,), dtype=np.int32)
            cur_coords = np.zeros((0, 3), dtype=np.int32)
            continue

        # Points belonging to split boxes descend to level ell + 1.
        box_of_sorted = np.repeat(np.arange(uniq_k.size, dtype=np.int32), counts)
        pt_split_mask = split_box[box_of_sorted]
        next_pts = cur_pts[order[pt_split_mask]]
        pt_level[next_pts] = ell + 1

        h_next = domain_size / float(1 << (ell + 1))
        n_grid_next = 1 << (ell + 1)
        rel_n = (points[next_pts] - domain_min[None, :]) / h_next
        cur_pts = next_pts
        cur_coords = np.clip(np.floor(rel_n).astype(np.int32), 0, n_grid_next - 1)

    # Finest level: all remaining boxes are leaves.
    if cur_pts.size > 0:
        keys_f = _pack_coords_3d(cur_coords)
        order_f = np.argsort(keys_f, kind="mergesort")
        _, first_f = np.unique(keys_f[order_f], return_index=True)
        uniq_f = cur_coords[order_f[first_f]]
        all_coords_by_lvl[max_level] = uniq_f
        leaf_coords_by_lvl[max_level] = uniq_f
    else:
        all_coords_by_lvl[max_level] = np.zeros((0, 3), dtype=np.int32)
        leaf_coords_by_lvl[max_level] = np.zeros((0, 3), dtype=np.int32)

    # Step 2: Bottom-up 2:1 balance (for depth >= 3; automatic when depth <= 2).
    for ell in range(max_level, sub_root + 1, -1):
        c_fine = all_coords_by_lvl[ell]
        if c_fine.shape[0] == 0:
            continue
        # Any leaf at ell - 2 touching a parent of c_fine at ell - 1 must split.
        par_ell_m1 = np.unique(c_fine >> 1, axis=0)
        grand_ell_m2 = np.unique(par_ell_m1 >> 1, axis=0)
        leaves_m2 = leaf_coords_by_lvl[ell - 2]
        if leaves_m2.shape[0] == 0:
            continue
        l_keys = _pack_coords_3d(leaves_m2)
        l_ord = np.argsort(l_keys, kind="mergesort")
        l_skeys = l_keys[l_ord]
        must_split_leaf = np.zeros(leaves_m2.shape[0], dtype=np.bool_)
        for off in _NBR_OFFSETS_3D:
            q = grand_ell_m2 + off[None, :]
            valid = np.all(q >= 0, axis=1)
            if not np.any(valid):
                continue
            hit, idx = _lookup_packed_keys(l_skeys, l_ord, _pack_coords_3d(q[valid]))
            if np.any(hit):
                must_split_leaf[idx[hit]] = True
        if np.any(must_split_leaf):
            split_keys = set(_pack_coords_3d(leaves_m2[must_split_leaf]).tolist())
            pts_m2 = np.nonzero(pt_level == (ell - 2))[0]
            h_m2 = domain_size / float(1 << (ell - 2))
            c_m2 = np.clip(
                np.floor((points[pts_m2] - domain_min[None, :]) / h_m2).astype(
                    np.int32
                ),
                0,
                (1 << (ell - 2)) - 1,
            )
            k_m2 = _pack_coords_3d(c_m2)
            move_mask = np.fromiter(
                (int(kv) in split_keys for kv in k_m2),
                dtype=np.bool_,
                count=k_m2.size,
            )
            moved_pts = pts_m2[move_mask]
            if moved_pts.size > 0:
                pt_level[moved_pts] = ell - 1
                h_m1 = domain_size / float(1 << (ell - 1))
                new_c_m1 = np.clip(
                    np.floor(
                        (points[moved_pts] - domain_min[None, :]) / h_m1
                    ).astype(np.int32),
                    0,
                    (1 << (ell - 1)) - 1,
                )
                prev_all = all_coords_by_lvl[ell - 1]
                all_coords_by_lvl[ell - 1] = np.unique(
                    np.vstack([prev_all, new_c_m1])
                    if prev_all.shape[0] > 0
                    else new_c_m1,
                    axis=0,
                ).astype(np.int32)
                prev_leaf = leaf_coords_by_lvl[ell - 1]
                leaf_coords_by_lvl[ell - 1] = np.unique(
                    np.vstack([prev_leaf, new_c_m1])
                    if prev_leaf.shape[0] > 0
                    else new_c_m1,
                    axis=0,
                ).astype(np.int32)
                leaf_coords_by_lvl[ell - 2] = leaves_m2[~must_split_leaf]

    # Step 3: Build ancestor levels bottom-up from sub_root - 1 down to 0.
    for ell in range(sub_root - 1, -1, -1):
        ch = all_coords_by_lvl[ell + 1]
        if ch.shape[0] == 0:
            all_coords_by_lvl[ell] = np.zeros((0, 3), dtype=np.int32)
        else:
            par = ch >> 1
            pk = _pack_coords_3d(par)
            pord = np.argsort(pk, kind="mergesort")
            _, pfirst = np.unique(pk[pord], return_index=True)
            all_coords_by_lvl[ell] = par[pord[pfirst]].astype(np.int32)
        leaf_coords_by_lvl[ell] = np.zeros((0, 3), dtype=np.int32)

    # Trim empty trailing levels if adaptive refinement did not trigger.
    while max_level > sub_root and all_coords_by_lvl[max_level].shape[0] == 0:
        max_level -= 1

    # Step 4: Assemble _AdaptiveOctreeLevel metadata with vectorized lookups.
    levels: list[_AdaptiveOctreeLevel] = []
    sorted_keys_list: list[np.ndarray] = []
    key_order_list: list[np.ndarray] = []
    for ell in range(max_level + 1):
        c_arr = np.ascontiguousarray(all_coords_by_lvl[ell], dtype=np.int32)
        k_arr = (
            _pack_coords_3d(c_arr)
            if c_arr.shape[0] > 0
            else np.zeros((0,), dtype=np.int64)
        )
        k_ord = np.argsort(k_arr, kind="mergesort").astype(np.int32)
        # Reorder coordinates in sorted-key (spatial) order so sibling boxes
        # sit consecutively in memory (optimal for GPU BT=4/8 tiling!).
        c_arr = np.ascontiguousarray(c_arr[k_ord], dtype=np.int32)
        all_coords_by_lvl[ell] = c_arr
        s_keys = k_arr[k_ord]
        sorted_keys_list.append(s_keys)
        key_order_list.append(np.arange(c_arr.shape[0], dtype=np.int32))

    for ell in range(max_level + 1):
        c_arr = all_coords_by_lvl[ell]
        n_b = int(c_arr.shape[0])
        h_ell = domain_size / float(1 << ell)
        centers = domain_min[None, :] + (c_arr.astype(np.float64) + 0.5) * h_ell
        s_keys = sorted_keys_list[ell]
        k_ord = key_order_list[ell]

        # Leaf mask
        is_leaf = np.zeros(n_b, dtype=np.bool_)
        l_coords = leaf_coords_by_lvl[ell]
        if l_coords.shape[0] > 0 and n_b > 0:
            hit_l, idx_l = _lookup_packed_keys(
                s_keys, k_ord, _pack_coords_3d(l_coords)
            )
            is_leaf[idx_l[hit_l]] = True

        # Parent pointers & child octant indices (vectorized)
        if ell > 0 and n_b > 0:
            par_coords = c_arr >> 1
            hit_p, par_idx = _lookup_packed_keys(
                sorted_keys_list[ell - 1],
                key_order_list[ell - 1],
                _pack_coords_3d(par_coords),
            )
            assert bool(np.all(hit_p))
            ch_oct = (
                (c_arr[:, 0] & 1)
                | ((c_arr[:, 1] & 1) << 1)
                | ((c_arr[:, 2] & 1) << 2)
            ).astype(np.int32)
        else:
            par_idx = np.zeros(n_b, dtype=np.int32)
            ch_oct = np.zeros(n_b, dtype=np.int32)

        # Child slots & mask (vectorized)
        ch_slots = np.zeros((n_b, 8), dtype=np.int32)
        ch_mask = np.zeros((n_b, 8), dtype=np.float64)
        if ell < max_level and all_coords_by_lvl[ell + 1].shape[0] > 0:
            ch_arr = all_coords_by_lvl[ell + 1]
            hit_c, p_of_ch = _lookup_packed_keys(
                s_keys, k_ord, _pack_coords_3d(ch_arr >> 1)
            )
            assert bool(np.all(hit_c))
            oct_of_ch = (
                (ch_arr[:, 0] & 1)
                | ((ch_arr[:, 1] & 1) << 1)
                | ((ch_arr[:, 2] & 1) << 2)
            ).astype(np.int32)
            ch_ids = np.arange(ch_arr.shape[0], dtype=np.int32)
            ch_slots[p_of_ch, oct_of_ch] = ch_ids
            ch_mask[p_of_ch, oct_of_ch] = 1.0

        # Leaf point CSR buckets at this level
        pts_at_ell = np.nonzero(pt_level == ell)[0].astype(np.int32)
        if pts_at_ell.size > 0 and n_b > 0:
            c_pts = np.clip(
                np.floor((points[pts_at_ell] - domain_min[None, :]) / h_ell).astype(
                    np.int32
                ),
                0,
                (1 << ell) - 1,
            )
            hit_pt, box_of_pt = _lookup_packed_keys(
                s_keys, k_ord, _pack_coords_3d(c_pts)
            )
            assert bool(np.all(hit_pt))
            p_ord = np.argsort(box_of_pt, kind="mergesort")
            leaf_pt_ids = pts_at_ell[p_ord]
            b_counts = np.bincount(box_of_pt, minlength=n_b).astype(np.int32)
            leaf_pt_ptr = np.zeros((n_b + 1,), dtype=np.int32)
            np.cumsum(b_counts, out=leaf_pt_ptr[1:])
        else:
            leaf_pt_ids = np.zeros((0,), dtype=np.int32)
            leaf_pt_ptr = np.zeros((n_b + 1,), dtype=np.int32)

        m2l_plan = (
            build_cousin_grouped_m2l_plan(c_arr, dim=3, n_channels=1)
            if ell >= 2
            else build_cousin_grouped_m2l_plan(
                np.zeros((0, 3), dtype=np.int32), dim=3, n_channels=1
            )
        )
        levels.append(
            _AdaptiveOctreeLevel(
                level=ell,
                box_size=h_ell,
                coords=c_arr,
                centers=centers,
                sorted_keys=s_keys,
                key_order=k_ord,
                is_leaf=is_leaf,
                parent_idx=par_idx,
                child_octant=ch_oct,
                child_slots=ch_slots,
                child_mask=ch_mask,
                leaf_pt_ptr=leaf_pt_ptr,
                leaf_pt_ids=leaf_pt_ids,
                m2l_plan=m2l_plan,
            )
        )

    # Step 5: Exact vectorized adaptive List-1, List-3, and List-4 pairs!
    list1_pairs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    list3_pairs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    list4_pairs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    # 5a) Same-level List-1: adjacent leaves (including self) at each sub level
    for ell in range(sub_root, max_level + 1):
        lv = levels[ell]
        leaf_ids = np.nonzero(lv.is_leaf)[0].astype(np.int32)
        if leaf_ids.size == 0:
            continue
        lc = lv.coords[leaf_ids]
        t_parts: list[np.ndarray] = []
        s_parts: list[np.ndarray] = []
        for off in _NBR_OFFSETS_3D:
            q = lc + off[None, :]
            valid = np.all(q >= 0, axis=1)
            if not np.any(valid):
                continue
            cand_t = leaf_ids[valid]
            hit, s_idx = _lookup_packed_keys(
                lv.sorted_keys, lv.key_order, _pack_coords_3d(q[valid])
            )
            if not np.any(hit):
                continue
            s_hit = s_idx[hit]
            t_hit = cand_t[hit]
            is_s_leaf = lv.is_leaf[s_hit]
            if np.any(is_s_leaf):
                t_parts.append(t_hit[is_s_leaf])
                s_parts.append(s_hit[is_s_leaf])
        if t_parts:
            list1_pairs[(ell, ell)] = (
                np.concatenate(t_parts),
                np.concatenate(s_parts),
            )

    # 5b) Cross-level (ell coarse leaf <-> ell + 1 fine box) List-1, List-3, List-4
    for ell in range(sub_root, max_level):
        lv_c = levels[ell]
        lv_f = levels[ell + 1]
        c_leaf_ids = np.nonzero(lv_c.is_leaf)[0].astype(np.int32)
        if c_leaf_ids.size == 0 or lv_f.coords.shape[0] == 0:
            continue
        two_c = 2 * lv_c.coords[c_leaf_ids]

        # Touching fine boxes -> List-1 (symmetric between leaves)
        l1_c: list[np.ndarray] = []
        l1_f: list[np.ndarray] = []
        for off in _CROSS_OFFSETS_L1:
            q = two_c + np.asarray(off, dtype=np.int32)[None, :]
            valid = np.all(q >= 0, axis=1)
            if not np.any(valid):
                continue
            cand_c = c_leaf_ids[valid]
            hit, f_idx = _lookup_packed_keys(
                lv_f.sorted_keys, lv_f.key_order, _pack_coords_3d(q[valid])
            )
            if not np.any(hit):
                continue
            f_hit = f_idx[hit]
            c_hit = cand_c[hit]
            # Under 2:1 balance, any fine box touching a coarse leaf is a leaf.
            f_is_leaf = lv_f.is_leaf[f_hit]
            if np.any(f_is_leaf):
                l1_c.append(c_hit[f_is_leaf])
                l1_f.append(f_hit[f_is_leaf])
        if l1_c:
            tc_arr = np.concatenate(l1_c)
            tf_arr = np.concatenate(l1_f)
            list1_pairs[(ell, ell + 1)] = (tc_arr, tf_arr)
            list1_pairs[(ell + 1, ell)] = (tf_arr, tc_arr)

        # Non-touching fine boxes whose parent is a colleague of c_leaf -> List-3/4
        l3_c: list[np.ndarray] = []
        l3_f: list[np.ndarray] = []
        for off in _CROSS_OFFSETS_L34:
            q = two_c + np.asarray(off, dtype=np.int32)[None, :]
            valid = np.all(q >= 0, axis=1)
            if not np.any(valid):
                continue
            cand_c = c_leaf_ids[valid]
            hit, f_idx = _lookup_packed_keys(
                lv_f.sorted_keys, lv_f.key_order, _pack_coords_3d(q[valid])
            )
            if np.any(hit):
                l3_c.append(cand_c[hit])
                l3_f.append(f_idx[hit])
        if l3_c:
            tc_arr = np.concatenate(l3_c)
            tf_arr = np.concatenate(l3_f)
            # List-3: fine source -> coarse leaf target
            list3_pairs[(ell, ell + 1)] = (tc_arr, tf_arr)
            # List-4: coarse leaf source -> fine target
            list4_pairs[(ell + 1, ell)] = (tf_arr, tc_arr)

    return levels, list1_pairs, list3_pairs, list4_pairs


# ---------------------------------------------------------------------------
# 3. End-to-End Adaptive 3D Wideband Surface FMM Engine
# ---------------------------------------------------------------------------


def _batched_subwavelength_p2m(
    basis: IsotropicPDEBasis,
    points: np.ndarray,
    charges: np.ndarray,
    level: _AdaptiveOctreeLevel,
    *,
    chunk_pts: int = 16384,
) -> np.ndarray:
    """Vectorized batched P2M across all leaf points at one sub-wavelength level."""
    n_b = int(level.coords.shape[0])
    mp = np.zeros((n_b, basis.n_modes), dtype=np.complex128)
    pt_ids = level.leaf_pt_ids
    if pt_ids.size == 0:
        return mp
    counts = np.diff(level.leaf_pt_ptr)
    box_of_pt = np.repeat(np.arange(n_b, dtype=np.int32), counts)
    inv_h = 1.0 / level.box_size

    n_total = int(pt_ids.size)
    for p0 in range(0, n_total, chunk_pts):
        p1 = min(n_total, p0 + chunk_pts)
        ids = pt_ids[p0:p1]
        b_ids = box_of_pt[p0:p1]
        u = (points[ids] - level.centers[b_ids]) * inv_h
        v = eval_isotropic_pde_basis(basis, u)  # (chunk, n_modes) float64
        w = v * charges[ids, None]  # (chunk, n_modes) complex128
        np.add.at(mp, b_ids, w)
    return mp


def _batched_subwavelength_l2p(
    basis: IsotropicPDEBasis,
    points: np.ndarray,
    loc: np.ndarray,
    level: _AdaptiveOctreeLevel,
    out_pot: np.ndarray,
    *,
    chunk_pts: int = 16384,
) -> None:
    """Vectorized batched L2P across all leaf points at one sub-wavelength level."""
    pt_ids = level.leaf_pt_ids
    if pt_ids.size == 0:
        return
    n_b = int(level.coords.shape[0])
    counts = np.diff(level.leaf_pt_ptr)
    box_of_pt = np.repeat(np.arange(n_b, dtype=np.int32), counts)
    inv_h = 1.0 / level.box_size

    n_total = int(pt_ids.size)
    for p0 in range(0, n_total, chunk_pts):
        p1 = min(n_total, p0 + chunk_pts)
        ids = pt_ids[p0:p1]
        b_ids = box_of_pt[p0:p1]
        u = (points[ids] - level.centers[b_ids]) * inv_h
        v = eval_isotropic_pde_basis(basis, u)
        out_pot[ids] += np.einsum("ij,ij->i", v, loc[b_ids])


class AdaptiveWidebandSurfaceEngine:
    """Single-tree 2:1-balanced adaptive 3D wideband Helmholtz surface FMM.

    Bridges sub-wavelength adaptive Legendre leaf levels
    (:math:`k H_\\ell < k H_{\\mathrm{switch}}`) seamlessly into optically large
    Clenshaw :math:`T_L` :math:`S^2` diagonal levels
    (:math:`k H_\\ell \\ge k H_{\\mathrm{switch}}`) via the closed-form
    spherical Bessel :math:`j_n(k H / 2)` ``M2S``/``S2L`` bridge.
    """

    def __init__(
        self,
        config: AdaptiveWidebandSurfaceConfig,
        points: np.ndarray,
    ) -> None:
        """Build the 2:1-balanced adaptive octree, Rokhlin tables, and bridges."""
        self.config = config
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError(
                f"points must have shape (n_pts, 3), got {self.points.shape}"
            )
        self.wavenumber = float(config.wavenumber)
        self.domain_size = float(config.domain_size)
        self.domain_min = np.asarray(config.domain_min, dtype=np.float64)

        t0 = time.perf_counter()

        # Determine switch_level: finest level >= 2 with k * H_ell >= kh_switch.
        switch_level = 1
        ell = 2
        while True:
            h_ell = self.domain_size / float(1 << ell)
            if self.wavenumber * h_ell >= config.kh_switch:
                switch_level = ell
                ell += 1
            else:
                break
        self.switch_level = switch_level
        self.sub_root = max(2, switch_level + 1)

        (
            self.levels,
            self.list1_pairs,
            self.list3_pairs,
            self.list4_pairs,
        ) = _build_adaptive_balanced_octree(
            self.points,
            domain_size=self.domain_size,
            domain_min=self.domain_min,
            switch_level=self.switch_level,
            max_leaf_points=config.max_leaf_points,
            max_subwavelength_depth=config.max_subwavelength_depth,
        )
        self.max_level = len(self.levels) - 1

        # Build super-wavelength Rokhlin Clenshaw tables & pswf0 transfers.
        self.grids: dict[int, SignatureGrid] = {}
        self.coeff_tables: dict[int, RokhlinCoefficientTable] = {}
        self.dense_tables: dict[int, DenseTLTable] = {}
        self.pswf_transfers: dict[int, PSWFLevelTransferPlan] = {}
        self.sub_ops: dict[int, _SubwavelengthLevelOps] = {}
        self.level_stats: list[dict[str, Any]] = []
        self.total_clenshaw_table_bytes = 0
        self.total_dense_classical_table_bytes = 0

        for lv_idx in range(2, self.switch_level + 1):
            lv = self.levels[lv_idx]
            kh_ell = self.wavenumber * lv.box_size
            bw = select_rokhlin_bandwidth(
                kh_ell,
                config.tol,
                dim=3,
                strict_below_turning_point=config.strict_below_turning_point,
            )
            grid = build_signature_grid(
                bw, dim=3, oversample_theta=config.oversample_theta
            )
            ctab = build_rokhlin_coefficient_table(
                self.wavenumber, lv.box_size, bw, dim=3
            )
            self.grids[lv_idx] = grid
            self.coeff_tables[lv_idx] = ctab
            if config.m2l_mode == "dense":
                self.dense_tables[lv_idx] = build_dense_tl_table(
                    lv.m2l_plan, grid, ctab
                )
            comp = table_compression_metrics(
                grid, ctab, n_active_cousins=lv.m2l_plan.n_active_cousins
            )
            self.total_clenshaw_table_bytes += int(comp["clenshaw_table_bytes"])
            self.total_dense_classical_table_bytes += int(
                comp["dense_classical_table_bytes"]
            )
            self.level_stats.append(
                {
                    "level": lv_idx,
                    "regime": "rokhlin_clenshaw"
                    if config.m2l_mode == "clenshaw"
                    else "rokhlin_dense",
                    "kh": kh_ell,
                    "bandwidth": bw,
                    "n_dir": grid.n_dir,
                    "n_boxes": int(lv.coords.shape[0]),
                    "n_leaves": int(np.sum(lv.is_leaf)),
                    "n_m2l_pairs": lv.m2l_plan.n_pairs,
                    "clenshaw_table_bytes": int(comp["clenshaw_table_bytes"]),
                    "dense_classical_table_bytes": int(
                        comp["dense_classical_table_bytes"]
                    ),
                    "compression_ratio_classical": float(
                        comp["compression_ratio_classical"]
                    ),
                }
            )

        for lv_idx in range(3, self.switch_level + 1):
            self.pswf_transfers[lv_idx] = build_pswf_level_transfer_plan(
                self.grids[lv_idx],
                self.grids[lv_idx - 1],
                self.wavenumber,
                self.levels[lv_idx - 1].box_size,
                half_width=config.pswf_half_width,
                polar_sign=1,
            )

        # Build sub-wavelength orthonormal PDE-conforming Legendre operators.
        for lv_idx in range(self.sub_root, self.max_level + 1):
            lv = self.levels[lv_idx]
            par_basis = (
                self.sub_ops[lv_idx - 1].basis
                if (lv_idx - 1) in self.sub_ops
                else None
            )
            self.sub_ops[lv_idx] = _build_subwavelength_level_ops(
                lv_idx,
                lv.box_size,
                self.wavenumber,
                config.subwavelength_order,
                lv.m2l_plan,
                par_basis,
            )
            self.level_stats.append(
                {
                    "level": lv_idx,
                    "regime": "subwavelength_legendre",
                    "kh": self.wavenumber * lv.box_size,
                    "order": config.subwavelength_order,
                    "n_modes": self.sub_ops[lv_idx].basis.n_modes,
                    "n_boxes": int(lv.coords.shape[0]),
                    "n_leaves": int(np.sum(lv.is_leaf)),
                    "n_leaf_points": int(lv.leaf_pt_ids.size),
                    "n_m2l_pairs": lv.m2l_plan.n_pairs,
                }
            )

        # Build closed-form j_n(k H / 2) M2S / S2L transition bridge.
        self.bridge: T2SS2TBridge | None = None
        self.bridge_child_phases: np.ndarray | None = None
        if self.switch_level >= 2 and self.sub_root <= self.max_level:
            g_sw = self.grids[self.switch_level]
            h_sub = self.levels[self.sub_root].box_size
            self.bridge = build_t2s_s2t_bridge(
                self.wavenumber, h_sub, config.subwavelength_order, g_sw
            )
            h_shift = 0.25 * self.levels[self.switch_level].box_size
            phases = np.empty((8, g_sw.n_dir), dtype=np.complex128)
            for oct_id in range(8):
                ex = 1.0 if (oct_id & 1) else -1.0
                ey = 1.0 if (oct_id & 2) else -1.0
                ez = 1.0 if (oct_id & 4) else -1.0
                dot = h_shift * (ex * g_sw.sx + ey * g_sw.sy + ez * g_sw.sz)
                phases[oct_id] = np.exp(-1j * self.wavenumber * dot)
            self.bridge_child_phases = phases

        # Map each original point -> (leaf_level, leaf_box_id) for fast sampled
        # near-field evaluation.
        n_pts = int(self.points.shape[0])
        self.pt_leaf_level = np.zeros(n_pts, dtype=np.int32)
        self.pt_leaf_box = np.zeros(n_pts, dtype=np.int32)
        for lv_idx in range(self.sub_root, self.max_level + 1):
            lv = self.levels[lv_idx]
            if lv.leaf_pt_ids.size == 0:
                continue
            counts = np.diff(lv.leaf_pt_ptr)
            b_ids = np.repeat(
                np.arange(lv.coords.shape[0], dtype=np.int32), counts
            )
            self.pt_leaf_level[lv.leaf_pt_ids] = lv_idx
            self.pt_leaf_box[lv.leaf_pt_ids] = b_ids

        self.setup_s = time.perf_counter() - t0

    def _interp_backend(self) -> InterpBackend:
        """Resolve CPU interpolation backend compatible with ``pswf_interp``."""
        if self.config.backend == "numpy":
            return "numpy"
        return "loopty-c"

    def _eval_pair_direct(
        self,
        tgt_lvl: int,
        src_lvl: int,
        tgt_boxes: np.ndarray,
        src_boxes: np.ndarray,
        charges: np.ndarray,
        out_pot: np.ndarray,
        *,
        allowed_tgt_mask: np.ndarray | None = None,
    ) -> None:
        """Evaluate exact Helmholtz Green's interactions for box-pair arrays."""
        lv_t = self.levels[tgt_lvl]
        lv_s = self.levels[src_lvl]
        k = self.wavenumber
        for tb, sb in zip(tgt_boxes, src_boxes, strict=True):
            tp0 = int(lv_t.leaf_pt_ptr[tb])
            tp1 = int(lv_t.leaf_pt_ptr[tb + 1])
            sp0 = int(lv_s.leaf_pt_ptr[sb])
            sp1 = int(lv_s.leaf_pt_ptr[sb + 1])
            if tp0 == tp1 or sp0 == sp1:
                continue
            t_ids = lv_t.leaf_pt_ids[tp0:tp1]
            if allowed_tgt_mask is not None:
                keep = allowed_tgt_mask[t_ids]
                if not np.any(keep):
                    continue
                t_ids = t_ids[keep]
            s_ids = lv_s.leaf_pt_ids[sp0:sp1]
            val = direct_helmholtz_potential(
                self.points[t_ids],
                self.points[s_ids],
                charges[s_ids],
                k,
                include_gradient=False,
            )[:, 0]
            out_pot[t_ids] += val

    def _collect_descendant_pt_ids(
        self, level_idx: int, box_idx: int
    ) -> np.ndarray:
        """Return all point indices contained in ``(level_idx, box_idx)``."""
        lv = self.levels[level_idx]
        if lv.is_leaf[box_idx]:
            p0 = int(lv.leaf_pt_ptr[box_idx])
            p1 = int(lv.leaf_pt_ptr[box_idx + 1])
            return lv.leaf_pt_ids[p0:p1]
        parts: list[np.ndarray] = []
        for oct_id in range(8):
            if lv.child_mask[box_idx, oct_id] > 0.0:
                ch_id = int(lv.child_slots[box_idx, oct_id])
                sub = self._collect_descendant_pt_ids(level_idx + 1, ch_id)
                if sub.size > 0:
                    parts.append(sub)
        return (
            np.concatenate(parts)
            if parts
            else np.zeros((0,), dtype=np.int32)
        )

    def _eval_list34(
        self,
        charges: np.ndarray,
        out_pot: np.ndarray,
    ) -> None:
        """Evaluate exact cross-level List-3 and List-4 adaptive boundary terms."""
        k = self.wavenumber
        for (tl, sl), (t_boxes, s_boxes) in self.list3_pairs.items():
            lv_t = self.levels[tl]
            lv_s = self.levels[sl]
            for tb, sb in zip(t_boxes, s_boxes, strict=True):
                tp0 = int(lv_t.leaf_pt_ptr[tb])
                tp1 = int(lv_t.leaf_pt_ptr[tb + 1])
                if tp0 == tp1:
                    continue
                t_ids = lv_t.leaf_pt_ids[tp0:tp1]
                s_ids = (
                    lv_s.leaf_pt_ids[
                        int(lv_s.leaf_pt_ptr[sb]) : int(lv_s.leaf_pt_ptr[sb + 1])
                    ]
                    if lv_s.is_leaf[sb]
                    else self._collect_descendant_pt_ids(sl, int(sb))
                )
                if s_ids.size == 0:
                    continue
                out_pot[t_ids] += direct_helmholtz_potential(
                    self.points[t_ids],
                    self.points[s_ids],
                    charges[s_ids],
                    k,
                    include_gradient=False,
                )[:, 0]

        for (tl, sl), (t_boxes, s_boxes) in self.list4_pairs.items():
            lv_t = self.levels[tl]
            lv_s = self.levels[sl]
            for tb, sb in zip(t_boxes, s_boxes, strict=True):
                sp0 = int(lv_s.leaf_pt_ptr[sb])
                sp1 = int(lv_s.leaf_pt_ptr[sb + 1])
                if sp0 == sp1:
                    continue
                s_ids = lv_s.leaf_pt_ids[sp0:sp1]
                t_ids = (
                    lv_t.leaf_pt_ids[
                        int(lv_t.leaf_pt_ptr[tb]) : int(lv_t.leaf_pt_ptr[tb + 1])
                    ]
                    if lv_t.is_leaf[tb]
                    else self._collect_descendant_pt_ids(tl, int(tb))
                )
                if t_ids.size == 0:
                    continue
                out_pot[t_ids] += direct_helmholtz_potential(
                    self.points[t_ids],
                    self.points[s_ids],
                    charges[s_ids],
                    k,
                    include_gradient=False,
                )[:, 0]

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        include_near_field: bool | None = None,
        near_field_target_indices: np.ndarray | None = None,
    ) -> AdaptiveWidebandSurfaceResult:
        """Evaluate the two-regime adaptive 3D wideband surface FMM.

        :param charges: Complex source strengths ``(n_pts,)``.
        :param include_near_field: Override ``config.include_near_field``.
        :param near_field_target_indices: Optional subset of target indices for
            which List-1 near-field interactions are evaluated (enables fast
            end-to-end accuracy verification on large :math:`64\\lambda`-
            :math:`128\\lambda` spheres while running the full global far-field
            FMM over all :math:`N` points).
        :returns: :class:`AdaptiveWidebandSurfaceResult`.
        """
        t_all0 = time.perf_counter()
        q = np.ascontiguousarray(charges, dtype=np.complex128).ravel()
        n_pts = int(self.points.shape[0])
        if q.shape[0] != n_pts:
            raise ValueError(f"Expected {n_pts} charges, got {q.shape[0]}")

        out_pot = np.zeros(n_pts, dtype=np.complex128)
        timings: dict[str, float] = {
            "setup_s": self.setup_s,
            "p2m_s": 0.0,
            "m2m_s": 0.0,
            "m2l_rokhlin_s": 0.0,
            "m2l_subwavelength_s": 0.0,
            "m2l_total_s": 0.0,
            "l2l_s": 0.0,
            "bridge_s": 0.0,
            "list34_s": 0.0,
            "l2p_s": 0.0,
            "near_field_s": 0.0,
            "far_field_s": 0.0,
            "total_s": 0.0,
        }
        interp_be = self._interp_backend()

        t_far0 = time.perf_counter()

        # ---- 1. Sub-wavelength Adaptive Leaf P2M ----
        t0 = time.perf_counter()
        mp_sub: dict[int, np.ndarray] = {}
        for lv_idx in range(self.sub_root, self.max_level + 1):
            mp_sub[lv_idx] = _batched_subwavelength_p2m(
                self.sub_ops[lv_idx].basis,
                self.points,
                q,
                self.levels[lv_idx],
            )
        timings["p2m_s"] = time.perf_counter() - t0

        # ---- 2. Upward Sub-wavelength Legendre M2M ----
        t0 = time.perf_counter()
        for lv_idx in range(self.max_level, self.sub_root, -1):
            lv_c = self.levels[lv_idx]
            ops_c = self.sub_ops[lv_idx]
            mc = mp_sub[lv_idx]
            par_mp = mp_sub[lv_idx - 1]
            for oct_id in range(8):
                idx = np.nonzero(lv_c.child_octant == oct_id)[0]
                if idx.size == 0:
                    continue
                # Duplicate-free per octant: each parent has <= 1 child per octant.
                par_mp[lv_c.parent_idx[idx]] += mc[idx] @ ops_c.m2m_ops[oct_id].T
        timings["m2m_s"] += time.perf_counter() - t0

        # ---- 3. Transition Bridge M2S (T2S): sub_root -> switch_level ----
        mp_rok: dict[int, np.ndarray] = {}
        if self.bridge is not None and self.bridge_child_phases is not None:
            t0 = time.perf_counter()
            lv_sub = self.levels[self.sub_root]
            lv_sw = self.levels[self.switch_level]
            g_sw = self.grids[self.switch_level]
            n_sw = int(lv_sw.coords.shape[0])
            par_sig = np.zeros((n_sw, g_sw.n_dir), dtype=np.complex128)
            t2s_t = np.ascontiguousarray(self.bridge.t2s_mat.T)
            chunk = max(64, int(self.config.bridge_chunk_boxes))
            mc_sub = mp_sub[self.sub_root]
            for oct_id in range(8):
                idx = np.nonzero(lv_sub.child_octant == oct_id)[0]
                if idx.size == 0:
                    continue
                ph = self.bridge_child_phases[oct_id][None, :]
                for s0 in range(0, int(idx.size), chunk):
                    sub_idx = idx[s0 : s0 + chunk]
                    sigs = (mc_sub[sub_idx] @ t2s_t) * ph
                    par_sig[lv_sub.parent_idx[sub_idx]] += sigs
            mp_rok[self.switch_level] = par_sig
            timings["bridge_s"] += time.perf_counter() - t0

        # ---- 4. Upward Super-wavelength Rokhlin M2M (pswf0 + 8x octant) ----
        t0 = time.perf_counter()
        for lv_idx in range(self.switch_level, 2, -1):
            lv_p = self.levels[lv_idx - 1]
            tplan = self.pswf_transfers[lv_idx]
            mp_rok[lv_idx - 1] = apply_pswf_octant_m2m(
                tplan,
                mp_rok[lv_idx],
                lv_p.child_slots,
                lv_p.child_mask,
                backend=interp_be,
            )
        timings["m2m_s"] += time.perf_counter() - t0

        # ---- 5. Super-wavelength Clenshaw T_L M2L ----
        t0 = time.perf_counter()
        loc_rok: dict[int, np.ndarray] = {}
        rokhlin_flops = 0
        for lv_idx in range(2, self.switch_level + 1):
            lv = self.levels[lv_idx]
            g_ell = self.grids[lv_idx]
            ctab = self.coeff_tables[lv_idx]
            if self.config.m2l_mode == "dense":
                loc_rok[lv_idx] = apply_dense_m2l(
                    lv.m2l_plan,
                    g_ell,
                    self.dense_tables[lv_idx],
                    mp_rok[lv_idx],
                    backend=(
                        "numpy" if self.config.backend == "numpy" else "loopty-c"
                    ),
                    apply_quadrature_weights=True,
                )
            else:
                loc_rok[lv_idx] = apply_clenshaw_m2l(
                    lv.m2l_plan,
                    g_ell,
                    ctab,
                    mp_rok[lv_idx],
                    backend=self.config.backend,
                    apply_quadrature_weights=True,
                    queue=self.config.queue,
                    gpu_dtype=self.config.gpu_dtype,
                )
                n_ell = ctab.bandwidth + 1
                rokhlin_flops += (
                    8 * lv.m2l_plan.n_channel_pairs * g_ell.n_dir
                    + lv.m2l_plan.n_active_cousins * g_ell.n_dir * (5 + 9 * n_ell)
                )
        timings["m2l_rokhlin_s"] = time.perf_counter() - t0
        # Free outgoing Rokhlin signatures before downward pass to reduce peak RAM.
        mp_rok.clear()

        # ---- 6. Sub-wavelength Legendre M2L ----
        t0 = time.perf_counter()
        loc_sub: dict[int, np.ndarray] = {}
        for lv_idx in range(self.sub_root, self.max_level + 1):
            ops_ell = self.sub_ops[lv_idx]
            plan_ell = self.levels[lv_idx].m2l_plan
            mc = mp_sub[lv_idx]
            loc_ell = np.zeros_like(mc)
            for c_idx in range(plan_ell.n_active_cousins):
                p0 = int(plan_ell.cousin_ptr[c_idx])
                p1 = int(plan_ell.cousin_ptr[c_idx + 1])
                if p0 == p1:
                    continue
                s_ids = plan_ell.pair_src[p0:p1]
                t_ids = plan_ell.pair_tgt[p0:p1]
                # Duplicate-free per cousin offset in a real octree!
                loc_ell[t_ids] += mc[s_ids] @ ops_ell.m2l_ops[c_idx].T
            loc_sub[lv_idx] = loc_ell
        timings["m2l_subwavelength_s"] = time.perf_counter() - t0
        timings["m2l_total_s"] = (
            timings["m2l_rokhlin_s"] + timings["m2l_subwavelength_s"]
        )
        mp_sub.clear()

        # ---- 7. Downward Super-wavelength Rokhlin L2L ----
        t0 = time.perf_counter()
        for lv_idx in range(2, self.switch_level):
            lv_c = self.levels[lv_idx + 1]
            tplan = self.pswf_transfers[lv_idx + 1]
            loc_rok[lv_idx + 1] += apply_pswf_octant_l2l(
                tplan,
                loc_rok[lv_idx],
                lv_c.parent_idx,
                lv_c.child_octant,
                backend=interp_be,
            )
            del loc_rok[lv_idx]
        timings["l2l_s"] += time.perf_counter() - t0

        # ---- 8. Transition Bridge S2L (S2T): switch_level -> sub_root ----
        if self.bridge is not None and self.bridge_child_phases is not None:
            t0 = time.perf_counter()
            lv_sub = self.levels[self.sub_root]
            lp_sw = loc_rok[self.switch_level]
            l2l_phases = np.conj(self.bridge_child_phases)
            s2t_t = np.ascontiguousarray(self.bridge.s2t_mat.T)
            chunk = max(64, int(self.config.bridge_chunk_boxes))
            for oct_id in range(8):
                idx = np.nonzero(lv_sub.child_octant == oct_id)[0]
                if idx.size == 0:
                    continue
                ph = l2l_phases[oct_id][None, :]
                for s0 in range(0, int(idx.size), chunk):
                    sub_idx = idx[s0 : s0 + chunk]
                    shifted = lp_sw[lv_sub.parent_idx[sub_idx]] * ph
                    loc_sub[self.sub_root][sub_idx] += shifted @ s2t_t
            loc_rok.clear()
            timings["bridge_s"] += time.perf_counter() - t0

        # ---- 9. Downward Sub-wavelength Legendre L2L ----
        t0 = time.perf_counter()
        for lv_idx in range(self.sub_root, self.max_level):
            lv_c = self.levels[lv_idx + 1]
            ops_c = self.sub_ops[lv_idx + 1]
            lp = loc_sub[lv_idx]
            for oct_id in range(8):
                idx = np.nonzero(lv_c.child_octant == oct_id)[0]
                if idx.size == 0:
                    continue
                loc_sub[lv_idx + 1][idx] += (
                    lp[lv_c.parent_idx[idx]] @ ops_c.l2l_ops[oct_id].T
                )
        timings["l2l_s"] += time.perf_counter() - t0

        # ---- 10. Adaptive Cross-Level List-3 / List-4 ----
        t0 = time.perf_counter()
        self._eval_list34(q, out_pot)
        timings["list34_s"] = time.perf_counter() - t0

        # ---- 11. Sub-wavelength Adaptive Leaf L2P ----
        t0 = time.perf_counter()
        for lv_idx in range(self.sub_root, self.max_level + 1):
            _batched_subwavelength_l2p(
                self.sub_ops[lv_idx].basis,
                self.points,
                loc_sub[lv_idx],
                self.levels[lv_idx],
                out_pot,
            )
        timings["l2p_s"] = time.perf_counter() - t0
        timings["far_field_s"] = time.perf_counter() - t_far0

        # ---- 12. Optional Direct List-1 Near-Field ----
        do_near = (
            self.config.include_near_field
            if include_near_field is None
            else bool(include_near_field)
        )
        if do_near:
            t_nf0 = time.perf_counter()
            allowed_mask: np.ndarray | None = None
            if near_field_target_indices is not None:
                allowed_mask = np.zeros(n_pts, dtype=np.bool_)
                allowed_mask[
                    np.asarray(near_field_target_indices, dtype=np.int64)
                ] = True
            for (tl, sl), (t_boxes, s_boxes) in self.list1_pairs.items():
                self._eval_pair_direct(
                    tl,
                    sl,
                    t_boxes,
                    s_boxes,
                    q,
                    out_pot,
                    allowed_tgt_mask=allowed_mask,
                )
            timings["near_field_s"] = time.perf_counter() - t_nf0

        timings["total_s"] = time.perf_counter() - t_all0
        rokhlin_gflops = (
            (rokhlin_flops / max(timings["m2l_rokhlin_s"], 1e-12)) * 1e-9
            if rokhlin_flops > 0
            else 0.0
        )

        return AdaptiveWidebandSurfaceResult(
            potential=out_pot,
            timings=timings,
            m2l_rokhlin_flops=rokhlin_flops,
            m2l_rokhlin_gflops_per_s=rokhlin_gflops,
            total_clenshaw_table_bytes=self.total_clenshaw_table_bytes,
            total_dense_classical_table_bytes=self.total_dense_classical_table_bytes,
            level_stats=list(self.level_stats),
        )

    def evaluate_direct_reference(
        self,
        charges: np.ndarray,
        *,
        target_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate exact direct Helmholtz reference on all or sampled targets."""
        q = np.ascontiguousarray(charges, dtype=np.complex128).ravel()
        tgt = (
            self.points
            if target_indices is None
            else self.points[np.asarray(target_indices, dtype=np.int64)]
        )
        return direct_helmholtz_potential(
            tgt, self.points, q, self.wavenumber, include_gradient=False
        )[:, 0]

    def verify_interaction_partition(self) -> tuple[bool, str]:
        """Verify every ordered leaf-box pair appears in exactly one FMM list.

        Intended for unit tests on small-to-medium adaptive trees (scales as
        :math:`O(N_{\\mathrm{leaves}}^2)`).
        """
        leaves: list[tuple[int, int]] = []
        leaf_to_id: dict[tuple[int, int], int] = {}
        for lv_idx in range(self.sub_root, self.max_level + 1):
            lv = self.levels[lv_idx]
            for b in np.nonzero(lv.is_leaf)[0]:
                key = (lv_idx, int(b))
                leaf_to_id[key] = len(leaves)
                leaves.append(key)

        n_l = len(leaves)
        counts = np.zeros((n_l, n_l), dtype=np.int32)

        def _leaves_under(lv_idx: int, b: int) -> list[int]:
            lv = self.levels[lv_idx]
            if lv.is_leaf[b]:
                return [leaf_to_id[(lv_idx, b)]]
            res: list[int] = []
            for oct_id in range(8):
                if lv.child_mask[b, oct_id] > 0.0:
                    res.extend(
                        _leaves_under(lv_idx + 1, int(lv.child_slots[b, oct_id]))
                    )
            return res

        # List-1
        for (tl, sl), (t_b, s_b) in self.list1_pairs.items():
            for tb, sb in zip(t_b, s_b, strict=True):
                counts[leaf_to_id[(tl, int(tb))], leaf_to_id[(sl, int(sb))]] += 1

        # Same-level List-2 across all levels 2..max_level
        for lv_idx in range(2, self.max_level + 1):
            plan = self.levels[lv_idx].m2l_plan
            for tb, sb in zip(plan.pair_tgt, plan.pair_src, strict=True):
                t_leaves = _leaves_under(lv_idx, int(tb))
                s_leaves = _leaves_under(lv_idx, int(sb))
                for tl_id in t_leaves:
                    for sl_id in s_leaves:
                        counts[tl_id, sl_id] += 1

        # List-3 & List-4
        for pairs_dict in (self.list3_pairs, self.list4_pairs):
            for (tl, sl), (t_b, s_b) in pairs_dict.items():
                for tb, sb in zip(t_b, s_b, strict=True):
                    t_leaves = _leaves_under(tl, int(tb))
                    s_leaves = _leaves_under(sl, int(sb))
                    for tl_id in t_leaves:
                        for sl_id in s_leaves:
                            counts[tl_id, sl_id] += 1

        if bool(np.all(counts == 1)):
            return True, f"exact partition across {n_l} adaptive leaves"
        n_miss = int(np.sum(counts == 0))
        n_dup = int(np.sum(counts > 1))
        return False, f"missing={n_miss}, duplicate={n_dup} across {n_l} leaves"


__all__ = [
    "AdaptiveWidebandSurfaceConfig",
    "AdaptiveWidebandSurfaceEngine",
    "AdaptiveWidebandSurfaceResult",
    "sample_adaptive_sphere_surface",
]
