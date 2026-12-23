# SPDX-License-Identifier: MIT
"""Dimension-independent :math:`B_d` proxy-volume and direct List-1 evaluators.

Implements both List-1 strategies of the Wave-13 unified box-code engine for
:math:`d \\in \\{1, 2, 3\\}` on both ``backend="loopty-c"`` (zero-copy Native-C
AVX-512 OpenMP) and ``backend="opencl"`` (portable PyOpenCL):

1. **Windowed Proxy-Volume List 1** (``list1_mode="proxy_windowed"``):

   - Anterpolates arbitrary unstructured point or layer-potential charges onto
     each leaf's :math:`B_d`-invariant Euclidean-ball Chebyshev modal basis
     (:math:`\\|\\boldsymbol{\\alpha}\\|_2 \\le q - 1`, sorted by :math:`d`-bit
     parity).
   - Evaluates the globally smooth List-1 kernel :math:`K_{\\mathrm{smooth}}`
     using only the :math:`d + 1` canonical :math:`B_d` orbits (exact
     :math:`2^d`-block parity diagonal for the self box, and batched Orbit-SVD
     GEMMs for face/edge/corner orbits).
   - Interpolates smooth potentials back to target points with analytic
     :math:`K_{\\mathrm{smooth}}(0) w_i` diagonal self-subtraction.
   - Adds the localized short-range correction :math:`K_{\\mathrm{short}}(r)`
     strictly inside :math:`r < r_{\\mathrm{cut}}` via a sub-bucketed cell grid
     with exact cell-bbox-to-point distance pruning and branchless Horner P2P
     (purely real even for complex Helmholtz!).

2. **Direct :math:`3^d`-Box P2P List 1** (``list1_mode="direct_p2p"``):

   - Evaluates exact pairwise :math:`K_\\zeta(r)` across all :math:`3^d` List-1
     neighbor boxes via verified :mod:`loopty` ``Ragged`` kernels (with exact
     SciPy Bessel evaluation for 2D Yukawa/Helmholtz direct P2P).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from itertools import product
from typing import Any, Literal

import numpy as np
from loopty import Rows
from numpy.polynomial.chebyshev import chebpts1

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.device import to_host
from volumential.fmm.unified_boxcode.kernels import (
    compile_anterpolate_c,
    compile_dense_gemm_c,
    compile_direct_p2p_c,
    compile_interpolate_c,
    compile_microcore_short_c,
    compile_orbit_gather_c,
    compile_orbit_scatter_c,
    compile_tiled_gemm_c,
    launch_opencl_1d,
    launch_opencl_2d,
    to_cl,
    unified_anterpolate_schedule,
    unified_dense_gemm_schedule,
    unified_direct_p2p_schedule,
    unified_interpolate_schedule,
    unified_microcore_short_schedule,
    unified_orbit_gather_schedule,
    unified_orbit_scatter_schedule,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    WindowKind,
    WindowSplitSpec,
    build_window_split,
    eval_free_space_kernel,
    select_window_parameters,
)


List1Mode = Literal["auto", "proxy_windowed", "direct_p2p"]

#: Valid List-1 execution strategies.
VALID_LIST1_MODES: frozenset[str] = frozenset(
    {"auto", "proxy_windowed", "direct_p2p"}
)


@dataclass(frozen=True)
class BoxPartition:
    """Unstructured point cloud sorted into uniform :math:`d`-dimensional leaf boxes.

    Parameters
    ----------
    dim:
        Spatial dimension (``1``, ``2``, or ``3``).
    level:
        Uniform refinement level (:math:`2^{\\mathrm{level}}` boxes per axis).
    n_side:
        Number of boxes along each axis (:math:`2^{\\mathrm{level}}`).
    h:
        Leaf box width.
    domain_lo:
        Lower corner of the bounding cube of shape ``(dim,)``.
    domain_width:
        Side length of the bounding cube.
    order:
        Permutation sorting original points into box-contiguous order.
    inv_order:
        Inverse permutation restoring original point order.
    pts_sorted:
        Sorted point coordinates of shape ``(n_pts, dim)``.
    pts_axes:
        Tuple of contiguous 1D coordinate arrays ``(x, ...)`` in sorted order.
    box_offsets:
        CSR offsets of length ``n_boxes + 1`` indexing ``pts_sorted``.
    box_centers:
        Non-empty leaf box centers of shape ``(n_boxes, dim)``.
    box_ijk:
        Integer grid coordinates of non-empty leaf boxes, shape ``(n_boxes, dim)``.
    box_src_rows:
        1-level :class:`loopty.Rows` mapping each box to its List-1 neighbor
        source particle indices.
    offset_pairs:
        Mapping from List-1 offset tuple in ``{-1, 0, 1}^dim`` to
        ``(source_box_indices, target_box_indices)``.
    n_boxes:
        Number of non-empty leaf boxes.
    avg_leaf_density:
        Mean number of points per non-empty leaf box.
    """

    dim: int
    level: int
    n_side: int
    h: float
    domain_lo: np.ndarray
    domain_width: float
    order: np.ndarray
    inv_order: np.ndarray
    pts_sorted: np.ndarray
    pts_axes: tuple[np.ndarray, ...]
    box_offsets: np.ndarray
    box_centers: np.ndarray
    box_ijk: np.ndarray
    box_src_rows: Rows
    offset_pairs: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]]
    n_boxes: int
    avg_leaf_density: float


@dataclass(frozen=True)
class SubCellGrid:
    """Sub-bucketed spatial cell grid for localized short-range P2P.

    Parameters
    ----------
    dim:
        Spatial dimension.
    n_cells:
        Number of non-empty sub-cells.
    stencil_len:
        Number of sphere-pruned neighbor sub-cell offsets.
    order_c:
        Permutation from box-sorted points to sub-cell-sorted points.
    inv_order_c:
        Inverse permutation back to box-sorted point order.
    cell_offsets:
        CSR offsets of length ``n_cells + 1``.
    pts_axes:
        Tuple of contiguous 1D coordinate arrays in sub-cell order.
    cell_src_rows:
        1-level :class:`loopty.Rows` of exact bbox-pruned candidate source
        indices per target sub-cell.
    """

    dim: int
    n_cells: int
    stencil_len: int
    order_c: np.ndarray
    inv_order_c: np.ndarray
    cell_offsets: np.ndarray
    pts_axes: tuple[np.ndarray, ...]
    cell_src_rows: Rows


@dataclass(frozen=True)
class ProxyWindowedList1Plan:
    """Precomputed :math:`B_d` orbit-SVD smooth tables and micro-core sub-cell grid.

    Parameters
    ----------
    dim:
        Spatial dimension.
    tol:
        Target relative accuracy tolerance.
    r_cut:
        Physical short-range cutoff radius :math:`r_{\\mathrm{cut}}`.
    q_ord:
        Per-axis Chebyshev order.
    window:
        Evaluatable leaf-scale
        :class:`~volumential.fmm.unified_boxcode.windows.WindowSplitSpec`.
    modes:
        Euclidean-ball Chebyshev mode multi-indices of shape ``(n_modes, dim)``,
        sorted by :math:`d`-bit parity.
    mode_axes:
        Tuple of contiguous ``int32`` index arrays along each axis.
    canon_ops:
        Per-canonical-orbit operator dictionary (exact :math:`2^d`-block parity
        self operator + Orbit-SVD factors for non-self orbits).
    canon_groups:
        Per-canonical-orbit list of orientation records (source/target box
        indices and :math:`B_d` mode permutations/signs).
    subcell:
        Localized :class:`SubCellGrid` for :math:`r < r_{\\mathrm{cut}}` P2P.
    setup_ms:
        Plan construction time in milliseconds.
    """

    dim: int
    tol: float
    r_cut: float
    q_ord: int
    window: WindowSplitSpec
    modes: np.ndarray
    mode_axes: tuple[np.ndarray, ...]
    canon_ops: dict[tuple[int, ...], dict[str, Any]]
    canon_groups: dict[tuple[int, ...], list[dict[str, Any]]]
    subcell: SubCellGrid
    setup_ms: float


# ---------------------------------------------------------------------------
# 1. Chebyshev Modal Basis & B_d Canonical Orbit Algebra (1D / 2D / 3D)
# ---------------------------------------------------------------------------


def _cheb_nodal_to_modal_1d(q_ord: int) -> np.ndarray:
    """Return 1D Chebyshev-1 nodal-to-modal transform matrix of shape ``(q, q)``."""
    nodes = np.asarray(chebpts1(q_ord), dtype=np.float64)
    v_mat = np.empty((q_ord, q_ord), dtype=np.float64)
    v_mat[:, 0] = 1.0
    if q_ord > 1:
        v_mat[:, 1] = nodes
    for k in range(2, q_ord):
        v_mat[:, k] = 2.0 * nodes * v_mat[:, k - 1] - v_mat[:, k - 2]
    m_mat = (2.0 / q_ord) * v_mat.T
    m_mat[0, :] *= 0.5
    return m_mat


def build_ball_modes(dim: int, q_ord: int) -> np.ndarray:
    """Build :math:`B_d`-invariant Euclidean-ball Chebyshev mode indices.

    Keeps all multi-indices :math:`\\boldsymbol{\\alpha} \\in \\{0, \\dots, q-1\\}^d`
    with :math:`\\|\\boldsymbol{\\alpha}\\|_2 \\le q - 1`, sorted by :math:`d`-bit
    axis parity so self-orbit parity blocks are contiguous.
    """
    if dim not in (1, 2, 3):
        raise ValueError(f"dim must be in (1, 2, 3), got {dim!r}")
    if q_ord < 1:
        raise ValueError(f"q_ord must be >= 1, got {q_ord!r}")
    grids = np.meshgrid(*([np.arange(q_ord)] * dim), indexing="ij")
    idx = np.stack([g.ravel() for g in grids], axis=-1)
    keep = np.sum(idx * idx, axis=-1) <= (q_ord - 1) ** 2 + 1e-12
    modes = idx[keep]
    par = np.zeros(len(modes), dtype=np.int64)
    for a in range(dim):
        par = (par << 1) | (modes[:, a] & 1)
    order = np.argsort(par, kind="stable")
    return np.ascontiguousarray(modes[order], dtype=np.int32)


def _project_nodal_to_modes(
    t_nodal: np.ndarray, dim: int, q_ord: int, modes: np.ndarray
) -> np.ndarray:
    """Separably project a ``(q^d, q^d)`` nodal matrix onto *modes*."""
    m1 = _cheb_nodal_to_modal_1d(q_ord)
    arr = t_nodal.reshape((q_ord,) * (2 * dim))
    for a in range(dim):
        arr = np.moveaxis(np.tensordot(m1, arr, axes=([1], [a])), 0, a)
    for a in range(dim):
        arr = np.moveaxis(np.tensordot(m1, arr, axes=([1], [dim + a])), 0, dim + a)
    flat = arr.reshape(q_ord**dim, q_ord**dim)
    strides = np.array([q_ord ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    flat_idx = modes.astype(np.int64) @ strides
    return np.ascontiguousarray(flat[np.ix_(flat_idx, flat_idx)])


def canonical_bd_offset(
    off: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Canonicalize a List-1 offset in ``{-1, 0, 1}^d`` under :math:`B_d`.

    Returns ``(canon, perm, signs)`` such that
    ``off[perm[a]] * signs[a] == canon[a]`` with ``canon`` sorted descending
    (e.g. ``(0,0,0)``, ``(1,0,0)``, ``(1,1,0)``, ``(1,1,1)`` in 3D).
    """
    dim = len(off)
    abs_vals = [abs(o) for o in off]
    perm = tuple(int(i) for i in sorted(range(dim), key=lambda a: -abs_vals[a]))
    signs = tuple(1 if off[perm[a]] >= 0 else -1 for a in range(dim))
    canon = tuple(abs(off[perm[a]]) for a in range(dim))
    return canon, perm, signs


def _mode_perm_and_signs(
    modes: np.ndarray, perm: tuple[int, ...], signs: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build forward and inverse Chebyshev mode permutation and sign arrays."""
    dim = modes.shape[1]
    lookup = {tuple(int(v) for v in m): i for i, m in enumerate(modes)}
    n_m = len(modes)
    fwd_perm = np.empty(n_m, dtype=np.int32)
    fwd_sgn = np.empty(n_m, dtype=np.float64)
    for mc in range(n_m):
        k = modes[mc]
        orig_deg = [0] * dim
        s = 1.0
        for a in range(dim):
            orig_deg[perm[a]] = int(k[a])
            if signs[a] < 0 and (int(k[a]) & 1):
                s = -s
        fwd_perm[mc] = lookup[tuple(orig_deg)]
        fwd_sgn[mc] = s
    inv_perm = np.empty(n_m, dtype=np.int32)
    inv_sgn = np.empty(n_m, dtype=np.float64)
    for mc in range(n_m):
        mo = int(fwd_perm[mc])
        inv_perm[mo] = mc
        inv_sgn[mo] = fwd_sgn[mc]
    return fwd_perm, fwd_sgn, inv_perm, inv_sgn


# ---------------------------------------------------------------------------
# 2. Spatial Box Partition & Sub-Cell Micro-Core Grid
# ---------------------------------------------------------------------------


def build_box_partition(
    points: np.ndarray,
    *,
    level: int,
    domain_lo: np.ndarray | None = None,
    domain_width: float | None = None,
) -> BoxPartition:
    """Partition an unstructured ``(n_pts, dim)`` cloud into uniform leaf boxes."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    if pts.ndim != 2 or pts.shape[1] not in (1, 2, 3):
        raise ValueError(
            f"points must have shape (n_pts, dim) with dim in 1..3, got {pts.shape}"
        )
    if level < 0:
        raise ValueError(f"level must be >= 0, got {level!r}")

    n_pts, dim = pts.shape
    if domain_lo is None or domain_width is None:
        lo_raw = pts.min(axis=0)
        hi_raw = pts.max(axis=0)
        span = float(np.max(hi_raw - lo_raw))
        width = max(span * 1.02, 1e-6)
        center = 0.5 * (lo_raw + hi_raw)
        lo = center - 0.5 * width
    else:
        lo = np.asarray(domain_lo, dtype=np.float64).reshape(dim)
        width = float(domain_width)

    n_side = 1 << int(level)
    h = width / n_side
    ijk = np.clip(np.floor((pts - lo[None, :]) / h).astype(np.int64), 0, n_side - 1)
    strides = np.array([n_side ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    flat_box = ijk @ strides

    order = np.argsort(flat_box, kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n_pts)
    pts_sorted = np.ascontiguousarray(pts[order], dtype=np.float64)
    flat_sorted = flat_box[order]

    uniq_flat, first_idx, _ = np.unique(
        flat_sorted, return_index=True, return_counts=True
    )
    n_boxes = len(uniq_flat)
    box_offsets = np.zeros(n_boxes + 1, dtype=np.int32)
    box_offsets[:-1] = first_idx
    box_offsets[-1] = n_pts

    # Recover integer grid coordinates of each non-empty leaf
    box_ijk = np.empty((n_boxes, dim), dtype=np.int32)
    rem = uniq_flat.copy()
    for a in range(dim):
        box_ijk[:, a] = (rem // strides[a]).astype(np.int32)
        rem = rem % strides[a]
    box_centers = np.ascontiguousarray(
        lo[None, :] + (box_ijk + 0.5) * h, dtype=np.float64
    )

    # Map flat grid id -> non-empty box id
    grid_lookup = {int(f): i for i, f in enumerate(uniq_flat)}
    nbr_lists: list[list[int]] = [[] for _ in range(n_boxes)]
    offset_pairs: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}

    for off in product((-1, 0, 1), repeat=dim):
        s_coords = box_ijk.astype(np.int64) + np.array(off, dtype=np.int64)[None, :]
        valid = np.all((s_coords >= 0) & (s_coords < n_side), axis=1)
        t_cand = np.where(valid)[0]
        if len(t_cand) == 0:
            offset_pairs[off] = (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
            )
            continue
        s_flat = s_coords[t_cand] @ strides
        s_matched = []
        t_matched = []
        for tb, sf in zip(t_cand, s_flat, strict=False):
            sb = grid_lookup.get(int(sf), -1)
            if sb >= 0:
                s_matched.append(sb)
                t_matched.append(int(tb))
                nbr_lists[int(tb)].append(sb)
        offset_pairs[off] = (
            np.asarray(s_matched, dtype=np.int32),
            np.asarray(t_matched, dtype=np.int32),
        )

    bsrc_chunks: list[np.ndarray] = []
    bsrc_counts = np.empty(n_boxes, dtype=np.int32)
    for tb in range(n_boxes):
        parts = [
            np.arange(box_offsets[sb], box_offsets[sb + 1], dtype=np.int32)
            for sb in nbr_lists[tb]
        ]
        joined = np.concatenate(parts) if parts else np.empty(0, dtype=np.int32)
        bsrc_chunks.append(joined)
        bsrc_counts[tb] = len(joined)
    bsrc_offsets = np.zeros(n_boxes + 1, dtype=np.int32)
    bsrc_offsets[1:] = np.cumsum(bsrc_counts)
    bsrc_flat = (
        np.ascontiguousarray(np.concatenate(bsrc_chunks), dtype=np.int32)
        if bsrc_chunks
        else np.empty(0, dtype=np.int32)
    )

    pts_axes = tuple(np.ascontiguousarray(pts_sorted[:, a]) for a in range(dim))
    return BoxPartition(
        dim=dim,
        level=int(level),
        n_side=n_side,
        h=float(h),
        domain_lo=lo,
        domain_width=float(width),
        order=order,
        inv_order=inv_order,
        pts_sorted=pts_sorted,
        pts_axes=pts_axes,
        box_offsets=box_offsets,
        box_centers=box_centers,
        box_ijk=box_ijk,
        box_src_rows=Rows(bsrc_flat, offsets=bsrc_offsets),
        offset_pairs=offset_pairs,
        n_boxes=n_boxes,
        avg_leaf_density=float(n_pts / max(1, n_boxes)),
    )


def _build_subcell_grid(
    partition: BoxPartition, r_cut: float, sub_div: int = 2
) -> SubCellGrid:
    """Build sub-bucketed spatial cell grid with exact cell-bbox distance pruning."""
    dim = partition.dim
    pts = partition.pts_sorted
    n_pts = len(pts)
    c_width = r_cut / sub_div
    n_c = max(1, math.ceil(partition.domain_width / c_width))
    ijk = np.clip(
        np.floor((pts - partition.domain_lo[None, :]) / c_width).astype(np.int64),
        0,
        n_c - 1,
    )
    strides = np.array([n_c ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    flat_c = ijk @ strides

    order_c = np.argsort(flat_c, kind="stable")
    inv_order_c = np.empty_like(order_c)
    inv_order_c[order_c] = np.arange(n_pts)
    pts_c = np.ascontiguousarray(pts[order_c], dtype=np.float64)
    flat_sorted = flat_c[order_c]

    uniq_c, first_c, _ = np.unique(
        flat_sorted, return_index=True, return_counts=True
    )
    n_cells = len(uniq_c)
    cell_offsets = np.zeros(n_cells + 1, dtype=np.int32)
    cell_offsets[:-1] = first_c
    cell_offsets[-1] = n_pts

    cell_ijk = np.empty((n_cells, dim), dtype=np.int64)
    rem = uniq_c.copy()
    for a in range(dim):
        cell_ijk[:, a] = rem // strides[a]
        rem = rem % strides[a]

    # Sphere-pruned sub-cell neighbor stencil
    stencil = []
    for off in product(range(-sub_div, sub_div + 1), repeat=dim):
        g2 = sum((max(0, abs(o) - 1) * c_width) ** 2 for o in off)
        if g2 < r_cut * r_cut - 1e-12:
            stencil.append(off)

    cell_lookup = {int(f): i for i, f in enumerate(uniq_c)}
    nbr_lists: list[list[int]] = [[] for _ in range(n_cells)]
    for off in stencil:
        s_coords = cell_ijk + np.array(off, dtype=np.int64)[None, :]
        valid = np.all((s_coords >= 0) & (s_coords < n_c), axis=1)
        t_cand = np.where(valid)[0]
        if len(t_cand) == 0:
            continue
        s_flat = s_coords[t_cand] @ strides
        for tc, sf in zip(t_cand, s_flat, strict=False):
            sc = cell_lookup.get(int(sf), -1)
            if sc >= 0:
                nbr_lists[int(tc)].append(sc)

    csrc_chunks: list[np.ndarray] = []
    csrc_counts = np.empty(n_cells, dtype=np.int32)
    r_cut2 = r_cut * r_cut
    for tc in range(n_cells):
        t0_c, t1_c = int(cell_offsets[tc]), int(cell_offsets[tc + 1])
        t_lo = pts_c[t0_c:t1_c].min(axis=0)
        t_hi = pts_c[t0_c:t1_c].max(axis=0)
        parts = [
            np.arange(cell_offsets[sc], cell_offsets[sc + 1], dtype=np.int32)
            for sc in nbr_lists[tc]
        ]
        cand = np.concatenate(parts) if parts else np.empty(0, dtype=np.int32)
        if len(cand) > 0:
            pc = pts_c[cand]
            d_box = np.maximum(
                np.maximum(0.0, t_lo[None, :] - pc),
                np.maximum(0.0, pc - t_hi[None, :]),
            )
            cand = cand[np.sum(d_box * d_box, axis=1) < r_cut2]
        csrc_chunks.append(cand)
        csrc_counts[tc] = len(cand)

    csrc_offsets = np.zeros(n_cells + 1, dtype=np.int32)
    csrc_offsets[1:] = np.cumsum(csrc_counts)
    csrc_flat = (
        np.ascontiguousarray(np.concatenate(csrc_chunks), dtype=np.int32)
        if csrc_chunks
        else np.empty(0, dtype=np.int32)
    )
    pts_axes = tuple(np.ascontiguousarray(pts_c[:, a]) for a in range(dim))
    return SubCellGrid(
        dim=dim,
        n_cells=n_cells,
        stencil_len=len(stencil),
        order_c=order_c,
        inv_order_c=inv_order_c,
        cell_offsets=cell_offsets,
        pts_axes=pts_axes,
        cell_src_rows=Rows(csrc_flat, offsets=csrc_offsets),
    )


# ---------------------------------------------------------------------------
# 3. Calibrated Auto Crossover Selection
# ---------------------------------------------------------------------------


def select_list1_mode(
    dim: int,
    avg_leaf_density: float,
    tol: float,
    *,
    kernel_type: KernelKind = "laplace",
) -> Literal["proxy_windowed", "direct_p2p"]:
    """Select ``"proxy_windowed"`` vs ``"direct_p2p"`` from calibrated crossovers.

    Crossovers reflect real AVX-512 roofline measurements:

    - In 3D Laplace: ``s* ≈ 40`` at ``tol=1e-3``, ``s* ≈ 120`` at ``tol=1e-6``,
      ``s* ≈ 280`` at ``tol=1e-9``.
    - For Yukawa and Helmholtz (expensive transcendental direct P2P vs purely
      real Horner micro-core P2P), crossovers drop by roughly :math:`2.5\\times`.
    - In 1D and 2D, modal proxy matrices are tiny (:math:`q` / :math:`q^2`),
      so crossovers are lower (:math:`s^* \\approx 24`--``80``).
    """
    digits = max(2.0, -math.log10(max(tol, 1e-14)))
    if dim == 3:
        if digits <= 3.5:
            s_star = 40.0
        elif digits <= 6.5:
            s_star = 120.0
        else:
            s_star = 280.0
    elif dim == 2:
        if digits <= 3.5:
            s_star = 24.0
        elif digits <= 6.5:
            s_star = 56.0
        else:
            s_star = 120.0
    else:
        s_star = 24.0

    if kernel_type in ("yukawa", "helmholtz"):
        s_star *= 0.45

    return "proxy_windowed" if avg_leaf_density >= s_star else "direct_p2p"


# ---------------------------------------------------------------------------
# 4. Proxy-Volume List-1 Plan Builder & Execution (loopty-c & opencl)
# ---------------------------------------------------------------------------


def _pack_orbit_real_block(
    t_mat: np.ndarray,
    par_slices: list[tuple[int, int]],
    *,
    is_self: bool,
    svd_tol: float,
) -> dict[str, Any]:
    """Pack a single canonical orbit matrix (self parity blocks or Orbit-SVD)."""
    n_m = t_mat.shape[0]
    if is_self:
        blocks = []
        for s0, s1 in par_slices:
            bsz = s1 - s0
            n_pad = ((bsz + 15) // 16) * 16
            b_pad = np.zeros((bsz, n_pad), dtype=np.float64)
            b_pad[:, :bsz] = t_mat[s0:s1, s0:s1].T
            blocks.append((bsz, n_pad, np.ascontiguousarray(b_pad)))
        return {"kind": "parity_self", "slices": par_slices, "blocks_t": blocks}

    u_mat, s_vals, vt_mat = np.linalg.svd(t_mat, full_matrices=False)
    s0_val = float(s_vals[0]) if len(s_vals) > 0 and s_vals[0] > 0.0 else 1.0
    rank = max(1, int(np.sum(s_vals > svd_tol * s0_val)))
    r_pad = ((rank + 15) // 16) * 16
    m_pad = ((n_m + 15) // 16) * 16
    v_pad = np.zeros((n_m, r_pad), dtype=np.float64)
    v_pad[:, :rank] = vt_mat[:rank, :].T
    us_pad = np.zeros((r_pad, m_pad), dtype=np.float64)
    us_pad[:rank, :n_m] = (u_mat[:, :rank] * s_vals[None, :rank]).T
    return {
        "kind": "svd",
        "rank": rank,
        "r_pad": r_pad,
        "m_pad": m_pad,
        "V_pad": np.ascontiguousarray(v_pad),
        "US_pad": np.ascontiguousarray(us_pad),
    }


def build_proxy_list1_plan(
    partition: BoxPartition,
    *,
    tol: float = 1e-6,
    kernel_type: KernelKind = "laplace",
    param: float = 0.0,
    window_kind: WindowKind = "pswf0",
    r_cut_ratio: float | None = None,
    q_ord: int | None = None,
    beta: float | None = None,
    poly_deg: int | None = None,
    sub_div: int = 2,
) -> ProxyWindowedList1Plan:
    """Build :math:`B_d` Orbit-SVD smooth tables and micro-core sub-cells."""
    t0 = time.perf_counter()
    dim = partition.dim
    h = partition.h
    sel = select_window_parameters(
        dim,
        tol,
        kernel_type=kernel_type,
        param_h=abs(param) * h,
        window_kind=window_kind,
    )
    eff_rcut_ratio = sel.r_cut_ratio if r_cut_ratio is None else float(r_cut_ratio)
    eff_q = sel.q_ord if q_ord is None else int(q_ord)
    eff_beta = sel.beta if beta is None else float(beta)
    eff_deg = sel.poly_deg if poly_deg is None else int(poly_deg)
    r_cut = eff_rcut_ratio * h

    win = build_window_split(
        dim=dim,
        kernel_type=kernel_type,
        r_cut=r_cut,
        window_kind=window_kind,
        beta=eff_beta,
        param=param,
        poly_deg=eff_deg,
    )

    modes = build_ball_modes(dim, eff_q)
    mode_axes = tuple(
        np.ascontiguousarray(modes[:, a], dtype=np.int32) for a in range(dim)
    )

    par = np.zeros(len(modes), dtype=np.int64)
    for a in range(dim):
        par = (par << 1) | (modes[:, a] & 1)
    par_slices: list[tuple[int, int]] = []
    for p in range(1 << dim):
        idx = np.where(par == p)[0]
        if len(idx) > 0:
            par_slices.append((int(idx[0]), int(idx[-1]) + 1))

    # Canonical B_d orbits: (0,..0), (1,0,..), ..., (1,..1) -> only d + 1 orbits!
    canon_reps = [tuple([1] * k + [0] * (dim - k)) for k in range(dim + 1)]
    nodes_1d = np.asarray(chebpts1(eff_q), dtype=np.float64)
    meshes = np.meshgrid(*([nodes_1d] * dim), indexing="ij")
    grid0 = 0.5 * h * np.stack([m.ravel() for m in meshes], axis=-1)

    svd_tol = 0.25 * tol
    canon_ops: dict[tuple[int, ...], dict[str, Any]] = {}
    for canon in canon_reps:
        grid1 = grid0 + h * np.array(canon, dtype=np.float64)[None, :]
        dist = np.linalg.norm(grid0[:, None, :] - grid1[None, :, :], axis=-1)
        t_nodal = win.eval_smooth(dist)
        is_self = all(c == 0 for c in canon)
        if win.is_complex:
            t_re = _project_nodal_to_modes(np.real(t_nodal), dim, eff_q, modes)
            t_im = _project_nodal_to_modes(np.imag(t_nodal), dim, eff_q, modes)
            canon_ops[canon] = {
                "is_complex": True,
                "re": _pack_orbit_real_block(
                    t_re, par_slices, is_self=is_self, svd_tol=svd_tol
                ),
                "im": _pack_orbit_real_block(
                    t_im, par_slices, is_self=is_self, svd_tol=svd_tol
                ),
            }
        else:
            t_re = _project_nodal_to_modes(
                np.asarray(t_nodal, dtype=np.float64), dim, eff_q, modes
            )
            canon_ops[canon] = {
                "is_complex": False,
                "re": _pack_orbit_real_block(
                    t_re, par_slices, is_self=is_self, svd_tol=svd_tol
                ),
            }

    zero_off = (0,) * dim
    canon_groups: dict[tuple[int, ...], list[dict[str, Any]]] = {
        c: [] for c in canon_reps if c != zero_off
    }
    for off, (s_idx, t_idx) in partition.offset_pairs.items():
        if off == zero_off or len(s_idx) == 0:
            continue
        canon, perm, signs = canonical_bd_offset(off)
        fp, fs, ip, isg = _mode_perm_and_signs(modes, perm, signs)
        canon_groups[canon].append(
            {
                "off": off,
                "s_idx": s_idx,
                "t_idx": t_idx,
                "fwd_perm": fp,
                "fwd_sgn": fs,
                "inv_perm": ip,
                "inv_sgn": isg,
            }
        )

    subcell = _build_subcell_grid(partition, r_cut=r_cut, sub_div=sub_div)
    setup_ms = (time.perf_counter() - t0) * 1e3

    return ProxyWindowedList1Plan(
        dim=dim,
        tol=float(tol),
        r_cut=float(r_cut),
        q_ord=int(eff_q),
        window=win,
        modes=modes,
        mode_axes=mode_axes,
        canon_ops=canon_ops,
        canon_groups=canon_groups,
        subcell=subcell,
        setup_ms=setup_ms,
    )


def _run_gemm_c(mat_a: np.ndarray, mat_b: np.ndarray, mat_c: np.ndarray) -> None:
    """Execute register-tiled AVX-512 Loopty GEMM with clean tail fallback."""
    m_rows, k_cols = mat_a.shape
    _, n_cols = mat_b.shape
    tm, tn = 6, 16
    if m_rows >= tm and n_cols >= tn and (n_cols % tn == 0):
        n_g = m_rows // tm
        m_main = n_g * tm
        n_gn = n_cols // tn
        compile_tiled_gemm_c("float64", tm, tn)(
            n_gn,
            mat_a[:m_main].reshape(n_g, tm, k_cols),
            mat_b,
            mat_c[:m_main].reshape(n_g, tm, n_cols),
        )
        if m_main < m_rows:
            compile_dense_gemm_c("float64")(mat_a[m_main:], mat_b, mat_c[m_main:])
    else:
        compile_dense_gemm_c("float64")(mat_a, mat_b, mat_c)


def _run_gemm_opencl(
    queue: cl.CommandQueue, transform: str, mat_a: np.ndarray, mat_b: np.ndarray
) -> np.ndarray:
    """Execute Loopty OpenCL dense GEMM on *queue*."""
    m_rows, _ = mat_a.shape
    _, n_cols = mat_b.shape
    a_dev = to_cl(queue, mat_a)
    b_dev = to_cl(queue, mat_b)
    c_dev = cla.empty(queue, (m_rows, n_cols), dtype=np.float64)
    evt = launch_opencl_2d(
        unified_dense_gemm_schedule,
        queue,
        transform,
        n_cols,
        m_rows,
        np.dtype(np.float64),
        {"mat_a": a_dev, "mat_b": b_dev, "mat_c": c_dev},
    )
    evt.wait()
    return np.asarray(to_host(queue, c_dev), dtype=np.float64)


def _apply_real_smooth_orbits(
    q_modes: np.ndarray,
    plan: ProxyWindowedList1Plan,
    op_key: Literal["re", "im"],
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
) -> np.ndarray:
    """Apply all canonical :math:`B_d` smooth List-1 orbits to a real modal array."""
    n_boxes, n_m = q_modes.shape
    u_modes = np.zeros((n_boxes, n_m), dtype=np.float64)
    zero_off = (0,) * plan.dim
    self_op = plan.canon_ops[zero_off][op_key]

    if backend == "loopty-c":
        for (s0, s1), (bsz, n_pad, blk_pad) in zip(
            self_op["slices"], self_op["blocks_t"], strict=False
        ):
            q_sub = np.ascontiguousarray(q_modes[:, s0:s1])
            u_pad = np.empty((n_boxes, n_pad), dtype=np.float64)
            _run_gemm_c(q_sub, blk_pad, u_pad)
            u_modes[:, s0:s1] += u_pad[:, :bsz]

        gather_c = compile_orbit_gather_c("float64")
        scatter_c = compile_orbit_scatter_c("float64")
        for canon, ops in plan.canon_groups.items():
            if not ops:
                continue
            cop = plan.canon_ops[canon][op_key]
            tot_pairs = sum(len(op["s_idx"]) for op in ops)
            x_panel = np.empty((tot_pairs, n_m), dtype=np.float64)
            off_p = 0
            slices_p = []
            for op in ops:
                np_i = len(op["s_idx"])
                gather_c(
                    q_modes,
                    op["s_idx"],
                    op["fwd_perm"],
                    op["fwd_sgn"],
                    x_panel[off_p : off_p + np_i],
                )
                slices_p.append((off_p, off_p + np_i, op))
                off_p += np_i
            z_panel = np.empty((tot_pairs, cop["r_pad"]), dtype=np.float64)
            y_panel = np.empty((tot_pairs, cop["m_pad"]), dtype=np.float64)
            _run_gemm_c(x_panel, cop["V_pad"], z_panel)
            _run_gemm_c(z_panel, cop["US_pad"], y_panel)
            y_unpad = np.ascontiguousarray(y_panel[:, :n_m])
            for p0, p1, op in slices_p:
                scatter_c(
                    y_unpad[p0:p1],
                    op["t_idx"],
                    op["inv_perm"],
                    op["inv_sgn"],
                    u_modes,
                )
        return u_modes

    # backend == "opencl"
    assert queue is not None
    dt = np.dtype(np.float64)
    for (s0, s1), (bsz, _, blk_pad) in zip(
        self_op["slices"], self_op["blocks_t"], strict=False
    ):
        q_sub = np.ascontiguousarray(q_modes[:, s0:s1])
        u_pad = _run_gemm_opencl(queue, transform, q_sub, blk_pad)
        u_modes[:, s0:s1] += u_pad[:, :bsz]

    q_dev = to_cl(queue, q_modes)
    u_dev = to_cl(queue, u_modes)
    for canon, ops in plan.canon_groups.items():
        if not ops:
            continue
        cop = plan.canon_ops[canon][op_key]
        v_dev = to_cl(queue, cop["V_pad"])
        us_dev = to_cl(queue, cop["US_pad"])
        for op in ops:
            np_i = len(op["s_idx"])
            x_dev = cla.empty(queue, (np_i, n_m), dtype=dt)
            e1 = launch_opencl_2d(
                unified_orbit_gather_schedule,
                queue,
                transform,
                n_m,
                np_i,
                dt,
                {
                    "q_in": q_dev,
                    "sbox_idx": to_cl(queue, op["s_idx"]),
                    "perm": to_cl(queue, op["fwd_perm"]),
                    "sgn": to_cl(queue, op["fwd_sgn"]),
                    "x_pack": x_dev,
                },
            )
            e1.wait()
            z_dev = cla.empty(queue, (np_i, cop["r_pad"]), dtype=dt)
            e2 = launch_opencl_2d(
                unified_dense_gemm_schedule,
                queue,
                transform,
                cop["r_pad"],
                np_i,
                dt,
                {"mat_a": x_dev, "mat_b": v_dev, "mat_c": z_dev},
            )
            e2.wait()
            y_dev = cla.empty(queue, (np_i, cop["m_pad"]), dtype=dt)
            e3 = launch_opencl_2d(
                unified_dense_gemm_schedule,
                queue,
                transform,
                cop["m_pad"],
                np_i,
                dt,
                {"mat_a": z_dev, "mat_b": us_dev, "mat_c": y_dev},
            )
            e3.wait()
            y_unpad = to_cl(queue, np.asarray(to_host(queue, y_dev))[:, :n_m])
            e4 = launch_opencl_2d(
                unified_orbit_scatter_schedule,
                queue,
                transform,
                n_m,
                np_i,
                dt,
                {
                    "y_pack": y_unpad,
                    "tbox_idx": to_cl(queue, op["t_idx"]),
                    "inv_perm": to_cl(queue, op["inv_perm"]),
                    "inv_sgn": to_cl(queue, op["inv_sgn"]),
                    "u_out": u_dev,
                },
            )
            e4.wait()
    return np.asarray(to_host(queue, u_dev), dtype=np.float64)


def _run_anterp_real(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    w_real: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
) -> np.ndarray:
    """Anterpolate a real point-weight array onto leaf Chebyshev modes."""
    dim = partition.dim
    n_boxes = partition.n_boxes
    n_m = len(plan.modes)
    inv_hh = 2.0 / partition.h
    q_out = np.empty((n_boxes, n_m), dtype=np.float64)

    if backend == "loopty-c":
        fn = compile_anterpolate_c(dim, plan.q_ord, "float64")
        ax_rows = [
            Rows(a, offsets=partition.box_offsets) for a in partition.pts_axes
        ]
        w_rows = Rows(w_real, offsets=partition.box_offsets)
        if dim == 1:
            fn(
                ax_rows[0],
                w_rows,
                partition.box_centers,
                plan.mode_axes[0],
                inv_hh,
                q_out,
            )
        elif dim == 2:
            fn(
                ax_rows[0],
                ax_rows[1],
                w_rows,
                partition.box_centers,
                plan.mode_axes[0],
                plan.mode_axes[1],
                inv_hh,
                q_out,
            )
        else:
            fn(
                ax_rows[0],
                ax_rows[1],
                ax_rows[2],
                w_rows,
                partition.box_centers,
                plan.mode_axes[0],
                plan.mode_axes[1],
                plan.mode_axes[2],
                inv_hh,
                q_out,
            )
        return q_out

    assert queue is not None
    dt = np.dtype(np.float64)
    offs_dev = to_cl(queue, partition.box_offsets)
    q_dev = cla.empty(queue, (n_boxes, n_m), dtype=dt)
    args: dict[str, Any] = {
        "pts_x": Rows(to_cl(queue, partition.pts_axes[0]), offsets=offs_dev),
        "weights": Rows(to_cl(queue, w_real), offsets=offs_dev),
        "box_centers": to_cl(queue, partition.box_centers),
        "mode_ix": to_cl(queue, plan.mode_axes[0]),
        "inv_half_h": np.float64(inv_hh),
        "q_out": q_dev,
    }
    if dim >= 2:
        args["pts_y"] = Rows(to_cl(queue, partition.pts_axes[1]), offsets=offs_dev)
        args["mode_iy"] = to_cl(queue, plan.mode_axes[1])
    if dim == 3:
        args["pts_z"] = Rows(to_cl(queue, partition.pts_axes[2]), offsets=offs_dev)
        args["mode_iz"] = to_cl(queue, plan.mode_axes[2])
    evt = launch_opencl_2d(
        lambda tk, wg=32, owg=1: unified_anterpolate_schedule(
            dim, plan.q_ord, tk, wg, owg
        ),
        queue,
        transform,
        n_m,
        n_boxes,
        dt,
        args,
    )
    evt.wait()
    return np.asarray(to_host(queue, q_dev), dtype=np.float64)


def _run_interp_real(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    w_real: np.ndarray,
    u_modes: np.ndarray,
    k_zero: float,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
) -> np.ndarray:
    """Interpolate real leaf Chebyshev modal potentials back to points."""
    dim = partition.dim
    n_pts = len(w_real)
    inv_hh = 2.0 / partition.h
    pot_out = np.empty(n_pts, dtype=np.float64)
    u_modes_t = np.ascontiguousarray(u_modes.T, dtype=np.float64)
    c_axes = [
        np.ascontiguousarray(partition.box_centers[:, a], dtype=np.float64)
        for a in range(dim)
    ]

    if backend == "loopty-c":
        fn = compile_interpolate_c(dim, plan.q_ord, "float64")
        ax_rows = [
            Rows(a, offsets=partition.box_offsets) for a in partition.pts_axes
        ]
        w_rows = Rows(w_real, offsets=partition.box_offsets)
        p_rows = Rows(pot_out, offsets=partition.box_offsets)
        if dim == 1:
            fn(
                ax_rows[0],
                w_rows,
                c_axes[0],
                plan.mode_axes[0],
                inv_hh,
                k_zero,
                u_modes_t,
                p_rows,
            )
        elif dim == 2:
            fn(
                ax_rows[0],
                ax_rows[1],
                w_rows,
                c_axes[0],
                c_axes[1],
                plan.mode_axes[0],
                plan.mode_axes[1],
                inv_hh,
                k_zero,
                u_modes_t,
                p_rows,
            )
        else:
            fn(
                ax_rows[0],
                ax_rows[1],
                ax_rows[2],
                w_rows,
                c_axes[0],
                c_axes[1],
                c_axes[2],
                plan.mode_axes[0],
                plan.mode_axes[1],
                plan.mode_axes[2],
                inv_hh,
                k_zero,
                u_modes_t,
                p_rows,
            )
        return pot_out

    assert queue is not None
    dt = np.dtype(np.float64)
    offs_dev = to_cl(queue, partition.box_offsets)
    pot_dev = cla.empty(queue, (n_pts,), dtype=dt)
    args: dict[str, Any] = {
        "pts_x": Rows(to_cl(queue, partition.pts_axes[0]), offsets=offs_dev),
        "weights": Rows(to_cl(queue, w_real), offsets=offs_dev),
        "box_cx": to_cl(queue, c_axes[0]),
        "mode_ix": to_cl(queue, plan.mode_axes[0]),
        "inv_half_h": np.float64(inv_hh),
        "k_smooth_zero": np.float64(k_zero),
        "u_modes_t": to_cl(queue, u_modes_t),
        "pot_out": Rows(pot_dev, offsets=offs_dev),
    }
    if dim >= 2:
        args["pts_y"] = Rows(to_cl(queue, partition.pts_axes[1]), offsets=offs_dev)
        args["box_cy"] = to_cl(queue, c_axes[1])
        args["mode_iy"] = to_cl(queue, plan.mode_axes[1])
    if dim == 3:
        args["pts_z"] = Rows(to_cl(queue, partition.pts_axes[2]), offsets=offs_dev)
        args["box_cz"] = to_cl(queue, c_axes[2])
        args["mode_iz"] = to_cl(queue, plan.mode_axes[2])
    tk = "cpu" if transform == "auto" else transform
    sched = unified_interpolate_schedule(dim, plan.q_ord, transform=tk)
    evt = launch_opencl_1d(sched, queue, dt, args)
    evt.wait()
    return np.asarray(to_host(queue, pot_dev), dtype=np.float64)


def _run_microcore_real(
    plan: ProxyWindowedList1Plan,
    w_real: np.ndarray,
    pot_in: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
) -> np.ndarray:
    """Add purely real short-range :math:`r < r_{\\mathrm{cut}}` Horner P2P."""
    sc = plan.subcell
    dim = plan.dim
    r_cut = plan.r_cut
    deg_p1 = len(plan.window.poly_coeffs)
    w_c = np.ascontiguousarray(w_real[sc.order_c], dtype=np.float64)
    pot_c = np.ascontiguousarray(pot_in[sc.order_c], dtype=np.float64)

    if backend == "loopty-c":
        fn = compile_microcore_short_c(dim, deg_p1, "float64")
        tx_rows = [Rows(a, offsets=sc.cell_offsets) for a in sc.pts_axes]
        pot_rows = Rows(pot_c, offsets=sc.cell_offsets)
        if dim == 1:
            fn(
                sc.pts_axes[0],
                w_c,
                tx_rows[0],
                sc.cell_src_rows,
                plan.window.poly_coeffs,
                r_cut * r_cut,
                1.0 / r_cut,
                pot_rows,
            )
        elif dim == 2:
            assert plan.window.poly_coeffs_aux is not None
            fn(
                sc.pts_axes[0],
                sc.pts_axes[1],
                w_c,
                tx_rows[0],
                tx_rows[1],
                sc.cell_src_rows,
                plan.window.poly_coeffs,
                plan.window.poly_coeffs_aux,
                r_cut * r_cut,
                1.0 / (r_cut * r_cut),
                -1.0 / (4.0 * math.pi),
                pot_rows,
            )
        else:
            fn(
                sc.pts_axes[0],
                sc.pts_axes[1],
                sc.pts_axes[2],
                w_c,
                tx_rows[0],
                tx_rows[1],
                tx_rows[2],
                sc.cell_src_rows,
                plan.window.poly_coeffs,
                r_cut * r_cut,
                1.0 / r_cut,
                1.0 / (4.0 * math.pi),
                pot_rows,
            )
        return np.ascontiguousarray(pot_c[sc.inv_order_c], dtype=np.float64)

    assert queue is not None
    dt = np.dtype(np.float64)
    offs_dev = to_cl(queue, sc.cell_offsets)
    csrc_dev = Rows(
        to_cl(queue, np.asarray(sc.cell_src_rows.values)),
        offsets=to_cl(queue, np.asarray(sc.cell_src_rows.offsets)),
    )
    pot_dev = to_cl(queue, pot_c)
    sx_dev = [to_cl(queue, a) for a in sc.pts_axes]
    args: dict[str, Any] = {
        "src_x": sx_dev[0],
        "src_w": to_cl(queue, w_c),
        "tgt_x": Rows(sx_dev[0], offsets=offs_dev),
        "cell_src": csrc_dev,
        "r_cut2": np.float64(r_cut * r_cut),
        "pot_io": Rows(pot_dev, offsets=offs_dev),
    }
    if dim == 1:
        args["poly_c"] = to_cl(queue, plan.window.poly_coeffs)
        args["inv_rcut"] = np.float64(1.0 / r_cut)
    elif dim == 2:
        assert plan.window.poly_coeffs_aux is not None
        args["src_y"] = sx_dev[1]
        args["tgt_y"] = Rows(sx_dev[1], offsets=offs_dev)
        args["poly_log"] = to_cl(queue, plan.window.poly_coeffs)
        args["poly_reg"] = to_cl(queue, plan.window.poly_coeffs_aux)
        args["inv_rcut2"] = np.float64(1.0 / (r_cut * r_cut))
        args["neg_inv_4pi"] = np.float64(-1.0 / (4.0 * math.pi))
    else:
        args["src_y"] = sx_dev[1]
        args["src_z"] = sx_dev[2]
        args["tgt_y"] = Rows(sx_dev[1], offsets=offs_dev)
        args["tgt_z"] = Rows(sx_dev[2], offsets=offs_dev)
        args["poly_c"] = to_cl(queue, plan.window.poly_coeffs)
        args["inv_rcut"] = np.float64(1.0 / r_cut)
        args["inv_4pi"] = np.float64(1.0 / (4.0 * math.pi))
    tk = "cpu" if transform == "auto" else transform
    sched = unified_microcore_short_schedule(dim, deg_p1, transform=tk)
    evt = launch_opencl_1d(sched, queue, dt, args)
    evt.wait()
    pot_host = np.asarray(to_host(queue, pot_dev), dtype=np.float64)
    return np.ascontiguousarray(pot_host[sc.inv_order_c], dtype=np.float64)


def apply_proxy_list1(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    weights_sorted: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"] = "loopty-c",
    queue: cl.CommandQueue | None = None,
    transform: str = "auto",
    exclude_self: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate List-1 potentials via Windowed Proxy-Volume + Micro-Core Short P2P.

    Handles both real (Laplace/Yukawa) and complex (Helmholtz or complex
    weights) problems.  Even for complex Helmholtz, the short-range micro-core
    kernel is purely real.
    """
    is_cplx_w = bool(np.iscomplexobj(weights_sorted))
    is_cplx_k = plan.window.is_complex
    k_zero_val = plan.window.k_smooth_zero if exclude_self else 0.0

    t0 = time.perf_counter()
    w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
    q_re = _run_anterp_real(
        partition, plan, w_re, backend=backend, queue=queue, transform=transform
    )
    w_im = (
        np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64)
        if is_cplx_w
        else None
    )
    q_im = (
        _run_anterp_real(
            partition, plan, w_im, backend=backend, queue=queue, transform=transform
        )
        if w_im is not None
        else None
    )
    t1 = time.perf_counter()

    # Smooth B_d orbits: (K_re + i K_im) (Q_re + i Q_im)
    u_re = _apply_real_smooth_orbits(
        q_re, plan, "re", backend=backend, queue=queue, transform=transform
    )
    u_im: np.ndarray | None = None
    if is_cplx_k:
        u_im = _apply_real_smooth_orbits(
            q_re, plan, "im", backend=backend, queue=queue, transform=transform
        )
    if q_im is not None:
        u_im_from_re = _apply_real_smooth_orbits(
            q_im, plan, "re", backend=backend, queue=queue, transform=transform
        )
        u_im = u_im_from_re if u_im is None else (u_im + u_im_from_re)
        if is_cplx_k:
            u_re = u_re - _apply_real_smooth_orbits(
                q_im, plan, "im", backend=backend, queue=queue, transform=transform
            )
    t2 = time.perf_counter()

    # Interpolate + analytic self-subtraction K_smooth(0) * w
    kz_re = float(np.real(k_zero_val))
    kz_im = float(np.imag(k_zero_val))
    pot_re = _run_interp_real(
        partition,
        plan,
        w_re,
        u_re,
        kz_re,
        backend=backend,
        queue=queue,
        transform=transform,
    )
    if w_im is not None and kz_im != 0.0:
        pot_re = pot_re + kz_im * w_im

    pot_im: np.ndarray | None = None
    if u_im is not None:
        pot_im = _run_interp_real(
            partition,
            plan,
            w_re if w_im is None else w_im,
            u_im,
            kz_im if w_im is None else kz_re,
            backend=backend,
            queue=queue,
            transform=transform,
        )
        if w_im is not None and kz_im != 0.0:
            pot_im = pot_im - kz_im * w_re
    t3 = time.perf_counter()

    # Micro-core short-range P2P (purely real kernel!)
    pot_re = _run_microcore_real(
        plan, w_re, pot_re, backend=backend, queue=queue, transform=transform
    )
    if w_im is not None:
        assert pot_im is not None
        pot_im = _run_microcore_real(
            plan, w_im, pot_im, backend=backend, queue=queue, transform=transform
        )
    t4 = time.perf_counter()

    pot = (pot_re + 1j * pot_im) if pot_im is not None else pot_re
    stages = {
        "anterp_ms": (t1 - t0) * 1e3,
        "smooth_orbit_ms": (t2 - t1) * 1e3,
        "interp_ms": (t3 - t2) * 1e3,
        "micro_p2p_ms": (t4 - t3) * 1e3,
        "total_list1_ms": (t4 - t0) * 1e3,
    }
    return pot, stages


# ---------------------------------------------------------------------------
# 5. Direct 3^d-Box List-1 P2P Evaluator (loopty-c & opencl)
# ---------------------------------------------------------------------------


def apply_direct_list1(
    partition: BoxPartition,
    weights_sorted: np.ndarray,
    *,
    kernel_type: KernelKind = "laplace",
    param: float = 0.0,
    backend: Literal["loopty-c", "opencl"] = "loopty-c",
    queue: cl.CommandQueue | None = None,
    transform: str = "auto",
) -> tuple[np.ndarray, float]:
    """Evaluate exact direct :math:`3^d`-box List-1 P2P interactions."""
    t0 = time.perf_counter()
    dim = partition.dim
    n_pts = len(weights_sorted)
    is_cplx_w = bool(np.iscomplexobj(weights_sorted))

    # 2D Yukawa/Helmholtz and 1D Helmholtz use Bessel/complex free-space eval per box
    if (dim == 2 and kernel_type in ("yukawa", "helmholtz")) or (
        dim == 1 and kernel_type == "helmholtz"
    ):
        is_cplx_out = is_cplx_w or kernel_type == "helmholtz"
        pot = np.zeros(n_pts, dtype=np.complex128 if is_cplx_out else np.float64)
        pts = partition.pts_sorted
        bsrc_vals = np.asarray(partition.box_src_rows.values)
        bsrc_offs = np.asarray(partition.box_src_rows.offsets)
        for b in range(partition.n_boxes):
            t0_b, t1_b = (
                int(partition.box_offsets[b]),
                int(partition.box_offsets[b + 1]),
            )
            s_idx = bsrc_vals[int(bsrc_offs[b]) : int(bsrc_offs[b + 1])]
            if t0_b == t1_b or len(s_idx) == 0:
                continue
            diff = pts[t0_b:t1_b, None, :] - pts[None, s_idx, :]
            dist = np.linalg.norm(diff, axis=-1)
            nz = dist > 1e-14
            safe = np.where(nz, dist, 1.0)
            k_mat = np.where(
                nz,
                eval_free_space_kernel(
                    safe, dim=dim, kernel_type=kernel_type, param=param
                ),
                0.0,
            )
            pot[t0_b:t1_b] = k_mat @ weights_sorted[s_idx]
        return pot, (time.perf_counter() - t0) * 1e3

    kernel_id = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]

    def _run_real_w(w_real: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        pot_re = np.empty(n_pts, dtype=np.float64)
        pot_im = (
            np.empty(n_pts, dtype=np.float64)
            if (dim == 3 and kernel_id == 2)
            else None
        )
        if backend == "loopty-c":
            fn = compile_direct_p2p_c(dim, kernel_id, "float64")
            tx_rows = [
                Rows(a, offsets=partition.box_offsets) for a in partition.pts_axes
            ]
            p_re_rows = Rows(pot_re, offsets=partition.box_offsets)
            if dim == 1:
                fn(
                    partition.pts_axes[0],
                    w_real,
                    tx_rows[0],
                    partition.box_src_rows,
                    float(param),
                    p_re_rows,
                )
            elif dim == 2:
                fn(
                    partition.pts_axes[0],
                    partition.pts_axes[1],
                    w_real,
                    tx_rows[0],
                    tx_rows[1],
                    partition.box_src_rows,
                    -1.0 / (4.0 * math.pi),
                    p_re_rows,
                )
            else:
                p_im_arr = (
                    np.empty(n_pts, dtype=np.float64) if pot_im is None else pot_im
                )
                fn(
                    partition.pts_axes[0],
                    partition.pts_axes[1],
                    partition.pts_axes[2],
                    w_real,
                    tx_rows[0],
                    tx_rows[1],
                    tx_rows[2],
                    partition.box_src_rows,
                    float(param),
                    1.0 / (4.0 * math.pi),
                    p_re_rows,
                    Rows(p_im_arr, offsets=partition.box_offsets),
                )
            return pot_re, pot_im

        assert queue is not None
        dt = np.dtype(np.float64)
        offs_dev = to_cl(queue, partition.box_offsets)
        bsrc_dev = Rows(
            to_cl(queue, np.asarray(partition.box_src_rows.values)),
            offsets=to_cl(queue, np.asarray(partition.box_src_rows.offsets)),
        )
        sx_dev = [to_cl(queue, a) for a in partition.pts_axes]
        p_re_dev = cla.empty(queue, (n_pts,), dtype=dt)
        args: dict[str, Any] = {
            "src_x": sx_dev[0],
            "src_w": to_cl(queue, w_real),
            "tgt_x": Rows(sx_dev[0], offsets=offs_dev),
            "box_src": bsrc_dev,
        }
        p_im_dev = None
        if dim == 1:
            args["param"] = np.float64(param)
            args["pot_out"] = Rows(p_re_dev, offsets=offs_dev)
        elif dim == 2:
            args["src_y"] = sx_dev[1]
            args["tgt_y"] = Rows(sx_dev[1], offsets=offs_dev)
            args["neg_inv_4pi"] = np.float64(-1.0 / (4.0 * math.pi))
            args["pot_out"] = Rows(p_re_dev, offsets=offs_dev)
        else:
            p_im_dev = cla.empty(queue, (n_pts,), dtype=dt)
            args["src_y"] = sx_dev[1]
            args["src_z"] = sx_dev[2]
            args["tgt_y"] = Rows(sx_dev[1], offsets=offs_dev)
            args["tgt_z"] = Rows(sx_dev[2], offsets=offs_dev)
            args["param"] = np.float64(param)
            args["inv_4pi"] = np.float64(1.0 / (4.0 * math.pi))
            args["pot_re"] = Rows(p_re_dev, offsets=offs_dev)
            args["pot_im"] = Rows(p_im_dev, offsets=offs_dev)
        tk = "cpu" if transform == "auto" else transform
        sched = unified_direct_p2p_schedule(dim, kernel_id, transform=tk)
        evt = launch_opencl_1d(sched, queue, dt, args)
        evt.wait()
        out_re = np.asarray(to_host(queue, p_re_dev), dtype=np.float64)
        out_im = (
            np.asarray(to_host(queue, p_im_dev), dtype=np.float64)
            if (p_im_dev is not None and kernel_id == 2)
            else None
        )
        return out_re, out_im

    w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
    p_re, p_im = _run_real_w(w_re)
    if is_cplx_w:
        w_im = np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64)
        q_re, q_im = _run_real_w(w_im)
        if p_im is not None and q_im is not None:
            out = (p_re - q_im) + 1j * (p_im + q_re)
        else:
            out = p_re + 1j * q_re
    else:
        out = (p_re + 1j * p_im) if p_im is not None else p_re
    return out, (time.perf_counter() - t0) * 1e3


__all__ = [
    "VALID_LIST1_MODES",
    "BoxPartition",
    "List1Mode",
    "ProxyWindowedList1Plan",
    "SubCellGrid",
    "apply_direct_list1",
    "apply_proxy_list1",
    "build_ball_modes",
    "build_box_partition",
    "build_proxy_list1_plan",
    "canonical_bd_offset",
    "select_list1_mode",
]
