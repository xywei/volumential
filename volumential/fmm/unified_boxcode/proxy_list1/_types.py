# SPDX-License-Identifier: MIT
"""Core dataclasses, constants, and lazy OpenCL loader for List-1 evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from loopty import Rows

from volumential.fmm.unified_boxcode.windows import WindowSplitSpec


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL List-1 ops."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


List1Mode = Literal["auto", "proxy_windowed", "direct_p2p"]

#: Valid List-1 execution strategies.
VALID_LIST1_MODES: frozenset[str] = frozenset(
    {"auto", "proxy_windowed", "direct_p2p"}
)

#: Maximum dense proxy nodal grid size ``q_ord ** dim`` permitted during plan build.
MAX_PROXY_NODAL_POINTS: int = 4096


@dataclass(frozen=True)
class ChunkedPointGrid:
    """Zero-gather contiguous ``(n_chunks, blk)`` SoA layout for SIMD P2P.

    Parameters
    ----------
    dim:
        Spatial dimension (``1``, ``2``, or ``3``).
    blk:
        Static chunk lane width (multiple of 16 for AVX-512 FP64/FP32).
    n_chunks:
        Number of padded contiguous chunks.
    chunk_axes:
        Tuple of contiguous 2D arrays ``(cx, ...)`` each of shape
        ``(n_chunks, blk)``.
    chunk_nbrs:
        1-level :class:`loopty.Rows` mapping each target chunk to its
        neighbor source chunk indices (``Fin[n_chunks]``).
    pt_to_slot:
        Flat slot indices of length ``n_pts`` mapping sorted points into
        ``(n_chunks * blk,)`` for fast scatter/gather of weights and potentials.
    n_pairs_padded:
        Total number of evaluated ``(target, source)`` chunk-slot pairs
        (``sum_tc len(cnbrs[tc]) * blk * blk``).
    """

    dim: int
    blk: int
    n_chunks: int
    chunk_axes: tuple[np.ndarray, ...]
    chunk_nbrs: Rows
    pt_to_slot: np.ndarray
    n_pairs_padded: int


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
    pt_box:
        Box index of each sorted point, shape ``(n_pts,)`` (``int32``).
    box_pids:
        :class:`loopty.Rows` mapping ``(box, local_pt) -> sorted_pt_index``.
    box_centers:
        Non-empty leaf box centers of shape ``(n_boxes, dim)``.
    box_ijk:
        Integer grid coordinates of non-empty leaf boxes, shape ``(n_boxes, dim)``.
    direct_chunks:
        Contiguous :class:`ChunkedPointGrid` for zero-gather AVX-512 SIMD
        direct :math:`3^d`-box List-1 P2P.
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
    pt_box: np.ndarray
    box_pids: Rows
    box_centers: np.ndarray
    box_ijk: np.ndarray
    direct_chunks: ChunkedPointGrid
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
    micro_chunks:
        Contiguous :class:`ChunkedPointGrid` with exact chunk-bbox
        :math:`r < r_{\\mathrm{cut}}` pruning for zero-gather AVX-512 SIMD
        micro-core P2P.
    """

    dim: int
    n_cells: int
    stencil_len: int
    order_c: np.ndarray
    inv_order_c: np.ndarray
    cell_offsets: np.ndarray
    pts_axes: tuple[np.ndarray, ...]
    micro_chunks: ChunkedPointGrid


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
