# SPDX-License-Identifier: MIT
"""Dimension-generic 2D/3D point normalization, Morton codes, and box geometry.

Provides shared low-level geometric predicates, Morton/Z-order bit interleaving,
bounding-cube construction, and canonical List-2 offset/cone lookup tables for
adaptive quadtrees and octrees.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import numpy as np


PointsLayout = Literal["auto", "dxN", "Nxd", "2xN", "Nx2", "3xN", "Nx3"]


def normalize_points(
    pts: Any,
    *,
    dim: int | None = None,
    layout: PointsLayout = "auto",
    name: str = "sources",
) -> tuple[np.ndarray, int]:
    """Coerce *pts* to contiguous ``(dim, N)`` FP64 and return ``(arr, dim)``.

    Supports ``layout`` in ``{'auto', 'dxN', 'Nxd', '2xN', 'Nx2', '3xN', 'Nx3'}``.
    """
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}")
    rows, cols = arr.shape

    if layout in ("dxN", "2xN", "3xN"):
        req_dim = dim
        if layout == "2xN":
            req_dim = 2
        elif layout == "3xN":
            req_dim = 3
        if req_dim is not None:
            if rows != req_dim:
                raise ValueError(
                    f"{name} with layout={layout!r} must have shape "
                    f"({req_dim}, N), got {arr.shape}"
                )
            return np.ascontiguousarray(arr, dtype=np.float64), req_dim
        if rows not in (2, 3):
            raise ValueError(
                f"{name} with layout='dxN' must have shape (2|3, N), got {arr.shape}"
            )
        return np.ascontiguousarray(arr, dtype=np.float64), rows

    if layout in ("Nxd", "Nx2", "Nx3"):
        req_dim = dim
        if layout == "Nx2":
            req_dim = 2
        elif layout == "Nx3":
            req_dim = 3
        if req_dim is not None:
            if cols != req_dim:
                raise ValueError(
                    f"{name} with layout={layout!r} must have shape "
                    f"(N, {req_dim}), got {arr.shape}"
                )
            return np.ascontiguousarray(arr.T, dtype=np.float64), req_dim
        if cols not in (2, 3):
            raise ValueError(
                f"{name} with layout='Nxd' must have shape (N, 2|3), got {arr.shape}"
            )
        return np.ascontiguousarray(arr.T, dtype=np.float64), cols

    if layout != "auto":
        raise ValueError(
            f"unknown layout={layout!r}; expected 'auto', 'dxN', 'Nxd', "
            "'2xN', 'Nx2', '3xN', or 'Nx3'"
        )

    if dim is not None:
        if rows == dim:
            return np.ascontiguousarray(arr, dtype=np.float64), dim
        if cols == dim:
            return np.ascontiguousarray(arr.T, dtype=np.float64), dim
        raise ValueError(
            f"{name} must have shape ({dim}, N) or (N, {dim}), got {arr.shape}"
        )

    if rows in (2, 3) and cols not in (2, 3):
        return np.ascontiguousarray(arr, dtype=np.float64), rows
    if cols in (2, 3) and rows not in (2, 3):
        return np.ascontiguousarray(arr.T, dtype=np.float64), cols
    if rows in (2, 3):
        return np.ascontiguousarray(arr, dtype=np.float64), rows
    raise ValueError(
        f"cannot infer spatial dimension (2 or 3) from {name} shape {arr.shape}"
    )


def compute_bounding_cube(
    sources: np.ndarray,
    targets: np.ndarray | None = None,
    *,
    pad_rel: float = 1.0e-9,
    min_extent: float = 1.0,
    axis: int = 1,
) -> tuple[np.ndarray, float]:
    """Compute a padded cubic/square bounding box ``(root_center, root_extent)``.

    Parameters
    ----------
    sources:
        Point coordinate array of shape ``(dim, N)`` when ``axis == 1`` or
        ``(N, dim)`` when ``axis == 0``.
    targets:
        Optional second point array with the same coordinate layout as *sources*.
    pad_rel:
        Relative multiplicative safety margin added to the maximal side span.
    min_extent:
        Fallback side length used when all input points coincide (``span <= 0``).
    axis:
        Axis along which points are indexed (``1`` for ``(dim, N)``, ``0`` for
        ``(N, dim)``).

    Returns
    -------
    tuple[np.ndarray, float]
        ``(root_center, root_extent)`` where ``root_center`` has shape ``(dim,)``.
    """
    src = np.asarray(sources, dtype=np.float64)
    lo = np.min(src, axis=axis)
    hi = np.max(src, axis=axis)
    if targets is not None:
        tgt = np.asarray(targets, dtype=np.float64)
        lo = np.minimum(lo, np.min(tgt, axis=axis))
        hi = np.maximum(hi, np.max(tgt, axis=axis))
    center = np.ascontiguousarray(0.5 * (lo + hi), dtype=np.float64)
    span = float(np.max(hi - lo))
    extent = float(min_extent) if span <= 0.0 else span * (1.0 + float(pad_rel))
    return center, extent


def _split_bits_by_1(x: np.ndarray) -> np.ndarray:
    """Interleave 32-bit unsigned integers with one zero bit between bits."""
    v = np.asarray(x, dtype=np.uint64) & np.uint64(0xFFFFFFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x0000FFFF0000FFFF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x00FF00FF00FF00FF)
    v = (v | (v << np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    v = (v | (v << np.uint64(2))) & np.uint64(0x3333333333333333)
    v = (v | (v << np.uint64(1))) & np.uint64(0x5555555555555555)
    return v


def _compact_bits_by_1(v: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_split_bits_by_1` extracting even bits into ``uint32``."""
    x = np.asarray(v, dtype=np.uint64) & np.uint64(0x5555555555555555)
    x = (x | (x >> np.uint64(1))) & np.uint64(0x3333333333333333)
    x = (x | (x >> np.uint64(2))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x = (x | (x >> np.uint64(4))) & np.uint64(0x00FF00FF00FF00FF)
    x = (x | (x >> np.uint64(8))) & np.uint64(0x0000FFFF0000FFFF)
    x = (x | (x >> np.uint64(16))) & np.uint64(0x00000000FFFFFFFF)
    return x.astype(np.uint32)


def _split_bits_by_2(x: np.ndarray) -> np.ndarray:
    """Spread the lower 21 bits of *x* with two zero bits between adjacent bits."""
    v = np.asarray(x, dtype=np.uint64) & np.uint64(0x1FFFFF)
    v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
    return v


def _compact_bits_by_2(v: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_split_bits_by_2` extracting every third bit."""
    x = np.asarray(v, dtype=np.uint64) & np.uint64(0x1249249249249249)
    x = (x | (x >> np.uint64(2))) & np.uint64(0x10C30C30C30C30C3)
    x = (x | (x >> np.uint64(4))) & np.uint64(0x100F00F00F00F00F)
    x = (x | (x >> np.uint64(8))) & np.uint64(0x1F0000FF0000FF)
    x = (x | (x >> np.uint64(16))) & np.uint64(0x1F00000000FFFF)
    x = (x | (x >> np.uint64(32))) & np.uint64(0x1FFFFF)
    return x.astype(np.uint32)


def encode_morton_2d(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """Encode 2D integer grid coordinates ``(ix, iy)`` into 64-bit Morton codes."""
    return _split_bits_by_1(ix) | (_split_bits_by_1(iy) << np.uint64(1))


def decode_morton_2d(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode 64-bit 2D Morton codes into ``(ix, iy)`` ``uint32`` arrays."""
    c = np.asarray(codes, dtype=np.uint64)
    return _compact_bits_by_1(c), _compact_bits_by_1(c >> np.uint64(1))


def encode_morton_3d(
    ix: np.ndarray, iy: np.ndarray, iz: np.ndarray
) -> np.ndarray:
    """Encode 3D 21-bit integer coordinates into 64-bit Morton codes."""
    return (
        _split_bits_by_2(ix)
        | (_split_bits_by_2(iy) << np.uint64(1))
        | (_split_bits_by_2(iz) << np.uint64(2))
    )


def decode_morton_3d(
    codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode 64-bit 3D Morton codes into ``(ix, iy, iz)`` ``uint32`` arrays."""
    c = np.asarray(codes, dtype=np.uint64)
    return (
        _compact_bits_by_2(c),
        _compact_bits_by_2(c >> np.uint64(1)),
        _compact_bits_by_2(c >> np.uint64(2)),
    )


def encode_lexicographic_grid_keys(ijk: np.ndarray, n_side: int) -> np.ndarray:
    """Encode ``(N, dim)`` grid indices at side length *n_side* as ``int64`` keys."""
    coords = np.asarray(ijk, dtype=np.int64)
    if coords.shape[1] == 2:
        return coords[:, 0] * n_side + coords[:, 1]
    return (coords[:, 0] * n_side + coords[:, 1]) * n_side + coords[:, 2]


def boxes_adjacent(
    dim: int,
    level_a: int,
    ixa: int,
    iya: int,
    iza: int,
    level_b: int,
    ixb: int,
    iyb: int,
    izb: int,
) -> bool:
    """Exact integer-coordinate multi-level closed-box adjacency predicate."""
    if level_a == level_b:
        if abs(ixa - ixb) > 1 or abs(iya - iyb) > 1:
            return False
        return dim == 2 or abs(iza - izb) <= 1
    if level_a < level_b:
        level_a, level_b = level_b, level_a
        ixa, ixb = ixb, ixa
        iya, iyb = iyb, iya
        iza, izb = izb, iza
    shift = level_a - level_b
    bx0, bx1 = ixb << shift, (ixb + 1) << shift
    if ixa < bx0 - 1 or ixa > bx1:
        return False
    by0, by1 = iyb << shift, (iyb + 1) << shift
    if iya < by0 - 1 or iya > by1:
        return False
    if dim == 3:
        bz0, bz1 = izb << shift, (izb + 1) << shift
        if iza < bz0 - 1 or iza > bz1:
            return False
    return True


def classify_list2_cone_3d(dx: int, dy: int, dz: int) -> int:
    """Map a 3D List-2 integer offset ``(dx, dy, dz)`` to cone ``0..5``."""
    if dz >= 2:
        return 0
    if dz <= -2:
        return 1
    if dy >= 2:
        return 2
    if dy <= -2:
        return 3
    if dx >= 2:
        return 4
    return 5


def offset_to_local_frame_3d(
    dx: int, dy: int, dz: int, cone_id: int
) -> tuple[int, int, int]:
    """Map global 3D offset ``(dx, dy, dz)`` into cone-local ``(du, dv, dd)``."""
    if cone_id == 0:
        return (dx, dy, dz)
    if cone_id == 1:
        return (dx, dy, -dz)
    if cone_id == 2:
        return (dz, dx, dy)
    if cone_id == 3:
        return (dz, dx, -dy)
    if cone_id == 4:
        return (dy, dz, dx)
    return (dy, dz, -dx)


@lru_cache(maxsize=1)
def canonical_list2_cone_tables_3d() -> tuple[
    tuple[np.ndarray, ...], np.ndarray, np.ndarray
]:
    """Build canonical 3D 6-cone List-2 offset tables and 343-entry LUTs."""
    cone_lists: list[list[tuple[int, int, int]]] = [[] for _ in range(6)]
    cone_lut = np.full(343, -1, dtype=np.int32)
    cid_lut = np.full(343, -1, dtype=np.int32)
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if max(abs(dx), abs(dy), abs(dz)) < 2:
                    continue
                cone = classify_list2_cone_3d(dx, dy, dz)
                local_off = offset_to_local_frame_3d(dx, dy, dz, cone)
                key = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                cone_lut[key] = cone
                cid_lut[key] = len(cone_lists[cone])
                cone_lists[cone].append(local_off)
    cone_arrays = tuple(
        np.ascontiguousarray(lst, dtype=np.int32) for lst in cone_lists
    )
    for arr in (*cone_arrays, cone_lut, cid_lut):
        arr.setflags(write=False)
    return cone_arrays, cone_lut, cid_lut


@lru_cache(maxsize=1)
def canonical_list2_offsets_2d() -> np.ndarray:
    """Return the 40 canonical 2D List-2 offsets in ``(dy, dx)`` order."""
    offsets = [
        (dx, dy)
        for dy in range(-3, 4)
        for dx in range(-3, 4)
        if max(abs(dx), abs(dy)) >= 2
    ]
    arr = np.asarray(offsets, dtype=np.int32)
    arr.setflags(write=False)
    return arr
