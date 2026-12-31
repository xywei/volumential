# SPDX-License-Identifier: MIT
"""Dimension-generic 2D/3D point normalization, Morton codes, and box geometry."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import numpy as np


PointsLayout = Literal["auto", "dxN", "Nxd", "2xN", "Nx2", "3xN", "Nx3"]
_LAYOUT_SPEC: dict[str, tuple[bool, int | None]] = {
    "dxN": (False, None), "2xN": (False, 2), "3xN": (False, 3),
    "Nxd": (True, None), "Nx2": (True, 2), "Nx3": (True, 3),
}
_M2 = (
    (16, 0x0000FFFF0000FFFF), (8, 0x00FF00FF00FF00FF), (4, 0x0F0F0F0F0F0F0F0F),
    (2, 0x3333333333333333), (1, 0x5555555555555555),
)
_M3 = (
    (32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F),
    (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249),
)


def normalize_points(
    pts: Any, *, dim: int | None = None,
    layout: PointsLayout = "auto", name: str = "sources",
) -> tuple[np.ndarray, int]:
    """Coerce *pts* to contiguous ``(dim, N)`` FP64 and return ``(arr, dim)``."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}")
    rows, cols = arr.shape
    if layout in _LAYOUT_SPEC:
        tr, fixed = _LAYOUT_SPEC[layout]
        req, alen = (fixed if fixed is not None else dim), (cols if tr else rows)
        if not ((alen == req) if req is not None else (alen in (2, 3))):
            tag = str(req) if req is not None else "2|3"
            exp = f"(N, {tag})" if tr else f"({tag}, N)"
            raise ValueError(
                f"{name} with layout={layout!r} must have shape {exp}, "
                f"got {arr.shape}"
            )
        return np.ascontiguousarray(arr.T if tr else arr, dtype=np.float64), alen
    if layout != "auto":
        raise ValueError(
            f"unknown layout={layout!r}; expected 'auto', 'dxN', 'Nxd', "
            "'2xN', 'Nx2', '3xN', or 'Nx3'"
        )
    allowed = (dim,) if dim is not None else (2, 3)
    if rows in allowed:
        return np.ascontiguousarray(arr, dtype=np.float64), rows
    if cols in allowed:
        return np.ascontiguousarray(arr.T, dtype=np.float64), cols
    if dim is not None:
        raise ValueError(
            f"{name} must have shape ({dim}, N) or (N, {dim}), got {arr.shape}"
        )
    raise ValueError(
        f"cannot infer spatial dimension (2 or 3) from {name} shape {arr.shape}"
    )


def compute_bounding_cube(
    sources: np.ndarray, targets: np.ndarray | None = None, *,
    pad_rel: float = 1.0e-9, min_extent: float = 1.0, axis: int = 1,
) -> tuple[np.ndarray, float]:
    """Compute a padded cubic/square bounding box ``(root_center, root_extent)``."""
    src = np.asarray(sources, dtype=np.float64)
    lo, hi = np.min(src, axis=axis), np.max(src, axis=axis)
    if targets is not None:
        tgt = np.asarray(targets, dtype=np.float64)
        lo = np.minimum(lo, np.min(tgt, axis=axis))
        hi = np.maximum(hi, np.max(tgt, axis=axis))
    span = float(np.max(hi - lo))
    ext = float(min_extent) if span <= 0.0 else span * (1.0 + float(pad_rel))
    return np.ascontiguousarray(0.5 * (lo + hi), dtype=np.float64), ext


def _spread(x: np.ndarray, mask0: int, steps: tuple[tuple[int, int], ...]) -> Any:
    v = np.asarray(x, dtype=np.uint64) & np.uint64(mask0)
    for sh, m in steps:
        v = (v | (v << np.uint64(sh))) & np.uint64(m)
    return v


def _compact(v: np.ndarray, mask0: int, steps: tuple[tuple[int, int], ...]) -> Any:
    x = np.asarray(v, dtype=np.uint64) & np.uint64(steps[-1][1])
    for i in range(len(steps) - 1, 0, -1):
        x = (x | (x >> np.uint64(steps[i][0]))) & np.uint64(steps[i - 1][1])
    return ((x | (x >> np.uint64(steps[0][0]))) & np.uint64(mask0)).astype(np.uint32)


def encode_morton_2d(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """Encode 2D integer grid coordinates ``(ix, iy)`` into 64-bit Morton codes."""
    return _spread(ix, 0xFFFFFFFF, _M2) | (
        _spread(iy, 0xFFFFFFFF, _M2) << np.uint64(1)
    )


def decode_morton_2d(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode 64-bit 2D Morton codes into ``(ix, iy)`` ``uint32`` arrays."""
    c = np.asarray(codes, dtype=np.uint64)
    return _compact(c, 0xFFFFFFFF, _M2), _compact(c >> np.uint64(1), 0xFFFFFFFF, _M2)


def encode_morton_3d(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """Encode 3D 21-bit integer coordinates into 64-bit Morton codes."""
    return (
        _spread(ix, 0x1FFFFF, _M3)
        | (_spread(iy, 0x1FFFFF, _M3) << np.uint64(1))
        | (_spread(iz, 0x1FFFFF, _M3) << np.uint64(2))
    )


def decode_morton_3d(
    codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode 64-bit 3D Morton codes into ``(ix, iy, iz)`` ``uint32`` arrays."""
    c = np.asarray(codes, dtype=np.uint64)
    return (
        _compact(c, 0x1FFFFF, _M3),
        _compact(c >> np.uint64(1), 0x1FFFFF, _M3),
        _compact(c >> np.uint64(2), 0x1FFFFF, _M3),
    )


def encode_lexicographic_grid_keys(ijk: np.ndarray, n_side: int) -> np.ndarray:
    """Encode ``(N, dim)`` grid indices at side length *n_side* as ``int64`` keys."""
    c = np.asarray(ijk, dtype=np.int64)
    k = c[:, 0] * n_side + c[:, 1]
    return k if c.shape[1] == 2 else k * n_side + c[:, 2]


def boxes_adjacent(
    dim: int, level_a: int, ixa: int, iya: int, iza: int,
    level_b: int, ixb: int, iyb: int, izb: int,
) -> bool:
    """Exact integer-coordinate multi-level closed-box adjacency predicate."""
    ca, cb = (ixa, iya, iza)[:dim], (ixb, iyb, izb)[:dim]
    if level_a == level_b:
        return all(abs(a - b) <= 1 for a, b in zip(ca, cb, strict=True))
    if level_a < level_b:
        level_a, level_b, ca, cb = level_b, level_a, cb, ca
    sh = level_a - level_b
    return all(
        ((b << sh) - 1) <= a <= ((b + 1) << sh) for a, b in zip(ca, cb, strict=True)
    )


def classify_list2_cone_3d(dx: int, dy: int, dz: int) -> int:
    """Map a 3D List-2 integer offset ``(dx, dy, dz)`` to cone ``0..5``."""
    return next((c for c, v in enumerate((dz, -dz, dy, -dy, dx)) if v >= 2), 5)


def offset_to_local_frame_3d(
    dx: int, dy: int, dz: int, cone_id: int
) -> tuple[int, int, int]:
    """Map global 3D offset ``(dx, dy, dz)`` into cone-local ``(du, dv, dd)``."""
    return (
        (dx, dy, dz), (dx, dy, -dz), (dz, dx, dy),
        (dz, dx, -dy), (dy, dz, dx), (dy, dz, -dx),
    )[cone_id]


@lru_cache(maxsize=1)
def canonical_list2_cone_tables_3d() -> tuple[
    tuple[np.ndarray, ...], np.ndarray, np.ndarray
]:
    """Build canonical 3D 6-cone List-2 offset tables and 343-entry LUTs."""
    clists: list[list[tuple[int, int, int]]] = [[] for _ in range(6)]
    cone_lut, cid_lut = np.full(343, -1, np.int32), np.full(343, -1, np.int32)
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if max(abs(dx), abs(dy), abs(dz)) >= 2:
                    cone = classify_list2_cone_3d(dx, dy, dz)
                    key = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                    cone_lut[key], cid_lut[key] = cone, len(clists[cone])
                    clists[cone].append(offset_to_local_frame_3d(dx, dy, dz, cone))
    carrs = tuple(np.ascontiguousarray(lst, dtype=np.int32) for lst in clists)
    for arr in (*carrs, cone_lut, cid_lut):
        arr.setflags(write=False)
    return carrs, cone_lut, cid_lut


@lru_cache(maxsize=1)
def canonical_list2_offsets_2d() -> np.ndarray:
    """Return the 40 canonical 2D List-2 offsets in ``(dy, dx)`` order."""
    arr = np.asarray(
        [(dx, dy) for dy in range(-3, 4) for dx in range(-3, 4)
         if max(abs(dx), abs(dy)) >= 2],
        dtype=np.int32,
    )
    arr.setflags(write=False)
    return arr
