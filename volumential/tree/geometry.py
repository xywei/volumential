# SPDX-License-Identifier: MIT
"""Dimension-generic 2D/3D point normalization, Morton codes, and box geometry."""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from typing import Any, Literal

import numpy as np

from volumential._runtime.native_c_backend import native_c_available


_CSR_BIN_LOOPTY_THRESHOLD = 16_384
_I32_MAX = int(np.iinfo(np.int32).max)


PointsLayout = Literal["auto", "dxN", "Nxd", "2xN", "Nx2", "3xN", "Nx3"]
_LAY = {"dxN": (0, None), "2xN": (0, 2), "3xN": (0, 3),
        "Nxd": (1, None), "Nx2": (1, 2), "Nx3": (1, 3)}
_M2 = (0xFFFFFFFF, ((16, 0xFFFF0000FFFF), (8, 0xFF00FF00FF00FF),
                    (4, 0xF0F0F0F0F0F0F0F), (2, 0x3333333333333333),
                    (1, 0x5555555555555555)))
_M3 = (0x1FFFFF, ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF),
                  (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3),
                  (2, 0x1249249249249249)))

def _inv_perm(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size, dtype=perm.dtype)
    return inv

def _csr_ptr(idx: np.ndarray, n: int, dt: Any) -> np.ndarray:
    out = np.zeros(n + 1, dtype=dt)
    np.cumsum(np.bincount(idx, minlength=n).astype(dt), out=out[1:])
    return out

def _csr_bin_indices(
    keys: np.ndarray,
    n_bins: int,
    *,
    ptr_dtype: Any = np.int32,
    idx_dtype: Any = np.int32,
    threshold: int = _CSR_BIN_LOOPTY_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin 1D integer *keys* in ``[0, n_bins)`` into stable CSR ``(ptr, idx)``."""
    n_b, p_dt, i_dt = int(n_bins), np.dtype(ptr_dtype), np.dtype(idx_dtype)
    n = int(keys.size)
    if n == 0:
        return np.zeros(n_b + 1, dtype=p_dt), np.empty(0, dtype=i_dt)
    if (
        n >= threshold
        and 0 < n_b <= _I32_MAX
        and n <= _I32_MAX
        and native_c_available()
    ):
        from loopty.stdlib.sort_csr import csr_bin

        ptr, col = csr_bin(np.ascontiguousarray(keys, np.int32), n_b)
        return (
            np.ascontiguousarray(ptr, p_dt),
            np.ascontiguousarray(col, i_dt),
        )
    order = np.argsort(keys, kind="stable").astype(i_dt, copy=False)
    return _csr_ptr(keys, n_b, p_dt), np.ascontiguousarray(order, i_dt)

def normalize_points(
    pts: Any, *, dim: int | None = None,
    layout: PointsLayout = "auto", name: str = "sources",
) -> tuple[np.ndarray, int]:
    """Coerce *pts* to contiguous ``(dim, N)`` FP64 and return ``(arr, dim)``."""
    arr = np.asarray(pts, np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got {arr.shape}")
    if (sp := _LAY.get(layout)) is not None:
        tr, fx = sp
        req, alen = (dim if fx is None else fx), arr.shape[tr]
        if (alen != req) if req is not None else (alen not in (2, 3)):
            raise ValueError(f"{name} layout={layout!r} invalid shape {arr.shape}")
        return np.ascontiguousarray(arr.T if tr else arr, np.float64), alen
    if layout != "auto":
        raise ValueError(f"unknown layout={layout!r}")
    ok = (dim,) if dim is not None else (2, 3)
    for a, d in ((arr, arr.shape[0]), (arr.T, arr.shape[1])):
        if d in ok:
            return np.ascontiguousarray(a, np.float64), d
    raise ValueError(f"cannot normalize {name} shape {arr.shape} (dim={dim})")

def compute_bounding_cube(
    sources: np.ndarray, targets: np.ndarray | None = None, *,
    pad_rel: float = 1e-9, min_extent: float = 1.0, axis: int = 1,
) -> tuple[np.ndarray, float]:
    """Compute a padded cubic/square bounding box ``(root_center, root_extent)``."""
    arrs = [np.asarray(a, np.float64) for a in (sources, targets) if a is not None]
    lo = np.minimum.reduce([np.min(a, axis=axis) for a in arrs])
    hi = np.maximum.reduce([np.max(a, axis=axis) for a in arrs])
    sp = float(np.max(hi - lo))
    return (np.ascontiguousarray(0.5 * (lo + hi), np.float64),
            float(min_extent) if sp <= 0.0 else sp * (1.0 + float(pad_rel)))

def _morton(vals: Any, spec: tuple[int, Any], *, decode: int = 0) -> Any:
    m0, st = spec
    if not decode:
        out = np.zeros_like(np.asarray(vals[0], np.uint64))
        for k, x in enumerate(vals):
            v = np.asarray(x, np.uint64) & np.uint64(m0)
            for sh, m in st:
                v = (v | (v << np.uint64(sh))) & np.uint64(m)
            out |= v << np.uint64(k)
        return out
    c, res = np.asarray(vals, np.uint64), []
    for k in range(decode):
        x = (c >> np.uint64(k)) & np.uint64(st[-1][1])
        for i in range(len(st) - 1, 0, -1):
            x = (x | (x >> np.uint64(st[i][0]))) & np.uint64(st[i - 1][1])
        res.append(((x | (x >> np.uint64(st[0][0]))) & np.uint64(m0)).astype(
            np.uint32))
    return tuple(res)

def encode_morton_2d(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """Encode 2D integer grid coordinates ``(ix, iy)`` into 64-bit Morton codes."""
    return _morton((ix, iy), _M2)

def decode_morton_2d(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode 64-bit 2D Morton codes into ``(ix, iy)`` ``uint32`` arrays."""
    return _morton(codes, _M2, decode=2)

def encode_morton_3d(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """Encode 3D 21-bit integer coordinates into 64-bit Morton codes."""
    return _morton((ix, iy, iz), _M3)

def decode_morton_3d(
    codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode 64-bit 3D Morton codes into ``(ix, iy, iz)`` ``uint32`` arrays."""
    return _morton(codes, _M3, decode=3)

def encode_lexicographic_grid_keys(ijk: np.ndarray, n_side: int) -> np.ndarray:
    """Encode ``(N, dim)`` grid indices at side length *n_side* as ``int64`` keys."""
    c = np.asarray(ijk, np.int64)
    k = c[:, 0] * n_side + c[:, 1]
    return k if c.shape[1] == 2 else k * n_side + c[:, 2]

def boxes_adjacent(dim: int, la: int, xa: int, ya: int, za: int,
                   lb: int, xb: int, yb: int, zb: int) -> bool:
    """Exact integer-coordinate multi-level closed-box adjacency predicate."""
    ca, cb = (xa, ya, za)[:dim], (xb, yb, zb)[:dim]
    if la == lb:
        return all(abs(a - b) <= 1 for a, b in zip(ca, cb, strict=True))
    if la < lb:
        la, lb, ca, cb = lb, la, cb, ca
    sh = la - lb
    return all(((b << sh) - 1) <= a <= ((b + 1) << sh)
               for a, b in zip(ca, cb, strict=True))

def classify_list2_cone_3d(dx: int, dy: int, dz: int) -> int:
    """Map a 3D List-2 integer offset ``(dx, dy, dz)`` to cone ``0..5``."""
    return next((c for c, v in enumerate((dz, -dz, dy, -dy, dx)) if v >= 2), 5)

def offset_to_local_frame_3d(
    dx: int, dy: int, dz: int, cone_id: int
) -> tuple[int, int, int]:
    """Map global 3D offset ``(dx, dy, dz)`` into cone-local ``(du, dv, dd)``."""
    return ((dx, dy, dz), (dx, dy, -dz), (dz, dx, dy),
            (dz, dx, -dy), (dy, dz, dx), (dy, dz, -dx))[cone_id]

@lru_cache(maxsize=1)
def canonical_list2_cone_tables_3d() -> tuple[
    tuple[np.ndarray, ...], np.ndarray, np.ndarray
]:
    """Build canonical 3D 6-cone List-2 offset tables and 343-entry LUTs."""
    cl: list[list[tuple[int, int, int]]] = [[] for _ in range(6)]
    cone_lut, cid_lut = np.full(343, -1, np.int32), np.full(343, -1, np.int32)
    for dx, dy, dz in product(range(-3, 4), repeat=3):
        if max(abs(dx), abs(dy), abs(dz)) >= 2:
            c = classify_list2_cone_3d(dx, dy, dz)
            k = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
            cone_lut[k], cid_lut[k] = c, len(cl[c])
            cl[c].append(offset_to_local_frame_3d(dx, dy, dz, c))
    carrs = tuple(np.ascontiguousarray(x, np.int32) for x in cl)
    for a in (*carrs, cone_lut, cid_lut):
        a.setflags(write=False)
    return carrs, cone_lut, cid_lut

@lru_cache(maxsize=1)
def canonical_list2_offsets_2d() -> np.ndarray:
    """Return the 40 canonical 2D List-2 offsets in ``(dy, dx)`` order."""
    arr = np.asarray([(dx, dy) for dy, dx in product(range(-3, 4), repeat=2)
                      if max(abs(dx), abs(dy)) >= 2], np.int32)
    arr.setflags(write=False)
    return arr
