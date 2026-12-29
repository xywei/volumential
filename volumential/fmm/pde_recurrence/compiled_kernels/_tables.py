# SPDX-License-Identifier: MIT
"""Precomputed recurrence tables, sparse stencils, and SIMD box-chunk packing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np

from volumential.fmm.pde_recurrence.recurrences import (
    SolidHarmonicNormalization,
    _radial_l2_norms_bessel,
    laplace_3d_recurrence_tables,
)


KernelBackend = Literal["auto", "loopty-c", "numpy"]


#: Maximum recurrence order supported by compiled Bessel kernels.
MAX_FUSED_BESSEL_ORDER = 64


@lru_cache(maxsize=128)
def _tables_3d_2d(
    order: int,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return 2D ``(p+1, p+1)`` recurrence tables for linear Loopty indexing.

    Returns ``(a_tab, b_tab, w_tab, idx_c, idx_s, sec_c, sub_c)`` for either
    ``"orthonormal_ball"`` or ``"schmidt"`` (matching ``exp_m2l``).
    """
    p = int(order)
    a_nm, b_nm, w_nm, sec_c, sub_c = laplace_3d_recurrence_tables(p)
    a_tab = np.zeros((p + 1, p + 1), dtype=np.float64)
    b_tab = np.zeros((p + 1, p + 1), dtype=np.float64)
    w_tab = np.zeros((p + 1, p + 1), dtype=np.float64)
    idx_c = np.zeros((p + 1, p + 1), dtype=np.int32)
    idx_s = np.zeros((p + 1, p + 1), dtype=np.int32)
    sqrt2 = math.sqrt(2.0)

    for m in range(p + 1):
        for n in range(m, p + 1):
            ic_raw = n * (n + 1) + m
            a_tab[m, n] = a_nm[ic_raw]
            b_tab[m, n] = b_nm[ic_raw]
            if normalization == "schmidt":
                if m == 0:
                    w_tab[m, n] = 1.0
                    idx_c[m, n] = n * n
                    idx_s[m, n] = n * n
                else:
                    w_tab[m, n] = sqrt2
                    idx_c[m, n] = n * n + 2 * m - 1
                    idx_s[m, n] = n * n + 2 * m
            else:
                w_tab[m, n] = w_nm[ic_raw]
                idx_c[m, n] = ic_raw
                idx_s[m, n] = n * (n + 1) - m

    for arr in (a_tab, b_tab, w_tab, idx_c, idx_s):
        arr.setflags(write=False)
    return a_tab, b_tab, w_tab, idx_c, idx_s, sec_c, sub_c


@lru_cache(maxsize=128)
def _bessel_3d_mode_weights(order: int, kind: str, alpha_key: float) -> np.ndarray:
    """Return 2D ``(p+1, p+1)`` ``[m, n]`` orthonormal weights for 3D Bessel."""
    p = int(order)
    rad_norms = _radial_l2_norms_bessel(3, p, kind, alpha_key)
    w_tab = np.zeros((p + 1, p + 1), dtype=np.float64)
    for n in range(p + 1):
        w0 = math.sqrt((2.0 * n + 1.0) / (4.0 * math.pi)) / rad_norms[n]
        wm = math.sqrt((2.0 * n + 1.0) / (2.0 * math.pi)) / rad_norms[n]
        w_tab[0, n] = w0
        for m in range(1, n + 1):
            w_tab[m, n] = wm
    w_tab.setflags(write=False)
    return w_tab


@lru_cache(maxsize=128)
def _bessel_2d_mode_weights(order: int, kind: str, alpha_key: float) -> np.ndarray:
    """Return 1D ``(p+1,)`` orthonormal weights for 2D Helmholtz/Yukawa."""
    p = int(order)
    rad_norms = _radial_l2_norms_bessel(2, p, kind, alpha_key)
    w_1d = np.empty(p + 1, dtype=np.float64)
    w_1d[0] = 1.0 / (math.sqrt(2.0 * math.pi) * rad_norms[0])
    for n in range(1, p + 1):
        w_1d[n] = 1.0 / (math.sqrt(math.pi) * rad_norms[n])
    w_1d.setflags(write=False)
    return w_1d


#: Compact 2-term sparse stencil ``(col0, val0, col1, val1)`` of length ``M``.
_SparseStencil = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _pack_2term_stencil(
    n_modes: int, rows: list[int], cols: list[int], vals: list[float]
) -> _SparseStencil:
    """Pack an exact ``<= 2`` nonzeros/row operator into four 1D arrays."""
    c0 = np.zeros(n_modes, dtype=np.int32)
    v0 = np.zeros(n_modes, dtype=np.float64)
    c1 = np.zeros(n_modes, dtype=np.int32)
    v1 = np.zeros(n_modes, dtype=np.float64)
    used = np.zeros(n_modes, dtype=np.int8)
    for r_i, c_i, val in zip(rows, cols, vals, strict=True):
        if used[r_i] == 0:
            c0[r_i] = c_i
            v0[r_i] = val
            used[r_i] = 1
        elif used[r_i] == 1:
            if c0[r_i] == c_i:
                v0[r_i] += val
            else:
                c1[r_i] = c_i
                v1[r_i] = val
                used[r_i] = 2
        else:
            raise AssertionError(
                f"Solid-harmonic diff row {r_i} exceeded 2 nonzeros"
            )
    for arr in (c0, v0, c1, v1):
        arr.setflags(write=False)
    return c0, v0, c1, v1


@lru_cache(maxsize=64)
def _laplace_3d_orthonormal_diff_ops(
    order: int,
) -> tuple[
    _SparseStencil,
    _SparseStencil,
    _SparseStencil,
    _SparseStencil,
    _SparseStencil,
    _SparseStencil,
]:
    """Return exact :math:`O(p^2)` 2-term sparse differentiation stencils
    ``(Dx, Dy, Dz, Dx_T, Dy_T, Dz_T)`` in the unit-radius
    :math:`L^2(\\hat{B}^3)`-orthonormal basis (zero dense :math:`O(p^4)`
    matrices).
    """
    p = int(order)
    n_modes = (p + 1) * (p + 1)
    _, _, w_nm, _, _ = laplace_3d_recurrence_tables(p)

    rx: list[int] = []
    cx: list[int] = []
    vx: list[float] = []
    ry: list[int] = []
    cy: list[int] = []
    vy: list[float] = []
    rz: list[int] = []
    cz: list[int] = []
    vz: list[float] = []

    def _add(
        rows: list[int],
        cols: list[int],
        vals: list[float],
        r_i: int,
        c_i: int,
        raw_val: float,
    ) -> None:
        rows.append(r_i)
        cols.append(c_i)
        vals.append(raw_val * float(w_nm[r_i] / w_nm[c_i]))

    for n in range(1, p + 1):
        idx0 = n * (n + 1)
        _add(rz, cz, vz, idx0, (n - 1) * n, float(n))
        if n >= 2:
            c_xy = -math.sqrt(float(n * (n - 1)))
            _add(rx, cx, vx, idx0, (n - 1) * n + 1, c_xy)
            _add(ry, cy, vy, idx0, (n - 1) * n - 1, c_xy)
        for m in range(1, n + 1):
            idx_c = n * (n + 1) + m
            idx_s = n * (n + 1) - m
            if m <= n - 1:
                c_z = math.sqrt(float(n * n - m * m))
                _add(rz, cz, vz, idx_c, (n - 1) * n + m, c_z)
                _add(rz, cz, vz, idx_s, (n - 1) * n - m, c_z)
            alpha = 0.5 * math.sqrt(float((n + m) * (n + m - 1)))
            _add(rx, cx, vx, idx_c, (n - 1) * n + (m - 1), alpha)
            _add(ry, cy, vy, idx_s, (n - 1) * n + (m - 1), alpha)
            if m > 1:
                _add(rx, cx, vx, idx_s, (n - 1) * n - (m - 1), alpha)
                _add(ry, cy, vy, idx_c, (n - 1) * n - (m - 1), -alpha)
            if m + 1 <= n - 1:
                beta = 0.5 * math.sqrt(float((n - m) * (n - m - 1)))
                _add(rx, cx, vx, idx_c, (n - 1) * n + (m + 1), -beta)
                _add(rx, cx, vx, idx_s, (n - 1) * n - (m + 1), -beta)
                _add(ry, cy, vy, idx_c, (n - 1) * n - (m + 1), -beta)
                _add(ry, cy, vy, idx_s, (n - 1) * n + (m + 1), beta)

    return (
        _pack_2term_stencil(n_modes, rx, cx, vx),
        _pack_2term_stencil(n_modes, ry, cy, vy),
        _pack_2term_stencil(n_modes, rz, cz, vz),
        _pack_2term_stencil(n_modes, cx, rx, vx),
        _pack_2term_stencil(n_modes, cy, ry, vy),
        _pack_2term_stencil(n_modes, cz, rz, vz),
    )


def _is_uniform_radius(rad_arr: np.ndarray) -> bool:
    """Return ``True`` when all box radii agree within a relative ``1e-12`` tol."""
    if rad_arr.size <= 1:
        return True
    r0 = float(rad_arr[0])
    return bool(np.max(np.abs(rad_arr - r0)) <= 1e-12 * r0)


@lru_cache(maxsize=128)
def _idx_2d(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D mode index tables ``(idx_c, idx_s)`` of length ``order + 1``."""
    p = int(order)
    ic = np.zeros(p + 1, dtype=np.int32)
    is_ = np.zeros(p + 1, dtype=np.int32)
    for n in range(1, p + 1):
        ic[n] = 2 * n - 1
        is_[n] = 2 * n
    ic.setflags(write=False)
    is_.setflags(write=False)
    return ic, is_


@dataclass(frozen=True)
class ScatteredBoxChunks:
    """SIMD-chunked representation of multi-box CSR scattered points.

    Points in each box ``b`` are packed into contiguous ``vec_w``-wide lanes
    so Loopty kernels achieve unit-stride AVX-512 loads/stores with zero
    scatter/gather. Trailing lanes of partial chunks are padded with the box
    center and zero weight (and stripped on unpack).
    """

    dim: int
    vec_w: int
    n_boxes: int
    n_pts: int
    n_chunks: int
    box_chunk_offsets: np.ndarray
    box_chunk_ids: np.ndarray
    box_of_chunk: np.ndarray
    chunk_pts: tuple[np.ndarray, ...]
    centers: tuple[np.ndarray, ...]
    inv_radii: np.ndarray
    radii: np.ndarray
    point_to_chunk_slot: np.ndarray
    is_aligned: bool
    box_tile_offsets: np.ndarray
    box_tile_ids: np.ndarray
    tile_chunks: np.ndarray
    tile_valid: np.ndarray


def _build_chunk_tiles(
    n_chunks_per_box: np.ndarray,
    box_chunk_offsets: np.ndarray,
    box_chunk_ids: np.ndarray,
    dtype: np.dtype[Any],
    *,
    max_tile: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group each box's SIMD chunks into L1-resident tiles of up to ``max_tile``."""
    n_boxes = int(n_chunks_per_box.shape[0])
    n_chunks = int(box_chunk_ids.shape[0])
    if n_chunks == 0:
        return (
            np.zeros(n_boxes + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, 1), dtype=np.int32),
            np.empty((0, 1), dtype=dtype),
        )
    t_ch = int(min(max_tile, int(np.max(n_chunks_per_box))))
    if bool(np.all((n_chunks_per_box % t_ch) == 0)):
        n_tiles_per_box = n_chunks_per_box // t_ch
        box_tile_offsets = np.zeros(n_boxes + 1, dtype=np.int32)
        np.cumsum(n_tiles_per_box, out=box_tile_offsets[1:])
        n_tiles = int(box_tile_offsets[-1])
        box_tile_ids = np.arange(n_tiles, dtype=np.int32)
        tile_chunks = np.ascontiguousarray(
            box_chunk_ids.reshape(n_tiles, t_ch), dtype=np.int32
        )
        tile_valid = np.ones((n_tiles, t_ch), dtype=dtype)
        return box_tile_offsets, box_tile_ids, tile_chunks, tile_valid

    n_tiles_per_box = (n_chunks_per_box + t_ch - 1) // t_ch
    box_tile_offsets = np.zeros(n_boxes + 1, dtype=np.int32)
    np.cumsum(n_tiles_per_box, out=box_tile_offsets[1:])
    n_tiles = int(box_tile_offsets[-1])
    box_tile_ids = np.arange(n_tiles, dtype=np.int32)
    tile_chunks = np.empty((n_tiles, t_ch), dtype=np.int32)
    tile_valid = np.zeros((n_tiles, t_ch), dtype=dtype)
    for b in range(n_boxes):
        cnt = int(n_chunks_per_box[b])
        if cnt == 0:
            continue
        c0 = int(box_chunk_offsets[b])
        t0 = int(box_tile_offsets[b])
        nt = int(n_tiles_per_box[b])
        tile_chunks[t0 : t0 + nt, :] = box_chunk_ids[c0]
        for ti in range(nt):
            s = ti * t_ch
            k = min(t_ch, cnt - s)
            tile_chunks[t0 + ti, :k] = box_chunk_ids[c0 + s : c0 + s + k]
            tile_valid[t0 + ti, :k] = 1.0
    return box_tile_offsets, box_tile_ids, tile_chunks, tile_valid


def pack_csr_box_chunks(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    points: np.ndarray,
    *,
    vec_w: int = 8,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float64,
) -> ScatteredBoxChunks:
    """Pack CSR multi-box scattered points into ``vec_w``-wide SIMD chunks."""
    dt = np.dtype(dtype)
    vw = int(vec_w)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    pts_arr = np.asarray(points, dtype=dt)
    if pts_arr.ndim != 2 or pts_arr.shape[1] not in (2, 3):
        raise ValueError(f"points must have shape (N, 2|3), got {pts_arr.shape}")
    dim = int(pts_arr.shape[1])
    n_pts = int(pts_arr.shape[0])

    ctrs = np.asarray(centers, dtype=dt)
    if ctrs.shape != (n_boxes, dim):
        raise ValueError(
            f"centers must have shape {(n_boxes, dim)}, got {ctrs.shape}"
        )
    rad_arr = np.broadcast_to(np.asarray(radii, dtype=dt), (n_boxes,)).copy()
    if np.any(rad_arr <= 0.0):
        raise ValueError("All box radii must be > 0.")
    inv_rad = np.ascontiguousarray(1.0 / rad_arr, dtype=dt)

    counts = np.maximum(ends - starts, 0)
    n_chunks_per_box = (counts + vw - 1) // vw
    box_chunk_offsets = np.zeros(n_boxes + 1, dtype=np.int32)
    np.cumsum(n_chunks_per_box, out=box_chunk_offsets[1:])
    n_chunks = int(box_chunk_offsets[-1])
    box_chunk_ids = np.arange(n_chunks, dtype=np.int32)
    box_of_chunk = np.repeat(np.arange(n_boxes, dtype=np.int32), n_chunks_per_box)

    is_contiguous_order = bool(
        n_boxes > 0
        and starts[0] == 0
        and ends[-1] == n_pts
        and np.all(starts[1:] == ends[:-1])
    )
    is_aligned = bool(is_contiguous_order and np.all((counts % vw) == 0))

    if is_aligned and n_chunks > 0:
        chunk_pts = tuple(
            np.ascontiguousarray(pts_arr[:, ax].reshape(n_chunks, vw), dtype=dt)
            for ax in range(dim)
        )
        point_to_slot = np.arange(n_pts, dtype=np.int64)
    else:
        total_lanes = n_chunks * vw
        flat_pts = [
            np.repeat(ctrs[box_of_chunk, ax], vw)
            if n_chunks > 0
            else np.empty(0, dtype=dt)
            for ax in range(dim)
        ]
        point_to_slot = np.empty(n_pts, dtype=np.int64)
        for b in range(n_boxes):
            cnt = int(counts[b])
            if cnt == 0:
                continue
            s0 = int(starts[b])
            e0 = int(ends[b])
            lane0 = int(box_chunk_offsets[b]) * vw
            point_to_slot[s0:e0] = np.arange(lane0, lane0 + cnt, dtype=np.int64)
            for ax in range(dim):
                flat_pts[ax][lane0 : lane0 + cnt] = pts_arr[s0:e0, ax]
        chunk_pts = tuple(
            np.ascontiguousarray(fp.reshape(n_chunks, vw), dtype=dt)
            if total_lanes > 0
            else np.empty((0, vw), dtype=dt)
            for fp in flat_pts
        )

    centers_t = tuple(
        np.ascontiguousarray(ctrs[:, ax], dtype=dt) for ax in range(dim)
    )
    box_tile_offsets, box_tile_ids, tile_chunks, tile_valid = _build_chunk_tiles(
        n_chunks_per_box, box_chunk_offsets, box_chunk_ids, dt
    )
    return ScatteredBoxChunks(
        dim=dim,
        vec_w=vw,
        n_boxes=n_boxes,
        n_pts=n_pts,
        n_chunks=n_chunks,
        box_chunk_offsets=box_chunk_offsets,
        box_chunk_ids=box_chunk_ids,
        box_of_chunk=box_of_chunk,
        chunk_pts=chunk_pts,
        centers=centers_t,
        inv_radii=inv_rad,
        radii=rad_arr,
        point_to_chunk_slot=point_to_slot,
        is_aligned=is_aligned,
        box_tile_offsets=box_tile_offsets,
        box_tile_ids=box_tile_ids,
        tile_chunks=tile_chunks,
        tile_valid=tile_valid,
    )


def _pack_point_values(
    chunks: ScatteredBoxChunks,
    values: np.ndarray,
    dtype: np.dtype[Any],
) -> np.ndarray:
    """Pack per-point scalar values into ``(n_chunks, vec_w)`` zero-padded array."""
    v_arr = np.asarray(values, dtype=dtype)
    if chunks.is_aligned and chunks.n_chunks > 0:
        return np.ascontiguousarray(
            v_arr.reshape(chunks.n_chunks, chunks.vec_w), dtype=dtype
        )
    out = np.zeros(chunks.n_chunks * chunks.vec_w, dtype=dtype)
    if chunks.n_pts > 0:
        out[chunks.point_to_chunk_slot] = v_arr
    return np.ascontiguousarray(
        out.reshape(chunks.n_chunks, chunks.vec_w), dtype=dtype
    )


def _unpack_point_values(
    chunks: ScatteredBoxChunks,
    chunk_vals: np.ndarray,
) -> np.ndarray:
    """Unpack ``(n_chunks, vec_w)`` array back to ``(n_pts,)``."""
    if chunks.is_aligned:
        return np.ascontiguousarray(chunk_vals.reshape(chunks.n_pts))
    flat = chunk_vals.reshape(-1)
    return np.ascontiguousarray(flat[chunks.point_to_chunk_slot])
