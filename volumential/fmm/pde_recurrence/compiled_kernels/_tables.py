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
    _laplace_3d_diff_triplets,
    _radial_l2_norms_bessel,
    laplace_3d_recurrence_tables,
)


KernelBackend = Literal["auto", "loopty-c", "numpy"]
MAX_FUSED_BESSEL_ORDER = 64
_SparseStencil = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]

def _freeze(*arrs: np.ndarray) -> None:
    """Mark all arrays read-only for safe LRU caching."""
    for arr in arrs:
        arr.setflags(write=False)

@lru_cache(maxsize=128)
def _tables_3d_2d(
    order: int, normalization: SolidHarmonicNormalization = "orthonormal_ball"
) -> tuple[np.ndarray, ...]:
    """Return 2D ``(p+1, p+1)`` recurrence tables for linear Loopty indexing."""
    p = int(order)
    a_nm, b_nm, w_nm, sec_c, sub_c = laplace_3d_recurrence_tables(p)
    a_t, b_t, w_t = (np.zeros((p + 1, p + 1)) for _ in range(3))
    ic, is_ = (np.zeros((p + 1, p + 1), dtype=np.int32) for _ in range(2))
    s2, is_sch = math.sqrt(2.0), normalization == "schmidt"
    for m in range(p + 1):
        ns = np.arange(m, p + 1, dtype=np.int32)
        raw = ns * (ns + 1) + m
        a_t[m, m:], b_t[m, m:] = a_nm[raw], b_nm[raw]
        if is_sch:
            w_t[m, m:] = 1.0 if m == 0 else s2
            ic[m, m:] = ns * ns if m == 0 else ns * ns + 2 * m - 1
            is_[m, m:] = ns * ns if m == 0 else ns * ns + 2 * m
        else:
            w_t[m, m:], ic[m, m:], is_[m, m:] = w_nm[raw], raw, ns * (ns + 1) - m
    _freeze(a_t, b_t, w_t, ic, is_)
    return a_t, b_t, w_t, ic, is_, sec_c, sub_c

@lru_cache(maxsize=128)
def _bessel_3d_mode_weights(order: int, kind: str, alpha_key: float) -> np.ndarray:
    """Return 2D ``(p+1, p+1)`` ``[m, n]`` orthonormal weights for 3D Bessel."""
    p, rn = int(order), _radial_l2_norms_bessel(3, int(order), kind, alpha_key)
    w_tab = np.zeros((p + 1, p + 1))
    for n in range(p + 1):
        wm = math.sqrt((2.0 * n + 1.0) / (2.0 * math.pi)) / rn[n]
        w_tab[0, n], w_tab[1 : n + 1, n] = wm * math.sqrt(0.5), wm
    _freeze(w_tab)
    return w_tab

@lru_cache(maxsize=128)
def _bessel_2d_mode_weights(order: int, kind: str, alpha_key: float) -> np.ndarray:
    """Return 1D ``(p+1,)`` orthonormal weights for 2D Helmholtz/Yukawa."""
    w_1d = 1.0 / (math.sqrt(math.pi) * _radial_l2_norms_bessel(
        2, int(order), kind, alpha_key))
    w_1d[0] *= math.sqrt(0.5)
    _freeze(w_1d)
    return w_1d

def _pack_2term_stencil(
    n_modes: int, rows: tuple[int, ...], cols: tuple[int, ...],
    vals: tuple[float, ...],
) -> _SparseStencil:
    """Pack an exact ``<= 2`` nonzeros/row operator into four 1D arrays."""
    c0, c1 = np.zeros(n_modes, np.int32), np.zeros(n_modes, np.int32)
    v0, v1, used = np.zeros(n_modes), np.zeros(n_modes), np.zeros(n_modes, np.int8)
    for r_i, c_i, val in zip(rows, cols, vals, strict=True):
        if used[r_i] == 0:
            c0[r_i], v0[r_i], used[r_i] = c_i, val, 1
        elif used[r_i] == 1 and c0[r_i] == c_i:
            v0[r_i] += val
        elif used[r_i] == 1:
            c1[r_i], v1[r_i], used[r_i] = c_i, val, 2
        else:
            raise AssertionError(f"Diff row {r_i} exceeded 2 nonzeros")
    _freeze(c0, v0, c1, v1)
    return c0, v0, c1, v1

@lru_cache(maxsize=64)
def _laplace_3d_orthonormal_diff_ops(order: int) -> tuple[_SparseStencil, ...]:
    """Return exact :math:`O(p^2)` 2-term sparse differentiation stencils."""
    p = int(order)
    nm, w_nm = (p + 1) ** 2, laplace_3d_recurrence_tables(p)[2]
    fwd, adj = [], []
    for ax_t in _laplace_3d_diff_triplets(p):
        rs, cs, vs = (
            zip(*((r, c, v * float(w_nm[r] / w_nm[c])) for r, c, v in ax_t),
                strict=True) if ax_t else ((), (), ()))
        fwd.append(_pack_2term_stencil(nm, rs, cs, vs))
        adj.append(_pack_2term_stencil(nm, cs, rs, vs))
    return (*fwd, *adj)

def _is_uniform_radius(rad_arr: np.ndarray) -> bool:
    """Return ``True`` when all box radii agree within a relative ``1e-12`` tol."""
    return rad_arr.size <= 1 or bool(
        np.max(np.abs(rad_arr - float(rad_arr[0]))) <= 1e-12 * float(rad_arr[0]))

@lru_cache(maxsize=128)
def _idx_2d(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D mode index tables ``(idx_c, idx_s)`` of length ``order + 1``."""
    p = int(order)
    ic, is_ = np.zeros(p + 1, np.int32), np.zeros(p + 1, np.int32)
    if p >= 1:
        ns = np.arange(1, p + 1, dtype=np.int32)
        ic[1:], is_[1:] = 2 * ns - 1, 2 * ns
    _freeze(ic, is_)
    return ic, is_

@dataclass(frozen=True)
class ScatteredBoxChunks:
    """SIMD-chunked representation of multi-box CSR scattered points."""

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
    n_chunks_per_box: np.ndarray, box_chunk_offsets: np.ndarray,
    box_chunk_ids: np.ndarray, dtype: np.dtype[Any], *, max_tile: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group each box's SIMD chunks into L1-resident tiles of up to ``max_tile``."""
    nb = int(n_chunks_per_box.shape[0])
    if int(box_chunk_ids.shape[0]) == 0:
        return (np.zeros(nb + 1, np.int32), np.empty(0, np.int32),
                np.empty((0, 1), np.int32), np.empty((0, 1), dtype))
    t_ch = int(min(max_tile, int(np.max(n_chunks_per_box))))
    nt_box, bto = (n_chunks_per_box + t_ch - 1) // t_ch, np.zeros(nb + 1, np.int32)
    np.cumsum(nt_box, out=bto[1:])
    nt_tot, bti = int(bto[-1]), np.arange(int(bto[-1]), dtype=np.int32)
    if bool(np.all((n_chunks_per_box % t_ch) == 0)):
        return (bto, bti,
                np.ascontiguousarray(box_chunk_ids.reshape(nt_tot, t_ch), np.int32),
                np.ones((nt_tot, t_ch), dtype=dtype))
    tc, tv = np.empty((nt_tot, t_ch), np.int32), np.zeros((nt_tot, t_ch), dtype)
    for b in range(nb):
        if (cnt := int(n_chunks_per_box[b])) > 0:
            c0, t0, nt = int(box_chunk_offsets[b]), int(bto[b]), int(nt_box[b])
            tc[t0 : t0 + nt, :] = box_chunk_ids[c0]
            for ti in range(nt):
                s, k = ti * t_ch, min(t_ch, cnt - ti * t_ch)
                tc[t0 + ti, :k] = box_chunk_ids[c0 + s : c0 + s + k]
                tv[t0 + ti, :k] = 1.0
    return bto, bti, tc, tv

def pack_csr_box_chunks(
    box_starts: np.ndarray, box_ends: np.ndarray, centers: np.ndarray,
    radii: np.ndarray, points: np.ndarray, *, vec_w: int = 8,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float64,
) -> ScatteredBoxChunks:
    """Pack CSR multi-box scattered points into ``vec_w``-wide SIMD chunks."""
    dt, vw = np.dtype(dtype), int(vec_w)
    st, en = np.asarray(box_starts, np.int64), np.asarray(box_ends, np.int64)
    nb, pts_a = int(st.shape[0]), np.asarray(points, dtype=dt)
    if pts_a.ndim != 2 or pts_a.shape[1] not in (2, 3):
        raise ValueError(f"points must have shape (N, 2|3), got {pts_a.shape}")
    dim, n_pts, ctrs = (int(pts_a.shape[1]), int(pts_a.shape[0]),
                        np.asarray(centers, dtype=dt))
    if ctrs.shape != (nb, dim):
        raise ValueError(f"centers shape {ctrs.shape} != {(nb, dim)}")
    rad = np.broadcast_to(np.asarray(radii, dtype=dt), (nb,)).copy()
    if np.any(rad <= 0.0):
        raise ValueError("All box radii must be > 0.")
    cnts = np.maximum(en - st, 0)
    nc_b, bco = (cnts + vw - 1) // vw, np.zeros(nb + 1, np.int32)
    np.cumsum(nc_b, out=bco[1:])
    nc, bc_ids = int(bco[-1]), np.arange(int(bco[-1]), dtype=np.int32)
    box_ch = np.repeat(np.arange(nb, dtype=np.int32), nc_b)
    aligned = bool(nb > 0 and st[0] == 0 and en[-1] == n_pts
                   and np.all(st[1:] == en[:-1]) and np.all((cnts % vw) == 0))
    if aligned and nc > 0:
        ch_pts = tuple(np.ascontiguousarray(pts_a[:, ax].reshape(nc, vw), dt)
                       for ax in range(dim))
        p2s = np.arange(n_pts, dtype=np.int64)
    else:
        flat = [np.repeat(ctrs[box_ch, ax], vw) if nc > 0 else np.empty(0, dt)
                for ax in range(dim)]
        p2s = np.empty(n_pts, np.int64)
        for b in range(nb):
            if (cnt := int(cnts[b])) > 0:
                s0, e0, l0 = int(st[b]), int(en[b]), int(bco[b]) * vw
                p2s[s0:e0] = np.arange(l0, l0 + cnt, dtype=np.int64)
                for ax in range(dim):
                    flat[ax][l0 : l0 + cnt] = pts_a[s0:e0, ax]
        ch_pts = tuple(np.ascontiguousarray(fp.reshape(nc, vw), dt) if nc > 0
                       else np.empty((0, vw), dt) for fp in flat)
    bto, bti, tc, tv = _build_chunk_tiles(nc_b, bco, bc_ids, dt)
    return ScatteredBoxChunks(
        dim, vw, nb, n_pts, nc, bco, bc_ids, box_ch, ch_pts,
        tuple(np.ascontiguousarray(ctrs[:, ax], dt) for ax in range(dim)),
        np.ascontiguousarray(1.0 / rad, dt), rad, p2s, aligned, bto, bti, tc, tv)

def _pack_point_values(
    chunks: ScatteredBoxChunks, values: np.ndarray, dtype: np.dtype[Any]
) -> np.ndarray:
    """Pack per-point scalar values into ``(n_chunks, vec_w)`` zero-padded array."""
    va = np.asarray(values, dtype=dtype)
    if chunks.is_aligned and chunks.n_chunks > 0:
        return np.ascontiguousarray(va.reshape(chunks.n_chunks, chunks.vec_w), dtype)
    out = np.zeros(chunks.n_chunks * chunks.vec_w, dtype=dtype)
    if chunks.n_pts > 0:
        out[chunks.point_to_chunk_slot] = va
    return np.ascontiguousarray(out.reshape(chunks.n_chunks, chunks.vec_w), dtype)

def _unpack_point_values(
    chunks: ScatteredBoxChunks, chunk_vals: np.ndarray
) -> np.ndarray:
    """Unpack ``(n_chunks, vec_w)`` array back to ``(n_pts,)``."""
    return np.ascontiguousarray(
        chunk_vals.reshape(chunks.n_pts) if chunks.is_aligned
        else chunk_vals.reshape(-1)[chunks.point_to_chunk_slot])
