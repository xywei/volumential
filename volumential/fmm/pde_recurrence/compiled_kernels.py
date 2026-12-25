# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Loopty-verified AVX-512/OpenMP :math:`O(p^2)` scattered ``P2M`` & ``L2P`` kernels.

Every ``@kernel`` in this module is formally verified with
:class:`loopty.IslOracle` (``0 REFUTED`` facts) and compiled via
``volumential._runtime.native_c_backend.compile_native_c_kernel`` into
cached OpenMP + host-ISA (AVX-512 / AVX2) native shared libraries, with an
exact NumPy reference fallback when a C compiler is unavailable or when
``backend="numpy"`` is requested.

Design highlights:

- **Pure Cartesian trig-free 3-term solid-harmonic recurrence**: zero ``sqrt``,
  ``atan2``, ``cos``, ``sin``, or ``factorial`` in the hot Laplace/Stokes loop;
  SIMD-vectorized over ``vec_w`` points (8 FP64 / 16 FP32) completely in
  AVX-512 registers with zero basis-table memory traffic.
- **Dual normalization**: supports both ``"orthonormal_ball"`` (:math:`L^2(B_R^3)`)
  and ``"schmidt"`` (exact :mod:`volumential.fmm.exp_m2l` convention) via a
  zero-overhead table swap.
- **Composable, low-branch Loopty kernels**:

  - 3D Laplace (value, value + gradient, dipole/double-layer),
  - 3D Helmholtz & Yukawa (unconditionally stable Miller downward spherical
    Bessel kernel + L2-batched weighted solid-harmonic ``P2M``/``L2P``),
  - 3D Anisotropic elliptic / convection--diffusion (fused :math:`L^{-1}` +
    exponential gauge kernel composed with Laplace/Bessel ``P2M``/``L2P``),
  - 2D Laplace & Helmholtz (Miller cylindrical Bessel + Neumann sum),
  - 3D Stokes Lamb 3-potential velocity + pressure (single-pass multi-channel
    solid-harmonic recurrence + exact sparse :math:`O(p^2)` differentiation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Nat,
    Ragged,
    Real,
    Rows,
    dims,
    kernel,
    reduce_sum,
    scratch,
)
from loopty.math import (
    abs as l_abs,
    cos as l_cos,
    exp as l_exp,
    sin as l_sin,
    sqrt as l_sqrt,
    where as l_where,
)

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
    native_c_available,
)
from volumential.fmm.pde_recurrence.recurrences import (
    SolidHarmonicNormalization,
    _laplace_2d_weights,
    _quantize_param,
    _radial_l2_norms_bessel,
    eval_anisotropic_elliptic,
    eval_helmholtz_2d,
    eval_helmholtz_3d,
    eval_laplace_2d,
    eval_laplace_3d,
    eval_stokes_3d,
    eval_yukawa_3d,
    laplace_3d_recurrence_tables,
    reduced_spherical_bessel_i,
    reduced_spherical_bessel_j,
)
from volumential.fmm.pde_recurrence.symmetry import PDESymmetryResult


KernelBackend = Literal["auto", "loopty-c", "numpy"]

#: Maximum recurrence order supported by compiled Bessel kernels.
MAX_FUSED_BESSEL_ORDER = 64


# ---------------------------------------------------------------------------
# 1. Precomputed Linear-Index 2D Recurrence Tables (Zero Quadratic Indexing)
# ---------------------------------------------------------------------------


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


def _apply_sparse_right(mat: np.ndarray, stencil_t: _SparseStencil) -> np.ndarray:
    """Compute ``mat @ op`` in :math:`O(N_{\\text{box}} p^2)` using ``op.T``."""
    c0, v0, c1, v1 = stencil_t
    if mat.shape[0] == 0:
        return np.zeros_like(mat, dtype=np.float64)
    if _resolve_backend("auto") == "loopty-c":
        mat_c = np.ascontiguousarray(mat, dtype=np.float64)
        out = np.empty_like(mat_c)
        knl = _compile_apply_2term_stencil_c()
        knl(mat=mat_c, c0=c0, v0=v0, c1=c1, v1=v1, out=out)
        return out
    return mat[:, c0] * v0[None, :] + mat[:, c1] * v1[None, :]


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


# ---------------------------------------------------------------------------
# 2. CSR-to-SIMD-Chunk Packing (Reusable Across Calls & Tree Solves)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 3. Pure Loopty @kernel Definitions (All Verified 0 REFUTED under IslOracle)
# ---------------------------------------------------------------------------


_n_boxes, _n_modes, _p_p1, _n_chunks, _n_rhs, _n_tiles, _t_ch, vec_w = dims(
    "n_boxes n_modes p_p1 n_chunks n_rhs n_tiles t_ch vec_w"
)
_bchunks = Ragged("bchunks")
_btiles = Ragged("btiles")
_T_val = DType("T_val", default=Real, kind="floating")


@kernel
def apply_2term_stencil_loopty_kernel(
    mat: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    c0: Arr[Fin[_n_modes], Fin[_n_modes]],
    v0: Arr[Fin[_n_modes], _T_val],
    c1: Arr[Fin[_n_modes], Fin[_n_modes]],
    v1: Arr[Fin[_n_modes], _T_val],
    out: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
):
    """Apply an exact 2-term :math:`O(p^2)` sparse differentiation stencil
    across all boxes in parallel (zero dense :math:`O(p^4)` storage or matmul).
    """
    for b in out.dom:
        for k in out.dom[b]:
            out[b, k] = mat[b, c0[k]] * v0[k] + mat[b, c1[k]] * v1[k]


def _tree_sum(terms: list[Any]) -> Any:
    """Fold *terms* into a balanced binary sum without dynamic loops."""
    n = len(terms)
    if n == 1:
        return terms[0]
    if n == 2:
        return terms[0] + terms[1]
    mid = n // 2
    return _tree_sum(terms[:mid]) + _tree_sum(terms[mid:])


@kernel
def p2m_laplace_3d_loopty_kernel(
    box_tiles: Arr[Fin[_n_boxes], _btiles, Fin[_n_tiles]],
    tile_chunks: Arr[Fin[_n_tiles], Fin[_t_ch], Fin[_n_chunks]],
    tile_valid: Arr[Fin[_n_tiles], Fin[_t_ch], _T_val],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    *,
    vec_w: Const[int] = 8,
    t_cap: Const[int] = 8,
    p_cap: Const[int] = 36,
):
    """3D Laplace :math:`O(p^2)` scattered ``P2M`` via L1-tiled ``m``-outer
    trig-free Cartesian 3-term recurrence accumulating vertically across
    ``vec_w`` SIMD lanes into ``(p_cap + 1, vec_w)`` L1 buffers (zero
    horizontal reductions and zero indirect indexing inside the hot loop).
    """
    if (_p_p1 <= p_cap + 1) & (_t_ch <= t_cap):
        for b in mp.dom:
            for k0 in mp.dom[b]:
                mp[b, k0] = 0.0
            cxb = cx[b]
            cyb = cy[b]
            czb = cz[b]
            ir = inv_r[b]
            for ti in box_tiles.dom[b]:
                tl = box_tiles[b, ti]
                x = scratch((t_cap, vec_w), dtype=_T_val)
                y = scratch((t_cap, vec_w), dtype=_T_val)
                z = scratch((t_cap, vec_w), dtype=_T_val)
                r2 = scratch((t_cap, vec_w), dtype=_T_val)
                qv = scratch((t_cap, vec_w), dtype=_T_val)
                cm = scratch((t_cap, vec_w), dtype=_T_val)
                sm = scratch((t_cap, vec_w), dtype=_T_val)
                mc_n = scratch((p_cap + 1, vec_w), dtype=_T_val)
                ms_n = scratch((p_cap + 1, vec_w), dtype=_T_val)
                for c0 in Fin[_t_ch]:
                    ch = tile_chunks[tl, c0]
                    w_val = tile_valid[tl, c0]
                    for v in Fin[vec_w]:
                        xv = (px[ch, v] - cxb) * ir
                        yv = (py[ch, v] - cyb) * ir
                        zv = (pz[ch, v] - czb) * ir
                        x[c0, v] = xv
                        y[c0, v] = yv
                        z[c0, v] = zv
                        r2[c0, v] = xv * xv + yv * yv + zv * zv
                        qv[c0, v] = q[ch, v] * w_val
                        cm[c0, v] = 1.0
                        sm[c0, v] = 0.0
                for m in Fin[_p_p1]:
                    for n0 in Fin[_p_p1]:
                        if n0 >= m:
                            for v in Fin[vec_w]:
                                mc_n[n0, v] = 0.0
                                ms_n[n0, v] = 0.0
                    for c1 in Fin[_t_ch]:
                        qc = scratch((vec_w,), dtype=_T_val)
                        qs = scratch((vec_w,), dtype=_T_val)
                        p2 = scratch((vec_w,), dtype=_T_val)
                        p1 = scratch((vec_w,), dtype=_T_val)
                        t0 = scratch((vec_w,), dtype=_T_val)
                        t1 = scratch((vec_w,), dtype=_T_val)
                        if m > 0:
                            sc = sec_c[m]
                            for v in Fin[vec_w]:
                                t0[v] = sc * (
                                    x[c1, v] * cm[c1, v] - y[c1, v] * sm[c1, v]
                                )
                            for v in Fin[vec_w]:
                                t1[v] = sc * (
                                    y[c1, v] * cm[c1, v] + x[c1, v] * sm[c1, v]
                                )
                            for v in Fin[vec_w]:
                                cm[c1, v] = t0[v]
                            for v in Fin[vec_w]:
                                sm[c1, v] = t1[v]
                        for v in Fin[vec_w]:
                            qc[v] = qv[c1, v] * cm[c1, v]
                        for v in Fin[vec_w]:
                            qs[v] = qv[c1, v] * sm[c1, v]
                        for v in Fin[vec_w]:
                            p2[v] = 1.0
                        for v in Fin[vec_w]:
                            mc_n[m, v] += qc[v]
                        for v in Fin[vec_w]:
                            ms_n[m, v] += qs[v]
                        if m + 1 < _p_p1:
                            sbc = sub_c[m]
                            for v in Fin[vec_w]:
                                p1[v] = sbc * z[c1, v]
                            for v in Fin[vec_w]:
                                mc_n[m + 1, v] += qc[v] * p1[v]
                            for v in Fin[vec_w]:
                                ms_n[m + 1, v] += qs[v] * p1[v]
                        for n in Fin[_p_p1]:
                            if n >= m + 2:
                                an_c = a_tab[m, n]
                                bn_c = b_tab[m, n]
                                for v in Fin[vec_w]:
                                    t0[v] = (an_c * z[c1, v]) * p1[v] - (
                                        bn_c * r2[c1, v]
                                    ) * p2[v]
                                for v in Fin[vec_w]:
                                    p2[v] = p1[v]
                                for v in Fin[vec_w]:
                                    p1[v] = t0[v]
                                for v in Fin[vec_w]:
                                    mc_n[n, v] += qc[v] * t0[v]
                                for v in Fin[vec_w]:
                                    ms_n[n, v] += qs[v] * t0[v]
                    for n1 in Fin[_p_p1]:
                        if n1 >= m:
                            wmn = w_tab[m, n1]
                            mp[b, idx_c[m, n1]] += wmn * _tree_sum(
                                [mc_n[n1, v] for v in range(vec_w)]
                            )
                            if m > 0:
                                mp[b, idx_s[m, n1]] += wmn * _tree_sum(
                                    [ms_n[n1, v] for v in range(vec_w)]
                                )


@kernel
def l2p_laplace_3d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """3D Laplace :math:`O(p^2)` scattered ``L2P`` via factored trig-free
    Cartesian 3-term solid-harmonic recurrence
    :math:`R_n^{\\pm m} = A_n^m(z, r^2)\\,\\{C_m(x,y), S_m(x,y)\\}`.
    """
    for ch in pot.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        czb = cz[b]
        ir = inv_r[b]
        x = scratch((vec_w,), dtype=_T_val)
        y = scratch((vec_w,), dtype=_T_val)
        z = scratch((vec_w,), dtype=_T_val)
        r2 = scratch((vec_w,), dtype=_T_val)
        acc = scratch((vec_w,), dtype=_T_val)
        cm = scratch((vec_w,), dtype=_T_val)
        sm = scratch((vec_w,), dtype=_T_val)
        p2 = scratch((vec_w,), dtype=_T_val)
        p1 = scratch((vec_w,), dtype=_T_val)
        sc_acc = scratch((vec_w,), dtype=_T_val)
        ss_acc = scratch((vec_w,), dtype=_T_val)
        t0 = scratch((vec_w,), dtype=_T_val)
        t1 = scratch((vec_w,), dtype=_T_val)
        for v in Fin[vec_w]:
            xv = (px[ch, v] - cxb) * ir
            yv = (py[ch, v] - cyb) * ir
            zv = (pz[ch, v] - czb) * ir
            x[v] = xv
            y[v] = yv
            z[v] = zv
            r2[v] = xv * xv + yv * yv + zv * zv
            acc[v] = 0.0
            cm[v] = 1.0
            sm[v] = 0.0
        for m in Fin[_p_p1]:
            if m > 0:
                sc = sec_c[m]
                for v in Fin[vec_w]:
                    t0[v] = sc * (x[v] * cm[v] - y[v] * sm[v])
                    t1[v] = sc * (y[v] * cm[v] + x[v] * sm[v])
                for v in Fin[vec_w]:
                    cm[v] = t0[v]
                    sm[v] = t1[v]
            wm0 = w_tab[m, m]
            lc0 = loc[b, idx_c[m, m]] * wm0
            ls0 = loc[b, idx_s[m, m]] * wm0
            for v in Fin[vec_w]:
                p2[v] = 1.0
                sc_acc[v] = lc0
                ss_acc[v] = ls0
            if m + 1 < _p_p1:
                sbc = sub_c[m]
                wm1 = w_tab[m, m + 1]
                lc1 = loc[b, idx_c[m, m + 1]] * wm1
                ls1 = loc[b, idx_s[m, m + 1]] * wm1
                for v in Fin[vec_w]:
                    pv1 = sbc * z[v]
                    p1[v] = pv1
                    sc_acc[v] += lc1 * pv1
                    ss_acc[v] += ls1 * pv1
            for n in Fin[_p_p1]:
                if n >= m + 2:
                    an_c = a_tab[m, n]
                    bn_c = b_tab[m, n]
                    wmn = w_tab[m, n]
                    lcn = loc[b, idx_c[m, n]] * wmn
                    lsn = loc[b, idx_s[m, n]] * wmn
                    for v in Fin[vec_w]:
                        t0[v] = (an_c * z[v]) * p1[v] - (bn_c * r2[v]) * p2[v]
                        sc_acc[v] += lcn * t0[v]
                        ss_acc[v] += lsn * t0[v]
                    for v in Fin[vec_w]:
                        p2[v] = p1[v]
                        p1[v] = t0[v]
            for v in Fin[vec_w]:
                acc[v] += sc_acc[v] * cm[v] + ss_acc[v] * sm[v]
        for v in Fin[vec_w]:
            pot[ch, v] = acc[v]


@kernel
def p2m_laplace_3d_mrhs_loopty_kernel(
    box_chunks: Arr[Fin[_n_boxes], _bchunks, Fin[_n_chunks]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q_rhs: Arr[Fin[_n_rhs], Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    mp: Arr[Fin[_n_boxes], Fin[_n_rhs], Fin[_n_modes], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """Multi-channel 3D Laplace ``P2M`` sharing one solid-harmonic recurrence
    (used for dipole/double-layer ``P2M`` and 3D Stokes Lamb ``P2M``).
    """
    for b in mp.dom:
        for r0 in mp.dom[b]:
            for k0 in mp.dom[b, r0]:
                mp[b, r0, k0] = 0.0
        cxb = cx[b]
        cyb = cy[b]
        czb = cz[b]
        ir = inv_r[b]
        for ci in box_chunks.dom[b]:
            ch = box_chunks[b, ci]
            x = scratch((vec_w,), dtype=_T_val)
            y = scratch((vec_w,), dtype=_T_val)
            z = scratch((vec_w,), dtype=_T_val)
            r2 = scratch((vec_w,), dtype=_T_val)
            cm = scratch((vec_w,), dtype=_T_val)
            sm = scratch((vec_w,), dtype=_T_val)
            p2 = scratch((vec_w,), dtype=_T_val)
            p1 = scratch((vec_w,), dtype=_T_val)
            cv = scratch((vec_w,), dtype=_T_val)
            sv = scratch((vec_w,), dtype=_T_val)
            t0 = scratch((vec_w,), dtype=_T_val)
            t1 = scratch((vec_w,), dtype=_T_val)
            for v in Fin[vec_w]:
                xv = (px[ch, v] - cxb) * ir
                yv = (py[ch, v] - cyb) * ir
                zv = (pz[ch, v] - czb) * ir
                x[v] = xv
                y[v] = yv
                z[v] = zv
                r2[v] = xv * xv + yv * yv + zv * zv
                cm[v] = 1.0
                sm[v] = 0.0
            for m in Fin[_p_p1]:
                if m > 0:
                    sc = sec_c[m]
                    for v in Fin[vec_w]:
                        t0[v] = sc * (x[v] * cm[v] - y[v] * sm[v])
                        t1[v] = sc * (y[v] * cm[v] + x[v] * sm[v])
                    for v in Fin[vec_w]:
                        cm[v] = t0[v]
                        sm[v] = t1[v]
                for v in Fin[vec_w]:
                    p2[v] = 1.0
                wm0 = w_tab[m, m]
                for r in Fin[_n_rhs]:
                    mp[b, r, idx_c[m, m]] += wm0 * reduce_sum(
                        q_rhs[r, ch, v] * cm[v] for v in Fin[vec_w]
                    )
                    if m > 0:
                        mp[b, r, idx_s[m, m]] += wm0 * reduce_sum(
                            q_rhs[r, ch, v] * sm[v] for v in Fin[vec_w]
                        )
                if m + 1 < _p_p1:
                    sbc = sub_c[m]
                    for v in Fin[vec_w]:
                        pv1 = sbc * z[v]
                        p1[v] = pv1
                        cv[v] = pv1 * cm[v]
                        sv[v] = pv1 * sm[v]
                    wm1 = w_tab[m, m + 1]
                    for r in Fin[_n_rhs]:
                        mp[b, r, idx_c[m, m + 1]] += wm1 * reduce_sum(
                            q_rhs[r, ch, v] * cv[v] for v in Fin[vec_w]
                        )
                        if m > 0:
                            mp[b, r, idx_s[m, m + 1]] += wm1 * reduce_sum(
                                q_rhs[r, ch, v] * sv[v] for v in Fin[vec_w]
                            )
                for n in Fin[_p_p1]:
                    if n >= m + 2:
                        an_c = a_tab[m, n]
                        bn_c = b_tab[m, n]
                        wmn = w_tab[m, n]
                        for v in Fin[vec_w]:
                            t0[v] = (an_c * z[v]) * p1[v] - (bn_c * r2[v]) * p2[v]
                            cv[v] = t0[v] * cm[v]
                            sv[v] = t0[v] * sm[v]
                        for v in Fin[vec_w]:
                            p2[v] = p1[v]
                            p1[v] = t0[v]
                        for r in Fin[_n_rhs]:
                            mp[b, r, idx_c[m, n]] += wmn * reduce_sum(
                                q_rhs[r, ch, v] * cv[v] for v in Fin[vec_w]
                            )
                            if m > 0:
                                mp[b, r, idx_s[m, n]] += wmn * reduce_sum(
                                    q_rhs[r, ch, v] * sv[v] for v in Fin[vec_w]
                                )


@kernel
def l2p_laplace_3d_mrhs_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    loc: Arr[Fin[_n_boxes], Fin[_n_rhs], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[_n_rhs], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
    rhs_cap: Const[int] = 12,
):
    """Multi-channel 3D Laplace ``L2P`` sharing one solid-harmonic recurrence
    (powers value+gradient ``L2P`` with ``n_rhs=4`` and 3D Stokes Lamb ``L2P``
    with ``n_rhs=11``), keeping per-channel accumulators in L1 scratch and
    multiplying by ``(cm, sm)`` once per order ``m``.
    """
    if _n_rhs <= rhs_cap:
        for ch in pot.dom:
            b = box_of_chunk[ch]
            cxb = cx[b]
            cyb = cy[b]
            czb = cz[b]
            ir = inv_r[b]
            x = scratch((vec_w,), dtype=_T_val)
            y = scratch((vec_w,), dtype=_T_val)
            z = scratch((vec_w,), dtype=_T_val)
            r2 = scratch((vec_w,), dtype=_T_val)
            cm = scratch((vec_w,), dtype=_T_val)
            sm = scratch((vec_w,), dtype=_T_val)
            p2 = scratch((vec_w,), dtype=_T_val)
            p1 = scratch((vec_w,), dtype=_T_val)
            t0 = scratch((vec_w,), dtype=_T_val)
            t1 = scratch((vec_w,), dtype=_T_val)
            acc = scratch((rhs_cap, vec_w), dtype=_T_val)
            sc_acc = scratch((rhs_cap, vec_w), dtype=_T_val)
            ss_acc = scratch((rhs_cap, vec_w), dtype=_T_val)
            for v in Fin[vec_w]:
                xv = (px[ch, v] - cxb) * ir
                yv = (py[ch, v] - cyb) * ir
                zv = (pz[ch, v] - czb) * ir
                x[v] = xv
                y[v] = yv
                z[v] = zv
                r2[v] = xv * xv + yv * yv + zv * zv
                cm[v] = 1.0
                sm[v] = 0.0
            for m in Fin[_p_p1]:
                if m > 0:
                    sc = sec_c[m]
                    for v in Fin[vec_w]:
                        t0[v] = sc * (x[v] * cm[v] - y[v] * sm[v])
                        t1[v] = sc * (y[v] * cm[v] + x[v] * sm[v])
                    for v in Fin[vec_w]:
                        cm[v] = t0[v]
                        sm[v] = t1[v]
                for v in Fin[vec_w]:
                    p2[v] = 1.0
                wm0 = w_tab[m, m]
                for r in Fin[_n_rhs]:
                    lc0 = loc[b, r, idx_c[m, m]] * wm0
                    ls0 = loc[b, r, idx_s[m, m]] * wm0
                    for v in Fin[vec_w]:
                        sc_acc[r, v] = lc0
                        ss_acc[r, v] = ls0
                if m + 1 < _p_p1:
                    sbc = sub_c[m]
                    for v in Fin[vec_w]:
                        p1[v] = sbc * z[v]
                    wm1 = w_tab[m, m + 1]
                    for r in Fin[_n_rhs]:
                        lc1 = loc[b, r, idx_c[m, m + 1]] * wm1
                        ls1 = loc[b, r, idx_s[m, m + 1]] * wm1
                        for v in Fin[vec_w]:
                            sc_acc[r, v] += lc1 * p1[v]
                            ss_acc[r, v] += ls1 * p1[v]
                for n in Fin[_p_p1]:
                    if n >= m + 2:
                        an_c = a_tab[m, n]
                        bn_c = b_tab[m, n]
                        wmn = w_tab[m, n]
                        for v in Fin[vec_w]:
                            t0[v] = (an_c * z[v]) * p1[v] - (bn_c * r2[v]) * p2[v]
                        for v in Fin[vec_w]:
                            p2[v] = p1[v]
                            p1[v] = t0[v]
                        for r in Fin[_n_rhs]:
                            lcn = loc[b, r, idx_c[m, n]] * wmn
                            lsn = loc[b, r, idx_s[m, n]] * wmn
                            for v in Fin[vec_w]:
                                sc_acc[r, v] += lcn * t0[v]
                                ss_acc[r, v] += lsn * t0[v]
                for r in Fin[_n_rhs]:
                    for v in Fin[vec_w]:
                        acc[r, v] += sc_acc[r, v] * cm[v] + ss_acc[r, v] * sm[v]
            for r0 in Fin[_n_rhs]:
                for v in Fin[vec_w]:
                    pot[ch, r0, v] = acc[r0, v]


@kernel
def miller_bessel_3d_loopty_kernel(
    n_miller: Nat,
    param: _T_val,
    exp_shift: _T_val,
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    fn_out: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
    is_yukawa: Const[int] = 0,
):
    """Unconditionally stable Miller downward recurrence for reduced 3D
    spherical Bessel factors :math:`f_n(kr)` (Helmholtz) or
    :math:`e^{-\\alpha} f_n^{\\mathrm{yuk}}(\\kappa r)` (Yukawa).
    """
    for ch in fn_out.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        czb = cz[b]
        z_b = scratch((vec_w,), dtype=_T_val)
        z2_b = scratch((vec_w,), dtype=_T_val)
        q_next = scratch((vec_w,), dtype=_T_val)
        q_curr = scratch((vec_w,), dtype=_T_val)
        q_prev = scratch((vec_w,), dtype=_T_val)
        ov_s = scratch((vec_w,), dtype=_T_val)
        sc_b = scratch((vec_w,), dtype=_T_val)
        t0 = scratch((vec_w,), dtype=_T_val)
        t1 = scratch((vec_w,), dtype=_T_val)
        c1 = scratch((vec_w,), dtype=_T_val)
        c2 = scratch((vec_w,), dtype=_T_val)
        s2 = scratch((vec_w,), dtype=_T_val)
        for v in Fin[vec_w]:
            dxv = px[ch, v] - cxb
            dyv = py[ch, v] - cyb
            dzv = pz[ch, v] - czb
            z2v = (param * param) * (dxv * dxv + dyv * dyv + dzv * dzv)
            z2_b[v] = z2v
            z_b[v] = l_sqrt(z2v)
            q_next[v] = 0.0
            q_curr[v] = 1.0
        for k_step in Fin[n_miller]:
            n_idx = n_miller - k_step
            if n_idx < _p_p1:
                for v in Fin[vec_w]:
                    fn_out[ch, n_idx, v] = q_curr[v]
            coef = 1.0 / ((2.0 * n_idx + 1.0) * (2.0 * n_idx + 3.0))
            for v in Fin[vec_w]:
                if is_yukawa == 1:
                    q_prev[v] = q_curr[v] + (coef * z2_b[v]) * q_next[v]
                else:
                    q_prev[v] = q_curr[v] - (coef * z2_b[v]) * q_next[v]
            for v in Fin[vec_w]:
                ov_s[v] = l_where(l_abs(q_prev[v]) > 1.0e16, 1.0e-16, 1.0)
            for v in Fin[vec_w]:
                q_next[v] = q_curr[v] * ov_s[v]
                q_curr[v] = q_prev[v] * ov_s[v]
            if n_idx < _p_p1:
                for j_s in Fin[_p_p1]:
                    if j_s >= n_idx:
                        for v in Fin[vec_w]:
                            fn_out[ch, j_s, v] = fn_out[ch, j_s, v] * ov_s[v]
        for v in Fin[vec_w]:
            zv0 = z_b[v]
            t0[v] = l_where(zv0 < 0.05, 1.0, zv0)
        if is_yukawa == 1:
            for v in Fin[vec_w]:
                zv0 = z_b[v]
                z2v0 = z2_b[v]
                zs = t0[v]
                f0_sm = l_exp(-exp_shift) * (
                    1.0
                    + z2v0
                    * (
                        1.0 / 6.0
                        + z2v0
                        * (1.0 / 120.0 + z2v0 * (1.0 / 5040.0 + z2v0 / 362880.0))
                    )
                )
                f0_lg = (l_exp(zs - exp_shift) - l_exp(-zs - exp_shift)) / (2.0 * zs)
                sc_b[v] = l_where(zv0 < 0.05, f0_sm, f0_lg) / q_curr[v]
        else:
            for v in Fin[vec_w]:
                zv0 = z_b[v]
                z2v0 = z2_b[v]
                zs = t0[v]
                f0_sm = 1.0 - z2v0 * (
                    1.0 / 6.0
                    - z2v0 * (1.0 / 120.0 - z2v0 * (1.0 / 5040.0 - z2v0 / 362880.0))
                )
                f1_sm = 1.0 - z2v0 * (
                    0.1
                    - z2v0
                    * (1.0 / 280.0 - z2v0 * (1.0 / 15120.0 - z2v0 / 1330560.0))
                )
                t1[v] = l_where(zv0 < 0.05, f0_sm, l_sin(zs) / zs)
                c1[v] = l_where(
                    zv0 < 0.05,
                    f1_sm,
                    3.0 * (l_sin(zs) - zs * l_cos(zs)) / (zs * zs * zs),
                )
                q0v = q_curr[v]
                q1v = q_next[v]
                c2[v] = l_where(l_abs(q0v) >= 0.5 * l_abs(q1v), q0v, 1.0)
                s2[v] = l_where(l_abs(q0v) >= 0.5 * l_abs(q1v), 1.0, q1v)
            for v in Fin[vec_w]:
                sc_b[v] = l_where(
                    l_abs(q_curr[v]) >= 0.5 * l_abs(q_next[v]),
                    t1[v] / c2[v],
                    c1[v] / s2[v],
                )
        for n_s in Fin[_p_p1]:
            if n_s == 0:
                for v in Fin[vec_w]:
                    fn_out[ch, 0, v] = q_curr[v] * sc_b[v]
            else:
                for v in Fin[vec_w]:
                    fn_out[ch, n_s, v] = fn_out[ch, n_s, v] * sc_b[v]


@kernel
def p2m_weighted_3d_loopty_kernel(
    box_tiles: Arr[Fin[_n_boxes], _btiles, Fin[_n_tiles]],
    tile_chunks: Arr[Fin[_n_tiles], Fin[_t_ch], Fin[_n_chunks]],
    tile_valid: Arr[Fin[_n_tiles], Fin[_t_ch], _T_val],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    *,
    vec_w: Const[int] = 8,
    t_cap: Const[int] = 8,
    p_cap: Const[int] = 36,
):
    """3D Helmholtz/Yukawa :math:`O(p^2)` ``P2M`` applying radial Bessel
    factors ``fn_in[ch, n, v]`` via L1-tiled ``m``-outer vertical-SIMD
    accumulation into ``(p_cap + 1, vec_w)`` L1 buffers.
    """
    if (_p_p1 <= p_cap + 1) & (_t_ch <= t_cap):
        for b in mp.dom:
            for k0 in mp.dom[b]:
                mp[b, k0] = 0.0
            cxb = cx[b]
            cyb = cy[b]
            czb = cz[b]
            ir = inv_r[b]
            for ti in box_tiles.dom[b]:
                tl = box_tiles[b, ti]
                x = scratch((t_cap, vec_w), dtype=_T_val)
                y = scratch((t_cap, vec_w), dtype=_T_val)
                z = scratch((t_cap, vec_w), dtype=_T_val)
                r2 = scratch((t_cap, vec_w), dtype=_T_val)
                qv = scratch((t_cap, vec_w), dtype=_T_val)
                cm = scratch((t_cap, vec_w), dtype=_T_val)
                sm = scratch((t_cap, vec_w), dtype=_T_val)
                mc_n = scratch((p_cap + 1, vec_w), dtype=_T_val)
                ms_n = scratch((p_cap + 1, vec_w), dtype=_T_val)
                for c0 in Fin[_t_ch]:
                    ch = tile_chunks[tl, c0]
                    w_val = tile_valid[tl, c0]
                    for v in Fin[vec_w]:
                        xv = (px[ch, v] - cxb) * ir
                        yv = (py[ch, v] - cyb) * ir
                        zv = (pz[ch, v] - czb) * ir
                        x[c0, v] = xv
                        y[c0, v] = yv
                        z[c0, v] = zv
                        r2[c0, v] = xv * xv + yv * yv + zv * zv
                        qv[c0, v] = q[ch, v] * w_val
                        cm[c0, v] = 1.0
                        sm[c0, v] = 0.0
                for m in Fin[_p_p1]:
                    for n0 in Fin[_p_p1]:
                        if n0 >= m:
                            for v in Fin[vec_w]:
                                mc_n[n0, v] = 0.0
                                ms_n[n0, v] = 0.0
                    for c1 in Fin[_t_ch]:
                        ch1 = tile_chunks[tl, c1]
                        qc = scratch((vec_w,), dtype=_T_val)
                        qs = scratch((vec_w,), dtype=_T_val)
                        p2 = scratch((vec_w,), dtype=_T_val)
                        p1 = scratch((vec_w,), dtype=_T_val)
                        t0 = scratch((vec_w,), dtype=_T_val)
                        t1 = scratch((vec_w,), dtype=_T_val)
                        if m > 0:
                            sc = sec_c[m]
                            for v in Fin[vec_w]:
                                t0[v] = sc * (
                                    x[c1, v] * cm[c1, v] - y[c1, v] * sm[c1, v]
                                )
                            for v in Fin[vec_w]:
                                t1[v] = sc * (
                                    y[c1, v] * cm[c1, v] + x[c1, v] * sm[c1, v]
                                )
                            for v in Fin[vec_w]:
                                cm[c1, v] = t0[v]
                            for v in Fin[vec_w]:
                                sm[c1, v] = t1[v]
                        for v in Fin[vec_w]:
                            qc[v] = qv[c1, v] * cm[c1, v]
                        for v in Fin[vec_w]:
                            qs[v] = qv[c1, v] * sm[c1, v]
                        for v in Fin[vec_w]:
                            p2[v] = 1.0
                        for v in Fin[vec_w]:
                            t1[v] = fn_in[ch1, m, v]
                        for v in Fin[vec_w]:
                            mc_n[m, v] += qc[v] * t1[v]
                        for v in Fin[vec_w]:
                            ms_n[m, v] += qs[v] * t1[v]
                        if m + 1 < _p_p1:
                            sbc = sub_c[m]
                            for v in Fin[vec_w]:
                                p1[v] = sbc * z[c1, v]
                            for v in Fin[vec_w]:
                                t1[v] = fn_in[ch1, m + 1, v] * p1[v]
                            for v in Fin[vec_w]:
                                mc_n[m + 1, v] += qc[v] * t1[v]
                            for v in Fin[vec_w]:
                                ms_n[m + 1, v] += qs[v] * t1[v]
                        for n in Fin[_p_p1]:
                            if n >= m + 2:
                                an_c = a_tab[m, n]
                                bn_c = b_tab[m, n]
                                for v in Fin[vec_w]:
                                    t0[v] = (an_c * z[c1, v]) * p1[v] - (
                                        bn_c * r2[c1, v]
                                    ) * p2[v]
                                for v in Fin[vec_w]:
                                    p2[v] = p1[v]
                                for v in Fin[vec_w]:
                                    p1[v] = t0[v]
                                for v in Fin[vec_w]:
                                    t1[v] = fn_in[ch1, n, v] * t0[v]
                                for v in Fin[vec_w]:
                                    mc_n[n, v] += qc[v] * t1[v]
                                for v in Fin[vec_w]:
                                    ms_n[n, v] += qs[v] * t1[v]
                    for n1 in Fin[_p_p1]:
                        if n1 >= m:
                            wmn = w_tab[m, n1]
                            mp[b, idx_c[m, n1]] += wmn * _tree_sum(
                                [mc_n[n1, v] for v in range(vec_w)]
                            )
                            if m > 0:
                                mp[b, idx_s[m, n1]] += wmn * _tree_sum(
                                    [ms_n[n1, v] for v in range(vec_w)]
                                )


@kernel
def l2p_weighted_3d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """3D Helmholtz/Yukawa :math:`O(p^2)` ``L2P`` applying radial Bessel
    factors ``fn_in[ch, n, v]`` to the factored trig-free Cartesian recurrence.
    """
    for ch in pot.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        czb = cz[b]
        ir = inv_r[b]
        x = scratch((vec_w,), dtype=_T_val)
        y = scratch((vec_w,), dtype=_T_val)
        z = scratch((vec_w,), dtype=_T_val)
        r2 = scratch((vec_w,), dtype=_T_val)
        acc = scratch((vec_w,), dtype=_T_val)
        cm = scratch((vec_w,), dtype=_T_val)
        sm = scratch((vec_w,), dtype=_T_val)
        p2 = scratch((vec_w,), dtype=_T_val)
        p1 = scratch((vec_w,), dtype=_T_val)
        sc_acc = scratch((vec_w,), dtype=_T_val)
        ss_acc = scratch((vec_w,), dtype=_T_val)
        t0 = scratch((vec_w,), dtype=_T_val)
        t1 = scratch((vec_w,), dtype=_T_val)
        for v in Fin[vec_w]:
            xv = (px[ch, v] - cxb) * ir
            yv = (py[ch, v] - cyb) * ir
            zv = (pz[ch, v] - czb) * ir
            x[v] = xv
            y[v] = yv
            z[v] = zv
            r2[v] = xv * xv + yv * yv + zv * zv
            acc[v] = 0.0
            cm[v] = 1.0
            sm[v] = 0.0
        for m in Fin[_p_p1]:
            if m > 0:
                sc = sec_c[m]
                for v in Fin[vec_w]:
                    t0[v] = sc * (x[v] * cm[v] - y[v] * sm[v])
                    t1[v] = sc * (y[v] * cm[v] + x[v] * sm[v])
                for v in Fin[vec_w]:
                    cm[v] = t0[v]
                    sm[v] = t1[v]
            wm0 = w_tab[m, m]
            lc0 = loc[b, idx_c[m, m]] * wm0
            ls0 = loc[b, idx_s[m, m]] * wm0
            for v in Fin[vec_w]:
                fn0 = fn_in[ch, m, v]
                p2[v] = 1.0
                sc_acc[v] = lc0 * fn0
                ss_acc[v] = ls0 * fn0
            if m + 1 < _p_p1:
                sbc = sub_c[m]
                wm1 = w_tab[m, m + 1]
                lc1 = loc[b, idx_c[m, m + 1]] * wm1
                ls1 = loc[b, idx_s[m, m + 1]] * wm1
                for v in Fin[vec_w]:
                    pv1 = sbc * z[v]
                    p1[v] = pv1
                    wf1 = fn_in[ch, m + 1, v] * pv1
                    sc_acc[v] += lc1 * wf1
                    ss_acc[v] += ls1 * wf1
            for n in Fin[_p_p1]:
                if n >= m + 2:
                    an_c = a_tab[m, n]
                    bn_c = b_tab[m, n]
                    wmn = w_tab[m, n]
                    lcn = loc[b, idx_c[m, n]] * wmn
                    lsn = loc[b, idx_s[m, n]] * wmn
                    for v in Fin[vec_w]:
                        t0[v] = (an_c * z[v]) * p1[v] - (bn_c * r2[v]) * p2[v]
                        wf = fn_in[ch, n, v] * t0[v]
                        sc_acc[v] += lcn * wf
                        ss_acc[v] += lsn * wf
                    for v in Fin[vec_w]:
                        p2[v] = p1[v]
                        p1[v] = t0[v]
            for v in Fin[vec_w]:
                acc[v] += sc_acc[v] * cm[v] + ss_acc[v] * sm[v]
        for v in Fin[vec_w]:
            pot[ch, v] = acc[v]


@kernel
def affine_gauge_3d_loopty_kernel(
    l_inv: Arr[Fin[3], Fin[3], _T_val],
    b_tilde: Arr[Fin[3], _T_val],
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    xt_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    yt_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    zt_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    gauge_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """Fused 3D affine coordinate transform :math:`\\tilde{\\mathbf{x}} =
    L^{-1}(\\mathbf{x} - \\mathbf{c}_b)` and exponential drift gauge
    :math:`e^{-\\tilde{\\mathbf{b}}\\cdot\\tilde{\\mathbf{x}}}`.
    """
    for ch in xt_out.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        czb = cz[b]
        for v in Fin[vec_w]:
            dxv = px[ch, v] - cxb
            dyv = py[ch, v] - cyb
            dzv = pz[ch, v] - czb
            xt = l_inv[0, 0] * dxv + l_inv[0, 1] * dyv + l_inv[0, 2] * dzv
            yt = l_inv[1, 0] * dxv + l_inv[1, 1] * dyv + l_inv[1, 2] * dzv
            zt = l_inv[2, 0] * dxv + l_inv[2, 1] * dyv + l_inv[2, 2] * dzv
            xt_out[ch, v] = xt
            yt_out[ch, v] = yt
            zt_out[ch, v] = zt
            gauge_out[ch, v] = l_exp(
                -(b_tilde[0] * xt + b_tilde[1] * yt + b_tilde[2] * zt)
            )


@kernel
def p2m_laplace_2d_loopty_kernel(
    box_chunks: Arr[Fin[_n_boxes], _bchunks, Fin[_n_chunks]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    w_modes: Arr[Fin[_n_modes], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """2D Laplace :math:`O(p)` scattered ``P2M`` via rolled 2-term recurrence."""
    for b in mp.dom:
        for k0 in mp.dom[b]:
            mp[b, k0] = 0.0
        cxb = cx[b]
        cyb = cy[b]
        ir = inv_r[b]
        for ci in box_chunks.dom[b]:
            ch = box_chunks[b, ci]
            x = scratch((vec_w,), dtype=_T_val)
            y = scratch((vec_w,), dtype=_T_val)
            qv = scratch((vec_w,), dtype=_T_val)
            cn = scratch((vec_w,), dtype=_T_val)
            sn = scratch((vec_w,), dtype=_T_val)
            t0 = scratch((vec_w,), dtype=_T_val)
            t1 = scratch((vec_w,), dtype=_T_val)
            for v in Fin[vec_w]:
                x[v] = (px[ch, v] - cxb) * ir
                y[v] = (py[ch, v] - cyb) * ir
                qv[v] = q[ch, v]
                cn[v] = 1.0
                sn[v] = 0.0
            for n in Fin[_p_p1]:
                if n == 0:
                    mp[b, idx_c[0]] += w_modes[idx_c[0]] * reduce_sum(
                        qv[v] for v in Fin[vec_w]
                    )
                else:
                    for v in Fin[vec_w]:
                        t0[v] = x[v] * cn[v] - y[v] * sn[v]
                        t1[v] = y[v] * cn[v] + x[v] * sn[v]
                    for v in Fin[vec_w]:
                        cn[v] = t0[v]
                        sn[v] = t1[v]
                    mp[b, idx_c[n]] += w_modes[idx_c[n]] * reduce_sum(
                        qv[v] * cn[v] for v in Fin[vec_w]
                    )
                    mp[b, idx_s[n]] += w_modes[idx_s[n]] * reduce_sum(
                        qv[v] * sn[v] for v in Fin[vec_w]
                    )


@kernel
def l2p_laplace_2d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    w_modes: Arr[Fin[_n_modes], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """2D Laplace :math:`O(p)` scattered ``L2P`` via rolled 2-term recurrence."""
    for ch in pot.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        ir = inv_r[b]
        x = scratch((vec_w,), dtype=_T_val)
        y = scratch((vec_w,), dtype=_T_val)
        acc = scratch((vec_w,), dtype=_T_val)
        cn = scratch((vec_w,), dtype=_T_val)
        sn = scratch((vec_w,), dtype=_T_val)
        t0 = scratch((vec_w,), dtype=_T_val)
        t1 = scratch((vec_w,), dtype=_T_val)
        for v in Fin[vec_w]:
            x[v] = (px[ch, v] - cxb) * ir
            y[v] = (py[ch, v] - cyb) * ir
            acc[v] = 0.0
            cn[v] = 1.0
            sn[v] = 0.0
        for n in Fin[_p_p1]:
            if n == 0:
                l0 = loc[b, idx_c[0]] * w_modes[idx_c[0]]
                for v in Fin[vec_w]:
                    acc[v] += l0
            else:
                lc = loc[b, idx_c[n]] * w_modes[idx_c[n]]
                ls = loc[b, idx_s[n]] * w_modes[idx_s[n]]
                for v in Fin[vec_w]:
                    t0[v] = x[v] * cn[v] - y[v] * sn[v]
                    t1[v] = y[v] * cn[v] + x[v] * sn[v]
                    acc[v] += lc * t0[v] + ls * t1[v]
                for v in Fin[vec_w]:
                    cn[v] = t0[v]
                    sn[v] = t1[v]
        for v in Fin[vec_w]:
            pot[ch, v] = acc[v]


@kernel
def miller_bessel_2d_loopty_kernel(
    n_half: Nat,
    k_val: _T_val,
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    fn_out: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
    h_cap: Const[int] = 96,
):
    """Unconditionally stable Miller downward cylindrical Bessel
    :math:`f_n^{(2D)}(kr) = 2^n n! J_n(kr)/(kr)^n` with Neumann sum
    normalization.
    """
    for ch in fn_out.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        z2_b = scratch((vec_w,), dtype=_T_val)
        w_ev = scratch((h_cap, vec_w), dtype=_T_val)
        q_next = scratch((vec_w,), dtype=_T_val)
        q_curr = scratch((vec_w,), dtype=_T_val)
        q_prev = scratch((vec_w,), dtype=_T_val)
        neumann = scratch((vec_w,), dtype=_T_val)
        for v in Fin[vec_w]:
            dxv = px[ch, v] - cxb
            dyv = py[ch, v] - cyb
            z2_b[v] = (k_val * k_val) * (dxv * dxv + dyv * dyv)
            w_ev[0, v] = 1.0
            q_next[v] = 0.0
            q_curr[v] = 1.0
            neumann[v] = 0.0
        for kk in Fin[n_half]:
            k1 = kk + 1
            if k1 < h_cap:
                c_ev = 0.25 / ((2.0 * k1 - 1.0) * (2.0 * k1))
                for v in Fin[vec_w]:
                    w_ev[k1, v] = w_ev[kk, v] * (c_ev * z2_b[v])
        for s_step in Fin[n_half]:
            k_cur = n_half - s_step
            n_ev = 2 * k_cur
            n_od = 2 * k_cur - 1
            if n_ev < _p_p1:
                for v in Fin[vec_w]:
                    fn_out[ch, n_ev, v] = q_curr[v]
            if k_cur < h_cap:
                for v in Fin[vec_w]:
                    neumann[v] += 2.0 * w_ev[k_cur, v] * q_curr[v]
            c_e = 0.25 / (n_ev * (n_ev + 1.0))
            for v in Fin[vec_w]:
                q_prev[v] = q_curr[v] - (c_e * z2_b[v]) * q_next[v]
            for v in Fin[vec_w]:
                q_next[v] = q_curr[v]
                q_curr[v] = q_prev[v]
            if n_od < _p_p1:
                for v in Fin[vec_w]:
                    fn_out[ch, n_od, v] = q_curr[v]
            c_o = 0.25 / (n_od * (n_od + 1.0))
            for v in Fin[vec_w]:
                q_prev[v] = q_curr[v] - (c_o * z2_b[v]) * q_next[v]
            for v in Fin[vec_w]:
                q_next[v] = q_curr[v]
                q_curr[v] = q_prev[v]
        for v in Fin[vec_w]:
            neumann[v] = 1.0 / (neumann[v] + q_curr[v])
        for n_s in Fin[_p_p1]:
            if n_s == 0:
                for v in Fin[vec_w]:
                    fn_out[ch, 0, v] = q_curr[v] * neumann[v]
            else:
                for v in Fin[vec_w]:
                    fn_out[ch, n_s, v] = fn_out[ch, n_s, v] * neumann[v]


@kernel
def p2m_weighted_2d_loopty_kernel(
    box_chunks: Arr[Fin[_n_boxes], _bchunks, Fin[_n_chunks]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    w_n: Arr[Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """2D Helmholtz :math:`O(p)` ``P2M`` combining ``fn_in`` with 2D harmonics."""
    for b in mp.dom:
        for k0 in mp.dom[b]:
            mp[b, k0] = 0.0
        cxb = cx[b]
        cyb = cy[b]
        ir = inv_r[b]
        for ci in box_chunks.dom[b]:
            ch = box_chunks[b, ci]
            x = scratch((vec_w,), dtype=_T_val)
            y = scratch((vec_w,), dtype=_T_val)
            qv = scratch((vec_w,), dtype=_T_val)
            cn = scratch((vec_w,), dtype=_T_val)
            sn = scratch((vec_w,), dtype=_T_val)
            t0 = scratch((vec_w,), dtype=_T_val)
            t1 = scratch((vec_w,), dtype=_T_val)
            for v in Fin[vec_w]:
                x[v] = (px[ch, v] - cxb) * ir
                y[v] = (py[ch, v] - cyb) * ir
                qv[v] = q[ch, v]
                cn[v] = 1.0
                sn[v] = 0.0
            for n in Fin[_p_p1]:
                if n == 0:
                    mp[b, idx_c[0]] += w_n[0] * reduce_sum(
                        qv[v] * fn_in[ch, 0, v] for v in Fin[vec_w]
                    )
                else:
                    for v in Fin[vec_w]:
                        t0[v] = x[v] * cn[v] - y[v] * sn[v]
                        t1[v] = y[v] * cn[v] + x[v] * sn[v]
                    for v in Fin[vec_w]:
                        cn[v] = t0[v]
                        sn[v] = t1[v]
                    mp[b, idx_c[n]] += w_n[n] * reduce_sum(
                        qv[v] * fn_in[ch, n, v] * cn[v] for v in Fin[vec_w]
                    )
                    mp[b, idx_s[n]] += w_n[n] * reduce_sum(
                        qv[v] * fn_in[ch, n, v] * sn[v] for v in Fin[vec_w]
                    )


@kernel
def l2p_weighted_2d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    w_n: Arr[Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """2D Helmholtz :math:`O(p)` ``L2P`` combining ``fn_in`` with 2D harmonics."""
    for ch in pot.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        ir = inv_r[b]
        x = scratch((vec_w,), dtype=_T_val)
        y = scratch((vec_w,), dtype=_T_val)
        acc = scratch((vec_w,), dtype=_T_val)
        cn = scratch((vec_w,), dtype=_T_val)
        sn = scratch((vec_w,), dtype=_T_val)
        t0 = scratch((vec_w,), dtype=_T_val)
        t1 = scratch((vec_w,), dtype=_T_val)
        for v in Fin[vec_w]:
            x[v] = (px[ch, v] - cxb) * ir
            y[v] = (py[ch, v] - cyb) * ir
            acc[v] = 0.0
            cn[v] = 1.0
            sn[v] = 0.0
        for n in Fin[_p_p1]:
            if n == 0:
                l0 = loc[b, idx_c[0]] * w_n[0]
                for v in Fin[vec_w]:
                    acc[v] += l0 * fn_in[ch, 0, v]
            else:
                lc = loc[b, idx_c[n]] * w_n[n]
                ls = loc[b, idx_s[n]] * w_n[n]
                for v in Fin[vec_w]:
                    t0[v] = x[v] * cn[v] - y[v] * sn[v]
                    t1[v] = y[v] * cn[v] + x[v] * sn[v]
                    acc[v] += fn_in[ch, n, v] * (lc * t0[v] + ls * t1[v])
                for v in Fin[vec_w]:
                    cn[v] = t0[v]
                    sn[v] = t1[v]
        for v in Fin[vec_w]:
            pot[ch, v] = acc[v]


# ---------------------------------------------------------------------------
# 4. Cached Native-C Schedule Compilers
# ---------------------------------------------------------------------------


def _resolve_backend(backend: KernelBackend) -> Literal["loopty-c", "numpy"]:
    """Resolve ``"auto"`` to ``"loopty-c"`` when a C compiler is available."""
    if backend == "auto":
        return "loopty-c" if native_c_available() else "numpy"
    if backend == "loopty-c" and not native_c_available():
        return "numpy"
    return backend


def _default_vec_w(dtype: np.dtype[Any]) -> int:
    """Choose AVX-512 SIMD lane width: 8 for FP64, 16 for FP32."""
    return 16 if np.dtype(dtype) == np.dtype(np.float32) else 8


@lru_cache(maxsize=4)
def _compile_apply_2term_stencil_c() -> NativeCKernel:
    """Compile and cache the 2-term sparse stencil kernel."""
    spec = apply_2term_stencil_loopty_kernel.specialize(T_val=np.float64)
    return compile_native_c_kernel(
        spec, lambda s: s.parallel(spec.b).with_host_isa()
    )


def _select_p2m_cap(order: int) -> int:
    """Select L1 scratch order capacity for tiled 3D ``P2M``."""
    return 36 if int(order) <= 36 else MAX_FUSED_BESSEL_ORDER


@lru_cache(maxsize=16)
def _compile_p2m_laplace_3d_c(
    dtype_str: str, vec_w: int, p_cap: int = 36
) -> NativeCKernel:
    """Compile cached 3D Laplace P2M Loopty schedule to native C."""
    k = p2m_laplace_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w), p_cap=int(p_cap)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.mp.b).with_host_isa())


@lru_cache(maxsize=16)
def _compile_l2p_laplace_3d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 3D Laplace L2P Loopty schedule to native C."""
    k = l2p_laplace_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.pot.ch).with_host_isa())


@lru_cache(maxsize=16)
def _compile_p2m_laplace_3d_mrhs_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached multi-channel 3D Laplace P2M Loopty schedule."""
    k = p2m_laplace_3d_mrhs_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.mp.b).with_host_isa())


@lru_cache(maxsize=16)
def _compile_l2p_laplace_3d_mrhs_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached multi-channel 3D Laplace L2P Loopty schedule."""
    k = l2p_laplace_3d_mrhs_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.pot.ch).with_host_isa())


@lru_cache(maxsize=16)
def _compile_miller_bessel_3d_c(
    dtype_str: str, vec_w: int, is_yukawa: int
) -> NativeCKernel:
    """Compile cached 3D Miller downward spherical Bessel Loopty schedule."""
    k = miller_bessel_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w), is_yukawa=int(is_yukawa)
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.fn_out.ch).with_host_isa()
    )


@lru_cache(maxsize=16)
def _compile_p2m_weighted_3d_c(
    dtype_str: str, vec_w: int, p_cap: int = 36
) -> NativeCKernel:
    """Compile cached 3D Bessel-weighted solid-harmonic P2M Loopty schedule."""
    k = p2m_weighted_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w), p_cap=int(p_cap)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.mp.b).with_host_isa())


@lru_cache(maxsize=16)
def _compile_l2p_weighted_3d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 3D Bessel-weighted solid-harmonic L2P Loopty schedule."""
    k = l2p_weighted_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.pot.ch).with_host_isa())


@lru_cache(maxsize=16)
def _compile_affine_gauge_3d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 3D affine-gauge transform Loopty schedule."""
    k = affine_gauge_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.xt_out.ch).with_host_isa()
    )


@lru_cache(maxsize=16)
def _compile_p2m_laplace_2d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 2D Laplace P2M Loopty schedule."""
    k = p2m_laplace_2d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.mp.b).with_host_isa())


@lru_cache(maxsize=16)
def _compile_l2p_laplace_2d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 2D Laplace L2P Loopty schedule."""
    k = l2p_laplace_2d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.pot.ch).with_host_isa())


@lru_cache(maxsize=16)
def _compile_miller_bessel_2d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 2D Miller cylindrical Bessel Loopty schedule."""
    k = miller_bessel_2d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w), h_cap=96
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.fn_out.ch).with_host_isa()
    )


@lru_cache(maxsize=16)
def _compile_p2m_weighted_2d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 2D Helmholtz weighted P2M Loopty schedule."""
    k = p2m_weighted_2d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.mp.b).with_host_isa())


@lru_cache(maxsize=16)
def _compile_l2p_weighted_2d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 2D Helmholtz weighted L2P Loopty schedule."""
    k = l2p_weighted_2d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.pot.ch).with_host_isa())


# ---------------------------------------------------------------------------
# 5. Public Batched Multi-Box CSR P2M / L2P Functions
# ---------------------------------------------------------------------------


def p2m_laplace_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    order: int,
    *,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched multi-box 3D Laplace :math:`O(p^2)` scattered ``P2M`` in either
    ``"orthonormal_ball"`` (:math:`L^2(\\hat{B}^3)`) or ``"schmidt"``
    (:mod:`volumential.fmm.exp_m2l`) solid-harmonic normalization.
    """
    p = int(order)
    n_modes = (p + 1) * (p + 1)
    dt = np.dtype(np.asarray(sources).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])

    if bk == "numpy" or p > MAX_FUSED_BESSEL_ORDER:
        ctrs = np.asarray(centers, dtype=np.float64)
        rad = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))
        srcs = np.asarray(sources, dtype=np.float64)
        chg = np.asarray(charges, dtype=np.float64)
        mp = np.zeros((n_boxes, n_modes), dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi = eval_laplace_3d(
                srcs[s0:e0] - ctrs[b],
                p,
                radius=float(rad[b]),
                normalization=normalization,
            )
            assert isinstance(phi, np.ndarray)
            mp[b] = chg[s0:e0] @ phi
        return mp.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, sources, vec_w=vw, dtype=dt
        )
    )
    a_t, b_t, w_t, ic, is_, sc, sb = _tables_3d_2d(p, normalization)
    q_chk = _pack_point_values(ch, charges, dt)
    mp_out = np.zeros((ch.n_boxes, n_modes), dtype=dt)
    if ch.n_chunks == 0:
        return mp_out
    knl = _compile_p2m_laplace_3d_c(dt.str, ch.vec_w, _select_p2m_cap(p))
    knl(
        box_tiles=Rows(ch.box_tile_ids, offsets=ch.box_tile_offsets),
        tile_chunks=ch.tile_chunks,
        tile_valid=ch.tile_valid,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        pz=ch.chunk_pts[2],
        q=q_chk,
        cx=ch.centers[0],
        cy=ch.centers[1],
        cz=ch.centers[2],
        inv_r=ch.inv_radii,
        a_tab=np.ascontiguousarray(a_t, dtype=dt),
        b_tab=np.ascontiguousarray(b_t, dtype=dt),
        w_tab=np.ascontiguousarray(w_t, dtype=dt),
        idx_c=ic,
        idx_s=is_,
        sec_c=np.ascontiguousarray(sc, dtype=dt),
        sub_c=np.ascontiguousarray(sb, dtype=dt),
        mp=mp_out,
    )
    return mp_out


def l2p_laplace_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    targets: np.ndarray,
    locals_arr: np.ndarray,
    order: int,
    *,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched multi-box 3D Laplace :math:`O(p^2)` scattered ``L2P`` in either
    ``"orthonormal_ball"`` or ``"schmidt"`` solid-harmonic normalization.
    """
    p = int(order)
    dt = np.dtype(np.asarray(targets).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    tgts = np.asarray(targets, dtype=dt)
    n_pts = int(tgts.shape[0])

    if bk == "numpy" or p > MAX_FUSED_BESSEL_ORDER:
        ctrs = np.asarray(centers, dtype=np.float64)
        rad = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))
        loc = np.asarray(locals_arr, dtype=np.float64)
        pot = np.zeros(n_pts, dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi = eval_laplace_3d(
                tgts[s0:e0].astype(np.float64) - ctrs[b],
                p,
                radius=float(rad[b]),
                normalization=normalization,
            )
            assert isinstance(phi, np.ndarray)
            pot[s0:e0] = phi @ loc[b]
        return pot.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, targets, vec_w=vw, dtype=dt
        )
    )
    if ch.n_chunks == 0:
        return np.zeros(n_pts, dtype=dt)
    a_t, b_t, w_t, ic, is_, sc, sb = _tables_3d_2d(p, normalization)
    pot_chk = np.empty((ch.n_chunks, ch.vec_w), dtype=dt)
    knl = _compile_l2p_laplace_3d_c(dt.str, ch.vec_w)
    knl(
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        pz=ch.chunk_pts[2],
        cx=ch.centers[0],
        cy=ch.centers[1],
        cz=ch.centers[2],
        inv_r=ch.inv_radii,
        a_tab=np.ascontiguousarray(a_t, dtype=dt),
        b_tab=np.ascontiguousarray(b_t, dtype=dt),
        w_tab=np.ascontiguousarray(w_t, dtype=dt),
        idx_c=ic,
        idx_s=is_,
        sec_c=np.ascontiguousarray(sc, dtype=dt),
        sub_c=np.ascontiguousarray(sb, dtype=dt),
        loc=np.ascontiguousarray(locals_arr, dtype=dt),
        pot=pot_chk,
    )
    return _unpack_point_values(ch, pot_chk)


def l2p_laplace_grad_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    targets: np.ndarray,
    locals_arr: np.ndarray,
    order: int,
    *,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched 3D Laplace ``L2P`` returning both potential ``(N,)`` and exact
    Cartesian gradient ``(N, 3)`` in ONE fused solid-harmonic recurrence pass.
    """
    p = int(order)
    dt = np.dtype(np.asarray(targets).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    tgts = np.asarray(targets, dtype=dt)
    n_pts = int(tgts.shape[0])

    if bk == "numpy" or p > MAX_FUSED_BESSEL_ORDER:
        ctrs = np.asarray(centers, dtype=np.float64)
        rad = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))
        loc = np.asarray(locals_arr, dtype=np.float64)
        pot = np.zeros(n_pts, dtype=np.float64)
        grad = np.zeros((n_pts, 3), dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi, gphi = eval_laplace_3d(
                tgts[s0:e0].astype(np.float64) - ctrs[b],
                p,
                radius=float(rad[b]),
                return_grad=True,
            )
            assert isinstance(phi, np.ndarray) and isinstance(gphi, np.ndarray)
            pot[s0:e0] = phi @ loc[b]
            grad[s0:e0] = np.einsum("nmj,m->nj", gphi, loc[b])
        return pot.astype(dt, copy=False), grad.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, targets, vec_w=vw, dtype=dt
        )
    )
    if ch.n_chunks == 0:
        return np.zeros(n_pts, dtype=dt), np.zeros((n_pts, 3), dtype=dt)

    _, _, _, dx_t, dy_t, dz_t = _laplace_3d_orthonormal_diff_ops(p)
    loc_f = np.asarray(locals_arr, dtype=np.float64)
    inv_r_f = ch.inv_radii.astype(np.float64)[:, None]
    loc_4 = np.empty((ch.n_boxes, 4, loc_f.shape[1]), dtype=dt)
    loc_4[:, 0, :] = loc_f
    loc_4[:, 1, :] = _apply_sparse_right(loc_f, dx_t) * inv_r_f
    loc_4[:, 2, :] = _apply_sparse_right(loc_f, dy_t) * inv_r_f
    loc_4[:, 3, :] = _apply_sparse_right(loc_f, dz_t) * inv_r_f

    a_t, b_t, w_t, ic, is_, sc, sb = _tables_3d_2d(p)
    out_chk = np.empty((ch.n_chunks, 4, ch.vec_w), dtype=dt)
    knl = _compile_l2p_laplace_3d_mrhs_c(dt.str, ch.vec_w)
    knl(
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        pz=ch.chunk_pts[2],
        cx=ch.centers[0],
        cy=ch.centers[1],
        cz=ch.centers[2],
        inv_r=ch.inv_radii,
        a_tab=np.ascontiguousarray(a_t, dtype=dt),
        b_tab=np.ascontiguousarray(b_t, dtype=dt),
        w_tab=np.ascontiguousarray(w_t, dtype=dt),
        idx_c=ic,
        idx_s=is_,
        sec_c=np.ascontiguousarray(sc, dtype=dt),
        sub_c=np.ascontiguousarray(sb, dtype=dt),
        loc=np.ascontiguousarray(loc_4, dtype=dt),
        pot=out_chk,
    )
    pot = _unpack_point_values(ch, out_chk[:, 0, :])
    grad = np.column_stack(
        [
            _unpack_point_values(ch, out_chk[:, 1, :]),
            _unpack_point_values(ch, out_chk[:, 2, :]),
            _unpack_point_values(ch, out_chk[:, 3, :]),
        ]
    )
    return pot, np.ascontiguousarray(grad, dtype=dt)


def p2m_laplace_dipole_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    sources: np.ndarray,
    dipoles: np.ndarray,
    order: int,
    *,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched 3D Laplace dipole/double-layer ``P2M`` via ONE shared
    solid-harmonic pass + exact sparse transpose differentiation.
    """
    p = int(order)
    n_modes = (p + 1) * (p + 1)
    dt = np.dtype(np.asarray(sources).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    dip = np.asarray(dipoles, dtype=dt)
    if dip.ndim != 2 or dip.shape[1] != 3:
        raise ValueError(f"dipoles must have shape (N, 3), got {dip.shape}")

    if bk == "numpy" or p > MAX_FUSED_BESSEL_ORDER:
        ctrs = np.asarray(centers, dtype=np.float64)
        rad = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))
        srcs = np.asarray(sources, dtype=np.float64)
        dip_f = dip.astype(np.float64)
        mp = np.zeros((n_boxes, n_modes), dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            _, gphi = eval_laplace_3d(
                srcs[s0:e0] - ctrs[b], p, radius=float(rad[b]), return_grad=True
            )
            assert isinstance(gphi, np.ndarray)
            mp[b] = np.einsum("nj,nmj->m", dip_f[s0:e0], gphi)
        return mp.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, sources, vec_w=vw, dtype=dt
        )
    )
    if ch.n_chunks == 0:
        return np.zeros((n_boxes, n_modes), dtype=dt)

    a_t, b_t, w_t, ic, is_, sc, sb = _tables_3d_2d(p)
    a_dt = np.ascontiguousarray(a_t, dtype=dt)
    b_dt = np.ascontiguousarray(b_t, dtype=dt)
    w_dt = np.ascontiguousarray(w_t, dtype=dt)
    sc_dt = np.ascontiguousarray(sc, dtype=dt)
    sb_dt = np.ascontiguousarray(sb, dtype=dt)
    bt_rows = Rows(ch.box_tile_ids, offsets=ch.box_tile_offsets)
    knl = _compile_p2m_laplace_3d_c(dt.str, ch.vec_w, _select_p2m_cap(p))
    mp_3 = np.empty((3, ch.n_boxes, n_modes), dtype=dt)
    for j in range(3):
        q_j = _pack_point_values(ch, dip[:, j], dt)
        knl(
            box_tiles=bt_rows,
            tile_chunks=ch.tile_chunks,
            tile_valid=ch.tile_valid,
            px=ch.chunk_pts[0],
            py=ch.chunk_pts[1],
            pz=ch.chunk_pts[2],
            q=q_j,
            cx=ch.centers[0],
            cy=ch.centers[1],
            cz=ch.centers[2],
            inv_r=ch.inv_radii,
            a_tab=a_dt,
            b_tab=b_dt,
            w_tab=w_dt,
            idx_c=ic,
            idx_s=is_,
            sec_c=sc_dt,
            sub_c=sb_dt,
            mp=mp_3[j],
        )
    dx_m, dy_m, dz_m, _, _, _ = _laplace_3d_orthonormal_diff_ops(p)
    inv_r_f = ch.inv_radii.astype(np.float64)[:, None]
    mp_out = (
        _apply_sparse_right(mp_3[0].astype(np.float64), dx_m)
        + _apply_sparse_right(mp_3[1].astype(np.float64), dy_m)
        + _apply_sparse_right(mp_3[2].astype(np.float64), dz_m)
    ) * inv_r_f
    return np.ascontiguousarray(mp_out, dtype=dt)


def _miller_n_start_3d(order: int, max_z: float) -> int:
    """Compute conservative Miller downward start index for 3D Bessel."""
    return max(
        int(order) + 28,
        math.ceil(max_z + 4.5 * math.sqrt(max(max_z, 1.0)) + 28.0),
    )


def _run_bessel_3d_p2m_on_chunks(
    ch: ScatteredBoxChunks,
    q_chk: np.ndarray,
    order: int,
    param: float,
    *,
    kind: Literal["helmholtz", "yukawa"],
    dt: np.dtype[Any],
    r0: float,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
) -> np.ndarray:
    """Execute 2-stage compiled Miller Bessel + weighted solid-harmonic P2M."""
    p = int(order)
    n_modes = (p + 1) * (p + 1)
    mp_out = np.zeros((ch.n_boxes, n_modes), dtype=dt)
    if ch.n_chunks == 0:
        return mp_out

    alpha = abs(float(param)) * r0
    n_miller = _miller_n_start_3d(p, alpha * 1.2)
    if normalization == "schmidt":
        a_t, b_t, w_t, ic, is_, sc, sb = _tables_3d_2d(p, "schmidt")
        exp_shift_val = 0.0
    else:
        a_t, b_t, _, ic, is_, sc, sb = _tables_3d_2d(p)
        w_t = _bessel_3d_mode_weights(p, kind, _quantize_param(alpha))
        exp_shift_val = alpha if kind == "yukawa" else 0.0

    fn_buf = np.empty((ch.n_chunks, p + 1, ch.vec_w), dtype=dt)
    knl_m = _compile_miller_bessel_3d_c(
        dt.str, ch.vec_w, 1 if kind == "yukawa" else 0
    )
    knl_m(
        n_miller=np.int32(n_miller),
        param=dt.type(abs(float(param))),
        exp_shift=dt.type(exp_shift_val),
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        pz=ch.chunk_pts[2],
        cx=ch.centers[0],
        cy=ch.centers[1],
        cz=ch.centers[2],
        fn_out=fn_buf,
    )
    knl_p = _compile_p2m_weighted_3d_c(dt.str, ch.vec_w, _select_p2m_cap(p))
    knl_p(
        box_tiles=Rows(ch.box_tile_ids, offsets=ch.box_tile_offsets),
        tile_chunks=ch.tile_chunks,
        tile_valid=ch.tile_valid,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        pz=ch.chunk_pts[2],
        q=q_chk,
        fn_in=fn_buf,
        cx=ch.centers[0],
        cy=ch.centers[1],
        cz=ch.centers[2],
        inv_r=ch.inv_radii,
        a_tab=np.ascontiguousarray(a_t, dtype=dt),
        b_tab=np.ascontiguousarray(b_t, dtype=dt),
        w_tab=np.ascontiguousarray(w_t, dtype=dt),
        idx_c=ic,
        idx_s=is_,
        sec_c=np.ascontiguousarray(sc, dtype=dt),
        sub_c=np.ascontiguousarray(sb, dtype=dt),
        mp=mp_out,
    )
    return mp_out


def _run_bessel_3d_l2p_on_chunks(
    ch: ScatteredBoxChunks,
    locals_arr: np.ndarray,
    order: int,
    param: float,
    *,
    kind: Literal["helmholtz", "yukawa"],
    dt: np.dtype[Any],
    r0: float,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
) -> np.ndarray:
    """Execute 2-stage compiled Miller Bessel + weighted solid-harmonic L2P."""
    p = int(order)
    pot_chk = np.empty((ch.n_chunks, ch.vec_w), dtype=dt)
    if ch.n_chunks == 0:
        return pot_chk

    alpha = abs(float(param)) * r0
    n_miller = _miller_n_start_3d(p, alpha * 1.2)
    if normalization == "schmidt":
        a_t, b_t, w_t, ic, is_, sc, sb = _tables_3d_2d(p, "schmidt")
        exp_shift_val = 0.0
    else:
        a_t, b_t, _, ic, is_, sc, sb = _tables_3d_2d(p)
        w_t = _bessel_3d_mode_weights(p, kind, _quantize_param(alpha))
        exp_shift_val = alpha if kind == "yukawa" else 0.0

    fn_buf = np.empty((ch.n_chunks, p + 1, ch.vec_w), dtype=dt)
    knl_m = _compile_miller_bessel_3d_c(
        dt.str, ch.vec_w, 1 if kind == "yukawa" else 0
    )
    knl_m(
        n_miller=np.int32(n_miller),
        param=dt.type(abs(float(param))),
        exp_shift=dt.type(exp_shift_val),
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        pz=ch.chunk_pts[2],
        cx=ch.centers[0],
        cy=ch.centers[1],
        cz=ch.centers[2],
        fn_out=fn_buf,
    )
    knl_l = _compile_l2p_weighted_3d_c(dt.str, ch.vec_w)
    knl_l(
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        pz=ch.chunk_pts[2],
        fn_in=fn_buf,
        cx=ch.centers[0],
        cy=ch.centers[1],
        cz=ch.centers[2],
        inv_r=ch.inv_radii,
        a_tab=np.ascontiguousarray(a_t, dtype=dt),
        b_tab=np.ascontiguousarray(b_t, dtype=dt),
        w_tab=np.ascontiguousarray(w_t, dtype=dt),
        idx_c=ic,
        idx_s=is_,
        sec_c=np.ascontiguousarray(sc, dtype=dt),
        sub_c=np.ascontiguousarray(sb, dtype=dt),
        loc=np.ascontiguousarray(locals_arr, dtype=dt),
        pot=pot_chk,
    )
    return pot_chk


def _eval_bessel_3d_schmidt(
    pts_rel: np.ndarray,
    order: int,
    param: float,
    radius: float,
    kind: Literal["helmholtz", "yukawa"],
) -> np.ndarray:
    """Evaluate Schmidt-normalized 3D spherical Bessel harmonics at *pts_rel*."""
    phi = eval_laplace_3d(pts_rel, order, radius=radius, normalization="schmidt")
    assert isinstance(phi, np.ndarray)
    out = np.array(phi, dtype=np.float64, copy=True)
    r = np.linalg.norm(pts_rel, axis=1)
    fn_fn = (
        reduced_spherical_bessel_j
        if kind == "helmholtz"
        else reduced_spherical_bessel_i
    )
    fn = fn_fn(order, abs(float(param)) * r)
    for n in range(order + 1):
        out[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
    return out


def _p2m_bessel_3d_impl(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    order: int,
    param: float,
    *,
    kind: Literal["helmholtz", "yukawa"],
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Shared batched 3D Helmholtz / Yukawa ``P2M`` driver."""
    p = int(order)
    if normalization not in ("orthonormal_ball", "schmidt"):
        raise ValueError(
            f"normalization must be 'orthonormal_ball' or 'schmidt', "
            f"got {normalization!r}"
        )
    n_modes = (p + 1) * (p + 1)
    dt = np.dtype(np.asarray(sources).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    rad_arr = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))

    uniform_r = _is_uniform_radius(rad_arr)
    use_numpy = (
        bk == "numpy"
        or p > MAX_FUSED_BESSEL_ORDER
        or (normalization != "schmidt" and not uniform_r)
    )
    if use_numpy:
        ctrs = np.asarray(centers, dtype=np.float64)
        srcs = np.asarray(sources, dtype=np.float64)
        chg = np.asarray(charges, dtype=np.float64)
        mp = np.zeros((n_boxes, n_modes), dtype=np.float64)
        eval_fn = eval_helmholtz_3d if kind == "helmholtz" else eval_yukawa_3d
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            pts_rel = srcs[s0:e0] - ctrs[b]
            if normalization == "schmidt":
                phi = _eval_bessel_3d_schmidt(
                    pts_rel, p, param, float(rad_arr[b]), kind
                )
            else:
                phi_raw = eval_fn(pts_rel, p, param, radius=float(rad_arr[b]))
                assert isinstance(phi_raw, np.ndarray)
                phi = phi_raw
            mp[b] = chg[s0:e0] @ phi
        return mp.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, sources, vec_w=vw, dtype=dt
        )
    )
    q_chk = _pack_point_values(ch, charges, dt)
    r0 = float(np.max(rad_arr)) if n_boxes > 0 else 1.0
    return _run_bessel_3d_p2m_on_chunks(
        ch,
        q_chk,
        p,
        param,
        kind=kind,
        dt=dt,
        r0=r0,
        normalization=normalization,
    )


def _l2p_bessel_3d_impl(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    targets: np.ndarray,
    locals_arr: np.ndarray,
    order: int,
    param: float,
    *,
    kind: Literal["helmholtz", "yukawa"],
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Shared batched 3D Helmholtz / Yukawa ``L2P`` driver."""
    p = int(order)
    if normalization not in ("orthonormal_ball", "schmidt"):
        raise ValueError(
            f"normalization must be 'orthonormal_ball' or 'schmidt', "
            f"got {normalization!r}"
        )
    dt = np.dtype(np.asarray(targets).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    tgts = np.asarray(targets, dtype=dt)
    n_pts = int(tgts.shape[0])
    rad_arr = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))

    uniform_r = _is_uniform_radius(rad_arr)
    use_numpy = (
        bk == "numpy"
        or p > MAX_FUSED_BESSEL_ORDER
        or (normalization != "schmidt" and not uniform_r)
    )
    if use_numpy:
        ctrs = np.asarray(centers, dtype=np.float64)
        loc = np.asarray(locals_arr, dtype=np.float64)
        pot = np.zeros(n_pts, dtype=np.float64)
        eval_fn = eval_helmholtz_3d if kind == "helmholtz" else eval_yukawa_3d
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            pts_rel = tgts[s0:e0].astype(np.float64) - ctrs[b]
            if normalization == "schmidt":
                phi = _eval_bessel_3d_schmidt(
                    pts_rel, p, param, float(rad_arr[b]), kind
                )
            else:
                phi_raw = eval_fn(pts_rel, p, param, radius=float(rad_arr[b]))
                assert isinstance(phi_raw, np.ndarray)
                phi = phi_raw
            pot[s0:e0] = phi @ loc[b]
        return pot.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, targets, vec_w=vw, dtype=dt
        )
    )
    if ch.n_chunks == 0:
        return np.zeros(n_pts, dtype=dt)
    r0 = float(np.max(rad_arr)) if n_boxes > 0 else 1.0
    pot_chk = _run_bessel_3d_l2p_on_chunks(
        ch,
        locals_arr,
        p,
        param,
        kind=kind,
        dt=dt,
        r0=r0,
        normalization=normalization,
    )
    return _unpack_point_values(ch, pot_chk)


def p2m_helmholtz_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    order: int,
    k: float,
    *,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched 3D Helmholtz :math:`O(p^2)` scattered ``P2M`` with Miller Bessel."""
    return _p2m_bessel_3d_impl(
        box_starts,
        box_ends,
        centers,
        radii,
        sources,
        charges,
        order,
        k,
        kind="helmholtz",
        normalization=normalization,
        backend=backend,
        chunks=chunks,
    )


def l2p_helmholtz_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    targets: np.ndarray,
    locals_arr: np.ndarray,
    order: int,
    k: float,
    *,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched 3D Helmholtz :math:`O(p^2)` scattered ``L2P`` with Miller Bessel."""
    return _l2p_bessel_3d_impl(
        box_starts,
        box_ends,
        centers,
        radii,
        targets,
        locals_arr,
        order,
        k,
        kind="helmholtz",
        normalization=normalization,
        backend=backend,
        chunks=chunks,
    )


def p2m_yukawa_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    order: int,
    kappa: float,
    *,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched 3D Yukawa :math:`O(p^2)` scattered ``P2M`` with Miller Bessel."""
    return _p2m_bessel_3d_impl(
        box_starts,
        box_ends,
        centers,
        radii,
        sources,
        charges,
        order,
        kappa,
        kind="yukawa",
        normalization=normalization,
        backend=backend,
        chunks=chunks,
    )


def l2p_yukawa_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    targets: np.ndarray,
    locals_arr: np.ndarray,
    order: int,
    kappa: float,
    *,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched 3D Yukawa :math:`O(p^2)` scattered ``L2P`` with Miller Bessel."""
    return _l2p_bessel_3d_impl(
        box_starts,
        box_ends,
        centers,
        radii,
        targets,
        locals_arr,
        order,
        kappa,
        kind="yukawa",
        normalization=normalization,
        backend=backend,
        chunks=chunks,
    )


def _transform_chunks_anisotropic_3d(
    ch: ScatteredBoxChunks,
    sym: PDESymmetryResult,
    dt: np.dtype[Any],
) -> tuple[ScatteredBoxChunks, np.ndarray, float]:
    """Apply compiled 3D affine-gauge kernel to ``ch`` returning transformed
    chunks (centered at 0 with radius ``r_tilde``), per-lane ``gauge``, and
    ``op_norm = ||L^{-1}||_2``.
    """
    l_inv = (
        np.eye(3, dtype=np.float64)
        if sym.affine_matrix is None
        else np.linalg.inv(sym.affine_matrix)
    )
    b_tilde = (
        np.zeros(3, dtype=np.float64)
        if sym.drift_vector is None
        else np.asarray(sym.drift_vector, dtype=np.float64)
    )
    op_norm = float(np.linalg.norm(l_inv, ord=2))
    xt = np.empty((ch.n_chunks, ch.vec_w), dtype=dt)
    yt = np.empty((ch.n_chunks, ch.vec_w), dtype=dt)
    zt = np.empty((ch.n_chunks, ch.vec_w), dtype=dt)
    gauge = np.empty((ch.n_chunks, ch.vec_w), dtype=dt)
    knl_ag = _compile_affine_gauge_3d_c(dt.str, ch.vec_w)
    knl_ag(
        l_inv=np.ascontiguousarray(l_inv, dtype=dt),
        b_tilde=np.ascontiguousarray(b_tilde, dtype=dt),
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        pz=ch.chunk_pts[2],
        cx=ch.centers[0],
        cy=ch.centers[1],
        cz=ch.centers[2],
        xt_out=xt,
        yt_out=yt,
        zt_out=zt,
        gauge_out=gauge,
    )
    z_ctr = np.zeros(ch.n_boxes, dtype=dt)
    ch_tilde = ScatteredBoxChunks(
        dim=3,
        vec_w=ch.vec_w,
        n_boxes=ch.n_boxes,
        n_pts=ch.n_pts,
        n_chunks=ch.n_chunks,
        box_chunk_offsets=ch.box_chunk_offsets,
        box_chunk_ids=ch.box_chunk_ids,
        box_of_chunk=ch.box_of_chunk,
        chunk_pts=(xt, yt, zt),
        centers=(z_ctr, z_ctr, z_ctr),
        inv_radii=np.ascontiguousarray(ch.inv_radii / dt.type(op_norm), dtype=dt),
        radii=np.ascontiguousarray(ch.radii * dt.type(op_norm), dtype=dt),
        point_to_chunk_slot=ch.point_to_chunk_slot,
        is_aligned=ch.is_aligned,
        box_tile_offsets=ch.box_tile_offsets,
        box_tile_ids=ch.box_tile_ids,
        tile_chunks=ch.tile_chunks,
        tile_valid=ch.tile_valid,
    )
    return ch_tilde, gauge, op_norm


def p2m_anisotropic_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    order: int,
    sym: PDESymmetryResult,
    *,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched 3D anisotropic 2nd-order elliptic / convection--diffusion ``P2M``
    composing the compiled affine-gauge kernel with Laplace/Bessel ``P2M``.
    """
    if sym.dim != 3 or sym.family not in ("laplace", "helmholtz", "yukawa"):
        raise ValueError(
            f"p2m_anisotropic_3d requires 3D 2nd-order scalar symmetry, got {sym!r}"
        )
    p = int(order)
    n_modes = (p + 1) * (p + 1)
    dt = np.dtype(np.asarray(sources).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    rad_arr = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))

    uniform_r = _is_uniform_radius(rad_arr)
    if bk == "numpy" or not uniform_r or p > MAX_FUSED_BESSEL_ORDER:
        ctrs = np.asarray(centers, dtype=np.float64)
        srcs = np.asarray(sources, dtype=np.float64)
        chg = np.asarray(charges, dtype=np.float64)
        mp = np.zeros((n_boxes, n_modes), dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi = eval_anisotropic_elliptic(
                srcs[s0:e0] - ctrs[b], p, sym, radius=float(rad_arr[b])
            )
            assert isinstance(phi, np.ndarray)
            mp[b] = chg[s0:e0] @ phi
        return mp.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, sources, vec_w=vw, dtype=dt
        )
    )
    if ch.n_chunks == 0:
        return np.zeros((n_boxes, n_modes), dtype=dt)

    ch_t, gauge, op_norm = _transform_chunks_anisotropic_3d(ch, sym, dt)
    q_gauged = np.ascontiguousarray(
        _pack_point_values(ch, charges, dt) * gauge, dtype=dt
    )
    if sym.family == "laplace":
        a_t, b_t, w_t, ic, is_, sc, sb = _tables_3d_2d(p)
        mp_out = np.zeros((ch_t.n_boxes, n_modes), dtype=dt)
        knl = _compile_p2m_laplace_3d_c(dt.str, ch_t.vec_w, _select_p2m_cap(p))
        knl(
            box_tiles=Rows(ch_t.box_tile_ids, offsets=ch_t.box_tile_offsets),
            tile_chunks=ch_t.tile_chunks,
            tile_valid=ch_t.tile_valid,
            px=ch_t.chunk_pts[0],
            py=ch_t.chunk_pts[1],
            pz=ch_t.chunk_pts[2],
            q=q_gauged,
            cx=ch_t.centers[0],
            cy=ch_t.centers[1],
            cz=ch_t.centers[2],
            inv_r=ch_t.inv_radii,
            a_tab=np.ascontiguousarray(a_t, dtype=dt),
            b_tab=np.ascontiguousarray(b_t, dtype=dt),
            w_tab=np.ascontiguousarray(w_t, dtype=dt),
            idx_c=ic,
            idx_s=is_,
            sec_c=np.ascontiguousarray(sc, dtype=dt),
            sub_c=np.ascontiguousarray(sb, dtype=dt),
            mp=mp_out,
        )
        return mp_out

    r_tilde_0 = float(rad_arr[0]) * op_norm
    if sym.family == "helmholtz":
        return _run_bessel_3d_p2m_on_chunks(
            ch_t, q_gauged, p, sym.k or 0.0, kind="helmholtz", dt=dt, r0=r_tilde_0
        )
    return _run_bessel_3d_p2m_on_chunks(
        ch_t, q_gauged, p, sym.kappa or 0.0, kind="yukawa", dt=dt, r0=r_tilde_0
    )


def l2p_anisotropic_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    targets: np.ndarray,
    locals_arr: np.ndarray,
    order: int,
    sym: PDESymmetryResult,
    *,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched 3D anisotropic 2nd-order elliptic / convection--diffusion ``L2P``
    composing the compiled affine-gauge kernel with Laplace/Bessel ``L2P``.
    """
    if sym.dim != 3 or sym.family not in ("laplace", "helmholtz", "yukawa"):
        raise ValueError(
            f"l2p_anisotropic_3d requires 3D 2nd-order scalar symmetry, got {sym!r}"
        )
    p = int(order)
    dt = np.dtype(np.asarray(targets).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    tgts = np.asarray(targets, dtype=dt)
    n_pts = int(tgts.shape[0])
    rad_arr = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))

    uniform_r = _is_uniform_radius(rad_arr)
    if bk == "numpy" or not uniform_r or p > MAX_FUSED_BESSEL_ORDER:
        ctrs = np.asarray(centers, dtype=np.float64)
        loc = np.asarray(locals_arr, dtype=np.float64)
        pot = np.zeros(n_pts, dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi = eval_anisotropic_elliptic(
                tgts[s0:e0].astype(np.float64) - ctrs[b],
                p,
                sym,
                radius=float(rad_arr[b]),
            )
            assert isinstance(phi, np.ndarray)
            pot[s0:e0] = phi @ loc[b]
        return pot.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, targets, vec_w=vw, dtype=dt
        )
    )
    if ch.n_chunks == 0:
        return np.zeros(n_pts, dtype=dt)

    ch_t, gauge, op_norm = _transform_chunks_anisotropic_3d(ch, sym, dt)
    if sym.family == "laplace":
        a_t, b_t, w_t, ic, is_, sc, sb = _tables_3d_2d(p)
        pot_chk = np.empty((ch_t.n_chunks, ch_t.vec_w), dtype=dt)
        knl = _compile_l2p_laplace_3d_c(dt.str, ch_t.vec_w)
        knl(
            box_of_chunk=ch_t.box_of_chunk,
            px=ch_t.chunk_pts[0],
            py=ch_t.chunk_pts[1],
            pz=ch_t.chunk_pts[2],
            cx=ch_t.centers[0],
            cy=ch_t.centers[1],
            cz=ch_t.centers[2],
            inv_r=ch_t.inv_radii,
            a_tab=np.ascontiguousarray(a_t, dtype=dt),
            b_tab=np.ascontiguousarray(b_t, dtype=dt),
            w_tab=np.ascontiguousarray(w_t, dtype=dt),
            idx_c=ic,
            idx_s=is_,
            sec_c=np.ascontiguousarray(sc, dtype=dt),
            sub_c=np.ascontiguousarray(sb, dtype=dt),
            loc=np.ascontiguousarray(locals_arr, dtype=dt),
            pot=pot_chk,
        )
    else:
        r_tilde_0 = float(rad_arr[0]) * op_norm
        kind_s: Literal["helmholtz", "yukawa"] = (
            "helmholtz" if sym.family == "helmholtz" else "yukawa"
        )
        param_v = (sym.k or 0.0) if kind_s == "helmholtz" else (sym.kappa or 0.0)
        pot_chk = _run_bessel_3d_l2p_on_chunks(
            ch_t, locals_arr, p, param_v, kind=kind_s, dt=dt, r0=r_tilde_0
        )
    return _unpack_point_values(ch, pot_chk * gauge)


def p2m_laplace_2d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    order: int,
    *,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched multi-box 2D Laplace :math:`O(p)` scattered ``P2M``."""
    p = int(order)
    n_modes = 2 * p + 1
    dt = np.dtype(np.asarray(sources).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])

    if bk == "numpy" or p > MAX_FUSED_BESSEL_ORDER:
        ctrs = np.asarray(centers, dtype=np.float64)
        rad = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))
        srcs = np.asarray(sources, dtype=np.float64)
        chg = np.asarray(charges, dtype=np.float64)
        mp = np.zeros((n_boxes, n_modes), dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi = eval_laplace_2d(srcs[s0:e0] - ctrs[b], p, radius=float(rad[b]))
            assert isinstance(phi, np.ndarray)
            mp[b] = chg[s0:e0] @ phi
        return mp.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, sources, vec_w=vw, dtype=dt
        )
    )
    mp_out = np.zeros((ch.n_boxes, n_modes), dtype=dt)
    if ch.n_chunks == 0:
        return mp_out
    ic, is_ = _idx_2d(p)
    w_m = _laplace_2d_weights(p)
    knl = _compile_p2m_laplace_2d_c(dt.str, ch.vec_w)
    knl(
        box_chunks=Rows(ch.box_chunk_ids, offsets=ch.box_chunk_offsets),
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        q=_pack_point_values(ch, charges, dt),
        cx=ch.centers[0],
        cy=ch.centers[1],
        inv_r=ch.inv_radii,
        w_modes=np.ascontiguousarray(w_m, dtype=dt),
        idx_c=ic,
        idx_s=is_,
        mp=mp_out,
    )
    return mp_out


def l2p_laplace_2d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    targets: np.ndarray,
    locals_arr: np.ndarray,
    order: int,
    *,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched multi-box 2D Laplace :math:`O(p)` scattered ``L2P``."""
    p = int(order)
    dt = np.dtype(np.asarray(targets).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    tgts = np.asarray(targets, dtype=dt)
    n_pts = int(tgts.shape[0])

    if bk == "numpy" or p > MAX_FUSED_BESSEL_ORDER:
        ctrs = np.asarray(centers, dtype=np.float64)
        rad = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))
        loc = np.asarray(locals_arr, dtype=np.float64)
        pot = np.zeros(n_pts, dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi = eval_laplace_2d(
                tgts[s0:e0].astype(np.float64) - ctrs[b],
                p,
                radius=float(rad[b]),
            )
            assert isinstance(phi, np.ndarray)
            pot[s0:e0] = phi @ loc[b]
        return pot.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, targets, vec_w=vw, dtype=dt
        )
    )
    if ch.n_chunks == 0:
        return np.zeros(n_pts, dtype=dt)
    ic, is_ = _idx_2d(p)
    w_m = _laplace_2d_weights(p)
    pot_chk = np.empty((ch.n_chunks, ch.vec_w), dtype=dt)
    knl = _compile_l2p_laplace_2d_c(dt.str, ch.vec_w)
    knl(
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        cx=ch.centers[0],
        cy=ch.centers[1],
        inv_r=ch.inv_radii,
        w_modes=np.ascontiguousarray(w_m, dtype=dt),
        idx_c=ic,
        idx_s=is_,
        loc=np.ascontiguousarray(locals_arr, dtype=dt),
        pot=pot_chk,
    )
    return _unpack_point_values(ch, pot_chk)


def p2m_helmholtz_2d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    order: int,
    k: float,
    *,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched 2D Helmholtz :math:`O(p)` scattered ``P2M`` with Miller Bessel."""
    p = int(order)
    n_modes = 2 * p + 1
    dt = np.dtype(np.asarray(sources).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    rad_arr = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))

    uniform_r = _is_uniform_radius(rad_arr)
    r0 = float(rad_arr[0]) if n_boxes > 0 else 1.0
    alpha = abs(float(k)) * r0
    n_start = max(
        p + 32,
        math.ceil(alpha * 1.2 + 4.5 * math.sqrt(max(alpha, 1.0)) + 32.0),
    )
    n_half = (n_start + 1) // 2
    if bk == "numpy" or not uniform_r or p > MAX_FUSED_BESSEL_ORDER or n_half >= 95:
        ctrs = np.asarray(centers, dtype=np.float64)
        srcs = np.asarray(sources, dtype=np.float64)
        chg = np.asarray(charges, dtype=np.float64)
        mp = np.zeros((n_boxes, n_modes), dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi = eval_helmholtz_2d(
                srcs[s0:e0] - ctrs[b], p, k, radius=float(rad_arr[b])
            )
            assert isinstance(phi, np.ndarray)
            mp[b] = chg[s0:e0] @ phi
        return mp.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, sources, vec_w=vw, dtype=dt
        )
    )
    mp_out = np.zeros((ch.n_boxes, n_modes), dtype=dt)
    if ch.n_chunks == 0:
        return mp_out
    ic, is_ = _idx_2d(p)
    w_n = _bessel_2d_mode_weights(p, "helmholtz", _quantize_param(alpha))
    fn_buf = np.empty((ch.n_chunks, p + 1, ch.vec_w), dtype=dt)
    knl_m = _compile_miller_bessel_2d_c(dt.str, ch.vec_w)
    knl_m(
        n_half=np.int32(n_half),
        k_val=dt.type(abs(float(k))),
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        cx=ch.centers[0],
        cy=ch.centers[1],
        fn_out=fn_buf,
    )
    knl_p = _compile_p2m_weighted_2d_c(dt.str, ch.vec_w)
    knl_p(
        box_chunks=Rows(ch.box_chunk_ids, offsets=ch.box_chunk_offsets),
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        q=_pack_point_values(ch, charges, dt),
        fn_in=fn_buf,
        cx=ch.centers[0],
        cy=ch.centers[1],
        inv_r=ch.inv_radii,
        w_n=np.ascontiguousarray(w_n, dtype=dt),
        idx_c=ic,
        idx_s=is_,
        mp=mp_out,
    )
    return mp_out


def l2p_helmholtz_2d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    targets: np.ndarray,
    locals_arr: np.ndarray,
    order: int,
    k: float,
    *,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched 2D Helmholtz :math:`O(p)` scattered ``L2P`` with Miller Bessel."""
    p = int(order)
    dt = np.dtype(np.asarray(targets).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    tgts = np.asarray(targets, dtype=dt)
    n_pts = int(tgts.shape[0])
    rad_arr = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))

    uniform_r = _is_uniform_radius(rad_arr)
    r0 = float(rad_arr[0]) if n_boxes > 0 else 1.0
    alpha = abs(float(k)) * r0
    n_start = max(
        p + 32,
        math.ceil(alpha * 1.2 + 4.5 * math.sqrt(max(alpha, 1.0)) + 32.0),
    )
    n_half = (n_start + 1) // 2
    if bk == "numpy" or not uniform_r or p > MAX_FUSED_BESSEL_ORDER or n_half >= 95:
        ctrs = np.asarray(centers, dtype=np.float64)
        loc = np.asarray(locals_arr, dtype=np.float64)
        pot = np.zeros(n_pts, dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi = eval_helmholtz_2d(
                tgts[s0:e0].astype(np.float64) - ctrs[b],
                p,
                k,
                radius=float(rad_arr[b]),
            )
            assert isinstance(phi, np.ndarray)
            pot[s0:e0] = phi @ loc[b]
        return pot.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, targets, vec_w=vw, dtype=dt
        )
    )
    if ch.n_chunks == 0:
        return np.zeros(n_pts, dtype=dt)
    ic, is_ = _idx_2d(p)
    w_n = _bessel_2d_mode_weights(p, "helmholtz", _quantize_param(alpha))
    fn_buf = np.empty((ch.n_chunks, p + 1, ch.vec_w), dtype=dt)
    knl_m = _compile_miller_bessel_2d_c(dt.str, ch.vec_w)
    knl_m(
        n_half=np.int32(n_half),
        k_val=dt.type(abs(float(k))),
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        cx=ch.centers[0],
        cy=ch.centers[1],
        fn_out=fn_buf,
    )
    pot_chk = np.empty((ch.n_chunks, ch.vec_w), dtype=dt)
    knl_l = _compile_l2p_weighted_2d_c(dt.str, ch.vec_w)
    knl_l(
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        fn_in=fn_buf,
        cx=ch.centers[0],
        cy=ch.centers[1],
        inv_r=ch.inv_radii,
        w_n=np.ascontiguousarray(w_n, dtype=dt),
        idx_c=ic,
        idx_s=is_,
        loc=np.ascontiguousarray(locals_arr, dtype=dt),
        pot=pot_chk,
    )
    return _unpack_point_values(ch, pot_chk)


# ---------------------------------------------------------------------------
# 6. 3D Stokes Lamb Single-Pass P2M & L2P (3 Scalar Solid-Harmonic Potentials)
# ---------------------------------------------------------------------------


def stokes_3d_mode_slices(order: int) -> tuple[int, int, int, int]:
    """Return ``(n_irrot, n_tor, n_p0, n_pol)`` mode counts matching
    :func:`~volumential.fmm.pde_recurrence.recurrences.eval_stokes_3d`.
    """
    p = int(order)
    n_irrot = (p + 2) * (p + 2) - 1
    n_tor = ((p + 1) * (p + 1) - 1) if p >= 1 else 0
    n_p0 = 1
    n_pol = (p * p - 1) if p >= 2 else 0
    return n_irrot, n_tor, n_p0, n_pol


def p2m_stokes_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    sources: np.ndarray,
    forces: np.ndarray,
    order: int,
    *,
    pressure_weights: np.ndarray | None = None,
    viscosity: float = 1.0,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Batched 3D Stokes Lamb :math:`O(p^2)` scattered ``P2M`` (exact adjoint of
    :func:`l2p_stokes_3d`) via ONE fused solid-harmonic recurrence pass.
    """
    p = int(order)
    mu = float(viscosity)
    n_irrot, n_tor, n_p0, n_pol = stokes_3d_mode_slices(p)
    n_stokes = n_irrot + n_tor + n_p0 + n_pol
    dt = np.dtype(np.asarray(sources).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    f_arr = np.asarray(forces, dtype=dt)
    if f_arr.ndim != 2 or f_arr.shape[1] != 3:
        raise ValueError(f"forces must have shape (N, 3), got {f_arr.shape}")
    pw = (
        np.zeros(f_arr.shape[0], dtype=dt)
        if pressure_weights is None
        else np.asarray(pressure_weights, dtype=dt)
    )

    if bk == "numpy" or p > MAX_FUSED_BESSEL_ORDER:
        ctrs = np.asarray(centers, dtype=np.float64)
        rad = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))
        srcs = np.asarray(sources, dtype=np.float64)
        ff = f_arr.astype(np.float64)
        pw_f = pw.astype(np.float64)
        mp = np.zeros((n_boxes, n_stokes), dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            ev = eval_stokes_3d(
                srcs[s0:e0] - ctrs[b], p, viscosity=mu, radius=float(rad[b])
            )
            mp[b] = np.einsum("nj,nmj->m", ff[s0:e0], ev.velocity) + (
                pw_f[s0:e0] @ ev.pressure
            )
        return mp.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, sources, vec_w=vw, dtype=dt
        )
    )
    if ch.n_chunks == 0:
        return np.zeros((n_boxes, n_stokes), dtype=dt)

    fx = _pack_point_values(ch, f_arr[:, 0], dt)
    fy = _pack_point_values(ch, f_arr[:, 1], dt)
    fz = _pack_point_values(ch, f_arr[:, 2], dt)
    pq = _pack_point_values(ch, pw, dt)
    dx = ch.chunk_pts[0] - ch.centers[0][ch.box_of_chunk][:, None]
    dy = ch.chunk_pts[1] - ch.centers[1][ch.box_of_chunk][:, None]
    dz = ch.chunk_pts[2] - ch.centers[2][ch.box_of_chunk][:, None]
    r2 = dx * dx + dy * dy + dz * dz
    fx_dx_x = fy * dz - fz * dy
    fx_dx_y = fz * dx - fx * dz
    fx_dx_z = fx * dy - fy * dx
    f_dot_dx = fx * dx + fy * dy + fz * dz

    q_channels = (
        fx,
        fy,
        fz,
        fx_dx_x,
        fx_dx_y,
        fx_dx_z,
        r2 * fx,
        r2 * fy,
        r2 * fz,
        f_dot_dx,
        pq,
    )
    p_hi = p + 1
    n_hi = (p_hi + 1) * (p_hi + 1)
    a_t, b_t, w_t, ic, is_, sc, sb = _tables_3d_2d(p_hi)
    a_dt = np.ascontiguousarray(a_t, dtype=dt)
    b_dt = np.ascontiguousarray(b_t, dtype=dt)
    w_dt = np.ascontiguousarray(w_t, dtype=dt)
    sc_dt = np.ascontiguousarray(sc, dtype=dt)
    sb_dt = np.ascontiguousarray(sb, dtype=dt)
    bt_rows = Rows(ch.box_tile_ids, offsets=ch.box_tile_offsets)
    knl = _compile_p2m_laplace_3d_c(dt.str, ch.vec_w, _select_p2m_cap(p_hi))
    mp_11 = np.empty((11, ch.n_boxes, n_hi), dtype=dt)
    for j, q_j in enumerate(q_channels):
        knl(
            box_tiles=bt_rows,
            tile_chunks=ch.tile_chunks,
            tile_valid=ch.tile_valid,
            px=ch.chunk_pts[0],
            py=ch.chunk_pts[1],
            pz=ch.chunk_pts[2],
            q=np.ascontiguousarray(q_j, dtype=dt),
            cx=ch.centers[0],
            cy=ch.centers[1],
            cz=ch.centers[2],
            inv_r=ch.inv_radii,
            a_tab=a_dt,
            b_tab=b_dt,
            w_tab=w_dt,
            idx_c=ic,
            idx_s=is_,
            sec_c=sc_dt,
            sub_c=sb_dt,
            mp=mp_11[j],
        )

    dx_m, dy_m, dz_m, _, _, _ = _laplace_3d_orthonormal_diff_ops(p_hi)
    mp_f = mp_11.astype(np.float64)
    inv_r = ch.inv_radii.astype(np.float64)[:, None]
    out = np.zeros((ch.n_boxes, n_stokes), dtype=np.float64)

    g_ir = (
        _apply_sparse_right(mp_f[0], dx_m)
        + _apply_sparse_right(mp_f[1], dy_m)
        + _apply_sparse_right(mp_f[2], dz_m)
    )
    out[:, :n_irrot] = g_ir[:, 1 : 1 + n_irrot]

    off = n_irrot
    if n_tor > 0:
        g_tor = (
            _apply_sparse_right(mp_f[3], dx_m)
            + _apply_sparse_right(mp_f[4], dy_m)
            + _apply_sparse_right(mp_f[5], dz_m)
        ) * inv_r
        out[:, off : off + n_tor] = g_tor[:, 1 : 1 + n_tor]
        off += n_tor

    out[:, off] = mu * mp_f[10, :, 0]
    off += 1

    if n_pol > 0:
        g_r2f = (
            _apply_sparse_right(mp_f[6], dx_m)
            + _apply_sparse_right(mp_f[7], dy_m)
            + _apply_sparse_right(mp_f[8], dz_m)
        ) * inv_r
        for n in range(1, p):
            sl_h = slice(n * n, (n + 1) * (n + 1))
            sl_o = slice(off + (n * n - 1), off + ((n + 1) * (n + 1) - 1))
            alpha = float(n + 3) / float(2 * (n + 1) * (2 * n + 3))
            beta = -float(n) / float((n + 1) * (2 * n + 3))
            out[:, sl_o] = (
                alpha * g_r2f[:, sl_h]
                + beta * mp_f[9][:, sl_h]
                + mu * mp_f[10][:, sl_h]
            ) * inv_r

    return np.ascontiguousarray(out, dtype=dt)


def l2p_stokes_3d(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    targets: np.ndarray,
    locals_arr: np.ndarray,
    order: int,
    *,
    viscosity: float = 1.0,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched 3D Stokes Lamb :math:`O(p^2)` scattered ``L2P`` returning
    ``(velocity (N, 3), pressure (N,))`` in ONE fused solid-harmonic pass.
    """
    p = int(order)
    mu = float(viscosity)
    n_irrot, n_tor, n_p0, n_pol = stokes_3d_mode_slices(p)
    dt = np.dtype(np.asarray(targets).dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        dt = np.dtype(np.float64)
    vw = _default_vec_w(dt)
    bk = _resolve_backend(backend)
    starts = np.asarray(box_starts, dtype=np.int64)
    ends = np.asarray(box_ends, dtype=np.int64)
    n_boxes = int(starts.shape[0])
    tgts = np.asarray(targets, dtype=dt)
    n_pts = int(tgts.shape[0])

    if bk == "numpy" or p > MAX_FUSED_BESSEL_ORDER:
        ctrs = np.asarray(centers, dtype=np.float64)
        rad = np.broadcast_to(np.asarray(radii, dtype=np.float64), (n_boxes,))
        loc = np.asarray(locals_arr, dtype=np.float64)
        vel = np.zeros((n_pts, 3), dtype=np.float64)
        pres = np.zeros(n_pts, dtype=np.float64)
        for b in range(n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            ev = eval_stokes_3d(
                tgts[s0:e0].astype(np.float64) - ctrs[b],
                p,
                viscosity=mu,
                radius=float(rad[b]),
            )
            vel[s0:e0] = np.einsum("nmj,m->nj", ev.velocity, loc[b])
            pres[s0:e0] = ev.pressure @ loc[b]
        return vel.astype(dt, copy=False), pres.astype(dt, copy=False)

    ch = (
        chunks
        if chunks is not None
        else pack_csr_box_chunks(
            starts, ends, centers, radii, targets, vec_w=vw, dtype=dt
        )
    )
    if ch.n_chunks == 0:
        return np.zeros((n_pts, 3), dtype=dt), np.zeros(n_pts, dtype=dt)

    p_hi = p + 1
    n_hi = (p_hi + 1) * (p_hi + 1)
    _, _, _, dx_t, dy_t, dz_t = _laplace_3d_orthonormal_diff_ops(p_hi)
    loc_f = np.asarray(locals_arr, dtype=np.float64)
    inv_r = ch.inv_radii.astype(np.float64)[:, None]

    loc_11 = np.zeros((ch.n_boxes, 11, n_hi), dtype=np.float64)
    c_phi = np.zeros((ch.n_boxes, n_hi), dtype=np.float64)
    c_phi[:, 1 : 1 + n_irrot] = loc_f[:, :n_irrot]
    loc_11[:, 0, :] = _apply_sparse_right(c_phi, dx_t)
    loc_11[:, 1, :] = _apply_sparse_right(c_phi, dy_t)
    loc_11[:, 2, :] = _apply_sparse_right(c_phi, dz_t)

    off = n_irrot
    if n_tor > 0:
        c_chi = np.zeros((ch.n_boxes, n_hi), dtype=np.float64)
        c_chi[:, 1 : 1 + n_tor] = loc_f[:, off : off + n_tor]
        loc_11[:, 3, :] = _apply_sparse_right(c_chi, dx_t) * inv_r
        loc_11[:, 4, :] = _apply_sparse_right(c_chi, dy_t) * inv_r
        loc_11[:, 5, :] = _apply_sparse_right(c_chi, dz_t) * inv_r
        off += n_tor

    loc_11[:, 10, 0] = mu * loc_f[:, off]
    off += n_p0

    if n_pol > 0:
        c_pa = np.zeros((ch.n_boxes, n_hi), dtype=np.float64)
        for n in range(1, p):
            sl_h = slice(n * n, (n + 1) * (n + 1))
            sl_o = slice(off + (n * n - 1), off + ((n + 1) * (n + 1) - 1))
            alpha = float(n + 3) / float(2 * (n + 1) * (2 * n + 3))
            beta = -float(n) / float((n + 1) * (2 * n + 3))
            cp_n = loc_f[:, sl_o] * inv_r
            c_pa[:, sl_h] = alpha * cp_n
            loc_11[:, 9, sl_h] = beta * cp_n
            loc_11[:, 10, sl_h] = mu * cp_n
        loc_11[:, 6, :] = _apply_sparse_right(c_pa, dx_t) * inv_r
        loc_11[:, 7, :] = _apply_sparse_right(c_pa, dy_t) * inv_r
        loc_11[:, 8, :] = _apply_sparse_right(c_pa, dz_t) * inv_r

    a_t, b_t, w_t, ic, is_, sc, sb = _tables_3d_2d(p_hi)
    out_chk = np.empty((ch.n_chunks, 11, ch.vec_w), dtype=dt)
    knl = _compile_l2p_laplace_3d_mrhs_c(dt.str, ch.vec_w)
    knl(
        box_of_chunk=ch.box_of_chunk,
        px=ch.chunk_pts[0],
        py=ch.chunk_pts[1],
        pz=ch.chunk_pts[2],
        cx=ch.centers[0],
        cy=ch.centers[1],
        cz=ch.centers[2],
        inv_r=ch.inv_radii,
        a_tab=np.ascontiguousarray(a_t, dtype=dt),
        b_tab=np.ascontiguousarray(b_t, dtype=dt),
        w_tab=np.ascontiguousarray(w_t, dtype=dt),
        idx_c=ic,
        idx_s=is_,
        sec_c=np.ascontiguousarray(sc, dtype=dt),
        sub_c=np.ascontiguousarray(sb, dtype=dt),
        loc=np.ascontiguousarray(loc_11, dtype=dt),
        pot=out_chk,
    )

    dx = ch.chunk_pts[0] - ch.centers[0][ch.box_of_chunk][:, None]
    dy = ch.chunk_pts[1] - ch.centers[1][ch.box_of_chunk][:, None]
    dz = ch.chunk_pts[2] - ch.centers[2][ch.box_of_chunk][:, None]
    r2 = dx * dx + dy * dy + dz * dz

    ux = (
        out_chk[:, 0, :]
        + (dy * out_chk[:, 5, :] - dz * out_chk[:, 4, :])
        + r2 * out_chk[:, 6, :]
        + dx * out_chk[:, 9, :]
    )
    uy = (
        out_chk[:, 1, :]
        + (dz * out_chk[:, 3, :] - dx * out_chk[:, 5, :])
        + r2 * out_chk[:, 7, :]
        + dy * out_chk[:, 9, :]
    )
    uz = (
        out_chk[:, 2, :]
        + (dx * out_chk[:, 4, :] - dy * out_chk[:, 3, :])
        + r2 * out_chk[:, 8, :]
        + dz * out_chk[:, 9, :]
    )
    vel = np.column_stack(
        [
            _unpack_point_values(ch, ux),
            _unpack_point_values(ch, uy),
            _unpack_point_values(ch, uz),
        ]
    )
    pres = _unpack_point_values(ch, out_chk[:, 10, :])
    return np.ascontiguousarray(vel, dtype=dt), np.ascontiguousarray(pres, dtype=dt)


__all__ = [
    "MAX_FUSED_BESSEL_ORDER",
    "KernelBackend",
    "ScatteredBoxChunks",
    "affine_gauge_3d_loopty_kernel",
    "l2p_anisotropic_3d",
    "l2p_helmholtz_2d",
    "l2p_helmholtz_3d",
    "l2p_laplace_2d",
    "l2p_laplace_2d_loopty_kernel",
    "l2p_laplace_3d",
    "l2p_laplace_3d_loopty_kernel",
    "l2p_laplace_3d_mrhs_loopty_kernel",
    "l2p_laplace_grad_3d",
    "l2p_stokes_3d",
    "l2p_weighted_2d_loopty_kernel",
    "l2p_weighted_3d_loopty_kernel",
    "l2p_yukawa_3d",
    "miller_bessel_2d_loopty_kernel",
    "miller_bessel_3d_loopty_kernel",
    "p2m_anisotropic_3d",
    "p2m_helmholtz_2d",
    "p2m_helmholtz_3d",
    "p2m_laplace_2d",
    "p2m_laplace_2d_loopty_kernel",
    "p2m_laplace_3d",
    "p2m_laplace_3d_loopty_kernel",
    "p2m_laplace_3d_mrhs_loopty_kernel",
    "p2m_laplace_dipole_3d",
    "p2m_stokes_3d",
    "p2m_weighted_2d_loopty_kernel",
    "p2m_weighted_3d_loopty_kernel",
    "p2m_yukawa_3d",
    "pack_csr_box_chunks",
    "stokes_3d_mode_slices",
]
