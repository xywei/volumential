# SPDX-License-Identifier: MIT
"""Types, Chebyshev bases, :math:`B_d` orbit algebra, chunked grids, and selector."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Any, Literal

import numpy as np
from loopty import Rows
from numpy.polynomial.chebyshev import cheb2poly, chebfit, chebpts1
from numpy.polynomial.polynomial import polyval
from scipy import special

from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    WindowSplitSpec,
    _cheb_on_unit_to_monomial,
)


List1Mode = Literal["auto", "proxy_windowed", "direct_p2p"]
#: Valid List-1 execution strategies.
VALID_LIST1_MODES: frozenset[str] = frozenset(
    {"auto", "proxy_windowed", "direct_p2p"}
)
#: Maximum dense proxy nodal grid size ``q_ord ** dim`` permitted during plan build.
MAX_PROXY_NODAL_POINTS: int = 4096


@dataclass(frozen=True)
class ChunkedPointGrid:
    """Zero-gather contiguous ``(n_chunks, blk)`` SoA layout for SIMD P2P."""

    dim: int
    blk: int
    n_chunks: int
    chunk_axes: tuple[np.ndarray, ...]
    chunk_nbrs: Rows
    pt_to_slot: np.ndarray
    n_pairs_padded: int


@dataclass(frozen=True)
class BoxPartition:
    """Unstructured point cloud sorted into uniform :math:`d`-dimensional boxes."""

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
    """Sub-bucketed spatial cell grid for localized short-range P2P."""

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
    """Precomputed :math:`B_d` orbit-SVD smooth tables and micro-core grid."""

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
    """Build :math:`B_d`-invariant Euclidean-ball Chebyshev mode indices."""
    if dim not in (1, 2, 3):
        raise ValueError(f"dim must be in (1, 2, 3), got {dim!r}")
    if q_ord < 1:
        raise ValueError(f"q_ord must be >= 1, got {q_ord!r}")
    grids = np.meshgrid(*([np.arange(q_ord)] * dim), indexing="ij")
    idx = np.stack([g.ravel() for g in grids], axis=-1)
    modes = idx[np.sum(idx * idx, axis=-1) <= (q_ord - 1) ** 2 + 1e-12]
    par = np.zeros(len(modes), dtype=np.int64)
    for a in range(dim):
        par = (par << 1) | (modes[:, a] & 1)
    return np.ascontiguousarray(
        modes[np.argsort(par, kind="stable")], dtype=np.int32
    )


def _project_nodal_to_modes(
    t_nodal: np.ndarray, dim: int, q_ord: int, modes: np.ndarray
) -> np.ndarray:
    """Separably project a ``(q^d, q^d)`` nodal matrix onto *modes*."""
    m1 = _cheb_nodal_to_modal_1d(q_ord)
    arr = t_nodal.reshape((q_ord,) * (2 * dim))
    for a in range(2 * dim):
        arr = np.moveaxis(np.tensordot(m1, arr, axes=([1], [a])), 0, a)
    flat = arr.reshape(q_ord**dim, q_ord**dim)
    strides = np.array([q_ord ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    flat_idx = modes.astype(np.int64) @ strides
    return np.ascontiguousarray(flat[np.ix_(flat_idx, flat_idx)])


def canonical_bd_offset(
    off: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Canonicalize a List-1 offset in ``{-1, 0, 1}^d`` under :math:`B_d`."""
    dim = len(off)
    perm = tuple(int(i) for i in sorted(range(dim), key=lambda a: -abs(off[a])))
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
    inv_perm[fwd_perm] = np.arange(n_m, dtype=np.int32)
    inv_sgn[fwd_perm] = fwd_sgn
    return fwd_perm, fwd_sgn, inv_perm, inv_sgn


def _build_chunked_point_grid(
    pts_sorted: np.ndarray,
    bucket_offsets: np.ndarray,
    nbr_lists: list[list[int]],
    *,
    r_cut: float | None = None,
    blk: int | None = None,
) -> ChunkedPointGrid:
    """Pack bucket-sorted points into zero-gather ``(n_chunks, blk)`` chunks."""
    n_pts, dim = pts_sorted.shape
    n_buckets = len(bucket_offsets) - 1
    if blk is None:
        blk = 32 if (float(n_pts) / max(1, n_buckets)) >= 16.0 else 16

    counts = np.diff(bucket_offsets)
    n_cb = np.where(counts > 0, (counts + blk - 1) // blk, 0).astype(np.int32)
    b_cstart = np.zeros(n_buckets + 1, dtype=np.int32)
    b_cstart[1:] = np.cumsum(n_cb)
    n_chunks = int(b_cstart[-1])

    chunk_axes = tuple(
        np.empty((n_chunks, blk), dtype=np.float64) for _ in range(dim)
    )
    pt_to_slot = np.empty(n_pts, dtype=np.int32)
    c_lo = np.empty((n_chunks, dim), dtype=np.float64)
    c_hi = np.empty((n_chunks, dim), dtype=np.float64)

    for b in range(n_buckets):
        p0, p1 = int(bucket_offsets[b]), int(bucket_offsets[b + 1])
        if p0 == p1:
            continue
        c0 = int(b_cstart[b])
        for ci in range(int(n_cb[b])):
            cid = c0 + ci
            s0 = p0 + ci * blk
            s1 = min(p1, s0 + blk)
            ln = s1 - s0
            sub = pts_sorted[s0:s1]
            for a in range(dim):
                chunk_axes[a][cid, :ln] = sub[:, a]
                if ln < blk:
                    chunk_axes[a][cid, ln:] = sub[0, a]
            pt_to_slot[s0:s1] = cid * blk + np.arange(ln, dtype=np.int32)
            c_lo[cid] = sub.min(axis=0)
            c_hi[cid] = sub.max(axis=0)

    cnbr_chunks: list[np.ndarray] = []
    cnbr_counts = np.empty(n_chunks, dtype=np.int32)
    r_cut2 = (r_cut * r_cut) if r_cut is not None else None
    for b in range(n_buckets):
        c0, c1 = int(b_cstart[b]), int(b_cstart[b + 1])
        if c0 == c1:
            continue
        cand_list = [
            np.arange(int(b_cstart[nb]), int(b_cstart[nb + 1]), dtype=np.int32)
            for nb in nbr_lists[b]
            if b_cstart[nb + 1] > b_cstart[nb]
        ]
        cand = (
            np.concatenate(cand_list) if cand_list else np.empty(0, dtype=np.int32)
        )
        for tc in range(c0, c1):
            if r_cut2 is not None and len(cand) > 0:
                d_box = np.maximum(
                    0.0,
                    np.maximum(
                        c_lo[tc][None, :] - c_hi[cand],
                        c_lo[cand] - c_hi[tc][None, :],
                    ),
                )
                keep = cand[np.sum(d_box * d_box, axis=1) < r_cut2]
            else:
                keep = cand
            cnbr_chunks.append(keep)
            cnbr_counts[tc] = len(keep)

    cnbr_offsets = np.zeros(n_chunks + 1, dtype=np.int32)
    cnbr_offsets[1:] = np.cumsum(cnbr_counts)
    cnbr_flat = (
        np.ascontiguousarray(np.concatenate(cnbr_chunks), dtype=np.int32)
        if cnbr_chunks
        else np.empty(0, dtype=np.int32)
    )
    return ChunkedPointGrid(
        dim=dim,
        blk=blk,
        n_chunks=n_chunks,
        chunk_axes=chunk_axes,
        chunk_nbrs=Rows(cnbr_flat, offsets=cnbr_offsets),
        pt_to_slot=pt_to_slot,
        n_pairs_padded=int(cnbr_offsets[-1]) * blk * blk,
    )


def _bin_points_uniform(
    pts: np.ndarray,
    lo: np.ndarray,
    cell_width: float,
    n_side: int,
    stencil: list[tuple[int, ...]],
    *,
    record_offset_pairs: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[list[int]],
    dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]],
]:
    """Bin *pts* into uniform grid cells and construct stencil neighbor lists."""
    n_pts, dim = pts.shape
    ijk = np.clip(
        np.floor((pts - lo[None, :]) / cell_width).astype(np.int64), 0, n_side - 1
    )
    strides = np.array([n_side ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    flat = ijk @ strides

    order = np.argsort(flat, kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n_pts)
    pts_sorted = np.ascontiguousarray(pts[order], dtype=np.float64)

    uniq_flat, first_idx = np.unique(flat[order], return_index=True)
    n_cells = len(uniq_flat)
    offsets = np.zeros(n_cells + 1, dtype=np.int32)
    offsets[:-1] = first_idx
    offsets[-1] = n_pts

    cell_ijk = np.empty((n_cells, dim), dtype=np.int64)
    rem = uniq_flat.copy()
    for a in range(dim):
        cell_ijk[:, a] = rem // strides[a]
        rem = rem % strides[a]

    lookup = {int(f): i for i, f in enumerate(uniq_flat)}
    nbr_lists: list[list[int]] = [[] for _ in range(n_cells)]
    offset_pairs: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
    for off in stencil:
        s_coords = cell_ijk + np.array(off, dtype=np.int64)[None, :]
        t_cand = np.where(np.all((s_coords >= 0) & (s_coords < n_side), axis=1))[0]
        s_matched: list[int] = []
        t_matched: list[int] = []
        if len(t_cand) > 0:
            for tb, sf in zip(t_cand, s_coords[t_cand] @ strides, strict=False):
                sb = lookup.get(int(sf), -1)
                if sb >= 0:
                    nbr_lists[int(tb)].append(sb)
                    if record_offset_pairs:
                        s_matched.append(sb)
                        t_matched.append(int(tb))
        if record_offset_pairs:
            offset_pairs[off] = (
                np.asarray(s_matched, dtype=np.int32),
                np.asarray(t_matched, dtype=np.int32),
            )
    return order, inv_order, pts_sorted, offsets, cell_ijk, nbr_lists, offset_pairs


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
        lo_raw, hi_raw = pts.min(axis=0), pts.max(axis=0)
        width = max(float(np.max(hi_raw - lo_raw)) * 1.02, 1e-6)
        lo = 0.5 * (lo_raw + hi_raw) - 0.5 * width
    else:
        lo = np.asarray(domain_lo, dtype=np.float64).reshape(dim)
        width = float(domain_width)

    n_side = 1 << int(level)
    h = width / n_side
    order, inv_order, pts_sorted, box_offsets, box_ijk64, nbr_lists, offset_pairs = (
        _bin_points_uniform(
            pts,
            lo,
            h,
            n_side,
            list(product((-1, 0, 1), repeat=dim)),
            record_offset_pairs=True,
        )
    )
    box_ijk = box_ijk64.astype(np.int32)
    n_boxes = len(box_ijk)
    box_centers = np.ascontiguousarray(
        lo[None, :] + (box_ijk + 0.5) * h, dtype=np.float64
    )
    direct_chunks = _build_chunked_point_grid(
        pts_sorted, box_offsets, nbr_lists, r_cut=None
    )
    pts_axes = tuple(np.ascontiguousarray(pts_sorted[:, a]) for a in range(dim))
    pt_box = np.ascontiguousarray(
        np.repeat(np.arange(n_boxes, dtype=np.int32), np.diff(box_offsets)),
        dtype=np.int32,
    )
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
        pt_box=pt_box,
        box_pids=Rows(np.arange(n_pts, dtype=np.int32), offsets=box_offsets),
        box_centers=box_centers,
        box_ijk=box_ijk,
        direct_chunks=direct_chunks,
        offset_pairs=offset_pairs,
        n_boxes=n_boxes,
        avg_leaf_density=float(n_pts / max(1, n_boxes)),
    )


def _build_subcell_grid(
    partition: BoxPartition, r_cut: float, sub_div: int = 2
) -> SubCellGrid:
    """Build sub-bucketed spatial cell grid with exact cell-bbox distance pruning."""
    dim = partition.dim
    c_width = r_cut / sub_div
    n_c = max(1, math.ceil(partition.domain_width / c_width))
    r_cut2_lim = r_cut * r_cut * (1.0 + 1e-12)
    stencil = [
        off
        for off in product(range(-sub_div, sub_div + 1), repeat=dim)
        if sum((max(0, abs(o) - 1) * c_width) ** 2 for o in off) < r_cut2_lim
    ]
    order_c, inv_order_c, pts_c, cell_offsets, cell_ijk, nbr_lists, _ = (
        _bin_points_uniform(
            partition.pts_sorted, partition.domain_lo, c_width, n_c, stencil
        )
    )
    micro_chunks = _build_chunked_point_grid(
        pts_c, cell_offsets, nbr_lists, r_cut=r_cut
    )
    return SubCellGrid(
        dim=dim,
        n_cells=len(cell_ijk),
        stencil_len=len(stencil),
        order_c=order_c,
        inv_order_c=inv_order_c,
        cell_offsets=cell_offsets,
        pts_axes=tuple(np.ascontiguousarray(pts_c[:, a]) for a in range(dim)),
        micro_chunks=micro_chunks,
    )


_POLY3D_DEGS: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 16, 18)


def _fit_centered_mono(z_samp: np.ndarray, vals: np.ndarray, deg: int) -> np.ndarray:
    """Fit Chebyshev polynomial on ``z in [-1, 1]`` and return monomials in ``z``."""
    c_mono = cheb2poly(chebfit(z_samp, vals, deg))
    out = np.zeros(deg + 1, dtype=np.float64)
    n_copy = min(len(c_mono), deg + 1)
    out[:n_copy] = c_mono[:n_copy]
    return np.ascontiguousarray(out, dtype=np.float64)


@lru_cache(maxsize=64)
def _fit_2d_bessel_poly(
    kernel_type: Literal["yukawa", "helmholtz"], param: float, r_max: float, deg: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact Chebyshev polynomials for 2D Bessel kernels on ``r^2/r_max^2``."""
    z_nodes = np.asarray(chebpts1(max(48, 3 * deg + 8)), dtype=np.float64)
    s = 0.5 * (z_nodes + 1.0)
    pr = param * r_max * np.sqrt(s)
    if kernel_type == "yukawa":
        f_log = special.i0(pr)
        f_reg = (0.5 / math.pi) * special.k0(pr) + (0.25 / math.pi) * np.log(
            s
        ) * f_log
    else:
        f_log = special.j0(pr)
        f_reg = -0.25 * special.y0(pr) + (0.25 / math.pi) * np.log(s) * f_log
    return (
        _cheb_on_unit_to_monomial(chebfit(z_nodes, f_log, deg), deg),
        _cheb_on_unit_to_monomial(chebfit(z_nodes, f_reg, deg), deg),
    )


@lru_cache(maxsize=128)
def _fit_3d_yukawa_poly(
    param: float, r_max: float, target_err: float
) -> tuple[np.ndarray, int, float]:
    """Fit centered Chebyshev/Estrin polynomial for ``exp(-param * r)``."""
    u_max = abs(float(param)) * float(r_max)
    n_sq = 0 if u_max <= 4.0 else max(1, math.ceil(math.log2(u_max / 4.0)))
    z_test = np.linspace(-1.0, 1.0, 129, dtype=np.float64)
    ref = np.exp(-0.5 * u_max * (z_test + 1.0))

    best: tuple[np.ndarray, int, float] | None = None
    for sq in (n_sq, n_sq + 1):
        v_max = u_max / float(1 << sq)
        for deg in _POLY3D_DEGS:
            z_samp = np.asarray(chebpts1(max(64, 4 * deg + 8)), dtype=np.float64)
            poly = _fit_centered_mono(
                z_samp, np.exp(-0.5 * v_max * (z_samp + 1.0)), deg
            )
            y = polyval(z_test, poly)
            for _ in range(sq):
                y = y * y
            rel_err = float(np.max(np.abs(y - ref) / np.maximum(ref, 1e-300)))
            if best is None or rel_err < best[2]:
                best = (poly, sq, rel_err)
            if rel_err <= target_err:
                return poly, sq, rel_err
    assert best is not None
    return best


@lru_cache(maxsize=128)
def _fit_3d_helmholtz_poly(
    param: float, r_max: float, target_err: float
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Fit centered even Chebyshev/Estrin polynomials for 3D Helmholtz."""
    k_val = abs(float(param))
    u_max = k_val * float(r_max)
    use_rr = 1 if u_max > 9.0 else 0
    z_test = np.linspace(-1.0, 1.0, 129, dtype=np.float64)
    s_test = np.maximum(0.5 * (z_test + 1.0), 0.0)
    scale_u = math.pi if use_rr else u_max
    u_test = scale_u * np.sqrt(s_test)
    ref_c, ref_s = np.cos(u_test), np.sin(u_test)
    degs = (4, 6, 8, 10, 12) if use_rr else _POLY3D_DEGS

    best: tuple[np.ndarray, np.ndarray, int, float] | None = None
    for deg in degs:
        z_samp = np.asarray(chebpts1(max(64, 4 * deg + 8)), dtype=np.float64)
        u_samp = scale_u * np.sqrt(np.maximum(0.5 * (z_samp + 1.0), 0.0))
        pc = _fit_centered_mono(z_samp, np.cos(u_samp), deg)
        sinc_scale = 1.0 if use_rr else k_val
        ps = _fit_centered_mono(z_samp, sinc_scale * np.sinc(u_samp / math.pi), deg)
        ec = float(np.max(np.abs(polyval(z_test, pc) - ref_c)))
        sin_mult = u_test if use_rr else (u_test / max(k_val, 1e-300))
        es = float(np.max(np.abs(sin_mult * polyval(z_test, ps) - ref_s)))
        err = max(ec, es)
        if best is None or err < best[3]:
            best = (pc, ps, use_rr, err)
        if err <= target_err:
            return pc, ps, use_rr, err
    assert best is not None
    return best


def select_list1_mode(
    dim: int,
    avg_leaf_density: float,
    tol: float,
    *,
    kernel_type: KernelKind = "laplace",
    n_rhs: int = 1,
) -> Literal["proxy_windowed", "direct_p2p"]:
    """Select ``"proxy_windowed"`` vs ``"direct_p2p"`` from SOTA-SIMD crossovers."""
    digits = max(2.0, -math.log10(max(tol, 1e-14)))
    tier = 0 if digits <= 3.5 else (1 if digits <= 6.5 else 2)
    is_trans = kernel_type in ("yukawa", "helmholtz")
    if dim == 3:
        if is_trans:
            s_star = (384.0 if kernel_type == "yukawa" else 512.0, 1024.0, 1792.0)[
                tier
            ]
            if n_rhs > 1:
                s_star *= 2.5
        else:
            s_star = (512.0, 1024.0, 2048.0)[tier]
    elif dim == 2:
        if is_trans:
            s_star = (48.0, 96.0, 112.0)[tier] * (2.0 if n_rhs > 1 else 1.0)
        elif n_rhs >= 4:
            s_star = 128.0
        else:
            s_star = (320.0, 400.0, 512.0)[tier]
    else:
        s_star = 32.0 if is_trans else 64.0
    return "proxy_windowed" if avg_leaf_density >= s_star else "direct_p2p"
