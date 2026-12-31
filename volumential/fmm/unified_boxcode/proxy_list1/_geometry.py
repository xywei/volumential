# SPDX-License-Identifier: MIT
"""Chebyshev modal bases, :math:`B_d` orbit algebra, chunked grids, and selector."""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import product
from typing import Literal

import numpy as np
from loopty import Rows
from numpy.polynomial.chebyshev import cheb2poly, chebfit, chebpts1
from scipy import special

from volumential.fmm.unified_boxcode.proxy_list1._types import (
    BoxPartition,
    ChunkedPointGrid,
    SubCellGrid,
)
from volumential.fmm.unified_boxcode.windows import KernelKind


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


def _build_chunked_point_grid(
    pts_sorted: np.ndarray,
    bucket_offsets: np.ndarray,
    nbr_lists: list[list[int]],
    domain_lo: np.ndarray,
    domain_width: float,
    *,
    r_cut: float | None = None,
    blk: int | None = None,
) -> ChunkedPointGrid:
    """Pack bucket-sorted points into zero-gather ``(n_chunks, blk)`` chunks."""
    n_pts, dim = pts_sorted.shape
    n_buckets = len(bucket_offsets) - 1
    avg_pts = float(n_pts) / max(1, n_buckets)
    if blk is None:
        blk = 32 if avg_pts >= 16.0 else 16

    counts = np.diff(bucket_offsets)
    n_cb = np.maximum(1, (counts + blk - 1) // blk).astype(np.int32)
    n_cb = np.where(counts > 0, n_cb, 0)
    b_cstart = np.zeros(n_buckets + 1, dtype=np.int32)
    b_cstart[1:] = np.cumsum(n_cb)
    n_chunks = int(b_cstart[-1])

    # Pad trailing unused SIMD lanes with an actual in-chunk coordinate (its
    # source weight is strictly 0.0) so pairwise distances stay within the real
    # List-1 diameter and never trigger exp/Horner/FP32 overflow on large or
    # shifted domains.
    chunk_axes = tuple(
        np.empty((n_chunks, blk), dtype=np.float64) for _ in range(dim)
    )
    pt_to_slot = np.empty(n_pts, dtype=np.int32)
    c_lo = np.empty((n_chunks, dim), dtype=np.float64)
    c_hi = np.empty((n_chunks, dim), dtype=np.float64)

    for b in range(n_buckets):
        p0 = int(bucket_offsets[b])
        p1 = int(bucket_offsets[b + 1])
        m = p1 - p0
        if m == 0:
            continue
        c0 = int(b_cstart[b])
        nc = int(n_cb[b])
        for ci in range(nc):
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

    # Build neighbor chunk CSR with optional exact chunk-bbox r_cut pruning
    cnbr_chunks: list[np.ndarray] = []
    cnbr_counts = np.empty(n_chunks, dtype=np.int32)
    r_cut2 = (r_cut * r_cut) if r_cut is not None else None

    for b in range(n_buckets):
        c0 = int(b_cstart[b])
        c1 = int(b_cstart[b + 1])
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
    n_pairs_padded = int(cnbr_offsets[-1]) * blk * blk
    return ChunkedPointGrid(
        dim=dim,
        blk=blk,
        n_chunks=n_chunks,
        chunk_axes=chunk_axes,
        chunk_nbrs=Rows(cnbr_flat, offsets=cnbr_offsets),
        pt_to_slot=pt_to_slot,
        n_pairs_padded=n_pairs_padded,
    )


@lru_cache(maxsize=64)
def _fit_2d_bessel_poly(
    kernel_type: Literal["yukawa", "helmholtz"],
    param: float,
    r_max: float,
    deg: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact Chebyshev polynomials for 2D Bessel kernels on ``r^2/r_max^2``."""
    n_samp = max(48, 3 * deg + 8)
    z_nodes = np.asarray(chebpts1(n_samp), dtype=np.float64)
    s = 0.5 * (z_nodes + 1.0)
    r = r_max * np.sqrt(s)
    pr = param * r

    if kernel_type == "yukawa":
        f_log = special.i0(pr)
        f_reg = (1.0 / (2.0 * math.pi)) * special.k0(pr) + (
            1.0 / (4.0 * math.pi)
        ) * np.log(s) * f_log
    else:
        f_log = special.j0(pr)
        f_reg = (-0.25) * special.y0(pr) + (
            1.0 / (4.0 * math.pi)
        ) * np.log(s) * f_log

    def _to_mono(vals: np.ndarray) -> np.ndarray:
        c_cheb = chebfit(z_nodes, vals, deg)
        p_z = cheb2poly(c_cheb)
        p_s = np.polynomial.Polynomial(p_z)(np.polynomial.Polynomial([-1.0, 2.0]))
        out = np.zeros(deg + 1, dtype=np.float64)
        cf = p_s.coef
        out[: min(len(cf), deg + 1)] = cf[: min(len(cf), deg + 1)]
        return np.ascontiguousarray(out, dtype=np.float64)

    return _to_mono(f_log), _to_mono(f_reg)


_POLY3D_DEGS: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 16, 18)


def _eval_estrin_np(z: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Evaluate centered polynomial ``P_even(z^2) + z * P_odd(z^2)`` in NumPy."""
    n_c = len(coef)
    if n_c <= 1:
        return np.full_like(z, coef[0])
    if n_c == 2:
        return coef[0] + z * coef[1]
    z2 = z * z
    last_e = n_c - 1 if (n_c - 1) % 2 == 0 else n_c - 2
    ve = np.full_like(z, coef[last_e])
    for d in range(last_e - 2, -1, -2):
        ve = ve * z2 + coef[d]
    last_o = n_c - 1 if (n_c - 1) % 2 == 1 else n_c - 2
    vo = np.full_like(z, coef[last_o])
    for d in range(last_o - 2, 0, -2):
        vo = vo * z2 + coef[d]
    return ve + z * vo


def _fit_centered_mono(
    z_samp: np.ndarray, vals: np.ndarray, deg: int
) -> np.ndarray:
    """Fit Chebyshev polynomial on ``z in [-1, 1]`` and return monomials in ``z``."""
    c_cheb = chebfit(z_samp, vals, deg)
    c_mono = cheb2poly(c_cheb)
    out = np.zeros(deg + 1, dtype=np.float64)
    n_copy = min(len(c_mono), deg + 1)
    out[:n_copy] = c_mono[:n_copy]
    return np.ascontiguousarray(out, dtype=np.float64)


@lru_cache(maxsize=128)
def _fit_3d_yukawa_poly(
    param: float,
    r_max: float,
    target_err: float,
) -> tuple[np.ndarray, int, float]:
    """Fit centered Chebyshev/Estrin polynomial for ``exp(-param * r)``.

    Uses exact squaring reduction ``exp(-u) = (exp(-u / 2^n_sq))^(2^n_sq)`` when
    ``u_max = param * r_max > 4.0`` so a single register-resident polynomial
    achieves ``< target_err`` relative error with zero ``exp@PLT`` calls.
    """
    u_max = abs(float(param)) * float(r_max)
    n_sq = 0 if u_max <= 4.0 else max(1, math.ceil(math.log2(u_max / 4.0)))
    z_test = np.linspace(-1.0, 1.0, 129, dtype=np.float64)
    u_test = 0.5 * u_max * (z_test + 1.0)
    ref = np.exp(-u_test)

    best_poly: np.ndarray | None = None
    best_sq = n_sq
    best_err = float("inf")

    for sq in (n_sq, n_sq + 1):
        scale_sq = float(1 << sq)
        v_max = u_max / scale_sq
        for deg in _POLY3D_DEGS:
            n_samp = max(64, 4 * deg + 8)
            z_samp = np.asarray(chebpts1(n_samp), dtype=np.float64)
            v_samp = 0.5 * v_max * (z_samp + 1.0)
            poly = _fit_centered_mono(z_samp, np.exp(-v_samp), deg)
            y = _eval_estrin_np(z_test, poly)
            for _ in range(sq):
                y = y * y
            rel_err = float(
                np.max(np.abs(y - ref) / np.maximum(ref, 1e-300))
            )
            if rel_err < best_err:
                best_poly = poly
                best_sq = sq
                best_err = rel_err
            if rel_err <= target_err:
                return poly, sq, rel_err

    assert best_poly is not None
    return best_poly, best_sq, best_err


@lru_cache(maxsize=128)
def _fit_3d_helmholtz_poly(
    param: float,
    r_max: float,
    target_err: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Fit centered even Chebyshev/Estrin polynomials for 3D Helmholtz.

    - For ``u_max = param * r_max <= 9.0`` (``use_range_reduce = 0``), fits
      ``cos(k r)`` and ``sin(k r) / r = k * sinc(k r)`` directly in
      ``z = 2 (r^2 / r_max^2) - 1`` (even symmetry -> half the degree, zero
      dependence on ``sqrt(r^2)``, and zero division by ``r`` for ``sin``!).
    - For ``u_max > 9.0`` (``use_range_reduce = 1``), fits ``cos(t)`` and
      ``sin(t) / t`` on the Cody--Waite reduced interval ``t in [-pi, pi]``
      in ``z = 2 (t^2 / pi^2) - 1`` so arbitrary high wavenumbers stay
      register-resident with zero ``cos@PLT``/``sin@PLT`` calls.
    """
    k_val = abs(float(param))
    u_max = k_val * float(r_max)
    use_rr = 1 if u_max > 9.0 else 0
    z_test = np.linspace(-1.0, 1.0, 129, dtype=np.float64)
    s_test = np.maximum(0.5 * (z_test + 1.0), 0.0)

    if use_rr == 0:
        u_test = u_max * np.sqrt(s_test)
        ref_c = np.cos(u_test)
        ref_s = np.sin(u_test)
        degs = _POLY3D_DEGS
    else:
        u_test = math.pi * np.sqrt(s_test)
        ref_c = np.cos(u_test)
        ref_s = np.sin(u_test)
        degs = (4, 6, 8, 10, 12)

    best_pc: np.ndarray | None = None
    best_ps: np.ndarray | None = None
    best_err = float("inf")

    for deg in degs:
        n_samp = max(64, 4 * deg + 8)
        z_samp = np.asarray(chebpts1(n_samp), dtype=np.float64)
        s_samp = np.maximum(0.5 * (z_samp + 1.0), 0.0)
        if use_rr == 0:
            u_samp = u_max * np.sqrt(s_samp)
            pc = _fit_centered_mono(z_samp, np.cos(u_samp), deg)
            ps = _fit_centered_mono(
                z_samp, k_val * np.sinc(u_samp / math.pi), deg
            )
            ec = float(np.max(np.abs(_eval_estrin_np(z_test, pc) - ref_c)))
            es = float(
                np.max(
                    np.abs(
                        (u_test / max(k_val, 1e-300))
                        * _eval_estrin_np(z_test, ps)
                        - ref_s
                    )
                )
            )
        else:
            t_samp = math.pi * np.sqrt(s_samp)
            pc = _fit_centered_mono(z_samp, np.cos(t_samp), deg)
            ps = _fit_centered_mono(z_samp, np.sinc(t_samp / math.pi), deg)
            ec = float(np.max(np.abs(_eval_estrin_np(z_test, pc) - ref_c)))
            es = float(
                np.max(np.abs(u_test * _eval_estrin_np(z_test, ps) - ref_s))
            )
        err = max(ec, es)
        if err < best_err:
            best_pc = pc
            best_ps = ps
            best_err = err
        if err <= target_err:
            return pc, ps, use_rr, err

    assert best_pc is not None and best_ps is not None
    return best_pc, best_ps, use_rr, best_err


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

    direct_chunks = _build_chunked_point_grid(
        pts_sorted,
        box_offsets,
        nbr_lists,
        lo,
        float(width),
        r_cut=None,
    )
    pts_axes = tuple(np.ascontiguousarray(pts_sorted[:, a]) for a in range(dim))
    pt_box = np.ascontiguousarray(
        np.repeat(np.arange(n_boxes, dtype=np.int32), np.diff(box_offsets)),
        dtype=np.int32,
    )
    box_pids = Rows(np.arange(n_pts, dtype=np.int32), offsets=box_offsets)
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
        box_pids=box_pids,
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

    # Sphere-pruned sub-cell neighbor stencil (scale-relative tolerance)
    stencil = []
    r_cut2_lim = r_cut * r_cut * (1.0 + 1e-12)
    for off in product(range(-sub_div, sub_div + 1), repeat=dim):
        g2 = sum((max(0, abs(o) - 1) * c_width) ** 2 for o in off)
        if g2 < r_cut2_lim:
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

    micro_chunks = _build_chunked_point_grid(
        pts_c,
        cell_offsets,
        nbr_lists,
        partition.domain_lo,
        partition.domain_width,
        r_cut=r_cut,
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
        micro_chunks=micro_chunks,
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
    n_rhs: int = 1,
) -> Literal["proxy_windowed", "direct_p2p"]:
    """Select ``"proxy_windowed"`` vs ``"direct_p2p"`` from SOTA-SIMD crossovers.

    Calibrated from 32-thread AVX-512 zero-gather chunked SIMD ablations
    (comparing against zero-gather contiguous SIMD direct P2P achieving
    53--71 Gpairs/s in FP64 / ~160 Gpairs/s in FP32 on 3D Laplace, and
    30--67 Gpairs/s in FP64 / 58--142 Gpairs/s in FP32 on 3D Yukawa and
    3D Helmholtz via register-resident Chebyshev/Estrin direct P2P):

    - **3D Laplace**: zero-gather SIMD direct P2P wins across all normal leaf
      densities (:math:`s \\le 256`); ``"auto"`` honestly routes to
      ``"direct_p2p"`` unless leaves are extremely dense (:math:`s \\ge 512` at
      ``tol=1e-3``, :math:`s \\ge 1024` at ``tol=1e-6``, :math:`s \\ge 2048` at
      ``tol=1e-9``).
    - **3D Yukawa / Helmholtz**: zero-gather Chebyshev/Estrin direct P2P
      eliminates scalar ``exp``/``cos``/``sin`` calls and shifts the crossover
      to dense leaves: ``s* = 384 / 1024 / 1792`` for 3D Yukawa and
      ``s* = 512 / 1024 / 1792`` for 3D Helmholtz at
      ``tol = 1e-3 / 1e-6 / 1e-9`` (raised by ``2.5x`` for multi-RHS where
      direct P2P amortizes kernel evaluations across RHS).
    - **2D Yukawa / Helmholtz**: ``"proxy_windowed"`` beats SIMD
      polynomial-Bessel direct P2P above ``s* = 48 / 96 / 112`` (and beats
      scalar ``libm j0/y0`` at all densities).
    - **2D Laplace**: ``"direct_p2p"`` wins for single-RHS below
      ``s* = 320..512``; multi-RHS dense curves favor ``"proxy_windowed"``
      above ``s* = 128``.
    """
    digits = max(2.0, -math.log10(max(tol, 1e-14)))
    is_transcendental = kernel_type in ("yukawa", "helmholtz")
    if dim == 3:
        if is_transcendental:
            if digits <= 3.5:
                s_star = 384.0 if kernel_type == "yukawa" else 512.0
            elif digits <= 6.5:
                s_star = 1024.0
            else:
                s_star = 1792.0
            if n_rhs > 1:
                s_star *= 2.5
        elif digits <= 3.5:
            s_star = 512.0
        elif digits <= 6.5:
            s_star = 1024.0
        else:
            s_star = 2048.0
    elif dim == 2:
        if is_transcendental:
            if digits <= 3.5:
                s_star = 48.0
            elif digits <= 6.5:
                s_star = 96.0
            else:
                s_star = 112.0
            if n_rhs > 1:
                s_star *= 2.0
        elif n_rhs >= 4:
            s_star = 128.0
        elif digits <= 3.5:
            s_star = 320.0
        elif digits <= 6.5:
            s_star = 400.0
        else:
            s_star = 512.0
    else:
        s_star = 32.0 if is_transcendental else 64.0

    return "proxy_windowed" if avg_leaf_density >= s_star else "direct_p2p"
