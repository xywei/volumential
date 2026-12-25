# SPDX-License-Identifier: MIT
"""Zero-Table L1-Resident Box-Tiled Clenshaw :math:`T_L` M2L and Dense Baseline.

Provides both:

1. **Zero-Table L1-Resident Box-Tiled Clenshaw :math:`T_L` M2L**
   (:func:`apply_clenshaw_m2l`, :func:`apply_clenshaw_m2l_split`):
   synthesizes Rokhlin's diagonal translation operator
   :math:`T_L(\\hat{\\mathbf{s}}_j \\cdot \\hat{\\mathbf{d}}_c) =
   \\sum_{\\ell=0}^L c_\\ell(r_c) P_\\ell(\\mu)` (3D Legendre) or
   :math:`\\sum_{n=0}^L c_n(r_c) T_n(\\mu)` (2D Chebyshev) on the fly in an
   L1-resident 4-slot AVX-512 register/stack window from the tiny 15-radius
   (3D) or 7-radius (2D) Hankel table, amortized across all box pairs (and all
   polarization channels) sharing cousin offset :math:`\\mathbf{d}_c` so
   ``0`` DRAM bytes are streamed for :math:`T_L`.
2. **Classical Precomputed Dense :math:`T_L` Table Baseline**
   (:class:`DenseTLTable`, :func:`build_dense_tl_table`,
   :func:`apply_dense_m2l`, :func:`apply_dense_m2l_split`):
   materializes :math:`T_L(\\hat{\\mathbf{s}}_j \\cdot \\hat{\\mathbf{d}}_c)`
   for every active cousin offset and streams it through an identical
   AVX-512 OpenMP Loopty Native-C kernel for honest roofline ablations and
   machine-precision parity checks (``rel_l2 < 1e-13``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from volumential.fmm.wideband_fmm._native_c import (
    apply_clenshaw_m2l_native_c,
    apply_dense_m2l_native_c,
    native_c_available,
)
from volumential.fmm.wideband_fmm.signature_grid import (
    SIMD_BLOCK_LANES,
    CanonicalList2Table,
    RokhlinCoefficientTable,
    SignatureGrid,
    build_canonical_list2_table,
    table_compression_metrics,
)


M2LBackend = Literal["loopty-c", "numpy", "opencl", "cuda", "auto"]


@dataclass(frozen=True)
class CousinGroupedM2LPlan:
    """List-2 M2L interaction pairs grouped by canonical cousin offset :math:`c`.

    Grouping pairs by cousin offset maximizes amortization of L1-resident
    Clenshaw :math:`T_L` synthesis: a single Clenshaw pass of cost
    :math:`\\approx 9 (L + 1)` FLOPs per direction serves all
    ``cousin_ptr[c + 1] - cousin_ptr[c]`` box pairs sharing cousin ``c``.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar n_boxes: Number of boxes at this tree level.
    :ivar n_channels: Number of polarization / RHS channels per box.
    :ivar n_active_cousins: Number of non-empty cousin offset groups.
    :ivar n_pairs: Total box-pair count (before channel replication).
    :ivar n_channel_pairs: Total ``(box * n_channels + ch)`` pairs.
    :ivar active_offsets: Integer cousin offsets ``(n_active_cousins, dim)``.
    :ivar cousin_rad: Unique-radius index ``(n_active_cousins,)`` in ``0..14`` (3D)
        or ``0..6`` (2D).
    :ivar dx: Unit offset :math:`x`-components ``(n_active_cousins,)``.
    :ivar dy: Unit offset :math:`y`-components ``(n_active_cousins,)``.
    :ivar dz: Unit offset :math:`z`-components ``(n_active_cousins,)`` (zeros in 2D).
    :ivar cousin_ptr: CSR pointers ``(n_active_cousins + 1,)`` into
        ``pair_src`` / ``pair_tgt``.
    :ivar pair_src: Source box-channel slots ``(n_channel_pairs,)`` (``int32``).
    :ivar pair_tgt: Target box-channel slots ``(n_channel_pairs,)`` (``int32``).
    """

    dim: int
    n_boxes: int
    n_channels: int
    n_active_cousins: int
    n_pairs: int
    n_channel_pairs: int
    active_offsets: np.ndarray
    cousin_rad: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    dz: np.ndarray
    cousin_ptr: np.ndarray
    pair_src: np.ndarray
    pair_tgt: np.ndarray


@dataclass(frozen=True)
class DenseTLTable:
    """Classical precomputed dense :math:`T_L` table for roofline ablation.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar n_active_cousins: Number of cousin offsets stored.
    :ivar n_dir: Active direction count on :math:`S^{d-1}`.
    :ivar n_blk: Number of 64-lane SIMD blocks.
    :ivar t_re: Real parts ``(n_active_cousins, n_blk, 64)`` (``float64``).
    :ivar t_im: Imaginary parts ``(n_active_cousins, n_blk, 64)`` (``float64``).
    :ivar table_bytes: Byte footprint of active entries
        (``n_active_cousins * n_dir * 16``).
    """

    dim: int
    n_active_cousins: int
    n_dir: int
    n_blk: int
    t_re: np.ndarray
    t_im: np.ndarray
    table_bytes: int


def build_cousin_grouped_m2l_plan(
    box_coords: np.ndarray,
    *,
    dim: int | None = None,
    n_channels: int = 1,
    canonical_table: CanonicalList2Table | None = None,
) -> CousinGroupedM2LPlan:
    """Build exact List-2 M2L pairs grouped by canonical cousin offset.

    For every ordered pair of boxes ``(s, t)`` at the same tree level whose
    parents are colleagues (``max_a |parent_t[a] - parent_s[a]| <= 1``) and
    which are well-separated (``max_a |coord_t[a] - coord_s[a]| >= 2``),
    groups the pair under its canonical integer offset
    :math:`\\mathbf{d} = \\mathbf{b}_t - \\mathbf{b}_s`.

    When ``n_channels > 1`` (e.g., 2 tangential channels for 3D Maxwell or
    Navier S-wave), replicates each box pair across all channels using
    contiguous slot ``box * n_channels + ch`` so a single Clenshaw :math:`T_L`
    synthesis is amortized over every channel.

    :param box_coords: Integer grid coordinates ``(n_boxes, dim)`` of boxes
        at the level (each entry in ``0 .. 2^level - 1``).
    :param dim: Spatial dimension (inferred from ``box_coords.shape[1]`` if
        omitted).
    :param n_channels: Number of channels sharing the same :math:`T_L` kernel.
    :param canonical_table: Optional prebuilt
        :class:`~volumential.fmm.wideband_fmm.signature_grid.CanonicalList2Table`.
    :returns: Frozen :class:`CousinGroupedM2LPlan`.
    """
    coords = np.asarray(box_coords, dtype=np.int32)
    if coords.ndim != 2:
        raise ValueError(f"box_coords must be 2D (n_boxes, dim), got {coords.shape}")
    inferred_dim = int(coords.shape[1])
    if dim is None:
        dim = inferred_dim
    elif dim != inferred_dim:
        raise ValueError(
            f"dim={dim} does not match box_coords.shape[1]={inferred_dim}"
        )
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if n_channels < 1:
        raise ValueError(f"n_channels must be >= 1, got {n_channels}")

    n_boxes = int(coords.shape[0])
    canon = (
        build_canonical_list2_table(dim)
        if canonical_table is None
        else canonical_table
    )

    if n_boxes == 0:
        return CousinGroupedM2LPlan(
            dim=dim,
            n_boxes=0,
            n_channels=n_channels,
            n_active_cousins=0,
            n_pairs=0,
            n_channel_pairs=0,
            active_offsets=np.zeros((0, dim), dtype=np.int32),
            cousin_rad=np.zeros((0,), dtype=np.int32),
            dx=np.zeros((0,), dtype=np.float64),
            dy=np.zeros((0,), dtype=np.float64),
            dz=np.zeros((0,), dtype=np.float64),
            cousin_ptr=np.zeros((1,), dtype=np.int32),
            pair_src=np.zeros((0,), dtype=np.int32),
            pair_tgt=np.zeros((0,), dtype=np.int32),
        )

    # Vectorized int64 packed-key lookup (handles up to 2^20 boxes per axis).
    if dim == 2:
        keys = (coords[:, 0].astype(np.int64) << 24) | coords[:, 1].astype(np.int64)
    else:
        keys = (
            (coords[:, 0].astype(np.int64) << 40)
            | (coords[:, 1].astype(np.int64) << 20)
            | coords[:, 2].astype(np.int64)
        )
    key_order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[key_order]

    # For each canonical offset d = b_t - b_s, check vectorized membership and
    # parent-colleague condition |floor(b_t/2) - floor(b_s/2)|_inf <= 1.
    parents_s = coords >> 1
    active_ids: list[int] = []
    grouped_src: list[np.ndarray] = []
    grouped_tgt: list[np.ndarray] = []

    for cid, d_vec in enumerate(canon.offsets):
        tgt_coords = coords + d_vec[None, :]
        nonneg_mask = np.all(tgt_coords >= 0, axis=1)
        parents_t = tgt_coords >> 1
        colleague_mask = nonneg_mask & (
            np.max(np.abs(parents_t - parents_s), axis=1) <= 1
        )
        cand_s = np.nonzero(colleague_mask)[0]
        if cand_s.size == 0:
            continue
        tc = tgt_coords[cand_s]
        if dim == 2:
            t_keys = (tc[:, 0].astype(np.int64) << 24) | tc[:, 1].astype(np.int64)
        else:
            t_keys = (
                (tc[:, 0].astype(np.int64) << 40)
                | (tc[:, 1].astype(np.int64) << 20)
                | tc[:, 2].astype(np.int64)
            )
        pos = np.searchsorted(sorted_keys, t_keys)
        pos_safe = np.minimum(pos, n_boxes - 1)
        hit = (pos < n_boxes) & (sorted_keys[pos_safe] == t_keys)
        if np.any(hit):
            active_ids.append(cid)
            grouped_src.append(cand_s[hit].astype(np.int32, copy=False))
            grouped_tgt.append(key_order[pos_safe[hit]].astype(np.int32, copy=False))

    return _assemble_grouped_plan(
        dim=dim,
        n_boxes=n_boxes,
        n_channels=n_channels,
        canon=canon,
        active_ids=active_ids,
        grouped_src=grouped_src,
        grouped_tgt=grouped_tgt,
    )


def build_synthetic_cousin_m2l_plan(
    n_boxes: int,
    pairs_per_cousin: int,
    *,
    dim: int = 3,
    n_cousins: int | None = None,
    n_channels: int = 1,
    seed: int = 0,
) -> CousinGroupedM2LPlan:
    """Build a synthetic cousin-grouped M2L plan for controlled roofline benchmarks.

    Creates ``n_cousins`` canonical List-2 cousins (defaulting to the standard
    189 in 3D or 27 in 2D), each with exactly ``pairs_per_cousin`` random box
    pairs ``(s, t)`` drawn from ``0 .. n_boxes - 1``.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    canon = build_canonical_list2_table(dim)
    max_c = int(canon.offsets.shape[0])
    nc = (
        (189 if dim == 3 else 27)
        if n_cousins is None
        else min(int(n_cousins), max_c)
    )
    rng = np.random.default_rng(seed)

    active_ids = list(range(nc))
    grouped_src: list[np.ndarray] = []
    grouped_tgt: list[np.ndarray] = []
    for _ in active_ids:
        grouped_src.append(
            rng.integers(0, n_boxes, size=pairs_per_cousin, dtype=np.int32)
        )
        grouped_tgt.append(
            rng.integers(0, n_boxes, size=pairs_per_cousin, dtype=np.int32)
        )

    return _assemble_grouped_plan(
        dim=dim,
        n_boxes=n_boxes,
        n_channels=n_channels,
        canon=canon,
        active_ids=active_ids,
        grouped_src=grouped_src,
        grouped_tgt=grouped_tgt,
    )


def expand_plan_for_channels(
    plan: CousinGroupedM2LPlan,
    n_channels: int,
) -> CousinGroupedM2LPlan:
    """Return a copy of a single-channel plan replicated across ``n_channels``."""
    if n_channels < 1:
        raise ValueError(f"n_channels must be >= 1, got {n_channels}")
    if plan.n_channels == n_channels:
        return plan
    if plan.n_channels != 1:
        raise ValueError(
            "expand_plan_for_channels expects a single-channel base plan"
        )
    if plan.n_pairs == 0:
        return CousinGroupedM2LPlan(
            dim=plan.dim,
            n_boxes=plan.n_boxes,
            n_channels=n_channels,
            n_active_cousins=plan.n_active_cousins,
            n_pairs=0,
            n_channel_pairs=0,
            active_offsets=plan.active_offsets,
            cousin_rad=plan.cousin_rad,
            dx=plan.dx,
            dy=plan.dy,
            dz=plan.dz,
            cousin_ptr=np.zeros((plan.n_active_cousins + 1,), dtype=np.int32),
            pair_src=np.zeros((0,), dtype=np.int32),
            pair_tgt=np.zeros((0,), dtype=np.int32),
        )

    ch_offsets = np.arange(n_channels, dtype=np.int32)
    src_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    ptr = np.zeros((plan.n_active_cousins + 1,), dtype=np.int32)
    cur = 0
    for c in range(plan.n_active_cousins):
        p0 = int(plan.cousin_ptr[c])
        p1 = int(plan.cousin_ptr[c + 1])
        s_c = (plan.pair_src[p0:p1, None] * n_channels + ch_offsets[None, :]).ravel()
        t_c = (plan.pair_tgt[p0:p1, None] * n_channels + ch_offsets[None, :]).ravel()
        src_chunks.append(s_c)
        tgt_chunks.append(t_c)
        cur += int(s_c.shape[0])
        ptr[c + 1] = cur

    return CousinGroupedM2LPlan(
        dim=plan.dim,
        n_boxes=plan.n_boxes,
        n_channels=n_channels,
        n_active_cousins=plan.n_active_cousins,
        n_pairs=plan.n_pairs,
        n_channel_pairs=cur,
        active_offsets=plan.active_offsets,
        cousin_rad=plan.cousin_rad,
        dx=plan.dx,
        dy=plan.dy,
        dz=plan.dz,
        cousin_ptr=ptr,
        pair_src=np.concatenate(src_chunks),
        pair_tgt=np.concatenate(tgt_chunks),
    )


def _assemble_grouped_plan(
    *,
    dim: int,
    n_boxes: int,
    n_channels: int,
    canon: CanonicalList2Table,
    active_ids: list[int],
    grouped_src: list[np.ndarray],
    grouped_tgt: list[np.ndarray],
) -> CousinGroupedM2LPlan:
    n_active = len(active_ids)
    if n_active == 0:
        return CousinGroupedM2LPlan(
            dim=dim,
            n_boxes=n_boxes,
            n_channels=n_channels,
            n_active_cousins=0,
            n_pairs=0,
            n_channel_pairs=0,
            active_offsets=np.zeros((0, dim), dtype=np.int32),
            cousin_rad=np.zeros((0,), dtype=np.int32),
            dx=np.zeros((0,), dtype=np.float64),
            dy=np.zeros((0,), dtype=np.float64),
            dz=np.zeros((0,), dtype=np.float64),
            cousin_ptr=np.zeros((1,), dtype=np.int32),
            pair_src=np.zeros((0,), dtype=np.int32),
            pair_tgt=np.zeros((0,), dtype=np.int32),
        )

    aid = np.asarray(active_ids, dtype=np.int32)
    active_offsets = np.ascontiguousarray(canon.offsets[aid], dtype=np.int32)
    cousin_rad = np.ascontiguousarray(canon.offset_to_radius_id[aid], dtype=np.int32)
    udirs = canon.unit_dirs[aid]
    dx = np.ascontiguousarray(udirs[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(udirs[:, 1], dtype=np.float64)
    dz = np.ascontiguousarray(udirs[:, 2], dtype=np.float64)

    ch_offsets = np.arange(n_channels, dtype=np.int32)
    ptr = np.zeros((n_active + 1,), dtype=np.int32)
    src_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    total_pairs = 0
    total_ch_pairs = 0
    for idx, (s_arr, t_arr) in enumerate(zip(grouped_src, grouped_tgt, strict=True)):
        total_pairs += int(s_arr.shape[0])
        if n_channels == 1:
            s_ch = s_arr
            t_ch = t_arr
        else:
            s_ch = (s_arr[:, None] * n_channels + ch_offsets[None, :]).ravel()
            t_ch = (t_arr[:, None] * n_channels + ch_offsets[None, :]).ravel()
        src_parts.append(s_ch)
        tgt_parts.append(t_ch)
        total_ch_pairs += int(s_ch.shape[0])
        ptr[idx + 1] = total_ch_pairs

    return CousinGroupedM2LPlan(
        dim=dim,
        n_boxes=n_boxes,
        n_channels=n_channels,
        n_active_cousins=n_active,
        n_pairs=total_pairs,
        n_channel_pairs=total_ch_pairs,
        active_offsets=active_offsets,
        cousin_rad=cousin_rad,
        dx=dx,
        dy=dy,
        dz=dz,
        cousin_ptr=ptr,
        pair_src=np.ascontiguousarray(np.concatenate(src_parts), dtype=np.int32),
        pair_tgt=np.ascontiguousarray(np.concatenate(tgt_parts), dtype=np.int32),
    )


def evaluate_tl_clenshaw_numpy(
    mu: np.ndarray,
    c_rev_re: np.ndarray,
    c_rev_im: np.ndarray,
    a_rev: np.ndarray,
    d_rev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate :math:`T_L(\\mu)` via exact 3-term Legendre/Chebyshev Clenshaw.

    :param mu: Cosine array of arbitrary shape.
    :param c_rev_re: Reversed real coefficients ``(L + 1,)``.
    :param c_rev_im: Reversed imaginary coefficients ``(L + 1,)``.
    :param a_rev: Reversed Clenshaw :math:`a_k` array ``(L + 1,)``.
    :param d_rev: Reversed Clenshaw :math:`d_k` array ``(L + 1,)``.
    :returns: ``(t_re, t_im)`` matching ``mu.shape``.
    """
    b1r = np.zeros_like(mu, dtype=np.float64)
    b2r = np.zeros_like(mu, dtype=np.float64)
    b1i = np.zeros_like(mu, dtype=np.float64)
    b2i = np.zeros_like(mu, dtype=np.float64)
    n_ell = int(a_rev.shape[0])
    for k in range(n_ell):
        akm = a_rev[k] * mu
        dk = d_rev[k]
        nr = c_rev_re[k] + akm * b1r - dk * b2r
        ni = c_rev_im[k] + akm * b1i - dk * b2i
        b2r, b1r = b1r, nr
        b2i, b1i = b1i, ni
    return b1r, b1i


def build_dense_tl_table(
    plan: CousinGroupedM2LPlan,
    grid: SignatureGrid,
    coeff_table: RokhlinCoefficientTable,
) -> DenseTLTable:
    """Precompute the classical dense :math:`T_L` table for every active cousin."""
    nc = plan.n_active_cousins
    t_re = np.zeros((nc, grid.n_blk, SIMD_BLOCK_LANES), dtype=np.float64)
    t_im = np.zeros((nc, grid.n_blk, SIMD_BLOCK_LANES), dtype=np.float64)
    for c in range(nc):
        rad = int(plan.cousin_rad[c])
        mu = (
            grid.sx_pad * plan.dx[c]
            + grid.sy_pad * plan.dy[c]
            + grid.sz_pad * plan.dz[c]
        )
        tr, ti = evaluate_tl_clenshaw_numpy(
            mu,
            coeff_table.c_rev_re[rad],
            coeff_table.c_rev_im[rad],
            coeff_table.a_rev,
            coeff_table.d_rev,
        )
        t_re[c] = tr
        t_im[c] = ti
    return DenseTLTable(
        dim=grid.dim,
        n_active_cousins=nc,
        n_dir=grid.n_dir,
        n_blk=grid.n_blk,
        t_re=t_re,
        t_im=t_im,
        table_bytes=int(nc * grid.n_dir * 16),
    )


def pack_signatures_split(
    sig: np.ndarray,
    grid: SignatureGrid,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack complex signatures ``(n_slots, n_dir)`` into padded split Re/Im blocks.

    Returns contiguous ``(re, im)`` buffers of shape ``(n_slots, n_blk, 64)``
    with zero-padded SIMD tails.
    """
    if sig.ndim != 2 or sig.shape[1] != grid.n_dir:
        raise ValueError(
            f"Expected signature array of shape (n_slots, {grid.n_dir}), "
            f"got {sig.shape}"
        )
    n_slots = int(sig.shape[0])
    re = np.zeros((n_slots, grid.n_dir_padded), dtype=np.float64)
    im = np.zeros((n_slots, grid.n_dir_padded), dtype=np.float64)
    re[:, : grid.n_dir] = np.real(sig)
    im[:, : grid.n_dir] = np.imag(sig)
    return (
        re.reshape(n_slots, grid.n_blk, SIMD_BLOCK_LANES),
        im.reshape(n_slots, grid.n_blk, SIMD_BLOCK_LANES),
    )


def unpack_signatures_split(
    re: np.ndarray,
    im: np.ndarray,
    grid: SignatureGrid,
) -> np.ndarray:
    """Unpack padded split Re/Im buffers ``(n_slots, n_blk, 64)`` to complex128."""
    n_slots = int(re.shape[0])
    re_flat = re.reshape(n_slots, grid.n_dir_padded)[:, : grid.n_dir]
    im_flat = im.reshape(n_slots, grid.n_dir_padded)[:, : grid.n_dir]
    return np.ascontiguousarray(re_flat + 1j * im_flat, dtype=np.complex128)


def apply_clenshaw_m2l_split(
    plan: CousinGroupedM2LPlan,
    grid: SignatureGrid,
    coeff_table: RokhlinCoefficientTable,
    src_re: np.ndarray,
    src_im: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
    *,
    backend: M2LBackend = "loopty-c",
) -> None:
    """Zero-copy split-Re/Im L1-resident box-tiled Clenshaw :math:`T_L` M2L."""
    if backend == "loopty-c" and native_c_available():
        apply_clenshaw_m2l_native_c(
            grid.sx_pad,
            grid.sy_pad,
            grid.sz_pad,
            plan.dx,
            plan.dy,
            plan.dz,
            plan.cousin_rad,
            coeff_table.c_rev_re,
            coeff_table.c_rev_im,
            coeff_table.a_rev,
            coeff_table.d_rev,
            plan.cousin_ptr,
            plan.pair_src,
            plan.pair_tgt,
            src_re,
            src_im,
            out_re,
            out_im,
        )
        return

    out_re.fill(0.0)
    out_im.fill(0.0)
    for c in range(plan.n_active_cousins):
        p0 = int(plan.cousin_ptr[c])
        p1 = int(plan.cousin_ptr[c + 1])
        if p0 == p1:
            continue
        rad = int(plan.cousin_rad[c])
        mu = (
            grid.sx_pad * plan.dx[c]
            + grid.sy_pad * plan.dy[c]
            + grid.sz_pad * plan.dz[c]
        )
        tr, ti = evaluate_tl_clenshaw_numpy(
            mu,
            coeff_table.c_rev_re[rad],
            coeff_table.c_rev_im[rad],
            coeff_table.a_rev,
            coeff_table.d_rev,
        )
        s_ids = plan.pair_src[p0:p1]
        t_ids = plan.pair_tgt[p0:p1]
        sr = src_re[s_ids]
        si = src_im[s_ids]
        np.add.at(out_re, t_ids, tr[None, :, :] * sr - ti[None, :, :] * si)
        np.add.at(out_im, t_ids, tr[None, :, :] * si + ti[None, :, :] * sr)


def apply_dense_m2l_split(
    plan: CousinGroupedM2LPlan,
    dense_table: DenseTLTable,
    src_re: np.ndarray,
    src_im: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
    *,
    backend: M2LBackend = "loopty-c",
) -> None:
    """Zero-copy split-Re/Im classical dense-:math:`T_L` M2L baseline."""
    if backend == "loopty-c" and native_c_available():
        apply_dense_m2l_native_c(
            dense_table.t_re,
            dense_table.t_im,
            plan.cousin_ptr,
            plan.pair_src,
            plan.pair_tgt,
            src_re,
            src_im,
            out_re,
            out_im,
        )
        return

    out_re.fill(0.0)
    out_im.fill(0.0)
    for c in range(plan.n_active_cousins):
        p0 = int(plan.cousin_ptr[c])
        p1 = int(plan.cousin_ptr[c + 1])
        if p0 == p1:
            continue
        tr = dense_table.t_re[c]
        ti = dense_table.t_im[c]
        s_ids = plan.pair_src[p0:p1]
        t_ids = plan.pair_tgt[p0:p1]
        sr = src_re[s_ids]
        si = src_im[s_ids]
        np.add.at(out_re, t_ids, tr[None, :, :] * sr - ti[None, :, :] * si)
        np.add.at(out_im, t_ids, tr[None, :, :] * si + ti[None, :, :] * sr)


def apply_clenshaw_m2l(
    plan: CousinGroupedM2LPlan,
    grid: SignatureGrid,
    coeff_table: RokhlinCoefficientTable,
    multipoles: np.ndarray,
    *,
    backend: M2LBackend = "loopty-c",
    apply_quadrature_weights: bool = False,
    queue: object | None = None,
    gpu_dtype: object = "float64",
    tile_size: int = 4,
    wg_dir: int = 128,
) -> np.ndarray:
    """Apply L1-resident box-tiled Clenshaw :math:`T_L` M2L to complex signatures.

    Accepts ``multipoles`` of shape ``(n_boxes, n_dir)`` (single channel) or
    ``(n_boxes, n_channels, n_dir)`` (multi-channel; flattened to
    ``(n_boxes * n_channels, n_dir)`` matching ``plan.n_channels``).

    Supports CPU backends (``"loopty-c"``, ``"numpy"``) and GPU backends
    (``"opencl"``, ``"cuda"`` via an NVIDIA OpenCL/CUDA queue, or ``"auto"``).
    """
    resolved = backend
    if resolved == "auto":
        if queue is not None:
            resolved = "opencl"
        elif native_c_available():
            resolved = "loopty-c"
        else:
            resolved = "numpy"

    if resolved in ("opencl", "cuda"):
        from volumential.fmm.wideband_fmm._gpu import run_clenshaw_m2l_opencl

        return run_clenshaw_m2l_opencl(
            plan,
            grid,
            coeff_table,
            multipoles,
            queue=queue,
            dtype=gpu_dtype,
            tile_size=tile_size,
            wg_dir=wg_dir,
            apply_quadrature_weights=apply_quadrature_weights,
        )

    orig_shape = multipoles.shape
    if multipoles.ndim == 3:
        n_b, n_ch, n_d = multipoles.shape
        if n_ch != plan.n_channels:
            raise ValueError(
                f"multipoles has {n_ch} channels, but plan has {plan.n_channels}"
            )
        flat = multipoles.reshape(n_b * n_ch, n_d)
    elif multipoles.ndim == 2:
        flat = multipoles
    else:
        raise ValueError(f"Expected 2D or 3D multipoles, got {multipoles.shape}")

    src_re, src_im = pack_signatures_split(flat, grid)
    out_re = np.empty_like(src_re)
    out_im = np.empty_like(src_im)
    apply_clenshaw_m2l_split(
        plan, grid, coeff_table, src_re, src_im, out_re, out_im, backend=resolved
    )
    out = unpack_signatures_split(out_re, out_im, grid)
    if apply_quadrature_weights:
        out *= grid.weights[None, :]
    return out.reshape(orig_shape)


def apply_dense_m2l(
    plan: CousinGroupedM2LPlan,
    grid: SignatureGrid,
    dense_table: DenseTLTable,
    multipoles: np.ndarray,
    *,
    backend: M2LBackend = "loopty-c",
    apply_quadrature_weights: bool = False,
) -> np.ndarray:
    """Apply classical precomputed dense-:math:`T_L` M2L baseline."""
    orig_shape = multipoles.shape
    if multipoles.ndim == 3:
        n_b, n_ch, n_d = multipoles.shape
        if n_ch != plan.n_channels:
            raise ValueError(
                f"multipoles has {n_ch} channels, but plan has {plan.n_channels}"
            )
        flat = multipoles.reshape(n_b * n_ch, n_d)
    elif multipoles.ndim == 2:
        flat = multipoles
    else:
        raise ValueError(f"Expected 2D or 3D multipoles, got {multipoles.shape}")

    src_re, src_im = pack_signatures_split(flat, grid)
    out_re = np.empty_like(src_re)
    out_im = np.empty_like(src_im)
    apply_dense_m2l_split(
        plan, dense_table, src_re, src_im, out_re, out_im, backend=backend
    )
    out = unpack_signatures_split(out_re, out_im, grid)
    if apply_quadrature_weights:
        out *= grid.weights[None, :]
    return out.reshape(orig_shape)


def m2l_roofline_telemetry(
    plan: CousinGroupedM2LPlan,
    grid: SignatureGrid,
    coeff_table: RokhlinCoefficientTable,
    wall_s: float,
    *,
    mode: Literal["clenshaw", "dense"] = "clenshaw",
) -> dict[str, float | int | str]:
    """Compute exact FLOP, byte, and GFLOP/s roofline telemetry for one M2L call."""
    n_ell = coeff_table.bandwidth + 1
    n_c = plan.n_active_cousins
    n_p = plan.n_channel_pairs
    n_d = grid.n_dir

    # Pair accumulation: 4 real muls + 4 real adds = 8 FLOPs per (pair, dir).
    pair_flops = 8 * n_p * n_d
    # Clenshaw synthesis: 5 FLOPs for mu + 9 FLOPs per k step (ak*mu + 2 complex
    # FMAs).
    synth_flops = n_c * n_d * (5 + 9 * n_ell) if mode == "clenshaw" else 0
    total_flops = pair_flops + synth_flops

    comp = table_compression_metrics(grid, coeff_table, n_active_cousins=n_c)
    tl_dram_bytes = 0 if mode == "clenshaw" else int(n_c * n_d * 16)
    table_bytes = (
        int(coeff_table.table_bytes) if mode == "clenshaw" else int(n_c * n_d * 16)
    )
    gflops = (total_flops / max(wall_s, 1e-12)) * 1e-9
    effective_pair_gflops = (pair_flops / max(wall_s, 1e-12)) * 1e-9
    avg_pairs_per_cousin = float(n_p / max(n_c, 1))
    amortized_synth_flops_per_pair_dir = float(synth_flops / max(n_p * n_d, 1))

    return {
        "mode": mode,
        "bandwidth": coeff_table.bandwidth,
        "n_dir": n_d,
        "n_active_cousins": n_c,
        "n_channel_pairs": n_p,
        "avg_pairs_per_cousin": avg_pairs_per_cousin,
        "table_bytes": table_bytes,
        "tl_dram_bytes": tl_dram_bytes,
        "compression_ratio_classical": comp["compression_ratio_classical"],
        "compression_ratio_active": comp["compression_ratio_active"],
        "pair_flops": pair_flops,
        "synth_flops": synth_flops,
        "total_flops": total_flops,
        "amortized_synth_flops_per_pair_dir": amortized_synth_flops_per_pair_dir,
        "wall_ms": wall_s * 1e3,
        "gflops_per_s": gflops,
        "effective_pair_gflops_per_s": effective_pair_gflops,
    }


__all__ = [
    "CousinGroupedM2LPlan",
    "DenseTLTable",
    "M2LBackend",
    "apply_clenshaw_m2l",
    "apply_clenshaw_m2l_split",
    "apply_dense_m2l",
    "apply_dense_m2l_split",
    "build_cousin_grouped_m2l_plan",
    "build_dense_tl_table",
    "build_synthetic_cousin_m2l_plan",
    "evaluate_tl_clenshaw_numpy",
    "expand_plan_for_channels",
    "m2l_roofline_telemetry",
    "pack_signatures_split",
    "unpack_signatures_split",
]
