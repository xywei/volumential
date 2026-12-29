# SPDX-License-Identifier: MIT
"""Batched 3D scalar PDE recurrence P2M/L2P evaluators."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from loopty import Rows

from volumential.fmm.pde_recurrence.compiled_kernels._compile import (
    _apply_sparse_right,
    _compile_affine_gauge_3d_c,
    _compile_l2p_laplace_3d_c,
    _compile_l2p_laplace_3d_mrhs_c,
    _compile_l2p_weighted_3d_c,
    _compile_miller_bessel_3d_c,
    _compile_p2m_laplace_3d_c,
    _compile_p2m_weighted_3d_c,
    _default_vec_w,
    _resolve_backend,
    _select_p2m_cap,
)
from volumential.fmm.pde_recurrence.compiled_kernels._tables import (
    MAX_FUSED_BESSEL_ORDER,
    KernelBackend,
    ScatteredBoxChunks,
    _bessel_3d_mode_weights,
    _is_uniform_radius,
    _laplace_3d_orthonormal_diff_ops,
    _pack_point_values,
    _tables_3d_2d,
    _unpack_point_values,
    pack_csr_box_chunks,
)
from volumential.fmm.pde_recurrence.recurrences import (
    SolidHarmonicNormalization,
    _quantize_param,
    eval_anisotropic_elliptic,
    eval_helmholtz_3d,
    eval_laplace_3d,
    eval_yukawa_3d,
    reduced_spherical_bessel_i,
    reduced_spherical_bessel_j,
)
from volumential.fmm.pde_recurrence.symmetry import PDESymmetryResult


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
