# SPDX-License-Identifier: MIT
"""Batched 2D Laplace/Helmholtz and 3D Stokes Lamb P2M/L2P evaluators."""

from __future__ import annotations

import math

import numpy as np
from loopty import Rows

from volumential.fmm.pde_recurrence.compiled_kernels._compile import (
    _apply_sparse_right,
    _compile_l2p_laplace_2d_c,
    _compile_l2p_laplace_3d_mrhs_c,
    _compile_l2p_weighted_2d_c,
    _compile_miller_bessel_2d_c,
    _compile_p2m_laplace_2d_c,
    _compile_p2m_laplace_3d_c,
    _compile_p2m_weighted_2d_c,
    _default_vec_w,
    _resolve_backend,
    _select_p2m_cap,
)
from volumential.fmm.pde_recurrence.compiled_kernels._tables import (
    MAX_FUSED_BESSEL_ORDER,
    KernelBackend,
    ScatteredBoxChunks,
    _bessel_2d_mode_weights,
    _idx_2d,
    _is_uniform_radius,
    _laplace_3d_orthonormal_diff_ops,
    _pack_point_values,
    _tables_3d_2d,
    _unpack_point_values,
    pack_csr_box_chunks,
)
from volumential.fmm.pde_recurrence.recurrences import (
    _laplace_2d_weights,
    _quantize_param,
    eval_helmholtz_2d,
    eval_laplace_2d,
    eval_stokes_3d,
)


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
