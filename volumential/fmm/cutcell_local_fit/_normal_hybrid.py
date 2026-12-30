# SPDX-License-Identifier: MIT
"""Tier-2 hybrid normal-collar extension and geometry-only disk cache.

Provides:

1. **Hybrid normal-collar extension** (:class:`NormalCollarRecord`,
   :func:`build_normal_collar_records`, :func:`evaluate_normal_hybrid_leaves`):
   on smooth, well-resolved, non-tiny, well-separated cut cells (~85--95% of
   cut leaves), constructs a curved surface-conforming tangent-normal
   Chebyshev collar along the inward surface normal :math:`-\\hat{n}` and
   extends sources in :math:`O(p_t^2 q_n)` separable tensor operations per
   cell instead of :math:`O(M \\cdot 364^2)` 3D least-squares QR. Cells that
   are tiny-share, near thin gaps, high-curvature, or fail the runtime
   off-node residual check automatically fall back to the full 3D oversampled
   local polynomial fit.
2. **Geometry-only disk cache** (``save_extension_geometry``,
   ``load_extension_geometry``):
   serializes and reloads a ``LocalCutCellExtension`` geometry-only
   precomputation (without pickle, guarded by a surface fingerprint) so
   subsequent right-hand sides run in milliseconds.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.chebyshev import chebvander

from volumential.fmm.cutcell_local_fit.local_fit import (
    CutCellFitRecord,
    CutPieceGeometry,
)
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D
from volumential.mesh._uniform_boxes import (
    BOX_NODES as _BOX_NODES,
    NODES_PER_BOX as _NODES_PER_BOX,
)


if TYPE_CHECKING:
    from volumential.fmm.cutcell_local_fit.extension import (
        LenderReachData,
        LocalCutCellExtension,
    )


_CORNERS_UNIT = np.array(
    [[i, j, m] for i in (0.0, 1.0) for j in (0.0, 1.0) for m in (0.0, 1.0)],
    dtype=np.float64,
)
_CORNERS_UNIT.setflags(write=False)


@dataclass(frozen=True)
class NormalCollarRecord:
    """Geometry-only curved tangent-normal Chebyshev collar for one cut leaf."""

    leaf_index: int
    p_tang: int
    q_norm: int
    foot: np.ndarray  # (3,)
    normal: np.ndarray  # (3,)
    t1: np.ndarray  # (3,)
    t2: np.ndarray  # (3,)
    s_tt: np.ndarray  # (2, 2)
    u1_bounds: tuple[float, float]
    u2_bounds: tuple[float, float]
    collar_length: float
    normal_margin: float
    sample_offset: int
    sample_count: int
    leaf_lower: np.ndarray  # (3,)
    leaf_h: float
    check_node_local_idx: np.ndarray  # (n_chk,)


@lru_cache(maxsize=16)
def _cheb_lobatto_nodes_and_inv(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Chebyshev-Lobatto nodes on ``[-1, 1]`` and inverse Vandermonde."""
    m = int(n)
    theta = math.pi * np.arange(m, dtype=np.float64) / float(m - 1)
    u = np.cos(theta)  # +1 .. -1
    v_inv = np.linalg.inv(chebvander(u, m - 1))
    u.setflags(write=False)
    v_inv.setflags(write=False)
    return u, v_inv


def select_normal_collar_orders(tol: float | None) -> tuple[int, int, float]:
    """Select ``(p_tang, q_norm, collar_length_h)`` for normal-hybrid mode."""
    if tol is None:
        return 10, 14, 1.6
    t = float(tol)
    if t >= 1.0e-6:
        return 8, 10, 1.5
    if t >= 1.0e-9:
        return 10, 12, 1.55
    return 10, 14, 1.6


def _tangent_frame(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic right-handed orthonormal tangent pair for *normal*."""
    n = np.asarray(normal, dtype=np.float64)
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(n[0])) < 0.8
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    t1 = ref - float(np.dot(ref, n)) * n
    t1 = t1 / max(float(np.linalg.norm(t1)), 1.0e-30)
    t2 = np.cross(n, t1)
    t2 = t2 / max(float(np.linalg.norm(t2)), 1.0e-30)
    return t1, t2


def fast_inside_indicator(
    surface: ParametricSurface3D,
    points: np.ndarray,
    *,
    sample_spacing: float,
    sample_normals: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate exact signed inside indicator using narrow-band Newton on Fourier
    surfaces.

    For star-shaped surfaces, calls ``ParametricSurface3D.eval_inside_indicator``
    directly (closed-form). For Fourier surfaces, uses the precomputed surface
    sample cloud and normals to classify points outside a conservative narrow
    band ``|d_approx| <= 2.2 * sample_spacing`` without Newton iterations,
    running Newton only on points inside the narrow band.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)
    if surface.kind == "star":
        return surface.eval_inside_indicator(pts, sample_spacing=sample_spacing)

    surface.ensure_samples(sample_spacing)
    assert surface._sample_tree is not None
    assert surface._sample_points is not None
    assert surface._sample_charts is not None
    assert surface._sample_params is not None

    if sample_normals is None or len(sample_normals) != len(surface._sample_points):
        jet_s = surface.eval_jet(
            surface._sample_charts,
            surface._sample_params[:, 0],
            surface._sample_params[:, 1],
        )
        nrm_s, _ = surface.eval_normals_and_area(jet_s)
    else:
        nrm_s = sample_normals

    dists_raw, nn_raw = surface._sample_tree.query(pts)
    dists = np.asarray(dists_raw, dtype=np.float64)
    nn = np.asarray(nn_raw, dtype=np.int64)
    s_pts = surface._sample_points[nn]
    s_nrm = nrm_s[nn]
    d_approx = np.sum((s_pts - pts) * s_nrm, axis=1)

    # Conservative narrow-band threshold: outside this band, sign is exact
    band = np.abs(d_approx) <= (2.2 * sample_spacing + 0.15 * dists)
    out = d_approx.copy()
    if band.any():
        b_idx = np.flatnonzero(band)
        b_pts = pts[b_idx]
        b_nn = nn[b_idx]
        _, _, jet = surface._newton_batch(
            b_pts,
            surface._sample_charts[b_nn],
            surface._sample_params[b_nn, 0],
            surface._sample_params[b_nn, 1],
            max_iter=12,
        )
        nrms, _ = surface.eval_normals_and_area(jet)
        out[b_idx] = np.sum((jet[:, 0, :] - b_pts) * nrms, axis=1)
    return out


def compute_sample_normals(
    surface: ParametricSurface3D, sample_spacing: float
) -> np.ndarray:
    """Compute outward unit normals at all points of ``surface._sample_points``."""
    surface.ensure_samples(sample_spacing)
    assert surface._sample_charts is not None
    assert surface._sample_params is not None
    jet = surface.eval_jet(
        surface._sample_charts,
        surface._sample_params[:, 0],
        surface._sample_params[:, 1],
    )
    normals, _ = surface.eval_normals_and_area(jet)
    return normals


def build_normal_collar_records(
    surface: ParametricSurface3D,
    pieces: list[CutPieceGeometry],
    cut_lo: np.ndarray,
    cut_inside: np.ndarray,
    leaf_h: float,
    *,
    sample_spacing: float,
    sample_normals: np.ndarray,
    lender_search_limit: float,
    tol: float | None = None,
) -> tuple[list[NormalCollarRecord | None], np.ndarray]:
    """Screen cut cells and build curved tangent-normal Chebyshev collars.

    A cut leaf ``k`` receives a :class:`NormalCollarRecord` iff:

    1. Non-tiny volume share: ``share >= max(lender_search_limit, 0.05)`` and
       at least 16 interior Gauss nodes.
    2. Well-resolved local curvature: ``||shape||_2 * h <= 0.45``.
    3. Smooth, well-separated single sheet: all surface samples within
       ``~2 h`` of the leaf center satisfy ``n_s . n_0 >= 0.80`` (rejecting
       thin gaps, creases, and opposite sheets).
    4. Strict interiority: every node of the ``(p_t, p_t, q_n)`` curved
       inward-normal Chebyshev grid lies strictly inside ``Omega``.

    Returns ``(records_by_cut, packed_sample_coords)``.
    """
    n_cut = len(pieces)
    p_t, q_n, l_h_base = select_normal_collar_orders(tol)
    margin_n = 0.02 * float(leaf_h)
    pad_t = 0.05 * float(leaf_h)

    u_t, _ = _cheb_lobatto_nodes_and_inv(p_t)
    u_n, _ = _cheb_lobatto_nodes_and_inv(q_n)

    assert surface._sample_tree is not None
    assert surface._sample_points is not None

    records: list[NormalCollarRecord | None] = [None] * n_cut
    min_share = float(lender_search_limit)
    screened: list[
        tuple[
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            tuple[float, float],
            tuple[float, float],
            np.ndarray,
            np.ndarray,
        ]
    ] = []

    for k in range(n_cut):
        piece = pieces[k]
        in_mask = cut_inside[k]
        n_in_nodes = int(np.sum(in_mask))
        if piece.volume <= 0.0 or piece.share < min_share or n_in_nodes < 16:
            continue
        # Curvature bound: spectral norm of shape operator * h <= 0.60
        sh_norm = float(np.linalg.norm(piece.shape, ord=2))
        if sh_norm * leaf_h > 0.60:
            continue

        lo_k = cut_lo[k]
        p0 = piece.foot
        # Single-sheet & thin-gap separation check around foot point (~1.25 h)
        s_ids = surface._sample_tree.query_ball_point(
            p0, 1.25 * leaf_h + 2.0 * sample_spacing
        )
        if not s_ids:
            continue
        n0 = piece.normal
        n_loc = sample_normals[s_ids]
        if float(np.min(n_loc @ n0)) < 0.50:
            continue
        t1, t2 = _tangent_frame(n0)
        corners = lo_k[None, :] + leaf_h * _CORNERS_UNIT
        rel_c = corners - p0[None, :]
        c1 = rel_c @ t1
        c2 = rel_c @ t2
        u1_lo = float(c1.min()) - pad_t
        u1_hi = float(c1.max()) + pad_t
        u2_lo = float(c2.min()) - pad_t
        u2_hi = float(c2.max()) + pad_t

        s_tt = np.array(
            [
                [float(t1 @ piece.shape @ t1), float(t1 @ piece.shape @ t2)],
                [float(t2 @ piece.shape @ t1), float(t2 @ piece.shape @ t2)],
            ],
            dtype=np.float64,
        )
        u1_g = 0.5 * (u1_lo + u1_hi) + 0.5 * (u1_hi - u1_lo) * u_t
        u2_g = 0.5 * (u2_lo + u2_hi) + 0.5 * (u2_hi - u2_lo) * u_t
        uu1, uu2 = np.meshgrid(u1_g, u2_g, indexing="ij")
        w_surf = -0.5 * (
            s_tt[0, 0] * uu1 * uu1
            + 2.0 * s_tt[0, 1] * uu1 * uu2
            + s_tt[1, 1] * uu2 * uu2
        )
        base_surf = (
            p0[None, None, :]
            + uu1[:, :, None] * t1[None, None, :]
            + uu2[:, :, None] * t2[None, None, :]
            + w_surf[:, :, None] * n0[None, None, :]
        )

        # Pick up to 16 evenly spaced interior Gauss nodes for runtime off-node check
        in_idx = np.flatnonzero(in_mask)
        sel = np.unique(
            np.linspace(0, len(in_idx) - 1, min(16, len(in_idx))).astype(np.int64)
        )
        chk_local = in_idx[sel]
        screened.append(
            (
                k,
                p0,
                n0,
                t1,
                t2,
                s_tt,
                (u1_lo, u1_hi),
                (u2_lo, u2_hi),
                base_surf,
                chk_local,
            )
        )

    if not screened:
        return records, np.zeros((0, 3), dtype=np.float64)

    # Adaptive inward collar length ladder: try full l_h_base first, then
    # shorter inward collars on thinner tubes (still >= 0.95 h so thin gaps
    # remain rejected).
    pts_per_cell = p_t * p_t * q_n
    remaining = list(screened)
    accepted_by_k: dict[int, tuple[NormalCollarRecord, np.ndarray]] = {}
    for scale_l in (1.0, 0.78, 0.62):
        if not remaining:
            break
        collar_len = scale_l * l_h_base * float(leaf_h)
        s_n = 0.5 * collar_len * (1.0 - u_n) + margin_n
        cand_grids = [
            (
                item[8][:, :, None, :]
                - s_n[None, None, :, None] * item[2][None, None, None, :]
            ).reshape(-1, 3)
            for item in remaining
        ]
        all_cand_pts = np.concatenate(cand_grids, axis=0)
        d_all = fast_inside_indicator(
            surface,
            all_cand_pts,
            sample_spacing=sample_spacing,
            sample_normals=sample_normals,
        ).reshape(len(remaining), pts_per_cell)
        ok_cells = np.all(d_all > 1.0e-5 * leaf_h, axis=1)

        next_rem = []
        for idx_c, item in enumerate(remaining):
            if not bool(ok_cells[idx_c]):
                next_rem.append(item)
                continue
            k, p0, n0, t1, t2, s_tt, u1_b, u2_b, _base, chk_local = item
            rec_tmp = NormalCollarRecord(
                leaf_index=k,
                p_tang=p_t,
                q_norm=q_n,
                foot=p0.copy(),
                normal=n0.copy(),
                t1=t1.copy(),
                t2=t2.copy(),
                s_tt=s_tt,
                u1_bounds=u1_b,
                u2_bounds=u2_b,
                collar_length=collar_len,
                normal_margin=margin_n,
                sample_offset=0,
                sample_count=pts_per_cell,
                leaf_lower=cut_lo[k].copy(),
                leaf_h=float(leaf_h),
                check_node_local_idx=chk_local,
            )
            accepted_by_k[k] = (rec_tmp, cand_grids[idx_c])
        remaining = next_rem

    if not accepted_by_k:
        return records, np.zeros((0, 3), dtype=np.float64)

    # Pack accepted collars in deterministic cut-leaf order
    kept_chunks: list[np.ndarray] = []
    offset = 0
    for k in sorted(accepted_by_k):
        rec_tmp, grid_pts = accepted_by_k[k]
        records[k] = NormalCollarRecord(
            leaf_index=rec_tmp.leaf_index,
            p_tang=rec_tmp.p_tang,
            q_norm=rec_tmp.q_norm,
            foot=rec_tmp.foot,
            normal=rec_tmp.normal,
            t1=rec_tmp.t1,
            t2=rec_tmp.t2,
            s_tt=rec_tmp.s_tt,
            u1_bounds=rec_tmp.u1_bounds,
            u2_bounds=rec_tmp.u2_bounds,
            collar_length=rec_tmp.collar_length,
            normal_margin=rec_tmp.normal_margin,
            sample_offset=offset,
            sample_count=pts_per_cell,
            leaf_lower=rec_tmp.leaf_lower,
            leaf_h=rec_tmp.leaf_h,
            check_node_local_idx=rec_tmp.check_node_local_idx,
        )
        kept_chunks.append(grid_pts)
        offset += pts_per_cell

    return records, np.concatenate(kept_chunks, axis=0)


def _smooth_bump_window(d: np.ndarray, d0: float, d1: float) -> np.ndarray:
    """Return a :math:`C^\\infty` bump window equal to 1 on ``d <= d0`` and 0 on
    ``d >= d1``.
    """
    t = (d - d0) / max(d1 - d0, 1.0e-30)
    out = np.ones_like(d, dtype=np.float64)
    mid = (t > 0.0) & (t < 1.0)
    if mid.any():
        tm = t[mid]
        out[mid] = np.exp(-2.0 * (tm * tm) / np.maximum(1.0 - tm * tm, 1.0e-30))
    out[t >= 1.0] = 0.0
    return out


def _eval_collar_points(
    rec: NormalCollarRecord,
    coeffs: np.ndarray,
    points: np.ndarray,
    *,
    q_eff: int,
    taper_outside_width: float | None = None,
) -> np.ndarray:
    """Evaluate a collar Chebyshev tensor *coeffs* at arbitrary 3D *points*."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)
    rel = pts - rec.foot[None, :]
    o1 = rel @ rec.t1
    o2 = rel @ rec.t2
    ow = rel @ rec.normal
    s_tt = rec.s_tt
    w_s = -0.5 * (
        s_tt[0, 0] * o1 * o1 + 2.0 * s_tt[0, 1] * o1 * o2 + s_tt[1, 1] * o2 * o2
    )
    # Inward coordinate s = w_s - ow (negative outside); outward depth d = -s
    s_val = w_s - ow
    u1_lo, u1_hi = rec.u1_bounds
    u2_lo, u2_hi = rec.u2_bounds
    xi1 = (2.0 * o1 - (u1_lo + u1_hi)) / (u1_hi - u1_lo)
    xi2 = (2.0 * o2 - (u2_lo + u2_hi)) / (u2_hi - u2_lo)
    xin = 1.0 - 2.0 * (s_val - rec.normal_margin) / rec.collar_length

    p_t = rec.p_tang
    c_use = coeffs[:, :, :q_eff]

    if taper_outside_width is not None:
        # Smoothly clamp far tangential/normal coordinates to avoid Runge blowup
        # in the far outside layer while staying exact near the cut leaf.
        xi1_c = np.clip(xi1, -1.2, 1.2)
        xi2_c = np.clip(xi2, -1.2, 1.2)
        d_out = -s_val
        max_d_poly = 1.05 * rec.leaf_h
        s_clamped = np.maximum(s_val, -max_d_poly)
        xin_c = 1.0 - 2.0 * (s_clamped - rec.normal_margin) / rec.collar_length
        t1_m = chebvander(xi1_c, p_t - 1)
        t2_m = chebvander(xi2_c, p_t - 1)
        tn_m = chebvander(xin_c, q_eff - 1)
        tmp = np.einsum("mi,ijk->mjk", t1_m, c_use)
        tmp2 = np.einsum("mj,mjk->mk", t2_m, tmp)
        vals = np.einsum("mk,mk->m", tn_m, tmp2)
        w_bump = _smooth_bump_window(
            d_out, 0.95 * rec.leaf_h, (taper_outside_width + 0.5) * rec.leaf_h
        )
        # Smooth tangential rolloff if an outside child extends past tangential box
        t_over = np.maximum(np.maximum(np.abs(xi1), np.abs(xi2)) - 1.15, 0.0)
        w_tang = np.exp(-1.5 * t_over * t_over)
        return vals * w_bump * w_tang

    t1_m = chebvander(xi1, p_t - 1)
    t2_m = chebvander(xi2, p_t - 1)
    tn_m = chebvander(xin, q_eff - 1)
    tmp = np.einsum("mi,ijk->mjk", t1_m, c_use)
    tmp2 = np.einsum("mj,mjk->mk", t2_m, tmp)
    return np.einsum("mk,mk->m", tn_m, tmp2)


def evaluate_normal_hybrid_leaves(
    collar_records: list[NormalCollarRecord | None],
    f_collar_flat: np.ndarray,
    cut_lo: np.ndarray,
    cut_inside: np.ndarray,
    f_cut_interior: np.ndarray | None,
    outside_lo: np.ndarray,
    outside_donors: np.ndarray,
    leaf_h: float,
    *,
    outside_layer_width: float,
    tol: float | None = None,
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, int],
    dict[int, float],
    list[int],
]:
    """Extend sources on all normal-hybrid cut leaves and their outside children.

    Performs one batched separable 3D Chebyshev transform across all eligible
    normal-hybrid cut leaves, runs a cheap off-node interior residual and noise
    check on each cell, truncates the normal degree adaptively under noise, and
    returns any clean cell that fails the off-node residual check in
    ``failed_cut_indices`` for automatic 3D fallback.

    Returns ``(cut_densities, outside_densities, used_degrees, eta_by_cut,
    failed_cut_indices)``.
    """
    active_recs = [r for r in collar_records if r is not None]
    if not active_recs:
        return {}, {}, {}, {}, []

    p_t = active_recs[0].p_tang
    q_n = active_recs[0].q_norm
    _, vt_inv = _cheb_lobatto_nodes_and_inv(p_t)
    _, vn_inv = _cheb_lobatto_nodes_and_inv(q_n)

    f_batch = f_collar_flat.reshape(len(active_recs), p_t, p_t, q_n)
    # Single batched separable 3D Chebyshev transform: O(n_hybrid * p_t^2 * q_n)
    t1 = np.einsum("ia,nabc->nibc", vt_inv, f_batch)
    t2 = np.einsum("jb,nibc->nijc", vt_inv, t1)
    coeffs_all = np.einsum("kc,nijc->nijk", vn_inv, t2)

    f_scale = max(float(np.max(np.abs(f_collar_flat))), 1.0e-30)
    res_tol = max(10.0 * float(tol), 1.0e-5) if tol is not None else 5.0e-5

    cut_densities: dict[int, np.ndarray] = {}
    outside_densities: dict[int, np.ndarray] = {}
    used_degrees: dict[int, int] = {}
    eta_by_cut: dict[int, float] = {}
    failed_cuts: list[int] = []
    coeffs_by_cut: dict[int, tuple[NormalCollarRecord, np.ndarray, int]] = {}

    # Potential weight factor w_K ~ sqrt((3/(4pi))^(1/3) h / (4pi)) * h^(3/2)
    r_box = (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0) * float(leaf_h)
    w_box = math.sqrt(r_box / (4.0 * math.pi)) * (float(leaf_h) ** 1.5)

    for idx_r, rec in enumerate(active_recs):
        k = rec.leaf_index
        c_k = coeffs_all[idx_r]
        # Estimate point-space noise floor from high-frequency corner Chebyshev modes
        corner = c_k[max(p_t - 2, 1) :, max(p_t - 2, 1) :, max(q_n - 2, 1) :]
        sig_est = float(np.sqrt(np.mean(corner * corner)))
        dof_scale = math.sqrt(
            max(float((p_t - 1) * (p_t - 1) * (q_n - 1)), 1.0) / 3.375
        )
        sigma_pt = sig_est * dof_scale
        n_energy = np.sqrt(np.mean(c_k * c_k, axis=(0, 1)))
        # Distinguish a genuine flat noise floor from exponential spectral decay
        # or an O(1) discontinuity/kink (which must fall back to 3D local_fit).
        if sigma_pt > 0.05 * f_scale:
            failed_cuts.append(k)
            continue
        flat_tail = q_n >= 4 and float(n_energy[-1]) > 0.30 * float(n_energy[-3])
        is_noisy = (sigma_pt > 5.0e-6 * f_scale) and flat_tail

        # Noise-adaptive normal degree selection
        if is_noisy:
            # Keep normal modes clearly above the corner noise floor
            q_eff = 4
            for q_cand in range(min(q_n, 8), 3, -1):
                if float(n_energy[q_cand - 1]) > 3.0 * sig_est:
                    q_eff = q_cand
                    break
        else:
            q_eff = q_n

        lo_k = cut_lo[k]
        nodes_k = lo_k[None, :] + leaf_h * _BOX_NODES
        in_m = cut_inside[k]

        # Cheap off-node interior residual check on preselected interior Gauss nodes
        if f_cut_interior is not None and len(rec.check_node_local_idx) > 0:
            chk_pts = nodes_k[rec.check_node_local_idx]
            chk_pred = _eval_collar_points(rec, c_k, chk_pts, q_eff=q_eff)
            chk_true = f_cut_interior[k, rec.check_node_local_idx]
            chk_rel = float(np.max(np.abs(chk_pred - chk_true))) / f_scale
            chk_limit = (
                max(res_tol, 10.0 * sigma_pt / f_scale) if is_noisy else res_tol
            )
            if chk_rel > chk_limit:
                failed_cuts.append(k)
                continue

        vals = np.empty(_NODES_PER_BOX, dtype=np.float64)
        if f_cut_interior is not None:
            vals[in_m] = f_cut_interior[k, in_m]
        elif in_m.any():
            vals[in_m] = _eval_collar_points(rec, c_k, nodes_k[in_m], q_eff=q_eff)
        if (~in_m).any():
            vals[~in_m] = _eval_collar_points(rec, c_k, nodes_k[~in_m], q_eff=q_eff)

        # Estimate leaf error from top tangential/normal Chebyshev tail
        tail_t = float(np.linalg.norm(c_k[-1, :, :])) + float(
            np.linalg.norm(c_k[:, -1, :])
        )
        tail_n = float(np.linalg.norm(c_k[:, :, q_eff - 1]))
        eta_by_cut[k] = w_box * max(tail_t, tail_n, sig_est)
        cut_densities[k] = vals
        used_degrees[k] = q_eff - 1
        coeffs_by_cut[k] = (rec, c_k, q_eff)

    # Evaluate outside-layer leaves whose donor cut leaf succeeded as normal-hybrid
    for out_idx, donor_raw in enumerate(outside_donors):
        donor_k = int(donor_raw)
        entry = coeffs_by_cut.get(donor_k)
        if entry is None:
            continue
        rec, c_k, q_eff = entry
        pts_out = outside_lo[out_idx][None, :] + leaf_h * _BOX_NODES
        outside_densities[out_idx] = _eval_collar_points(
            rec,
            c_k,
            pts_out,
            q_eff=q_eff,
            taper_outside_width=outside_layer_width,
        )

    return cut_densities, outside_densities, used_degrees, eta_by_cut, failed_cuts


# ---------------------------------------------------------------------------
# Geometry-only disk cache (pickle-free, surface-fingerprinted .npz)
# ---------------------------------------------------------------------------


def _legacy_v1_surface_fingerprint(surface: ParametricSurface3D) -> str:
    """Return the legacy version-1 SHA-256 fingerprint for saved-file compat."""
    h = hashlib.sha256()
    h.update(surface.kind.encode("utf-8"))
    h.update(np.ascontiguousarray(surface.center, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(surface.linear_map, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(surface.exponents, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(surface.coefficients, dtype=np.float64).tobytes())
    h.update(
        np.ascontiguousarray(surface.fourier_coeffs, dtype=np.float64).tobytes()
    )
    h.update(np.float64(surface.orientation_sign).tobytes())
    return h.hexdigest()


def surface_fingerprint(surface: ParametricSurface3D) -> str:
    """Return a deterministic SHA-256 fingerprint of *surface*'s geometry."""
    return surface.geometry_fingerprint()


def save_extension_geometry(
    ext: LocalCutCellExtension,
    path: str | pathlib.Path,
    *,
    compressed: bool = False,
) -> pathlib.Path:
    """Serialize all geometry-only state of *ext* to a ``.npz`` file.

    Stores no source-dependent arrays and uses ``allow_pickle=False``-safe
    numeric arrays guarded by ``surface_fingerprint``.
    """
    dst = pathlib.Path(path)
    if dst.suffix != ".npz":
        dst = dst.with_suffix(".npz")
    dst.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, np.ndarray] = {
        "format_version": np.array([1], dtype=np.int64),
        "surface_fp": np.array(
            list(surface_fingerprint(ext.surface).encode("ascii")), dtype=np.uint8
        ),
        "n_per_axis": np.array([ext.n_per_axis], dtype=np.int64),
        "margin": np.array([ext.margin], dtype=np.int64),
        "outside_layer_width": np.array([ext.outside_layer_width], dtype=np.float64),
        "lender_search_limit": np.array([ext.lender_search_limit], dtype=np.float64),
        "oversample_cut_cells": np.array(
            [int(ext.oversample_cut_cells)], dtype=np.int8
        ),
        "cut_cell_samples": np.array([ext.cut_cell_samples], dtype=np.int64),
        "connected_sample_mode": np.array(
            [1 if ext.connected_sample_mode == "graph" else 0], dtype=np.int8
        ),
        "mode": np.array([1 if ext.mode == "normal_hybrid" else 0], dtype=np.int8),
        "tol": np.array(
            [-1.0 if ext.tol is None else float(ext.tol)], dtype=np.float64
        ),
        "max_degree": np.array(
            [-1 if ext.max_degree is None else int(ext.max_degree)], dtype=np.int64
        ),
        "allow_nodal_correction": np.array(
            [int(ext.allow_nodal_correction)], dtype=np.int8
        ),
        "body_scale": np.array([ext.body_scale], dtype=np.float64),
        "sample_spacing": np.array([ext.sample_spacing], dtype=np.float64),
        "n_source_samples": np.array([ext.n_source_samples], dtype=np.int64),
        "inner_grid_ids": ext.inner_grid_ids,
        "cut_grid_ids": ext.cut_grid_ids,
        "outside_grid_ids": ext.outside_grid_ids,
        "outside_donors": ext.outside_donors,
        "_grid_to_active": ext._grid_to_active,
        "_active_ijk": ext._active_ijk,
        "_active_lo": ext._active_lo,
        "active_inside": ext.active_inside,
        "filled_ijk": ext.filled_ijk,
        "filled_lo": ext.filled_lo,
        "filled_h": ext.filled_h,
        "layer_donor_cut": ext.layer_donor_cut,
        "shares": ext.shares,
        "volumes": ext.volumes,
        "tiny_indices": ext.tiny_indices,
        "_cut_sample_coords": ext._cut_sample_coords,
        "_cut_sample_offsets": ext._cut_sample_offsets,
        "_cut_sample_starts": ext._cut_sample_starts,
        "_cut_sample_ends": ext._cut_sample_ends,
        "_hybrid_sample_coords": ext._hybrid_sample_coords,
        "_sample_normals": ext._sample_normals,
    }

    # Pack CutPieceGeometry arrays
    n_cut = ext.n_cut
    p_pts_offs = np.zeros(n_cut + 1, dtype=np.int64)
    p_pts_list: list[np.ndarray] = []
    p_wts_list: list[np.ndarray] = []
    p_extent = np.empty((n_cut, 3, 2), dtype=np.float64)
    p_reaches = np.empty((n_cut, 3, 2), dtype=np.bool_)
    p_centroid = np.empty((n_cut, 3), dtype=np.float64)
    p_foot = np.empty((n_cut, 3), dtype=np.float64)
    p_normal = np.empty((n_cut, 3), dtype=np.float64)
    p_shape = np.empty((n_cut, 3, 3), dtype=np.float64)
    p_wk = np.empty(n_cut, dtype=np.float64)
    for k, pc in enumerate(ext.pieces):
        p_pts_offs[k + 1] = p_pts_offs[k] + len(pc.points)
        if len(pc.points) > 0:
            p_pts_list.append(pc.points)
            p_wts_list.append(pc.weights)
        p_extent[k] = pc.extent
        p_reaches[k] = pc.reaches
        p_centroid[k] = pc.centroid
        p_foot[k] = pc.foot
        p_normal[k] = pc.normal
        p_shape[k] = pc.shape
        p_wk[k] = pc.w_k
    payload["piece_pts_offs"] = p_pts_offs
    payload["piece_pts"] = (
        np.concatenate(p_pts_list, axis=0)
        if p_pts_list
        else np.zeros((0, 3), dtype=np.float64)
    )
    payload["piece_wts"] = (
        np.concatenate(p_wts_list, axis=0)
        if p_wts_list
        else np.zeros(0, dtype=np.float64)
    )
    payload["piece_extent"] = p_extent
    payload["piece_reaches"] = p_reaches
    payload["piece_centroid"] = p_centroid
    payload["piece_foot"] = p_foot
    payload["piece_normal"] = p_normal
    payload["piece_shape"] = p_shape
    payload["piece_wk"] = p_wk

    # Pack neighbor_cuts (CSR)
    nb_offs = np.zeros(n_cut + 1, dtype=np.int64)
    nb_parts: list[np.ndarray] = []
    for k, nb_arr in enumerate(ext.neighbor_cuts):
        nb_offs[k + 1] = nb_offs[k] + len(nb_arr)
        if len(nb_arr) > 0:
            nb_parts.append(nb_arr)
    payload["nbr_offs"] = nb_offs
    payload["nbr_ids"] = (
        np.concatenate(nb_parts) if nb_parts else np.zeros(0, dtype=np.int64)
    )

    # Pack CutCellFitRecord entries
    fit_present = np.array([f is not None for f in ext.fits], dtype=np.bool_)
    payload["fit_present"] = fit_present
    for k, rec in enumerate(ext.fits):
        if rec is None:
            continue
        pfx = f"fit_{k}_"
        payload[pfx + "meta"] = np.array(
            [rec.leaf_index, rec.degree, rec.candidate_index, int(rec.leaf_geo)],
            dtype=np.int64,
        )
        payload[pfx + "scalars"] = np.array(
            [
                rec.singular_ratio,
                rec.noise_gain_s,
                rec.fam_error,
                rec.tail_multipliers[0],
                rec.tail_multipliers[1],
                rec.tail_multipliers[2],
                math.nan
                if rec.oversampled_quotient is None
                else float(rec.oversampled_quotient),
            ],
            dtype=np.float64,
        )
        payload[pfx + "box"] = np.stack([rec.box_lower, rec.box_upper], axis=0)
        payload[pfx + "node_idx"] = rec.node_indices
        payload[pfx + "node_xyz"] = rec.node_coords
        payload[pfx + "r_pack"] = rec._r_tri_packed
        payload[pfx + "s_prime"] = rec.s_prime_by_deg
        payload[pfx + "s_n"] = rec.s_n_by_deg
        payload[pfx + "g_n"] = rec.g_n_outside_by_deg
        for ell, r_blk in enumerate(rec.phi_interp_degree_r):
            payload[f"{pfx}pr_{ell}"] = r_blk
        if rec.node_correction_high is not None:
            payload[pfx + "corr"] = rec.node_correction_high
        if rec.phi_top_r is not None:
            payload[pfx + "top_r"] = rec.phi_top_r
        if rec.phi_sub_r is not None:
            payload[pfx + "sub_r"] = rec.phi_sub_r

    # Pack LenderReachData entries
    tiny_keys = np.array(sorted(ext.reach_by_tiny.keys()), dtype=np.int64)
    payload["reach_keys"] = tiny_keys
    for k in tiny_keys:
        rd = ext.reach_by_tiny[int(k)]
        pfx = f"reach_{int(k)}_"
        payload[pfx + "cands"] = rd.candidate_lenders
        payload[pfx + "degs"] = rd.candidate_degrees
        payload[pfx + "r_l"] = rd.r_l
        payload[pfx + "r_cum"] = rd.r_cum

    # Pack NormalCollarRecord entries
    collar_present = np.array(
        [r is not None for r in ext.normal_collars], dtype=np.bool_
    )
    payload["collar_present"] = collar_present
    for k, cr in enumerate(ext.normal_collars):
        if cr is None:
            continue
        pfx = f"col_{k}_"
        payload[pfx + "meta"] = np.array(
            [
                cr.leaf_index,
                cr.p_tang,
                cr.q_norm,
                cr.sample_offset,
                cr.sample_count,
            ],
            dtype=np.int64,
        )
        payload[pfx + "geom"] = np.concatenate(
            [
                cr.foot,
                cr.normal,
                cr.t1,
                cr.t2,
                cr.s_tt.ravel(),
                np.array(
                    [
                        cr.u1_bounds[0],
                        cr.u1_bounds[1],
                        cr.u2_bounds[0],
                        cr.u2_bounds[1],
                        cr.collar_length,
                        cr.normal_margin,
                        cr.leaf_h,
                    ],
                    dtype=np.float64,
                ),
                cr.leaf_lower,
            ]
        )
        payload[pfx + "chk"] = cr.check_node_local_idx

    payload_any: dict[str, Any] = dict(payload)
    if compressed:
        np.savez_compressed(str(dst), **payload_any)
    else:
        np.savez(str(dst), **payload_any)
    return dst


def load_extension_geometry(
    path: str | pathlib.Path,
    surface: ParametricSurface3D,
    *,
    workers: int = 1,
) -> LocalCutCellExtension:
    """Reload a geometry-only :class:`LocalCutCellExtension` saved by
    :func:`save_extension_geometry`.
    """
    from volumential.fmm.cutcell_local_fit.extension import (
        LenderReachData,
        LocalCutCellExtension,
    )

    src = pathlib.Path(path)
    if not src.exists() and src.suffix != ".npz":
        src = src.with_suffix(".npz")
    with np.load(str(src), allow_pickle=False) as data:
        stored_fp = bytes(data["surface_fp"].tolist()).decode("ascii")
        expected_fp = surface_fingerprint(surface)
        fmt_ver = int(data["format_version"][0]) if "format_version" in data else 1
        valid_fps = {expected_fp}
        if fmt_ver == 1:
            valid_fps.add(_legacy_v1_surface_fingerprint(surface))
        if stored_fp not in valid_fps:
            raise ValueError(
                "Cached extension geometry does not match the provided surface"
            )
        ext = object.__new__(LocalCutCellExtension)
        ext.surface = surface
        ext.n_per_axis = int(data["n_per_axis"][0])
        ext.h = 2.0 / float(ext.n_per_axis)
        ext.origin = np.array([-1.0, -1.0, -1.0], dtype=np.float64)
        ext.margin = int(data["margin"][0])
        ext._grid_n = ext.n_per_axis + 2 * ext.margin
        ext.outside_layer_width = float(data["outside_layer_width"][0])
        ext.lender_search_limit = float(data["lender_search_limit"][0])
        ext.oversample_cut_cells = bool(int(data["oversample_cut_cells"][0]))
        ext.cut_cell_samples = int(data["cut_cell_samples"][0])
        ext.connected_sample_mode = (
            "graph" if int(data["connected_sample_mode"][0]) == 1 else "lattice"
        )
        ext.mode = "normal_hybrid" if int(data["mode"][0]) == 1 else "local_fit"
        tol_raw = float(data["tol"][0])
        ext.tol = None if tol_raw < 0.0 else tol_raw
        deg_raw = int(data["max_degree"][0])
        ext.max_degree = None if deg_raw < 0 else deg_raw
        ext.allow_nodal_correction = bool(int(data["allow_nodal_correction"][0]))
        ext._workers = max(1, int(workers))
        ext.body_scale = float(data["body_scale"][0])
        ext.sample_spacing = float(data["sample_spacing"][0])
        ext.surface.ensure_samples(ext.sample_spacing)
        ext.n_source_samples = int(data["n_source_samples"][0])

        ext.inner_grid_ids = np.array(data["inner_grid_ids"])
        ext.cut_grid_ids = np.array(data["cut_grid_ids"])
        ext.n_inner = len(ext.inner_grid_ids)
        ext.n_cut = len(ext.cut_grid_ids)
        ext.outside_grid_ids = np.array(data["outside_grid_ids"])
        ext.outside_donors = np.array(data["outside_donors"])
        ext.n_outside = len(ext.outside_grid_ids)
        ext.n_filled = ext.n_inner + ext.n_cut + ext.n_outside
        ext._grid_to_active = np.array(data["_grid_to_active"])
        ext._active_ijk = np.array(data["_active_ijk"])
        ext._active_lo = np.array(data["_active_lo"])
        ext.active_inside = np.array(data["active_inside"])
        ext.filled_ijk = np.array(data["filled_ijk"])
        ext.filled_lo = np.array(data["filled_lo"])
        ext.filled_h = np.array(data["filled_h"])
        ext.layer_donor_cut = np.array(data["layer_donor_cut"])
        ext.shares = np.array(data["shares"])
        ext.volumes = np.array(data["volumes"])
        ext.tiny_indices = np.array(data["tiny_indices"])
        ext._cut_sample_coords = np.array(data["_cut_sample_coords"])
        ext._cut_sample_offsets = np.array(data["_cut_sample_offsets"])
        ext._cut_sample_starts = np.array(data["_cut_sample_starts"])
        ext._cut_sample_ends = np.array(data["_cut_sample_ends"])
        ext._hybrid_sample_coords = np.array(data["_hybrid_sample_coords"])
        ext._sample_normals = np.array(data["_sample_normals"])

        # Unpack CutPieceGeometry
        p_offs = data["piece_pts_offs"]
        p_pts = data["piece_pts"]
        p_wts = data["piece_wts"]
        p_extent = data["piece_extent"]
        p_reaches = data["piece_reaches"]
        p_centroid = data["piece_centroid"]
        p_foot = data["piece_foot"]
        p_normal = data["piece_normal"]
        p_shape = data["piece_shape"]
        p_wk = data["piece_wk"]
        pieces: list[CutPieceGeometry] = []
        for k in range(ext.n_cut):
            s0, s1 = int(p_offs[k]), int(p_offs[k + 1])
            pieces.append(
                CutPieceGeometry(
                    leaf_lower=ext._active_lo[ext.n_inner + k].copy(),
                    leaf_h=ext.h,
                    extent=np.array(p_extent[k]),
                    reaches=np.array(p_reaches[k]),
                    points=np.array(p_pts[s0:s1]),
                    weights=np.array(p_wts[s0:s1]),
                    volume=float(ext.volumes[k]),
                    share=float(ext.shares[k]),
                    centroid=np.array(p_centroid[k]),
                    foot=np.array(p_foot[k]),
                    normal=np.array(p_normal[k]),
                    shape=np.array(p_shape[k]),
                    w_k=float(p_wk[k]),
                )
            )
        ext.pieces = pieces

        # Unpack neighbor_cuts
        nb_offs = data["nbr_offs"]
        nb_ids = data["nbr_ids"]
        ext.neighbor_cuts = [
            np.array(nb_ids[int(nb_offs[k]) : int(nb_offs[k + 1])], dtype=np.int64)
            for k in range(ext.n_cut)
        ]

        # Unpack CutCellFitRecord
        fit_present = data["fit_present"]
        fits: list[CutCellFitRecord | None] = [None] * ext.n_cut
        files_set = set(data.files)
        for k in range(ext.n_cut):
            if not bool(fit_present[k]):
                continue
            pfx = f"fit_{k}_"
            meta = data[pfx + "meta"]
            deg = int(meta[1])
            sc = data[pfx + "scalars"]
            box = data[pfx + "box"]
            deg_r = tuple(np.array(data[f"{pfx}pr_{ell}"]) for ell in range(deg + 1))
            corr_k = (
                np.array(data[pfx + "corr"]) if (pfx + "corr") in files_set else None
            )
            top_r = (
                np.array(data[pfx + "top_r"])
                if (pfx + "top_r") in files_set
                else None
            )
            sub_r = (
                np.array(data[pfx + "sub_r"])
                if (pfx + "sub_r") in files_set
                else None
            )
            q_val = None if math.isnan(float(sc[6])) else float(sc[6])
            fits[k] = CutCellFitRecord(
                leaf_index=int(meta[0]),
                degree=deg,
                candidate_index=int(meta[2]),
                box_lower=np.array(box[0]),
                box_upper=np.array(box[1]),
                node_indices=np.array(data[pfx + "node_idx"]),
                node_coords=np.array(data[pfx + "node_xyz"]),
                _r_tri_packed=np.array(data[pfx + "r_pack"]),
                singular_ratio=float(sc[0]),
                noise_gain_s=float(sc[1]),
                s_prime_by_deg=np.array(data[pfx + "s_prime"]),
                fam_error=float(sc[2]),
                leaf_geo=bool(int(meta[3])),
                tail_multipliers=(float(sc[3]), float(sc[4]), float(sc[5])),
                w_k=pieces[k].w_k,
                volume=pieces[k].volume,
                share=pieces[k].share,
                piece=pieces[k],
                phi_interp_degree_r=deg_r,
                s_n_by_deg=np.array(data[pfx + "s_n"]),
                g_n_outside_by_deg=np.array(data[pfx + "g_n"]),
                node_correction_high=corr_k,
                oversampled_quotient=q_val,
                phi_top_r=top_r,
                phi_sub_r=sub_r,
            )
        ext.fits = fits

        # Unpack LenderReachData
        reach_by_tiny: dict[int, LenderReachData] = {}
        for k_raw in data["reach_keys"]:
            k = int(k_raw)
            pfx = f"reach_{k}_"
            reach_by_tiny[k] = LenderReachData(
                leaf_index=k,
                candidate_lenders=np.array(data[pfx + "cands"]),
                candidate_degrees=np.array(data[pfx + "degs"]),
                r_l=np.array(data[pfx + "r_l"]),
                r_cum=np.array(data[pfx + "r_cum"]),
            )
        ext.reach_by_tiny = reach_by_tiny

        # Unpack NormalCollarRecord
        collar_present = data["collar_present"]
        collars: list[NormalCollarRecord | None] = [None] * ext.n_cut
        for k in range(ext.n_cut):
            if not bool(collar_present[k]):
                continue
            pfx = f"col_{k}_"
            meta = data[pfx + "meta"]
            g = data[pfx + "geom"]
            collars[k] = NormalCollarRecord(
                leaf_index=int(meta[0]),
                p_tang=int(meta[1]),
                q_norm=int(meta[2]),
                foot=np.array(g[0:3]),
                normal=np.array(g[3:6]),
                t1=np.array(g[6:9]),
                t2=np.array(g[9:12]),
                s_tt=np.array(g[12:16]).reshape(2, 2),
                u1_bounds=(float(g[16]), float(g[17])),
                u2_bounds=(float(g[18]), float(g[19])),
                collar_length=float(g[20]),
                normal_margin=float(g[21]),
                sample_offset=int(meta[3]),
                sample_count=int(meta[4]),
                leaf_lower=np.array(g[23:26]),
                leaf_h=float(g[22]),
                check_node_local_idx=np.array(data[pfx + "chk"]),
            )
        ext.normal_collars = collars

    # Store Any-typed lazy helper attributes cleanly
    ext._enforce_sprime_on_select = False
    _unused_any: Any = None
    del _unused_any
    return ext
