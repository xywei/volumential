# SPDX-License-Identifier: MIT
"""Tier-2 hybrid normal-collar extension and geometry-only disk cache."""

from __future__ import annotations

import hashlib
import math
import pathlib
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.chebyshev import chebvander

from volumential.fmm._cutcell_core.basis import _orthonormal_frame_from_normal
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
    from volumential.fmm.cutcell_local_fit.extension import LocalCutCellExtension


_CORNERS_UNIT = np.array(
    [[i, j, m] for i in (0.0, 1.0) for j in (0.0, 1.0) for m in (0.0, 1.0)],
    dtype=np.float64,
)
_CORNERS_UNIT.setflags(write=False)

_DIRECT_ARRAY_FIELDS = (
    "inner_grid_ids", "cut_grid_ids", "outside_grid_ids", "outside_donors",
    "_grid_to_active", "_active_ijk", "_active_lo", "active_inside",
    "filled_ijk", "filled_lo", "filled_h", "layer_donor_cut",
    "shares", "volumes", "tiny_indices",
    "_cut_sample_coords", "_cut_sample_offsets", "_cut_sample_starts",
    "_cut_sample_ends", "_hybrid_sample_coords", "_sample_normals",
)

_SCALAR_FIELDS: tuple[tuple[str, Any, Any, Any], ...] = (
    ("n_per_axis", np.int64, int, int),
    ("margin", np.int64, int, int),
    ("outside_layer_width", np.float64, float, float),
    ("lender_search_limit", np.float64, float, float),
    ("oversample_cut_cells", np.int8, int, lambda v: bool(int(v))),
    ("cut_cell_samples", np.int64, int, int),
    (
        "connected_sample_mode", np.int8, lambda v: int(v == "graph"),
        lambda v: "graph" if int(v) else "lattice",
    ),
    (
        "mode", np.int8, lambda v: int(v == "normal_hybrid"),
        lambda v: "normal_hybrid" if int(v) else "local_fit",
    ),
    (
        "tol", np.float64, lambda v: -1.0 if v is None else float(v),
        lambda v: None if float(v) < 0 else float(v),
    ),
    (
        "max_degree", np.int64, lambda v: -1 if v is None else int(v),
        lambda v: None if int(v) < 0 else int(v),
    ),
    ("allow_nodal_correction", np.int8, int, lambda v: bool(int(v))),
    ("body_scale", np.float64, float, float),
    ("sample_spacing", np.float64, float, float),
    ("n_source_samples", np.int64, int, int),
)


@dataclass(frozen=True)
class NormalCollarRecord:
    """Geometry-only curved tangent-normal Chebyshev collar for one cut leaf."""

    leaf_index: int
    p_tang: int
    q_norm: int
    foot: np.ndarray
    normal: np.ndarray
    t1: np.ndarray
    t2: np.ndarray
    s_tt: np.ndarray
    u1_bounds: tuple[float, float]
    u2_bounds: tuple[float, float]
    collar_length: float
    normal_margin: float
    sample_offset: int
    sample_count: int
    leaf_lower: np.ndarray
    leaf_h: float
    check_node_local_idx: np.ndarray


@lru_cache(maxsize=16)
def _cheb_lobatto_nodes_and_inv(n: int) -> tuple[np.ndarray, np.ndarray]:
    m = int(n)
    u = np.cos(math.pi * np.arange(m, dtype=np.float64) / float(m - 1))
    v_inv = np.linalg.inv(chebvander(u, m - 1))
    u.setflags(write=False)
    v_inv.setflags(write=False)
    return u, v_inv


def select_normal_collar_orders(tol: float | None) -> tuple[int, int, float]:
    """Select ``(p_tang, q_norm, collar_length_h)`` for normal-hybrid mode."""
    if tol is None:
        return 10, 14, 1.6
    t = float(tol)
    if t >= 1e-6:
        return 8, 10, 1.5
    return (10, 12, 1.55) if t >= 1e-9 else (10, 14, 1.6)


def compute_sample_normals(
    surface: ParametricSurface3D, sample_spacing: float
) -> np.ndarray:
    """Compute outward unit normals at all points of ``surface._sample_points``."""
    surface.ensure_samples(sample_spacing)
    assert surface._sample_charts is not None and surface._sample_params is not None
    jet = surface.eval_jet(
        surface._sample_charts,
        surface._sample_params[:, 0],
        surface._sample_params[:, 1],
    )
    return surface.eval_normals_and_area(jet)[0]


def fast_inside_indicator(
    surface: ParametricSurface3D, points: np.ndarray, *, sample_spacing: float,
    sample_normals: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate exact signed inside indicator via narrow-band Newton on Fourier."""
    pts = np.atleast_2d(np.asarray(points, float))
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)
    if surface.kind == "star":
        return surface.eval_inside_indicator(pts, sample_spacing=sample_spacing)
    surface.ensure_samples(sample_spacing)
    assert surface._sample_tree is not None and surface._sample_points is not None
    assert surface._sample_charts is not None and surface._sample_params is not None
    n_sp = len(surface._sample_points)
    nrm_s = (
        sample_normals
        if (sample_normals is not None and len(sample_normals) == n_sp)
        else compute_sample_normals(surface, sample_spacing)
    )
    dists_r, nn_r = surface._sample_tree.query(pts)
    dists, nn = np.asarray(dists_r, float), np.asarray(nn_r, np.int64)
    out = np.sum((surface._sample_points[nn] - pts) * nrm_s[nn], axis=1)
    if (band := np.abs(out) <= (2.2 * sample_spacing + 0.15 * dists)).any():
        bi = np.flatnonzero(band)
        b_nn = nn[bi]
        _, _, jet = surface._newton_batch(
            pts[bi], surface._sample_charts[b_nn],
            surface._sample_params[b_nn, 0], surface._sample_params[b_nn, 1],
            max_iter=12,
        )
        nrm_j = surface.eval_normals_and_area(jet)[0]
        out[bi] = np.sum((jet[:, 0, :] - pts[bi]) * nrm_j, axis=1)
    return out


def build_normal_collar_records(
    surface: ParametricSurface3D, pieces: list[CutPieceGeometry],
    cut_lo: np.ndarray, cut_inside: np.ndarray, leaf_h: float, *,
    sample_spacing: float, sample_normals: np.ndarray,
    lender_search_limit: float, tol: float | None = None,
) -> tuple[list[NormalCollarRecord | None], np.ndarray]:
    """Screen cut cells and build curved tangent-normal Chebyshev collars."""
    p_t, q_n, l_h_base = select_normal_collar_orders(tol)
    margin_n, pad_t = 0.02 * float(leaf_h), 0.05 * float(leaf_h)
    u_t, _ = _cheb_lobatto_nodes_and_inv(p_t)
    u_n, _ = _cheb_lobatto_nodes_and_inv(q_n)
    assert surface._sample_tree is not None and surface._sample_points is not None
    records: list[NormalCollarRecord | None] = [None] * len(pieces)
    screened: list[tuple[Any, ...]] = []
    for k, pc in enumerate(pieces):
        if (
            pc.volume <= 0.0 or pc.share < float(lender_search_limit)
            or int(cut_inside[k].sum()) < 16
            or float(np.linalg.norm(pc.shape, ord=2)) * leaf_h > 0.60
        ):
            continue
        p0, n0 = pc.foot, pc.normal
        s_ids = surface._sample_tree.query_ball_point(
            p0, 1.25 * leaf_h + 2.0 * sample_spacing
        )
        if not s_ids or float(np.min(sample_normals[s_ids] @ n0)) < 0.50:
            continue
        fr = _orthonormal_frame_from_normal(n0)
        t1, t2 = fr[:, 1].copy(), fr[:, 2].copy()
        rel_c = (cut_lo[k][None, :] + leaf_h * _CORNERS_UNIT) - p0[None, :]
        c1, c2 = rel_c @ t1, rel_c @ t2
        u1_b = (float(c1.min()) - pad_t, float(c1.max()) + pad_t)
        u2_b = (float(c2.min()) - pad_t, float(c2.max()) + pad_t)
        s_tt = np.array([
            [float(t1 @ pc.shape @ t1), float(t1 @ pc.shape @ t2)],
            [float(t2 @ pc.shape @ t1), float(t2 @ pc.shape @ t2)],
        ])
        uu1, uu2 = np.meshgrid(
            0.5 * sum(u1_b) + 0.5 * (u1_b[1] - u1_b[0]) * u_t,
            0.5 * sum(u2_b) + 0.5 * (u2_b[1] - u2_b[0]) * u_t, indexing="ij",
        )
        w_s = -0.5 * (
            s_tt[0, 0] * uu1 * uu1 + 2.0 * s_tt[0, 1] * uu1 * uu2
            + s_tt[1, 1] * uu2 * uu2
        )
        base_s = (
            p0[None, None, :] + uu1[:, :, None] * t1
            + uu2[:, :, None] * t2 + w_s[:, :, None] * n0
        )
        in_i = np.flatnonzero(cut_inside[k])
        pick = np.unique(
            np.linspace(0, len(in_i) - 1, min(16, len(in_i))).astype(np.int64)
        )
        screened.append((k, p0, n0, t1, t2, s_tt, u1_b, u2_b, base_s, in_i[pick]))
    if not screened:
        return records, np.zeros((0, 3), dtype=np.float64)
    pts_per, remaining, accepted = p_t * p_t * q_n, list(screened), {}
    for sc in (1.0, 0.78, 0.62):
        if not remaining:
            break
        col_len = sc * l_h_base * float(leaf_h)
        s_n = 0.5 * col_len * (1.0 - u_n) + margin_n
        grids = [
            (it[8][:, :, None, :] - s_n[None, None, :, None] * it[2]).reshape(-1, 3)
            for it in remaining
        ]
        ind_g = fast_inside_indicator(
            surface, np.concatenate(grids), sample_spacing=sample_spacing,
            sample_normals=sample_normals,
        ).reshape(len(remaining), pts_per)
        ok = np.all(ind_g > 1e-5 * leaf_h, axis=1)
        nxt = []
        for idx_c, it in enumerate(remaining):
            if not bool(ok[idx_c]):
                nxt.append(it)
            else:
                k, p0, n0, t1, t2, s_tt, u1_b, u2_b, _, chk = it
                rec = NormalCollarRecord(
                    k, p_t, q_n, p0.copy(), n0.copy(), t1.copy(), t2.copy(), s_tt,
                    u1_b, u2_b, col_len, margin_n, 0, pts_per,
                    cut_lo[k].copy(), float(leaf_h), chk,
                )
                accepted[k] = (rec, grids[idx_c])
        remaining = nxt
    if not accepted:
        return records, np.zeros((0, 3), dtype=np.float64)
    chunks, off = [], 0
    for k in sorted(accepted):
        rec_t, gpts = accepted[k]
        records[k] = replace(rec_t, sample_offset=off)
        chunks.append(gpts)
        off += pts_per
    return records, np.concatenate(chunks, axis=0)


def _eval_collar_points(
    rec: NormalCollarRecord, coeffs: np.ndarray, points: np.ndarray, *,
    q_eff: int, taper_outside_width: float | None = None,
) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(points, float))
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)
    rel = pts - rec.foot[None, :]
    o1, o2, ow, s_tt = rel @ rec.t1, rel @ rec.t2, rel @ rec.normal, rec.s_tt
    s_v = -0.5 * (
        s_tt[0, 0] * o1 * o1 + 2.0 * s_tt[0, 1] * o1 * o2 + s_tt[1, 1] * o2 * o2
    ) - ow
    xi1 = (2.0 * o1 - sum(rec.u1_bounds)) / (rec.u1_bounds[1] - rec.u1_bounds[0])
    xi2 = (2.0 * o2 - sum(rec.u2_bounds)) / (rec.u2_bounds[1] - rec.u2_bounds[0])
    if taper_outside_width is not None:
        xi1_e, xi2_e = np.clip(xi1, -1.2, 1.2), np.clip(xi2, -1.2, 1.2)
        s_e = np.maximum(s_v, -1.05 * rec.leaf_h)
    else:
        xi1_e, xi2_e, s_e = xi1, xi2, s_v
    xin_e = 1.0 - 2.0 * (s_e - rec.normal_margin) / rec.collar_length
    tmp = np.einsum(
        "mi,ijk->mjk", chebvander(xi1_e, rec.p_tang - 1), coeffs[:, :, :q_eff]
    )
    tmp2 = np.einsum("mj,mjk->mk", chebvander(xi2_e, rec.p_tang - 1), tmp)
    vals = np.einsum("mk,mk->m", chebvander(xin_e, q_eff - 1), tmp2)
    if taper_outside_width is None:
        return vals
    t_over = np.maximum(np.maximum(np.abs(xi1), np.abs(xi2)) - 1.15, 0.0)
    t_b = (-s_v - 0.95 * rec.leaf_h) / max(
        (taper_outside_width - 0.45) * rec.leaf_h, 1e-30
    )
    bump = np.exp(-2.0 * t_b * t_b / np.maximum(1.0 - t_b * t_b, 1e-30))
    win = np.where(t_b >= 1.0, 0.0, np.where(t_b <= 0.0, 1.0, bump))
    return vals * win * np.exp(-1.5 * t_over * t_over)


def evaluate_normal_hybrid_leaves(
    collar_records: list[NormalCollarRecord | None], f_collar_flat: np.ndarray,
    cut_lo: np.ndarray, cut_inside: np.ndarray, f_cut_interior: np.ndarray | None,
    outside_lo: np.ndarray, outside_donors: np.ndarray, leaf_h: float, *,
    outside_layer_width: float, tol: float | None = None,
) -> tuple[
    dict[int, np.ndarray], dict[int, np.ndarray],
    dict[int, int], dict[int, float], list[int],
]:
    """Extend sources on all normal-hybrid cut leaves and outside children."""
    active_recs = [r for r in collar_records if r is not None]
    if not active_recs:
        return {}, {}, {}, {}, []
    p_t, q_n = active_recs[0].p_tang, active_recs[0].q_norm
    _, vt_inv = _cheb_lobatto_nodes_and_inv(p_t)
    _, vn_inv = _cheb_lobatto_nodes_and_inv(q_n)
    f_arr = f_collar_flat.reshape(len(active_recs), p_t, p_t, q_n)
    c_1 = np.einsum("ia,nabc->nibc", vt_inv, f_arr)
    c_2 = np.einsum("jb,nibc->nijc", vt_inv, c_1)
    coeffs_all = np.einsum("kc,nijc->nijk", vn_inv, c_2)
    f_sc = max(float(np.max(np.abs(f_collar_flat))), 1e-30)
    res_tol = max(10.0 * float(tol), 1e-5) if tol is not None else 5e-5
    r_eq = ((3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)) * float(leaf_h)
    w_box = math.sqrt(r_eq / (4.0 * math.pi)) * (float(leaf_h) ** 1.5)
    dof_sc = math.sqrt(max(float((p_t - 1) ** 2 * (q_n - 1)), 1.0) / 3.375)
    cut_d, out_d, used_degs, eta_by, failed, c_by = {}, {}, {}, {}, [], {}
    for idx_r, rec in enumerate(active_recs):
        k, c_k = rec.leaf_index, coeffs_all[idx_r]
        tb = c_k[max(p_t - 2, 1) :, max(p_t - 2, 1) :, max(q_n - 2, 1) :]
        sig_est = float(np.sqrt(np.mean(tb * tb)))
        sig_pt = sig_est * dof_sc
        if sig_pt > 0.05 * f_sc:
            failed.append(k)
            continue
        n_en = np.sqrt(np.mean(c_k * c_k, axis=(0, 1)))
        noisy = (
            sig_pt > 5e-6 * f_sc and q_n >= 4
            and float(n_en[-1]) > 0.30 * float(n_en[-3])
        )
        q_eff = (
            next(
                (qc for qc in range(min(q_n, 8), 3, -1)
                 if float(n_en[qc - 1]) > 3.0 * sig_est),
                4,
            )
            if noisy else q_n
        )
        nodes_k, in_m = cut_lo[k][None, :] + leaf_h * _BOX_NODES, cut_inside[k]
        if f_cut_interior is not None and len(rec.check_node_local_idx):
            chk_v = _eval_collar_points(
                rec, c_k, nodes_k[rec.check_node_local_idx], q_eff=q_eff
            )
            diff_c = np.abs(chk_v - f_cut_interior[k, rec.check_node_local_idx])
            chk_rel = float(np.max(diff_c)) / f_sc
            lim_c = max(res_tol, 10.0 * sig_pt / f_sc) if noisy else res_tol
            if chk_rel > lim_c:
                failed.append(k)
                continue
        vals = np.empty(_NODES_PER_BOX, dtype=np.float64)
        if f_cut_interior is not None:
            vals[in_m] = f_cut_interior[k, in_m]
        elif in_m.any():
            vals[in_m] = _eval_collar_points(rec, c_k, nodes_k[in_m], q_eff=q_eff)
        if (~in_m).any():
            vals[~in_m] = _eval_collar_points(rec, c_k, nodes_k[~in_m], q_eff=q_eff)
        t_nrm = float(np.linalg.norm(c_k[-1])) + float(np.linalg.norm(c_k[:, -1]))
        eta_by[k] = w_box * max(
            t_nrm, float(np.linalg.norm(c_k[:, :, q_eff - 1])), sig_est
        )
        cut_d[k], used_degs[k], c_by[k] = vals, q_eff - 1, (rec, c_k, q_eff)
    for out_idx, don in enumerate(outside_donors):
        if (entry := c_by.get(int(don))) is not None:
            o_pts = outside_lo[out_idx][None, :] + leaf_h * _BOX_NODES
            out_d[out_idx] = _eval_collar_points(
                entry[0], entry[1], o_pts, q_eff=entry[2],
                taper_outside_width=outside_layer_width,
            )
    return cut_d, out_d, used_degs, eta_by, failed


def _legacy_v1_surface_fingerprint(surface: ParametricSurface3D) -> str:
    h = hashlib.sha256(surface.kind.encode("utf-8"))
    for arr, dt in (
        (surface.center, np.float64), (surface.linear_map, np.float64),
        (surface.exponents, np.int64), (surface.coefficients, np.float64),
        (surface.fourier_coeffs, np.float64),
    ):
        h.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
    h.update(np.float64(surface.orientation_sign).tobytes())
    return h.hexdigest()


def surface_fingerprint(surface: ParametricSurface3D) -> str:
    """Return a deterministic SHA-256 fingerprint of *surface*'s geometry."""
    return surface.geometry_fingerprint()


def save_extension_geometry(
    ext: LocalCutCellExtension, path: str | pathlib.Path, *,
    compressed: bool = False,
) -> pathlib.Path:
    """Serialize all geometry-only state of *ext* to a pickle-free ``.npz``."""
    dst = pathlib.Path(path)
    dst = dst if dst.suffix == ".npz" else dst.with_suffix(".npz")
    dst.parent.mkdir(parents=True, exist_ok=True)
    p_offs = np.concatenate([[0], np.cumsum([len(pc.points) for pc in ext.pieces])])
    nb_offs = np.concatenate([[0], np.cumsum([len(nb) for nb in ext.neighbor_cuts])])
    payload: dict[str, np.ndarray] = {
        "format_version": np.array([1], np.int64),
        "surface_fp": np.array(
            list(surface_fingerprint(ext.surface).encode("ascii")), np.uint8
        ),
        **{
            nm: np.array([enc(getattr(ext, nm))], dt)
            for nm, dt, enc, _ in _SCALAR_FIELDS
        },
        **{nm: getattr(ext, nm) for nm in _DIRECT_ARRAY_FIELDS},
        "piece_pts_offs": p_offs,
        "piece_pts": (
            np.concatenate([p.points for p in ext.pieces if len(p.points)], 0)
            if p_offs[-1] else np.zeros((0, 3))
        ),
        "piece_wts": (
            np.concatenate([p.weights for p in ext.pieces if len(p.points)], 0)
            if p_offs[-1] else np.zeros(0)
        ),
        "piece_wk": np.array([p.w_k for p in ext.pieces], float),
        "nbr_offs": nb_offs,
        "nbr_ids": (
            np.concatenate([nb for nb in ext.neighbor_cuts if len(nb)])
            if nb_offs[-1] else np.zeros(0, np.int64)
        ),
        "fit_present": np.array([f is not None for f in ext.fits], np.bool_),
        "collar_present": np.array(
            [r is not None for r in ext.normal_collars], np.bool_
        ),
        "reach_keys": np.array(sorted(ext.reach_by_tiny), np.int64),
    }
    for key, attr, dt, sh in (
        ("piece_extent", "extent", float, (3, 2)),
        ("piece_reaches", "reaches", np.bool_, (3, 2)),
        ("piece_centroid", "centroid", float, (3,)),
        ("piece_foot", "foot", float, (3,)),
        ("piece_normal", "normal", float, (3,)),
        ("piece_shape", "shape", float, (3, 3)),
    ):
        payload[key] = np.array(
            [getattr(p, attr) for p in ext.pieces], dt
        ).reshape(ext.n_cut, *sh)
    for k, rec in enumerate(ext.fits):
        if rec is None:
            continue
        pfx = f"fit_{k}_"
        oq = math.nan if rec.oversampled_quotient is None else float(
            rec.oversampled_quotient
        )
        opt_f = (
            ("corr", rec.node_correction_high), ("top_r", rec.phi_top_r),
            ("sub_r", rec.phi_sub_r),
        )
        payload.update({
            pfx + "meta": np.array(
                [rec.leaf_index, rec.degree, rec.candidate_index, int(rec.leaf_geo)],
                np.int64,
            ),
            pfx + "scalars": np.array([
                rec.singular_ratio, rec.noise_gain_s, rec.fam_error,
                *rec.tail_multipliers, oq,
            ]),
            pfx + "box": np.stack([rec.box_lower, rec.box_upper]),
            pfx + "node_idx": rec.node_indices, pfx + "node_xyz": rec.node_coords,
            pfx + "r_pack": rec._r_tri_packed, pfx + "s_prime": rec.s_prime_by_deg,
            pfx + "s_n": rec.s_n_by_deg, pfx + "g_n": rec.g_n_outside_by_deg,
            **{f"{pfx}pr_{e}": rb for e, rb in enumerate(rec.phi_interp_degree_r)},
            **{pfx + s: v for s, v in opt_f if v is not None},
        })
    for k in payload["reach_keys"]:
        rd, pfx = ext.reach_by_tiny[int(k)], f"reach_{int(k)}_"
        payload[pfx + "cands"], payload[pfx + "degs"] = (
            rd.candidate_lenders, rd.candidate_degrees
        )
        payload[pfx + "r_l"], payload[pfx + "r_cum"] = rd.r_l, rd.r_cum
    for k, cr in enumerate(ext.normal_collars):
        if cr is None:
            continue
        pfx = f"col_{k}_"
        payload[pfx + "meta"] = np.array(
            [cr.leaf_index, cr.p_tang, cr.q_norm, cr.sample_offset, cr.sample_count],
            np.int64,
        )
        sc_a = np.array([
            *cr.u1_bounds, *cr.u2_bounds, cr.collar_length,
            cr.normal_margin, cr.leaf_h,
        ])
        payload[pfx + "geom"] = np.concatenate(
            [cr.foot, cr.normal, cr.t1, cr.t2, cr.s_tt.ravel(), sc_a, cr.leaf_lower]
        )
        payload[pfx + "chk"] = cr.check_node_local_idx
    (np.savez_compressed if compressed else np.savez)(str(dst), **dict(payload))
    return dst


def load_extension_geometry(
    path: str | pathlib.Path, surface: ParametricSurface3D, *, workers: int = 1
) -> LocalCutCellExtension:
    """Reload a geometry-only :class:`LocalCutCellExtension`."""
    from volumential.fmm.cutcell_local_fit.extension import (
        LenderReachData,
        LocalCutCellExtension,
    )

    src = pathlib.Path(path)
    src = src if (src.exists() or src.suffix == ".npz") else src.with_suffix(".npz")
    with np.load(str(src), allow_pickle=False) as d:
        stored_fp = bytes(d["surface_fp"].tolist()).decode("ascii")
        valid_fps = {surface_fingerprint(surface)}
        if (int(d["format_version"][0]) if "format_version" in d else 1) == 1:
            valid_fps.add(_legacy_v1_surface_fingerprint(surface))
        if stored_fp not in valid_fps:
            raise ValueError(
                "Cached extension geometry does not match the provided surface"
            )
        ext = object.__new__(LocalCutCellExtension)
        ext.surface, ext._workers = surface, max(1, int(workers))
        for nm, _, _, dec in _SCALAR_FIELDS:
            setattr(ext, nm, dec(d[nm][0]))
        ext.h, ext.origin = 2.0 / float(ext.n_per_axis), np.array([-1.0, -1.0, -1.0])
        ext._grid_n = ext.n_per_axis + 2 * ext.margin
        ext.surface.ensure_samples(ext.sample_spacing)
        for nm in _DIRECT_ARRAY_FIELDS:
            setattr(ext, nm, np.array(d[nm]))
        ext.n_inner = len(ext.inner_grid_ids)
        ext.n_cut = len(ext.cut_grid_ids)
        ext.n_outside = len(ext.outside_grid_ids)
        ext.n_filled = ext.n_inner + ext.n_cut + ext.n_outside
        po, pp, pw = d["piece_pts_offs"], d["piece_pts"], d["piece_wts"]
        ext.pieces = [
            CutPieceGeometry(
                ext._active_lo[ext.n_inner + k].copy(), ext.h,
                np.array(d["piece_extent"][k]), np.array(d["piece_reaches"][k]),
                np.array(pp[int(po[k]) : int(po[k + 1])]),
                np.array(pw[int(po[k]) : int(po[k + 1])]),
                float(ext.volumes[k]), float(ext.shares[k]),
                np.array(d["piece_centroid"][k]), np.array(d["piece_foot"][k]),
                np.array(d["piece_normal"][k]), np.array(d["piece_shape"][k]),
                float(d["piece_wk"][k]),
            )
            for k in range(ext.n_cut)
        ]
        no, ni = d["nbr_offs"], d["nbr_ids"]
        ext.neighbor_cuts = [
            np.array(ni[int(no[k]) : int(no[k + 1])], np.int64)
            for k in range(ext.n_cut)
        ]
        fset = set(d.files)
        ext.fits = [None] * ext.n_cut
        for k in (int(kr) for kr in np.flatnonzero(d["fit_present"])):
            pfx = f"fit_{k}_"
            meta, sc, box = d[pfx + "meta"], d[pfx + "scalars"], d[pfx + "box"]
            deg = int(meta[1])
            ext.fits[k] = CutCellFitRecord(
                int(meta[0]), deg, int(meta[2]),
                np.array(box[0]), np.array(box[1]),
                np.array(d[pfx + "node_idx"]), np.array(d[pfx + "node_xyz"]),
                np.array(d[pfx + "r_pack"]), float(sc[0]), float(sc[1]),
                np.array(d[pfx + "s_prime"]), float(sc[2]), bool(int(meta[3])),
                (float(sc[3]), float(sc[4]), float(sc[5])),
                ext.pieces[k].w_k, ext.pieces[k].volume, ext.pieces[k].share,
                ext.pieces[k],
                tuple(np.array(d[f"{pfx}pr_{e}"]) for e in range(deg + 1)),
                np.array(d[pfx + "s_n"]), np.array(d[pfx + "g_n"]),
                np.array(d[pfx + "corr"]) if (pfx + "corr") in fset else None,
                None if math.isnan(float(sc[6])) else float(sc[6]),
                np.array(d[pfx + "top_r"]) if (pfx + "top_r") in fset else None,
                np.array(d[pfx + "sub_r"]) if (pfx + "sub_r") in fset else None,
            )
        ext.reach_by_tiny = {
            int(kr): LenderReachData(
                int(kr), np.array(d[f"reach_{int(kr)}_cands"]),
                np.array(d[f"reach_{int(kr)}_degs"]),
                np.array(d[f"reach_{int(kr)}_r_l"]),
                np.array(d[f"reach_{int(kr)}_r_cum"]),
            )
            for kr in d["reach_keys"]
        }
        ext.normal_collars = [None] * ext.n_cut
        for k in (int(kr) for kr in np.flatnonzero(d["collar_present"])):
            pfx = f"col_{k}_"
            meta, g = d[pfx + "meta"], d[pfx + "geom"]
            ext.normal_collars[k] = NormalCollarRecord(
                int(meta[0]), int(meta[1]), int(meta[2]),
                np.array(g[0:3]), np.array(g[3:6]), np.array(g[6:9]),
                np.array(g[9:12]), np.array(g[12:16]).reshape(2, 2),
                (float(g[16]), float(g[17])), (float(g[18]), float(g[19])),
                float(g[20]), float(g[21]), int(meta[3]), int(meta[4]),
                np.array(g[23:26]), float(g[22]), np.array(d[pfx + "chk"]),
            )
    ext._enforce_sprime_on_select = False
    return ext
