# SPDX-License-Identifier: MIT
"""Tier-2 hybrid normal-collar extension and geometry-only disk cache."""

from __future__ import annotations

import hashlib
import math
import pathlib
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np
from numpy import int64 as _i64, ndarray as _a
from numpy.polynomial.chebyshev import chebvander

from .basis import _orthonormal_frame_from_normal
from .cut_sampling import CutPieceGeometry
from .geometry import ParametricSurface3D
from volumential.mesh import _uniform_boxes as _ub


_CORNERS_UNIT = np.array(
    [[i, j, m] for i in (0.0, 1.0) for j in (0.0, 1.0) for m in (0.0, 1.0)]
)
_CORNERS_UNIT.setflags(write=False)
_DIRECT_FIELDS = (
    "inner_grid_ids", "cut_grid_ids", "outside_grid_ids", "outside_donors",
    "_grid_to_active", "_active_ijk", "_active_lo", "active_inside",
    "filled_ijk", "filled_lo", "filled_h", "layer_donor_cut", "shares",
    "volumes", "tiny_indices", "_cut_sample_coords", "_cut_sample_offsets",
    "_cut_sample_starts", "_cut_sample_ends", "_hybrid_sample_coords",
    "_sample_normals",
)
_CODECS: dict[str, tuple[Any, Any, Any]] = {
    "i": (_i64, int, int), "f": (np.float64, float, float),
    "b": (np.int8, int, lambda v: bool(int(v))),
    "of": (np.float64, lambda v: -1.0 if v is None else float(v),
           lambda v: None if float(v) < 0 else float(v)),
    "oi": (_i64, lambda v: -1 if v is None else int(v),
           lambda v: None if int(v) < 0 else int(v)),
    "sm": (np.int8, lambda v: int(v == "normal_hybrid"),
           lambda v: "normal_hybrid" if int(v) else "local_fit"),
    "sc": (np.int8, lambda v: int(v == "graph"),
           lambda v: "graph" if int(v) else "lattice"),
}
_SCALAR_SPEC = (
    ("n_per_axis", "i"), ("margin", "i"), ("outside_layer_width", "f"),
    ("lender_search_limit", "f"), ("oversample_cut_cells", "b"),
    ("cut_cell_samples", "i"), ("connected_sample_mode", "sc"), ("mode", "sm"),
    ("tol", "of"), ("max_degree", "oi"), ("allow_nodal_correction", "b"),
    ("body_scale", "f"), ("sample_spacing", "f"), ("n_source_samples", "i"),
)
_PIECE_SPECS = (
    ("piece_extent", "extent", float, (3, 2)),
    ("piece_reaches", "reaches", np.bool_, (3, 2)),
    ("piece_centroid", "centroid", float, (3,)), ("piece_foot", "foot", float, (3,)),
    ("piece_normal", "normal", float, (3,)), ("piece_shape", "shape", float, (3, 3)),
)
_FIT_ARRS = (
    ("node_idx", "node_indices"), ("node_xyz", "node_coords"),
    ("r_pack", "_r_tri_packed"), ("s_prime", "s_prime_by_deg"),
    ("s_n", "s_n_by_deg"), ("g_n", "g_n_outside_by_deg"),
)
_FIT_OPTS = (
    ("corr", "node_correction_high"), ("top_r", "phi_top_r"), ("sub_r", "phi_sub_r"),
)

@dataclass(frozen=True)
class NormalCollarRecord:
    """Geometry-only curved tangent-normal Chebyshev collar for one cut leaf."""

    leaf_index: int
    p_tang: int
    q_norm: int
    foot: _a
    normal: _a
    t1: _a
    t2: _a
    s_tt: _a
    u1_bounds: tuple[float, float]
    u2_bounds: tuple[float, float]
    collar_length: float
    normal_margin: float
    sample_offset: int
    sample_count: int
    leaf_lower: _a
    leaf_h: float
    check_node_local_idx: _a

@lru_cache(maxsize=16)
def _cheb_lobatto(n: int) -> tuple[_a, _a]:
    u = np.cos(math.pi * np.arange(int(n), dtype=float) / float(int(n) - 1))
    vi = np.linalg.inv(chebvander(u, int(n) - 1))
    u.setflags(write=False)
    vi.setflags(write=False)
    return u, vi

def _qsurf(s: _a, a: _a, b: _a) -> _a:
    return -0.5 * (s[0, 0] * a * a + 2.0 * s[0, 1] * a * b + s[1, 1] * b * b)

def select_normal_collar_orders(tol: float | None) -> tuple[int, int, float]:
    """Select ``(p_tang, q_norm, collar_length_h)`` for normal-hybrid mode."""
    if tol is None or float(tol) < 1e-9:
        return 10, 14, 1.6
    return (8, 10, 1.5) if float(tol) >= 1e-6 else (10, 12, 1.55)

def compute_sample_normals(
    surface: ParametricSurface3D, sample_spacing: float,
) -> _a:
    """Compute outward unit normals at all points of ``surface._sample_points``."""
    surface.ensure_samples(sample_spacing)
    sc, sp = surface._sample_charts, surface._sample_params
    assert sc is not None and sp is not None
    return surface.eval_normals_and_area(surface.eval_jet(sc, sp[:, 0], sp[:, 1]))[0]

def fast_inside_indicator(
    surface: ParametricSurface3D, points: _a, *, sample_spacing: float,
    sample_normals: _a | None = None,
) -> _a:
    """Evaluate exact signed inside indicator via narrow-band Newton on Fourier."""
    pts = np.atleast_2d(np.asarray(points, float))
    if len(pts) == 0:
        return np.zeros(0)
    if surface.kind == "star":
        return surface.eval_inside_indicator(pts, sample_spacing=sample_spacing)
    surface.ensure_samples(sample_spacing)
    st, sp_a = surface._sample_tree, surface._sample_points
    sc_a, suv = surface._sample_charts, surface._sample_params
    assert st is not None and sp_a is not None
    assert sc_a is not None and suv is not None
    nrm_s = (
        sample_normals
        if sample_normals is not None and len(sample_normals) == len(sp_a)
        else compute_sample_normals(surface, sample_spacing)
    )
    dr, nr = st.query(pts)
    dists, nn = np.asarray(dr, float), np.asarray(nr, _i64)
    out = np.sum((sp_a[nn] - pts) * nrm_s[nn], 1)
    if (band := np.abs(out) <= (2.2 * sample_spacing + 0.15 * dists)).any():
        bi, bnn = np.flatnonzero(band), nn[band]
        _, _, jet = surface._newton_batch(
            pts[bi], sc_a[bnn], suv[bnn, 0], suv[bnn, 1], max_iter=12
        )
        out[bi] = np.sum(
            (jet[:, 0] - pts[bi]) * surface.eval_normals_and_area(jet)[0], 1
        )
    return out

def build_normal_collar_records(
    surface: ParametricSurface3D, pieces: list[CutPieceGeometry],
    cut_lo: _a, cut_inside: _a, leaf_h: float, *, sample_spacing: float,
    sample_normals: _a, lender_search_limit: float, tol: float | None = None,
) -> tuple[list[NormalCollarRecord | None], _a]:
    """Screen cut cells and build curved tangent-normal Chebyshev collars."""
    p_t, q_n, l_h_base = select_normal_collar_orders(tol)
    lh, pts_per = float(leaf_h), p_t * p_t * q_n
    ss, sn, margin_n, pad_t = sample_spacing, sample_normals, 0.02 * lh, 0.05 * lh
    u_t, u_n = _cheb_lobatto(p_t)[0], _cheb_lobatto(q_n)[0]
    st, sp_a = surface._sample_tree, surface._sample_points
    assert st is not None and sp_a is not None
    records: list[NormalCollarRecord | None] = [None] * len(pieces)
    screened: list[tuple[NormalCollarRecord, _a]] = []
    for k, pc in enumerate(pieces):
        if (
            pc.volume <= 0 or pc.share < float(lender_search_limit)
            or int(cut_inside[k].sum()) < 16
            or float(np.linalg.norm(pc.shape, 2)) * lh > 0.60
        ):
            continue
        p0, n0 = pc.foot, pc.normal
        s_ids = st.query_ball_point(p0, 1.25 * lh + 2.0 * ss)
        if not s_ids or float(np.min(sn[s_ids] @ n0)) < 0.50:
            continue
        fr = _orthonormal_frame_from_normal(n0)
        t1, t2 = fr[:, 1].copy(), fr[:, 2].copy()
        rc = (cut_lo[k][None] + lh * _CORNERS_UNIT) - p0[None]
        c1, c2 = rc @ t1, rc @ t2
        u1_b = (float(c1.min()) - pad_t, float(c1.max()) + pad_t)
        u2_b = (float(c2.min()) - pad_t, float(c2.max()) + pad_t)
        tt = np.stack([t1, t2], 0)
        s_tt = tt @ pc.shape @ tt.T
        uu1, uu2 = np.meshgrid(
            0.5 * sum(u1_b) + 0.5 * (u1_b[1] - u1_b[0]) * u_t,
            0.5 * sum(u2_b) + 0.5 * (u2_b[1] - u2_b[0]) * u_t, indexing="ij",
        )
        base_s = (
            p0[None, None] + uu1[:, :, None] * t1 + uu2[:, :, None] * t2
            + _qsurf(s_tt, uu1, uu2)[:, :, None] * n0
        )
        in_i = np.flatnonzero(cut_inside[k])
        pk = np.unique(
            np.linspace(0, len(in_i) - 1, min(16, len(in_i))).astype(_i64)
        )
        screened.append((NormalCollarRecord(
            k, p_t, q_n, p0.copy(), n0.copy(), t1, t2, s_tt, u1_b, u2_b, 0.0,
            margin_n, 0, pts_per, cut_lo[k].copy(), lh, in_i[pk],
        ), base_s))
    if not screened:
        return records, np.zeros((0, 3))
    rem, acc = list(screened), {}
    for sc in (1.0, 0.78, 0.62):
        if not rem:
            break
        col_len = sc * l_h_base * lh
        s_n = 0.5 * col_len * (1.0 - u_n) + margin_n
        grids = [
            (bs[:, :, None] - s_n[None, None, :, None] * rt.normal).reshape(-1, 3)
            for rt, bs in rem
        ]
        ok = np.all(fast_inside_indicator(
            surface, np.concatenate(grids), sample_spacing=ss, sample_normals=sn,
        ).reshape(len(rem), pts_per) > 1e-5 * lh, 1)
        nxt = []
        for ic, (rt, bs) in enumerate(rem):
            if bool(ok[ic]):
                acc[rt.leaf_index] = (replace(rt, collar_length=col_len), grids[ic])
            else:
                nxt.append((rt, bs))
        rem = nxt
    if not acc:
        return records, np.zeros((0, 3))
    chunks, off = [], 0
    for k in sorted(acc):
        records[k] = replace(acc[k][0], sample_offset=off)
        chunks.append(acc[k][1])
        off += pts_per
    return records, np.concatenate(chunks, 0)

def _eval_collar_points(
    rec: NormalCollarRecord, coeffs: _a, points: _a, *, q_eff: int,
    taper_outside_width: float | None = None,
) -> _a:
    pts = np.atleast_2d(np.asarray(points, float))
    if len(pts) == 0:
        return np.zeros(0)
    rel = pts - rec.foot[None]
    o1, o2, ow = rel @ rec.t1, rel @ rec.t2, rel @ rec.normal
    s_v = _qsurf(rec.s_tt, o1, o2) - ow
    xi1 = (2.0 * o1 - sum(rec.u1_bounds)) / (rec.u1_bounds[1] - rec.u1_bounds[0])
    xi2 = (2.0 * o2 - sum(rec.u2_bounds)) / (rec.u2_bounds[1] - rec.u2_bounds[0])
    if taper_outside_width is not None:
        xi1_e, xi2_e = np.clip(xi1, -1.2, 1.2), np.clip(xi2, -1.2, 1.2)
        s_e = np.maximum(s_v, -1.05 * rec.leaf_h)
    else:
        xi1_e, xi2_e, s_e = xi1, xi2, s_v
    xin = 1.0 - 2.0 * (s_e - rec.normal_margin) / rec.collar_length
    v1 = chebvander(xi1_e, rec.p_tang - 1)
    tmp = np.einsum("mi,ijk->mjk", v1, coeffs[:, :, :q_eff])
    t2 = np.einsum("mj,mjk->mk", chebvander(xi2_e, rec.p_tang - 1), tmp)
    vals = np.einsum("mk,mk->m", chebvander(xin, q_eff - 1), t2)
    if taper_outside_width is None:
        return vals
    t_over = np.maximum(np.maximum(np.abs(xi1), np.abs(xi2)) - 1.15, 0.0)
    den = max((taper_outside_width - 0.45) * rec.leaf_h, 1e-30)
    t_b = (-s_v - 0.95 * rec.leaf_h) / den
    bump = np.exp(-2.0 * t_b * t_b / np.maximum(1.0 - t_b * t_b, 1e-30))
    win = np.where(t_b >= 1.0, 0.0, np.where(t_b <= 0.0, 1.0, bump))
    return vals * win * np.exp(-1.5 * t_over * t_over)

def evaluate_normal_hybrid_leaves(
    collar_records: list[NormalCollarRecord | None], f_collar_flat: _a, cut_lo: _a,
    cut_inside: _a, f_cut_interior: _a | None, outside_lo: _a, outside_donors: _a,
    leaf_h: float, *, outside_layer_width: float, tol: float | None = None,
) -> tuple[
    dict[int, _a], dict[int, _a], dict[int, int], dict[int, float], list[int],
]:
    """Extend sources on all normal-hybrid cut leaves and outside children."""
    recs = [r for r in collar_records if r is not None]
    if not recs:
        return {}, {}, {}, {}, []
    p_t, q_n = recs[0].p_tang, recs[0].q_norm
    vt, vn = _cheb_lobatto(p_t)[1], _cheb_lobatto(q_n)[1]
    f4 = f_collar_flat.reshape(len(recs), p_t, p_t, q_n)
    c_all = np.einsum(
        "kc,nijc->nijk", vn,
        np.einsum("jb,nibc->nijc", vt, np.einsum("ia,nabc->nibc", vt, f4)),
    )
    f_sc = max(float(np.max(np.abs(f_collar_flat))), 1e-30)
    res_tol = max(10.0 * float(tol), 1e-5) if tol is not None else 5e-5
    r_eq = ((3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)) * float(leaf_h)
    w_box = math.sqrt(r_eq / (4.0 * math.pi)) * (float(leaf_h) ** 1.5)
    dof_sc = math.sqrt(max(float((p_t - 1) ** 2 * (q_n - 1)), 1.0) / 3.375)
    cut_d, out_d, degs, etas, failed, c_by = {}, {}, {}, {}, [], {}
    for ir, rec in enumerate(recs):
        k, ck = rec.leaf_index, c_all[ir]
        tb = ck[max(p_t - 2, 1) :, max(p_t - 2, 1) :, max(q_n - 2, 1) :]
        sig = float(np.sqrt(np.mean(tb * tb)))
        sig_pt = sig * dof_sc
        if sig_pt > 0.05 * f_sc:
            failed.append(k)
            continue
        n_en = np.sqrt(np.mean(ck * ck, axis=(0, 1)))
        noisy = (
            sig_pt > 5e-6 * f_sc and q_n >= 4
            and float(n_en[-1]) > 0.30 * float(n_en[-3])
        )
        q_eff = (
            next((q for q in range(min(q_n, 8), 3, -1)
                  if float(n_en[q - 1]) > 3.0 * sig), 4)
            if noisy else q_n
        )
        nds, in_m = cut_lo[k][None] + leaf_h * _ub.BOX_NODES, cut_inside[k]
        if f_cut_interior is not None and len(ci := rec.check_node_local_idx):
            cv = _eval_collar_points(rec, ck, nds[ci], q_eff=q_eff)
            rel = float(np.max(np.abs(cv - f_cut_interior[k, ci]))) / f_sc
            if rel > (max(res_tol, 10.0 * sig_pt / f_sc) if noisy else res_tol):
                failed.append(k)
                continue
        vals = np.empty(_ub.NODES_PER_BOX)
        if f_cut_interior is not None:
            vals[in_m] = f_cut_interior[k, in_m]
        elif in_m.any():
            vals[in_m] = _eval_collar_points(rec, ck, nds[in_m], q_eff=q_eff)
        if (~in_m).any():
            vals[~in_m] = _eval_collar_points(rec, ck, nds[~in_m], q_eff=q_eff)
        t_n = float(np.linalg.norm(ck[-1])) + float(np.linalg.norm(ck[:, -1]))
        etas[k] = w_box * max(t_n, float(np.linalg.norm(ck[:, :, q_eff - 1])), sig)
        cut_d[k], degs[k], c_by[k] = vals, q_eff - 1, (rec, ck, q_eff)
    for oi, don in enumerate(outside_donors):
        if (en := c_by.get(int(don))) is not None:
            out_d[oi] = _eval_collar_points(
                en[0], en[1], outside_lo[oi][None] + leaf_h * _ub.BOX_NODES,
                q_eff=en[2], taper_outside_width=outside_layer_width,
            )
    return cut_d, out_d, degs, etas, failed

def _legacy_v1_surface_fingerprint(surface: ParametricSurface3D) -> str:
    h = hashlib.sha256(surface.kind.encode("utf-8"))
    for a, dt in (
        (surface.center, float), (surface.linear_map, float),
        (surface.exponents, _i64), (surface.coefficients, float),
        (surface.fourier_coeffs, float),
    ):
        h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
    h.update(np.float64(surface.orientation_sign).tobytes())
    return h.hexdigest()

def surface_fingerprint(surface: ParametricSurface3D) -> str:
    """Return a deterministic SHA-256 fingerprint of *surface*'s geometry."""
    return surface.geometry_fingerprint()

def save_extension_geometry(
    ext: Any, path: str | pathlib.Path, *, compressed: bool = False,
) -> pathlib.Path:
    """Serialize all geometry-only state of *ext* to a pickle-free ``.npz``."""
    dst = pathlib.Path(path)
    dst = dst if dst.suffix == ".npz" else dst.with_suffix(".npz")
    dst.parent.mkdir(parents=True, exist_ok=True)
    def _cat(seq: list[_a], emp: _a) -> _a:
        non = [a for a in seq if len(a)]
        return np.concatenate(non, 0) if non else emp
    po = np.concatenate([[0], np.cumsum([len(p.points) for p in ext.pieces])])
    no = np.concatenate([[0], np.cumsum([len(n) for n in ext.neighbor_cuts])])
    sfp = list(surface_fingerprint(ext.surface).encode("ascii"))
    pl: dict[str, _a] = {
        "format_version": np.array([1], _i64),
        "surface_fp": np.array(sfp, np.uint8),
        **{nm: np.array([_CODECS[kd][1](getattr(ext, nm))], _CODECS[kd][0])
           for nm, kd in _SCALAR_SPEC},
        **{nm: getattr(ext, nm) for nm in _DIRECT_FIELDS},
        "piece_pts_offs": po, "piece_wk": np.array([p.w_k for p in ext.pieces]),
        "piece_pts": _cat([p.points for p in ext.pieces], np.zeros((0, 3))),
        "piece_wts": _cat([p.weights for p in ext.pieces], np.zeros(0)),
        "nbr_offs": no, "nbr_ids": _cat(list(ext.neighbor_cuts), np.zeros(0, _i64)),
        "fit_present": np.array([f is not None for f in ext.fits], bool),
        "collar_present": np.array(
            [r is not None for r in ext.normal_collars], bool
        ),
        "reach_keys": np.array(sorted(ext.reach_by_tiny), _i64),
        **{k: np.array([getattr(p, a) for p in ext.pieces], dt).reshape(
            ext.n_cut, *sh
        ) for k, a, dt, sh in _PIECE_SPECS},
    }
    for k, r in enumerate(ext.fits):
        if r is None:
            continue
        p = f"fit_{k}_"
        oq = math.nan if r.oversampled_quotient is None else float(
            r.oversampled_quotient
        )
        pl.update({
            p + "meta": np.array(
                [r.leaf_index, r.degree, r.candidate_index, int(r.leaf_geo)], _i64
            ),
            p + "scalars": np.array([
                r.singular_ratio, r.noise_gain_s, r.fam_error,
                *r.tail_multipliers, oq,
            ]),
            p + "box": np.stack([r.box_lower, r.box_upper]),
            **{p + nk: getattr(r, a) for nk, a in _FIT_ARRS},
            **{f"{p}pr_{e}": rb for e, rb in enumerate(r.phi_interp_degree_r)},
            **{p + nk: v for nk, a in _FIT_OPTS if (v := getattr(r, a)) is not None},
        })
    for k in pl["reach_keys"]:
        rd, p = ext.reach_by_tiny[int(k)], f"reach_{int(k)}_"
        pl[p + "cands"], pl[p + "degs"] = rd.candidate_lenders, rd.candidate_degrees
        pl[p + "r_l"], pl[p + "r_cum"] = rd.r_l, rd.r_cum
    for k, cr in enumerate(ext.normal_collars):
        if cr is None:
            continue
        p = f"col_{k}_"
        pl[p + "meta"] = np.array([
            cr.leaf_index, cr.p_tang, cr.q_norm, cr.sample_offset, cr.sample_count,
        ], _i64)
        sc = np.array([
            *cr.u1_bounds, *cr.u2_bounds, cr.collar_length,
            cr.normal_margin, cr.leaf_h,
        ])
        pl[p + "geom"] = np.concatenate([
            cr.foot, cr.normal, cr.t1, cr.t2, cr.s_tt.ravel(), sc, cr.leaf_lower,
        ])
        pl[p + "chk"] = cr.check_node_local_idx
    save_fn: Any = np.savez_compressed if compressed else np.savez
    save_fn(str(dst), **pl)
    return dst

def load_extension_geometry(
    path: str | pathlib.Path, surface: ParametricSurface3D, *, workers: int = 1,
) -> Any:
    """Reload a geometry-only :class:`LocalCutCellExtension`."""
    from .extension_grid import LenderReachData, LocalCutCellExtension
    from .local_fit import CutCellFitRecord

    src = pathlib.Path(path)
    src = src if (src.exists() or src.suffix == ".npz") else src.with_suffix(".npz")
    with np.load(str(src), allow_pickle=False) as d:
        sfp = bytes(d["surface_fp"].tolist()).decode("ascii")
        vfps = {surface_fingerprint(surface)}
        if (int(d["format_version"][0]) if "format_version" in d else 1) == 1:
            vfps.add(_legacy_v1_surface_fingerprint(surface))
        if sfp not in vfps:
            raise ValueError("Cached extension geometry does not match the surface")
        ext: Any = object.__new__(LocalCutCellExtension)
        ext.surface, ext._workers = surface, max(1, int(workers))
        for nm, kd in _SCALAR_SPEC:
            setattr(ext, nm, _CODECS[kd][2](d[nm][0]))
        ext.h, ext.origin = 2.0 / float(ext.n_per_axis), np.array([-1.0, -1.0, -1.0])
        ext._grid_n = ext.n_per_axis + 2 * ext.margin
        ext.surface.ensure_samples(ext.sample_spacing)
        for nm in _DIRECT_FIELDS:
            setattr(ext, nm, np.array(d[nm]))
        ext.n_inner, ext.n_cut = len(ext.inner_grid_ids), len(ext.cut_grid_ids)
        ext.n_outside = len(ext.outside_grid_ids)
        ext.n_filled = ext.n_inner + ext.n_cut + ext.n_outside
        def _g(k: str) -> _a:
            return np.array(d[k])
        po, pp, pw = d["piece_pts_offs"], d["piece_pts"], d["piece_wts"]
        no, ni = d["nbr_offs"], d["nbr_ids"]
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
            ) for k in range(ext.n_cut)
        ]
        ext.neighbor_cuts = [
            np.array(ni[int(no[k]) : int(no[k + 1])], _i64) for k in range(ext.n_cut)
        ]
        fset = set(d.files)
        fits: list[Any] = [None] * ext.n_cut
        for k in (int(kr) for kr in np.flatnonzero(d["fit_present"])):
            p, pc = f"fit_{k}_", ext.pieces[k]
            m, sc, bx = d[p + "meta"], d[p + "scalars"], d[p + "box"]
            deg = int(m[1])
            fits[k] = CutCellFitRecord(
                int(m[0]), deg, int(m[2]), np.array(bx[0]), np.array(bx[1]),
                _g(p + "node_idx"), _g(p + "node_xyz"), _g(p + "r_pack"),
                float(sc[0]), float(sc[1]), _g(p + "s_prime"), float(sc[2]),
                bool(int(m[3])), (float(sc[3]), float(sc[4]), float(sc[5])),
                pc.w_k, pc.volume, pc.share, pc,
                tuple(_g(f"{p}pr_{e}") for e in range(deg + 1)),
                _g(p + "s_n"), _g(p + "g_n"),
                _g(p + "corr") if (p + "corr") in fset else None,
                None if math.isnan(float(sc[6])) else float(sc[6]),
                _g(p + "top_r") if (p + "top_r") in fset else None,
                _g(p + "sub_r") if (p + "sub_r") in fset else None,
            )
        ext.fits = fits
        ext.reach_by_tiny = {
            int(kr): LenderReachData(
                int(kr), _g(f"reach_{int(kr)}_cands"), _g(f"reach_{int(kr)}_degs"),
                _g(f"reach_{int(kr)}_r_l"), _g(f"reach_{int(kr)}_r_cum"),
            ) for kr in d["reach_keys"]
        }
        cols: list[Any] = [None] * ext.n_cut
        for k in (int(kr) for kr in np.flatnonzero(d["collar_present"])):
            p = f"col_{k}_"
            m, g = d[p + "meta"], d[p + "geom"]
            cols[k] = NormalCollarRecord(
                int(m[0]), int(m[1]), int(m[2]), np.array(g[0:3]),
                np.array(g[3:6]), np.array(g[6:9]), np.array(g[9:12]),
                np.array(g[12:16]).reshape(2, 2), (float(g[16]), float(g[17])),
                (float(g[18]), float(g[19])), float(g[20]), float(g[21]),
                int(m[3]), int(m[4]), np.array(g[23:26]), float(g[22]),
                _g(p + "chk"),
            )
        ext.normal_collars = cols
    ext._enforce_sprime_on_select = False
    return ext
