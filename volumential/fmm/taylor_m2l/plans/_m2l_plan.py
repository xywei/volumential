# SPDX-License-Identifier: MIT
"""Per-level 6-cone List-2 CSR and CGR99 merge-shift M2L plan builders."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.traversal import TraversalPlan
from volumential.fmm.taylor_m2l.operators import (
    TaylorQuadratureRule,
    canonical_list2_cone_tables,
)
from volumential.fmm.taylor_m2l.plans import _types as _pt
from volumential.fmm.taylor_m2l.plans._types import (
    BesselLevelDeviceOps,
    LevelM2LPlan,
    MonomialLevelDeviceOps,
    SVDLevelDeviceOps,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla
else:
    try:
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cla = None

_Z_KEYS = (
    "tgt_slab0", "tgt_slab1", "tgt_has1", "tgt_use_decay0",
    "tgt_xy_id", "decay_one", "split_xy_re", "split_xy_im",
)
_Y_KEYS = ("tgt_slab", "tgt_x_id", "split_x_re", "split_x_im")


def _group_src_slabs(
    n_slots: int, keys_and_slots: Any
) -> tuple[dict[tuple[int, ...], int], list[list[int]], list[list[float]]]:
    smap: dict[tuple[int, ...], int] = {}
    children, valid = [], []
    for s_idx, key, slot in keys_and_slots:
        if (sl := smap.get(key)) is None:
            sl = smap[key] = len(children)
            children.append([0] * n_slots)
            valid.append([0.0] * n_slots)
        children[sl][slot], valid[sl][slot] = s_idx, 1.0
    return smap, children, valid


def _pack_ms_host(
    n_tsl: int, src_ch: list[list[int]], src_val: list[list[float]],
    m_re: np.ndarray, m_im: np.ndarray, starts: np.ndarray,
    sbox_l: list[int], cid_l: list[int], phi_re: Any, phi_im: Any,
    dt: np.dtype[Any], **extra: Any,
) -> dict[str, Any]:
    return {
        "n_src_slabs": len(src_ch), "n_tgt_slabs": n_tsl, "slab_starts": starts,
        "src_children": np.ascontiguousarray(src_ch, np.int32),
        "src_valid": np.ascontiguousarray(src_val, dt),
        "merge_re": np.ascontiguousarray(m_re, dt),
        "merge_im": np.ascontiguousarray(m_im, dt),
        "slab_sbox": np.ascontiguousarray(sbox_l, np.int32),
        "slab_cid": np.ascontiguousarray(cid_l, np.int32),
        "slab_phi_re": np.ascontiguousarray(phi_re, dt),
        "slab_phi_im": np.ascontiguousarray(phi_im, dt),
        **extra,
    }


def _build_merge_shift_z_host(
    sign_z: int, src_local_coords: np.ndarray, tgt_local_coords: np.ndarray,
    rule: Any, work_dtype: np.dtype[Any],
) -> dict[str, Any] | None:
    n_src, n_tgt = int(src_local_coords.shape[0]), int(tgt_local_coords.shape[0])
    if n_src == 0 or n_tgt == 0:
        return None
    dt = np.dtype(work_dtype)
    ku, kv, s_m = rule.k_u_by_axis[0], rule.k_v_by_axis[0], rule.s_mode_by_axis[0]
    sp, sq = src_local_coords >> 1, src_local_coords & 1
    src_map, src_ch, src_val = _group_src_slabs(
        4, ((i, (int(sp[i, 0]), int(sp[i, 1]), int(sp[i, 2]), int(sq[i, 2])),
             (int(sq[i, 0]) << 1) | int(sq[i, 1])) for i in range(n_src)),
    )
    if not src_ch:
        return None
    tp, tq = tgt_local_coords >> 1, tgt_local_coords & 1
    t_pkeys = [(int(tp[i, 0]), int(tp[i, 1]), int(tp[i, 2])) for i in range(n_tgt)]
    t_pcoords = list(dict.fromkeys(t_pkeys))
    t_pmap = {pk: i for i, pk in enumerate(t_pcoords)}
    n_tsl, pri_qz = 2 * len(t_pcoords), (0 if sign_z > 0 else 1)
    starts, sbox_l, cid_l = np.zeros(n_tsl + 1, dtype=np.int32), [], []
    dp = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    for pid, (ix, iy, iz) in enumerate(t_pcoords):
        jz = iz - sign_z
        for layer, qz in ((0, pri_qz), (1, 1 - pri_qz)):
            tsl, cnt = 2 * pid + layer, 0
            for cid, (dx, dy) in enumerate(dp):
                if (sl := src_map.get((ix + dx, iy + dy, jz, qz))) is not None:
                    sbox_l.append(sl)
                    cid_l.append(cid)
                    cnt += 1
            starts[tsl + 1] = starts[tsl] + cnt
    if not sbox_l:
        return None
    xy_q = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    ph_m = -(xy_q[:, 0:1] * ku[None, :] + xy_q[:, 1:2] * kv[None, :])
    m_re, m_im = np.cos(ph_m), np.sin(ph_m)
    dp_a, dec2 = np.asarray(dp, np.float64), np.exp(-2.0 * s_m)[None, :]
    ph_p = -2.0 * (dp_a[:, 0:1] * ku[None, :] + dp_a[:, 1:2] * kv[None, :])
    pids = np.asarray([t_pmap[pk] for pk in t_pkeys], dtype=np.int32)
    far = (tq[:, 2] == 1) if sign_z > 0 else (tq[:, 2] == 0)
    return _pack_ms_host(
        n_tsl, src_ch, src_val, m_re, m_im, starts, sbox_l, cid_l,
        dec2 * np.cos(ph_p), dec2 * np.sin(ph_p), dt,
        slab_offs=np.array([[-2 * x, -2 * y, 2] for x, y in dp], np.int32),
        tgt_slab0=2 * pids, tgt_slab1=2 * pids + 1, tgt_has1=far.astype(dt),
        tgt_use_decay0=far.astype(np.int32),
        tgt_xy_id=((tq[:, 0] << 1) | tq[:, 1]).astype(np.int32),
        decay_one=np.ascontiguousarray(np.exp(-s_m), dt),
        split_xy_re=np.ascontiguousarray(m_re, dt),
        split_xy_im=np.ascontiguousarray(-m_im, dt),
    )


def _build_merge_shift_y_host(
    sign_y: int, src_local_coords: np.ndarray, tgt_local_coords: np.ndarray,
    rule: Any, work_dtype: np.dtype[Any],
) -> dict[str, Any] | None:
    n_src, n_tgt = int(src_local_coords.shape[0]), int(tgt_local_coords.shape[0])
    if n_src == 0 or n_tgt == 0:
        return None
    dt = np.dtype(work_dtype)
    ku, kv, s_m = rule.k_u_by_axis[1], rule.k_v_by_axis[1], rule.s_mode_by_axis[1]
    sc, tc = src_local_coords, tgt_local_coords
    src_map, src_ch, src_val = _group_src_slabs(
        2, ((i, (int(sc[i, 0]) >> 1, int(sc[i, 1]), int(sc[i, 2])),
             int(sc[i, 0]) & 1) for i in range(n_src)),
    )
    if not src_ch:
        return None
    tkeys = [
        (int(tc[i, 0]) >> 1, int(tc[i, 1]), int(tc[i, 2])) for i in range(n_tgt)
    ]
    u_tkeys = list(dict.fromkeys(tkeys))
    tmap = {k: i for i, k in enumerate(u_tkeys)}
    triples = [
        (dx, dz, dd) for dd in (2, 3) for dx in (-1, 0, 1) for dz in (-1, 0, 1)
    ]
    dec_d = {dd: np.exp(-float(dd) * s_m) for dd in (2, 3)}
    ph_t = [float(dz) * ku - float(2 * dx) * kv for dx, dz, _ in triples]
    starts, sbox_l, cid_l = np.zeros(len(u_tkeys) + 1, np.int32), [], []
    for tsl, (ix_p, ty, tz) in enumerate(u_tkeys):
        py_t, pz_t, cnt = ty >> 1, tz >> 1, 0
        for cid, (dx, dz, dd) in enumerate(triples):
            sy, sz = ty - sign_y * dd, tz - dz
            if (
                abs((sy >> 1) - py_t) <= 1 and abs((sz >> 1) - pz_t) <= 1
                and (sl := src_map.get((ix_p + dx, sy, sz))) is not None
            ):
                sbox_l.append(sl)
                cid_l.append(cid)
                cnt += 1
        starts[tsl + 1] = starts[tsl] + cnt
    if not sbox_l:
        return None
    ph_m = -np.array([[0.0], [1.0]], np.float64) * kv[None, :]
    m_re, m_im = np.cos(ph_m), np.sin(ph_m)
    offs = np.asarray([(dz, -2 * dx, dd) for dx, dz, dd in triples], np.int32)
    return _pack_ms_host(
        len(u_tkeys), src_ch, src_val, m_re, m_im, starts, sbox_l, cid_l,
        [dec_d[dd] * np.cos(p) for (_, _, dd), p in zip(triples, ph_t, strict=True)],
        [dec_d[dd] * np.sin(p) for (_, _, dd), p in zip(triples, ph_t, strict=True)],
        dt, class_offs=offs,
        tgt_slab=np.asarray([tmap[k] for k in tkeys], np.int32),
        tgt_x_id=(tc[:, 0] & 1).astype(np.int32),
        split_x_re=np.ascontiguousarray(m_re, dt),
        split_x_im=np.ascontiguousarray(-m_im, dt),
    )


def _upload_ms_plan(
    queue: cl.CommandQueue, cls: Any, h: dict[str, Any] | None,
    offs_key: str, extra_keys: tuple[str, ...], work_dtype: np.dtype[Any],
) -> Any:
    if h is None:
        return None
    ua, us, va, vs, d3 = _pt._encode_sep_offset_luts(
        queue, h[offs_key], np.dtype(work_dtype)
    )
    st = cla.to_device(queue, h["slab_starts"])
    return cls(
        n_src_slabs=h["n_src_slabs"], n_tgt_slabs=h["n_tgt_slabs"],
        **{
            f"{k}_dev": cla.to_device(queue, h[k])
            for k in ("src_children", "src_valid", "merge_re", "merge_im",
                      *extra_keys)
        },
        slab_sbox_rows=Rows(cla.to_device(queue, h["slab_sbox"]), offsets=st),
        slab_cid_rows=Rows(cla.to_device(queue, h["slab_cid"]), offsets=st),
        slab_du_abs_dev=ua, slab_du_sgn_dev=us, slab_dv_abs_dev=va,
        slab_dv_sgn_dev=vs, slab_dd3_dev=d3,
    )


def _build_merge_shift_z_plan(
    queue: cl.CommandQueue, sign_z: int, src_local_coords: np.ndarray,
    tgt_local_coords: np.ndarray, rule: TaylorQuadratureRule,
    work_dtype: np.dtype[Any],
) -> _pt.MergeShiftZPlan | None:
    h = _build_merge_shift_z_host(
        sign_z, src_local_coords, tgt_local_coords, rule, work_dtype
    )
    return _upload_ms_plan(
        queue, _pt.MergeShiftZPlan, h, "slab_offs", _Z_KEYS, work_dtype
    )


def _build_merge_shift_y_plan(
    queue: cl.CommandQueue, sign_y: int, src_local_coords: np.ndarray,
    tgt_local_coords: np.ndarray, rule: TaylorQuadratureRule,
    work_dtype: np.dtype[Any],
) -> _pt.MergeShiftYPlan | None:
    h = _build_merge_shift_y_host(
        sign_y, src_local_coords, tgt_local_coords, rule, work_dtype
    )
    return _upload_ms_plan(
        queue, _pt.MergeShiftYPlan, h, "class_offs", _Y_KEYS, work_dtype
    )


def _build_csr_rows(
    queue: cl.CommandQueue, tgt: np.ndarray, n_rows: int, *vals: np.ndarray
) -> tuple[Rows, ...]:
    order = np.argsort(tgt, kind="mergesort")
    starts = np.zeros(n_rows + 1, dtype=np.int32)
    np.cumsum(np.bincount(tgt[order], minlength=n_rows), out=starts[1:])
    st = cla.to_device(queue, starts)
    return tuple(
        Rows(cla.to_device(queue, np.ascontiguousarray(v[order])), offsets=st)
        for v in vals
    )


def build_level_m2l_plan(
    queue: cl.CommandQueue, level: int, geometry: Any,
    traversal_plan: TraversalPlan, level_start_box_nrs: np.ndarray,
    totp_level_boxes: np.ndarray, *,
    monomial_ops: MonomialLevelDeviceOps | None,
    svd_ops: SVDLevelDeviceOps | None, work_dtype: np.dtype[Any],
    use_merge_shift: bool = True, need_all_cousins_csr: bool = False,
    all_list2_pairs: tuple[np.ndarray, np.ndarray] | None = None,
    bessel_ops: BesselLevelDeviceOps | None = None,
) -> LevelM2LPlan:
    """Build per-level :math:`2d`-cone CSR and optional 3D merge-shift plans."""
    d, n_cones = int(geometry.dim), 2 * int(geometry.dim)
    ls, le = int(level_start_box_nrs[level]), int(level_start_box_nrs[level + 1])
    n_lev = le - ls

    def _empty() -> _pt.LevelM2LPlan:
        return _pt.LevelM2LPlan(
            level, n_lev, n_lev, False, monomial_ops, svd_ops,
            tuple(_pt.DirectConeCSR(0, None, None) for _ in range(n_cones)),
            None, (None, None), (None, None), bessel_ops,
        )

    if n_lev <= 0 or totp_level_boxes.size == 0:
        return _empty()
    at, a_src = (
        traversal_plan.query_list2_pairs(queue=None)
        if all_list2_pairs is None else all_list2_pairs
    )
    mlv = (at >= ls) & (at < le)
    t_ids, s_ids = at[mlv], a_src[mlv]
    if t_ids.size == 0:
        return _empty()

    coords = geometry.box_coords
    d_xyz = coords[t_ids] - coords[s_ids]
    keys = d_xyz[:, 0] + 3
    for ax in range(1, d):
        keys = keys * 7 + (d_xyz[:, ax] + 3)
    _, cone_lut, cid_lut = canonical_list2_cone_tables(d)
    p_cones, p_cids = cone_lut[keys], cid_lut[keys]
    t_loc, s_loc = (t_ids - ls).astype(np.int32), (s_ids - ls).astype(np.int32)
    cones = tuple(
        _pt.DirectConeCSR(0, None, None) if not (n_p := int(np.count_nonzero(m)))
        else _pt.DirectConeCSR(
            n_p, *_build_csr_rows(
                queue, t_loc[m], n_lev, s_loc[m], p_cids[m].astype(np.int32)
            )
        )
        for cid in range(n_cones) for m in (p_cones == cid,)
    )
    all_c = (
        _build_csr_rows(queue, t_loc, n_lev, s_loc)[0]
        if need_all_cousins_csr else None
    )
    mz: tuple[_pt.MergeShiftZPlan | None, _pt.MergeShiftZPlan | None] = (None, None)
    my: tuple[_pt.MergeShiftYPlan | None, _pt.MergeShiftYPlan | None] = (None, None)
    exp_ops: Any = monomial_ops if monomial_ops is not None else bessel_ops
    if (
        d == 3 and use_merge_shift and exp_ops is not None
        and exp_ops.ops.n_gamma == 2 and n_lev >= 64
    ):
        lc, rule = coords[ls:le], exp_ops.ops.rule
        mz = (
            _build_merge_shift_z_plan(queue, 1, lc, lc, rule, work_dtype)
            if cones[0].n_pairs > 0 else None,
            _build_merge_shift_z_plan(queue, -1, lc, lc, rule, work_dtype)
            if cones[1].n_pairs > 0 else None,
        )
        my = (
            _build_merge_shift_y_plan(queue, 1, lc, lc, rule, work_dtype)
            if cones[2].n_pairs > 0 else None,
            _build_merge_shift_y_plan(queue, -1, lc, lc, rule, work_dtype)
            if cones[3].n_pairs > 0 else None,
        )
    return _pt.LevelM2LPlan(
        level, n_lev, n_lev, True, monomial_ops, svd_ops,
        cones, all_c, mz, my, bessel_ops,
    )
