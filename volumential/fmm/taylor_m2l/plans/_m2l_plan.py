# SPDX-License-Identifier: MIT
"""Per-level 6-cone List-2 CSR and CGR99 merge-shift M2L plan builders."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.traversal import TraversalPlan
from volumential.fmm.taylor_m2l import operators as _op
from volumential.fmm.taylor_m2l.plans import _types as _pt, _upload as _pu
from volumential.fmm.taylor_m2l.plans._types import (
    BesselLevelDeviceOps,
    DirectConeCSR,
    LevelM2LPlan,
    MergeShiftYPlan,
    MergeShiftZPlan,
    MonomialLevelDeviceOps,
    SVDLevelDeviceOps,
)


if TYPE_CHECKING:
    import pyopencl as cl

_Z_KEYS = (
    "tgt_slab0", "tgt_slab1", "tgt_has1", "tgt_use_decay0",
    "tgt_xy_id", "decay_one", "split_xy_re", "split_xy_im",
)
_Y_KEYS = ("tgt_slab", "tgt_x_id", "split_x_re", "split_x_im")

def _group_src_slabs(n_slots: int, items: Any) -> tuple[Any, Any, Any]:
    smap: dict[tuple[int, ...], int] = {}
    ch, val = [], []
    for s_idx, key, slot in items:
        if (sl := smap.get(key)) is None:
            sl = smap[key] = len(ch)
            ch.append([0] * n_slots)
            val.append([0.0] * n_slots)
        ch[sl][slot], val[sl][slot] = s_idx, 1.0
    return smap, ch, val

def _dedup_keys(keys: list[tuple[int, ...]]) -> tuple[list[Any], np.ndarray]:
    uniq = list(dict.fromkeys(keys))
    mp = {k: i for i, k in enumerate(uniq)}
    return uniq, np.asarray([mp[k] for k in keys], np.int32)

def _pack_ms_host(
    ntsl: int, sch: Any, sval: Any, mr: np.ndarray, mi: np.ndarray, st: np.ndarray,
    sbl: list[int], cdl: list[int], pr: Any, pi: Any, dt: np.dtype[Any],
    sp_pref: str, **ex: Any,
) -> dict[str, Any]:
    return {
        "n_src_slabs": len(sch), "n_tgt_slabs": ntsl, "slab_starts": st,
        "src_children": np.ascontiguousarray(sch, np.int32),
        "src_valid": np.ascontiguousarray(sval, dt),
        "merge_re": np.ascontiguousarray(mr, dt),
        "merge_im": np.ascontiguousarray(mi, dt),
        f"split_{sp_pref}_re": np.ascontiguousarray(mr, dt),
        f"split_{sp_pref}_im": np.ascontiguousarray(-mi, dt),
        "slab_sbox": np.ascontiguousarray(sbl, np.int32),
        "slab_cid": np.ascontiguousarray(cdl, np.int32),
        "slab_phi_re": np.ascontiguousarray(pr, dt),
        "slab_phi_im": np.ascontiguousarray(pi, dt), **ex,
    }

def _ms_init(
    sc: np.ndarray, tc: np.ndarray, rule: Any, ax: int, dt_in: Any
) -> tuple[Any, ...] | None:
    if not (ns := int(sc.shape[0])) or not (nt := int(tc.shape[0])):
        return None
    return (
        ns, nt, np.dtype(dt_in), rule.k_u_by_axis[ax],
        rule.k_v_by_axis[ax], rule.s_mode_by_axis[ax],
    )

def _build_merge_shift_z_host(
    sign_z: int, sc: np.ndarray, tc: np.ndarray, rule: Any, dt_in: Any
) -> dict[str, Any] | None:
    if (ini := _ms_init(sc, tc, rule, 0, dt_in)) is None:
        return None
    ns, nt, dt, ku, kv, sm = ini
    sp, sq, tp, tq = sc >> 1, sc & 1, tc >> 1, tc & 1
    smap, sch, sval = _group_src_slabs(
        4, ((i, (int(sp[i, 0]), int(sp[i, 1]), int(sp[i, 2]), int(sq[i, 2])),
             (int(sq[i, 0]) << 1) | int(sq[i, 1])) for i in range(ns)),
    )
    tpc, pids = _dedup_keys(
        [(int(tp[i, 0]), int(tp[i, 1]), int(tp[i, 2])) for i in range(nt)]
    )
    ntsl, pqz = 2 * len(tpc), (0 if sign_z > 0 else 1)
    st, sbl, cdl = np.zeros(ntsl + 1, np.int32), [], []
    dp = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    for pid, (ix, iy, iz) in enumerate(tpc):
        for lyr, qz in ((0, pqz), (1, 1 - pqz)):
            for cid, (dx, dy) in enumerate(dp):
                if (sl := smap.get((ix + dx, iy + dy, iz - sign_z, qz))) is not None:
                    sbl.append(sl)
                    cdl.append(cid)
            st[2 * pid + lyr + 1] = len(sbl)
    if not sch or not sbl:
        return None
    xy = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    pm = -(xy[:, 0:1] * ku[None] + xy[:, 1:2] * kv[None])
    dpa, d2 = np.asarray(dp, float), np.exp(-2.0 * sm)[None]
    pp = -2.0 * (dpa[:, 0:1] * ku[None] + dpa[:, 1:2] * kv[None])
    far = (tq[:, 2] == 1) if sign_z > 0 else (tq[:, 2] == 0)
    return _pack_ms_host(
        ntsl, sch, sval, np.cos(pm), np.sin(pm), st, sbl, cdl,
        d2 * np.cos(pp), d2 * np.sin(pp), dt, "xy",
        slab_offs=np.array([[-2 * x, -2 * y, 2] for x, y in dp], np.int32),
        tgt_slab0=2 * pids, tgt_slab1=2 * pids + 1, tgt_has1=far.astype(dt),
        tgt_use_decay0=far.astype(np.int32),
        tgt_xy_id=((tq[:, 0] << 1) | tq[:, 1]).astype(np.int32),
        decay_one=np.ascontiguousarray(np.exp(-sm), dt),
    )

def _build_merge_shift_y_host(
    sign_y: int, sc: np.ndarray, tc: np.ndarray, rule: Any, dt_in: Any
) -> dict[str, Any] | None:
    if (ini := _ms_init(sc, tc, rule, 1, dt_in)) is None:
        return None
    ns, nt, dt, ku, kv, sm = ini
    smap, sch, sval = _group_src_slabs(
        2, ((i, (int(sc[i, 0]) >> 1, int(sc[i, 1]), int(sc[i, 2])),
             int(sc[i, 0]) & 1) for i in range(ns)),
    )
    utk, tslab = _dedup_keys(
        [(int(tc[i, 0]) >> 1, int(tc[i, 1]), int(tc[i, 2])) for i in range(nt)]
    )
    tri = [(dx, dz, dd) for dd in (2, 3) for dx in (-1, 0, 1) for dz in (-1, 0, 1)]
    st, sbl, cdl = np.zeros(len(utk) + 1, np.int32), [], []
    for tsl, (ixp, ty, tz) in enumerate(utk):
        pyt, pzt = ty >> 1, tz >> 1
        for cid, (dx, dz, dd) in enumerate(tri):
            sy, sz = ty - sign_y * dd, tz - dz
            if (
                abs((sy >> 1) - pyt) <= 1 and abs((sz >> 1) - pzt) <= 1
                and (sl := smap.get((ixp + dx, sy, sz))) is not None
            ):
                sbl.append(sl)
                cdl.append(cid)
        st[tsl + 1] = len(sbl)
    if not sch or not sbl:
        return None
    pm, ta = -np.array([[0.0], [1.0]]) * kv[None], np.asarray(tri, float)
    ph = ta[:, 1:2] * ku[None] - 2.0 * ta[:, 0:1] * kv[None]
    dec = np.exp(-ta[:, 2:3] * sm[None])
    return _pack_ms_host(
        len(utk), sch, sval, np.cos(pm), np.sin(pm), st, sbl, cdl,
        dec * np.cos(ph), dec * np.sin(ph), dt, "x",
        class_offs=np.asarray([(dz, -2 * dx, dd) for dx, dz, dd in tri], np.int32),
        tgt_slab=tslab, tgt_x_id=(tc[:, 0] & 1).astype(np.int32),
    )

def _upload_ms_plan(
    q: Any, cls: Any, h: Any, ok: str, ek: tuple[str, ...], dt: Any
) -> Any:
    if h is None:
        return None
    ua, us, va, vs, d3 = _pt._encode_sep_offset_luts(q, h[ok], np.dtype(dt))
    st = _pu._up(q, h["slab_starts"])
    ks = ("src_children", "src_valid", "merge_re", "merge_im", *ek)
    return cls(
        n_src_slabs=h["n_src_slabs"], n_tgt_slabs=h["n_tgt_slabs"],
        **{f"{k}_dev": _pu._up(q, h[k]) for k in ks},
        slab_sbox_rows=Rows(_pu._up(q, h["slab_sbox"]), offsets=st),
        slab_cid_rows=Rows(_pu._up(q, h["slab_cid"]), offsets=st),
        slab_du_abs_dev=ua, slab_du_sgn_dev=us, slab_dv_abs_dev=va,
        slab_dv_sgn_dev=vs, slab_dd3_dev=d3,
    )

def _build_merge_shift_z_plan(
    q: Any, sz: int, sc: Any, tc: Any, rule: Any, dt: Any
) -> MergeShiftZPlan | None:
    return _upload_ms_plan(
        q, MergeShiftZPlan,
        _build_merge_shift_z_host(sz, sc, tc, rule, dt), "slab_offs", _Z_KEYS, dt,
    )

def _build_merge_shift_y_plan(
    q: Any, sy: int, sc: Any, tc: Any, rule: Any, dt: Any
) -> MergeShiftYPlan | None:
    return _upload_ms_plan(
        q, MergeShiftYPlan,
        _build_merge_shift_y_host(sy, sc, tc, rule, dt), "class_offs", _Y_KEYS, dt,
    )

def _build_csr_rows(q: Any, tgt: np.ndarray, nr: int, *vals: np.ndarray) -> Any:
    ord_ = np.argsort(tgt, kind="mergesort")
    st = np.zeros(nr + 1, np.int32)
    np.cumsum(np.bincount(tgt[ord_], minlength=nr), out=st[1:])
    std = _pu._up(q, st)
    return tuple(Rows(_pu._up(q, v[ord_]), offsets=std) for v in vals)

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
    d, nc = int(geometry.dim), 2 * int(geometry.dim)
    ls, le = int(level_start_box_nrs[level]), int(level_start_box_nrs[level + 1])
    nlv = le - ls

    def _empty() -> LevelM2LPlan:
        return LevelM2LPlan(
            level, nlv, nlv, False, monomial_ops, svd_ops,
            tuple(DirectConeCSR(0, None, None) for _ in range(nc)),
            None, (None, None), (None, None), bessel_ops,
        )

    if nlv <= 0 or totp_level_boxes.size == 0:
        return _empty()
    at, asrc = (
        traversal_plan.query_list2_pairs(queue=None)
        if all_list2_pairs is None else all_list2_pairs
    )
    mlv = (at >= ls) & (at < le)
    if (tid := at[mlv]).size == 0:
        return _empty()
    crd, sid = geometry.box_coords, asrc[mlv]
    dxyz = crd[tid] - crd[sid]
    keys = dxyz[:, 0] + 3
    for ax in range(1, d):
        keys = keys * 7 + (dxyz[:, ax] + 3)
    _, clut, cidl = _op.canonical_list2_cone_tables(d)
    pcon, pcid = clut[keys], cidl[keys]
    tl, sl = (tid - ls).astype(np.int32), (sid - ls).astype(np.int32)
    cones = tuple(
        DirectConeCSR(0, None, None) if not (np_ := int(np.count_nonzero(m)))
        else DirectConeCSR(
            np_, *_build_csr_rows(queue, tl[m], nlv, sl[m], pcid[m].astype(np.int32))
        ) for cid in range(nc) for m in (pcon == cid,)
    )
    all_c = _build_csr_rows(queue, tl, nlv, sl)[0] if need_all_cousins_csr else None
    mz = my = (None, None)
    eop: Any = monomial_ops if monomial_ops is not None else bessel_ops
    if (
        d == 3 and use_merge_shift and eop is not None
        and eop.ops.n_gamma == 2 and nlv >= 64
    ):
        lc, rule = crd[ls:le], eop.ops.rule
        mz, my = (
            tuple(
                fn(queue, s, lc, lc, rule, work_dtype) if cones[i].n_pairs else None
                for i, s in pairs
            ) for fn, pairs in (
                (_build_merge_shift_z_plan, ((0, 1), (1, -1))),
                (_build_merge_shift_y_plan, ((2, 1), (3, -1))),
            )
        )
    return LevelM2LPlan(
        level, nlv, nlv, True, monomial_ops, svd_ops, cones, all_c, mz, my,
        bessel_ops,
    )
