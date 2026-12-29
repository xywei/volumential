# SPDX-License-Identifier: MIT
"""Per-level 6-cone List-2 CSR and CGR99 merge-shift M2L plan builders."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.traversal import NativeTreeGeometry, TraversalPlan
from volumential.fmm.taylor_m2l.operators import (
    TaylorQuadratureRule,
    canonical_list2_cone_tables,
)
from volumential.fmm.taylor_m2l.plans._types import (
    BesselLevelDeviceOps,
    DirectConeCSR,
    LevelM2LPlan,
    MergeShiftYPlan,
    MergeShiftZPlan,
    MonomialLevelDeviceOps,
    SVDLevelDeviceOps,
    _encode_sep_offset_luts,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = None
        cla = None


def _build_merge_shift_z_plan(
    queue: cl.CommandQueue,
    sign_z: int,
    src_local_coords: np.ndarray,
    tgt_local_coords: np.ndarray,
    rule: TaylorQuadratureRule,
    work_dtype: np.dtype[Any],
) -> MergeShiftZPlan | None:
    """Build CGR99 2D parent-level merge-and-shift plan for ``+z`` or ``-z``."""
    n_src = int(src_local_coords.shape[0])
    n_tgt = int(tgt_local_coords.shape[0])
    if n_src == 0 or n_tgt == 0:
        return None

    dt = np.dtype(work_dtype)
    ku = rule.k_u_by_axis[0]
    kv = rule.k_v_by_axis[0]
    s_m = rule.s_mode_by_axis[0]

    src_p = src_local_coords >> 1
    src_q = src_local_coords & 1
    src_slab_map: dict[tuple[int, int, int, int], int] = {}
    src_children_list: list[list[int]] = []
    src_valid_list: list[list[float]] = []

    for s_idx in range(n_src):
        key = (
            int(src_p[s_idx, 0]),
            int(src_p[s_idx, 1]),
            int(src_p[s_idx, 2]),
            int(src_q[s_idx, 2]),
        )
        sl = src_slab_map.get(key)
        if sl is None:
            sl = len(src_children_list)
            src_slab_map[key] = sl
            src_children_list.append([0, 0, 0, 0])
            src_valid_list.append([0.0, 0.0, 0.0, 0.0])
        xy_slot = (int(src_q[s_idx, 0]) << 1) | int(src_q[s_idx, 1])
        src_children_list[sl][xy_slot] = s_idx
        src_valid_list[sl][xy_slot] = 1.0

    n_src_slabs = len(src_children_list)
    if n_src_slabs == 0:
        return None

    tgt_p = tgt_local_coords >> 1
    tgt_q = tgt_local_coords & 1
    tgt_parent_map: dict[tuple[int, int, int], int] = {}
    tgt_parent_coords: list[tuple[int, int, int]] = []
    for t_idx in range(n_tgt):
        pkey = (int(tgt_p[t_idx, 0]), int(tgt_p[t_idx, 1]), int(tgt_p[t_idx, 2]))
        if pkey not in tgt_parent_map:
            tgt_parent_map[pkey] = len(tgt_parent_coords)
            tgt_parent_coords.append(pkey)

    n_tgt_parents = len(tgt_parent_coords)
    n_tgt_slabs = 2 * n_tgt_parents
    primary_qz = 0 if sign_z > 0 else 1
    secondary_qz = 1 - primary_qz
    dz_parent = -sign_z

    slab_starts = np.zeros(n_tgt_slabs + 1, dtype=np.int32)
    slab_sbox_list: list[int] = []
    slab_cid_list: list[int] = []

    for pid, (ix, iy, iz) in enumerate(tgt_parent_coords):
        jz = iz + dz_parent
        for layer, req_qz in ((0, primary_qz), (1, secondary_qz)):
            tslab = 2 * pid + layer
            cnt = 0
            cid = 0
            for dx_p in (-1, 0, 1):
                for dy_p in (-1, 0, 1):
                    src_sl = src_slab_map.get((ix + dx_p, iy + dy_p, jz, req_qz))
                    if src_sl is not None:
                        slab_sbox_list.append(src_sl)
                        slab_cid_list.append(cid)
                        cnt += 1
                    cid += 1
            slab_starts[tslab + 1] = slab_starts[tslab] + cnt

    if not slab_sbox_list:
        return None

    xy_q = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    ph_merge = -(xy_q[:, 0:1] * ku[None, :] + xy_q[:, 1:2] * kv[None, :])
    merge_re = np.cos(ph_merge)
    merge_im = np.sin(ph_merge)
    split_xy_re = merge_re.copy()
    split_xy_im = -merge_im

    # 9 parent shift classes encoded into separable LUTs (du = -2*dx_p, dv = -2*dy_p,
    # dd = 2)!
    slab_offs = np.array(
        [[-2 * dx_p, -2 * dy_p, 2] for dx_p in (-1, 0, 1) for dy_p in (-1, 0, 1)],
        dtype=np.int32,
    )
    ua, us, va, vs, d3 = _encode_sep_offset_luts(queue, slab_offs, dt)
    decay_one = np.exp(-s_m)

    tgt_slab0 = np.empty(n_tgt, dtype=np.int32)
    tgt_slab1 = np.empty(n_tgt, dtype=np.int32)
    tgt_has1 = np.empty(n_tgt, dtype=dt)
    tgt_use_decay0 = np.empty(n_tgt, dtype=np.int32)
    tgt_xy_id = np.empty(n_tgt, dtype=np.int32)

    for t_idx in range(n_tgt):
        pkey = (int(tgt_p[t_idx, 0]), int(tgt_p[t_idx, 1]), int(tgt_p[t_idx, 2]))
        pid = tgt_parent_map[pkey]
        px, py, pz = int(tgt_q[t_idx, 0]), int(tgt_q[t_idx, 1]), int(tgt_q[t_idx, 2])
        tgt_slab0[t_idx] = 2 * pid
        tgt_slab1[t_idx] = 2 * pid + 1
        is_far_side = (pz == 1) if sign_z > 0 else (pz == 0)
        tgt_use_decay0[t_idx] = 1 if is_far_side else 0
        tgt_has1[t_idx] = dt.type(1.0) if is_far_side else dt.type(0.0)
        tgt_xy_id[t_idx] = (px << 1) | py

    starts_dev = cla.to_device(queue, slab_starts)
    return MergeShiftZPlan(
        n_src_slabs=n_src_slabs,
        n_tgt_slabs=n_tgt_slabs,
        src_children_dev=cla.to_device(
            queue, np.ascontiguousarray(src_children_list, dtype=np.int32)
        ),
        src_valid_dev=cla.to_device(
            queue, np.ascontiguousarray(src_valid_list, dtype=dt)
        ),
        merge_re_dev=cla.to_device(queue, np.ascontiguousarray(merge_re, dtype=dt)),
        merge_im_dev=cla.to_device(queue, np.ascontiguousarray(merge_im, dtype=dt)),
        slab_sbox_rows=Rows(
            cla.to_device(
                queue, np.ascontiguousarray(slab_sbox_list, dtype=np.int32)
            ),
            offsets=starts_dev,
        ),
        slab_cid_rows=Rows(
            cla.to_device(
                queue, np.ascontiguousarray(slab_cid_list, dtype=np.int32)
            ),
            offsets=starts_dev,
        ),
        slab_du_abs_dev=ua,
        slab_du_sgn_dev=us,
        slab_dv_abs_dev=va,
        slab_dv_sgn_dev=vs,
        slab_dd3_dev=d3,
        tgt_slab0_dev=cla.to_device(queue, tgt_slab0),
        tgt_slab1_dev=cla.to_device(queue, tgt_slab1),
        tgt_has1_dev=cla.to_device(queue, tgt_has1),
        tgt_use_decay0_dev=cla.to_device(queue, tgt_use_decay0),
        tgt_xy_id_dev=cla.to_device(queue, tgt_xy_id),
        decay_one_dev=cla.to_device(
            queue, np.ascontiguousarray(decay_one, dtype=dt)
        ),
        split_xy_re_dev=cla.to_device(
            queue, np.ascontiguousarray(split_xy_re, dtype=dt)
        ),
        split_xy_im_dev=cla.to_device(
            queue, np.ascontiguousarray(split_xy_im, dtype=dt)
        ),
    )


def _build_merge_shift_y_plan(
    queue: cl.CommandQueue,
    sign_y: int,
    src_local_coords: np.ndarray,
    tgt_local_coords: np.ndarray,
    rule: TaylorQuadratureRule,
    work_dtype: np.dtype[Any],
) -> MergeShiftYPlan | None:
    """Build CGR99 1D parent-level merge-and-shift plan for ``+y`` or ``-y``."""
    n_src = int(src_local_coords.shape[0])
    n_tgt = int(tgt_local_coords.shape[0])
    if n_src == 0 or n_tgt == 0:
        return None

    dt = np.dtype(work_dtype)
    kv = rule.k_v_by_axis[1]  # local v = x

    src_px = src_local_coords[:, 0] >> 1
    src_qx = src_local_coords[:, 0] & 1
    src_slab_map: dict[tuple[int, int, int], int] = {}
    src_children_list: list[list[int]] = []
    src_valid_list: list[list[float]] = []

    for s_idx in range(n_src):
        key = (
            int(src_px[s_idx]),
            int(src_local_coords[s_idx, 1]),
            int(src_local_coords[s_idx, 2]),
        )
        sl = src_slab_map.get(key)
        if sl is None:
            sl = len(src_children_list)
            src_slab_map[key] = sl
            src_children_list.append([0, 0])
            src_valid_list.append([0.0, 0.0])
        qx = int(src_qx[s_idx])
        src_children_list[sl][qx] = s_idx
        src_valid_list[sl][qx] = 1.0

    n_src_slabs = len(src_children_list)
    if n_src_slabs == 0:
        return None

    tgt_px = tgt_local_coords[:, 0] >> 1
    tgt_qx = tgt_local_coords[:, 0] & 1
    tgt_slab_map: dict[tuple[int, int, int], int] = {}
    tgt_slab_keys: list[tuple[int, int, int]] = []
    tgt_slab_id = np.empty(n_tgt, dtype=np.int32)
    tgt_x_id = np.empty(n_tgt, dtype=np.int32)

    for t_idx in range(n_tgt):
        tkey = (
            int(tgt_px[t_idx]),
            int(tgt_local_coords[t_idx, 1]),
            int(tgt_local_coords[t_idx, 2]),
        )
        tsl = tgt_slab_map.get(tkey)
        if tsl is None:
            tsl = len(tgt_slab_keys)
            tgt_slab_map[tkey] = tsl
            tgt_slab_keys.append(tkey)
        tgt_slab_id[t_idx] = tsl
        tgt_x_id[t_idx] = int(tgt_qx[t_idx])

    n_tgt_slabs = len(tgt_slab_keys)
    # 18 shift classes: (dx_p in {-1, 0, 1}, dz in {-1, 0, 1}, dd in {2, 3})
    # Local coords: du = dz in {-1, 0, 1}, dv = -2*dx_p in {-2, 0, 2}, dd in {2, 3}
    class_offs: list[tuple[int, int, int]] = []
    class_lut: dict[tuple[int, int, int], int] = {}
    for dd in (2, 3):
        for dx_p in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cid = len(class_offs)
                class_lut[(dx_p, dz, dd)] = cid
                class_offs.append((dz, -2 * dx_p, dd))

    slab_starts = np.zeros(n_tgt_slabs + 1, dtype=np.int32)
    slab_sbox_list: list[int] = []
    slab_cid_list: list[int] = []

    for tsl, (ix_p, ty, tz) in enumerate(tgt_slab_keys):
        py_t = ty >> 1
        cnt = 0
        for dd in (2, 3):
            sy = ty - sign_y * dd
            if abs((sy >> 1) - py_t) > 1:
                continue
            for dx_p in (-1, 0, 1):
                sx_p = ix_p + dx_p
                for dz in (-1, 0, 1):
                    sz = tz - dz
                    if abs((sz >> 1) - (tz >> 1)) > 1:
                        continue
                    src_sl = src_slab_map.get((sx_p, sy, sz))
                    if src_sl is not None:
                        slab_sbox_list.append(src_sl)
                        slab_cid_list.append(class_lut[(dx_p, dz, dd)])
                        cnt += 1
        slab_starts[tsl + 1] = slab_starts[tsl] + cnt

    if not slab_sbox_list:
        return None

    x_q = np.array([0.0, 1.0], dtype=np.float64)
    ph_m = -x_q[:, None] * kv[None, :]
    merge_re = np.cos(ph_m)
    merge_im = np.sin(ph_m)
    split_x_re = merge_re.copy()
    split_x_im = -merge_im

    ua, us, va, vs, d3 = _encode_sep_offset_luts(
        queue, np.asarray(class_offs, dtype=np.int32), dt
    )
    starts_dev = cla.to_device(queue, slab_starts)
    return MergeShiftYPlan(
        n_src_slabs=n_src_slabs,
        n_tgt_slabs=n_tgt_slabs,
        src_children_dev=cla.to_device(
            queue, np.ascontiguousarray(src_children_list, dtype=np.int32)
        ),
        src_valid_dev=cla.to_device(
            queue, np.ascontiguousarray(src_valid_list, dtype=dt)
        ),
        merge_re_dev=cla.to_device(queue, np.ascontiguousarray(merge_re, dtype=dt)),
        merge_im_dev=cla.to_device(queue, np.ascontiguousarray(merge_im, dtype=dt)),
        slab_sbox_rows=Rows(
            cla.to_device(
                queue, np.ascontiguousarray(slab_sbox_list, dtype=np.int32)
            ),
            offsets=starts_dev,
        ),
        slab_cid_rows=Rows(
            cla.to_device(
                queue, np.ascontiguousarray(slab_cid_list, dtype=np.int32)
            ),
            offsets=starts_dev,
        ),
        slab_du_abs_dev=ua,
        slab_du_sgn_dev=us,
        slab_dv_abs_dev=va,
        slab_dv_sgn_dev=vs,
        slab_dd3_dev=d3,
        tgt_slab_dev=cla.to_device(queue, tgt_slab_id),
        tgt_x_id_dev=cla.to_device(queue, tgt_x_id),
        split_x_re_dev=cla.to_device(
            queue, np.ascontiguousarray(split_x_re, dtype=dt)
        ),
        split_x_im_dev=cla.to_device(
            queue, np.ascontiguousarray(split_x_im, dtype=dt)
        ),
    )


def build_level_m2l_plan(
    queue: cl.CommandQueue,
    level: int,
    geometry: NativeTreeGeometry,
    traversal_plan: TraversalPlan,
    level_start_box_nrs: np.ndarray,
    totp_level_boxes: np.ndarray,
    *,
    monomial_ops: MonomialLevelDeviceOps | None,
    svd_ops: SVDLevelDeviceOps | None,
    work_dtype: np.dtype[Any],
    use_merge_shift: bool = True,
    need_all_cousins_csr: bool = False,
    all_list2_pairs: tuple[np.ndarray, np.ndarray] | None = None,
    bessel_ops: BesselLevelDeviceOps | None = None,
) -> LevelM2LPlan:
    """Build per-level :math:`2d`-cone CSR and optional 3D merge-shift plans."""
    d = int(geometry.dim)
    n_cones = 2 * d
    lev_start = int(level_start_box_nrs[level])
    lev_stop = int(level_start_box_nrs[level + 1])
    n_lev = lev_stop - lev_start
    if n_lev <= 0 or totp_level_boxes.size == 0:
        empty_cones = tuple(DirectConeCSR(0, None, None) for _ in range(n_cones))
        return LevelM2LPlan(
            level=level,
            n_src_lev=n_lev,
            n_tgt_lev=n_lev,
            has_work=False,
            monomial_ops=monomial_ops,
            svd_ops=svd_ops,
            direct_cones=empty_cones,
            all_cousins_sbox_rows=None,
            merge_z=(None, None),
            merge_y=(None, None),
            bessel_ops=bessel_ops,
        )

    if all_list2_pairs is None:
        all_tgt_ids, all_src_ids = traversal_plan.query_list2_pairs(queue=None)
    else:
        all_tgt_ids, all_src_ids = all_list2_pairs
    lev_mask = (all_tgt_ids >= lev_start) & (all_tgt_ids < lev_stop)
    tgt_ids = all_tgt_ids[lev_mask]
    src_ids = all_src_ids[lev_mask]
    if tgt_ids.size == 0:
        empty_cones = tuple(DirectConeCSR(0, None, None) for _ in range(n_cones))
        return LevelM2LPlan(
            level=level,
            n_src_lev=n_lev,
            n_tgt_lev=n_lev,
            has_work=False,
            monomial_ops=monomial_ops,
            svd_ops=svd_ops,
            direct_cones=empty_cones,
            all_cousins_sbox_rows=None,
            merge_z=(None, None),
            merge_y=(None, None),
            bessel_ops=bessel_ops,
        )

    coords = geometry.box_coords
    d_xyz = coords[tgt_ids] - coords[src_ids]
    if d == 1:
        keys = d_xyz[:, 0] + 3
    elif d == 2:
        keys = (d_xyz[:, 0] + 3) * 7 + (d_xyz[:, 1] + 3)
    else:
        keys = ((d_xyz[:, 0] + 3) * 7 + (d_xyz[:, 1] + 3)) * 7 + (d_xyz[:, 2] + 3)
    _, cone_lut, cid_lut = canonical_list2_cone_tables(d)
    pair_cones = cone_lut[keys]
    pair_cids = cid_lut[keys]
    t_loc = (tgt_ids - lev_start).astype(np.int32)
    s_loc = (src_ids - lev_start).astype(np.int32)

    direct_cones_list: list[DirectConeCSR] = []
    for c_id in range(n_cones):
        mask = pair_cones == c_id
        n_p = int(np.count_nonzero(mask))
        if n_p == 0:
            direct_cones_list.append(DirectConeCSR(0, None, None))
            continue
        tc = t_loc[mask]
        sc = s_loc[mask]
        cc = pair_cids[mask].astype(np.int32)
        order = np.argsort(tc, kind="mergesort")
        tc, sc, cc = tc[order], sc[order], cc[order]
        counts = np.bincount(tc, minlength=n_lev).astype(np.int32)
        starts = np.zeros(n_lev + 1, dtype=np.int32)
        np.cumsum(counts, out=starts[1:])
        starts_dev = cla.to_device(queue, starts)
        direct_cones_list.append(
            DirectConeCSR(
                n_pairs=n_p,
                pair_sbox_rows=Rows(
                    cla.to_device(queue, np.ascontiguousarray(sc)),
                    offsets=starts_dev,
                ),
                pair_cid_rows=Rows(
                    cla.to_device(queue, np.ascontiguousarray(cc)),
                    offsets=starts_dev,
                ),
            )
        )

    all_cousins_rows: Rows | None = None
    if need_all_cousins_csr:
        order_all = np.argsort(t_loc, kind="mergesort")
        t_all = t_loc[order_all]
        s_all = s_loc[order_all]
        cnt_all = np.bincount(t_all, minlength=n_lev).astype(np.int32)
        st_all = np.zeros(n_lev + 1, dtype=np.int32)
        np.cumsum(cnt_all, out=st_all[1:])
        all_cousins_rows = Rows(
            cla.to_device(queue, np.ascontiguousarray(s_all)),
            offsets=cla.to_device(queue, st_all),
        )

    merge_z: tuple[MergeShiftZPlan | None, MergeShiftZPlan | None] = (None, None)
    merge_y: tuple[MergeShiftYPlan | None, MergeShiftYPlan | None] = (None, None)
    exp_ops_any: Any = monomial_ops if monomial_ops is not None else bessel_ops
    if (
        d == 3
        and use_merge_shift
        and exp_ops_any is not None
        and exp_ops_any.ops.n_gamma == 2
        and n_lev >= 64
    ):
        lev_coords = coords[lev_start:lev_stop]
        rule = exp_ops_any.ops.rule
        mz_pos = (
            _build_merge_shift_z_plan(
                queue, 1, lev_coords, lev_coords, rule, work_dtype
            )
            if direct_cones_list[0].n_pairs > 0
            else None
        )
        mz_neg = (
            _build_merge_shift_z_plan(
                queue, -1, lev_coords, lev_coords, rule, work_dtype
            )
            if direct_cones_list[1].n_pairs > 0
            else None
        )
        my_pos = (
            _build_merge_shift_y_plan(
                queue, 1, lev_coords, lev_coords, rule, work_dtype
            )
            if direct_cones_list[2].n_pairs > 0
            else None
        )
        my_neg = (
            _build_merge_shift_y_plan(
                queue, -1, lev_coords, lev_coords, rule, work_dtype
            )
            if direct_cones_list[3].n_pairs > 0
            else None
        )
        merge_z = (mz_pos, mz_neg)
        merge_y = (my_pos, my_neg)

    return LevelM2LPlan(
        level=level,
        n_src_lev=n_lev,
        n_tgt_lev=n_lev,
        has_work=True,
        monomial_ops=monomial_ops,
        svd_ops=svd_ops,
        direct_cones=tuple(direct_cones_list),
        all_cousins_sbox_rows=all_cousins_rows,
        merge_z=merge_z,
        merge_y=merge_y,
        bessel_ops=bessel_ops,
    )
