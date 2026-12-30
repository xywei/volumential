# SPDX-License-Identifier: MIT
"""Far-field plan builders and M2M/L2L/M2L/M2P/P2L stages for FastSOGVolumeFMM."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential.fmm.fast_volume_pareto.octree import CSRPairGroup
from volumential.fmm.fast_volume_pareto.types import _INV_4PI


def _build_sparse_level_m2l_plan_safe(
    level: int,
    coords: np.ndarray,
    ops: Any,
    work_dtype: np.dtype[Any],
    *,
    use_merge_shift: bool = True,
) -> Any:
    """Build host 6-cone M2L plan supporting both shallow and deep adaptive levels.

    Delegates to ``volumential.fmm.fast_native_fmm._build_host_level_m2l_plan``
    for ``level <= 7`` and uses a sparse dictionary lookup for deeper levels.
    """
    from volumential.fmm.exp_m2l import canonical_list2_cone_tables
    from volumential.fmm.fast_native_fmm import (
        _build_host_level_m2l_plan,
        _HostDirectCone,
        _HostLevelM2LPlan,
    )

    nb = 1 << level
    if level <= 7:
        return _build_host_level_m2l_plan(
            level, coords, nb, ops, work_dtype, use_merge_shift=use_merge_shift
        )

    # Zero-OOM dictionary lookup for deep adaptive levels (level >= 8)
    n_lev = int(coords.shape[0])
    _, cone_lut, cid_lut = canonical_list2_cone_tables()
    lut: dict[tuple[int, int, int], int] = {
        (int(coords[i, 0]), int(coords[i, 1]), int(coords[i, 2])): i
        for i in range(n_lev)
    }
    offsets_by_cone: list[list[tuple[int, int, int, int]]] = [[] for _ in range(6)]
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if max(abs(dx), abs(dy), abs(dz)) < 2:
                    continue
                packed = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                offsets_by_cone[int(cone_lut[packed])].append(
                    (dx, dy, dz, int(cid_lut[packed]))
                )

    direct_cones: list[_HostDirectCone] = []
    n_total_pairs = 0
    for cone_id in range(6):
        starts = np.zeros(n_lev + 1, dtype=np.int32)
        sboxes: list[int] = []
        cids: list[int] = []
        for ti in range(n_lev):
            tx, ty, tz = int(coords[ti, 0]), int(coords[ti, 1]), int(coords[ti, 2])
            tpx, tpy, tpz = tx >> 1, ty >> 1, tz >> 1
            for dx, dy, dz, cid in offsets_by_cone[cone_id]:
                sx, sy, sz = tx - dx, ty - dy, tz - dz
                if (
                    abs((sx >> 1) - tpx) <= 1
                    and abs((sy >> 1) - tpy) <= 1
                    and abs((sz >> 1) - tpz) <= 1
                ):
                    sid = lut.get((sx, sy, sz))
                    if sid is not None:
                        sboxes.append(sid)
                        cids.append(cid)
            starts[ti + 1] = len(sboxes)
        n_p = len(sboxes)
        n_total_pairs += n_p
        direct_cones.append(
            _HostDirectCone(
                starts_dev=starts,
                sbox_dev=np.ascontiguousarray(sboxes, dtype=np.int32),
                cid_dev=np.ascontiguousarray(cids, dtype=np.int32),
                n_pairs=n_p,
            )
        )

    return _HostLevelM2LPlan(
        level=level,
        n_src_lev=n_lev,
        n_tgt_lev=n_lev,
        ops=ops,
        direct_cones=tuple(direct_cones),
        merge_z_pos=None,
        merge_z_neg=None,
        merge_y_pos=None,
        merge_y_neg=None,
        n_total_pairs=n_total_pairs,
    )


def _build_sparse_hierarchy_plan_safe(
    parent_level: int,
    parent_coords: np.ndarray,
    child_coords: np.ndarray,
    *,
    order: int,
    root_extent: float,
    kappa: float,
    work_dtype: np.dtype[Any],
    use_rsr: bool,
) -> Any:
    """Build pure-host M2M/L2L plan without dense ``nb_p^3`` tables past level 7."""
    from volumential.fmm.exp_m2l import (
        _sh_mode_parities,
        build_exp_rsr_m2m_operators,
        build_octant_m2m_matrix,
    )
    from volumential.fmm.fast_native_fmm import (
        _build_host_hierarchy_plan,
        _HostHierarchyPlan,
    )

    if parent_level <= 7:
        return _build_host_hierarchy_plan(
            parent_level,
            parent_coords,
            child_coords,
            order=order,
            root_extent=root_extent,
            kappa=kappa,
            work_dtype=work_dtype,
            use_rsr=use_rsr,
        )

    n_ch = int(child_coords.shape[0])
    n_p_tot = int(parent_coords.shape[0])
    if n_ch == 0 or n_p_tot == 0:
        return None
    dt = np.dtype(work_dtype)
    p_lut: dict[tuple[int, int, int], int] = {
        (
            int(parent_coords[i, 0]),
            int(parent_coords[i, 1]),
            int(parent_coords[i, 2]),
        ): i
        for i in range(n_p_tot)
    }
    child_parents = np.array(
        [
            p_lut[
                (
                    int(child_coords[i, 0]) >> 1,
                    int(child_coords[i, 1]) >> 1,
                    int(child_coords[i, 2]) >> 1,
                )
            ]
            for i in range(n_ch)
        ],
        dtype=np.int32,
    )
    child_octs = (
        (1 - (child_coords[:, 0] & 1))
        | ((1 - (child_coords[:, 1] & 1)) << 1)
        | ((1 - (child_coords[:, 2] & 1)) << 2)
    ).astype(np.int32)
    uniq_parents, inv_p = np.unique(child_parents, return_inverse=True)
    n_par = int(uniq_parents.size)
    c_local = np.arange(n_ch, dtype=np.int32)
    c_ids = np.zeros((n_par, 8), dtype=np.int32)
    c_val = np.zeros((n_par, 8), dtype=dt)
    c_ids[inv_p, child_octs] = c_local
    c_val[inv_p, child_octs] = dt.type(1.0)
    b_child = float(root_extent) * (0.5 ** (parent_level + 1))
    n_sh = (int(order) + 1) ** 2
    if use_rsr:
        rsr_ops = build_exp_rsr_m2m_operators(
            int(order), kappa_b_child=float(kappa) * b_child
        )
        t_m2m_h = np.zeros((1, 1), dtype=dt)
        t_l2l_val_h = np.zeros((1, 1, 1), dtype=dt)
        t_l2l_row_h = np.zeros((1, 1, 1), dtype=np.int32)
    else:
        rsr_ops = None
        t_m2m_raw = build_octant_m2m_matrix(
            int(order), kappa_b_child=float(kappa) * b_child
        )
        t_m2m_h = np.ascontiguousarray(t_m2m_raw.T, dtype=dt)
        sh_pars = _sh_mode_parities(int(order))
        par_groups = [
            np.flatnonzero(sh_pars == kp).astype(np.int32) for kp in range(8)
        ]
        k_par_max = max(int(g.size) for g in par_groups)
        t_l2l_val_h = np.zeros((8, k_par_max, n_sh), dtype=dt)
        t_l2l_row_h = np.zeros((8, k_par_max, n_sh), dtype=np.int32)
        for mu in range(n_sh):
            p_mu = int(sh_pars[mu])
            for k in range(8):
                rows = par_groups[k ^ p_mu]
                nr = int(rows.size)
                if nr > 0:
                    t_l2l_val_h[k, :nr, mu] = t_m2m_raw[rows, mu].astype(
                        dt, copy=False
                    )
                    t_l2l_row_h[k, :nr, mu] = rows

    return _HostHierarchyPlan(
        parent_level=parent_level,
        child_level=parent_level + 1,
        n_parents=n_par,
        n_active_children=n_ch,
        child_ids_dev=c_ids,
        child_valid_dev=c_val,
        parent_local_ids_dev=np.ascontiguousarray(uniq_parents, dtype=np.int32),
        active_child_parent_dev=np.ascontiguousarray(inv_p, dtype=np.int32),
        active_child_oct_dev=np.ascontiguousarray(child_octs, dtype=np.int32),
        active_child_dst_dev=c_local,
        t_m2m_dev=t_m2m_h,
        t_l2l_val_dev=np.ascontiguousarray(t_l2l_val_h),
        t_l2l_row_dev=np.ascontiguousarray(t_l2l_row_h),
        use_rsr_m2m=use_rsr,
        rsr_ops=rsr_ops,
    )


def _run_rsr_m2m_impl(
    self: Any, hp: Any, mp_c: np.ndarray, mp_p: np.ndarray, use_native: bool
) -> None:
    """Execute zero-JIT O(p^3) RSR M2M via Loopty Native-C or NumPy fallback."""
    if hp.n_parents == 0:
        return
    rsr = hp.rsr_ops
    if use_native and rsr.is_cyclic:
        from loopty import Rows

        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        n_par = int(hp.n_parents)
        n_sh = int(rsr.n_sh)
        c_ids = np.ascontiguousarray(
            hp.child_ids_dev, dtype=np.int32
        ).reshape(n_par, 8)
        c_val = np.ascontiguousarray(
            hp.child_valid_dev, dtype=np.float64
        ).reshape(n_par, 8)
        safe_ids = np.where(c_ids >= 0, c_ids, 0)
        half_pow = np.ascontiguousarray(rsr.half_pow, dtype=np.float64)
        sz_sign = np.ascontiguousarray(rsr.sz_sign, dtype=np.float64)
        sz_par = np.ascontiguousarray(rsr.sz_par, dtype=np.int32)
        tz_offs = np.ascontiguousarray(rsr.tz_offs, dtype=np.int32)
        tz_cols = Rows(
            np.ascontiguousarray(rsr.tz_cols, dtype=np.int32),
            offsets=tz_offs,
        )
        tz_vals = Rows(
            np.ascontiguousarray(rsr.tz_vals, dtype=np.float64),
            offsets=tz_offs,
        )
        c_offs = np.ascontiguousarray(rsr.c_offs, dtype=np.int32)
        c_cols = Rows(
            np.ascontiguousarray(rsr.c_cols, dtype=np.int32),
            offsets=c_offs,
        )
        c_vals = Rows(
            np.ascontiguousarray(rsr.c_vals, dtype=np.float64),
            offsets=c_offs,
        )
        k_col = native_c_pareto_kernel(
            "exp_rsr_collapse_step", "<f8", parallel=True
        )
        vp1 = np.ascontiguousarray(
            (c_val[:, :4, None] * half_pow[None, None, :])
            * mp_c[safe_ids[:, :4]],
            dtype=np.float64,
        ).reshape(4 * n_par, n_sh)
        vn1 = np.ascontiguousarray(
            (c_val[:, 4:, None] * half_pow[None, None, :])
            * mp_c[safe_ids[:, 4:]],
            dtype=np.float64,
        ).reshape(4 * n_par, n_sh)
        in1 = np.ascontiguousarray(np.stack([vp1, vn1], axis=0))
        buf4 = np.empty((1, 4 * n_par, n_sh), dtype=np.float64)
        k_col(in1, sz_sign, sz_par, tz_cols, tz_vals, c_cols, c_vals, buf4)
        b4v = buf4[0].reshape(n_par, 4, n_sh)
        in2 = np.ascontiguousarray(
            np.stack(
                [
                    b4v[:, :2, :].reshape(2 * n_par, n_sh),
                    b4v[:, 2:, :].reshape(2 * n_par, n_sh),
                ],
                axis=0,
            )
        )
        buf2 = np.empty((1, 2 * n_par, n_sh), dtype=np.float64)
        k_col(in2, sz_sign, sz_par, tz_cols, tz_vals, c_cols, c_vals, buf2)
        b2v = buf2[0].reshape(n_par, 2, n_sh)
        in3 = np.ascontiguousarray(np.stack([b2v[:, 0, :], b2v[:, 1, :]], axis=0))
        res = np.empty((1, n_par, n_sh), dtype=np.float64)
        k_col(in3, sz_sign, sz_par, tz_cols, tz_vals, c_cols, c_vals, res)
        mp_p[hp.parent_local_ids_dev] += res[0]
        return
    from volumential.fmm.exp_m2l import apply_exp_rsr_m2m_numpy

    apply_exp_rsr_m2m_numpy(
        rsr,
        mp_c,
        hp.child_ids_dev,
        hp.child_valid_dev,
        hp.parent_local_ids_dev,
        mp_p,
    )


def _run_rsr_l2l_impl(
    self: Any, hp: Any, loc_p: np.ndarray, loc_c: np.ndarray, use_native: bool
) -> None:
    """Execute zero-JIT O(p^3) RSR L2L via Loopty Native-C or NumPy fallback."""
    if hp.n_parents == 0 or hp.n_active_children == 0:
        return
    rsr = hp.rsr_ops
    if use_native and rsr.is_cyclic:
        from loopty import Rows

        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        n_par = int(hp.n_parents)
        n_sh = int(rsr.n_sh)
        sz_sign = np.ascontiguousarray(rsr.sz_sign, dtype=np.float64)
        sz_par = np.ascontiguousarray(rsr.sz_par, dtype=np.int32)
        half_pow = np.ascontiguousarray(rsr.half_pow, dtype=np.float64)
        ct_offs = np.ascontiguousarray(rsr.ct_offs, dtype=np.int32)
        ct_cols = Rows(
            np.ascontiguousarray(rsr.ct_cols, dtype=np.int32),
            offsets=ct_offs,
        )
        ct_vals = Rows(
            np.ascontiguousarray(rsr.ct_vals, dtype=np.float64),
            offsets=ct_offs,
        )
        ev_offs = np.asarray(rsr.tz_l2l_ev_offs, dtype=np.int32)
        od_offs = np.asarray(rsr.tz_l2l_od_offs, dtype=np.int32)
        ev_cols_a = np.asarray(rsr.tz_l2l_ev_cols, dtype=np.int32)
        od_cols_a = np.asarray(rsr.tz_l2l_od_cols, dtype=np.int32)
        ev_vals_a = np.asarray(rsr.tz_l2l_ev_vals, dtype=np.float64)
        od_vals_a = np.asarray(rsr.tz_l2l_od_vals, dtype=np.float64)
        tzt_offs = np.ascontiguousarray(ev_offs + od_offs, dtype=np.int32)
        tzt_cols_list: list[np.ndarray] = []
        tzt_vals_list: list[np.ndarray] = []
        for r_i in range(n_sh):
            e0, e1 = int(ev_offs[r_i]), int(ev_offs[r_i + 1])
            o0, o1 = int(od_offs[r_i]), int(od_offs[r_i + 1])
            if e1 > e0:
                tzt_cols_list.append(ev_cols_a[e0:e1])
                tzt_vals_list.append(ev_vals_a[e0:e1])
            if o1 > o0:
                tzt_cols_list.append(od_cols_a[o0:o1])
                tzt_vals_list.append(od_vals_a[o0:o1])
        tzt_cols = Rows(
            np.ascontiguousarray(
                np.concatenate(tzt_cols_list)
                if tzt_cols_list
                else np.zeros(0, dtype=np.int32),
                dtype=np.int32,
            ),
            offsets=tzt_offs,
        )
        tzt_vals = Rows(
            np.ascontiguousarray(
                np.concatenate(tzt_vals_list)
                if tzt_vals_list
                else np.zeros(0, dtype=np.float64),
                dtype=np.float64,
            ),
            offsets=tzt_offs,
        )
        k_exp = native_c_pareto_kernel(
            "exp_rsr_expand_step", "<f8", parallel=True
        )
        lp = np.ascontiguousarray(
            loc_p[hp.parent_local_ids_dev], dtype=np.float64
        ).reshape(1, n_par, n_sh)
        b2_raw = np.empty((2, n_par, n_sh), dtype=np.float64)
        k_exp(lp, sz_sign, sz_par, tzt_cols, tzt_vals, ct_cols, ct_vals, b2_raw)
        b2 = np.ascontiguousarray(b2_raw.transpose(1, 0, 2)).reshape(
            1, 2 * n_par, n_sh
        )
        b4_raw = np.empty((2, 2 * n_par, n_sh), dtype=np.float64)
        k_exp(b2, sz_sign, sz_par, tzt_cols, tzt_vals, ct_cols, ct_vals, b4_raw)
        b4 = np.ascontiguousarray(
            np.concatenate(
                [
                    b4_raw[0].reshape(n_par, 2, n_sh),
                    b4_raw[1].reshape(n_par, 2, n_sh),
                ],
                axis=1,
            )
        ).reshape(1, 4 * n_par, n_sh)
        b8_raw = np.empty((2, 4 * n_par, n_sh), dtype=np.float64)
        k_exp(b4, sz_sign, sz_par, tzt_cols, tzt_vals, ct_cols, ct_vals, b8_raw)
        b8 = np.concatenate(
            [
                b8_raw[0].reshape(n_par, 4, n_sh),
                b8_raw[1].reshape(n_par, 4, n_sh),
            ],
            axis=1,
        )
        c_ids = np.ascontiguousarray(
            hp.child_ids_dev, dtype=np.int32
        ).reshape(n_par, 8)
        c_val = np.ascontiguousarray(
            hp.child_valid_dev, dtype=np.float64
        ).reshape(n_par, 8)
        valid = c_val != 0.0
        loc_c[c_ids[valid]] += b8[valid] * half_pow[None, :]
        return
    from volumential.fmm.exp_m2l import apply_exp_rsr_l2l_numpy

    apply_exp_rsr_l2l_numpy(
        rsr,
        loc_p,
        hp.parent_local_ids_dev,
        hp.active_child_parent_dev,
        hp.active_child_oct_dev,
        hp.active_child_dst_dev,
        loc_c,
    )


def _run_level_m2l_impl(
    self: Any, plan: Any, mp_lev: np.ndarray, loc_lev: np.ndarray, use_native: bool
) -> None:
    """Execute zero-JIT 6-cone ExpM2L via Loopty Native-C or NumPy."""
    if plan.n_total_pairs == 0 or mp_lev.shape[0] == 0:
        return
    ops = plan.ops
    n_b = int(mp_lev.shape[0])
    n_sh = int(ops.n_sh)
    inv_b = float(1.0 / (4.0 * math.pi * ops.box_extent))

    if not use_native:
        self._run_level_m2l_numpy(plan, mp_lev, loc_lev)
        return

    from loopty import Rows

    from volumential.fmm._pareto_kernels import native_c_pareto_kernel

    k_wig_w = native_c_pareto_kernel(
        "exp_wigner_rot", "<f8", accumulate=False, parallel=True
    )
    k_wig_a = native_c_pareto_kernel(
        "exp_wigner_rot", "<f8", accumulate=True, parallel=True
    )
    k_m2e = native_c_pareto_kernel("exp_m2e_cone", "<f8", parallel=True)
    k_e2e_csr = native_c_pareto_kernel("exp_e2e_csr", "<f8", parallel=True)
    k_e2l_a = native_c_pareto_kernel(
        "exp_e2l_cone", "<f8", accumulate=True, parallel=True
    )
    k_e2l_w = native_c_pareto_kernel(
        "exp_e2l_cone", "<f8", accumulate=False, parallel=True
    )

    rot_tmp = np.empty((n_b, n_sh), dtype=np.float64)
    loc_rot = np.empty((n_b, n_sh), dtype=np.float64)

    w_col = np.ascontiguousarray(ops.w_col_dev, dtype=np.int32)
    ch_is_imag = np.ascontiguousarray(ops.ch_is_imag_dev, dtype=np.int32)
    rad_e2l_val = np.ascontiguousarray(ops.rad_e2l_val_dev, dtype=np.float64)
    neg_n = np.asarray(
        [-1.0 if (math.isqrt(i) & 1) else 1.0 for i in range(n_sh)],
        dtype=np.float64,
    )
    rad_fwd_val = np.ascontiguousarray(rad_e2l_val * neg_n[None, :])
    sh_to_ch = np.ascontiguousarray(ops.sh_to_ch_dev, dtype=np.int32)
    sh_z_par = np.ascontiguousarray(ops.sh_z_par_dev, dtype=np.float64)

    def _merge_to_csr(
        sc: np.ndarray, sv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid = sv != 0.0
        counts = np.sum(valid, axis=1, dtype=np.int32)
        offs = np.empty(sc.shape[0] + 1, dtype=np.int32)
        offs[0] = 0
        np.cumsum(counts, out=offs[1:])
        _, cols = np.nonzero(valid)
        sbox = np.ascontiguousarray(sc[valid], dtype=np.int32)
        cid = np.ascontiguousarray(cols, dtype=np.int32)
        return offs, sbox, cid

    for ax in range(3):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mp_frame = mp_lev
        else:
            w_fwd = np.ascontiguousarray(
                ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev, dtype=np.float64
            )
            k_wig_w(mp_lev, w_fwd, w_col, rot_tmp)
            mp_frame = rot_tmp

        n_exp_ax = int(ops.rule.mode_counts_by_axis[ax])
        ring_starts = np.ascontiguousarray(
            ops.ring_starts_dev[ax], dtype=np.int32
        )
        ring_modes = Rows(
            np.arange(n_exp_ax, dtype=np.int32), offsets=ring_starts
        )
        az_m2e_full = np.ascontiguousarray(
            np.vstack(
                [
                    np.asarray(ops.az_m2e_re_dev[ax], dtype=np.float64),
                    np.asarray(ops.az_m2e_im_dev[ax], dtype=np.float64),
                ]
            ),
            dtype=np.float64,
        )
        az_e2l = np.ascontiguousarray(ops.az_e2l_dev[ax].T, dtype=np.float64)

        w_re = np.empty((n_b, n_exp_ax), dtype=np.float64)
        w_im = np.empty((n_b, n_exp_ax), dtype=np.float64)
        v_re = np.empty((n_b, n_exp_ax), dtype=np.float64)
        v_im = np.empty((n_b, n_exp_ax), dtype=np.float64)

        wrote_loc_rot = False
        for cone_id, c_sgn, is_act in (
            (cone_pos, 1.0, has_pos),
            (cone_neg, -1.0, has_neg),
        ):
            if not is_act:
                continue
            k_m2e(
                mp_frame,
                rad_fwd_val,
                sh_to_ch,
                sh_z_par,
                ring_modes,
                az_m2e_full,
                ch_is_imag,
                w_re,
                w_im,
                1.0,
                c_sgn,
            )
            ms_z = (
                plan.merge_z_pos
                if cone_id == 0
                else (plan.merge_z_neg if cone_id == 1 else None)
            )
            ms_y = (
                plan.merge_y_pos
                if cone_id == 2
                else (plan.merge_y_neg if cone_id == 3 else None)
            )
            if ms_z is not None:
                u_re = np.empty((ms_z.n_src_slabs, n_exp_ax), dtype=np.float64)
                u_im = np.empty((ms_z.n_src_slabs, n_exp_ax), dtype=np.float64)
                q_re = np.empty((ms_z.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                q_im = np.empty((ms_z.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                sc_z = np.ascontiguousarray(
                    ms_z.src_children_dev, dtype=np.int32
                ).reshape(ms_z.n_src_slabs, 4)
                sv_z = np.ascontiguousarray(
                    ms_z.src_valid_dev, dtype=np.float64
                ).reshape(ms_z.n_src_slabs, 4)
                moffs, msbox, mcid = _merge_to_csr(sc_z, sv_z)
                k_e2e_csr(
                    w_re,
                    w_im,
                    np.ascontiguousarray(ms_z.merge_re_dev, dtype=np.float64),
                    np.ascontiguousarray(ms_z.merge_im_dev, dtype=np.float64),
                    Rows(msbox, offsets=moffs),
                    Rows(mcid, offsets=moffs),
                    u_re,
                    u_im,
                )
                st_z = np.ascontiguousarray(
                    ms_z.slab_starts_dev, dtype=np.int32
                )
                k_e2e_csr(
                    u_re,
                    u_im,
                    np.ascontiguousarray(
                        ms_z.slab_phi_re_dev, dtype=np.float64
                    ),
                    np.ascontiguousarray(
                        ms_z.slab_phi_im_dev, dtype=np.float64
                    ),
                    Rows(
                        np.ascontiguousarray(
                            ms_z.slab_sbox_dev, dtype=np.int32
                        ),
                        offsets=st_z,
                    ),
                    Rows(
                        np.ascontiguousarray(
                            ms_z.slab_cid_dev, dtype=np.int32
                        ),
                        offsets=st_z,
                    ),
                    q_re,
                    q_im,
                )
                xy_re = np.ascontiguousarray(
                    ms_z.split_xy_re_dev, dtype=np.float64
                )
                xy_im = np.ascontiguousarray(
                    ms_z.split_xy_im_dev, dtype=np.float64
                )
                dec = np.ascontiguousarray(
                    ms_z.decay_one_dev, dtype=np.float64
                )
                n_xy = int(xy_re.shape[0])
                sp_phi_re = np.ascontiguousarray(
                    np.vstack([xy_re, xy_re * dec[None, :]])
                )
                sp_phi_im = np.ascontiguousarray(
                    np.vstack([xy_im, xy_im * dec[None, :]])
                )
                ts0 = np.asarray(ms_z.tgt_slab0_dev, dtype=np.int32)
                ts1 = np.asarray(ms_z.tgt_slab1_dev, dtype=np.int32)
                has1 = np.asarray(ms_z.tgt_has1_dev, dtype=np.float64) != 0.0
                use_d0 = np.asarray(ms_z.tgt_use_decay0_dev, dtype=np.int32) != 0
                txy = np.asarray(ms_z.tgt_xy_id_dev, dtype=np.int32)
                sp_counts = 1 + has1.astype(np.int32)
                sp_offs = np.empty(n_b + 1, dtype=np.int32)
                sp_offs[0] = 0
                np.cumsum(sp_counts, out=sp_offs[1:])
                tot_sp = int(sp_offs[-1])
                sp_sbox = np.empty(tot_sp, dtype=np.int32)
                sp_cid = np.empty(tot_sp, dtype=np.int32)
                idx0 = sp_offs[:-1]
                sp_sbox[idx0] = ts0
                sp_cid[idx0] = txy + np.where(use_d0, n_xy, 0).astype(np.int32)
                if np.any(has1):
                    idx1 = idx0[has1] + 1
                    sp_sbox[idx1] = ts1[has1]
                    sp_cid[idx1] = txy[has1]
                k_e2e_csr(
                    q_re,
                    q_im,
                    sp_phi_re,
                    sp_phi_im,
                    Rows(sp_sbox, offsets=sp_offs),
                    Rows(sp_cid, offsets=sp_offs),
                    v_re,
                    v_im,
                )
                del u_re, u_im, q_re, q_im
            elif ms_y is not None:
                u_re = np.empty((ms_y.n_src_slabs, n_exp_ax), dtype=np.float64)
                u_im = np.empty((ms_y.n_src_slabs, n_exp_ax), dtype=np.float64)
                q_re = np.empty((ms_y.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                q_im = np.empty((ms_y.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                sc_y = np.ascontiguousarray(
                    ms_y.src_children_dev, dtype=np.int32
                ).reshape(ms_y.n_src_slabs, 2)
                sv_y = np.ascontiguousarray(
                    ms_y.src_valid_dev, dtype=np.float64
                ).reshape(ms_y.n_src_slabs, 2)
                moffs, msbox, mcid = _merge_to_csr(sc_y, sv_y)
                k_e2e_csr(
                    w_re,
                    w_im,
                    np.ascontiguousarray(ms_y.merge_re_dev, dtype=np.float64),
                    np.ascontiguousarray(ms_y.merge_im_dev, dtype=np.float64),
                    Rows(msbox, offsets=moffs),
                    Rows(mcid, offsets=moffs),
                    u_re,
                    u_im,
                )
                st_y = np.ascontiguousarray(
                    ms_y.slab_starts_dev, dtype=np.int32
                )
                k_e2e_csr(
                    u_re,
                    u_im,
                    np.ascontiguousarray(
                        ms_y.slab_phi_re_dev, dtype=np.float64
                    ),
                    np.ascontiguousarray(
                        ms_y.slab_phi_im_dev, dtype=np.float64
                    ),
                    Rows(
                        np.ascontiguousarray(
                            ms_y.slab_sbox_dev, dtype=np.int32
                        ),
                        offsets=st_y,
                    ),
                    Rows(
                        np.ascontiguousarray(
                            ms_y.slab_cid_dev, dtype=np.int32
                        ),
                        offsets=st_y,
                    ),
                    q_re,
                    q_im,
                )
                sp_y_offs = np.arange(n_b + 1, dtype=np.int32)
                k_e2e_csr(
                    q_re,
                    q_im,
                    np.ascontiguousarray(
                        ms_y.split_x_re_dev, dtype=np.float64
                    ),
                    np.ascontiguousarray(
                        ms_y.split_x_im_dev, dtype=np.float64
                    ),
                    Rows(
                        np.ascontiguousarray(ms_y.tgt_slab_dev, dtype=np.int32),
                        offsets=sp_y_offs,
                    ),
                    Rows(
                        np.ascontiguousarray(ms_y.tgt_x_id_dev, dtype=np.int32),
                        offsets=sp_y_offs,
                    ),
                    v_re,
                    v_im,
                )
                del u_re, u_im, q_re, q_im
            else:
                csr_c = plan.direct_cones[cone_id]
                st_d = np.ascontiguousarray(csr_c.starts_dev, dtype=np.int32)
                k_e2e_csr(
                    w_re,
                    w_im,
                    np.ascontiguousarray(
                        ops.shift_re_dev[cone_id], dtype=np.float64
                    ),
                    np.ascontiguousarray(
                        ops.shift_im_dev[cone_id], dtype=np.float64
                    ),
                    Rows(
                        np.ascontiguousarray(csr_c.sbox_dev, dtype=np.int32),
                        offsets=st_d,
                    ),
                    Rows(
                        np.ascontiguousarray(csr_c.cid_dev, dtype=np.int32),
                        offsets=st_d,
                    ),
                    v_re,
                    v_im,
                )
            if ax == 0:
                k_e2l_a(
                    loc_lev,
                    rad_e2l_val,
                    sh_to_ch,
                    sh_z_par,
                    ring_modes,
                    az_e2l,
                    ch_is_imag,
                    v_re,
                    v_im,
                    inv_b,
                    c_sgn,
                )
            else:
                (k_e2l_a if wrote_loc_rot else k_e2l_w)(
                    loc_rot,
                    rad_e2l_val,
                    sh_to_ch,
                    sh_z_par,
                    ring_modes,
                    az_e2l,
                    ch_is_imag,
                    v_re,
                    v_im,
                    inv_b,
                    c_sgn,
                )
                wrote_loc_rot = True
        del w_re, w_im, v_re, v_im

        if ax != 0 and wrote_loc_rot:
            w_inv = np.ascontiguousarray(
                ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev, dtype=np.float64
            )
            k_wig_a(loc_rot, w_inv, w_col, loc_lev)


def _run_level_m2l_numpy_impl(
    self: Any, plan: Any, mp_lev: np.ndarray, loc_lev: np.ndarray
) -> None:
    """Pure-NumPy fallback for 6-cone ExpM2L (zero external JIT)."""
    ops = plan.ops
    n_b = int(mp_lev.shape[0])
    n_lam = int(ops.n_lam)
    n_ch = int(ops.n_ch)
    inv_b = float(1.0 / (4.0 * math.pi * ops.box_extent))
    for ax in range(3):
        cone_pos, cone_neg = 2 * ax, 2 * ax + 1
        has_pos = plan.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue
        if ax == 0:
            mp_f = mp_lev
        else:
            w_fwd = ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev
            mp_f = np.sum(w_fwd[None, :, :] * mp_lev[:, ops.w_col_dev], axis=1)
        ev_s = np.einsum(
            "jrc,brc->bjc", ops.rad_even_val_dev, mp_f[:, ops.rad_even_col_dev]
        )
        od_s = np.einsum(
            "jrc,brc->bjc", ops.rad_odd_val_dev, mp_f[:, ops.rad_odd_col_dev]
        )
        c_pos = ev_s + od_s
        c_neg = ev_s - od_s
        d_pos = np.zeros((n_b, n_lam, n_ch), dtype=np.float64)
        d_neg = np.zeros((n_b, n_lam, n_ch), dtype=np.float64)
        n_exp = int(ops.rule.mode_counts_by_axis[ax])
        rs = ops.ring_starts_dev[ax]
        for cone_id, c_buf, d_buf, is_act in (
            (cone_pos, c_pos, d_pos, has_pos),
            (cone_neg, c_neg, d_neg, has_neg),
        ):
            if not is_act:
                continue
            w_re = np.zeros((n_b, n_exp), dtype=np.float64)
            w_im = np.zeros((n_b, n_exp), dtype=np.float64)
            for j in range(n_lam):
                m0, m1 = int(rs[j]), int(rs[j + 1])
                w_re[:, m0:m1] = (
                    c_buf[:, j, ops.ch_re_idx_dev]
                    @ ops.az_m2e_re_dev[ax][:, m0:m1]
                )
                w_im[:, m0:m1] = (
                    c_buf[:, j, ops.ch_im_idx_dev]
                    @ ops.az_m2e_im_dev[ax][:, m0:m1]
                )
            w_c = w_re + 1j * w_im
            csr_c = plan.direct_cones[cone_id]
            phi_c = ops.shift_re_dev[cone_id] + 1j * ops.shift_im_dev[cone_id]
            v_c = np.zeros((n_b, n_exp), dtype=np.complex128)
            for t in range(n_b):
                j0, j1 = int(csr_c.starts_dev[t]), int(csr_c.starts_dev[t + 1])
                if j1 > j0:
                    v_c[t] = np.sum(
                        w_c[csr_c.sbox_dev[j0:j1]] * phi_c[csr_c.cid_dev[j0:j1]],
                        axis=0,
                    )
            v_re, v_im = v_c.real, v_c.imag
            im_mask = ops.ch_is_imag_dev != 0
            for j in range(n_lam):
                m0, m1 = int(rs[j]), int(rs[j + 1])
                az_j = ops.az_e2l_dev[ax][m0:m1]
                dr_r = v_re[:, m0:m1] @ az_j
                dr_i = v_im[:, m0:m1] @ az_j
                d_buf[:, j, :] = np.where(im_mask[None, :], dr_i, dr_r)
        comb = d_pos[:, :, ops.sh_to_ch_dev] + (
            ops.sh_z_par_dev[None, None, :] * d_neg[:, :, ops.sh_to_ch_dev]
        )
        loc_ax = inv_b * np.einsum("js,bjs->bs", ops.rad_e2l_val_dev, comb)
        if ax == 0:
            loc_lev += loc_ax
        else:
            w_inv = ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev
            loc_lev += np.sum(
                w_inv[None, :, :] * loc_ax[:, ops.w_col_dev], axis=1
            )


def _eval_irregular_sh_numpy_impl(
    self: Any, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, kappa_b: float
) -> np.ndarray:
    """Pure-NumPy irregular Schmidt solid harmonics matching C99 kernel."""
    from volumential.fmm.exp_m2l import (
        _scaled_spherical_kn_ratio,
        eval_real_spherical_harmonics,
    )

    s_mat, r = eval_real_spherical_harmonics(self.order, dx, dy, dz)
    inv_r = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)
    out = s_mat.copy()
    rn1 = inv_r.copy()
    for n in range(self.order + 1):
        rad = (
            rn1 * _scaled_spherical_kn_ratio(n, kappa_b * r)
            if kappa_b > 0.0
            else rn1
        )
        out[..., n * n : (n + 1) ** 2] *= rad[..., None]
        rn1 = rn1 * inv_r
    return out


def _eval_m2p_numpy_impl(
    self: Any, l3: CSRPairGroup, mpoles_all: np.ndarray, out: np.ndarray
) -> None:
    """Pure-NumPy fallback for adaptive List-3 M2P."""
    for g in range(int(l3.tgt_ids.size)):
        tl = int(l3.tgt_ids[g])
        t_pts = (
            self.tree.leaf_centers[tl][None, :]
            + self.tree.leaf_h[tl] * self._unit_pts
        )
        for ip in range(int(l3.group_starts[g]), int(l3.group_starts[g + 1])):
            sb = int(l3.src_ids[ip])
            sh = float(self.tree.box_h[sb])
            d = (t_pts - self.tree.box_centers[sb][None, :]) / sh
            o_sh = self._eval_irregular_sh_numpy(
                d[:, 0], d[:, 1], d[:, 2], self.kappa * sh
            )
            out[tl] += (_INV_4PI / sh) * (o_sh @ mpoles_all[sb])


def _eval_p2l_numpy_impl(
    self: Any, l4: CSRPairGroup, f_2d: np.ndarray, locals_all: np.ndarray
) -> None:
    """Pure-NumPy fallback for adaptive List-4 P2L."""
    for g in range(int(l4.tgt_ids.size)):
        tb = int(l4.tgt_ids[g])
        th = float(self.tree.box_h[tb])
        for ip in range(int(l4.group_starts[g]), int(l4.group_starts[g + 1])):
            sl = int(l4.src_ids[ip])
            sh = float(self.tree.leaf_h[sl])
            s_pts = self.tree.leaf_centers[sl][None, :] + sh * self._unit_pts
            d = (s_pts - self.tree.box_centers[tb][None, :]) / th
            o_sh = self._eval_irregular_sh_numpy(
                d[:, 0], d[:, 1], d[:, 2], self.kappa * th
            )
            qj = ((sh**3) * _INV_4PI / th) * self._unit_w * f_2d[sl]
            locals_all[tb] += qj @ o_sh
