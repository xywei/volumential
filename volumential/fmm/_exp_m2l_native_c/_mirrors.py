# SPDX-License-Identifier: MIT
"""Cached host mirrors for static 3D :mod:`exp_m2l` operators and plans."""

from __future__ import annotations

from typing import Any

import numpy as np
from loopty import Rows

from volumential.fmm.exp_m2l.plans import _MS_Y, _MS_Z
from volumential.fmm.pde_conforming._native_c import _cached_host_mirror
from volumential.fmm.taylor_m2l._native_c._mirrors import (
    _build_grp_child_scatter_rows,
    _h_arr,
    _h_dev_fields,
    _h_tuple,
    _HostObj,
)


_OPS_DEV_FIELDS = (
    "w_z2y", "w_z2x", "w_y2z", "w_x2z", "w_col", "rad_even_val", "rad_even_col",
    "rad_odd_val", "rad_odd_col", "ch_re_idx", "ch_im_idx", "ch_is_imag",
    "rad_e2l_val", "sh_to_ch", "sh_z_par",
)
_RSR_CYC_CSR = (
    ("c", "c"), ("ct", "ct"), ("tz", "tz"),
    ("tz_ev", "tz_l2l_ev"), ("tz_od", "tz_l2l_od"),
)
_RSR_DIAG_CSR = (
    ("dy_t", "dy_t"), ("dy", "dy"), ("z_m2m", "z_m2m"),
    ("z_l2l_ev", "z_l2l_ev"), ("z_l2l_od", "z_l2l_od"),
)
_HIER_DEV_FIELDS = (
    "child_ids", "child_valid", "parent_local_ids", "active_child_parent",
    "active_child_oct", "active_child_dst", "t_m2m", "t_l2l_val", "t_l2l_row",
)


def _pack_rad_half(
    n_ch: int, n_lam: int, sh_ch: np.ndarray, sh_zp: np.ndarray, sgn: float,
    col: np.ndarray, val: np.ndarray, rad_e2l: np.ndarray,
) -> tuple[Rows, np.ndarray, np.ndarray, np.ndarray]:
    dt, offs = rad_e2l.dtype, np.zeros(n_ch + 1, np.int32)
    shs, m2e, e2l = [], [], []
    for ch in range(n_ch):
        for ri, sh in enumerate(
            np.flatnonzero((sh_ch == ch) & (sh_zp * sgn > 0.0)).tolist()
        ):
            if int(col[ri, ch]) != sh:
                raise AssertionError(f"rad col mismatch at ch={ch}, r={ri}")
            shs.append(sh)
            m2e.append(val[:, ri, ch])
            e2l.append(rad_e2l[:, sh])
        offs[ch + 1] = len(shs)
    m2e_a = (
        np.ascontiguousarray(np.stack(m2e, 1), dt)
        if m2e else np.zeros((n_lam, 0), dt)
    )
    e2l_a = (
        np.ascontiguousarray(np.stack(e2l, 1), dt)
        if e2l else np.zeros((n_lam, 0), dt)
    )
    return (
        Rows(np.arange(len(shs), dtype=np.int32), offsets=offs),
        np.ascontiguousarray(shs, np.int32), m2e_a, e2l_a,
    )


def _mirror_exp_ops(queue: Any, ops: Any) -> _HostObj:
    def _build() -> _HostObj:
        rm_rows = tuple(
            Rows(
                _h_arr(queue, ops.ring_mode_idx_dev[ax]),
                offsets=_h_arr(queue, ops.ring_starts_dev[ax]),
            ) for ax in range(3)
        )
        f = _h_dev_fields(queue, ops, _OPS_DEV_FIELDS)
        n_sh, n_ch, n_lam = int(ops.n_sh), int(ops.n_ch), int(ops.n_lam)
        ch_re, ch_im = f["ch_re_idx"], f["ch_im_idx"]
        az_mr, az_mi, az_er, az_ei = [], [], [], []
        for ax in range(3):
            a_e2l = _h_arr(queue, ops.az_e2l_dev[ax])
            dt_a = a_e2l.dtype
            az_mr.append(
                np.ascontiguousarray(_h_arr(queue, ops.az_m2e_re_dev[ax]).T, dt_a)
            )
            az_mi.append(
                np.ascontiguousarray(_h_arr(queue, ops.az_m2e_im_dev[ax]).T, dt_a)
            )
            az_er.append(np.ascontiguousarray(a_e2l[:, ch_re], dt_a))
            az_ei.append(np.ascontiguousarray(a_e2l[:, ch_im], dt_a))
        ev_r, ev_sh, r_me, r_ee = _pack_rad_half(
            n_ch, n_lam, f["sh_to_ch"], f["sh_z_par"], 1.0,
            f["rad_even_col"], f["rad_even_val"], f["rad_e2l_val"],
        )
        od_r, od_sh, r_mo, r_eo = _pack_rad_half(
            n_ch, n_lam, f["sh_to_ch"], f["sh_z_par"], -1.0,
            f["rad_odd_col"], f["rad_odd_val"], f["rad_e2l_val"],
        )
        return _HostObj(
            order=int(ops.order), n_sh=n_sh, n_ch=n_ch, n_lam=n_lam,
            box_extent=float(ops.box_extent), kappa_b=float(ops.kappa_b),
            rule=ops.rule, ring_mode_rows=rm_rows, ev_id_rows=ev_r, od_id_rows=od_r,
            ev_sh_flat=ev_sh, od_sh_flat=od_sh, rad_m2e_ev=r_me, rad_m2e_od=r_mo,
            rad_e2l_ev=r_ee, rad_e2l_od=r_eo,
            shift_re=_h_tuple(queue, ops.shift_re_dev),
            shift_im=_h_tuple(queue, ops.shift_im_dev), az_m2e_re_pt=tuple(az_mr),
            az_m2e_im_pt=tuple(az_mi), az_e2l_re_pt=tuple(az_er),
            az_e2l_im_pt=tuple(az_ei), **f,
        )

    return _cached_host_mirror(ops, _build)


def _mirror_merge(queue: Any, mp: Any, fields: tuple[str, ...]) -> _HostObj | None:
    if mp is None:
        return None
    return _HostObj(
        n_src_slabs=int(mp.n_src_slabs), n_tgt_slabs=int(mp.n_tgt_slabs),
        **_h_dev_fields(queue, mp, fields),
    )


def _mirror_exp_level_m2l_plan(queue: Any, plan_lv: Any) -> _HostObj:
    return _cached_host_mirror(
        plan_lv, lambda: _HostObj(
            level=int(plan_lv.level), n_src_lev=int(plan_lv.n_src_lev),
            n_tgt_lev=int(plan_lv.n_tgt_lev),
            ops=_mirror_exp_ops(queue, plan_lv.ops),
            direct_cones=tuple(
                _HostObj(
                    starts=_h_arr(queue, c.starts_dev),
                    sbox=_h_arr(queue, c.sbox_dev),
                    cid=_h_arr(queue, c.cid_dev), n_pairs=int(c.n_pairs),
                ) for c in plan_lv.direct_cones
            ),
            merge_z_pos=_mirror_merge(queue, plan_lv.merge_z_pos, _MS_Z),
            merge_z_neg=_mirror_merge(queue, plan_lv.merge_z_neg, _MS_Z),
            merge_y_pos=_mirror_merge(queue, plan_lv.merge_y_pos, _MS_Y),
            merge_y_neg=_mirror_merge(queue, plan_lv.merge_y_neg, _MS_Y),
            n_total_pairs=int(plan_lv.n_total_pairs),
        ),
    )


def _mirror_exp_rsr_ops(rsr_ops: Any, dt: np.dtype[Any]) -> _HostObj:
    is_cyc = bool(getattr(rsr_ops, "is_cyclic", False))
    csr_kw: dict[str, Rows] = {}
    for dp, sp in (_RSR_CYC_CSR if is_cyc else _RSR_DIAG_CSR):
        o = np.ascontiguousarray(getattr(rsr_ops, f"{sp}_offs"), np.int32)
        c = np.ascontiguousarray(getattr(rsr_ops, f"{sp}_cols"), np.int32)
        v = np.ascontiguousarray(getattr(rsr_ops, f"{sp}_vals"), dt)
        csr_kw[f"{dp}_col"], csr_kw[f"{dp}_val"] = (
            Rows(c, offsets=o), Rows(v, offsets=o)
        )
    if is_cyc:
        return _HostObj(
            is_cyclic=True, sz_par=np.ascontiguousarray(rsr_ops.sz_par, np.int32),
            sz_sign=np.ascontiguousarray(rsr_ops.sz_sign, dt),
            half_pow=np.ascontiguousarray(rsr_ops.half_pow, dt), **csr_kw,
        )
    dk = np.ascontiguousarray(rsr_ops.dk_signs, dt)
    s_inv = np.ascontiguousarray(rsr_ops.s_inv, dt)
    oct_s = np.zeros((8, int(rsr_ops.n_sh)), dt)
    for k in range(4):
        oct_s[k], oct_s[k ^ 7] = dk[k], dk[k] * s_inv
    return _HostObj(
        is_cyclic=False, s_inv=s_inv, dk_signs=dk, oct_signs=oct_s,
        z_m2m_row_eo=np.ascontiguousarray(rsr_ops.z_m2m_row_eo, np.int32),
        rz_cos=np.ascontiguousarray(rsr_ops.rz_cos, dt),
        rz_sin=np.ascontiguousarray(rsr_ops.rz_sin, dt),
        rz_partner=np.ascontiguousarray(rsr_ops.rz_partner, np.int32),
        oct_pos_lut=np.array([0, 1, 2, 3], np.int32),
        oct_neg_lut=np.array([7, 6, 5, 4], np.int32),
        oct_to_k=np.array([0, 1, 2, 3, 3, 2, 1, 0], np.int32),
        oct_odd_sgn=np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dt),
        **csr_kw,
    )


def _build_cyclic_group_slots(
    active_child_parent: np.ndarray, active_child_oct: np.ndarray,
    active_child_dst: np.ndarray, n_parents: int, tile_p: int,
) -> tuple[Rows, Rows, Rows, Rows, Rows, Rows]:
    nm = (n_parents // tile_p) * tile_p
    md, mt, mo = _build_grp_child_scatter_rows(
        active_child_parent, active_child_oct, active_child_dst, 0, nm, tile_p
    )
    rd, rt, ro = _build_grp_child_scatter_rows(
        active_child_parent, active_child_oct, active_child_dst, nm, n_parents, 1
    )
    return md, mo, mt, rd, ro, rt


def _mirror_exp_hierarchy_plan(queue: Any, hplan: Any) -> _HostObj:
    def _build() -> _HostObj:
        f = _h_dev_fields(queue, hplan, _HIER_DEV_FIELDS)
        n_par = int(hplan.n_parents)
        use_rsr = bool(getattr(hplan, "use_rsr_m2m", False))
        rsr_raw = getattr(hplan, "rsr_ops", None)
        rsr_h = (
            _mirror_exp_rsr_ops(rsr_raw, np.dtype(f["child_valid"].dtype))
            if (use_rsr and rsr_raw is not None) else None
        )
        par_dst = par_oct = None
        if use_rsr and n_par > 0:
            par_dst, _, par_oct = _build_grp_child_scatter_rows(
                f["active_child_parent"], f["active_child_oct"],
                f["active_child_dst"], 0, n_par, 1,
            )
        cyc_c = {} if (use_rsr and rsr_h is not None and rsr_h.is_cyclic) else None
        return _HostObj(
            n_parents=n_par, n_active_children=int(hplan.n_active_children),
            use_rsr_m2m=use_rsr, rsr_ops=rsr_h, par_child_dst=par_dst,
            par_child_oct=par_oct, cyclic_slot_cache=cyc_c, **f,
        )

    return _cached_host_mirror(hplan, _build)
