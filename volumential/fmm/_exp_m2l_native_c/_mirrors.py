# SPDX-License-Identifier: MIT
"""Cached host mirrors for static 3D :mod:`exp_m2l` operators and plans."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from loopty import Rows

from volumential.fmm.taylor_m2l._native_c._mirrors import _h_arr


def _mirror_fields(
    queue: Any, src: Any, names: tuple[str, ...]
) -> dict[str, Any]:
    """Mirror ``<name>_dev`` attributes of *src* to host NumPy arrays."""
    return {nm: _h_arr(queue, getattr(src, f"{nm}_dev")) for nm in names}


@dataclass(frozen=True)
class _ExpDirectConeHost:
    """Host mirror of ``_DirectConeCSR``."""

    starts: np.ndarray
    sbox: np.ndarray
    cid: np.ndarray
    n_pairs: int


@dataclass(frozen=True)
class _ExpMergeShiftBaseHost:
    """Shared slab-merge and shift host mirror fields for z and y cones."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children: np.ndarray
    src_valid: np.ndarray
    merge_re: np.ndarray
    merge_im: np.ndarray
    slab_starts: np.ndarray
    slab_sbox: np.ndarray
    slab_cid: np.ndarray
    slab_phi_re: np.ndarray
    slab_phi_im: np.ndarray


@dataclass(frozen=True)
class _ExpMergeShiftZHost(_ExpMergeShiftBaseHost):
    """Host mirror of ``_MergeShiftZPlan``."""

    tgt_slab0: np.ndarray
    tgt_slab1: np.ndarray
    tgt_has1: np.ndarray
    tgt_use_decay0: np.ndarray
    tgt_xy_id: np.ndarray
    decay_one: np.ndarray
    split_xy_re: np.ndarray
    split_xy_im: np.ndarray


@dataclass(frozen=True)
class _ExpMergeShiftYHost(_ExpMergeShiftBaseHost):
    """Host mirror of ``_MergeShiftYPlan``."""

    tgt_slab: np.ndarray
    tgt_x_id: np.ndarray
    split_x_re: np.ndarray
    split_x_im: np.ndarray


@dataclass(frozen=True)
class _ExpOpsHost:
    """Host mirror of ``_LevelM2LDeviceOps``."""

    order: int
    n_sh: int
    n_ch: int
    n_lam: int
    box_extent: float
    kappa_b: float
    rule: Any
    w_z2y: np.ndarray
    w_z2x: np.ndarray
    w_y2z: np.ndarray
    w_x2z: np.ndarray
    w_col: np.ndarray
    rad_even_val: np.ndarray
    rad_even_col: np.ndarray
    rad_odd_val: np.ndarray
    rad_odd_col: np.ndarray
    ch_re_idx: np.ndarray
    ch_im_idx: np.ndarray
    ch_is_imag: np.ndarray
    rad_e2l_val: np.ndarray
    sh_to_ch: np.ndarray
    sh_z_par: np.ndarray
    ring_of_mode: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_mode_rows: tuple[Rows, Rows, Rows]
    az_m2e_re_t: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_t: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_re: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_im: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_re_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_re_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_re_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_im_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_re_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_im_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    ev_id_rows: Rows
    od_id_rows: Rows
    ev_sh_flat: np.ndarray
    od_sh_flat: np.ndarray
    rad_m2e_ev: np.ndarray
    rad_m2e_od: np.ndarray
    rad_e2l_ev: np.ndarray
    rad_e2l_od: np.ndarray
    shift_re: tuple[np.ndarray, ...]
    shift_im: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _ExpLevelM2LHost:
    """Host mirror of ``_LevelM2LPlan``."""

    level: int
    n_src_lev: int
    n_tgt_lev: int
    ops: _ExpOpsHost
    direct_cones: tuple[_ExpDirectConeHost, ...]
    merge_z_pos: _ExpMergeShiftZHost | None
    merge_z_neg: _ExpMergeShiftZHost | None
    merge_y_pos: _ExpMergeShiftYHost | None
    merge_y_neg: _ExpMergeShiftYHost | None
    n_total_pairs: int


@dataclass(frozen=True)
class _ExpRSRHost:
    """Host mirror of :class:`~volumential.fmm.exp_m2l.ExpRSROperators`."""

    is_cyclic: bool
    dy_t_col: Rows
    dy_t_val: Rows
    dy_col: Rows
    dy_val: Rows
    z_m2m_col: Rows
    z_m2m_val: Rows
    z_m2m_row_eo: np.ndarray
    z_l2l_ev_col: Rows
    z_l2l_ev_val: Rows
    z_l2l_od_col: Rows
    z_l2l_od_val: Rows
    rz_cos: np.ndarray
    rz_sin: np.ndarray
    rz_partner: np.ndarray
    s_inv: np.ndarray
    dk_signs: np.ndarray
    oct_signs: np.ndarray
    oct_pos_lut: np.ndarray
    oct_neg_lut: np.ndarray
    oct_to_k: np.ndarray
    oct_odd_sgn: np.ndarray
    c_col: Rows
    c_val: Rows
    ct_col: Rows
    ct_val: Rows
    tz_col: Rows
    tz_val: Rows
    tz_ev_col: Rows
    tz_ev_val: Rows
    tz_od_col: Rows
    tz_od_val: Rows
    sz_par: np.ndarray
    sz_sign: np.ndarray
    half_pow: np.ndarray


@dataclass(frozen=True)
class _ExpHierarchyHost:
    """Host mirror of ``_LevelHierarchyPlan``."""

    n_parents: int
    n_active_children: int
    child_ids: np.ndarray
    child_valid: np.ndarray
    parent_local_ids: np.ndarray
    active_child_parent: np.ndarray
    active_child_oct: np.ndarray
    active_child_dst: np.ndarray
    t_m2m: np.ndarray
    t_l2l_val: np.ndarray
    t_l2l_row: np.ndarray
    use_rsr_m2m: bool = False
    rsr_ops: _ExpRSRHost | None = None
    par_child_dst: Rows | None = None
    par_child_oct: Rows | None = None
    cyclic_slot_cache: (
        dict[int, tuple[Rows, Rows, Rows, Rows, Rows, Rows]] | None
    ) = None


def _mirror_exp_ops(queue: Any, ops: Any) -> _ExpOpsHost:
    """Build and cache host mirror of ``_LevelM2LDeviceOps``."""
    if (cached := getattr(ops, "_native_c_host", None)) is not None:
        return cached
    rom = tuple(_h_arr(queue, a) for a in ops.ring_of_mode_dev)
    rm_rows = tuple(
        Rows(
            _h_arr(queue, ops.ring_mode_idx_dev[ax]),
            offsets=_h_arr(queue, ops.ring_starts_dev[ax]),
        )
        for ax in range(3)
    )
    f = _mirror_fields(
        queue,
        ops,
        (
            "w_z2y",
            "w_z2x",
            "w_y2z",
            "w_x2z",
            "w_col",
            "rad_even_val",
            "rad_even_col",
            "rad_odd_val",
            "rad_odd_col",
            "ch_re_idx",
            "ch_im_idx",
            "ch_is_imag",
            "rad_e2l_val",
            "sh_to_ch",
            "sh_z_par",
        ),
    )
    n_sh, n_ch, n_lam = int(ops.n_sh), int(ops.n_ch), int(ops.n_lam)
    ch_re, ch_im, is_im = f["ch_re_idx"], f["ch_im_idx"], f["ch_is_imag"] != 0
    az_keys = (
        "m2e_re_t",
        "m2e_im_t",
        "e2l_re",
        "e2l_im",
        "m2e_re_p",
        "m2e_im_p",
        "m2e_re_pt",
        "m2e_im_pt",
        "e2l_re_p",
        "e2l_im_p",
        "e2l_re_pt",
        "e2l_im_pt",
    )
    az: dict[str, list[np.ndarray]] = {k: [] for k in az_keys}
    for ax in range(3):
        a_re, a_im, a_e2l = (
            _h_arr(queue, ops.az_m2e_re_dev[ax]),
            _h_arr(queue, ops.az_m2e_im_dev[ax]),
            _h_arr(queue, ops.az_e2l_dev[ax]),
        )
        dt_a = a_e2l.dtype
        re_full = np.zeros((int(a_e2l.shape[0]), n_ch), dtype=dt_a)
        im_full = np.zeros_like(re_full)
        re_full[:, ch_re], im_full[:, ch_im] = a_re.T, a_im.T
        e2l_re_pt = np.ascontiguousarray(a_e2l[:, ch_re], dtype=dt_a)
        e2l_im_pt = np.ascontiguousarray(a_e2l[:, ch_im], dtype=dt_a)
        for k, v in (
            ("m2e_re_t", re_full),
            ("m2e_im_t", im_full),
            ("e2l_re", np.where(is_im[None, :], 0.0, a_e2l)),
            ("e2l_im", np.where(is_im[None, :], a_e2l, 0.0)),
            ("m2e_re_p", a_re),
            ("m2e_im_p", a_im),
            ("m2e_re_pt", a_re.T),
            ("m2e_im_pt", a_im.T),
            ("e2l_re_pt", e2l_re_pt),
            ("e2l_im_pt", e2l_im_pt),
            ("e2l_re_p", e2l_re_pt.T),
            ("e2l_im_p", e2l_im_pt.T),
        ):
            az[k].append(np.ascontiguousarray(v, dtype=dt_a))

    ev_off, od_off = (
        np.zeros(n_ch + 1, dtype=np.int32),
        np.zeros(n_ch + 1, dtype=np.int32),
    )
    ev_sh, od_sh, m2e_ev, m2e_od, e2l_ev, e2l_od = [], [], [], [], [], []
    sh_to_ch, sh_z_par, rad_e2l = f["sh_to_ch"], f["sh_z_par"], f["rad_e2l_val"]
    for ch in range(n_ch):
        for sh_ids, col_arr, val_arr, sh_dst, m2e_dst, e2l_dst in (
            (
                [
                    s
                    for s in range(n_sh)
                    if int(sh_to_ch[s]) == ch and float(sh_z_par[s]) > 0.0
                ],
                f["rad_even_col"],
                f["rad_even_val"],
                ev_sh,
                m2e_ev,
                e2l_ev,
            ),
            (
                [
                    s
                    for s in range(n_sh)
                    if int(sh_to_ch[s]) == ch and float(sh_z_par[s]) < 0.0
                ],
                f["rad_odd_col"],
                f["rad_odd_val"],
                od_sh,
                m2e_od,
                e2l_od,
            ),
        ):
            for r_i, sh in enumerate(sh_ids):
                if int(col_arr[r_i, ch]) != sh:
                    raise AssertionError(
                        f"rad col mismatch at ch={ch}, r={r_i}: "
                        f"expected {sh}, got {int(col_arr[r_i, ch])}"
                    )
                sh_dst.append(sh)
                m2e_dst.append(val_arr[:, r_i, ch])
                e2l_dst.append(rad_e2l[:, sh])
        ev_off[ch + 1], od_off[ch + 1] = len(ev_sh), len(od_sh)

    dt_rad = rad_e2l.dtype

    def _stk(cols: list[np.ndarray]) -> np.ndarray:
        return (
            np.ascontiguousarray(np.stack(cols, axis=1), dtype=dt_rad)
            if cols
            else np.zeros((n_lam, 0), dtype=dt_rad)
        )

    az_kw: dict[str, Any] = {
        f"az_{k}": (az[k][0], az[k][1], az[k][2]) for k in az_keys
    }
    host = _ExpOpsHost(
        order=int(ops.order),
        n_sh=n_sh,
        n_ch=n_ch,
        n_lam=n_lam,
        box_extent=float(ops.box_extent),
        kappa_b=float(ops.kappa_b),
        rule=ops.rule,
        ring_of_mode=(rom[0], rom[1], rom[2]),
        ring_mode_rows=(rm_rows[0], rm_rows[1], rm_rows[2]),
        ev_id_rows=Rows(np.arange(len(ev_sh), dtype=np.int32), offsets=ev_off),
        od_id_rows=Rows(np.arange(len(od_sh), dtype=np.int32), offsets=od_off),
        ev_sh_flat=np.ascontiguousarray(ev_sh, dtype=np.int32),
        od_sh_flat=np.ascontiguousarray(od_sh, dtype=np.int32),
        rad_m2e_ev=_stk(m2e_ev),
        rad_m2e_od=_stk(m2e_od),
        rad_e2l_ev=_stk(e2l_ev),
        rad_e2l_od=_stk(e2l_od),
        shift_re=tuple(_h_arr(queue, a) for a in ops.shift_re_dev),
        shift_im=tuple(_h_arr(queue, a) for a in ops.shift_im_dev),
        **f,
        **az_kw,
    )
    with contextlib.suppress(Exception):
        object.__setattr__(ops, "_native_c_host", host)
    return host


_MS_BASE_FIELDS = (
    "src_children",
    "src_valid",
    "merge_re",
    "merge_im",
    "slab_starts",
    "slab_sbox",
    "slab_cid",
    "slab_phi_re",
    "slab_phi_im",
)


def _mirror_exp_merge_z(queue: Any, mz: Any) -> _ExpMergeShiftZHost | None:
    """Mirror a z-axis merge-shift plan to host NumPy arrays."""
    if mz is None:
        return None
    extra = (
        "tgt_slab0",
        "tgt_slab1",
        "tgt_has1",
        "tgt_use_decay0",
        "tgt_xy_id",
        "decay_one",
        "split_xy_re",
        "split_xy_im",
    )
    return _ExpMergeShiftZHost(
        n_src_slabs=int(mz.n_src_slabs),
        n_tgt_slabs=int(mz.n_tgt_slabs),
        **_mirror_fields(queue, mz, _MS_BASE_FIELDS + extra),
    )


def _mirror_exp_merge_y(queue: Any, my: Any) -> _ExpMergeShiftYHost | None:
    """Mirror a y-axis merge-shift plan to host NumPy arrays."""
    if my is None:
        return None
    extra = ("tgt_slab", "tgt_x_id", "split_x_re", "split_x_im")
    return _ExpMergeShiftYHost(
        n_src_slabs=int(my.n_src_slabs),
        n_tgt_slabs=int(my.n_tgt_slabs),
        **_mirror_fields(queue, my, _MS_BASE_FIELDS + extra),
    )


def _mirror_exp_level_m2l_plan(queue: Any, plan_lv: Any) -> _ExpLevelM2LHost:
    """Build and cache host mirror of ``_LevelM2LPlan``."""
    if (cached := getattr(plan_lv, "_native_c_host", None)) is not None:
        return cached
    host = _ExpLevelM2LHost(
        level=int(plan_lv.level),
        n_src_lev=int(plan_lv.n_src_lev),
        n_tgt_lev=int(plan_lv.n_tgt_lev),
        ops=_mirror_exp_ops(queue, plan_lv.ops),
        direct_cones=tuple(
            _ExpDirectConeHost(
                starts=_h_arr(queue, c.starts_dev),
                sbox=_h_arr(queue, c.sbox_dev),
                cid=_h_arr(queue, c.cid_dev),
                n_pairs=int(c.n_pairs),
            )
            for c in plan_lv.direct_cones
        ),
        merge_z_pos=_mirror_exp_merge_z(queue, plan_lv.merge_z_pos),
        merge_z_neg=_mirror_exp_merge_z(queue, plan_lv.merge_z_neg),
        merge_y_pos=_mirror_exp_merge_y(queue, plan_lv.merge_y_pos),
        merge_y_neg=_mirror_exp_merge_y(queue, plan_lv.merge_y_neg),
        n_total_pairs=int(plan_lv.n_total_pairs),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(plan_lv, "_native_c_host", host)
    return host


def _csr_pair(
    cols: Any, vals: Any, offs: Any, dt: np.dtype[Any]
) -> tuple[Rows, Rows]:
    """Build a ``(col_rows, val_rows)`` pair sharing CSR offsets."""
    o = np.ascontiguousarray(offs, dtype=np.int32)
    return Rows(np.ascontiguousarray(cols, dtype=np.int32), offsets=o), Rows(
        np.ascontiguousarray(vals, dtype=dt), offsets=o
    )


def _mirror_exp_rsr_ops(rsr_ops: Any, dt: np.dtype[Any]) -> _ExpRSRHost:
    """Cast :class:`ExpRSROperators` tables into contiguous host ``Rows``/arrays."""
    is_cyclic = bool(getattr(rsr_ops, "is_cyclic", False))
    dk = np.ascontiguousarray(rsr_ops.dk_signs, dtype=dt)
    s_inv = np.ascontiguousarray(rsr_ops.s_inv, dtype=dt)
    oct_signs = np.zeros((8, int(rsr_ops.n_sh)), dtype=dt)
    if not is_cyclic:
        for k in range(4):
            oct_signs[k], oct_signs[k ^ 7] = dk[k], dk[k] * s_inv
    csr_kw: dict[str, Rows] = {}
    for dst_pfx, src_pfx in (
        ("dy_t", "dy_t"),
        ("dy", "dy"),
        ("z_m2m", "z_m2m"),
        ("z_l2l_ev", "z_l2l_ev"),
        ("z_l2l_od", "z_l2l_od"),
        ("c", "c"),
        ("ct", "ct"),
        ("tz", "tz"),
        ("tz_ev", "tz_l2l_ev"),
        ("tz_od", "tz_l2l_od"),
    ):
        c_r, v_r = _csr_pair(
            getattr(rsr_ops, f"{src_pfx}_cols"),
            getattr(rsr_ops, f"{src_pfx}_vals"),
            getattr(rsr_ops, f"{src_pfx}_offs"),
            dt,
        )
        csr_kw[f"{dst_pfx}_col"], csr_kw[f"{dst_pfx}_val"] = c_r, v_r
    return _ExpRSRHost(
        is_cyclic=is_cyclic,
        z_m2m_row_eo=np.ascontiguousarray(rsr_ops.z_m2m_row_eo, dtype=np.int32),
        rz_cos=np.ascontiguousarray(rsr_ops.rz_cos, dtype=dt),
        rz_sin=np.ascontiguousarray(rsr_ops.rz_sin, dtype=dt),
        rz_partner=np.ascontiguousarray(rsr_ops.rz_partner, dtype=np.int32),
        s_inv=s_inv,
        dk_signs=dk,
        oct_signs=np.ascontiguousarray(oct_signs, dtype=dt),
        oct_pos_lut=np.array([0, 1, 2, 3], dtype=np.int32),
        oct_neg_lut=np.array([7, 6, 5, 4], dtype=np.int32),
        oct_to_k=np.array([0, 1, 2, 3, 3, 2, 1, 0], dtype=np.int32),
        oct_odd_sgn=np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=dt),
        sz_par=np.ascontiguousarray(rsr_ops.sz_par, dtype=np.int32),
        sz_sign=np.ascontiguousarray(rsr_ops.sz_sign, dtype=dt),
        half_pow=np.ascontiguousarray(rsr_ops.half_pow, dtype=dt),
        **csr_kw,
    )


def _build_cyclic_group_slots(
    active_child_parent: np.ndarray,
    active_child_oct: np.ndarray,
    active_child_dst: np.ndarray,
    n_parents: int,
    tile_p: int,
) -> tuple[Rows, Rows, Rows, Rows, Rows, Rows]:
    """Build per-group CSR ``(dst, oct, tp)`` for main and remainder groups."""
    n_g = n_parents // tile_p
    n_main = n_g * tile_p

    def _pack(
        mask: np.ndarray, p_base: int, n_groups: int, tp_w: int
    ) -> tuple[Rows, Rows, Rows]:
        if n_groups == 0 or not np.any(mask):
            ev, eo = (
                np.zeros(0, dtype=np.int32),
                np.zeros(n_groups + 1, dtype=np.int32),
            )
            return Rows(ev, offsets=eo), Rows(ev, offsets=eo), Rows(ev, offsets=eo)
        p_loc = active_child_parent[mask] - p_base
        grp = p_loc // tp_w
        ord_i = np.argsort(grp, kind="stable")
        offs = np.zeros(n_groups + 1, dtype=np.int32)
        np.cumsum(np.bincount(grp[ord_i], minlength=n_groups), out=offs[1:])
        return (
            Rows(
                np.ascontiguousarray(active_child_dst[mask][ord_i], dtype=np.int32),
                offsets=offs,
            ),
            Rows(
                np.ascontiguousarray(active_child_oct[mask][ord_i], dtype=np.int32),
                offsets=offs,
            ),
            Rows(
                np.ascontiguousarray((p_loc - grp * tp_w)[ord_i], dtype=np.int32),
                offsets=offs,
            ),
        )

    return (
        *_pack(active_child_parent < n_main, 0, n_g, tile_p),
        *_pack(active_child_parent >= n_main, n_main, n_parents - n_main, 1),
    )


def _mirror_exp_hierarchy_plan(queue: Any, hplan: Any) -> _ExpHierarchyHost:
    """Build and cache host mirror of ``_LevelHierarchyPlan``."""
    if (cached := getattr(hplan, "_native_c_host", None)) is not None:
        return cached
    f = _mirror_fields(
        queue,
        hplan,
        (
            "child_ids",
            "child_valid",
            "parent_local_ids",
            "active_child_parent",
            "active_child_oct",
            "active_child_dst",
            "t_m2m",
            "t_l2l_val",
            "t_l2l_row",
        ),
    )
    n_parents = int(hplan.n_parents)
    use_rsr = bool(getattr(hplan, "use_rsr_m2m", False))
    rsr_raw = getattr(hplan, "rsr_ops", None)
    rsr_host = (
        _mirror_exp_rsr_ops(rsr_raw, np.dtype(f["child_valid"].dtype))
        if (use_rsr and rsr_raw is not None)
        else None
    )
    par_child_dst = par_child_oct = None
    if use_rsr and n_parents > 0:
        ord_p = np.argsort(f["active_child_parent"], kind="stable")
        offs = np.zeros(n_parents + 1, dtype=np.int32)
        np.cumsum(
            np.bincount(f["active_child_parent"][ord_p], minlength=n_parents),
            out=offs[1:],
        )
        par_child_dst = Rows(
            np.ascontiguousarray(f["active_child_dst"][ord_p], dtype=np.int32),
            offsets=offs,
        )
        par_child_oct = Rows(
            np.ascontiguousarray(f["active_child_oct"][ord_p], dtype=np.int32),
            offsets=offs,
        )
    host = _ExpHierarchyHost(
        n_parents=n_parents,
        n_active_children=int(hplan.n_active_children),
        use_rsr_m2m=use_rsr,
        rsr_ops=rsr_host,
        par_child_dst=par_child_dst,
        par_child_oct=par_child_oct,
        cyclic_slot_cache={}
        if (use_rsr and rsr_host is not None and rsr_host.is_cyclic)
        else None,
        **f,
    )
    with contextlib.suppress(Exception):
        object.__setattr__(hplan, "_native_c_host", host)
    return host
