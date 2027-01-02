# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
# pyright: reportUndefinedVariable=false
"""Cached host NumPy mirrors for Wave-11 :mod:`taylor_m2l` level plans & ops."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_host
from volumential.fmm.pde_conforming._native_c import _cached_host_mirror


class _HostObj:
    """Immutable attribute container for mirrored host operator & plan tables."""

    def __init__(self, **kw: Any) -> None:
        object.__setattr__(self, "__dict__", dict(kw))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)


_DirectConeHost = _MergeShiftBaseHost = _MergeShiftZHost = _HostObj
_MergeShiftYHost = _ExpConeOpsBaseHost = _MonomialOpsHost = _HostObj
_BesselOpsHost = _SVDConePairHost = _SVDOpsHost = _LevelM2LHost = _HostObj
_RSROpsHost = _HierarchyHost = _List34LevelHost = _List4Host = _HostObj


def _h_arr(queue: Any, arr: Any) -> np.ndarray:
    return np.ascontiguousarray(to_host(queue, arr))


def _h_arr_opt(queue: Any, arr: Any) -> np.ndarray | None:
    return None if arr is None else _h_arr(queue, arr)


def _h_tuple(queue: Any, seq: Any) -> tuple[np.ndarray, ...]:
    return tuple(_h_arr(queue, a) for a in seq)


def _h_opt_tuple(queue: Any, seq: Any) -> tuple[np.ndarray | None, ...]:
    return tuple(_h_arr_opt(queue, a) for a in seq)


def _h_rows(queue: Any, rows: Rows | None) -> Rows | None:
    return (
        None if rows is None
        else Rows(_h_arr(queue, rows.values), offsets=_h_arr(queue, rows.offsets))
    )


def _h_dev_fields(queue: Any, src: Any, names: tuple[str, ...]) -> dict[str, Any]:
    return {nm: _h_arr(queue, getattr(src, f"{nm}_dev")) for nm in names}


_SWAP_FIELDS = (
    "swap_z2y_val", "swap_z2y_col", "swap_z2x_val", "swap_z2x_col",
    "swap_y2z_t_val", "swap_y2z_t_col", "swap_x2z_t_val", "swap_x2z_t_col",
)
_EXP_CONE_TUPLE_FIELDS = (
    "ring_of_mode", "f_dd_pow", "dec_pow", "u_re_pow", "u_im_pow",
    "v_re_pow", "v_im_pow", "cid_du_abs", "cid_du_sgn",
    "cid_dv_abs", "cid_dv_sgn", "cid_dd3",
)
_MONO_DEV_FIELDS = (
    "c2f_val", "c2f_col", "f2c_val", "f2c_col", "lam_pows", "s_rho",
    "ch_bits_lsb", "m_bits_lsb", "r_valid_m", *_SWAP_FIELDS,
)
_BESSEL_DEV_FIELDS = (
    "w_ev0", "w_od0", "idx_ev", "idx_od", "e2t_w0", "e2t_cs", "e2t_m", "e2t_pz_sgn",
)
_TILED_BESSEL_NONE = (
    "tiled_ev_id", "tiled_od_id", "tiled_ev_mode_flat", "tiled_od_mode_flat",
    "tiled_rad_ev_val0", "tiled_rad_od_val0", "tiled_rad_e2t_ev0",
    "tiled_rad_e2t_od0", "tiled_ch_re_idx", "tiled_ch_im_idx",
)
_MS_COMMON_FIELDS = (
    "src_children", "src_valid", "merge_re", "merge_im",
    "slab_du_abs", "slab_du_sgn", "slab_dv_abs", "slab_dv_sgn", "slab_dd3",
)
_MS_Z_EXTRA = (
    "tgt_slab0", "tgt_slab1", "tgt_has1", "tgt_use_decay0",
    "tgt_xy_id", "decay_one", "split_xy_re", "split_xy_im",
)
_MS_Y_EXTRA = ("tgt_slab", "tgt_x_id", "split_x_re", "split_x_im")
_RSR_CSR_FIELDS = (
    ("wm", "wm"), ("wm_t", "wm_t"), ("wp", "wp"), ("wp_t", "wp_t"),
    *(
        (f"t{i}{s}", f"t{i}_{'m2m' if not s else s[1:]}")
        for i in (1, 2, 3) for s in ("", "_l2l_ev", "_l2l_od")
    ),
)
_HIER_DEV_FIELDS = (
    "child_ids", "child_valid", "parent_local_ids", "active_child_parent",
    "active_child_oct", "active_child_dst", "t_m2m", "t_l2l_val", "t_l2l_row",
)


def _precompute_e2e_phi(
    dec_pow: np.ndarray, u_re_pow: np.ndarray, u_im_pow: np.ndarray,
    v_re_pow: np.ndarray, v_im_pow: np.ndarray, cid_du_abs: np.ndarray,
    cid_du_sgn: np.ndarray, cid_dv_abs: np.ndarray, cid_dv_sgn: np.ndarray,
    cid_dd_idx: np.ndarray, dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    dv = np.asarray(dec_pow, np.float64)[cid_dd_idx]
    ur = np.asarray(u_re_pow, np.float64)[cid_du_abs]
    ui = (
        np.asarray(cid_du_sgn, np.float64)[:, None]
        * np.asarray(u_im_pow, np.float64)[cid_du_abs]
    )
    vr = np.asarray(v_re_pow, np.float64)[cid_dv_abs]
    vi = (
        np.asarray(cid_dv_sgn, np.float64)[:, None]
        * np.asarray(v_im_pow, np.float64)[cid_dv_abs]
    )
    return (
        np.ascontiguousarray(dv * (ur * vr - ui * vi), dtype),
        np.ascontiguousarray(dv * (ur * vi + ui * vr), dtype),
    )


def _mirror_exp_cone_common(
    queue: Any, dev: Any, d: int, n_m: int, dt: np.dtype[Any]
) -> dict[str, Any]:
    rule, m_arr = dev.ops.rule, np.arange(n_m, dtype=np.int64)
    ev_m, od_m = (m_arr & 1) == 0, (m_arr & 1) == 1
    bkeys = (
        "az_t2e_re_t", "az_t2e_im_t", "az_e2t_cos_re",
        "az_e2t_cos_im", "az_e2t_sin_re", "az_e2t_sin_im",
    )
    rm_rows: list[Rows] = []
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in bkeys}
    for ax in range(d):
        ne = int(rule.mode_counts_by_axis[ax])
        rm_rows.append(
            Rows(
                np.arange(ne, dtype=np.int32),
                offsets=np.ascontiguousarray(rule.ring_starts_by_axis[ax], np.int32),
            )
        )
        az_re, az_im = np.zeros((ne, 2 * n_m)), np.zeros((ne, 2 * n_m))
        c_re, c_im, s_re, s_im = (np.zeros((ne, n_m)) for _ in range(4))
        if d < 3:
            az_re[:, 0] = 1.0
            if n_m > 2:
                az_re[:, 2] = 1.0
            if n_m > 1:
                az_im[:, 1] = 1.0
            rw = np.asarray(rule.rad_weights, np.float64)
            c_re[:, 0] = rw
            if n_m > 1:
                c_im[:, 1] = rw
        else:
            phi = np.arctan2(
                np.asarray(rule.sin_phi_by_axis[ax], np.float64),
                np.asarray(rule.cos_phi_by_axis[ax], np.float64),
            )
            ang = phi[:, None] * m_arr[None, :].astype(np.float64)
            cm, sm = np.cos(ang), np.sin(ang)
            az_re[:, :n_m], az_re[:, n_m:] = (
                np.where(ev_m, cm, 0.0), np.where(ev_m, sm, 0.0)
            )
            az_im[:, :n_m], az_im[:, n_m:] = (
                np.where(od_m, cm, 0.0), np.where(od_m, sm, 0.0)
            )
            rom = np.asarray(rule.ring_of_mode_by_axis[ax], np.int64)
            rc = np.asarray(rule.ring_counts_by_axis[ax], np.float64)[rom]
            ws = (np.asarray(rule.rad_weights, np.float64)[rom] / rc)[:, None]
            c_re, c_im = np.where(ev_m, ws * cm, 0.0), np.where(od_m, ws * cm, 0.0)
            s_re, s_im = np.where(ev_m, ws * sm, 0.0), np.where(od_m, ws * sm, 0.0)
        for k, a in zip(
            bkeys, (az_re, az_im, c_re, c_im, s_re, s_im), strict=True
        ):
            buckets[k].append(np.ascontiguousarray(a, dt))

    tf = {
        nm: _h_tuple(queue, getattr(dev, f"{nm}_dev"))
        for nm in _EXP_CONE_TUPLE_FIELDS
    }
    phis = [
        _precompute_e2e_phi(
            *(tf[k][c // 2] for k in (
                "dec_pow", "u_re_pow", "u_im_pow", "v_re_pow", "v_im_pow"
            )),
            *(tf[k][c] for k in (
                "cid_du_abs", "cid_du_sgn", "cid_dv_abs", "cid_dv_sgn", "cid_dd3"
            )),
            dt,
        )
        for c in range(2 * d)
    ]
    phi_re, phi_im = zip(*phis, strict=True)
    return {
        "ops": dev.ops, "work_dtype": dt,
        "zero_mode": _h_arr(queue, dev.zero_mode_dev),
        **tf, "ring_mode_rows": tuple(rm_rows),
        **{k: tuple(v) for k, v in buckets.items()},
        "cone_phi_re": tuple(phi_re), "cone_phi_im": tuple(phi_im),
    }


def _mirror_monomial_ops(queue: Any, mdev: Any) -> _HostObj:
    def _build() -> _HostObj:
        dt, d, n_m = (
            np.dtype(mdev.work_dtype), len(mdev.ring_of_mode_dev), int(mdev.ops.n_m)
        )
        com = _mirror_exp_cone_common(queue, mdev, d, n_m, dt)
        if d < 3:
            ev_ch = [0, 2] if n_m > 2 else [0]
            od_ch = [1] if n_m > 1 else [0]
            ev_m, od_m = [0], ([1] if n_m > 1 else [0])
        else:
            ev_ch = list(range(0, n_m, 2)) + [n_m + m for m in range(2, n_m, 2)]
            od_ch = (
                list(range(1, n_m, 2)) + [n_m + m for m in range(1, n_m, 2)]
            ) or [0]
            ev_m, od_m = list(range(0, n_m, 2)), (list(range(1, n_m, 2)) or [0])
        ech, och, em, om = (
            np.ascontiguousarray(v, np.int32) for v in (ev_ch, od_ch, ev_m, od_m)
        )
        pk = lambda sk, idx: tuple(  # noqa: E731
            np.ascontiguousarray(a[:, idx], dt) for a in com[sk]
        )
        f = _h_dev_fields(queue, mdev, _MONO_DEV_FIELDS)
        lp64, sr64 = np.asarray(f["lam_pows"], np.float64), np.asarray(
            f["s_rho"], np.float64
        )
        ch_b, m_b = f["ch_bits_lsb"], f["m_bits_lsb"]
        n_lam, n_rad = int(lp64.shape[1]), int(f["r_valid_m"].shape[0])
        t2e_64, lp_r0 = np.ones((n_lam, 2 * n_m)), np.ones((n_lam, n_m))
        for bit in range(5):
            t2e_64[:, ch_b[bit] != 0] *= lp64[bit, :, None]
            lp_r0[:, m_b[bit] != 0] *= lp64[bit, :, None]
        lp_64 = np.zeros((n_lam, n_rad, n_m))
        lp_64[:, 0, :], rv64 = lp_r0, np.asarray(f["r_valid_m"], np.float64)
        for ri in range(1, n_rad):
            lp_64[:, ri, :] = lp_64[:, ri - 1, :] * lp64[1, :, None] * rv64[ri]
        e2t_w0_64 = np.transpose(lp_64[:, ::-1, :], (1, 0, 2))
        return _HostObj(
            **com, **f,
            lam2=np.ascontiguousarray(f["lam_pows"][1], dt),
            t2e_lm=np.ascontiguousarray(t2e_64, dt),
            t2e_lm_srho=np.ascontiguousarray(t2e_64 * sr64[:, None], dt),
            e2t_w0=np.ascontiguousarray(e2t_w0_64, dt),
            e2t_w1=np.ascontiguousarray(e2t_w0_64 * sr64[None, :, None], dt),
            even_ch_idx=ech, odd_ch_idx=och, even_m_idx=em, odd_m_idx=om,
            az_t2e_ev_t=pk("az_t2e_re_t", ech), az_t2e_od_t=pk("az_t2e_im_t", och),
            az_e2t_c_ev_t=pk("az_e2t_cos_re", em),
            az_e2t_s_ev_t=pk("az_e2t_sin_re", em),
            az_e2t_c_od_t=pk("az_e2t_cos_im", om),
            az_e2t_s_od_t=pk("az_e2t_sin_im", om),
        )

    return _cached_host_mirror(mdev, _build)


def _mirror_bessel_ops(queue: Any, bdev: Any) -> _HostObj:
    def _build() -> _HostObj:
        ops, dt = bdev.ops, np.dtype(bdev.work_dtype)
        d, n_m = len(bdev.ring_of_mode_dev), int(ops.n_m)
        com = _mirror_exp_cone_common(queue, bdev, d, n_m, dt)
        f = _h_dev_fields(queue, bdev, _BESSEL_DEV_FIELDS)
        pre_v, pre_c, post_v, post_c = (
            _h_opt_tuple(queue, getattr(bdev, k))
            for k in (
                "pre_val_dev_by_axis", "pre_col_dev_by_axis",
                "post_val_dev_by_axis", "post_col_dev_by_axis",
            )
        )
        w_ev0, w_od0, idx_ev, idx_od = (
            f["w_ev0"], f["w_od0"], f["idx_ev"], f["idx_od"]
        )
        e2t_w0, e2t_cs, e2t_m, e2t_pz = (
            f["e2t_w0"], f["e2t_cs"], f["e2t_m"], f["e2t_pz_sgn"]
        )
        can_t = bool(
            d == 3 and int(ops.n_gamma) == 2 and bool(ops.use_lz_decoupling)
            and int(e2t_w0.shape[0]) == 1 and int(e2t_w0.shape[2]) > 1
        )
        tkw: dict[str, Any] = {
            **dict.fromkeys(_TILED_BESSEL_NONE),
            "tiled_az_re_t": (), "tiled_az_im_t": (),
            "tiled_az_adj_re_t": (), "tiled_az_adj_im_t": (),
        }
        if can_t:
            n_ch_p, n_mb = 2 * n_m, int(e2t_w0.shape[2])
            mch = e2t_cs[0].astype(np.int64) * n_m + e2t_m[0].astype(np.int64)
            ev_o, od_o = np.zeros(n_ch_p + 1, np.int32), np.zeros(
                n_ch_p + 1, np.int32
            )
            ev_m, od_m, ev_t2e, od_t2e, ev_e2t, od_e2t = [], [], [], [], [], []
            for c in range(n_ch_p):
                ev_mp = {
                    int(idx_ev[r, c]): r for r in range(idx_ev.shape[0])
                    if float(np.max(np.abs(w_ev0[r, :, c]))) > 0.0
                }
                od_mp = {
                    int(idx_od[r, c]): r for r in range(idx_od.shape[0])
                    if float(np.max(np.abs(w_od0[r, :, c]))) > 0.0
                }
                for mu in range(n_mb):
                    if int(mch[mu]) != c:
                        continue
                    is_ev = float(e2t_pz[mu]) > 0.0
                    if (rs := (ev_mp if is_ev else od_mp).get(mu)) is not None:
                        (ev_m if is_ev else od_m).append(mu)
                        (ev_t2e if is_ev else od_t2e).append(
                            (w_ev0 if is_ev else w_od0)[rs, :, c]
                        )
                        (ev_e2t if is_ev else od_e2t).append(e2t_w0[0, :, mu])
                ev_o[c + 1], od_o[c + 1] = len(ev_m), len(od_m)
            ch_re = [
                cs * n_m + m for cs in (0, 1) for m in range(n_m)
                if (m & 1) == 0 and not (cs == 1 and m == 0)
            ]
            ch_im = [
                cs * n_m + m for cs in (0, 1) for m in range(n_m) if (m & 1) == 1
            ]
            if (
                not ev_m or not od_m or len(ev_m) + len(od_m) != n_mb
                or not ch_re or not ch_im
            ):
                can_t = False
            else:
                adj = lambda ck, sk, chs: tuple(  # noqa: E731
                    np.ascontiguousarray(np.column_stack([
                        (com[ck][ax] if ch // n_m == 0 else com[sk][ax])[:, ch % n_m]
                        for ch in chs
                    ]), dt)
                    for ax in range(d)
                )
                tkw.update(
                    tiled_ev_id=Rows(
                        np.arange(len(ev_m), dtype=np.int32), offsets=ev_o
                    ),
                    tiled_od_id=Rows(
                        np.arange(len(od_m), dtype=np.int32), offsets=od_o
                    ),
                    tiled_ev_mode_flat=np.ascontiguousarray(ev_m, np.int32),
                    tiled_od_mode_flat=np.ascontiguousarray(od_m, np.int32),
                    tiled_rad_ev_val0=np.ascontiguousarray(np.stack(ev_t2e, 1), dt),
                    tiled_rad_od_val0=np.ascontiguousarray(np.stack(od_t2e, 1), dt),
                    tiled_rad_e2t_ev0=np.ascontiguousarray(np.stack(ev_e2t, 1), dt),
                    tiled_rad_e2t_od0=np.ascontiguousarray(np.stack(od_e2t, 1), dt),
                    tiled_ch_re_idx=np.ascontiguousarray(ch_re, np.int32),
                    tiled_ch_im_idx=np.ascontiguousarray(ch_im, np.int32),
                    tiled_az_re_t=tuple(
                        np.ascontiguousarray(com["az_t2e_re_t"][ax][:, ch_re], dt)
                        for ax in range(d)
                    ),
                    tiled_az_im_t=tuple(
                        np.ascontiguousarray(com["az_t2e_im_t"][ax][:, ch_im], dt)
                        for ax in range(d)
                    ),
                    tiled_az_adj_re_t=adj("az_e2t_cos_re", "az_e2t_sin_re", ch_re),
                    tiled_az_adj_im_t=adj("az_e2t_cos_im", "az_e2t_sin_im", ch_im),
                )
        return _HostObj(
            **com, **f,
            w_ev1=_h_arr_opt(queue, bdev.w_ev1_dev),
            w_od1=_h_arr_opt(queue, bdev.w_od1_dev),
            e2t_w1=_h_arr_opt(queue, bdev.e2t_w1_dev),
            pre_val_by_axis=pre_v, pre_col_by_axis=pre_c,
            post_val_by_axis=post_v, post_col_by_axis=post_c,
            can_use_tiled_3d=can_t, **tkw,
        )

    return _cached_host_mirror(bdev, _build)


def _mirror_svd_ops(queue: Any, sdev: Any) -> _HostObj:
    def _build() -> _HostObj:
        dt = np.dtype(sdev.work_dtype)
        re_ks = ("v_h_pos_re", "v_h_neg_re", "u_t_pos_re", "u_t_neg_re",
                 "c_quad_t_re")
        im_ks = ("v_h_pos_im", "v_h_neg_im", "u_t_pos_im", "u_t_neg_im",
                 "c_quad_t_im")
        pairs = []
        for cp in sdev.cone_pair_dev:
            usx, usy = _h_arr(queue, cp.u_sx_dev), _h_arr(queue, cp.u_sy_dev)
            vsx, vsy = _h_arr(queue, cp.v_sx_dev), _h_arr(queue, cp.v_sy_dev)
            ones = np.ones_like(usx)
            pairs.append(_HostObj(
                rank=int(cp.rank),
                **{k: _h_arr(queue, getattr(cp, k)) for k in re_ks},
                **{k: _h_arr_opt(queue, getattr(cp, k)) for k in im_ks},
                u_sgn_lut=np.ascontiguousarray(
                    np.stack([ones, usx, usy, usx * usy], 0), dt
                ),
                v_sgn_lut=np.ascontiguousarray(
                    np.stack([ones, vsx, vsy, vsx * vsy], 0), dt
                ),
            ))
        cid_fxy = tuple(
            np.ascontiguousarray(
                (_h_arr(queue, fx) != 0).astype(np.int32)
                | ((_h_arr(queue, fy) != 0).astype(np.int32) << 1),
                np.int32,
            )
            for fx, fy in zip(sdev.cid_fx_dev, sdev.cid_fy_dev, strict=True)
        )
        return _HostObj(
            ops=sdev.ops, work_dtype=dt, extent_scale=float(sdev.extent_scale),
            cone_pair=tuple(pairs), cid_qid=_h_tuple(queue, sdev.cid_qid_dev),
            cid_fxy=cid_fxy, **_h_dev_fields(queue, sdev, _SWAP_FIELDS),
        )

    return _cached_host_mirror(sdev, _build)


def _mirror_merge(
    queue: Any, mp: Any, mh: _HostObj | None, ax: int, extra: tuple[str, ...]
) -> _HostObj | None:
    if mp is None:
        return None
    assert mh is not None
    sb_r, cd_r = _h_rows(queue, mp.slab_sbox_rows), _h_rows(queue, mp.slab_cid_rows)
    assert sb_r is not None and cd_r is not None
    f = _h_dev_fields(queue, mp, _MS_COMMON_FIELDS)
    pr, pi = _precompute_e2e_phi(
        mh.dec_pow[ax], mh.u_re_pow[ax], mh.u_im_pow[ax],
        mh.v_re_pow[ax], mh.v_im_pow[ax], f["slab_du_abs"], f["slab_du_sgn"],
        f["slab_dv_abs"], f["slab_dv_sgn"], f["slab_dd3"], np.dtype(mh.work_dtype),
    )
    return _HostObj(
        n_src_slabs=int(mp.n_src_slabs), n_tgt_slabs=int(mp.n_tgt_slabs),
        slab_sbox_rows=sb_r, slab_cid_rows=cd_r,
        slab_phi_re=pr, slab_phi_im=pi, **f, **_h_dev_fields(queue, mp, extra),
    )


def _mirror_level_m2l_plan(queue: Any, plan_lv: Any) -> _HostObj:
    def _build() -> _HostObj:
        mh = (
            _mirror_monomial_ops(queue, plan_lv.monomial_ops)
            if plan_lv.monomial_ops is not None else None
        )
        bh = (
            _mirror_bessel_ops(queue, plan_lv.bessel_ops)
            if getattr(plan_lv, "bessel_ops", None) is not None else None
        )
        eo = mh if mh is not None else bh
        return _HostObj(
            level=int(plan_lv.level), n_src_lev=int(plan_lv.n_src_lev),
            n_tgt_lev=int(plan_lv.n_tgt_lev), has_work=bool(plan_lv.has_work),
            monomial_ops=mh, bessel_ops=bh,
            svd_ops=(
                _mirror_svd_ops(queue, plan_lv.svd_ops)
                if plan_lv.svd_ops is not None else None
            ),
            direct_cones=tuple(
                _HostObj(
                    n_pairs=int(c.n_pairs),
                    pair_sbox_rows=_h_rows(queue, c.pair_sbox_rows),
                    pair_cid_rows=_h_rows(queue, c.pair_cid_rows),
                )
                for c in plan_lv.direct_cones
            ),
            all_cousins_sbox_rows=_h_rows(queue, plan_lv.all_cousins_sbox_rows),
            merge_z=tuple(
                _mirror_merge(queue, m, eo, 0, _MS_Z_EXTRA)
                for m in plan_lv.merge_z
            ),
            merge_y=tuple(
                _mirror_merge(queue, m, eo, 1, _MS_Y_EXTRA)
                for m in plan_lv.merge_y
            ),
        )

    return _cached_host_mirror(plan_lv, _build)


def _mirror_rsr_ops(rsr: Any, dt: np.dtype[Any]) -> _HostObj:
    cache = getattr(rsr, "_native_c_host_by_dt", None)
    if isinstance(cache, dict) and dt.str in cache:
        return cache[dt.str]
    kw: dict[str, Any] = {}
    for field, pfx in _RSR_CSR_FIELDS:
        offs = np.ascontiguousarray(getattr(rsr, f"{pfx}_offs"), np.int32)
        kw[f"{field}_col"] = Rows(
            np.ascontiguousarray(getattr(rsr, f"{pfx}_cols"), np.int32), offsets=offs
        )
        kw[f"{field}_val"] = Rows(
            np.ascontiguousarray(getattr(rsr, f"{pfx}_vals"), dt), offsets=offs
        )
    host = _HostObj(
        n_modes_mid=int(rsr.basis_mid.n_modes), **kw,
        ch_sz=np.ascontiguousarray(rsr.ch_sz, dt),
        mid_sz=np.ascontiguousarray(rsr.mid_sz, dt),
        mid_pz=np.ascontiguousarray(rsr.mid_pz, np.int32),
        par_pz=np.ascontiguousarray(rsr.par_pz, np.int32),
    )
    with contextlib.suppress(Exception):
        if not isinstance(cache, dict):
            cache = {}
            object.__setattr__(rsr, "_native_c_host_by_dt", cache)
        cache[dt.str] = host
    return host


def _build_grp_child_scatter_rows(
    act_p: np.ndarray, act_o: np.ndarray, act_d: np.ndarray,
    p_start: int, p_end: int, tile_p: int,
) -> tuple[Rows, Rows, Rows]:
    tp, n_g = int(tile_p), int(p_end - p_start) // int(tile_p)
    mask = (act_p >= p_start) & (act_p < p_end)
    offs = np.zeros(n_g + 1, dtype=np.int32)
    if np.any(mask):
        p_rel = act_p[mask] - p_start
        g_id = p_rel // tp
        order = np.argsort(g_id, kind="stable")
        np.cumsum(np.bincount(g_id[order], minlength=n_g), out=offs[1:])
        return tuple(
            Rows(np.ascontiguousarray(a, np.int32), offsets=offs)
            for a in (act_d[mask][order], (p_rel % tp)[order], act_o[mask][order])
        )  # type: ignore[return-value]
    empty = np.zeros(0, dtype=np.int32)
    return (Rows(empty, offsets=offs),) * 3


def _mirror_hierarchy_plan(queue: Any, hplan: Any) -> _HostObj:
    def _build() -> _HostObj:
        f = _h_dev_fields(queue, hplan, _HIER_DEV_FIELDS)
        rsr_raw = getattr(hplan, "rsr_ops", None)
        rsr_h = (
            _mirror_rsr_ops(rsr_raw, np.dtype(f["child_valid"].dtype))
            if rsr_raw is not None else None
        )
        ap, ao, ad = (
            f["active_child_parent"], f["active_child_oct"], f["active_child_dst"]
        )
        n_par, nb = int(hplan.n_parents), (int(hplan.n_parents) // 8) * 8
        g8 = (
            _build_grp_child_scatter_rows(ap, ao, ad, 0, nb, 8)
            if rsr_h is not None and n_par >= 8 else (None, None, None)
        )
        g1 = (
            _build_grp_child_scatter_rows(ap, ao, ad, nb, n_par, 1)
            if rsr_h is not None and (n_par % 8) > 0 else (None, None, None)
        )
        return _HostObj(
            parent_level=int(hplan.parent_level), child_level=int(hplan.child_level),
            n_parents=n_par, n_active_children=int(hplan.n_active_children), **f,
            par_xor=_h_arr_opt(queue, getattr(hplan, "par_xor_dev", None)),
            rsr_ops=rsr_h,
            grp_child_dst_bulk8=g8[0], grp_child_bi_bulk8=g8[1],
            grp_child_oct_bulk8=g8[2], grp_child_dst_tail1=g1[0],
            grp_child_bi_tail1=g1[1], grp_child_oct_tail1=g1[2],
        )

    return _cached_host_mirror(hplan, _build)


def _mirror_list34_level_plan(queue: Any, plan_lv: Any) -> _HostObj:
    def _build() -> _HostObj:
        ps, pc, psc = (
            _h_rows(queue, getattr(plan_lv, k))
            for k in ("pair_sbox_rows", "pair_case_rows", "pair_scale_rows")
        )
        assert ps is not None and pc is not None and psc is not None
        return _HostObj(
            n_tgt_boxes=int(plan_lv.n_tgt_boxes), n_pairs=int(plan_lv.n_pairs),
            case_mats_t_re=_h_arr(queue, plan_lv.case_mats_t_re_dev),
            case_mats_t_im=_h_arr_opt(queue, plan_lv.case_mats_t_im_dev),
            pair_sbox_rows=ps, pair_case_rows=pc, pair_scale_rows=psc,
            dst_idx=_h_arr(queue, plan_lv.dst_idx_dev),
            box_gidx=_h_arr_opt(queue, plan_lv.box_gidx_dev),
        )

    return _cached_host_mirror(plan_lv, _build)


def _mirror_list4_plan(queue: Any, plan_l4: Any) -> _HostObj:
    return _cached_host_mirror(
        plan_l4,
        lambda: _HostObj(
            n_src_boxes=int(plan_l4.n_src_boxes), n_cases=int(plan_l4.n_cases),
            src_gidx=_h_arr(queue, plan_l4.src_gidx_dev),
            level_plans=tuple(
                (int(lev), _mirror_list34_level_plan(queue, plv))
                for lev, plv in plan_l4.level_plans
            ),
        ),
    )
