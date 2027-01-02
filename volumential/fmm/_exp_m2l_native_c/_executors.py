# SPDX-License-Identifier: MIT
"""Native-C & OpenCL stage executors for 3D :mod:`exp_m2l`."""

from __future__ import annotations

import contextlib
import math
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from loopty import Rows

from volumential._runtime.device import collect_events, inner_opencl_context
from volumential._runtime.native_c_backend import (
    DIRECT_CALLS,
    DirectCalls,
    HostScratchPool,
)
from volumential.fmm._exp_m2l_native_c import (
    _bundle as _bd,
    _kernels_m2l as _km,
    _kernels_rsr as _kr,
    _mirrors as _mr,
)
from volumential.fmm.taylor_m2l._native_c._executors import _run_e2e_fp16_or_full
from volumential.fmm.taylor_m2l.kernels._launch import _require_pyopencl_array


def _attrs(obj: Any, names: str) -> dict[str, Any]:
    return {k: getattr(obj, k) for k in names.split()}


def _run_exp_e2e_csr_native_c(
    w_re: np.ndarray, w_im: np.ndarray, phi_re: np.ndarray, phi_im: np.ndarray,
    starts: np.ndarray, sbox: np.ndarray, cid: np.ndarray,
    v_re: np.ndarray, v_im: np.ndarray, *, use_fp16_storage: bool,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    if v_re.size == 0:
        return
    if sbox.size == 0:
        calls.zero(v_re)
        calls.zero(v_im)
        return
    _run_e2e_fp16_or_full(
        w_re, w_im, {
            "phi_re": phi_re, "phi_im": phi_im, "v_re": v_re, "v_im": v_im,
            "pair_sbox": Rows(sbox, offsets=starts),
            "pair_cid": Rows(cid, offsets=starts),
        },
        _bd._get_bundle("core", np.dtype(v_re.dtype).str)["e2e_csr"],
        _bd._get_bundle("core", "<f4")["e2e_fp16"] if use_fp16_storage else None,
        use_fp16=use_fp16_storage, calls=calls,
    )


def run_exp_p2m_native_c(
    src_weights: np.ndarray, box_gidx: np.ndarray, p2m_mat: np.ndarray,
    dst_idx: np.ndarray, mpole: np.ndarray,
) -> None:
    """Run ``exp_p2m_volume_kernel`` directly on host NumPy buffers."""
    if box_gidx.size > 0 and mpole.size > 0:
        _bd._get_bundle("core", np.dtype(mpole.dtype).str)["p2m"](
            src_weights=src_weights, box_gidx=box_gidx, p2m_mat=p2m_mat,
            dst_idx=dst_idx, mpole=mpole,
        )


def _run_wh(
    queue: Any, hplan_dev: Any, wh_signs: np.ndarray, src: np.ndarray,
    dst: np.ndarray, pool: HostScratchPool, calls: DirectCalls, *,
    par_xor: np.ndarray | None = None,
) -> None:
    hp, up = _mr._mirror_exp_hierarchy_plan(queue, hplan_dev), par_xor is not None
    if hp.n_parents == 0 or (not up and hp.n_active_children == 0):
        return
    dt = np.dtype(dst.dtype)
    buf = pool.get(
        "exp_wh_buf" if up else "exp_wh_loc", (hp.n_parents, 8, dst.shape[1]), dt
    )
    wh = _bd._get_bundle("wh", dt.str)
    if up:
        calls.on(wh["wh_fwd"])(
            mpole_child=src, child_ids=hp.child_ids, child_valid=hp.child_valid,
            wh_signs=wh_signs, wh_buf=buf,
        )
        calls.on(wh["m2m_acc"])(
            wh_buf=buf, t_m2m=hp.t_m2m, par_xor=par_xor,
            dst_parent=hp.parent_local_ids, mpole_parent=dst,
        )
    else:
        calls.on(wh["l2l"])(
            loc_parent=src, src_parent=hp.parent_local_ids,
            t_l2l_val=hp.t_l2l_val, t_l2l_row=hp.t_l2l_row, wh_loc=buf,
        )
        calls.on(wh["wh_bwd"])(
            wh_loc=buf, wh_signs=wh_signs,
            child_parent_idx=hp.active_child_parent,
            child_oct=hp.active_child_oct, child_dst=hp.active_child_dst,
            loc_child=dst,
        )


def run_exp_m2m_native_c(
    queue: Any, hplan_dev: Any, wh_signs: np.ndarray, par_xor: np.ndarray,
    mp_child: np.ndarray, mp_parent: np.ndarray, scratch_pool: HostScratchPool,
    *, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run 8-point octant Walsh--Hadamard M2M directly on host NumPy buffers."""
    _run_wh(
        queue, hplan_dev, wh_signs, mp_child, mp_parent, scratch_pool, calls,
        par_xor=par_xor,
    )


def run_exp_l2l_native_c(
    queue: Any, hplan_dev: Any, wh_signs: np.ndarray,
    loc_parent: np.ndarray, loc_child: np.ndarray, scratch_pool: HostScratchPool,
    *, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run 8-point octant Walsh--Hadamard L2L directly on host NumPy buffers."""
    _run_wh(queue, hplan_dev, wh_signs, loc_parent, loc_child, scratch_pool, calls)


def _run_exp_rsr_native_c(
    queue: Any, hplan_dev: Any, src: np.ndarray, dst: np.ndarray, *,
    is_m2m: bool, calls: DirectCalls,
) -> None:
    hp = _mr._mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hp.n_parents == 0 or (not is_m2m and hp.n_active_children == 0):
        return
    rsr, dt, n_sh = hp.rsr_ops, np.dtype(dst.dtype), int(dst.shape[1])
    assert rsr is not None

    def _fb() -> None:
        calls.do_not_keep()
        from volumential.fmm import exp_m2l as _em

        if is_m2m:
            _em.apply_exp_rsr_m2m_numpy(
                hplan_dev.rsr_ops, src, hp.child_ids, hp.child_valid,
                hp.parent_local_ids, dst,
            )
        else:
            _em.apply_exp_rsr_l2l_numpy(
                hplan_dev.rsr_ops, src, hp.parent_local_ids, hp.active_child_parent,
                hp.active_child_oct, hp.active_child_dst, dst,
            )

    if rsr.is_cyclic:
        if (cap_tp := _km._select_cyclic_sh_cap(n_sh)) is None:
            return _fb()
        max_sh, tp = cap_tp
        n_par = hp.n_parents
        n_g, n_main = n_par // tp, (n_par // tp) * tp
        spans = (
            (slice(0, n_main), n_g, tp),
            (slice(n_main, n_par), n_par - n_main, 1),
        )
        if is_m2m:
            com = {
                "mpole_child": src, "mpole_parent": dst,
                **_attrs(rsr, "tz_col tz_val c_col c_val sz_par sz_sign half_pow"),
            }
            sl_ex: tuple[Any, ...] = (None, None)
        else:
            assert hp.cyclic_slot_cache is not None
            if (slots := hp.cyclic_slot_cache.get(tp)) is None:
                slots = hp.cyclic_slot_cache[tp] = _mr._build_cyclic_group_slots(
                    hp.active_child_parent, hp.active_child_oct,
                    hp.active_child_dst, n_par, tp,
                )
            com = {
                "loc_parent": src, "loc_child": dst, **_attrs(
                    rsr, "ct_col ct_val tz_ev_col tz_ev_val tz_od_col tz_od_val "
                    "sz_sign half_pow",
                ),
            }
            sl_ex = (slots[:3], slots[3:])
        tag = "m2m" if is_m2m else "l2l"
        for (sl, ng_i, tp_i), sx in zip(spans, sl_ex, strict=True):
            if ng_i <= 0:
                continue
            knl = calls.on(
                _bd._get_bundle("rsr_cyclic", dt.str, tp_i, max_sh)[f"{tag}_{tp_i}"]
            )
            par_r = hp.parent_local_ids[sl].reshape(ng_i, tp_i)
            if is_m2m:
                knl(
                    child_ids=hp.child_ids[sl].reshape(ng_i, tp_i, 8),
                    child_valid=hp.child_valid[sl].reshape(ng_i, tp_i, 8),
                    dst_parent=par_r, **com,
                )
            else:
                knl(
                    src_parent=par_r, grp_child_dst=sx[0], grp_child_oct=sx[1],
                    grp_child_tp=sx[2], **com,
                )
        return
    if (sh_cap := _km._select_rsr_sh_cap(n_sh)) is None:
        return _fb()
    sh = _attrs(
        rsr, "dk_signs rz_cos rz_sin rz_partner dy_t_col dy_t_val dy_col dy_val"
    )
    bd = _bd._get_bundle("rsr_fused", dt.str, sh_cap)
    if is_m2m:
        calls.on(bd["m2m"])(
            mpole_child=src, child_ids=hp.child_ids, child_valid=hp.child_valid,
            row_eo=rsr.z_m2m_row_eo, dst_parent=hp.parent_local_ids,
            mpole_parent=dst, **sh,
            **_attrs(rsr, "oct_pos_lut oct_neg_lut s_inv z_m2m_col z_m2m_val"),
        )
    else:
        assert hp.par_child_dst is not None and hp.par_child_oct is not None
        calls.on(bd["l2l"])(
            loc_parent=src, src_parent=hp.parent_local_ids,
            z_ev_col=rsr.z_l2l_ev_col, z_ev_val=rsr.z_l2l_ev_val,
            z_od_col=rsr.z_l2l_od_col, z_od_val=rsr.z_l2l_od_val,
            par_child_dst=hp.par_child_dst, par_child_oct=hp.par_child_oct,
            loc_child=dst, **sh, **_attrs(rsr, "oct_signs oct_to_k oct_odd_sgn"),
        )


def run_exp_rsr_m2m_native_c(
    queue: Any, hplan_dev: Any, mp_child: np.ndarray, mp_parent: np.ndarray,
    scratch_pool: HostScratchPool, *, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run fused :math:`O(p^3)` RSR M2M on host NumPy buffers."""
    del scratch_pool
    _run_exp_rsr_native_c(
        queue, hplan_dev, mp_child, mp_parent, is_m2m=True, calls=calls
    )


def run_exp_rsr_l2l_native_c(
    queue: Any, hplan_dev: Any, loc_parent: np.ndarray, loc_child: np.ndarray,
    scratch_pool: HostScratchPool, *, calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run fused :math:`O(p^3)` exact-transpose RSR L2L on host NumPy."""
    del scratch_pool
    _run_exp_rsr_native_c(
        queue, hplan_dev, loc_parent, loc_child, is_m2m=False, calls=calls
    )


_GPU_CYCLIC_CL_CACHE: WeakKeyDictionary[Any, dict[tuple[Any, ...], Any]] = (
    WeakKeyDictionary()
)
_GPU_DT_FIELDS = (
    ("mask_nch", "mask_nch"), ("sz_sign_nch", "sz_sign_nch"),
    ("half_pow_n", "half_pow_n"), ("tz_ev", "tz_ev_gpu_2d"),
    ("tz_od", "tz_od_gpu_2d"), ("tz_l2l_ev", "tz_l2l_ev_gpu_2d"),
    ("tz_l2l_od", "tz_l2l_od_gpu_2d"), ("c_mat", "c_gpu_2d"),
    ("ct_mat", "ct_gpu_2d"),
)


def _get_gpu_cyclic_device_state(
    queue: Any, hplan_dev: Any, dt: np.dtype[Any]
) -> dict[str, Any]:
    cached = getattr(hplan_dev, "_rsr_gpu_cl_state", None)
    if cached is not None and cached["ctx"] is queue.context and cached["dt"] == dt:
        return cached
    cla, ops = _require_pyopencl_array(), hplan_dev.rsr_ops
    st: dict[str, Any] = {"ctx": queue.context, "dt": dt}
    for k in ("sh_of_nch", "deg_of_sh", "ch_of_sh"):
        st[k] = cla.to_device(queue, np.ascontiguousarray(getattr(ops, k), np.int32))
    for k, src_a in _GPU_DT_FIELDS:
        st[k] = cla.to_device(queue, np.ascontiguousarray(getattr(ops, src_a), dt))
    with contextlib.suppress(Exception):
        object.__setattr__(hplan_dev, "_rsr_gpu_cl_state", st)
    return st


def _pow2_cap(val: int, lim: int) -> int:
    while val > lim and val > 1:
        val //= 2
    return val


def _select_gpu_cyclic_wg_dims(
    queue: Any, n_deg: int, n_ch: int, n_sh: int,
    deg_cap: int, ch_cap: int, dt: np.dtype[Any],
) -> tuple[int, int, int] | None:
    dev = getattr(queue, "device", None)
    mwg = int(getattr(dev, "max_work_group_size", 512))
    lmem = int(getattr(dev, "local_mem_size", 49152))
    if 8 * deg_cap * ch_cap * dt.itemsize > lmem:
        return None
    mwi = getattr(dev, "max_work_item_sizes", None)
    wi0 = int(mwi[0]) if mwi and len(mwi) >= 1 else mwg
    wi1 = int(mwi[1]) if mwi and len(mwi) >= 2 else mwg
    wc = _pow2_cap(32 if n_ch >= 32 else 16, wi0)
    wd = _pow2_cap(16 if n_deg >= 16 else 8, wi1)
    while wc * wd > mwg:
        if wd >= wc and wd > 1:
            wd //= 2
        elif wc > 1:
            wc //= 2
        else:
            return None
    we = _pow2_cap(64 if n_sh >= 64 else 32, min(mwg, wi0))
    return (wc, wd, we) if wc * wd <= mwg and min(wc, wd, we) >= 1 else None


def _run_exp_rsr_cyclic_opencl(
    queue: Any, hplan_dev: Any, src: Any, dst: Any, *,
    is_m2m: bool, wait_for: Any = None, allocator: Any = None,
) -> Any | None:
    cla, n_par = _require_pyopencl_array(), int(hplan_dev.n_parents)
    if n_par == 0 or (not is_m2m and int(hplan_dev.n_active_children) == 0):
        return None
    dt, ops = np.dtype(dst.dtype), hplan_dev.rsr_ops
    if (caps := _km._select_gpu_cyclic_deg_cap(int(ops.order), dt)) is None:
        return None
    dc, cc, nd, nc = *caps, int(ops.order) + 1, 2 * int(ops.order) + 1
    dims = _select_gpu_cyclic_wg_dims(queue, nd, nc, int(dst.shape[1]), dc, cc, dt)
    if dims is None:
        return None
    wc, wd, we = dims
    st = _get_gpu_cyclic_device_state(queue, hplan_dev, dt)
    tmp = cla.empty(
        queue, (n_par, nd, nc) if is_m2m else (n_par, 8, nd, nc),
        dtype=dt, allocator=allocator,
    )
    s1 = {k: st[k] for k in ("sh_of_nch", "mask_nch", "sz_sign_nch", "half_pow_n")}
    s2 = {"deg_of_sh": st["deg_of_sh"], "ch_of_sh": st["ch_of_sh"]}
    if is_m2m:
        spec = (
            "m2m", "m2m_unpack", _kr.exp_rsr_cyclic_m2m_gpu_schedule,
            _kr.exp_rsr_cyclic_m2m_unpack_gpu_schedule, ("child_ids", "sh_of_nch"),
            ("deg_of_sh", "ch_of_sh", "dst_parent"), {
                **s1, "mpole_child": src, "child_ids": hplan_dev.child_ids_dev,
                "child_valid": hplan_dev.child_valid_dev, "tz_ev": st["tz_ev"],
                "tz_od": st["tz_od"], "c_mat": st["c_mat"], "mpole_parent_2d": tmp,
            }, {
                **s2, "mpole_parent_2d": tmp,
                "dst_parent": hplan_dev.parent_local_ids_dev, "mpole_parent": dst,
            },
        )
    else:
        spec = (
            "l2l", "l2l_scatter", _kr.exp_rsr_cyclic_l2l_gpu_schedule,
            _kr.exp_rsr_cyclic_l2l_scatter_gpu_schedule, ("src_parent", "sh_of_nch"),
            ("deg_of_sh", "ch_of_sh", "child_parent_idx", "child_oct", "child_dst"),
            {
                **s1, "loc_parent": src,
                "src_parent": hplan_dev.parent_local_ids_dev,
                "ct_mat": st["ct_mat"], "tz_l2l_ev": st["tz_l2l_ev"],
                "tz_l2l_od": st["tz_l2l_od"], "loc_child_oct_2d": tmp,
            }, {
                **s2, "loc_child_oct_2d": tmp,
                "child_parent_idx": hplan_dev.active_child_parent_dev,
                "child_oct": hplan_dev.active_child_oct_dev,
                "child_dst": hplan_dev.active_child_dst_dev, "loc_child": dst,
            },
        )
    t1, t2, s1_fn, s2_fn, ck1, ck2, a1, a2 = spec
    cache = _GPU_CYCLIC_CL_CACHE.setdefault(queue.context, {})
    k1, k2 = (t1, dc, cc, wc, wd, dt.str), (t2, we, dt.str)
    if (c1 := cache.get(k1)) is None:
        c1 = cache[k1] = s1_fn(dc, cc, wc, wd, dt).compiled(
            inner_opencl_context(queue.context)
        ).checking_once(*ck1)
    if (c2 := cache.get(k2)) is None:
        c2 = cache[k2] = s2_fn(we, dt).compiled(
            inner_opencl_context(queue.context)
        ).checking_once(*ck2)
    ev1 = collect_events(wait_for, *(v for v in a1.values() if v is not tmp))
    e1 = c1.launch(queue, wait_for=ev1 or None, auto_events=True, **a1)
    ev2 = collect_events([e1], *(v for v in a2.values() if v is not tmp))
    return c2.launch(queue, wait_for=ev2 or None, auto_events=True, **a2)


def run_exp_rsr_cyclic_m2m_opencl(
    queue: Any, hplan_dev: Any, mp_child: Any, mp_parent: Any, *,
    wait_for: Any = None, allocator: Any = None,
) -> Any | None:
    """Launch workgroup ``__local`` fused cyclic M2M on OpenCL."""
    return _run_exp_rsr_cyclic_opencl(
        queue, hplan_dev, mp_child, mp_parent, is_m2m=True,
        wait_for=wait_for, allocator=allocator,
    )


def run_exp_rsr_cyclic_l2l_opencl(
    queue: Any, hplan_dev: Any, loc_parent: Any, loc_child: Any, *,
    wait_for: Any = None, allocator: Any = None,
) -> Any | None:
    """Launch workgroup ``__local`` fused cyclic L2L on OpenCL."""
    return _run_exp_rsr_cyclic_opencl(
        queue, hplan_dev, loc_parent, loc_child, is_m2m=False,
        wait_for=wait_for, allocator=allocator,
    )


def run_exp_l2p_native_c(
    loc: np.ndarray, src_idx: np.ndarray, l2p_mat: np.ndarray,
    box_gidx: np.ndarray, pot: np.ndarray, *, accumulate: bool = False,
) -> None:
    """Run ``exp_l2p_volume_kernel`` directly on host NumPy buffers."""
    if src_idx.size > 0 and pot.size > 0:
        _bd._exp_l2p_knl(
            np.dtype(loc.dtype).str, np.dtype(pot.dtype).str, bool(accumulate)
        )(loc=loc, src_idx=src_idx, l2p_mat=l2p_mat, box_gidx=box_gidx, pot=pot)


def run_exp_list34_csr_native_c(
    x_src: np.ndarray, case_mats_t: np.ndarray, starts: np.ndarray,
    sbox: np.ndarray, case_ids: np.ndarray, scales: np.ndarray,
    dst_idx: np.ndarray, y_out: np.ndarray, *, accumulate: bool = False,
) -> None:
    """Apply List 3 or List 4 on host NumPy buffers."""
    if dst_idx.size > 0 and y_out.size > 0:
        _bd._get_bundle("list34", np.dtype(y_out.dtype).str)[
            "list34_acc" if accumulate else "list34_ow"
        ](
            x_src=x_src, case_mats_t=case_mats_t,
            pair_sbox=Rows(sbox, offsets=starts),
            pair_case=Rows(case_ids, offsets=starts),
            pair_scale=Rows(scales, offsets=starts), dst_idx=dst_idx, y_out=y_out,
        )


def flush_fp32_subnormals_native_c(
    x: np.ndarray, *, out: np.ndarray | None = None,
    thresh_buf: np.ndarray | None = None, rel_tol: float = 1e-12,
) -> np.ndarray:
    """Zero float32 entries below ``max(FLT_MIN, rel_tol * max_abs)``."""
    if np.dtype(x.dtype) != np.dtype(np.float32) or x.size == 0:
        return x
    xa = np.ascontiguousarray(x, np.float32)
    dst = np.empty_like(xa) if out is None else out
    ma = max(abs(float(xa.min())), abs(float(xa.max())))
    np.copyto(dst, xa)
    th = np.float32(0.0)
    if math.isfinite(ma) and ma > 0.0:
        th = np.float32(max(float(np.finfo(np.float32).tiny), float(rel_tol) * ma))
        dst[np.abs(xa) < th] = np.float32(0.0)
    if thresh_buf is not None:
        thresh_buf[0] = th
    return dst


def run_exp_level_m2l_native_c(
    queue: Any, plan_lv_dev: Any, mp_lev: np.ndarray, loc_lev: np.ndarray, *,
    use_fp16_e2e: bool, scratch_pool: HostScratchPool,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Execute 3D ``M2E -> E2E (6 cones) -> E2L`` on host NumPy arrays."""
    on, zero = calls.on, calls.zero
    plan_lv = _mr._mirror_exp_level_m2l_plan(queue, plan_lv_dev)
    if plan_lv.n_total_pairs == 0 or plan_lv.n_src_lev == 0:
        return
    ops, dt = plan_lv.ops, np.dtype(mp_lev.dtype)
    dt_s, n_b, n_sh, n_ch, n_lam = (
        dt.str, plan_lv.n_src_lev, ops.n_sh, ops.n_ch, ops.n_lam,
    )
    inv_b, core, tb = (
        float(1.0 / (4.0 * math.pi * ops.box_extent)),
        _bd._get_bundle("core", dt_s), 8,
    )
    n_g = (n_b + tb - 1) // tb
    n_b_pad, use_pad = n_g * tb, n_g * tb > n_b
    bd = _bd._get_bundle("m2l_tiled", dt_s, tb)
    wig = (on(bd["wigner_ow_t"]), on(bd["wigner_acc_t"]))
    e2l_r = (on(bd["e2l_rad_ow_t"]), on(bd["e2l_rad_acc_t"]))
    m2e_r, m2e_a, e2l_a = (
        on(bd["m2e_rad_t"]), on(bd["m2e_az_t"]), on(bd["e2l_az_t"])
    )
    c_p, c_n, d_p, d_n = (
        scratch_pool.get(f"exp_{k}_t", (n_g, n_lam, n_ch, tb), dt)
        for k in ("c_pos", "c_neg", "d_pos", "d_neg")
    )
    if use_pad:
        mp_w = scratch_pool.get("exp_mp_pad", (n_b_pad, n_sh), dt)
        loc_w = scratch_pool.get("exp_loc_pad", (n_b_pad, n_sh), dt)
        on(core["copy_rows"])(src=mp_lev, dst=mp_w[:n_b])
        zero(mp_w[n_b:])
        zero(loc_w)
    else:
        mp_w, loc_w = mp_lev, loc_lev
    rot_t = scratch_pool.get("exp_rot_tmp", (n_b_pad, n_sh), dt)
    loc_r = scratch_pool.get("exp_loc_rot", (n_b_pad, n_sh), dt)
    ms_map = (
        plan_lv.merge_z_pos, plan_lv.merge_z_neg,
        plan_lv.merge_y_pos, plan_lv.merge_y_neg, None, None,
    )
    rad_ids = {
        "ev_id": ops.ev_id_rows, "od_id": ops.od_id_rows,
        "ev_mode_flat": ops.ev_sh_flat, "od_mode_flat": ops.od_sh_flat,
    }

    def _rt(a: np.ndarray) -> np.ndarray:
        return a.reshape(n_g, tb, a.shape[-1])

    for ax in range(3):
        cp, cn = 2 * ax, 2 * ax + 1
        hp = plan_lv.direct_cones[cp].n_pairs > 0
        hn = plan_lv.direct_cones[cn].n_pairs > 0
        if not hp and not hn:
            continue
        mp_f = mp_w
        if ax != 0:
            wig[0](
                inp=_rt(mp_w), w_val=ops.w_z2y if ax == 1 else ops.w_z2x,
                w_col=ops.w_col, out=_rt(rot_t),
            )
            mp_f = rot_t
        m2e_r(
            mpole=_rt(mp_f), **rad_ids, rad_ev_val=ops.rad_m2e_ev,
            rad_od_val=ops.rad_m2e_od, c_pos_t=c_p, c_neg_t=c_n,
        )
        ne = ops.rule.mode_counts_by_axis[ax]
        w_re, w_im, v_re, v_im = (
            scratch_pool.get(f"exp_{k}", (n_b_pad, ne), dt)
            for k in ("w_re", "w_im", "v_re", "v_im")
        )
        wr_e, wi_e = (w_re[:n_b], w_im[:n_b]) if use_pad else (w_re, w_im)
        vr_e, vi_e = (v_re[:n_b], v_im[:n_b]) if use_pad else (v_re, v_im)
        az_kw = {
            "ring_mode_idx": ops.ring_mode_rows[ax],
            "ch_re_idx": ops.ch_re_idx, "ch_im_idx": ops.ch_im_idx,
        }
        for cid, cb, db, act in ((cp, c_p, d_p, hp), (cn, c_n, d_n, hn)):
            if not act:
                zero(db)
                continue
            m2e_a(
                c_ring_t=cb, **az_kw, az_re_t=ops.az_m2e_re_pt[ax],
                az_im_t=ops.az_m2e_im_pt[ax], w_re=_rt(w_re), w_im=_rt(w_im),
            )
            if (ms := ms_map[cid]) is not None:
                u_re, u_im = (
                    scratch_pool.get(f"exp_ms_u_{s}", (ms.n_src_slabs, ne), dt)
                    for s in ("re", "im")
                )
                q_re, q_im = (
                    scratch_pool.get(f"exp_ms_q_{s}", (ms.n_tgt_slabs, ne), dt)
                    for s in ("re", "im")
                )
                on(core["e2e_merge"])(
                    w_re=wr_e, w_im=wi_e, slab_children=ms.src_children,
                    slab_valid=ms.src_valid, sh_re=ms.merge_re, sh_im=ms.merge_im,
                    u_re=u_re, u_im=u_im,
                )
                _run_exp_e2e_csr_native_c(
                    u_re, u_im, ms.slab_phi_re, ms.slab_phi_im, ms.slab_starts,
                    ms.slab_sbox, ms.slab_cid, q_re, q_im,
                    use_fp16_storage=use_fp16_e2e, calls=calls,
                )
                base = {"q_re": q_re, "q_im": q_im, "v_re": vr_e, "v_im": vi_e}
                if cid < 2:
                    on(core["e2e_split_z"])(
                        xy_re=ms.split_xy_re, xy_im=ms.split_xy_im, **base,
                        **_attrs(
                            ms, "tgt_slab0 tgt_slab1 tgt_has1 tgt_use_decay0 "
                            "tgt_xy_id decay_one",
                        ),
                    )
                else:
                    on(core["e2e_split_y"])(
                        tgt_slab=ms.tgt_slab, tgt_x_id=ms.tgt_x_id,
                        x_re=ms.split_x_re, x_im=ms.split_x_im, **base,
                    )
            else:
                cc = plan_lv.direct_cones[cid]
                _run_exp_e2e_csr_native_c(
                    wr_e, wi_e, ops.shift_re[cid], ops.shift_im[cid], cc.starts,
                    cc.sbox, cc.cid, vr_e, vi_e,
                    use_fp16_storage=use_fp16_e2e, calls=calls,
                )
            if use_pad:
                zero(v_re[n_b:])
                zero(v_im[n_b:])
            e2l_a(
                v_re=_rt(v_re), v_im=_rt(v_im), **az_kw,
                az_adj_re_t=ops.az_e2l_re_pt[ax],
                az_adj_im_t=ops.az_e2l_im_pt[ax], d_ring_t=db,
            )
        dst_r, rf = (loc_w, e2l_r[1]) if ax == 0 else (loc_r, e2l_r[0])
        rf(
            d_pos_t=d_p, d_neg_t=d_n, **rad_ids, rad_e2t_ev=ops.rad_e2l_ev,
            rad_e2t_od=ops.rad_e2l_od, scale=inv_b, loc_out=_rt(dst_r),
        )
        if ax != 0:
            wig[1](
                inp=_rt(loc_r), w_val=ops.w_y2z if ax == 1 else ops.w_x2z,
                w_col=ops.w_col, out=_rt(loc_w),
            )
    if use_pad:
        on(core["accum_rows"])(src=loc_w[:n_b], dst=loc_lev)
