# SPDX-License-Identifier: MIT
"""Native-C & OpenCL stage executors for 3D :mod:`exp_m2l`."""

from __future__ import annotations

import contextlib
import math
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from loopty import Rows

from volumential._runtime.device import inner_opencl_context
from volumential._runtime.native_c_backend import (
    DIRECT_CALLS,
    DirectCalls,
    HostScratchPool,
    per_box_rescale_native_c,
)
from volumential.fmm._exp_m2l_native_c._bundle import (
    _exp_core_bundle,
    _exp_l2p_knl,
    _exp_list34_knl,
    _exp_m2l_tiled_bundle,
    _exp_m2l_untiled_bundle,
    _exp_p2m_knl,
    _exp_rsr_cyclic_bundle,
    _exp_rsr_fused_bundle,
    _exp_wh_bundle,
    _exp_wigner_knl,
)
from volumential.fmm._exp_m2l_native_c._kernels_m2l import (
    _select_cyclic_sh_cap,
    _select_gpu_cyclic_deg_cap,
    _select_rsr_sh_cap,
    _select_tiled_ch_half_cap,
    _select_tiled_sh_half_cap,
    _select_wigner_sh_cap,
)
from volumential.fmm._exp_m2l_native_c._kernels_rsr import (
    exp_rsr_cyclic_l2l_gpu_schedule,
    exp_rsr_cyclic_l2l_scatter_gpu_schedule,
    exp_rsr_cyclic_m2m_gpu_schedule,
    exp_rsr_cyclic_m2m_unpack_gpu_schedule,
)
from volumential.fmm._exp_m2l_native_c._mirrors import (
    _build_cyclic_group_slots,
    _mirror_exp_hierarchy_plan,
    _mirror_exp_level_m2l_plan,
)


def _run_exp_e2e_csr_native_c(
    w_re: np.ndarray,
    w_im: np.ndarray,
    phi_re: np.ndarray,
    phi_im: np.ndarray,
    starts: np.ndarray,
    sbox: np.ndarray,
    cid: np.ndarray,
    v_re: np.ndarray,
    v_im: np.ndarray,
    *,
    use_fp16_storage: bool,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Execute diagonal E2E CSR shift-and-accumulate in Native-C."""
    on, zero = calls.on, calls.zero
    if v_re.size == 0:
        return
    if sbox.size == 0:
        zero(v_re)
        zero(v_im)
        return
    pair_sbox = Rows(sbox, offsets=starts)
    pair_cid = Rows(cid, offsets=starts)
    if use_fp16_storage:
        wr_b, wr_s = per_box_rescale_native_c(w_re, temporary=True, calls=calls)
        wi_b, wi_s = per_box_rescale_native_c(w_im, temporary=True, calls=calls)
        on(_exp_core_bundle(np.dtype(np.float32).str)["e2e_fp16"])(
            w_re_bits=wr_b,
            w_im_bits=wi_b,
            w_re_scales=wr_s,
            w_im_scales=wi_s,
            phi_re=phi_re,
            phi_im=phi_im,
            pair_sbox=pair_sbox,
            pair_cid=pair_cid,
            v_re=v_re,
            v_im=v_im,
        )
        return
    on(_exp_core_bundle(np.dtype(v_re.dtype).str)["e2e_csr"])(
        w_re=w_re,
        w_im=w_im,
        phi_re=phi_re,
        phi_im=phi_im,
        pair_sbox=pair_sbox,
        pair_cid=pair_cid,
        v_re=v_re,
        v_im=v_im,
    )


def run_exp_p2m_native_c(
    src_weights: np.ndarray,
    box_gidx: np.ndarray,
    p2m_mat: np.ndarray,
    dst_idx: np.ndarray,
    mpole: np.ndarray,
) -> None:
    """Run ``exp_p2m_volume_kernel`` directly on host NumPy buffers."""
    if box_gidx.size == 0 or mpole.size == 0:
        return
    _exp_p2m_knl(np.dtype(mpole.dtype).str)(
        src_weights=src_weights,
        box_gidx=box_gidx,
        p2m_mat=p2m_mat,
        dst_idx=dst_idx,
        mpole=mpole,
    )


def run_exp_m2m_native_c(
    queue: Any,
    hplan_dev: Any,
    wh_signs: np.ndarray,
    par_xor: np.ndarray,
    mp_child: np.ndarray,
    mp_parent: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run 8-point octant Walsh--Hadamard M2M directly on host NumPy buffers."""
    on = calls.on
    hplan = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0:
        return
    dt = np.dtype(mp_parent.dtype)
    n_sh = int(mp_parent.shape[1])
    wh_buf = scratch_pool.get("exp_wh_buf", (hplan.n_parents, 8, n_sh), dt)
    wh = _exp_wh_bundle(dt.str)
    on(wh["wh_fwd"])(
        mpole_child=mp_child,
        child_ids=hplan.child_ids,
        child_valid=hplan.child_valid,
        wh_signs=wh_signs,
        wh_buf=wh_buf,
    )
    on(wh["m2m_acc"])(
        wh_buf=wh_buf,
        t_m2m=hplan.t_m2m,
        par_xor=par_xor,
        dst_parent=hplan.parent_local_ids,
        mpole_parent=mp_parent,
    )


def run_exp_l2l_native_c(
    queue: Any,
    hplan_dev: Any,
    wh_signs: np.ndarray,
    loc_parent: np.ndarray,
    loc_child: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run 8-point octant Walsh--Hadamard L2L directly on host NumPy buffers."""
    on = calls.on
    hplan = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0 or hplan.n_active_children == 0:
        return
    dt = np.dtype(loc_child.dtype)
    n_sh = int(loc_child.shape[1])
    wh_loc = scratch_pool.get("exp_wh_loc", (hplan.n_parents, 8, n_sh), dt)
    wh = _exp_wh_bundle(dt.str)
    on(wh["l2l"])(
        loc_parent=loc_parent,
        src_parent=hplan.parent_local_ids,
        t_l2l_val=hplan.t_l2l_val,
        t_l2l_row=hplan.t_l2l_row,
        wh_loc=wh_loc,
    )
    on(wh["wh_bwd"])(
        wh_loc=wh_loc,
        wh_signs=wh_signs,
        child_parent_idx=hplan.active_child_parent,
        child_oct=hplan.active_child_oct,
        child_dst=hplan.active_child_dst,
        loc_child=loc_child,
    )


def run_exp_rsr_m2m_native_c(
    queue: Any,
    hplan_dev: Any,
    mp_child: np.ndarray,
    mp_parent: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run fused :math:`O(p^3)` RSR M2M on host NumPy buffers."""
    on = calls.on
    _ = scratch_pool
    hplan = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0:
        return
    assert hplan.rsr_ops is not None
    rsr = hplan.rsr_ops
    dt = np.dtype(mp_parent.dtype)
    n_sh = int(mp_parent.shape[1])

    if rsr.is_cyclic:
        cap_tp = _select_cyclic_sh_cap(n_sh)
        if cap_tp is None:
            calls.do_not_keep()
            from volumential.fmm.exp_m2l import apply_exp_rsr_m2m_numpy

            apply_exp_rsr_m2m_numpy(
                hplan_dev.rsr_ops,
                mp_child,
                hplan.child_ids,
                hplan.child_valid,
                hplan.parent_local_ids,
                mp_parent,
            )
            return
        max_sh, tile_p = cap_tp
        n_par = hplan.n_parents
        n_g = n_par // tile_p
        n_main = n_g * tile_p
        n_rem = n_par - n_main
        if n_g > 0:
            cyc = _exp_rsr_cyclic_bundle(dt.str, tile_p, max_sh)
            on(cyc[f"m2m_{tile_p}"])(
                mpole_child=mp_child,
                child_ids=hplan.child_ids[:n_main].reshape(n_g, tile_p, 8),
                child_valid=hplan.child_valid[:n_main].reshape(n_g, tile_p, 8),
                tz_col=rsr.tz_col,
                tz_val=rsr.tz_val,
                c_col=rsr.c_col,
                c_val=rsr.c_val,
                sz_par=rsr.sz_par,
                sz_sign=rsr.sz_sign,
                half_pow=rsr.half_pow,
                dst_parent=hplan.parent_local_ids[:n_main].reshape(n_g, tile_p),
                mpole_parent=mp_parent,
            )
        if n_rem > 0:
            cyc_1 = _exp_rsr_cyclic_bundle(dt.str, 1, max_sh)
            on(cyc_1["m2m_1"])(
                mpole_child=mp_child,
                child_ids=hplan.child_ids[n_main:].reshape(n_rem, 1, 8),
                child_valid=hplan.child_valid[n_main:].reshape(n_rem, 1, 8),
                tz_col=rsr.tz_col,
                tz_val=rsr.tz_val,
                c_col=rsr.c_col,
                c_val=rsr.c_val,
                sz_par=rsr.sz_par,
                sz_sign=rsr.sz_sign,
                half_pow=rsr.half_pow,
                dst_parent=hplan.parent_local_ids[n_main:].reshape(n_rem, 1),
                mpole_parent=mp_parent,
            )
        return

    sh_cap = _select_rsr_sh_cap(n_sh)
    if sh_cap is None:
        calls.do_not_keep()
        from volumential.fmm.exp_m2l import apply_exp_rsr_m2m_numpy

        apply_exp_rsr_m2m_numpy(
            hplan_dev.rsr_ops,
            mp_child,
            hplan.child_ids,
            hplan.child_valid,
            hplan.parent_local_ids,
            mp_parent,
        )
        return

    on(_exp_rsr_fused_bundle(dt.str, sh_cap)["m2m"])(
        mpole_child=mp_child,
        child_ids=hplan.child_ids,
        child_valid=hplan.child_valid,
        oct_pos_lut=rsr.oct_pos_lut,
        oct_neg_lut=rsr.oct_neg_lut,
        dk_signs=rsr.dk_signs,
        s_inv=rsr.s_inv,
        rz_cos=rsr.rz_cos,
        rz_sin=rsr.rz_sin,
        rz_partner=rsr.rz_partner,
        dy_t_col=rsr.dy_t_col,
        dy_t_val=rsr.dy_t_val,
        z_m2m_col=rsr.z_m2m_col,
        z_m2m_val=rsr.z_m2m_val,
        row_eo=rsr.z_m2m_row_eo,
        dy_col=rsr.dy_col,
        dy_val=rsr.dy_val,
        dst_parent=hplan.parent_local_ids,
        mpole_parent=mp_parent,
    )


def run_exp_rsr_l2l_native_c(
    queue: Any,
    hplan_dev: Any,
    loc_parent: np.ndarray,
    loc_child: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run fused :math:`O(p^3)` exact-transpose RSR L2L on host NumPy buffers."""
    on = calls.on
    _ = scratch_pool
    hplan = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0 or hplan.n_active_children == 0:
        return
    assert hplan.rsr_ops is not None
    rsr = hplan.rsr_ops
    dt = np.dtype(loc_child.dtype)
    n_sh = int(loc_child.shape[1])

    if rsr.is_cyclic:
        cap_tp = _select_cyclic_sh_cap(n_sh)
        if cap_tp is None:
            calls.do_not_keep()
            from volumential.fmm.exp_m2l import apply_exp_rsr_l2l_numpy

            apply_exp_rsr_l2l_numpy(
                hplan_dev.rsr_ops,
                loc_parent,
                hplan.parent_local_ids,
                hplan.active_child_parent,
                hplan.active_child_oct,
                hplan.active_child_dst,
                loc_child,
            )
            return
        max_sh, tile_p = cap_tp
        n_par = hplan.n_parents
        n_g = n_par // tile_p
        n_main = n_g * tile_p
        n_rem = n_par - n_main
        assert hplan.cyclic_slot_cache is not None
        slots = hplan.cyclic_slot_cache.get(tile_p)
        if slots is None:
            slots = _build_cyclic_group_slots(
                hplan.active_child_parent,
                hplan.active_child_oct,
                hplan.active_child_dst,
                n_par,
                tile_p,
            )
            hplan.cyclic_slot_cache[tile_p] = slots
        main_dst, main_oct, main_tp, rem_dst, rem_oct, rem_tp = slots
        if n_g > 0:
            cyc = _exp_rsr_cyclic_bundle(dt.str, tile_p, max_sh)
            on(cyc[f"l2l_{tile_p}"])(
                loc_parent=loc_parent,
                src_parent=hplan.parent_local_ids[:n_main].reshape(n_g, tile_p),
                ct_col=rsr.ct_col,
                ct_val=rsr.ct_val,
                tz_ev_col=rsr.tz_ev_col,
                tz_ev_val=rsr.tz_ev_val,
                tz_od_col=rsr.tz_od_col,
                tz_od_val=rsr.tz_od_val,
                sz_sign=rsr.sz_sign,
                half_pow=rsr.half_pow,
                grp_child_dst=main_dst,
                grp_child_oct=main_oct,
                grp_child_tp=main_tp,
                loc_child=loc_child,
            )
        if n_rem > 0:
            cyc_1 = _exp_rsr_cyclic_bundle(dt.str, 1, max_sh)
            on(cyc_1["l2l_1"])(
                loc_parent=loc_parent,
                src_parent=hplan.parent_local_ids[n_main:].reshape(n_rem, 1),
                ct_col=rsr.ct_col,
                ct_val=rsr.ct_val,
                tz_ev_col=rsr.tz_ev_col,
                tz_ev_val=rsr.tz_ev_val,
                tz_od_col=rsr.tz_od_col,
                tz_od_val=rsr.tz_od_val,
                sz_sign=rsr.sz_sign,
                half_pow=rsr.half_pow,
                grp_child_dst=rem_dst,
                grp_child_oct=rem_oct,
                grp_child_tp=rem_tp,
                loc_child=loc_child,
            )
        return

    assert hplan.par_child_dst is not None and hplan.par_child_oct is not None
    sh_cap = _select_rsr_sh_cap(n_sh)
    if sh_cap is None:
        calls.do_not_keep()
        from volumential.fmm.exp_m2l import apply_exp_rsr_l2l_numpy

        apply_exp_rsr_l2l_numpy(
            hplan_dev.rsr_ops,
            loc_parent,
            hplan.parent_local_ids,
            hplan.active_child_parent,
            hplan.active_child_oct,
            hplan.active_child_dst,
            loc_child,
        )
        return

    on(_exp_rsr_fused_bundle(dt.str, sh_cap)["l2l"])(
        loc_parent=loc_parent,
        src_parent=hplan.parent_local_ids,
        dk_signs=rsr.dk_signs,
        rz_cos=rsr.rz_cos,
        rz_sin=rsr.rz_sin,
        rz_partner=rsr.rz_partner,
        dy_t_col=rsr.dy_t_col,
        dy_t_val=rsr.dy_t_val,
        z_ev_col=rsr.z_l2l_ev_col,
        z_ev_val=rsr.z_l2l_ev_val,
        z_od_col=rsr.z_l2l_od_col,
        z_od_val=rsr.z_l2l_od_val,
        dy_col=rsr.dy_col,
        dy_val=rsr.dy_val,
        oct_signs=rsr.oct_signs,
        oct_to_k=rsr.oct_to_k,
        oct_odd_sgn=rsr.oct_odd_sgn,
        par_child_dst=hplan.par_child_dst,
        par_child_oct=hplan.par_child_oct,
        loc_child=loc_child,
    )


_GPU_CYCLIC_CL_CACHE: WeakKeyDictionary[Any, dict[tuple[Any, ...], Any]] = (
    WeakKeyDictionary()
)


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for OpenCL GPU cyclic RSR execution."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


def _get_gpu_cyclic_device_state(
    queue: Any, hplan_dev: Any, dt: np.dtype[Any]
) -> dict[str, Any]:
    """Upload and cache 2D affine GPU cyclic RSR tables on *queue*."""
    cached = getattr(hplan_dev, "_rsr_gpu_cl_state", None)
    if cached is not None and cached["ctx"] is queue.context and cached["dt"] == dt:
        return cached
    cla = _require_pyopencl_array()
    ops = hplan_dev.rsr_ops
    state = {
        "ctx": queue.context,
        "dt": dt,
        "sh_of_nch": cla.to_device(
            queue, np.ascontiguousarray(ops.sh_of_nch, dtype=np.int32)
        ),
        "mask_nch": cla.to_device(
            queue, np.ascontiguousarray(ops.mask_nch, dtype=dt)
        ),
        "deg_of_sh": cla.to_device(
            queue, np.ascontiguousarray(ops.deg_of_sh, dtype=np.int32)
        ),
        "ch_of_sh": cla.to_device(
            queue, np.ascontiguousarray(ops.ch_of_sh, dtype=np.int32)
        ),
        "sz_sign_nch": cla.to_device(
            queue, np.ascontiguousarray(ops.sz_sign_nch, dtype=dt)
        ),
        "half_pow_n": cla.to_device(
            queue, np.ascontiguousarray(ops.half_pow_n, dtype=dt)
        ),
        "tz_ev": cla.to_device(
            queue, np.ascontiguousarray(ops.tz_ev_gpu_2d, dtype=dt)
        ),
        "tz_od": cla.to_device(
            queue, np.ascontiguousarray(ops.tz_od_gpu_2d, dtype=dt)
        ),
        "tz_l2l_ev": cla.to_device(
            queue, np.ascontiguousarray(ops.tz_l2l_ev_gpu_2d, dtype=dt)
        ),
        "tz_l2l_od": cla.to_device(
            queue, np.ascontiguousarray(ops.tz_l2l_od_gpu_2d, dtype=dt)
        ),
        "c_mat": cla.to_device(queue, np.ascontiguousarray(ops.c_gpu_2d, dtype=dt)),
        "ct_mat": cla.to_device(
            queue, np.ascontiguousarray(ops.ct_gpu_2d, dtype=dt)
        ),
    }
    with contextlib.suppress(Exception):
        object.__setattr__(hplan_dev, "_rsr_gpu_cl_state", state)
    return state


def _select_gpu_cyclic_wg_dims(
    queue: Any,
    n_deg: int,
    n_ch: int,
    n_sh: int,
    deg_cap: int,
    ch_cap: int,
    dt: np.dtype[Any],
) -> tuple[int, int, int] | None:
    """Choose device-compatible ``(wg_ch, wg_deg, wg_epilogue)`` or ``None``."""
    local_bytes = 8 * deg_cap * ch_cap * dt.itemsize
    dev = getattr(queue, "device", None)
    max_wg = int(getattr(dev, "max_work_group_size", 512))
    max_local = int(getattr(dev, "local_mem_size", 48 * 1024))
    max_wi = getattr(dev, "max_work_item_sizes", None)
    max_wi0 = int(max_wi[0]) if max_wi and len(max_wi) >= 1 else max_wg
    max_wi1 = int(max_wi[1]) if max_wi and len(max_wi) >= 2 else max_wg
    if local_bytes > max_local:
        return None
    wg_ch = 32 if n_ch >= 32 else 16
    wg_deg = 16 if n_deg >= 16 else 8
    while wg_ch > max_wi0 and wg_ch > 1:
        wg_ch //= 2
    while wg_deg > max_wi1 and wg_deg > 1:
        wg_deg //= 2
    while wg_ch * wg_deg > max_wg:
        if wg_deg >= wg_ch and wg_deg > 1:
            wg_deg //= 2
        elif wg_ch > 1:
            wg_ch //= 2
        else:
            return None
    if wg_ch * wg_deg > max_wg or wg_ch < 1 or wg_deg < 1:
        return None
    wg_ep = 64 if n_sh >= 64 else 32
    while (wg_ep > max_wg or wg_ep > max_wi0) and wg_ep > 1:
        wg_ep //= 2
    if wg_ep < 1:
        return None
    return (wg_ch, wg_deg, wg_ep)


def run_exp_rsr_cyclic_m2m_opencl(
    queue: Any,
    hplan_dev: Any,
    mp_child: Any,
    mp_parent: Any,
    *,
    wait_for: Any = None,
    allocator: Any = None,
) -> Any | None:
    """Launch workgroup ``__local`` fused cyclic M2M on OpenCL."""
    cla = _require_pyopencl_array()
    from volumential._runtime.device import collect_events

    n_par = int(hplan_dev.n_parents)
    if n_par == 0:
        return None
    ops = hplan_dev.rsr_ops
    dt = np.dtype(mp_parent.dtype)
    caps = _select_gpu_cyclic_deg_cap(int(ops.order), dt)
    if caps is None:
        return None
    deg_cap, ch_cap = caps
    n_deg, n_ch, n_sh = (
        int(ops.order) + 1,
        2 * int(ops.order) + 1,
        int(mp_parent.shape[1]),
    )
    wg_dims = _select_gpu_cyclic_wg_dims(
        queue, n_deg, n_ch, n_sh, deg_cap, ch_cap, dt
    )
    if wg_dims is None:
        return None
    wg_ch, wg_deg, wg_unp = wg_dims
    state = _get_gpu_cyclic_device_state(queue, hplan_dev, dt)

    ctx_cache = _GPU_CYCLIC_CL_CACHE.setdefault(queue.context, {})
    key_m = ("m2m", deg_cap, ch_cap, wg_ch, wg_deg, dt.str)
    comp_m = ctx_cache.get(key_m)
    if comp_m is None:
        sched_m = exp_rsr_cyclic_m2m_gpu_schedule(deg_cap, ch_cap, wg_ch, wg_deg, dt)
        comp_m = sched_m.compiled(inner_opencl_context(queue.context)).checking_once(
            "child_ids", "sh_of_nch"
        )
        ctx_cache[key_m] = comp_m

    key_u = ("m2m_unpack", wg_unp, dt.str)
    comp_u = ctx_cache.get(key_u)
    if comp_u is None:
        sched_u = exp_rsr_cyclic_m2m_unpack_gpu_schedule(wg_unp, dt)
        comp_u = sched_u.compiled(inner_opencl_context(queue.context)).checking_once(
            "deg_of_sh", "ch_of_sh", "dst_parent"
        )
        ctx_cache[key_u] = comp_u

    mp_2d = cla.empty(queue, (n_par, n_deg, n_ch), dtype=dt, allocator=allocator)
    evts = collect_events(
        wait_for,
        mp_child,
        hplan_dev.child_ids_dev,
        hplan_dev.child_valid_dev,
        state["sh_of_nch"],
        state["mask_nch"],
        state["sz_sign_nch"],
        state["half_pow_n"],
        state["tz_ev"],
        state["tz_od"],
        state["c_mat"],
    )
    e1 = comp_m.launch(
        queue,
        wait_for=evts or None,
        auto_events=True,
        mpole_child=mp_child,
        child_ids=hplan_dev.child_ids_dev,
        child_valid=hplan_dev.child_valid_dev,
        sh_of_nch=state["sh_of_nch"],
        mask_nch=state["mask_nch"],
        sz_sign_nch=state["sz_sign_nch"],
        half_pow_n=state["half_pow_n"],
        tz_ev=state["tz_ev"],
        tz_od=state["tz_od"],
        c_mat=state["c_mat"],
        mpole_parent_2d=mp_2d,
    )
    evts2 = collect_events(
        [e1],
        mp_parent,
        hplan_dev.parent_local_ids_dev,
        state["deg_of_sh"],
        state["ch_of_sh"],
    )
    return comp_u.launch(
        queue,
        wait_for=evts2 or None,
        auto_events=True,
        mpole_parent_2d=mp_2d,
        deg_of_sh=state["deg_of_sh"],
        ch_of_sh=state["ch_of_sh"],
        dst_parent=hplan_dev.parent_local_ids_dev,
        mpole_parent=mp_parent,
    )


def run_exp_rsr_cyclic_l2l_opencl(
    queue: Any,
    hplan_dev: Any,
    loc_parent: Any,
    loc_child: Any,
    *,
    wait_for: Any = None,
    allocator: Any = None,
) -> Any | None:
    """Launch workgroup ``__local`` fused cyclic L2L on OpenCL."""
    cla = _require_pyopencl_array()
    from volumential._runtime.device import collect_events

    n_par = int(hplan_dev.n_parents)
    if n_par == 0 or int(hplan_dev.n_active_children) == 0:
        return None
    ops = hplan_dev.rsr_ops
    dt = np.dtype(loc_child.dtype)
    caps = _select_gpu_cyclic_deg_cap(int(ops.order), dt)
    if caps is None:
        return None
    deg_cap, ch_cap = caps
    n_deg, n_ch, n_sh = (
        int(ops.order) + 1,
        2 * int(ops.order) + 1,
        int(loc_child.shape[1]),
    )
    wg_dims = _select_gpu_cyclic_wg_dims(
        queue, n_deg, n_ch, n_sh, deg_cap, ch_cap, dt
    )
    if wg_dims is None:
        return None
    wg_ch, wg_deg, wg_sc = wg_dims
    state = _get_gpu_cyclic_device_state(queue, hplan_dev, dt)

    ctx_cache = _GPU_CYCLIC_CL_CACHE.setdefault(queue.context, {})
    key_l = ("l2l", deg_cap, ch_cap, wg_ch, wg_deg, dt.str)
    comp_l = ctx_cache.get(key_l)
    if comp_l is None:
        sched_l = exp_rsr_cyclic_l2l_gpu_schedule(deg_cap, ch_cap, wg_ch, wg_deg, dt)
        comp_l = sched_l.compiled(inner_opencl_context(queue.context)).checking_once(
            "src_parent", "sh_of_nch"
        )
        ctx_cache[key_l] = comp_l

    key_s = ("l2l_scatter", wg_sc, dt.str)
    comp_s = ctx_cache.get(key_s)
    if comp_s is None:
        sched_s = exp_rsr_cyclic_l2l_scatter_gpu_schedule(wg_sc, dt)
        comp_s = sched_s.compiled(inner_opencl_context(queue.context)).checking_once(
            "deg_of_sh",
            "ch_of_sh",
            "child_parent_idx",
            "child_oct",
            "child_dst",
        )
        ctx_cache[key_s] = comp_s

    lc_oct_2d = cla.empty(
        queue, (n_par, 8, n_deg, n_ch), dtype=dt, allocator=allocator
    )
    evts = collect_events(
        wait_for,
        loc_parent,
        hplan_dev.parent_local_ids_dev,
        state["sh_of_nch"],
        state["mask_nch"],
        state["sz_sign_nch"],
        state["half_pow_n"],
        state["ct_mat"],
        state["tz_l2l_ev"],
        state["tz_l2l_od"],
    )
    e1 = comp_l.launch(
        queue,
        wait_for=evts or None,
        auto_events=True,
        loc_parent=loc_parent,
        src_parent=hplan_dev.parent_local_ids_dev,
        sh_of_nch=state["sh_of_nch"],
        mask_nch=state["mask_nch"],
        sz_sign_nch=state["sz_sign_nch"],
        half_pow_n=state["half_pow_n"],
        ct_mat=state["ct_mat"],
        tz_l2l_ev=state["tz_l2l_ev"],
        tz_l2l_od=state["tz_l2l_od"],
        loc_child_oct_2d=lc_oct_2d,
    )
    evts2 = collect_events(
        [e1],
        loc_child,
        hplan_dev.active_child_parent_dev,
        hplan_dev.active_child_oct_dev,
        hplan_dev.active_child_dst_dev,
        state["deg_of_sh"],
        state["ch_of_sh"],
    )
    return comp_s.launch(
        queue,
        wait_for=evts2 or None,
        auto_events=True,
        loc_child_oct_2d=lc_oct_2d,
        deg_of_sh=state["deg_of_sh"],
        ch_of_sh=state["ch_of_sh"],
        child_parent_idx=hplan_dev.active_child_parent_dev,
        child_oct=hplan_dev.active_child_oct_dev,
        child_dst=hplan_dev.active_child_dst_dev,
        loc_child=loc_child,
    )


def run_exp_l2p_native_c(
    loc: np.ndarray,
    src_idx: np.ndarray,
    l2p_mat: np.ndarray,
    box_gidx: np.ndarray,
    pot: np.ndarray,
    *,
    accumulate: bool = False,
) -> None:
    """Run ``exp_l2p_volume_kernel`` directly on host NumPy buffers."""
    if src_idx.size == 0 or pot.size == 0:
        return
    _exp_l2p_knl(np.dtype(loc.dtype).str, np.dtype(pot.dtype).str, bool(accumulate))(
        loc=loc,
        src_idx=src_idx,
        l2p_mat=l2p_mat,
        box_gidx=box_gidx,
        pot=pot,
    )


def run_exp_list34_csr_native_c(
    x_src: np.ndarray,
    case_mats_t: np.ndarray,
    starts: np.ndarray,
    sbox: np.ndarray,
    case_ids: np.ndarray,
    scales: np.ndarray,
    dst_idx: np.ndarray,
    y_out: np.ndarray,
    *,
    accumulate: bool = False,
) -> None:
    """Apply List 3 or List 4 on host NumPy buffers."""
    if dst_idx.size == 0 or y_out.size == 0:
        return
    _exp_list34_knl(np.dtype(y_out.dtype).str, bool(accumulate))(
        x_src=x_src,
        case_mats_t=case_mats_t,
        pair_sbox=Rows(sbox, offsets=starts),
        pair_case=Rows(case_ids, offsets=starts),
        pair_scale=Rows(scales, offsets=starts),
        dst_idx=dst_idx,
        y_out=y_out,
    )


def flush_fp32_subnormals_native_c(
    x: np.ndarray,
    *,
    out: np.ndarray | None = None,
    thresh_buf: np.ndarray | None = None,
    rel_tol: float = 1e-12,
) -> np.ndarray:
    """Zero float32 entries below ``max(FLT_MIN, rel_tol * max_abs)``.

    Preserves ``float64``, empty, zero, tiny-normal, and non-finite arrays
    untouched.  Inner ``ExpM2L`` kernels also run with Loopty's native scoped
    ``Schedule.with_ftz("auto")`` MXCSR FTZ+DAZ protection on ``float32``.
    """
    if np.dtype(x.dtype) != np.dtype(np.float32) or x.size == 0:
        return x
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    dst = np.empty_like(x_arr) if out is None else out
    max_abs = max(abs(float(x_arr.min())), abs(float(x_arr.max())))
    if math.isfinite(max_abs) and max_abs > 0.0:
        thresh = np.float32(
            max(float(np.finfo(np.float32).tiny), float(rel_tol) * max_abs)
        )
        if thresh_buf is not None:
            thresh_buf[0] = thresh
        np.copyto(dst, x_arr)
        dst[np.abs(x_arr) < thresh] = np.float32(0.0)
        return dst
    if thresh_buf is not None:
        thresh_buf[0] = np.float32(0.0)
    np.copyto(dst, x_arr)
    return dst


def run_exp_level_m2l_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    use_fp16_e2e: bool,
    scratch_pool: HostScratchPool,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Execute 3D ``M2E -> E2E (6 cones) -> E2L`` on host NumPy arrays."""
    on, zero = calls.on, calls.zero
    plan_lv = _mirror_exp_level_m2l_plan(queue, plan_lv_dev)
    if plan_lv.n_total_pairs == 0 or plan_lv.n_src_lev == 0:
        return
    ops = plan_lv.ops
    dt = np.dtype(mp_lev.dtype)
    dt_str = dt.str
    n_b = plan_lv.n_src_lev
    n_sh, n_ch, n_lam = ops.n_sh, ops.n_ch, ops.n_lam
    inv_b = float(1.0 / (4.0 * math.pi * ops.box_extent))

    core = _exp_core_bundle(dt_str)

    tile_b = 8
    sh_cap = _select_tiled_sh_half_cap(
        int(ops.ev_sh_flat.size), int(ops.od_sh_flat.size)
    )
    ch_cap = _select_tiled_ch_half_cap(
        int(ops.ch_re_idx.size), int(ops.ch_im_idx.size)
    )
    wig_cap = _select_wigner_sh_cap(n_sh)
    can_tile = n_b >= tile_b and sh_cap is not None
    if can_tile:
        n_g = (n_b + tile_b - 1) // tile_b
        n_b_pad = n_g * tile_b
        use_pad = n_b_pad > n_b
        assert sh_cap is not None
        tb = _exp_m2l_tiled_bundle(dt_str, tile_b, sh_cap, ch_cap, wig_cap)
        m2e_rad_t = on(tb["m2e_rad_t"])
        m2e_az_t = on(tb["m2e_az_t"])
        e2l_az_t = on(tb["e2l_az_t"])
        e2l_ow_t = on(tb["e2l_rad_ow_t"])
        e2l_acc_t = on(tb["e2l_rad_acc_t"])
        wig_ow_t = on(tb["wigner_ow_t"]) if wig_cap is not None else None
        wig_acc_t = on(tb["wigner_acc_t"]) if wig_cap is not None else None
        wig_ow = on(_exp_wigner_knl(dt_str, False)) if wig_cap is None else None
        wig_acc = on(_exp_wigner_knl(dt_str, True)) if wig_cap is None else None
        m2e_rad = m2e_az_ring = e2l_az_ring = e2l_ow = e2l_acc = None
        c_pos_t = scratch_pool.get("exp_c_pos_t", (n_g, n_lam, n_ch, tile_b), dt)
        c_neg_t = scratch_pool.get("exp_c_neg_t", (n_g, n_lam, n_ch, tile_b), dt)
        d_pos_t = scratch_pool.get("exp_d_pos_t", (n_g, n_lam, n_ch, tile_b), dt)
        d_neg_t = scratch_pool.get("exp_d_neg_t", (n_g, n_lam, n_ch, tile_b), dt)
        c_pos_rem = c_neg_rem = d_pos_rem = d_neg_rem = None
    else:
        n_g, n_b_pad, use_pad = 0, n_b, False
        untiled = _exp_m2l_untiled_bundle(dt_str)
        wig_ow = on(_exp_wigner_knl(dt_str, False))
        wig_acc = on(_exp_wigner_knl(dt_str, True))
        m2e_rad = on(untiled["m2e_rad"])
        m2e_az_ring = on(untiled["m2e_az_ring"])
        e2l_az_ring = on(untiled["e2l_az_ring"])
        e2l_ow = on(untiled["e2l_rad_ow"])
        e2l_acc = on(untiled["e2l_rad_acc"])
        m2e_rad_t = m2e_az_t = e2l_az_t = e2l_ow_t = e2l_acc_t = None
        wig_ow_t = wig_acc_t = None
        c_pos_t = c_neg_t = d_pos_t = d_neg_t = None
        c_pos_rem = scratch_pool.get("exp_c_pos", (n_b, n_lam, n_ch), dt)
        c_neg_rem = scratch_pool.get("exp_c_neg", (n_b, n_lam, n_ch), dt)
        d_pos_rem = scratch_pool.get("exp_d_pos", (n_b, n_lam, n_ch), dt)
        d_neg_rem = scratch_pool.get("exp_d_neg", (n_b, n_lam, n_ch), dt)

    if use_pad:
        mp_work = scratch_pool.get("exp_mp_pad", (n_b_pad, n_sh), dt)
        loc_work = scratch_pool.get("exp_loc_pad", (n_b_pad, n_sh), dt)
        on(core["copy_rows"])(src=mp_lev, dst=mp_work[:n_b])
        zero(mp_work[n_b:])
        zero(loc_work)
    else:
        mp_work = mp_lev
        loc_work = loc_lev

    rot_tmp = scratch_pool.get("exp_rot_tmp", (n_b_pad, n_sh), dt)
    loc_rot = scratch_pool.get("exp_loc_rot", (n_b_pad, n_sh), dt)

    for ax in range(3):
        cone_pos, cone_neg = 2 * ax, 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mp_frame = mp_work
        else:
            w_fwd = ops.w_z2y if ax == 1 else ops.w_z2x
            if wig_ow_t is not None:
                wig_ow_t(
                    inp=mp_work.reshape(n_g, tile_b, n_sh),
                    w_val=w_fwd,
                    w_col=ops.w_col,
                    out=rot_tmp.reshape(n_g, tile_b, n_sh),
                )
            else:
                assert wig_ow is not None
                wig_ow(inp=mp_work, w_val=w_fwd, w_col=ops.w_col, out=rot_tmp)
            mp_frame = rot_tmp

        if can_tile:
            assert m2e_rad_t is not None
            assert c_pos_t is not None and c_neg_t is not None
            m2e_rad_t(
                mpole=mp_frame.reshape(n_g, tile_b, n_sh),
                ev_id=ops.ev_id_rows,
                od_id=ops.od_id_rows,
                ev_sh_flat=ops.ev_sh_flat,
                od_sh_flat=ops.od_sh_flat,
                rad_ev_val=ops.rad_m2e_ev,
                rad_od_val=ops.rad_m2e_od,
                c_pos_t=c_pos_t,
                c_neg_t=c_neg_t,
            )
        else:
            assert m2e_rad is not None
            assert c_pos_rem is not None and c_neg_rem is not None
            m2e_rad(
                mpole=mp_frame,
                rad_even_val=ops.rad_even_val,
                rad_even_col=ops.rad_even_col,
                rad_odd_val=ops.rad_odd_val,
                rad_odd_col=ops.rad_odd_col,
                c_pos=c_pos_rem,
                c_neg=c_neg_rem,
            )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w_re = scratch_pool.get("exp_w_re", (n_b_pad, n_exp_ax), dt)
        w_im = scratch_pool.get("exp_w_im", (n_b_pad, n_exp_ax), dt)
        v_re = scratch_pool.get("exp_v_re", (n_b_pad, n_exp_ax), dt)
        v_im = scratch_pool.get("exp_v_im", (n_b_pad, n_exp_ax), dt)
        w_re_e2e = w_re[:n_b] if use_pad else w_re
        w_im_e2e = w_im[:n_b] if use_pad else w_im
        v_re_e2e = v_re[:n_b] if use_pad else v_re
        v_im_e2e = v_im[:n_b] if use_pad else v_im

        for cone_id, c_t, d_t, c_rem, d_rem, is_active in (
            (cone_pos, c_pos_t, d_pos_t, c_pos_rem, d_pos_rem, has_pos),
            (cone_neg, c_neg_t, d_neg_t, c_neg_rem, d_neg_rem, has_neg),
        ):
            if not is_active:
                if d_t is not None:
                    zero(d_t)
                if d_rem is not None:
                    zero(d_rem)
                continue

            if can_tile:
                assert m2e_az_t is not None and c_t is not None
                m2e_az_t(
                    c_ring_t=c_t,
                    ring_mode_idx=ops.ring_mode_rows[ax],
                    ch_re_idx=ops.ch_re_idx,
                    ch_im_idx=ops.ch_im_idx,
                    az_re_t=ops.az_m2e_re_pt[ax],
                    az_im_t=ops.az_m2e_im_pt[ax],
                    w_re=w_re.reshape(n_g, tile_b, n_exp_ax),
                    w_im=w_im.reshape(n_g, tile_b, n_exp_ax),
                )
            else:
                assert m2e_az_ring is not None and c_rem is not None
                m2e_az_ring(
                    c_ring_t=c_rem[:, :, :, None],
                    ring_mode_idx=ops.ring_mode_rows[ax],
                    ch_re_idx=ops.ch_re_idx,
                    ch_im_idx=ops.ch_im_idx,
                    az_re_t=ops.az_m2e_re_pt[ax],
                    az_im_t=ops.az_m2e_im_pt[ax],
                    w_re=w_re[:, None, :],
                    w_im=w_im[:, None, :],
                )

            ms_z = (
                plan_lv.merge_z_pos
                if cone_id == 0
                else (plan_lv.merge_z_neg if cone_id == 1 else None)
            )
            ms_y = (
                plan_lv.merge_y_pos
                if cone_id == 2
                else (plan_lv.merge_y_neg if cone_id == 3 else None)
            )
            if ms_z is not None:
                u_re = scratch_pool.get(
                    "exp_ms_u_re", (ms_z.n_src_slabs, n_exp_ax), dt
                )
                u_im = scratch_pool.get(
                    "exp_ms_u_im", (ms_z.n_src_slabs, n_exp_ax), dt
                )
                q_re = scratch_pool.get(
                    "exp_ms_q_re", (ms_z.n_tgt_slabs, n_exp_ax), dt
                )
                q_im = scratch_pool.get(
                    "exp_ms_q_im", (ms_z.n_tgt_slabs, n_exp_ax), dt
                )
                on(core["e2e_merge"])(
                    w_re=w_re_e2e,
                    w_im=w_im_e2e,
                    slab_children=ms_z.src_children,
                    slab_valid=ms_z.src_valid,
                    sh_re=ms_z.merge_re,
                    sh_im=ms_z.merge_im,
                    u_re=u_re,
                    u_im=u_im,
                )
                _run_exp_e2e_csr_native_c(
                    u_re,
                    u_im,
                    ms_z.slab_phi_re,
                    ms_z.slab_phi_im,
                    ms_z.slab_starts,
                    ms_z.slab_sbox,
                    ms_z.slab_cid,
                    q_re,
                    q_im,
                    use_fp16_storage=use_fp16_e2e,
                    calls=calls,
                )
                on(core["e2e_split_z"])(
                    q_re=q_re,
                    q_im=q_im,
                    tgt_slab0=ms_z.tgt_slab0,
                    tgt_slab1=ms_z.tgt_slab1,
                    tgt_has1=ms_z.tgt_has1,
                    tgt_use_decay0=ms_z.tgt_use_decay0,
                    tgt_xy_id=ms_z.tgt_xy_id,
                    decay_one=ms_z.decay_one,
                    xy_re=ms_z.split_xy_re,
                    xy_im=ms_z.split_xy_im,
                    v_re=v_re_e2e,
                    v_im=v_im_e2e,
                )
            elif ms_y is not None:
                u_re = scratch_pool.get(
                    "exp_ms_u_re", (ms_y.n_src_slabs, n_exp_ax), dt
                )
                u_im = scratch_pool.get(
                    "exp_ms_u_im", (ms_y.n_src_slabs, n_exp_ax), dt
                )
                q_re = scratch_pool.get(
                    "exp_ms_q_re", (ms_y.n_tgt_slabs, n_exp_ax), dt
                )
                q_im = scratch_pool.get(
                    "exp_ms_q_im", (ms_y.n_tgt_slabs, n_exp_ax), dt
                )
                on(core["e2e_merge"])(
                    w_re=w_re_e2e,
                    w_im=w_im_e2e,
                    slab_children=ms_y.src_children,
                    slab_valid=ms_y.src_valid,
                    sh_re=ms_y.merge_re,
                    sh_im=ms_y.merge_im,
                    u_re=u_re,
                    u_im=u_im,
                )
                _run_exp_e2e_csr_native_c(
                    u_re,
                    u_im,
                    ms_y.slab_phi_re,
                    ms_y.slab_phi_im,
                    ms_y.slab_starts,
                    ms_y.slab_sbox,
                    ms_y.slab_cid,
                    q_re,
                    q_im,
                    use_fp16_storage=use_fp16_e2e,
                    calls=calls,
                )
                on(core["e2e_split_y"])(
                    q_re=q_re,
                    q_im=q_im,
                    tgt_slab=ms_y.tgt_slab,
                    tgt_x_id=ms_y.tgt_x_id,
                    x_re=ms_y.split_x_re,
                    x_im=ms_y.split_x_im,
                    v_re=v_re_e2e,
                    v_im=v_im_e2e,
                )
            else:
                csr_c = plan_lv.direct_cones[cone_id]
                _run_exp_e2e_csr_native_c(
                    w_re_e2e,
                    w_im_e2e,
                    ops.shift_re[cone_id],
                    ops.shift_im[cone_id],
                    csr_c.starts,
                    csr_c.sbox,
                    csr_c.cid,
                    v_re_e2e,
                    v_im_e2e,
                    use_fp16_storage=use_fp16_e2e,
                    calls=calls,
                )

            if use_pad:
                zero(v_re[n_b:])
                zero(v_im[n_b:])

            if can_tile:
                assert e2l_az_t is not None and d_t is not None
                e2l_az_t(
                    v_re=v_re.reshape(n_g, tile_b, n_exp_ax),
                    v_im=v_im.reshape(n_g, tile_b, n_exp_ax),
                    ring_mode_idx=ops.ring_mode_rows[ax],
                    ch_re_idx=ops.ch_re_idx,
                    ch_im_idx=ops.ch_im_idx,
                    az_adj_re_t=ops.az_e2l_re_pt[ax],
                    az_adj_im_t=ops.az_e2l_im_pt[ax],
                    d_ring_t=d_t,
                )
            else:
                assert e2l_az_ring is not None and d_rem is not None
                e2l_az_ring(
                    v_re=v_re[:, None, :],
                    v_im=v_im[:, None, :],
                    ring_mode_idx=ops.ring_mode_rows[ax],
                    ch_re_idx=ops.ch_re_idx,
                    ch_im_idx=ops.ch_im_idx,
                    az_adj_re_t=ops.az_e2l_re_pt[ax],
                    az_adj_im_t=ops.az_e2l_im_pt[ax],
                    d_ring_t=d_rem[:, :, :, None],
                )

        if ax == 0:
            if can_tile:
                assert e2l_acc_t is not None
                assert d_pos_t is not None and d_neg_t is not None
                e2l_acc_t(
                    d_pos_t=d_pos_t,
                    d_neg_t=d_neg_t,
                    ev_id=ops.ev_id_rows,
                    od_id=ops.od_id_rows,
                    rad_e2l_ev=ops.rad_e2l_ev,
                    rad_e2l_od=ops.rad_e2l_od,
                    ev_sh_flat=ops.ev_sh_flat,
                    od_sh_flat=ops.od_sh_flat,
                    inv_box_ext=inv_b,
                    loc_out=loc_work.reshape(n_g, tile_b, n_sh),
                )
            else:
                assert e2l_acc is not None
                assert d_pos_rem is not None and d_neg_rem is not None
                e2l_acc(
                    d_pos=d_pos_rem,
                    d_neg=d_neg_rem,
                    rad_adj=ops.rad_e2l_val,
                    sh_to_ch=ops.sh_to_ch,
                    sh_z_par=ops.sh_z_par,
                    inv_box_ext=inv_b,
                    loc_out=loc_work,
                )
        else:
            if can_tile:
                assert e2l_ow_t is not None
                assert d_pos_t is not None and d_neg_t is not None
                e2l_ow_t(
                    d_pos_t=d_pos_t,
                    d_neg_t=d_neg_t,
                    ev_id=ops.ev_id_rows,
                    od_id=ops.od_id_rows,
                    rad_e2l_ev=ops.rad_e2l_ev,
                    rad_e2l_od=ops.rad_e2l_od,
                    ev_sh_flat=ops.ev_sh_flat,
                    od_sh_flat=ops.od_sh_flat,
                    inv_box_ext=inv_b,
                    loc_out=loc_rot.reshape(n_g, tile_b, n_sh),
                )
            else:
                assert e2l_ow is not None
                assert d_pos_rem is not None and d_neg_rem is not None
                e2l_ow(
                    d_pos=d_pos_rem,
                    d_neg=d_neg_rem,
                    rad_adj=ops.rad_e2l_val,
                    sh_to_ch=ops.sh_to_ch,
                    sh_z_par=ops.sh_z_par,
                    inv_box_ext=inv_b,
                    loc_out=loc_rot,
                )
            w_inv = ops.w_y2z if ax == 1 else ops.w_x2z
            if wig_acc_t is not None:
                wig_acc_t(
                    inp=loc_rot.reshape(n_g, tile_b, n_sh),
                    w_val=w_inv,
                    w_col=ops.w_col,
                    out=loc_work.reshape(n_g, tile_b, n_sh),
                )
            else:
                assert wig_acc is not None
                wig_acc(inp=loc_rot, w_val=w_inv, w_col=ops.w_col, out=loc_work)

    if use_pad:
        on(core["accum_rows"])(src=loc_work[:n_b], dst=loc_lev)
