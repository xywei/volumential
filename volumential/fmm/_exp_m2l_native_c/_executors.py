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
from volumential.fmm.taylor_m2l.kernels._launch import _require_pyopencl_array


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
    ps, pc = Rows(sbox, offsets=starts), Rows(cid, offsets=starts)
    common = {
        "phi_re": phi_re,
        "phi_im": phi_im,
        "pair_sbox": ps,
        "pair_cid": pc,
        "v_re": v_re,
        "v_im": v_im,
    }
    if use_fp16_storage:
        wr_b, wr_s = per_box_rescale_native_c(w_re, temporary=True, calls=calls)
        wi_b, wi_s = per_box_rescale_native_c(w_im, temporary=True, calls=calls)
        on(_exp_core_bundle(np.dtype(np.float32).str)["e2e_fp16"])(
            w_re_bits=wr_b,
            w_im_bits=wi_b,
            w_re_scales=wr_s,
            w_im_scales=wi_s,
            **common,
        )
        return
    on(_exp_core_bundle(np.dtype(v_re.dtype).str)["e2e_csr"])(
        w_re=w_re, w_im=w_im, **common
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
    hp = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hp.n_parents == 0:
        return
    dt = np.dtype(mp_parent.dtype)
    wh_buf = scratch_pool.get(
        "exp_wh_buf", (hp.n_parents, 8, int(mp_parent.shape[1])), dt
    )
    wh = _exp_wh_bundle(dt.str)
    calls.on(wh["wh_fwd"])(
        mpole_child=mp_child,
        child_ids=hp.child_ids,
        child_valid=hp.child_valid,
        wh_signs=wh_signs,
        wh_buf=wh_buf,
    )
    calls.on(wh["m2m_acc"])(
        wh_buf=wh_buf,
        t_m2m=hp.t_m2m,
        par_xor=par_xor,
        dst_parent=hp.parent_local_ids,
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
    hp = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hp.n_parents == 0 or hp.n_active_children == 0:
        return
    dt = np.dtype(loc_child.dtype)
    wh_loc = scratch_pool.get(
        "exp_wh_loc", (hp.n_parents, 8, int(loc_child.shape[1])), dt
    )
    wh = _exp_wh_bundle(dt.str)
    calls.on(wh["l2l"])(
        loc_parent=loc_parent,
        src_parent=hp.parent_local_ids,
        t_l2l_val=hp.t_l2l_val,
        t_l2l_row=hp.t_l2l_row,
        wh_loc=wh_loc,
    )
    calls.on(wh["wh_bwd"])(
        wh_loc=wh_loc,
        wh_signs=wh_signs,
        child_parent_idx=hp.active_child_parent,
        child_oct=hp.active_child_oct,
        child_dst=hp.active_child_dst,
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
    _ = scratch_pool
    hp = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hp.n_parents == 0:
        return
    assert hp.rsr_ops is not None
    rsr, dt, n_sh = hp.rsr_ops, np.dtype(mp_parent.dtype), int(mp_parent.shape[1])

    def _fallback() -> None:
        calls.do_not_keep()
        from volumential.fmm.exp_m2l import apply_exp_rsr_m2m_numpy

        apply_exp_rsr_m2m_numpy(
            hplan_dev.rsr_ops,
            mp_child,
            hp.child_ids,
            hp.child_valid,
            hp.parent_local_ids,
            mp_parent,
        )

    if rsr.is_cyclic:
        cap_tp = _select_cyclic_sh_cap(n_sh)
        if cap_tp is None:
            _fallback()
            return
        max_sh, tp = cap_tp
        n_par = hp.n_parents
        n_g, n_main = n_par // tp, (n_par // tp) * tp
        common = {
            "mpole_child": mp_child,
            "tz_col": rsr.tz_col,
            "tz_val": rsr.tz_val,
            "c_col": rsr.c_col,
            "c_val": rsr.c_val,
            "sz_par": rsr.sz_par,
            "sz_sign": rsr.sz_sign,
            "half_pow": rsr.half_pow,
            "mpole_parent": mp_parent,
        }
        for sl, ng_i, tp_i in (
            (slice(0, n_main), n_g, tp),
            (slice(n_main, n_par), n_par - n_main, 1),
        ):
            if ng_i > 0:
                knl = _exp_rsr_cyclic_bundle(dt.str, tp_i, max_sh)[f"m2m_{tp_i}"]
                calls.on(knl)(
                    child_ids=hp.child_ids[sl].reshape(ng_i, tp_i, 8),
                    child_valid=hp.child_valid[sl].reshape(ng_i, tp_i, 8),
                    dst_parent=hp.parent_local_ids[sl].reshape(ng_i, tp_i),
                    **common,
                )
        return

    sh_cap = _select_rsr_sh_cap(n_sh)
    if sh_cap is None:
        _fallback()
        return
    calls.on(_exp_rsr_fused_bundle(dt.str, sh_cap)["m2m"])(
        mpole_child=mp_child,
        child_ids=hp.child_ids,
        child_valid=hp.child_valid,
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
        dst_parent=hp.parent_local_ids,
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
    """Run fused :math:`O(p^3)` exact-transpose RSR L2L on host NumPy."""
    _ = scratch_pool
    hp = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hp.n_parents == 0 or hp.n_active_children == 0:
        return
    assert hp.rsr_ops is not None
    rsr, dt, n_sh = hp.rsr_ops, np.dtype(loc_child.dtype), int(loc_child.shape[1])

    def _fallback() -> None:
        calls.do_not_keep()
        from volumential.fmm.exp_m2l import apply_exp_rsr_l2l_numpy

        apply_exp_rsr_l2l_numpy(
            hplan_dev.rsr_ops,
            loc_parent,
            hp.parent_local_ids,
            hp.active_child_parent,
            hp.active_child_oct,
            hp.active_child_dst,
            loc_child,
        )

    if rsr.is_cyclic:
        cap_tp = _select_cyclic_sh_cap(n_sh)
        if cap_tp is None:
            _fallback()
            return
        max_sh, tp = cap_tp
        n_par = hp.n_parents
        n_g, n_main = n_par // tp, (n_par // tp) * tp
        assert hp.cyclic_slot_cache is not None
        slots = hp.cyclic_slot_cache.get(tp)
        if slots is None:
            slots = _build_cyclic_group_slots(
                hp.active_child_parent,
                hp.active_child_oct,
                hp.active_child_dst,
                n_par,
                tp,
            )
            hp.cyclic_slot_cache[tp] = slots
        md, mo, mt, rd, ro, rt = slots
        common = {
            "loc_parent": loc_parent,
            "ct_col": rsr.ct_col,
            "ct_val": rsr.ct_val,
            "tz_ev_col": rsr.tz_ev_col,
            "tz_ev_val": rsr.tz_ev_val,
            "tz_od_col": rsr.tz_od_col,
            "tz_od_val": rsr.tz_od_val,
            "sz_sign": rsr.sz_sign,
            "half_pow": rsr.half_pow,
            "loc_child": loc_child,
        }
        for sl, ng_i, tp_i, dr, oc, tr in (
            (slice(0, n_main), n_g, tp, md, mo, mt),
            (slice(n_main, n_par), n_par - n_main, 1, rd, ro, rt),
        ):
            if ng_i > 0:
                knl = _exp_rsr_cyclic_bundle(dt.str, tp_i, max_sh)[f"l2l_{tp_i}"]
                calls.on(knl)(
                    src_parent=hp.parent_local_ids[sl].reshape(ng_i, tp_i),
                    grp_child_dst=dr,
                    grp_child_oct=oc,
                    grp_child_tp=tr,
                    **common,
                )
        return

    assert hp.par_child_dst is not None and hp.par_child_oct is not None
    sh_cap = _select_rsr_sh_cap(n_sh)
    if sh_cap is None:
        _fallback()
        return
    calls.on(_exp_rsr_fused_bundle(dt.str, sh_cap)["l2l"])(
        loc_parent=loc_parent,
        src_parent=hp.parent_local_ids,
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
        par_child_dst=hp.par_child_dst,
        par_child_oct=hp.par_child_oct,
        loc_child=loc_child,
    )


_GPU_CYCLIC_CL_CACHE: WeakKeyDictionary[Any, dict[tuple[Any, ...], Any]] = (
    WeakKeyDictionary()
)


def _get_gpu_cyclic_device_state(
    queue: Any, hplan_dev: Any, dt: np.dtype[Any]
) -> dict[str, Any]:
    """Upload and cache 2D affine GPU cyclic RSR tables on *queue*."""
    cached = getattr(hplan_dev, "_rsr_gpu_cl_state", None)
    if cached is not None and cached["ctx"] is queue.context and cached["dt"] == dt:
        return cached
    cla = _require_pyopencl_array()
    ops = hplan_dev.rsr_ops
    dt_fields = (
        ("mask_nch", "mask_nch"),
        ("sz_sign_nch", "sz_sign_nch"),
        ("half_pow_n", "half_pow_n"),
        ("tz_ev", "tz_ev_gpu_2d"),
        ("tz_od", "tz_od_gpu_2d"),
        ("tz_l2l_ev", "tz_l2l_ev_gpu_2d"),
        ("tz_l2l_od", "tz_l2l_od_gpu_2d"),
        ("c_mat", "c_gpu_2d"),
        ("ct_mat", "ct_gpu_2d"),
    )
    state: dict[str, Any] = {"ctx": queue.context, "dt": dt}
    for k in ("sh_of_nch", "deg_of_sh", "ch_of_sh"):
        state[k] = cla.to_device(
            queue, np.ascontiguousarray(getattr(ops, k), dtype=np.int32)
        )
    for k, src_attr in dt_fields:
        state[k] = cla.to_device(
            queue, np.ascontiguousarray(getattr(ops, src_attr), dtype=dt)
        )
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
    dev = getattr(queue, "device", None)
    max_wg = int(getattr(dev, "max_work_group_size", 512))
    max_local = int(getattr(dev, "local_mem_size", 48 * 1024))
    max_wi = getattr(dev, "max_work_item_sizes", None)
    wi0 = int(max_wi[0]) if max_wi and len(max_wi) >= 1 else max_wg
    wi1 = int(max_wi[1]) if max_wi and len(max_wi) >= 2 else max_wg
    if 8 * deg_cap * ch_cap * dt.itemsize > max_local:
        return None
    wc, wd = (32 if n_ch >= 32 else 16), (16 if n_deg >= 16 else 8)
    while wc > wi0 and wc > 1:
        wc //= 2
    while wd > wi1 and wd > 1:
        wd //= 2
    while wc * wd > max_wg:
        if wd >= wc and wd > 1:
            wd //= 2
        elif wc > 1:
            wc //= 2
        else:
            return None
    if wc * wd > max_wg or wc < 1 or wd < 1:
        return None
    we = 64 if n_sh >= 64 else 32
    while (we > max_wg or we > wi0) and we > 1:
        we //= 2
    return (wc, wd, we) if we >= 1 else None


def _get_gpu_compiled(
    queue: Any, key: tuple[Any, ...], build_sched: Any, check_names: tuple[str, ...]
) -> Any:
    """Compile and cache an OpenCL schedule on ``queue.context``."""
    ctx_cache = _GPU_CYCLIC_CL_CACHE.setdefault(queue.context, {})
    comp = ctx_cache.get(key)
    if comp is None:
        comp = (
            build_sched()
            .compiled(inner_opencl_context(queue.context))
            .checking_once(*check_names)
        )
        ctx_cache[key] = comp
    return comp


def _prepare_gpu_cyclic(
    queue: Any, hplan_dev: Any, dt: np.dtype[Any], n_sh: int
) -> tuple[Any, int, int, int, int, int, int, int, dict[str, Any]] | None:
    """Validate caps/workgroup dims and fetch cached GPU cyclic RSR state."""
    cla = _require_pyopencl_array()
    ops = hplan_dev.rsr_ops
    caps = _select_gpu_cyclic_deg_cap(int(ops.order), dt)
    if caps is None:
        return None
    deg_cap, ch_cap = caps
    n_deg, n_ch = int(ops.order) + 1, 2 * int(ops.order) + 1
    dims = _select_gpu_cyclic_wg_dims(queue, n_deg, n_ch, n_sh, deg_cap, ch_cap, dt)
    if dims is None:
        return None
    wc, wd, we = dims
    st = _get_gpu_cyclic_device_state(queue, hplan_dev, dt)
    return cla, deg_cap, ch_cap, n_deg, n_ch, wc, wd, we, st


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
    _require_pyopencl_array()
    n_par = int(hplan_dev.n_parents)
    if n_par == 0:
        return None
    dt = np.dtype(mp_parent.dtype)
    prep = _prepare_gpu_cyclic(queue, hplan_dev, dt, int(mp_parent.shape[1]))
    if prep is None:
        return None
    cla, dc, cc, nd, nc, wc, wd, wu, st = prep
    comp_m = _get_gpu_compiled(
        queue,
        ("m2m", dc, cc, wc, wd, dt.str),
        lambda: exp_rsr_cyclic_m2m_gpu_schedule(dc, cc, wc, wd, dt),
        ("child_ids", "sh_of_nch"),
    )
    comp_u = _get_gpu_compiled(
        queue,
        ("m2m_unpack", wu, dt.str),
        lambda: exp_rsr_cyclic_m2m_unpack_gpu_schedule(wu, dt),
        ("deg_of_sh", "ch_of_sh", "dst_parent"),
    )
    mp_2d = cla.empty(queue, (n_par, nd, nc), dtype=dt, allocator=allocator)
    ev1 = collect_events(
        wait_for,
        mp_child,
        hplan_dev.child_ids_dev,
        hplan_dev.child_valid_dev,
        st["sh_of_nch"],
        st["mask_nch"],
        st["sz_sign_nch"],
        st["half_pow_n"],
        st["tz_ev"],
        st["tz_od"],
        st["c_mat"],
    )
    e1 = comp_m.launch(
        queue,
        wait_for=ev1 or None,
        auto_events=True,
        mpole_child=mp_child,
        child_ids=hplan_dev.child_ids_dev,
        child_valid=hplan_dev.child_valid_dev,
        sh_of_nch=st["sh_of_nch"],
        mask_nch=st["mask_nch"],
        sz_sign_nch=st["sz_sign_nch"],
        half_pow_n=st["half_pow_n"],
        tz_ev=st["tz_ev"],
        tz_od=st["tz_od"],
        c_mat=st["c_mat"],
        mpole_parent_2d=mp_2d,
    )
    ev2 = collect_events(
        [e1],
        mp_parent,
        hplan_dev.parent_local_ids_dev,
        st["deg_of_sh"],
        st["ch_of_sh"],
    )
    return comp_u.launch(
        queue,
        wait_for=ev2 or None,
        auto_events=True,
        mpole_parent_2d=mp_2d,
        deg_of_sh=st["deg_of_sh"],
        ch_of_sh=st["ch_of_sh"],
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
    _require_pyopencl_array()
    n_par = int(hplan_dev.n_parents)
    if n_par == 0 or int(hplan_dev.n_active_children) == 0:
        return None
    dt = np.dtype(loc_child.dtype)
    prep = _prepare_gpu_cyclic(queue, hplan_dev, dt, int(loc_child.shape[1]))
    if prep is None:
        return None
    cla, dc, cc, nd, nc, wc, wd, ws, st = prep
    comp_l = _get_gpu_compiled(
        queue,
        ("l2l", dc, cc, wc, wd, dt.str),
        lambda: exp_rsr_cyclic_l2l_gpu_schedule(dc, cc, wc, wd, dt),
        ("src_parent", "sh_of_nch"),
    )
    comp_s = _get_gpu_compiled(
        queue,
        ("l2l_scatter", ws, dt.str),
        lambda: exp_rsr_cyclic_l2l_scatter_gpu_schedule(ws, dt),
        ("deg_of_sh", "ch_of_sh", "child_parent_idx", "child_oct", "child_dst"),
    )
    lc_2d = cla.empty(queue, (n_par, 8, nd, nc), dtype=dt, allocator=allocator)
    ev1 = collect_events(
        wait_for,
        loc_parent,
        hplan_dev.parent_local_ids_dev,
        st["sh_of_nch"],
        st["mask_nch"],
        st["sz_sign_nch"],
        st["half_pow_n"],
        st["ct_mat"],
        st["tz_l2l_ev"],
        st["tz_l2l_od"],
    )
    e1 = comp_l.launch(
        queue,
        wait_for=ev1 or None,
        auto_events=True,
        loc_parent=loc_parent,
        src_parent=hplan_dev.parent_local_ids_dev,
        sh_of_nch=st["sh_of_nch"],
        mask_nch=st["mask_nch"],
        sz_sign_nch=st["sz_sign_nch"],
        half_pow_n=st["half_pow_n"],
        ct_mat=st["ct_mat"],
        tz_l2l_ev=st["tz_l2l_ev"],
        tz_l2l_od=st["tz_l2l_od"],
        loc_child_oct_2d=lc_2d,
    )
    ev2 = collect_events(
        [e1],
        loc_child,
        hplan_dev.active_child_parent_dev,
        hplan_dev.active_child_oct_dev,
        hplan_dev.active_child_dst_dev,
        st["deg_of_sh"],
        st["ch_of_sh"],
    )
    return comp_s.launch(
        queue,
        wait_for=ev2 or None,
        auto_events=True,
        loc_child_oct_2d=lc_2d,
        deg_of_sh=st["deg_of_sh"],
        ch_of_sh=st["ch_of_sh"],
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
        loc=loc, src_idx=src_idx, l2p_mat=l2p_mat, box_gidx=box_gidx, pot=pot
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
    """Zero float32 entries below ``max(FLT_MIN, rel_tol * max_abs)``."""
    if np.dtype(x.dtype) != np.dtype(np.float32) or x.size == 0:
        return x
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    dst = np.empty_like(x_arr) if out is None else out
    max_abs = max(abs(float(x_arr.min())), abs(float(x_arr.max())))
    np.copyto(dst, x_arr)
    if math.isfinite(max_abs) and max_abs > 0.0:
        th = np.float32(
            max(float(np.finfo(np.float32).tiny), float(rel_tol) * max_abs)
        )
        if thresh_buf is not None:
            thresh_buf[0] = th
        dst[np.abs(x_arr) < th] = np.float32(0.0)
    elif thresh_buf is not None:
        thresh_buf[0] = np.float32(0.0)
    return dst


def _run_exp_merge_shift_e2e(
    core: dict[str, Any],
    scratch_pool: HostScratchPool,
    dt: np.dtype[Any],
    n_exp_ax: int,
    ms: Any,
    *,
    is_z: bool,
    w_re: np.ndarray,
    w_im: np.ndarray,
    v_re: np.ndarray,
    v_im: np.ndarray,
    use_fp16_e2e: bool,
    calls: DirectCalls,
) -> None:
    """Execute CGR99 merge -> slab E2E CSR -> split on Native-C."""
    u_re = scratch_pool.get("exp_ms_u_re", (ms.n_src_slabs, n_exp_ax), dt)
    u_im = scratch_pool.get("exp_ms_u_im", (ms.n_src_slabs, n_exp_ax), dt)
    q_re = scratch_pool.get("exp_ms_q_re", (ms.n_tgt_slabs, n_exp_ax), dt)
    q_im = scratch_pool.get("exp_ms_q_im", (ms.n_tgt_slabs, n_exp_ax), dt)
    calls.on(core["e2e_merge"])(
        w_re=w_re,
        w_im=w_im,
        slab_children=ms.src_children,
        slab_valid=ms.src_valid,
        sh_re=ms.merge_re,
        sh_im=ms.merge_im,
        u_re=u_re,
        u_im=u_im,
    )
    _run_exp_e2e_csr_native_c(
        u_re,
        u_im,
        ms.slab_phi_re,
        ms.slab_phi_im,
        ms.slab_starts,
        ms.slab_sbox,
        ms.slab_cid,
        q_re,
        q_im,
        use_fp16_storage=use_fp16_e2e,
        calls=calls,
    )
    if is_z:
        calls.on(core["e2e_split_z"])(
            q_re=q_re,
            q_im=q_im,
            tgt_slab0=ms.tgt_slab0,
            tgt_slab1=ms.tgt_slab1,
            tgt_has1=ms.tgt_has1,
            tgt_use_decay0=ms.tgt_use_decay0,
            tgt_xy_id=ms.tgt_xy_id,
            decay_one=ms.decay_one,
            xy_re=ms.split_xy_re,
            xy_im=ms.split_xy_im,
            v_re=v_re,
            v_im=v_im,
        )
    else:
        calls.on(core["e2e_split_y"])(
            q_re=q_re,
            q_im=q_im,
            tgt_slab=ms.tgt_slab,
            tgt_x_id=ms.tgt_x_id,
            x_re=ms.split_x_re,
            x_im=ms.split_x_im,
            v_re=v_re,
            v_im=v_im,
        )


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
    ops, dt = plan_lv.ops, np.dtype(mp_lev.dtype)
    dt_str, n_b, n_sh, n_ch, n_lam = (
        dt.str,
        plan_lv.n_src_lev,
        ops.n_sh,
        ops.n_ch,
        ops.n_lam,
    )
    inv_b = float(1.0 / (4.0 * math.pi * ops.box_extent))
    core = _exp_core_bundle(dt_str)

    tb_sz = 8
    can_tile = n_b >= tb_sz
    if can_tile:
        n_g = (n_b + tb_sz - 1) // tb_sz
        n_b_pad, use_pad = n_g * tb_sz, n_g * tb_sz > n_b
        tb = _exp_m2l_tiled_bundle(dt_str, tb_sz)
        m2e_rt, m2e_at, e2l_at = (
            on(tb["m2e_rad_t"]),
            on(tb["m2e_az_t"]),
            on(tb["e2l_az_t"]),
        )
        e2l_ow_t, e2l_acc_t = on(tb["e2l_rad_ow_t"]), on(tb["e2l_rad_acc_t"])
        wig_ow_t, wig_acc_t = on(tb["wigner_ow_t"]), on(tb["wigner_acc_t"])
        sh_t = (n_g, n_lam, n_ch, tb_sz)
        c_pt, c_nt = (
            scratch_pool.get("exp_c_pos_t", sh_t, dt),
            scratch_pool.get("exp_c_neg_t", sh_t, dt),
        )
        d_pt, d_nt = (
            scratch_pool.get("exp_d_pos_t", sh_t, dt),
            scratch_pool.get("exp_d_neg_t", sh_t, dt),
        )
        c_pr = c_nr = d_pr = d_nr = None
        wig_ow = wig_acc = m2e_r = m2e_ar = e2l_ar = e2l_ow = e2l_acc = None
    else:
        n_g, n_b_pad, use_pad = 0, n_b, False
        ut = _exp_m2l_untiled_bundle(dt_str)
        wig_ow, wig_acc = (
            on(_exp_wigner_knl(dt_str, False)),
            on(_exp_wigner_knl(dt_str, True)),
        )
        m2e_r, m2e_ar, e2l_ar = (
            on(ut["m2e_rad"]),
            on(ut["m2e_az_ring"]),
            on(ut["e2l_az_ring"]),
        )
        e2l_ow, e2l_acc = on(ut["e2l_rad_ow"]), on(ut["e2l_rad_acc"])
        sh_r = (n_b, n_lam, n_ch)
        c_pr, c_nr = (
            scratch_pool.get("exp_c_pos", sh_r, dt),
            scratch_pool.get("exp_c_neg", sh_r, dt),
        )
        d_pr, d_nr = (
            scratch_pool.get("exp_d_pos", sh_r, dt),
            scratch_pool.get("exp_d_neg", sh_r, dt),
        )
        c_pt = c_nt = d_pt = d_nt = None
        m2e_rt = m2e_at = e2l_at = e2l_ow_t = e2l_acc_t = wig_ow_t = wig_acc_t = None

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

    for ax in range(3):
        cp, cn = 2 * ax, 2 * ax + 1
        hp, hn = (
            plan_lv.direct_cones[cp].n_pairs > 0,
            plan_lv.direct_cones[cn].n_pairs > 0,
        )
        if not hp and not hn:
            continue
        if ax == 0:
            mp_f = mp_w
        else:
            wf = ops.w_z2y if ax == 1 else ops.w_z2x
            if wig_ow_t is not None:
                wig_ow_t(
                    inp=mp_w.reshape(n_g, tb_sz, n_sh),
                    w_val=wf,
                    w_col=ops.w_col,
                    out=rot_t.reshape(n_g, tb_sz, n_sh),
                )
            else:
                assert wig_ow is not None
                wig_ow(inp=mp_w, w_val=wf, w_col=ops.w_col, out=rot_t)
            mp_f = rot_t

        if can_tile:
            assert m2e_rt is not None and c_pt is not None and c_nt is not None
            m2e_rt(
                mpole=mp_f.reshape(n_g, tb_sz, n_sh),
                ev_id=ops.ev_id_rows,
                od_id=ops.od_id_rows,
                ev_mode_flat=ops.ev_sh_flat,
                od_mode_flat=ops.od_sh_flat,
                rad_ev_val=ops.rad_m2e_ev,
                rad_od_val=ops.rad_m2e_od,
                c_pos_t=c_pt,
                c_neg_t=c_nt,
            )
        else:
            assert m2e_r is not None and c_pr is not None and c_nr is not None
            m2e_r(
                mpole=mp_f,
                rad_even_val=ops.rad_even_val,
                rad_even_col=ops.rad_even_col,
                rad_odd_val=ops.rad_odd_val,
                rad_odd_col=ops.rad_odd_col,
                c_pos=c_pr,
                c_neg=c_nr,
            )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        sh_e = (n_b_pad, n_exp_ax)
        w_re = scratch_pool.get("exp_w_re", sh_e, dt)
        w_im = scratch_pool.get("exp_w_im", sh_e, dt)
        v_re = scratch_pool.get("exp_v_re", sh_e, dt)
        v_im = scratch_pool.get("exp_v_im", sh_e, dt)
        wr_e, wi_e = (w_re[:n_b], w_im[:n_b]) if use_pad else (w_re, w_im)
        vr_e, vi_e = (v_re[:n_b], v_im[:n_b]) if use_pad else (v_re, v_im)

        az_kw = {
            "ring_mode_idx": ops.ring_mode_rows[ax],
            "ch_re_idx": ops.ch_re_idx,
            "ch_im_idx": ops.ch_im_idx,
        }
        for cid, ct, dt_, cr, dr, act in (
            (cp, c_pt, d_pt, c_pr, d_pr, hp),
            (cn, c_nt, d_nt, c_nr, d_nr, hn),
        ):
            if not act:
                if dt_ is not None:
                    zero(dt_)
                if dr is not None:
                    zero(dr)
                continue
            if can_tile:
                assert m2e_at is not None and ct is not None
                m2e_at(
                    c_ring_t=ct,
                    **az_kw,
                    az_re_t=ops.az_m2e_re_pt[ax],
                    az_im_t=ops.az_m2e_im_pt[ax],
                    w_re=w_re.reshape(n_g, tb_sz, n_exp_ax),
                    w_im=w_im.reshape(n_g, tb_sz, n_exp_ax),
                )
            else:
                assert m2e_ar is not None and cr is not None
                m2e_ar(
                    c_ring_t=cr[:, :, :, None],
                    **az_kw,
                    az_re_t=ops.az_m2e_re_pt[ax],
                    az_im_t=ops.az_m2e_im_pt[ax],
                    w_re=w_re[:, None, :],
                    w_im=w_im[:, None, :],
                )

            ms_z = (
                plan_lv.merge_z_pos
                if cid == 0
                else (plan_lv.merge_z_neg if cid == 1 else None)
            )
            ms_y = (
                plan_lv.merge_y_pos
                if cid == 2
                else (plan_lv.merge_y_neg if cid == 3 else None)
            )
            if ms_z is not None or ms_y is not None:
                _run_exp_merge_shift_e2e(
                    core,
                    scratch_pool,
                    dt,
                    n_exp_ax,
                    ms_z if ms_z is not None else ms_y,
                    is_z=ms_z is not None,
                    w_re=wr_e,
                    w_im=wi_e,
                    v_re=vr_e,
                    v_im=vi_e,
                    use_fp16_e2e=use_fp16_e2e,
                    calls=calls,
                )
            else:
                csr_c = plan_lv.direct_cones[cid]
                _run_exp_e2e_csr_native_c(
                    wr_e,
                    wi_e,
                    ops.shift_re[cid],
                    ops.shift_im[cid],
                    csr_c.starts,
                    csr_c.sbox,
                    csr_c.cid,
                    vr_e,
                    vi_e,
                    use_fp16_storage=use_fp16_e2e,
                    calls=calls,
                )

            if use_pad:
                zero(v_re[n_b:])
                zero(v_im[n_b:])
            if can_tile:
                assert e2l_at is not None and dt_ is not None
                e2l_at(
                    v_re=v_re.reshape(n_g, tb_sz, n_exp_ax),
                    v_im=v_im.reshape(n_g, tb_sz, n_exp_ax),
                    **az_kw,
                    az_adj_re_t=ops.az_e2l_re_pt[ax],
                    az_adj_im_t=ops.az_e2l_im_pt[ax],
                    d_ring_t=dt_,
                )
            else:
                assert e2l_ar is not None and dr is not None
                e2l_ar(
                    v_re=v_re[:, None, :],
                    v_im=v_im[:, None, :],
                    **az_kw,
                    az_adj_re_t=ops.az_e2l_re_pt[ax],
                    az_adj_im_t=ops.az_e2l_im_pt[ax],
                    d_ring_t=dr[:, :, :, None],
                )

        dst_r = loc_w if ax == 0 else loc_r
        if can_tile:
            rf = e2l_acc_t if ax == 0 else e2l_ow_t
            assert rf is not None and d_pt is not None and d_nt is not None
            rf(
                d_pos_t=d_pt,
                d_neg_t=d_nt,
                ev_id=ops.ev_id_rows,
                od_id=ops.od_id_rows,
                rad_e2t_ev=ops.rad_e2l_ev,
                rad_e2t_od=ops.rad_e2l_od,
                ev_mode_flat=ops.ev_sh_flat,
                od_mode_flat=ops.od_sh_flat,
                scale=inv_b,
                loc_out=dst_r.reshape(n_g, tb_sz, n_sh),
            )
        else:
            rf = e2l_acc if ax == 0 else e2l_ow
            assert rf is not None and d_pr is not None and d_nr is not None
            rf(
                d_pos=d_pr,
                d_neg=d_nr,
                rad_adj=ops.rad_e2l_val,
                sh_to_ch=ops.sh_to_ch,
                sh_z_par=ops.sh_z_par,
                inv_box_ext=inv_b,
                loc_out=dst_r,
            )
        if ax != 0:
            wi = ops.w_y2z if ax == 1 else ops.w_x2z
            if wig_acc_t is not None:
                wig_acc_t(
                    inp=loc_r.reshape(n_g, tb_sz, n_sh),
                    w_val=wi,
                    w_col=ops.w_col,
                    out=loc_w.reshape(n_g, tb_sz, n_sh),
                )
            else:
                assert wig_acc is not None
                wig_acc(inp=loc_r, w_val=wi, w_col=ops.w_col, out=loc_w)

    if use_pad:
        on(core["accum_rows"])(src=loc_w[:n_b], dst=loc_lev)
