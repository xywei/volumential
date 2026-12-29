# SPDX-License-Identifier: MIT
"""Three-queue triple-buffered OpenCL far-field M2L ring overlap."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.out_of_core import TrackedDeviceAllocator
from volumential.fmm.ooc_far_field._operators import _build_brick_list2_cone_csrs


if TYPE_CHECKING:
    import pyopencl.array


def _event_elapsed_ms_ooc(ev: Any) -> float | None:
    """Return hardware OpenCL event duration in milliseconds, or ``None``."""
    try:
        ev.wait()
        return float(ev.profile.end - ev.profile.start) * 1.0e-6
    except Exception:
        return None

def measure_opencl_m2l_ring_overlap(
    queue: Any,
    *,
    brick_side: int = 8,
    n_bricks: int = 12,
    order: int = 8,
    tol: float = 1e-6,
    kernel_type: str = "laplace",
    kappa: float = 0.0,
    root_extent: float = 2.0,
    level: int = 5,
    dtype: Any = "float64",
    vram_budget_bytes: int = 2 * 1024 * 1024 * 1024,
    n_ring_slots: int = 3,
    pinned_staging: bool = True,
) -> dict[str, Any]:
    """Benchmark 3-queue triple-buffered OpenCL GPU ``H2D || M2L || D2H`` overlap.

    Streams ``n_bricks`` 3D Morton bricks of size ``brick_side**3`` (each with
    its exact 3-box List-2 halo!) through 3 independent OpenCL command queues
    (``q_h2d``, ``q_compute``, ``q_d2h``) with ``CL_QUEUE_PROFILING_ENABLE``,
    executing the verified Loopty 6-cone ``ExpM2L`` kernels
    (``M2E -> E2E -> E2L``) on device buffers while strictly enforcing
    ``peak_vram_bytes <= vram_budget_bytes`` via ``TrackedDeviceAllocator``.

    Returns exact hardware profiling telemetry including ``h2d_ms``,
    ``compute_ms``, ``d2h_ms``, ``wall_ms``, ``overlap_eff``, ``bound_ratio``,
    and ``peak_vram_bytes``.
    """
    from loopty import Rows

    import pyopencl as cl
    import pyopencl.array as cla

    from volumential.fmm.exp_m2l import (
        _exp_e2l_radial_overwrite_schedule,
        _exp_wigner_rotate_acc_schedule,
        _exp_wigner_rotate_overwrite_schedule,
        _launch_2d,
        _upload_level_m2l_ops,
        exp_e2e_csr_schedule,
        exp_e2l_azimuthal_schedule,
        exp_m2e_azimuthal_schedule,
        exp_m2e_radial_schedule,
    )

    dt = np.dtype(dtype)
    ctx = queue.context
    dev = queue.device
    prof_prop = cl.command_queue_properties.PROFILING_ENABLE
    q_h2d = cl.CommandQueue(ctx, dev, properties=prof_prop)
    q_comp = cl.CommandQueue(ctx, dev, properties=prof_prop)
    q_d2h = cl.CommandQueue(ctx, dev, properties=prof_prop)

    b_l = float(root_extent) * (0.5 ** int(level))
    ops_cache: dict[Any, Any] = {}
    ops = _upload_level_m2l_ops(
        q_comp, int(order), b_l, float(kappa), float(tol), dt, ops_cache
    )
    n_sh = int(ops.n_sh)
    n_ch = int(ops.n_ch)
    n_lam = int(ops.n_lam)
    inv_b = dt.type(1.0 / (4.0 * math.pi * b_l))
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))

    # Build one canonical interior 3D brick (side^3 owned + 3-box List-2 halo)
    side = int(brick_side)
    reach = 3
    owned_g = np.stack(
        [
            g.ravel()
            for g in np.meshgrid(
                np.arange(reach, reach + side, dtype=np.int64),
                np.arange(reach, reach + side, dtype=np.int64),
                np.arange(reach, reach + side, dtype=np.int64),
                indexing="ij",
            )
        ],
        axis=1,
    )
    full_g = np.stack(
        [
            g.ravel()
            for g in np.meshgrid(
                np.arange(0, side + 2 * reach, dtype=np.int64),
                np.arange(0, side + 2 * reach, dtype=np.int64),
                np.arange(0, side + 2 * reach, dtype=np.int64),
                indexing="ij",
            )
        ],
        axis=1,
    )
    in_own = np.all((full_g >= reach) & (full_g < reach + side), axis=1)
    halo_g = full_g[~in_own]
    src_g = np.concatenate([owned_g, halo_g], axis=0)
    n_tgt = int(owned_g.shape[0])
    n_halo = int(halo_g.shape[0])
    n_src = n_tgt + n_halo

    cone_csrs = _build_brick_list2_cone_csrs(owned_g, src_g, dim=3, level=level)
    cone_dev = []
    csr_bytes = 0
    for c in cone_csrs:
        st_d = cla.to_device(q_comp, c.starts)
        sb_d = cla.to_device(q_comp, c.sbox)
        ci_d = cla.to_device(q_comp, c.cid)
        csr_bytes += int(c.starts.nbytes + c.sbox.nbytes + c.cid.nbytes)
        cone_dev.append(
            (
                Rows(sb_d, offsets=st_d) if c.n_pairs > 0 else None,
                Rows(ci_d, offsets=st_d) if c.n_pairs > 0 else None,
                c.n_pairs,
            )
        )

    # Track strict device VRAM cap across ring slots + shared M2L scratch
    max_n_exp = max(int(m) for m in ops.rule.mode_counts_by_axis)
    scratch_bytes = (
        2 * n_src * n_lam * n_ch * dt.itemsize
        + 2 * n_tgt * n_lam * n_ch * dt.itemsize
        + n_src * n_sh * dt.itemsize
        + n_tgt * n_sh * dt.itemsize
        + 2 * n_src * max_n_exp * dt.itemsize
        + 2 * n_tgt * max_n_exp * dt.itemsize
    )
    op_bytes = csr_bytes + scratch_bytes
    allocator = TrackedDeviceAllocator(
        max_vram_bytes=int(vram_budget_bytes), operator_bytes=op_bytes
    )

    active_slots = min(int(n_ring_slots), max(1, int(n_bricks)))
    mp_nbytes = n_src * n_sh * dt.itemsize
    loc_nbytes = n_tgt * n_sh * dt.itemsize

    # Allocate ring slot device buffers + optional pinned host staging
    slots: list[dict[str, Any]] = []
    pinned_ok = False
    for _ in range(active_slots):
        mp_buf = allocator.allocate_opencl_buffer(
            ctx, mp_nbytes, int(cl.mem_flags.READ_ONLY)
        )
        loc_buf = allocator.allocate_opencl_buffer(
            ctx, loc_nbytes, int(cl.mem_flags.READ_WRITE)
        )
        p_in_buf = p_out_buf = p_in_map = p_out_map = None
        if pinned_staging:
            try:
                fl = cl.mem_flags.ALLOC_HOST_PTR | cl.mem_flags.READ_WRITE
                p_in_buf = cl.Buffer(ctx, fl, size=mp_nbytes)
                p_out_buf = cl.Buffer(ctx, fl, size=loc_nbytes)
                p_in_map, _ = cl.enqueue_map_buffer(
                    q_h2d, p_in_buf, cl.map_flags.WRITE, 0, (n_src, n_sh), dt
                )
                p_out_map, _ = cl.enqueue_map_buffer(
                    q_d2h, p_out_buf, cl.map_flags.READ, 0, (n_tgt, n_sh), dt
                )
                pinned_ok = True
            except Exception:
                p_in_buf = p_out_buf = p_in_map = p_out_map = None
        slots.append(
            {
                "mp_buf": mp_buf,
                "loc_buf": loc_buf,
                "p_in_buf": p_in_buf,
                "p_out_buf": p_out_buf,
                "p_in_map": p_in_map,
                "p_out_map": p_out_map,
                "h2d_ev": None,
                "comp_ev": None,
                "d2h_ev": None,
            }
        )

    # Pre-allocate shared M2L compute scratch buffers on q_comp
    c_pos = cla.empty(q_comp, (n_src, n_lam, n_ch), dtype=dt)
    c_neg = cla.empty(q_comp, (n_src, n_lam, n_ch), dtype=dt)
    d_pos = cla.empty(q_comp, (n_tgt, n_lam, n_ch), dtype=dt)
    d_neg = cla.empty(q_comp, (n_tgt, n_lam, n_ch), dtype=dt)
    rot_tmp = cla.empty(q_comp, (n_src, n_sh), dtype=dt)
    loc_rot = cla.empty(q_comp, (n_tgt, n_sh), dtype=dt)
    w_re_by_ax = [
        cla.empty(q_comp, (n_src, int(ops.rule.mode_counts_by_axis[ax])), dtype=dt)
        for ax in range(3)
    ]
    w_im_by_ax = [
        cla.empty(q_comp, (n_src, int(ops.rule.mode_counts_by_axis[ax])), dtype=dt)
        for ax in range(3)
    ]
    v_re_by_ax = [
        cla.empty(q_comp, (n_tgt, int(ops.rule.mode_counts_by_axis[ax])), dtype=dt)
        for ax in range(3)
    ]
    v_im_by_ax = [
        cla.empty(q_comp, (n_tgt, int(ops.rule.mode_counts_by_axis[ax])), dtype=dt)
        for ax in range(3)
    ]

    rng = np.random.default_rng(42)
    host_mp_bricks = [
        np.ascontiguousarray(rng.standard_normal((n_src, n_sh)), dtype=dt)
        for _ in range(active_slots)
    ]
    host_loc_out = [np.empty((n_tgt, n_sh), dtype=dt) for _ in range(active_slots)]

    ring_mode_rows = tuple(
        Rows(ops.ring_mode_idx_dev[ax], offsets=ops.ring_starts_dev[ax])
        for ax in range(3)
    )

    def _enqueue_m2l_compute(
        mp_dev: pyopencl.array.Array,
        loc_dev: pyopencl.array.Array,
        wait_evs: list[Any],
    ) -> tuple[Any, list[Any]]:
        """Enqueue full 6-cone ExpM2L compute on q_comp."""
        evs_local: list[Any] = []
        evt = cl.enqueue_marker(q_comp, wait_for=wait_evs or None)
        first_axis_written = False
        for ax in range(3):
            cp, cn = 2 * ax, 2 * ax + 1
            hp = cone_dev[cp][2] > 0
            hn = cone_dev[cn][2] > 0
            if not hp and not hn:
                continue
            if ax == 0:
                mp_frame = mp_dev
            else:
                w_fwd = ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev
                evt = _launch_2d(
                    _exp_wigner_rotate_overwrite_schedule,
                    q_comp,
                    "auto",
                    n_sh,
                    n_src,
                    spec_3,
                    {
                        "inp": mp_dev,
                        "w_val": w_fwd,
                        "w_col": ops.w_col_dev,
                        "out": rot_tmp,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                mp_frame = rot_tmp
            evt = _launch_2d(
                exp_m2e_radial_schedule,
                q_comp,
                "auto",
                n_ch,
                n_src,
                spec_3,
                {
                    "mpole": mp_frame,
                    "rad_even_val": ops.rad_even_val_dev,
                    "rad_even_col": ops.rad_even_col_dev,
                    "rad_odd_val": ops.rad_odd_val_dev,
                    "rad_odd_col": ops.rad_odd_col_dev,
                    "c_pos": c_pos,
                    "c_neg": c_neg,
                },
                wait_for=[evt],
            )
            evs_local.append(evt)
            n_exp_ax = int(ops.rule.mode_counts_by_axis[ax])
            w_re, w_im = w_re_by_ax[ax], w_im_by_ax[ax]
            v_re, v_im = v_re_by_ax[ax], v_im_by_ax[ax]
            for cid, c_ring, d_ring, is_act in (
                (cp, c_pos, d_pos, hp),
                (cn, c_neg, d_neg, hn),
            ):
                if not is_act:
                    d_data: Any = d_ring.data
                    evt = cl.enqueue_fill_buffer(
                        q_comp,
                        d_data,
                        np.uint8(0),
                        0,
                        d_ring.nbytes,
                        wait_for=[evt],
                    )
                    continue
                evt = _launch_2d(
                    exp_m2e_azimuthal_schedule,
                    q_comp,
                    "auto",
                    n_exp_ax,
                    n_src,
                    spec_3,
                    {
                        "c_ring": c_ring,
                        "ring_of_mode": ops.ring_of_mode_dev[ax],
                        "ch_re_idx": ops.ch_re_idx_dev,
                        "ch_im_idx": ops.ch_im_idx_dev,
                        "az_re": ops.az_m2e_re_dev[ax],
                        "az_im": ops.az_m2e_im_dev[ax],
                        "w_re": w_re,
                        "w_im": w_im,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                sb_rows, ci_rows, _ = cone_dev[cid]
                evt = _launch_2d(
                    exp_e2e_csr_schedule,
                    q_comp,
                    "auto",
                    n_exp_ax,
                    n_tgt,
                    spec_3,
                    {
                        "w_re": w_re,
                        "w_im": w_im,
                        "phi_re": ops.shift_re_dev[cid],
                        "phi_im": ops.shift_im_dev[cid],
                        "pair_sbox": sb_rows,
                        "pair_cid": ci_rows,
                        "v_re": v_re,
                        "v_im": v_im,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                evt = _launch_2d(
                    exp_e2l_azimuthal_schedule,
                    q_comp,
                    "auto",
                    n_ch,
                    n_tgt,
                    spec_3,
                    {
                        "v_re": v_re,
                        "v_im": v_im,
                        "ring_mode_idx": ring_mode_rows[ax],
                        "az_adj": ops.az_e2l_dev[ax],
                        "ch_is_imag": ops.ch_is_imag_dev,
                        "d_ring": d_ring,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)

            if ax == 0:
                evt = _launch_2d(
                    _exp_e2l_radial_overwrite_schedule,
                    q_comp,
                    "auto",
                    n_sh,
                    n_tgt,
                    spec_3,
                    {
                        "d_pos": d_pos,
                        "d_neg": d_neg,
                        "rad_adj": ops.rad_e2l_val_dev,
                        "sh_to_ch": ops.sh_to_ch_dev,
                        "sh_z_par": ops.sh_z_par_dev,
                        "inv_box_ext": inv_b,
                        "loc_out": loc_dev,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                first_axis_written = True
            else:
                evt = _launch_2d(
                    _exp_e2l_radial_overwrite_schedule,
                    q_comp,
                    "auto",
                    n_sh,
                    n_tgt,
                    spec_3,
                    {
                        "d_pos": d_pos,
                        "d_neg": d_neg,
                        "rad_adj": ops.rad_e2l_val_dev,
                        "sh_to_ch": ops.sh_to_ch_dev,
                        "sh_z_par": ops.sh_z_par_dev,
                        "inv_box_ext": inv_b,
                        "loc_out": loc_rot,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                w_inv = ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev
                sched_rot = (
                    _exp_wigner_rotate_acc_schedule
                    if first_axis_written
                    else _exp_wigner_rotate_overwrite_schedule
                )
                evt = _launch_2d(
                    sched_rot,
                    q_comp,
                    "auto",
                    n_sh,
                    n_tgt,
                    spec_3,
                    {
                        "inp": loc_rot,
                        "w_val": w_inv,
                        "w_col": ops.w_col_dev,
                        "out": loc_dev,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                first_axis_written = True
        if not first_axis_written:
            loc_data: Any = loc_dev.data
            evt = cl.enqueue_fill_buffer(
                q_comp, loc_data, np.uint8(0), 0, loc_dev.nbytes, wait_for=[evt]
            )
        return evt, evs_local

    # Warm up compiled Loopty kernels once before timing!
    warm_mp = cla.Array(q_comp, (n_src, n_sh), dt, data=slots[0]["mp_buf"])
    warm_loc = cla.Array(q_comp, (n_tgt, n_sh), dt, data=slots[0]["loc_buf"])
    ev_w = cl.enqueue_copy(
        q_h2d, slots[0]["mp_buf"], host_mp_bricks[0], is_blocking=False
    )
    ev_wc, _ = _enqueue_m2l_compute(warm_mp, warm_loc, [ev_w])
    ev_wd = cl.enqueue_copy(
        q_d2h,
        host_loc_out[0],
        slots[0]["loc_buf"],
        is_blocking=False,
        wait_for=[ev_wc],
    )
    ev_wd.wait()

    # Pre-populate pinned buffers so timing isolates pure PCIe DMA || Compute
    for s_idx, slot in enumerate(slots):
        if slot["p_in_map"] is not None:
            np.copyto(slot["p_in_map"], host_mp_bricks[s_idx])

    h2d_evs: list[Any] = []
    comp_evs: list[Any] = []
    d2h_evs: list[Any] = []
    prev_comp_ev: Any = None

    t_wall0 = time.perf_counter()
    for b_idx in range(int(n_bricks)):
        s_idx = b_idx % active_slots
        slot = slots[s_idx]

        # Stage 1: Async H2D on q_h2d (waits only on prior compute of this slot)
        h2d_wait = [slot["comp_ev"]] if slot["comp_ev"] is not None else None
        src_host = (
            slot["p_in_map"]
            if slot["p_in_map"] is not None
            else host_mp_bricks[s_idx]
        )
        ev_h2d = cl.enqueue_copy(
            q_h2d, slot["mp_buf"], src_host, is_blocking=False, wait_for=h2d_wait
        )
        q_h2d.flush()
        slot["h2d_ev"] = ev_h2d
        h2d_evs.append(ev_h2d)

        # Stage 2: Async Compute on q_comp (waits on ev_h2d, prev_comp_ev, slot d2h)
        comp_wait = [ev_h2d]
        if prev_comp_ev is not None:
            comp_wait.append(prev_comp_ev)
        if slot["d2h_ev"] is not None:
            comp_wait.append(slot["d2h_ev"])
        mp_dev = cla.Array(q_comp, (n_src, n_sh), dt, data=slot["mp_buf"])
        loc_dev = cla.Array(q_comp, (n_tgt, n_sh), dt, data=slot["loc_buf"])
        ev_comp, step_comp_evs = _enqueue_m2l_compute(mp_dev, loc_dev, comp_wait)
        q_comp.flush()
        slot["comp_ev"] = prev_comp_ev = ev_comp
        comp_evs.extend(step_comp_evs)

        # Stage 3: Async D2H on q_d2h (waits only on ev_comp!)
        dst_host = (
            slot["p_out_map"]
            if slot["p_out_map"] is not None
            else host_loc_out[s_idx]
        )
        ev_d2h = cl.enqueue_copy(
            q_d2h, dst_host, slot["loc_buf"], is_blocking=False, wait_for=[ev_comp]
        )
        q_d2h.flush()
        slot["d2h_ev"] = ev_d2h
        d2h_evs.append(ev_d2h)

    q_h2d.finish()
    q_comp.finish()
    q_d2h.finish()
    wall_ms = (time.perf_counter() - t_wall0) * 1.0e3

    h2d_times = [_event_elapsed_ms_ooc(ev) for ev in h2d_evs]
    comp_times = [_event_elapsed_ms_ooc(ev) for ev in comp_evs]
    d2h_times = [_event_elapsed_ms_ooc(ev) for ev in d2h_evs]
    h2d_ms = float(sum(t for t in h2d_times if t is not None))
    compute_ms = float(sum(t for t in comp_times if t is not None))
    d2h_ms = float(sum(t for t in d2h_times if t is not None))

    # Release pinned maps & tracked buffers cleanly
    for slot in slots:
        if slot["p_in_buf"] is not None and slot["p_in_map"] is not None:
            slot["p_in_map"].base.release(q_h2d)
        if slot["p_out_buf"] is not None and slot["p_out_map"] is not None:
            slot["p_out_map"].base.release(q_d2h)
        allocator.release(mp_nbytes + loc_nbytes)

    denom_bound = max(compute_ms, h2d_ms + d2h_ms, 1e-9)
    overlap_eff = (h2d_ms + compute_ms + d2h_ms) / max(wall_ms, 1e-9)
    bound_ratio = wall_ms / denom_bound
    total_pcie_bytes = int(n_bricks) * (mp_nbytes + loc_nbytes)
    eff_pcie_gbs = (total_pcie_bytes / 1.0e9) / max((h2d_ms + d2h_ms) * 1.0e-3, 1e-9)

    return {
        "brick_side": side,
        "n_bricks": int(n_bricks),
        "order": int(order),
        "n_modes": n_sh,
        "n_owned_per_brick": n_tgt,
        "n_halo_per_brick": n_halo,
        "list2_halo_ratio": float(n_halo) / float(n_tgt),
        "n_ring_slots": active_slots,
        "pinned_staging": pinned_ok,
        "wall_ms": wall_ms,
        "h2d_ms": h2d_ms,
        "compute_ms": compute_ms,
        "d2h_ms": d2h_ms,
        "overlap_eff": overlap_eff,
        "bound_ratio": bound_ratio,
        "pcie_bandwidth_gbs": eff_pcie_gbs,
        "total_pcie_bytes": total_pcie_bytes,
        "peak_vram_bytes": int(allocator.peak_bytes),
        "vram_budget_bytes": int(vram_budget_bytes),
    }
