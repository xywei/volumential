# SPDX-License-Identifier: MIT
# ruff: noqa: N803
"""Batched multi-RHS OpenCL launch wrappers for PDE-conforming FMM.

All batched launches execute directly on the single-RHS natural ``@kernel``
definitions via :meth:`~loopty.Schedule.batch` and peeled tiling
(:mod:`._batch_schedules`), using zero-copy transposed views so the innermost
mode/target axis stays unit-stride.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows, Schedule

from volumential._runtime.device import collect_events, resolve_transform_kind
from volumential._runtime.schedule import select_2d_schedule, specialize_schedule
from volumential.fmm.pde_conforming.kernels._batch_schedules import (
    pde_box_disp_mass_batch_schedule,
    pde_compressed_list1_add_disp_batch_schedule,
    pde_direct_add_l2p_batch_schedule,
    pde_extract_modes_batch_box_scale_schedule,
    pde_gather_scale_slice_batch_schedule,
    pde_octant_butterfly_scatter_batch_schedule,
    pde_orbit_list1_batch_csr_cpu_schedule,
    pde_orbit_list1_batch_csr_gpu_schedule,
    pde_orbit_list1_batch_outer_gpu_schedule,
    pde_orbit_list1_batch_svd_project_schedule,
    pde_orbit_list1_batch_svd_reconstruct_schedule,
    pde_orbit_list1_batch_tiled_schedule,
    pde_stream_case_list1_batch_tiled_schedule,
)
from volumential.fmm.pde_conforming.kernels._plans import (
    _MAX_I32,
    _OUTER_ACC_BUDGET_BYTES,
    PDEList1OrbitPlan,
    PDEList1StreamPlan,
    _dev_max_wg_l0,
    _noop_marker,
    _require_pyopencl,
)
from volumential.fmm.pde_conforming.kernels._runners import (
    _zero_device_buffer,
    run_extract_modes,
    run_parity_matvec,
)
from volumential.fmm.pde_conforming.kernels._schedules import (
    pde_unpack_fp16_col_scaled_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

    from volumential.fmm.pde_conforming.basis import _OctantButterflyMeta


def _choose_pde_batch_tile_k(
    n_rhs_val: int, kind: str, val_dt: np.dtype[Any]
) -> int:
    """Select register-blocking ``tile_k`` for batched PDE-conforming GEMMs."""
    is_wide = val_dt.itemsize >= 16
    if n_rhs_val >= 8 and not is_wide:
        return 8
    if n_rhs_val >= 4:
        return 4
    if n_rhs_val >= 2:
        return 2
    return 1


def _launch_pde_tiled_k(
    queue: cl.CommandQueue,
    n_rhs_val: int,
    tile_k_main: int,
    sched_factory: Callable[[int], Schedule],
    wait_for: Sequence[cl.Event] | None,
    check_once: tuple[str, ...],
    kwargs: dict[str, Any],
) -> cl.Event:
    """Launch a ``tile_k``-blocked batched PDE kernel with exact tail."""
    n_main = n_rhs_val // tile_k_main
    rem = n_rhs_val - n_main * tile_k_main
    cur_wait = wait_for
    evt: cl.Event | None = None
    if n_main > 0:
        evt = sched_factory(tile_k_main).launch(
            queue,
            wait_for=cur_wait,
            checking_once=check_once,
            auto_events=(rem == 0),
            n_kg=n_main,
            k_offset=0,
            **kwargs,
        )
        cur_wait = [evt]
    if rem > 0:
        evt = sched_factory(1).launch(
            queue,
            wait_for=cur_wait,
            checking_once=check_once,
            auto_events=True,
            n_kg=rem,
            k_offset=n_main * tile_k_main,
            **kwargs,
        )
    assert evt is not None
    return evt


def run_extract_modes_batch(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array,
    mode_idx_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array,
    *,
    box_scale_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Extract Chebyshev modes for ``(n_boxes, K, n_q)`` tensors on *queue*."""
    n_b_val, n_k_val, n_q_val = map(int, x_dev.shape)
    n_m_val = int(out_dev.shape[2])
    if box_scale_dev is None:
        return run_extract_modes(
            queue,
            x_dev.reshape(n_b_val * n_k_val, n_q_val),
            mode_idx_dev,
            out_dev.reshape(n_b_val * n_k_val, n_m_val),
            box_scale_dev=None,
            transform=transform,
            wait_for=wait_for,
        )
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_extract_modes_batch_box_scale_schedule(kind, wg_use),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    evt = sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("mode_idx",),
        auto_events=True,
        n_q=n_q_val,
        n_modes=n_m_val,
        x=x_dev.transpose((1, 0, 2)),
        mode_idx=mode_idx_dev,
        box_scale=box_scale_dev,
        out=out_dev.transpose((1, 0, 2)),
    )
    out_dev.add_event(evt)
    return evt


def run_octant_butterfly_scatter_batch(
    queue: cl.CommandQueue,
    y_oct_dev: pyopencl.array.Array,
    oct_meta: _OctantButterflyMeta,
    tgt_gidx_dev: pyopencl.array.Array,
    pot_dev: pyopencl.array.Array,
    *,
    accumulate: bool,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_octant_butterfly_scatter_batch`` for ``(n_boxes, K,
    n_par*n_oct)``.
    """
    n_b_val, n_k_val = int(y_oct_dev.shape[0]), int(y_oct_dev.shape[1])
    val_dt, out_dt = np.dtype(y_oct_dev.dtype), np.dtype(pot_dev.dtype)
    par_signs_dev = oct_meta.node_par_signs_dev
    if np.dtype(par_signs_dev.dtype) != val_dt:
        par_signs_dev = par_signs_dev.with_queue(queue).astype(val_dt, queue=queue)
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_octant_butterfly_scatter_batch_schedule(kind, wg_use),
        ("T_val", val_dt),
        ("T_out", out_dt),
        ("accumulate", bool(accumulate)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("node_oct_idx", "tgt_gidx"),
        auto_events=True,
        n_q=int(oct_meta.n_q),
        n_par=int(oct_meta.n_par),
        n_oct=int(oct_meta.n_oct),
        n_pts=int(pot_dev.shape[1]),
        y_oct=y_oct_dev.reshape(n_b_val, n_k_val, oct_meta.n_par, oct_meta.n_oct),
        node_oct_idx=oct_meta.node_oct_idx_dev,
        node_par_signs=par_signs_dev,
        tgt_gidx=tgt_gidx_dev,
        pot=pot_dev,
        n_rhs=n_k_val,
    )


def run_box_disp_mass_batch(
    queue: cl.CommandQueue,
    src_act_dev: pyopencl.array.Array,
    disp_w_src_dev: pyopencl.array.Array,
    box_scale_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_box_disp_mass_batch`` on *queue*."""
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_box_disp_mass_batch_schedule(kind, wg_use),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    evt = sched.launch(
        queue,
        wait_for=wait_for,
        auto_events=True,
        n_src=int(src_act_dev.shape[2]),
        src_act=src_act_dev.transpose((1, 0, 2)),
        disp_w_src=disp_w_src_dev,
        box_scale=box_scale_dev,
        out=out_dev.transpose((1, 0)),
    )
    out_dev.add_event(evt)
    return evt


def _maybe_add_disp_mass_batch(
    queue: cl.CommandQueue,
    u_H_dev: pyopencl.array.Array,
    n_tboxes_val: int,
    box_disp_mass_dev: pyopencl.array.Array | None,
    csr_starts_dev: pyopencl.array.Array | None,
    pair_sbox_dev: pyopencl.array.Array | None,
    n_pairs: int,
    transform: str,
    evt: cl.Event,
) -> cl.Event:
    """Add optional 2D Laplace rank-1 displacement mass across all RHSs."""
    u_H_dev.add_event(evt)
    if (
        box_disp_mass_dev is None
        or n_tboxes_val <= 0
        or n_pairs <= 0
        or csr_starts_dev is None
        or pair_sbox_dev is None
    ):
        return evt
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_compressed_list1_add_disp_batch_schedule(kind, wg_use),
        ("T_val", np.dtype(u_H_dev.dtype)),
    )
    evt = sched.launch(
        queue,
        wait_for=[evt],
        checking_once=("pair_sbox",),
        auto_events=True,
        pair_sbox=Rows(pair_sbox_dev[:n_pairs], offsets=csr_starts_dev),
        box_disp_mass=box_disp_mass_dev,
        u_H_col0=u_H_dev[:n_tboxes_val, :, 0],
    )
    u_H_dev.add_event(evt)
    return evt


def run_direct_add_l2p_batch(
    queue: cl.CommandQueue,
    local_exps_dev: pyopencl.array.Array,
    tgt_pos_dev: pyopencl.array.Array,
    loc_idx_dev: pyopencl.array.Array,
    h_scale_dev: pyopencl.array.Array,
    u_H_dev: pyopencl.array.Array,
    *,
    n_copy: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_direct_add_l2p_batch`` on *queue*."""
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_direct_add_l2p_batch_schedule(kind, wg_use),
        ("T_in", np.dtype(local_exps_dev.dtype)),
        ("T_scale", np.dtype(h_scale_dev.dtype)),
        ("T_out", np.dtype(u_H_dev.dtype)),
    )
    evt = sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("tgt_pos", "loc_idx"),
        auto_events=True,
        n_copy=int(n_copy),
        local_exps=local_exps_dev[:, :, :n_copy],
        tgt_pos=tgt_pos_dev,
        loc_idx=loc_idx_dev,
        h_scale=h_scale_dev,
        u_H=u_H_dev[:, :, :n_copy].transpose((1, 0, 2)),
    )
    u_H_dev.add_event(evt)
    return evt


def run_gather_scale_slice_batch(
    queue: cl.CommandQueue,
    local_exps_dev: pyopencl.array.Array,
    loc_idx_dev: pyopencl.array.Array,
    slice_scale_dev: pyopencl.array.Array,
    slice_out_dev: pyopencl.array.Array,
    *,
    slice_offset: int,
    n_slice: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_gather_scale_slice_batch`` on *queue*."""
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_gather_scale_slice_batch_schedule(kind, wg_use),
        ("T_in", np.dtype(local_exps_dev.dtype)),
        ("T_scale", np.dtype(slice_scale_dev.dtype)),
        ("T_out", np.dtype(slice_out_dev.dtype)),
    )
    evt = sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("loc_idx",),
        auto_events=True,
        n_slice=int(n_slice),
        local_exps=local_exps_dev[:, :, slice_offset : slice_offset + n_slice],
        loc_idx=loc_idx_dev,
        slice_scale=slice_scale_dev,
        slice_out=slice_out_dev.transpose((1, 0, 2)),
    )
    slice_out_dev.add_event(evt)
    return evt


def run_orbit_resident_list1_batch(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    orbit_tables: Any,
    orbit_plan: PDEList1OrbitPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
    backend: str | None = None,
    fold: bool = False,
) -> cl.Event:
    """Execute batched multi-RHS orbit-resident List 1 via Loopty GEMM kernels.

    Operates on ``src_l2_dev (n_active_boxes, K, n_src)`` and writes
    ``u_H_dev (n_tboxes, K, n_tgt)``, sharing every canonical orbit table load,
    CSR metadata load, and target-$S_d$ post-transform across all ``K`` RHSs.
    With ``fold=True`` mirrored neighbours share their products
    (:mod:`volumential.fmm.list1_fold`), one right-hand side after the other, in
    compiled C if ``backend="loopty-c"`` and else on *queue*.
    """
    _, cla = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev, box_disp_mass_dev)

    if fold:
        from volumential.fmm.pde_conforming._orbit_fold import run_folded_orbit_list1

        evt_f = run_folded_orbit_list1(
            queue,
            src_l2_dev,
            orbit_tables,
            orbit_plan,
            u_H_dev,
            backend=backend,
            transform=transform,
            allocator=allocator,
            wait_for=collect_events(wait_for, box_disp_mass_dev),
        )
        return _maybe_add_disp_mass_batch(
            queue,
            u_H_dev,
            orbit_plan.n_tboxes,
            box_disp_mass_dev,
            csr_starts_dev,
            pair_sbox_dev,
            n_pairs,
            transform,
            evt_f,
        )

    val_dt = np.dtype(u_H_dev.dtype)
    n_rhs_val = int(src_l2_dev.shape[1])
    n_src_val = int(src_l2_dev.shape[2])
    n_tgt_val = int(u_H_dev.shape[2])
    n_tb = orbit_plan.n_tboxes
    kind, wg = resolve_transform_kind(queue, transform)
    tile_k_main = _choose_pde_batch_tile_k(n_rhs_val, kind, val_dt)
    wg_h = min(64, max(1, int(wg))) if kind == "gpu" else 1
    src_l2_batched = src_l2_dev.transpose((1, 0, 2))

    src_par_dev = orbit_tables.src_mode_parity_dev
    tgt_par_dev = orbit_tables.tgt_mode_parity_dev
    src_gather_dev = orbit_tables.src_perm_gather_dev
    assert (
        src_par_dev is not None
        and tgt_par_dev is not None
        and src_gather_dev is not None
    )

    src_perm_rows = (
        orbit_tables.src_perm_rows_dev
        if getattr(orbit_tables, "src_perm_rows_dev", ())
        else tuple(
            src_gather_dev[p_i] for p_i in range(int(src_gather_dev.shape[0]))
        )
    )

    # Fast path 1: Low-launch peeled CSR orbit-resident batched GEMM.
    t_orbs_packed = getattr(orbit_tables, "T_orbits_packed_dev", None)
    if (
        orbit_plan.csr_groups
        and t_orbs_packed is not None
        and not orbit_tables.uses_svd
        and not orbit_tables.uses_fp16
    ):
        u_out = u_H_dev[:n_tb]
        has_id_grp = any(g.tgt_transform_id == 0 for g in orbit_plan.csr_groups)
        has_non_id = any(g.tgt_transform_id != 0 for g in orbit_plan.csr_groups)
        cur_wait: Sequence[cl.Event] | None = wait_for
        evt_c: cl.Event | None = None
        if not has_id_grp:
            evt_c = _zero_device_buffer(queue, u_out, cur_wait, transform=transform)
            cur_wait = [evt_c]

        u_pi_csr: pyopencl.array.Array | None = None
        box_range_batch: pyopencl.array.Array | None = None
        if has_non_id:
            u_pi_csr = cla.empty(
                queue,
                (n_tb, n_rhs_val, n_tgt_val),
                dtype=val_dt,
                allocator=allocator,
            )
            box_range_batch = cla.to_device(
                queue,
                np.arange(
                    n_tb * n_rhs_val,
                    dtype=np.int64 if n_tb * n_rhs_val > _MAX_I32 else np.int32,
                ),
            )

        csr_sched = (
            pde_orbit_list1_batch_csr_cpu_schedule(tile_k_main, val_dtype=val_dt)
            if kind == "cpu"
            else pde_orbit_list1_batch_csr_gpu_schedule(
                tile_k_main, wg_h, val_dtype=val_dt
            )
        )

        for grp in orbit_plan.csr_groups:
            target_buf = u_out if grp.tgt_transform_id == 0 else u_pi_csr
            assert target_buf is not None
            evt_c = csr_sched.launch(
                queue,
                wait_for=cur_wait,
                checking_once=(
                    "src_perm",
                    "pair_sbox",
                    "pair_oid",
                    "pair_bcode",
                    "pair_scale",
                ),
                auto_events=True,
                n_src=n_src_val,
                n_tgt=n_tgt_val,
                src_l2=src_l2_batched,
                T_orbits=t_orbs_packed,
                src_perm=src_perm_rows[grp.perm_idx],
                src_par=src_par_dev,
                tgt_par=tgt_par_dev,
                pair_sbox=grp.pair_sbox_rows,
                pair_oid=grp.pair_oid_rows,
                pair_bcode=grp.pair_bcode_rows,
                pair_scale=grp.pair_scale_rows,
                u_H=target_buf.transpose((1, 0, 2)),
            )
            target_buf.add_event(evt_c)
            if grp.tgt_transform_id != 0:
                assert box_range_batch is not None
                pmat = orbit_tables.tgt_perm_mats_dev[grp.tgt_transform_id]
                assert pmat is not None
                evt_c = run_parity_matvec(
                    queue,
                    target_buf.reshape(n_tb * n_rhs_val, n_tgt_val),
                    pmat,
                    u_out.reshape(n_tb * n_rhs_val, n_tgt_val),
                    src_idx_dev=box_range_batch,
                    dst_idx_dev=box_range_batch,
                    accumulate=True,
                    transform=transform,
                    wait_for=[evt_c],
                )
            cur_wait = [evt_c]

        assert evt_c is not None
        if u_pi_csr is not None:
            u_pi_csr.add_event(evt_c)
            del u_pi_csr
        return _maybe_add_disp_mass_batch(
            queue,
            u_H_dev,
            n_tb,
            box_disp_mass_dev,
            csr_starts_dev,
            pair_sbox_dev,
            n_pairs,
            transform,
            evt_c,
        )

    # Fast path 2: Step-based batched orbit GEMM (FP16 unpacked, SVD, or non-CSR
    # plans).
    u_out = u_H_dev[:n_tb]
    evt = _zero_device_buffer(queue, u_out, wait_for, transform=transform)
    if not orbit_plan.steps_by_tgt_tf:
        return evt

    svd_ranks = orbit_tables.svd_orbit_ranks
    svd_orbs_dev = orbit_tables.svd_orbits_dev
    t_orbs_dev = orbit_tables.T_orbits_dev
    fp16_bits_dev = orbit_tables.T_orbits_fp16_bits_dev
    fp16_scales_dev = orbit_tables.T_orbits_fp16_scales_dev

    fp16_unpack_buf: pyopencl.array.Array | None = None
    fp16_unpack_sched: Any = None
    last_unpacked_oid: int | None = None

    svd_tmp_buf: pyopencl.array.Array | None = None
    if svd_ranks and svd_orbs_dev:
        max_rank = max(svd_ranks.values())
        if max_rank > 0:
            max_p = max(
                int(s.n_pairs)
                for _, grp in orbit_plan.steps_by_tgt_tf
                for s in grp
                if s.orbit_id in svd_ranks
            )
            svd_tmp_buf = cla.empty(
                queue,
                (max_p * n_rhs_val * max_rank,),
                dtype=val_dt,
                allocator=allocator,
            )

    has_non_id_tf = any(tf_id != 0 for tf_id, _ in orbit_plan.steps_by_tgt_tf)
    u_pi_dev: pyopencl.array.Array | None = None
    box_range_batch_s: pyopencl.array.Array | None = None
    if has_non_id_tf:
        u_pi_dev = cla.empty(
            queue, (n_tb, n_rhs_val, n_tgt_val), dtype=val_dt, allocator=allocator
        )
        box_range_batch_s = cla.to_device(
            queue,
            np.arange(
                n_tb * n_rhs_val,
                dtype=np.int64 if n_tb * n_rhs_val > _MAX_I32 else np.int32,
            ),
        )

    use_outer_gpu = kind == "gpu" and n_tgt_val >= 64 and wg >= 32
    op_th = 2
    max_wg_l0 = _dev_max_wg_l0(queue)
    op_wg = (
        64
        if (
            max_wg_l0 >= 512
            and n_tgt_val >= 128
            and (n_tgt_val % 128) * 8 <= n_tgt_val
        )
        else 32
    )
    tile_k_outer = min(
        tile_k_main,
        max(1, _OUTER_ACC_BUDGET_BYTES // (op_th * int(val_dt.itemsize))),
    )
    op_bn = op_th * op_wg
    n_gh_op = n_tgt_val // op_bn if use_outer_gpu else 0
    h_main_op = n_gh_op * op_bn
    h_rem_op = n_tgt_val - h_main_op
    dense_tiled_sched = pde_orbit_list1_batch_tiled_schedule(
        kind, tile_k_main, wg_h, val_dtype=val_dt
    )

    def _get_dense_orbit_dev(
        oid: int, cur_evt: cl.Event
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        nonlocal fp16_unpack_buf, fp16_unpack_sched, last_unpacked_oid
        if t_orbs_dev is not None and oid in t_orbs_dev:
            return t_orbs_dev[oid], cur_evt
        assert fp16_bits_dev is not None and fp16_scales_dev is not None
        if fp16_unpack_buf is None:
            fp16_unpack_buf = cla.empty(
                queue, (n_src_val, n_tgt_val), dtype=np.float32, allocator=allocator
            )
            fp16_unpack_sched = select_2d_schedule(
                pde_unpack_fp16_col_scaled_schedule,
                queue,
                transform,
                n_tgt_val,
                n_src_val,
            )
        if last_unpacked_oid != oid:
            cur_evt = fp16_unpack_sched.launch(
                queue,
                wait_for=[cur_evt],
                auto_events=True,
                in_bits=fp16_bits_dev[oid],
                col_scales=fp16_scales_dev[oid],
                out=fp16_unpack_buf,
            )
            last_unpacked_oid = oid
        return fp16_unpack_buf, cur_evt

    for tf_id, steps in orbit_plan.steps_by_tgt_tf:
        if tf_id == 0:
            u_accum = u_out
        else:
            assert u_pi_dev is not None
            evt = _zero_device_buffer(queue, u_pi_dev, [evt], transform=transform)
            u_accum = u_pi_dev
        u_accum_batched = u_accum.transpose((1, 0, 2))

        for step in steps:
            oid = step.orbit_id
            bc_u8 = np.uint8(step.b_code)
            src_perm_row = src_perm_rows[step.perm_idx]

            if oid in svd_ranks:
                rank_o = int(svd_ranks[oid])
                if rank_o <= 0:
                    continue
                assert svd_orbs_dev is not None and svd_tmp_buf is not None
                u_orb_dev, v_orb_dev = svd_orbs_dev[oid]
                tmp_view = svd_tmp_buf[: step.n_pairs * n_rhs_val * rank_o].reshape(
                    n_rhs_val, step.n_pairs, 1, rank_o
                )
                proj_sched = pde_orbit_list1_batch_svd_project_schedule(
                    kind, tile_k_main, wg_h, val_dtype=val_dt
                )
                rec_sched = pde_orbit_list1_batch_svd_reconstruct_schedule(
                    kind, tile_k_main, wg_h, val_dtype=val_dt
                )
                evt = proj_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("src_perm", "sbox_idx"),
                    auto_events=True,
                    n_src=n_src_val,
                    n_rank=rank_o,
                    b_code=bc_u8,
                    src_l2=src_l2_batched,
                    U_orb=u_orb_dev,
                    src_perm=src_perm_row,
                    src_par=src_par_dev,
                    sbox_idx=step.sbox_idx_dev.reshape(step.n_pairs, 1),
                    scale=step.scale_dev.reshape(step.n_pairs, 1),
                    tmp=tmp_view,
                )
                evt = rec_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("tbox_idx",),
                    auto_events=True,
                    n_rank=rank_o,
                    n_tgt=n_tgt_val,
                    b_code=bc_u8,
                    tmp=tmp_view,
                    V_orb=v_orb_dev,
                    tgt_par=tgt_par_dev,
                    tbox_idx=step.tbox_idx_dev.reshape(step.n_pairs, 1),
                    u_H=u_accum_batched,
                )
                u_accum.add_event(evt)
                continue

            t_orb_dev, evt = _get_dense_orbit_dev(oid, evt)
            if use_outer_gpu and n_gh_op > 0:
                evt = _launch_pde_tiled_k(
                    queue,
                    n_rhs_val,
                    tile_k_outer,
                    lambda tk: pde_orbit_list1_batch_outer_gpu_schedule(
                        tk, op_th, op_wg, val_dtype=val_dt
                    ),
                    [evt],
                    ("src_perm", "tbox_idx", "sbox_idx"),
                    {
                        "n_rhs": n_rhs_val,
                        "n_src": n_src_val,
                        "n_tgt": n_tgt_val,
                        "n_gh": n_gh_op,
                        "b_code": bc_u8,
                        "src_l2": src_l2_dev,
                        "T_orb": t_orb_dev,
                        "src_perm": src_perm_row,
                        "src_par": src_par_dev,
                        "tgt_par": tgt_par_dev,
                        "tbox_idx": step.tbox_idx_dev,
                        "sbox_idx": step.sbox_idx_dev,
                        "scale": step.scale_dev,
                        "u_H": u_accum,
                    },
                )
                if h_rem_op > 0:
                    evt = dense_tiled_sched.launch(
                        queue,
                        wait_for=[evt],
                        checking_once=("src_perm", "tbox_idx", "sbox_idx"),
                        auto_events=True,
                        n_src=n_src_val,
                        n_tgt=h_rem_op,
                        b_code=bc_u8,
                        src_l2=src_l2_batched,
                        T_orb=t_orb_dev[:, h_main_op:],
                        src_perm=src_perm_row,
                        src_par=src_par_dev,
                        tgt_par=tgt_par_dev[h_main_op:],
                        tbox_idx=step.tbox_idx_dev,
                        sbox_idx=step.sbox_idx_dev,
                        scale=step.scale_dev,
                        u_H=u_accum[:, :, h_main_op:].transpose((1, 0, 2)),
                    )
                u_accum.add_event(evt)
            else:
                evt = dense_tiled_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("src_perm", "tbox_idx", "sbox_idx"),
                    auto_events=True,
                    n_src=n_src_val,
                    n_tgt=n_tgt_val,
                    b_code=bc_u8,
                    src_l2=src_l2_batched,
                    T_orb=t_orb_dev,
                    src_perm=src_perm_row,
                    src_par=src_par_dev,
                    tgt_par=tgt_par_dev,
                    tbox_idx=step.tbox_idx_dev,
                    sbox_idx=step.sbox_idx_dev,
                    scale=step.scale_dev,
                    u_H=u_accum_batched,
                )
                u_accum.add_event(evt)

        if tf_id != 0:
            assert u_pi_dev is not None and box_range_batch_s is not None
            pmat = orbit_tables.tgt_perm_mats_dev[tf_id]
            assert pmat is not None
            evt = run_parity_matvec(
                queue,
                u_pi_dev.reshape(n_tb * n_rhs_val, n_tgt_val),
                pmat,
                u_out.reshape(n_tb * n_rhs_val, n_tgt_val),
                src_idx_dev=box_range_batch_s,
                dst_idx_dev=box_range_batch_s,
                accumulate=True,
                transform=transform,
                wait_for=[evt],
            )

    if u_pi_dev is not None:
        u_pi_dev.add_event(evt)
        del u_pi_dev
    if svd_tmp_buf is not None:
        svd_tmp_buf.add_event(evt)
        del svd_tmp_buf
    if fp16_unpack_buf is not None:
        fp16_unpack_buf.add_event(evt)
        del fp16_unpack_buf

    return _maybe_add_disp_mass_batch(
        queue,
        u_H_dev,
        n_tb,
        box_disp_mass_dev,
        csr_starts_dev,
        pair_sbox_dev,
        n_pairs,
        transform,
        evt,
    )


def run_case_list1_batch(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array | Mapping[int, pyopencl.array.Array] | None,
    T_cases_T_host: Mapping[int, np.ndarray] | None,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute batched multi-RHS dense case-grouped List 1 sharing ``T_case`` across
    ``K`` RHSs.
    """
    _, cla = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev, box_disp_mass_dev)
    val_dt = np.dtype(u_H_dev.dtype)
    n_rhs_val = int(src_l2_dev.shape[1])
    n_tb = stream_plan.n_tboxes
    u_out = u_H_dev[:n_tb]
    evt = _zero_device_buffer(queue, u_out, wait_for, transform=transform)
    kind, wg = resolve_transform_kind(queue, transform)
    tile_k_main = _choose_pde_batch_tile_k(n_rhs_val, kind, val_dt)
    wg_h = min(64, max(1, int(wg))) if kind == "gpu" else 1

    for step in stream_plan.steps:
        cid = step.case_id
        t_case_dev: pyopencl.array.Array
        uploaded = False
        if T_cases_T_dev is not None and (
            isinstance(T_cases_T_dev, cla.Array) or cid in T_cases_T_dev
        ):
            t_case_dev = T_cases_T_dev[cid]
        else:
            assert T_cases_T_host is not None
            t_case_dev = cla.to_device(
                queue,
                np.ascontiguousarray(T_cases_T_host[cid], dtype=val_dt),
                allocator=allocator,
            )
            uploaded = True
        evt = _launch_pde_tiled_k(
            queue,
            n_rhs_val,
            tile_k_main,
            lambda tk: pde_stream_case_list1_batch_tiled_schedule(
                kind, tk, wg_h, val_dtype=val_dt
            ),
            [evt],
            ("tbox_idx", "sbox_idx"),
            {
                "n_rhs": n_rhs_val,
                "n_src": int(src_l2_dev.shape[2]),
                "n_tgt": int(u_out.shape[2]),
                "src_l2": src_l2_dev,
                "T_case": t_case_dev,
                "tbox_idx": step.tbox_idx_dev,
                "sbox_idx": step.sbox_idx_dev,
                "scale": step.scale_dev,
                "u_H": u_out,
            },
        )
        u_out.add_event(evt)
        if uploaded:
            t_case_dev.add_event(evt)
            del t_case_dev

    return _maybe_add_disp_mass_batch(
        queue,
        u_H_dev,
        n_tb,
        box_disp_mass_dev,
        csr_starts_dev,
        pair_sbox_dev,
        n_pairs,
        transform,
        evt,
    )
