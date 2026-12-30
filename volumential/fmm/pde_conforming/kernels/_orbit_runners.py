# SPDX-License-Identifier: MIT
# ruff: noqa: N803
"""Resident CSR and orbit-compressed single-RHS List 1 OpenCL runners."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows
from loopty.backends.known_faults import FaultyCompilerError

from volumential._runtime.device import (
    choose_gpu_2d_wg,
    collect_events,
    resolve_transform_kind,
)
from volumential._runtime.schedule import (
    select_2d_schedule,
    specialize_schedule,
)
from volumential._runtime.tensor_ops import scatter_boxes
from volumential.fmm.pde_conforming.kernels._plans import (
    PDEList1CPUPlan,
    PDEList1GPUPlan,
    PDEList1OrbitPlan,
    PDEList1OrbitStep,
    _build_gpu_plan_from_dev,
    _choose_gpu_outer_product_params as _default_choose_gpu_outer_product_params,
    _choose_gpu_tiled_list1_wg,
    _choose_local_list1_params,
    _choose_svd_tile_b,
    _is_wg_error,
    _noop_marker,
    _require_pyopencl,
)
from volumential.fmm.pde_conforming.kernels._runners import (
    _maybe_add_disp_mass,
    _zero_device_buffer,
    run_parity_matvec,
)
from volumential.fmm.pde_conforming.kernels._schedules import (
    pde_compressed_list1_cpu_tiled_schedule,
    pde_compressed_list1_csr_schedule,
    pde_compressed_list1_gpu_outer_schedule,
    pde_compressed_list1_gpu_tiled_schedule,
    pde_compressed_list1_gpu_tiled_tail_schedule,
    pde_compressed_list1_local_gpu_schedule,
    pde_orbit_list1_csr_schedule,
    pde_orbit_list1_flat_schedule,
    pde_orbit_list1_outer_gpu_schedule,
    pde_orbit_list1_svd_project_schedule,
    pde_orbit_list1_svd_reconstruct_schedule,
    pde_orbit_list1_tiled_schedule,
    pde_unpack_fp16_col_scaled_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _choose_gpu_outer_product_params(*args: Any, **kwargs: Any) -> Any:
    """Resolve ``_choose_gpu_outer_product_params`` through the package facade so
    monkeypatches on ``volumential.fmm.pde_conforming.kernels`` take effect.
    """
    facade = sys.modules.get("volumential.fmm.pde_conforming.kernels")
    fn = getattr(
        facade,
        "_choose_gpu_outer_product_params",
        _default_choose_gpu_outer_product_params,
    )
    return fn(*args, **kwargs)


def _run_cpu_plan_remainder(
    queue: cl.CommandQueue,
    cpu_plan: PDEList1CPUPlan,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array,
    u_H_dev: pyopencl.array.Array,
    *,
    kind: str,
    wg: int,
    wait_for: Sequence[cl.Event] | None,
) -> cl.Event | None:
    """Run CSR fallback for remainder boxes not covered by shared-stencil buckets."""
    if cpu_plan.rem_tbox_idx_dev is None:
        return None
    _, cla = _require_pyopencl()
    assert (
        cpu_plan.rem_csr_starts_dev is not None
        and cpu_plan.rem_pair_sbox_dev is not None
    )
    assert (
        cpu_plan.rem_pair_case_idx_dev is not None
        and cpu_plan.rem_pair_scale_dev is not None
    )
    n_rem = int(cpu_plan.rem_tbox_idx_dev.size)
    u_rem = cla.empty(queue, (n_rem, int(u_H_dev.shape[1])), dtype=u_H_dev.dtype)
    if kind == "cpu":
        rem_sched = pde_compressed_list1_csr_schedule("cpu")
    else:
        in_wg, out_wg = choose_gpu_2d_wg(queue, wg, int(u_H_dev.shape[1]), n_rem)
        rem_sched = pde_compressed_list1_csr_schedule("gpu", in_wg, out_wg)
    evt = rem_sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("pair_sbox", "pair_case_idx", "pair_scale"),
        auto_events=True,
        n_src=int(src_l2_dev.shape[1]),
        n_tgt=int(u_H_dev.shape[1]),
        src_l2=src_l2_dev,
        T_cases_T=T_cases_T_dev,
        pair_sbox=Rows(
            cpu_plan.rem_pair_sbox_dev, offsets=cpu_plan.rem_csr_starts_dev
        ),
        pair_case_idx=Rows(
            cpu_plan.rem_pair_case_idx_dev, offsets=cpu_plan.rem_csr_starts_dev
        ),
        pair_scale=Rows(
            cpu_plan.rem_pair_scale_dev, offsets=cpu_plan.rem_csr_starts_dev
        ),
        u_H=u_rem,
    )
    _, evt = scatter_boxes(
        queue,
        u_rem,
        cpu_plan.rem_tbox_idx_dev,
        u_H_dev,
        accumulate=False,
        transform=kind,
        wait_for=[evt],
    )
    return evt


def run_compressed_list1_csr(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array,
    csr_starts_dev: pyopencl.array.Array,
    pair_sbox_dev: pyopencl.array.Array,
    pair_case_idx_dev: pyopencl.array.Array,
    pair_scale_dev: pyopencl.array.Array,
    u_H_dev: pyopencl.array.Array,
    *,
    n_pairs: int,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    gpu_plan: PDEList1GPUPlan | None = None,
    cpu_plan: PDEList1CPUPlan | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch compressed List 1 (and optional displacement add) on *queue*."""
    cl, _ = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(
            queue,
            u_H_dev,
            wait_for,
            src_l2_dev,
            T_cases_T_dev,
            csr_starts_dev,
            pair_sbox_dev,
            pair_case_idx_dev,
            pair_scale_dev,
            box_disp_mass_dev,
        )

    sbox_vals, cid_vals, scale_vals = (
        pair_sbox_dev[:n_pairs],
        pair_case_idx_dev[:n_pairs],
        pair_scale_dev[:n_pairs],
    )
    kind, wg = resolve_transform_kind(queue, transform)
    pair_sbox = Rows(sbox_vals, offsets=csr_starts_dev)
    n_src_v, n_tgt_v = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])

    def _launch_flat_csr() -> cl.Event:
        sched = (
            pde_compressed_list1_csr_schedule("cpu")
            if kind == "cpu"
            else pde_compressed_list1_csr_schedule(
                "gpu", *choose_gpu_2d_wg(queue, wg, n_tgt_v, int(u_H_dev.shape[0]))
            )
        )
        return sched.launch(
            queue,
            wait_for=wait_for,
            checking_once=("pair_sbox", "pair_case_idx", "pair_scale"),
            auto_events=True,
            n_src=n_src_v,
            n_tgt=n_tgt_v,
            src_l2=src_l2_dev,
            T_cases_T=T_cases_T_dev,
            pair_sbox=pair_sbox,
            pair_case_idx=Rows(cid_vals, offsets=csr_starts_dev),
            pair_scale=Rows(scale_vals, offsets=csr_starts_dev),
            u_H=u_H_dev,
        )

    evt: cl.Event | None = None
    can_use_cpu_plan = (
        cpu_plan is not None
        and bool(cpu_plan.buckets)
        and (not cpu_plan.has_empty_boxes or u_H_dev.flags.c_contiguous)
    )
    if kind == "cpu":
        if can_use_cpu_plan:
            assert cpu_plan is not None
            cur_wait = wait_for
            if cpu_plan.has_empty_boxes:
                evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                cur_wait = [evt]
            sched = pde_compressed_list1_cpu_tiled_schedule(cpu_plan.tile_b)
            for bkt in cpu_plan.buckets:
                evt = sched.launch(
                    queue,
                    wait_for=cur_wait,
                    checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                    auto_events=True,
                    n_src=n_src_v,
                    n_tgt=n_tgt_v,
                    src_l2=src_l2_dev,
                    T_cases_T=T_cases_T_dev,
                    tbox_idx=bkt.tbox_idx_dev,
                    pair_sbox=bkt.pair_sbox_dev,
                    pair_case_idx=bkt.pair_case_idx_dev,
                    pair_scale=bkt.pair_scale_dev,
                    u_H=u_H_dev,
                )
                cur_wait = [evt]
            rem_evt = _run_cpu_plan_remainder(
                queue,
                cpu_plan,
                src_l2_dev,
                T_cases_T_dev,
                u_H_dev,
                kind="cpu",
                wg=wg,
                wait_for=cur_wait,
            )
            evt = rem_evt if rem_evt is not None else evt
            assert evt is not None
        else:
            evt = _launch_flat_csr()
    else:
        used_fast = False
        local_params = _choose_local_list1_params(
            queue, n_src_v, n_tgt_v, int(u_H_dev.dtype.itemsize)
        )
        if local_params is not None:
            src_cap, tgt_cap, local_wg = local_params
            plan = (
                gpu_plan
                if gpu_plan is not None
                else _build_gpu_plan_from_dev(
                    queue,
                    csr_starts_dev,
                    sbox_vals,
                    cid_vals,
                    scale_vals,
                    n_pairs,
                    wait_for=wait_for,
                )
            )
            needs_zero = plan.has_empty_boxes or not plan.buckets
            if not needs_zero or u_H_dev.flags.c_contiguous:
                try:
                    cur_wait = wait_for
                    if needs_zero:
                        evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                        cur_wait = [evt]
                    sched = specialize_schedule(
                        pde_compressed_list1_local_gpu_schedule(
                            src_cap, tgt_cap, local_wg
                        ),
                        ("T_val", np.dtype(u_H_dev.dtype)),
                    )
                    for bkt in plan.buckets:
                        evt = sched.launch(
                            queue,
                            wait_for=cur_wait,
                            checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                            auto_events=True,
                            n_src=n_src_v,
                            n_tgt=n_tgt_v,
                            src_l2=src_l2_dev,
                            T_cases_T=T_cases_T_dev,
                            tbox_idx=bkt.tbox_idx_dev,
                            pair_sbox=bkt.pair_sbox_dev,
                            pair_case_idx=bkt.pair_case_idx_dev,
                            pair_scale=bkt.pair_scale_dev,
                            u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                    if evt is None:
                        evt = _noop_marker(queue, u_H_dev, cur_wait)
                    used_fast = True
                except cl.LogicError as exc:
                    if not _is_wg_error(exc):
                        raise
                except FaultyCompilerError:
                    pass

        if not used_fast and can_use_cpu_plan:
            assert cpu_plan is not None
            n_tgt_res, val_dt_res = n_tgt_v, np.dtype(u_H_dev.dtype)
            outer_res = _choose_gpu_outer_product_params(
                queue, cpu_plan.tile_b, n_tgt_res, val_dt_res, mode="resident"
            )
            try:
                cur_wait = wait_for
                if cpu_plan.has_empty_boxes:
                    evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                    cur_wait = [evt]
                if outer_res is not None:
                    sub_b, op_th, op_wg = outer_res
                    n_sb_val = cpu_plan.tile_b // sub_b
                    op_bn = op_th * op_wg
                    n_gh_res = n_tgt_res // op_bn
                    h_main_res = n_gh_res * op_bn
                    h_rem_res = n_tgt_res - h_main_res
                    sched_outer = pde_compressed_list1_gpu_outer_schedule(
                        sub_b, op_th, op_wg, val_dtype=val_dt_res
                    )
                    sched_tail = (
                        pde_compressed_list1_gpu_tiled_tail_schedule(
                            cpu_plan.tile_b,
                            _choose_gpu_tiled_list1_wg(queue, h_rem_res),
                            val_dtype=val_dt_res,
                        )
                        if h_rem_res > 0
                        else None
                    )
                    for bkt in cpu_plan.buckets:
                        n_g_b, n_p_b = (
                            int(bkt.tbox_idx_dev.shape[0]),
                            int(bkt.pair_sbox_dev.shape[1]),
                        )
                        evt = sched_outer.launch(
                            queue,
                            wait_for=cur_wait,
                            checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                            auto_events=(h_rem_res == 0),
                            n_src=n_src_v,
                            n_tgt=n_tgt_v,
                            n_gh=n_gh_res,
                            src_l2=src_l2_dev,
                            T_cases_T=T_cases_T_dev,
                            tbox_idx=bkt.tbox_idx_dev.reshape(
                                n_g_b, n_sb_val, sub_b
                            ),
                            pair_sbox=bkt.pair_sbox_dev.reshape(
                                n_g_b, n_p_b, n_sb_val, sub_b
                            ),
                            pair_case_idx=bkt.pair_case_idx_dev,
                            pair_scale=bkt.pair_scale_dev.reshape(
                                n_g_b, n_p_b, n_sb_val, sub_b
                            ),
                            u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                        if sched_tail is not None:
                            evt = sched_tail.launch(
                                queue,
                                wait_for=cur_wait,
                                checking_once=(
                                    "tbox_idx",
                                    "pair_sbox",
                                    "pair_case_idx",
                                ),
                                auto_events=True,
                                n_src=n_src_v,
                                n_tgt=n_tgt_v,
                                n_h=h_rem_res,
                                h_offset=h_main_res,
                                src_l2=src_l2_dev,
                                T_cases_T=T_cases_T_dev,
                                tbox_idx=bkt.tbox_idx_dev,
                                pair_sbox=bkt.pair_sbox_dev,
                                pair_case_idx=bkt.pair_case_idx_dev,
                                pair_scale=bkt.pair_scale_dev,
                                u_H=u_H_dev,
                            )
                            cur_wait = [evt]
                else:
                    sched = pde_compressed_list1_gpu_tiled_schedule(
                        cpu_plan.tile_b,
                        _choose_gpu_tiled_list1_wg(queue, n_tgt_res),
                        val_dtype=val_dt_res,
                    )
                    for bkt in cpu_plan.buckets:
                        evt = sched.launch(
                            queue,
                            wait_for=cur_wait,
                            checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                            auto_events=True,
                            n_src=n_src_v,
                            n_tgt=n_tgt_v,
                            src_l2=src_l2_dev,
                            T_cases_T=T_cases_T_dev,
                            tbox_idx=bkt.tbox_idx_dev,
                            pair_sbox=bkt.pair_sbox_dev,
                            pair_case_idx=bkt.pair_case_idx_dev,
                            pair_scale=bkt.pair_scale_dev,
                            u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                rem_evt = _run_cpu_plan_remainder(
                    queue,
                    cpu_plan,
                    src_l2_dev,
                    T_cases_T_dev,
                    u_H_dev,
                    kind="gpu",
                    wg=wg,
                    wait_for=cur_wait,
                )
                evt = rem_evt if rem_evt is not None else evt
                assert evt is not None
                used_fast = True
            except cl.LogicError as exc:
                if not _is_wg_error(exc):
                    raise

        if not used_fast:
            evt = _launch_flat_csr()

    assert evt is not None
    return _maybe_add_disp_mass(
        queue,
        u_H_dev,
        int(u_H_dev.shape[0]),
        box_disp_mass_dev,
        csr_starts_dev,
        pair_sbox_dev,
        n_pairs,
        transform,
        evt,
    )


def run_orbit_resident_list1(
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
    use_native_c: bool = False,
    fold: bool = False,
) -> cl.Event:
    """Execute orbit-resident List 1 directly from compact canonical orbit tables."""
    cl, cla = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev, box_disp_mass_dev)

    if fold:
        from volumential._runtime.native_c_backend import normalize_cpu_backend
        from volumential.fmm.pde_conforming._orbit_fold import run_folded_orbit_list1

        evt_f = run_folded_orbit_list1(
            queue,
            src_l2_dev,
            orbit_tables,
            orbit_plan,
            u_H_dev,
            backend=normalize_cpu_backend(backend, use_native_c=use_native_c),
            transform=transform,
            allocator=allocator,
            wait_for=collect_events(wait_for, box_disp_mass_dev),
        )
        return _maybe_add_disp_mass(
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

    if backend is not None or use_native_c:
        from volumential._runtime.native_c_backend import normalize_cpu_backend

        if normalize_cpu_backend(backend, use_native_c=use_native_c) == "loopty-c":
            from volumential.fmm.pde_conforming._native_c import (
                run_orbit_resident_list1_native_c,
            )

            evts = collect_events(wait_for, src_l2_dev, box_disp_mass_dev)
            if evts:
                cl.wait_for_events(evts)
            src_h = np.ascontiguousarray(src_l2_dev.get(queue=queue))
            u_h = np.empty(u_H_dev.shape, dtype=u_H_dev.dtype)
            disp_h = (
                None
                if box_disp_mass_dev is None
                else np.ascontiguousarray(box_disp_mass_dev.get(queue=queue))
            )
            starts_h = (
                None
                if csr_starts_dev is None
                else np.ascontiguousarray(
                    csr_starts_dev.get(queue=queue), dtype=np.int32
                )
            )
            sbox_h = (
                None
                if pair_sbox_dev is None
                else np.ascontiguousarray(
                    pair_sbox_dev.get(queue=queue), dtype=np.int32
                )
            )
            run_orbit_resident_list1_native_c(
                src_h,
                orbit_tables,
                orbit_plan,
                u_h,
                queue=queue,
                box_disp_mass=disp_h,
                csr_starts=starts_h,
                pair_sbox=sbox_h,
                n_pairs=n_pairs,
            )
            if not u_H_dev.flags.c_contiguous:
                raise ValueError("native-c orbit output must be C-contiguous")
            cp_evt = cl.enqueue_copy(
                queue, u_H_dev.base_data, u_h, dst_offset=int(u_H_dev.offset)
            )
            u_H_dev.add_event(cp_evt)
            return cp_evt

    val_dt = np.dtype(u_H_dev.dtype)
    n_src_val, n_tgt_val = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])
    kind, wg = resolve_transform_kind(queue, transform)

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

    t_orbs_packed = getattr(orbit_tables, "T_orbits_packed_dev", None)
    if (
        orbit_plan.csr_groups
        and t_orbs_packed is not None
        and not orbit_tables.uses_svd
        and not orbit_tables.uses_fp16
    ):
        n_tb = orbit_plan.n_tboxes
        u_out = u_H_dev[:n_tb]
        if kind == "cpu":
            csr_sched = specialize_schedule(
                pde_orbit_list1_csr_schedule("cpu"), ("T_val", val_dt)
            )
        else:
            in_wg, out_wg = choose_gpu_2d_wg(queue, wg, n_tgt_val, n_tb)
            csr_sched = specialize_schedule(
                pde_orbit_list1_csr_schedule("gpu", in_wg, out_wg), ("T_val", val_dt)
            )

        has_id_grp = any(g.tgt_transform_id == 0 for g in orbit_plan.csr_groups)
        has_non_id = any(g.tgt_transform_id != 0 for g in orbit_plan.csr_groups)
        cur_wait: Sequence[cl.Event] | None = wait_for
        evt_c: cl.Event | None = None
        if not has_id_grp:
            evt_c = _zero_device_buffer(queue, u_out, cur_wait, transform=transform)
            cur_wait = [evt_c]

        u_pi_csr: pyopencl.array.Array | None = None
        box_range_csr: pyopencl.array.Array | None = orbit_plan.box_range_dev
        if has_non_id:
            u_pi_csr = cla.empty(
                queue, (n_tb, n_tgt_val), dtype=val_dt, allocator=allocator
            )
            if box_range_csr is None:
                box_range_csr = cla.to_device(queue, np.arange(n_tb, dtype=np.int32))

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
                src_l2=src_l2_dev,
                T_orbits=t_orbs_packed,
                src_perm=src_perm_rows[grp.perm_idx],
                src_par=src_par_dev,
                tgt_par=tgt_par_dev,
                pair_sbox=grp.pair_sbox_rows,
                pair_oid=grp.pair_oid_rows,
                pair_bcode=grp.pair_bcode_rows,
                pair_scale=grp.pair_scale_rows,
                u_H=target_buf,
            )
            assert evt_c is not None
            if grp.tgt_transform_id != 0:
                assert box_range_csr is not None
                pmat = orbit_tables.tgt_perm_mats_dev[grp.tgt_transform_id]
                assert pmat is not None
                evt_c = run_parity_matvec(
                    queue,
                    target_buf,
                    pmat,
                    u_out,
                    src_idx_dev=box_range_csr,
                    dst_idx_dev=box_range_csr,
                    accumulate=True,
                    transform=transform,
                    wait_for=[evt_c],
                )
            cur_wait = [evt_c]

        assert evt_c is not None
        if u_pi_csr is not None:
            u_pi_csr.add_event(evt_c)
            del u_pi_csr
        return _maybe_add_disp_mass(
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

    evt = _zero_device_buffer(queue, u_H_dev, wait_for, transform=transform)
    if not orbit_plan.steps_by_tgt_tf:
        return evt

    use_tiled = (
        orbit_plan.tile_b > 1
        and int(u_H_dev.shape[0]) >= orbit_plan.n_tboxes + orbit_plan.pad_rows
    )
    dense_tb = _choose_svd_tile_b(
        queue, kind, orbit_plan.tile_b, val_dt, use_tiled=use_tiled
    )
    outer_params = (
        _choose_gpu_outer_product_params(
            queue, orbit_plan.tile_b, n_tgt_val, val_dt, mode="stream"
        )
        if (kind == "gpu" and use_tiled)
        else None
    )

    outer_sched = outer_tail_sched = tiled_sched = flat_sched = None
    op_tb_orb = n_gh_orb = h_main_orb = h_rem_orb = 0
    if kind == "cpu":
        flat_sched = specialize_schedule(
            pde_orbit_list1_flat_schedule("cpu"), ("T_val", val_dt)
        )
    elif outer_params is not None:
        op_tb_orb, op_th, op_wg = outer_params
        op_bn = op_th * op_wg
        n_gh_orb = n_tgt_val // op_bn
        h_main_orb = n_gh_orb * op_bn
        h_rem_orb = n_tgt_val - h_main_orb
        outer_sched = pde_orbit_list1_outer_gpu_schedule(
            op_tb_orb, op_th, op_wg, val_dtype=val_dt
        )
        if h_rem_orb > 0:
            outer_tail_sched = pde_orbit_list1_tiled_schedule(
                "gpu",
                op_tb_orb,
                _choose_gpu_tiled_list1_wg(queue, h_rem_orb),
                val_dtype=val_dt,
            )
    elif use_tiled and dense_tb > 1:
        tiled_sched = pde_orbit_list1_tiled_schedule(
            "gpu",
            dense_tb,
            _choose_gpu_tiled_list1_wg(queue, n_tgt_val),
            val_dtype=val_dt,
        )
    else:
        max_p = max(
            st.n_pairs for _, grp in orbit_plan.steps_by_tgt_tf for st in grp
        )
        in_wg, out_wg = choose_gpu_2d_wg(queue, wg, n_tgt_val, max_p)
        flat_sched = specialize_schedule(
            pde_orbit_list1_flat_schedule("gpu", in_wg, out_wg), ("T_val", val_dt)
        )

    svd_ranks = orbit_tables.svd_orbit_ranks
    svd_orbs_dev = orbit_tables.svd_orbits_dev
    t_orbs_dev = orbit_tables.T_orbits_dev
    fp16_bits_dev = orbit_tables.T_orbits_fp16_bits_dev
    fp16_scales_dev = orbit_tables.T_orbits_fp16_scales_dev

    fp16_unpack_buf: pyopencl.array.Array | None = None
    fp16_unpack_sched: Any = None
    last_unpacked_oid: int | None = None

    svd_proj_sched = svd_recon_sched = None
    svd_tmp_buf: pyopencl.array.Array | None = None
    svd_tb = 1
    if svd_ranks and svd_orbs_dev:
        max_rank = max(svd_ranks.values())
        if max_rank > 0:
            svd_tb = _choose_svd_tile_b(
                queue, kind, orbit_plan.tile_b, val_dt, use_tiled=use_tiled
            )
            if kind == "cpu":
                svd_proj_sched = pde_orbit_list1_svd_project_schedule(
                    "cpu", svd_tb, val_dtype=val_dt
                )
                svd_recon_sched = pde_orbit_list1_svd_reconstruct_schedule(
                    "cpu", svd_tb, val_dtype=val_dt
                )
            else:
                svd_proj_sched = pde_orbit_list1_svd_project_schedule(
                    "gpu",
                    svd_tb,
                    _choose_gpu_tiled_list1_wg(queue, max_rank),
                    val_dtype=val_dt,
                )
                svd_recon_sched = pde_orbit_list1_svd_reconstruct_schedule(
                    "gpu",
                    svd_tb,
                    _choose_gpu_tiled_list1_wg(queue, n_tgt_val),
                    val_dtype=val_dt,
                )
            max_rows = max(
                int(s.tiled_tbox_idx_dev.size)
                if (svd_tb > 1 and s.tiled_tbox_idx_dev is not None)
                else int(s.n_pairs)
                for _, grp in orbit_plan.steps_by_tgt_tf
                for s in grp
                if s.orbit_id in svd_ranks
            )
            svd_tmp_buf = cla.empty(
                queue, (max_rows * max_rank,), dtype=val_dt, allocator=allocator
            )

    has_non_id_tf = any(tf_id != 0 for tf_id, _ in orbit_plan.steps_by_tgt_tf)
    u_pi_dev: pyopencl.array.Array | None = None
    box_range_dev: pyopencl.array.Array | None = orbit_plan.box_range_dev
    if has_non_id_tf:
        u_pi_dev = cla.empty(queue, u_H_dev.shape, dtype=val_dt, allocator=allocator)
        if box_range_dev is None:
            box_range_dev = cla.to_device(
                queue, np.arange(orbit_plan.n_tboxes, dtype=np.int32)
            )

    reshaped_cache = orbit_plan._reshaped_cache

    def _get_tiled_step_views(
        step_idx: int, step: PDEList1OrbitStep, tb_val: int
    ) -> tuple[pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array]:
        key_v = (step_idx, tb_val)
        cached = reshaped_cache.get(key_v)
        if cached is not None:
            return cached
        if tb_val > 1 and step.tiled_tbox_idx_dev is not None:
            assert (
                step.tiled_sbox_idx_dev is not None
                and step.tiled_scale_dev is not None
            )
            views = (
                step.tiled_tbox_idx_dev.reshape(-1, tb_val),
                step.tiled_sbox_idx_dev.reshape(-1, tb_val),
                step.tiled_scale_dev.reshape(-1, tb_val),
            )
        else:
            views = (
                step.tbox_idx_dev.reshape(step.n_pairs, 1),
                step.sbox_idx_dev.reshape(step.n_pairs, 1),
                step.scale_dev.reshape(step.n_pairs, 1),
            )
        reshaped_cache[key_v] = views
        return views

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

    global_step_idx = 0
    for tf_id, steps in orbit_plan.steps_by_tgt_tf:
        if tf_id == 0:
            u_accum = u_H_dev
        else:
            assert u_pi_dev is not None
            evt = _zero_device_buffer(queue, u_pi_dev, [evt], transform=transform)
            u_accum = u_pi_dev

        for step in steps:
            s_idx = global_step_idx
            global_step_idx += 1
            oid = step.orbit_id
            bc_u8 = np.uint8(step.b_code)
            src_perm_row = src_perm_rows[step.perm_idx]

            if oid in svd_ranks:
                rank_o = int(svd_ranks[oid])
                if rank_o <= 0:
                    continue
                assert svd_orbs_dev is not None and svd_tmp_buf is not None
                assert svd_proj_sched is not None and svd_recon_sched is not None
                u_orb_dev, v_orb_dev = svd_orbs_dev[oid]
                tbox_s, sbox_s, scale_s = _get_tiled_step_views(s_idx, step, svd_tb)
                u_use = (
                    u_accum
                    if (svd_tb > 1 and step.tiled_tbox_idx_dev is not None)
                    else u_accum[: orbit_plan.n_tboxes]
                )
                n_g_s = int(sbox_s.shape[0])
                tmp_view = svd_tmp_buf[: n_g_s * svd_tb * rank_o].reshape(
                    n_g_s, svd_tb, rank_o
                )
                evt = svd_proj_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("src_perm", "sbox_idx"),
                    auto_events=False,
                    n_src=n_src_val,
                    n_rank=rank_o,
                    b_code=bc_u8,
                    src_l2=src_l2_dev,
                    U_orb=u_orb_dev,
                    src_perm=src_perm_row,
                    src_par=src_par_dev,
                    sbox_idx=sbox_s,
                    scale=scale_s,
                    tmp=tmp_view,
                )
                evt = svd_recon_sched.launch(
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
                    tbox_idx=tbox_s,
                    u_H=u_use,
                )
                continue

            t_orb_dev, evt = _get_dense_orbit_dev(oid, evt)
            if outer_sched is not None and step.tiled_tbox_idx_dev is not None:
                tbox_o, sbox_o, scale_o = _get_tiled_step_views(
                    s_idx, step, op_tb_orb
                )
                evt = outer_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("src_perm", "tbox_idx", "sbox_idx"),
                    auto_events=(h_rem_orb == 0),
                    n_src=n_src_val,
                    n_tgt=n_tgt_val,
                    n_gh=n_gh_orb,
                    b_code=bc_u8,
                    src_l2=src_l2_dev,
                    T_orb=t_orb_dev,
                    src_perm=src_perm_row,
                    src_par=src_par_dev,
                    tgt_par=tgt_par_dev,
                    tbox_idx=tbox_o,
                    sbox_idx=sbox_o,
                    scale=scale_o,
                    u_H=u_accum,
                )
                if outer_tail_sched is not None and h_rem_orb > 0:
                    evt = outer_tail_sched.launch(
                        queue,
                        wait_for=[evt],
                        checking_once=("src_perm", "tbox_idx", "sbox_idx"),
                        auto_events=True,
                        n_src=n_src_val,
                        n_tgt=n_tgt_val,
                        n_h=h_rem_orb,
                        h_offset=h_main_orb,
                        b_code=bc_u8,
                        src_l2=src_l2_dev,
                        T_orb=t_orb_dev,
                        src_perm=src_perm_row,
                        src_par=src_par_dev,
                        tgt_par=tgt_par_dev,
                        tbox_idx=step.tbox_idx_dev,
                        sbox_idx=step.sbox_idx_dev,
                        scale=step.scale_dev,
                        u_H=u_accum[: orbit_plan.n_tboxes],
                    )
            else:
                sched_step = tiled_sched or flat_sched
                if sched_step is None:
                    sched_step = pde_orbit_list1_tiled_schedule(
                        "gpu",
                        dense_tb,
                        _choose_gpu_tiled_list1_wg(queue, n_tgt_val),
                        val_dtype=val_dt,
                    )
                evt = sched_step.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("src_perm", "tbox_idx", "sbox_idx"),
                    auto_events=True,
                    n_src=n_src_val,
                    n_tgt=n_tgt_val,
                    b_code=bc_u8,
                    src_l2=src_l2_dev,
                    T_orb=t_orb_dev,
                    src_perm=src_perm_row,
                    src_par=src_par_dev,
                    tgt_par=tgt_par_dev,
                    tbox_idx=step.tbox_idx_dev,
                    sbox_idx=step.sbox_idx_dev,
                    scale=step.scale_dev,
                    u_H=u_accum[: orbit_plan.n_tboxes],
                )

        if tf_id != 0:
            assert u_pi_dev is not None and box_range_dev is not None
            pmat = orbit_tables.tgt_perm_mats_dev[tf_id]
            assert pmat is not None
            evt = run_parity_matvec(
                queue,
                u_pi_dev[: orbit_plan.n_tboxes],
                pmat,
                u_H_dev[: orbit_plan.n_tboxes],
                src_idx_dev=box_range_dev,
                dst_idx_dev=box_range_dev,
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

    return _maybe_add_disp_mass(
        queue,
        u_H_dev,
        orbit_plan.n_tboxes,
        box_disp_mass_dev,
        csr_starts_dev,
        pair_sbox_dev,
        n_pairs,
        transform,
        evt,
    )
