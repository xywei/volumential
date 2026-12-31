# SPDX-License-Identifier: MIT
# ruff: noqa: N803
"""Resident CSR and single/batched orbit-resident List 1 OpenCL runners."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows, Schedule
from loopty.backends.known_faults import FaultyCompilerError

from volumential._runtime.device import (
    choose_gpu_2d_wg,
    collect_events,
    resolve_transform_kind,
)
from volumential._runtime.schedule import specialize_schedule
from volumential._runtime.tensor_ops import scatter_boxes
from volumential.fmm.pde_conforming.kernels._plans import (
    _MAX_I32,
    _OUTER_ACC_BUDGET_BYTES,
    PDEList1CPUPlan,
    PDEList1GPUPlan,
    PDEList1OrbitPlan,
    PDEList1OrbitStep,
    _build_gpu_plan_from_dev,
    _choose_gpu_outer_product_params as _default_choose_gpu_outer_product_params,
    _choose_gpu_tiled_list1_wg,
    _choose_local_list1_params,
    _choose_svd_tile_b,
    _dev_max_wg_l0,
    _is_wg_error,
    _noop_marker,
    _require_pyopencl,
)
from volumential.fmm.pde_conforming.kernels._runners import (
    _choose_pde_batch_tile_k,
    _FP16OrbitUnpacker,
    _launch_pde_tiled_k,
    _maybe_add_disp_mass,
    _maybe_add_disp_mass_impl,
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
    pde_orbit_list1_batch_csr_cpu_schedule,
    pde_orbit_list1_batch_csr_gpu_schedule,
    pde_orbit_list1_batch_outer_gpu_schedule,
    pde_orbit_list1_batch_svd_project_schedule,
    pde_orbit_list1_batch_svd_reconstruct_schedule,
    pde_orbit_list1_batch_tiled_schedule,
    pde_orbit_list1_csr_schedule,
    pde_orbit_list1_flat_schedule,
    pde_orbit_list1_outer_gpu_schedule,
    pde_orbit_list1_svd_project_schedule,
    pde_orbit_list1_svd_reconstruct_schedule,
    pde_orbit_list1_tiled_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _choose_gpu_outer_product_params(*args: Any, **kwargs: Any) -> Any:
    """Resolve ``_choose_gpu_outer_product_params`` via the package facade."""
    facade = sys.modules.get("volumential.fmm.pde_conforming.kernels")
    fn = getattr(
        facade,
        "_choose_gpu_outer_product_params",
        _default_choose_gpu_outer_product_params,
    )
    return fn(*args, **kwargs)


def _run_cpu_plan_remainder(
    queue: cl.CommandQueue, cpu_plan: PDEList1CPUPlan,
    src_l2_dev: pyopencl.array.Array, T_cases_T_dev: pyopencl.array.Array,
    u_H_dev: pyopencl.array.Array, *, kind: str, wg: int,
    wait_for: Sequence[cl.Event] | None,
) -> cl.Event | None:
    """Run CSR fallback for remainder boxes not covered by shared-stencil buckets."""
    if cpu_plan.rem_tbox_idx_dev is None:
        return None
    _, cla = _require_pyopencl()
    assert cpu_plan.rem_csr_starts_dev is not None
    assert cpu_plan.rem_pair_sbox_dev is not None
    assert cpu_plan.rem_pair_case_idx_dev is not None
    assert cpu_plan.rem_pair_scale_dev is not None
    n_rem = int(cpu_plan.rem_tbox_idx_dev.size)
    u_rem = cla.empty(queue, (n_rem, int(u_H_dev.shape[1])), dtype=u_H_dev.dtype)
    rem_s = (
        pde_compressed_list1_csr_schedule("cpu") if kind == "cpu"
        else pde_compressed_list1_csr_schedule(
            "gpu", *choose_gpu_2d_wg(queue, wg, int(u_H_dev.shape[1]), n_rem)
        )
    )
    rs = cpu_plan.rem_csr_starts_dev
    evt = rem_s.launch(
        queue, wait_for=wait_for,
        checking_once=("pair_sbox", "pair_case_idx", "pair_scale"), auto_events=True,
        n_src=int(src_l2_dev.shape[1]), n_tgt=int(u_H_dev.shape[1]),
        src_l2=src_l2_dev, T_cases_T=T_cases_T_dev,
        pair_sbox=Rows(cpu_plan.rem_pair_sbox_dev, offsets=rs),
        pair_case_idx=Rows(cpu_plan.rem_pair_case_idx_dev, offsets=rs),
        pair_scale=Rows(cpu_plan.rem_pair_scale_dev, offsets=rs), u_H=u_rem,
    )
    return scatter_boxes(
        queue, u_rem, cpu_plan.rem_tbox_idx_dev, u_H_dev,
        accumulate=False, transform=kind, wait_for=[evt],
    )[1]


def _launch_bucket_loop(
    queue: cl.CommandQueue, sched: Schedule, buckets: Sequence[Any],
    src_l2_dev: pyopencl.array.Array, T_cases_T_dev: pyopencl.array.Array,
    u_H_dev: pyopencl.array.Array, cur_wait: Sequence[cl.Event] | None,
) -> cl.Event | None:
    """Launch a bucketed resident List 1 schedule across *buckets*."""
    evt: cl.Event | None = None
    n_src_v, n_tgt_v = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])
    for bkt in buckets:
        evt = sched.launch(
            queue, wait_for=cur_wait,
            checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
            auto_events=True, n_src=n_src_v, n_tgt=n_tgt_v,
            src_l2=src_l2_dev, T_cases_T=T_cases_T_dev,
            tbox_idx=bkt.tbox_idx_dev, pair_sbox=bkt.pair_sbox_dev,
            pair_case_idx=bkt.pair_case_idx_dev, pair_scale=bkt.pair_scale_dev,
            u_H=u_H_dev,
        )
        assert evt is not None
        cur_wait = [evt]
    return evt


def run_compressed_list1_csr(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array, csr_starts_dev: pyopencl.array.Array,
    pair_sbox_dev: pyopencl.array.Array, pair_case_idx_dev: pyopencl.array.Array,
    pair_scale_dev: pyopencl.array.Array, u_H_dev: pyopencl.array.Array, *,
    n_pairs: int, box_disp_mass_dev: pyopencl.array.Array | None = None,
    gpu_plan: PDEList1GPUPlan | None = None, cpu_plan: PDEList1CPUPlan | None = None,
    transform: str = "auto", wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch compressed List 1 (and optional displacement add) on *queue*."""
    cl, _ = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(
            queue, u_H_dev, wait_for, src_l2_dev, T_cases_T_dev, csr_starts_dev,
            pair_sbox_dev, pair_case_idx_dev, pair_scale_dev, box_disp_mass_dev,
        )
    sbox_v, cid_v, scale_v = (
        pair_sbox_dev[:n_pairs], pair_case_idx_dev[:n_pairs],
        pair_scale_dev[:n_pairs],
    )
    kind, wg = resolve_transform_kind(queue, transform)
    n_src_v, n_tgt_v = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])

    def _flat() -> cl.Event:
        s = (
            pde_compressed_list1_csr_schedule("cpu") if kind == "cpu"
            else pde_compressed_list1_csr_schedule(
                "gpu", *choose_gpu_2d_wg(queue, wg, n_tgt_v, int(u_H_dev.shape[0]))
            )
        )
        return s.launch(
            queue, wait_for=wait_for,
            checking_once=("pair_sbox", "pair_case_idx", "pair_scale"),
            auto_events=True, n_src=n_src_v, n_tgt=n_tgt_v,
            src_l2=src_l2_dev, T_cases_T=T_cases_T_dev,
            pair_sbox=Rows(sbox_v, offsets=csr_starts_dev),
            pair_case_idx=Rows(cid_v, offsets=csr_starts_dev),
            pair_scale=Rows(scale_v, offsets=csr_starts_dev), u_H=u_H_dev,
        )

    evt: cl.Event | None = None
    can_cpu = (
        cpu_plan is not None and bool(cpu_plan.buckets)
        and (not cpu_plan.has_empty_boxes or u_H_dev.flags.c_contiguous)
    )
    if kind == "cpu":
        if can_cpu:
            assert cpu_plan is not None
            cur_w = wait_for
            if cpu_plan.has_empty_boxes:
                evt = _zero_device_buffer(queue, u_H_dev, cur_w)
                cur_w = [evt]
            evt = _launch_bucket_loop(
                queue, pde_compressed_list1_cpu_tiled_schedule(cpu_plan.tile_b),
                cpu_plan.buckets, src_l2_dev, T_cases_T_dev, u_H_dev, cur_w,
            ) or evt
            rem = _run_cpu_plan_remainder(
                queue, cpu_plan, src_l2_dev, T_cases_T_dev, u_H_dev,
                kind="cpu", wg=wg, wait_for=[evt] if evt is not None else cur_w,
            )
            evt = rem if rem is not None else evt
            assert evt is not None
        else:
            evt = _flat()
    else:
        used = False
        loc_p = _choose_local_list1_params(
            queue, n_src_v, n_tgt_v, int(u_H_dev.dtype.itemsize)
        )
        if loc_p is not None:
            sc_cap, tc_cap, loc_wg = loc_p
            plan = (
                gpu_plan if gpu_plan is not None else _build_gpu_plan_from_dev(
                    queue, csr_starts_dev, sbox_v, cid_v, scale_v, n_pairs,
                    wait_for=wait_for,
                )
            )
            needs_z = plan.has_empty_boxes or not plan.buckets
            if not needs_z or u_H_dev.flags.c_contiguous:
                try:
                    cur_w = wait_for
                    if needs_z:
                        evt = _zero_device_buffer(queue, u_H_dev, cur_w)
                        cur_w = [evt]
                    s_loc = specialize_schedule(
                        pde_compressed_list1_local_gpu_schedule(
                            sc_cap, tc_cap, loc_wg
                        ),
                        ("T_val", np.dtype(u_H_dev.dtype)),
                    )
                    evt = _launch_bucket_loop(
                        queue, s_loc, plan.buckets, src_l2_dev, T_cases_T_dev,
                        u_H_dev, cur_w,
                    ) or evt or _noop_marker(queue, u_H_dev, cur_w)
                    used = True
                except cl.LogicError as exc:
                    if not _is_wg_error(exc):
                        raise
                except FaultyCompilerError:
                    pass

        if not used and can_cpu:
            assert cpu_plan is not None
            val_dt = np.dtype(u_H_dev.dtype)
            outer_res = _choose_gpu_outer_product_params(
                queue, cpu_plan.tile_b, n_tgt_v, val_dt, mode="resident"
            )
            try:
                cur_w = wait_for
                if cpu_plan.has_empty_boxes:
                    evt = _zero_device_buffer(queue, u_H_dev, cur_w)
                    cur_w = [evt]
                if outer_res is not None:
                    sub_b, op_th, op_wg = outer_res
                    n_sb = cpu_plan.tile_b // sub_b
                    n_gh_r, h_rem_r = divmod(n_tgt_v, op_th * op_wg)
                    s_out = pde_compressed_list1_gpu_outer_schedule(
                        sub_b, op_th, op_wg, val_dtype=val_dt
                    )
                    s_tail = (
                        pde_compressed_list1_gpu_tiled_tail_schedule(
                            cpu_plan.tile_b,
                            _choose_gpu_tiled_list1_wg(queue, h_rem_r),
                            val_dtype=val_dt,
                        )
                        if h_rem_r > 0 else None
                    )
                    chk = ("tbox_idx", "pair_sbox", "pair_case_idx")
                    for bkt in cpu_plan.buckets:
                        ng, np_b = (
                            int(bkt.tbox_idx_dev.shape[0]),
                            int(bkt.pair_sbox_dev.shape[1]),
                        )
                        evt = s_out.launch(
                            queue, wait_for=cur_w, checking_once=chk,
                            auto_events=(h_rem_r == 0), n_src=n_src_v, n_tgt=n_tgt_v,
                            n_gh=n_gh_r, src_l2=src_l2_dev, T_cases_T=T_cases_T_dev,
                            tbox_idx=bkt.tbox_idx_dev.reshape(ng, n_sb, sub_b),
                            pair_sbox=bkt.pair_sbox_dev.reshape(
                                ng, np_b, n_sb, sub_b
                            ),
                            pair_case_idx=bkt.pair_case_idx_dev,
                            pair_scale=bkt.pair_scale_dev.reshape(
                                ng, np_b, n_sb, sub_b
                            ),
                            u_H=u_H_dev,
                        )
                        cur_w = [evt]
                        if s_tail is not None:
                            evt = s_tail.launch(
                                queue, wait_for=cur_w, checking_once=chk,
                                auto_events=True, n_src=n_src_v, n_tgt=n_tgt_v,
                                n_h=h_rem_r, h_offset=n_gh_r * op_th * op_wg,
                                src_l2=src_l2_dev, T_cases_T=T_cases_T_dev,
                                tbox_idx=bkt.tbox_idx_dev,
                                pair_sbox=bkt.pair_sbox_dev,
                                pair_case_idx=bkt.pair_case_idx_dev,
                                pair_scale=bkt.pair_scale_dev, u_H=u_H_dev,
                            )
                            cur_w = [evt]
                else:
                    s_gt = pde_compressed_list1_gpu_tiled_schedule(
                        cpu_plan.tile_b, _choose_gpu_tiled_list1_wg(queue, n_tgt_v),
                        val_dtype=val_dt,
                    )
                    evt = _launch_bucket_loop(
                        queue, s_gt, cpu_plan.buckets, src_l2_dev, T_cases_T_dev,
                        u_H_dev, cur_w,
                    ) or evt
                    cur_w = [evt] if evt is not None else cur_w
                rem = _run_cpu_plan_remainder(
                    queue, cpu_plan, src_l2_dev, T_cases_T_dev, u_H_dev,
                    kind="gpu", wg=wg, wait_for=cur_w,
                )
                evt = rem if rem is not None else evt
                assert evt is not None
                used = True
            except cl.LogicError as exc:
                if not _is_wg_error(exc):
                    raise
        if not used:
            evt = _flat()

    assert evt is not None
    return _maybe_add_disp_mass(
        queue, u_H_dev, int(u_H_dev.shape[0]), box_disp_mass_dev,
        csr_starts_dev, pair_sbox_dev, n_pairs, transform, evt,
    )


def _orbit_perm_rows(orbit_tables: Any) -> tuple[Any, Any, Any, tuple[Any, ...]]:
    """Extract device parity arrays and source-permutation row views."""
    src_par = orbit_tables.src_mode_parity_dev
    tgt_par = orbit_tables.tgt_mode_parity_dev
    src_gather = orbit_tables.src_perm_gather_dev
    assert src_par is not None and tgt_par is not None and src_gather is not None
    perm_rows = (
        orbit_tables.src_perm_rows_dev
        if getattr(orbit_tables, "src_perm_rows_dev", ())
        else tuple(src_gather[i] for i in range(int(src_gather.shape[0])))
    )
    return src_par, tgt_par, src_gather, perm_rows


def _alloc_orbit_pi(
    queue: cl.CommandQueue, orbit_plan: PDEList1OrbitPlan,
    u_H_dev: pyopencl.array.Array, *, batched: bool, n_rhs_v: int, n_tgt_v: int,
    allocator: Any, has_non_id: bool, full_u_shape: bool = False,
) -> tuple[pyopencl.array.Array | None, pyopencl.array.Array | None]:
    """Allocate temporary permuted target buffer and box-index range if needed."""
    if not has_non_id:
        return None, (None if batched else orbit_plan.box_range_dev)
    _, cla = _require_pyopencl()
    n_tb = orbit_plan.n_tboxes
    pi_shape = (
        u_H_dev.shape if full_u_shape
        else ((n_tb, n_rhs_v, n_tgt_v) if batched else (n_tb, n_tgt_v))
    )
    u_pi = cla.empty(queue, pi_shape, dtype=u_H_dev.dtype, allocator=allocator)
    box_rng = None if batched else orbit_plan.box_range_dev
    if box_rng is None:
        n_rng = n_tb * n_rhs_v if batched else n_tb
        box_rng = cla.to_device(
            queue, np.arange(n_rng, dtype=np.int64 if n_rng > _MAX_I32 else np.int32)
        )
    return u_pi, box_rng


def _apply_orbit_tgt_perm(
    queue: cl.CommandQueue, orbit_tables: Any, tf_id: int,
    u_pi: pyopencl.array.Array, u_out: pyopencl.array.Array,
    box_rng: pyopencl.array.Array, *, n_tb: int, n_rhs_v: int, n_tgt_v: int,
    batched: bool, transform: str, evt: cl.Event,
) -> cl.Event:
    """Accumulate permuted orbit buffer ``u_pi`` into ``u_out`` via ``pmat``."""
    pmat = orbit_tables.tgt_perm_mats_dev[tf_id]
    assert pmat is not None
    x_in = u_pi.reshape(n_tb * n_rhs_v, n_tgt_v) if batched else u_pi[:n_tb]
    y_out = u_out.reshape(n_tb * n_rhs_v, n_tgt_v) if batched else u_out[:n_tb]
    return run_parity_matvec(
        queue, x_in, pmat, y_out, src_idx_dev=box_rng, dst_idx_dev=box_rng,
        accumulate=True, transform=transform, wait_for=[evt],
    )


def _run_orbit_csr_groups(
    queue: cl.CommandQueue, src_l2_in: pyopencl.array.Array, orbit_tables: Any,
    orbit_plan: PDEList1OrbitPlan, u_H_dev: pyopencl.array.Array,
    csr_sched: Schedule, src_par: Any, tgt_par: Any, perm_rows: tuple[Any, ...], *,
    n_src_v: int, n_tgt_v: int, n_rhs_v: int, batched: bool,
    transform: str, allocator: Any, wait_for: Sequence[cl.Event] | None,
) -> cl.Event:
    """Shared low-launch CSR orbit-group executor for single-RHS and batched RHS."""
    n_tb = orbit_plan.n_tboxes
    u_out = u_H_dev[:n_tb]
    cur_w, evt_c = wait_for, None
    if not any(g.tgt_transform_id == 0 for g in orbit_plan.csr_groups):
        evt_c = _zero_device_buffer(queue, u_out, cur_w, transform=transform)
        cur_w = [evt_c]
    has_non_id = any(g.tgt_transform_id != 0 for g in orbit_plan.csr_groups)
    u_pi, box_rng = _alloc_orbit_pi(
        queue, orbit_plan, u_H_dev, batched=batched, n_rhs_v=n_rhs_v,
        n_tgt_v=n_tgt_v, allocator=allocator, has_non_id=has_non_id,
    )
    t_packed = orbit_tables.T_orbits_packed_dev
    chk = ("src_perm", "pair_sbox", "pair_oid", "pair_bcode", "pair_scale")
    for grp in orbit_plan.csr_groups:
        tbuf = u_out if grp.tgt_transform_id == 0 else u_pi
        assert tbuf is not None
        evt_c = csr_sched.launch(
            queue, wait_for=cur_w, checking_once=chk, auto_events=True,
            n_src=n_src_v, n_tgt=n_tgt_v, src_l2=src_l2_in, T_orbits=t_packed,
            src_perm=perm_rows[grp.perm_idx], src_par=src_par, tgt_par=tgt_par,
            pair_sbox=grp.pair_sbox_rows, pair_oid=grp.pair_oid_rows,
            pair_bcode=grp.pair_bcode_rows, pair_scale=grp.pair_scale_rows,
            u_H=tbuf.transpose((1, 0, 2)) if batched else tbuf,
        )
        assert evt_c is not None
        if batched:
            tbuf.add_event(evt_c)
        if grp.tgt_transform_id != 0:
            assert u_pi is not None and box_rng is not None
            evt_c = _apply_orbit_tgt_perm(
                queue, orbit_tables, grp.tgt_transform_id, u_pi, u_out, box_rng,
                n_tb=n_tb, n_rhs_v=n_rhs_v, n_tgt_v=n_tgt_v, batched=batched,
                transform=transform, evt=evt_c,
            )
        cur_w = [evt_c]
    assert evt_c is not None
    if u_pi is not None:
        u_pi.add_event(evt_c)
        del u_pi
    return evt_c


def _run_orbit_resident_impl(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array, orbit_tables: Any,
    orbit_plan: PDEList1OrbitPlan, u_H_dev: pyopencl.array.Array, *,
    batched: bool, box_disp_mass_dev: pyopencl.array.Array | None,
    csr_starts_dev: pyopencl.array.Array | None,
    pair_sbox_dev: pyopencl.array.Array | None, n_pairs: int,
    transform: str, allocator: Any, wait_for: Sequence[cl.Event] | None,
    backend: str | None, use_native_c: bool, fold: bool,
) -> cl.Event:
    """Shared single-RHS and multi-RHS orbit-resident List 1 executor."""
    cl, cla = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev, box_disp_mass_dev)
    n_tb = orbit_plan.n_tboxes

    def _finish(ev: cl.Event) -> cl.Event:
        return _maybe_add_disp_mass_impl(
            queue, u_H_dev, n_tb, box_disp_mass_dev, csr_starts_dev,
            pair_sbox_dev, n_pairs, transform, ev, batched=batched,
        )

    if fold:
        from volumential._runtime.native_c_backend import normalize_cpu_backend
        from volumential.fmm.pde_conforming._orbit_fold import (
            run_folded_orbit_list1,
        )

        bk_use = (
            backend if batched
            else normalize_cpu_backend(backend, use_native_c=use_native_c)
        )
        return _finish(
            run_folded_orbit_list1(
                queue, src_l2_dev, orbit_tables, orbit_plan, u_H_dev,
                backend=bk_use, transform=transform, allocator=allocator,
                wait_for=collect_events(wait_for, box_disp_mass_dev),
            )
        )

    if not batched and (backend is not None or use_native_c):
        from volumential._runtime.native_c_backend import normalize_cpu_backend

        if normalize_cpu_backend(backend, use_native_c=use_native_c) == "loopty-c":
            from volumential.fmm.pde_conforming._native_c import (
                run_orbit_resident_list1_native_c,
            )

            evts = collect_events(wait_for, src_l2_dev, box_disp_mass_dev)
            if evts:
                cl.wait_for_events(evts)
            u_h = np.empty(u_H_dev.shape, dtype=u_H_dev.dtype)

            def _h(a: Any, dt: Any = None) -> np.ndarray | None:
                if a is None:
                    return None
                g = a.get(queue=queue)
                return (
                    np.ascontiguousarray(g)
                    if dt is None else np.ascontiguousarray(g, dtype=dt)
                )

            run_orbit_resident_list1_native_c(
                np.ascontiguousarray(src_l2_dev.get(queue=queue)),
                orbit_tables, orbit_plan, u_h, queue=queue,
                box_disp_mass=_h(box_disp_mass_dev),
                csr_starts=_h(csr_starts_dev, np.int32),
                pair_sbox=_h(pair_sbox_dev, np.int32), n_pairs=n_pairs,
            )
            if not u_H_dev.flags.c_contiguous:
                raise ValueError("native-c orbit output must be C-contiguous")
            cp_evt = cl.enqueue_copy(
                queue, u_H_dev.base_data, u_h, dst_offset=int(u_H_dev.offset)
            )
            u_H_dev.add_event(cp_evt)
            return cp_evt

    val_dt = np.dtype(u_H_dev.dtype)
    n_rhs_v = int(src_l2_dev.shape[1]) if batched else 1
    n_src_v = int(src_l2_dev.shape[2 if batched else 1])
    n_tgt_v = int(u_H_dev.shape[2 if batched else 1])
    kind, wg = resolve_transform_kind(queue, transform)
    tk_main = _choose_pde_batch_tile_k(n_rhs_v, kind, val_dt) if batched else 1
    wg_h = min(64, max(1, int(wg))) if kind == "gpu" else 1
    src_in = src_l2_dev.transpose((1, 0, 2)) if batched else src_l2_dev
    src_par, tgt_par, _, perm_rows = _orbit_perm_rows(orbit_tables)

    if (
        orbit_plan.csr_groups
        and getattr(orbit_tables, "T_orbits_packed_dev", None) is not None
        and not orbit_tables.uses_svd and not orbit_tables.uses_fp16
    ):
        if batched:
            csr_s = (
                pde_orbit_list1_batch_csr_cpu_schedule(tk_main, val_dtype=val_dt)
                if kind == "cpu" else pde_orbit_list1_batch_csr_gpu_schedule(
                    tk_main, wg_h, val_dtype=val_dt
                )
            )
        else:
            csr_s = specialize_schedule(
                pde_orbit_list1_csr_schedule("cpu") if kind == "cpu"
                else pde_orbit_list1_csr_schedule(
                    "gpu", *choose_gpu_2d_wg(queue, wg, n_tgt_v, n_tb)
                ),
                ("T_val", val_dt),
            )
        return _finish(
            _run_orbit_csr_groups(
                queue, src_in, orbit_tables, orbit_plan, u_H_dev, csr_s,
                src_par, tgt_par, perm_rows, n_src_v=n_src_v, n_tgt_v=n_tgt_v,
                n_rhs_v=n_rhs_v, batched=batched, transform=transform,
                allocator=allocator, wait_for=wait_for,
            )
        )

    u_out = u_H_dev[:n_tb] if batched else u_H_dev
    evt = _zero_device_buffer(queue, u_out, wait_for, transform=transform)
    if not orbit_plan.steps_by_tgt_tf:
        return evt

    svd_ranks, svd_orbs = orbit_tables.svd_orbit_ranks, orbit_tables.svd_orbits_dev
    unpacker = _FP16OrbitUnpacker(
        queue, n_src_v, n_tgt_v, transform, allocator, orbit_tables.T_orbits_dev,
        orbit_tables.T_orbits_fp16_bits_dev, orbit_tables.T_orbits_fp16_scales_dev,
    )
    has_non_id = any(tf_id != 0 for tf_id, _ in orbit_plan.steps_by_tgt_tf)
    u_pi, box_rng = _alloc_orbit_pi(
        queue, orbit_plan, u_H_dev, batched=batched, n_rhs_v=n_rhs_v,
        n_tgt_v=n_tgt_v, allocator=allocator, has_non_id=has_non_id,
        full_u_shape=(not batched),
    )
    has_svd = bool(svd_ranks and svd_orbs and max(svd_ranks.values()) > 0)
    svd_tmp: pyopencl.array.Array | None = None
    step_chk = ("src_perm", "tbox_idx", "sbox_idx")

    if batched:
        if has_svd:
            max_rk = max(svd_ranks.values())
            max_p = max(
                int(s.n_pairs) for _, g in orbit_plan.steps_by_tgt_tf
                for s in g if s.orbit_id in svd_ranks
            )
            svd_tmp = cla.empty(
                queue, (max_p * n_rhs_v * max_rk,), dtype=val_dt, allocator=allocator
            )
        use_outer = kind == "gpu" and n_tgt_v >= 64 and wg >= 32
        op_th = 2
        op_wg = (
            64 if (_dev_max_wg_l0(queue) >= 512 and n_tgt_v >= 128
                   and (n_tgt_v % 128) * 8 <= n_tgt_v) else 32
        )
        tk_out = min(
            tk_main,
            max(1, _OUTER_ACC_BUDGET_BYTES // (op_th * int(val_dt.itemsize))),
        )
        n_gh_op, h_rem_op = (
            divmod(n_tgt_v, op_th * op_wg) if use_outer else (0, n_tgt_v)
        )
        h_main_op = n_gh_op * op_th * op_wg
        dense_s = pde_orbit_list1_batch_tiled_schedule(
            kind, tk_main, wg_h, val_dtype=val_dt
        )
        for tf_id, steps in orbit_plan.steps_by_tgt_tf:
            if tf_id == 0:
                u_acc = u_out
            else:
                assert u_pi is not None
                evt = _zero_device_buffer(queue, u_pi, [evt], transform=transform)
                u_acc = u_pi
            u_bat = u_acc.transpose((1, 0, 2))
            for step in steps:
                oid, bc_u8, p_row = (
                    step.orbit_id, np.uint8(step.b_code), perm_rows[step.perm_idx]
                )
                if oid in svd_ranks:
                    rk = int(svd_ranks[oid])
                    if rk <= 0:
                        continue
                    assert svd_orbs is not None and svd_tmp is not None
                    u_o, v_o = svd_orbs[oid]
                    tmp_v = svd_tmp[: step.n_pairs * n_rhs_v * rk].reshape(
                        n_rhs_v, step.n_pairs, 1, rk
                    )
                    evt = pde_orbit_list1_batch_svd_project_schedule(
                        kind, tk_main, wg_h, val_dtype=val_dt
                    ).launch(
                        queue, wait_for=[evt],
                        checking_once=("src_perm", "sbox_idx"),
                        auto_events=True, n_src=n_src_v, n_rank=rk, b_code=bc_u8,
                        src_l2=src_in, U_orb=u_o, src_perm=p_row, src_par=src_par,
                        sbox_idx=step.sbox_idx_dev.reshape(step.n_pairs, 1),
                        scale=step.scale_dev.reshape(step.n_pairs, 1), tmp=tmp_v,
                    )
                    evt = pde_orbit_list1_batch_svd_reconstruct_schedule(
                        kind, tk_main, wg_h, val_dtype=val_dt
                    ).launch(
                        queue, wait_for=[evt], checking_once=("tbox_idx",),
                        auto_events=True, n_rank=rk, n_tgt=n_tgt_v, b_code=bc_u8,
                        tmp=tmp_v, V_orb=v_o, tgt_par=tgt_par,
                        tbox_idx=step.tbox_idx_dev.reshape(step.n_pairs, 1),
                        u_H=u_bat,
                    )
                    u_acc.add_event(evt)
                    continue
                t_orb, evt = unpacker.get(oid, evt)
                if use_outer and n_gh_op > 0:
                    evt = _launch_pde_tiled_k(
                        queue, n_rhs_v, tk_out,
                        lambda tk: pde_orbit_list1_batch_outer_gpu_schedule(
                            tk, op_th, op_wg, val_dtype=val_dt
                        ),
                        [evt], step_chk,
                        {
                            "n_rhs": n_rhs_v, "n_src": n_src_v, "n_tgt": n_tgt_v,
                            "n_gh": n_gh_op, "b_code": bc_u8, "src_l2": src_l2_dev,
                            "T_orb": t_orb, "src_perm": p_row, "src_par": src_par,
                            "tgt_par": tgt_par, "tbox_idx": step.tbox_idx_dev,
                            "sbox_idx": step.sbox_idx_dev, "scale": step.scale_dev,
                            "u_H": u_acc,
                        },
                    )
                    if h_rem_op > 0:
                        evt = dense_s.launch(
                            queue, wait_for=[evt], checking_once=step_chk,
                            auto_events=True, n_src=n_src_v, n_tgt=h_rem_op,
                            b_code=bc_u8, src_l2=src_in, T_orb=t_orb[:, h_main_op:],
                            src_perm=p_row, src_par=src_par,
                            tgt_par=tgt_par[h_main_op:], tbox_idx=step.tbox_idx_dev,
                            sbox_idx=step.sbox_idx_dev, scale=step.scale_dev,
                            u_H=u_acc[:, :, h_main_op:].transpose((1, 0, 2)),
                        )
                else:
                    evt = dense_s.launch(
                        queue, wait_for=[evt], checking_once=step_chk,
                        auto_events=True, n_src=n_src_v, n_tgt=n_tgt_v,
                        b_code=bc_u8, src_l2=src_in, T_orb=t_orb, src_perm=p_row,
                        src_par=src_par, tgt_par=tgt_par, tbox_idx=step.tbox_idx_dev,
                        sbox_idx=step.sbox_idx_dev, scale=step.scale_dev, u_H=u_bat,
                    )
                u_acc.add_event(evt)
            if tf_id != 0:
                assert u_pi is not None and box_rng is not None
                evt = _apply_orbit_tgt_perm(
                    queue, orbit_tables, tf_id, u_pi, u_out, box_rng,
                    n_tb=n_tb, n_rhs_v=n_rhs_v, n_tgt_v=n_tgt_v, batched=True,
                    transform=transform, evt=evt,
                )
    else:
        use_tiled = (
            orbit_plan.tile_b > 1
            and int(u_H_dev.shape[0]) >= n_tb + orbit_plan.pad_rows
        )
        dense_tb = _choose_svd_tile_b(
            queue, kind, orbit_plan.tile_b, val_dt, use_tiled=use_tiled
        )
        op = (
            _choose_gpu_outer_product_params(
                queue, orbit_plan.tile_b, n_tgt_v, val_dt, mode="stream"
            )
            if (kind == "gpu" and use_tiled) else None
        )
        outer_s = outer_tail = tiled_s = flat_s = None
        op_tb = n_gh_o = h_main_o = h_rem_o = 0
        if kind == "cpu":
            flat_s = specialize_schedule(
                pde_orbit_list1_flat_schedule("cpu"), ("T_val", val_dt)
            )
        elif op is not None:
            op_tb, op_th, op_wg = op
            n_gh_o, h_rem_o = divmod(n_tgt_v, op_th * op_wg)
            h_main_o = n_gh_o * op_th * op_wg
            outer_s = pde_orbit_list1_outer_gpu_schedule(
                op_tb, op_th, op_wg, val_dtype=val_dt
            )
            if h_rem_o > 0:
                outer_tail = pde_orbit_list1_tiled_schedule(
                    "gpu", op_tb, _choose_gpu_tiled_list1_wg(queue, h_rem_o),
                    val_dtype=val_dt,
                )
        elif use_tiled and dense_tb > 1:
            tiled_s = pde_orbit_list1_tiled_schedule(
                "gpu", dense_tb, _choose_gpu_tiled_list1_wg(queue, n_tgt_v),
                val_dtype=val_dt,
            )
        else:
            max_p = max(
                st.n_pairs for _, g in orbit_plan.steps_by_tgt_tf for st in g
            )
            flat_s = specialize_schedule(
                pde_orbit_list1_flat_schedule(
                    "gpu", *choose_gpu_2d_wg(queue, wg, n_tgt_v, max_p)
                ),
                ("T_val", val_dt),
            )
        svd_proj = svd_recon = None
        svd_tb = 1
        if has_svd:
            max_rk = max(svd_ranks.values())
            svd_tb = _choose_svd_tile_b(
                queue, kind, orbit_plan.tile_b, val_dt, use_tiled=use_tiled
            )
            p_wg = 1 if kind == "cpu" else _choose_gpu_tiled_list1_wg(queue, max_rk)
            r_wg = 1 if kind == "cpu" else _choose_gpu_tiled_list1_wg(queue, n_tgt_v)
            svd_proj = pde_orbit_list1_svd_project_schedule(
                kind, svd_tb, p_wg, val_dtype=val_dt
            )
            svd_recon = pde_orbit_list1_svd_reconstruct_schedule(
                kind, svd_tb, r_wg, val_dtype=val_dt
            )
            max_rows = max(
                int(s.tiled_tbox_idx_dev.size)
                if (svd_tb > 1 and s.tiled_tbox_idx_dev is not None)
                else int(s.n_pairs)
                for _, g in orbit_plan.steps_by_tgt_tf
                for s in g if s.orbit_id in svd_ranks
            )
            svd_tmp = cla.empty(
                queue, (max_rows * max_rk,), dtype=val_dt, allocator=allocator
            )

        rcache = orbit_plan._reshaped_cache

        def _views(
            s_idx: int, step: PDEList1OrbitStep, tb_v: int
        ) -> tuple[Any, Any, Any]:
            v = rcache.get((s_idx, tb_v))
            if v is None:
                if tb_v > 1 and step.tiled_tbox_idx_dev is not None:
                    assert step.tiled_sbox_idx_dev is not None
                    assert step.tiled_scale_dev is not None
                    v = (
                        step.tiled_tbox_idx_dev.reshape(-1, tb_v),
                        step.tiled_sbox_idx_dev.reshape(-1, tb_v),
                        step.tiled_scale_dev.reshape(-1, tb_v),
                    )
                else:
                    v = (
                        step.tbox_idx_dev.reshape(step.n_pairs, 1),
                        step.sbox_idx_dev.reshape(step.n_pairs, 1),
                        step.scale_dev.reshape(step.n_pairs, 1),
                    )
                rcache[(s_idx, tb_v)] = v
            return v

        g_idx = 0
        for tf_id, steps in orbit_plan.steps_by_tgt_tf:
            if tf_id == 0:
                u_acc = u_H_dev
            else:
                assert u_pi is not None
                evt = _zero_device_buffer(queue, u_pi, [evt], transform=transform)
                u_acc = u_pi
            for step in steps:
                s_idx, g_idx = g_idx, g_idx + 1
                oid, bc_u8, p_row = (
                    step.orbit_id, np.uint8(step.b_code), perm_rows[step.perm_idx]
                )
                if oid in svd_ranks:
                    rk = int(svd_ranks[oid])
                    if rk <= 0:
                        continue
                    assert svd_orbs is not None and svd_tmp is not None
                    assert svd_proj is not None and svd_recon is not None
                    u_o, v_o = svd_orbs[oid]
                    tb_s, sb_s, sc_s = _views(s_idx, step, svd_tb)
                    u_use = (
                        u_acc if (svd_tb > 1 and step.tiled_tbox_idx_dev is not None)
                        else u_acc[:n_tb]
                    )
                    tmp_v = svd_tmp[: int(sb_s.shape[0]) * svd_tb * rk].reshape(
                        int(sb_s.shape[0]), svd_tb, rk
                    )
                    evt = svd_proj.launch(
                        queue, wait_for=[evt],
                        checking_once=("src_perm", "sbox_idx"),
                        auto_events=False, n_src=n_src_v, n_rank=rk, b_code=bc_u8,
                        src_l2=src_l2_dev, U_orb=u_o, src_perm=p_row,
                        src_par=src_par, sbox_idx=sb_s, scale=sc_s, tmp=tmp_v,
                    )
                    evt = svd_recon.launch(
                        queue, wait_for=[evt], checking_once=("tbox_idx",),
                        auto_events=True, n_rank=rk, n_tgt=n_tgt_v, b_code=bc_u8,
                        tmp=tmp_v, V_orb=v_o, tgt_par=tgt_par, tbox_idx=tb_s,
                        u_H=u_use,
                    )
                    continue
                t_orb, evt = unpacker.get(oid, evt)
                common = {
                    "n_src": n_src_v, "n_tgt": n_tgt_v, "b_code": bc_u8,
                    "src_l2": src_l2_dev, "T_orb": t_orb, "src_perm": p_row,
                    "src_par": src_par, "tgt_par": tgt_par,
                }
                if outer_s is not None and step.tiled_tbox_idx_dev is not None:
                    tb_o, sb_o, sc_o = _views(s_idx, step, op_tb)
                    evt = outer_s.launch(
                        queue, wait_for=[evt], checking_once=step_chk,
                        auto_events=(h_rem_o == 0), n_gh=n_gh_o, tbox_idx=tb_o,
                        sbox_idx=sb_o, scale=sc_o, u_H=u_acc, **common,
                    )
                    if outer_tail is not None and h_rem_o > 0:
                        evt = outer_tail.launch(
                            queue, wait_for=[evt], checking_once=step_chk,
                            auto_events=True, n_h=h_rem_o, h_offset=h_main_o,
                            tbox_idx=step.tbox_idx_dev, sbox_idx=step.sbox_idx_dev,
                            scale=step.scale_dev, u_H=u_acc[:n_tb], **common,
                        )
                else:
                    s_step = tiled_s or flat_s or pde_orbit_list1_tiled_schedule(
                        "gpu", dense_tb, _choose_gpu_tiled_list1_wg(queue, n_tgt_v),
                        val_dtype=val_dt,
                    )
                    evt = s_step.launch(
                        queue, wait_for=[evt], checking_once=step_chk,
                        auto_events=True, tbox_idx=step.tbox_idx_dev,
                        sbox_idx=step.sbox_idx_dev, scale=step.scale_dev,
                        u_H=u_acc[:n_tb], **common,
                    )
            if tf_id != 0:
                assert u_pi is not None and box_rng is not None
                evt = _apply_orbit_tgt_perm(
                    queue, orbit_tables, tf_id, u_pi, u_H_dev, box_rng,
                    n_tb=n_tb, n_rhs_v=1, n_tgt_v=n_tgt_v, batched=False,
                    transform=transform, evt=evt,
                )

    for buf in (u_pi, svd_tmp):
        if buf is not None:
            buf.add_event(evt)
    unpacker.release(evt)
    return _finish(evt)


def run_orbit_resident_list1(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array, orbit_tables: Any,
    orbit_plan: PDEList1OrbitPlan, u_H_dev: pyopencl.array.Array, *,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None, n_pairs: int = 0,
    transform: str = "auto", allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None, backend: str | None = None,
    use_native_c: bool = False, fold: bool = False,
) -> cl.Event:
    """Execute orbit-resident List 1 directly from canonical orbit tables."""
    return _run_orbit_resident_impl(
        queue, src_l2_dev, orbit_tables, orbit_plan, u_H_dev, batched=False,
        box_disp_mass_dev=box_disp_mass_dev, csr_starts_dev=csr_starts_dev,
        pair_sbox_dev=pair_sbox_dev, n_pairs=n_pairs, transform=transform,
        allocator=allocator, wait_for=wait_for, backend=backend,
        use_native_c=use_native_c, fold=fold,
    )


def run_orbit_resident_list1_batch(
    queue: cl.CommandQueue, src_l2_dev: pyopencl.array.Array, orbit_tables: Any,
    orbit_plan: PDEList1OrbitPlan, u_H_dev: pyopencl.array.Array, *,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None, n_pairs: int = 0,
    transform: str = "auto", allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None, backend: str | None = None,
    fold: bool = False,
) -> cl.Event:
    """Execute batched multi-RHS orbit-resident List 1 via Loopty GEMM kernels."""
    return _run_orbit_resident_impl(
        queue, src_l2_dev, orbit_tables, orbit_plan, u_H_dev, batched=True,
        box_disp_mass_dev=box_disp_mass_dev, csr_starts_dev=csr_starts_dev,
        pair_sbox_dev=pair_sbox_dev, n_pairs=n_pairs, transform=transform,
        allocator=allocator, wait_for=wait_for, backend=backend,
        use_native_c=False, fold=fold,
    )
