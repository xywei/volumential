# SPDX-License-Identifier: MIT
"""Batched multi-RHS List 1 execution helpers and wrangler dispatch.

Handles RHS-axis normalization, ``tile_k`` register-blocking decomposition,
batched canonical-orbit and implicit-:math:`B_d` CSR execution, and the shared
:func:`apply_list1_tables_batch` multi-RHS entry point.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import (
    _array_layout_cache_token,
    _weak_cache_get,
    _weak_cache_put,
    _WeakCacheDict,
    collect_events,
    resolve_transform_kind,
)
from volumential._runtime.schedule import specialize_schedule
from volumential._runtime.tensor_ops import pack_int_to_inexact
from volumential.tables.list1._batch_kernels import (
    list1_add_disp_batch_schedule,
    list1_add_ext_batch_schedule,
    list1_box_disp_mass_batch_schedule,
    list1_canon_csr_batch_schedule,
    list1_implicit_b2_csr_batch_schedule,
    list1_implicit_b3_csr_batch_schedule,
    list1_zero_targets_batch_schedule,
)
from volumential.tables.list1._execute import (
    _CSR_PAIR_CHECK_ONCE,
    _launch_checked,
    _list1_eval_dtype,
    _record_wrangler_executor,
    build_list1_loopy_plan,
)
from volumential.tables.list1._implicit_bd import (
    ImplicitBdOrbitDeviceData,
    List1ImplicitBdCSRPlan,
    _resolve_implicit_bd_mats_dev,
)
from volumential.tables.list1._orbits import (
    GroupedOrbitDeviceData,
    GroupedOrbitMatrices,
    List1CanonicalCSRPlan,
    _require_pyopencl,
    _resolve_orbit_mats_dev,
    upload_grouped_orbit_matrices,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array
from volumential.tables.table import _table_data_fingerprint


def _choose_list1_batch_tile_k(n_rhs_val: int, transform_kind: str) -> int:
    """Choose register-blocking tile width over ``n_rhs`` for batched List 1."""
    if n_rhs_val >= 8:
        return 8 if transform_kind == "cpu" else 4
    if n_rhs_val >= 4:
        return 4
    if n_rhs_val >= 2:
        return 2
    return 1


def _normalize_batch_rhs_axis(
    arr: Any, queue: cl.CommandQueue, *, rhs_axis: int, name: str
) -> tuple[pyopencl.array.Array, bool, bool]:
    """Normalize a 2D multi-RHS array to contiguous ``(K, N)`` on *queue*.

    Returns ``(dev_kn, was_device, transposed_rhs_axis)``.
    """
    _, cla = _require_pyopencl()
    if rhs_axis not in (0, 1, -1):
        raise ValueError(f"rhs_axis must be 0 or -1 (or 1), got {rhs_axis!r}")
    is_dev = isinstance(arr, cla.Array)
    ndim = int(arr.ndim) if hasattr(arr, "ndim") else np.asarray(arr).ndim
    if ndim != 2:
        raise ValueError(f"{name} must be 2D of shape (K, N) or (N, K), got ndim={ndim}")
    is_trailing = rhs_axis in (1, -1)
    if is_dev:
        if is_trailing:
            host = np.ascontiguousarray(arr.get(queue=queue).T)
            return cla.to_device(queue, host), True, True
        if arr.flags.c_contiguous:
            return arr, True, False
        return cla.to_device(queue, np.ascontiguousarray(arr.get(queue=queue))), True, False
    host_np = np.asarray(arr)
    host_kn = np.ascontiguousarray(host_np.T if is_trailing else host_np)
    return cla.to_device(queue, host_kn), False, is_trailing


def _copy_back_batch_output(
    queue: cl.CommandQueue,
    out_kn_dev: pyopencl.array.Array,
    orig_out: Any,
    *,
    out_is_dev: bool,
    transposed_rhs_axis: bool,
    evt: cl.Event,
) -> tuple[Any, cl.Event]:
    """Write back normalized ``(K, N)`` output into *orig_out* preserving layout."""
    cl, _ = _require_pyopencl()
    if out_is_dev and not transposed_rhs_axis and out_kn_dev is orig_out:
        if evt not in out_kn_dev.events:
            out_kn_dev.add_event(evt)
        return orig_out, evt
    evt.wait()
    host_kn = out_kn_dev.get(queue=queue)
    host_out = np.ascontiguousarray(host_kn.T) if transposed_rhs_axis else host_kn
    if out_is_dev:
        cl.enqueue_copy(queue, orig_out.data, host_out)
        done = cl.enqueue_marker(queue)
        orig_out.add_event(done)
        return orig_out, done
    orig_out[...] = host_out
    return orig_out, evt


def _launch_batch_tiled_k(
    queue: cl.CommandQueue,
    n_rhs_val: int,
    tile_k_main: int,
    sched_factory: Any,
    last_evt: cl.Event | None,
    check_once: tuple[str, ...],
    kwargs: dict[str, Any],
) -> cl.Event | None:
    """Execute a ``tile_k``-tiled batched List 1 kernel with exact remainder tail."""
    mode_coefs = kwargs["mode_coefs"]
    result = kwargs["result"]
    n_pts_val = int(mode_coefs.shape[1])
    base_kw = {k: v for k, v in kwargs.items() if k not in ("mode_coefs", "result")}
    n_main = n_rhs_val // tile_k_main
    rem = n_rhs_val - n_main * tile_k_main
    if n_main > 0:
        n_used = n_main * tile_k_main
        last_evt = _launch_checked(
            sched_factory(tile_k_main),
            queue,
            last_evt,
            check_once,
            n_pts=n_pts_val,
            n_kg=n_main,
            mode_coefs=mode_coefs[:n_used].reshape(n_main, tile_k_main, n_pts_val),
            result=result[:n_used].reshape(n_main, tile_k_main, n_pts_val),
            **base_kw,
        )
    if rem > 0:
        k0 = n_main * tile_k_main
        last_evt = _launch_checked(
            sched_factory(1),
            queue,
            last_evt,
            check_once,
            n_pts=n_pts_val,
            n_kg=rem,
            mode_coefs=mode_coefs[k0:].reshape(rem, 1, n_pts_val),
            result=result[k0:].reshape(rem, 1, n_pts_val),
            **base_kw,
        )
    return last_evt


def execute_list1_loopy_batch(
    *,
    wrangler,
    queue: cl.CommandQueue,
    orbit_data: GroupedOrbitMatrices,
    orbit_dev: GroupedOrbitDeviceData,
    plan: List1CanonicalCSRPlan,
    mode_coefs_batch,
    out_pot_batch,
    transform: str = "auto",
    accumulate: bool = False,
    rhs_axis: int = 0,
) -> tuple[Any, cl.Event]:
    """Execute batched multi-RHS List 1 near-field evaluation via Loopty GEMM kernels.

    Accepts ``mode_coefs_batch`` and ``out_pot_batch`` of shape ``(K, n_pts)``
    (``rhs_axis=0``) or ``(n_pts, K)`` (``rhs_axis=-1``) and shares every
    canonical matrix and CSR pair metadata load across ``tile_k`` RHSs.
    """
    cl, cla = _require_pyopencl()
    mode_kn_dev, _, _ = _normalize_batch_rhs_axis(
        mode_coefs_batch, queue, rhs_axis=rhs_axis, name="mode_coefs_batch"
    )
    out_kn_dev, out_is_dev, out_transposed = _normalize_batch_rhs_axis(
        out_pot_batch, queue, rhs_axis=rhs_axis, name="out_pot_batch"
    )
    n_rhs_val = int(mode_kn_dev.shape[0])
    if int(out_kn_dev.shape[0]) != n_rhs_val:
        raise ValueError(
            f"RHS batch size mismatch: mode_coefs has K={n_rhs_val}, "
            f"out_pot has K={int(out_kn_dev.shape[0])}"
        )
    if plan.n_tboxes == 0 or n_rhs_val == 0:
        marker_wait = collect_events(None, out_kn_dev, mode_kn_dev)
        evt = cl.enqueue_marker(queue, wait_for=marker_wait or None)
        return _copy_back_batch_output(
            queue,
            out_kn_dev,
            out_pot_batch,
            out_is_dev=out_is_dev,
            transposed_rhs_axis=out_transposed,
            evt=evt,
        )

    coef_dtype = np.dtype(mode_kn_dev.dtype)
    primary_mats = (
        orbit_dev.canon_mats_dev
        if orbit_dev.canon_mats_dev is not None
        else orbit_dev.canon_mats_T_dev
    )
    mat_dtype = (
        np.dtype(primary_mats.dtype)
        if primary_mats is not None
        else np.dtype(orbit_data.canonical_matrices.dtype)
    )
    work_dtype = np.result_type(
        np.float64 if not np.issubdtype(coef_dtype, np.inexact) else coef_dtype,
        mat_dtype,
    )
    if not np.issubdtype(coef_dtype, np.inexact):
        mode_kn_dev = pack_int_to_inexact(
            queue,
            mode_kn_dev.reshape(mode_kn_dev.size),
            work_dtype,
            wait_for=list(getattr(mode_kn_dev, "events", ())) or None,
        ).reshape(mode_kn_dev.shape)
        coef_dtype = work_dtype

    res_dtype = np.dtype(out_kn_dev.dtype)
    acc_flag = bool(accumulate)
    transform_kind, gpu_wg_cap = resolve_transform_kind(queue, transform)
    use_transposed = transform_kind == "cpu"
    wg_sz = min(64, max(1, int(gpu_wg_cap))) if transform_kind == "gpu" else 1
    tile_k_main = _choose_list1_batch_tile_k(n_rhs_val, transform_kind)

    box_gather_idx = (
        plan.box_gather_idx_i32_dev
        if plan.box_gather_idx_i32_dev is not None
        else plan.box_gather_idx_dev
    )
    target_gather_idx = (
        plan.target_gather_idx_i32_dev
        if plan.target_gather_idx_i32_dev is not None
        else plan.target_gather_idx_dev
    )
    pair_sbox_rows = (
        plan.pair_sbox_rows_dev
        if plan.pair_sbox_rows_dev is not None
        else plan.pair_sbox_dev[: plan.n_pairs]
    )
    pair_mat_id_rows = (
        plan.pair_mat_id_rows_dev
        if plan.pair_mat_id_rows_dev is not None
        else plan.pair_mat_id_dev[: plan.n_pairs]
    )
    pair_case_rows = (
        plan.pair_case_rows_dev
        if plan.pair_case_rows_dev is not None
        else plan.pair_case_dev[: plan.n_pairs]
    )
    pair_scale_rows = (
        plan.pair_scale_rows_dev
        if plan.pair_scale_rows_dev is not None
        else plan.pair_scale_dev[: plan.n_pairs]
    )
    csr_pair_kwargs = {
        "pair_sbox": Rows(pair_sbox_rows, offsets=plan.csr_starts_dev),
        "pair_mat_id": Rows(pair_mat_id_rows, offsets=plan.csr_starts_dev),
        "pair_case": Rows(pair_case_rows, offsets=plan.csr_starts_dev),
        "pair_scale": Rows(pair_scale_rows, offsets=plan.csr_starts_dev),
    }

    n_q_val = int(orbit_data.n_q_points)
    n_pts_val = int(out_kn_dev.shape[1])
    last_evt: cl.Event | None = None
    if plan.n_pairs == 0:
        if not acc_flag:
            z_sched = specialize_schedule(
                list1_zero_targets_batch_schedule(transform_kind, wg_sz),
                ("T_res", res_dtype),
            )
            last_evt = _launch_checked(
                z_sched,
                queue,
                last_evt,
                ("target_gather_idx",),
                n_rhs=n_rhs_val,
                n_pts=n_pts_val,
                n_q=n_q_val,
                result=out_kn_dev,
                target_gather_idx=target_gather_idx,
            )
    else:
        mats_dev = _resolve_orbit_mats_dev(
            queue, orbit_data, orbit_dev, transposed=use_transposed
        )
        last_evt = _launch_batch_tiled_k(
            queue,
            n_rhs_val,
            tile_k_main,
            lambda tk: list1_canon_csr_batch_schedule(
                transform_kind,
                tk,
                wg_sz,
                coef_dtype=coef_dtype,
                mat_dtype=mat_dtype,
                res_dtype=res_dtype,
                work_dtype=work_dtype,
                accumulate=acc_flag,
                transposed=use_transposed,
            ),
            last_evt,
            _CSR_PAIR_CHECK_ONCE,
            {
                "n_q": n_q_val,
                "canon_mats": mats_dev,
                "mode_coefs": mode_kn_dev,
                "result": out_kn_dev,
                "case_inv_perm": orbit_dev.case_inv_perm_dev,
                "case_fwd_perm": orbit_dev.case_fwd_perm_dev,
                "box_gather_idx": box_gather_idx,
                "target_gather_idx": target_gather_idx,
                **csr_pair_kwargs,
            },
        )
        if wrangler is not None:
            _record_wrangler_executor(
                wrangler,
                queue.context,
                ("list1_canon_csr_batch", tile_k_main, transform_kind),
                list1_canon_csr_batch_schedule(
                    transform_kind,
                    tile_k_main,
                    wg_sz,
                    coef_dtype=coef_dtype,
                    mat_dtype=mat_dtype,
                    res_dtype=res_dtype,
                    work_dtype=work_dtype,
                    accumulate=acc_flag,
                    transposed=use_transposed,
                ),
            )

    if plan.disp_source_factor_dev is not None:
        disp_sched = specialize_schedule(
            list1_box_disp_mass_batch_schedule(transform_kind, wg_sz),
            ("T_coef", coef_dtype),
            ("T_mat", mat_dtype),
            ("T_work", work_dtype),
        )
        box_disp_mass_dev = cla.empty(
            queue, (n_rhs_val, plan.n_active_boxes), dtype=work_dtype
        )
        last_evt = _launch_checked(
            disp_sched,
            queue,
            last_evt,
            ("box_gather_idx",),
            n_pts=n_pts_val,
            n_q=n_q_val,
            n_active_boxes=int(plan.n_active_boxes),
            mode_coefs=mode_kn_dev,
            box_gather_idx=box_gather_idx,
            mode_nmlz0=orbit_dev.mode_nmlz0_dev,
            disp_source_factor=plan.disp_source_factor_dev,
            box_disp_mass=box_disp_mass_dev,
        )
        add_disp_sched = specialize_schedule(
            list1_add_disp_batch_schedule(transform_kind, wg_sz),
            ("T_res", res_dtype),
            ("T_work", work_dtype),
            ("accumulate", True),
        )
        last_evt = _launch_checked(
            add_disp_sched,
            queue,
            last_evt,
            ("target_gather_idx", "pair_sbox"),
            n_rhs=n_rhs_val,
            n_pts=n_pts_val,
            n_q=n_q_val,
            n_active_boxes=int(plan.n_active_boxes),
            result=out_kn_dev,
            target_gather_idx=target_gather_idx,
            pair_sbox=csr_pair_kwargs["pair_sbox"],
            box_disp_mass=box_disp_mass_dev,
        )

    if (
        plan.target_ext_table_lev_dev is not None
        and plan.target_ext_scale_dev is not None
    ):
        add_ext_sched = specialize_schedule(
            list1_add_ext_batch_schedule(transform_kind, wg_sz),
            ("T_coef", coef_dtype),
            ("T_mat", mat_dtype),
            ("T_res", res_dtype),
            ("accumulate", True),
        )
        last_evt = _launch_checked(
            add_ext_sched,
            queue,
            last_evt,
            ("target_gather_idx", "target_ext_table_lev"),
            n_rhs=n_rhs_val,
            n_pts=n_pts_val,
            n_q=n_q_val,
            mode_coefs=mode_kn_dev,
            result=out_kn_dev,
            target_gather_idx=target_gather_idx,
            ext_nmlz=orbit_dev.exterior_mode_nmlz_dev,
            target_ext_table_lev=plan.target_ext_table_lev_dev,
            target_ext_scale=plan.target_ext_scale_dev,
        )

    evt = (
        last_evt
        if last_evt is not None
        else cl.enqueue_marker(
            queue, wait_for=collect_events(None, out_kn_dev, mode_kn_dev) or None
        )
    )
    return _copy_back_batch_output(
        queue,
        out_kn_dev,
        out_pot_batch,
        out_is_dev=out_is_dev,
        transposed_rhs_axis=out_transposed,
        evt=evt,
    )


def execute_list1_implicit_bd_batch(
    *,
    queue: cl.CommandQueue,
    orbit_dev: ImplicitBdOrbitDeviceData,
    plan: List1ImplicitBdCSRPlan,
    mode_coefs_batch,
    out_pot_batch,
    transform: str = "auto",
    accumulate: bool = False,
    rhs_axis: int = 0,
) -> tuple[Any, cl.Event]:
    """Execute batched multi-RHS implicit-:math:`B_d` List 1 CSR evaluation."""
    cl, cla = _require_pyopencl()
    mode_kn_dev, _, _ = _normalize_batch_rhs_axis(
        mode_coefs_batch, queue, rhs_axis=rhs_axis, name="mode_coefs_batch"
    )
    out_kn_dev, out_is_dev, out_transposed = _normalize_batch_rhs_axis(
        out_pot_batch, queue, rhs_axis=rhs_axis, name="out_pot_batch"
    )
    n_rhs_val = int(mode_kn_dev.shape[0])
    if int(out_kn_dev.shape[0]) != n_rhs_val:
        raise ValueError(
            f"RHS batch size mismatch: mode_coefs has K={n_rhs_val}, "
            f"out_pot has K={int(out_kn_dev.shape[0])}"
        )
    if plan.n_tboxes == 0 or n_rhs_val == 0:
        marker_wait = collect_events(None, out_kn_dev, mode_kn_dev)
        evt = cl.enqueue_marker(queue, wait_for=marker_wait or None)
        return _copy_back_batch_output(
            queue,
            out_kn_dev,
            out_pot_batch,
            out_is_dev=out_is_dev,
            transposed_rhs_axis=out_transposed,
            evt=evt,
        )

    d = int(plan.dim)
    q_val = int(plan.quad_order)
    coef_dtype = np.dtype(mode_kn_dev.dtype)
    primary_mats = (
        orbit_dev.canon_mats_dev
        if orbit_dev.canon_mats_dev is not None
        else orbit_dev.canon_mats_T_dev
    )
    assert primary_mats is not None
    mat_dtype = np.dtype(primary_mats.dtype)
    work_dtype = np.result_type(
        np.float64 if not np.issubdtype(coef_dtype, np.inexact) else coef_dtype,
        mat_dtype,
    )
    if not np.issubdtype(coef_dtype, np.inexact):
        mode_kn_dev = pack_int_to_inexact(
            queue,
            mode_kn_dev.reshape(mode_kn_dev.size),
            work_dtype,
            wait_for=list(getattr(mode_kn_dev, "events", ())) or None,
        ).reshape(mode_kn_dev.shape)
        coef_dtype = work_dtype

    res_dtype = np.dtype(out_kn_dev.dtype)
    acc_flag = bool(accumulate)
    transform_kind, gpu_wg_cap = resolve_transform_kind(queue, transform)
    use_transposed = transform_kind == "cpu"
    wg_sz = min(64, max(1, int(gpu_wg_cap))) if transform_kind == "gpu" else 1
    tile_k_main = _choose_list1_batch_tile_k(n_rhs_val, transform_kind)
    n_q_val = int(plan.n_q_points)
    n_pts_val = int(out_kn_dev.shape[1])
    last_evt: cl.Event | None = None

    if plan.n_pairs == 0:
        if not acc_flag:
            z_sched = specialize_schedule(
                list1_zero_targets_batch_schedule(transform_kind, wg_sz),
                ("T_res", res_dtype),
            )
            last_evt = _launch_checked(
                z_sched,
                queue,
                last_evt,
                ("target_gather_idx",),
                n_rhs=n_rhs_val,
                n_pts=n_pts_val,
                n_q=n_q_val,
                result=out_kn_dev,
                target_gather_idx=plan.target_gather_idx_dev,
            )
    else:
        mats_dev = _resolve_implicit_bd_mats_dev(
            queue, orbit_dev, transposed=use_transposed
        )
        n_mats_val = int(mats_dev.shape[0])
        mats_nd = mats_dev.reshape((n_mats_val, *([q_val] * (2 * d))))
        box_g_nd = plan.box_gather_idx_dev.reshape(
            (plan.n_active_boxes, *([q_val] * d))
        )
        tgt_g_nd = plan.target_gather_idx_dev.reshape((plan.n_tboxes, *([q_val] * d)))
        sched_fn = (
            list1_implicit_b2_csr_batch_schedule
            if d == 2
            else list1_implicit_b3_csr_batch_schedule
        )
        last_evt = _launch_batch_tiled_k(
            queue,
            n_rhs_val,
            tile_k_main,
            lambda tk: sched_fn(
                q_val,
                transform_kind,
                tk,
                wg_sz,
                coef_dtype=coef_dtype,
                mat_dtype=mat_dtype,
                res_dtype=res_dtype,
                work_dtype=work_dtype,
                accumulate=acc_flag,
                transposed=use_transposed,
            ),
            last_evt,
            ("box_gather_idx", "target_gather_idx", "pair_sbox", "pair_mat_id"),
            {
                "canon_mats": mats_nd,
                "mode_coefs": mode_kn_dev,
                "result": out_kn_dev,
                "box_gather_idx": box_g_nd,
                "target_gather_idx": tgt_g_nd,
                "pair_sbox": Rows(plan.pair_sbox_dev, offsets=plan.csr_starts_dev),
                "pair_mat_id": Rows(plan.pair_mat_id_dev, offsets=plan.csr_starts_dev),
                "pair_b_code": Rows(plan.pair_b_code_dev, offsets=plan.csr_starts_dev),
                "pair_scale": Rows(plan.pair_scale_dev, offsets=plan.csr_starts_dev),
            },
        )

    if plan.disp_source_factor_dev is not None:
        disp_sched = specialize_schedule(
            list1_box_disp_mass_batch_schedule(transform_kind, wg_sz),
            ("T_coef", coef_dtype),
            ("T_mat", mat_dtype),
            ("T_work", work_dtype),
        )
        box_disp_mass_dev = cla.empty(
            queue, (n_rhs_val, plan.n_active_boxes), dtype=work_dtype
        )
        last_evt = _launch_checked(
            disp_sched,
            queue,
            last_evt,
            ("box_gather_idx",),
            n_pts=n_pts_val,
            n_q=n_q_val,
            n_active_boxes=int(plan.n_active_boxes),
            mode_coefs=mode_kn_dev,
            box_gather_idx=plan.box_gather_idx_dev,
            mode_nmlz0=orbit_dev.mode_nmlz0_dev,
            disp_source_factor=plan.disp_source_factor_dev,
            box_disp_mass=box_disp_mass_dev,
        )
        add_disp_sched = specialize_schedule(
            list1_add_disp_batch_schedule(transform_kind, wg_sz),
            ("T_res", res_dtype),
            ("T_work", work_dtype),
            ("accumulate", True),
        )
        last_evt = _launch_checked(
            add_disp_sched,
            queue,
            last_evt,
            ("target_gather_idx", "pair_sbox"),
            n_rhs=n_rhs_val,
            n_pts=n_pts_val,
            n_q=n_q_val,
            n_active_boxes=int(plan.n_active_boxes),
            result=out_kn_dev,
            target_gather_idx=plan.target_gather_idx_dev,
            pair_sbox=Rows(plan.pair_sbox_dev, offsets=plan.csr_starts_dev),
            box_disp_mass=box_disp_mass_dev,
        )

    if (
        plan.target_ext_table_lev_dev is not None
        and plan.target_ext_scale_dev is not None
    ):
        add_ext_sched = specialize_schedule(
            list1_add_ext_batch_schedule(transform_kind, wg_sz),
            ("T_coef", coef_dtype),
            ("T_mat", mat_dtype),
            ("T_res", res_dtype),
            ("accumulate", True),
        )
        last_evt = _launch_checked(
            add_ext_sched,
            queue,
            last_evt,
            ("target_gather_idx", "target_ext_table_lev"),
            n_rhs=n_rhs_val,
            n_pts=n_pts_val,
            n_q=n_q_val,
            mode_coefs=mode_kn_dev,
            result=out_kn_dev,
            target_gather_idx=plan.target_gather_idx_dev,
            ext_nmlz=orbit_dev.exterior_mode_nmlz_dev,
            target_ext_table_lev=plan.target_ext_table_lev_dev,
            target_ext_scale=plan.target_ext_scale_dev,
        )

    evt = (
        last_evt
        if last_evt is not None
        else cl.enqueue_marker(
            queue, wait_for=collect_events(None, out_kn_dev, mode_kn_dev) or None
        )
    )
    return _copy_back_batch_output(
        queue,
        out_kn_dev,
        out_pot_batch,
        out_is_dev=out_is_dev,
        transposed_rhs_axis=out_transposed,
        evt=evt,
    )


def apply_list1_tables_batch(
    wrangler,
    *,
    queue,
    tree,
    out_pot_batch,
    out_kernel,
    near_field_tables,
    list1_extra_kwargs,
    table_root_extent,
    table_starting_level,
    target_boxes,
    neighbor_source_boxes_starts,
    neighbor_source_boxes_lists,
    mode_coefs_batch,
    accumulate: bool = False,
    rhs_axis: int = 0,
):
    """Evaluate List 1 tables across ``K`` simultaneous source densities in batch.

    Shares all near-field table validation, canonical-orbit payloads, CSR plans,
    and canonical table memory loads across all ``K`` right-hand sides.
    """
    _, cla = _require_pyopencl()
    from volumential.kernels.symmetry import (
        CASE_ENCODING_BIAS_DEFAULT,
        _extract_symmetry_source_direction,
        check_single_table_source_levels,
        get_kernel_scaling_policy,
        scaling_power_and_log_flag,
    )
    from volumential.mesh.meshgen import _compute_box_local_ids

    extra_kwargs = dict(list1_extra_kwargs) if list1_extra_kwargs else {}
    list1_transform = extra_kwargs.get("list1_transform", "auto")
    if list1_transform not in ("auto", "cpu", "gpu"):
        raise ValueError(
            f"unknown list1_transform={list1_transform!r}; "
            "expected 'auto', 'cpu', or 'gpu'"
        )

    table0 = near_field_tables[0]
    n_tables = len(near_field_tables)

    symmetry_source_direction = _extract_symmetry_source_direction(
        out_kernel,
        wrangler.source_extra_kwargs,
        queue,
    )
    for table in near_field_tables:
        table.symmetry_source_direction = symmetry_source_direction

    eval_dtype = _list1_eval_dtype(
        wrangler.dtype,
        out_kernel,
        kernel_extra_kwargs=getattr(wrangler, "kernel_extra_kwargs", None),
        near_field_tables=near_field_tables,
    )
    repr_cache = getattr(wrangler, "_kernel_repr_cache", None)
    if repr_cache is not None:
        out_knl_repr = repr_cache.get(out_kernel)
        if out_knl_repr is None:
            out_knl_repr = repr(out_kernel)
            repr_cache[out_kernel] = out_knl_repr
    else:
        out_knl_repr = repr(out_kernel)
    cache_key = (
        out_knl_repr,
        tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in near_field_tables),
        tuple(int(np.asarray(tbl.data).size) for tbl in near_field_tables),
        tuple(_table_data_fingerprint(tbl.data) for tbl in near_field_tables),
        np.dtype(eval_dtype).str,
        None
        if symmetry_source_direction is None
        else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
    )
    payload = wrangler._get_cached_nearfield_payload(
        cache_key,
        queue,
        table0,
        near_field_tables,
        eval_dtype,
    )

    policy = get_kernel_scaling_policy(
        out_kernel, n_tables, extra_kwargs, box_name="sbox"
    )
    scaling_info = scaling_power_and_log_flag(out_kernel, n_tables, extra_kwargs)
    if scaling_info is None:
        raise ValueError(
            f"unsupported custom List 1 scaling policy for {out_kernel!r}: "
            f"scaling_code={policy.scaling_code!r}, "
            f"displacement_code={policy.displacement_code!r}"
        )
    scaling_power, has_log_disp = scaling_info
    case_encoding_bias = float(
        extra_kwargs.get("case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT)
    )

    check_single_table_source_levels(
        queue,
        policy,
        neighbor_source_boxes_lists,
        tree.box_levels,
        table_starting_level,
        validation_cache=wrangler._table_layout_validation_cache,
    )

    list1_buf_cache = getattr(wrangler, "_list1_tree_buf_cache", None)
    if list1_buf_cache is None:
        list1_buf_cache = _WeakCacheDict()
        wrangler._list1_tree_buf_cache = list1_buf_cache

    local_ids_key = (
        "local_ids",
        _array_layout_cache_token(tree.sorted_target_ids, queue),
        int(table0.n_q_points),
    )
    hit_lids, particle_local_ids = _weak_cache_get(list1_buf_cache, local_ids_key)
    if not hit_lids:
        particle_local_ids = _compute_box_local_ids(queue, tree, table0.n_q_points)
        _weak_cache_put(
            list1_buf_cache,
            local_ids_key,
            particle_local_ids,
            (tree.sorted_target_ids,),
        )

    aligned_nboxes = tree.box_centers.shape[1]
    counts_key = (
        "counts_nonchild",
        _array_layout_cache_token(tree.box_target_counts_nonchild, queue),
        int(aligned_nboxes),
    )
    hit_cnt, counts_nonchild_dev = _weak_cache_get(list1_buf_cache, counts_key)
    if not hit_cnt:
        counts_host = np.zeros(aligned_nboxes, dtype=np.int32)
        counts_host[: len(tree.box_target_counts_nonchild)] = (
            tree.box_target_counts_nonchild.get(queue)
        )
        counts_nonchild_dev = cla.to_device(queue, counts_host)
        _weak_cache_put(
            list1_buf_cache,
            counts_key,
            counts_nonchild_dev,
            (tree.box_target_counts_nonchild,),
        )

    orbit_data = payload["get_grouped_orbit_matrices"]()
    orbit_dev = payload.get("canon_orbit_dev")
    if orbit_dev is None or payload.get("canon_orbit_owner") is not orbit_data:
        orbit_dev = upload_grouped_orbit_matrices(queue, orbit_data)
        payload["canon_orbit_owner"] = orbit_data
        payload["canon_orbit_dev"] = orbit_dev
        payload["list1_loopy_plans"] = _WeakCacheDict()

    plan_cache = payload.setdefault("list1_loopy_plans", _WeakCacheDict())
    plan_key = (
        _array_layout_cache_token(target_boxes, queue),
        _array_layout_cache_token(neighbor_source_boxes_starts, queue),
        _array_layout_cache_token(neighbor_source_boxes_lists, queue),
        _array_layout_cache_token(tree.box_target_starts, queue),
        float(table_root_extent),
        int(table_starting_level),
        case_encoding_bias,
        scaling_power,
        has_log_disp,
        policy.mode == "per_level_tables",
        int(wrangler.potential_kind),
    )
    hit_plan, plan = _weak_cache_get(plan_cache, plan_key)
    if not hit_plan:
        plan = build_list1_loopy_plan(
            queue=queue,
            orbit_data=orbit_data,
            box_centers=tree.box_centers.get(queue),
            box_levels=tree.box_levels.get(queue),
            box_target_starts=tree.box_target_starts.get(queue),
            box_target_counts=counts_nonchild_dev.get(queue),
            particle_local_ids=particle_local_ids.get(queue),
            target_boxes=target_boxes.get(queue),
            neighbor_source_boxes_starts=neighbor_source_boxes_starts.get(queue),
            neighbor_source_boxes_lists=neighbor_source_boxes_lists.get(queue),
            root_extent=float(tree.root_extent),
            table_root_extent=float(table_root_extent),
            table_starting_level=int(table_starting_level),
            case_encoding_bias=case_encoding_bias,
            scaling_power=scaling_power,
            has_log_disp=has_log_disp,
            per_level_tables=(policy.mode == "per_level_tables"),
            potential_kind=int(wrangler.potential_kind),
        )
        if plan is None:
            raise RuntimeError(
                "List 1 canonical-orbit evaluation requires full quadrature "
                "boxes (0 or n_q particles per active box)."
            )
        _weak_cache_put(
            plan_cache,
            plan_key,
            plan,
            (
                target_boxes,
                neighbor_source_boxes_starts,
                neighbor_source_boxes_lists,
                tree.box_target_starts,
            ),
            maxsize=8,
        )

    return execute_list1_loopy_batch(
        wrangler=wrangler,
        queue=queue,
        orbit_data=orbit_data,
        orbit_dev=orbit_dev,
        plan=plan,
        mode_coefs_batch=mode_coefs_batch,
        out_pot_batch=out_pot_batch,
        transform=list1_transform,
        accumulate=accumulate,
        rhs_axis=rhs_axis,
    )
