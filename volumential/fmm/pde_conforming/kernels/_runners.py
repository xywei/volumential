# SPDX-License-Identifier: MIT
# ruff: noqa: N803
"""Single-RHS leaf OpenCL launch wrappers for PDE-conforming FMM."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import (
    collect_events,
    resolve_transform_kind,
)
from volumential._runtime.schedule import (
    next_pow2_at_least,
    select_1d_schedule,
    select_2d_schedule,
    specialize_schedule,
)
from volumential.fmm.pde_conforming.kernels._plans import (
    _dev_max_wg_l0,
    _require_pyopencl,
)
from volumential.fmm.pde_conforming.kernels._schedules import (
    pde_box_disp_mass_schedule,
    pde_compressed_list1_add_disp_schedule,
    pde_dense_gemm_gpu_schedule,
    pde_direct_add_l2p_schedule,
    pde_extract_modes_box_scale_schedule,
    pde_extract_modes_schedule,
    pde_gather_scale_slice_schedule,
    pde_octant_butterfly_scatter_schedule,
    pde_parity_block_gemm_box_scale_gpu_schedule,
    pde_parity_block_gemm_gpu_schedule,
    pde_parity_matvec_box_scale_schedule,
    pde_parity_matvec_out_scale_schedule,
    pde_parity_matvec_schedule,
    pde_verify_canonical_weights_schedule,
    pde_zero_2d_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

    from volumential.fmm.pde_conforming.basis import (
        _OctantButterflyMeta,
        _ParitySparseMatrixDev,
    )


def run_extract_modes(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array,
    mode_idx_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array,
    *,
    box_scale_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_extract_modes`` (or ``pde_extract_modes_box_scale``) on *queue*.
    """
    sched_fn = (
        pde_extract_modes_box_scale_schedule
        if box_scale_dev is not None
        else pde_extract_modes_schedule
    )
    sched = specialize_schedule(
        select_2d_schedule(
            sched_fn, queue, transform, int(out_dev.shape[1]), int(out_dev.shape[0])
        ),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    extra = {"box_scale": box_scale_dev} if box_scale_dev is not None else {}
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("mode_idx",),
        auto_events=True,
        n_q=int(x_dev.shape[1]),
        n_modes=int(out_dev.shape[1]),
        x=x_dev,
        mode_idx=mode_idx_dev,
        out=out_dev,
        **extra,
    )


def run_verify_canonical_weights(
    queue: cl.CommandQueue,
    src_w_dev: pyopencl.array.Array,
    src_f_dev: pyopencl.array.Array,
    box_gidx_dev: pyopencl.array.Array,
    inv_w_unit_dev: pyopencl.array.Array,
    inv_box_vol_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[float, float]:
    """Return ``(diff_max, ref_max)`` verifying ``src_w == src_f * w`` with O(1) temp
    memory.
    """
    _, cla = _require_pyopencl()
    n_act, n_q_val = int(box_gidx_dev.shape[0]), int(box_gidx_dev.shape[1])
    if n_act == 0 or n_q_val == 0:
        return 0.0, 0.0
    val_dt = np.dtype(src_f_dev.dtype)
    is_complex = val_dt.kind == "c"
    kind, wg = resolve_transform_kind(queue, transform)
    if kind == "cpu":
        n_slots_val = next(s for s in (64, 16, 4, 1) if s <= n_act)
        n_lanes_val = 1
        sched = specialize_schedule(
            pde_verify_canonical_weights_schedule(
                "cpu", n_slots=n_slots_val, is_complex=is_complex
            ),
            ("T_val", val_dt),
        )
    else:
        max_wg_pow2 = 1 << (max(_dev_max_wg_l0(queue), 1).bit_length() - 1)
        lane_cap = min(max(wg, 32), max_wg_pow2, 64, n_q_val)
        n_slots_val = next(s for s in (256, 64, 16, 4, 1) if s <= n_act)
        n_lanes_val = next(ls for ls in (64, 32, 16, 4, 1) if ls <= lane_cap)
        sched = specialize_schedule(
            pde_verify_canonical_weights_schedule(
                "gpu", n_lanes_val, n_slots=n_slots_val, is_complex=is_complex
            ),
            ("T_val", val_dt),
        )

    b_windows = [(0, n_act // n_slots_val)] + (
        [(n_act - n_slots_val, 1)] if n_act % n_slots_val else []
    )
    t_windows = [(0, n_q_val // n_lanes_val)] + (
        [(n_q_val - n_lanes_val, 1)] if n_q_val % n_lanes_val else []
    )
    slot_diff = cla.empty(
        queue, (n_slots_val, n_lanes_val), dtype=np.float64, allocator=allocator
    )
    slot_ref = cla.empty(
        queue, (n_slots_val, n_lanes_val), dtype=np.float64, allocator=allocator
    )
    diff_max = ref_max = 0.0
    cur_wait = wait_for
    for b_off_val, n_b_it in b_windows:
        for t_off_val, n_t_it in t_windows:
            evt = sched.launch(
                queue,
                wait_for=cur_wait,
                checking_once=("box_gidx",),
                auto_events=True,
                n_q=n_q_val,
                n_b_iters=n_b_it,
                n_t_iters=n_t_it,
                b_off=b_off_val,
                t_off=t_off_val,
                src_w=src_w_dev,
                src_f=src_f_dev,
                box_gidx=box_gidx_dev,
                inv_w_unit=inv_w_unit_dev,
                inv_box_vol=inv_box_vol_dev,
                slot_diff=slot_diff,
                slot_ref=slot_ref,
            )
            evt.wait()
            diff_max = max(diff_max, float(np.max(slot_diff.get(queue=queue))))
            ref_max = max(ref_max, float(np.max(slot_ref.get(queue=queue))))
            cur_wait = None
    del slot_diff, slot_ref
    return diff_max, ref_max


def run_box_disp_mass(
    queue: cl.CommandQueue,
    src_act_dev: pyopencl.array.Array,
    disp_w_src_dev: pyopencl.array.Array,
    box_scale_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_box_disp_mass`` on *queue*."""
    sched = specialize_schedule(
        select_1d_schedule(pde_box_disp_mass_schedule, queue, transform),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        auto_events=True,
        n_src=int(src_act_dev.shape[1]),
        src_act=src_act_dev,
        disp_w_src=disp_w_src_dev,
        box_scale=box_scale_dev,
        out=out_dev,
    )


def run_parity_matvec(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array,
    pmat: _ParitySparseMatrixDev,
    out_dev: pyopencl.array.Array,
    *,
    src_idx_dev: pyopencl.array.Array,
    dst_idx_dev: pyopencl.array.Array,
    box_scale_dev: pyopencl.array.Array | None = None,
    out_scale_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch the appropriate parity-blocked CSR matvec (or GPU block-GEMM) on
    *queue*.
    """
    if box_scale_dev is not None and out_scale_dev is not None:
        raise ValueError("box_scale_dev and out_scale_dev cannot both be set")
    if box_scale_dev is not None and accumulate:
        raise ValueError("box_scale_dev with accumulate=True is not supported")

    n_out_val = int(pmat.n_out)
    n_boxes_val = int(src_idx_dev.size)
    val_dt, out_dt = np.dtype(x_dev.dtype), np.dtype(out_dev.dtype)

    kind, _ = resolve_transform_kind(queue, transform)
    if (
        kind == "gpu"
        and n_boxes_val > 0
        and n_out_val > 0
        and out_scale_dev is None
        and pmat.block_mat_t_dev is not None
        and pmat.block_col_idx_dev is not None
        and pmat.n_par_blocks > 0
        and pmat.n_block_rows >= 4
        and out_dev.flags.c_contiguous
        and src_idx_dev.flags.c_contiguous
        and dst_idx_dev.flags.c_contiguous
        and (box_scale_dev is None or box_scale_dev.flags.c_contiguous)
    ):
        max_wg = int(getattr(queue.device, "max_work_group_size", 64))
        max_l0 = _dev_max_wg_l0(queue)
        if val_dt == np.dtype(np.float32) and max_wg >= 512:
            pref_tb = 16
        elif val_dt.itemsize <= 8:
            pref_tb = 8
        else:
            pref_tb = 4
        tb = (
            pref_tb
            if n_boxes_val >= pref_tb
            else (
                8
                if (pref_tb >= 8 and n_boxes_val >= 8)
                else (4 if n_boxes_val >= 4 else 0)
            )
        )
        wg_r = min(
            max_wg, max_l0, 64, max(16, next_pow2_at_least(int(pmat.n_block_rows)))
        )
        if tb > 0 and wg_r >= 16 and (wg_r & (wg_r - 1)) == 0:
            n_g_val = n_boxes_val // tb
            n_full = n_g_val * tb
            out_3d = out_dev.reshape(
                int(out_dev.shape[0]), pmat.n_par_blocks, pmat.n_block_rows
            )
            src_g = (
                src_idx_dev if n_full == n_boxes_val else src_idx_dev[:n_full]
            ).reshape(n_g_val, tb)
            dst_g = (
                dst_idx_dev if n_full == n_boxes_val else dst_idx_dev[:n_full]
            ).reshape(n_g_val, tb)
            if box_scale_dev is not None:
                bs_g = (
                    box_scale_dev
                    if n_full == n_boxes_val
                    else box_scale_dev[:n_full]
                ).reshape(n_g_val, tb)
                sched = specialize_schedule(
                    pde_parity_block_gemm_box_scale_gpu_schedule(tb, wg_r),
                    ("T_val", val_dt),
                    ("T_out", out_dt),
                )
                extra_blk: dict[str, Any] = {"box_scale": bs_g}
            else:
                sched = specialize_schedule(
                    pde_parity_block_gemm_gpu_schedule(tb, wg_r),
                    ("T_val", val_dt),
                    ("T_out", out_dt),
                    ("accumulate", bool(accumulate)),
                )
                extra_blk = {}
            evt = sched.launch(
                queue,
                wait_for=wait_for,
                checking_once=("col_idx", "src_idx", "dst_idx"),
                auto_events=True,
                n_in=int(x_dev.shape[1]),
                n_par=int(pmat.n_par_blocks),
                n_oct=int(pmat.n_block_rows),
                x=x_dev,
                mat_T=pmat.block_mat_t_dev,
                col_idx=pmat.block_col_idx_dev,
                src_idx=src_g,
                dst_idx=dst_g,
                out=out_3d,
                **extra_blk,
            )
            if n_full == n_boxes_val:
                out_dev.add_event(evt)
                return evt
            wait_for = [evt]
            src_idx_dev, dst_idx_dev = src_idx_dev[n_full:], dst_idx_dev[n_full:]
            if box_scale_dev is not None:
                box_scale_dev = box_scale_dev[n_full:]
            n_boxes_val = int(src_idx_dev.size)

    rows_pair = getattr(pmat, "_cached_csr_rows", None)
    if rows_pair is None:
        rows_pair = (
            Rows(pmat.mat_vals_dev, offsets=pmat.row_starts_dev),
            Rows(pmat.col_idx_dev, offsets=pmat.row_starts_dev),
        )
        object.__setattr__(pmat, "_cached_csr_rows", rows_pair)
    mat_vals, col_idx = rows_pair
    spec_args: list[tuple[str, Any]] = [("T_val", val_dt), ("T_out", out_dt)]
    extra_kw: dict[str, Any] = {}
    if box_scale_dev is not None:
        sched_fn = pde_parity_matvec_box_scale_schedule
        extra_kw["box_scale"] = box_scale_dev
    elif out_scale_dev is not None:
        sched_fn = pde_parity_matvec_out_scale_schedule
        spec_args.append(("accumulate", bool(accumulate)))
        extra_kw["out_scale"] = out_scale_dev
    else:
        sched_fn = pde_parity_matvec_schedule
        spec_args.append(("accumulate", bool(accumulate)))

    sched = specialize_schedule(
        select_2d_schedule(sched_fn, queue, transform, n_out_val, n_boxes_val),
        *spec_args,
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("mat_vals", "col_idx", "src_idx", "dst_idx"),
        auto_events=True,
        n_in=int(x_dev.shape[1]),
        n_out=n_out_val,
        x=x_dev,
        mat_vals=mat_vals,
        col_idx=col_idx,
        src_idx=src_idx_dev,
        dst_idx=dst_idx_dev,
        out=out_dev,
        **extra_kw,
    )


def run_octant_butterfly_scatter(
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
    """Launch ``pde_octant_butterfly_scatter`` on *queue*."""
    n_boxes_val = int(y_oct_dev.shape[0])
    val_dt, out_dt = np.dtype(y_oct_dev.dtype), np.dtype(pot_dev.dtype)
    par_signs_dev = oct_meta.node_par_signs_dev
    if np.dtype(par_signs_dev.dtype) != val_dt:
        par_signs_dev = par_signs_dev.with_queue(queue).astype(val_dt, queue=queue)
    sched = specialize_schedule(
        select_2d_schedule(
            pde_octant_butterfly_scatter_schedule,
            queue,
            transform,
            int(oct_meta.n_q),
            n_boxes_val,
        ),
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
        y_oct=y_oct_dev.reshape(n_boxes_val, oct_meta.n_par, oct_meta.n_oct),
        node_oct_idx=oct_meta.node_oct_idx_dev,
        node_par_signs=par_signs_dev,
        tgt_gidx=tgt_gidx_dev,
        pot=pot_dev,
    )


def _zero_device_buffer(
    queue: cl.CommandQueue,
    arr: pyopencl.array.Array,
    wait_for: Sequence[cl.Event] | None,
    *,
    transform: str = "auto",
) -> cl.Event:
    """Zero a contiguous or 2D strided device buffer on *queue*."""
    cl, _ = _require_pyopencl()
    deps = collect_events(wait_for, arr) or None
    if arr.flags.c_contiguous:
        evt = cl.enqueue_fill_buffer(
            queue,
            arr.base_data,
            np.uint8(0),
            int(getattr(arr, "offset", 0)),
            int(arr.nbytes),
            wait_for=deps,
        )
        arr.add_event(evt)
        return evt
    sched = specialize_schedule(
        select_2d_schedule(
            pde_zero_2d_schedule,
            queue,
            transform,
            int(arr.shape[1]),
            int(arr.shape[0]),
        ),
        ("T_val", np.dtype(arr.dtype)),
    )
    return sched.launch(
        queue, wait_for=deps, auto_events=True, n_tgt=int(arr.shape[1]), out=arr
    )


def _maybe_add_disp_mass(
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
    """Add optional 2D Laplace rank-1 displacement mass into ``u_H[:, 0]``."""
    u_H_dev.add_event(evt)
    if box_disp_mass_dev is None or n_pairs <= 0:
        return evt
    assert csr_starts_dev is not None and pair_sbox_dev is not None
    disp_sched = specialize_schedule(
        select_1d_schedule(pde_compressed_list1_add_disp_schedule, queue, transform),
        ("T_val", np.dtype(u_H_dev.dtype)),
    )
    evt = disp_sched.launch(
        queue,
        wait_for=[evt],
        checking_once=("pair_sbox",),
        auto_events=True,
        pair_sbox=Rows(pair_sbox_dev[:n_pairs], offsets=csr_starts_dev),
        box_disp_mass=box_disp_mass_dev,
        u_H_col0=u_H_dev[:n_tboxes_val, 0],
    )
    u_H_dev.add_event(evt)
    return evt


def run_dense_gemm_gpu(
    queue: cl.CommandQueue,
    a_pad_dev: pyopencl.array.Array,
    b_pad_dev: pyopencl.array.Array,
    c_pad_dev: pyopencl.array.Array,
    gemm_params: tuple[int, int, int, int, int],
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_dense_gemm_gpu`` on padded device buffers ``c_pad = a_pad @
    b_pad``.
    """
    rm, wm, rn, wn, bk = gemm_params
    bm, bn = rm * wm, rn * wn
    m_pad, k_pad, n_pad = (
        int(a_pad_dev.shape[0]),
        int(a_pad_dev.shape[1]),
        int(b_pad_dev.shape[1]),
    )
    if (
        m_pad % bm
        or k_pad % bk
        or n_pad % bn
        or int(b_pad_dev.shape[0]) != k_pad
        or c_pad_dev.shape != (m_pad, n_pad)
    ):
        raise ValueError(
            "run_dense_gemm_gpu requires dimensions aligned to (bm, bk, bn)"
        )
    sched = pde_dense_gemm_gpu_schedule(
        rm, wm, rn, wn, bk, val_dtype=np.dtype(c_pad_dev.dtype)
    )
    evt = sched.launch(
        queue,
        wait_for=wait_for,
        auto_events=True,
        n_k_pad=k_pad,
        n_n_pad=n_pad,
        n_gm=m_pad // bm,
        n_gn=n_pad // bn,
        n_gk=k_pad // bk,
        a=a_pad_dev,
        b=b_pad_dev,
        c=c_pad_dev,
    )
    c_pad_dev.add_event(evt)
    return evt


def run_direct_add_l2p(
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
    """Launch ``pde_direct_add_l2p`` on *queue* using zero-copy strided views."""
    sched = specialize_schedule(
        select_2d_schedule(
            pde_direct_add_l2p_schedule,
            queue,
            transform,
            int(n_copy),
            int(tgt_pos_dev.size),
        ),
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
        local_exps=local_exps_dev[:, :n_copy],
        tgt_pos=tgt_pos_dev,
        loc_idx=loc_idx_dev,
        h_scale=h_scale_dev,
        u_H=u_H_dev[:, :n_copy],
    )
    u_H_dev.add_event(evt)
    return evt


def run_gather_scale_slice(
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
    """Launch ``pde_gather_scale_slice`` on *queue* using a zero-copy strided view.
    """
    sched = specialize_schedule(
        select_2d_schedule(
            pde_gather_scale_slice_schedule,
            queue,
            transform,
            int(n_slice),
            int(loc_idx_dev.size),
        ),
        ("T_in", np.dtype(local_exps_dev.dtype)),
        ("T_scale", np.dtype(slice_scale_dev.dtype)),
        ("T_out", np.dtype(slice_out_dev.dtype)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("loc_idx",),
        auto_events=True,
        n_slice=int(n_slice),
        local_exps=local_exps_dev[:, slice_offset : slice_offset + n_slice],
        loc_idx=loc_idx_dev,
        slice_scale=slice_scale_dev,
        slice_out=slice_out_dev,
    )
