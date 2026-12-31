# SPDX-License-Identifier: MIT
# ruff: noqa: N803
"""Unified single-RHS and multi-RHS leaf OpenCL launch wrappers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows, Schedule

from volumential._runtime.device import collect_events, resolve_transform_kind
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
    pde_box_disp_mass_batch_schedule,
    pde_box_disp_mass_schedule,
    pde_compressed_list1_add_disp_batch_schedule,
    pde_compressed_list1_add_disp_schedule,
    pde_dense_gemm_gpu_schedule,
    pde_direct_add_l2p_batch_schedule,
    pde_direct_add_l2p_schedule,
    pde_extract_modes_batch_box_scale_schedule,
    pde_extract_modes_box_scale_schedule,
    pde_extract_modes_schedule,
    pde_gather_scale_slice_batch_schedule,
    pde_gather_scale_slice_schedule,
    pde_octant_butterfly_scatter_batch_schedule,
    pde_octant_butterfly_scatter_schedule,
    pde_parity_block_gemm_box_scale_gpu_schedule,
    pde_parity_block_gemm_gpu_schedule,
    pde_parity_matvec_box_scale_schedule,
    pde_parity_matvec_out_scale_schedule,
    pde_parity_matvec_schedule,
    pde_unpack_fp16_col_scaled_schedule,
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


def _batch_kind_wg(queue: cl.CommandQueue, transform: str) -> tuple[str, int]:
    """Return ``(kind, wg_use)`` for batched OpenCL leaf schedules."""
    kind, wg = resolve_transform_kind(queue, transform)
    return kind, (min(64, max(1, int(wg))) if kind == "gpu" else 1)


def _choose_pde_batch_tile_k(
    n_rhs_val: int, kind: str, val_dt: np.dtype[Any]
) -> int:
    """Select register-blocking ``tile_k`` for batched PDE-conforming GEMMs."""
    if n_rhs_val >= 8 and val_dt.itemsize < 16:
        return 8
    return 4 if n_rhs_val >= 4 else (2 if n_rhs_val >= 2 else 1)


def _launch_pde_tiled_k(
    queue: cl.CommandQueue, n_rhs_val: int, tile_k_main: int,
    sched_factory: Callable[[int], Schedule], wait_for: Sequence[cl.Event] | None,
    check_once: tuple[str, ...], kwargs: dict[str, Any],
) -> cl.Event:
    """Launch a ``tile_k``-blocked batched PDE kernel with exact tail."""
    n_main, rem = divmod(n_rhs_val, tile_k_main)
    cur_wait, evt = wait_for, None
    if n_main > 0:
        evt = sched_factory(tile_k_main).launch(
            queue, wait_for=cur_wait, checking_once=check_once,
            auto_events=(rem == 0), n_kg=n_main, k_offset=0, **kwargs,
        )
        cur_wait = [evt]
    if rem > 0:
        evt = sched_factory(1).launch(
            queue, wait_for=cur_wait, checking_once=check_once,
            auto_events=True, n_kg=rem, k_offset=n_main * tile_k_main, **kwargs,
        )
    assert evt is not None
    return evt


class _FP16OrbitUnpacker:
    """Lazy device-side binary16 column-scaled table unpacker with 1-entry cache."""

    def __init__(
        self, queue: cl.CommandQueue, n_src: int, n_tgt: int,
        transform: str, allocator: Any, t_orbs_dev: Any,
        fp16_bits_dev: Any, fp16_scales_dev: Any,
    ) -> None:
        """Store references to resident FP32/FP64 and binary16 orbit dicts."""
        self._queue, self._n_src, self._n_tgt = queue, int(n_src), int(n_tgt)
        self._transform, self._allocator = transform, allocator
        self._t_orbs, self._bits, self._scales = (
            t_orbs_dev, fp16_bits_dev, fp16_scales_dev
        )
        self.buf: pyopencl.array.Array | None = None
        self._sched: Any = None
        self._last_id: int | None = None

    def get(
        self, oid: int, cur_evt: cl.Event
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Return dense device table for *oid*, unpacking binary16 if needed."""
        if self._t_orbs is not None and oid in self._t_orbs:
            return self._t_orbs[oid], cur_evt
        _, cla = _require_pyopencl()
        assert self._bits is not None and self._scales is not None
        if self.buf is None:
            self.buf = cla.empty(
                self._queue, (self._n_src, self._n_tgt),
                dtype=np.float32, allocator=self._allocator,
            )
            self._sched = select_2d_schedule(
                pde_unpack_fp16_col_scaled_schedule,
                self._queue, self._transform, self._n_tgt, self._n_src,
            )
        if self._last_id != oid:
            assert self._sched is not None
            cur_evt = self._sched.launch(
                self._queue, wait_for=[cur_evt], auto_events=True,
                in_bits=self._bits[oid], col_scales=self._scales[oid], out=self.buf,
            )
            self._last_id = oid
        assert self.buf is not None
        return self.buf, cur_evt

    def release(self, evt: cl.Event) -> None:
        """Attach *evt* to temporary unpack buffer and release it."""
        if self.buf is not None:
            self.buf.add_event(evt)
            self.buf = None


def run_extract_modes(
    queue: cl.CommandQueue, x_dev: pyopencl.array.Array,
    mode_idx_dev: pyopencl.array.Array, out_dev: pyopencl.array.Array, *,
    box_scale_dev: pyopencl.array.Array | None = None,
    transform: str = "auto", wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_extract_modes`` (or ``pde_extract_modes_box_scale``)."""
    fn = (
        pde_extract_modes_box_scale_schedule
        if box_scale_dev is not None else pde_extract_modes_schedule
    )
    sched = specialize_schedule(
        select_2d_schedule(
            fn, queue, transform, int(out_dev.shape[1]), int(out_dev.shape[0])
        ),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    extra = {"box_scale": box_scale_dev} if box_scale_dev is not None else {}
    return sched.launch(
        queue, wait_for=wait_for, checking_once=("mode_idx",), auto_events=True,
        n_q=int(x_dev.shape[1]), n_modes=int(out_dev.shape[1]),
        x=x_dev, mode_idx=mode_idx_dev, out=out_dev, **extra,
    )


def run_extract_modes_batch(
    queue: cl.CommandQueue, x_dev: pyopencl.array.Array,
    mode_idx_dev: pyopencl.array.Array, out_dev: pyopencl.array.Array, *,
    box_scale_dev: pyopencl.array.Array | None = None,
    transform: str = "auto", wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Extract Chebyshev modes for ``(n_boxes, K, n_q)`` tensors on *queue*."""
    n_b, n_k, n_q_v = map(int, x_dev.shape)
    n_m = int(out_dev.shape[2])
    if box_scale_dev is None:
        return run_extract_modes(
            queue, x_dev.reshape(n_b * n_k, n_q_v), mode_idx_dev,
            out_dev.reshape(n_b * n_k, n_m), box_scale_dev=None,
            transform=transform, wait_for=wait_for,
        )
    sched = specialize_schedule(
        pde_extract_modes_batch_box_scale_schedule(
            *_batch_kind_wg(queue, transform)
        ),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    evt = sched.launch(
        queue, wait_for=wait_for, checking_once=("mode_idx",), auto_events=True,
        n_q=n_q_v, n_modes=n_m, x=x_dev.transpose((1, 0, 2)),
        mode_idx=mode_idx_dev, box_scale=box_scale_dev,
        out=out_dev.transpose((1, 0, 2)),
    )
    out_dev.add_event(evt)
    return evt


def run_verify_canonical_weights(
    queue: cl.CommandQueue, src_w_dev: pyopencl.array.Array,
    src_f_dev: pyopencl.array.Array, box_gidx_dev: pyopencl.array.Array,
    inv_w_unit_dev: pyopencl.array.Array, inv_box_vol_dev: pyopencl.array.Array, *,
    transform: str = "auto", allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[float, float]:
    """Return ``(diff_max, ref_max)`` verifying ``src_w == src_f * w``."""
    _, cla = _require_pyopencl()
    n_act, n_q_v = int(box_gidx_dev.shape[0]), int(box_gidx_dev.shape[1])
    if n_act == 0 or n_q_v == 0:
        return 0.0, 0.0
    val_dt = np.dtype(src_f_dev.dtype)
    kind, wg = resolve_transform_kind(queue, transform)
    if kind == "cpu":
        n_sl, n_ln = next(s for s in (64, 16, 4, 1) if s <= n_act), 1
        base = pde_verify_canonical_weights_schedule(
            "cpu", n_slots=n_sl, is_complex=(val_dt.kind == "c")
        )
    else:
        max_p2 = 1 << (max(_dev_max_wg_l0(queue), 1).bit_length() - 1)
        cap = min(max(wg, 32), max_p2, 64, n_q_v)
        n_sl = next(s for s in (256, 64, 16, 4, 1) if s <= n_act)
        n_ln = next(ls for ls in (64, 32, 16, 4, 1) if ls <= cap)
        base = pde_verify_canonical_weights_schedule(
            "gpu", n_ln, n_slots=n_sl, is_complex=(val_dt.kind == "c")
        )
    sched = specialize_schedule(base, ("T_val", val_dt))
    b_win = [(0, n_act // n_sl)] + ([(n_act - n_sl, 1)] if n_act % n_sl else [])
    t_win = [(0, n_q_v // n_ln)] + ([(n_q_v - n_ln, 1)] if n_q_v % n_ln else [])
    slot_diff = cla.empty(queue, (n_sl, n_ln), dtype=np.float64, allocator=allocator)
    slot_ref = cla.empty(queue, (n_sl, n_ln), dtype=np.float64, allocator=allocator)
    diff_max = ref_max = 0.0
    cur_wait = wait_for
    for b_off, nb_it in b_win:
        for t_off, nt_it in t_win:
            sched.launch(
                queue, wait_for=cur_wait, checking_once=("box_gidx",),
                auto_events=True, n_q=n_q_v, n_b_iters=nb_it, n_t_iters=nt_it,
                b_off=b_off, t_off=t_off, src_w=src_w_dev, src_f=src_f_dev,
                box_gidx=box_gidx_dev, inv_w_unit=inv_w_unit_dev,
                inv_box_vol=inv_box_vol_dev, slot_diff=slot_diff, slot_ref=slot_ref,
            ).wait()
            diff_max = max(diff_max, float(np.max(slot_diff.get(queue=queue))))
            ref_max = max(ref_max, float(np.max(slot_ref.get(queue=queue))))
            cur_wait = None
    del slot_diff, slot_ref
    return diff_max, ref_max


def _run_box_disp_mass_impl(
    queue: cl.CommandQueue, src_act_dev: pyopencl.array.Array,
    disp_w_src_dev: pyopencl.array.Array, box_scale_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array, *, transform: str,
    wait_for: Sequence[cl.Event] | None, batched: bool,
) -> cl.Event:
    """Shared launcher for single-RHS and batched ``pde_box_disp_mass``."""
    base = (
        pde_box_disp_mass_batch_schedule(*_batch_kind_wg(queue, transform))
        if batched
        else select_1d_schedule(pde_box_disp_mass_schedule, queue, transform)
    )
    sched = specialize_schedule(base, ("T_val", np.dtype(out_dev.dtype)))
    evt = sched.launch(
        queue, wait_for=wait_for, auto_events=True,
        n_src=int(src_act_dev.shape[2 if batched else 1]),
        src_act=src_act_dev.transpose((1, 0, 2)) if batched else src_act_dev,
        disp_w_src=disp_w_src_dev, box_scale=box_scale_dev,
        out=out_dev.transpose((1, 0)) if batched else out_dev,
    )
    if batched:
        out_dev.add_event(evt)
    return evt


def run_box_disp_mass(
    queue: cl.CommandQueue, src_act_dev: pyopencl.array.Array,
    disp_w_src_dev: pyopencl.array.Array, box_scale_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array, *, transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_box_disp_mass`` on *queue*."""
    return _run_box_disp_mass_impl(
        queue, src_act_dev, disp_w_src_dev, box_scale_dev, out_dev,
        transform=transform, wait_for=wait_for, batched=False,
    )


def run_box_disp_mass_batch(
    queue: cl.CommandQueue, src_act_dev: pyopencl.array.Array,
    disp_w_src_dev: pyopencl.array.Array, box_scale_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array, *, transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_box_disp_mass_batch`` on *queue*."""
    return _run_box_disp_mass_impl(
        queue, src_act_dev, disp_w_src_dev, box_scale_dev, out_dev,
        transform=transform, wait_for=wait_for, batched=True,
    )


def run_parity_matvec(
    queue: cl.CommandQueue, x_dev: pyopencl.array.Array,
    pmat: _ParitySparseMatrixDev, out_dev: pyopencl.array.Array, *,
    src_idx_dev: pyopencl.array.Array, dst_idx_dev: pyopencl.array.Array,
    box_scale_dev: pyopencl.array.Array | None = None,
    out_scale_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False, transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch parity-blocked CSR matvec (or GPU block-GEMM) on *queue*."""
    if box_scale_dev is not None and out_scale_dev is not None:
        raise ValueError("box_scale_dev and out_scale_dev cannot both be set")
    if box_scale_dev is not None and accumulate:
        raise ValueError("box_scale_dev with accumulate=True is not supported")
    n_out_v, n_b = int(pmat.n_out), int(src_idx_dev.size)
    val_dt, out_dt = np.dtype(x_dev.dtype), np.dtype(out_dev.dtype)
    kind, _ = resolve_transform_kind(queue, transform)
    if (
        kind == "gpu" and n_b > 0 and n_out_v > 0 and out_scale_dev is None
        and pmat.block_mat_t_dev is not None and pmat.block_col_idx_dev is not None
        and pmat.n_par_blocks > 0 and pmat.n_block_rows >= 4
        and out_dev.flags.c_contiguous and src_idx_dev.flags.c_contiguous
        and dst_idx_dev.flags.c_contiguous
        and (box_scale_dev is None or box_scale_dev.flags.c_contiguous)
    ):
        max_wg = int(getattr(queue.device, "max_work_group_size", 64))
        pref = 16 if (val_dt == np.dtype(np.float32) and max_wg >= 512) else (
            8 if val_dt.itemsize <= 8 else 4
        )
        tb = pref if n_b >= pref else (
            8 if (pref >= 8 and n_b >= 8) else (4 if n_b >= 4 else 0)
        )
        wg_r = min(
            max_wg, _dev_max_wg_l0(queue), 64,
            max(16, next_pow2_at_least(int(pmat.n_block_rows))),
        )
        if tb > 0 and wg_r >= 16 and (wg_r & (wg_r - 1)) == 0:
            n_g = n_b // tb
            n_full = n_g * tb
            src_g = (
                src_idx_dev if n_full == n_b else src_idx_dev[:n_full]
            ).reshape(n_g, tb)
            dst_g = (
                dst_idx_dev if n_full == n_b else dst_idx_dev[:n_full]
            ).reshape(n_g, tb)
            if box_scale_dev is not None:
                bs_g = (
                    box_scale_dev if n_full == n_b else box_scale_dev[:n_full]
                ).reshape(n_g, tb)
                sched = specialize_schedule(
                    pde_parity_block_gemm_box_scale_gpu_schedule(tb, wg_r),
                    ("T_val", val_dt), ("T_out", out_dt),
                )
                extra_blk: dict[str, Any] = {"box_scale": bs_g}
            else:
                sched = specialize_schedule(
                    pde_parity_block_gemm_gpu_schedule(tb, wg_r),
                    ("T_val", val_dt), ("T_out", out_dt),
                    ("accumulate", bool(accumulate)),
                )
                extra_blk = {}
            out_3d = out_dev.reshape(
                int(out_dev.shape[0]), pmat.n_par_blocks, pmat.n_block_rows
            )
            evt = sched.launch(
                queue, wait_for=wait_for,
                checking_once=("col_idx", "src_idx", "dst_idx"),
                auto_events=True, n_in=int(x_dev.shape[1]),
                n_par=int(pmat.n_par_blocks), n_oct=int(pmat.n_block_rows),
                x=x_dev, mat_T=pmat.block_mat_t_dev,
                col_idx=pmat.block_col_idx_dev, src_idx=src_g, dst_idx=dst_g,
                out=out_3d, **extra_blk,
            )
            if n_full == n_b:
                out_dev.add_event(evt)
                return evt
            wait_for = [evt]
            src_idx_dev, dst_idx_dev = src_idx_dev[n_full:], dst_idx_dev[n_full:]
            if box_scale_dev is not None:
                box_scale_dev = box_scale_dev[n_full:]
            n_b = int(src_idx_dev.size)

    rows_pair = getattr(pmat, "_cached_csr_rows", None)
    if rows_pair is None:
        rows_pair = (
            Rows(pmat.mat_vals_dev, offsets=pmat.row_starts_dev),
            Rows(pmat.col_idx_dev, offsets=pmat.row_starts_dev),
        )
        object.__setattr__(pmat, "_cached_csr_rows", rows_pair)
    spec_args: list[tuple[str, Any]] = [("T_val", val_dt), ("T_out", out_dt)]
    extra_kw: dict[str, Any] = {}
    if box_scale_dev is not None:
        sfn = pde_parity_matvec_box_scale_schedule
        extra_kw["box_scale"] = box_scale_dev
    else:
        spec_args.append(("accumulate", bool(accumulate)))
        if out_scale_dev is not None:
            sfn = pde_parity_matvec_out_scale_schedule
            extra_kw["out_scale"] = out_scale_dev
        else:
            sfn = pde_parity_matvec_schedule
    sched = specialize_schedule(
        select_2d_schedule(sfn, queue, transform, n_out_v, n_b), *spec_args
    )
    return sched.launch(
        queue, wait_for=wait_for,
        checking_once=("mat_vals", "col_idx", "src_idx", "dst_idx"),
        auto_events=True, n_in=int(x_dev.shape[1]), n_out=n_out_v, x=x_dev,
        mat_vals=rows_pair[0], col_idx=rows_pair[1], src_idx=src_idx_dev,
        dst_idx=dst_idx_dev, out=out_dev, **extra_kw,
    )


def _run_butterfly_impl(
    queue: cl.CommandQueue, y_oct_dev: pyopencl.array.Array,
    oct_meta: _OctantButterflyMeta, tgt_gidx_dev: pyopencl.array.Array,
    pot_dev: pyopencl.array.Array, *, accumulate: bool, transform: str,
    wait_for: Sequence[cl.Event] | None, batched: bool,
) -> cl.Event:
    """Shared launcher for single-RHS and batched butterfly scatter."""
    n_b = int(y_oct_dev.shape[0])
    val_dt, out_dt = np.dtype(y_oct_dev.dtype), np.dtype(pot_dev.dtype)
    par_signs = oct_meta.node_par_signs_dev
    if np.dtype(par_signs.dtype) != val_dt:
        par_signs = par_signs.with_queue(queue).astype(val_dt, queue=queue)
    base = (
        pde_octant_butterfly_scatter_batch_schedule(
            *_batch_kind_wg(queue, transform)
        )
        if batched
        else select_2d_schedule(
            pde_octant_butterfly_scatter_schedule,
            queue, transform, int(oct_meta.n_q), n_b,
        )
    )
    sched = specialize_schedule(
        base, ("T_val", val_dt), ("T_out", out_dt), ("accumulate", bool(accumulate))
    )
    extra: dict[str, Any] = {}
    if batched:
        n_k = int(y_oct_dev.shape[1])
        y_view = y_oct_dev.reshape(n_b, n_k, oct_meta.n_par, oct_meta.n_oct)
        extra.update(n_pts=int(pot_dev.shape[1]), n_rhs=n_k)
    else:
        y_view = y_oct_dev.reshape(n_b, oct_meta.n_par, oct_meta.n_oct)
    return sched.launch(
        queue, wait_for=wait_for, checking_once=("node_oct_idx", "tgt_gidx"),
        auto_events=True, n_q=int(oct_meta.n_q), n_par=int(oct_meta.n_par),
        n_oct=int(oct_meta.n_oct), y_oct=y_view,
        node_oct_idx=oct_meta.node_oct_idx_dev, node_par_signs=par_signs,
        tgt_gidx=tgt_gidx_dev, pot=pot_dev, **extra,
    )


def run_octant_butterfly_scatter(
    queue: cl.CommandQueue, y_oct_dev: pyopencl.array.Array,
    oct_meta: _OctantButterflyMeta, tgt_gidx_dev: pyopencl.array.Array,
    pot_dev: pyopencl.array.Array, *, accumulate: bool,
    transform: str = "auto", wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_octant_butterfly_scatter`` on *queue*."""
    return _run_butterfly_impl(
        queue, y_oct_dev, oct_meta, tgt_gidx_dev, pot_dev,
        accumulate=accumulate, transform=transform, wait_for=wait_for, batched=False,
    )


def run_octant_butterfly_scatter_batch(
    queue: cl.CommandQueue, y_oct_dev: pyopencl.array.Array,
    oct_meta: _OctantButterflyMeta, tgt_gidx_dev: pyopencl.array.Array,
    pot_dev: pyopencl.array.Array, *, accumulate: bool,
    transform: str = "auto", wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_octant_butterfly_scatter_batch`` across ``K`` RHSs."""
    return _run_butterfly_impl(
        queue, y_oct_dev, oct_meta, tgt_gidx_dev, pot_dev,
        accumulate=accumulate, transform=transform, wait_for=wait_for, batched=True,
    )


def _zero_device_buffer(
    queue: cl.CommandQueue, arr: pyopencl.array.Array,
    wait_for: Sequence[cl.Event] | None, *, transform: str = "auto",
) -> cl.Event:
    """Zero a contiguous or 2D strided device buffer on *queue*."""
    cl, _ = _require_pyopencl()
    deps = collect_events(wait_for, arr) or None
    if arr.flags.c_contiguous:
        evt = cl.enqueue_fill_buffer(
            queue, arr.base_data, np.uint8(0),
            int(getattr(arr, "offset", 0)), int(arr.nbytes), wait_for=deps,
        )
        arr.add_event(evt)
        return evt
    sched = specialize_schedule(
        select_2d_schedule(
            pde_zero_2d_schedule, queue, transform,
            int(arr.shape[1]), int(arr.shape[0]),
        ),
        ("T_val", np.dtype(arr.dtype)),
    )
    return sched.launch(
        queue, wait_for=deps, auto_events=True, n_tgt=int(arr.shape[1]), out=arr
    )


def _maybe_add_disp_mass_impl(
    queue: cl.CommandQueue, u_H_dev: pyopencl.array.Array, n_tboxes_val: int,
    box_disp_mass_dev: pyopencl.array.Array | None,
    csr_starts_dev: pyopencl.array.Array | None,
    pair_sbox_dev: pyopencl.array.Array | None,
    n_pairs: int, transform: str, evt: cl.Event, *, batched: bool,
) -> cl.Event:
    """Add optional 2D Laplace rank-1 displacement mass (single-RHS or batched)."""
    u_H_dev.add_event(evt)
    if (
        box_disp_mass_dev is None or n_tboxes_val <= 0 or n_pairs <= 0
        or csr_starts_dev is None or pair_sbox_dev is None
    ):
        return evt
    base = (
        pde_compressed_list1_add_disp_batch_schedule(
            *_batch_kind_wg(queue, transform)
        )
        if batched
        else select_1d_schedule(
            pde_compressed_list1_add_disp_schedule, queue, transform
        )
    )
    sched = specialize_schedule(base, ("T_val", np.dtype(u_H_dev.dtype)))
    col0 = u_H_dev[:n_tboxes_val, :, 0] if batched else u_H_dev[:n_tboxes_val, 0]
    evt = sched.launch(
        queue, wait_for=[evt], checking_once=("pair_sbox",), auto_events=True,
        pair_sbox=Rows(pair_sbox_dev[:n_pairs], offsets=csr_starts_dev),
        box_disp_mass=box_disp_mass_dev, u_H_col0=col0,
    )
    u_H_dev.add_event(evt)
    return evt


def _maybe_add_disp_mass(
    queue: cl.CommandQueue, u_H_dev: pyopencl.array.Array, n_tboxes_val: int,
    box_disp_mass_dev: pyopencl.array.Array | None,
    csr_starts_dev: pyopencl.array.Array | None,
    pair_sbox_dev: pyopencl.array.Array | None,
    n_pairs: int, transform: str, evt: cl.Event,
) -> cl.Event:
    """Add optional 2D Laplace rank-1 displacement mass into ``u_H[:, 0]``."""
    return _maybe_add_disp_mass_impl(
        queue, u_H_dev, n_tboxes_val, box_disp_mass_dev,
        csr_starts_dev, pair_sbox_dev, n_pairs, transform, evt, batched=False,
    )


def _maybe_add_disp_mass_batch(
    queue: cl.CommandQueue, u_H_dev: pyopencl.array.Array, n_tboxes_val: int,
    box_disp_mass_dev: pyopencl.array.Array | None,
    csr_starts_dev: pyopencl.array.Array | None,
    pair_sbox_dev: pyopencl.array.Array | None,
    n_pairs: int, transform: str, evt: cl.Event,
) -> cl.Event:
    """Add optional 2D Laplace rank-1 displacement mass across all RHSs."""
    return _maybe_add_disp_mass_impl(
        queue, u_H_dev, n_tboxes_val, box_disp_mass_dev,
        csr_starts_dev, pair_sbox_dev, n_pairs, transform, evt, batched=True,
    )


def run_dense_gemm_gpu(
    queue: cl.CommandQueue, a_pad_dev: pyopencl.array.Array,
    b_pad_dev: pyopencl.array.Array, c_pad_dev: pyopencl.array.Array,
    gemm_params: tuple[int, int, int, int, int], *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_dense_gemm_gpu`` on padded buffers ``c_pad = a_pad @ b_pad``."""
    rm, wm, rn, wn, bk = gemm_params
    bm, bn = rm * wm, rn * wn
    m_p, k_p = int(a_pad_dev.shape[0]), int(a_pad_dev.shape[1])
    n_p = int(b_pad_dev.shape[1])
    if (
        m_p % bm or k_p % bk or n_p % bn
        or int(b_pad_dev.shape[0]) != k_p or c_pad_dev.shape != (m_p, n_p)
    ):
        raise ValueError("run_dense_gemm_gpu requires (bm, bk, bn)-aligned dims")
    evt = pde_dense_gemm_gpu_schedule(
        rm, wm, rn, wn, bk, val_dtype=np.dtype(c_pad_dev.dtype)
    ).launch(
        queue, wait_for=wait_for, auto_events=True, n_k_pad=k_p, n_n_pad=n_p,
        n_gm=m_p // bm, n_gn=n_p // bn, n_gk=k_p // bk,
        a=a_pad_dev, b=b_pad_dev, c=c_pad_dev,
    )
    c_pad_dev.add_event(evt)
    return evt


def _run_direct_add_l2p_impl(
    queue: cl.CommandQueue, local_exps_dev: pyopencl.array.Array,
    tgt_pos_dev: pyopencl.array.Array, loc_idx_dev: pyopencl.array.Array,
    h_scale_dev: pyopencl.array.Array, u_H_dev: pyopencl.array.Array, *,
    n_copy: int, transform: str, wait_for: Sequence[cl.Event] | None, batched: bool,
) -> cl.Event:
    """Shared launcher for single-RHS and batched ``pde_direct_add_l2p``."""
    base = (
        pde_direct_add_l2p_batch_schedule(*_batch_kind_wg(queue, transform))
        if batched
        else select_2d_schedule(
            pde_direct_add_l2p_schedule, queue, transform,
            int(n_copy), int(tgt_pos_dev.size),
        )
    )
    sched = specialize_schedule(
        base, ("T_in", np.dtype(local_exps_dev.dtype)),
        ("T_scale", np.dtype(h_scale_dev.dtype)), ("T_out", np.dtype(u_H_dev.dtype)),
    )
    loc_v = local_exps_dev[:, :, :n_copy] if batched else local_exps_dev[:, :n_copy]
    u_v = (
        u_H_dev[:, :, :n_copy].transpose((1, 0, 2))
        if batched else u_H_dev[:, :n_copy]
    )
    evt = sched.launch(
        queue, wait_for=wait_for, checking_once=("tgt_pos", "loc_idx"),
        auto_events=True, n_copy=int(n_copy), local_exps=loc_v,
        tgt_pos=tgt_pos_dev, loc_idx=loc_idx_dev, h_scale=h_scale_dev, u_H=u_v,
    )
    u_H_dev.add_event(evt)
    return evt


def run_direct_add_l2p(
    queue: cl.CommandQueue, local_exps_dev: pyopencl.array.Array,
    tgt_pos_dev: pyopencl.array.Array, loc_idx_dev: pyopencl.array.Array,
    h_scale_dev: pyopencl.array.Array, u_H_dev: pyopencl.array.Array, *,
    n_copy: int, transform: str = "auto", wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_direct_add_l2p`` on *queue* using zero-copy strided views."""
    return _run_direct_add_l2p_impl(
        queue, local_exps_dev, tgt_pos_dev, loc_idx_dev, h_scale_dev, u_H_dev,
        n_copy=n_copy, transform=transform, wait_for=wait_for, batched=False,
    )


def run_direct_add_l2p_batch(
    queue: cl.CommandQueue, local_exps_dev: pyopencl.array.Array,
    tgt_pos_dev: pyopencl.array.Array, loc_idx_dev: pyopencl.array.Array,
    h_scale_dev: pyopencl.array.Array, u_H_dev: pyopencl.array.Array, *,
    n_copy: int, transform: str = "auto", wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_direct_add_l2p_batch`` on *queue*."""
    return _run_direct_add_l2p_impl(
        queue, local_exps_dev, tgt_pos_dev, loc_idx_dev, h_scale_dev, u_H_dev,
        n_copy=n_copy, transform=transform, wait_for=wait_for, batched=True,
    )


def _run_gather_scale_slice_impl(
    queue: cl.CommandQueue, local_exps_dev: pyopencl.array.Array,
    loc_idx_dev: pyopencl.array.Array, slice_scale_dev: pyopencl.array.Array,
    slice_out_dev: pyopencl.array.Array, *, slice_offset: int, n_slice: int,
    transform: str, wait_for: Sequence[cl.Event] | None, batched: bool,
) -> cl.Event:
    """Shared launcher for single-RHS and batched ``pde_gather_scale_slice``."""
    base = (
        pde_gather_scale_slice_batch_schedule(*_batch_kind_wg(queue, transform))
        if batched
        else select_2d_schedule(
            pde_gather_scale_slice_schedule, queue, transform,
            int(n_slice), int(loc_idx_dev.size),
        )
    )
    sched = specialize_schedule(
        base, ("T_in", np.dtype(local_exps_dev.dtype)),
        ("T_scale", np.dtype(slice_scale_dev.dtype)),
        ("T_out", np.dtype(slice_out_dev.dtype)),
    )
    sl = slice(slice_offset, slice_offset + n_slice)
    evt = sched.launch(
        queue, wait_for=wait_for, checking_once=("loc_idx",), auto_events=True,
        n_slice=int(n_slice),
        local_exps=local_exps_dev[:, :, sl] if batched else local_exps_dev[:, sl],
        loc_idx=loc_idx_dev, slice_scale=slice_scale_dev,
        slice_out=slice_out_dev.transpose((1, 0, 2)) if batched else slice_out_dev,
    )
    if batched:
        slice_out_dev.add_event(evt)
    return evt


def run_gather_scale_slice(
    queue: cl.CommandQueue, local_exps_dev: pyopencl.array.Array,
    loc_idx_dev: pyopencl.array.Array, slice_scale_dev: pyopencl.array.Array,
    slice_out_dev: pyopencl.array.Array, *, slice_offset: int, n_slice: int,
    transform: str = "auto", wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_gather_scale_slice`` on *queue* using a zero-copy view."""
    return _run_gather_scale_slice_impl(
        queue, local_exps_dev, loc_idx_dev, slice_scale_dev, slice_out_dev,
        slice_offset=slice_offset, n_slice=n_slice, transform=transform,
        wait_for=wait_for, batched=False,
    )


def run_gather_scale_slice_batch(
    queue: cl.CommandQueue, local_exps_dev: pyopencl.array.Array,
    loc_idx_dev: pyopencl.array.Array, slice_scale_dev: pyopencl.array.Array,
    slice_out_dev: pyopencl.array.Array, *, slice_offset: int, n_slice: int,
    transform: str = "auto", wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_gather_scale_slice_batch`` on *queue*."""
    return _run_gather_scale_slice_impl(
        queue, local_exps_dev, loc_idx_dev, slice_scale_dev, slice_out_dev,
        slice_offset=slice_offset, n_slice=n_slice, transform=transform,
        wait_for=wait_for, batched=True,
    )
