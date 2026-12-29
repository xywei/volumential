# SPDX-License-Identifier: MIT
"""Host gather/commit staging, pinned ring allocation, and Loopty OOC adapter."""

from __future__ import annotations

import tempfile
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

import numpy as np

from volumential._runtime.out_of_core._allocator import (
    RingSlot,
    StreamRunStats,
    TrackedDeviceAllocator,
    _compute_effective_gbs,
    _compute_runtime_overlap,
)
from volumential._runtime.out_of_core._config import SubtreeStreamConfig
from volumential._runtime.out_of_core._planner import (
    SubtreeChunkPlan,
    SubtreeChunkSpec,
)


def _box_ids_to_array_selector(
    box_ids: np.ndarray,
    box_to_row: np.ndarray | None,
) -> np.ndarray | slice:
    """Map global box IDs to a contiguous slice (when possible) or intp array."""
    if box_ids.size == 0:
        return np.empty(0, dtype=np.intp)
    rows = (
        box_ids.astype(np.intp, copy=False)
        if box_to_row is None
        else box_to_row[box_ids].astype(np.intp, copy=False)
    )
    if rows.size == 1:
        r0 = int(rows[0])
        return slice(r0, r0 + 1)
    r0 = int(rows[0])
    r_last = int(rows[-1])
    if r_last - r0 + 1 == rows.size and np.array_equal(
        rows, np.arange(r0, r_last + 1, dtype=np.intp)
    ):
        return slice(r0, r_last + 1)
    return np.ascontiguousarray(rows, dtype=np.intp)


def _gather_host_contiguous(
    arr: np.ndarray, selector: np.ndarray | slice
) -> np.ndarray:
    """Read ``arr[selector]`` as a C-contiguous ndarray without copying whole arr."""
    if isinstance(selector, slice):
        view = arr[selector]
        return view if view.flags.c_contiguous else np.ascontiguousarray(view)
    if selector.size == 0:
        return np.empty((0, *arr.shape[1:]), dtype=arr.dtype)
    return np.ascontiguousarray(arr[selector])


def _allocate_output_array(
    shape: tuple[int, ...],
    dtype: np.dtype[Any],
    config: SubtreeStreamConfig,
) -> tuple[np.ndarray, bool]:
    """Allocate host output array (``np.memmap`` when ``config.use_memmap``)."""
    if config.use_memmap:
        base_dir = (
            Path(config.memmap_dir)
            if config.memmap_dir is not None
            else Path(tempfile.gettempdir())
        )
        base_dir.mkdir(parents=True, exist_ok=True)
        mm_path = base_dir / f"volumential_ooc_out_{uuid.uuid4().hex}.dat"
        # A freshly created mode='w+' memmap file is OS-guaranteed zero-filled;
        # avoid eager mm[...] = 0 + flush() which faults the entire multi-GiB
        # file into host page cache before streaming even starts.
        mm = np.memmap(mm_path, dtype=dtype, mode="w+", shape=shape)
        return mm, True
    return np.zeros(shape, dtype=dtype), False


def _commit_to_output(
    out_arr: np.ndarray, selector: np.ndarray | slice, arr: np.ndarray
) -> None:
    """Write chunk output *arr* into *out_arr[selector]*."""
    if isinstance(selector, slice):
        np.copyto(out_arr[selector], arr)
    else:
        out_arr[selector] = arr


def _fill_staging_view(
    arr: np.ndarray,
    selector: np.ndarray | slice,
    dst_view: np.ndarray,
) -> None:
    """Copy ``arr[selector]`` directly into pre-allocated *dst_view*."""
    if dst_view.size == 0:
        return
    if isinstance(selector, slice):
        np.copyto(dst_view, arr[selector])
    else:
        np.take(arr, selector, axis=0, out=dst_view)


def _unmap_pinned_array(mapped: np.ndarray | None, queue: Any | None) -> None:
    """Safely release a PyOpenCL mapped host buffer view."""
    if mapped is None:
        return
    base = getattr(mapped, "base", None)
    release_fn = getattr(base, "release", None)
    if callable(release_fn):
        try:
            if queue is not None:
                release_fn(queue=queue)
            else:
                release_fn()
        except Exception:
            with suppress(Exception):
                release_fn()


def _release_pinned_cleanup_list(
    pinned_refs: list[tuple[Any, np.ndarray]],
) -> None:
    """Unmap and clear a list of ``(queue, mapped_array)`` pinned views."""
    while pinned_refs:
        q, mapped = pinned_refs.pop()
        _unmap_pinned_array(mapped, q)


def _make_run_stats(
    *,
    n_chunks: int,
    active_slots: int,
    total_h2d: int,
    total_d2h: int,
    peak_bytes: int,
    max_vram_bytes: int,
    wall_ms: float,
    h2d_ms: float,
    compute_ms: float,
    d2h_ms: float,
    backend: Literal["opencl", "cpu"],
    used_loopty_ooc: bool,
    device_profiling_used: bool,
    memmap_used: bool,
    pinned_staging_used: bool = False,
    zero_outputs_used: bool = True,
    achieved_effective_gbs: float | None = None,
    overlap_efficiency: float | None = None,
) -> StreamRunStats:
    """Build ``StreamRunStats`` with derived bandwidth & overlap metrics."""
    return StreamRunStats(
        n_chunks=n_chunks,
        n_ring_slots_used=active_slots,
        total_h2d_bytes=total_h2d,
        total_d2h_bytes=total_d2h,
        peak_allocated_device_bytes=peak_bytes,
        max_vram_bytes=max_vram_bytes,
        wall_ms=wall_ms,
        h2d_ms=h2d_ms,
        compute_ms=compute_ms,
        d2h_ms=d2h_ms,
        achieved_effective_gbs=(
            _compute_effective_gbs(total_h2d, total_d2h, wall_ms)
            if achieved_effective_gbs is None
            else achieved_effective_gbs
        ),
        overlap_efficiency=(
            _compute_runtime_overlap(
                wall_ms, h2d_ms, compute_ms, d2h_ms, active_slots
            )
            if overlap_efficiency is None
            else overlap_efficiency
        ),
        backend=backend,
        used_loopty_ooc=used_loopty_ooc,
        device_profiling_used=device_profiling_used,
        memmap_used=memmap_used,
        pinned_staging_used=pinned_staging_used,
        zero_outputs_used=zero_outputs_used,
    )


def _allocate_ring_slots(
    plan: SubtreeChunkPlan,
    *,
    context: Any | None = None,
    h2d_queue: Any | None = None,
    d2h_queue: Any | None = None,
    pinned_staging: bool = False,
    pinned_cleanup_refs: list[tuple[Any, np.ndarray]] | None = None,
) -> tuple[TrackedDeviceAllocator, list[RingSlot], int, bool]:
    """Allocate host or OpenCL ring slots under ``TrackedDeviceAllocator``."""
    config = plan.config
    bpb = plan.dofs_per_box * config.precision_bytes
    max_src = plan.memory_report.max_chunk_boxes * bpb
    max_halo = plan.memory_report.max_halo_boxes * bpb
    allocator = TrackedDeviceAllocator(
        config.max_vram_bytes, operator_bytes=plan.operator_bytes
    )
    if context is not None:
        import pyopencl as cl

        ro, rw = cl.mem_flags.READ_ONLY, cl.mem_flags.READ_WRITE

        def _alloc(n: int, write: bool = False) -> Any:
            return allocator.allocate_opencl_buffer(context, n, rw if write else ro)
    else:
        def _alloc(n: int, write: bool = False) -> Any:
            return allocator.allocate_host_slot(n)

    slots = [
        RingSlot(
            slot_id=s,
            src_buf=_alloc(max_src),
            halo_buf=_alloc(max_halo),
            out_buf=_alloc(max_src, True),
            src_nbytes=max_src,
            halo_nbytes=max_halo,
            out_nbytes=max_src,
        )
        for s in range(plan.active_ring_slots)
    ]

    pinned_active = False
    if (
        context is not None
        and pinned_staging
        and h2d_queue is not None
        and d2h_queue is not None
    ):
        import pyopencl as cl

        mf = cl.mem_flags
        mp = cl.map_flags
        local_refs: list[tuple[Any, np.ndarray]] = []
        try:
            for slot in slots:
                if max_src > 0:
                    ps_buf = cl.Buffer(
                        context, mf.READ_ONLY | mf.ALLOC_HOST_PTR, size=max_src
                    )
                    ps_map, _ = cl.enqueue_map_buffer(
                        h2d_queue,
                        ps_buf,
                        mp.WRITE,
                        0,
                        (max_src,),
                        np.dtype(np.uint8),
                        is_blocking=True,
                    )
                    slot.pinned_src_buf = ps_buf
                    slot.pinned_src_mapped = ps_map
                    local_refs.append((h2d_queue, ps_map))

                    po_buf = cl.Buffer(
                        context, mf.WRITE_ONLY | mf.ALLOC_HOST_PTR, size=max_src
                    )
                    po_map, _ = cl.enqueue_map_buffer(
                        d2h_queue,
                        po_buf,
                        mp.READ,
                        0,
                        (max_src,),
                        np.dtype(np.uint8),
                        is_blocking=True,
                    )
                    slot.pinned_out_buf = po_buf
                    slot.pinned_out_mapped = po_map
                    local_refs.append((d2h_queue, po_map))

                if max_halo > 0:
                    ph_buf = cl.Buffer(
                        context, mf.READ_ONLY | mf.ALLOC_HOST_PTR, size=max_halo
                    )
                    ph_map, _ = cl.enqueue_map_buffer(
                        h2d_queue,
                        ph_buf,
                        mp.WRITE,
                        0,
                        (max_halo,),
                        np.dtype(np.uint8),
                        is_blocking=True,
                    )
                    slot.pinned_halo_buf = ph_buf
                    slot.pinned_halo_mapped = ph_map
                    local_refs.append((h2d_queue, ph_map))

            pinned_active = True
            if pinned_cleanup_refs is not None:
                pinned_cleanup_refs.extend(local_refs)
        except Exception:
            _release_pinned_cleanup_list(local_refs)
            for slot in slots:
                slot.pinned_src_buf = None
                slot.pinned_src_mapped = None
                slot.pinned_halo_buf = None
                slot.pinned_halo_mapped = None
                slot.pinned_out_buf = None
                slot.pinned_out_mapped = None
            pinned_active = False

    if context is not None and not pinned_active:
        for slot in slots:
            if max_src > 0:
                slot.host_src_stage = np.empty(max_src, dtype=np.uint8)
                slot.host_out_stage = np.empty(max_src, dtype=np.uint8)
            if max_halo > 0:
                slot.host_halo_stage = np.empty(max_halo, dtype=np.uint8)

    return allocator, slots, bpb, pinned_active


class _LooptyRunnerAdapter:
    """Adapter exposing ``eval_chunk`` through ``loopty.out_of_core`` hooks."""

    def __init__(self, eval_chunk: Callable[..., Any], *, is_opencl: bool) -> None:
        self._eval_chunk = eval_chunk
        self.target = "opencl" if is_opencl else "cpu"

    def launch(
        self,
        queue: Any,
        *,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        chunk_spec: SubtreeChunkSpec,
        wait_for: Any = None,
    ) -> Any:
        """Launch ``eval_chunk`` on OpenCL ``queue`` and return an OpenCL event."""
        import pyopencl as cl

        ev = self._eval_chunk(
            chunk_spec, src_dev, halo_src_dev, out_dev, queue, wait_for
        )
        return (
            ev
            if ev is not None
            else cl.enqueue_marker(queue, wait_for=wait_for or None)
        )

    def __call__(
        self,
        *,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        chunk_spec: SubtreeChunkSpec,
    ) -> None:
        """Invoke ``eval_chunk`` on the deterministic CPU/NumPy backend."""
        self._eval_chunk(chunk_spec, src_dev, halo_src_dev, out_dev, None, None)
