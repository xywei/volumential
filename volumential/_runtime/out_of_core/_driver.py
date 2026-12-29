# SPDX-License-Identifier: MIT
"""Triple-buffered ``OutOfCoreSubtreeDriver`` execution engine."""

from __future__ import annotations

import math
import time
import weakref
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np

from volumential._runtime.out_of_core._allocator import (
    RingSlot,
    StreamRunStats,
    TrackedDeviceAllocator,
    _event_elapsed_ms,
    _try_import_loopty_ooc,
)
from volumential._runtime.out_of_core._config import (
    VRAMBudgetExceeded,
    _is_cpu_opencl_device,
    _is_discrete_gpu_device,
)
from volumential._runtime.out_of_core._planner import SubtreeChunkPlan
from volumential._runtime.out_of_core._staging import (
    _allocate_output_array,
    _allocate_ring_slots,
    _box_ids_to_array_selector,
    _commit_to_output,
    _fill_staging_view,
    _gather_host_contiguous,
    _LooptyRunnerAdapter,
    _make_run_stats,
    _release_pinned_cleanup_list,
)


class OutOfCoreSubtreeDriver:
    """Triple-buffered out-of-core Morton subtree streaming executor.

    Executes any chunk-local operator callable

    .. code-block:: python

        eval_chunk(chunk_spec, src_dev, halo_src_dev, out_dev, queue, wait_for)

    across all disjoint Morton chunks in ``plan`` while enforcing
    ``peak_allocated_device_bytes <= plan.config.max_vram_bytes``.

    When ``loopty.out_of_core`` is available and ``prefer_loopty_ooc=True``,
    delegates the 3-queue ring to ``loopty.out_of_core.OutOfCoreStream``.
    Otherwise runs a built-in 3-queue (``q_h2d``, ``q_compute``, ``q_d2h``)
    PyOpenCL event-chained triple-buffered ring (or host-ring executor on CPU).
    """

    def __init__(
        self,
        plan: SubtreeChunkPlan,
        *,
        queue: Any | None = None,
        h2d_queue: Any | None = None,
        d2h_queue: Any | None = None,
        profile: bool = False,
        prefer_loopty_ooc: bool = False,
        pinned_staging: bool | None = None,
    ) -> None:
        if plan.is_synthetic:
            raise ValueError(
                "OutOfCoreSubtreeDriver requires a concrete NativeTreeGeometry "
                "plan, not a SyntheticTreeGeometry projection plan"
            )
        self.plan = plan
        self.profile = bool(profile)
        self.prefer_loopty_ooc = bool(prefer_loopty_ooc)
        self._compute_queue: Any = None
        self._h2d_queue: Any = None
        self._d2h_queue: Any = None
        self._context: Any = None
        self._device: Any = None
        self._last_stats: StreamRunStats | None = None
        self._allocator = TrackedDeviceAllocator(
            plan.config.max_vram_bytes, operator_bytes=plan.operator_bytes
        )
        self._selector_cache: dict[
            int,
            tuple[
                np.ndarray | None,
                list[np.ndarray | slice],
                list[np.ndarray | slice],
            ],
        ] = {}
        self._cl_slots: list[RingSlot] | None = None
        self._cl_allocator: TrackedDeviceAllocator | None = None
        self._cl_bpb: int = 0
        self._cpu_slots: list[RingSlot] | None = None
        self._cpu_allocator: TrackedDeviceAllocator | None = None
        self._cpu_bpb: int = 0
        self._loopty_partition: Any = None
        self._loopty_stream: Any = None
        self._loopty_adapter: _LooptyRunnerAdapter | None = None
        self._pinned_cleanup_refs: list[tuple[Any, np.ndarray]] = []
        self._finalizer = weakref.finalize(
            self, _release_pinned_cleanup_list, self._pinned_cleanup_refs
        )
        self._closed = False

        if queue is not None:
            import pyopencl as cl

            props: Any = (
                cl.command_queue_properties.PROFILING_ENABLE if self.profile else 0
            )
            if hasattr(queue, "context") and hasattr(queue, "device"):
                self._compute_queue = queue
                self._context, self._device = queue.context, queue.device
            elif hasattr(queue, "devices"):
                self._context, self._device = queue, queue.devices[0]
                self._compute_queue = cl.CommandQueue(
                    self._context, device=self._device, properties=props
                )
            else:
                raise TypeError(
                    "queue must be a pyopencl.CommandQueue, pyopencl.Context, "
                    f"or None, got {type(queue).__name__}"
                )

            def _make_aux(q_arg: Any, label: str) -> Any:
                if q_arg is not None:
                    if getattr(q_arg, "context", None) != self._context:
                        raise TypeError(
                            f"{label} must share the same OpenCL context as queue"
                        )
                    return q_arg
                return cl.CommandQueue(
                    self._context, device=self._device, properties=props
                )

            self._h2d_queue = _make_aux(h2d_queue, "h2d_queue")
            self._d2h_queue = _make_aux(d2h_queue, "d2h_queue")

        self._is_discrete_gpu = _is_discrete_gpu_device(self._device)
        self._is_cpu_opencl = _is_cpu_opencl_device(self._device)
        if pinned_staging is None:
            self._use_pinned_staging = bool(
                self._compute_queue is not None and self._is_discrete_gpu
            )
        else:
            self._use_pinned_staging = bool(
                pinned_staging and self._compute_queue is not None
            )
        self._pinned_active = False

    @property
    def backend(self) -> Literal["opencl", "cpu"]:
        """Return ``'opencl'`` when a queue/context was provided, else ``'cpu'``."""
        return "opencl" if self._compute_queue is not None else "cpu"

    @property
    def compute_queue(self) -> Any:
        """Return the compute OpenCL command queue (or ``None`` on CPU)."""
        return self._compute_queue

    @property
    def h2d_queue(self) -> Any:
        """Return the H2D transfer OpenCL command queue (or ``None`` on CPU)."""
        return self._h2d_queue

    @property
    def d2h_queue(self) -> Any:
        """Return the D2H transfer OpenCL command queue (or ``None`` on CPU)."""
        return self._d2h_queue

    @property
    def allocator(self) -> TrackedDeviceAllocator:
        """Return the tracked VRAM allocator for this driver."""
        return self._allocator

    @property
    def last_stats(self) -> StreamRunStats | None:
        """Return runtime statistics from the most recent ``execute`` call."""
        return self._last_stats

    @property
    def pinned_staging(self) -> bool:
        """Return ``True`` if ``CL_MEM_ALLOC_HOST_PTR`` staging is enabled."""
        return self._use_pinned_staging

    @property
    def is_closed(self) -> bool:
        """Return ``True`` after ``close()`` has released cached ring resources."""
        return self._closed

    def close(self) -> None:
        """Release cached OpenCL ring buffers and unmap any pinned staging views."""
        if self._closed:
            return
        self._closed = True
        _release_pinned_cleanup_list(self._pinned_cleanup_refs)
        if self._cl_slots is not None:
            for slot in self._cl_slots:
                slot.in_flight_host_refs.clear()
                slot.in_flight_d2h_refs.clear()
                slot.h2d_events.clear()
                slot.compute_event = None
                slot.d2h_event = None
                slot.pending_commit = None
                slot.pinned_src_buf = None
                slot.pinned_src_mapped = None
                slot.pinned_halo_buf = None
                slot.pinned_halo_mapped = None
                slot.pinned_out_buf = None
                slot.pinned_out_mapped = None
                slot.host_src_stage = None
                slot.host_halo_stage = None
                slot.host_out_stage = None
                slot.src_buf = None
                slot.halo_buf = None
                slot.out_buf = None
            self._cl_slots = None
        self._cl_allocator = None
        self._cpu_slots = None
        self._cpu_allocator = None
        self._loopty_stream = None
        self._loopty_adapter = None
        self._loopty_partition = None
        self._pinned_active = False

    def __enter__(self) -> OutOfCoreSubtreeDriver:
        """Enter context-manager scope returning this driver."""
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        """Exit context-manager scope and release cached ring resources."""
        self.close()

    def _get_cached_selectors(
        self, n_rows: int
    ) -> tuple[
        np.ndarray | None,
        list[np.ndarray | slice],
        list[np.ndarray | slice],
    ]:
        """Return cached ``(box_to_row, owned_selectors, halo_selectors)``."""
        cached = self._selector_cache.get(n_rows)
        if cached is not None:
            return cached
        assert self.plan.traversal_plan is not None
        geom = self.plan.traversal_plan.geometry
        if n_rows == geom.n_boxes:
            box_to_row: np.ndarray | None = None
        elif n_rows == geom.n_leaves:
            assert geom.leaf_box_ids is not None
            box_to_row = np.full(geom.n_boxes, -1, dtype=np.intp)
            box_to_row[geom.leaf_box_ids] = np.arange(geom.n_leaves, dtype=np.intp)
        else:
            raise ValueError(
                f"src_values axis-0 length ({n_rows}) must match "
                f"geom.n_leaves ({geom.n_leaves}) or geom.n_boxes ({geom.n_boxes})"
            )
        owned_selectors = [
            _box_ids_to_array_selector(ch.owned_boxes, box_to_row)
            for ch in self.plan.chunks
        ]
        halo_selectors = [
            _box_ids_to_array_selector(ch.halo_boxes, box_to_row)
            for ch in self.plan.chunks
        ]
        self._verify_disjoint_coverage(owned_selectors, n_rows)
        entry = (box_to_row, owned_selectors, halo_selectors)
        self._selector_cache[n_rows] = entry
        return entry

    def _ensure_opencl_ring(
        self,
    ) -> tuple[TrackedDeviceAllocator, list[RingSlot], int, bool]:
        """Lazily allocate and reuse OpenCL device and pinned staging ring slots."""
        if self._closed:
            self._closed = False
        if self._cl_slots is not None and self._cl_allocator is not None:
            return (
                self._cl_allocator,
                self._cl_slots,
                self._cl_bpb,
                self._pinned_active,
            )
        allocator, slots, bpb, pinned_active = _allocate_ring_slots(
            self.plan,
            context=self._context,
            h2d_queue=self._h2d_queue,
            d2h_queue=self._d2h_queue,
            pinned_staging=self._use_pinned_staging,
            pinned_cleanup_refs=self._pinned_cleanup_refs,
        )
        self._cl_allocator = allocator
        self._cl_slots = slots
        self._cl_bpb = bpb
        self._pinned_active = pinned_active
        self._allocator = allocator
        return allocator, slots, bpb, pinned_active

    def _ensure_cpu_ring(
        self,
    ) -> tuple[TrackedDeviceAllocator, list[RingSlot], int]:
        """Lazily allocate and reuse host CPU ring slots."""
        if self._closed:
            self._closed = False
        if self._cpu_slots is not None and self._cpu_allocator is not None:
            return self._cpu_allocator, self._cpu_slots, self._cpu_bpb
        allocator, slots, bpb, _ = _allocate_ring_slots(self.plan, context=None)
        self._cpu_allocator = allocator
        self._cpu_slots = slots
        self._cpu_bpb = bpb
        self._allocator = allocator
        return allocator, slots, bpb

    def _resolve_array_layout(
        self, src_values: np.ndarray, out_values: np.ndarray | None
    ) -> tuple[
        list[np.ndarray | slice],
        list[np.ndarray | slice],
        tuple[int, ...],
        np.ndarray,
        bool,
    ]:
        """Validate host arrays and resolve cached box-ID -> row selectors."""
        if src_values.ndim < 1:
            raise ValueError(
                f"src_values must be at least 1D, got shape {src_values.shape!r}"
            )
        config = self.plan.config
        if src_values.dtype.itemsize != config.precision_bytes:
            raise ValueError(
                f"src_values dtype {src_values.dtype} "
                f"(itemsize={src_values.dtype.itemsize}) "
                f"does not match config.precision_bytes={config.precision_bytes}"
            )
        dof_shape = tuple(int(d) for d in src_values.shape[1:])
        actual_dofs = math.prod(dof_shape) if dof_shape else 1
        if actual_dofs != self.plan.dofs_per_box:
            raise ValueError(
                f"src_values trailing DOF count ({actual_dofs}) does not match "
                f"plan.dofs_per_box ({self.plan.dofs_per_box})"
            )

        n_rows = int(src_values.shape[0])
        _, owned_selectors, halo_selectors = self._get_cached_selectors(n_rows)

        memmap_used = isinstance(src_values, np.memmap)
        if out_values is None:
            out_arr, created_mm = _allocate_output_array(
                src_values.shape, src_values.dtype, config
            )
            memmap_used = memmap_used or created_mm
        else:
            if out_values.shape != src_values.shape:
                raise ValueError(
                    f"out_values shape {out_values.shape!r} does not match "
                    f"src_values shape {src_values.shape!r}"
                )
            if out_values.dtype != src_values.dtype:
                raise ValueError(
                    f"out_values dtype {out_values.dtype} does not match "
                    f"src_values dtype {src_values.dtype}"
                )
            out_arr = out_values
            memmap_used = memmap_used or isinstance(out_values, np.memmap)
        return owned_selectors, halo_selectors, dof_shape, out_arr, memmap_used

    def _verify_disjoint_coverage(
        self, selectors: list[np.ndarray | slice], n_rows: int
    ) -> None:
        """Verify chunk output selectors are pairwise disjoint with no overlaps."""
        seen = np.zeros(n_rows, dtype=np.int8)
        for ch, sel in zip(self.plan.chunks, selectors, strict=True):
            if np.any(seen[sel] != 0):
                raise ValueError(
                    f"overlapping output write range in chunk {ch.chunk_index}"
                )
            seen[sel] = 1

    def _run_via_loopty_ooc(
        self,
        loopty_ooc: Any,
        src_values: np.ndarray,
        out_arr: np.ndarray,
        eval_chunk: Callable[..., Any],
        owned_selectors: list[np.ndarray | slice],
        halo_selectors: list[np.ndarray | slice],
        dof_shape: tuple[int, ...],
        zero_outputs: bool,
        wait_for: Sequence[Any] | None,
        memmap_used: bool,
    ) -> StreamRunStats:
        """Execute streaming via ``loopty.out_of_core.OutOfCoreStream``."""
        config = self.plan.config
        active_slots = self.plan.active_ring_slots
        if self._loopty_partition is None:
            chunk_specs = [
                loopty_ooc.ChunkSpec(
                    chunk_id=ch.chunk_index, write_start=ch.start, write_end=ch.end
                )
                for ch in self.plan.chunks
            ]
            total_leaves = sum(ch.n_owned for ch in self.plan.chunks)
            self._loopty_partition = loopty_ooc.ChunkPartition(
                chunks=tuple(chunk_specs),
                total_size=total_leaves,
                fact=loopty_ooc.verify_partition(
                    chunk_specs, total_leaves, owner="volumential_ooc"
                ),
            )
        partition = self._loopty_partition

        if self._loopty_stream is None or self._loopty_adapter is None:
            self._loopty_adapter = _LooptyRunnerAdapter(
                eval_chunk, is_opencl=(self.backend == "opencl")
            )
            self._loopty_stream = loopty_ooc.OutOfCoreStream(
                self._loopty_adapter,
                backend=self.backend,
                queue=self._compute_queue,
                h2d_queue=self._h2d_queue,
                d2h_queue=self._d2h_queue,
                ring_depth=active_slots,
                max_vram_bytes=config.max_vram_bytes - self.plan.operator_bytes,
                pinned=self._use_pinned_staging,
                profile=self.profile,
            )
        else:
            self._loopty_adapter._eval_chunk = eval_chunk
        stream = self._loopty_stream

        def _load_inputs(l_chunk: Any) -> dict[str, np.ndarray]:
            cid = int(l_chunk.chunk_id)
            return {
                "src_dev": _gather_host_contiguous(src_values, owned_selectors[cid]),
                "halo_src_dev": _gather_host_contiguous(
                    src_values, halo_selectors[cid]
                ),
            }

        # Use direct output array mapping when selectors match Morton slices.
        direct_out_aligned = (
            not isinstance(out_arr, np.memmap)
            and out_arr.flags.c_contiguous
            and bool(out_arr.flags["W"])
            and all(
                isinstance(sel, slice) and sel == slice(ch.start, ch.end)
                for sel, ch in zip(owned_selectors, self.plan.chunks, strict=True)
            )
        )

        def _commit_output(l_chunk: Any, host_map: dict[str, np.ndarray]) -> None:
            _commit_to_output(
                out_arr, owned_selectors[int(l_chunk.chunk_id)], host_map["out_dev"]
            )

        run_kwargs: dict[str, Any] = {
            "inputs": _load_inputs,
            "step_kwargs": [{"chunk_spec": ch} for ch in self.plan.chunks],
            "zero_outputs": zero_outputs,
            "wait_for": wait_for or (),
        }
        if direct_out_aligned:
            run_kwargs["outputs"] = {"out_dev": out_arr}
        else:
            run_kwargs["output_specs"] = {"out_dev": (dof_shape, src_values.dtype)}
            run_kwargs["output_sink"] = _commit_output

        try:
            looc_stats = stream.run(partition, **run_kwargs)
        except loopty_ooc.VRAMBudgetExceeded as exc:
            raise VRAMBudgetExceeded(str(exc)) from exc
        if isinstance(out_arr, np.memmap):
            out_arr.flush()

        peak_total = int(looc_stats.peak_vram_bytes) + self.plan.operator_bytes
        if peak_total > config.max_vram_bytes:
            raise VRAMBudgetExceeded(
                f"loopty.out_of_core peak VRAM ({peak_total} B) exceeded "
                f"max_vram_bytes ({config.max_vram_bytes} B)"
            )
        return _make_run_stats(
            n_chunks=int(looc_stats.n_chunks),
            active_slots=active_slots,
            total_h2d=int(looc_stats.total_h2d_bytes),
            total_d2h=int(looc_stats.total_d2h_bytes),
            peak_bytes=peak_total,
            max_vram_bytes=config.max_vram_bytes,
            wall_ms=float(looc_stats.wall_ms),
            h2d_ms=float(looc_stats.h2d_ms),
            compute_ms=float(looc_stats.compute_ms),
            d2h_ms=float(looc_stats.d2h_ms),
            achieved_effective_gbs=float(looc_stats.achieved_effective_gbs),
            overlap_efficiency=float(looc_stats.overlap_efficiency),
            backend=self.backend,
            used_loopty_ooc=True,
            device_profiling_used=bool(self.profile and self.backend == "opencl"),
            memmap_used=memmap_used,
            pinned_staging_used=bool(
                self.backend == "opencl" and self._use_pinned_staging
            ),
            zero_outputs_used=zero_outputs,
        )

    def _run_builtin_cpu(
        self,
        src_values: np.ndarray,
        out_arr: np.ndarray,
        eval_chunk: Callable[..., Any],
        owned_selectors: list[np.ndarray | slice],
        halo_selectors: list[np.ndarray | slice],
        dof_shape: tuple[int, ...],
        zero_outputs: bool,
        memmap_used: bool,
    ) -> StreamRunStats:
        """Run deterministic fixed-ring out-of-core streaming on CPU/NumPy."""
        plan = self.plan
        active_slots = plan.active_ring_slots
        allocator, slots, bytes_per_box = self._ensure_cpu_ring()
        dt = src_values.dtype

        total_h2d = total_d2h = 0
        h2d_ms = compute_ms = d2h_ms = 0.0
        t_wall_start = time.perf_counter()

        for c_idx, ch in enumerate(plan.chunks):
            slot = slots[c_idx % active_slots]

            t0 = time.perf_counter()
            src_shape = (ch.n_owned, *dof_shape)
            src_nbytes = ch.n_owned * bytes_per_box
            src_view = slot.src_buf[:src_nbytes].view(dt).reshape(src_shape)
            if src_nbytes > 0:
                _fill_staging_view(src_values, owned_selectors[c_idx], src_view)
                total_h2d += src_nbytes

            halo_nbytes = ch.n_halo * bytes_per_box
            if halo_nbytes > 0:
                halo_view = (
                    slot.halo_buf[:halo_nbytes]
                    .view(dt)
                    .reshape((ch.n_halo, *dof_shape))
                )
                _fill_staging_view(src_values, halo_selectors[c_idx], halo_view)
                total_h2d += halo_nbytes
            else:
                halo_view = np.empty((0, *dof_shape), dtype=dt)
            h2d_ms += (time.perf_counter() - t0) * 1.0e3

            t1 = time.perf_counter()
            out_nbytes = ch.n_owned * bytes_per_box
            out_view = (
                slot.out_buf[:out_nbytes].view(dt).reshape((ch.n_owned, *dof_shape))
            )
            if zero_outputs and out_nbytes > 0:
                out_view.fill(0)
            eval_chunk(ch, src_view, halo_view, out_view, None, None)
            compute_ms += (time.perf_counter() - t1) * 1.0e3

            t2 = time.perf_counter()
            _commit_to_output(out_arr, owned_selectors[c_idx], out_view)
            total_d2h += out_nbytes
            d2h_ms += (time.perf_counter() - t2) * 1.0e3

        if isinstance(out_arr, np.memmap):
            out_arr.flush()

        return _make_run_stats(
            n_chunks=plan.n_chunks,
            active_slots=active_slots,
            total_h2d=total_h2d,
            total_d2h=total_d2h,
            peak_bytes=allocator.peak_bytes,
            max_vram_bytes=plan.config.max_vram_bytes,
            wall_ms=(time.perf_counter() - t_wall_start) * 1.0e3,
            h2d_ms=h2d_ms,
            compute_ms=compute_ms,
            d2h_ms=d2h_ms,
            backend="cpu",
            used_loopty_ooc=False,
            device_profiling_used=False,
            memmap_used=memmap_used,
            pinned_staging_used=False,
            zero_outputs_used=zero_outputs,
        )

    def _run_builtin_opencl(
        self,
        src_values: np.ndarray,
        out_arr: np.ndarray,
        eval_chunk: Callable[..., Any],
        owned_selectors: list[np.ndarray | slice],
        halo_selectors: list[np.ndarray | slice],
        dof_shape: tuple[int, ...],
        zero_outputs: bool,
        wait_for: Sequence[Any] | None,
        memmap_used: bool,
    ) -> StreamRunStats:
        """Run built-in 3-queue PyOpenCL event-chained triple-buffered ring."""
        import pyopencl as cl
        import pyopencl.array as cla

        assert self._context is not None
        assert self._compute_queue is not None
        assert self._h2d_queue is not None
        assert self._d2h_queue is not None
        ctx: Any = self._context
        q_compute: Any = self._compute_queue
        q_h2d: Any = self._h2d_queue
        q_d2h: Any = self._d2h_queue
        _ = (ctx, q_compute, q_h2d, q_d2h)

        plan = self.plan
        active_slots = plan.active_ring_slots
        allocator, slots, bytes_per_box, pinned_active = self._ensure_opencl_ring()
        dt = src_values.dtype

        for slot in slots:
            slot.h2d_events.clear()
            slot.compute_event = None
            slot.d2h_event = None
            slot.in_flight_host_refs.clear()
            slot.in_flight_d2h_refs.clear()
            slot.pending_commit = None

        can_zero_copy_cpu = bool(
            self._is_cpu_opencl
            and not pinned_active
            and not isinstance(src_values, np.memmap)
            and not isinstance(out_arr, np.memmap)
            and not np.shares_memory(src_values, out_arr)
        )

        init_wait = [ev for ev in (wait_for or ()) if ev is not None]
        all_h2d_evs: list[Any] = []
        all_compute_evs: list[Any] = []
        all_d2h_evs: list[Any] = []
        total_h2d = total_d2h = 0
        host_h2d_ms = host_compute_ms = host_d2h_ms = 0.0
        prev_compute_ev: Any = None

        def _commit_slot_d2h(slot: RingSlot) -> None:
            if slot.d2h_event is not None:
                cl.wait_for_events([slot.d2h_event])
            if slot.pending_commit is not None:
                stage_arr, dst_sel = slot.pending_commit
                _commit_to_output(out_arr, dst_sel, stage_arr)
                slot.pending_commit = None
            slot.in_flight_d2h_refs.clear()

        t_wall_start = time.perf_counter()

        for c_idx, ch in enumerate(plan.chunks):
            slot = slots[c_idx % active_slots]

            # Stage 1: Async H2D on q_h2d (only waits for previous H2D/Compute on
            # this slot, NEVER stalling on previous D2H so H2D || D2H overlaps!).
            t_h0 = time.perf_counter()
            if c_idx >= active_slots:
                if can_zero_copy_cpu:
                    prev_evs = [
                        ev
                        for ev in (*slot.h2d_events, slot.compute_event)
                        if ev is not None
                    ]
                    if prev_evs:
                        cl.wait_for_events(prev_evs)
                elif slot.h2d_events:
                    cl.wait_for_events(slot.h2d_events)
                slot.in_flight_host_refs.clear()
                slot.h2d_events.clear()

            h2d_wait: list[Any] = (
                [slot.compute_event]
                if c_idx >= active_slots and slot.compute_event is not None
                else (list(init_wait) if c_idx == 0 and init_wait else [])
            )

            owned_sel = owned_selectors[c_idx]
            halo_sel = halo_selectors[c_idx]
            src_shape = (ch.n_owned, *dof_shape)
            halo_shape = (ch.n_halo, *dof_shape)
            src_nbytes = ch.n_owned * bytes_per_box
            halo_nbytes = ch.n_halo * bytes_per_box

            step_h2d_evs: list[Any] = []
            src_dev_buf: Any = slot.src_buf if src_nbytes > 0 else None
            halo_dev_buf: Any = slot.halo_buf if halo_nbytes > 0 else None

            if pinned_active:
                if src_nbytes > 0 and slot.pinned_src_mapped is not None:
                    p_src = slot.pinned_src_mapped[:src_nbytes]
                    _fill_staging_view(
                        src_values, owned_sel, p_src.view(dt).reshape(src_shape)
                    )
                    ev = cl.enqueue_copy(
                        self._h2d_queue,
                        slot.src_buf,
                        p_src,
                        is_blocking=False,
                        wait_for=h2d_wait or None,
                    )
                    step_h2d_evs.append(ev)
                    all_h2d_evs.append(ev)
                    total_h2d += src_nbytes
                if halo_nbytes > 0 and slot.pinned_halo_mapped is not None:
                    p_halo = slot.pinned_halo_mapped[:halo_nbytes]
                    _fill_staging_view(
                        src_values, halo_sel, p_halo.view(dt).reshape(halo_shape)
                    )
                    ev = cl.enqueue_copy(
                        self._h2d_queue,
                        slot.halo_buf,
                        p_halo,
                        is_blocking=False,
                        wait_for=h2d_wait or None,
                    )
                    step_h2d_evs.append(ev)
                    all_h2d_evs.append(ev)
                    total_h2d += halo_nbytes
            elif can_zero_copy_cpu:
                # Shared-DRAM CPU OpenCL: avoid host->device memcpy by wrapping
                # contiguous source slices and reusable halo staging directly.
                ro_host = cl.mem_flags.READ_ONLY | cl.mem_flags.USE_HOST_PTR
                if src_nbytes > 0:
                    if (
                        isinstance(owned_sel, slice)
                        and src_values[owned_sel].flags.c_contiguous
                    ):
                        host_src = src_values[owned_sel]
                    else:
                        assert slot.host_src_stage is not None
                        host_src = (
                            slot.host_src_stage[:src_nbytes]
                            .view(dt)
                            .reshape(src_shape)
                        )
                        _fill_staging_view(src_values, owned_sel, host_src)
                    src_dev_buf = cl.Buffer(self._context, ro_host, hostbuf=host_src)
                    slot.in_flight_host_refs.extend((host_src, src_dev_buf))
                    total_h2d += src_nbytes
                if halo_nbytes > 0:
                    assert slot.host_halo_stage is not None
                    host_halo = (
                        slot.host_halo_stage[:halo_nbytes]
                        .view(dt)
                        .reshape(halo_shape)
                    )
                    _fill_staging_view(src_values, halo_sel, host_halo)
                    halo_dev_buf = cl.Buffer(
                        self._context, ro_host, hostbuf=host_halo
                    )
                    slot.in_flight_host_refs.extend((host_halo, halo_dev_buf))
                    total_h2d += halo_nbytes
                ev = cl.enqueue_marker(self._h2d_queue, wait_for=h2d_wait or None)
                step_h2d_evs.append(ev)
            else:
                if src_nbytes > 0:
                    if (
                        isinstance(owned_sel, slice)
                        and not isinstance(src_values, np.memmap)
                        and src_values[owned_sel].flags.c_contiguous
                    ):
                        host_src = src_values[owned_sel]
                        src_bytes_arg = host_src.ravel()
                        slot.in_flight_host_refs.append(host_src)
                    else:
                        assert slot.host_src_stage is not None
                        src_bytes_arg = slot.host_src_stage[:src_nbytes]
                        _fill_staging_view(
                            src_values,
                            owned_sel,
                            src_bytes_arg.view(dt).reshape(src_shape),
                        )
                    ev = cl.enqueue_copy(
                        self._h2d_queue,
                        slot.src_buf,
                        src_bytes_arg,
                        is_blocking=False,
                        wait_for=h2d_wait or None,
                    )
                    step_h2d_evs.append(ev)
                    all_h2d_evs.append(ev)
                    total_h2d += src_nbytes
                if halo_nbytes > 0:
                    assert slot.host_halo_stage is not None
                    halo_bytes_arg = slot.host_halo_stage[:halo_nbytes]
                    _fill_staging_view(
                        src_values,
                        halo_sel,
                        halo_bytes_arg.view(dt).reshape(halo_shape),
                    )
                    ev = cl.enqueue_copy(
                        self._h2d_queue,
                        slot.halo_buf,
                        halo_bytes_arg,
                        is_blocking=False,
                        wait_for=h2d_wait or None,
                    )
                    step_h2d_evs.append(ev)
                    all_h2d_evs.append(ev)
                    total_h2d += halo_nbytes

            if step_h2d_evs:
                self._h2d_queue.flush()
            slot.h2d_events = step_h2d_evs
            host_h2d_ms += (time.perf_counter() - t_h0) * 1.0e3

            # Stage 2: Async Compute on q_compute waiting on H2D[c] & D2H[c - R]
            t_c0 = time.perf_counter()
            out_shape = (ch.n_owned, *dof_shape)
            out_nbytes = ch.n_owned * bytes_per_box
            dst_sel = owned_sel
            direct_dma = (
                isinstance(dst_sel, slice)
                and isinstance(out_arr, np.ndarray)
                and not isinstance(out_arr, np.memmap)
                and out_arr[dst_sel].flags.c_contiguous
                and bool(out_arr[dst_sel].flags["W"])
            )
            use_zero_copy_out = bool(
                can_zero_copy_cpu and direct_dma and out_nbytes > 0
            )
            if use_zero_copy_out:
                out_slice_ref = out_arr[dst_sel]
                out_dev_buf: Any = cl.Buffer(
                    self._context,
                    cl.mem_flags.READ_WRITE | cl.mem_flags.USE_HOST_PTR,
                    hostbuf=out_slice_ref,
                )
            else:
                out_slice_ref = None
                out_dev_buf = slot.out_buf if out_nbytes > 0 else None

            out_ready_wait: list[Any] = []
            if prev_compute_ev is not None:
                out_ready_wait.append(prev_compute_ev)
            if c_idx >= active_slots and slot.d2h_event is not None:
                out_ready_wait.append(slot.d2h_event)
            elif c_idx == 0 and init_wait and not step_h2d_evs:
                out_ready_wait.extend(init_wait)

            compute_wait: list[Any] = list(step_h2d_evs)
            if zero_outputs and out_nbytes > 0 and out_dev_buf is not None:
                # Zero-fill only depends on prior D2H/Compute, so it overlaps H2D[c].
                ev_fill = cl.enqueue_fill_buffer(
                    self._compute_queue,
                    out_dev_buf,
                    np.uint8(0),
                    0,
                    out_nbytes,
                    wait_for=out_ready_wait or None,
                )
                compute_wait.append(ev_fill)
            else:
                compute_wait.extend(out_ready_wait)

            src_dev = cla.Array(
                self._compute_queue, src_shape, dt, data=src_dev_buf
            )
            halo_dev = cla.Array(
                self._compute_queue, halo_shape, dt, data=halo_dev_buf
            )
            out_dev = cla.Array(
                self._compute_queue, out_shape, dt, data=out_dev_buf
            )
            ev_compute = eval_chunk(
                ch, src_dev, halo_dev, out_dev, self._compute_queue, compute_wait
            )
            if ev_compute is None:
                ev_compute = cl.enqueue_marker(
                    self._compute_queue, wait_for=compute_wait or None
                )
            self._compute_queue.flush()
            slot.compute_event = prev_compute_ev = ev_compute
            all_compute_evs.append(ev_compute)
            host_compute_ms += (time.perf_counter() - t_c0) * 1.0e3

            # Stage 3: Async D2H on q_d2h waiting on ev_compute
            t_d0 = time.perf_counter()
            if c_idx >= active_slots:
                _commit_slot_d2h(slot)

            if out_nbytes > 0:
                if use_zero_copy_out:
                    ev_d2h = cl.enqueue_marker(
                        self._d2h_queue, wait_for=[ev_compute]
                    )
                    self._d2h_queue.flush()
                    slot.d2h_event = ev_d2h
                    slot.pending_commit = None
                    slot.in_flight_d2h_refs.extend((out_slice_ref, out_dev_buf))
                    total_d2h += out_nbytes
                elif pinned_active and slot.pinned_out_mapped is not None:
                    p_out = slot.pinned_out_mapped[:out_nbytes]
                    ev_d2h = cl.enqueue_copy(
                        self._d2h_queue,
                        p_out,
                        slot.out_buf,
                        is_blocking=False,
                        wait_for=[ev_compute],
                    )
                    self._d2h_queue.flush()
                    slot.d2h_event = ev_d2h
                    slot.pending_commit = (
                        p_out.view(dt).reshape(out_shape),
                        dst_sel,
                    )
                    all_d2h_evs.append(ev_d2h)
                    total_d2h += out_nbytes
                else:
                    if direct_dma:
                        dma_dst = out_arr[dst_sel]
                        dma_arg = dma_dst.ravel()
                        slot.pending_commit = None
                        slot.in_flight_d2h_refs.append(dma_dst)
                    else:
                        assert slot.host_out_stage is not None
                        dma_arg = slot.host_out_stage[:out_nbytes]
                        slot.pending_commit = (
                            dma_arg.view(dt).reshape(out_shape),
                            dst_sel,
                        )
                    ev_d2h = cl.enqueue_copy(
                        self._d2h_queue,
                        dma_arg,
                        slot.out_buf,
                        is_blocking=False,
                        wait_for=[ev_compute],
                    )
                    self._d2h_queue.flush()
                    slot.d2h_event = ev_d2h
                    all_d2h_evs.append(ev_d2h)
                    total_d2h += out_nbytes
            else:
                slot.d2h_event = ev_compute
                slot.pending_commit = None
            host_d2h_ms += (time.perf_counter() - t_d0) * 1.0e3

        for c_tail in range(max(0, plan.n_chunks - active_slots), plan.n_chunks):
            tail_slot = slots[c_tail % active_slots]
            _commit_slot_d2h(tail_slot)
            tail_evs = [
                ev
                for ev in (*tail_slot.h2d_events, tail_slot.compute_event)
                if ev is not None
            ]
            if tail_evs:
                cl.wait_for_events(tail_evs)
            tail_slot.in_flight_host_refs.clear()
            tail_slot.h2d_events.clear()
        if isinstance(out_arr, np.memmap):
            out_arr.flush()

        wall_ms = (time.perf_counter() - t_wall_start) * 1.0e3

        def _stage_prof_ms(evs: list[Any], fallback: float) -> tuple[float, bool]:
            if not self.profile or not evs:
                return fallback, False
            ts = [_event_elapsed_ms(ev) for ev in evs]
            if all(v is not None for v in ts):
                return float(sum(v for v in ts if v is not None)), True
            return fallback, False

        h2d_ms, h2d_prof = _stage_prof_ms(all_h2d_evs, host_h2d_ms)
        compute_ms, comp_prof = _stage_prof_ms(all_compute_evs, host_compute_ms)
        d2h_ms, d2h_prof = _stage_prof_ms(all_d2h_evs, host_d2h_ms)
        prof_ok = bool(comp_prof or (h2d_prof and d2h_prof))

        return _make_run_stats(
            n_chunks=plan.n_chunks,
            active_slots=active_slots,
            total_h2d=total_h2d,
            total_d2h=total_d2h,
            peak_bytes=allocator.peak_bytes,
            max_vram_bytes=plan.config.max_vram_bytes,
            wall_ms=wall_ms,
            h2d_ms=h2d_ms,
            compute_ms=compute_ms,
            d2h_ms=d2h_ms,
            backend="opencl",
            used_loopty_ooc=False,
            device_profiling_used=prof_ok,
            memmap_used=memmap_used,
            pinned_staging_used=pinned_active,
            zero_outputs_used=zero_outputs,
        )

    def execute(
        self,
        src_values: np.ndarray,
        eval_chunk: Callable[..., Any],
        *,
        out_values: np.ndarray | None = None,
        zero_outputs: bool | None = None,
        wait_for: Sequence[Any] | None = None,
    ) -> tuple[np.ndarray, StreamRunStats]:
        """Stream all chunks through the fixed-VRAM ring and return outputs.

        Parameters
        ----------
        src_values:
            Host array or ``np.memmap`` of shape ``(n_leaves, *dof_shape)``
            or ``(n_boxes, *dof_shape)``.
        eval_chunk:
            Chunk operator callable
            ``eval_chunk(chunk_spec, src_dev, halo_src_dev, out_dev, queue,
            wait_for)`` that populates ``out_dev`` and optionally returns an
            OpenCL ``Event``.
        out_values:
            Optional pre-allocated host output array or ``np.memmap``. When
            omitted, allocates an output array (``np.memmap`` if
            ``config.use_memmap`` is ``True``).
        zero_outputs:
            When ``True``, zero each slot's ``out_dev`` buffer before
            invoking ``eval_chunk``. When ``False``, skip redundant zero-fills
            (safe when ``eval_chunk`` completely overwrites ``out_dev``). When
            ``None`` (default), skips zero-fills only if ``eval_chunk`` sets
            ``overwrites_output = True`` and otherwise zero-fills safely.
        wait_for:
            Optional initial OpenCL events to wait on before chunk 0.
        """
        owned_selectors, halo_selectors, dof_shape, out_arr, memmap_used = (
            self._resolve_array_layout(src_values, out_values)
        )
        if zero_outputs is None:
            resolved_zero = not bool(
                getattr(eval_chunk, "overwrites_output", False)
            )
        else:
            resolved_zero = bool(zero_outputs)

        loopty_ooc = _try_import_loopty_ooc() if self.prefer_loopty_ooc else None
        common = (
            src_values, out_arr, eval_chunk, owned_selectors, halo_selectors,
            dof_shape, resolved_zero,
        )
        if loopty_ooc is not None:
            stats = self._run_via_loopty_ooc(
                loopty_ooc, *common, wait_for, memmap_used
            )
        elif self.backend == "opencl":
            stats = self._run_builtin_opencl(*common, wait_for, memmap_used)
        else:
            stats = self._run_builtin_cpu(*common, memmap_used)
        self._last_stats = stats
        return out_arr, stats
