# SPDX-License-Identifier: MIT
"""Run a :class:`~volumential.fmm.list1_fold.List1FoldPlan` in C or in OpenCL.

Host C execution uses block-major, panel-parallel Loopty kernels where every
``t_pan[p]`` stays L1-resident across rows, ``sources_blk`` folds directly from
input modes without per-layout arrange copies, and gather steps fuse target
accumulation directly into panel-major ``u``. OpenCL execution uses the
device-scheduled kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.host import (
    aligned_empty,
    host_has_avx512,
    host_threads,
)
from volumential._runtime.native_c_backend import (
    NativeCUnavailableError,
    native_c_available,
    zero_array_native_c,
)
from volumential.fmm._list1_fold_kernels import (
    list1_fold_schedule,
    native_c_fold_kernel,
)
from volumential.fmm.list1_fold import (
    CHUNK_BYTES,
    COPY_BYTES,
    parity_sign,
)


if TYPE_CHECKING:
    from volumential.fmm.list1_fold import FoldStep, List1FoldPlan


#: Minimum work thresholds to enable OpenMP threads per stage (prevents
#: passive-wait futex wakeup overhead from dominating sub-millisecond calls).
_PAR_MIN_COPY_ELEMS: int = 65_536
_PAR_MIN_SOURCES_ELEMS: int = 131_072
_PAR_MIN_PROD_OPS: int = 500_000
_PAR_MIN_TARGETS_ELEMS: int = 131_072
_PAR_MIN_ZERO_BYTES: int = 131_072
#: Bytes of row data in one OpenCL launch.
_DEVICE_BATCH_BYTES: int = 128 * 1024 * 1024

#: Rows of a tile in the OpenCL schedules, by target modes per panel.
_DEVICE_TILE_ROWS: dict[int, int] = {8: 8, 16: 4}

#: Index arguments whose values are checked on the first launch only.
_CHECK_ONCE: dict[str, tuple[str, ...]] = {
    "arrange": ("idx",),
    "sources": ("in_box",),
    "products": ("x_row", "x_blk"),
    "targets": ("out_row", "out_slot", "out_box"),
    "finish": ("idx",),
}


def _host_tile_rows() -> int:
    """Rows of the register tile: 12 with 32 vector registers, else 6."""
    return 12 if host_has_avx512() else 6


def _row_bytes(plan: List1FoldPlan, step: FoldStep) -> int:
    """Bytes of the work arrays per row."""
    n_x = step.n_in * plan.layouts[step.layout].idx.size if step.n_in > 1 else 0
    n_y = step.n_out * plan.n_panel * plan.width
    return (n_x + n_y) * plan.real_dtype.itemsize


def _host_row_bytes(plan: List1FoldPlan, step: FoldStep) -> int:
    """Bytes of the host work arrays per row (gather steps need no ``y``)."""
    n_x = step.n_in * plan.layouts[step.layout].idx.size if step.n_in > 1 else 0
    n_y = step.n_out * plan.n_panel * plan.width if step.n_out > 1 else 0
    return max(1, n_x + n_y) * plan.real_dtype.itemsize


def _batches(
    plan: List1FoldPlan, tile: int, rows_of: Any
) -> tuple[list[tuple[FoldStep, int, int]], int, int]:
    """Cut the steps into batches of at most ``rows_of(step)`` rows.

    Return ``(step, first, last)`` with whole tiles, and the largest
    sizes of the two work arrays.
    """
    out: list[tuple[FoldStep, int, int]] = []
    n_x = n_y = 0
    for step in plan.steps:
        n_pad = -(-step.n_rows // tile) * tile
        size = min(max(1, rows_of(step) // tile) * tile, n_pad)
        out += [(step, a, min(a + size, n_pad)) for a in range(0, n_pad, size)]
        if step.n_in > 1:
            n_x = max(n_x, size * step.n_in * plan.layouts[step.layout].idx.size)
        if step.n_out > 1 or rows_of is not None:
            n_y = max(n_y, size * step.n_out * plan.n_panel * plan.width)
    return out, n_x, n_y


def _host_batches(
    plan: List1FoldPlan, tile: int, rows_of: Any
) -> tuple[list[tuple[FoldStep, int, int]], int, int]:
    """Cut host steps into tile-aligned batches; gather steps need no ``y``."""
    out: list[tuple[FoldStep, int, int]] = []
    n_x = n_y = 0
    for step in plan.steps:
        n_pad = -(-step.n_rows // tile) * tile
        size = min(max(1, rows_of(step) // tile) * tile, n_pad)
        out += [(step, a, min(a + size, n_pad)) for a in range(0, n_pad, size)]
        if step.n_in > 1:
            n_x = max(n_x, size * step.n_in * plan.layouts[step.layout].idx.size)
        if step.n_out > 1:
            n_y = max(n_y, size * step.n_out * plan.n_panel * plan.width)
    return out, n_x, n_y


def _padded_rows(arr: np.ndarray, first: int, last: int, fill: str) -> np.ndarray:
    """Return rows ``first`` to ``last``; rows past the end are copies or zero."""
    part = arr[first : min(last, len(arr))]
    extra = last - first - len(part)
    if extra == 0:
        return np.ascontiguousarray(part)
    tail = np.zeros((extra, *arr.shape[1:]), dtype=arr.dtype)
    if fill == "copy":
        tail[...] = part[-1]
    return np.concatenate([part, tail])


def _padded_distinct_boxes(
    out_box: np.ndarray, first: int, last: int, n_tbox: int
) -> np.ndarray:
    """Return ``out_box[first:last]`` padded with distinct indices ``>= n_tbox``."""
    part = out_box[first : min(last, len(out_box))]
    extra = last - first - len(part)
    if extra == 0:
        return np.ascontiguousarray(part, dtype=np.int32)
    tail = np.arange(n_tbox, n_tbox + extra, dtype=np.int32)
    return np.concatenate([part.astype(np.int32, copy=False), tail])


def _slot_signs(plan: List1FoldPlan, n_out: int) -> np.ndarray:
    slots = np.arange(n_out)
    return np.ascontiguousarray(
        parity_sign(slots[:, None], slots[None, :]), dtype=plan.real_dtype
    )


@dataclass(frozen=True)
class _Work:
    """The first entries of a work array, seen with the given shape."""

    name: str
    shape: tuple[int, ...]

    def of(self, arrays: dict[str, Any]) -> Any:
        size = int(np.prod(self.shape, dtype=np.int64))
        return arrays[self.name][:size].reshape(self.shape)


def _with_work(args: dict[str, Any], arrays: dict[str, Any]) -> dict[str, Any]:
    return {k: v.of(arrays) if isinstance(v, _Work) else v for k, v in args.items()}


def _batch_calls(
    plan: List1FoldPlan, step: FoldStep, first: int, last: int, move: Any
) -> list[tuple[str, tuple[tuple[str, int], ...], dict[str, Any]]]:
    """Return ``(kernel, sizes, arguments)`` of the stages of one OpenCL batch.

    *move* puts an array of the plan where the backend can read it. The work
    arrays ``src``, ``x``, ``y`` and ``u`` appear as :class:`_Work`.
    """
    n = last - first
    lay = plan.layouts[step.layout].idx
    n_blk, n_j = lay.shape
    n_pan, width = plan.n_panel, plan.width
    calls = []
    src = _Work("src", (plan.n_sbox, n_blk, n_j))
    if step.n_in > 1:
        calls.append(
            (
                "sources",
                (("n_in", step.n_in),),
                {
                    "src": src,
                    "in_box": move(_padded_rows(step.in_box, first, last, "copy")),
                    "in_wt": move(_padded_rows(step.in_wt, first, last, "zero")),
                    "in_sgn": move(step.in_sgn),
                    "x": _Work("x", (n, step.n_in, n_blk, n_j)),
                },
            )
        )
        x_row = np.arange(n, dtype=np.int32)
        x_in = _Work("x", (n, step.n_in * n_blk, n_j))
    else:
        x_row = _padded_rows(step.in_box, first, last, "copy")[:, 0]
        x_in = src
    calls.append(
        (
            "products",
            (("width", width),),
            {
                "x": x_in,
                "x_row": move(np.ascontiguousarray(x_row)),
                "x_blk": move(step.x_blk),
                "t_pan": move(step.t_pan),
                "y": _Work("y", (n, step.n_out * n_pan, width)),
            },
        )
    )
    m0, m1 = np.searchsorted(step.out_row, (first, last)).tolist()
    calls.append(
        (
            "targets",
            (("n_out", step.n_out), ("width", width)),
            {
                "n_pan_f": n_pan,
                "y": _Work("y", (n, step.n_out, n_pan, width)),
                "out_row": move(step.out_row[m0:m1] - np.int32(first)),
                "out_slot": move(step.out_slot[m0:m1]),
                "out_wt": move(step.out_wt[m0:m1]),
                "out_sgn": move(_slot_signs(plan, step.n_out)),
                "out_box": move(step.out_box[m0:m1]),
                "u": _Work("u", (plan.n_tbox, n_pan, width)),
            },
        )
    )
    return calls


class NativeCRunner:
    """Compiled panel-parallel C runner of a :class:`List1FoldPlan`.

    Stores ``u`` in panel-major ``(n_panel, n_tbox + tile, width)`` order and
    ``x`` in block-major ``(n_in * n_blk, n_row, n_j)`` order so that every
    ``t_pan[p]`` stays L1-resident across all rows with zero power-of-two cache
    aliasing and strong OpenMP scaling over independent panels ``p``. Gather
    steps fuse target accumulation directly into ``u``, eliminating ``y`` and
    the separate scatter pass.
    """

    device_bytes = 0

    def __init__(self, plan: List1FoldPlan) -> None:
        if not native_c_available():
            raise NativeCUnavailableError(
                "the folded List 1 apply needs a working C99 compiler"
            )
        self.plan = plan
        real = plan.real_dtype
        self._tile = tile = _host_tile_rows()
        threads = host_threads()
        batches, n_x, n_y = _host_batches(
            plan,
            tile,
            lambda s: (
                threads
                * max(1, CHUNK_BYTES // max(1, _host_row_bytes(plan, s) * tile))
                * tile
            ),
        )
        # Layouts used by n_in == 1 steps need block-major (n_blk, n_sbox, n_j);
        # layouts used by n_in > 1 steps need row-major (n_sbox, n_blk, n_j)
        # so sources_blk reads contiguous SIMD vectors along m!
        self._single_in_layouts: list[int] = sorted(
            {s.layout for s in plan.steps if s.n_in == 1}
        )
        self._multi_in_layouts: list[int] = sorted(
            {s.layout for s in plan.steps if s.n_in > 1}
        )
        self._src_blk: dict[int, np.ndarray] = {
            lid: aligned_empty(
                (
                    plan.layouts[lid].idx.shape[0],
                    plan.n_sbox,
                    plan.layouts[lid].idx.shape[1],
                ),
                real,
            )
            for lid in self._single_in_layouts
        }
        self._src_row: dict[int, np.ndarray] = {
            lid: aligned_empty(
                (
                    plan.n_sbox,
                    plan.layouts[lid].idx.shape[0],
                    plan.layouts[lid].idx.shape[1],
                ),
                real,
            )
            for lid in self._multi_in_layouts
        }
        # Extra `tile` dummy rows hold padded tail rows (weight 0, distinct idx).
        self._n_tpad = plan.n_tbox + tile
        self._u = aligned_empty((plan.n_panel, self._n_tpad, plan.width), real)
        self._x = aligned_empty((max(n_x, 1),), real)
        self._y = aligned_empty((max(n_y, 1),), real)
        self._pan_idx = np.ascontiguousarray(
            plan.tgt_position // plan.width, dtype=np.int32
        )
        self._lane_idx = np.ascontiguousarray(
            plan.tgt_position % plan.width, dtype=np.int32
        )

        # Build pre-bound step calls; all step kernels read/write fixed runner
        # buffers, so EVERY call in the body is bound once at init time!
        par_arr = plan.n_sbox * plan.parts * plan.n_src >= _PAR_MIN_COPY_ELEMS
        par_fin = plan.n_tbox * plan.parts * plan.n_tgt >= _PAR_MIN_COPY_ELEMS
        self._arrange = native_c_fold_kernel(
            "arrange", real.str, tile, parallel=par_arr
        )
        self._arrange_blk = native_c_fold_kernel(
            "arrange_blk", real.str, tile, parallel=par_arr
        )
        self._finish_p = native_c_fold_kernel(
            "finish_p", real.str, tile, (("width", plan.width),), parallel=par_fin
        )
        self._calls: list[Any] = []
        self._bound_args: list[dict[str, Any]] = []
        for step, first, last in batches:
            n = last - first
            lay = plan.layouts[step.layout].idx
            n_blk, n_j = lay.shape
            n_pan, width = plan.n_panel, plan.width
            par_prod = (
                n * step.n_out * n_pan * n_j * width >= _PAR_MIN_PROD_OPS
            )
            if step.n_in > 1:
                x_view = self._x[: n * step.n_in * n_blk * n_j].reshape(
                    step.n_in, n_blk, n, n_j
                )
                par_src = n * step.n_in * n_blk * n_j >= _PAR_MIN_SOURCES_ELEMS
                src_k = native_c_fold_kernel(
                    "sources_blk",
                    real.str,
                    tile,
                    (("n_in", step.n_in),),
                    parallel=par_src,
                )
                src_args = {
                    "src": self._src_row[step.layout],
                    "in_box": _padded_rows(step.in_box, first, last, "copy"),
                    "in_wt": _padded_rows(step.in_wt, first, last, "zero"),
                    "in_sgn": step.in_sgn,
                    "x": x_view,
                }
                self._calls.append(src_k.bind(**src_args))
                self._bound_args.append(src_args)

                x_flat = x_view.reshape(step.n_in * n_blk, n, n_j)
                prod_k = native_c_fold_kernel(
                    "products_direct",
                    real.str,
                    tile,
                    (("width", width),),
                    parallel=par_prod,
                )
                prod_args = {
                    "x": x_flat,
                    "x_blk": step.x_blk,
                    "t_pan": step.t_pan,
                    "out_box": _padded_distinct_boxes(
                        step.out_box, first, last, plan.n_tbox
                    ),
                    "out_wt": _padded_rows(step.out_wt, first, last, "zero"),
                    "u": self._u,
                }
                self._calls.append(prod_k.bind(**prod_args))
                self._bound_args.append(prod_args)
            elif step.n_out == 1:
                x_row = _padded_rows(step.in_box, first, last, "copy")[:, 0]
                prod_k = native_c_fold_kernel(
                    "products_indexed_direct",
                    real.str,
                    tile,
                    (("width", width),),
                    parallel=par_prod,
                )
                prod_args = {
                    "x": self._src_blk[step.layout],
                    "x_row": np.ascontiguousarray(x_row, dtype=np.int32),
                    "x_blk": step.x_blk,
                    "t_pan": step.t_pan,
                    "out_box": _padded_distinct_boxes(
                        step.out_box, first, last, plan.n_tbox
                    ),
                    "out_wt": _padded_rows(step.out_wt, first, last, "zero"),
                    "u": self._u,
                }
                self._calls.append(prod_k.bind(**prod_args))
                self._bound_args.append(prod_args)
            else:
                x_row = _padded_rows(step.in_box, first, last, "copy")[:, 0]
                y_view = self._y[: n * step.n_out * n_pan * width].reshape(
                    step.n_out * n_pan, n, width
                )
                prod_k = native_c_fold_kernel(
                    "products_indexed_scatter",
                    real.str,
                    tile,
                    (("width", width),),
                    parallel=par_prod,
                )
                prod_args = {
                    "x": self._src_blk[step.layout],
                    "x_row": np.ascontiguousarray(x_row, dtype=np.int32),
                    "x_blk": step.x_blk,
                    "t_pan": step.t_pan,
                    "y": y_view,
                }
                self._calls.append(prod_k.bind(**prod_args))
                self._bound_args.append(prod_args)

                m0, m1 = np.searchsorted(step.out_row, (first, last)).tolist()
                par_tgt = (
                    (m1 - m0) * n_pan * width * step.n_out
                    >= _PAR_MIN_TARGETS_ELEMS
                )
                tgt_k = native_c_fold_kernel(
                    "targets_p",
                    real.str,
                    tile,
                    (("n_out", step.n_out), ("width", width)),
                    parallel=par_tgt,
                )
                tgt_args = {
                    "n_pan_f": n_pan,
                    "y": y_view.reshape(step.n_out, n_pan, n, width),
                    "out_row": np.ascontiguousarray(
                        step.out_row[m0:m1] - np.int32(first), dtype=np.int32
                    ),
                    "out_slot": np.ascontiguousarray(
                        step.out_slot[m0:m1], dtype=np.int32
                    ),
                    "out_wt": np.ascontiguousarray(
                        step.out_wt[m0:m1], dtype=real
                    ),
                    "out_sgn": _slot_signs(plan, step.n_out),
                    "out_box": np.ascontiguousarray(
                        step.out_box[m0:m1], dtype=np.int32
                    ),
                    "u": self._u,
                }
                self._calls.append(tgt_k.bind(**tgt_args))
                self._bound_args.append(tgt_args)

        #: Bound single-RHS fast path (zero per-call argument validation).
        self._edge: tuple[np.ndarray, np.ndarray, list[Any], Any] | None = None
        n_in, n_out = plan.parts * plan.n_src, plan.parts * plan.n_tgt
        n_box = max(plan.n_sbox * n_in, plan.n_tbox * n_out)
        if 0 < n_box * real.itemsize <= COPY_BYTES and plan.steps:
            a = aligned_empty((plan.n_sbox, 1, n_in), real)
            b = aligned_empty((plan.n_tbox, 1, n_out), real)
            arr_calls = [
                self._arrange_blk.bind(
                    src=a, rhs=0, idx=plan.layouts[lid].idx, out=self._src_blk[lid]
                )
                for lid in self._single_in_layouts
            ] + [
                self._arrange.bind(
                    src=a, rhs=0, idx=plan.layouts[lid].idx, out=self._src_row[lid]
                )
                for lid in self._multi_in_layouts
            ]
            fin_call = self._finish_p.bind(
                u=self._u,
                pan_idx=self._pan_idx,
                lane_idx=self._lane_idx,
                rhs=0,
                out=b,
            )
            self._edge = a, b, arr_calls, fin_call

    def _run_u_for_rhs(self, src: np.ndarray, rhs: int) -> None:
        """Populate ``self._u`` for right-hand side *rhs* of *src*."""
        if self._edge is not None:
            a, _, arr_calls, _ = self._edge
            np.copyto(a[:, 0], src[:, rhs])
            for call in arr_calls:
                call()
        else:
            plan = self.plan
            for lid in self._single_in_layouts:
                self._arrange_blk(
                    src=src,
                    rhs=rhs,
                    idx=plan.layouts[lid].idx,
                    out=self._src_blk[lid],
                )
            for lid in self._multi_in_layouts:
                self._arrange(
                    src=src,
                    rhs=rhs,
                    idx=plan.layouts[lid].idx,
                    out=self._src_row[lid],
                )
        if self._u.nbytes < _PAR_MIN_ZERO_BYTES:
            self._u.fill(0)
        else:
            zero_array_native_c(self._u)
        for call in self._calls:
            call()

    def run_to_panel_u(self, src_2d: np.ndarray) -> np.ndarray:
        """Apply single-RHS *src_2d* ``(n_sbox, n_src_real)`` into ``self._u``.

        Returns the runner's panel-major accumulator ``(n_panel, n_tpad, width)``
        without copying into output mode order (caller must consume before the
        next call on this plan).
        """
        if not self.plan.steps:
            self._u.fill(0)
            return self._u
        self._run_u_for_rhs(src_2d[:, None, :], 0)
        return self._u

    def run(self, src: np.ndarray, out: np.ndarray) -> None:
        """Apply to real views of the modes, axes (box, right-hand side, mode)."""
        if not self.plan.steps:
            out[...] = 0
            return
        for rhs in range(src.shape[1]):
            self._run_u_for_rhs(src, rhs)
            if self._edge is not None:
                _, b, _, fin_call = self._edge
                fin_call()
                np.copyto(out[:, rhs], b[:, 0])
            else:
                self._finish_p(
                    u=self._u,
                    pan_idx=self._pan_idx,
                    lane_idx=self._lane_idx,
                    rhs=rhs,
                    out=out,
                )


class OpenCLRunner:
    """The launches of a plan in one OpenCL context.

    The arrays of the plan are copied to the device once. Work arrays live for
    one apply and come from the caller's allocator.
    """

    def __init__(self, plan: List1FoldPlan, queue: Any, kind: str, wg: int) -> None:
        import pyopencl.array as cla

        self.plan = plan
        self._tile = _DEVICE_TILE_ROWS[plan.width]
        # The work groups of the products have one tile of rows and one panel.
        self._wg = 32 if kind == "gpu" and wg >= self._tile * plan.width else 1
        batches, self._n_x, self._n_y = _batches(
            plan,
            self._tile,
            lambda s: _DEVICE_BATCH_BYTES // max(1, _row_bytes(plan, s)),
        )
        held: dict[int, tuple[np.ndarray, Any]] = {}

        def move(arr: np.ndarray) -> Any:
            if id(arr) not in held:
                # The host array is kept, so that its id is not used again.
                held[id(arr)] = (
                    arr,
                    cla.to_device(queue, np.ascontiguousarray(arr)),
                )
            return held[id(arr)][1]

        self._held = held
        self._idx = [move(lay.idx) for lay in plan.layouts]
        self._position = move(plan.tgt_position)
        self._calls = [
            (step.layout, _batch_calls(plan, step, first, last, move))
            for step, first, last in batches
        ]
        self._table_devs: list[tuple[np.ndarray, Any]] = [
            (arr, move(arr)) for arr in plan._packed_tables
        ]
        self.device_bytes = sum(int(dev.nbytes) for _, dev in held.values())
        self._table_version = plan._table_version
        self._last_ev: Any = None

    def _sync_tables_if_needed(self, queue: Any) -> None:
        """Re-upload ``t_pan`` device buffers after in-place table updates."""
        if self._table_version == self.plan._table_version:
            return
        if self._last_ev is not None:
            self._last_ev.wait()
            self._last_ev = None
        for arr, dev in self._table_devs:
            dev.set(np.ascontiguousarray(arr), queue=queue)
        self._table_version = self.plan._table_version

    def _launch(
        self, kind: str, queue: Any, evt: Any, sizes: Any = (), **args: Any
    ) -> Any:
        sched = list1_fold_schedule(
            kind,
            self.plan.real_dtype.str,
            target="opencl",
            rows=self._tile,
            wg=self._wg,
            sizes=sizes,
        )
        return sched.launch(
            queue,
            wait_for=evt,
            checking_once=_CHECK_ONCE[kind],
            auto_events=True,
            **args,
        )

    def run(
        self, queue: Any, src: Any, out: Any, *, allocator: Any, wait_for: Any
    ) -> Any:
        """Apply to device arrays with axes (box, right-hand side, mode)."""
        import pyopencl as cl
        import pyopencl.array as cla

        self._sync_tables_if_needed(queue)
        plan, real = self.plan, self.plan.real_dtype
        if plan.parts == 2:
            src, out = src.view(real), out.view(real)

        def empty(n: int) -> Any:
            return cla.empty(queue, (max(n, 1),), dtype=real, allocator=allocator)

        n_u = plan.n_panel * plan.width
        sizes = [plan.n_sbox * lay.idx.size for lay in plan.layouts]
        bufs = [empty(n) for n in sizes]
        work = {
            "x": empty(self._n_x),
            "y": empty(self._n_y),
            "u": empty(plan.n_tbox * n_u),
        }
        evt = cl.enqueue_marker(queue, wait_for=list(wait_for or ()))
        for rhs in range(int(src.shape[1])):
            for lay, idx, buf, n in zip(
                plan.layouts, self._idx, bufs, sizes, strict=True
            ):
                block = buf[:n].reshape(plan.n_sbox, *lay.idx.shape)
                evt = self._launch(
                    "arrange", queue, [evt], src=src, rhs=rhs, idx=idx, out=block
                )
            fill = work["u"]
            evt = cl.enqueue_fill_buffer(
                queue, fill.base_data, real.type(0), fill.offset, fill.nbytes, [evt]
            )
            for lay_id, calls in self._calls:
                work["src"] = bufs[lay_id]
                for kind, consts, args in calls:
                    evt = self._launch(
                        kind, queue, [evt], consts, **_with_work(args, work)
                    )
            if plan.n_tbox and plan.n_tgt:
                evt = self._launch(
                    "finish",
                    queue,
                    [evt],
                    n_tb_f=plan.n_tbox,
                    u=fill[: plan.n_tbox * n_u].reshape(plan.n_tbox, n_u),
                    idx=self._position,
                    rhs=rhs,
                    out=out,
                )
        for arr in (*bufs, *work.values()):
            arr.add_event(evt)
        self._last_ev = evt
        return evt
