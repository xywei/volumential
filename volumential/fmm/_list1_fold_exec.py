# SPDX-License-Identifier: MIT
"""Run a :class:`~volumential.fmm.list1_fold.List1FoldPlan` in C or in OpenCL.

Both runners do the same: sort the source modes, then for each step of the plan
and for a batch of its rows add the sources, multiply, and add to the targets.
They differ in the schedules of the kernels and in the number of rows per batch.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    NativeCUnavailableError,
    native_c_available,
    zero_array_native_c,
)
from volumential.fmm._list1_fold_kernels import (
    list1_fold_schedule,
    native_c_fold_kernel,
)
from volumential.fmm.list1_fold import aligned_empty, parity_sign


if TYPE_CHECKING:
    from volumential.fmm.list1_fold import FoldStep, List1FoldPlan


#: Bytes of row data one thread works on at a time. Measured: smaller chunks lose
#: more to the extra calls than they gain from the cache.
_CHUNK_BYTES: int = 2 * 1024 * 1024

#: Up to this many bytes per right-hand side, the modes are copied to arrays of
#: the runner. The copy is cheaper than the argument checks of an unbound call.
_COPY_BYTES: int = 2 * 1024 * 1024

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
    from loopty.backends.c_isa_simd import detect_host_c_isa

    return 12 if "avx512" in repr(detect_host_c_isa()).lower() else 6


def _host_threads() -> int:
    """Threads that OpenMP uses by default."""
    env = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    affinity = getattr(os, "sched_getaffinity", None)
    return len(affinity(0)) if affinity is not None else os.cpu_count() or 1


def _row_bytes(plan: List1FoldPlan, step: FoldStep) -> int:
    """Bytes of the work arrays per row."""
    n_x = step.n_in * plan.layouts[step.layout].idx.size if step.n_in > 1 else 0
    n_y = step.n_out * plan.n_panel * plan.width
    return (n_x + n_y) * plan.real_dtype.itemsize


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
    """Return ``(kernel, sizes, arguments)`` of the stages of one batch.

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
    """The compiled calls of a plan on host arrays.

    Each batch has a few MB of row data per thread. The stages split their rows
    among the threads in the same way, so a thread finds the rows it wrote in its
    own cache. The calls are bound once: an unbound call checks its arguments
    again, which costs more than the products of a small tree.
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
        threads = _host_threads()
        batches, n_x, n_y = _batches(
            plan,
            tile,
            lambda s: (
                threads
                * max(1, _CHUNK_BYTES // max(1, _row_bytes(plan, s) * tile))
                * tile
            ),
        )
        self._src = [
            aligned_empty((plan.n_sbox, *lay.idx.shape), real)
            for lay in plan.layouts
        ]
        self._u = aligned_empty((plan.n_tbox, plan.n_panel, plan.width), real)
        x, y = aligned_empty((n_x,), real), aligned_empty((n_y,), real)
        held = [*self._src, self._u, x, y]
        self._calls = []
        for step, first, last in batches:
            work = {"x": x, "y": y, "u": self._u.ravel()}
            work["src"] = self._src[step.layout].ravel()
            for kind, sizes, args in _batch_calls(
                plan, step, first, last, np.asarray
            ):
                kern = native_c_fold_kernel(kind, real.str, tile, sizes)
                self._calls.append(kern.bind(**_with_work(args, work)))

        self._arrange = native_c_fold_kernel("arrange", real.str, tile)
        self._finish = native_c_fold_kernel("finish", real.str, tile)
        #: One right-hand side on its way in and out, and the bound calls on it.
        self._edge: tuple[np.ndarray, np.ndarray, list[Any]] | None = None
        n_in, n_out = plan.parts * plan.n_src, plan.parts * plan.n_tgt
        n_box = max(plan.n_sbox * n_in, plan.n_tbox * n_out)
        if 0 < n_box * real.itemsize <= _COPY_BYTES and plan.steps:
            a = aligned_empty((plan.n_sbox, 1, n_in), real)
            b = aligned_empty((plan.n_tbox, 1, n_out), real)
            ends = [k.bind(**kw) for k, kw in self._end_calls(a, b, 0)]
            self._edge = a, b, ends
            held += [a, b]
        self.host_bytes = sum(arr.nbytes for arr in held)

    def _end_calls(
        self, src: np.ndarray, out: np.ndarray, rhs: int
    ) -> list[tuple[NativeCKernel, dict[str, Any]]]:
        """Return the calls that sort the source modes, then the last call."""
        plan = self.plan
        calls: list[tuple[NativeCKernel, dict[str, Any]]] = [
            (self._arrange, {"src": src, "rhs": rhs, "idx": lay.idx, "out": buf})
            for lay, buf in zip(plan.layouts, self._src, strict=True)
        ]
        last = {
            "n_tb_f": plan.n_tbox,
            "u": self._u.reshape(plan.n_tbox, plan.n_panel * plan.width),
            "idx": plan.tgt_position,
            "rhs": rhs,
            "out": out,
        }
        return [*calls, (self._finish, last)]

    def run(self, src: np.ndarray, out: np.ndarray) -> None:
        """Apply to real views of the modes, axes (box, right-hand side, mode)."""
        if not self.plan.steps:
            out[...] = 0
            return
        for rhs in range(src.shape[1]):
            if self._edge is None:
                ends = [partial(k, **kw) for k, kw in self._end_calls(src, out, rhs)]
            else:
                np.copyto(self._edge[0][:, 0], src[:, rhs])
                ends = self._edge[2]
            for call in ends[:-1]:
                call()
            zero_array_native_c(self._u)
            for call in self._calls:
                call()
            ends[-1]()
            if self._edge is not None:
                np.copyto(out[:, rhs], self._edge[1][:, 0])


class OpenCLRunner:
    """The launches of a plan in one OpenCL context.

    The arrays of the plan are copied to the device once. Work arrays live for
    one apply and come from the caller's allocator.
    """

    host_bytes = 0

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

        self._idx = [move(lay.idx) for lay in plan.layouts]
        self._position = move(plan.tgt_position)
        self._calls = [
            (step.layout, _batch_calls(plan, step, first, last, move))
            for step, first, last in batches
        ]
        self.device_bytes = sum(int(dev.nbytes) for _, dev in held.values())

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
        return evt
