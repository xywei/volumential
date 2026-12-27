# SPDX-License-Identifier: MIT
"""Run a :class:`~volumential.fmm.unequal_waves.WavePlan` in C or OpenCL.

The runners share the copies between a solver and dense rows with those of the
symmetric route (:mod:`._unequal_lists_exec`). For each batch they copy the source
boxes into tasks, turn them into waves, shift the waves to the target tasks, turn
these into numbers of the target boxes, and add.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.host import aligned_zeros, host_threads
from volumential._runtime.native_c_backend import (
    NativeCUnavailableError,
    native_c_available,
    zero_array_native_c,
)
from volumential.fmm._unequal_lists_exec import (
    _CHECK_ONCE as _COPY_CHECK_ONCE,
    _DEVICE_TILE_ROWS,
    OpenCLRunner,
    _copies_on_device,
    _group_size,
    _Runner,
)
from volumential.fmm._unequal_lists_kernels import native_c_unequal_kernel
from volumential.fmm._unequal_waves_kernels import (
    native_c_wave_kernel,
    wave_schedule,
)
from volumential.fmm.unequal_waves import WaveFactor


if TYPE_CHECKING:
    from volumential.fmm.unequal_waves import WaveBatch, WavePlan, WaveTables


#: Tasks of a register tile.
TILE_TASKS: int = 6

#: Bytes of the source waves of a batch, for each thread in C and in total on an
#: OpenCL device. The target waves take at most as much.
_WAVE_BYTES: int = 2 * 1024 * 1024
_DEVICE_WAVE_BYTES: int = 64 * 1024 * 1024

#: Index arguments whose values are checked on the first launch only.
_CHECK_ONCE: dict[str, tuple[str, ...]] = {
    "take": ("box", "side", "idx"),
    "factor": ("pan", "pos"),
    "combine": ("blk",),
    "shift": ("row", "src", "ph", "tgt"),
    "add": ("task", "box", "pan", "pos"),
}


def wave_panel_width(dtype: Any) -> int:
    """Return the numbers per panel: 64 bytes, one or two vectors."""
    return 64 // np.dtype(dtype).itemsize


def max_tasks(tables: WaveTables, dtype: Any, *, native_c: bool) -> int:
    """Return the tasks per batch that keep its waves within the byte limits."""
    per_task = 4 * tables.n_wave * tables.width * np.dtype(dtype).itemsize
    budget = _WAVE_BYTES * host_threads() if native_c else _DEVICE_WAVE_BYTES
    return budget // per_task


def _work_sizes(plan: WavePlan) -> dict[str, int]:
    """Return the lengths of the work arrays.

    ``x`` and ``y`` are the dense sources and targets, ``w`` and ``v`` the source and
    target waves, ``a`` and ``b`` hold the tasks between two steps in turn.
    """
    tabs = plan.tables
    size = {"x": plan.n_src * plan.n_in, "y": plan.n_tgt * plan.n_out}
    size |= {"w": 1, "v": 1, "a": 1, "b": 1}
    for batch in plan.batches:
        sides = tabs.sides(plan.kind, batch.axis)
        waves = 4 * tabs.n_wave * tabs.width
        n_src, n_tgt = batch.src_box.size, batch.n_tgt
        size["w"] = max(size["w"], waves * n_src)
        size["v"] = max(size["v"], waves * n_tgt)
        between = [1]
        n_pan = sides[0].index.shape[1] // tabs.width
        for step in sides[0].steps:
            between.append(n_pan * n_src)
            n_pan = step.panels_after(n_pan)
        n_pan = 4 * tabs.n_wave
        for step in sides[1].steps:
            n_pan = step.panels_after(n_pan)
            between.append(n_pan * n_tgt)
        most = max(between) * tabs.width
        size["a"], size["b"] = max(size["a"], most), max(size["b"], most)
    return size


def _batch_calls(
    plan: WavePlan, batch: WaveBatch, move: Any, work: dict[str, Any]
) -> list[tuple[str, dict[str, int], dict[str, Any]]]:
    """Return ``(kernel, sizes, arguments)`` for the pairs of *batch*.

    The target waves must be zero before these calls. *move* puts an array where the
    backend can read it.
    """
    tabs, width = plan.tables, plan.tables.width
    send, receive = tabs.sides(plan.kind, batch.axis)
    n_src, n_tgt, n_wave = batch.src_box.size, batch.n_tgt, tabs.n_wave

    def panels(name: str, n_pan: int, n_task: int) -> Any:
        return work[name][: n_pan * n_task * width].reshape(n_pan, n_task, width)

    calls: list[tuple[str, dict[str, int], dict[str, Any]]] = []

    def take_steps(
        steps: Any, name: str, n_pan: int, n_task: int, last: str | None
    ) -> tuple[str, int]:
        """Append the calls of *steps*; return where the result is."""
        for i, step in enumerate(steps):
            new = "b" if name == "a" else "a"
            if last is not None and i == len(steps) - 1:
                new = last
            n_out = step.panels_after(n_pan)
            x, y = panels(name, n_pan, n_task), panels(new, n_out, n_task)
            if isinstance(step, WaveFactor):
                calls.extend(
                    (
                        "factor",
                        {},
                        {
                            "x": x,
                            "pan": move(grp.pan),
                            "pos": move(grp.pos),
                            "val": move(grp.val),
                            "y": y[grp.first : grp.first + len(grp.pan)],
                        },
                    )
                    for grp in step.groups
                )
            else:
                n_blk = n_out // len(step.blk)
                shape = (-1, n_blk, n_task, width)
                args = {"x": x.reshape(shape), "y": y.reshape(shape)}
                args |= {"blk": move(step.blk), "sgn": move(step.sgn)}
                calls.append(("combine", {"terms": step.blk.shape[1]}, args))
            name, n_pan = new, n_out
        return name, n_pan

    n_pan = send.index.shape[1] // width
    calls.append(
        (
            "take",
            {},
            {
                "x": work["x"].reshape(plan.n_src, plan.n_in),
                "box": move(batch.src_box),
                "side": move(batch.src_side),
                "idx": move(send.index_panels),
                "sgn": move(send.sign_panels),
                "y": panels("a", n_pan, n_src),
            },
        )
    )
    take_steps(send.steps, "a", n_pan, n_src, "w")
    shape = (2, n_wave, -1, width)
    w, v = panels("w", 4 * n_wave, n_src), panels("v", 4 * n_wave, n_tgt)
    for half in range(2):
        cut = slice(2 * half * n_wave, 2 * (half + 1) * n_wave)
        calls.append(
            (
                "shift",
                {},
                {
                    "w": w[cut].reshape(shape),
                    "row": move(tabs.rows),
                    "phase": move(tabs.phase),
                    "src": move(batch.src),
                    "ph": move(batch.shift[half]),
                    "tgt": move(batch.tgt),
                    "v": v[cut].reshape(shape),
                },
            )
        )
    name, n_pan = take_steps(receive.steps, "v", 4 * n_wave, n_tgt, None)
    for side, (task, box) in enumerate(batch.receivers):
        if task.size:
            calls.append(
                (
                    "add",
                    {},
                    {
                        "y": panels(name, n_pan, n_tgt),
                        "task": move(task),
                        "box": move(box),
                        "pan": move(receive.panel_of[side]),
                        "pos": move(receive.lane_of[side]),
                        "sgn": move(receive.sign[side]),
                        "out": work["y"].reshape(plan.n_tgt, plan.n_out),
                    },
                )
            )
    return calls


class WaveCRunner(_Runner):
    """The compiled calls of a plan on host arrays."""

    def __init__(self, plan: WavePlan) -> None:
        if not native_c_available():
            raise NativeCUnavailableError(
                "the plane-wave route of List 3 and List 4 needs a C99 compiler"
            )
        self.plan = plan
        dt = plan.dtype
        self._work = {
            name: aligned_zeros((n,), dt) for name, n in _work_sizes(plan).items()
        }
        self._place(np.asarray)
        self._batches = [
            (
                4 * plan.tables.n_wave * batch.n_tgt * plan.tables.width,
                [
                    native_c_wave_kernel(
                        kind, dt.str, TILE_TASKS, plan.tables.width, **sizes
                    ).bind(**args)
                    for kind, sizes, args in _batch_calls(
                        plan, batch, np.asarray, self._work
                    )
                ],
            )
            for batch in plan.batches
        ]
        self._copies = {
            kind: native_c_unequal_kernel(kind, dt.str, 6, 8).checking_once(
                *_COPY_CHECK_ONCE[kind]
            )
            for kind in ("take_modes", "add_modes", "take_nodes", "add_nodes")
        }
        self.matrix_bytes = plan.matrix_bytes
        self.index_bytes = plan.index_bytes
        self.work_bytes = sum(arr.nbytes for arr in self._work.values())

    def _run(self, kind: str, args: dict[str, Any]) -> None:
        self._copies[kind](**args)

    def _zero(self, arr: np.ndarray) -> None:
        zero_array_native_c(arr)

    def _run_pairs(self, i_part: int) -> None:
        for n_wave, calls in self._batches:
            zero_array_native_c(self._work["v"][:n_wave])
            for call in calls:
                call()


class WaveOpenCLRunner(OpenCLRunner):
    """The launches of a plan in one OpenCL context.

    The factors and the index arrays are copied to the device once. The host copy of
    the factors stays, since other solvers may use it.
    """

    def __init__(self, plan: WavePlan, queue: Any) -> None:
        import pyopencl.array as cla

        self.plan = plan
        self._queue = queue
        self._evt = None
        self._wg = _group_size(queue.device)
        self._tile = _DEVICE_TILE_ROWS
        self._work = {
            name: cla.zeros(queue, (n,), dtype=plan.dtype)
            for name, n in _work_sizes(plan).items()
        }
        held, move = _copies_on_device(queue)
        self._place(move)
        self._batches = [
            (
                4 * plan.tables.n_wave * batch.n_tgt * plan.tables.width,
                _batch_calls(plan, batch, move, self._work),
            )
            for batch in plan.batches
        ]
        self.matrix_bytes = 2 * plan.matrix_bytes
        self.index_bytes = plan.index_bytes - plan.matrix_bytes
        self.index_bytes += sum(int(dev.nbytes) for _, dev in held.values())
        self.work_bytes = sum(int(a.nbytes) for a in self._work.values())

    def _run_pairs(self, i_part: int) -> None:
        for n_wave, calls in self._batches:
            self._zero(self._work["v"][:n_wave])
            for kind, sizes, args in calls:
                sched = wave_schedule(
                    kind,
                    self.plan.dtype.str,
                    target="opencl",
                    rows=TILE_TASKS,
                    wg=self._wg,
                    width=self.plan.tables.width,
                    **sizes,
                )
                self._launch(sched, _CHECK_ONCE[kind], args)
