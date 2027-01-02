# SPDX-License-Identifier: MIT
"""Run a :class:`~volumential.fmm.unequal_waves.WavePlan` in C or OpenCL."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.host import host_threads
from volumential._runtime.native_c_backend import zero_array_native_c
from volumential.fmm._unequal_lists_exec import NativeCRunner, OpenCLRunner
from volumential.fmm._unequal_lists_kernels import (
    native_c_wave_kernel,
    wave_schedule,
)
from volumential.fmm.unequal_waves import WaveFactor


if TYPE_CHECKING:
    from volumential.fmm.unequal_waves import WaveBatch, WavePlan, WaveTables

TILE_TASKS: int = 6
_WAVE_BYTES, _DEVICE_WAVE_BYTES = 2 * 1024 * 1024, 64 * 1024 * 1024
_CHECK_ONCE: dict[str, tuple[str, ...]] = {
    "take": ("box", "side", "idx"), "factor": ("pan", "pos"), "combine": ("blk",),
    "shift": ("row", "src", "ph", "tgt"), "add": ("task", "box", "pan", "pos"),
}


def wave_panel_width(dtype: Any) -> int:
    """Return the numbers per panel: 64 bytes, one or two vectors."""
    return 64 // np.dtype(dtype).itemsize


def max_tasks(
    tables: WaveTables, kind: int, dtype: Any, *, native_c: bool
) -> tuple[int, int]:
    """Return the most source and target tasks of a batch within byte limits."""
    budget = (_WAVE_BYTES * host_threads() if native_c else _DEVICE_WAVE_BYTES) // (
        tables.width * np.dtype(dtype).itemsize
    )
    per_axis = [tables.panels(kind, axis) for axis in range(3)]
    n_src, n_tgt = (budget // max(map(max, e)) for e in zip(*per_axis, strict=True))
    return n_src, n_tgt


def _work_sizes(plan: WavePlan) -> dict[str, int]:
    tabs = plan.tables
    size = {
        "x": plan.n_src * plan.n_in, "y": plan.n_tgt * plan.n_out,
        "w": 1, "v": 1, "a": 1, "b": 1,
    }
    for b in plan.batches:
        send, recv = tabs.panels(plan.kind, b.axis)
        ns, nt = b.src_box.size, b.n_tgt
        size["w"] = max(size["w"], send[-1] * tabs.width * ns)
        size["v"] = max(size["v"], recv[0] * tabs.width * nt)
        size["a"] = size["b"] = max(
            size["a"], max(max(send[:-1]) * ns, max(recv[1:]) * nt) * tabs.width
        )
    return size


def _batch_calls(
    plan: WavePlan, batch: WaveBatch, move: Any, work: dict[str, Any]
) -> list[tuple[str, dict[str, int], dict[str, Any]]]:
    tabs, w = plan.tables, plan.tables.width
    send, recv = tabs.sides(plan.kind, batch.axis)
    ns, nt, nw = batch.src_box.size, batch.n_tgt, tabs.n_wave
    calls: list[tuple[str, dict[str, int], dict[str, Any]]] = []

    def pan(name: str, npan: int, ntask: int) -> Any:
        return work[name][: npan * ntask * w].reshape(npan, ntask, w)

    def run_steps(steps: Any, name: str, npan: int, ntask: int, last: str | None):
        for i, step in enumerate(steps):
            alt = "b" if name == "a" else "a"
            nxt = last if (last and i == len(steps) - 1) else alt
            nout = step.panels_after(npan)
            x, y = pan(name, npan, ntask), pan(nxt, nout, ntask)
            if isinstance(step, WaveFactor):
                calls.extend(
                    ("factor", {}, {
                        "x": x, "pan": move(g.pan), "pos": move(g.pos),
                        "val": move(g.val), "y": y[g.first : g.first + len(g.pan)],
                    })
                    for g in step.groups
                )
            else:
                sh = (-1, nout // len(step.blk), ntask, w)
                calls.append(("combine", {"terms": step.blk.shape[1]}, {
                    "x": x.reshape(sh), "y": y.reshape(sh),
                    "blk": move(step.blk), "sgn": move(step.sgn),
                }))
            name, npan = nxt, nout
        return name, npan

    npan = send.index.shape[1] // w
    calls.append(("take", {}, {
        "x": work["x"].reshape(plan.n_src, plan.n_in), "box": move(batch.src_box),
        "side": move(batch.src_side), "idx": move(send.index_panels),
        "sgn": move(send.sign_panels), "y": pan("a", npan, ns),
    }))
    run_steps(send.steps, "a", npan, ns, "w")
    sh = (2, nw, -1, w)
    w_arr, v_arr = pan("w", 4 * nw, ns), pan("v", 4 * nw, nt)
    for half in range(2):
        c = slice(2 * half * nw, 2 * (half + 1) * nw)
        calls.append(("shift", {}, {
            "w": w_arr[c].reshape(sh), "row": move(tabs.rows),
            "phase": move(tabs.phase), "src": move(batch.src),
            "ph": move(batch.shift[half]), "tgt": move(batch.tgt),
            "v": v_arr[c].reshape(sh),
        }))
    name, npan = run_steps(recv.steps, "v", 4 * nw, nt, None)
    for side, (task, box) in enumerate(batch.receivers):
        if task.size:
            calls.append(("add", {}, {
                "y": pan(name, npan, nt), "task": move(task), "box": move(box),
                "pan": move(recv.panel_of[side]), "pos": move(recv.lane_of[side]),
                "sgn": move(recv.sign[side]),
                "out": work["y"].reshape(plan.n_tgt, plan.n_out),
            }))
    return calls


class WaveCRunner(NativeCRunner):
    """Compiled Native-C runner for a plane-wave :class:`WavePlan`."""

    def __init__(self, plan: WavePlan) -> None:
        self._init_c(plan, _work_sizes(plan), "plane-wave")
        dt, w = plan.dtype, plan.tables.width
        self._batches = [
            (4 * plan.tables.n_wave * b.n_tgt * w, [
                native_c_wave_kernel(k, dt.str, TILE_TASKS, w, **sz).bind(**args)
                for k, sz, args in _batch_calls(plan, b, np.asarray, self._work)
            ])
            for b in plan.batches
        ]

    def _run_pairs(self, i_part: int) -> None:
        _ = i_part
        for n_wave, calls in self._batches:
            zero_array_native_c(self._work["v"][:n_wave])
            for call in calls:
                call()


class WaveOpenCLRunner(OpenCLRunner):
    """OpenCL runner for a plane-wave :class:`WavePlan`."""

    def __init__(self, plan: WavePlan, queue: Any) -> None:
        held, move = self._init_opencl(plan, queue, _work_sizes(plan))
        w = plan.tables.width
        self._batches = [
            (4 * plan.tables.n_wave * b.n_tgt * w,
             _batch_calls(plan, b, move, self._work))
            for b in plan.batches
        ]
        self._set_opencl_bytes(plan, held, 2 * plan.matrix_bytes, plan.matrix_bytes)

    def _run_pairs(self, i_part: int) -> None:
        _ = i_part
        for n_wave, calls in self._batches:
            self._zero(self._work["v"][:n_wave])
            for k, sz, args in calls:
                sched = wave_schedule(
                    k, self.plan.dtype.str, target="opencl", rows=TILE_TASKS,
                    wg=self._wg, width=self.plan.tables.width, **sz,
                )
                self._launch(sched, _CHECK_ONCE[k], args)
