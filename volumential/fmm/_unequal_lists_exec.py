# SPDX-License-Identifier: MIT
"""Unified Native-C and OpenCL runners for symmetric and wave List 3 / List 4."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.host import aligned_zeros, host_has_avx512, host_threads
from volumential._runtime.native_c_backend import (
    NativeCUnavailableError,
    Rows,
    native_c_available,
    zero_array_native_c,
)
from volumential.fmm._unequal_lists_kernels import (
    _COPY_KINDS,
    native_c_unequal_kernel,
    native_c_wave_kernel,
    unequal_schedule,
    wave_schedule,
)
from volumential.fmm.unequal_waves import WaveFactor


if TYPE_CHECKING:
    from volumential.fmm.unequal_lists import PairClass, UnequalListPlan, UnequalPart
    from volumential.fmm.unequal_waves import WaveBatch, WavePlan, WaveTables

TILE_TASKS: int = 6
_TILE_ROWS, _DEVICE_TILE_ROWS, _DEVICE_WIDTH = 6, 4, 8
_CHUNK_BYTES, _DEVICE_BATCH_BYTES = 1024 * 1024, 128 * 1024 * 1024
_WAVE_BYTES, _DEVICE_WAVE_BYTES = 2 * 1024 * 1024, 64 * 1024 * 1024
_CHECK_ONCE: dict[str, tuple[str, ...]] = {
    "take_modes": ("row",), "add_modes": ("row",), "take_nodes": ("idx",),
    "add_nodes": ("idx",), "sources": ("box", "sym", "idx"), "products": (),
    "targets": ("pair", "sym", "box", "idx"), "take": ("box", "side", "idx"),
    "factor": ("pan", "pos"), "combine": ("blk",),
    "shift": ("row", "src", "ph", "tgt"), "add": ("task", "box", "pan", "pos"),
}


def native_c_panel_width(dtype: Any) -> int:
    """Return the matrix rows per panel for this host: two vectors."""
    return (128 if host_has_avx512() else 64) // np.dtype(dtype).itemsize


def opencl_panel_width() -> int:
    """Return the matrix rows per panel for OpenCL."""
    return _DEVICE_WIDTH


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


def _padded(n: int, tile: int) -> int:
    return -(-n // tile) * tile


def _batch_size(part: UnequalPart, itemsize: int, budget: int, tile: int) -> int:
    width = part.classes[0].mat.shape[0] * part.classes[0].mat.shape[2]
    return max(1, budget // ((part.n_in + width) * itemsize * tile)) * tile


def _work_sizes(
    plan: Any, budget: int = 0, tile: int = 0
) -> dict[str, int]:
    if hasattr(plan, "tables"):
        tabs = plan.tables
        sz = {
            "x": plan.n_src * plan.n_in, "y": plan.n_tgt * plan.n_out,
            "w": 1, "v": 1, "a": 1, "b": 1,
        }
        for b in plan.batches:
            send, recv = tabs.panels(plan.kind, b.axis)
            ns, nt = b.src_box.size, b.n_tgt
            sz["w"] = max(sz["w"], send[-1] * tabs.width * ns)
            sz["v"] = max(sz["v"], recv[0] * tabs.width * nt)
            sz["a"] = sz["b"] = max(
                sz["a"], max(max(send[:-1]) * ns, max(recv[1:]) * nt) * tabs.width
            )
        return sz
    size = [1, 1, 1, 1]
    for part in plan.parts:
        n = min(
            _batch_size(part, plan.dtype.itemsize, budget, tile),
            sum(_padded(c.src.size, tile) for c in part.classes),
        )
        mat = part.classes[0].mat
        need = (
            part.n_src * part.n_in, part.n_tgt * part.n_out,
            n * part.n_in, n * mat.shape[0] * mat.shape[2],
        )
        size = [max(a, b) for a, b in zip(size, need, strict=True)]
    return dict(zip(("x", "y", "rows", "prod"), size, strict=True))


def _batches(
    part: UnequalPart, size: int, tile: int
) -> list[list[tuple[PairClass, int, int]]]:
    out: list[list[tuple[PairClass, int, int]]] = [[]]
    room = size
    for cls in part.classes:
        first = 0
        while first < cls.src.size:
            if room == 0:
                out.append([])
                room = size
            last = min(first + room, cls.src.size)
            out[-1].append((cls, first, last))
            room -= _padded(last - first, tile)
            first = last
    return out


def _batch_calls(
    part: UnequalPart, batch: list[tuple[PairClass, int, int]],
    tile: int, move: Any, work: dict[str, Any],
) -> tuple[list[tuple[str, dict[str, Any]]], int]:
    n_pan, _, width = part.classes[0].mat.shape
    n_rows = sum(_padded(last - first, tile) for _, first, last in batch)
    x = work["x"][: part.n_src * part.n_in].reshape(part.n_src, part.n_in)
    y = work["y"][: part.n_tgt * part.n_out].reshape(part.n_tgt, part.n_out)
    rows = work["rows"][: n_rows * part.n_in].reshape(n_rows, part.n_in)
    prod = work["prod"][: n_rows * n_pan * width]
    box, sym = np.zeros(n_rows, np.int32), np.zeros(n_rows, np.int32)
    used, tgts, products, start = [], [], [], 0
    for cls, first, last in batch:
        stop = start + _padded(last - first, tile)
        pairs = np.arange(start, start + last - first)
        box[pairs], sym[pairs] = cls.src[first:last], cls.sym[first:last]
        used.append(pairs)
        tgts.append(cls.tgt[first:last])
        sl = prod[start * n_pan * width : stop * n_pan * width]
        products.append(("products", {
            "x": rows[start:stop], "mat": move(cls.mat),
            "y": sl.reshape(stop - start, n_pan, width),
        }))
        start = stop
    tgt = np.concatenate(tgts)
    order = np.argsort(tgt, kind="stable")
    tgt, pair = tgt[order], np.concatenate(used)[order].astype(np.int32)
    starts = np.flatnonzero(np.r_[True, tgt[1:] != tgt[:-1]])
    offs = np.append(starts, tgt.size).astype(np.int64)
    own = [box, sym, pair, sym[pair], tgt[starts], offs]
    box_b, sym_b, pair_b, psym_b, tgt_b, offs_b = (move(a) for a in own)
    calls = [
        ("sources", {
            "x": x, "box": box_b, "sym": sym_b,
            "idx": move(part.in_idx), "sgn": move(part.in_sgn), "out": rows,
        }),
        *products,
        ("targets", {
            "y": prod.reshape(n_rows, n_pan * width),
            "pair": Rows(pair_b, offsets=offs_b),
            "sym": Rows(psym_b, offsets=offs_b), "box": tgt_b,
            "idx": move(part.out_idx), "sgn": move(part.out_sgn), "out": y,
        }),
    ]
    return calls, sum(a.nbytes for a in own)


def _sym_part_calls(
    plan: UnequalListPlan, budget: int, tile: int, move: Any, work: dict[str, Any]
) -> tuple[list[list[tuple[str, dict[str, Any]]]], int]:
    all_parts, extra_bytes = [], 0
    for part in plan.parts:
        sz = _batch_size(part, plan.dtype.itemsize, budget, tile)
        part_calls = []
        for batch in _batches(part, sz, tile):
            calls, nb = _batch_calls(part, batch, tile, move, work)
            part_calls.extend(calls)
            extra_bytes += nb
        all_parts.append(part_calls)
    return all_parts, extra_bytes


def _wave_batch_calls(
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
            nxt = last if (last and i == len(steps) - 1) else (
                "b" if name == "a" else "a"
            )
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


def _without_matrices(part: UnequalPart) -> UnequalPart:
    none = np.zeros((), dtype=part.in_sgn.dtype)
    return replace(
        part,
        classes=tuple(
            replace(c, mat=np.broadcast_to(none, c.mat.shape)) for c in part.classes
        ),
    )


def _copies_on_device(queue: Any) -> tuple[dict[int, tuple[np.ndarray, Any]], Any]:
    import pyopencl.array as cla

    held: dict[int, tuple[np.ndarray, Any]] = {}

    def move(arr: np.ndarray) -> Any:
        if id(arr) not in held:
            held[id(arr)] = (arr, cla.to_device(queue, np.ascontiguousarray(arr)))
        return held[id(arr)][1]

    return held, move


class _Runner:
    """Shared execution lifecycle for symmetric and plane-wave List 3 / List 4."""

    plan: Any
    matrix_bytes: int
    index_bytes: int
    work_bytes: int
    _work: dict[str, Any]
    _node_idx: list[Any]
    _mode_rows: list[list[tuple[int, int, int, Any, Any]]]

    def _place(self, move: Any) -> None:
        self._node_idx = [move(p.node_idx) for p in self.plan.parts]
        self._mode_rows = []
        for part in self.plan.parts:
            stop, rows = 0, []
            for lev, row in part.mode_rows:
                start, stop = stop, stop + row.size
                rows.append((
                    lev, start, stop, move(row),
                    move(np.ascontiguousarray(part.mode_scale[start:stop])),
                ))
            self._mode_rows.append(rows)

    def _run(self, kind: str, args: dict[str, Any]) -> None:
        raise NotImplementedError

    def _zero(self, arr: Any) -> None:
        raise NotImplementedError

    def _run_pairs(self, i_part: int) -> None:
        raise NotImplementedError

    def _copy(
        self, i_part: int, data: Any, rhs: int, *, modes: bool, back: bool
    ) -> None:
        part, dense = self.plan.parts[i_part], self._work["y" if back else "x"]
        if modes:
            n_m, n_b = part.n_out if back else part.n_in, part.mode_scale.size
            kind = "add_modes" if back else "take_modes"
            for i, arrs in enumerate(data):
                for lev, st, sp, row, scale in self._mode_rows[i_part]:
                    a, b = i * n_b + st, i * n_b + sp
                    rows = dense[a * n_m : b * n_m].reshape(b - a, n_m)
                    arr = arrs[lev]
                    arr = arr if arr.ndim > 2 else arr.reshape(*arr.shape, 1)
                    io = {"y": rows, "dst": arr} if back else {
                        "src": arr, "out": rows,
                    }
                    self._run(kind, {**io, "rhs": rhs, "row": row, "wt": scale})
            return
        n_b, n_q = part.node_idx.shape
        kind = "add_nodes" if back else "take_nodes"
        for i, val in enumerate(data):
            rows = dense[i * n_b * n_q : (i + 1) * n_b * n_q].reshape(n_b, n_q)
            arr = val if val.ndim > 1 else val.reshape(val.shape[0], 1)
            io = {"y": rows, "pot": arr} if back else {"src": arr, "out": rows}
            self._run(kind, {**io, "rhs": rhs, "idx": self._node_idx[i_part]})

    def apply(self, expansions: Any, values: Any, *, n_rhs: int = 1) -> None:
        """Add List 3 to *values*, or List 4 to *expansions*."""
        is_l3 = self.plan.kind == 3
        for rhs in range(n_rhs):
            src_a, dst_a = (expansions, values) if is_l3 else (values, expansions)
            for i, part in enumerate(self.plan.parts):
                self._copy(i, src_a, rhs, modes=is_l3, back=False)
                self._zero(self._work["y"][: part.n_tgt * part.n_out])
                self._run_pairs(i)
                self._copy(i, dst_a, rhs, modes=not is_l3, back=True)


class NativeCRunner(_Runner):
    """Compiled Native-C runner for a symmetric :class:`UnequalListPlan`."""

    def __init__(self, plan: UnequalListPlan) -> None:
        budget = _CHUNK_BYTES * host_threads()
        self._init_c(plan, _work_sizes(plan, budget, _TILE_ROWS), "symmetric")
        part_calls, extra = _sym_part_calls(
            plan, budget, _TILE_ROWS, np.asarray, self._work
        )
        self.index_bytes += extra
        dt = plan.dtype
        self._pairs = [
            [
                native_c_unequal_kernel(
                    k, dt.str, _TILE_ROWS, part.classes[0].mat.shape[2]
                ).bind(**a)
                for k, a in calls
            ]
            for part, calls in zip(plan.parts, part_calls, strict=True)
        ]

    def _init_c(
        self, plan: Any, work_sizes: dict[str, int], route_label: str
    ) -> None:
        if not native_c_available():
            raise NativeCUnavailableError(
                f"the {route_label} route of List 3 and List 4 needs a C99 compiler"
            )
        self.plan = plan
        self._work = {
            name: aligned_zeros((n,), plan.dtype) for name, n in work_sizes.items()
        }
        self._place(np.asarray)
        self._copies = {
            k: native_c_unequal_kernel(k, plan.dtype.str)
            .checking_once(*_CHECK_ONCE[k])
            for k in _COPY_KINDS
        }
        self.matrix_bytes, self.index_bytes = plan.matrix_bytes, plan.index_bytes
        self.work_bytes = sum(a.nbytes for a in self._work.values())

    def _run(self, kind: str, args: dict[str, Any]) -> None:
        self._copies[kind](**args)

    def _zero(self, arr: np.ndarray) -> None:
        zero_array_native_c(arr)

    def _run_pairs(self, i_part: int) -> None:
        for call in self._pairs[i_part]:
            call()


class OpenCLRunner(_Runner):
    """OpenCL runner for a symmetric :class:`UnequalListPlan`."""

    def __init__(self, plan: UnequalListPlan, queue: Any) -> None:
        held, move = self._init_opencl(
            plan, queue, _work_sizes(plan, _DEVICE_BATCH_BYTES, _DEVICE_TILE_ROWS)
        )
        self._pairs, _ = _sym_part_calls(
            plan, _DEVICE_BATCH_BYTES, self._tile, move, self._work
        )
        mats = {id(c.mat) for p in plan.parts for c in p.classes}
        self._set_opencl_bytes(plan, held, sum(int(held[i][1].nbytes) for i in mats))
        self.plan = replace(
            plan, parts=tuple(_without_matrices(p) for p in plan.parts)
        )

    def _init_opencl(
        self, plan: Any, queue: Any, work_sizes: dict[str, int]
    ) -> tuple[dict[int, tuple[np.ndarray, Any]], Any]:
        import pyopencl as cl
        import pyopencl.array as cla

        self.plan, self._queue, self._evt = plan, queue, None
        dev = queue.device
        is_gpu = bool(dev.type & cl.device_type.GPU)
        self._wg = 32 if is_gpu and dev.max_work_group_size >= 32 else 1
        self._tile = _DEVICE_TILE_ROWS
        self._work = {
            name: cla.zeros(queue, (n,), dtype=plan.dtype)
            for name, n in work_sizes.items()
        }
        held, move = _copies_on_device(queue)
        self._place(move)
        self.work_bytes = sum(int(a.nbytes) for a in self._work.values())
        return held, move

    def _set_opencl_bytes(
        self, plan: Any, held: dict[int, tuple[np.ndarray, Any]],
        matrix_bytes: int, sub_bytes: int | None = None,
    ) -> None:
        self.matrix_bytes = matrix_bytes
        self.index_bytes = (
            plan.index_bytes - (matrix_bytes if sub_bytes is None else sub_bytes)
            + sum(int(d.nbytes) for _, d in held.values())
        )

    def _run(self, kind: str, args: dict[str, Any]) -> None:
        sched = unequal_schedule(
            kind, self.plan.dtype.str, target="opencl", rows=self._tile,
            wg=self._wg, width=_DEVICE_WIDTH if kind == "products" else 8,
        )
        self._launch(sched, _CHECK_ONCE[kind], args)

    def _launch(
        self, sched: Any, check_once: tuple[str, ...], args: dict[str, Any]
    ) -> None:
        self._evt = sched.launch(
            self._queue, wait_for=None if self._evt is None else [self._evt],
            checking_once=check_once, auto_events=True, **args,
        )

    def _zero(self, arr: Any) -> None:
        import pyopencl as cl

        self._evt = cl.enqueue_fill_buffer(
            self._queue, arr.base_data, self.plan.dtype.type(0),
            arr.offset, arr.nbytes, None if self._evt is None else [self._evt],
        )

    def _run_pairs(self, i_part: int) -> None:
        for kind, args in self._pairs[i_part]:
            self._run(kind, args)

    def run(
        self, queue: Any, expansions: Any, values: Any, *, wait_for: Any = None
    ) -> Any:
        """Like :meth:`apply`, on device arrays. Return the last event."""
        import pyopencl as cl

        self._queue = queue
        self._evt = cl.enqueue_marker(queue, wait_for=list(wait_for or ()))
        self.apply(expansions, values)
        evt, self._evt = self._evt, None
        for arrs in [values] if self.plan.kind == 3 else expansions:
            for arr in arrs:
                arr.add_event(evt)
        return evt


class WaveCRunner(NativeCRunner):
    """Compiled Native-C runner for a plane-wave :class:`WavePlan`."""

    def __init__(self, plan: WavePlan) -> None:
        self._init_c(plan, _work_sizes(plan), "plane-wave")
        dt, w = plan.dtype, plan.tables.width
        self._batches = [
            (4 * plan.tables.n_wave * b.n_tgt * w, [
                native_c_wave_kernel(k, dt.str, TILE_TASKS, w, **sz).bind(**args)
                for k, sz, args in _wave_batch_calls(plan, b, np.asarray, self._work)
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
             _wave_batch_calls(plan, b, move, self._work))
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
