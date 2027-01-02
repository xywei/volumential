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
    native_c_unequal_kernel,
    unequal_schedule,
)


if TYPE_CHECKING:
    from volumential.fmm.unequal_lists import PairClass, UnequalListPlan, UnequalPart

_TILE_ROWS, _DEVICE_TILE_ROWS, _DEVICE_WIDTH = 6, 4, 8
_CHUNK_BYTES, _DEVICE_BATCH_BYTES = 1024 * 1024, 128 * 1024 * 1024
_CHECK_ONCE: dict[str, tuple[str, ...]] = {
    "take_modes": ("row",), "add_modes": ("row",), "take_nodes": ("idx",),
    "add_nodes": ("idx",), "sources": ("box", "sym", "idx"), "products": (),
    "targets": ("pair", "sym", "box", "idx"),
}
_COPY_KINDS = ("take_modes", "add_modes", "take_nodes", "add_nodes")


def native_c_panel_width(dtype: Any) -> int:
    """Return the matrix rows per panel for this host: two vectors."""
    return (128 if host_has_avx512() else 64) // np.dtype(dtype).itemsize


def opencl_panel_width() -> int:
    """Return the matrix rows per panel for OpenCL."""
    return _DEVICE_WIDTH


def _padded(n: int, tile: int) -> int:
    return -(-n // tile) * tile


def _batch_size(part: UnequalPart, itemsize: int, budget: int, tile: int) -> int:
    width = part.classes[0].mat.shape[0] * part.classes[0].mat.shape[2]
    return max(1, budget // ((part.n_in + width) * itemsize * tile)) * tile


def _work_sizes(plan: UnequalListPlan, budget: int, tile: int) -> dict[str, int]:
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


def _group_size(device: Any) -> int:
    import pyopencl as cl

    is_gpu = bool(device.type & cl.device_type.GPU)
    return 32 if is_gpu and device.max_work_group_size >= 32 else 1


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
                scale = np.ascontiguousarray(part.mode_scale[start:stop])
                rows.append((lev, start, stop, move(row), move(scale)))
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
        part = self.plan.parts[i_part]
        dense = self._work["y" if back else "x"]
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
        self._pairs, dt = [], plan.dtype
        for part in plan.parts:
            size = _batch_size(part, dt.itemsize, budget, _TILE_ROWS)
            width, bound = part.classes[0].mat.shape[2], []
            for batch in _batches(part, size, _TILE_ROWS):
                calls, n_bytes = _batch_calls(
                    part, batch, _TILE_ROWS, np.asarray, self._work
                )
                bound += [
                    native_c_unequal_kernel(k, dt.str, _TILE_ROWS, width).bind(**a)
                    for k, a in calls
                ]
                self.index_bytes += n_bytes
            self._pairs.append(bound)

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
            k: native_c_unequal_kernel(k, plan.dtype.str, _TILE_ROWS, 8)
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
        self._pairs = [
            [
                call
                for batch in _batches(
                    part,
                    _batch_size(
                        part, plan.dtype.itemsize, _DEVICE_BATCH_BYTES, self._tile
                    ),
                    self._tile,
                )
                for call in _batch_calls(
                    part, batch, self._tile, move, self._work
                )[0]
            ]
            for part in plan.parts
        ]
        mats = {id(c.mat) for p in plan.parts for c in p.classes}
        self._set_opencl_bytes(plan, held, sum(int(held[i][1].nbytes) for i in mats))
        self.plan = replace(
            plan, parts=tuple(_without_matrices(p) for p in plan.parts)
        )

    def _init_opencl(
        self, plan: Any, queue: Any, work_sizes: dict[str, int]
    ) -> tuple[dict[int, tuple[np.ndarray, Any]], Any]:
        import pyopencl.array as cla

        self.plan, self._queue, self._evt = plan, queue, None
        self._wg, self._tile = _group_size(queue.device), _DEVICE_TILE_ROWS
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
