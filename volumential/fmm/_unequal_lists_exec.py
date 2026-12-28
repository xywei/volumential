# SPDX-License-Identifier: MIT
"""Run a :class:`~volumential.fmm.unequal_lists.UnequalListPlan` in C or OpenCL.

Both runners do the same: copy the boxes that take part into dense rows, then for
each batch of pairs pack the sources, multiply the rows of each class by its matrix,
and add to the targets, and at the end add the dense target rows to the solver's
arrays. They differ in the schedules of the kernels and in the pairs per batch.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.host import (
    aligned_zeros,
    host_has_avx512,
    host_threads,
)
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
    from volumential.fmm.unequal_lists import (
        PairClass,
        UnequalListPlan,
        UnequalPart,
    )


#: Rows of a register tile in C. Two vectors of lanes times six rows fill the
#: registers of AVX2 and get close to the peak of AVX-512 as well.
_TILE_ROWS: int = 6

#: Bytes of packed rows and products one thread works on at a time.
_CHUNK_BYTES: int = 1024 * 1024

#: Bytes of packed rows and products in one OpenCL launch.
_DEVICE_BATCH_BYTES: int = 128 * 1024 * 1024

#: Rows of a tile and matrix rows per panel in the OpenCL schedules.
_DEVICE_TILE_ROWS: int = 4
_DEVICE_WIDTH: int = 8

#: Index arguments whose values are checked on the first launch only.
_CHECK_ONCE: dict[str, tuple[str, ...]] = {
    "take_modes": ("row",),
    "add_modes": ("row",),
    "take_nodes": ("idx",),
    "add_nodes": ("idx",),
    "sources": ("box", "sym", "idx"),
    "products": (),
    "targets": ("pair", "sym", "box", "idx"),
}


def native_c_panel_width(dtype: Any) -> int:
    """Return the matrix rows per panel for this host: two vectors."""
    return (128 if host_has_avx512() else 64) // np.dtype(dtype).itemsize


def opencl_panel_width() -> int:
    """Return the matrix rows per panel for OpenCL."""
    return _DEVICE_WIDTH


def _padded(n: int, tile: int) -> int:
    return -(-n // tile) * tile


def _batch_size(part: UnequalPart, itemsize: int, budget: int, tile: int) -> int:
    """Return the pairs per batch, whole tiles, for *budget* bytes of rows."""
    width = part.classes[0].mat.shape[0] * part.classes[0].mat.shape[2]
    row_bytes = (part.n_in + width) * itemsize
    return max(1, budget // (row_bytes * tile)) * tile


def _work_sizes(plan: UnequalListPlan, budget: int, tile: int) -> tuple[int, ...]:
    """Return the lengths of the four work arrays that serve all parts.

    These are the dense sources, the dense targets, the packed rows and the
    products.
    """
    size = [1, 1, 1, 1]
    for part in plan.parts:
        n = _batch_size(part, plan.dtype.itemsize, budget, tile)
        n = min(n, sum(_padded(c.src.size, tile) for c in part.classes))
        mat = part.classes[0].mat
        need = (
            part.n_src * part.n_in,
            part.n_tgt * part.n_out,
            n * part.n_in,
            n * mat.shape[0] * mat.shape[2],
        )
        size = [max(a, b) for a, b in zip(size, need, strict=True)]
    return tuple(size)


def _batches(
    part: UnequalPart, size: int, tile: int
) -> list[list[tuple[PairClass, int, int]]]:
    """Split the pairs of a part into batches of at most *size* rows.

    A batch is a list of ``(class, first pair, last pair)``. Small classes share
    a batch, a large one takes several. *size* is a multiple of *tile*, and each
    piece is filled up to whole tiles.
    """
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
    part: UnequalPart,
    batch: list[tuple[PairClass, int, int]],
    tile: int,
    move: Any,
    work: dict[str, Any],
) -> tuple[list[tuple[str, dict[str, Any]]], int]:
    """Return ``(kernel, arguments)`` for the pairs of *batch*, and index bytes.

    All pairs are packed in one call and added to their targets in one call. In
    between there is one product per class. *move* puts an array where the backend
    can read it. The rows that fill up a tile are copies of the first pair: they
    are multiplied, but not used.
    """
    n_pan, _, width = part.classes[0].mat.shape
    n_rows = sum(_padded(last - first, tile) for _, first, last in batch)
    x = work["x"][: part.n_src * part.n_in].reshape(part.n_src, part.n_in)
    y = work["y"][: part.n_tgt * part.n_out].reshape(part.n_tgt, part.n_out)
    rows = work["rows"][: n_rows * part.n_in].reshape(n_rows, part.n_in)
    prod = work["prod"][: n_rows * n_pan * width]

    box = np.zeros(n_rows, dtype=np.int32)
    sym = np.zeros(n_rows, dtype=np.int32)
    used, tgts, products = [], [], []
    start = 0
    for cls, first, last in batch:
        stop = start + _padded(last - first, tile)
        pairs = np.arange(start, start + last - first)
        box[pairs], sym[pairs] = cls.src[first:last], cls.sym[first:last]
        used.append(pairs)
        tgts.append(cls.tgt[first:last])
        part_prod = prod[start * n_pan * width : stop * n_pan * width]
        products.append(
            (
                "products",
                {
                    "x": rows[start:stop],
                    "mat": move(cls.mat),
                    "y": part_prod.reshape(stop - start, n_pan, width),
                },
            )
        )
        start = stop

    tgt = np.concatenate(tgts)
    order = np.argsort(tgt, kind="stable")
    tgt = tgt[order]
    pair = np.concatenate(used)[order].astype(np.int32)
    starts = np.flatnonzero(np.r_[True, tgt[1:] != tgt[:-1]])
    offs = np.append(starts, tgt.size).astype(np.int64)
    own = [box, sym, pair, sym[pair], tgt[starts], offs]
    box_b, sym_b, pair_b, pair_sym_b, tgt_b, offs_b = (move(arr) for arr in own)
    calls = [
        (
            "sources",
            {
                "x": x,
                "box": box_b,
                "sym": sym_b,
                "idx": move(part.in_idx),
                "sgn": move(part.in_sgn),
                "out": rows,
            },
        ),
        *products,
        (
            "targets",
            {
                "y": prod.reshape(n_rows, n_pan * width),
                "pair": Rows(pair_b, offsets=offs_b),
                "sym": Rows(pair_sym_b, offsets=offs_b),
                "box": tgt_b,
                "idx": move(part.out_idx),
                "sgn": move(part.out_sgn),
                "out": y,
            },
        ),
    ]
    return calls, sum(arr.nbytes for arr in own)


def _without_matrices(part: UnequalPart) -> UnequalPart:
    """Return *part* with matrices that have a shape, but no memory of their own."""
    none = np.zeros((), dtype=part.in_sgn.dtype)
    return replace(
        part,
        classes=tuple(
            replace(c, mat=np.broadcast_to(none, c.mat.shape)) for c in part.classes
        ),
    )


def _with_rhs_axis(arr: Any) -> Any:
    """Return *arr* with a last axis for right-hand sides."""
    return arr if arr.ndim > 2 else arr.reshape(*arr.shape, 1)


class _Runner:
    """What both backends share: the order of the calls of one apply.

    A subclass provides ``_run(kernel, arguments)``, ``_zero(array)``,
    ``_run_pairs(part number)`` and the work arrays.
    """

    plan: UnequalListPlan
    matrix_bytes: int
    index_bytes: int
    work_bytes: int
    _work: dict[str, Any]
    _node_idx: list[Any]
    _mode_rows: list[list[tuple[int, int, int, Any, Any]]]

    def _place(self, move: Any) -> None:
        """Keep the index arrays of the copies where the backend can read them."""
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

    def _copy_modes(self, i_part: int, levels: Any, rhs: int, *, back: bool) -> None:
        part = self.plan.parts[i_part]
        n_mode = part.n_out if back else part.n_in
        dense = self._work["y" if back else "x"]
        n_box = part.mode_scale.size
        for i, arrs in enumerate(levels):
            for lev, start, stop, row, scale in self._mode_rows[i_part]:
                a, b = i * n_box + start, i * n_box + stop
                rows = dense[a * n_mode : b * n_mode].reshape(b - a, n_mode)
                args = {"rhs": rhs, "row": row, "wt": scale}
                arr = _with_rhs_axis(arrs[lev])
                if back:
                    self._run("add_modes", {"y": rows, "dst": arr, **args})
                else:
                    self._run("take_modes", {"src": arr, "out": rows, **args})

    def _copy_nodes(self, i_part: int, values: Any, rhs: int, *, back: bool) -> None:
        part = self.plan.parts[i_part]
        n_box, n_node = part.node_idx.shape
        dense = self._work["y" if back else "x"]
        for i, val in enumerate(values):
            rows = dense[i * n_box * n_node : (i + 1) * n_box * n_node]
            rows = rows.reshape(n_box, n_node)
            args = {"rhs": rhs, "idx": self._node_idx[i_part]}
            arr = val if val.ndim > 1 else val.reshape(val.shape[0], 1)
            if back:
                self._run("add_nodes", {"y": rows, "pot": arr, **args})
            else:
                self._run("take_nodes", {"src": arr, "out": rows, **args})

    def apply(self, expansions: Any, values: Any, *, n_rhs: int = 1) -> None:
        """Add List 3 to *values*, or List 4 to *expansions*.

        Both are lists with one entry for real data and with the real and the
        imaginary part for complex data. An entry of *expansions* is a list over
        levels of ``(box, mode[, rhs])`` arrays, an entry of *values* is a
        ``(point[, rhs])`` array in tree order.
        """
        for rhs in range(n_rhs):
            for i, part in enumerate(self.plan.parts):
                if self.plan.kind == 3:
                    self._copy_modes(i, expansions, rhs, back=False)
                else:
                    self._copy_nodes(i, values, rhs, back=False)
                self._zero(self._work["y"][: part.n_tgt * part.n_out])
                self._run_pairs(i)
                if self.plan.kind == 3:
                    self._copy_nodes(i, values, rhs, back=True)
                else:
                    self._copy_modes(i, expansions, rhs, back=True)


class NativeCRunner(_Runner):
    """The compiled calls of a plan on host arrays.

    A batch has about one MB of rows per thread, so that packing, product and
    unpacking find their data in the cache. The calls on a batch are bound once,
    since an unbound call checks its arguments again.
    """

    def __init__(self, plan: UnequalListPlan) -> None:
        if not native_c_available():
            raise NativeCUnavailableError(
                "the symmetric route of List 3 and List 4 needs a C99 compiler"
            )
        self.plan = plan
        dt = plan.dtype
        budget = _CHUNK_BYTES * host_threads()
        sizes = _work_sizes(plan, budget, _TILE_ROWS)
        self._work = {
            name: aligned_zeros((n,), dt)
            for name, n in zip(("x", "y", "rows", "prod"), sizes, strict=True)
        }
        self._place(np.asarray)
        self._pairs = []
        self.index_bytes = plan.index_bytes
        for part in plan.parts:
            size = _batch_size(part, dt.itemsize, budget, _TILE_ROWS)
            width = part.classes[0].mat.shape[2]
            bound = []
            for batch in _batches(part, size, _TILE_ROWS):
                calls, n_bytes = _batch_calls(
                    part, batch, _TILE_ROWS, np.asarray, self._work
                )
                bound += [
                    self._kernel(kind, width).bind(**args) for kind, args in calls
                ]
                self.index_bytes += n_bytes
            self._pairs.append(bound)
        self._copies = {
            kind: self._kernel(kind).checking_once(*_CHECK_ONCE[kind])
            for kind in ("take_modes", "add_modes", "take_nodes", "add_nodes")
        }
        self.matrix_bytes = plan.matrix_bytes
        self.work_bytes = sum(arr.nbytes for arr in self._work.values())

    def _kernel(self, kind: str, width: int = 8) -> Any:
        return native_c_unequal_kernel(kind, self.plan.dtype.str, _TILE_ROWS, width)

    def _run(self, kind: str, args: dict[str, Any]) -> None:
        self._copies[kind](**args)

    def _zero(self, arr: np.ndarray) -> None:
        zero_array_native_c(arr)

    def _run_pairs(self, i_part: int) -> None:
        for call in self._pairs[i_part]:
            call()


def _copies_on_device(queue: Any) -> tuple[dict[int, tuple[np.ndarray, Any]], Any]:
    """Return a function that copies an array to the device once, and its copies."""
    import pyopencl.array as cla

    held: dict[int, tuple[np.ndarray, Any]] = {}

    def move(arr: np.ndarray) -> Any:
        if id(arr) not in held:
            # The host array is kept, so that its id is not used again.
            held[id(arr)] = (arr, cla.to_device(queue, np.ascontiguousarray(arr)))
        return held[id(arr)][1]

    return held, move


def _group_size(device: Any) -> int:
    """Return the work items per group: 1 on a CPU, 32 on a GPU."""
    import pyopencl as cl

    is_gpu = bool(device.type & cl.device_type.GPU)
    return 32 if is_gpu and device.max_work_group_size >= 32 else 1


class OpenCLRunner(_Runner):
    """The launches of a plan in one OpenCL context.

    The arrays of the plan are copied to the device once. The work arrays stay on
    the device between two applies.
    """

    def __init__(self, plan: UnequalListPlan, queue: Any) -> None:
        import pyopencl.array as cla

        self.plan = plan
        self._queue = queue
        self._evt: Any = None
        self._wg = _group_size(queue.device)
        self._tile = _DEVICE_TILE_ROWS
        sizes = _work_sizes(plan, _DEVICE_BATCH_BYTES, self._tile)
        self._work = {
            name: cla.zeros(queue, (n,), dtype=plan.dtype)
            for name, n in zip(("x", "y", "rows", "prod"), sizes, strict=True)
        }
        held, move = _copies_on_device(queue)
        self._place(move)
        self._pairs = []
        for part in plan.parts:
            size = _batch_size(
                part, plan.dtype.itemsize, _DEVICE_BATCH_BYTES, self._tile
            )
            calls = []
            for batch in _batches(part, size, self._tile):
                calls += _batch_calls(part, batch, self._tile, move, self._work)[0]
            self._pairs.append(calls)
        mats = {id(c.mat) for p in plan.parts for c in p.classes}
        self.matrix_bytes = sum(int(held[i][1].nbytes) for i in mats)
        self.index_bytes = plan.index_bytes - self.matrix_bytes
        self.index_bytes += sum(int(d.nbytes) for _, d in held.values())
        self.work_bytes = sum(int(a.nbytes) for a in self._work.values())
        # The matrices are on the device now; keep their shapes only.
        self.plan = replace(
            plan, parts=tuple(_without_matrices(p) for p in plan.parts)
        )

    def _run(self, kind: str, args: dict[str, Any]) -> None:
        sched = unequal_schedule(
            kind,
            self.plan.dtype.str,
            target="opencl",
            rows=self._tile,
            wg=self._wg,
            width=_DEVICE_WIDTH if kind == "products" else 8,
        )
        self._launch(sched, _CHECK_ONCE[kind], args)

    def _launch(
        self, sched: Any, check_once: tuple[str, ...], args: dict[str, Any]
    ) -> None:
        self._evt = sched.launch(
            self._queue,
            wait_for=None if self._evt is None else [self._evt],
            checking_once=check_once,
            auto_events=True,
            **args,
        )

    def _zero(self, arr: Any) -> None:
        import pyopencl as cl

        self._evt = cl.enqueue_fill_buffer(
            self._queue,
            arr.base_data,
            self.plan.dtype.type(0),
            arr.offset,
            arr.nbytes,
            None if self._evt is None else [self._evt],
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
