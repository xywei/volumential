# SPDX-License-Identifier: MIT
"""Host Native-C and OpenCL runners for ``List1FoldPlan``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.host import aligned_empty, host_has_avx512, host_threads
from volumential._runtime.native_c_backend import (
    NativeCUnavailableError,
    native_c_available,
    zero_array_native_c,
)
from volumential.fmm._list1_fold_kernels import (
    list1_fold_schedule,
    native_c_fold_kernel,
)
from volumential.fmm.list1_fold import CHUNK_BYTES, COPY_BYTES, parity_sign


if TYPE_CHECKING:
    from volumential.fmm.list1_fold import FoldStep, List1FoldPlan


_PAR_COPY, _PAR_SRC, _PAR_PROD, _PAR_TGT, _PAR_ZERO = (
    65_536, 131_072, 500_000, 131_072, 131_072,
)
_DEV_BATCH_BYTES = 128 * 1024 * 1024
_DEV_TILE = {8: 8, 16: 4}
_CHECK_ONCE = {
    "arrange": ("idx",), "sources": ("in_box",), "products": ("x_row", "x_blk"),
    "targets": ("out_row", "out_slot", "out_box"), "finish": ("idx",),
}


def _host_tile_rows() -> int:
    """Rows of the register tile: 12 with AVX-512 (32 regs), else 6."""
    return 12 if host_has_avx512() else 6


def _i32(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``int32`` array."""
    return np.ascontiguousarray(arr, dtype=np.int32)


def _row_bytes(plan: List1FoldPlan, step: FoldStep, *, host: bool = False) -> int:
    """Bytes of work arrays per row (host gather steps need no ``y``)."""
    nx = step.n_in * plan.layouts[step.layout].idx.size if step.n_in > 1 else 0
    ny = (
        step.n_out * plan.n_panel * plan.width
        if (not host or step.n_out > 1)
        else 0
    )
    return max(1, nx + ny) * plan.real_dtype.itemsize


def _batches(
    plan: List1FoldPlan, tile: int, rows_of: Any, *, host: bool = False
) -> tuple[list[tuple[FoldStep, int, int]], int, int]:
    """Cut steps into tile-aligned batches and return ``(batches, n_x, n_y)``."""
    out: list[tuple[FoldStep, int, int]] = []
    n_x = n_y = 0
    for step in plan.steps:
        n_pad = -(-step.n_rows // tile) * tile
        size = min(max(1, rows_of(step) // tile) * tile, n_pad)
        out += [(step, a, min(a + size, n_pad)) for a in range(0, n_pad, size)]
        if step.n_in > 1:
            n_x = max(n_x, size * step.n_in * plan.layouts[step.layout].idx.size)
        if not host or step.n_out > 1:
            n_y = max(n_y, size * step.n_out * plan.n_panel * plan.width)
    return out, n_x, n_y


def _pad(
    arr: np.ndarray, first: int, last: int, fill: str, *, distinct_from: int = -1
) -> np.ndarray:
    """Return contiguous rows ``[first, last)``, padding past the end."""
    part = arr[first : min(last, len(arr))]
    extra = last - first - len(part)
    if extra == 0:
        dt = np.int32 if distinct_from >= 0 else arr.dtype
        return np.ascontiguousarray(part, dt)
    if distinct_from >= 0:
        tail = np.arange(distinct_from, distinct_from + extra, dtype=np.int32)
        return np.concatenate([part.astype(np.int32, copy=False), tail])
    tail = np.zeros((extra, *arr.shape[1:]), dtype=arr.dtype)
    if fill == "copy":
        tail[...] = part[-1]
    return np.concatenate([part, tail])


def _slot_signs(plan: List1FoldPlan, n_out: int) -> np.ndarray:
    """Return ``(n_out, n_out)`` Walsh sign matrix in ``plan.real_dtype``."""
    s = np.arange(n_out)
    return np.ascontiguousarray(parity_sign(s[:, None], s[None, :]), plan.real_dtype)


def _batch_calls(
    plan: List1FoldPlan, step: FoldStep, first: int, last: int, move: Any
) -> list[tuple[str, tuple[tuple[str, int], ...], dict[str, Any]]]:
    """Build ``(kernel, sizes, args)`` launch list for one OpenCL batch."""
    n, (nb, nj) = last - first, plan.layouts[step.layout].idx.shape
    np_, w = plan.n_panel, plan.width
    src = ("src", (plan.n_sbox, nb, nj))
    calls: list[tuple[str, tuple[tuple[str, int], ...], dict[str, Any]]] = []
    if step.n_in > 1:
        calls.append(("sources", (("n_in", step.n_in),), {
            "src": src, "in_box": move(_pad(step.in_box, first, last, "copy")),
            "in_wt": move(_pad(step.in_wt, first, last, "zero")),
            "in_sgn": move(step.in_sgn), "x": ("x", (n, step.n_in, nb, nj)),
        }))
        x_row, x_in = np.arange(n, dtype=np.int32), ("x", (n, step.n_in * nb, nj))
    else:
        x_row, x_in = _i32(_pad(step.in_box, first, last, "copy")[:, 0]), src
    calls.append(("products", (("width", w),), {
        "x": x_in, "x_row": move(x_row), "x_blk": move(step.x_blk),
        "t_pan": move(step.t_pan), "y": ("y", (n, step.n_out * np_, w)),
    }))
    m0, m1 = np.searchsorted(step.out_row, (first, last)).tolist()
    calls.append(("targets", (("n_out", step.n_out), ("width", w)), {
        "n_pan_f": np_, "y": ("y", (n, step.n_out, np_, w)),
        "out_row": move(step.out_row[m0:m1] - np.int32(first)),
        "out_slot": move(step.out_slot[m0:m1]), "out_wt": move(step.out_wt[m0:m1]),
        "out_sgn": move(_slot_signs(plan, step.n_out)),
        "out_box": move(step.out_box[m0:m1]), "u": ("u", (plan.n_tbox, np_, w)),
    }))
    return calls


class NativeCRunner:
    """Compiled panel-parallel host C runner of a :class:`List1FoldPlan`."""

    device_bytes = 0

    def __init__(self, plan: List1FoldPlan) -> None:
        if not native_c_available():
            raise NativeCUnavailableError(
                "the folded List 1 apply needs a working C99 compiler"
            )
        self.plan, real = plan, plan.real_dtype
        self._tile = tile = _host_tile_rows()
        th = host_threads()
        batches, n_x, n_y = _batches(
            plan, tile,
            lambda s: th * max(1, CHUNK_BYTES // (_row_bytes(plan, s, host=True)
                                                  * tile)) * tile,
            host=True,
        )
        self._src_bufs: dict[tuple[bool, int], np.ndarray] = {}
        for is_s, lid in sorted({(s.n_in == 1, s.layout) for s in plan.steps}):
            nb, nj = plan.layouts[lid].idx.shape
            shp = (nb, plan.n_sbox, nj) if is_s else (plan.n_sbox, nb, nj)
            self._src_bufs[(is_s, lid)] = aligned_empty(shp, real)
        self._u = aligned_empty((plan.n_panel, plan.n_tbox + tile, plan.width), real)
        self._x = aligned_empty((max(n_x, 1),), real)
        self._y = aligned_empty((max(n_y, 1),), real)
        self._pan_idx = _i32(plan.tgt_position // plan.width)
        self._lane_idx = _i32(plan.tgt_position % plan.width)
        pa = plan.n_sbox * plan.parts * plan.n_src >= _PAR_COPY
        pf = plan.n_tbox * plan.parts * plan.n_tgt >= _PAR_COPY
        self._arr_knl = {
            False: native_c_fold_kernel("arrange", real.str, tile, parallel=pa),
            True: native_c_fold_kernel("arrange_blk", real.str, tile, parallel=pa),
        }
        self._finish_p = native_c_fold_kernel(
            "finish_p", real.str, tile, (("width", plan.width),), parallel=pf
        )
        self._calls: list[Any] = []
        self._bound_args: list[dict[str, Any]] = []

        def bind(kind: str, sizes: Any, par: bool, **kw: Any) -> None:
            knl = native_c_fold_kernel(kind, real.str, tile, sizes, parallel=par)
            self._calls.append(knl.bind(**kw))
            self._bound_args.append(kw)

        np_, w = plan.n_panel, plan.width
        for step, a, b in batches:
            n, (nb, nj) = b - a, plan.layouts[step.layout].idx.shape
            par_p = n * step.n_out * np_ * nj * w >= _PAR_PROD
            xr = (
                _i32(_pad(step.in_box, a, b, "copy")[:, 0])
                if step.n_in == 1
                else None
            )
            if step.n_out == 1:
                ob = _pad(step.out_box, a, b, "zero", distinct_from=plan.n_tbox)
                ow = _pad(step.out_wt, a, b, "zero")
                if step.n_in > 1:
                    xv = self._x[: n * step.n_in * nb * nj].reshape(
                        step.n_in, nb, n, nj
                    )
                    bind(
                        "sources_blk", (("n_in", step.n_in),),
                        n * step.n_in * nb * nj >= _PAR_SRC,
                        src=self._src_bufs[(False, step.layout)],
                        in_box=_pad(step.in_box, a, b, "copy"),
                        in_wt=_pad(step.in_wt, a, b, "zero"),
                        in_sgn=step.in_sgn, x=xv,
                    )
                    bind(
                        "products_direct", (("width", w),), par_p,
                        x=xv.reshape(step.n_in * nb, n, nj), x_blk=step.x_blk,
                        t_pan=step.t_pan, out_box=ob, out_wt=ow, u=self._u,
                    )
                else:
                    bind(
                        "products_indexed_direct", (("width", w),), par_p,
                        x=self._src_bufs[(True, step.layout)], x_row=xr,
                        x_blk=step.x_blk, t_pan=step.t_pan,
                        out_box=ob, out_wt=ow, u=self._u,
                    )
            else:
                yv = self._y[: n * step.n_out * np_ * w].reshape(
                    step.n_out * np_, n, w
                )
                bind(
                    "products_indexed_scatter", (("width", w),), par_p,
                    x=self._src_bufs[(True, step.layout)], x_row=xr,
                    x_blk=step.x_blk, t_pan=step.t_pan, y=yv,
                )
                m0, m1 = np.searchsorted(step.out_row, (a, b)).tolist()
                bind(
                    "targets_p", (("n_out", step.n_out), ("width", w)),
                    (m1 - m0) * np_ * w * step.n_out >= _PAR_TGT,
                    n_pan_f=np_, y=yv.reshape(step.n_out, np_, n, w),
                    out_row=_i32(step.out_row[m0:m1] - np.int32(a)),
                    out_slot=_i32(step.out_slot[m0:m1]),
                    out_wt=np.ascontiguousarray(step.out_wt[m0:m1], dtype=real),
                    out_sgn=_slot_signs(plan, step.n_out),
                    out_box=_i32(step.out_box[m0:m1]), u=self._u,
                )

        self._edge: tuple[np.ndarray, np.ndarray, list[Any], Any] | None = None
        ni, no = plan.parts * plan.n_src, plan.parts * plan.n_tgt
        if (
            0 < max(plan.n_sbox * ni, plan.n_tbox * no) * real.itemsize <= COPY_BYTES
            and plan.steps
        ):
                ea = aligned_empty((plan.n_sbox, 1, ni), real)
                eb = aligned_empty((plan.n_tbox, 1, no), real)
                ac = [
                    self._arr_knl[is_s].bind(
                        src=ea, rhs=0, idx=plan.layouts[lid].idx, out=buf
                    )
                    for (is_s, lid), buf in self._src_bufs.items()
                ]
                fin = self._finish_p.bind(
                    u=self._u, pan_idx=self._pan_idx, lane_idx=self._lane_idx,
                    rhs=0, out=eb,
                )
                self._edge = (ea, eb, ac, fin)

    def _run_u_for_rhs(self, src: np.ndarray, rhs: int) -> None:
        """Populate panel-major ``self._u`` for right-hand side *rhs*."""
        if self._edge is not None:
            ea, _, ac, _ = self._edge
            np.copyto(ea[:, 0], src[:, rhs])
            for call in ac:
                call()
        else:
            for (is_s, lid), buf in self._src_bufs.items():
                self._arr_knl[is_s](
                    src=src, rhs=rhs, idx=self.plan.layouts[lid].idx, out=buf
                )
        if self._u.nbytes < _PAR_ZERO:
            self._u.fill(0)
        else:
            zero_array_native_c(self._u)
        for call in self._calls:
            call()

    def run_to_panel_u(self, src_2d: np.ndarray) -> np.ndarray:
        """Apply single-RHS ``(n_sbox, n_src_real)`` directly into ``self._u``."""
        if not self.plan.steps:
            self._u.fill(0)
            return self._u
        self._run_u_for_rhs(src_2d[:, None, :], 0)
        return self._u

    def run(self, src: np.ndarray, out: np.ndarray) -> None:
        """Apply to real views of modes with shape ``(box, rhs, mode)``."""
        if not self.plan.steps:
            out[...] = 0
            return
        for rhs in range(src.shape[1]):
            self._run_u_for_rhs(src, rhs)
            if self._edge is not None:
                _, eb, _, fin = self._edge
                fin()
                np.copyto(out[:, rhs], eb[:, 0])
            else:
                self._finish_p(
                    u=self._u, pan_idx=self._pan_idx, lane_idx=self._lane_idx,
                    rhs=rhs, out=out,
                )


class OpenCLRunner:
    """Device-resident OpenCL runner of a :class:`List1FoldPlan`."""

    def __init__(self, plan: List1FoldPlan, queue: Any, kind: str, wg: int) -> None:
        import pyopencl.array as cla

        self.plan, self._tile = plan, _DEV_TILE[plan.width]
        self._wg = 32 if kind == "gpu" and wg >= self._tile * plan.width else 1
        batches, self._n_x, self._n_y = _batches(
            plan, self._tile, lambda s: _DEV_BATCH_BYTES // _row_bytes(plan, s)
        )
        held: list[tuple[np.ndarray, Any]] = []

        def move(arr: np.ndarray) -> Any:
            for prev, dev in held:
                if prev is arr:
                    return dev
            dev = cla.to_device(queue, np.ascontiguousarray(arr))
            held.append((arr, dev))
            return dev

        self._held = held
        self._idx = [move(lay.idx) for lay in plan.layouts]
        self._position = move(plan.tgt_position)
        self._calls = [
            (step.layout, _batch_calls(plan, step, a, b, move))
            for step, a, b in batches
        ]
        self._table_devs = [(arr, move(arr)) for arr in plan._packed_tables]
        self.device_bytes = sum(int(dev.nbytes) for _, dev in held)
        self._table_version, self._last_ev = plan._table_version, None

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
        """Launch one compiled OpenCL fold kernel."""
        return list1_fold_schedule(
            kind, self.plan.real_dtype.str, target="opencl",
            rows=self._tile, wg=self._wg, sizes=sizes,
        ).launch(
            queue, wait_for=evt, checking_once=_CHECK_ONCE[kind],
            auto_events=True, **args,
        )

    def run(
        self, queue: Any, src: Any, out: Any, *, allocator: Any, wait_for: Any
    ) -> Any:
        """Apply to device arrays with axes ``(box, rhs, mode)``."""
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
            "x": empty(self._n_x), "y": empty(self._n_y),
            "u": empty(plan.n_tbox * n_u),
        }
        evt = cl.enqueue_marker(queue, wait_for=list(wait_for or ()))
        for rhs in range(int(src.shape[1])):
            for lay, idx, buf, n in zip(
                plan.layouts, self._idx, bufs, sizes, strict=True
            ):
                evt = self._launch(
                    "arrange", queue, [evt], src=src, rhs=rhs, idx=idx,
                    out=buf[:n].reshape(plan.n_sbox, *lay.idx.shape),
                )
            fill = work["u"]
            evt = cl.enqueue_fill_buffer(
                queue, fill.base_data, real.type(0), fill.offset, fill.nbytes, [evt]
            )
            for lid, calls in self._calls:
                work["src"] = bufs[lid]
                for kind, consts, args in calls:
                    bound = {
                        k: (
                            work[v[0]][: int(np.prod(v[1], dtype=np.int64))]
                            .reshape(v[1])
                            if isinstance(v, tuple) else v
                        )
                        for k, v in args.items()
                    }
                    evt = self._launch(kind, queue, [evt], consts, **bound)
            if plan.n_tbox and plan.n_tgt:
                evt = self._launch(
                    "finish", queue, [evt], n_tb_f=plan.n_tbox,
                    u=fill[: plan.n_tbox * n_u].reshape(plan.n_tbox, n_u),
                    idx=self._position, rhs=rhs, out=out,
                )
        for arr in (*bufs, *work.values()):
            arr.add_event(evt)
        self._last_ev = evt
        return evt
