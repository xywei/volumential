# SPDX-License-Identifier: MIT
"""Backend resolution, LUTs, OpenCL/C executor, scan, radix sort, and DeviceTree."""

from __future__ import annotations

import itertools
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import loopty
import numpy as np
from loopty import Rows, Schedule, math as lm

from volumential._runtime._weak_cache import WeakContextSubkeyLRUCache
from volumential._runtime.device import resolve_transform_kind, to_device, to_host
from volumential._runtime.device_traversal import _kernels as _dk
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_schedule,
    native_c_available,
)
from volumential._runtime.schedule import (
    nat_size_handle,
    parallel_1d,
    select_1d_schedule,
)
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    _check_dim,
    _morton_dilation_lut,
    encode_morton_level_i64,
    list1_case_specs_for_dim,
)


DeviceBackend = Literal["auto", "loopty-c", "opencl", "numpy"]
ResolvedDeviceBackend = Literal["loopty-c", "opencl", "numpy"]
DeviceTraversalMode = Literal[
    "auto", "colleague", "cooperative_dual_tree", "implicit_morton",
    "dual_tree", "explicit_csr",
]

_MORTON_BITS_2D, _MORTON_BITS_3D = 29, 20
_MAX_LEVEL_2D, _MAX_LEVEL_3D = 28, 19
_RADIX_BITS, _RADIX_BINS = 8, 256
_RADIX_BLOCK_SIZE_CPU, _RADIX_BLOCK_SIZE_GPU = 1024, 256
_SCAN_BLOCK_SIZE, _COOP_LANES = 256, 32
_COOP_STACK_CAP, _C_WALK_LEAF_BATCH = 128, 512

_OCL_SCALAR_CTYPE: dict[str, Any] = {
    "int": np.int32, "long": np.int64, "uint": np.uint32, "ulong": np.uint64,
    "unsigned int": np.uint32, "unsigned long": np.uint64,
    "double": np.float64, "float": np.float32,
    "char": np.int8, "uchar": np.uint8, "bool": np.int8,
}
_OCL_PROG_CACHE: WeakContextSubkeyLRUCache[
    Any, Any, tuple[Any, str, tuple[tuple[bool, str, str], ...], int]
] = WeakContextSubkeyLRUCache(maxsize=256)

_KERNEL_SPECS: dict[str, tuple[Any, str]] = {
    "morton_2d": (_dk.device_morton_encode_2d_kernel, "i"),
    "morton_3d": (_dk.device_morton_encode_3d_kernel, "i"),
    "radix_hist": (_dk.radix_histogram_8bit_kernel, "b"),
    "scan_blocks": (_dk.blelloch_scan_blocks_i32_kernel, "b"),
    "scan_add": (_dk.blelloch_add_offsets_i32_kernel, "i"),
    "radix_pos": (_dk.radix_compute_pos_8bit_kernel, "b"),
    "radix_scatter": (_dk.radix_apply_scatter_kernel, "i"),
    "iota": (_dk.iota_i32_kernel, "i"),
    "karras": (_dk.karras_radix_tree_kernel, "i"),
    "karras_parents": (_dk.karras_scatter_parents_side_kernel, "i"),
    "karras_rep": (_dk.karras_resolve_oct_rep_kernel, "i"),
    "karras_count": (_dk.karras_count_octree_boxes_kernel, "idx"),
    "karras_emit": (_dk.karras_emit_octree_boxes_kernel, "idx"),
    "octree_gather": (_dk.octree_gather_and_geom_kernel, "b"),
    "octree_link": (_dk.octree_link_parents_kernel, "b"),
    "scatter_ch": (_dk.scatter_children_unique_kernel, "i"),
    "reorder_pts": (_dk.reorder_points_kernel, "i"),
    "colleague_level": (_dk.colleague_build_level_kernel, "i"),
    "colleague_l1_case": (_dk.colleague_list1_case_kernel, "i"),
    "colleague_l2": (_dk.colleague_list2_query_kernel, "qi"),
    "fused_p2p_2d": (_dk.fused_p2p_laplace_2d_kernel, "qi"),
    "fused_p2p_3d": (_dk.fused_p2p_laplace_3d_kernel, "qi"),
    "fused_m2p_2d": (_dk.fused_m2p_laplace_2d_kernel, "qi"),
    "fused_m2p_3d": (_dk.fused_m2p_laplace_3d_kernel, "qi"),
}


def detect_device_primitives() -> dict[str, bool]:
    """Probe optional Loopty device primitives (clz64, scan, ballot, Native-C)."""
    return {
        "loopty_clz64": hasattr(lm, "clz") or hasattr(lm, "clz64"),
        "loopty_exclusive_scan": hasattr(lm, "exclusive_scan"),
        "loopty_subgroup_ballot": hasattr(lm, "subgroup_ballot"),
        "native_c_available": native_c_available(),
    }


def _validate_opencl_queue(queue: Any | None) -> None:
    if queue is None:
        raise ValueError("backend='opencl' requires a non-None CommandQueue")
    import pyopencl as cl

    if int(getattr(queue, "properties", 0)) & int(
        cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE
    ):
        raise ValueError("backend='opencl' requires an in-order CommandQueue")


def resolve_device_backend(
    backend: DeviceBackend = "auto", *, queue: Any | None = None
) -> ResolvedDeviceBackend:
    """Resolve ``auto`` / ``opencl`` / ``loopty-c`` / ``numpy`` cleanly."""
    if backend not in ("auto", "loopty-c", "opencl", "numpy"):
        raise ValueError(
            f"unknown backend={backend!r}; expected auto/loopty-c/opencl/numpy"
        )
    if backend == "opencl":
        _validate_opencl_queue(queue)
        return "opencl"
    if backend == "loopty-c":
        if not native_c_available():
            raise RuntimeError("backend='loopty-c' requested without C99 compiler")
        return "loopty-c"
    if backend == "numpy":
        return "numpy"
    if queue is not None:
        _validate_opencl_queue(queue)
        return "opencl"
    return "loopty-c" if native_c_available() else "numpy"


@lru_cache(maxsize=2)
def _col_offsets(
    dim: int,
) -> tuple[int, int, tuple[tuple[int, ...], ...], dict[tuple[int, ...], int]]:
    d = _check_dim(dim)
    offs = tuple(itertools.product((-1, 0, 1), repeat=d))
    return d, 1 << d, offs, {o: i for i, o in enumerate(offs)}


@lru_cache(maxsize=2)
def _colleague_lut(dim: int) -> tuple[np.ndarray, np.ndarray]:
    d, n_ch, offs, idx = _col_offsets(dim)
    pcol = np.empty((n_ch, len(offs)), dtype=np.int32)
    coct = np.empty((n_ch, len(offs)), dtype=np.int32)
    for oid in range(n_ch):
        bits = tuple((oid >> a) & 1 for a in range(d))
        for si, dv in enumerate(offs):
            tot = tuple(bits[a] + dv[a] for a in range(d))
            pcol[oid, si] = idx[tuple(t >> 1 for t in tot)]
            coct[oid, si] = sum((tot[a] & 1) << a for a in range(d))
    return pcol, coct


@lru_cache(maxsize=2)
def _colleague_list2_lut(dim: int) -> tuple[np.ndarray, np.ndarray]:
    d, n_ch, offs, idx = _col_offsets(dim)
    n_slots = (6**d) - (3**d)
    pcol = np.empty((n_ch, n_slots), dtype=np.int32)
    coct = np.empty((n_ch, n_slots), dtype=np.int32)
    for oid in range(n_ch):
        p = tuple((oid >> a) & 1 for a in range(d))
        rows = [
            (idx[dp], sum(q[a] << a for a in range(d)))
            for dp in offs for q in itertools.product((0, 1), repeat=d)
            if max(abs(2 * dp[a] + q[a] - p[a]) for a in range(d)) >= 2
        ]
        pcol[oid], coct[oid] = [r[0] for r in rows], [r[1] for r in rows]
    return pcol, coct


@lru_cache(maxsize=2)
def _colleague_list1_case_lut(
    dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d, n_ch, _, idx = _col_offsets(dim)
    specs = list1_case_specs_for_dim(d)
    nc = len(specs)
    dlev_a, same_a = np.empty(nc, np.int32), np.full(nc, -1, np.int32)
    coarser = np.full((nc, n_ch), -1, np.int32)
    finer = np.full((nc, 2), -1, np.int32)
    for cid, (dlev, off) in enumerate(specs):
        dlev_a[cid] = dlev
        if dlev == 0:
            same_a[cid] = idx[off]
        elif dlev == -1:
            ps = idx[off]
            for oid in range(n_ch):
                if all(off[a] * (2 * ((oid >> a) & 1) - 1) >= 0 for a in range(d)):
                    coarser[cid, oid] = ps
        else:
            finer[cid] = (
                idx[tuple(off[a] >> 1 for a in range(d))],
                sum((off[a] & 1) << a for a in range(d)),
            )
    return dlev_a, same_a, coarser, finer


@lru_cache(maxsize=2)
def _colleague_list34_luts(dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d, n_ch, offs, idx = _col_offsets(dim)
    l3 = [
        (idx[tuple(o[a] >> 1 for a in range(d))],
         sum((o[a] & 1) << a for a in range(d)))
        for o in itertools.product(range(-2, 4), repeat=d)
        if not all(-1 <= v <= 2 for v in o)
    ]
    l4 = np.zeros((n_ch, len(offs)), dtype=np.int8)
    for oid in range(n_ch):
        for si, off in enumerate(offs):
            if any(off) and any(
                off[a] * (2 * ((oid >> a) & 1) - 1) < 0 for a in range(d)
            ):
                l4[oid, si] = 1
    return (
        np.asarray([r[0] for r in l3], dtype=np.int32),
        np.asarray([r[1] for r in l3], dtype=np.int32),
        l4,
    )


def _compile_ocl_schedule(
    sched: Schedule, ctx: Any
) -> tuple[Any, str, tuple[tuple[bool, str, str], ...], int]:
    if (cached := _OCL_PROG_CACHE.get(ctx, sched)) is not None:
        return cached
    if not (b := sched.buildable)[0]:
        raise RuntimeError(f"Unbuildable Loopty OpenCL schedule: {b[1]}")
    import pyopencl as cl

    src = loopty.emit_code(sched)
    m_wg = re.search(r"reqd_work_group_size\(\s*(\d+)\s*,", src)
    wg_x = int(m_wg.group(1)) if m_wg else 1
    m_sig = re.search(
        r"__kernel\s+void\s+(?:__attribute__\s*\(\(.*?\)\)\s*)?(\w+)\s*\(([^)]*)\)",
        src, flags=re.DOTALL,
    )
    if m_sig is None:
        raise RuntimeError("Could not parse __kernel signature from Loopty OpenCL")
    params = []
    for chunk in m_sig.group(2).split(","):
        if not (tok := chunk.strip()):
            continue
        pname, is_ptr = tok.split()[-1].lstrip("*"), "*" in tok
        raw_t = tok[: tok.find("*")] if is_ptr else tok[: tok.rfind(pname)]
        for kw in ("__global", "global", "const", "__restrict__"):
            raw_t = raw_t.replace(kw, "")
        params.append((is_ptr, raw_t.strip(), pname))
    fn_name = m_sig.group(1)
    is_nv = any(
        "nvidia" in str(getattr(d, "vendor", "")).lower() for d in ctx.devices
    )
    is_cpu = any(bool(d.type & cl.device_type.CPU) for d in ctx.devices)
    opts = (
        ["-cl-opt-disable"]
        if (fn_name == "octree_link_parents_kernel" and is_nv)
        or (
            fn_name.startswith(("fused_p2p_laplace", "fused_m2p_laplace"))
            and is_cpu
        )
        else []
    )
    prg = cl.Program(ctx, src).build(options=opts)
    entry = (cl.Kernel(prg, fn_name), fn_name, tuple(params), wg_x)
    _OCL_PROG_CACHE.put(ctx, sched, entry)
    return entry


def _extract_ocl_buffer(val: Any, ctype: str, queue: Any) -> Any:
    arr = val.values if isinstance(val, Rows) else val
    exp = _OCL_SCALAR_CTYPE.get(ctype)
    if exp is not None and hasattr(arr, "dtype") and np.dtype(arr.dtype) != exp:
        arr = arr.astype(exp, queue=queue)
    elif hasattr(arr, "offset") and int(arr.offset) != 0:
        arr = arr.copy()
    return arr.data if hasattr(arr, "data") else arr


def _launch_ocl_schedule(
    sched: Schedule, queue: Any, *, n_items: int | None = None,
    n_groups: int | None = None, force_direct: bool = False, **kwargs: Any,
) -> None:
    if not force_direct and sched.term.access_check_sizes == ():
        sched.launch(queue, **kwargs)
        return
    kern, _, params, wg_x = _compile_ocl_schedule(sched, queue.context)
    sizes: dict[str, int] = {}
    for pname, ptyp in sched.term.params:
        if (val := kwargs.get(pname)) is None:
            continue
        if (axes := getattr(ptyp, "axes", None)) is None:
            if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                sizes.setdefault(pname, int(val))
            continue
        ragged = getattr(ptyp, "ragged", None) or (False,) * len(axes)
        if isinstance(val, Rows):
            if (
                axes and not ragged[0] and val.offsets is not None
                and isinstance(ax0 := getattr(axes[0], "name", None), str)
            ):
                sizes.setdefault(ax0, int(val.offsets.shape[0]) - 1)
        elif (shape := getattr(val, "shape", None)) is not None:
            for ax_e, is_r, ext in zip(axes, ragged, shape, strict=False):
                if not is_r and isinstance(ax_n := getattr(ax_e, "name", None), str):
                    sizes.setdefault(ax_n, int(ext))
    if n_groups is not None:
        if n_groups <= 0:
            return
        gsize = (int(n_groups) * wg_x,)
    else:
        if n_items is None or n_items <= 0:
            return
        gsize = (((int(n_items) + wg_x - 1) // wg_x) * wg_x,)
    row_off = next(
        (
            v.offsets for v in kwargs.values()
            if isinstance(v, Rows) and v.offsets is not None
        ),
        None,
    )
    cl_args: list[Any] = []
    for is_ptr, ctype, pname in params:
        if is_ptr:
            if pname in kwargs:
                cl_args.append(_extract_ocl_buffer(kwargs[pname], ctype, queue))
            elif pname.startswith("off_") and row_off is not None:
                cl_args.append(_extract_ocl_buffer(row_off, ctype, queue))
            else:
                raise KeyError(f"Missing OpenCL pointer argument {pname!r}")
        else:
            if pname in kwargs:
                raw = kwargs[pname]
            elif pname in sizes:
                raw = sizes[pname]
            elif "_stride" in pname:
                aname, ax_s = pname.rsplit("_stride", 1)
                aobj = kwargs[aname]
                raw = int(aobj.strides[int(ax_s)] // aobj.dtype.itemsize)
            else:
                raise KeyError(f"Missing OpenCL scalar argument {pname!r}")
            cl_args.append(_OCL_SCALAR_CTYPE[ctype](raw))
    kern(queue, gsize, (wg_x,), *cl_args)


@lru_cache(maxsize=64)
def _ocl_schedule(
    name: str, transform_kind: str = "auto", wg_size: int = 64,
    block_stride: int | None = None,
) -> Schedule:
    kern, loop_name = _KERNEL_SPECS[name]
    if block_stride is not None:
        kern = kern.specialize(block_stride=int(block_stride))
    return parallel_1d(kern, getattr(kern, loop_name), transform_kind, wg_size)


@lru_cache(maxsize=64)
def _c_kernel(name: str, block_stride: int | None = None) -> NativeCKernel:
    kern, loop_name = _KERNEL_SPECS[name]
    if block_stride is not None:
        kern = kern.specialize(block_stride=int(block_stride))
    return compile_native_c_schedule(
        Schedule(kern, target="c").parallel(getattr(kern, loop_name))
    )


def _coop_base_schedule(target: str, memory: str) -> Schedule:
    k = _dk.coop_ballot_mac_step_kernel
    s = (
        Schedule(k, target=target)
        .assume(nat_size_handle(k, "lanes") == _COOP_LANES)
        .assume(nat_size_handle(k, "n_batch_d") == _COOP_LANES)
        .contract(k.cand_p, lambda g, lane: 0, memory="private")
    )
    for buf in (k.cand, k.cls, k.far_off, k.p2p_off, k.push_off):
        s = s.contract(buf, lambda g, lane: lane, memory=memory)
    return s


@lru_cache(maxsize=8)
def _coop_ballot_step_ocl(transform_kind: str = "gpu") -> Schedule:
    k = _dk.coop_ballot_mac_step_kernel
    if transform_kind == "cpu":
        return _coop_base_schedule("opencl", "private").on_groups(k.g)
    return (
        _coop_base_schedule("opencl", "local").split(k.s_i, _COOP_LANES)
        .on_groups(k.g).on_items(k.tid, k.l_i, k.t_out, k.s_i.inner, k.t_stat)
    )


@lru_cache(maxsize=4)
def _coop_ballot_step_c() -> NativeCKernel:
    k = _dk.coop_ballot_mac_step_kernel
    return compile_native_c_schedule(
        _coop_base_schedule("c", "private").parallel(k.g)
    )


class _DeviceExec:
    """Unified backend-polymorphic buffer & kernel launcher (Native-C / OpenCL)."""

    def __init__(
        self, backend: ResolvedDeviceBackend, queue: Any | None = None,
        transform: str = "auto",
    ) -> None:
        self.backend, self.is_opencl = backend, backend == "opencl"
        self.queue, self.transform = queue, transform
        self._cla: Any = None
        self.kind, self.wg = "cpu", 64
        if self.is_opencl:
            import pyopencl.array as cla

            assert queue is not None
            self._cla = cla
            self.kind, self.wg = resolve_transform_kind(queue, transform)

    def _alloc(self, kind: str, shape: int | tuple[int, ...], dtype: Any) -> Any:
        shp = (shape,) if isinstance(shape, int) else shape
        return (
            getattr(self._cla, kind)(self.queue, shp, dtype=dtype)
            if self.is_opencl else getattr(np, kind)(shp, dtype=dtype)
        )

    def empty(self, shape: int | tuple[int, ...], dtype: Any) -> Any:
        return self._alloc("empty", shape, dtype)

    def zeros(self, shape: int | tuple[int, ...], dtype: Any) -> Any:
        return self._alloc("zeros", shape, dtype)

    def to_dev(self, arr: np.ndarray, dtype: Any | None = None) -> Any:
        a = np.ascontiguousarray(arr, dtype=dtype)
        return to_device(self.queue, a) if self.is_opencl else a

    def to_host(self, buf: Any, dtype: Any | None = None) -> np.ndarray:
        arr = to_host(self.queue, buf) if self.is_opencl else np.asarray(buf)
        return arr.astype(dtype, copy=False) if dtype is not None else arr

    def cast_i64(self, buf: Any) -> Any:
        return (
            buf.astype(np.int64, queue=self.queue) if self.is_opencl
            else buf.astype(np.int64, copy=False)
        )

    def finish(self) -> None:
        if self.is_opencl and self.queue is not None:
            self.queue.finish()

    def run(
        self, name: str, *, n_items: int | None = None,
        block_stride: int | None = None, force_direct: bool = False, **kwargs: Any,
    ) -> None:
        if self.is_opencl:
            assert self.queue is not None
            sched = (
                _ocl_schedule(name, self.kind, self.wg, block_stride)
                if block_stride is not None
                else select_1d_schedule(
                    lambda tk="auto", wg=64: _ocl_schedule(name, tk, wg),
                    self.queue, self.transform,
                )
            )
            _launch_ocl_schedule(
                sched, self.queue, n_items=n_items,
                force_direct=force_direct, **kwargs,
            )
        else:
            _c_kernel(name, block_stride)(**kwargs)

    def run_coop_step(self, *, n_groups: int, **kwargs: Any) -> None:
        if self.is_opencl:
            _launch_ocl_schedule(
                _coop_ballot_step_ocl(self.kind), self.queue,
                n_groups=n_groups, **kwargs,
            )
        else:
            _coop_ballot_step_c()(**kwargs)


def _exclusive_scan_exec(ex: _DeviceExec, inp: Any) -> tuple[Any, int]:
    if (n := int(inp.shape[0])) == 0:
        return ex.empty(0, np.int32), 0
    bs = _SCAN_BLOCK_SIZE
    n_blocks = (n + bs - 1) // bs
    out, sums = ex.empty(n, np.int32), ex.empty(n_blocks, np.int32)
    ex.run(
        "scan_blocks", n_items=n_blocks, block_stride=bs,
        inp=inp, out=out, block_sums=sums, blk_len=bs,
    )
    if n_blocks == 1:
        return out, int(ex.to_host(sums)[0])
    scanned, total = _exclusive_scan_exec(ex, sums)
    ex.run("scan_add", n_items=n, block_stride=bs, data=out, block_offsets=scanned)
    return out, total


def _radix_sort_exec(
    ex: _DeviceExec, keys: Any, vals: Any, *, n_bits: int = 60
) -> tuple[Any, Any]:
    if (n := int(keys.shape[0])) <= 1:
        return (keys, vals) if ex.is_opencl else (keys.copy(), vals.copy())
    bs = (
        _RADIX_BLOCK_SIZE_GPU
        if (ex.is_opencl and ex.kind == "gpu") else _RADIX_BLOCK_SIZE_CPU
    )
    n_blocks = (n + bs - 1) // bs
    k_in, v_in = keys, vals
    k_out, v_out = ex.empty(n, np.int64), ex.empty(n, np.int32)
    hist, pos = ex.empty((_RADIX_BINS, n_blocks), np.int32), ex.empty(n, np.int32)
    for p in range((int(n_bits) + _RADIX_BITS - 1) // _RADIX_BITS):
        shift = p * _RADIX_BITS
        ex.run(
            "radix_hist", n_items=n_blocks, block_stride=bs,
            keys=k_in, hist=hist, blk_len=bs, shift_bits=shift,
        )
        off_flat, _ = _exclusive_scan_exec(ex, hist.reshape(_RADIX_BINS * n_blocks))
        ex.run(
            "radix_pos", n_items=n_blocks, block_stride=bs, in_keys=k_in,
            offsets=off_flat.reshape((_RADIX_BINS, n_blocks)),
            out_pos=pos, blk_len=bs, shift_bits=shift,
        )
        ex.run(
            "radix_scatter", n_items=n, force_direct=True,
            in_keys=k_in, in_vals=v_in, pos=pos, out_keys=k_out, out_vals=v_out,
        )
        k_in, k_out, v_in, v_out = k_out, k_in, v_out, v_in
    return k_in, v_in


def device_exclusive_scan(
    values: np.ndarray, *, backend: DeviceBackend = "auto",
    queue: Any | None = None, transform: str = "auto",
) -> tuple[np.ndarray, int]:
    """Compute exclusive prefix sum ``(offsets, total)`` on device (int32)."""
    arr = np.ascontiguousarray(values, dtype=np.int32)
    if (n := int(arr.shape[0])) == 0:
        return np.empty(0, dtype=np.int32), 0
    resolved = resolve_device_backend(backend, queue=queue)
    if resolved in ("opencl", "loopty-c"):
        ex = _DeviceExec(resolved, queue=queue, transform=transform)
        out_dev, total = _exclusive_scan_exec(ex, ex.to_dev(arr))
        return ex.to_host(out_dev, np.int32), total
    out = np.zeros(n, dtype=np.int32)
    if n > 1:
        np.cumsum(arr[:-1], out=out[1:], dtype=np.int64)
    return out, int(out[-1]) + int(arr[-1])


def device_radix_sort_pairs(
    keys: np.ndarray, values: np.ndarray, *, n_bits: int = 60,
    backend: DeviceBackend = "auto", queue: Any | None = None,
    transform: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Stable 8-bit parallel radix sort of non-negative ``(int64, int32)`` pairs."""
    k, v = np.ascontiguousarray(keys, np.int64), np.ascontiguousarray(
        values, np.int32
    )
    if k.shape[0] != v.shape[0]:
        raise ValueError(f"keys/values mismatch: {k.shape[0]} vs {v.shape[0]}")
    if k.size > 0 and int(k.min()) < 0:
        raise ValueError("device_radix_sort_pairs requires non-negative int64 keys")
    if k.shape[0] <= 1:
        return k.copy(), v.copy()
    resolved = resolve_device_backend(backend, queue=queue)
    if resolved in ("opencl", "loopty-c"):
        ex = _DeviceExec(resolved, queue=queue, transform=transform)
        ks, vs = _radix_sort_exec(ex, ex.to_dev(k), ex.to_dev(v), n_bits=n_bits)
        return ex.to_host(ks, np.int64), ex.to_host(vs, np.int32)
    order = np.argsort(k, kind="stable")
    return np.ascontiguousarray(k[order], np.int64), np.ascontiguousarray(
        v[order], np.int32
    )


@dataclass
class DeviceTree:
    """Device-built quadtree (2D) or octree (3D) with ``int64`` particle ranges."""

    dim: int
    n_particles: int
    n_boxes: int
    n_leaves: int
    n_levels: int
    root_origin: np.ndarray
    root_extent: float
    particle_perm: np.ndarray
    sorted_morton: np.ndarray
    sorted_points: np.ndarray
    box_starts: np.ndarray
    box_ends: np.ndarray
    parents: np.ndarray
    children: np.ndarray
    child_octant: np.ndarray
    levels: np.ndarray
    centers: np.ndarray
    coords: np.ndarray
    leaf_box_ids: np.ndarray
    level_start_box_nrs: np.ndarray
    is_leaf_mask: np.ndarray
    backend: ResolvedDeviceBackend
    stage_timings: dict[str, float] = field(default_factory=dict)
    karras_left: np.ndarray | None = None
    karras_right: np.ndarray | None = None
    karras_parent: np.ndarray | None = None
    _geometry_cache: NativeTreeGeometry | None = field(
        default=None, init=False, repr=False
    )

    def to_native_tree_geometry(self) -> NativeTreeGeometry:
        """Convert this ``DeviceTree`` into a Layer-0 ``NativeTreeGeometry``."""
        if self._geometry_cache is None:
            self._geometry_cache = NativeTreeGeometry(
                dim=self.dim, box_centers=self.centers, box_levels=self.levels,
                level_start_box_nrs=self.level_start_box_nrs,
                root_origin=self.root_origin, root_extent=self.root_extent,
                leaf_box_ids=self.leaf_box_ids, child_box_ids=self.children,
                parent_box_ids=self.parents,
            )
        return self._geometry_cache


def _compute_level_starts(levels: np.ndarray) -> tuple[np.ndarray, int]:
    n_levels = (int(levels[-1]) if levels.size else 0) + 1
    starts = np.zeros(n_levels + 1, dtype=np.int32)
    np.cumsum(np.bincount(levels, minlength=n_levels), out=starts[1:])
    return starts, n_levels


def _assemble_tree(
    *, dim: int, n_pts: int, orig: np.ndarray, ext: float, perm: np.ndarray,
    sorted_morton: np.ndarray, sorted_points: np.ndarray, box_starts: np.ndarray,
    box_ends: np.ndarray, parents: np.ndarray, children: np.ndarray,
    child_octant: np.ndarray, levels: np.ndarray, centers: np.ndarray,
    coords: np.ndarray, level_starts: np.ndarray, n_levels: int,
    backend: ResolvedDeviceBackend, timings: dict[str, float],
    karras: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> DeviceTree:
    is_leaf = (~np.any(children != 0, axis=0)).astype(np.int32)
    leaves = np.flatnonzero(is_leaf).astype(np.int32)
    kl, kr, kp = karras if karras is not None else (None, None, None)
    return DeviceTree(
        dim, n_pts, int(levels.shape[0]), int(leaves.shape[0]), n_levels,
        orig, ext, perm, sorted_morton, sorted_points, box_starts, box_ends,
        parents, children, child_octant, levels, centers, coords, leaves,
        level_starts, is_leaf, backend, timings, kl, kr, kp,
    )


def _karras_radix_tree_numpy(keys: np.ndarray) -> tuple[np.ndarray, ...]:
    n, n_int = int(keys.shape[0]), int(keys.shape[0]) - 1
    left, right, lleaf, rleaf, delta_out, lo_out, hi_out, k_parent = (
        np.zeros(n_int, dtype=np.int32) for _ in range(8)
    )
    l_parent, k_list = np.zeros(n, dtype=np.int32), keys.tolist()

    def _delta(i: int, j: int) -> int:
        if not (0 <= j < n):
            return -1
        ki, kj = k_list[i], k_list[j]
        return (
            128 - (i ^ j).bit_length() if ki == kj else 64 - (ki ^ kj).bit_length()
        )

    for i in range(n_int):
        dp, dm = _delta(i, i + 1), _delta(i, i - 1)
        dd, dmin = (1, dm) if dp > dm else (-1, dp)
        lmax = 2
        while _delta(i, i + lmax * dd) > dmin:
            lmax <<= 1
        lv, t = 0, lmax >> 1
        while t >= 1:
            if _delta(i, i + (lv + t) * dd) > dmin:
                lv += t
            t >>= 1
        j = i + lv * dd
        dn, s, t = _delta(i, j), 0, (lv + 1) >> 1
        while t >= 1:
            if _delta(i, i + (s + t) * dd) > dn:
                s += t
            t = (t + 1) >> 1 if t > 1 else 0
        gm, (lo, hi) = i + s * dd + (-1 if dd < 0 else 0), (min(i, j), max(i, j))
        left[i], right[i] = gm, gm + 1
        lleaf[i], rleaf[i] = int(lo == gm), int(hi == gm + 1)
        delta_out[i], lo_out[i], hi_out[i] = dn, lo, hi
        (l_parent if lleaf[i] else k_parent)[gm] = i
        (l_parent if rleaf[i] else k_parent)[gm + 1] = i
    return left, right, lleaf, rleaf, delta_out, lo_out, hi_out, k_parent, l_parent


class DeviceTreeBuilder:
    """Stage-1 100% device-resident FMM quadtree/octree builder."""

    def __init__(
        self, *, backend: DeviceBackend = "auto", queue: Any | None = None,
        transform: str = "auto",
    ) -> None:
        self.backend: DeviceBackend = backend
        self.queue, self.transform = queue, transform

    def build(
        self, points: np.ndarray, dim: int | None = None,
        max_particles_per_leaf: int = 16, *,
        origin: np.ndarray | Sequence[float] | None = None,
        extent: float | None = None, max_level: int | None = None,
        keep_karras: bool = False,
    ) -> DeviceTree:
        """Build a level-Morton-ordered :class:`DeviceTree` from *points*."""
        raw = np.asarray(points, dtype=np.float64)
        if dim is None:
            if raw.ndim != 2 or raw.shape[1] not in (2, 3):
                raise ValueError(f"cannot infer dim from shape {raw.shape!r}")
            d = int(raw.shape[1])
        else:
            d = _check_dim(dim)
        if raw.ndim != 2:
            raise ValueError(f"points must be 2D, got shape {raw.shape!r}")
        if raw.shape[1] != d and raw.shape[0] == d:
            raw = raw.T
        if raw.shape[1] != d or raw.shape[0] < 1:
            raise ValueError(f"invalid points shape {raw.shape!r} for dim={d}")
        pts = np.ascontiguousarray(raw, dtype=np.float64)
        n_pts, max_ppl = int(pts.shape[0]), max(1, int(max_particles_per_leaf))
        if extent is not None and float(extent) <= 0.0:
            raise ValueError(f"extent must be > 0, got {extent!r}")
        pmin, pmax = pts.min(axis=0), pts.max(axis=0)
        if origin is not None:
            orig = np.ascontiguousarray(np.asarray(origin, np.float64).reshape(d))
            if extent is not None:
                ext = float(extent)
            else:
                if np.any(pmin < orig):
                    raise ValueError(f"origin={orig.tolist()} < min {pmin.tolist()}")
                ext = float((float(np.max(pmax - orig)) or 1.0) * (1.0 + 1e-6))
        else:
            span = float(np.max(pmax - pmin)) or 1.0
            pad = 1e-6 * span
            orig = np.ascontiguousarray(pmin - pad, np.float64)
            ext = float(extent) if extent is not None else float(span + 2.0 * pad)
        n_bits_ax = _MORTON_BITS_2D if d == 2 else _MORTON_BITS_3D
        total_bits, pad_bits = d * n_bits_ax, 64 - d * n_bits_ax
        max_ok = _MAX_LEVEL_2D if d == 2 else _MAX_LEVEL_3D
        max_lev = (
            max_ok if max_level is None else min(max(1, int(max_level)), max_ok)
        )
        resolved = resolve_device_backend(self.backend, queue=self.queue)
        timings: dict[str, float] = {}
        if n_pts <= max_ppl:
            return _assemble_tree(
                dim=d, n_pts=n_pts, orig=orig, ext=ext,
                perm=np.arange(n_pts, dtype=np.int32),
                sorted_morton=np.zeros(n_pts, np.int64),
                sorted_points=pts.copy(), box_starts=np.array([0], np.int64),
                box_ends=np.array([n_pts], np.int64),
                parents=np.array([0], np.int32),
                children=np.zeros((1 << d, 1), np.int32),
                child_octant=np.array([0], np.int32),
                levels=np.array([0], np.int32),
                centers=np.ascontiguousarray((orig + 0.5 * ext).reshape(d, 1)),
                coords=np.zeros((1, d), np.int64),
                level_starts=np.array([0, 1], np.int32), n_levels=1,
                backend=resolved, timings=timings,
            )
        if resolved in ("opencl", "loopty-c"):
            ex = _DeviceExec(resolved, queue=self.queue, transform=self.transform)
            return self._build_device(
                ex, pts, d, orig, ext, max_ppl, max_lev,
                n_bits_ax, total_bits, pad_bits, keep_karras, timings,
            )
        return self._build_numpy(
            pts, d, orig, ext, max_ppl, max_lev,
            n_bits_ax, pad_bits, keep_karras, timings,
        )

    def _build_device(
        self, ex: _DeviceExec, pts: np.ndarray, d: int, orig: np.ndarray,
        ext: float, max_ppl: int, max_lev: int, n_bits_ax: int, total_bits: int,
        pad_bits: int, keep_karras: bool, timings: dict[str, float],
    ) -> DeviceTree:
        n_pts, n_ch, n_int = int(pts.shape[0]), 1 << d, int(pts.shape[0]) - 1
        n_nodes, n_log = 2 * n_pts - 1, max(2, n_pts.bit_length() + 1)
        lut_d = ex.to_dev(_morton_dilation_lut(d))
        pts_d, orig_d = ex.to_dev(pts, np.float64), ex.to_dev(orig, np.float64)
        ex.finish()
        t0 = time.perf_counter()
        keys_d, vals_d = ex.empty(n_pts, np.int64), ex.empty(n_pts, np.int32)
        ex.run(
            f"morton_{d}d", n_items=n_pts, pts=pts_d, orig=orig_d, lut=lut_d,
            out_keys=keys_d, out_vals=vals_d, inv_ext=1.0 / ext,
            grid_scale=float(1 << n_bits_ax), max_coord=(1 << n_bits_ax) - 1,
        )
        ex.finish()
        timings["morton_encode"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        skeys_d, perm_d = _radix_sort_exec(ex, keys_d, vals_d, n_bits=total_bits)
        ex.finish()
        timings["radix_sort"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        k_left, k_right, k_lleaf, k_rleaf, k_delta, k_lo, k_hi = (
            ex.empty(n_int, np.int32) for _ in range(7)
        )
        ex.run(
            "karras", n_items=n_int, keys=skeys_d, out_left=k_left,
            out_right=k_right, out_left_leaf=k_lleaf, out_right_leaf=k_rleaf,
            out_delta=k_delta, out_lo=k_lo, out_hi=k_hi, n_log=n_log,
        )
        k_parent, l_parent = ex.zeros(n_int, np.int32), ex.zeros(n_pts, np.int32)
        for ch_a, lf_a in ((k_left, k_lleaf), (k_right, k_rleaf)):
            ex.run(
                "karras_parents", n_items=n_int, child_ids=ch_a, is_leaf=lf_a,
                internal_parent=k_parent, leaf_parent=l_parent,
            )
        ex.finish()
        timings["karras_radix_tree"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        k_lev, k_rep = ex.empty(n_int, np.int32), ex.empty(n_int, np.int32)
        ex.run(
            "karras_rep", n_items=n_int, k_delta=k_delta, k_parent=k_parent,
            out_lev=k_lev, out_rep=k_rep,
            dim_val=d, pad_bits=pad_bits, max_level=max_lev,
        )
        emit_cnt, start_lev, p_lo, p_hi = (
            ex.empty(n_nodes, np.int32) for _ in range(4)
        )
        ex.run(
            "karras_count", n_items=n_nodes, k_lev=k_lev, k_rep=k_rep, k_lo=k_lo,
            k_hi=k_hi, k_parent=k_parent, leaf_parent=l_parent,
            out_emit_cnt=emit_cnt, out_start_lev=start_lev,
            out_p_lo=p_lo, out_p_hi=p_hi, max_level=max_lev, max_ppl=max_ppl,
        )
        emit_off, n_boxes = _exclusive_scan_exec(ex, emit_cnt)
        emit_offsets = ex.empty(n_nodes + 1, np.int32)
        emit_offsets[:n_nodes], emit_offsets[n_nodes] = emit_off, np.int32(n_boxes)
        raw_skeys, raw_st, raw_en = (ex.empty(n_boxes, np.int64) for _ in range(3))
        raw_bidx, raw_lev = ex.empty(n_boxes, np.int32), ex.empty(n_boxes, np.int32)
        ex.run(
            "karras_emit", n_items=n_nodes, force_direct=True,
            emit_cnt_d=ex.cast_i64(emit_cnt), start_lev=start_lev,
            p_lo=p_lo, p_hi=p_hi,
            out_sort_keys=Rows(raw_skeys, offsets=emit_offsets),
            out_levels=Rows(raw_lev, offsets=emit_offsets),
            out_starts=Rows(raw_st, offsets=emit_offsets),
            out_ends=Rows(raw_en, offsets=emit_offsets),
        )
        ex.run("iota", n_items=n_boxes, out=raw_bidx)
        _, box_order = _radix_sort_exec(ex, raw_skeys, raw_bidx, n_bits=40)
        levels_d, child_oct_d = ex.empty(n_boxes, np.int32), ex.empty(
            n_boxes, np.int32
        )
        box_starts_d, box_ends_d = ex.empty(n_boxes, np.int64), ex.empty(
            n_boxes, np.int64
        )
        coords_d, centers_d = ex.empty((n_boxes, d), np.int64), ex.empty(
            (d, n_boxes), np.float64
        )
        ex.run(
            "octree_gather", n_items=n_boxes, order=box_order, raw_levels=raw_lev,
            raw_starts=raw_st, raw_ends=raw_en, sorted_morton=skeys_d,
            out_levels=levels_d, out_starts=box_starts_d, out_ends=box_ends_d,
            out_coords=coords_d, out_centers=centers_d, out_child_octant=child_oct_d,
            root_origin=orig_d, root_extent=ext, n_bits_axis=n_bits_ax,
        )
        levels_h = ex.to_host(levels_d, np.int32)
        level_starts, n_levels = _compute_level_starts(levels_h)
        parents_d, child_slot_d = ex.zeros(n_boxes, np.int32), ex.zeros(
            n_boxes, np.int32
        )
        children_d = ex.zeros((n_ch, n_boxes), np.int32)
        ex.run(
            "octree_link", n_items=n_boxes, box_levels=levels_d,
            box_starts=box_starts_d, child_octant=child_oct_d,
            level_starts=ex.to_dev(level_starts, np.int32), out_parents=parents_d,
            out_child_flat_slot=child_slot_d, out_lo_tmp=ex.empty(n_boxes, np.int32),
            out_hi_tmp=ex.empty(n_boxes, np.int32),
            n_log=max(2, n_boxes.bit_length() + 1),
        )
        if n_boxes > 1:
            slots_nr = (
                child_slot_d[1:].copy() if ex.is_opencl
                else np.ascontiguousarray(child_slot_d[1:])
            )
            ex.run(
                "scatter_ch", n_items=n_boxes - 1, flat_slots=slots_nr,
                box_ids=ex.to_dev(np.arange(1, n_boxes, dtype=np.int32)),
                children_flat=children_d.reshape(n_ch * n_boxes),
            )
        sorted_pts_d = ex.empty((n_pts, d), np.float64)
        ex.run(
            "reorder_pts", n_items=n_pts, pts_in=pts_d,
            perm=perm_d, pts_out=sorted_pts_d,
        )
        ex.finish()
        timings["octree_compact"] = time.perf_counter() - t0
        karras = (
            (ex.to_host(k_left, np.int32), ex.to_host(k_right, np.int32),
             ex.to_host(k_parent, np.int32))
            if keep_karras else None
        )
        return _assemble_tree(
            dim=d, n_pts=n_pts, orig=orig, ext=ext,
            perm=ex.to_host(perm_d, np.int32),
            sorted_morton=ex.to_host(skeys_d, np.int64),
            sorted_points=ex.to_host(sorted_pts_d, np.float64),
            box_starts=ex.to_host(box_starts_d, np.int64),
            box_ends=ex.to_host(box_ends_d, np.int64),
            parents=ex.to_host(parents_d, np.int32),
            children=ex.to_host(children_d, np.int32),
            child_octant=ex.to_host(child_oct_d, np.int32), levels=levels_h,
            centers=ex.to_host(centers_d, np.float64),
            coords=ex.to_host(coords_d, np.int64), level_starts=level_starts,
            n_levels=n_levels, backend=ex.backend, timings=timings, karras=karras,
        )

    def _build_numpy(
        self, pts: np.ndarray, d: int, orig: np.ndarray, ext: float, max_ppl: int,
        max_lev: int, n_bits_ax: int, pad_bits: int, keep_karras: bool,
        timings: dict[str, float],
    ) -> DeviceTree:
        n_pts, n_ch, n_int = int(pts.shape[0]), 1 << d, int(pts.shape[0]) - 1
        t0 = time.perf_counter()
        scaled = (pts - orig[None, :]) / ext * float(1 << n_bits_ax)
        coords_p = np.clip(
            np.floor(scaled).astype(np.int64), 0, (1 << n_bits_ax) - 1
        )
        raw_keys = encode_morton_level_i64(coords_p, d, n_bits_ax)
        timings["morton_encode"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        perm = np.argsort(raw_keys, kind="stable").astype(np.int32)
        skeys = np.ascontiguousarray(raw_keys[perm], np.int64)
        timings["radix_sort"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        kl, kr, _, _, kd, klo, khi, kp, lp = _karras_radix_tree_numpy(skeys)
        timings["karras_radix_tree"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        k_lev, k_cnt = np.clip((kd - pad_bits) // d, 0, max_lev), khi - klo + 1

        def _rep(node: int) -> int:
            lv, cur = int(k_lev[node]), node
            for _ in range(d - 1):
                if cur == 0 or int(k_lev[p := int(kp[cur])]) != lv:
                    break
                cur = p
            return cur

        raw_b: list[tuple[int, int, int]] = []
        for i in range(n_int):
            lv_u, cnt_u = int(k_lev[i]), int(k_cnt[i])
            lo_i, hi_i = int(klo[i]), int(khi[i]) + 1
            if i == 0:
                end_0 = 0 if cnt_u <= max_ppl else lv_u
                raw_b.extend((lv, lo_i, hi_i) for lv in range(end_0 + 1))
            elif (
                (p0l := int(k_lev[p0 := int(kp[i])])) < lv_u
                and p0l < max_lev and int(k_cnt[_rep(p0)]) > max_ppl
            ):
                end_l = p0l + 1 if cnt_u <= max_ppl else lv_u
                raw_b.extend((lv, lo_i, hi_i) for lv in range(p0l + 1, end_l + 1))
        for p_i in range(n_pts):
            p0 = int(lp[p_i])
            if int(k_lev[p0]) < max_lev and int(k_cnt[_rep(p0)]) > max_ppl:
                raw_b.append((int(k_lev[p0]) + 1, p_i, p_i + 1))
        raw_b.sort(key=lambda t: (t[0], t[1]))
        nb = len(raw_b)
        levels = np.asarray([b[0] for b in raw_b], np.int32)
        b_st = np.asarray([b[1] for b in raw_b], np.int64)
        b_en = np.asarray([b[2] for b in raw_b], np.int64)
        sh = (n_bits_ax - levels.astype(np.int64))[:, None]
        coords = np.ascontiguousarray(coords_p[perm][b_st] >> sh, np.int64)
        h_a = ext / (np.int64(1) << levels.astype(np.int64)).astype(np.float64)
        centers = np.ascontiguousarray(
            orig[:, None] + (coords.T.astype(np.float64) + 0.5) * h_a[None, :]
        )
        coct = sum(((coords[:, a] & 1).astype(np.int32)) << a for a in range(d))
        coct[levels == 0] = 0
        level_starts, n_levels = _compute_level_starts(levels)
        parents, children = np.zeros(nb, np.int32), np.zeros((n_ch, nb), np.int32)
        for lv in range(1, n_levels):
            p0s, p1s = int(level_starts[lv - 1]), int(level_starts[lv])
            b0s, b1s = int(level_starts[lv]), int(level_starts[lv + 1])
            if b0s < b1s:
                pos = np.searchsorted(b_st[p0s:p1s], b_st[b0s:b1s], side="right")
                pids = (p0s + pos - 1).astype(np.int32)
                bids = np.arange(b0s, b1s, dtype=np.int32)
                parents[bids], children[coct[bids], pids] = pids, bids
        timings["octree_compact"] = time.perf_counter() - t0
        return _assemble_tree(
            dim=d, n_pts=n_pts, orig=orig, ext=ext, perm=perm, sorted_morton=skeys,
            sorted_points=np.ascontiguousarray(pts[perm], np.float64),
            box_starts=b_st, box_ends=b_en, parents=parents, children=children,
            child_octant=coct, levels=levels, centers=centers, coords=coords,
            level_starts=level_starts, n_levels=n_levels, backend="numpy",
            timings=timings, karras=(kl, kr, kp) if keep_karras else None,
        )


def build_device_tree(
    points: np.ndarray, dim: int | None = None, max_particles_per_leaf: int = 16,
    *, backend: DeviceBackend = "auto", queue: Any | None = None,
    transform: str = "auto", origin: np.ndarray | Sequence[float] | None = None,
    extent: float | None = None, max_level: int | None = None,
    keep_karras: bool = False,
) -> DeviceTree:
    """Build an FMM quadtree or octree from *points* using device compute kernels."""
    return DeviceTreeBuilder(
        backend=backend, queue=queue, transform=transform
    ).build(
        points, dim=dim, max_particles_per_leaf=max_particles_per_leaf,
        origin=origin, extent=extent, max_level=max_level, keep_karras=keep_karras,
    )
