# SPDX-License-Identifier: MIT
"""Unified OpenCL/Native-C execution context, schedules, scan, and radix sort."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import loopty
import numpy as np
from loopty import Rows, Schedule

from volumential._runtime._weak_cache import WeakContextSubkeyLRUCache
from volumential._runtime.device import resolve_transform_kind, to_device, to_host
from volumential._runtime.device_traversal import _kernels as _dk
from volumential._runtime.device_traversal._backend import (
    _COOP_LANES,
    _RADIX_BINS,
    _RADIX_BITS,
    _RADIX_BLOCK_SIZE_CPU,
    _RADIX_BLOCK_SIZE_GPU,
    _SCAN_BLOCK_SIZE,
    DeviceBackend,
    ResolvedDeviceBackend,
    resolve_device_backend,
)
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_schedule,
)
from volumential._runtime.schedule import (
    nat_size_handle,
    parallel_1d,
    select_1d_schedule,
)


_OCL_SCALAR_CTYPE: dict[str, Any] = {
    "int": np.int32, "long": np.int64, "uint": np.uint32, "ulong": np.uint64,
    "unsigned int": np.uint32, "unsigned long": np.uint64,
    "double": np.float64, "float": np.float32,
    "char": np.int8, "uchar": np.uint8, "bool": np.int8,
}

# ABA-safe weak cache keyed by cl.Context -> frees PoCL LLVM programs on GC.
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


def _parse_ocl_kernel_sig(
    src: str,
) -> tuple[str, tuple[tuple[bool, str, str], ...], int]:
    """Parse ``(fn_name, params, wg_x)`` from Loopty-emitted OpenCL C source."""
    m_wg = re.search(r"reqd_work_group_size\(\s*(\d+)\s*,", src)
    wg_x = int(m_wg.group(1)) if m_wg is not None else 1
    m_sig = re.search(
        r"__kernel\s+void\s+(?:__attribute__\s*\(\(.*?\)\)\s*)?(\w+)\s*\(([^)]*)\)",
        src, flags=re.DOTALL,
    )
    if m_sig is None:
        raise RuntimeError("Could not parse __kernel signature from Loopty OpenCL")
    params: list[tuple[bool, str, str]] = []
    for chunk in m_sig.group(2).split(","):
        if not (tok := chunk.strip()):
            continue
        pname, is_ptr = tok.split()[-1].lstrip("*"), "*" in tok
        raw_t = tok[: tok.find("*")] if is_ptr else tok[: tok.rfind(pname)]
        for kw in ("__global", "global", "const", "__restrict__"):
            raw_t = raw_t.replace(kw, "")
        params.append((is_ptr, raw_t.strip(), pname))
    return m_sig.group(1), tuple(params), wg_x


def _compile_ocl_schedule(
    sched: Schedule, ctx: Any
) -> tuple[Any, str, tuple[tuple[bool, str, str], ...], int]:
    """Compile and cache Loopty-emitted OpenCL C for *sched* on *ctx*."""
    if (cached := _OCL_PROG_CACHE.get(ctx, sched)) is not None:
        return cached
    if not (b := sched.buildable)[0]:
        raise RuntimeError(f"Unbuildable Loopty OpenCL schedule: {b[1]}")
    import pyopencl as cl

    fn_name, params, wg_x = _parse_ocl_kernel_sig(src := loopty.emit_code(sched))
    is_nv = any(
        "nvidia" in str(getattr(d, "vendor", "")).lower() for d in ctx.devices
    )
    is_cpu = any(bool(d.type & cl.device_type.CPU) for d in ctx.devices)
    is_fused = fn_name.startswith(("fused_p2p_laplace", "fused_m2p_laplace"))
    opts = (
        ["-cl-opt-disable"]
        if (fn_name == "octree_link_parents_kernel" and is_nv)
        or (is_fused and is_cpu)
        else []
    )
    prg = cl.Program(ctx, src).build(options=opts)
    entry = (cl.Kernel(prg, fn_name), fn_name, params, wg_x)
    _OCL_PROG_CACHE.put(ctx, sched, entry)
    return entry


def _extract_ocl_buffer(val: Any, ctype: str, queue: Any) -> Any:
    """Return a zero-offset, dtype-matched OpenCL ``Buffer`` for an array."""
    arr = val.values if isinstance(val, Rows) else val
    exp = _OCL_SCALAR_CTYPE.get(ctype)
    if exp is not None and hasattr(arr, "dtype") and np.dtype(arr.dtype) != exp:
        arr = arr.astype(exp, queue=queue)
    elif hasattr(arr, "offset") and int(arr.offset) != 0:
        arr = arr.copy()
    return arr.data if hasattr(arr, "data") else arr


def _resolve_ocl_sizes(
    term_params: Sequence[tuple[str, Any]], kwargs: dict[str, Any]
) -> dict[str, int]:
    """Resolve symbolic Loopty dimension sizes from OpenCL launch *kwargs*."""
    sizes: dict[str, int] = {}
    for pname, ptyp in term_params:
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
    return sizes


def _launch_ocl_schedule(
    sched: Schedule, queue: Any, *, n_items: int | None = None,
    n_groups: int | None = None, force_direct: bool = False, **kwargs: Any,
) -> None:
    """Launch a Loopty OpenCL ``Schedule`` on device buffers (zero host copies)."""
    if not force_direct and sched.term.access_check_sizes == ():
        sched.launch(queue, **kwargs)
        return
    kern, _, params, wg_x = _compile_ocl_schedule(sched, queue.context)
    sizes = _resolve_ocl_sizes(sched.term.params, kwargs)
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
            v.offsets
            for v in kwargs.values()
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
    """Return cached OpenCL ``Schedule`` for registered kernel *name*."""
    kern, loop_name = _KERNEL_SPECS[name]
    if block_stride is not None:
        kern = kern.specialize(block_stride=int(block_stride))
    return parallel_1d(kern, getattr(kern, loop_name), transform_kind, wg_size)


@lru_cache(maxsize=64)
def _c_kernel(name: str, block_stride: int | None = None) -> NativeCKernel:
    """Return cached compiled Native-C OpenMP kernel for *name*."""
    kern, loop_name = _KERNEL_SPECS[name]
    if block_stride is not None:
        kern = kern.specialize(block_stride=int(block_stride))
    return compile_native_c_schedule(
        Schedule(kern, target="c").parallel(getattr(kern, loop_name))
    )


def _coop_base_schedule(target: str, memory: str) -> Schedule:
    """Build common cooperative ballot schedule with contracted lane scratchpads."""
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
    """Build 32-lane cooperative OpenCL schedule for GPU or PoCL CPU."""
    k = _dk.coop_ballot_mac_step_kernel
    if transform_kind == "cpu":
        return _coop_base_schedule("opencl", "private").on_groups(k.g)
    return (
        _coop_base_schedule("opencl", "local")
        .split(k.s_i, _COOP_LANES).on_groups(k.g)
        .on_items(k.tid, k.l_i, k.t_out, k.s_i.inner, k.t_stat)
    )


@lru_cache(maxsize=4)
def _coop_ballot_step_c() -> NativeCKernel:
    """Build Native-C OpenMP kernel for the 32-lane cooperative MAC step."""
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
        """Initialize execution context for ``loopty-c`` or ``opencl``."""
        self.backend: ResolvedDeviceBackend = backend
        self.is_opencl = backend == "opencl"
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
        if self.is_opencl:
            return getattr(self._cla, kind)(self.queue, shp, dtype=dtype)
        return getattr(np, kind)(shp, dtype=dtype)

    def empty(self, shape: int | tuple[int, ...], dtype: Any) -> Any:
        """Allocate an uninitialized buffer on the active backend."""
        return self._alloc("empty", shape, dtype)

    def zeros(self, shape: int | tuple[int, ...], dtype: Any) -> Any:
        """Allocate a zero-initialized buffer on the active backend."""
        return self._alloc("zeros", shape, dtype)

    def to_dev(self, arr: np.ndarray, dtype: Any | None = None) -> Any:
        """Move or ensure contiguous array on the active backend."""
        a = (
            np.ascontiguousarray(arr, dtype=dtype)
            if dtype is not None
            else np.ascontiguousarray(arr)
        )
        return to_device(self.queue, a) if self.is_opencl else a

    def to_host(self, buf: Any, dtype: Any | None = None) -> np.ndarray:
        """Return a host NumPy array view/copy from *buf*."""
        arr = to_host(self.queue, buf) if self.is_opencl else np.asarray(buf)
        return arr.astype(dtype, copy=False) if dtype is not None else arr

    def cast_i64(self, buf: Any) -> Any:
        """Cast buffer to int64 on the active backend."""
        if self.is_opencl:
            return buf.astype(np.int64, queue=self.queue)
        return buf.astype(np.int64, copy=False)

    def finish(self) -> None:
        """Synchronize device queue when running on OpenCL."""
        if self.is_opencl and self.queue is not None:
            self.queue.finish()

    def run(
        self, name: str, *, n_items: int | None = None,
        block_stride: int | None = None, force_direct: bool = False, **kwargs: Any,
    ) -> None:
        """Launch registered kernel *name* on Native-C or OpenCL."""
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
        """Launch the 32-lane cooperative ballot MAC step kernel."""
        if self.is_opencl:
            _launch_ocl_schedule(
                _coop_ballot_step_ocl(self.kind), self.queue,
                n_groups=n_groups, **kwargs,
            )
        else:
            _coop_ballot_step_c()(**kwargs)


def _exclusive_scan_exec(ex: _DeviceExec, inp: Any) -> tuple[Any, int]:
    """Run hierarchical Blelloch exclusive scan on Native-C or OpenCL."""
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
    """Run multi-pass 8-bit stable LSD radix sort on Native-C or OpenCL."""
    if (n := int(keys.shape[0])) <= 1:
        return (keys, vals) if ex.is_opencl else (keys.copy(), vals.copy())
    bs = (
        _RADIX_BLOCK_SIZE_GPU
        if (ex.is_opencl and ex.kind == "gpu")
        else _RADIX_BLOCK_SIZE_CPU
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
    out = np.empty(n, dtype=np.int32)
    out[0] = 0
    if n > 1:
        np.cumsum(arr[:-1], out=out[1:], dtype=np.int64)
    return out, int(out[-1]) + int(arr[-1])


def device_radix_sort_pairs(
    keys: np.ndarray, values: np.ndarray, *, n_bits: int = 60,
    backend: DeviceBackend = "auto", queue: Any | None = None,
    transform: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Stable 8-bit parallel radix sort of non-negative ``(int64, int32)`` pairs."""
    k = np.ascontiguousarray(keys, np.int64)
    v = np.ascontiguousarray(values, np.int32)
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
    return (
        np.ascontiguousarray(k[order], dtype=np.int64),
        np.ascontiguousarray(v[order], dtype=np.int32),
    )
