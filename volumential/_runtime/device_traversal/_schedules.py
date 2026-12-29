# SPDX-License-Identifier: MIT
"""Cached OpenCL and native-C schedule builders for device traversal."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import loopty
import numpy as np
from loopty import (
    Rows,
    Schedule,
)

from volumential._runtime.device_traversal._backend import _COOP_LANES
from volumential._runtime.device_traversal._kernels_stage1 import (
    blelloch_add_offsets_i32_kernel,
    blelloch_scan_blocks_i32_kernel,
    device_morton_encode_2d_kernel,
    device_morton_encode_3d_kernel,
    iota_i32_kernel,
    karras_count_octree_boxes_kernel,
    karras_emit_octree_boxes_kernel,
    karras_radix_tree_kernel,
    karras_resolve_oct_rep_kernel,
    karras_scatter_parents_side_kernel,
    octree_gather_and_geom_kernel,
    octree_link_parents_kernel,
    radix_apply_scatter_kernel,
    radix_compute_pos_8bit_kernel,
    radix_histogram_8bit_kernel,
    reorder_points_kernel,
    scatter_children_unique_kernel,
)
from volumential._runtime.device_traversal._kernels_stage23 import (
    colleague_build_level_kernel,
    colleague_list1_case_kernel,
    colleague_list2_query_kernel,
    coop_ballot_mac_step_kernel,
    fused_m2p_laplace_2d_kernel,
    fused_m2p_laplace_3d_kernel,
    fused_p2p_laplace_2d_kernel,
    fused_p2p_laplace_3d_kernel,
)
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_schedule,
)
from volumential._runtime.schedule import (
    nat_size_handle,
    parallel_1d,
)


_OCL_SCALAR_CTYPE: dict[str, Any] = {
    "int": np.int32,
    "long": np.int64,
    "uint": np.uint32,
    "ulong": np.uint64,
    "unsigned int": np.uint32,
    "unsigned long": np.uint64,
    "double": np.float64,
    "float": np.float32,
    "char": np.int8,
    "uchar": np.uint8,
    "bool": np.int8,
}

_OCL_PROG_CACHE: dict[
    tuple[Any, Any], tuple[Any, str, tuple[tuple[bool, str, str], ...], int]
] = {}

def _parse_ocl_kernel_sig(
    src: str,
) -> tuple[str, tuple[tuple[bool, str, str], ...], int]:
    """Parse ``(fn_name, params, wg_x)`` from Loopty-emitted OpenCL C source."""
    m_wg = re.search(r"reqd_work_group_size\(\s*(\d+)\s*,", src)
    wg_x = int(m_wg.group(1)) if m_wg is not None else 1
    m_sig = re.search(
        r"__kernel\s+void\s+(?:__attribute__\s*\(\(.*?\)\)\s*)?(\w+)\s*\(([^)]*)\)",
        src,
        flags=re.DOTALL,
    )
    if m_sig is None:
        raise RuntimeError("Could not parse __kernel signature from Loopty OpenCL")
    fn_name = m_sig.group(1)
    raw_params = m_sig.group(2)
    params: list[tuple[bool, str, str]] = []
    for chunk in raw_params.split(","):
        tok = chunk.strip()
        if not tok:
            continue
        is_ptr = "*" in tok
        pname = tok.split()[-1].lstrip("*")
        if is_ptr:
            base = (
                tok[: tok.find("*")]
                .replace("__global", "")
                .replace("global", "")
                .replace("const", "")
                .replace("__restrict__", "")
                .strip()
            )
            params.append((True, base, pname))
        else:
            ctype = (
                tok[: tok.rfind(pname)]
                .replace("const", "")
                .replace("__restrict__", "")
                .strip()
            )
            params.append((False, ctype, pname))
    return fn_name, tuple(params), wg_x

def _compile_ocl_schedule(
    sched: Schedule, ctx: Any
) -> tuple[Any, str, tuple[tuple[bool, str, str], ...], int]:
    """Compile and cache Loopty-emitted OpenCL C for *sched* on *ctx*."""
    key = (ctx, sched)
    cached = _OCL_PROG_CACHE.get(key)
    if cached is not None:
        return cached
    ok, reason = sched.buildable
    if not ok:
        raise RuntimeError(f"Unbuildable Loopty OpenCL schedule: {reason}")
    import pyopencl as cl

    src = loopty.emit_code(sched)
    fn_name, params, wg_x = _parse_ocl_kernel_sig(src)
    # Guard against legacy NVIDIA OpenCL 1.2 PTX optimizer miscompiling the
    # binary-search read-after-write loop in octree_link_parents_kernel, and
    # against PoCL 7.0 LLVM InstCombine blowup on nested P2P reduction expressions.
    build_opts: list[str] = []
    if (
        fn_name == "octree_link_parents_kernel"
        and any(
            "nvidia" in str(getattr(d, "vendor", "")).lower() for d in ctx.devices
        )
    ) or (
        fn_name.startswith(("fused_p2p_laplace_", "fused_m2p_laplace_"))
        and any(bool(d.type & cl.device_type.CPU) for d in ctx.devices)
    ):
        build_opts.append("-cl-opt-disable")
    prg = cl.Program(ctx, src).build(options=build_opts)
    kern = cl.Kernel(prg, fn_name)
    if len(_OCL_PROG_CACHE) >= 512:
        _OCL_PROG_CACHE.clear()
    entry = (kern, fn_name, params, wg_x)
    _OCL_PROG_CACHE[key] = entry
    return entry

def _extract_ocl_buffer(val: Any, ctype: str, queue: Any) -> Any:
    """Return a zero-offset, dtype-matched OpenCL ``Buffer`` for an array."""
    arr = val.values if isinstance(val, Rows) else val
    exp_dtype = _OCL_SCALAR_CTYPE.get(ctype)
    if (
        exp_dtype is not None
        and hasattr(arr, "dtype")
        and np.dtype(arr.dtype) != np.dtype(exp_dtype)
    ):
        arr = arr.astype(exp_dtype, queue=queue)
    elif hasattr(arr, "offset") and int(arr.offset) != 0:
        arr = arr.copy()
    return arr.data if hasattr(arr, "data") else arr

def _resolve_ocl_sizes(
    term_params: Sequence[tuple[str, Any]], kwargs: dict[str, Any]
) -> dict[str, int]:
    """Resolve symbolic Loopty dimension sizes from OpenCL launch *kwargs*."""
    sizes: dict[str, int] = {}
    for pname, ptyp in term_params:
        val = kwargs.get(pname)
        if val is None:
            continue
        axes = getattr(ptyp, "axes", None)
        if axes is None:
            if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                sizes.setdefault(pname, int(val))
            continue
        ragged = getattr(ptyp, "ragged", None) or (False,) * len(axes)
        if isinstance(val, Rows):
            if axes and not ragged[0]:
                ax0_name = getattr(axes[0], "name", None)
                if isinstance(ax0_name, str) and val.offsets is not None:
                    sizes.setdefault(ax0_name, int(val.offsets.shape[0]) - 1)
            continue
        shape = getattr(val, "shape", None)
        if shape is None:
            continue
        for ax_expr, is_rag, ext in zip(axes, ragged, shape, strict=False):
            if is_rag:
                continue
            ax_name = getattr(ax_expr, "name", None)
            if isinstance(ax_name, str):
                sizes.setdefault(ax_name, int(ext))
    return sizes

def _launch_ocl_schedule(
    sched: Schedule,
    queue: Any,
    *,
    n_items: int | None = None,
    n_groups: int | None = None,
    force_direct: bool = False,
    **kwargs: Any,
) -> None:
    """Launch a Loopty OpenCL ``Schedule`` on device buffers with zero host copies.

    Every kernel is first verified by Loopty ISL (``sched.buildable == (True, "")``)
    and lowered via ``loopty.emit_code(sched)``. Kernels without runtime value
    checks can dispatch via ``sched.launch`` directly; data-dependent kernels
    and hot radix passes execute the cached compiled ``cl.Kernel`` directly on
    the OpenCL device without host-side value replay.
    """
    if not force_direct and sched.term.access_check_sizes == ():
        sched.launch(queue, **kwargs)
        return

    kern, _fn_name, params, wg_x = _compile_ocl_schedule(sched, queue.context)
    sizes = _resolve_ocl_sizes(sched.term.params, kwargs)
    if n_groups is not None:
        if n_groups <= 0:
            return
        gsize = (int(n_groups) * wg_x,)
        lsize = (wg_x,)
    else:
        if n_items is None or n_items <= 0:
            return
        gsize = (((int(n_items) + wg_x - 1) // wg_x) * wg_x,)
        lsize = (wg_x,)
    # Map any Rows ragged offsets for ``off_<dim>`` pointer arguments.
    rows_offsets: dict[str, Any] = {}
    for val in kwargs.values():
        if isinstance(val, Rows) and val.offsets is not None:
            rows_offsets["__default__"] = val.offsets
    cl_args: list[Any] = []
    for is_ptr, ctype, pname in params:
        if is_ptr:
            if pname in kwargs:
                cl_args.append(_extract_ocl_buffer(kwargs[pname], ctype, queue))
            elif pname.startswith("off_") and "__default__" in rows_offsets:
                cl_args.append(
                    _extract_ocl_buffer(rows_offsets["__default__"], ctype, queue)
                )
            else:
                raise KeyError(f"Missing OpenCL pointer argument {pname!r}")
        else:
            if pname in kwargs:
                raw = kwargs[pname]
            elif pname in sizes:
                raw = sizes[pname]
            elif "_stride" in pname:
                arr_name, ax_str = pname.rsplit("_stride", 1)
                arr_obj = kwargs[arr_name]
                ax = int(ax_str)
                raw = int(arr_obj.strides[ax] // arr_obj.dtype.itemsize)
            else:
                raise KeyError(f"Missing OpenCL scalar argument {pname!r}")
            cl_args.append(_OCL_SCALAR_CTYPE[ctype](raw))
    kern(queue, gsize, lsize, *cl_args)

def _make_1d_ocl_sched(kern: Any, loop_name: str):
    """Build a cached lazy 1D OpenCL schedule factory for *kern*."""

    @lru_cache(maxsize=16)
    def _sched(transform_kind: str = "auto", wg_size: int = 64) -> Schedule:
        return parallel_1d(
            kern, getattr(kern, loop_name), transform_kind, wg_size
        )

    return _sched

def _make_1d_c_kernel(kern: Any, loop_name: str):
    """Build a cached lazy compiled Native-C OpenMP kernel factory for *kern*."""

    @lru_cache(maxsize=8)
    def _build() -> NativeCKernel:
        sched = Schedule(kern, target="c").parallel(getattr(kern, loop_name))
        return compile_native_c_schedule(sched)

    return _build

_morton_2d_ocl = _make_1d_ocl_sched(device_morton_encode_2d_kernel, "i")

_morton_3d_ocl = _make_1d_ocl_sched(device_morton_encode_3d_kernel, "i")

_morton_2d_c = _make_1d_c_kernel(device_morton_encode_2d_kernel, "i")

_morton_3d_c = _make_1d_c_kernel(device_morton_encode_3d_kernel, "i")

@lru_cache(maxsize=16)
def _radix_hist_ocl(
    block_stride: int, transform_kind: str = "auto", wg_size: int = 64
) -> Schedule:
    k = radix_histogram_8bit_kernel.specialize(block_stride=int(block_stride))
    return parallel_1d(k, k.b, transform_kind, wg_size)

@lru_cache(maxsize=8)
def _radix_hist_c(block_stride: int) -> NativeCKernel:
    k = radix_histogram_8bit_kernel.specialize(block_stride=int(block_stride))
    return compile_native_c_schedule(Schedule(k, target="c").parallel(k.b))

@lru_cache(maxsize=16)
def _scan_blocks_ocl(
    block_stride: int, transform_kind: str = "auto", wg_size: int = 64
) -> Schedule:
    k = blelloch_scan_blocks_i32_kernel.specialize(block_stride=int(block_stride))
    return parallel_1d(k, k.b, transform_kind, wg_size)

@lru_cache(maxsize=8)
def _scan_blocks_c(block_stride: int) -> NativeCKernel:
    k = blelloch_scan_blocks_i32_kernel.specialize(block_stride=int(block_stride))
    return compile_native_c_schedule(Schedule(k, target="c").parallel(k.b))

@lru_cache(maxsize=16)
def _scan_add_ocl(
    block_stride: int, transform_kind: str = "auto", wg_size: int = 64
) -> Schedule:
    k = blelloch_add_offsets_i32_kernel.specialize(block_stride=int(block_stride))
    return parallel_1d(k, k.i, transform_kind, wg_size)

@lru_cache(maxsize=8)
def _scan_add_c(block_stride: int) -> NativeCKernel:
    k = blelloch_add_offsets_i32_kernel.specialize(block_stride=int(block_stride))
    return compile_native_c_schedule(Schedule(k, target="c").parallel(k.i))

@lru_cache(maxsize=16)
def _radix_pos_ocl(
    block_stride: int, transform_kind: str = "auto", wg_size: int = 64
) -> Schedule:
    k = radix_compute_pos_8bit_kernel.specialize(block_stride=int(block_stride))
    return parallel_1d(k, k.b, transform_kind, wg_size)

@lru_cache(maxsize=8)
def _radix_pos_c(block_stride: int) -> NativeCKernel:
    k = radix_compute_pos_8bit_kernel.specialize(block_stride=int(block_stride))
    return compile_native_c_schedule(Schedule(k, target="c").parallel(k.b))

_radix_scatter_ocl = _make_1d_ocl_sched(radix_apply_scatter_kernel, "i")

_radix_scatter_c = _make_1d_c_kernel(radix_apply_scatter_kernel, "i")

_iota_ocl = _make_1d_ocl_sched(iota_i32_kernel, "i")

_iota_c = _make_1d_c_kernel(iota_i32_kernel, "i")

_karras_ocl = _make_1d_ocl_sched(karras_radix_tree_kernel, "i")

_karras_c = _make_1d_c_kernel(karras_radix_tree_kernel, "i")

_karras_parents_ocl = _make_1d_ocl_sched(karras_scatter_parents_side_kernel, "i")

_karras_parents_c = _make_1d_c_kernel(karras_scatter_parents_side_kernel, "i")

_karras_rep_ocl = _make_1d_ocl_sched(karras_resolve_oct_rep_kernel, "i")

_karras_rep_c = _make_1d_c_kernel(karras_resolve_oct_rep_kernel, "i")

_karras_count_ocl = _make_1d_ocl_sched(karras_count_octree_boxes_kernel, "idx")

_karras_count_c = _make_1d_c_kernel(karras_count_octree_boxes_kernel, "idx")

_karras_emit_ocl = _make_1d_ocl_sched(karras_emit_octree_boxes_kernel, "idx")

_karras_emit_c = _make_1d_c_kernel(karras_emit_octree_boxes_kernel, "idx")

_octree_gather_ocl = _make_1d_ocl_sched(octree_gather_and_geom_kernel, "b")

_octree_gather_c = _make_1d_c_kernel(octree_gather_and_geom_kernel, "b")

_octree_link_ocl = _make_1d_ocl_sched(octree_link_parents_kernel, "b")

_octree_link_c = _make_1d_c_kernel(octree_link_parents_kernel, "b")

_scatter_ch_ocl = _make_1d_ocl_sched(scatter_children_unique_kernel, "i")

_scatter_ch_c = _make_1d_c_kernel(scatter_children_unique_kernel, "i")

_reorder_pts_ocl = _make_1d_ocl_sched(reorder_points_kernel, "i")

_reorder_pts_c = _make_1d_c_kernel(reorder_points_kernel, "i")

_colleague_level_ocl = _make_1d_ocl_sched(colleague_build_level_kernel, "i")

_colleague_level_c = _make_1d_c_kernel(colleague_build_level_kernel, "i")

_colleague_l1_case_ocl = _make_1d_ocl_sched(colleague_list1_case_kernel, "i")

_colleague_l1_case_c = _make_1d_c_kernel(colleague_list1_case_kernel, "i")

_colleague_l2_ocl = _make_1d_ocl_sched(colleague_list2_query_kernel, "qi")

_colleague_l2_c = _make_1d_c_kernel(colleague_list2_query_kernel, "qi")

@lru_cache(maxsize=8)
def _coop_ballot_step_ocl(transform_kind: str = "gpu") -> Schedule:
    """Build 32-lane cooperative OpenCL schedule for GPU or PoCL CPU.

    GPU targets use 32-item work-groups with ``__local`` ballot scratchpads
    (640 B < 1 KiB) and automatic ``barrier(CLK_LOCAL_MEM_FENCE)`` fences.
    CPU OpenCL (PoCL) maps one work-group per leaf with private 32-entry
    L1 arrays to avoid PoCL barrier replication overhead.
    """
    k = coop_ballot_mac_step_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(nat_size_handle(k, "lanes") == _COOP_LANES)
            .assume(nat_size_handle(k, "n_batch_d") == _COOP_LANES)
            .contract(k.cand_p, lambda g, lane: 0, memory="private")
            .contract(k.cand, lambda g, lane: lane, memory="private")
            .contract(k.cls, lambda g, lane: lane, memory="private")
            .contract(k.far_off, lambda g, lane: lane, memory="private")
            .contract(k.p2p_off, lambda g, lane: lane, memory="private")
            .contract(k.push_off, lambda g, lane: lane, memory="private")
            .on_groups(k.g)
        )
    return (
        Schedule(k, target="opencl")
        .assume(nat_size_handle(k, "lanes") == _COOP_LANES)
        .assume(nat_size_handle(k, "n_batch_d") == _COOP_LANES)
        .contract(k.cand_p, lambda g, lane: 0, memory="private")
        .contract(k.cand, lambda g, lane: lane, memory="local")
        .contract(k.cls, lambda g, lane: lane, memory="local")
        .contract(k.far_off, lambda g, lane: lane, memory="local")
        .contract(k.p2p_off, lambda g, lane: lane, memory="local")
        .contract(k.push_off, lambda g, lane: lane, memory="local")
        .split(k.s_i, _COOP_LANES)
        .on_groups(k.g)
        .on_items(k.tid, k.l_i, k.t_out, k.s_i.inner, k.t_stat)
    )

@lru_cache(maxsize=4)
def _coop_ballot_step_c() -> NativeCKernel:
    """Build Native-C OpenMP schedule for the 32-lane cooperative MAC step."""
    k = coop_ballot_mac_step_kernel
    sched = (
        Schedule(k, target="c")
        .assume(nat_size_handle(k, "lanes") == _COOP_LANES)
        .assume(nat_size_handle(k, "n_batch_d") == _COOP_LANES)
        .contract(k.cand_p, lambda g, lane: 0, memory="private")
        .contract(k.cand, lambda g, lane: lane, memory="private")
        .contract(k.cls, lambda g, lane: lane, memory="private")
        .contract(k.far_off, lambda g, lane: lane, memory="private")
        .contract(k.p2p_off, lambda g, lane: lane, memory="private")
        .contract(k.push_off, lambda g, lane: lane, memory="private")
        .parallel(k.g)
    )
    return compile_native_c_schedule(sched)

_fused_p2p_3d_ocl = _make_1d_ocl_sched(fused_p2p_laplace_3d_kernel, "qi")

_fused_p2p_3d_c = _make_1d_c_kernel(fused_p2p_laplace_3d_kernel, "qi")

_fused_p2p_2d_ocl = _make_1d_ocl_sched(fused_p2p_laplace_2d_kernel, "qi")

_fused_p2p_2d_c = _make_1d_c_kernel(fused_p2p_laplace_2d_kernel, "qi")

_fused_m2p_3d_ocl = _make_1d_ocl_sched(fused_m2p_laplace_3d_kernel, "qi")

_fused_m2p_3d_c = _make_1d_c_kernel(fused_m2p_laplace_3d_kernel, "qi")

_fused_m2p_2d_ocl = _make_1d_ocl_sched(fused_m2p_laplace_2d_kernel, "qi")

_fused_m2p_2d_c = _make_1d_c_kernel(fused_m2p_laplace_2d_kernel, "qi")
