# SPDX-License-Identifier: MIT
"""Checked OpenCL schedules, device limits, and fused contraction planners."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Schedule

from volumential._runtime.schedule import (
    nat_size_handle,
    next_pow2_at_least,
    parallel_1d,
    parallel_2d,
)
from volumential._runtime.tensor_ops import kernels as _k


if TYPE_CHECKING:
    _DT = np.dtype | type
    _ISeq = Sequence[int]
    _TInt = tuple[int, ...]
    _WG3 = tuple[int, int, int]
    _WG4 = tuple[int, int, int, int]
    _DT4 = tuple[str, str, str, str]

_DEFAULT_LOCAL_MEM_CAP, _DEFAULT_PRIVATE_SLICE_CAP = 32 * 1024, 512

def _pkg_attr(name: str, default: Any) -> Any:
    """Resolve *name* on the parent ``tensor_ops`` package for monkeypatch parity."""
    pkg = sys.modules.get(__package__ or "")
    return getattr(pkg, name, default) if pkg is not None else default
def _is_complex_dtype(dtype: _DT | str) -> bool:
    """Return ``True`` if *dtype* is a complex floating-point dtype."""
    return bool(np.issubdtype(np.dtype(dtype), np.complexfloating))
def _prev_pow2(val: int) -> int:
    """Return the largest power of two ``<= val`` (at least 1)."""
    return 1 if val <= 1 else 1 << (val.bit_length() - 1)
def _pos_int(val: Any) -> int | None:
    """Return ``int(val)`` when *val* is a positive non-bool int, else ``None``."""
    ok = isinstance(val, int) and not isinstance(val, bool) and val >= 1
    return int(val) if ok else None
def _query_device_wg_limits(cl_device: Any, default_wg: int, n_axes: int) -> _TInt:
    """Return ``(max_wg, max_l0, ...)`` clamped to *cl_device* limits."""
    defaults = (default_wg, default_wg, default_wg, 64)[: n_axes + 1]
    if cl_device is None:
        return defaults
    raw = _pos_int(getattr(cl_device, "max_work_group_size", None))
    max_wg = min(default_wg, raw or default_wg)
    caps = [min(max_wg, defaults[i + 1]) for i in range(n_axes)]
    items = getattr(cl_device, "max_work_item_sizes", None)
    if isinstance(items, Sequence) and not isinstance(items, str | bytes):
        for ax in range(n_axes):
            v = _pos_int(items[ax]) if ax < len(items) else (1 if ax > 0 else None)
            if v is not None:
                caps[ax] = min(max_wg, v)
    return (max_wg, *caps)
def _device_wg_limits(cl_device: Any) -> _WG3:
    """Return portable ``(max_wg, max_l0, max_l1)`` clamped to *cl_device* limits."""
    a, b, c = _query_device_wg_limits(cl_device, 256, 2)
    return (a, b, c)
def _device_3d_box_wg_limits(cl_device: Any) -> _WG4:
    """Return ``(max_wg, max_l0, max_l1, max_l2)`` for 1-WG-per-box 3D kernels."""
    a, b, c, d = _query_device_wg_limits(cl_device, 512, 3)
    return (a, b, c, d)
def _local_mem_budget_bytes(cl_device: Any, explicit: int | None = None) -> int:
    """Return ``__local`` scratchpad byte cap ``<= min(32 KiB, local_mem // 2)``."""
    if explicit is not None:
        return max(0, int(explicit))
    raw = _pos_int(getattr(cl_device, "local_mem_size", None)) if cl_device else None
    return min(_DEFAULT_LOCAL_MEM_CAP, raw // 2) if raw else _DEFAULT_LOCAL_MEM_CAP

def _pick_order(in_axes: _ISeq, out_axes: _ISeq, *, multistage: bool) -> str:
    """Choose ``'fwd'`` or ``'rev'`` separable contraction order for 2D/3D."""
    if len(in_axes) not in (2, 3):
        return "fwd"
    ia, oa = [int(v) for v in in_axes], [int(v) for v in out_axes]
    if len(ia) == 2:
        fwd_f = oa[0] * ia[0] * ia[1] + oa[0] * oa[1] * ia[1]
        rev_f = ia[0] * ia[1] * oa[1] + oa[0] * ia[0] * oa[1]
        if not multistage:
            rk, fk = (ia[0] * oa[1], rev_f), (oa[0] * ia[1], fwd_f)
            return "rev" if rk < fk else "fwd"
        tie = "fwd" if oa[0] <= ia[0] else "rev"
    else:
        fwd_f = (
            oa[0] * ia[0] * ia[1] * ia[2] + oa[0] * oa[1] * ia[1] * ia[2]
            + oa[0] * oa[1] * oa[2] * ia[2]
        )
        rev_f = (
            ia[0] * ia[1] * oa[2] * ia[2] + ia[0] * oa[1] * oa[2] * ia[1]
            + oa[0] * oa[1] * oa[2] * ia[0]
        )
        if multistage:
            tie = "fwd" if oa[0] * oa[1] <= ia[0] * ia[1] else "rev"
        else:
            tie = "rev" if ia[0] * ia[1] * oa[2] <= oa[0] * ia[1] * ia[2] else "fwd"
    return ("rev" if rev_f < fwd_f else "fwd") if rev_f != fwd_f else tie
def _choose_contract_order(in_axes: _ISeq, out_axes: _ISeq) -> str:
    """Choose ``'fwd'`` or ``'rev'`` contraction order minimizing FLOPs/scratch."""
    return _pick_order(in_axes, out_axes, multistage=False)
def _choose_multistage_contract_order(in_axes: _ISeq, out_axes: _ISeq) -> str:
    """Choose ``'fwd'`` or ``'rev'`` order for multi-stage :func:`contract_axis`."""
    return _pick_order(in_axes, out_axes, multistage=True)

def _loop_ref(kern: Any, loop: Any) -> Any:
    """Resolve a loop handle or string loop name on *kern*."""
    return getattr(kern, loop) if isinstance(loop, str) else loop
def _make_1d_sched(
    kern: Any, loop: Any, doc: str | None = None,
    *, default_tf: str = "cpu", default_wg: int = 64,
):
    """Return a cached 1D checked OpenCL ``Schedule`` builder for *kern*."""
    lp = _loop_ref(kern, loop)
    @lru_cache(maxsize=16)
    def _sched(tk: str = default_tf, wg_size: int = default_wg) -> Schedule:
        return parallel_1d(kern, lp, tk, wg_size, allow_auto=False)
    _sched.__doc__ = doc or f"Checked OpenCL schedule for ``{kern.term.name}``."
    return _sched
def _make_2d_sched(
    kern: Any, outer: Any, inner: Any, doc: str | None = None,
    *, extra_group: Any = None, with_accumulate: bool = False,
):
    """Return a cached 2D checked OpenCL ``Schedule`` builder for *kern*."""
    def _p2d(k: Any, tk: str, wg: int, owg: int) -> Schedule:
        eg = _loop_ref(k, extra_group) if extra_group is not None else None
        return parallel_2d(
            k, _loop_ref(k, outer), _loop_ref(k, inner), tk, wg, owg,
            extra_group_loop=eg, allow_auto=False,
        )
    @lru_cache(maxsize=64)
    def _fn_acc(
        tk: str, wg: int = 1, owg: int = 1, *, accumulate: bool = False
    ) -> Schedule:
        return _p2d(kern.specialize(accumulate=bool(accumulate)), tk, wg, owg)
    @lru_cache(maxsize=64)
    def _fn_plain(tk: str, wg: int = 1, owg: int = 1) -> Schedule:
        return _p2d(kern, tk, wg, owg)
    fn = _fn_acc if with_accumulate else _fn_plain
    fn.__doc__ = doc or f"Checked OpenCL schedule for ``{kern.term.name}``."
    return fn
@lru_cache(maxsize=64)
def contract_axis_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``contract_axis_kernel``."""
    k = _k.contract_axis_kernel
    return parallel_2d(
        k, k.b, k.r, transform_kind, wg_size, outer_wg_size,
        extra_group_loop=k.o, allow_auto=False,
    )
@lru_cache(maxsize=64)
def gather_leaf_particles_schedule(
    transform_kind: str, wg_size: int = 1,
    *, weighted: bool = False, outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for leaf-particle gather kernels."""
    k = (
        _k.gather_leaf_particles_weighted_kernel
        if weighted else _k.gather_leaf_particles_kernel
    )
    return parallel_2d(
        k, k.leaf, k.m, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )
@lru_cache(maxsize=32)
def per_box_absmax_schedule(
    transform_kind: str, tile_w: int = 16, n_sub: int = 4
) -> Schedule:
    """Build a checked OpenCL schedule for ``per_box_absmax_tiled_kernel``."""
    k = _k.per_box_absmax_tiled_kernel.specialize(
        tile_w=int(tile_w), n_sub=int(n_sub)
    )
    s = Schedule(k, target="opencl")
    if transform_kind != "gpu":
        return s.contract(k.tile_max, memory="private").on_groups(k.bt, axis=0)
    return (
        s.contract(k.tile_max, memory="local", pad=(0, 0, 1)).on_groups(k.bt, axis=0)
        .on_items(k.lane, k.bo, axis=0).on_items(k.sub, k.sub_o, axis=1)
    )
@lru_cache(maxsize=64)
def contract_last_axis_gpu_schedule(
    n_in_cap: int, wg_col: int = 32, tile_b: int = 8
) -> Schedule:
    """Build a cooperative ``__local`` GPU schedule for ``inner_size == 1``."""
    cap, wc, tb = int(n_in_cap), int(wg_col), int(tile_b)
    if min(cap, wc, tb) < 1:
        raise ValueError(f"params must be >= 1, got {(cap, wc, tb)}")
    k = _k.contract_last_axis_gpu_kernel
    return (
        Schedule(k, target="opencl")
        .assume(nat_size_handle(k, "n_in") <= cap).split(k.b, tb)
        .contract(k.x_loc, lambda b, p: (b % tb, p), memory="local")
        .split(k.ps, wc).split(k.o, wc).on_groups(k.b.outer, axis=0)
        .on_items(k.ps.inner, k.o.inner, axis=0).on_items(k.b.inner, axis=1)
    )
def _choose_last_axis_gpu_params(
    cl_device: Any, outer_size: int, n_in: int, n_out: int, x_itemsize: int
) -> _WG3 | None:
    """Choose ``(n_in_cap, wg_col, tile_b)`` for ``inner_size == 1`` GPU sweeps."""
    if outer_size < 64 or n_in < 2 or n_out < 2 or n_in > 128:
        return None
    max_wg, max_l0, max_l1 = _device_wg_limits(cl_device)
    budget = _pkg_attr("_local_mem_budget_bytes", _local_mem_budget_bytes)(cl_device)
    if max_wg < 8 or max_l0 < 8 or budget < 1:
        return None
    wc = _prev_pow2(min(16 if max(n_in, n_out) <= 16 else 32, max_wg, max_l0))
    cap = next_pow2_at_least(n_in, wc) if wc >= 1 else 129
    tb = _prev_pow2(min(16 if wc <= 16 else 8, max_wg // max(wc, 1), max_l1))
    if wc < 1 or cap > 128 or tb < 1:
        return None
    while tb > 1 and tb * cap * int(x_itemsize) > budget // 2:
        tb //= 2
    return (cap, wc, tb) if tb * cap * int(x_itemsize) <= budget else None

def _specialize_contract_program(
    prog_fn: Any, dtypes: _DT4, shape_in: _TInt, shape_out: _TInt,
    take_real: bool, accumulate: bool,
) -> Any:
    """Specialize a 2D or 3D contraction ``@kernel`` program for shapes/dtypes."""
    tx_t, tf_t, tw_t, tout_t = (np.dtype(nm).type for nm in dtypes)
    kw: dict[str, Any] = {
        "n0": shape_in[0], "n1": shape_in[1], "m0": shape_out[0],
        "m1": shape_out[1], "take_real": take_real, "accumulate": accumulate,
    }
    if len(shape_in) == 3:
        kw["n2"], kw["m2"] = shape_in[2], shape_out[2]
    return prog_fn.specialize(
        {_k.T_x: tx_t, _k.T_mat: tf_t, _k.T_work: tw_t, _k.T_out: tout_t}, **kw
    )
def _fuse_stages_gpu_local(
    prog: Any, batch_loops: tuple[Any, ...], shared_arrs: tuple[Any, ...],
    wg0: int, wg1: int, wg_limits: _WG3, axis1_loops: tuple[Any, ...] | None = None,
) -> Schedule:
    """Fuse stages with ``__local`` intermediates and optional 2D item mapping."""
    max_wg, max_l0, max_l1 = wg_limits
    fits0 = wg0 <= min(max_wg, max_l0)
    kw: dict[str, Any] = {} if fits0 else {
        "local_size": _prev_pow2(min(max_wg, max_l0, 64))
    }
    sched = Schedule(prog, target="opencl").fuse_stages(
        batch_loops, shared=shared_arrs, memory="local",
        group_axis=0, alias_shared=True, **kw,
    )
    if fits0 and axis1_loops and wg1 > 1 and wg0 * wg1 <= max_wg and wg1 <= max_l1:
        sched = sched.on_items(*axis1_loops, axis=1)
    return sched
def _fuse_3d_explicit(
    prog: Any, stages: tuple[Any, Any, Any], t1_mem: str,
    ax0: tuple[Any, Any, Any], ax1: tuple[Any, Any, Any],
) -> Schedule:
    """Build an explicit 3-stage fused GPU schedule with ``t0`` in ``__local``."""
    s0, s1, s2 = stages
    return (
        Schedule(prog, target="opencl").fuse(s0.b, s1.b, s2.b)
        .contract(prog.t0, memory="local").contract(prog.t1, memory=t1_mem)
        .on_groups(s0.b, axis=0).on_items(*ax0, axis=0).on_items(*ax1, axis=1)
    )
@lru_cache(maxsize=128)
def _fused_tensor_contract_schedule_cached(
    ndim: int, shape_in: _TInt, shape_out: _TInt, dtypes: _DT4,
    take_real: bool, accumulate: bool, transform_kind: str, order: str,
    local_mem_budget: int, wg_limits: _WG3,
) -> Schedule | None:
    """Build and cache a fused ``__local``/private schedule if within budget."""
    tx_name, _tf_name, tw_name, tout_name = dtypes
    w_sz, (max_wg, max_l0, max_l1) = np.dtype(tw_name).itemsize, wg_limits
    is_rev, tag = order == "rev", ("rev" if order == "rev" else "fwd")
    def _build() -> tuple[Any, tuple[Any, ...]]:
        pfn = (
            (_k.contract_2d_rev_program if is_rev else _k.contract_2d_fwd_program)
            if ndim == 2 else
            (_k.contract_3d_rev_program if is_rev else _k.contract_3d_fwd_program)
        )
        p = _specialize_contract_program(
            pfn, dtypes, shape_in, shape_out, take_real, accumulate
        )
        st = tuple(getattr(p, f"contract_{ndim}d_s{i}_{tag}") for i in range(ndim))
        return p, st
    def _cpu_sched() -> Schedule:
        prog, stages = _build()
        return Schedule(prog, target="opencl").fuse_stages(
            tuple(s.b for s in stages),
            shared=(prog.t0,) if ndim == 2 else (prog.t0, prog.t1),
            memory="private", group_axis=0,
        )
    if ndim == 2:
        i0, i1, o0, o1 = *shape_in, *shape_out
        if (i0 * o1 if is_rev else o0 * i1) * w_sz > local_mem_budget:
            return None
        if transform_kind == "cpu":
            return _cpu_sched()
        prog, (s0, s1) = _build()
        wg0, wg1 = (o1, max(i0, o0)) if is_rev else (max(i1, o1), o0)
        return _fuse_stages_gpu_local(
            prog, (s0.b, s1.b), (prog.t0,), wg0, wg1, wg_limits,
            (s0.j0, s1.i0) if is_rev else (s0.i0, s1.i0),
        )
    i0, i1, i2, o0, o1, o2 = *shape_in, *shape_out
    if transform_kind == "gpu":
        n_in_tot, n_out_tot = i0 * i1 * i2, o0 * o1 * o2
        is_r2c = not _is_complex_dtype(tx_name) and _is_complex_dtype(tout_name)
        if take_real or (not is_r2c and n_in_tot >= 512 and n_in_tot >= n_out_tot):
            return None
    t0_b = (i0 * i1 * o2 if is_rev else o0 * i1 * i2) * w_sz
    t1_b = (i0 * o1 * o2 if is_rev else o0 * o1 * i2) * w_sz
    fits_both = t0_b + t1_b <= local_mem_budget
    if transform_kind == "cpu":
        return _cpu_sched() if fits_both else None
    wg0_p, wg1_p = (o2, max(i1, o1)) if is_rev else (max(i2, o1), o0)
    fits_2d = (
        wg0_p <= min(max_wg, max_l0) and wg1_p <= max_l1 and wg0_p * wg1_p <= max_wg
    )
    priv_ok = (
        t0_b <= local_mem_budget
        and (i0 if is_rev else i2) * w_sz <= _DEFAULT_PRIVATE_SLICE_CAP
    )
    if not (fits_both or (priv_ok and fits_2d)):
        return None
    prog, (s0, s1, s2) = _build()
    if is_rev and fits_2d:
        return _fuse_3d_explicit(
            prog, (s0, s1, s2), "local" if fits_both else "private",
            (s0.i2, s1.i2, s2.i2), (s0.j1, s1.i1, s2.i1),
        )
    if fits_both:
        w0, w1, ax1 = (
            (o2, max(i1, o1), None) if is_rev
            else (max(i2, o2), max(i1, o1), (s0.j1, s1.i1, s2.i1))
        )
        return _fuse_stages_gpu_local(
            prog, (s0.b, s1.b, s2.b), (prog.t0, prog.t1), w0, w1, wg_limits, ax1
        )
    return _fuse_3d_explicit(
        prog, (s0, s1, s2), "private",
        (s0.j2, s1.i1, s2.i1), (s0.i0, s1.i0, s2.i0),
    )
@lru_cache(maxsize=128)
def _fused_3d_slab_contract_schedule_cached(
    shape_in: _TInt, shape_out: _TInt, dtypes: _DT4,
    take_real: bool, accumulate: bool, local_mem_budget: int, wg_limits: _WG3,
) -> Schedule | None:
    """Cached ``(b, i0)``-slab 3D schedule keeping ``t0, t1`` in ``__local``."""
    i1, i2, o1, o2 = shape_in[1], shape_in[2], shape_out[1], shape_out[2]
    w_sz, (max_wg, max_l0, max_l1) = np.dtype(dtypes[2]).itemsize, wg_limits
    wg0, wg1 = max(i2, o2), max(i1, o1)
    cap = min(int(local_mem_budget), 24 * 1024)
    if (i1 * i2 + o1 * i2) * w_sz > cap or wg0 > min(max_wg, max_l0):
        return None
    prog = _specialize_contract_program(
        _k.contract_3d_slab_fwd_program, dtypes, shape_in, shape_out,
        take_real, accumulate,
    )
    s0, s1, s2 = (
        prog.contract_3d_s0_fwd, prog.contract_3d_s1_fwd, prog.contract_3d_s2_fwd_t
    )
    base = (
        Schedule(prog, target="opencl").fuse(s0.b, s1.b, s2.b)
        .fuse(s0.i0, s1.i0, s2.i0)
        .contract(prog.t0, memory="local").contract(prog.t1, memory="local")
    )
    y_lps = (s0.j1, s1.i1, s2.i1)
    if wg0 * wg1 > max_wg or wg1 > max_l1:
        l1 = min(max_l1, max_wg // wg0)
        if l1 < 1:
            return None
        for lp in y_lps:
            base = base.split(lp, l1)
        y_lps = tuple(lp.inner for lp in y_lps)
    return (
        base.on_groups(s0.b, axis=0).on_groups(s0.i0, axis=1)
        .on_items(s0.j2, s1.j2, s2.i2, axis=0).on_items(*y_lps, axis=1)
    )
def _prepare_fused_contract_args(
    ndim: int, shape_in: _ISeq, shape_out: _ISeq, x_dtype: _DT, mat_dtype: _DT,
    out_dtype: _DT | None, cl_device: Any, local_mem_budget: int | None,
) -> tuple[_TInt, _TInt, _DT4, bool, int]:
    """Validate shapes and resolve dtype names/budget for fused schedules."""
    s_in, s_out = tuple(int(v) for v in shape_in), tuple(int(v) for v in shape_out)
    if len(s_in) != ndim or len(s_out) != ndim:
        raise ValueError(f"shape_in and shape_out must have length {ndim}")
    dx, df = np.dtype(x_dtype), np.dtype(mat_dtype)
    dw = np.result_type(dx, df)
    out_dt = np.dtype(out_dtype) if out_dtype is not None else dw
    take_r = _is_complex_dtype(dw) and not _is_complex_dtype(out_dt)
    budget = _pkg_attr("_local_mem_budget_bytes", _local_mem_budget_bytes)(
        cl_device, local_mem_budget
    )
    dts = (dx.name, df.name, dw.name, out_dt.name)
    return s_in, s_out, dts, bool(take_r), budget

def _choose_3d_box_params(
    shape_in: _TInt, shape_out: _TInt, work_sz: int, out_sz: int,
    local_mem_budget: int, wg_limits: _WG4,
) -> _WG4 | None:
    """Choose ``(wg0, l1, tile_m0, n_c0)`` for 1-WG-per-box 3D GPU contraction."""
    i1, (o0, o1, o2) = shape_in[1], shape_out
    max_wg, max_l0, max_l1, max_l2 = wg_limits
    loc_b = min(int(local_mem_budget), 24 * 1024)
    t0_b, v_b = i1 * (o2 + 1) * work_sz, o1 * (o2 + 1) * work_sz
    if t0_b > loc_b or o2 > min(max_wg, max_l0) or min(o0, o1, o2) < 1:
        return None
    best: tuple[_TInt, _WG4] | None = None
    for wg0 in (3, 2, 1):
        if wg0 > min(max_l2, o0, i1, o1) or (wg0 > 1 and t0_b + v_b > loc_b):
            continue
        l1 = 0 if o2 * wg0 > max_wg else min(o1, max_l1, max_wg // (o2 * wg0))
        if l1 < 1:
            continue
        r1, wg_sz = (o1 + l1 - 1) // l1, o2 * l1 * wg0
        acc_max = 96 if wg0 > 1 else 80
        if r1 > 2 or (r1 > 1 and wg0 > 1) or wg_sz < 32 or r1 * out_sz > acc_max:
            continue
        max_tm0 = max(1, acc_max // (r1 * out_sz)) * wg0
        n_c0 = 1 if max_tm0 >= o0 else (o0 + max_tm0 - 1) // max_tm0
        tile_m0 = o0 if n_c0 == 1 else (o0 + n_c0 - 1) // n_c0
        acc_b = r1 * ((tile_m0 + wg0 - 1) // wg0) * out_sz
        if tile_m0 >= wg0 and acc_b <= acc_max:
            cand = ((r1, n_c0, wg0, acc_b, -wg_sz), (wg0, l1, tile_m0, n_c0))
            if best is None or cand[0] < best[0]:
                best = cand
    return None if best is None else best[1]
def _warp_tail_waste(wg_size: int, warp_size: int = 32) -> float:
    """Return fractional idle SIMD lanes on a ``warp_size``-lane GPU warp."""
    padded = ((wg_size + warp_size - 1) // warp_size) * warp_size
    return 1.0 - (wg_size / padded)
def _choose_3d_box_bpw(
    shape_in: _TInt, shape_out: _TInt, work_sz: int, out_sz: int,
    local_mem_budget: int, wg_limits: _WG4, params: _WG4,
    requested_bpw: int | str = "auto",
) -> int:
    """Choose multi-box-per-WG packing ``boxes_per_wg`` for 3D box fusion."""
    wg0, l1, _tile_m0, n_c0 = params
    i1, o1, o2 = shape_in[1], shape_out[1], shape_out[2]
    max_wg, _l0, _l1, max_l2 = wg_limits
    if wg0 != 1 or n_c0 != 1 or l1 != o1:
        return 1
    wg_s, t0_b = o2 * o1, i1 * (o2 + 1) * work_sz
    loc_cap = min(12 * 1024, max(t0_b, int(local_mem_budget) // 2))
    if requested_bpw != "auto":
        bpw = int(requested_bpw)
        ok = 1 < bpw <= max_l2 and wg_s * bpw <= max_wg and bpw * t0_b <= loc_cap
        return bpw if ok else 1
    if wg_s >= 160:
        return 1
    base_waste, max_pwg = _warp_tail_waste(wg_s), (384 if max_wg >= 512 else 192)
    for bpw in (4, 2):
        wg_p = wg_s * bpw
        if (
            bpw <= max_l2 and wg_p <= min(max_wg, max_pwg)
            and bpw * t0_b <= loc_cap
            and not (max_wg < 512 and out_sz >= 8 and wg_p > 128)
            and _warp_tail_waste(wg_p) <= base_waste - 0.03
        ):
            return bpw
    return 1
@lru_cache(maxsize=128)
def _fused_3d_box_contract_plan_cached(
    shape_in: _TInt, shape_out: _TInt, x_dt_n: str, mat_dt_n: str, out_dt_n: str,
    take_real: bool, accumulate: bool, local_mem_budget: int,
    wg_limits: _WG4, requested_bpw: int | str = 1,
) -> tuple[Schedule, int, int] | None:
    """Cached fused GPU 3D schedule returning ``(schedule, n_c0, boxes_per_wg)``."""
    i0, i1, i2, o0, o1, o2 = *shape_in, *shape_out
    dx, df, do = (np.dtype(nm) for nm in (x_dt_n, mat_dt_n, out_dt_n))
    params = _choose_3d_box_params(
        shape_in, shape_out, df.itemsize, do.itemsize, local_mem_budget, wg_limits
    )
    if params is None:
        return None
    wg0, l1, tile_m0, n_c0 = params
    bpw = _choose_3d_box_bpw(
        shape_in, shape_out, df.itemsize, do.itemsize,
        local_mem_budget, wg_limits, params, requested_bpw=requested_bpw,
    )
    k = _k.contract_3d_box_fused.specialize(
        {_k.T_x: dx.type, _k.T_mat: df.type, _k.T_out: do.type},
        boxes_per_wg=bpw, n0=i0, n1=i1, n2=i2, m0=o0, m1=o1, m2=o2,
        tile_m0=tile_m0, take_real=take_real, accumulate=accumulate,
    )
    sched = Schedule(k, target="opencl").contract(
        k.t0, memory="local", pad=(0, 0, 1) if bpw > 1 else (0, 1)
    )
    if wg0 > 1 and bpw == 1:
        sched = sched.contract(k.v_buf, memory="local", pad=(0, 1))
    sched = sched.on_groups(k.b, axis=0).on_items(
        k.i2_z, k.i2_a, k.i2_v, k.i2_c, k.i2_w, axis=0
    )
    i1_lps, i0_lps = (k.i1_z, k.i1_v, k.i1_c, k.i1_w), (k.i0_z, k.i0_c, k.i0_w)
    for lp in (i1_lps if l1 < o1 else ()):
        sched = sched.split(lp, l1)
    i1_loc = tuple(lp.inner for lp in i1_lps) if l1 < o1 else i1_lps
    i1_z_l, i1_v_l, i1_c_l, i1_w_l = i1_loc
    if wg0 > 1:
        if i1 <= l1 * wg0:
            sched = sched.split(k.j1_a, wg0)
            j1_a_1, j1_a_2 = k.j1_a.outer, k.j1_a.inner
        else:
            sched = sched.split(k.j1_a, l1 * wg0).split(k.j1_a.inner, wg0)
            j1_a_1, j1_a_2 = k.j1_a.inner.outer, k.j1_a.inner.inner
        sched = sched.split(k.i1_v, wg0).on_items(
            i1_z_l, j1_a_1, k.i1_v.outer, i1_c_l, i1_w_l, axis=1
        )
        for lp in i0_lps:
            sched = sched.split(lp, wg0)
        sched = sched.on_items(
            k.i0_z.inner, j1_a_2, k.i1_v.inner, k.i0_c.inner, k.i0_w.inner, axis=2
        )
        i0_unroll: tuple[Any, ...] = tuple(lp.outer for lp in i0_lps)
    else:
        j1_a_1 = k.j1_a
        if i1 > l1:
            sched, j1_a_1 = sched.split(k.j1_a, l1), k.j1_a.inner
        sched = sched.on_items(i1_z_l, j1_a_1, i1_v_l, i1_c_l, i1_w_l, axis=1)
        if bpw > 1:
            sched = sched.on_items(k.bi_z, k.bi_a, k.bi_v, k.bi_c, k.bi_w, axis=2)
        i0_unroll = i0_lps
    for lp in (*i0_unroll, *(lp.outer for lp in (i1_lps if l1 < o1 else ()))):
        sched = sched.unroll(lp)
    return (sched, n_c0, bpw)

def fused_3d_slab_contract_schedule(
    shape_in: _ISeq, shape_out: _ISeq, *, x_dtype: _DT = np.float64,
    mat_dtype: _DT = np.float64, out_dtype: _DT | None = None,
    accumulate: bool = False, cl_device: Any = None,
    local_mem_budget: int | None = None,
) -> Schedule | None:
    """Build a ``(b, i0)``-slab fused GPU 3D schedule with ``<= 24 KiB __local``."""
    s_in, s_out, dts, take_r, budget = _prepare_fused_contract_args(
        3, shape_in, shape_out, x_dtype, mat_dtype, out_dtype,
        cl_device, local_mem_budget,
    )
    return _fused_3d_slab_contract_schedule_cached(
        s_in, s_out, dts, take_r, bool(accumulate), budget,
        _device_wg_limits(cl_device),
    )
def fused_3d_box_contract_spec(
    shape_in: _ISeq, shape_out: _ISeq, *, x_dtype: _DT = np.float64,
    mat_dtype: _DT = np.float64, out_dtype: _DT | None = None,
    accumulate: bool = False, cl_device: Any = None,
    local_mem_budget: int | None = None, boxes_per_wg: int | str = "auto",
) -> tuple[Schedule, int, int] | None:
    """Build a fused GPU 3D schedule returning ``(schedule, n_c0, boxes_per_wg)``."""
    s_in, s_out, dts, take_r, budget = _prepare_fused_contract_args(
        3, shape_in, shape_out, x_dtype, mat_dtype, out_dtype,
        cl_device, local_mem_budget,
    )
    if dts[2] != dts[1]:
        return None
    req: int | str = "auto" if boxes_per_wg == "auto" else max(1, int(boxes_per_wg))
    return _fused_3d_box_contract_plan_cached(
        s_in, s_out, dts[0], dts[1], dts[3], take_r, bool(accumulate), budget,
        _device_3d_box_wg_limits(cl_device), req,
    )
def fused_3d_box_contract_plan(
    shape_in: _ISeq, shape_out: _ISeq, *, boxes_per_wg: int | str = 1, **kw: Any
) -> tuple[Schedule, int] | None:
    """Build a 1-WG-per-box (or packed) GPU 3D schedule ``(schedule, n_c0)``."""
    s = fused_3d_box_contract_spec(
        shape_in, shape_out, boxes_per_wg=boxes_per_wg, **kw
    )
    return None if s is None else (s[0], s[1])
def fused_3d_box_contract_schedule(
    shape_in: _ISeq, shape_out: _ISeq, **kw: Any
) -> Schedule | None:
    """Build a verified 1-WG-per-box zero-amplification GPU 3D schedule."""
    p = fused_3d_box_contract_plan(shape_in, shape_out, **kw)
    return None if p is None else p[0]
def fused_tensor_contract_schedule(
    ndim: int, shape_in: _ISeq, shape_out: _ISeq, *, x_dtype: _DT = np.float64,
    mat_dtype: _DT = np.float64, out_dtype: _DT | None = None,
    accumulate: bool = False, transform_kind: str = "gpu", cl_device: Any = None,
    local_mem_budget: int | None = None, order: str = "auto",
) -> Schedule | None:
    """Build a verified single-kernel fused ``__local``/private 2D or 3D schedule."""
    if ndim not in (2, 3) or transform_kind not in ("cpu", "gpu"):
        raise ValueError(f"bad ndim={ndim!r} or transform_kind={transform_kind!r}")
    s_in, s_out, dtypes, take_r, budget = _prepare_fused_contract_args(
        ndim, shape_in, shape_out, x_dtype, mat_dtype, out_dtype,
        cl_device, local_mem_budget,
    )
    resolved = _choose_contract_order(s_in, s_out) if order == "auto" else order
    if resolved not in ("fwd", "rev"):
        raise ValueError(f"order must be 'auto', 'fwd', or 'rev', got {order!r}")
    return _fused_tensor_contract_schedule_cached(
        ndim, s_in, s_out, dtypes, take_r, bool(accumulate), transform_kind,
        resolved, budget, _device_wg_limits(cl_device),
    )
