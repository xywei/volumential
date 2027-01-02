# SPDX-License-Identifier: MIT
"""Checked CPU and GPU Loopty schedules for all DMK kernels."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from loopty import Schedule

from volumential._runtime.schedule import parallel_1d, parallel_2d
from volumential.dmk.ops import _kernels as _k
from volumential.dmk.ops._common import (
    _gpu_3d_group_schedule,
    _pw_axis_shift_schedule_impl,
    _sog_sweep_schedule_impl,
    _validate_transform,
)


def _tag(fn: Any, name: str) -> Any:
    fn.__name__, fn.__doc__ = name, f"Build checked OpenCL schedule ``{name}``."
    return fn
def _mk_p1d(k: Any, loop: str, name: str, dwg: int = 1) -> Any:
    @lru_cache(maxsize=32)
    def _fn(transform_kind: str, wg_size: int = dwg) -> Schedule:
        return parallel_1d(k, getattr(k, loop), transform_kind, wg_size,
                           allow_auto=False)
    return _tag(_fn, name)
def _mk_p2d(k: Any, ol: str, il: str, name: str, ex: str | None = None) -> Any:
    @lru_cache(maxsize=64)
    def _fn(transform_kind: str, wg_size: int = 1,
            outer_wg_size: int = 1) -> Schedule:
        e = getattr(k, ex) if ex is not None else None
        return parallel_2d(k, getattr(k, ol), getattr(k, il), transform_kind,
                           wg_size, outer_wg_size, extra_group_loop=e,
                           allow_auto=False)
    return _tag(_fn, name)
def _mk_pw_sh(k: Any, name: str) -> Any:
    @lru_cache(maxsize=64)
    def _fn(transform_kind: str, wg_size: int = 1,
            outer_wg_size: int = 1) -> Schedule:
        return _pw_axis_shift_schedule_impl(k, transform_kind, wg_size,
                                            outer_wg_size)
    return _tag(_fn, name)
def _mk_sog_sw(kf: Any, km: Any, outer: str, name: str) -> Any:
    @lru_cache(maxsize=64)
    def _fn(transform_kind: str, wg_size: int = 1, *, is_first: bool = False,
            outer_wg_size: int = 1) -> Schedule:
        k = kf if is_first else km
        return _sog_sweep_schedule_impl(
            k, getattr(k, outer), transform_kind, wg_size, outer_wg_size)
    return _tag(_fn, name)
def _mk_sog_red(k: Any, inner: str, name: str, ex: str | None = None) -> Any:
    @lru_cache(maxsize=64)
    def _fn(transform_kind: str, wg_size: int = 1,
            outer_wg_size: int = 1) -> Schedule:
        il = getattr(k, inner)
        if transform_kind == "cpu":
            return (Schedule(k, target="opencl").expand_reduction(k.x_out, over=il)
                    .on_groups(k.bt))
        e = getattr(k, ex) if ex is not None else None
        return parallel_2d(k, k.bt, il, transform_kind, wg_size, outer_wg_size,
                           extra_group_loop=e, allow_auto=False)
    return _tag(_fn, name)
def _mk_dim_s(tbl: dict[Any, Any], batch: bool, name: str, is_lap: bool) -> Any:
    def _build(dim: int, kind: str, wg: int, ow: int, key: Any) -> Schedule:
        w, o = _validate_transform(kind, wg, ow)
        if dim not in (2, 3):
            raise ValueError(f"{name} supports dim=2 or 3, got {dim}")
        k = tbl[key]
        if kind != "gpu":
            s = Schedule(k, target="opencl")
            return s.on_groups(k.bt) if is_lap else (
                s.on_groups(k.bt, axis=1).on_groups(k.k0, axis=0))
        a0, a1, a2 = ("i0", "i1", "i2") if is_lap else ("k0", "k1", "k2")
        l0, l1, l2 = getattr(k, a0), getattr(k, a1), getattr(k, a2, None)
        if batch:
            return _gpu_3d_group_schedule(k, k.bt, k.r, l0,
                                          l1 if dim == 2 else l2, w, o)
        if dim == 2:
            return parallel_2d(k, k.bt, l1, "gpu", w, o, extra_group_loop=l0,
                               allow_auto=False)
        return _gpu_3d_group_schedule(k, k.bt, l0, l1, l2, w, o)
    if is_lap:
        @lru_cache(maxsize=64)
        def _fl(dim: int, transform_kind: str, wg_size: int = 1,
                *, add_self: bool = False, outer_wg_size: int = 1) -> Schedule:
            return _build(dim, transform_kind, wg_size, outer_wg_size,
                          (dim, bool(add_self)))
        return _tag(_fl, name)
    @lru_cache(maxsize=64)
    def _fp(dim: int, transform_kind: str, wg_size: int = 1,
            outer_wg_size: int = 1) -> Schedule:
        return _build(dim, transform_kind, wg_size, outer_wg_size, dim)
    return _tag(_fp, name)

for _n, _kn, _lp, _dw in (
    ("split_optional_index_schedule", "split_optional_index_kernel", "b", 1),
    ("dmk_verify_uniform_leaf_axis_schedule",
     "dmk_verify_uniform_leaf_axis_kernel", "b", 64),
):
    globals()[_n] = _mk_p1d(getattr(_k, _kn), _lp, _n, _dw)
for _n, _kn, _ol, _il, _ex in (
    ("scale_sog_mats_schedule", "scale_sog_mats_kernel", "i", "j", "m"),
    ("pw_axis_shift_symbol_schedule", "pw_axis_shift_symbol_kernel", "b", "k_ax",
     "o"),
    ("box_dmk_scaled_add_schedule", "box_dmk_scaled_add_kernel", "bt", "ni", None),
    ("dmk_fill_uniform_leaf_gather_schedule",
     "dmk_fill_uniform_leaf_gather_kernel", "b", "k", None),
    ("dmk_fill_contiguous_leaf_weights_schedule",
     "dmk_fill_contiguous_leaf_weights_kernel", "b", "k", None),
):
    globals()[_n] = _mk_p2d(getattr(_k, _kn), _ol, _il, _n, _ex)
for _n, _kn in (
    ("pw_axis_shift_schedule", "pw_axis_shift_kernel"),
    ("pw_axis_shift_slice_schedule", "pw_axis_shift_slice_kernel"),
):
    globals()[_n] = _mk_pw_sh(getattr(_k, _kn), _n)
for _n, _kf, _km, _ol in (
    ("box_dmk_sog_sweep_schedule", "box_dmk_sog_sweep_first_kernel",
     "box_dmk_sog_sweep_mid_kernel", "bt"),
    ("box_dmk_sog_self_sweep_schedule", "box_dmk_sog_self_sweep_first_kernel",
     "box_dmk_sog_self_sweep_mid_kernel", "bt"),
    ("box_dmk_csr_sog_axis_schedule", "box_dmk_csr_sog_axis_first_kernel",
     "box_dmk_csr_sog_axis_mid_kernel", "p_idx"),
):
    globals()[_n] = _mk_sog_sw(getattr(_k, _kf), getattr(_k, _km), _ol, _n)
for _n, _kn, _il, _ex in (
    ("box_dmk_sog_reduce_schedule", "box_dmk_sog_reduce_kernel", "i", "o"),
    ("box_dmk_sog_self_reduce_schedule", "box_dmk_sog_self_reduce_kernel", "i", "o"),
    ("box_dmk_csr_sog_reduce_schedule", "box_dmk_csr_sog_reduce_kernel", "ni", None),
):
    globals()[_n] = _mk_sog_red(getattr(_k, _kn), _il, _n, _ex)
for _b, _s in ((False, ""), (True, "_batch")):
    globals()[f"pw_colleague_translate{_s}_schedule"] = _mk_dim_s(
        {d: getattr(_k, f"pw_colleague_translate_{d}d{_s}_kernel") for d in (2, 3)},
        _b, f"pw_colleague_translate{_s}_schedule", False)
    globals()[f"box_dmk_laplacian{_s}_schedule"] = _mk_dim_s(
        {(d, a): getattr(_k, f"box_dmk_laplacian_{d}d{_s}_"
                         f"{'self' if a else 'step'}_kernel")
         for d in (2, 3) for a in (True, False)},
        _b, f"box_dmk_laplacian{_s}_schedule", True)
del _n, _kn, _lp, _dw, _ol, _il, _ex, _kf, _km, _b, _s

@lru_cache(maxsize=64)
def box_dmk_sog_self_fused_schedule(
    dim: int, q_order: int, *, accumulate: bool = False,
    transform_kind: str = "cpu", wg_size: int = 1,
    transposed_a0: bool = False, wg0: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_self_{2d,3d}_fused``."""
    if dim not in (2, 3):
        raise ValueError(f"box_dmk_sog_self supports dim=2 or 3, got {dim!r}")
    if dim == 3 and transform_kind == "gpu" and transposed_a0:
        w0 = int(wg0)
        if w0 not in (1, 2):
            raise ValueError(f"wg0 must be 1 or 2, got {wg0!r}")
        k = _k.box_dmk_sog_self_3d_fused_kernel.specialize(
            q_ord=int(q_order), accumulate=bool(accumulate), transposed_a0=True)
        s = Schedule(k, target="opencl").contract(k.t0, memory="local", pad=(0, 1))
        if w0 > 1:
            s = s.contract(k.v_buf, memory="local", pad=(0, 1))
        s = s.on_groups(k.bt, axis=0).on_items(
            k.i2_z, k.i2_a, k.i2_v, k.i2_c, k.i2_w, axis=0)
        if w0 > 1:
            return (
                s.split(k.j1_a, w0).split(k.i1_v, w0)
                .on_items(k.i1_z, k.j1_a.outer, k.i1_v.outer, k.i1_c, k.i1_w, axis=1)
                .split(k.i0_z, w0).split(k.i0_c, w0).split(k.i0_w, w0)
                .on_items(k.i0_z.inner, k.j1_a.inner, k.i1_v.inner, k.i0_c.inner,
                          k.i0_w.inner, axis=2)
                .unroll(k.i0_z.outer).unroll(k.i0_c.outer).unroll(k.i0_w.outer))
        return (s.on_items(k.i1_z, k.j1_a, k.i1_v, k.i1_c, k.i1_w, axis=1)
                .unroll(k.i0_z).unroll(k.i0_c).unroll(k.i0_w))
    base = (_k.box_dmk_sog_self_2d_fused_kernel if dim == 2
            else _k.box_dmk_sog_self_3d_fused_kernel)
    ks = base.specialize(q_ord=int(q_order), accumulate=bool(accumulate))
    return parallel_1d(ks, ks.bt, transform_kind, wg_size, allow_auto=False)
@lru_cache(maxsize=64)
def pw_axis_shift_symbol_batch_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pw_axis_shift_symbol_batch``."""
    w, o = _validate_transform(transform_kind, wg_size, outer_wg_size)
    k = _k.pw_axis_shift_symbol_batch_kernel
    return (
        _gpu_3d_group_schedule(k, k.b, k.r, k.o, k.k_ax, w, o)
        if transform_kind == "gpu" else Schedule(k, target="opencl").on_groups(k.b)
    )
@lru_cache(maxsize=64)
def box_dmk_scaled_add_batch_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_scaled_add_batch_kernel``."""
    w, o = _validate_transform(transform_kind, wg_size, outer_wg_size)
    k = _k.box_dmk_scaled_add_batch_kernel
    if transform_kind == "gpu":
        return parallel_2d(k, k.bt, k.ni, "gpu", w, o, extra_group_loop=k.r,
                           allow_auto=False)
    return Schedule(k, target="opencl").on_groups(k.bt)
@lru_cache(maxsize=64)
def dmk_permute_channels_schedule(kind: str, wg: int = 64) -> Schedule:
    """Build a checked OpenCL schedule for ``dmk_permute_channels_kernel``."""
    w, _ = _validate_transform(kind, wg)
    k = _k.dmk_permute_channels_kernel
    s = Schedule(k, target="opencl").split(k.i, w if kind == "gpu" else 256)
    s = s.on_groups(k.c, axis=1).on_groups(k.i.outer, axis=0)
    return s.on_items(k.i.inner, axis=0) if kind == "gpu" else s
