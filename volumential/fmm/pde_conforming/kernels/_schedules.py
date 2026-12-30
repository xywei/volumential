# SPDX-License-Identifier: MIT
"""Checked CPU/GPU OpenCL and StageBundle C schedules for PDE-conforming FMM.

All 51 legacy schedule builders are served from the 25 mathematically natural
``@kernel`` definitions in :mod:`._ops` via :meth:`~loopty.Schedule.scale_output`,
:meth:`~loopty.Schedule.batch`, and :meth:`~loopty.Schedule.split`
(``tail="peel"``), plus a single-``cc`` :class:`~loopty.StageBundle` builder
for host CPU execution.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle

from volumential._runtime.schedule import (
    nat_size_handle,
    parallel_1d,
    parallel_2d,
)
from volumential.fmm.pde_conforming.kernels._ops import (
    pde_box_disp_mass,
    pde_compressed_list1_add_disp,
    pde_compressed_list1_cpu_tiled,
    pde_compressed_list1_csr,
    pde_compressed_list1_gpu_tiled,
    pde_compressed_list1_local_gpu,
    pde_dense_gemm_gpu,
    pde_direct_add_l2p,
    pde_extract_modes,
    pde_gather_scale_slice,
    pde_list1_svd_project,
    pde_list1_svd_reconstruct,
    pde_octant_butterfly_scatter,
    pde_orbit_list1_csr,
    pde_orbit_list1_flat,
    pde_orbit_list1_svd_project,
    pde_orbit_list1_svd_reconstruct,
    pde_parity_block_gemm_box_scale_gpu,
    pde_parity_block_gemm_gpu,
    pde_parity_matvec,
    pde_parity_matvec_box_scale,
    pde_stream_case_list1,
    pde_stream_case_list1_gemm,
    pde_unpack_fp16_col_scaled,
    pde_verify_canonical_weights,
    pde_zero_2d,
)
from volumential.fmm.pde_conforming.kernels._outer_ops import (
    pde_compressed_list1_gpu_outer,
    pde_list1_svd_project_outer_gpu,
    pde_list1_svd_reconstruct_outer_gpu,
    pde_orbit_list1_outer_gpu,
    pde_stream_case_list1_outer_gpu,
)
from volumential.fmm.pde_conforming.kernels._plans import _noop_marker


class _LaunchCompatSchedule(Schedule):
    """Genuine :class:`~loopty.Schedule` subclass adapting legacy launch kwargs.

    Allows legacy callers and tests passing pre-tiled shapes or explicit
    offset/tail kwargs (``n_gh``, ``n_h``, ``h_offset``, ``n_kg``, ``k_offset``)
    to execute directly on the single natural peeled/batched ``Schedule`` via
    zero-copy buffer reshapes and slices while keeping ``isinstance(..., Schedule)``,
    ``buildable``, ``facts()``, ``emit_code()``, and ``assert_perf_budget()``
    100% native.
    """

    @classmethod
    def wrap(
        cls,
        inner: Schedule,
        adapt_fn: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        *,
        specialize_fn: Callable[..., Schedule] | None = None,
        noop_target_key: str = "u_H",
    ) -> _LaunchCompatSchedule:
        """Wrap *inner* with optional launch-kwarg and specialization adapters."""
        obj = object.__new__(cls)
        obj.__dict__.update(inner.__dict__)
        obj._compat_inner = inner
        obj._compat_adapt = adapt_fn
        obj._compat_spec_fn = specialize_fn
        obj._compat_noop_key = noop_target_key
        return obj

    def specialize(self, mapping: Any = None, /, **kwargs: Any) -> Schedule:
        """Return a specialized schedule preserving compatibility adapters."""
        if self._compat_spec_fn is not None:
            merged: dict[str, Any] = {}
            if mapping is not None:
                merged.update(mapping)
            merged.update(kwargs)
            return self._compat_spec_fn(**merged)
        inner_spec = (
            self._compat_inner.specialize(mapping, **kwargs)
            if mapping is not None
            else self._compat_inner.specialize(**kwargs)
        )
        return _LaunchCompatSchedule.wrap(
            inner_spec,
            self._compat_adapt,
            noop_target_key=self._compat_noop_key,
        )

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Sequence[Any] | None = None,
        checking_once: Sequence[str] = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Adapt legacy kwargs (if any) and launch the underlying natural schedule.
        """
        if self._compat_adapt is not None:
            adapted = self._compat_adapt(dict(kwargs))
            if adapted is None:
                target = kwargs.get(self._compat_noop_key)
                if target is None:
                    target = next(iter(kwargs.values()))
                return _noop_marker(queue, target, wait_for)
            kwargs = adapted
        return self._compat_inner.launch(
            queue,
            *args,
            wait_for=wait_for,
            checking_once=checking_once,
            auto_events=auto_events,
            **kwargs,
        )


def _tag_2d(
    sched: Schedule,
    outer_loop: Any,
    inner_loop: Any,
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
) -> Schedule:
    """Apply portable 2D CPU/GPU ``parallel_for`` tagging to an existing
    ``Schedule``.
    """
    if transform_kind == "auto":
        return sched.parallel_for((outer_loop, inner_loop), device="auto")
    if transform_kind == "cpu":
        return sched.parallel_for((outer_loop, inner_loop), device="cpu")
    if transform_kind != "gpu":
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; "
            f"expected 'auto', 'cpu', or 'gpu'"
        )
    in_wg, out_wg = int(wg_size), int(outer_wg_size)
    if in_wg < 1 or out_wg < 1:
        raise ValueError(
            f"wg_size and outer_wg_size must be >= 1, got "
            f"{wg_size!r}, {outer_wg_size!r}"
        )
    return sched.parallel_for((outer_loop, inner_loop), local_size=(out_wg, in_wg))


def _build_parity_block_gemm_sched(kern: Any, tile_b: int, wg_size: int) -> Schedule:
    """Build GPU register-tiled schedule for parity-block GEMM kernels."""
    tb, wg = int(tile_b), int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got ({tile_b!r}, {wg_size!r})"
        )
    k = kern.specialize(tile_b=tb)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y, "private")
        .split(k.r, wg)
        .on_groups(k.g, axis=0)
        .on_groups(k.s, axis=1)
        .on_groups(k.r.outer, axis=2)
        .on_items(k.r.inner, axis=0)
        .unroll(k.bi0)
        .unroll(k.bi)
        .unroll(k.bi_o)
    )


def _build_tiled_box_sched(
    kern: Any,
    col_attr: str,
    tile_b: int,
    wg_size: int,
    val_dtype: np.dtype[Any] | type | None,
    *,
    transform_kind: str = "gpu",
) -> Schedule:
    """Build CPU/GPU register-tiled schedule for scratch-buffered ``tile_b`` kernels.
    """
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    spec: dict[str, Any] = {"tile_b": tb}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = kern.specialize(**spec)
    sched = Schedule(k, target="opencl").set_memory(k.y, "private")
    if transform_kind == "cpu":
        sched = sched.on_groups(k.g)
    else:
        wg = int(wg_size)
        if wg < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        col = getattr(k, col_attr)
        sched = (
            sched.split(col, wg)
            .on_groups(k.g, axis=0)
            .on_groups(col.outer, axis=1)
            .on_items(col.inner, axis=0)
        )
    return sched.unroll(k.bi0).unroll(k.bi).unroll(k.bi_out)


def _build_outer_gpu_sched(
    kern: Any,
    col_group_attr: str,
    tile_b: int,
    tile_h: int,
    wg_h: int,
    val_dtype: np.dtype[Any] | type | None,
    *,
    has_sb: bool = False,
) -> Schedule:
    """Build a checked 2D register-blocked outer-product GPU schedule."""
    tb, th, wg = int(tile_b), int(tile_h), int(wg_h)
    if min(tb, th, wg) < 1:
        raise ValueError(
            f"tile_b, tile_h, and wg_h must be >= 1, got {(tile_b, tile_h, wg_h)!r}"
        )
    spec: dict[str, Any] = {"tile_b": tb, "tile_h": th, "wg_h": wg}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = kern.specialize(**spec)
    sched = (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .on_groups(k.g, axis=0)
    )
    if has_sb:
        sched = sched.on_groups(k.sb, axis=1).on_groups(
            getattr(k, col_group_attr), axis=2
        )
    else:
        sched = sched.on_groups(getattr(k, col_group_attr), axis=1)
    return (
        sched.on_items(k.lh, axis=0)
        .unroll(k.bi0)
        .unroll(k.hi0)
        .unroll(k.bi)
        .unroll(k.hi)
        .unroll(k.bi_o)
        .unroll(k.hi_o)
    )


def _build_2d_gemm_sched(
    kern: Any,
    reg_m: int,
    wg_m: int,
    reg_n: int,
    wg_n: int,
    bk: int,
    val_dtype: np.dtype[Any] | type | None,
    *,
    grp0: str,
    grp1: str,
    has_rem: bool,
) -> Schedule:
    """Build checked 2D ``__local`` K-tiled GPU GEMM schedule."""
    rm, wm, rn, wn, bk_v = int(reg_m), int(wg_m), int(reg_n), int(wg_n), int(bk)
    if min(rm, wm, rn, wn, bk_v) < 1 or bk_v > min(wm, wn):
        raise ValueError(f"invalid GEMM tile params: {(rm, wm, rn, wn, bk_v)!r}")
    spec: dict[str, Any] = {
        "reg_m": rm,
        "wg_m": wm,
        "reg_n": rn,
        "wg_n": wn,
        "bk": bk_v,
    }
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = kern.specialize(**spec)
    ln_loops = (
        (k.ln0, k.ln_a, k.ln_b, k.ln_c, k.ln_r, k.ln_w)
        if has_rem
        else (k.ln0, k.ln_a, k.ln_b, k.ln_c, k.ln_w)
    )
    lm_loops = (
        (k.lm0, k.lm_a, k.lm_b, k.lm_c, k.lm_r, k.lm_w)
        if has_rem
        else (k.lm0, k.lm_a, k.lm_b, k.lm_c, k.lm_w)
    )
    unrolls = (
        k.r0,
        k.c0,
        k.r_a,
        k.c_b,
        k.r_c,
        k.c_c,
        *((k.r_r, k.c_r) if has_rem else ()),
        k.r_w,
        k.c_w,
    )
    sched = (
        Schedule(k, target="opencl")
        .contract(k.a_loc, memory="local", pad=(0, 1))
        .contract(k.b_loc, memory="local", pad=(0, 1))
        .on_groups(getattr(k, grp0), axis=0)
        .on_groups(getattr(k, grp1), axis=1)
        .on_items(*ln_loops, axis=0)
        .on_items(*lm_loops, axis=1)
    )
    for u in unrolls:
        sched = sched.unroll(u)
    return sched


# {{{ 1. Auxiliary, mode extraction, verification, and binary16 schedules


@lru_cache(maxsize=64)
def pde_extract_modes_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_extract_modes``."""
    return parallel_2d(
        pde_extract_modes,
        pde_extract_modes.b,
        pde_extract_modes.m,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def _build_extract_modes_box_scale_sched(
    transform_kind: str,
    wg_size: int,
    outer_wg_size: int,
    val_dt_str: str | None,
) -> Schedule:
    """Build specialized ``box_scale`` schedule for ``pde_extract_modes``."""
    k = (
        pde_extract_modes.specialize(T_val=np.dtype(val_dt_str))
        if val_dt_str is not None
        else pde_extract_modes
    )
    sched = Schedule(k, target="opencl").scale_output("box_scale", axis=0)
    return _tag_2d(
        sched,
        sched.loop("b"),
        sched.loop("m"),
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_extract_modes_box_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_extract_modes`` with ``box_scale``.
    """
    base = _build_extract_modes_box_scale_sched(
        transform_kind, wg_size, outer_wg_size, None
    )

    def _spec(**kw: Any) -> Schedule:
        vdt = np.dtype(kw["T_val"]).str if "T_val" in kw else None
        return _build_extract_modes_box_scale_sched(
            transform_kind, wg_size, outer_wg_size, vdt
        )

    return _LaunchCompatSchedule.wrap(base, specialize_fn=_spec)


@lru_cache(maxsize=64)
def pde_zero_2d_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_zero_2d``."""
    return parallel_2d(
        pde_zero_2d,
        pde_zero_2d.b,
        pde_zero_2d.h,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=32)
def pde_verify_canonical_weights_schedule(
    transform_kind: str = "cpu",
    wg_size: int = 64,
    *,
    n_slots: int | None = None,
    is_complex: bool = False,
) -> Schedule:
    """Build a checked fixed-grid coalesced schedule for
    ``pde_verify_canonical_weights``.
    """
    slots = (
        (64 if transform_kind == "cpu" else 256) if n_slots is None else int(n_slots)
    )
    if slots < 1 or slots > 1024:
        raise ValueError(f"n_slots must be in [1, 1024], got {slots!r}")
    if transform_kind == "cpu":
        k = pde_verify_canonical_weights.specialize(
            n_slots=slots, n_lanes=1, is_complex=bool(is_complex)
        )
        return Schedule(k, target="opencl").on_groups(k.slot)
    wg = int(wg_size)
    if wg < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    k = pde_verify_canonical_weights.specialize(
        n_slots=slots, n_lanes=wg, is_complex=bool(is_complex)
    )
    return (
        Schedule(k, target="opencl")
        .split(k.lane, wg)
        .on_groups(k.slot, axis=0)
        .on_groups(k.lane.outer, axis=1)
        .on_items(k.lane.inner, axis=0)
    )


@lru_cache(maxsize=32)
def pde_box_disp_mass_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_box_disp_mass``."""
    return parallel_1d(
        pde_box_disp_mass, pde_box_disp_mass.b, transform_kind, wg_size
    )


@lru_cache(maxsize=32)
def pde_compressed_list1_add_disp_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_add_disp``."""
    return parallel_1d(
        pde_compressed_list1_add_disp,
        pde_compressed_list1_add_disp.ti,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=64)
def pde_direct_add_l2p_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_direct_add_l2p``."""
    return parallel_2d(
        pde_direct_add_l2p,
        pde_direct_add_l2p.b,
        pde_direct_add_l2p.h,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_gather_scale_slice_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_gather_scale_slice``."""
    return parallel_2d(
        pde_gather_scale_slice,
        pde_gather_scale_slice.b,
        pde_gather_scale_slice.k,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=32)
def pde_unpack_fp16_col_scaled_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_unpack_fp16_col_scaled``."""
    k = pde_unpack_fp16_col_scaled
    return parallel_2d(
        k, k.m, k.h, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=64)
def pde_octant_butterfly_scatter_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_octant_butterfly_scatter``."""
    return parallel_2d(
        pde_octant_butterfly_scatter,
        pde_octant_butterfly_scatter.b,
        pde_octant_butterfly_scatter.t,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


# }}}


# {{{ 2. Parity-blocked CSR matvec & GPU parity-block GEMM schedules


@lru_cache(maxsize=64)
def pde_parity_matvec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec``."""
    return parallel_2d(
        pde_parity_matvec,
        pde_parity_matvec.b,
        pde_parity_matvec.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_box_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec_box_scale``."""
    return parallel_2d(
        pde_parity_matvec_box_scale,
        pde_parity_matvec_box_scale.b,
        pde_parity_matvec_box_scale.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def _build_parity_out_scale_sched(
    transform_kind: str,
    wg_size: int,
    outer_wg_size: int,
    accumulate: bool,
    val_dt_str: str | None,
    out_dt_str: str | None,
) -> Schedule:
    """Build exact ``out_scale`` epilogue schedule for ``pde_parity_matvec``."""
    spec: dict[str, Any] = {"accumulate": False}
    if val_dt_str is not None:
        spec["T_val"] = np.dtype(val_dt_str)
    if out_dt_str is not None:
        spec["T_out"] = np.dtype(out_dt_str)
    k = pde_parity_matvec.specialize(**spec)
    if val_dt_str is not None:
        sched = Schedule(k, target="opencl").scale_output(
            ("out_scale", (1, np.dtype(val_dt_str))),
            accumulate=bool(accumulate),
        )
    else:
        sched = Schedule(k, target="opencl").scale_output(
            "out_scale", axis=1, accumulate=bool(accumulate)
        )
    return _tag_2d(
        sched,
        sched.loop("b"),
        sched.loop("r"),
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_out_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec`` with ``out_scale``.
    """
    base = _build_parity_out_scale_sched(
        transform_kind, wg_size, outer_wg_size, False, None, None
    )

    def _spec(**kw: Any) -> Schedule:
        acc = bool(kw.get("accumulate", False))
        vdt = np.dtype(kw["T_val"]).str if "T_val" in kw else None
        odt = np.dtype(kw["T_out"]).str if "T_out" in kw else None
        return _build_parity_out_scale_sched(
            transform_kind, wg_size, outer_wg_size, acc, vdt, odt
        )

    return _LaunchCompatSchedule.wrap(base, specialize_fn=_spec)


@lru_cache(maxsize=32)
def pde_parity_block_gemm_gpu_schedule(
    tile_b: int = 8, wg_size: int = 64
) -> Schedule:
    """Build a checked GPU register-tiled schedule for ``pde_parity_block_gemm_gpu``.
    """
    return _build_parity_block_gemm_sched(pde_parity_block_gemm_gpu, tile_b, wg_size)


@lru_cache(maxsize=32)
def pde_parity_block_gemm_box_scale_gpu_schedule(
    tile_b: int = 8, wg_size: int = 64
) -> Schedule:
    """Build a checked GPU register-tiled schedule for
    ``pde_parity_block_gemm_box_scale_gpu``.
    """
    return _build_parity_block_gemm_sched(
        pde_parity_block_gemm_box_scale_gpu, tile_b, wg_size
    )


# }}}


# {{{ 3. Non-orbit List 1 schedules (CSR, local, tiled/outer/tail, streamed, GEMM,
# SVD)


@lru_cache(maxsize=64)
def pde_compressed_list1_csr_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_csr``."""
    k = pde_compressed_list1_csr
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").expand_reduction(k.u_H).on_groups(k.ti)
    return parallel_2d(k, k.ti, k.h, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=8)
def pde_compressed_list1_cpu_tiled_schedule(tile_b: int = 4) -> Schedule:
    """Build a checked CPU register-tiled OpenCL schedule for
    ``pde_compressed_list1_cpu_tiled``.
    """
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    k = pde_compressed_list1_cpu_tiled.specialize(tile_b=tb)
    return Schedule(k, target="opencl").on_groups(k.g).unroll(k.bi)


@lru_cache(maxsize=64)
def pde_compressed_list1_local_gpu_schedule(
    n_src_cap: int, n_tgt_cap: int, wg_size: int = 64
) -> Schedule:
    """Build a checked cooperative ``__local`` OpenCL GPU schedule for List 1."""
    src_cap, tgt_cap, wg = int(n_src_cap), int(n_tgt_cap), int(wg_size)
    if src_cap < 1 or tgt_cap < 1 or wg < 1:
        raise ValueError(
            f"n_src_cap, n_tgt_cap, and wg_size must be >= 1, got "
            f"{(n_src_cap, n_tgt_cap, wg_size)!r}"
        )
    if src_cap <= wg or tgt_cap <= wg:
        raise ValueError(
            f"n_src_cap and n_tgt_cap must exceed wg_size; got "
            f"({src_cap}, {tgt_cap}, wg={wg})"
        )
    k = pde_compressed_list1_local_gpu
    return (
        Schedule(k, target="opencl")
        .expand_reduction(k.y_loc, over=k.h)
        .assume(nat_size_handle(k, "n_src") <= src_cap)
        .assume(nat_size_handle(k, "n_tgt") <= tgt_cap)
        .set_memory(k.y_loc, "local")
        .contract(k.x_loc, lambda bi, p, s: s, memory="local")
        .on_groups(k.bi)
        .split(k.h0, wg)
        .split(k.ms, wg)
        .split(k.h, wg)
        .split(k.h_out, wg)
        .on_items(k.h0.inner, k.ms.inner, k.h.inner, k.h_out.inner, axis=0)
    )


@lru_cache(maxsize=64)
def pde_compressed_list1_gpu_tiled_schedule(
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU register-tiled OpenCL schedule for
    ``pde_compressed_list1_gpu_tiled``.
    """
    return _build_tiled_box_sched(
        pde_compressed_list1_gpu_tiled, "h", tile_b, wg_size, val_dtype
    )


@lru_cache(maxsize=64)
def pde_compressed_list1_gpu_outer_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for shared-stencil List 1."""
    return _build_outer_gpu_sched(
        pde_compressed_list1_gpu_outer,
        "gh",
        tile_b,
        tile_h,
        wg_h,
        val_dtype,
        has_sb=True,
    )


@lru_cache(maxsize=64)
def pde_compressed_list1_gpu_tiled_tail_schedule(
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU tail schedule over ``pde_compressed_list1_gpu_tiled``."""
    inner = _build_tiled_box_sched(
        pde_compressed_list1_gpu_tiled, "h", tile_b, wg_size, val_dtype
    )

    def _adapt(kw: dict[str, Any]) -> dict[str, Any] | None:
        if "n_h" in kw or "h_offset" in kw:
            n_h_v = int(kw.pop("n_h", kw["n_tgt"]))
            h_off = int(kw.pop("h_offset", 0))
            if n_h_v <= 0:
                return None
            kw["n_tgt"] = n_h_v
            kw["T_cases_T"] = kw["T_cases_T"][:, :, h_off : h_off + n_h_v]
            kw["u_H"] = kw["u_H"][:, h_off : h_off + n_h_v]
        return kw

    return _LaunchCompatSchedule.wrap(inner, _adapt)


@lru_cache(maxsize=64)
def pde_stream_case_list1_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_stream_case_list1``."""
    k = pde_stream_case_list1
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").expand_reduction(k.u_H).on_groups(k.b)
    return parallel_2d(k, k.b, k.h, transform_kind, wg_size, outer_wg_size)


def _adapt_flat_case_kwargs(
    kw: dict[str, Any], *, bn: int | None = None
) -> dict[str, Any] | None:
    """Flatten legacy 2D ``(n_g, tile_b)`` indices and slice ``T_case``/``u_H``."""
    for name in ("tbox_idx", "sbox_idx", "scale"):
        arr = kw.get(name)
        if arr is not None and arr.ndim == 2:
            kw[name] = arr.reshape(-1)
    if bn is not None and "n_gh" in kw:
        n_gh_v = int(kw.pop("n_gh"))
        if n_gh_v <= 0:
            return None
        h_end = n_gh_v * bn
        kw["n_tgt"] = h_end
        kw["T_case"] = kw["T_case"][:, :h_end]
        kw["u_H"] = kw["u_H"][:, :h_end]
    elif "n_h" in kw or "t_h_offset" in kw or "u_h_offset" in kw:
        n_h_v = int(kw.pop("n_h", kw["n_tgt"]))
        t_off = int(kw.pop("t_h_offset", 0))
        u_off = int(kw.pop("u_h_offset", 0))
        if n_h_v <= 0:
            return None
        kw["n_tgt"] = n_h_v
        kw["T_case"] = kw["T_case"][:, t_off : t_off + n_h_v]
        kw["u_H"] = kw["u_H"][:, u_off : u_off + n_h_v]
    return kw


@lru_cache(maxsize=64)
def pde_stream_case_list1_tiled_schedule(
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked zero-barrier GPU tiled schedule over
    ``pde_stream_case_list1``.
    """
    tb, wg = int(tile_b), int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got ({tile_b!r}, {wg_size!r})"
        )
    k = (
        pde_stream_case_list1.specialize(T_val=np.dtype(val_dtype))
        if val_dtype is not None
        else pde_stream_case_list1
    )
    inner = (
        Schedule(k, target="opencl")
        .split(k.b, tb, tail="peel")
        .split(k.h, wg)
        .on_groups(k.b.outer, axis=0)
        .on_groups(k.h.outer, axis=1)
        .on_items(k.h.inner, axis=0)
    )
    return _LaunchCompatSchedule.wrap(inner, _adapt_flat_case_kwargs)


@lru_cache(maxsize=64)
def pde_stream_case_list1_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for single-case List 1."""
    return _build_outer_gpu_sched(
        pde_stream_case_list1_outer_gpu, "gh", tile_b, tile_h, wg_h, val_dtype
    )


@lru_cache(maxsize=64)
def pde_stream_case_list1_gemm_schedule(
    reg_m: int = 4,
    wg_m: int = 16,
    reg_n: int = 4,
    wg_n: int = 16,
    bk: int = 16,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D ``__local`` K-tiled GPU schedule for
    ``pde_stream_case_list1_gemm``.
    """
    return _build_2d_gemm_sched(
        pde_stream_case_list1_gemm,
        reg_m,
        wg_m,
        reg_n,
        wg_n,
        bk,
        val_dtype,
        grp0="gh",
        grp1="g",
        has_rem=True,
    )


@lru_cache(maxsize=64)
def pde_dense_gemm_gpu_schedule(
    reg_m: int = 4,
    wg_m: int = 16,
    reg_n: int = 4,
    wg_n: int = 16,
    bk: int = 16,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D ``__local`` K-tiled GPU schedule for
    ``pde_dense_gemm_gpu``.
    """
    return _build_2d_gemm_sched(
        pde_dense_gemm_gpu,
        reg_m,
        wg_m,
        reg_n,
        wg_n,
        bk,
        val_dtype,
        grp0="gn",
        grp1="gm",
        has_rem=False,
    )


@lru_cache(maxsize=64)
def pde_list1_svd_project_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU register-unrolled schedule for
    ``pde_list1_svd_project``.
    """
    return _build_tiled_box_sched(
        pde_list1_svd_project,
        "k",
        tile_b,
        wg_size,
        val_dtype,
        transform_kind=transform_kind,
    )


@lru_cache(maxsize=64)
def pde_list1_svd_reconstruct_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU register-unrolled schedule for
    ``pde_list1_svd_reconstruct``.
    """
    return _build_tiled_box_sched(
        pde_list1_svd_reconstruct,
        "h",
        tile_b,
        wg_size,
        val_dtype,
        transform_kind=transform_kind,
    )


@lru_cache(maxsize=64)
def pde_list1_svd_project_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for SVD stage-1 projection."""
    return _build_outer_gpu_sched(
        pde_list1_svd_project_outer_gpu, "gk", tile_b, tile_h, wg_h, val_dtype
    )


@lru_cache(maxsize=64)
def pde_list1_svd_project_tail_gpu_schedule(
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU tail schedule over ``pde_list1_svd_project``."""
    inner = _build_tiled_box_sched(
        pde_list1_svd_project, "k", tile_b, wg_size, val_dtype
    )

    def _adapt(kw: dict[str, Any]) -> dict[str, Any] | None:
        if "n_k" in kw or "k_offset" in kw:
            n_k_v = int(kw.pop("n_k", kw["n_rank"]))
            k_off = int(kw.pop("k_offset", 0))
            if n_k_v <= 0:
                return None
            kw["n_rank"] = n_k_v
            kw["U_case"] = kw["U_case"][:, k_off : k_off + n_k_v]
            kw["tmp"] = kw["tmp"][:, :, k_off : k_off + n_k_v]
        return kw

    return _LaunchCompatSchedule.wrap(inner, _adapt, noop_target_key="tmp")


@lru_cache(maxsize=64)
def pde_list1_svd_reconstruct_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for SVD stage-2
    reconstruction.
    """
    return _build_outer_gpu_sched(
        pde_list1_svd_reconstruct_outer_gpu, "gh", tile_b, tile_h, wg_h, val_dtype
    )


@lru_cache(maxsize=64)
def pde_list1_svd_reconstruct_tail_gpu_schedule(
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU tail schedule over ``pde_list1_svd_reconstruct``."""
    inner = _build_tiled_box_sched(
        pde_list1_svd_reconstruct, "h", tile_b, wg_size, val_dtype
    )

    def _adapt(kw: dict[str, Any]) -> dict[str, Any] | None:
        if "n_h" in kw or "h_offset" in kw:
            n_h_v = int(kw.pop("n_h", kw["n_tgt"]))
            h_off = int(kw.pop("h_offset", 0))
            if n_h_v <= 0:
                return None
            kw["n_tgt"] = n_h_v
            kw["V_case"] = kw["V_case"][:, h_off : h_off + n_h_v]
            kw["u_H"] = kw["u_H"][:, h_off : h_off + n_h_v]
        return kw

    return _LaunchCompatSchedule.wrap(inner, _adapt)


# }}}


# {{{ 4. Orbit-resident B_d List 1 schedules (single-RHS)


@lru_cache(maxsize=64)
def pde_orbit_list1_csr_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_orbit_list1_csr``."""
    k = pde_orbit_list1_csr
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").expand_reduction(k.u_H).on_groups(k.ti)
    return parallel_2d(k, k.ti, k.h, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_orbit_list1_flat_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_orbit_list1_flat``."""
    k = pde_orbit_list1_flat
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").expand_reduction(k.u_H).on_groups(k.b)
    return parallel_2d(k, k.b, k.h, transform_kind, wg_size, outer_wg_size)


def _adapt_orbit_flat_kwargs(
    kw: dict[str, Any], *, bn: int | None = None
) -> dict[str, Any] | None:
    """Flatten legacy 2D ``(n_g, tile_b)`` indices and slice
    ``T_orb``/``tgt_par``/``u_H``.
    """
    for name in ("tbox_idx", "sbox_idx", "scale"):
        arr = kw.get(name)
        if arr is not None and arr.ndim == 2:
            kw[name] = arr.reshape(-1)
    if bn is not None and "n_gh" in kw:
        n_gh_v = int(kw.pop("n_gh"))
        if n_gh_v <= 0:
            return None
        h_end = n_gh_v * bn
        kw["n_tgt"] = h_end
        kw["T_orb"] = kw["T_orb"][:, :h_end]
        kw["tgt_par"] = kw["tgt_par"][:h_end]
        kw["u_H"] = kw["u_H"][:, :h_end]
    elif "n_h" in kw or "h_offset" in kw:
        n_h_v = int(kw.pop("n_h", kw["n_tgt"]))
        h_off = int(kw.pop("h_offset", 0))
        if n_h_v <= 0:
            return None
        kw["n_tgt"] = n_h_v
        kw["T_orb"] = kw["T_orb"][:, h_off : h_off + n_h_v]
        kw["tgt_par"] = kw["tgt_par"][h_off : h_off + n_h_v]
        kw["u_H"] = kw["u_H"][:, h_off : h_off + n_h_v]
    return kw


@lru_cache(maxsize=64)
def pde_orbit_list1_tiled_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU peeled tiled schedule over ``pde_orbit_list1_flat``.
    """
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    k = (
        pde_orbit_list1_flat.specialize(T_val=np.dtype(val_dtype))
        if val_dtype is not None
        else pde_orbit_list1_flat
    )
    if transform_kind == "cpu":
        inner = (
            Schedule(k, target="opencl")
            .expand_reduction(k.u_H)
            .split(k.b, tb, tail="peel")
            .on_groups(k.b.outer)
        )
    else:
        wg = int(wg_size)
        if wg < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        inner = (
            Schedule(k, target="opencl")
            .split(k.b, tb, tail="peel")
            .split(k.h, wg)
            .on_groups(k.b.outer, axis=0)
            .on_groups(k.h.outer, axis=1)
            .on_items(k.h.inner, axis=0)
        )
    return _LaunchCompatSchedule.wrap(inner, _adapt_orbit_flat_kwargs)


@lru_cache(maxsize=64)
def pde_orbit_list1_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for orbit-resident List 1."""
    return _build_outer_gpu_sched(
        pde_orbit_list1_outer_gpu, "gh", tile_b, tile_h, wg_h, val_dtype
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_svd_project_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for ``pde_orbit_list1_svd_project``."""
    return _build_tiled_box_sched(
        pde_orbit_list1_svd_project,
        "k",
        tile_b,
        wg_size,
        val_dtype,
        transform_kind=transform_kind,
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_svd_reconstruct_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for ``pde_orbit_list1_svd_reconstruct``."""
    return _build_tiled_box_sched(
        pde_orbit_list1_svd_reconstruct,
        "h",
        tile_b,
        wg_size,
        val_dtype,
        transform_kind=transform_kind,
    )


# }}}


# {{{ 5. Single-cc Native-C StageBundle for core PDE-conforming CPU stages


def pde_conforming_stage_bundle(
    val_dtype: np.dtype[Any] | type = np.float64,
    *,
    parallel: bool = True,
) -> StageBundle:
    """Build a single-``cc`` :class:`~loopty.StageBundle` of core PDE CPU stages.

    Compiles the dense direct-indexed leaf stages (mode extraction with and
    without ``box_scale``, displacement mass, octant butterfly scatter,
    streamed case List 1, and low-rank SVD projection/reconstruction) together
    into one shared object. Orbit-parity (``uint8``) and binary16 bit-unpack
    (``uint16``) stages join the bundle once ``loopty`` adds ``u8``/``u16``
    and bitwise ``&``/``|``/``^`` lowering to ``LIRTarget``.
    """
    dt = np.dtype(val_dtype)
    is_cpx = bool(np.issubdtype(dt, np.complexfloating))

    def _par(sched: Schedule, loop: Any) -> Schedule:
        s = sched.parallel(loop) if parallel else sched
        return s.with_host_isa()

    k_ext = pde_extract_modes.specialize(T_val=dt)
    s_ext = _par(Schedule(k_ext, target="c"), k_ext.b)
    s_ext_bs_base = Schedule(k_ext, target="c").scale_output("box_scale", axis=0)
    s_ext_bs = _par(s_ext_bs_base, s_ext_bs_base.loop("b"))

    k_dm = pde_box_disp_mass.specialize(T_val=dt)
    s_dm = _par(Schedule(k_dm, target="c"), k_dm.b)

    k_bf_w = pde_octant_butterfly_scatter.specialize(
        T_val=dt, T_out=dt, accumulate=False
    )
    k_bf_a = pde_octant_butterfly_scatter.specialize(
        T_val=dt, T_out=dt, accumulate=True
    )
    s_bf_w = _par(Schedule(k_bf_w, target="c"), k_bf_w.b)
    s_bf_a = _par(Schedule(k_bf_a, target="c"), k_bf_a.b)

    k_sc = pde_stream_case_list1.specialize(T_val=dt)
    s_sc = Schedule(k_sc, target="c").expand_reduction(k_sc.u_H)
    if parallel:
        s_sc = s_sc.parallel(k_sc.b)
    if not is_cpx:
        s_sc = s_sc.simd(k_sc.h)
    s_sc = s_sc.with_host_isa()

    k_sp = pde_list1_svd_project.specialize(T_val=dt, tile_b=4)
    k_sr = pde_list1_svd_reconstruct.specialize(T_val=dt, tile_b=4)

    stages: dict[str, Schedule] = {
        "extract_modes": s_ext,
        "extract_modes_box_scale": s_ext_bs,
        "box_disp_mass": s_dm,
        "octant_butterfly_write": s_bf_w,
        "octant_butterfly_accum": s_bf_a,
        "stream_case_list1": s_sc,
        "list1_svd_project": _par(Schedule(k_sp, target="c"), k_sp.g),
        "list1_svd_reconstruct": _par(Schedule(k_sr, target="c"), k_sr.g),
    }
    return StageBundle(
        stages,
        name=f"pde_conforming_cpu_{dt.name}",
    )


# }}}
