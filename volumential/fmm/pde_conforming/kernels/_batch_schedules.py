# SPDX-License-Identifier: MIT
"""Checked batched multi-RHS OpenCL schedules for PDE-conforming FMM.

Batched schedules in this module are synthesized from single-RHS natural
``@kernel`` operators in ``_ops`` via :meth:`~loopty.Schedule.batch` and
:meth:`~loopty.Schedule.split` (``tail="peel"``), with register-blocked
``tile_k`` / 2D outer-product kernels in ``_outer_ops`` where private
accumulator tiling across ``k`` is required.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule

from volumential.fmm.pde_conforming.kernels._ops import (
    _ORBIT_CSR_SHARED,
    _ORBIT_FLAT_SHARED,
    n_rhs,
    pde_box_disp_mass,
    pde_compressed_list1_add_disp,
    pde_direct_add_l2p,
    pde_extract_modes,
    pde_gather_scale_slice,
    pde_orbit_list1_csr,
    pde_orbit_list1_flat,
    pde_orbit_list1_svd_project,
    pde_orbit_list1_svd_reconstruct,
)
from volumential.fmm.pde_conforming.kernels._outer_ops import (
    pde_octant_butterfly_scatter_batch,
    pde_orbit_list1_batch_outer_gpu,
    pde_stream_case_list1_batch_tiled,
)
from volumential.fmm.pde_conforming.kernels._schedules import _LaunchCompatSchedule


def _spec_key(kw: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Normalize specialization kwargs into a hashable cache key."""
    items: list[tuple[str, Any]] = []
    for key in sorted(kw):
        val = kw[key]
        if isinstance(val, (np.dtype, type)) and (
            isinstance(val, np.dtype) or issubclass(val, np.generic)
        ):
            items.append((key, np.dtype(val).str))
        else:
            items.append((key, val))
    return tuple(items)


def _apply_spec(kern: Any, spec_items: tuple[tuple[str, Any], ...]) -> Any:
    """Specialize *kern* from a normalized *spec_items* tuple."""
    if not spec_items:
        return kern
    kw: dict[str, Any] = {}
    for key, val in spec_items:
        kw[key] = (
            np.dtype(val)
            if isinstance(val, str) and key.startswith("T_")
            else val
        )
    return kern.specialize(**kw)


def _wrap_batch_spec(
    builder: Callable[[tuple[tuple[str, Any], ...]], Schedule],
) -> Schedule:
    """Wrap a batched schedule builder so ``.specialize(...)`` specializes the
    underlying natural ``@kernel`` before ``.batch(...)`` / ``.scale_output(...)``.
    """
    base = builder(())
    return _LaunchCompatSchedule.wrap(
        base, specialize_fn=lambda **kw: builder(_spec_key(kw))
    )


@lru_cache(maxsize=64)
def _build_extract_modes_batch_box_scale(
    transform_kind: str,
    wg_size: int,
    spec_items: tuple[tuple[str, Any], ...],
) -> Schedule:
    """Build specialized batched ``pde_extract_modes`` + ``box_scale`` schedule."""
    k = _apply_spec(pde_extract_modes, spec_items)
    sched = (
        Schedule(k, target="opencl")
        .scale_output("box_scale", axis=0)
        .batch(n_rhs, axis_name="k", axis=0, shared_arrays=("mode_idx", "box_scale"))
    )
    b_l, k_l, m_l = sched.loop("b"), sched.loop("k"), sched.loop("m")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(m_l, wg)
            .on_groups(b_l, axis=0)
            .on_groups(k_l, axis=1)
            .on_groups(m_l.outer, axis=2)
            .on_items(m_l.inner, axis=0)
        )
    return sched.on_groups(b_l, axis=0)


@lru_cache(maxsize=64)
def pde_extract_modes_batch_box_scale_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked batched OpenCL schedule over ``pde_extract_modes``."""
    return _wrap_batch_spec(
        lambda spec: _build_extract_modes_batch_box_scale(
            transform_kind, wg_size, spec
        )
    )


@lru_cache(maxsize=64)
def pde_octant_butterfly_scatter_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_octant_butterfly_scatter_batch``."""
    k = pde_octant_butterfly_scatter_batch
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.t, wg)
            .on_groups(k.b, axis=0)
            .on_groups(k.k, axis=1)
            .on_groups(k.t.outer, axis=2)
            .on_items(k.t.inner, axis=0)
        )
    return sched.on_groups(k.b, axis=0).on_groups(k.k, axis=1)


@lru_cache(maxsize=64)
def _build_box_disp_mass_batch(
    transform_kind: str,
    wg_size: int,
    spec_items: tuple[tuple[str, Any], ...],
) -> Schedule:
    """Build specialized batched ``pde_box_disp_mass`` schedule."""
    k = _apply_spec(pde_box_disp_mass, spec_items)
    sched = Schedule(k, target="opencl").batch(
        n_rhs, axis_name="k", axis=0, shared_arrays=("disp_w_src", "box_scale")
    )
    b_l, k_l = sched.loop("b"), sched.loop("k")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(b_l, wg)
            .on_groups(b_l.outer, axis=0)
            .on_groups(k_l, axis=1)
            .on_items(b_l.inner, axis=0)
        )
    return sched.on_groups(b_l)


@lru_cache(maxsize=32)
def pde_box_disp_mass_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked batched OpenCL schedule over ``pde_box_disp_mass``."""
    return _wrap_batch_spec(
        lambda spec: _build_box_disp_mass_batch(transform_kind, wg_size, spec)
    )


@lru_cache(maxsize=64)
def _build_add_disp_batch(
    transform_kind: str,
    wg_size: int,
    spec_items: tuple[tuple[str, Any], ...],
) -> Schedule:
    """Build specialized batched ``pde_compressed_list1_add_disp`` schedule."""
    k = _apply_spec(pde_compressed_list1_add_disp, spec_items)
    sched = Schedule(k, target="opencl").batch(
        n_rhs, axis_name="k", axis=-1, shared_arrays=("pair_sbox",)
    )
    ti_l, k_l = sched.loop("ti"), sched.loop("k")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(ti_l, wg)
            .on_groups(ti_l.outer, axis=0)
            .on_groups(k_l, axis=1)
            .on_items(ti_l.inner, axis=0)
        )
    return sched.on_groups(ti_l)


@lru_cache(maxsize=32)
def pde_compressed_list1_add_disp_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked batched OpenCL schedule over
    ``pde_compressed_list1_add_disp``.
    """
    return _wrap_batch_spec(
        lambda spec: _build_add_disp_batch(transform_kind, wg_size, spec)
    )


@lru_cache(maxsize=64)
def _build_direct_add_l2p_batch(
    transform_kind: str,
    wg_size: int,
    spec_items: tuple[tuple[str, Any], ...],
) -> Schedule:
    """Build specialized batched ``pde_direct_add_l2p`` schedule."""
    k = _apply_spec(pde_direct_add_l2p, spec_items)
    sched = Schedule(k, target="opencl").batch(
        n_rhs, axis_name="k", axis=0, shared_arrays=("tgt_pos", "loc_idx", "h_scale")
    )
    b_l, k_l, h_l = sched.loop("b"), sched.loop("k"), sched.loop("h")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(h_l, wg)
            .on_groups(b_l, axis=0)
            .on_groups(k_l, axis=1)
            .on_groups(h_l.outer, axis=2)
            .on_items(h_l.inner, axis=0)
        )
    return sched.on_groups(b_l, axis=0).on_groups(k_l, axis=1)


@lru_cache(maxsize=64)
def pde_direct_add_l2p_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked batched OpenCL schedule over ``pde_direct_add_l2p``."""
    return _wrap_batch_spec(
        lambda spec: _build_direct_add_l2p_batch(transform_kind, wg_size, spec)
    )


@lru_cache(maxsize=64)
def _build_gather_scale_slice_batch(
    transform_kind: str,
    wg_size: int,
    spec_items: tuple[tuple[str, Any], ...],
) -> Schedule:
    """Build specialized batched ``pde_gather_scale_slice`` schedule."""
    k = _apply_spec(pde_gather_scale_slice, spec_items)
    sched = Schedule(k, target="opencl").batch(
        n_rhs, axis_name="rhs", axis=0, shared_arrays=("loc_idx", "slice_scale")
    )
    b_l, r_l, k_l = sched.loop("b"), sched.loop("rhs"), sched.loop("k")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k_l, wg)
            .on_groups(b_l, axis=0)
            .on_groups(r_l, axis=1)
            .on_groups(k_l.outer, axis=2)
            .on_items(k_l.inner, axis=0)
        )
    return sched.on_groups(b_l, axis=0).on_groups(r_l, axis=1)


@lru_cache(maxsize=64)
def pde_gather_scale_slice_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked batched OpenCL schedule over ``pde_gather_scale_slice``."""
    return _wrap_batch_spec(
        lambda spec: _build_gather_scale_slice_batch(transform_kind, wg_size, spec)
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_csr_cpu_schedule(
    tile_k: int = 4,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU batched CSR schedule over ``pde_orbit_list1_csr``."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    k = (
        pde_orbit_list1_csr.specialize(T_val=np.dtype(val_dtype))
        if val_dtype is not None
        else pde_orbit_list1_csr
    )
    sb = Schedule(k, target="opencl").batch(
        n_rhs, axis_name="k", axis=0, shared_arrays=_ORBIT_CSR_SHARED
    )
    k_l = sb.loop("k")
    return (
        sb.expand_reduction(sb.source.u_H)
        .split(k_l, tk, tail="peel")
        .on_groups(sb.loop("ti"), axis=0)
        .on_groups(k_l.outer, axis=1)
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_csr_gpu_schedule(
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU batched CSR schedule over ``pde_orbit_list1_csr``."""
    tk, wg = int(tile_k), max(1, int(wg_size))
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    k = (
        pde_orbit_list1_csr.specialize(T_val=np.dtype(val_dtype))
        if val_dtype is not None
        else pde_orbit_list1_csr
    )
    sb = Schedule(k, target="opencl").batch(
        n_rhs, axis_name="k", axis=0, shared_arrays=_ORBIT_CSR_SHARED
    )
    k_l, h_l = sb.loop("k"), sb.loop("h")
    return (
        sb.split(k_l, tk, tail="peel")
        .split(h_l, wg)
        .on_groups(sb.loop("ti"), axis=0)
        .on_groups(k_l.outer, axis=1)
        .on_groups(h_l.outer, axis=2)
        .on_items(h_l.inner, axis=0)
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_tiled_schedule(
    transform_kind: str = "gpu",
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU batched schedule over ``pde_orbit_list1_flat``."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    k = (
        pde_orbit_list1_flat.specialize(T_val=np.dtype(val_dtype))
        if val_dtype is not None
        else pde_orbit_list1_flat
    )
    sb = Schedule(k, target="opencl").batch(
        n_rhs, axis_name="k", axis=0, shared_arrays=_ORBIT_FLAT_SHARED
    )
    k_l, h_l = sb.loop("k"), sb.loop("h")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sb.split(k_l, tk, tail="peel")
            .split(h_l, wg)
            .on_groups(sb.loop("b"), axis=0)
            .on_groups(k_l.outer, axis=1)
            .on_groups(h_l.outer, axis=2)
            .on_items(h_l.inner, axis=0)
        )
    return (
        sb.expand_reduction(sb.source.u_H)
        .split(k_l, tk, tail="peel")
        .on_groups(sb.loop("b"), axis=0)
        .on_groups(k_l.outer, axis=1)
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_outer_gpu_schedule(
    tile_k: int = 4,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product batched GPU schedule for orbit List 1."""
    tk, th, wg = int(tile_k), int(tile_h), int(wg_h)
    if min(tk, th, wg) < 1:
        raise ValueError(
            f"tile_k, tile_h, wg_h must be >= 1, got {(tile_k, tile_h, wg_h)!r}"
        )
    spec: dict[str, Any] = {"tile_k": tk, "tile_h": th, "wg_h": wg}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_orbit_list1_batch_outer_gpu.specialize(**spec)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .on_groups(k.b, axis=0)
        .on_groups(k.kg, axis=1)
        .on_groups(k.gh, axis=2)
        .on_items(k.lh, axis=0)
        .unroll(k.ki0)
        .unroll(k.hi0)
        .unroll(k.ki)
        .unroll(k.hi)
        .unroll(k.ki_o)
        .unroll(k.hi_o)
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_svd_project_schedule(
    transform_kind: str = "gpu",
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU batched schedule over ``pde_orbit_list1_svd_project``.
    """
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    spec: dict[str, Any] = {"tile_b": 1}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_orbit_list1_svd_project.specialize(**spec)
    sb = Schedule(k, target="opencl").batch(
        n_rhs,
        axis_name="rhs",
        axis=0,
        shared_arrays=("U_orb", "src_perm", "src_par", "sbox_idx", "scale"),
    )
    r_l, k_l = sb.loop("rhs"), sb.loop("k")
    sched = sb.set_memory(sb.source.y, "private").split(r_l, tk, tail="peel")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k_l, wg)
            .on_groups(sb.loop("g"), axis=0)
            .on_groups(r_l.outer, axis=1)
            .on_groups(k_l.outer, axis=2)
            .on_items(k_l.inner, axis=0)
        )
    return sched.on_groups(sb.loop("g"), axis=0).on_groups(r_l.outer, axis=1)


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_svd_reconstruct_schedule(
    transform_kind: str = "gpu",
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU batched schedule over
    ``pde_orbit_list1_svd_reconstruct``.
    """
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    spec: dict[str, Any] = {"tile_b": 1}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_orbit_list1_svd_reconstruct.specialize(**spec)
    sb = Schedule(k, target="opencl").batch(
        n_rhs,
        axis_name="rhs",
        axis=0,
        shared_arrays=("V_orb", "tgt_par", "tbox_idx"),
    )
    r_l, h_l = sb.loop("rhs"), sb.loop("h")
    sched = sb.set_memory(sb.source.y, "private").split(r_l, tk, tail="peel")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(h_l, wg)
            .on_groups(sb.loop("g"), axis=0)
            .on_groups(r_l.outer, axis=1)
            .on_groups(h_l.outer, axis=2)
            .on_items(h_l.inner, axis=0)
        )
    return sched.on_groups(sb.loop("g"), axis=0).on_groups(r_l.outer, axis=1)


@lru_cache(maxsize=64)
def pde_stream_case_list1_batch_tiled_schedule(
    transform_kind: str = "gpu",
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for ``pde_stream_case_list1_batch_tiled``.
    """
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    spec: dict[str, Any] = {"tile_k": tk}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_stream_case_list1_batch_tiled.specialize(**spec)
    sched = (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .unroll(k.k0)
        .unroll(k.ki)
        .unroll(k.ko)
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.h, wg)
            .on_groups(k.b, axis=0)
            .on_groups(k.kg, axis=1)
            .on_groups(k.h.outer, axis=2)
            .on_items(k.h.inner, axis=0)
        )
    return sched.on_groups(k.b, axis=0).on_groups(k.kg, axis=1)
