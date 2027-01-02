# SPDX-License-Identifier: MIT
"""Checked Loopty CPU and GPU schedules for Wave-11 Taylor M2L kernels."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

from loopty import Schedule

from volumential._runtime.schedule import parallel_2d
from volumential.fmm.taylor_m2l.kernels import (
    _exp_kernels as _ek,
    _svd_list34_kernels as _sk,
    _tree_kernels as _tk,
)


def _parallel_2d_from_base(
    base: Schedule, outer_loop: Any, inner_loop: Any,
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1,
    *, extra_group_loop: Any | None = None,
) -> Schedule:
    if transform_kind in ("auto", "cpu"):
        return base.parallel_for((outer_loop, inner_loop), device=transform_kind)
    if transform_kind != "gpu":
        raise ValueError(f"unknown transform_kind={transform_kind!r}")
    in_wg, out_wg = int(wg_size), int(outer_wg_size)
    if in_wg < 1 or out_wg < 1:
        raise ValueError(f"wg sizes must be >= 1, got {(wg_size, outer_wg_size)!r}")
    if extra_group_loop is not None:
        base = base.on_groups(extra_group_loop, axis=1 if in_wg == 1 else 2)
    return base.parallel_for((outer_loop, inner_loop), local_size=(out_wg, in_wg))


def _make_2d_sched(
    kern: Any, outer_name: str, inner_name: str, *,
    gpu_extra: str | None = None, has_accumulate: bool = False,
) -> Callable[..., Schedule]:
    ol, il = getattr(kern.loops, outer_name), getattr(kern.loops, inner_name)
    el = getattr(kern.loops, gpu_extra) if gpu_extra is not None else None
    if has_accumulate:
        @lru_cache(maxsize=64)
        def _sched(
            transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1,
            *, accumulate: bool = False,
        ) -> Schedule:
            return parallel_2d(
                kern, ol, il, transform_kind, wg_size, outer_wg_size,
                extra_group_loop=el if transform_kind == "gpu" else None,
            ).specialize(accumulate=bool(accumulate))
    else:
        @lru_cache(maxsize=64)
        def _sched(  # type: ignore[misc]
            transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
        ) -> Schedule:
            return parallel_2d(
                kern, ol, il, transform_kind, wg_size, outer_wg_size,
                extra_group_loop=el if transform_kind == "gpu" else None,
            )

    _sched.__doc__ = f"Return checked OpenCL schedule for ``{kern.term.name}``."
    return _sched


def _make_horner_sched(kern: Any, *, is_t2e: bool) -> Callable[..., Schedule]:
    @lru_cache(maxsize=64)
    def _sched(
        transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
    ) -> Schedule:
        s = Schedule(kern, target="opencl")
        if transform_kind == "cpu":
            if is_t2e:
                s = s.assume(kern.n_ch_p <= 64).contract(
                    kern.acc, lambda b, j, r, c, g: (g, c),
                    registers=False, memory="private",
                )
            else:
                s = s.assume(kern.n_m <= 64).contract(
                    kern.lp, lambda b, j, r, mi: mi,
                    registers=False, memory="private",
                )
            return s.parallel_for((kern.loops.b,), device="cpu")
        if is_t2e:
            base = s.interchange(kern.loops.c, kern.loops.r).contract(
                kern.acc, lambda b, j, r, c, g: g, registers=False
            )
            return _parallel_2d_from_base(
                base, kern.loops.b, kern.loops.c, transform_kind, wg_size,
                outer_wg_size,
                extra_group_loop=kern.loops.j if transform_kind == "gpu" else None,
            )
        base = s.interchange(kern.loops.mi, kern.loops.j, kern.loops.r).contract(
            kern.lp, lambda b, j, r, mi: 0, registers=False
        )
        return _parallel_2d_from_base(
            base, kern.loops.b, kern.loops.mi, transform_kind, wg_size, outer_wg_size
        )

    _sched.__doc__ = f"Return checked OpenCL schedule for ``{kern.term.name}``."
    return _sched


(
    taylor_p2m_volume_schedule, taylor_octant_wh_forward_schedule,
    taylor_m2m_apply_wh_schedule, taylor_l2l_apply_wh_schedule,
    taylor_octant_wh_backward_schedule, taylor_l2p_volume_schedule,
    taylor_sparse_apply_schedule, taylor_t2e_bessel_radial_schedule,
    taylor_e2t_bessel_radial_schedule, taylor_e2e_sep_csr_schedule,
    taylor_e2e_sep_fp16_csr_schedule, taylor_e2e_biharmonic_sep_csr_schedule,
    taylor_e2e_merge_schedule, taylor_e2e_split_z_schedule,
    taylor_e2e_split_y_schedule, taylor_dense_matvec_schedule,
    taylor_dense_matvec_complex_schedule, taylor_svd_m2l_csr_schedule,
    taylor_svd_m2l_complex_csr_schedule, taylor_gather_box_weights_schedule,
    taylor_scatter_box_pot_schedule,
) = (
    _make_2d_sched(k, o, i, gpu_extra=g, has_accumulate=a)
    for k, o, i, g, a in (
        (_tk.taylor_p2m_volume_kernel, "b", "m", None, False),
        (_tk.taylor_octant_wh_forward_kernel, "p", "mu", "k", False),
        (_tk.taylor_m2m_apply_wh_kernel, "p", "nu", None, True),
        (_tk.taylor_l2l_apply_wh_kernel, "p", "mu", "k", False),
        (_tk.taylor_octant_wh_backward_kernel, "i", "mu", None, False),
        (_tk.taylor_l2p_volume_kernel, "b", "q", None, True),
        (_tk.taylor_sparse_apply_kernel, "b", "r", None, True),
        (_ek.taylor_t2e_bessel_radial_kernel, "b", "c", "j", False),
        (_ek.taylor_e2t_bessel_radial_kernel, "b", "mu", None, True),
        (_ek.taylor_e2e_sep_csr_kernel, "t", "mu", None, False),
        (_ek.taylor_e2e_sep_fp16_csr_kernel, "t", "mu", None, False),
        (_ek.taylor_e2e_biharmonic_sep_csr_kernel, "t", "mu", None, False),
        (_ek.taylor_e2e_merge_kernel, "sl", "mu", None, False),
        (_ek.taylor_e2e_split_z_kernel, "t", "mu", None, False),
        (_ek.taylor_e2e_split_y_kernel, "t", "mu", None, False),
        (_sk.taylor_dense_matvec_kernel, "b", "r", None, True),
        (_sk.taylor_dense_matvec_complex_kernel, "b", "r", None, True),
        (_sk.taylor_svd_m2l_csr_kernel, "t", "ro", None, False),
        (_sk.taylor_svd_m2l_complex_csr_kernel, "t", "ro", None, False),
        (_sk.taylor_gather_box_weights_kernel, "b", "q", None, False),
        (_sk.taylor_scatter_box_pot_kernel, "b", "q", None, False),
    )
)
(
    taylor_t2e_radial_horner_schedule,
    taylor_t2e_biharmonic_radial_horner_schedule,
    taylor_e2t_radial_horner_schedule,
    taylor_e2t_biharmonic_radial_horner_schedule,
) = (
    _make_horner_sched(k, is_t2e=t2e)
    for k, t2e in (
        (_ek.taylor_t2e_radial_horner_kernel, True),
        (_ek.taylor_t2e_biharmonic_radial_horner_kernel, True),
        (_ek.taylor_e2t_radial_horner_kernel, False),
        (_ek.taylor_e2t_biharmonic_radial_horner_kernel, False),
    )
)


@lru_cache(maxsize=64)
def taylor_t2e_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_t2e_azimuthal_rec_kernel``."""
    k = _ek.taylor_t2e_azimuthal_rec_kernel
    base = (
        Schedule(k, target="opencl")
        .contract(k.se, lambda b, mu, e, q: q, registers=False)
        .contract(k.so, lambda b, mu, o, q: q, registers=False)
    )
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.mu, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def taylor_biharmonic_monopole_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Return checked 1D OpenCL schedule for Biharmonic monopole CSR."""
    k = _ek.taylor_biharmonic_monopole_csr_kernel
    base = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        return base.parallel_for(k.loops.t, local_size=int(wg_size))
    return base.parallel_for(k.loops.t, device=transform_kind)


@lru_cache(maxsize=64)
def taylor_e2t_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2t_azimuthal_rec_kernel``."""
    k = _ek.taylor_e2t_azimuthal_rec_kernel
    base = (
        Schedule(k, target="opencl").interchange(k.loops.k, k.loops.r)
        .contract(k.st, lambda b, r, k_idx, q: q, registers=False)
    )
    if transform_kind == "cpu":
        return base.parallel_for((k.loops.b,), device="cpu")
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.k, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def taylor_list34_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1,
    *, accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for List-3 M2P / List-4 P2L CSR."""
    if transform_kind == "cpu":
        kc = _sk.taylor_list34_csr_cpu_kernel
        return (
            Schedule(kc, target="opencl").parallel_for(kc.loops.t, device="cpu")
            .specialize(accumulate=bool(accumulate))
        )
    kg = _sk.taylor_list34_csr_kernel
    return parallel_2d(
        kg, kg.loops.t, kg.loops.r, transform_kind, wg_size, outer_wg_size
    ).specialize(accumulate=bool(accumulate))


def _clear_schedule_caches() -> None:
    for obj in globals().values():
        if callable(cc := getattr(obj, "cache_clear", None)):
            cc()
