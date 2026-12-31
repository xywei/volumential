# SPDX-License-Identifier: MIT
"""Checked Loopty CPU and GPU schedules for Wave-11 Taylor M2L kernels."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

from loopty import Schedule

from volumential._runtime.schedule import parallel_2d
from volumential.fmm.taylor_m2l.kernels._exp_kernels import (
    taylor_biharmonic_monopole_csr_kernel,
    taylor_e2e_biharmonic_sep_csr_kernel,
    taylor_e2e_merge_kernel,
    taylor_e2e_sep_csr_kernel,
    taylor_e2e_sep_fp16_csr_kernel,
    taylor_e2e_split_y_kernel,
    taylor_e2e_split_z_kernel,
    taylor_e2t_azimuthal_rec_kernel,
    taylor_e2t_bessel_radial_kernel,
    taylor_e2t_biharmonic_radial_horner_kernel,
    taylor_e2t_radial_horner_kernel,
    taylor_t2e_azimuthal_rec_kernel,
    taylor_t2e_bessel_radial_kernel,
    taylor_t2e_biharmonic_radial_horner_kernel,
    taylor_t2e_radial_horner_kernel,
)
from volumential.fmm.taylor_m2l.kernels._svd_list34_kernels import (
    taylor_dense_matvec_complex_kernel,
    taylor_dense_matvec_kernel,
    taylor_gather_box_weights_kernel,
    taylor_list34_csr_cpu_kernel,
    taylor_list34_csr_kernel,
    taylor_scatter_box_pot_kernel,
    taylor_svd_m2l_complex_csr_kernel,
    taylor_svd_m2l_csr_kernel,
)
from volumential.fmm.taylor_m2l.kernels._tree_kernels import (
    taylor_l2l_apply_wh_kernel,
    taylor_l2p_volume_kernel,
    taylor_m2m_apply_wh_kernel,
    taylor_octant_wh_backward_kernel,
    taylor_octant_wh_forward_kernel,
    taylor_p2m_volume_kernel,
    taylor_sparse_apply_kernel,
)


def _parallel_2d_from_base(
    base: Schedule,
    outer_loop: Any,
    inner_loop: Any,
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    extra_group_loop: Any | None = None,
) -> Schedule:
    """Apply portable 2D CPU/GPU parallelization to an already-contracted
    ``Schedule``."""
    if transform_kind in ("auto", "cpu"):
        return base.parallel_for((outer_loop, inner_loop), device=transform_kind)
    if transform_kind != "gpu":
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; "
            "expected 'auto', 'cpu', or 'gpu'"
        )
    in_wg = int(wg_size)
    out_wg = int(outer_wg_size)
    if in_wg < 1 or out_wg < 1:
        raise ValueError(
            f"wg_size and outer_wg_size must be >= 1, got "
            f"{wg_size!r}, {outer_wg_size!r}"
        )
    if extra_group_loop is not None:
        base = base.on_groups(extra_group_loop, axis=1 if in_wg == 1 else 2)
    return base.parallel_for((outer_loop, inner_loop), local_size=(out_wg, in_wg))


def _make_2d_sched(
    kern: Any,
    outer_name: str,
    inner_name: str,
    *,
    gpu_extra: str | None = None,
    has_accumulate: bool = False,
) -> Callable[..., Schedule]:
    """Build a cached portable 2D CPU/GPU OpenCL schedule factory for *kern*."""
    outer_l = getattr(kern.loops, outer_name)
    inner_l = getattr(kern.loops, inner_name)
    extra_l = getattr(kern.loops, gpu_extra) if gpu_extra is not None else None

    if has_accumulate:

        @lru_cache(maxsize=64)
        def _sched_acc(
            transform_kind: str = "auto",
            wg_size: int = 1,
            outer_wg_size: int = 1,
            *,
            accumulate: bool = False,
        ) -> Schedule:
            """Return checked OpenCL schedule with optional accumulate flag."""
            sched = parallel_2d(
                kern,
                outer_l,
                inner_l,
                transform_kind,
                wg_size,
                outer_wg_size,
                extra_group_loop=extra_l if transform_kind == "gpu" else None,
            )
            return sched.specialize(accumulate=bool(accumulate))

        _sched_acc.__doc__ = (
            f"Return checked OpenCL schedule for ``{kern.term.name}``."
        )
        return _sched_acc

    @lru_cache(maxsize=64)
    def _sched(
        transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
    ) -> Schedule:
        """Return checked OpenCL schedule."""
        return parallel_2d(
            kern,
            outer_l,
            inner_l,
            transform_kind,
            wg_size,
            outer_wg_size,
            extra_group_loop=extra_l if transform_kind == "gpu" else None,
        )

    _sched.__doc__ = f"Return checked OpenCL schedule for ``{kern.term.name}``."
    return _sched


def _make_t2e_horner_sched(kern: Any) -> Callable[..., Schedule]:
    """Build a cached Horner radial T2E OpenCL schedule for *kern*."""

    @lru_cache(maxsize=64)
    def _sched(
        transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
    ) -> Schedule:
        """Return checked OpenCL schedule for Horner radial T2E."""
        if transform_kind == "cpu":
            return (
                Schedule(kern, target="opencl")
                .assume(kern.n_ch_p <= 64)
                .contract(
                    kern.acc,
                    lambda b, j, r, c, g: (g, c),
                    registers=False,
                    memory="private",
                )
                .parallel_for((kern.loops.b,), device="cpu")
            )
        base = (
            Schedule(kern, target="opencl")
            .interchange(kern.loops.c, kern.loops.r)
            .contract(kern.acc, lambda b, j, r, c, g: g, registers=False)
        )
        return _parallel_2d_from_base(
            base,
            kern.loops.b,
            kern.loops.c,
            transform_kind,
            wg_size,
            outer_wg_size,
            extra_group_loop=kern.loops.j if transform_kind == "gpu" else None,
        )

    _sched.__doc__ = f"Return checked OpenCL schedule for ``{kern.term.name}``."
    return _sched


def _make_e2t_horner_sched(kern: Any) -> Callable[..., Schedule]:
    """Build a cached Horner radial E2T OpenCL schedule for *kern*."""

    @lru_cache(maxsize=64)
    def _sched(
        transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
    ) -> Schedule:
        """Return checked OpenCL schedule for Horner radial E2T."""
        if transform_kind == "cpu":
            return (
                Schedule(kern, target="opencl")
                .assume(kern.n_m <= 64)
                .contract(
                    kern.lp,
                    lambda b, j, r, mi: mi,
                    registers=False,
                    memory="private",
                )
                .parallel_for((kern.loops.b,), device="cpu")
            )
        base = (
            Schedule(kern, target="opencl")
            .interchange(kern.loops.mi, kern.loops.j, kern.loops.r)
            .contract(kern.lp, lambda b, j, r, mi: 0, registers=False)
        )
        return _parallel_2d_from_base(
            base,
            kern.loops.b,
            kern.loops.mi,
            transform_kind,
            wg_size,
            outer_wg_size,
        )

    _sched.__doc__ = f"Return checked OpenCL schedule for ``{kern.term.name}``."
    return _sched


taylor_p2m_volume_schedule = _make_2d_sched(taylor_p2m_volume_kernel, "b", "m")
taylor_octant_wh_forward_schedule = _make_2d_sched(
    taylor_octant_wh_forward_kernel, "p", "mu", gpu_extra="k"
)
taylor_m2m_apply_wh_schedule = _make_2d_sched(
    taylor_m2m_apply_wh_kernel, "p", "nu", has_accumulate=True
)
taylor_l2l_apply_wh_schedule = _make_2d_sched(
    taylor_l2l_apply_wh_kernel, "p", "mu", gpu_extra="k"
)
taylor_octant_wh_backward_schedule = _make_2d_sched(
    taylor_octant_wh_backward_kernel, "i", "mu"
)
taylor_l2p_volume_schedule = _make_2d_sched(
    taylor_l2p_volume_kernel, "b", "q", has_accumulate=True
)
taylor_sparse_apply_schedule = _make_2d_sched(
    taylor_sparse_apply_kernel, "b", "r", has_accumulate=True
)
taylor_t2e_bessel_radial_schedule = _make_2d_sched(
    taylor_t2e_bessel_radial_kernel, "b", "c", gpu_extra="j"
)
taylor_e2t_bessel_radial_schedule = _make_2d_sched(
    taylor_e2t_bessel_radial_kernel, "b", "mu", has_accumulate=True
)
taylor_t2e_radial_horner_schedule = _make_t2e_horner_sched(
    taylor_t2e_radial_horner_kernel
)
taylor_t2e_biharmonic_radial_horner_schedule = _make_t2e_horner_sched(
    taylor_t2e_biharmonic_radial_horner_kernel
)
taylor_e2e_sep_csr_schedule = _make_2d_sched(taylor_e2e_sep_csr_kernel, "t", "mu")
taylor_e2e_sep_fp16_csr_schedule = _make_2d_sched(
    taylor_e2e_sep_fp16_csr_kernel, "t", "mu"
)
taylor_e2e_biharmonic_sep_csr_schedule = _make_2d_sched(
    taylor_e2e_biharmonic_sep_csr_kernel, "t", "mu"
)
taylor_e2e_merge_schedule = _make_2d_sched(taylor_e2e_merge_kernel, "sl", "mu")
taylor_e2e_split_z_schedule = _make_2d_sched(taylor_e2e_split_z_kernel, "t", "mu")
taylor_e2e_split_y_schedule = _make_2d_sched(taylor_e2e_split_y_kernel, "t", "mu")
taylor_e2t_radial_horner_schedule = _make_e2t_horner_sched(
    taylor_e2t_radial_horner_kernel
)
taylor_e2t_biharmonic_radial_horner_schedule = _make_e2t_horner_sched(
    taylor_e2t_biharmonic_radial_horner_kernel
)
taylor_dense_matvec_schedule = _make_2d_sched(
    taylor_dense_matvec_kernel, "b", "r", has_accumulate=True
)
taylor_dense_matvec_complex_schedule = _make_2d_sched(
    taylor_dense_matvec_complex_kernel, "b", "r", has_accumulate=True
)
taylor_svd_m2l_csr_schedule = _make_2d_sched(taylor_svd_m2l_csr_kernel, "t", "ro")
taylor_svd_m2l_complex_csr_schedule = _make_2d_sched(
    taylor_svd_m2l_complex_csr_kernel, "t", "ro"
)
taylor_gather_box_weights_schedule = _make_2d_sched(
    taylor_gather_box_weights_kernel, "b", "q"
)
taylor_scatter_box_pot_schedule = _make_2d_sched(
    taylor_scatter_box_pot_kernel, "b", "q"
)


@lru_cache(maxsize=64)
def taylor_t2e_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_t2e_azimuthal_rec_kernel``."""
    k = taylor_t2e_azimuthal_rec_kernel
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
    k = taylor_biharmonic_monopole_csr_kernel
    base = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        return base.parallel_for(k.loops.t, local_size=int(wg_size))
    return base.parallel_for(k.loops.t, device=transform_kind)


@lru_cache(maxsize=64)
def taylor_e2t_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2t_azimuthal_rec_kernel``."""
    k = taylor_e2t_azimuthal_rec_kernel
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.k, k.loops.r)
        .contract(k.st, lambda b, r, k_idx, q: q, registers=False)
    )
    if transform_kind == "cpu":
        return base.parallel_for((k.loops.b,), device="cpu")
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.k, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def taylor_list34_csr_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for List-3 M2P / List-4 P2L CSR."""
    if transform_kind == "cpu":
        return (
            Schedule(taylor_list34_csr_cpu_kernel, target="opencl")
            .parallel_for(taylor_list34_csr_cpu_kernel.loops.t, device="cpu")
            .specialize(accumulate=bool(accumulate))
        )
    sched = parallel_2d(
        taylor_list34_csr_kernel,
        taylor_list34_csr_kernel.loops.t,
        taylor_list34_csr_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


def _clear_schedule_caches() -> None:
    """Clear all ``lru_cache`` schedule caches defined in this module."""
    for obj in globals().values():
        cc = getattr(obj, "cache_clear", None)
        if callable(cc):
            cc()
