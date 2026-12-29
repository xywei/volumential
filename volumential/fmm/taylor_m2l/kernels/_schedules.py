# SPDX-License-Identifier: MIT
"""Checked Loopty CPU and GPU schedules for Wave-11 Taylor M2L kernels."""

from __future__ import annotations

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


@lru_cache(maxsize=64)
def taylor_p2m_volume_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_p2m_volume_kernel``."""
    return parallel_2d(
        taylor_p2m_volume_kernel,
        taylor_p2m_volume_kernel.loops.b,
        taylor_p2m_volume_kernel.loops.m,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_octant_wh_forward_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_octant_wh_forward_kernel``."""
    return parallel_2d(
        taylor_octant_wh_forward_kernel,
        taylor_octant_wh_forward_kernel.loops.p,
        taylor_octant_wh_forward_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_octant_wh_forward_kernel.loops.k
            if transform_kind == "gpu"
            else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_m2m_apply_wh_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_m2m_apply_wh_kernel``."""
    sched = parallel_2d(
        taylor_m2m_apply_wh_kernel,
        taylor_m2m_apply_wh_kernel.loops.p,
        taylor_m2m_apply_wh_kernel.loops.nu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_l2l_apply_wh_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_l2l_apply_wh_kernel``."""
    return parallel_2d(
        taylor_l2l_apply_wh_kernel,
        taylor_l2l_apply_wh_kernel.loops.p,
        taylor_l2l_apply_wh_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_l2l_apply_wh_kernel.loops.k if transform_kind == "gpu" else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_octant_wh_backward_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_octant_wh_backward_kernel``."""
    return parallel_2d(
        taylor_octant_wh_backward_kernel,
        taylor_octant_wh_backward_kernel.loops.i,
        taylor_octant_wh_backward_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_l2p_volume_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_l2p_volume_kernel``."""
    sched = parallel_2d(
        taylor_l2p_volume_kernel,
        taylor_l2p_volume_kernel.loops.b,
        taylor_l2p_volume_kernel.loops.q,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_sparse_apply_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_sparse_apply_kernel``."""
    sched = parallel_2d(
        taylor_sparse_apply_kernel,
        taylor_sparse_apply_kernel.loops.b,
        taylor_sparse_apply_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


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


@lru_cache(maxsize=64)
def taylor_t2e_bessel_radial_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_t2e_bessel_radial_kernel``."""
    k = taylor_t2e_bessel_radial_kernel
    return parallel_2d(
        k,
        k.loops.b,
        k.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.loops.j if transform_kind == "gpu" else None,
    )


@lru_cache(maxsize=64)
def taylor_e2t_bessel_radial_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2t_bessel_radial_kernel``."""
    k = taylor_e2t_bessel_radial_kernel
    sched = parallel_2d(
        k,
        k.loops.b,
        k.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_t2e_radial_horner_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_t2e_radial_horner_kernel``."""
    k = taylor_t2e_radial_horner_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_ch_p <= 64)
            .contract(
                k.acc,
                lambda b, j, r, c, g: (g, c),
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.c, k.loops.r)
        .contract(k.acc, lambda b, j, r, c, g: g, registers=False)
    )
    return _parallel_2d_from_base(
        base,
        k.loops.b,
        k.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.loops.j if transform_kind == "gpu" else None,
    )


@lru_cache(maxsize=64)
def taylor_t2e_biharmonic_radial_horner_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``taylor_t2e_biharmonic_radial_horner_kernel``.
    """
    k = taylor_t2e_biharmonic_radial_horner_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_ch_p <= 64)
            .contract(
                k.acc,
                lambda b, j, r, c, g: (g, c),
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.c, k.loops.r)
        .contract(k.acc, lambda b, j, r, c, g: g, registers=False)
    )
    return _parallel_2d_from_base(
        base,
        k.loops.b,
        k.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.loops.j if transform_kind == "gpu" else None,
    )


@lru_cache(maxsize=64)
def taylor_t2e_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_t2e_azimuthal_rec_kernel``."""
    base = (
        Schedule(taylor_t2e_azimuthal_rec_kernel, target="opencl")
        .contract(
            taylor_t2e_azimuthal_rec_kernel.se,
            lambda b, mu, e, q: q,
            registers=False,
        )
        .contract(
            taylor_t2e_azimuthal_rec_kernel.so,
            lambda b, mu, o, q: q,
            registers=False,
        )
    )
    return _parallel_2d_from_base(
        base,
        taylor_t2e_azimuthal_rec_kernel.loops.b,
        taylor_t2e_azimuthal_rec_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_sep_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_sep_csr_kernel``."""
    return parallel_2d(
        taylor_e2e_sep_csr_kernel,
        taylor_e2e_sep_csr_kernel.loops.t,
        taylor_e2e_sep_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_sep_fp16_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_sep_fp16_csr_kernel``."""
    return parallel_2d(
        taylor_e2e_sep_fp16_csr_kernel,
        taylor_e2e_sep_fp16_csr_kernel.loops.t,
        taylor_e2e_sep_fp16_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_biharmonic_sep_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``taylor_e2e_biharmonic_sep_csr_kernel``."""
    return parallel_2d(
        taylor_e2e_biharmonic_sep_csr_kernel,
        taylor_e2e_biharmonic_sep_csr_kernel.loops.t,
        taylor_e2e_biharmonic_sep_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_biharmonic_monopole_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Return checked 1D OpenCL schedule for
    ``taylor_biharmonic_monopole_csr_kernel``.
    """
    base = Schedule(taylor_biharmonic_monopole_csr_kernel, target="opencl")
    if transform_kind == "gpu":
        return base.parallel_for(
            taylor_biharmonic_monopole_csr_kernel.loops.t, local_size=int(wg_size)
        )
    return base.parallel_for(
        taylor_biharmonic_monopole_csr_kernel.loops.t, device=transform_kind
    )


@lru_cache(maxsize=64)
def taylor_e2e_merge_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_merge_kernel``."""
    return parallel_2d(
        taylor_e2e_merge_kernel,
        taylor_e2e_merge_kernel.loops.sl,
        taylor_e2e_merge_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_split_z_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_split_z_kernel``."""
    return parallel_2d(
        taylor_e2e_split_z_kernel,
        taylor_e2e_split_z_kernel.loops.t,
        taylor_e2e_split_z_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_split_y_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_split_y_kernel``."""
    return parallel_2d(
        taylor_e2e_split_y_kernel,
        taylor_e2e_split_y_kernel.loops.t,
        taylor_e2e_split_y_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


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
        base,
        k.loops.b,
        k.loops.k,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2t_radial_horner_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2t_radial_horner_kernel``."""
    k = taylor_e2t_radial_horner_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_m <= 64)
            .contract(
                k.lp,
                lambda b, j, r, mi: mi,
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.mi, k.loops.j, k.loops.r)
        .contract(k.lp, lambda b, j, r, mi: 0, registers=False)
    )
    return _parallel_2d_from_base(
        base,
        k.loops.b,
        k.loops.mi,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2t_biharmonic_radial_horner_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
) -> Schedule:
    """Return checked OpenCL schedule for
    ``taylor_e2t_biharmonic_radial_horner_kernel``.
    """
    k = taylor_e2t_biharmonic_radial_horner_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_m <= 64)
            .contract(
                k.lp,
                lambda b, j, r, mi: mi,
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.mi, k.loops.j, k.loops.r)
        .contract(k.lp, lambda b, j, r, mi: 0, registers=False)
    )
    return _parallel_2d_from_base(
        base,
        k.loops.b,
        k.loops.mi,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_dense_matvec_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_dense_matvec_kernel``."""
    sched = parallel_2d(
        taylor_dense_matvec_kernel,
        taylor_dense_matvec_kernel.loops.b,
        taylor_dense_matvec_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_dense_matvec_complex_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_dense_matvec_complex_kernel``."""
    sched = parallel_2d(
        taylor_dense_matvec_complex_kernel,
        taylor_dense_matvec_complex_kernel.loops.b,
        taylor_dense_matvec_complex_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_svd_m2l_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_svd_m2l_csr_kernel``."""
    return parallel_2d(
        taylor_svd_m2l_csr_kernel,
        taylor_svd_m2l_csr_kernel.loops.t,
        taylor_svd_m2l_csr_kernel.loops.ro,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_svd_m2l_complex_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_svd_m2l_complex_csr_kernel``."""
    return parallel_2d(
        taylor_svd_m2l_complex_csr_kernel,
        taylor_svd_m2l_complex_csr_kernel.loops.t,
        taylor_svd_m2l_complex_csr_kernel.loops.ro,
        transform_kind,
        wg_size,
        outer_wg_size,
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


@lru_cache(maxsize=64)
def taylor_gather_box_weights_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_gather_box_weights_kernel``."""
    return parallel_2d(
        taylor_gather_box_weights_kernel,
        taylor_gather_box_weights_kernel.loops.b,
        taylor_gather_box_weights_kernel.loops.q,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_scatter_box_pot_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_scatter_box_pot_kernel``."""
    return parallel_2d(
        taylor_scatter_box_pot_kernel,
        taylor_scatter_box_pot_kernel.loops.b,
        taylor_scatter_box_pot_kernel.loops.q,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


def _clear_schedule_caches() -> None:
    """Clear all ``lru_cache`` schedule caches defined in this module."""
    for obj in globals().values():
        cc = getattr(obj, "cache_clear", None)
        if callable(cc):
            cc()
