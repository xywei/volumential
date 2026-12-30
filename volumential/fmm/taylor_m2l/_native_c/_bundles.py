# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Checked Native-C schedules and single-``cc`` ``StageBundle`` compilers."""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule
from loopty.backends.c_cache import clear_c_cache_memory

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential.fmm.pde_conforming._native_c import (
    _compile_stage_bundle,
    _StageKernelHandle,
    _with_ftz_if_f32,
)
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l._native_c import _kernels as _ck


def _spec_p2m(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for volume P2M."""
    k = _tk.taylor_p2m_volume_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_octant_wh_fwd(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for forward orthant Walsh-Hadamard."""
    k = _tk.taylor_octant_wh_forward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: (
        s.expand_reduction(k.wh_buf).parallel(k.p).simd(k.mu).with_host_isa()
    )


def _spec_m2m_wh(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for Walsh-Hadamard M2M."""
    k = _tk.taylor_m2m_apply_wh_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.p).with_host_isa()


def _spec_l2l_wh(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for Walsh-Hadamard L2L."""
    k = _tk.taylor_l2l_apply_wh_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: (
        s.expand_reduction(k.wh_loc).parallel(k.p).simd(k.mu).with_host_isa()
    )


def _spec_octant_wh_bwd(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for backward orthant Walsh-Hadamard."""
    k = _tk.taylor_octant_wh_backward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: (
        s.expand_reduction(k.loc_child).parallel(k.i).simd(k.mu).with_host_isa()
    )


def _spec_l2p(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for volume L2P."""
    k = _tk.taylor_l2p_volume_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_l2p_contig(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for transposed unit-stride L2P."""
    k = _ck.taylor_l2p_contig_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_p2m_contig(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for transposed unit-stride P2M."""
    k = _ck.taylor_p2m_contig_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_scatter_pot_ow(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for overwrite box-potential scatter."""
    k = _ck.taylor_scatter_box_pot_ow_cpu_kernel.specialize(T_val_c=dt, T_out_c=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_sparse_apply(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for unit-stride sparse block apply."""
    k = _ck.taylor_sparse_apply_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).simd(k.r).with_host_isa()


def _spec_t2e_bessel_radial(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for radial Bessel T2E."""
    k = _tk.taylor_t2e_bessel_radial_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.b).simd(k.c).with_host_isa()


def _spec_e2t_bessel_radial(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for radial Bessel E2T."""
    k = _tk.taylor_e2t_bessel_radial_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).simd(k.mu).with_host_isa()


def _spec_t2e_radial(dt: np.dtype[Any], biharmonic: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for Horner radial T2E."""
    base_k = (
        _tk.taylor_t2e_biharmonic_radial_horner_kernel
        if biharmonic
        else _tk.taylor_t2e_radial_horner_kernel
    )
    k = base_k.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: (
        s.assume(k.n_ch_p <= 64)
        .contract(
            k.acc, lambda b, j, r, c, g: (g, c), registers=False, memory="private"
        )
        .parallel(k.b)
        .with_host_isa()
    )


def _spec_t2e_radial_fast(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for branch-free Horner radial T2E."""
    k = _ck.taylor_t2e_radial_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).simd(k.c1).with_host_isa()


def _spec_t2e_azimuthal_tiled(dt: np.dtype[Any], tile_b: int = 8) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for box-tiled azimuthal T2E."""
    k = _ck.taylor_t2e_azimuthal_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b)
    )
    return k, lambda s: (
        s.assume(k.n_ch_ev_c <= 64)
        .assume(k.n_ch_od_c <= 64)
        .contract(
            k.c_ev_t,
            lambda g, j, ce, bi: (ce, bi),
            registers=False,
            memory="private",
        )
        .contract(
            k.c_od_t,
            lambda g, j, co, bi: (co, bi),
            registers=False,
            memory="private",
        )
        .parallel(k.g)
        .simd(k.bi)
        .simd(k.bi2)
        .with_host_isa()
    )


def _spec_e2t_azimuthal_tiled(dt: np.dtype[Any], tile_b: int = 8) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for box-tiled adjoint azimuthal E2T."""
    k = _ck.taylor_e2t_azimuthal_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b), max_m=32
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_t2e_azimuthal(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for azimuthal T2E dot-product."""
    k = _ck.taylor_t2e_azimuthal_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_t2e_azimuthal_ring(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for ring-contiguous azimuthal T2E."""
    k = _ck.taylor_t2e_azimuthal_ring_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_e2e_sep(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for separable E2E shift."""
    k = _ck.taylor_e2e_sep_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_precomp(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for precomputed-shift E2E."""
    k = _ck.taylor_e2e_precomp_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_precomp_fp16() -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for FP16-storage precomputed E2E."""
    k = _ck.taylor_e2e_precomp_fp16_csr_cpu_kernel
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_bih_precomp(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for Biharmonic precomputed E2E."""
    k = _ck.taylor_e2e_biharmonic_precomp_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_sep_fp16() -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for FP16-storage separable E2E."""
    k = _ck.taylor_e2e_sep_fp16_csr_cpu_kernel
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_bih_sep(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for Biharmonic separable E2E."""
    k = _ck.taylor_e2e_biharmonic_sep_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_bih_monopole(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for Biharmonic monopole term."""
    k = _tk.taylor_biharmonic_monopole_csr_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt
    )
    return k, lambda s: s.parallel(k.t).with_host_isa()


def _spec_e2e_merge(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for CGR99 parent-slab merge."""
    k = _ck.taylor_e2e_merge_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.sl).simd(k.mu).with_host_isa()


def _spec_e2e_split_z(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for CGR99 z-slab split."""
    k = _tk.taylor_e2e_split_z_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2e_split_y(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for CGR99 y-slab split."""
    k = _tk.taylor_e2e_split_y_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_e2t_azimuthal(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for adjoint azimuthal E2T."""
    k = _ck.taylor_e2t_azimuthal_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).simd(k.m).with_host_isa()


def _spec_e2t_azimuthal_ring(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for ring-contiguous azimuthal E2T."""
    k = _ck.taylor_e2t_azimuthal_ring_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_e2t_radial(dt: np.dtype[Any], biharmonic: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for Horner radial E2T."""
    base_k = (
        _tk.taylor_e2t_biharmonic_radial_horner_kernel
        if biharmonic
        else _tk.taylor_e2t_radial_horner_kernel
    )
    k = base_k.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: (
        s.assume(k.n_m <= 32)
        .contract(k.lp, lambda b, j, r, mi: mi, registers=False, memory="private")
        .parallel(k.b)
        .with_host_isa()
    )


def _spec_e2t_radial_fast(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for branch-free radial E2T."""
    k = _ck.taylor_e2t_radial_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.b).simd(k.mi).with_host_isa()


def _spec_dense_matvec(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for dense real matvec."""
    k = _tk.taylor_dense_matvec_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_dense_matvec_complex(
    dt: np.dtype[Any], accumulate: bool
) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for dense split-complex matvec."""
    k = _ck.taylor_dense_matvec_complex_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).simd(k.r).with_host_isa()


def _spec_svd_m2l(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for real 32-quadrant SVD M2L."""
    k = _ck.taylor_svd_m2l_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.t).simd(k.ro).with_host_isa()


def _spec_svd_m2l_complex(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for complex 32-quadrant SVD M2L."""
    k = _ck.taylor_svd_m2l_complex_csr_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt
    )
    return k, lambda s: s.parallel(k.t).simd(k.ro).with_host_isa()


def _spec_list34(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for adaptive List-3/List-4 CSR."""
    acc = bool(accumulate)
    k = _tk.taylor_list34_csr_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=acc
    )
    return k, lambda s: s.parallel(k.t).simd(k.r if acc else k.r[1]).with_host_isa()


def _spec_gather_weights(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for box source-weight gather."""
    k = _tk.taylor_gather_box_weights_kernel.specialize(T_val=dt, T_out=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_scatter_pot(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for accumulating box-potential scatter."""
    k = _tk.taylor_scatter_box_pot_kernel.specialize(T_val=dt, T_out=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_bessel_wigner_axpy(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for SO(3) Bessel Wigner AXPY."""
    k = _ck.taylor_bessel_wigner_axpy_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).simd(k.r).with_host_isa()


def _spec_bessel_m2e_radial_tiled(
    dt: np.dtype[Any], tile_b: int = 8
) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for tiled Bessel radial M2E."""
    k = _ck.taylor_bessel_m2e_radial_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b)
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_bessel_m2e_azimuthal_tiled(
    dt: np.dtype[Any], tile_b: int = 8
) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for tiled Bessel azimuthal M2E."""
    k = _ck.taylor_bessel_m2e_azimuthal_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b)
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_bessel_e2l_azimuthal_tiled(
    dt: np.dtype[Any], tile_b: int = 8
) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for tiled Bessel azimuthal E2L."""
    k = _ck.taylor_bessel_e2l_azimuthal_tiled_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_b=int(tile_b)
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_bessel_e2l_radial_tiled(
    dt: np.dtype[Any], accumulate: bool, tile_b: int = 8
) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for tiled Bessel radial E2L."""
    k = _ck.taylor_bessel_e2l_radial_tiled_cpu_kernel.specialize(
        T_val_c=dt,
        T_mat_c=dt,
        T_out_c=dt,
        tile_b=int(tile_b),
        accumulate=bool(accumulate),
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_rsr_cyclic_m2m(dt: np.dtype[Any], tile_p: int = 8) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for fused cyclic RSR M2M."""
    k = _ck.taylor_rsr_cyclic_m2m_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_p=int(tile_p)
    )
    return k, lambda s: s.parallel(k.g).with_host_isa()


def _spec_rsr_cyclic_l2l(dt: np.dtype[Any], tile_p: int = 8) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for fused cyclic RSR L2L."""
    k = _ck.taylor_rsr_cyclic_l2l_cpu_kernel.specialize(
        T_val_c=dt, T_mat_c=dt, T_out_c=dt, tile_p=int(tile_p)
    )
    return k, lambda s: s.parallel(k.g).with_host_isa()


def _sched_from_spec(spec: tuple[Any, Any]) -> Schedule:
    """Build a Native-C :class:`loopty.Schedule` from a ``(kernel, fn)`` spec."""
    k, fn = spec
    return fn(Schedule(k, target="c"))


def _sched_ftz(spec: tuple[Any, Any], dt: np.dtype[Any]) -> Schedule:
    """Build a Native-C schedule with scoped FP32 FTZ enabled."""
    return _with_ftz_if_f32(_sched_from_spec(spec), dt)


def _compile_from_spec(spec: tuple[Any, Any]) -> NativeCKernel:
    """Compile a single spec via :func:`compile_native_c_kernel`."""
    k, fn = spec
    return compile_native_c_kernel(k, fn)


def all_taylor_native_c_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return every Native-C ``Schedule`` used by :mod:`taylor_m2l` for ISL gates."""
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        all_helmholtz_prop_native_c_schedules,
    )

    dt = np.dtype(dtype)
    prop_scheds = tuple(s for _, s in all_helmholtz_prop_native_c_schedules(dt))
    specs = (
        _spec_p2m(dt), _spec_octant_wh_fwd(dt), _spec_m2m_wh(dt, False),
        _spec_m2m_wh(dt, True), _spec_l2l_wh(dt), _spec_octant_wh_bwd(dt),
        _spec_l2p(dt, False), _spec_l2p(dt, True), _spec_l2p_contig(dt, False),
        _spec_l2p_contig(dt, True), _spec_p2m_contig(dt), _spec_scatter_pot_ow(dt),
        _spec_sparse_apply(dt, False), _spec_sparse_apply(dt, True),
        _spec_t2e_radial(dt, False), _spec_t2e_radial(dt, True),
        _spec_t2e_radial_fast(dt), _spec_t2e_bessel_radial(dt),
        _spec_t2e_azimuthal(dt), _spec_t2e_azimuthal_ring(dt),
        _spec_t2e_azimuthal_tiled(dt, 8), _spec_e2e_sep(dt), _spec_e2e_sep_fp16(),
        _spec_e2e_bih_sep(dt), _spec_e2e_precomp(dt), _spec_e2e_precomp_fp16(),
        _spec_e2e_bih_precomp(dt), _spec_bih_monopole(dt), _spec_e2e_merge(dt),
        _spec_e2e_split_z(dt), _spec_e2e_split_y(dt), _spec_e2t_azimuthal(dt),
        _spec_e2t_azimuthal_ring(dt), _spec_e2t_azimuthal_tiled(dt, 8),
        _spec_e2t_radial(dt, False), _spec_e2t_radial(dt, True),
        _spec_e2t_radial_fast(dt), _spec_e2t_bessel_radial(dt, False),
        _spec_e2t_bessel_radial(dt, True), _spec_dense_matvec(dt, False),
        _spec_dense_matvec(dt, True), _spec_dense_matvec_complex(dt, False),
        _spec_dense_matvec_complex(dt, True), _spec_svd_m2l(dt),
        _spec_svd_m2l_complex(dt), _spec_list34(dt, False), _spec_list34(dt, True),
        _spec_gather_weights(dt), _spec_scatter_pot(dt),
    )
    tail_specs = (
        _spec_bessel_wigner_axpy(dt, False), _spec_bessel_wigner_axpy(dt, True),
        _spec_bessel_m2e_radial_tiled(dt, 8),
        _spec_bessel_m2e_azimuthal_tiled(dt, 8),
        _spec_bessel_e2l_azimuthal_tiled(dt, 8),
        _spec_bessel_e2l_radial_tiled(dt, False, 8),
        _spec_bessel_e2l_radial_tiled(dt, True, 8),
        _spec_rsr_cyclic_m2m(dt, 8), _spec_rsr_cyclic_m2m(dt, 1),
        _spec_rsr_cyclic_l2l(dt, 8), _spec_rsr_cyclic_l2l(dt, 1),
    )
    return (
        *(_sched_from_spec(sp) for sp in specs),
        *prop_scheds,
        *(_sched_from_spec(sp) for sp in tail_specs),
    )


# {{{ 5 Single-cc StageBundles (58 fp64 / 60 fp32 stages -> 5 cc calls/dtype)


@lru_cache(maxsize=8)
def _hierarchy_bundle(dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile P2M/M2M/L2L/L2P/List34 hierarchy stages in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    stages = {
        "p2m": _sched_from_spec(_spec_p2m(dt)),
        "p2m_contig": _sched_from_spec(_spec_p2m_contig(dt)),
        "l2p_False": _sched_from_spec(_spec_l2p(dt, False)),
        "l2p_True": _sched_from_spec(_spec_l2p(dt, True)),
        "l2p_contig_False": _sched_from_spec(_spec_l2p_contig(dt, False)),
        "l2p_contig_True": _sched_from_spec(_spec_l2p_contig(dt, True)),
        "gather_weights": _sched_from_spec(_spec_gather_weights(dt)),
        "scatter_pot": _sched_from_spec(_spec_scatter_pot(dt)),
        "scatter_pot_ow": _sched_from_spec(_spec_scatter_pot_ow(dt)),
        "octant_wh_fwd": _sched_from_spec(_spec_octant_wh_fwd(dt)),
        "m2m_wh_False": _sched_from_spec(_spec_m2m_wh(dt, False)),
        "m2m_wh_True": _sched_from_spec(_spec_m2m_wh(dt, True)),
        "l2l_wh": _sched_from_spec(_spec_l2l_wh(dt)),
        "octant_wh_bwd": _sched_from_spec(_spec_octant_wh_bwd(dt)),
        "list34_False": _sched_ftz(_spec_list34(dt, False), dt),
        "list34_True": _sched_ftz(_spec_list34(dt, True), dt),
    }
    return _compile_stage_bundle(f"taylor_hierarchy_{dt.name}", stages)


@lru_cache(maxsize=8)
def _monomial_m2l_bundle(dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile all monomial-exp M2L stages for one dtype in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    stages = {
        "sparse_apply_False": _sched_ftz(_spec_sparse_apply(dt, False), dt),
        "sparse_apply_True": _sched_ftz(_spec_sparse_apply(dt, True), dt),
        "t2e_radial_False": _sched_ftz(_spec_t2e_radial(dt, False), dt),
        "t2e_radial_True": _sched_ftz(_spec_t2e_radial(dt, True), dt),
        "t2e_radial_fast": _sched_ftz(_spec_t2e_radial_fast(dt), dt),
        "t2e_azimuthal": _sched_ftz(_spec_t2e_azimuthal(dt), dt),
        "t2e_azimuthal_ring": _sched_ftz(_spec_t2e_azimuthal_ring(dt), dt),
        "t2e_azimuthal_tiled_8": _sched_ftz(_spec_t2e_azimuthal_tiled(dt, 8), dt),
        "e2e_sep": _sched_ftz(_spec_e2e_sep(dt), dt),
        "e2e_precomp": _sched_ftz(_spec_e2e_precomp(dt), dt),
        "e2e_bih_sep": _sched_ftz(_spec_e2e_bih_sep(dt), dt),
        "e2e_bih_precomp": _sched_ftz(_spec_e2e_bih_precomp(dt), dt),
        "bih_monopole": _sched_ftz(_spec_bih_monopole(dt), dt),
        "e2e_merge": _sched_ftz(_spec_e2e_merge(dt), dt),
        "e2e_split_z": _sched_ftz(_spec_e2e_split_z(dt), dt),
        "e2e_split_y": _sched_ftz(_spec_e2e_split_y(dt), dt),
        "e2t_azimuthal": _sched_ftz(_spec_e2t_azimuthal(dt), dt),
        "e2t_azimuthal_ring": _sched_ftz(_spec_e2t_azimuthal_ring(dt), dt),
        "e2t_azimuthal_tiled_8": _sched_ftz(_spec_e2t_azimuthal_tiled(dt, 8), dt),
        "e2t_radial_False": _sched_ftz(_spec_e2t_radial(dt, False), dt),
        "e2t_radial_True": _sched_ftz(_spec_e2t_radial(dt, True), dt),
        "e2t_radial_fast": _sched_ftz(_spec_e2t_radial_fast(dt), dt),
    }
    if dt == np.dtype(np.float32):
        stages["e2e_precomp_fp16"] = _sched_ftz(_spec_e2e_precomp_fp16(), dt)
        stages["e2e_sep_fp16"] = _sched_ftz(_spec_e2e_sep_fp16(), dt)
    return _compile_stage_bundle(f"taylor_monomial_m2l_{dt.name}", stages)


@lru_cache(maxsize=8)
def _bessel_m2l_bundle(dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile all SO(3) Bessel M2L stages for one dtype in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    stages = {
        "t2e_bessel_radial": _sched_ftz(_spec_t2e_bessel_radial(dt), dt),
        "e2t_bessel_radial_False": _sched_ftz(
            _spec_e2t_bessel_radial(dt, False), dt
        ),
        "e2t_bessel_radial_True": _sched_ftz(_spec_e2t_bessel_radial(dt, True), dt),
        "bessel_wigner_False": _sched_ftz(_spec_bessel_wigner_axpy(dt, False), dt),
        "bessel_wigner_True": _sched_ftz(_spec_bessel_wigner_axpy(dt, True), dt),
        "bessel_m2e_rad_t8": _sched_ftz(_spec_bessel_m2e_radial_tiled(dt, 8), dt),
        "bessel_m2e_az_t8": _sched_ftz(_spec_bessel_m2e_azimuthal_tiled(dt, 8), dt),
        "bessel_e2l_az_t8": _sched_ftz(_spec_bessel_e2l_azimuthal_tiled(dt, 8), dt),
        "bessel_e2l_rad_t8_False": _sched_ftz(
            _spec_bessel_e2l_radial_tiled(dt, False, 8), dt
        ),
        "bessel_e2l_rad_t8_True": _sched_ftz(
            _spec_bessel_e2l_radial_tiled(dt, True, 8), dt
        ),
    }
    return _compile_stage_bundle(f"taylor_bessel_m2l_{dt.name}", stages)


@lru_cache(maxsize=8)
def _rsr_bundle(dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile fused cyclic RSR M2M & L2L (bulk 8 & tail 1) in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    stages = {
        "rsr_m2m_8": _sched_ftz(_spec_rsr_cyclic_m2m(dt, 8), dt),
        "rsr_m2m_1": _sched_ftz(_spec_rsr_cyclic_m2m(dt, 1), dt),
        "rsr_l2l_8": _sched_ftz(_spec_rsr_cyclic_l2l(dt, 8), dt),
        "rsr_l2l_1": _sched_ftz(_spec_rsr_cyclic_l2l(dt, 1), dt),
    }
    return _compile_stage_bundle(f"taylor_rsr_{dt.name}", stages)


@lru_cache(maxsize=8)
def _svd_m2l_bundle(dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile real & complex SVD M2L stages for one dtype in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    stages = {
        "dense_matvec_False": _sched_ftz(_spec_dense_matvec(dt, False), dt),
        "dense_matvec_True": _sched_ftz(_spec_dense_matvec(dt, True), dt),
        "dense_matvec_c_False": _sched_ftz(
            _spec_dense_matvec_complex(dt, False), dt
        ),
        "dense_matvec_c_True": _sched_ftz(_spec_dense_matvec_complex(dt, True), dt),
        "svd_m2l": _sched_ftz(_spec_svd_m2l(dt), dt),
        "svd_m2l_complex": _sched_ftz(_spec_svd_m2l_complex(dt), dt),
    }
    return _compile_stage_bundle(f"taylor_svd_m2l_{dt.name}", stages)


_ALL_BUNDLES = (
    _hierarchy_bundle,
    _monomial_m2l_bundle,
    _bessel_m2l_bundle,
    _rsr_bundle,
    _svd_m2l_bundle,
)


def _attach_cache_clear(fn: Any, bundle_fn: Callable[..., Any]) -> Any:
    """Attach ``cache_clear()`` clearing *bundle_fn* and Loopty's memory cache."""

    def _clear() -> None:
        bundle_fn.cache_clear()
        clear_c_cache_memory()

    fn.cache_clear = _clear
    return fn


# }}}


# {{{ Back-compatible kernel handle accessors (backed by StageBundles)


def _p2m_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled volume P2M kernel handle."""
    return _hierarchy_bundle(dt_str)["p2m"]


def _octant_wh_fwd_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled forward orthant Walsh-Hadamard kernel handle."""
    return _hierarchy_bundle(dt_str)["octant_wh_fwd"]


def _m2m_wh_knl(dt_str: str, accumulate: bool) -> _StageKernelHandle:
    """Return bundled Walsh-Hadamard M2M kernel handle."""
    return _hierarchy_bundle(dt_str)[f"m2m_wh_{bool(accumulate)}"]


def _l2l_wh_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled Walsh-Hadamard L2L kernel handle."""
    return _hierarchy_bundle(dt_str)["l2l_wh"]


def _octant_wh_bwd_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled backward orthant Walsh-Hadamard kernel handle."""
    return _hierarchy_bundle(dt_str)["octant_wh_bwd"]


def _l2p_knl(dt_str: str, accumulate: bool) -> _StageKernelHandle:
    """Return bundled volume L2P kernel handle."""
    return _hierarchy_bundle(dt_str)[f"l2p_{bool(accumulate)}"]


def _l2p_contig_knl(dt_str: str, accumulate: bool) -> _StageKernelHandle:
    """Return bundled transposed unit-stride L2P kernel handle."""
    return _hierarchy_bundle(dt_str)[f"l2p_contig_{bool(accumulate)}"]


def _p2m_contig_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled transposed unit-stride P2M kernel handle."""
    return _hierarchy_bundle(dt_str)["p2m_contig"]


def _scatter_pot_ow_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled overwrite box-potential scatter kernel handle."""
    return _hierarchy_bundle(dt_str)["scatter_pot_ow"]


def _list34_knl(dt_str: str, accumulate: bool) -> _StageKernelHandle:
    """Return bundled adaptive List-3/List-4 CSR kernel handle."""
    return _hierarchy_bundle(dt_str)[f"list34_{bool(accumulate)}"]


def _gather_weights_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled box source-weight gather kernel handle."""
    return _hierarchy_bundle(dt_str)["gather_weights"]


def _scatter_pot_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled accumulating box-potential scatter kernel handle."""
    return _hierarchy_bundle(dt_str)["scatter_pot"]


def _sparse_apply_knl(dt_str: str, accumulate: bool) -> _StageKernelHandle:
    """Return bundled unit-stride sparse block apply kernel handle."""
    return _monomial_m2l_bundle(dt_str)[f"sparse_apply_{bool(accumulate)}"]


_attach_cache_clear(_sparse_apply_knl, _monomial_m2l_bundle)


def _t2e_radial_knl(dt_str: str, biharmonic: bool) -> _StageKernelHandle:
    """Return bundled Horner radial T2E kernel handle."""
    return _monomial_m2l_bundle(dt_str)[f"t2e_radial_{bool(biharmonic)}"]


def _t2e_radial_fast_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled branch-free Horner radial T2E kernel handle."""
    return _monomial_m2l_bundle(dt_str)["t2e_radial_fast"]


def _t2e_azimuthal_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled azimuthal T2E dot-product kernel handle."""
    return _monomial_m2l_bundle(dt_str)["t2e_azimuthal"]


@lru_cache(maxsize=8)
def _t2e_azimuthal_tiled_custom(dt_str: str, tile_b: int) -> NativeCKernel:
    """Compile non-default ``tile_b`` azimuthal T2E kernel."""
    return _compile_from_spec(_spec_t2e_azimuthal_tiled(np.dtype(dt_str), tile_b))


def _t2e_azimuthal_tiled_knl(dt_str: str, tile_b: int = 8) -> Any:
    """Return bundled (``tile_b=8``) or custom tiled azimuthal T2E kernel."""
    if int(tile_b) == 8:
        return _monomial_m2l_bundle(dt_str)["t2e_azimuthal_tiled_8"]
    return _t2e_azimuthal_tiled_custom(dt_str, int(tile_b))


@lru_cache(maxsize=8)
def _e2t_azimuthal_tiled_custom(dt_str: str, tile_b: int) -> NativeCKernel:
    """Compile non-default ``tile_b`` azimuthal E2T kernel."""
    return _compile_from_spec(_spec_e2t_azimuthal_tiled(np.dtype(dt_str), tile_b))


def _e2t_azimuthal_tiled_knl(dt_str: str, tile_b: int = 8) -> Any:
    """Return bundled (``tile_b=8``) or custom tiled azimuthal E2T kernel."""
    if int(tile_b) == 8:
        return _monomial_m2l_bundle(dt_str)["e2t_azimuthal_tiled_8"]
    return _e2t_azimuthal_tiled_custom(dt_str, int(tile_b))


def _e2e_sep_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled separable E2E kernel handle."""
    return _monomial_m2l_bundle(dt_str)["e2e_sep"]


def _e2e_precomp_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled precomputed-shift E2E kernel handle."""
    return _monomial_m2l_bundle(dt_str)["e2e_precomp"]


def _e2e_bih_precomp_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled Biharmonic precomputed E2E kernel handle."""
    return _monomial_m2l_bundle(dt_str)["e2e_bih_precomp"]


def _e2e_bih_sep_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled Biharmonic separable E2E kernel handle."""
    return _monomial_m2l_bundle(dt_str)["e2e_bih_sep"]


def _bih_monopole_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled Biharmonic monopole kernel handle."""
    return _monomial_m2l_bundle(dt_str)["bih_monopole"]


def _e2e_merge_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled CGR99 parent-slab merge kernel handle."""
    return _monomial_m2l_bundle(dt_str)["e2e_merge"]


def _e2e_split_z_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled CGR99 z-slab split kernel handle."""
    return _monomial_m2l_bundle(dt_str)["e2e_split_z"]


def _e2e_split_y_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled CGR99 y-slab split kernel handle."""
    return _monomial_m2l_bundle(dt_str)["e2e_split_y"]


def _e2t_azimuthal_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled adjoint azimuthal E2T kernel handle."""
    return _monomial_m2l_bundle(dt_str)["e2t_azimuthal"]


def _e2t_radial_knl(dt_str: str, biharmonic: bool) -> _StageKernelHandle:
    """Return bundled Horner radial E2T kernel handle."""
    return _monomial_m2l_bundle(dt_str)[f"e2t_radial_{bool(biharmonic)}"]


def _e2t_radial_fast_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled branch-free radial E2T kernel handle."""
    return _monomial_m2l_bundle(dt_str)["e2t_radial_fast"]


def _t2e_bessel_radial_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled radial Bessel T2E kernel handle."""
    return _bessel_m2l_bundle(dt_str)["t2e_bessel_radial"]


def _e2t_bessel_radial_knl(dt_str: str, accumulate: bool) -> _StageKernelHandle:
    """Return bundled radial Bessel E2T kernel handle."""
    return _bessel_m2l_bundle(dt_str)[f"e2t_bessel_radial_{bool(accumulate)}"]


def _bessel_wigner_axpy_knl(dt_str: str, accumulate: bool) -> _StageKernelHandle:
    """Return bundled Bessel Wigner AXPY kernel handle."""
    return _bessel_m2l_bundle(dt_str)[f"bessel_wigner_{bool(accumulate)}"]


@lru_cache(maxsize=8)
def _bessel_tiled_custom(
    kind: str, dt_str: str, tile_b: int, accumulate: bool = False
) -> NativeCKernel:
    """Compile non-default ``tile_b`` Bessel tiled kernel."""
    dt = np.dtype(dt_str)
    if kind == "m2e_rad":
        return _compile_from_spec(_spec_bessel_m2e_radial_tiled(dt, tile_b))
    if kind == "m2e_az":
        return _compile_from_spec(_spec_bessel_m2e_azimuthal_tiled(dt, tile_b))
    if kind == "e2l_az":
        return _compile_from_spec(_spec_bessel_e2l_azimuthal_tiled(dt, tile_b))
    return _compile_from_spec(_spec_bessel_e2l_radial_tiled(dt, accumulate, tile_b))


def _bessel_m2e_rad_tiled_knl(dt_str: str, tile_b: int = 8) -> Any:
    """Return bundled (``tile_b=8``) or custom tiled Bessel radial M2E."""
    if int(tile_b) == 8:
        return _bessel_m2l_bundle(dt_str)["bessel_m2e_rad_t8"]
    return _bessel_tiled_custom("m2e_rad", dt_str, int(tile_b))


def _bessel_m2e_az_tiled_knl(dt_str: str, tile_b: int = 8) -> Any:
    """Return bundled (``tile_b=8``) or custom tiled Bessel azimuthal M2E."""
    if int(tile_b) == 8:
        return _bessel_m2l_bundle(dt_str)["bessel_m2e_az_t8"]
    return _bessel_tiled_custom("m2e_az", dt_str, int(tile_b))


def _bessel_e2l_az_tiled_knl(dt_str: str, tile_b: int = 8) -> Any:
    """Return bundled (``tile_b=8``) or custom tiled Bessel azimuthal E2L."""
    if int(tile_b) == 8:
        return _bessel_m2l_bundle(dt_str)["bessel_e2l_az_t8"]
    return _bessel_tiled_custom("e2l_az", dt_str, int(tile_b))


def _bessel_e2l_rad_tiled_knl(
    dt_str: str, accumulate: bool, tile_b: int = 8
) -> Any:
    """Return bundled (``tile_b=8``) or custom tiled Bessel radial E2L."""
    if int(tile_b) == 8:
        return _bessel_m2l_bundle(dt_str)[f"bessel_e2l_rad_t8_{bool(accumulate)}"]
    return _bessel_tiled_custom("e2l_rad", dt_str, int(tile_b), bool(accumulate))


@lru_cache(maxsize=8)
def _rsr_custom(kind: str, dt_str: str, tile_p: int) -> NativeCKernel:
    """Compile non-default ``tile_p`` RSR kernel."""
    dt = np.dtype(dt_str)
    spec = (
        _spec_rsr_cyclic_m2m(dt, tile_p)
        if kind == "m2m"
        else _spec_rsr_cyclic_l2l(dt, tile_p)
    )
    return _compile_from_spec(spec)


def _rsr_cyclic_m2m_knl(dt_str: str, tile_p: int = 8) -> Any:
    """Return bundled (``tile_p in (1, 8)``) or custom RSR M2M kernel."""
    tp = int(tile_p)
    if tp in (1, 8):
        return _rsr_bundle(dt_str)[f"rsr_m2m_{tp}"]
    return _rsr_custom("m2m", dt_str, tp)


def _rsr_cyclic_l2l_knl(dt_str: str, tile_p: int = 8) -> Any:
    """Return bundled (``tile_p in (1, 8)``) or custom RSR L2L kernel."""
    tp = int(tile_p)
    if tp in (1, 8):
        return _rsr_bundle(dt_str)[f"rsr_l2l_{tp}"]
    return _rsr_custom("l2l", dt_str, tp)


def _dense_matvec_knl(dt_str: str, accumulate: bool) -> _StageKernelHandle:
    """Return bundled dense real matvec kernel handle."""
    return _svd_m2l_bundle(dt_str)[f"dense_matvec_{bool(accumulate)}"]


def _dense_matvec_complex_knl(dt_str: str, accumulate: bool) -> _StageKernelHandle:
    """Return bundled dense split-complex matvec kernel handle."""
    return _svd_m2l_bundle(dt_str)[f"dense_matvec_c_{bool(accumulate)}"]


def _svd_m2l_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled real 32-quadrant SVD M2L kernel handle."""
    return _svd_m2l_bundle(dt_str)["svd_m2l"]


def _svd_m2l_complex_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled complex 32-quadrant SVD M2L kernel handle."""
    return _svd_m2l_bundle(dt_str)["svd_m2l_complex"]


def _t2e_azimuthal_ring_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled ring-contiguous azimuthal T2E kernel handle."""
    return _monomial_m2l_bundle(dt_str)["t2e_azimuthal_ring"]


def _e2t_azimuthal_ring_knl(dt_str: str) -> _StageKernelHandle:
    """Return bundled ring-contiguous adjoint azimuthal E2T kernel handle."""
    return _monomial_m2l_bundle(dt_str)["e2t_azimuthal_ring"]


def _e2e_precomp_fp16_knl() -> _StageKernelHandle:
    """Return bundled FP16-storage precomputed E2E kernel handle."""
    return _monomial_m2l_bundle(np.dtype(np.float32).str)["e2e_precomp_fp16"]


def _e2e_sep_fp16_knl() -> _StageKernelHandle:
    """Return bundled FP16-storage separable E2E kernel handle."""
    return _monomial_m2l_bundle(np.dtype(np.float32).str)["e2e_sep_fp16"]


def clear_taylor_native_c_cache() -> None:
    """Clear all cached compiled Native-C schedules and operator caches in
    :mod:`taylor_m2l`.
    """
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        clear_helmholtz_prop_caches,
    )

    for obj in list(globals().values()):
        if type(obj).__name__ == "_lru_cache_wrapper":
            obj.cache_clear()
    clear_c_cache_memory()
    clear_helmholtz_prop_caches()
    for mod_name in (
        "volumential.fmm.taylor_m2l.recurrence_basis",
        "volumential.fmm.taylor_m2l.rsr_m2m",
        "volumential.fmm.taylor_m2l.legendre_basis",
        "volumential.fmm.taylor_m2l.operators",
        "volumential.fmm.pde_recurrence.compiled_kernels",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for obj in list(vars(mod).values()):
            if type(obj).__name__ == "_lru_cache_wrapper":
                obj.cache_clear()


# }}}
