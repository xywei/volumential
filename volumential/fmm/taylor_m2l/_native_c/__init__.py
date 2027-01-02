# SPDX-License-Identifier: MIT
# ruff: noqa: F401
"""Loopty Native-C AVX-512 OpenMP CPU backend for Wave-11 :mod:`taylor_m2l`."""

from __future__ import annotations

from typing import Any

from volumential.fmm.taylor_m2l._native_c import (
    _bundles,
    _executors,
    _kernels,
    _mirrors,
)
from volumential.fmm.taylor_m2l._native_c._bundles import (
    all_taylor_native_c_schedules,
    clear_taylor_native_c_cache,
)
from volumential.fmm.taylor_m2l._native_c._executors import (
    run_taylor_l2l_native_c,
    run_taylor_l2p_native_c,
    run_taylor_level_bessel_exp_m2l_native_c,
    run_taylor_level_monomial_exp_m2l_native_c,
    run_taylor_level_svd_m2l_native_c,
    run_taylor_list3_level_native_c,
    run_taylor_list4_native_c,
    run_taylor_m2m_native_c,
    run_taylor_p2m_native_c,
    run_taylor_rsr_l2l_native_c,
    run_taylor_rsr_m2m_native_c,
)
from volumential.fmm.taylor_m2l._native_c._kernels import (
    taylor_bessel_e2l_azimuthal_tiled_cpu_kernel,
    taylor_bessel_e2l_radial_tiled_cpu_kernel,
    taylor_bessel_m2e_azimuthal_tiled_cpu_kernel,
    taylor_bessel_m2e_radial_tiled_cpu_kernel,
    taylor_bessel_wigner_axpy_cpu_kernel,
    taylor_dense_matvec_complex_cpu_kernel,
    taylor_e2e_biharmonic_precomp_csr_cpu_kernel,
    taylor_e2e_biharmonic_sep_csr_cpu_kernel,
    taylor_e2e_merge_cpu_kernel,
    taylor_e2e_precomp_csr_cpu_kernel,
    taylor_e2e_precomp_fp16_csr_cpu_kernel,
    taylor_e2e_sep_csr_cpu_kernel,
    taylor_e2e_sep_fp16_csr_cpu_kernel,
    taylor_e2t_azimuthal_ring_cpu_kernel,
    taylor_e2t_azimuthal_tiled_cpu_kernel,
    taylor_e2t_radial_cpu_kernel,
    taylor_rsr_cyclic_l2l_cpu_kernel,
    taylor_rsr_cyclic_m2m_cpu_kernel,
    taylor_sparse_apply_cpu_kernel,
    taylor_svd_m2l_complex_csr_cpu_kernel,
    taylor_svd_m2l_csr_cpu_kernel,
    taylor_t2e_azimuthal_ring_cpu_kernel,
    taylor_t2e_azimuthal_tiled_cpu_kernel,
    taylor_t2e_radial_cpu_kernel,
)


_SUBS = (_bundles, _executors, _kernels, _mirrors)
__all__ = [
    k for k in sorted(globals())
    if not k.startswith("_") and k not in ("annotations", "Any")
]


def __getattr__(name: str) -> Any:
    """Resolve internal helper re-exports from package submodules."""
    for mod in _SUBS:
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
