# SPDX-License-Identifier: MIT
"""Propagating + evanescent Weyl ``monomial_exp`` M2L for 2D & 3D Helmholtz."""

from __future__ import annotations

import contextlib

from volumential.fmm.taylor_m2l._helmholtz_exp._executors import (
    HELMHOLTZ_MONOMIAL_EXP_MAX_KB,
    HelmholtzPropDeviceOps,
    HelmholtzPropQuadratureRule,
    all_helmholtz_prop_native_c_schedules,
    build_helmholtz_evanescent_radial_nodes,
    build_helmholtz_prop_quadrature,
    clear_helmholtz_prop_caches,
    helmholtz_prop_e2e_sep_csr_schedule,
    helmholtz_prop_e2t_azimuthal_rec_schedule,
    helmholtz_prop_e2t_radial_schedule,
    helmholtz_prop_t2e_azimuthal_rec_schedule,
    helmholtz_prop_t2e_radial_schedule,
    helmholtz_supports_monomial_exp,
    run_helmholtz_prop_m2l_native_c,
    run_helmholtz_prop_m2l_opencl,
    upload_helmholtz_prop_ops,
)
from volumential.fmm.taylor_m2l._helmholtz_exp._kernels import (
    helmholtz_prop_e2e_sep_csr_cpu_kernel,
    helmholtz_prop_e2e_sep_csr_kernel,
    helmholtz_prop_e2t_azimuthal_cpu_kernel,
    helmholtz_prop_e2t_azimuthal_rec_kernel,
    helmholtz_prop_e2t_radial_kernel,
    helmholtz_prop_t2e_azimuthal_cpu_kernel,
    helmholtz_prop_t2e_azimuthal_rec_kernel,
    helmholtz_prop_t2e_radial_kernel,
)


__all__ = [
    "HELMHOLTZ_MONOMIAL_EXP_MAX_KB", "HelmholtzPropDeviceOps",
    "HelmholtzPropQuadratureRule", "all_helmholtz_prop_native_c_schedules",
    "build_helmholtz_evanescent_radial_nodes", "build_helmholtz_prop_quadrature",
    "clear_helmholtz_prop_caches", "helmholtz_prop_e2e_sep_csr_cpu_kernel",
    "helmholtz_prop_e2e_sep_csr_kernel", "helmholtz_prop_e2e_sep_csr_schedule",
    "helmholtz_prop_e2t_azimuthal_cpu_kernel",
    "helmholtz_prop_e2t_azimuthal_rec_kernel",
    "helmholtz_prop_e2t_azimuthal_rec_schedule", "helmholtz_prop_e2t_radial_kernel",
    "helmholtz_prop_e2t_radial_schedule", "helmholtz_prop_t2e_azimuthal_cpu_kernel",
    "helmholtz_prop_t2e_azimuthal_rec_kernel",
    "helmholtz_prop_t2e_azimuthal_rec_schedule", "helmholtz_prop_t2e_radial_kernel",
    "helmholtz_prop_t2e_radial_schedule", "helmholtz_supports_monomial_exp",
    "run_helmholtz_prop_m2l_native_c", "run_helmholtz_prop_m2l_opencl",
    "upload_helmholtz_prop_ops",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
