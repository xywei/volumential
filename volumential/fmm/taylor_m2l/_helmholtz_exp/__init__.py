# SPDX-License-Identifier: MIT
"""Propagating + evanescent Weyl ``monomial_exp`` M2L for 2D & 3D Helmholtz.

Implements the exact Weyl plane-wave decomposition for low-to-moderate-frequency
Helmholtz kernels (:math:`k > 0`, :math:`k b \\in (0, 6]`):

- **3D Helmholtz** (:math:`G(\\mathbf{r}) = e^{i k r} / (4\\pi r)`, :math:`z > 0`):

  .. math::

      \\frac{e^{i\\kappa_b r}}{r}
      = \\frac{i\\kappa_b}{2\\pi}\\int_0^1\\!\\!\\int_0^{2\\pi}
        e^{i\\kappa_b \\mu z + i\\kappa_b\\sqrt{1-\\mu^2}(x\\cos\\phi+y\\sin\\phi)}
        \\,d\\phi\\,d\\mu
      + \\frac{1}{\\pi}\\operatorname{Re}\\int_0^\\infty\\!\\!\\int_0^\\pi
        e^{-\\lambda z + i\\sqrt{\\lambda^2+\\kappa_b^2}(x\\cos\\phi+y\\sin\\phi)}
        \\,d\\phi\\,d\\lambda.

  Neither integral has a branch-point singularity: the propagating integral in
  :math:`\\mu = \\cos\\theta \\in [0, 1]` is entire and integrated via smooth
  Gauss--Legendre quadrature, while the purely real evanescent integral reuses
  precomputed generalized Gaussian radial nodes :math:`(\\lambda_j, w_j)` with
  transverse wavenumber :math:`\\xi_j = \\sqrt{\\lambda_j^2 + \\kappa_b^2}`.

- **2D Helmholtz** (:math:`G(\\mathbf{r}) = \\tfrac{i}{4} H_0^{(1)}(k r)`,
  :math:`y > 0`):

  .. math::

      \\frac{i}{4} H_0^{(1)}(\\kappa_b r)
      = \\frac{i}{4\\pi}\\int_{-\\pi/2}^{\\pi/2}
        e^{i\\kappa_b (x\\sin\\theta + y\\cos\\theta)}\\,d\\theta
      + \\frac{1}{2\\pi}\\int_0^\\infty
        e^{-(\\kappa_b\\sinh u) y}\\cos\\big((\\kappa_b\\cosh u) x\\big)\\,du.

  The hyperbolic-sine substitution :math:`\\lambda = \\kappa_b\\sinh u` removes
  the :math:`\\lambda = 0` square-root singularity uniformly for arbitrarily
  small :math:`\\kappa_b \\to 0^+`.

Both the OpenCL (register-resident Reinsch Goertzel--Clenshaw) and Native-C
AVX-512 (unit-stride SIMD) backends are supported with zero dense azimuthal or
98-offset shift tables.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence as Sequence
from typing import TYPE_CHECKING, Any as Any

import numpy as np  # noqa: F401
from loopty import Rows as Rows, Schedule as Schedule

from volumential._runtime.native_c_backend import (
    HostScratchPool as HostScratchPool,
    NativeCKernel as NativeCKernel,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = None
        cla = None


from volumential.fmm.taylor_m2l._helmholtz_exp._device_ops import (
    HelmholtzPropDeviceOps,
    upload_helmholtz_prop_ops,
)
from volumential.fmm.taylor_m2l._helmholtz_exp._executors import (
    _h_arr as _h_arr,
    _HelmholtzPropHost as _HelmholtzPropHost,
    _mirror_helmholtz_prop_ops as _mirror_helmholtz_prop_ops,
    run_helmholtz_prop_m2l_native_c,
    run_helmholtz_prop_m2l_opencl,
)
from volumential.fmm.taylor_m2l._helmholtz_exp._kernels import (
    T_mat as T_mat,
    T_out as T_out,
    T_val as T_val,
    _n_boxes as _n_boxes,
    _n_ch_p as _n_ch_p,
    _n_cids as _n_cids,
    _n_exp as _n_exp,
    _n_jm as _n_jm,
    _n_lam as _n_lam,
    _n_m as _n_m,
    _n_p_even as _n_p_even,
    _n_p_odd as _n_p_odd,
    _n_rad as _n_rad,
    _n_rmax as _n_rmax,
    _n_src_boxes as _n_src_boxes,
    _n_tgt_boxes as _n_tgt_boxes,
    _pairs as _pairs,
    _ring_modes as _ring_modes,
    helmholtz_prop_e2e_sep_csr_cpu_kernel,
    helmholtz_prop_e2e_sep_csr_kernel,
    helmholtz_prop_e2t_azimuthal_cpu_kernel,
    helmholtz_prop_e2t_azimuthal_rec_kernel,
    helmholtz_prop_e2t_radial_kernel,
    helmholtz_prop_t2e_azimuthal_cpu_kernel,
    helmholtz_prop_t2e_azimuthal_rec_kernel,
    helmholtz_prop_t2e_radial_kernel,
)
from volumential.fmm.taylor_m2l._helmholtz_exp._quadrature import (
    HELMHOLTZ_MONOMIAL_EXP_MAX_KB as _HELMHOLTZ_MONOMIAL_EXP_MAX_KB,
    HelmholtzPropQuadratureRule,
    _build_helmholtz_prop_quadrature_cached,  # noqa: F401
    build_helmholtz_evanescent_radial_nodes,
    build_helmholtz_prop_quadrature,
    helmholtz_supports_monomial_exp,
)
from volumential.fmm.taylor_m2l._helmholtz_exp._schedules import (
    _build_prop_e2e_sep_c_sched as _build_prop_e2e_sep_c_sched,
    _build_prop_e2t_azimuthal_c_sched as _build_prop_e2t_azimuthal_c_sched,
    _build_prop_e2t_radial_c_sched as _build_prop_e2t_radial_c_sched,
    _build_prop_t2e_azimuthal_c_sched as _build_prop_t2e_azimuthal_c_sched,
    _build_prop_t2e_radial_c_sched as _build_prop_t2e_radial_c_sched,
    _prop_e2e_sep_knl as _prop_e2e_sep_knl,
    _prop_e2t_azimuthal_knl as _prop_e2t_azimuthal_knl,
    _prop_e2t_radial_knl as _prop_e2t_radial_knl,
    _prop_t2e_azimuthal_knl as _prop_t2e_azimuthal_knl,
    _prop_t2e_radial_knl as _prop_t2e_radial_knl,
    _sparse_acc_sched as _sparse_acc_sched,
    _sparse_ow_sched as _sparse_ow_sched,
    all_helmholtz_prop_native_c_schedules,
    clear_helmholtz_prop_caches,
    helmholtz_prop_e2e_sep_csr_schedule,
    helmholtz_prop_e2t_azimuthal_rec_schedule,
    helmholtz_prop_e2t_radial_schedule,
    helmholtz_prop_t2e_azimuthal_rec_schedule,
    helmholtz_prop_t2e_radial_schedule,
)


#: Maximum dimensionless box wavenumber :math:`k b` handled by symbolic
#: propagating + evanescent ``monomial_exp`` M2L before falling back to ``svd``.
HELMHOLTZ_MONOMIAL_EXP_MAX_KB: float = _HELMHOLTZ_MONOMIAL_EXP_MAX_KB


__all__ = [
    "HELMHOLTZ_MONOMIAL_EXP_MAX_KB",
    "HelmholtzPropDeviceOps",
    "HelmholtzPropQuadratureRule",
    "all_helmholtz_prop_native_c_schedules",
    "build_helmholtz_evanescent_radial_nodes",
    "build_helmholtz_prop_quadrature",
    "clear_helmholtz_prop_caches",
    "helmholtz_prop_e2e_sep_csr_cpu_kernel",
    "helmholtz_prop_e2e_sep_csr_kernel",
    "helmholtz_prop_e2e_sep_csr_schedule",
    "helmholtz_prop_e2t_azimuthal_cpu_kernel",
    "helmholtz_prop_e2t_azimuthal_rec_kernel",
    "helmholtz_prop_e2t_azimuthal_rec_schedule",
    "helmholtz_prop_e2t_radial_kernel",
    "helmholtz_prop_e2t_radial_schedule",
    "helmholtz_prop_t2e_azimuthal_cpu_kernel",
    "helmholtz_prop_t2e_azimuthal_rec_kernel",
    "helmholtz_prop_t2e_azimuthal_rec_schedule",
    "helmholtz_prop_t2e_radial_kernel",
    "helmholtz_prop_t2e_radial_schedule",
    "helmholtz_supports_monomial_exp",
    "run_helmholtz_prop_m2l_native_c",
    "run_helmholtz_prop_m2l_opencl",
    "upload_helmholtz_prop_ops",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
