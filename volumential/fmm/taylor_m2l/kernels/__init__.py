# SPDX-License-Identifier: MIT
# ruff: noqa: F401
"""Pure ``Real``-polymorphic Loopty kernels and schedules for Wave-11 Taylor M2L."""

from __future__ import annotations

import contextlib
from typing import Any

from volumential.fmm.taylor_m2l.kernels import (
    _common,
    _exp_kernels,
    _launch,
    _schedules,
    _svd_list34_kernels,
    _tree_kernels,
)
from volumential.fmm.taylor_m2l.kernels._common import _unpack_fp16_expr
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
from volumential.fmm.taylor_m2l.kernels._launch import (
    clear_compiled_cache,
    launch_1d,
    launch_2d,
)
from volumential.fmm.taylor_m2l.kernels._schedules import (
    taylor_biharmonic_monopole_csr_schedule,
    taylor_dense_matvec_complex_schedule,
    taylor_dense_matvec_schedule,
    taylor_e2e_biharmonic_sep_csr_schedule,
    taylor_e2e_merge_schedule,
    taylor_e2e_sep_csr_schedule,
    taylor_e2e_sep_fp16_csr_schedule,
    taylor_e2e_split_y_schedule,
    taylor_e2e_split_z_schedule,
    taylor_e2t_azimuthal_rec_schedule,
    taylor_e2t_bessel_radial_schedule,
    taylor_e2t_biharmonic_radial_horner_schedule,
    taylor_e2t_radial_horner_schedule,
    taylor_gather_box_weights_schedule,
    taylor_l2l_apply_wh_schedule,
    taylor_l2p_volume_schedule,
    taylor_list34_csr_schedule,
    taylor_m2m_apply_wh_schedule,
    taylor_octant_wh_backward_schedule,
    taylor_octant_wh_forward_schedule,
    taylor_p2m_volume_schedule,
    taylor_scatter_box_pot_schedule,
    taylor_sparse_apply_schedule,
    taylor_svd_m2l_complex_csr_schedule,
    taylor_svd_m2l_csr_schedule,
    taylor_t2e_azimuthal_rec_schedule,
    taylor_t2e_bessel_radial_schedule,
    taylor_t2e_biharmonic_radial_horner_schedule,
    taylor_t2e_radial_horner_schedule,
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


_SUBS = (
    _common, _exp_kernels, _launch, _schedules, _svd_list34_kernels, _tree_kernels
)
__all__ = [
    k for k in sorted(globals())
    if not k.startswith("_") and k not in ("annotations", "Any", "contextlib")
]


def __getattr__(name: str) -> Any:
    """Resolve internal symbol re-exports from kernel submodules."""
    for mod in _SUBS:
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
