# SPDX-License-Identifier: MIT
"""Pure ``Real``-polymorphic Loopty kernels and checked schedules for Wave-11 Taylor
M2L.

Every ``@kernel`` in this module is:

- I/O-only in its parameter list (body-local ``scratch(...)`` only),
- ``Real``-polymorphic over floating dtypes (supporting FP64, FP32, and
  per-box rescaled IEEE-754 FP16-mixed E2E storage with FP32 accumulation),
- formally verified with ``IslOracle()`` (``0 REFUTED``) and ``lanky check``,
- compliant with both ``loopty==0.14.x`` and ``loopty==0.15.x`` (``0 [idiom]``
  warnings, ``0`` strided reads/writes, ``0 WARP_TAIL_WASTE`` under
  ``assert_perf_budget``).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable as Callable, Sequence as Sequence
from typing import TYPE_CHECKING, Any as Any

import numpy as np  # noqa: F401
from loopty import Rows as Rows, Schedule as Schedule


if TYPE_CHECKING:
    import pyopencl as cl  # noqa: F401


from volumential.fmm.taylor_m2l.kernels._common import (
    T_mat as T_mat,
    T_out as T_out,
    T_val as T_val,
    _unpack_fp16_expr as _unpack_fp16_expr,
    k_par_l2l as k_par_l2l,
    k_sparse as k_sparse,
    n_boxes as n_boxes,
    n_cases as n_cases,
    n_ch_p as n_ch_p,
    n_ch_pm as n_ch_pm,
    n_children as n_children,
    n_cids as n_cids,
    n_exp as n_exp,
    n_f_slots as n_f_slots,
    n_in_dim as n_in_dim,
    n_jm as n_jm,
    n_lam as n_lam,
    n_m as n_m,
    n_merge_k as n_merge_k,
    n_modes as n_modes,
    n_orth as n_orth,
    n_out_boxes as n_out_boxes,
    n_out_dim as n_out_dim,
    n_p_even as n_p_even,
    n_p_odd as n_p_odd,
    n_parents as n_parents,
    n_pts as n_pts,
    n_q as n_q,
    n_quad as n_quad,
    n_rad as n_rad,
    n_rank as n_rank,
    n_rmax as n_rmax,
    n_sec_ev as n_sec_ev,
    n_sec_od as n_sec_od,
    n_slabs as n_slabs,
    n_src_boxes as n_src_boxes,
    n_tgt_boxes as n_tgt_boxes,
    pairs as pairs,
)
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
    _COMPILED_CACHE as _COMPILED_CACHE,
    _NON_INDEX_INT_ARGS as _NON_INDEX_INT_ARGS,
    _require_pyopencl_array as _require_pyopencl_array,
    clear_compiled_cache,
    launch_1d,
    launch_2d,
)
from volumential.fmm.taylor_m2l.kernels._schedules import (
    _parallel_2d_from_base as _parallel_2d_from_base,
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


__all__ = [
    "clear_compiled_cache",
    "launch_1d",
    "launch_2d",
    "taylor_biharmonic_monopole_csr_kernel",
    "taylor_biharmonic_monopole_csr_schedule",
    "taylor_dense_matvec_complex_kernel",
    "taylor_dense_matvec_complex_schedule",
    "taylor_dense_matvec_kernel",
    "taylor_dense_matvec_schedule",
    "taylor_e2e_biharmonic_sep_csr_kernel",
    "taylor_e2e_biharmonic_sep_csr_schedule",
    "taylor_e2e_merge_kernel",
    "taylor_e2e_merge_schedule",
    "taylor_e2e_sep_csr_kernel",
    "taylor_e2e_sep_csr_schedule",
    "taylor_e2e_sep_fp16_csr_kernel",
    "taylor_e2e_sep_fp16_csr_schedule",
    "taylor_e2e_split_y_kernel",
    "taylor_e2e_split_y_schedule",
    "taylor_e2e_split_z_kernel",
    "taylor_e2e_split_z_schedule",
    "taylor_e2t_azimuthal_rec_kernel",
    "taylor_e2t_azimuthal_rec_schedule",
    "taylor_e2t_bessel_radial_kernel",
    "taylor_e2t_bessel_radial_schedule",
    "taylor_e2t_biharmonic_radial_horner_kernel",
    "taylor_e2t_biharmonic_radial_horner_schedule",
    "taylor_e2t_radial_horner_kernel",
    "taylor_e2t_radial_horner_schedule",
    "taylor_gather_box_weights_kernel",
    "taylor_gather_box_weights_schedule",
    "taylor_l2l_apply_wh_kernel",
    "taylor_l2l_apply_wh_schedule",
    "taylor_l2p_volume_kernel",
    "taylor_l2p_volume_schedule",
    "taylor_list34_csr_cpu_kernel",
    "taylor_list34_csr_kernel",
    "taylor_list34_csr_schedule",
    "taylor_m2m_apply_wh_kernel",
    "taylor_m2m_apply_wh_schedule",
    "taylor_octant_wh_backward_kernel",
    "taylor_octant_wh_backward_schedule",
    "taylor_octant_wh_forward_kernel",
    "taylor_octant_wh_forward_schedule",
    "taylor_p2m_volume_kernel",
    "taylor_p2m_volume_schedule",
    "taylor_scatter_box_pot_kernel",
    "taylor_scatter_box_pot_schedule",
    "taylor_sparse_apply_kernel",
    "taylor_sparse_apply_schedule",
    "taylor_svd_m2l_complex_csr_kernel",
    "taylor_svd_m2l_complex_csr_schedule",
    "taylor_svd_m2l_csr_kernel",
    "taylor_svd_m2l_csr_schedule",
    "taylor_t2e_azimuthal_rec_kernel",
    "taylor_t2e_azimuthal_rec_schedule",
    "taylor_t2e_bessel_radial_kernel",
    "taylor_t2e_bessel_radial_schedule",
    "taylor_t2e_biharmonic_radial_horner_kernel",
    "taylor_t2e_biharmonic_radial_horner_schedule",
    "taylor_t2e_radial_horner_kernel",
    "taylor_t2e_radial_horner_schedule",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
