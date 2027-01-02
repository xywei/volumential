# SPDX-License-Identifier: MIT
"""O(p^3) SO(3)-covariant Cyclic Axial-Collapse RSR M2M/L2L and M2L operators."""

from __future__ import annotations

from volumential.fmm.taylor_m2l.basis._kernel_parser import _bind_subpackage


__all__ = [
    "AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD", "AUTO_RSR_ORDER_THRESHOLD",
    "AXIAL_OCTANT_SHIFT", "BETA_BODY_DIAG", "RSR_SUPPORTED_KINDS",
    "R_CUBE_CIRCUM", "R_DIAG_SHIFT", "RSROperators", "SO3BasisSpec",
    "apply_rsr_l2l_numpy", "apply_rsr_m2m_numpy", "build_rsr_dense_octant_m2m",
    "build_rsr_m2m_operators", "build_so3_axis_swaps", "build_so3_basis",
    "build_so3_bessel_exp_operators", "build_so3_m2l_matrices",
    "build_so3_svd_operators", "build_wigner_dy_cos_sin", "eval_so3_basis",
    "eval_so3_m2p_kernel_mat", "eval_so3_p2l_kernel_mat", "resolve_m2m_mode",
    "rsr_cyclic_gpu_local_mem_bytes",
]

_bind_subpackage(
    globals(), __name__,
    ("_so3_basis", "_wigner", "_cyclic_ops", "_m2l_policy"), __all__,
)
