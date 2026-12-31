# SPDX-License-Identifier: MIT
"""O(p^3) Rotate--z-Shift--Rotate ("Point-and-Shoot") M2M & L2L for 3D
Isotropic PDEs in the Orthonormal (L^2, L_z) Spherical-Legendre Basis.

Provides an unconditionally well-conditioned, strictly :math:`SO(3)`-covariant
:math:`(L^2, L_z)` eigenbasis for 3D isotropic constant-coefficient PDEs
(Laplace :math:`\\Delta`, Yukawa :math:`\\Delta - \\kappa^2`, Helmholtz
:math:`\\Delta + k^2`, Biharmonic :math:`\\Delta^2`, and Modified Biharmonic
:math:`(\\Delta - \\kappa^2)\\Delta`) together with:

1. **:math:`B_3` 4-Sector Quarter-Blocked Cyclic Rotation :math:`W_{z\\to x}`**:
   Because the cyclic axis permutation :math:`(x, y, z) \\mapsto (y, z, x)`
   commutes with :math:`L^2` and maps the 4 :math:`B_3` reflection-parity
   sectors of each degree :math:`\\ell` bijectively onto one another, its
   exact matrix representation has only
   :math:`\\sum_{\\ell=0}^p (\\ell^2 + \\ell + 1) \\approx \\tfrac{1}{3} p^3`
   nonzeros (strictly orthogonal, :math:`\\kappa_2 = 1.000`).
2. **Fused Cyclic :math:`8 \\to 4 \\to 2 \\to 1` Axial-Collapse M2M & L2L**:
   Factors the 3D octant shift into three commuting 1D axial :math:`z`-shifts
   :math:`T_z(\\pm 1/4)` (exact :math:`m`-block-diagonal with even/odd
   :math:`z`-parity halving) interleaved with :math:`W_{z\\to x}`, cutting
   total work to :math:`\\approx 4.67\\,p^3` mul-adds per parent (and
   :math:`O(p^3)` table bytes) — executed in a single parent-tiled
   (``tile_p = 8``) AVX-512 CPU kernel or a single 5-barrier folded
   ``(P x P)`` ``__local`` GPU kernel, supporting both uniform and
   rectangular adaptive :math:`p_{\\text{child}} \\to p_{\\text{parent}}`.
3. **1D Jacobi--Anger Bessel M2L & Analytical 2-Sphere Orthogonal Collocation**:
   Feeds directly into the existing azimuthal T2E/E2T and CGR99 E2E kernels
   (with exact :math:`L_z` decoupling even for 3D Yukawa, zero :math:`\\pm z`
   pre/post transforms, and :math:`O(p^3)` Wigner axis swaps) as well as
   zero-inversion 2-sphere orthogonal collocation SVD M2L for Helmholtz and
   Modified Biharmonic.
"""

from __future__ import annotations

import contextlib
from typing import Any as Any

import numpy as np  # noqa: F401

from volumential.fmm.taylor_m2l.basis import (
    DEFAULT_RHO as DEFAULT_RHO,
    ParsedTaylorKernel as ParsedTaylorKernel,
)
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBesselExpOperators as LegendreBesselExpOperators,
)
from volumential.fmm.taylor_m2l.operators import SVDOperators as SVDOperators
from volumential.fmm.taylor_m2l.rsr_m2m._cyclic_ops import (
    RSROperators,
    _apply_axial_eo_batch as _apply_axial_eo_batch,
    _apply_axial_tr_eo_batch as _apply_axial_tr_eo_batch,
    _apply_csr_batch as _apply_csr_batch,
    _apply_csr_dense as _apply_csr_dense,
    _build_cyclic_w_csr_pair as _build_cyclic_w_csr_pair,
    _build_rsr_m2m_ops_cached as _build_rsr_m2m_ops_cached,
    _compute_axial_z_shift_block_for_m as _compute_axial_z_shift_block_for_m,
    _cyclic_mid_padding as _cyclic_mid_padding,
    _mode_indices_for_m_cs as _mode_indices_for_m_cs,
    _p_tilde_table as _p_tilde_table,
    _pack_axial_shift_csr_triple as _pack_axial_shift_csr_triple,
    _pack_block_diag_csr as _pack_block_diag_csr,
    apply_rsr_l2l_numpy,
    apply_rsr_m2m_numpy,
    build_rsr_dense_octant_m2m,
    build_rsr_m2m_operators,
)
from volumential.fmm.taylor_m2l.rsr_m2m._m2l_policy import (
    _build_so3_bessel_exp_ops_cached as _build_so3_bessel_exp_ops_cached,
    _build_so3_svd_ops_cached as _build_so3_svd_ops_cached,
    _so3_collocation_nodes_and_pinv as _so3_collocation_nodes_and_pinv,
    build_so3_bessel_exp_operators,
    build_so3_m2l_matrices,
    build_so3_svd_operators,
    eval_so3_m2p_kernel_mat,
    eval_so3_p2l_kernel_mat,
    resolve_m2m_mode,
    rsr_cyclic_gpu_local_mem_bytes,
)
from volumential.fmm.taylor_m2l.rsr_m2m._so3_basis import (
    _COLLOC_RADII as _COLLOC_RADII,
    _SHIFT_RADII as _SHIFT_RADII,
    _SHIFT_RADII_ORDER4 as _SHIFT_RADII_ORDER4,
    AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD as _AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD,
    AUTO_RSR_ORDER_THRESHOLD as _AUTO_RSR_ORDER_THRESHOLD,
    AXIAL_OCTANT_SHIFT as _AXIAL_OCTANT_SHIFT,
    BETA_BODY_DIAG as _BETA_BODY_DIAG,
    R_CUBE_CIRCUM as _R_CUBE_CIRCUM,
    R_DIAG_SHIFT as _R_DIAG_SHIFT,
    RSR_SUPPORTED_KINDS as _RSR_SUPPORTED_KINDS,
    SO3BasisSpec,
    _build_so3_basis_cached as _build_so3_basis_cached,
    _eval_basis_radial as _eval_basis_radial,
    _eval_raw_radial_branch0 as _eval_raw_radial_branch0,
    _eval_raw_radial_branch1 as _eval_raw_radial_branch1,
    _eval_real_ylm_table as _eval_real_ylm_table,
    _quantize_param as _quantize_param,
    build_so3_basis,
    eval_so3_basis,
)
from volumential.fmm.taylor_m2l.rsr_m2m._wigner import (
    _build_so3_axis_swaps_cached as _build_so3_axis_swaps_cached,
    _wigner_dy_block_cached as _wigner_dy_block_cached,
    _wigner_full_zyz_block as _wigner_full_zyz_block,
    _wigner_rz_block as _wigner_rz_block,
    build_so3_axis_swaps,
    build_wigner_dy_cos_sin,
)


#: Circumradius of the unit cube ``[-1/2, 1/2]^3`` (:math:`\sqrt{3}/2`).
R_CUBE_CIRCUM: float = _R_CUBE_CIRCUM

#: Canonical child-to-parent radial distance along body diagonal
#: (:math:`\sqrt{3}/4`).
R_DIAG_SHIFT: float = _R_DIAG_SHIFT

#: Polar angle :math:`\beta_0 = \arccos(1/\sqrt{3})` of ``(1, 1, 1)/sqrt(3)``.
BETA_BODY_DIAG: float = _BETA_BODY_DIAG

#: Canonical axial shift distance :math:`a = 1/4` along each coordinate axis
#: in the :math:`8 \to 4 \to 2 \to 1` cyclic ``C · T_z`` collapse.
AXIAL_OCTANT_SHIFT: float = _AXIAL_OCTANT_SHIFT

#: Supported 3D isotropic PDE families for :class:`SO3BasisSpec` and RSR M2M/L2L.
RSR_SUPPORTED_KINDS: tuple[str, ...] = _RSR_SUPPORTED_KINDS

#: Empirical breakeven order :math:`p^*` for real 3D isotropic PDEs above which
#: ``m2m_mode="auto"`` selects :math:`O(p^3)` ``"rotate_shift_rotate"`` over
#: :math:`O(p^4)` ``"dense_wh"`` (calibrated on 32 AVX-512 threads: 1.34x--1.49x
#: faster and 13.5x smaller tables at :math:`p = 10`, up to 39.7x faster and
#: 80.4x smaller tables at :math:`p = 48`).
AUTO_RSR_ORDER_THRESHOLD: int = _AUTO_RSR_ORDER_THRESHOLD

#: Empirical breakeven order :math:`p^*` for complex 3D Helmholtz above which
#: ``m2m_mode="auto"`` selects :math:`O(p^3)` ``"rotate_shift_rotate"``
#: (calibrated on 32 AVX-512 threads: 1.05x--1.25x faster and 10.4x smaller
#: tables at :math:`p = 8`, up to 48.8x faster at :math:`p = 48`).
AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD: int = _AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD


__all__ = [
    "AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD",
    "AUTO_RSR_ORDER_THRESHOLD",
    "BETA_BODY_DIAG",
    "RSR_SUPPORTED_KINDS",
    "R_CUBE_CIRCUM",
    "R_DIAG_SHIFT",
    "RSROperators",
    "SO3BasisSpec",
    "apply_rsr_l2l_numpy",
    "apply_rsr_m2m_numpy",
    "build_rsr_dense_octant_m2m",
    "build_rsr_m2m_operators",
    "build_so3_axis_swaps",
    "build_so3_basis",
    "build_so3_bessel_exp_operators",
    "build_so3_m2l_matrices",
    "build_so3_svd_operators",
    "build_wigner_dy_cos_sin",
    "eval_so3_basis",
    "eval_so3_m2p_kernel_mat",
    "eval_so3_p2l_kernel_mat",
    "resolve_m2m_mode",
    "rsr_cyclic_gpu_local_mem_bytes",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
