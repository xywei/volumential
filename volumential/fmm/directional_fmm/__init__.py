# SPDX-License-Identifier: MIT
"""Wave-14b Parabolic Directional Cone FMM with Orthonormal Shifted-PDE Envelopes.

Targets high-frequency oscillatory Helmholtz (2D and 3D, :math:`k D \\gg 1`)
and rapidly decaying large-:math:`\\kappa` Yukawa potentials by combining:

1. **Orthonormal Shifted-PDE Legendre Envelopes**
   (:mod:`~volumential.fmm.directional_fmm.envelope_basis`): demodulating
   :math:`u(\\mathbf{x}) = e^{a \\hat{\\mathbf{u}} \\cdot \\mathbf{x}}
   v(\\mathbf{x})`
   yields the constant-coefficient shifted PDE
   :math:`(\\Delta + 2 a \\partial_{\\mathrm{axis}}) v = 0`, whose
   transverse-parity-blocked Legendre nullspace :math:`Q(a H_{\\mathrm{eff}})`
   achieves :math:`\\kappa(Q) = 1.0` and exact mode count :math:`2 p + 1` in 2D
   and :math:`(p + 1)^2` in 3D (compressing 3D directional cones from classical
   :math:`O(p^3)` down to :math:`O(p^2)`).
2. **Level-Dependent Parabolic Cone Hierarchy**
   (:mod:`~volumential.fmm.directional_fmm.cone_tree`): exact partition-of-unity
   two-regime interaction lists splitting at :math:`k H_{\\mathrm{switch}}`,
   with :math:`4 \\cdot 2^{\\ell_{\\mathrm{hf}}}` sectors in 2D and
   :math:`6 \\cdot 4^{\\ell_{\\mathrm{hf}}}` cubed-sphere patches in 3D.
3. **Canonical Directional M2L, Smooth Re-Modulation M2M/L2L, and Crossover**
   (:mod:`~volumential.fmm.directional_fmm.operators`): exploits exact
   :math:`C_4` (2D) and chiral octahedral :math:`O` (3D) cone equivalence with
   optional SVD compression.
4. **Loopty Native-C AVX-512 Execution**
   (``_native_c``, :mod:`~volumential.fmm.directional_fmm.engine`): formally
   verified (``0 REFUTED`` ISL) ``Schedule(..., target="c")`` OpenMP AVX-512
   kernels with zero OpenCL dispatch overhead.
"""

from __future__ import annotations

from volumential.fmm.directional_fmm._native_c import (
    all_directional_native_c_schedules,
    clear_directional_native_c_cache,
    dir_gather_matvec_complex_kernel,
    dir_gather_matvec_real_kernel,
    dir_m2l_csr_complex_kernel,
    dir_m2l_csr_real_kernel,
    dir_m2l_svd_csr_complex_kernel,
    dir_m2l_svd_csr_real_kernel,
)
from volumential.fmm.directional_fmm.cone_tree import (
    ConeLevelSpec,
    LevelInteractionList,
    ParabolicConeTree,
    assign_vectors_to_cones,
    build_cone_level_spec,
    build_parabolic_cone_tree,
)
from volumential.fmm.directional_fmm.engine import (
    DirectionalBackend,
    ParabolicDirectionalFMMConfig,
    ParabolicDirectionalFMMEngine,
)
from volumential.fmm.directional_fmm.envelope_basis import (
    IsotropicPDEBasis,
    ShiftedPDEBasis,
    build_isotropic_pde_basis,
    build_shifted_pde_basis,
    compare_envelope_vs_chebyshev,
    eval_isotropic_pde_basis,
    eval_shifted_pde_basis,
    legendre_diff_matrix_1d,
    shifted_pde_operator_matrix,
)
from volumential.fmm.directional_fmm.operators import (
    DirectionalLevelOperators,
    IsotropicLevelOperators,
    KernelType,
    ParabolicFMMOperators,
    SVDCompressedM2L,
    TransferOperators,
    build_parabolic_fmm_operators,
    direct_reference_potential,
    eval_direct_kernel,
)


__all__ = [
    "ConeLevelSpec",
    "DirectionalBackend",
    "DirectionalLevelOperators",
    "IsotropicLevelOperators",
    "IsotropicPDEBasis",
    "KernelType",
    "LevelInteractionList",
    "ParabolicConeTree",
    "ParabolicDirectionalFMMConfig",
    "ParabolicDirectionalFMMEngine",
    "ParabolicFMMOperators",
    "SVDCompressedM2L",
    "ShiftedPDEBasis",
    "TransferOperators",
    "all_directional_native_c_schedules",
    "assign_vectors_to_cones",
    "build_cone_level_spec",
    "build_isotropic_pde_basis",
    "build_parabolic_cone_tree",
    "build_parabolic_fmm_operators",
    "build_shifted_pde_basis",
    "clear_directional_native_c_cache",
    "compare_envelope_vs_chebyshev",
    "dir_gather_matvec_complex_kernel",
    "dir_gather_matvec_real_kernel",
    "dir_m2l_csr_complex_kernel",
    "dir_m2l_csr_real_kernel",
    "dir_m2l_svd_csr_complex_kernel",
    "dir_m2l_svd_csr_real_kernel",
    "direct_reference_potential",
    "eval_direct_kernel",
    "eval_isotropic_pde_basis",
    "eval_shifted_pde_basis",
    "legendre_diff_matrix_1d",
    "shifted_pde_operator_matrix",
]
