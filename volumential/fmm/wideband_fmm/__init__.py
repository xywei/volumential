# SPDX-License-Identifier: MIT
"""Wave-14c Symbolic PDE-Conforming Wideband FMM with L1-Resident Clenshaw
:math:`T_L`.

Addresses both structural bottlenecks of classical wideband FMM on modern
AVX-512 CPUs and GPUs:

1. **Zero-Table L1-Resident Box-Tiled Clenshaw :math:`T_L` M2L**
   (:mod:`~volumential.fmm.wideband_fmm.signature_grid`,
   :mod:`~volumential.fmm.wideband_fmm.clenshaw_m2l`, ``_native_c``):
   collapses all 3D List-2 cousin offsets onto **exact 15 unique squared radii**
   (7 in 2D), keeping the Hankel coefficient table at ``24.2 KB`` for
   :math:`L = 100` (**2,500x smaller** than classical ``60.5 MB`` dense
   :math:`T_L`), and synthesizes :math:`T_L(\\hat{\\mathbf{s}}_j \\cdot
   \\hat{\\mathbf{d}}_c)`
   in an L1-resident 4-slot AVX-512 register/stack window amortized over all
   box pairs and polarization channels sharing cousin :math:`\\mathbf{d}_c`
   with **0 DRAM bytes read for :math:`T_L`** and formally verified
   (``0 REFUTED`` ISL) Loopty Native-C kernels.
2. **Compact ``pswf0`` Local Spherical Interpolation + ``8x`` Octant Butterfly**
   (:mod:`~volumential.fmm.wideband_fmm.pswf_interp`): replaces :math:`O(L^3)`
   global SHT M2M/L2L with :math:`O(w L^2 + L^2 \\log L)` local ``pswf0`` /
   prolate polar stencils (exact polar sign ``+1``/``-1`` and machine-precision
   algebraic adjointness) fused with a ``16x``-compressed octant phase table.
3. **Symbolic Characteristic-Variety Polarization Compression**
   (:mod:`~volumential.fmm.wideband_fmm.symbolic_lift`): compiles minimal
   :math:`S^{d-1}` signatures via ``sympy`` for 3D Helmholtz+grad (``4x``),
   3D Maxwell :math:`(\\mathbf{E}, \\mathbf{H})` (2 tangential channels,
   ``3x``), 3D Navier elastodynamics :math:`(\\mathbf{u}, \\boldsymbol{\\sigma})`
   (1 :math:`P`-wave + 2 :math:`S`-wave channels, ``3x``+), and arbitrary mixed
   derivatives (``0`` extra signatures).
4. **Seamless Two-Regime Wideband Engine & :math:`j_n(k H / 2)` Crossover**
   (:mod:`~volumential.fmm.wideband_fmm.engine`): bridges sub-wavelength
   orthonormal PDE-conforming Legendre levels into super-wavelength
   Clenshaw--Rokhlin :math:`S^{d-1}` levels via closed-form spherical Bessel
   ``T2S`` / ``S2T`` projection.
"""

from __future__ import annotations

from volumential.fmm.wideband_fmm._gpu import (
    DEFAULT_GPU_TILE_SIZE,
    DEFAULT_GPU_WG_DIR,
    GPU_CLENSHAW_FP32_ELL_BUCKETS,
    GPU_CLENSHAW_FP64_ELL_BUCKETS,
    GPUClenshawM2LPlan,
    GPUTarget,
    OpenCLClenshawM2LDeviceState,
    all_wideband_gpu_schedules,
    build_gpu_clenshaw_m2l_plan,
    clear_wideband_gpu_cache,
    clenshaw_m2l_gpu_schedule,
    emit_clenshaw_m2l_cuda_source,
    get_compiled_clenshaw_m2l_opencl,
    gpu_m2l_local_memory_bytes,
    gpu_projected_h200_fp64_tflops,
    pack_signatures_gpu_split,
    rokhlin_clenshaw_m2l_gpu_local_kernel,
    rokhlin_clenshaw_m2l_gpu_stream_kernel,
    run_clenshaw_m2l_opencl,
    run_clenshaw_m2l_opencl_device,
    select_gpu_ell_bucket,
    unpack_signatures_gpu_split,
    upload_clenshaw_m2l_opencl_state,
)
from volumential.fmm.wideband_fmm._native_c import (
    all_wideband_native_c_schedules,
    clear_wideband_native_c_cache,
    rokhlin_clenshaw_m2l_tiled_kernel,
    rokhlin_dense_m2l_tiled_kernel,
    rokhlin_octant_phase_l2l_kernel,
    rokhlin_octant_phase_m2m_kernel,
    rokhlin_pswf_theta_anterp_kernel,
    rokhlin_pswf_theta_interp_kernel,
)
from volumential.fmm.wideband_fmm.adaptive_surface import (
    AdaptiveWidebandSurfaceConfig,
    AdaptiveWidebandSurfaceEngine,
    AdaptiveWidebandSurfaceResult,
    sample_adaptive_sphere_surface,
)
from volumential.fmm.wideband_fmm.clenshaw_m2l import (
    CousinGroupedM2LPlan,
    DenseTLTable,
    M2LBackend,
    apply_clenshaw_m2l,
    apply_clenshaw_m2l_split,
    apply_dense_m2l,
    apply_dense_m2l_split,
    build_cousin_grouped_m2l_plan,
    build_dense_tl_table,
    build_synthetic_cousin_m2l_plan,
    evaluate_tl_clenshaw_numpy,
    expand_plan_for_channels,
    m2l_roofline_telemetry,
    pack_signatures_split,
    unpack_signatures_split,
)
from volumential.fmm.wideband_fmm.engine import (
    M2LMode,
    T2SS2TBridge,
    WidebandFMMConfig,
    WidebandFMMEngine,
    WidebandFMMResult,
    build_t2s_s2t_bridge,
)
from volumential.fmm.wideband_fmm.pswf_interp import (
    DenseSHTPlan,
    InterpBackend,
    OctantPhaseButterfly,
    PhiFFTPlan,
    PSWFLevelTransferPlan,
    PSWFThetaStencil,
    anterpolate_signature,
    apply_dense_sht_interp,
    apply_phi_fft_anterp,
    apply_phi_fft_interp,
    apply_pswf_octant_l2l,
    apply_pswf_octant_m2m,
    apply_pswf_theta_anterp,
    apply_pswf_theta_interp,
    build_dense_sht_plan,
    build_octant_phase_butterfly,
    build_phi_fft_plan,
    build_pswf_level_transfer_plan,
    build_pswf_theta_stencil,
    eval_pswf0_window,
    interpolate_signature,
)
from volumential.fmm.wideband_fmm.signature_grid import (
    CANONICAL_2D_LIST2_R2,
    CANONICAL_3D_LIST2_R2,
    CLASSICAL_LIST2_COUSIN_COUNT,
    SIMD_BLOCK_LANES,
    CanonicalList2Table,
    RokhlinCoefficientTable,
    SignatureGrid,
    build_canonical_list2_table,
    build_rokhlin_coefficient_table,
    build_signature_grid,
    select_rokhlin_bandwidth,
    spherical_hankel1,
    table_compression_metrics,
)
from volumential.fmm.wideband_fmm.symbolic_lift import (
    PDESystemKind,
    SymbolicPDESpec,
    WaveBranchSpec,
    compile_helmholtz_spec,
    compile_maxwell_spec,
    compile_navier_elastodynamics_spec,
    direct_helmholtz_potential,
    direct_helmholtz_second_deriv,
    direct_maxwell_fields,
    direct_navier_elastodynamics,
    eval_derivative_multiplier,
    l2p_symbolic_box,
    p2m_symbolic_box,
    rokhlin_l2p_prefactor,
)


__all__ = [
    "CANONICAL_2D_LIST2_R2",
    "CANONICAL_3D_LIST2_R2",
    "CLASSICAL_LIST2_COUSIN_COUNT",
    "DEFAULT_GPU_TILE_SIZE",
    "DEFAULT_GPU_WG_DIR",
    "GPU_CLENSHAW_FP32_ELL_BUCKETS",
    "GPU_CLENSHAW_FP64_ELL_BUCKETS",
    "SIMD_BLOCK_LANES",
    "AdaptiveWidebandSurfaceConfig",
    "AdaptiveWidebandSurfaceEngine",
    "AdaptiveWidebandSurfaceResult",
    "CanonicalList2Table",
    "CousinGroupedM2LPlan",
    "DenseSHTPlan",
    "DenseTLTable",
    "GPUClenshawM2LPlan",
    "GPUTarget",
    "InterpBackend",
    "M2LBackend",
    "M2LMode",
    "OctantPhaseButterfly",
    "OpenCLClenshawM2LDeviceState",
    "PDESystemKind",
    "PSWFLevelTransferPlan",
    "PSWFThetaStencil",
    "PhiFFTPlan",
    "RokhlinCoefficientTable",
    "SignatureGrid",
    "SymbolicPDESpec",
    "T2SS2TBridge",
    "WaveBranchSpec",
    "WidebandFMMConfig",
    "WidebandFMMEngine",
    "WidebandFMMResult",
    "all_wideband_gpu_schedules",
    "all_wideband_native_c_schedules",
    "anterpolate_signature",
    "apply_clenshaw_m2l",
    "apply_clenshaw_m2l_split",
    "apply_dense_m2l",
    "apply_dense_m2l_split",
    "apply_dense_sht_interp",
    "apply_phi_fft_anterp",
    "apply_phi_fft_interp",
    "apply_pswf_octant_l2l",
    "apply_pswf_octant_m2m",
    "apply_pswf_theta_anterp",
    "apply_pswf_theta_interp",
    "build_canonical_list2_table",
    "build_cousin_grouped_m2l_plan",
    "build_dense_sht_plan",
    "build_dense_tl_table",
    "build_gpu_clenshaw_m2l_plan",
    "build_octant_phase_butterfly",
    "build_phi_fft_plan",
    "build_pswf_level_transfer_plan",
    "build_pswf_theta_stencil",
    "build_rokhlin_coefficient_table",
    "build_signature_grid",
    "build_synthetic_cousin_m2l_plan",
    "build_t2s_s2t_bridge",
    "clear_wideband_gpu_cache",
    "clear_wideband_native_c_cache",
    "clenshaw_m2l_gpu_schedule",
    "compile_helmholtz_spec",
    "compile_maxwell_spec",
    "compile_navier_elastodynamics_spec",
    "direct_helmholtz_potential",
    "direct_helmholtz_second_deriv",
    "direct_maxwell_fields",
    "direct_navier_elastodynamics",
    "emit_clenshaw_m2l_cuda_source",
    "eval_derivative_multiplier",
    "eval_pswf0_window",
    "evaluate_tl_clenshaw_numpy",
    "expand_plan_for_channels",
    "get_compiled_clenshaw_m2l_opencl",
    "gpu_m2l_local_memory_bytes",
    "gpu_projected_h200_fp64_tflops",
    "interpolate_signature",
    "l2p_symbolic_box",
    "m2l_roofline_telemetry",
    "p2m_symbolic_box",
    "pack_signatures_gpu_split",
    "pack_signatures_split",
    "rokhlin_clenshaw_m2l_gpu_local_kernel",
    "rokhlin_clenshaw_m2l_gpu_stream_kernel",
    "rokhlin_clenshaw_m2l_tiled_kernel",
    "rokhlin_dense_m2l_tiled_kernel",
    "rokhlin_l2p_prefactor",
    "rokhlin_octant_phase_l2l_kernel",
    "rokhlin_octant_phase_m2m_kernel",
    "rokhlin_pswf_theta_anterp_kernel",
    "rokhlin_pswf_theta_interp_kernel",
    "run_clenshaw_m2l_opencl",
    "run_clenshaw_m2l_opencl_device",
    "sample_adaptive_sphere_surface",
    "select_gpu_ell_bucket",
    "select_rokhlin_bandwidth",
    "spherical_hankel1",
    "table_compression_metrics",
    "unpack_signatures_gpu_split",
    "unpack_signatures_split",
    "upload_clenshaw_m2l_opencl_state",
]
