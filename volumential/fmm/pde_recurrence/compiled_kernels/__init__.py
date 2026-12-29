# SPDX-License-Identifier: MIT
"""Loopty-verified AVX-512/OpenMP :math:`O(p^2)` scattered ``P2M`` & ``L2P`` kernels.

Every ``@kernel`` in this module is formally verified with
:class:`loopty.IslOracle` (``0 REFUTED`` facts) and compiled via
``volumential._runtime.native_c_backend.compile_native_c_kernel`` into
cached OpenMP + host-ISA (AVX-512 / AVX2) native shared libraries, with an
exact NumPy reference fallback when a C compiler is unavailable or when
``backend="numpy"`` is requested.

Design highlights:

- **Pure Cartesian trig-free 3-term solid-harmonic recurrence**: zero ``sqrt``,
  ``atan2``, ``cos``, ``sin``, or ``factorial`` in the hot Laplace/Stokes loop;
  SIMD-vectorized over ``vec_w`` points (8 FP64 / 16 FP32) completely in
  AVX-512 registers with zero basis-table memory traffic.
- **Dual normalization**: supports both ``"orthonormal_ball"`` (:math:`L^2(B_R^3)`)
  and ``"schmidt"`` (exact :mod:`volumential.fmm.exp_m2l` convention) via a
  zero-overhead table swap.
- **Composable, low-branch Loopty kernels**:

  - 3D Laplace (value, value + gradient, dipole/double-layer),
  - 3D Helmholtz & Yukawa (unconditionally stable Miller downward spherical
    Bessel kernel + L2-batched weighted solid-harmonic ``P2M``/``L2P``),
  - 3D Anisotropic elliptic / convection--diffusion (fused :math:`L^{-1}` +
    exponential gauge kernel composed with Laplace/Bessel ``P2M``/``L2P``),
  - 2D Laplace & Helmholtz (Miller cylindrical Bessel + Neumann sum),
  - 3D Stokes Lamb 3-potential velocity + pressure (single-pass multi-channel
    solid-harmonic recurrence + exact sparse :math:`O(p^2)` differentiation).
"""

from __future__ import annotations

import contextlib

import numpy as np  # noqa: F401 (runtime namespace for get_type_hints)

from volumential.fmm.pde_recurrence.compiled_kernels._compile import (
    _apply_sparse_right as _apply_sparse_right,
    _compile_affine_gauge_3d_c as _compile_affine_gauge_3d_c,
    _compile_apply_2term_stencil_c as _compile_apply_2term_stencil_c,
    _compile_l2p_laplace_2d_c as _compile_l2p_laplace_2d_c,
    _compile_l2p_laplace_3d_c as _compile_l2p_laplace_3d_c,
    _compile_l2p_laplace_3d_mrhs_c as _compile_l2p_laplace_3d_mrhs_c,
    _compile_l2p_weighted_2d_c as _compile_l2p_weighted_2d_c,
    _compile_l2p_weighted_3d_c as _compile_l2p_weighted_3d_c,
    _compile_miller_bessel_2d_c as _compile_miller_bessel_2d_c,
    _compile_miller_bessel_3d_c as _compile_miller_bessel_3d_c,
    _compile_p2m_laplace_2d_c as _compile_p2m_laplace_2d_c,
    _compile_p2m_laplace_3d_c as _compile_p2m_laplace_3d_c,
    _compile_p2m_laplace_3d_mrhs_c as _compile_p2m_laplace_3d_mrhs_c,
    _compile_p2m_weighted_2d_c as _compile_p2m_weighted_2d_c,
    _compile_p2m_weighted_3d_c as _compile_p2m_weighted_3d_c,
    _default_vec_w as _default_vec_w,
    _resolve_backend as _resolve_backend,
    _select_p2m_cap as _select_p2m_cap,
)
from volumential.fmm.pde_recurrence.compiled_kernels._kernels_2d import (
    l2p_laplace_2d_loopty_kernel,
    l2p_weighted_2d_loopty_kernel,
    miller_bessel_2d_loopty_kernel,
    p2m_laplace_2d_loopty_kernel,
    p2m_weighted_2d_loopty_kernel,
)
from volumential.fmm.pde_recurrence.compiled_kernels._kernels_3d import (
    _bchunks as _bchunks,
    _btiles as _btiles,
    _n_boxes as _n_boxes,
    _n_chunks as _n_chunks,
    _n_modes as _n_modes,
    _n_rhs as _n_rhs,
    _n_tiles as _n_tiles,
    _p_p1 as _p_p1,
    _t_ch as _t_ch,
    _T_val as _T_val,
    _tree_sum as _tree_sum,
    affine_gauge_3d_loopty_kernel,
    apply_2term_stencil_loopty_kernel as apply_2term_stencil_loopty_kernel,
    l2p_laplace_3d_loopty_kernel,
    l2p_laplace_3d_mrhs_loopty_kernel,
    l2p_weighted_3d_loopty_kernel,
    miller_bessel_3d_loopty_kernel,
    p2m_laplace_3d_loopty_kernel,
    p2m_laplace_3d_mrhs_loopty_kernel,
    p2m_weighted_3d_loopty_kernel,
    vec_w as vec_w,
)
from volumential.fmm.pde_recurrence.compiled_kernels._tables import (
    MAX_FUSED_BESSEL_ORDER,
    KernelBackend,
    ScatteredBoxChunks,
    _bessel_2d_mode_weights as _bessel_2d_mode_weights,
    _bessel_3d_mode_weights as _bessel_3d_mode_weights,
    _build_chunk_tiles as _build_chunk_tiles,
    _idx_2d as _idx_2d,
    _is_uniform_radius as _is_uniform_radius,
    _laplace_3d_orthonormal_diff_ops as _laplace_3d_orthonormal_diff_ops,
    _pack_2term_stencil as _pack_2term_stencil,
    _pack_point_values as _pack_point_values,
    _SparseStencil as _SparseStencil,
    _tables_3d_2d as _tables_3d_2d,
    _unpack_point_values as _unpack_point_values,
    pack_csr_box_chunks,
)
from volumential.fmm.pde_recurrence.compiled_kernels.eval_2d_stokes import (
    l2p_helmholtz_2d,
    l2p_laplace_2d,
    l2p_stokes_3d,
    p2m_helmholtz_2d,
    p2m_laplace_2d,
    p2m_stokes_3d,
    stokes_3d_mode_slices,
)
from volumential.fmm.pde_recurrence.compiled_kernels.eval_3d import (
    _eval_bessel_3d_schmidt as _eval_bessel_3d_schmidt,
    _l2p_bessel_3d_impl as _l2p_bessel_3d_impl,
    _miller_n_start_3d as _miller_n_start_3d,
    _p2m_bessel_3d_impl as _p2m_bessel_3d_impl,
    _run_bessel_3d_l2p_on_chunks as _run_bessel_3d_l2p_on_chunks,
    _run_bessel_3d_p2m_on_chunks as _run_bessel_3d_p2m_on_chunks,
    _transform_chunks_anisotropic_3d as _transform_chunks_anisotropic_3d,
    l2p_anisotropic_3d,
    l2p_helmholtz_3d,
    l2p_laplace_3d,
    l2p_laplace_grad_3d,
    l2p_yukawa_3d,
    p2m_anisotropic_3d,
    p2m_helmholtz_3d,
    p2m_laplace_3d,
    p2m_laplace_dipole_3d,
    p2m_yukawa_3d,
)
from volumential.fmm.pde_recurrence.recurrences import (  # noqa: F401
    SolidHarmonicNormalization,
)
from volumential.fmm.pde_recurrence.symmetry import PDESymmetryResult  # noqa: F401


__all__ = [
    "MAX_FUSED_BESSEL_ORDER",
    "KernelBackend",
    "ScatteredBoxChunks",
    "affine_gauge_3d_loopty_kernel",
    "l2p_anisotropic_3d",
    "l2p_helmholtz_2d",
    "l2p_helmholtz_3d",
    "l2p_laplace_2d",
    "l2p_laplace_2d_loopty_kernel",
    "l2p_laplace_3d",
    "l2p_laplace_3d_loopty_kernel",
    "l2p_laplace_3d_mrhs_loopty_kernel",
    "l2p_laplace_grad_3d",
    "l2p_stokes_3d",
    "l2p_weighted_2d_loopty_kernel",
    "l2p_weighted_3d_loopty_kernel",
    "l2p_yukawa_3d",
    "miller_bessel_2d_loopty_kernel",
    "miller_bessel_3d_loopty_kernel",
    "p2m_anisotropic_3d",
    "p2m_helmholtz_2d",
    "p2m_helmholtz_3d",
    "p2m_laplace_2d",
    "p2m_laplace_2d_loopty_kernel",
    "p2m_laplace_3d",
    "p2m_laplace_3d_loopty_kernel",
    "p2m_laplace_3d_mrhs_loopty_kernel",
    "p2m_laplace_dipole_3d",
    "p2m_stokes_3d",
    "p2m_weighted_2d_loopty_kernel",
    "p2m_weighted_3d_loopty_kernel",
    "p2m_yukawa_3d",
    "pack_csr_box_chunks",
    "stokes_3d_mode_slices",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
