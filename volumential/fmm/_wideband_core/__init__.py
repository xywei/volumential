# SPDX-License-Identifier: MIT
"""Shared dim-generic core for 2D & 3D wideband Helmholtz FMM solvers."""

from __future__ import annotations

from ._fft import (
    build_fft_batch_schedule,
    fft_235_batch_kernel,
    fft_235_row_sub,
    get_fft_batch_kernel,
    get_fft_row_sub,
)
from ._poly_common import (
    apply_wideband_c_schedule,
    build_wideband_schedule,
    compile_wideband_c_kernel,
    l2l_shift_mul_kernel,
    m2m_shift_accum_kernel,
)
from ._runtime import (
    WIDEBAND_EXTRA_CFLAGS,
    VerifiedLooptyManifest,
    apply_num_threads,
    compile_wideband_stage_bundle,
    distinct_grad_buffers,
    run_fft_235_batch,
)
from .common import (
    WidebandDTypeLike,
    WidebandHelmholtzBase,
    build_adaptive_tree_pair_dict,
    build_list1_csr,
    compute_bounding_box,
    group_pairs_by_level_csr,
    make_readonly,
    normalize_dipoles_dim,
    normalize_points_dim,
    prepare_direct_inputs,
    resolve_wideband_dtype,
    rows_view,
    validate_wideband_config,
)


__all__ = [
    "WIDEBAND_EXTRA_CFLAGS",
    "VerifiedLooptyManifest",
    "WidebandDTypeLike",
    "WidebandHelmholtzBase",
    "apply_num_threads",
    "apply_wideband_c_schedule",
    "build_adaptive_tree_pair_dict",
    "build_fft_batch_schedule",
    "build_list1_csr",
    "build_wideband_schedule",
    "compile_wideband_c_kernel",
    "compile_wideband_stage_bundle",
    "compute_bounding_box",
    "distinct_grad_buffers",
    "fft_235_batch_kernel",
    "fft_235_row_sub",
    "get_fft_batch_kernel",
    "get_fft_row_sub",
    "group_pairs_by_level_csr",
    "l2l_shift_mul_kernel",
    "m2m_shift_accum_kernel",
    "make_readonly",
    "normalize_dipoles_dim",
    "normalize_points_dim",
    "prepare_direct_inputs",
    "resolve_wideband_dtype",
    "rows_view",
    "run_fft_235_batch",
    "validate_wideband_config",
]
