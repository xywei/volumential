# SPDX-License-Identifier: MIT
"""Layer-0 OpenCL device runtime and generic tensor/particle primitives.

Zero FMM, DMK, or near-field table logic lives here; wranglers, DMK, and
examples import shared OpenCL array/timing/device utilities and Loopty
tensor primitives from this package.
"""

from __future__ import annotations

import importlib
from typing import Any


_DEVICE_EXPORTS = (
    "DEFAULT_GPU_WG_SIZE",
    "SumpyTimingFuture",
    "_array_layout_cache_token",
    "_queue_from_array_like",
    "_resolve_queue",
    "arrays_overlap",
    "attach_event",
    "collect_events",
    "create_fp64_context",
    "device_supports_fp64",
    "direct_self_map",
    "ensure_contiguous_device",
    "inverse_id_map",
    "level_to_rscale",
    "make_stage_timer",
    "require_cl_array",
    "resolve_transform_kind",
    "select_fp64_device",
    "to_device",
    "to_host",
    "tree_order_self_map",
)

_SCHEDULE_EXPORTS = (
    "compute_degree_bucket_edges",
    "iter_csr_degree_buckets",
    "next_pow2_at_least",
    "parallel_1d",
    "parallel_2d",
    "select_1d_schedule",
    "select_2d_schedule",
)

_TENSOR_OPS_EXPORTS = (
    "contains_nonfinite",
    "contract_axis",
    "contract_axis_kernel",
    "contract_axis_schedule",
    "copy_2d_contiguous",
    "copy_2d_contiguous_kernel",
    "copy_2d_contiguous_schedule",
    "count_indexed_mismatch",
    "count_indexed_mismatch_kernel",
    "count_indexed_mismatch_schedule",
    "count_nonfinite_kernel",
    "count_nonfinite_schedule",
    "count_out_of_range",
    "count_out_of_range_kernel",
    "count_out_of_range_schedule",
    "expand_csr_row_ids",
    "expand_csr_row_ids_kernel",
    "expand_csr_row_ids_schedule",
    "gather_boxes",
    "gather_boxes_kernel",
    "gather_boxes_schedule",
    "gather_leaf_particles",
    "gather_leaf_particles_kernel",
    "gather_leaf_particles_schedule",
    "gather_leaf_particles_weighted_kernel",
    "invert_permutation",
    "invert_permutation_kernel",
    "invert_permutation_schedule",
    "modulo_int",
    "modulo_int_kernel",
    "modulo_int_schedule",
    "permute_leaf_dofs",
    "permute_leaf_factored_kernel",
    "permute_leaf_factored_schedule",
    "permute_leaf_local_kernel",
    "permute_leaf_local_schedule",
    "scatter_add_leaf_particles",
    "scatter_add_leaf_particles_kernel",
    "scatter_add_leaf_particles_schedule",
    "scatter_boxes",
    "scatter_boxes_kernel",
    "scatter_boxes_schedule",
    "tensor_contract_nd",
)

_PRECISION_EXPORTS = (
    "AUTO_FP32_MAX_EPS",
    "AUTO_FP64_MAX_EPS",
    "DEFAULT_PRECISION_POLICY",
    "FP16_MAX_NORMAL",
    "FP16_MIN_NORMAL",
    "FP32_MAX_NORMAL",
    "FP32_MIN_NORMAL",
    "VALID_PRECISION_MODES",
    "DynamicRangeCheck",
    "PrecisionMode",
    "PrecisionPolicy",
    "PrecisionReport",
    "PrecisionStageError",
    "PrecisionTier",
    "PrecisionTrace",
    "ResolvedPrecisionMode",
    "compute_stage_rel_l2",
    "device_supports_fp16",
    "per_box_rescale",
    "per_box_rescale_device",
    "per_box_unscale",
    "per_box_unscale_device",
    "resolve_precision",
    "select_precision",
)

_NATIVE_C_EXPORTS = (
    "VALID_CPU_BACKENDS",
    "CPUBackend",
    "CompilerCapabilities",
    "NativeCKernel",
    "NativeCUnavailableError",
    "cached_native_c_kernel",
    "clear_native_c_cache",
    "compile_native_c_kernel",
    "compile_native_c_schedule",
    "contract_axis_native_c",
    "contract_axis_native_c_schedule",
    "copy_2d_contiguous_native_c",
    "find_c_compiler",
    "gather_boxes_native_c",
    "gather_leaf_particles_native_c",
    "gather_unpack_fp16_boxes_native_c",
    "native_c_available",
    "native_c_cache_dir",
    "normalize_cpu_backend",
    "per_box_rescale_native_c",
    "per_box_unscale_native_c",
    "probe_c_compiler",
    "scatter_add_leaf_particles_native_c",
    "scatter_boxes_native_c",
    "tensor_contract_nd_native_c",
    "transpose_2d_native_c",
)

_NATIVE_COMPILE_EXPORTS = (
    "DEFAULT_CC_ENV_VARS",
    "DEFAULT_OPENMP_FAST_FLAGS",
    "DEFAULT_OPENMP_UNROLL_FLAGS",
    "CachedNativeLibrary",
    "NativeLibraryInfo",
    "as_f64_ptr",
    "as_i32_ptr",
    "as_i64_ptr",
    "as_u8_ptr",
    "compile_and_load_c99_library",
    "compiler_version_banner",
    "cpu_isa_fingerprint",
    "find_c99_compiler",
    "is_trusted_cache_dir",
    "is_trusted_shared_lib",
    "private_native_cache_dir",
    "probe_c99_compiler",
)

_DEVICE_TRAVERSAL_EXPORTS = (
    "BrickLocalTraversal",
    "ColleagueTable",
    "CooperativeEvalResult",
    "DeviceBackend",
    "DeviceCooperativeDualTree",
    "DeviceTraversalMode",
    "DeviceTree",
    "DeviceTreeBuilder",
    "ResolvedDeviceBackend",
    "build_colleague_table",
    "build_device_traversal_plan",
    "build_device_tree",
    "cooperative_dual_tree_eval",
    "detect_device_primitives",
    "device_exclusive_scan",
    "device_radix_sort_pairs",
    "extract_brick_local_traversal",
    "resolve_device_backend",
)

_LAZY_ATTRS: dict[str, str] = {
    **dict.fromkeys(_DEVICE_EXPORTS, "volumential._runtime.device"),
    **dict.fromkeys(
        _DEVICE_TRAVERSAL_EXPORTS, "volumential._runtime.device_traversal"
    ),
    **dict.fromkeys(_NATIVE_C_EXPORTS, "volumential._runtime.native_c_backend"),
    **dict.fromkeys(
        _NATIVE_COMPILE_EXPORTS, "volumential._runtime.native_compile"
    ),
    **dict.fromkeys(_PRECISION_EXPORTS, "volumential._runtime.precision"),
    **dict.fromkeys(_SCHEDULE_EXPORTS, "volumential._runtime.schedule"),
    **dict.fromkeys(_TENSOR_OPS_EXPORTS, "volumential._runtime.tensor_ops"),
}

__all__ = sorted(n for n in _LAZY_ATTRS if not n.startswith("_"))  # noqa: PLE0605


def __getattr__(name: str) -> Any:
    """Lazily resolve Layer-0 runtime exports."""
    mod_name = _LAZY_ATTRS.get(name)
    if mod_name is not None:
        val = getattr(importlib.import_module(mod_name), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy re-exports."""
    return sorted(set(globals()) | set(__all__))
