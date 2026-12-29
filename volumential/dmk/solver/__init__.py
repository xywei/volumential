# SPDX-License-Identifier: MIT
"""Device-resident multilevel DMK boxtree solver powered by ``loopty 0.8`` kernels.

Implements :class:`DMKBoxTreeSolver`, a Dual-Space Multilevel Kernel-Splitting
(DMK) solver operating directly on Volumential's :class:`boxtree.Tree`
(uniform or 2:1 graded adaptive boxtrees in 2D and 3D) for both scalar
(Laplace, Yukawa, Helmholtz) and vector/dyadic (Stokes, Maxwell) kernels."""

from __future__ import annotations

import contextlib

from volumential.dmk.solver._device_cache import (
    _CTX_DEV_CACHE as _CTX_DEV_CACHE,
    _SMALL_TREE_LEAF_THRESHOLD as _SMALL_TREE_LEAF_THRESHOLD,
    _cached_1d_transfer_mats as _cached_1d_transfer_mats,
    _cached_p2pw_1d_dev as _cached_p2pw_1d_dev,
    _cached_p2pw_1d_mats as _cached_p2pw_1d_mats,
    _cached_q_quad_1d as _cached_q_quad_1d,
    _cached_shift_one_dev as _cached_shift_one_dev,
    _cached_shifts_1d as _cached_shifts_1d,
    _cached_shifts_1d_dev as _cached_shifts_1d_dev,
    _cached_sym_pw_real_mats_dev as _cached_sym_pw_real_mats_dev,
    _const_i32_dev as _const_i32_dev,
    _ctx_dev_bucket as _ctx_dev_bucket,
    _detect_contiguous_slot_slice as _detect_contiguous_slot_slice,
    _is_cl_array as _is_cl_array,
    _proxy_nodes_1d as _proxy_nodes_1d,
    _require_pyopencl as _require_pyopencl,
    _require_pyopencl_tools as _require_pyopencl_tools,
    _upload_2d_with_t_cache as _upload_2d_with_t_cache,
    _upload_host as _upload_host,
    _upload_pair_sids_1d as _upload_pair_sids_1d,
    _upload_split_neighbors as _upload_split_neighbors,
)
from volumential.dmk.solver._plans import (
    DMKKernelProtocol,
    _build_cartesian_neighbors as _build_cartesian_neighbors,
    _build_leaf_gather_indices as _build_leaf_gather_indices,
    _build_list1_leaf_pairs as _build_list1_leaf_pairs,
    _dedup_shared_parent_devs as _dedup_shared_parent_devs,
    _default_workspace_bytes as _default_workspace_bytes,
    _find_colleagues_at_level as _find_colleagues_at_level,
    _LevelPWPlan as _LevelPWPlan,
    _normalize_kernel_eval as _normalize_kernel_eval,
    _OctantLevelMap as _OctantLevelMap,
    _PWCSRChunkPlan as _PWCSRChunkPlan,
    _PWSlabPlan as _PWSlabPlan,
    _resolve_plan_pw_grid as _resolve_plan_pw_grid,
    _resolve_plan_sigma as _resolve_plan_sigma,
    _try_build_directional_neighbors as _try_build_directional_neighbors,
    _try_build_leaf_gather_indices_device as _try_build_leaf_gather_indices_device,
    _try_hermitian_halfspace_axis as _try_hermitian_halfspace_axis,
)
from volumential.dmk.solver.core import DMKBoxTreeSolver


__all__ = [
    "DMKBoxTreeSolver",
    "DMKKernelProtocol",
]

for _export_name in (
    *__all__,
    "_LevelPWPlan",
    "_OctantLevelMap",
    "_PWCSRChunkPlan",
    "_PWSlabPlan",
):
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
