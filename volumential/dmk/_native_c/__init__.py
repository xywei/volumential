# SPDX-License-Identifier: MIT
"""Loopty Native-C AVX-512 CPU execution engine for :mod:`volumential.dmk`.

Compiles and runs DMK's verified :mod:`loopty` ``@kernel`` definitions
directly on host NumPy arrays via :mod:`volumential._runtime.native_c_backend`
(zero PyOpenCL launches, zero ``cl_mem`` copies, OpenMP + AVX-512 SIMD).
"""

from __future__ import annotations

import contextlib
from collections.abc import (
    Sequence,  # noqa: F401 (get_type_hints on rebound exports)
)
from typing import TYPE_CHECKING, Any  # noqa: F401 (get_type_hints on rebound exports)

import numpy as np  # noqa: F401 (get_type_hints on rebound exports)

from volumential.dmk._native_c._host_helpers import (
    _coerce_to_tree_host as _coerce_to_tree_host,
    _dump_proxy_host as _dump_proxy_host,
    _eval_proxy2pw_host as _eval_proxy2pw_host,
    _eval_pw2proxy_host as _eval_pw2proxy_host,
    _gather_proxy_host as _gather_proxy_host,
    _is_cl_array as _is_cl_array,
    _load_leaf_chunk_host as _load_leaf_chunk_host,
    _octant_coarsen_3d_host as _octant_coarsen_3d_host,
    _octant_refine_3d_host as _octant_refine_3d_host,
    _require_pyopencl_array as _require_pyopencl_array,
    _scatter_proxy_host as _scatter_proxy_host,
)
from volumential.dmk._native_c._kernels import (
    _alloc_buf as _alloc_buf,
    _csr_sog_axis_knl as _csr_sog_axis_knl,
    _csr_sog_reduce_knl as _csr_sog_reduce_knl,
    _gather_octant_leaves_knl as _gather_octant_leaves_knl,
    _gather_octants_knl as _gather_octants_knl,
    _laplacian_knl as _laplacian_knl,
    _pw_axis_shift_knl as _pw_axis_shift_knl,
    _pw_axis_shift_symbol_knl as _pw_axis_shift_symbol_knl,
    _pw_colleague_knl as _pw_colleague_knl,
    _real_contract_last_knl as _real_contract_last_knl,
    _real_contract_mid_knl as _real_contract_mid_knl,
    _scaled_add_knl as _scaled_add_knl,
    _scatter_octant_leaves_knl as _scatter_octant_leaves_knl,
    _scatter_octants_knl as _scatter_octants_knl,
    _scatter_pack_fp16_knl as _scatter_pack_fp16_knl,
    _sog_reduce_knl as _sog_reduce_knl,
    _sog_self_fused_knl as _sog_self_fused_knl,
    _sog_sweep_knl as _sog_sweep_knl,
    _sym_p2pw_ax0_knl as _sym_p2pw_ax0_knl,
    _sym_p2pw_ax21_knl as _sym_p2pw_ax21_knl,
    _sym_p2pw_planar_knl as _sym_p2pw_planar_knl,
    _sym_p2pw_real_half_knl as _sym_p2pw_real_half_knl,
    _sym_pw2p_ax0_knl as _sym_pw2p_ax0_knl,
    _sym_pw2p_ax12_knl as _sym_pw2p_ax12_knl,
    _sym_pw2p_full_knl as _sym_pw2p_full_knl,
    _sym_pw2p_half_real_knl as _sym_pw2p_half_real_knl,
    _to_host_opt as _to_host_opt,
    _to_host_opt_tuple as _to_host_opt_tuple,
    _to_host_tuple as _to_host_tuple,
)
from volumential.dmk._native_c._ops import (
    _run_chunked_sog_sweeps_native_c as _run_chunked_sog_sweeps_native_c,
    box_dmk_apply_laplacian_tail_native_c,
    box_dmk_csr_sog_native_c,
    box_dmk_directional_sog_native_c,
    box_dmk_sog_self_native_c,
    dmk_real_contract_axis_native_c,
    dmk_sym_proxy2pw_3d_native_c,
    dmk_sym_pw2proxy_3d_native_c,
    pw_colleague_translate_native_c,
    pw_directional_colleague_translate_native_c,
)
from volumential.dmk._native_c._solver import eval_dmk_solver_native_c
from volumential.dmk._native_c._state import (
    _BoxDMKLocalNativeCState as _BoxDMKLocalNativeCState,
    _DMKNativeCState as _DMKNativeCState,
    _get_box_dmk_local_native_c_state as _get_box_dmk_local_native_c_state,
    _get_dmk_native_c_state as _get_dmk_native_c_state,
    _LevelPWHost as _LevelPWHost,
    _mirror_pw_plan as _mirror_pw_plan,
    _OctantLevelHost as _OctantLevelHost,
    _PWCSRChunkHost as _PWCSRChunkHost,
    _PWSlabHost as _PWSlabHost,
    eval_box_dmk_local_native_c,
)


if TYPE_CHECKING:
    import pyopencl.array as cla  # noqa: F401


__all__ = [
    "box_dmk_apply_laplacian_tail_native_c",
    "box_dmk_csr_sog_native_c",
    "box_dmk_directional_sog_native_c",
    "box_dmk_sog_self_native_c",
    "dmk_real_contract_axis_native_c",
    "dmk_sym_proxy2pw_3d_native_c",
    "dmk_sym_pw2proxy_3d_native_c",
    "eval_box_dmk_local_native_c",
    "eval_dmk_solver_native_c",
    "pw_colleague_translate_native_c",
    "pw_directional_colleague_translate_native_c",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
