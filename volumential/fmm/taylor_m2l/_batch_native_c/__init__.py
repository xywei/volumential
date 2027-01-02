# SPDX-License-Identifier: MIT
# ruff: noqa: F401
"""Batched multi-RHS Native-C backend for :class:`TaylorM2LFarFieldEngine`."""

from __future__ import annotations

from typing import Any

from volumential.fmm.taylor_m2l._batch_native_c import (
    _bundle,
    _executors_far,
    _executors_pde,
    _kernels_far,
)
from volumential.fmm.taylor_m2l._batch_native_c._bundle import (
    _BATCH,
    all_taylor_batch_native_c_schedules,
    clear_taylor_batch_native_c_cache,
)
from volumential.fmm.taylor_m2l._batch_native_c._executors_far import (
    run_taylor_level_monomial_exp_m2l_batch_native_c,
    run_taylor_level_svd_m2l_batch_native_c,
    run_taylor_solve_batch_native_c,
)
from volumential.fmm.taylor_m2l._batch_native_c._executors_pde import (
    decode_pde_u_h_batch_native_c,
    encode_pde_src_modes_batch_native_c,
    eval_pde_direct_batch_native_c,
)
from volumential.fmm.taylor_m2l._batch_native_c._kernels_far import (
    taylor_batch_extract_modes_scaled_to_k_minor_cpu_kernel,
    taylor_batch_extract_modes_to_k_minor_cpu_kernel,
    taylor_batch_gather_to_k_major_cpu_kernel,
    taylor_batch_pack_leading_perm_cpu_kernel,
    taylor_batch_pack_trailing_perm_cpu_kernel,
    taylor_batch_transpose_cpu_kernel,
    taylor_batch_unpack_leading_perm_cpu_kernel,
)


_BATCH_ALIASES: dict[str, tuple[str, ...]] = {
    "gather_leaf": ("gather_box_weights",),
    "scatter_pot": ("scatter_pot",),
    "p2m": ("p2m", "p2m_tiled"),
    "wh_fwd": ("octant_wh_fwd",),
    "m2m": ("m2m_apply_wh", "m2m_apply_wh_tiled"),
    "l2l": ("l2l_apply_wh",),
    "wh_bwd": ("octant_wh_bwd",),
    "l2p": ("l2p", "l2p_tiled"),
    "sparse": ("sparse_apply", "sparse_apply_tiled"),
    "t2e_rad": ("t2e_radial_cone", "t2e_radial_cone_tiled"),
    "t2e_az": ("t2e_azimuthal", "t2e_azimuthal_tiled", "t2e_azimuthal_k_tiled"),
    "e2e_precomp": (
        "e2e_precomp_csr", "e2e_precomp_csr_tiled", "e2e_precomp_csr_tail_tiled"
    ),
    "e2e_fp16": (
        "e2e_precomp_fp16_csr", "e2e_precomp_fp16_csr_tiled",
        "e2e_precomp_fp16_csr_tail_tiled",
    ),
    "monopole": ("monopole_csr",),
    "e2e_merge": ("e2e_merge", "e2e_merge_tiled"),
    "e2e_split_z": ("e2e_split_z", "e2e_split_z_tiled"),
    "e2e_split_y": ("e2e_split_y", "e2e_split_y_tiled"),
    "e2t_az": ("e2t_azimuthal", "e2t_azimuthal_tiled"),
    "e2t_rad": ("e2t_radial_cone", "e2t_radial_cone_tiled"),
    "dense": ("dense_matvec", "dense_matvec_tiled"),
    "svd_m2l": ("svd_m2l_csr", "svd_m2l_csr_tiled"),
    "list34": ("list34_csr",),
    "parity": ("parity_matvec", "parity_matvec_tiled"),
    "parity_bscale": ("parity_matvec_box_scale", "parity_matvec_bscale_tiled"),
    "butterfly": ("octant_butterfly_scatter", "octant_butterfly_tiled"),
    "box_disp_mass": ("box_disp_mass",),
    "add_disp": ("add_disp",),
    "orbit_pack": ("orbit_pack_src", "orbit_pack_tiled"),
    "orbit_apply": (
        "orbit_apply_scatter", "orbit_apply_tiled", "orbit_apply_tail_tiled"
    ),
    "svd_proj": ("svd_proj", "svd_proj_tiled", "svd_proj_tail_tiled"),
    "stream_step": ("stream_step", "stream_step_tiled", "stream_step_tail_tiled"),
    "compressed_l1": (
        "compressed_list1_csr", "compressed_list1_csr_tiled",
        "compressed_list1_csr_tail_tiled",
    ),
}
_ALIASES: dict[str, Any] = {
    "taylor_batch_pack_leading_cpu_kernel": taylor_batch_transpose_cpu_kernel,
    "taylor_batch_unpack_leading_cpu_kernel": taylor_batch_transpose_cpu_kernel,
    "taylor_batch_extract_modes_cpu_kernel": (
        taylor_batch_extract_modes_to_k_minor_cpu_kernel
    ),
    **{
        f"taylor_batch_{s}_cpu_kernel": _BATCH[k][0]
        for k, stems in _BATCH_ALIASES.items() for s in stems
    },
}
_SUBS = (_bundle, _executors_far, _executors_pde, _kernels_far)
__all__ = sorted(  # noqa: PLE0605
    [
        k for k in globals()
        if not k.startswith("_") and k not in ("annotations", "Any")
    ]
    + list(_ALIASES)
)


def __getattr__(name: str) -> Any:
    """Resolve backward-compatible batched kernel and internal aliases."""
    if name in _ALIASES:
        return _ALIASES[name]
    for mod in _SUBS:
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return module attributes including backward-compatible aliases."""
    return sorted({*globals(), *__all__})
