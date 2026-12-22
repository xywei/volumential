# SPDX-License-Identifier: MIT
"""PDE-conforming and modal-compressed leaf-stage acceleration subpackage.

Exports configuration, basis helpers, Loopty 0.9/0.10 OpenCL kernels/schedules, and
the unified Sumpy/FMMLib PDE-conforming engines:

- :mod:`volumential.fmm.pde_conforming.config`
- :mod:`volumential.fmm.pde_conforming.basis`
- :mod:`volumential.fmm.pde_conforming.kernels`
- :mod:`volumential.fmm.pde_conforming.engine`
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "select_chebyshev_mode_indices": (
        "volumential.fmm.pde_conforming.basis",
        "select_chebyshev_mode_indices",
    ),
    "PDEConformingConfig": (
        "volumential.fmm.pde_conforming.config",
        "PDEConformingConfig",
    ),
    "normalize_pde_conforming_config": (
        "volumential.fmm.pde_conforming.config",
        "normalize_pde_conforming_config",
    ),
    "resolve_orbit_svd_tol": (
        "volumential.fmm.pde_conforming.config",
        "resolve_orbit_svd_tol",
    ),
    "select_fmm_order": (
        "volumential.fmm.pde_conforming.config",
        "select_fmm_order",
    ),
    "select_list4_upsampling": (
        "volumential.fmm.pde_conforming.config",
        "select_list4_upsampling",
    ),
    "BasePDEConformingEngine": (
        "volumential.fmm.pde_conforming.engine",
        "BasePDEConformingEngine",
    ),
    "FMMLibPDEConformingEngine": (
        "volumential.fmm.pde_conforming.engine",
        "FMMLibPDEConformingEngine",
    ),
    "PDEConformingBoxcodeEngine": (
        "volumential.fmm.pde_conforming.engine",
        "PDEConformingBoxcodeEngine",
    ),
}

for _kname in (
    "pde_box_disp_mass",
    "pde_box_disp_mass_batch",
    "pde_box_disp_mass_batch_schedule",
    "pde_box_disp_mass_schedule",
    "pde_compressed_list1_add_disp",
    "pde_compressed_list1_add_disp_batch",
    "pde_compressed_list1_add_disp_batch_schedule",
    "pde_compressed_list1_add_disp_schedule",
    "pde_compressed_list1_csr",
    "pde_compressed_list1_csr_schedule",
    "pde_compressed_list1_local_gpu",
    "pde_compressed_list1_local_gpu_schedule",
    "pde_direct_add_l2p",
    "pde_direct_add_l2p_batch",
    "pde_direct_add_l2p_batch_schedule",
    "pde_direct_add_l2p_schedule",
    "pde_extract_modes",
    "pde_extract_modes_batch_box_scale",
    "pde_extract_modes_batch_box_scale_schedule",
    "pde_extract_modes_schedule",
    "pde_gather_scale_slice",
    "pde_gather_scale_slice_batch",
    "pde_gather_scale_slice_batch_schedule",
    "pde_gather_scale_slice_schedule",
    "pde_octant_butterfly_scatter",
    "pde_octant_butterfly_scatter_batch",
    "pde_octant_butterfly_scatter_batch_schedule",
    "pde_octant_butterfly_scatter_schedule",
    "pde_orbit_list1_batch_csr_cpu",
    "pde_orbit_list1_batch_csr_cpu_schedule",
    "pde_orbit_list1_batch_csr_gpu",
    "pde_orbit_list1_batch_csr_gpu_schedule",
    "pde_orbit_list1_batch_outer_gpu",
    "pde_orbit_list1_batch_outer_gpu_schedule",
    "pde_orbit_list1_batch_svd_project",
    "pde_orbit_list1_batch_svd_project_schedule",
    "pde_orbit_list1_batch_svd_reconstruct",
    "pde_orbit_list1_batch_svd_reconstruct_schedule",
    "pde_orbit_list1_batch_tiled",
    "pde_orbit_list1_batch_tiled_schedule",
    "pde_parity_matvec",
    "pde_parity_matvec_box_scale",
    "pde_parity_matvec_box_scale_schedule",
    "pde_parity_matvec_out_scale",
    "pde_parity_matvec_out_scale_schedule",
    "pde_parity_matvec_schedule",
    "pde_stream_case_list1_batch_tiled",
    "pde_stream_case_list1_batch_tiled_schedule",
    "run_orbit_resident_list1_batch",
):
    _LAZY_EXPORTS[_kname] = ("volumential.fmm.pde_conforming.kernels", _kname)

__all__ = [
    "BasePDEConformingEngine",
    "FMMLibPDEConformingEngine",
    "PDEConformingBoxcodeEngine",
    "PDEConformingConfig",
    "normalize_pde_conforming_config",
    "pde_box_disp_mass",
    "pde_box_disp_mass_batch",
    "pde_box_disp_mass_batch_schedule",
    "pde_box_disp_mass_schedule",
    "pde_compressed_list1_add_disp",
    "pde_compressed_list1_add_disp_batch",
    "pde_compressed_list1_add_disp_batch_schedule",
    "pde_compressed_list1_add_disp_schedule",
    "pde_compressed_list1_csr",
    "pde_compressed_list1_csr_schedule",
    "pde_compressed_list1_local_gpu",
    "pde_compressed_list1_local_gpu_schedule",
    "pde_direct_add_l2p",
    "pde_direct_add_l2p_batch",
    "pde_direct_add_l2p_batch_schedule",
    "pde_direct_add_l2p_schedule",
    "pde_extract_modes",
    "pde_extract_modes_batch_box_scale",
    "pde_extract_modes_batch_box_scale_schedule",
    "pde_extract_modes_schedule",
    "pde_gather_scale_slice",
    "pde_gather_scale_slice_batch",
    "pde_gather_scale_slice_batch_schedule",
    "pde_gather_scale_slice_schedule",
    "pde_octant_butterfly_scatter",
    "pde_octant_butterfly_scatter_batch",
    "pde_octant_butterfly_scatter_batch_schedule",
    "pde_octant_butterfly_scatter_schedule",
    "pde_orbit_list1_batch_csr_cpu",
    "pde_orbit_list1_batch_csr_cpu_schedule",
    "pde_orbit_list1_batch_csr_gpu",
    "pde_orbit_list1_batch_csr_gpu_schedule",
    "pde_orbit_list1_batch_outer_gpu",
    "pde_orbit_list1_batch_outer_gpu_schedule",
    "pde_orbit_list1_batch_svd_project",
    "pde_orbit_list1_batch_svd_project_schedule",
    "pde_orbit_list1_batch_svd_reconstruct",
    "pde_orbit_list1_batch_svd_reconstruct_schedule",
    "pde_orbit_list1_batch_tiled",
    "pde_orbit_list1_batch_tiled_schedule",
    "pde_parity_matvec",
    "pde_parity_matvec_box_scale",
    "pde_parity_matvec_box_scale_schedule",
    "pde_parity_matvec_out_scale",
    "pde_parity_matvec_out_scale_schedule",
    "pde_parity_matvec_schedule",
    "pde_stream_case_list1_batch_tiled",
    "pde_stream_case_list1_batch_tiled_schedule",
    "resolve_orbit_svd_tol",
    "run_orbit_resident_list1_batch",
    "select_chebyshev_mode_indices",
    "select_fmm_order",
    "select_list4_upsampling",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve public ``volumential.fmm.pde_conforming`` exports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    """Return module attributes including lazily exported symbols."""
    return sorted({*globals(), *__all__})
