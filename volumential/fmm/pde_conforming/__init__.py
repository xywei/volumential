# SPDX-License-Identifier: MIT
"""PDE-conforming and modal-compressed leaf-stage acceleration subpackage.

Exports configuration, basis helpers, Loopty 0.9/0.10 OpenCL kernels/schedules, and
the unified Sumpy/FMMLib PDE-conforming engines:

- :mod:`volumential.fmm.pde_conforming.config`
- :mod:`volumential.fmm.pde_conforming.basis`
- :mod:`volumential.fmm.pde_conforming.kernels`
- :mod:`volumential.fmm.pde_conforming.engine`
"""

from volumential.fmm.pde_conforming.basis import select_chebyshev_mode_indices
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
    normalize_pde_conforming_config,
)
from volumential.fmm.pde_conforming.engine import (
    BasePDEConformingEngine,
    FMMLibPDEConformingEngine,
    PDEConformingBoxcodeEngine,
)
from volumential.fmm.pde_conforming.kernels import (
    pde_box_disp_mass,
    pde_box_disp_mass_schedule,
    pde_compressed_list1_add_disp,
    pde_compressed_list1_add_disp_schedule,
    pde_compressed_list1_csr,
    pde_compressed_list1_csr_schedule,
    pde_compressed_list1_local_gpu,
    pde_compressed_list1_local_gpu_schedule,
    pde_direct_add_l2p,
    pde_direct_add_l2p_schedule,
    pde_extract_modes,
    pde_extract_modes_schedule,
    pde_gather_scale_slice,
    pde_gather_scale_slice_schedule,
    pde_octant_butterfly_scatter,
    pde_octant_butterfly_scatter_schedule,
    pde_parity_matvec,
    pde_parity_matvec_box_scale,
    pde_parity_matvec_box_scale_schedule,
    pde_parity_matvec_out_scale,
    pde_parity_matvec_out_scale_schedule,
    pde_parity_matvec_schedule,
)

__all__ = [
    "BasePDEConformingEngine",
    "FMMLibPDEConformingEngine",
    "PDEConformingBoxcodeEngine",
    "PDEConformingConfig",
    "normalize_pde_conforming_config",
    "pde_box_disp_mass",
    "pde_box_disp_mass_schedule",
    "pde_compressed_list1_add_disp",
    "pde_compressed_list1_add_disp_schedule",
    "pde_compressed_list1_csr",
    "pde_compressed_list1_csr_schedule",
    "pde_compressed_list1_local_gpu",
    "pde_compressed_list1_local_gpu_schedule",
    "pde_direct_add_l2p",
    "pde_direct_add_l2p_schedule",
    "pde_extract_modes",
    "pde_extract_modes_schedule",
    "pde_gather_scale_slice",
    "pde_gather_scale_slice_schedule",
    "pde_octant_butterfly_scatter",
    "pde_octant_butterfly_scatter_schedule",
    "pde_parity_matvec",
    "pde_parity_matvec_box_scale",
    "pde_parity_matvec_box_scale_schedule",
    "pde_parity_matvec_out_scale",
    "pde_parity_matvec_out_scale_schedule",
    "pde_parity_matvec_schedule",
    "select_chebyshev_mode_indices",
]
