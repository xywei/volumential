# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Native Loopty 6-directional diagonal exponential M2L (3D Laplace/Yukawa)."""

from __future__ import annotations

import contextlib
import importlib
import logging
from typing import Any


logger = logging.getLogger(__name__)
_P = "volumential.fmm.exp_m2l"
_K_PUB = tuple(
    f"exp_{b}_{s}" for b in (
        "e2e_csr", "e2e_fp16_csr", "e2e_merge", "e2e_split_y", "e2e_split_z",
        "e2l_azimuthal", "e2l_radial", "l2l_apply_wh", "l2p_volume", "list34_csr",
        "m2e_azimuthal", "m2e_radial", "m2m_apply_wh", "octant_wh_backward",
        "octant_wh_forward", "p2m_volume", "wigner_rotate",
    ) for s in ("kernel", "schedule")
)
_ALL_SET = frozenset((
    *_K_PUB, "AUTO_EXP_RSR_ORDER_THRESHOLD", "CONE_NAMES", "ExpM2LConfig",
    "ExpM2LFarFieldEngine", "ExpM2LPDEConformingEngine", "ExpM2LQuadratureRule",
    "ExpRSROperators", "M2EE2LOperators", "apply_exp_rsr_l2l_numpy",
    "apply_exp_rsr_m2m_numpy", "build_exp_m2l_quadrature",
    "build_exp_rsr_m2m_operators", "build_m2e_e2l_operators",
    "build_octant_m2m_matrix", "build_wigner_axis_rotations",
    "canonical_list2_cone_tables", "classify_list2_offset",
    "eval_real_spherical_harmonics", "eval_regular_solid_harmonics",
    "eval_singular_solid_harmonics", "l2p_particles_exp", "make_exp_m2l_solver",
    "p2m_particles_exp", "resolve_exp_m2m_mode", "select_exp_m2l_order",
))
__all__ = [n for n in sorted(_ALL_SET) if n]
_LAZY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("volumential._runtime.native_c_backend", ("CPUBackend",)),
    ("volumential._runtime.precision", ("PrecisionPolicy",)),
    ("volumential.fmm.pde_conforming.config", ("PDEConformingConfig",)),
    (f"{_P}.harmonics", (
        "_pack_wigner_block_diag", "_scaled_spherical_in_ratio",
        "_scaled_spherical_kn_ratio", "_sh_mode_parities", "_walsh_hadamard_8",
        "build_wigner_axis_rotations", "eval_real_spherical_harmonics",
        "eval_regular_solid_harmonics", "eval_singular_solid_harmonics",
        "l2p_particles_exp", "p2m_particles_exp",
    )),
    (f"{_P}.operators", (
        "M2EE2LOperators", "_scaled_hyperbolic_pnm_table", "build_m2e_e2l_operators",
    )),
    (f"{_P}.quadrature", (
        "_CONE_AXIS", "_CONE_SIGN", "_PRECOMPUTED_LAPLACE_GGQ", "CONE_NAMES",
        "ExpM2LQuadratureRule", "_build_exp_m2l_quadrature_cached",
        "_build_yukawa_radial_rule", "_offset_to_local_frame",
        "_pick_azimuthal_rings_yukawa", "build_exp_m2l_quadrature",
        "canonical_list2_cone_tables", "classify_list2_offset",
        "select_exp_m2l_order",
    )),
    (f"{_P}.rsr", (
        "_EXP_RSR_BETA_DIAG", "_EXP_RSR_R_DIAG", "AUTO_EXP_RSR_ORDER_THRESHOLD",
        "ExpRSROperators", "_apply_csr_batched", "_build_cyclic_c_prime_csr",
        "_build_cyclic_gpu_2d_tables", "_build_exp_rsr_ops_cached",
        "_build_octant_m2m_cached", "_compute_exp_z_shift_block",
        "_pack_csr_blocks_exp", "_precompute_yukawa_gaunt_basis",
        "_wigner_dy_exp_block_cached", "apply_exp_rsr_l2l_numpy",
        "apply_exp_rsr_m2m_numpy", "build_exp_rsr_m2m_operators",
        "build_octant_m2m_matrix", "resolve_exp_m2m_mode",
    )),
    (f"{_P}._engine_setup", ("_ExpM2LTreeIndepProxy", "_LevelExpansionList")),
    (f"{_P}.engine", ("ExpM2LFarFieldEngine", "make_exp_m2l_solver")),
    (f"{_P}.pde_conforming", ("ExpM2LPDEConformingEngine",)),
    (f"{_P}.plans", (
        "ExpM2LConfig", "_build_level_m2l_plan", "_build_merge_shift_y_plan",
        "_build_merge_shift_z_plan", "_DirectConeCSR", "_HostTimingFuture",
        "_LevelHierarchyPlan", "_LevelM2LDeviceOps", "_LevelM2LPlan",
        "_List34LevelPlan", "_MergeShiftYPlan", "_MergeShiftZPlan",
        "_upload_level_m2l_ops",
    )),
)
_LAZY_EXPORTS = {s: m for m, syms in _LAZY_GROUPS for s in syms}
_K_PFX = ("exp_", "_exp_", "n_", "k_", "T_")
_K_EXACT = frozenset((
    "_COMPILED_CACHE", "_launch_2d", "_run_e2e_csr", "_unpack_fp16_expr",
    "pairs", "ring_modes",
))


def __getattr__(name: str) -> Any:
    """Lazily resolve heavy engine, plan, and Loopty kernel exports."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None and (name in _K_EXACT or name.startswith(_K_PFX)):
        mod_name = f"{_P}.kernels"
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    obj = getattr(importlib.import_module(mod_name), name)
    if name in _ALL_SET and getattr(obj, "__module__", "").startswith(f"{_P}."):
        with contextlib.suppress(AttributeError, TypeError):
            obj.__module__ = __name__
    globals()[name] = obj
    return obj


def __dir__() -> list[str]:
    """Return eager and lazy attributes exported by this package."""
    return sorted(set(globals()) | set(_LAZY_EXPORTS) | _ALL_SET)
