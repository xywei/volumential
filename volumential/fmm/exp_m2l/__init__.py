# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Native Loopty 6-directional diagonal exponential M2L engine (3D Laplace & Yukawa).

Implements Greengard--Rokhlin (1997) / Cheng--Greengard--Rokhlin (1999) /
Greengard--Huang (2002) :math:`O(p^2)` anisotropic plane-wave M2L natively in
:mod:`loopty` on top of Volumential's Wave-9c native tree traversal and
Wave-9d :math:`B_3` orbit-resident PDE-conforming List 1 near field:

- **Quadrature & 6-Cone Partition**: Precomputed generalized Gaussian radial
  quadrature (GGQ) tables for 3D Laplace (``tol`` from ``1e-2`` to ``1e-12``)
  and on-the-fly verified 3D Yukawa (:math:`e^{-\\kappa r}/r`) quadrature with
  adaptive half-circle azimuthal trapezoidal rings exploiting real-kernel
  conjugate symmetry. All 316 canonical 3D List-2 offsets are disjointly
  partitioned into the 6 half-space cones (``+z, -z, +y, -y, +x, -x``).
- **Analytic Real Spherical-Harmonic FMM**: Normalized real solid harmonics
  :math:`R_{n,m}` (and scaled modified spherical Bessel harmonics for Yukawa)
  with definite 3D octant parity, enabling 8x-reduced :math:`B_3`
  Walsh--Hadamard octant butterfly ``M2M`` / ``L2L``, block-diagonal Wigner
  axis rotations, and 4x-reduced even/odd radial + real/imag azimuthal
  factored ``M2E`` / ``E2L``.
- **3-Stage Loopty M2L Pipeline**:

  1. ``M2E``: multipole :math:`\\to` 6 directional exponential expansions
     (:math:`O(p^3)` once per box).
  2. ``E2E``: coalesced diagonal complex FMA shift & accumulate across the
     6 cones with Cheng--Greengard--Rokhlin parent-level merge-and-shift for
     ``±z`` (2D merge) and ``±y`` (1D merge), plus ``FP64``, ``FP32``, and
     per-box rescaled IEEE-754 ``FP16-mixed`` storage with ``FP32``
     accumulation.
  3. ``E2L``: 6 directional exponential expansions :math:`\\to` local expansion
     (:math:`O(p^3)` once per box).

- **End-to-End Volume FMM**: :class:`ExpM2LFarFieldEngine` implements
  :class:`~volumential.fmm.driver.WranglerProtocol` for both uniform and
  adaptive 2:1 3D trees (including native List-3 M2P and upsampled List-4
  P2L), seamlessly coupling with :class:`ExpM2LPDEConformingEngine`
  (Wave-9d :math:`B_3` orbit-resident List 1 + reused Chebyshev P2M + fused
  :math:`\\mathcal{H}_p` L2P) and
  :func:`~volumential.fmm.native_driver.drive_native_fmm`.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
from typing import TYPE_CHECKING, Any

from volumential.fmm.exp_m2l.harmonics import (
    _pack_wigner_block_diag as _pack_wigner_block_diag,
    _scaled_spherical_in_ratio as _scaled_spherical_in_ratio,
    _scaled_spherical_kn_ratio as _scaled_spherical_kn_ratio,
    _sh_mode_parities as _sh_mode_parities,
    _walsh_hadamard_8 as _walsh_hadamard_8,
    build_wigner_axis_rotations,
    eval_real_spherical_harmonics,
    eval_regular_solid_harmonics,
    eval_singular_solid_harmonics,
    l2p_particles_exp,
    p2m_particles_exp,
)
from volumential.fmm.exp_m2l.operators import (
    M2EE2LOperators,
    _scaled_hyperbolic_pnm_table as _scaled_hyperbolic_pnm_table,
    build_m2e_e2l_operators,
)
from volumential.fmm.exp_m2l.quadrature import (
    _CONE_AXIS as _CONE_AXIS,
    _CONE_SIGN as _CONE_SIGN,
    _PRECOMPUTED_LAPLACE_GGQ as _PRECOMPUTED_LAPLACE_GGQ,
    CONE_NAMES,
    ExpM2LQuadratureRule,
    _build_exp_m2l_quadrature_cached as _build_exp_m2l_quadrature_cached,
    _build_yukawa_radial_rule as _build_yukawa_radial_rule,
    _offset_to_local_frame as _offset_to_local_frame,
    _pick_azimuthal_rings_yukawa as _pick_azimuthal_rings_yukawa,
    build_exp_m2l_quadrature,
    canonical_list2_cone_tables,
    classify_list2_offset,
    select_exp_m2l_order,
)
from volumential.fmm.exp_m2l.rsr import (
    _EXP_RSR_BETA_DIAG as _EXP_RSR_BETA_DIAG,
    _EXP_RSR_R_DIAG as _EXP_RSR_R_DIAG,
    AUTO_EXP_RSR_ORDER_THRESHOLD,
    ExpRSROperators,
    _apply_csr_batched as _apply_csr_batched,
    _build_cyclic_c_prime_csr as _build_cyclic_c_prime_csr,
    _build_cyclic_gpu_2d_tables as _build_cyclic_gpu_2d_tables,
    _build_exp_rsr_ops_cached as _build_exp_rsr_ops_cached,
    _build_octant_m2m_cached as _build_octant_m2m_cached,
    _compute_exp_z_shift_block as _compute_exp_z_shift_block,
    _pack_csr_blocks_exp as _pack_csr_blocks_exp,
    _precompute_yukawa_gaunt_basis as _precompute_yukawa_gaunt_basis,
    _wigner_dy_exp_block_cached as _wigner_dy_exp_block_cached,
    apply_exp_rsr_l2l_numpy,
    apply_exp_rsr_m2m_numpy,
    build_exp_rsr_m2m_operators,
    build_octant_m2m_matrix,
    resolve_exp_m2m_mode,
)


if TYPE_CHECKING:
    from volumential._runtime.native_c_backend import CPUBackend as CPUBackend
    from volumential._runtime.precision import PrecisionPolicy as PrecisionPolicy
    from volumential.fmm.exp_m2l._engine_setup import (
        _ExpM2LTreeIndepProxy as _ExpM2LTreeIndepProxy,
        _LevelExpansionList as _LevelExpansionList,
    )
    from volumential.fmm.exp_m2l.engine import (
        ExpM2LFarFieldEngine,
        make_exp_m2l_solver,
    )
    from volumential.fmm.exp_m2l.kernels import (
        _COMPILED_CACHE as _COMPILED_CACHE,
        T_mat as T_mat,
        T_out as T_out,
        T_val as T_val,
        _exp_e2l_radial_acc_schedule as _exp_e2l_radial_acc_schedule,
        _exp_e2l_radial_overwrite_schedule as _exp_e2l_radial_overwrite_schedule,
        _exp_l2p_volume_overwrite_schedule as _exp_l2p_volume_overwrite_schedule,
        _exp_list34_csr_acc_schedule as _exp_list34_csr_acc_schedule,
        _exp_list34_csr_overwrite_schedule as _exp_list34_csr_overwrite_schedule,
        _exp_m2m_apply_wh_acc_schedule as _exp_m2m_apply_wh_acc_schedule,
        _exp_wigner_rotate_acc_schedule as _exp_wigner_rotate_acc_schedule,
        _exp_wigner_rotate_overwrite_schedule as _exp_wigner_rotate_overwrite_schedule,  # noqa: E501
        _launch_2d as _launch_2d,
        _run_e2e_csr as _run_e2e_csr,
        _unpack_fp16_expr as _unpack_fp16_expr,
        exp_e2e_csr_kernel,
        exp_e2e_csr_schedule,
        exp_e2e_fp16_csr_kernel,
        exp_e2e_fp16_csr_schedule,
        exp_e2e_merge_kernel,
        exp_e2e_merge_schedule,
        exp_e2e_split_y_kernel,
        exp_e2e_split_y_schedule,
        exp_e2e_split_z_kernel,
        exp_e2e_split_z_schedule,
        exp_e2l_azimuthal_kernel,
        exp_e2l_azimuthal_schedule,
        exp_e2l_radial_kernel,
        exp_e2l_radial_schedule,
        exp_l2l_apply_wh_kernel,
        exp_l2l_apply_wh_schedule,
        exp_l2p_volume_kernel,
        exp_l2p_volume_schedule,
        exp_list34_csr_kernel,
        exp_list34_csr_schedule,
        exp_m2e_azimuthal_kernel,
        exp_m2e_azimuthal_schedule,
        exp_m2e_radial_kernel,
        exp_m2e_radial_schedule,
        exp_m2m_apply_wh_kernel,
        exp_m2m_apply_wh_schedule,
        exp_octant_wh_backward_kernel,
        exp_octant_wh_backward_schedule,
        exp_octant_wh_forward_kernel,
        exp_octant_wh_forward_schedule,
        exp_p2m_volume_kernel,
        exp_p2m_volume_schedule,
        exp_wigner_rotate_kernel,
        exp_wigner_rotate_schedule,
        k_par_l2l as k_par_l2l,
        k_rad_e as k_rad_e,
        k_rad_o as k_rad_o,
        n_boxes as n_boxes,
        n_cases as n_cases,
        n_ch as n_ch,
        n_ch_im as n_ch_im,
        n_ch_re as n_ch_re,
        n_children as n_children,
        n_cids as n_cids,
        n_exp as n_exp,
        n_in_dim as n_in_dim,
        n_lam as n_lam,
        n_merge_k as n_merge_k,
        n_out_boxes as n_out_boxes,
        n_out_dim as n_out_dim,
        n_parents as n_parents,
        n_pts as n_pts,
        n_q as n_q,
        n_sh as n_sh,
        n_slabs as n_slabs,
        n_src_boxes as n_src_boxes,
        n_tgt_boxes as n_tgt_boxes,
        pairs as pairs,
        ring_modes as ring_modes,
    )
    from volumential.fmm.exp_m2l.pde_conforming import (
        ExpM2LPDEConformingEngine,
    )
    from volumential.fmm.exp_m2l.plans import (
        ExpM2LConfig,
        _build_level_m2l_plan as _build_level_m2l_plan,
        _build_merge_shift_y_plan as _build_merge_shift_y_plan,
        _build_merge_shift_z_plan as _build_merge_shift_z_plan,
        _DirectConeCSR as _DirectConeCSR,
        _HostTimingFuture as _HostTimingFuture,
        _LevelHierarchyPlan as _LevelHierarchyPlan,
        _LevelM2LDeviceOps as _LevelM2LDeviceOps,
        _LevelM2LPlan as _LevelM2LPlan,
        _List34LevelPlan as _List34LevelPlan,
        _MergeShiftYPlan as _MergeShiftYPlan,
        _MergeShiftZPlan as _MergeShiftZPlan,
        _upload_level_m2l_ops as _upload_level_m2l_ops,
    )
    from volumential.fmm.pde_conforming.config import (
        PDEConformingConfig as PDEConformingConfig,
    )


logger = logging.getLogger(__name__)


__all__ = [
    "AUTO_EXP_RSR_ORDER_THRESHOLD",
    "CONE_NAMES",
    "ExpM2LConfig",
    "ExpM2LFarFieldEngine",
    "ExpM2LPDEConformingEngine",
    "ExpM2LQuadratureRule",
    "ExpRSROperators",
    "M2EE2LOperators",
    "apply_exp_rsr_l2l_numpy",
    "apply_exp_rsr_m2m_numpy",
    "build_exp_m2l_quadrature",
    "build_exp_rsr_m2m_operators",
    "build_m2e_e2l_operators",
    "build_octant_m2m_matrix",
    "build_wigner_axis_rotations",
    "canonical_list2_cone_tables",
    "classify_list2_offset",
    "eval_real_spherical_harmonics",
    "eval_regular_solid_harmonics",
    "eval_singular_solid_harmonics",
    "exp_e2e_csr_kernel",
    "exp_e2e_csr_schedule",
    "exp_e2e_fp16_csr_kernel",
    "exp_e2e_fp16_csr_schedule",
    "exp_e2e_merge_kernel",
    "exp_e2e_merge_schedule",
    "exp_e2e_split_y_kernel",
    "exp_e2e_split_y_schedule",
    "exp_e2e_split_z_kernel",
    "exp_e2e_split_z_schedule",
    "exp_e2l_azimuthal_kernel",
    "exp_e2l_azimuthal_schedule",
    "exp_e2l_radial_kernel",
    "exp_e2l_radial_schedule",
    "exp_l2l_apply_wh_kernel",
    "exp_l2l_apply_wh_schedule",
    "exp_l2p_volume_kernel",
    "exp_l2p_volume_schedule",
    "exp_list34_csr_kernel",
    "exp_list34_csr_schedule",
    "exp_m2e_azimuthal_kernel",
    "exp_m2e_azimuthal_schedule",
    "exp_m2e_radial_kernel",
    "exp_m2e_radial_schedule",
    "exp_m2m_apply_wh_kernel",
    "exp_m2m_apply_wh_schedule",
    "exp_octant_wh_backward_kernel",
    "exp_octant_wh_backward_schedule",
    "exp_octant_wh_forward_kernel",
    "exp_octant_wh_forward_schedule",
    "exp_p2m_volume_kernel",
    "exp_p2m_volume_schedule",
    "exp_wigner_rotate_kernel",
    "exp_wigner_rotate_schedule",
    "l2p_particles_exp",
    "make_exp_m2l_solver",
    "p2m_particles_exp",
    "resolve_exp_m2m_mode",
    "select_exp_m2l_order",
]

_ALL_SET: frozenset[str] = frozenset(__all__)

_LAZY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("volumential._runtime.native_c_backend", ("CPUBackend",)),
    ("volumential._runtime.precision", ("PrecisionPolicy",)),
    ("volumential.fmm.pde_conforming.config", ("PDEConformingConfig",)),
    (
        "volumential.fmm.exp_m2l._engine_setup",
        ("_ExpM2LTreeIndepProxy", "_LevelExpansionList"),
    ),
    (
        "volumential.fmm.exp_m2l.engine",
        ("ExpM2LFarFieldEngine", "make_exp_m2l_solver"),
    ),
    (
        "volumential.fmm.exp_m2l.pde_conforming",
        ("ExpM2LPDEConformingEngine",),
    ),
    (
        "volumential.fmm.exp_m2l.plans",
        (
            "ExpM2LConfig",
            "_build_level_m2l_plan",
            "_build_merge_shift_y_plan",
            "_build_merge_shift_z_plan",
            "_DirectConeCSR",
            "_HostTimingFuture",
            "_LevelHierarchyPlan",
            "_LevelM2LDeviceOps",
            "_LevelM2LPlan",
            "_List34LevelPlan",
            "_MergeShiftYPlan",
            "_MergeShiftZPlan",
            "_upload_level_m2l_ops",
        ),
    ),
    (
        "volumential.fmm.exp_m2l.kernels",
        (
            "_COMPILED_CACHE",
            "T_mat",
            "T_out",
            "T_val",
            "_exp_e2l_radial_acc_schedule",
            "_exp_e2l_radial_overwrite_schedule",
            "_exp_l2p_volume_overwrite_schedule",
            "_exp_list34_csr_acc_schedule",
            "_exp_list34_csr_overwrite_schedule",
            "_exp_m2m_apply_wh_acc_schedule",
            "_exp_wigner_rotate_acc_schedule",
            "_exp_wigner_rotate_overwrite_schedule",
            "_launch_2d",
            "_run_e2e_csr",
            "_unpack_fp16_expr",
            "exp_e2e_csr_kernel",
            "exp_e2e_csr_schedule",
            "exp_e2e_fp16_csr_kernel",
            "exp_e2e_fp16_csr_schedule",
            "exp_e2e_merge_kernel",
            "exp_e2e_merge_schedule",
            "exp_e2e_split_y_kernel",
            "exp_e2e_split_y_schedule",
            "exp_e2e_split_z_kernel",
            "exp_e2e_split_z_schedule",
            "exp_e2l_azimuthal_kernel",
            "exp_e2l_azimuthal_schedule",
            "exp_e2l_radial_kernel",
            "exp_e2l_radial_schedule",
            "exp_l2l_apply_wh_kernel",
            "exp_l2l_apply_wh_schedule",
            "exp_l2p_volume_kernel",
            "exp_l2p_volume_schedule",
            "exp_list34_csr_kernel",
            "exp_list34_csr_schedule",
            "exp_m2e_azimuthal_kernel",
            "exp_m2e_azimuthal_schedule",
            "exp_m2e_radial_kernel",
            "exp_m2e_radial_schedule",
            "exp_m2m_apply_wh_kernel",
            "exp_m2m_apply_wh_schedule",
            "exp_octant_wh_backward_kernel",
            "exp_octant_wh_backward_schedule",
            "exp_octant_wh_forward_kernel",
            "exp_octant_wh_forward_schedule",
            "exp_p2m_volume_kernel",
            "exp_p2m_volume_schedule",
            "exp_wigner_rotate_kernel",
            "exp_wigner_rotate_schedule",
            "k_par_l2l",
            "k_rad_e",
            "k_rad_o",
            "n_boxes",
            "n_cases",
            "n_ch",
            "n_ch_im",
            "n_ch_re",
            "n_children",
            "n_cids",
            "n_exp",
            "n_in_dim",
            "n_lam",
            "n_merge_k",
            "n_out_boxes",
            "n_out_dim",
            "n_parents",
            "n_pts",
            "n_q",
            "n_sh",
            "n_slabs",
            "n_src_boxes",
            "n_tgt_boxes",
            "pairs",
            "ring_modes",
        ),
    ),
)

_LAZY_EXPORTS: dict[str, str] = {
    sym: mod for mod, syms in _LAZY_GROUPS for sym in syms
}

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj


def __getattr__(name: str) -> Any:
    """Lazily resolve heavy engine, plan, and Loopty kernel exports."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, name)
    if name in _ALL_SET and getattr(obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            obj.__module__ = __name__
    globals()[name] = obj
    return obj


def __dir__() -> list[str]:
    """Return eager and lazy attributes exported by this package."""
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
