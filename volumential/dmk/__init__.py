"""Layer-4B Dual-Space Multilevel Kernel-Splitting (DMK) and table-free Box-DMK.

When to use this package
------------------------
- **Zero-table 2D/3D Laplace or Yukawa volume potentials** (single-shot solves,
  sweeps over changing parameters, or high quadrature orders where building
  :math:`q^d \\times q^d` List 1 Duffy tables dominates runtime): use
  :func:`~volumential.dmk.box_dmk.make_box_dmk_solver` (``box_dmk``).
- **General multilevel kernel splittings** (Laplace, Yukawa, Stokes, Helmholtz,
  and 3D Maxwell) or compact ``fp32`` / ``fp16_mixed`` inner preconditioners
  inside :func:`~volumential.solvers.mixed_precision.mixed_precision_fgmres`:
  use :class:`~volumential.dmk.solver.DMKBoxTreeSolver` or
  :func:`~volumential.dmk.volume_list1.make_volume_dmk_solver`.
- **External reference bridges**: optional Flatiron ``dmk`` (``pdmk``) and
  ``BoxDMK`` (``libboxdmk``) wrappers live in
  :mod:`volumential.dmk.pydmk_backend` and
  :mod:`volumential.dmk.flatiron_bdmk`.

All exports resolve lazily so pure-CPU ``loopty-c`` paths load without
requiring ``volumential[gpu]``.
"""

from __future__ import annotations

import importlib
from typing import Any


_EXPORT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "volumential._runtime.precision",
        (
            "DEFAULT_PRECISION_POLICY",
            "DynamicRangeCheck",
            "PrecisionMode",
            "PrecisionPolicy",
            "PrecisionReport",
            "PrecisionStageError",
            "PrecisionTier",
            "PrecisionTrace",
            "per_box_rescale",
            "per_box_unscale",
            "resolve_precision",
            "select_precision",
        ),
    ),
    (
        "volumential.dmk.box_dmk",
        (
            "BoxDMKLocalEvaluator",
            "SOGDecomposition",
            "build_1d_gaussian_box_matrices",
            "build_1d_second_derivative_matrix",
            "build_sog_decomposition",
            "make_box_dmk_solver",
        ),
    ),
    (
        "volumential.dmk.flatiron_bdmk",
        (
            "BDMK_KERNEL_IDS",
            "BDMK_SUMPY_SCALES",
            "BDMKResult",
            "BDMKTreeLayout",
            "FlatironBoxDMKSolver",
            "boxtree_to_bdmk_tree",
            "load_boxdmk_library",
            "make_flatiron_bdmk_solver",
        ),
    ),
    (
        "volumential.dmk.kernels",
        (
            "DMKKernel",
            "HelmholtzDMKKernel",
            "LaplaceDMKKernel",
            "MaxwellDMKKernel",
            "StokesDMKKernel",
            "YukawaDMKKernel",
        ),
    ),
    (
        "volumential.dmk.ops",
        (
            "box_dmk_apply_laplacian_tail",
            "box_dmk_apply_laplacian_tail_batch",
            "box_dmk_csr_sog",
            "box_dmk_csr_sog_batch",
            "box_dmk_directional_sog",
            "box_dmk_directional_sog_batch",
            "box_dmk_sog_self_batch",
            "contract_axis",
            "pw_colleague_translate",
            "pw_colleague_translate_batch",
            "pw_directional_colleague_translate",
            "pw_directional_colleague_translate_batch",
            "tensor_contract_nd",
        ),
    ),
    (
        "volumential.dmk.pydmk_backend",
        (
            "PYDMK_KERNEL_IDS",
            "DMKComparisonResult",
            "PersistentPDMKTree",
            "PyDMKParticleSolver",
            "PyDMKVolumeSolver",
            "compare_with_pydmk",
            "make_pydmk_volume_solver",
        ),
    ),
    ("volumential.dmk.solver", ("DMKBoxTreeSolver",)),
    (
        "volumential.dmk.splitting",
        ("DMKLevelSpec", "DMKPlanSpec", "select_dmk_parameters"),
    ),
    (
        "volumential.dmk.volume_list1",
        ("VolumeDMKList1Evaluator", "make_volume_dmk_solver"),
    ),
)

_SUBMODULES: frozenset[str] = frozenset(
    {
        "box_dmk",
        "flatiron_bdmk",
        "kernels",
        "ops",
        "pydmk_backend",
        "solver",
        "splitting",
        "volume_list1",
    }
)

_EXPORTS: dict[str, str] = {
    name: mod_name for mod_name, names in _EXPORT_GROUPS for name in names
}

__all__ = [
    "BDMK_KERNEL_IDS",
    "BDMK_SUMPY_SCALES",
    "DEFAULT_PRECISION_POLICY",
    "PYDMK_KERNEL_IDS",
    "BDMKResult",
    "BDMKTreeLayout",
    "BoxDMKLocalEvaluator",
    "DMKBoxTreeSolver",
    "DMKComparisonResult",
    "DMKKernel",
    "DMKLevelSpec",
    "DMKPlanSpec",
    "DynamicRangeCheck",
    "FlatironBoxDMKSolver",
    "HelmholtzDMKKernel",
    "LaplaceDMKKernel",
    "MaxwellDMKKernel",
    "PersistentPDMKTree",
    "PrecisionMode",
    "PrecisionPolicy",
    "PrecisionReport",
    "PrecisionStageError",
    "PrecisionTier",
    "PrecisionTrace",
    "PyDMKParticleSolver",
    "PyDMKVolumeSolver",
    "SOGDecomposition",
    "StokesDMKKernel",
    "VolumeDMKList1Evaluator",
    "YukawaDMKKernel",
    "box_dmk_apply_laplacian_tail",
    "box_dmk_apply_laplacian_tail_batch",
    "box_dmk_csr_sog",
    "box_dmk_csr_sog_batch",
    "box_dmk_directional_sog",
    "box_dmk_directional_sog_batch",
    "box_dmk_sog_self_batch",
    "boxtree_to_bdmk_tree",
    "build_1d_gaussian_box_matrices",
    "build_1d_second_derivative_matrix",
    "build_sog_decomposition",
    "compare_with_pydmk",
    "contract_axis",
    "load_boxdmk_library",
    "make_box_dmk_solver",
    "make_flatiron_bdmk_solver",
    "make_pydmk_volume_solver",
    "make_volume_dmk_solver",
    "per_box_rescale",
    "per_box_unscale",
    "pw_colleague_translate",
    "pw_colleague_translate_batch",
    "pw_directional_colleague_translate",
    "pw_directional_colleague_translate_batch",
    "resolve_precision",
    "select_dmk_parameters",
    "select_precision",
    "tensor_contract_nd",
]


def __getattr__(name: str) -> Any:
    """Lazily import public DMK symbols and submodules on first access."""
    mod_name = _EXPORTS.get(name)
    if mod_name is not None:
        val = getattr(importlib.import_module(mod_name), name)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        mod = importlib.import_module(f"volumential.dmk.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return all public exports and submodule names."""
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
