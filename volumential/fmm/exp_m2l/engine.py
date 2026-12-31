# SPDX-License-Identifier: MIT
"""Top-level 6-directional ExpM2L far-field engine and solver factory."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from volumential._runtime.native_c_backend import CPUBackend
from volumential._runtime.precision import PrecisionPolicy
from volumential.fmm.exp_m2l import (
    _engine_downward as _ed,
    _engine_far as _ef,
    _engine_setup as _es,
    _engine_unequal as _eu,
    harmonics as _h,
    quadrature as _q,
)
from volumential.fmm.exp_m2l.plans import ExpM2LConfig
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_recurrence import KernelBackend, ScatteredBoxChunks
from volumential.fmm.taylor_m2l.engine._far_engine import TaylorM2LFarFieldEngine
from volumential.fmm.unequal_lists import LevelModes


class ExpM2LFarFieldEngine(TaylorM2LFarFieldEngine):
    """Native Loopty 6-directional diagonal exponential M2L volume FMM engine."""

    if TYPE_CHECKING:
        order: int
        n_sh: int
        kappa: float
        m2m_mode: str
        _ref_rule: _q.ExpM2LQuadratureRule
        _root_extent: float
        config: Any
        precision_report: Any

    __init__ = _es._init_engine_impl  # type: ignore[assignment]
    _get_leaf_box_gather_and_mats = _es._get_leaf_box_gather_and_mats_impl
    _get_hierarchy_plan = _es._get_hierarchy_plan_impl  # type: ignore[assignment]
    _get_m2l_level_plan = _es._get_m2l_level_plan_impl  # type: ignore[assignment]
    form_multipoles = _ef._form_multipoles_impl
    coarsen_multipoles = _ef._coarsen_multipoles_impl
    _run_level_exp_m2l = _ef._run_level_exp_m2l_impl
    multipole_to_local = _ef._multipole_to_local_impl
    _eval_taylor_m2p_kernel_mat = _eu._eval_exp_m2p_kernel_mat_impl
    _eval_taylor_p2l_kernel_mat = _eu._eval_exp_p2l_kernel_mat_impl
    _split_real_imag_host = _ef._split_real_imag_host_impl
    _split_real_imag_dev = _ef._split_real_imag_dev_impl
    refine_locals = _ed._refine_locals_impl
    eval_locals = _ed._eval_locals_impl

    def basis_for_level(self, level: int) -> Any:
        """Return lightweight spherical-harmonic mode-count proxy for *level*."""
        del level
        return _eu._ExpBasisProxy(self.n_sh)

    def _unequal_level_modes(self, kind: int, level: int) -> LevelModes:
        """Describe spherical-harmonic expansions of *level* to ``UnequalLists``."""
        del kind
        b_l = self._root_extent * (0.5**level)
        kappa_b = self.kappa * b_l
        return LevelModes(
            key=0 if self.kappa == 0.0 else level,
            scale=1.0 / (4.0 * math.pi * b_l),
            n_modes=self.n_sh,
            modes=lambda pts: _h.eval_singular_solid_harmonics(
                self.order, pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=kappa_b
            ),
        )

    @property
    def mode_counts(self) -> tuple[int, int, int]:
        """Return ``(S_e_z, S_e_y, S_e_x)`` directional exponential mode counts."""
        return self._ref_rule.mode_counts_by_axis

    @property
    def avg_mode_count(self) -> float:
        """Return average exponential mode count :math:`S_e` across the 6 cones."""
        return self._ref_rule.avg_mode_count

    def quadrature_rule(self, level: int = 2) -> _q.ExpM2LQuadratureRule:
        """Return the exponential quadrature rule active at tree *level*."""
        b_l = self._root_extent * (0.5 ** int(level))
        return _q.build_exp_m2l_quadrature(self.config.tol, kappa_b=self.kappa * b_l)

    def _populate_engine_memory_stats(self, memory_stats: dict[str, Any]) -> None:
        """Populate ExpM2L-specific mode and order metrics into *memory_stats*."""
        memory_stats.update(
            exp_m2l_mode_counts=self.mode_counts,
            exp_m2l_avg_modes=self.avg_mode_count, exp_m2l_order=self.order,
            exp_m2l_m2m_mode=self.m2m_mode,
            precision=self.precision_report.to_dict(),
        )

    def validate_source_fields(
        self, n_fields: int, *, list1_only: bool = False
    ) -> None:
        """Validate source-field count for scalar Laplace/Yukawa solves."""
        if not list1_only and int(n_fields) != 1:
            raise ValueError(
                "ExpM2LFarFieldEngine supports a single scalar source field "
                f"for full FMM solves, got n_fields={n_fields}"
            )

    def p2m_particles(
        self, box_starts: np.ndarray, box_ends: np.ndarray, centers: np.ndarray,
        box_extents: np.ndarray | float, sources: np.ndarray, charges: np.ndarray,
        *, backend: KernelBackend = "auto", chunks: ScatteredBoxChunks | None = None,
    ) -> np.ndarray:
        """Form scattered-particle multipoles matching this engine's order."""
        return _h.p2m_particles_exp(
            box_starts, box_ends, centers, box_extents, sources, charges,
            self.order, kappa=self.kappa, backend=backend, chunks=chunks,
        )

    def l2p_particles(
        self, box_starts: np.ndarray, box_ends: np.ndarray, centers: np.ndarray,
        box_extents: np.ndarray | float, targets: np.ndarray,
        locals_arr: np.ndarray, *, backend: KernelBackend = "auto",
        chunks: ScatteredBoxChunks | None = None,
    ) -> np.ndarray:
        """Evaluate local expansions at scattered targets."""
        return _h.l2p_particles_exp(
            box_starts, box_ends, centers, box_extents, targets, locals_arr,
            self.order, kappa=self.kappa, backend=backend, chunks=chunks,
        )


def make_exp_m2l_solver(
    queue: Any, tree_or_plan: Any, *, quad_order: int, near_field_table: Any = None,
    tol: float = 1e-9, order: int | None = None, precision: str = "auto",
    precision_policy: PrecisionPolicy | None = None, transform: str = "auto",
    use_merge_shift: bool = True,
    pde_conforming: bool | str | PDEConformingConfig | dict | None = "auto",
    traversal_mode: str = "auto", list4_upsampling: float | None = None,
    kernel: Any = None, kernel_type: str = "laplace", kappa: float = 0.0,
    dtype: Any = np.float64, kernel_extra_kwargs: dict | None = None,
    list1_extra_kwargs: dict | None = None, backend: str = "opencl",
    use_native_c: bool = False, m2m_mode: str = "auto",
    unequal_lists: str = "auto",
) -> ExpM2LFarFieldEngine:
    """Factory creating a ready-to-solve :class:`ExpM2LFarFieldEngine`."""
    cfg = ExpM2LConfig(
        tol=tol, order=order, precision=precision,
        precision_policy=precision_policy, transform=transform,
        use_merge_shift=use_merge_shift, pde_conforming=pde_conforming,
        traversal_mode=traversal_mode, list4_upsampling=list4_upsampling,
        kernel_type=kernel_type, kappa=kappa,
        backend=cast(CPUBackend, backend), use_native_c=use_native_c,
        m2m_mode=m2m_mode, unequal_lists=unequal_lists,
    )
    return ExpM2LFarFieldEngine(
        queue, tree_or_plan, quad_order=quad_order,
        near_field_table=near_field_table, config=cast(Any, cfg), dtype=dtype,
        kernel=kernel, kernel_extra_kwargs=kernel_extra_kwargs,
        list1_extra_kwargs=list1_extra_kwargs,
    )
