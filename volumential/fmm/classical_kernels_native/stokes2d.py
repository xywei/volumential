# SPDX-License-Identifier: MIT
"""Pillar 4a: 2D Stokeslet + Stresslet FMM (FMM2D stfmm2d parity)."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveBackendMode,
    AdaptiveTreeConfig,
    KernelNormalization,
    PointsLayout,
)
from volumential.fmm.classical_kernels_native.stokes3d import (
    _AdaptiveStokesFMMBase,
    _direct_stokes_numpy,
    _stokes_direct_eval,
)


def _direct_stokes2d_numpy(
    src: np.ndarray, tgt: np.ndarray, forces: np.ndarray | None,
    doublets: np.ndarray | None, normals: np.ndarray | None, *,
    visc: float, scale: float, pg: int, want_p: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D Stokeslet + Stresslet direct summation."""
    return _direct_stokes_numpy(
        2, src, tgt, forces, doublets, normals, visc=visc, scale=scale,
        pg=pg, want_p=want_p,
    )


class AdaptiveStokes2DFMM(_AdaptiveStokesFMMBase):
    """Compiled 2D Stokeslet + Stresslet FMM (FMM2D ``stfmm2d`` parity)."""

    def __init__(
        self, sources: Any, targets: Any | None = None, *, tol: float = 1.0e-6,
        viscosity: float = 1.0, normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None, layout: PointsLayout = "auto",
        precision_budget: Any | None = None,
    ) -> None:
        self.normalization: KernelNormalization = normalization
        self._init_stokes(
            2, sources, targets, tol=tol, viscosity=viscosity,
            normalization=normalization, config=config, layout=layout,
            cls_name="AdaptiveStokes2DFMM", precision_budget=precision_budget,
        )


def stokes2d_direct_eval(
    sources: Any, *, targets: Any | None = None, forces: Any | None = None,
    doublets: Any | None = None, normals: Any | None = None, pg: int = 1,
    include_pressure: bool = True, viscosity: float = 1.0,
    normalization: KernelNormalization = "green",
    backend: AdaptiveBackendMode = "auto", layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 2D Stokeslet + Stresslet evaluation."""
    return _stokes_direct_eval(
        2, sources, targets=targets, forces=forces, doublets=doublets,
        normals=normals, pg=pg, include_pressure=include_pressure,
        viscosity=viscosity, normalization=normalization, backend=backend,
        layout=layout,
    )
