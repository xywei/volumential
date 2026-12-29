# SPDX-License-Identifier: MIT
"""Operator specifications, telemetry dataclasses, and memory-budget helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.fmm.compressed_bbq import IntrinsicPatchSurface


FastKernelFamily = Literal["laplace", "yukawa", "helmholtz"]


HybridCompressionMode = Literal["ball_p2l_l2p", "adaptive_svd", "dense"]


FarFieldMode = Literal["fmm", "direct"]


FastBBQMode = Literal[
    "ball_local", "target_specific", "hybrid_precompute", "auto"
]


BallCenterMode = Literal["off_surface", "patch_center"]


ReduciblePDEKind = Literal[
    "biharmonic",
    "modified_biharmonic",
    "anisotropic_diffusion",
    "advection_diffusion",
]


PairClassKind = Literal[
    "self", "edge_sharing", "vertex_sharing", "near_non_touching"
]


_KERNEL_LAPLACE = 0


_KERNEL_YUKAWA = 1


_KERNEL_HELMHOLTZ = 2


_FAMILY_TO_CODE: dict[str, int] = {
    "laplace": _KERNEL_LAPLACE,
    "yukawa": _KERNEL_YUKAWA,
    "helmholtz": _KERNEL_HELMHOLTZ,
}


@dataclass(frozen=True)
class FastBBQOperatorSpec:
    """Unified 3D scalar BIE operator specification ``alpha*I + beta*D + gamma*S``.

    Parameters
    ----------
    family:
        PDE kernel family: ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
    param:
        Screening parameter ``kappa > 0`` for Yukawa, wavenumber ``k > 0``
        for Helmholtz, or ``0.0`` for Laplace.
    alpha:
        Identity coefficient (e.g., ``-0.5`` for interior Dirichlet DLP,
        ``0.5`` for exterior CFIE, or ``0.0`` for pure layer potentials).
    beta_dl:
        Double-layer potential coefficient.
    gamma_sl:
        Single-layer potential coefficient (e.g., ``-1j * k`` for CFIE).
    """

    family: FastKernelFamily = "laplace"
    param: float = 0.0
    alpha: complex | float = 0.0
    beta_dl: complex | float = 1.0
    gamma_sl: complex | float = 0.0

    def __post_init__(self) -> None:
        if self.family not in _FAMILY_TO_CODE:
            raise ValueError(f"Unsupported kernel family: {self.family!r}")
        if self.family in ("yukawa", "helmholtz") and float(self.param) <= 0.0:
            raise ValueError(f"{self.family} kernel requires param > 0")
        if self.family == "laplace" and float(self.param) != 0.0:
            raise ValueError("Laplace kernel requires param == 0.0")

    @property
    def is_complex(self) -> bool:
        """Whether the operator produces complex-valued outputs."""
        return bool(
            self.family == "helmholtz"
            or complex(self.alpha).imag != 0.0
            or complex(self.beta_dl).imag != 0.0
            or complex(self.gamma_sl).imag != 0.0
        )

    @property
    def has_dl(self) -> bool:
        """Whether the double-layer term is active."""
        return abs(complex(self.beta_dl)) > 0.0

    @property
    def has_sl(self) -> bool:
        """Whether the single-layer term is active."""
        return abs(complex(self.gamma_sl)) > 0.0

    @property
    def kernel_code(self) -> int:
        """Integer kernel identifier passed to compiled C99 routines."""
        return _FAMILY_TO_CODE[self.family]


@dataclass(frozen=True)
class PairClassCompressionStats:
    """Per-pair-class compression and storage diagnostics.

    Reported separately for ``"self"``, ``"edge_sharing"``,
    ``"vertex_sharing"``, and ``"near_non_touching"`` pairs.
    """

    pair_kind: PairClassKind
    n_pairs: int
    n_compressed_pairs: int
    n_dense_fallback_pairs: int
    dense_fallback_fraction: float
    median_rank: float
    mean_rank: float
    max_rank: int
    storage_floats: int
    dense_equivalent_floats: int
    floats_per_node: float
    storage_mb: float
    compression_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostics to a JSON-safe dictionary."""
        return {
            "pair_kind": self.pair_kind,
            "n_pairs": int(self.n_pairs),
            "n_compressed_pairs": int(self.n_compressed_pairs),
            "n_dense_fallback_pairs": int(self.n_dense_fallback_pairs),
            "dense_fallback_fraction": float(self.dense_fallback_fraction),
            "median_rank": float(self.median_rank),
            "mean_rank": float(self.mean_rank),
            "max_rank": int(self.max_rank),
            "storage_floats": int(self.storage_floats),
            "dense_equivalent_floats": int(self.dense_equivalent_floats),
            "floats_per_node": float(self.floats_per_node),
            "storage_mb": float(self.storage_mb),
            "compression_ratio": float(self.compression_ratio),
        }


@dataclass(frozen=True)
class FastBBQApplyStats:
    """Execution timing and kernel-evaluation telemetry for one apply."""

    method: str
    setup_ms: float
    apply_ms: float
    far_apply_ms: float
    p2l_apply_ms: float
    l2p_apply_ms: float
    singular_apply_ms: float
    near_apply_ms: float
    runtime_near_kernel_evals: int
    runtime_far_kernel_evals: int
    n_balls: int
    ball_order: int
    n_modes: int
    storage_floats: int
    storage_mb: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize apply telemetry to a JSON-safe dictionary."""
        return {
            "method": self.method,
            "setup_ms": float(self.setup_ms),
            "apply_ms": float(self.apply_ms),
            "far_apply_ms": float(self.far_apply_ms),
            "p2l_apply_ms": float(self.p2l_apply_ms),
            "l2p_apply_ms": float(self.l2p_apply_ms),
            "singular_apply_ms": float(self.singular_apply_ms),
            "near_apply_ms": float(self.near_apply_ms),
            "runtime_near_kernel_evals": int(self.runtime_near_kernel_evals),
            "runtime_far_kernel_evals": int(self.runtime_far_kernel_evals),
            "n_balls": int(self.n_balls),
            "ball_order": int(self.ball_order),
            "n_modes": int(self.n_modes),
            "storage_floats": int(self.storage_floats),
            "storage_mb": float(self.storage_mb),
        }


@dataclass(frozen=True)
class FastBBQGMRESResult:
    """Result and timing breakdown from GMRES iterative solves."""

    converged: bool
    n_iterations: int
    final_rel_residual: float
    operator_setup_ms: float
    precond_setup_ms: float
    gmres_solve_ms: float
    total_ms: float
    near_apply_ms: float
    far_apply_ms: float
    precond_apply_ms: float
    n_matvecs: int
    total_runtime_near_kernel_evals: int
    residual_history: tuple[float, ...]
    solution: np.ndarray


def default_bbq_memory_budget_bytes() -> int:
    """Return the default RAM budget in bytes for precomputed BBQ tables.

    Honors ``VOLUMENTIAL_BBQ_MAX_MEMORY_MB`` when set; otherwise caps stored
    near-field tables at ``min(2 GiB, 25% of host RAM)`` with a 256 MiB floor.
    """
    env_mb = os.environ.get("VOLUMENTIAL_BBQ_MAX_MEMORY_MB")
    if env_mb is not None and env_mb.strip():
        mb = float(env_mb.strip())
        if mb <= 0.0:
            return 0
        return int(mb * 1024.0 * 1024.0)
    default_cap = 2 * 1024 * 1024 * 1024
    floor_cap = 256 * 1024 * 1024
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_sz = int(os.sysconf("SC_PAGE_SIZE"))
        if pages > 0 and page_sz > 0:
            return max(floor_cap, min(default_cap, (pages * page_sz) // 4))
    except (AttributeError, OSError, ValueError):
        pass
    return default_cap


def _estimate_hybrid_near_bytes(
    surface: IntrinsicPatchSurface,
    spec: FastBBQOperatorSpec,
    *,
    compression: HybridCompressionMode = "adaptive_svd",
) -> int:
    """Fast upper-bound estimate of stored near-field table bytes."""
    n_p = int(surface.n_panels)
    n_b = int(surface.n_b)
    c_stor = 2 if spec.is_complex else 1
    blk_bytes = c_stor * n_b * n_b * 8
    # Approximate near neighbors per panel: ~27-80 for typical 3D surfaces
    est_near_per_panel = min(max(n_p - 1, 0), 64 if n_p > 64 else max(n_p - 1, 0))
    if compression == "dense":
        ratio = 1.0
    elif compression == "ball_p2l_l2p":
        ratio = 0.65
    else:
        ratio = 0.45
    return int(n_p * blk_bytes + n_p * est_near_per_panel * blk_bytes * ratio)
