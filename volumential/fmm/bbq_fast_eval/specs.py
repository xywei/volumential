# SPDX-License-Identifier: MIT
"""Operator specifications, telemetry dataclasses, and memory-budget helpers."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from volumential.fmm.compressed_bbq import IntrinsicPatchSurface
from volumential.kernels.registry import KernelSpec, resolve_kernel


FastKernelFamily = str
HybridCompressionMode = Literal["ball_p2l_l2p", "adaptive_svd", "dense"]
FarFieldMode = Literal["fmm", "direct"]
FastBBQMode = Literal["ball_local", "target_specific", "hybrid_precompute", "auto"]
BallCenterMode = Literal["off_surface", "patch_center"]
ReduciblePDEKind = str
PairClassKind = Literal[
    "self", "edge_sharing", "vertex_sharing", "near_non_touching"
]

_KERNEL_LAPLACE, _KERNEL_YUKAWA, _KERNEL_HELMHOLTZ = 0, 1, 2
_FAMILY_TO_CODE = {"laplace": 0, "yukawa": 1, "helmholtz": 2}


@dataclass(frozen=True)
class FastBBQOperatorSpec:
    """Unified 3D scalar BIE spec ``alpha*I + beta*D + gamma*S``."""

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
        cs = (self.alpha, self.beta_dl, self.gamma_sl)
        return bool(
            self.family == "helmholtz" or any(complex(c).imag != 0 for c in cs)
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
        """Integer kernel identifier passed to compiled Loopty/AOT routines."""
        return _FAMILY_TO_CODE[self.family]

    def layer_tuple(self, is_c: bool) -> tuple[int, float, Any, Any]:
        """Return ``(kernel_code, param, beta_dl, gamma_sl)`` for AOT calls."""
        bc, gc = complex(self.beta_dl), complex(self.gamma_sl)
        return (
            self.kernel_code, float(self.param),
            bc if is_c else float(bc.real), gc if is_c else float(gc.real),
        )

    def canonical_spec(self) -> KernelSpec:
        """Return canonical :class:`~volumential.kernels.registry.KernelSpec`."""
        return resolve_kernel(self.family)


@dataclass(frozen=True)
class PairClassCompressionStats:
    """Per-pair-class compression and storage diagnostics."""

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
        return asdict(self)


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
        return asdict(self)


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
    """Return the default RAM budget in bytes for precomputed BBQ tables."""
    env = os.environ.get("VOLUMENTIAL_BBQ_MAX_MEMORY_MB", "").strip()
    if env:
        mb = float(env)
        return 0 if mb <= 0.0 else int(mb * 1024.0 * 1024.0)
    cap, flr = 2 << 30, 256 << 20
    try:
        tot = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        if tot > 0:
            return max(flr, min(cap, tot // 4))
    except (AttributeError, OSError, ValueError):
        pass
    return cap


def _estimate_hybrid_near_bytes(
    surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
    compression: HybridCompressionMode = "adaptive_svd",
) -> int:
    """Fast upper-bound estimate of stored near-field table bytes."""
    n_p, n_b = int(surface.n_panels), int(surface.n_b)
    blk = (2 if spec.is_complex else 1) * n_b * n_b * 8
    rat = {"dense": 1.0, "ball_p2l_l2p": 0.65}.get(compression, 0.45)
    return int(n_p * blk + n_p * min(max(n_p - 1, 0), 64) * blk * rat)
