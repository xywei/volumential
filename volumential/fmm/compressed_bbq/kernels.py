# SPDX-License-Identifier: MIT
"""Unified PDE kernel specification and thin re-exports of BBQ Green's core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from volumential.fmm._bie_common.bbq_core import (
    eval_windowed_kernel,
    greens_boundary_data_3d,
)
from volumential.fmm._bie_common.patch_surface import PairKind
from volumential.kernels.registry import (
    KernelSpec as CanonicalKernelSpec,
    resolve_kernel,
)


KernelFamily = str
LayerKind = Literal["single", "double", "stokeslet"]
SetupMode = Literal["proxy_row_id", "full_dense_svd"]

VALID_KERNEL_FAMILIES: frozenset[str] = frozenset(
    {"laplace", "yukawa", "helmholtz", "stokeslet"}
)
VALID_LAYER_KINDS: frozenset[str] = frozenset({"single", "double", "stokeslet"})
VALID_SETUP_MODES: frozenset[str] = frozenset({"proxy_row_id", "full_dense_svd"})
VALID_PAIR_KINDS: frozenset[str] = frozenset(
    {"edge_sharing", "vertex_sharing", "near_non_touching"}
)


@dataclass(frozen=True)
class BBQKernelSpec:
    """Unified PDE kernel specification for 3D Compressed BBQ layer potentials."""

    family: KernelFamily = "laplace"
    layer_kind: LayerKind = "single"
    param: float = 0.0

    def __post_init__(self) -> None:
        if self.family not in VALID_KERNEL_FAMILIES:
            raise ValueError(f"Unsupported kernel family: {self.family!r}")
        if self.layer_kind not in VALID_LAYER_KINDS:
            raise ValueError(f"Unsupported layer_kind: {self.layer_kind!r}")
        if self.family == "stokeslet" and self.layer_kind == "double":
            raise ValueError("Stokeslet supports single/stokeslet layer only")
        if self.family in ("yukawa", "helmholtz") and self.param <= 0.0:
            raise ValueError(f"{self.family} kernel requires param > 0")

    def canonical_spec(self) -> CanonicalKernelSpec:
        """Return canonical :class:`~volumential.kernels.registry.KernelSpec`."""
        return resolve_kernel("stokes" if self.is_stokeslet else str(self.family))

    @property
    def is_stokeslet(self) -> bool:
        """Whether this kernel is the 3D vector Stokeslet single layer."""
        return self.family == "stokeslet" or self.layer_kind == "stokeslet"

    @property
    def is_double(self) -> bool:
        """Whether this kernel is a scalar double-layer potential."""
        return (not self.is_stokeslet) and self.layer_kind == "double"

    @property
    def is_complex(self) -> bool:
        """Whether the full free-space kernel is complex-valued."""
        return self.family == "helmholtz"

    @property
    def is_short_complex(self) -> bool:
        """Whether the windowed short-range kernel is complex (always False)."""
        return False

    @property
    def n_components(self) -> int:
        """Number of scalar kernel matrix channels (6 symmetric for Stokeslet)."""
        return 6 if self.is_stokeslet else 1


__all__ = [
    "VALID_KERNEL_FAMILIES",
    "VALID_LAYER_KINDS",
    "VALID_PAIR_KINDS",
    "VALID_SETUP_MODES",
    "BBQKernelSpec",
    "KernelFamily",
    "LayerKind",
    "PairKind",
    "SetupMode",
    "eval_windowed_kernel",
    "greens_boundary_data_3d",
]
