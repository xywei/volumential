# SPDX-License-Identifier: MIT
"""Types, constants, and exceptions for the SQLite near-field table cache."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Any

import numpy as np

from volumential.tables.table import EXTERNAL_TABLE_BUILD_METHOD


logger = logging.getLogger("NearFieldInteractionTableManager")
_AXES = ("x", "y", "z")
_TABLE_BUILD_METHOD = "DuffyRadial"
_ACCEPTED_BUILD_METHODS = (_TABLE_BUILD_METHOD, EXTERNAL_TABLE_BUILD_METHOD)
_VALID_BUILDERS = ("auto", "identity", "duffy")
_IDENTITY_BENIGN_TABLE_KWARGS = frozenset(
    {"progress_bar", "queue", "cl_ctx", "verbose", "window_theta"}
)
_IDENTITY_AUTO_REQUEST_KWARGS = frozenset(
    {
        "dtype", "identity_config", "sumpy_knl", "kernel_extra_kwargs",
        "window_theta",
    }
)
_IDENTITY_CAST_DTYPES = (np.float32, np.complex64)
TABLE_CACHE_SCHEMA_VERSION, PAYLOAD_CHUNK_BYTES = "5.0", 1 << 28
_PAYLOAD_MANIFEST_MAGIC = b"VLPCHNK1"
_PAYLOAD_OWNED_ATTRIBUTES = frozenset(
    {"build_routing", "build_fallback_reason", "builder_revision"}
)
_DTYPE_CONSTRAINED_PAYLOAD_ARRAYS = (
    "mode_normalizers", "kernel_exterior_normalizers",
)
_CHECKSUMMED_RECORD_FIELDS = (
    "n_q_points", "quad_order", "n_pairs", "source_box_extent",
    "case_encoding_base", "case_encoding_shift", "build_method",
    "kernel_type_cached",
)
_SUPPORTED_KERNELS = (
    *(f"{b}{s}" for b in ("Laplace", "Biharmonic")
      for s in ("", *(f"-D{a}" for a in _AXES), *(f"-SrcD{a}" for a in _AXES))),
    "Constant", "Yukawa", *(f"Yukawa-D{a}" for a in _AXES),
    "Cahn-Hilliard", "Cahn-Hilliard-Laplacian", "Cahn-Hilliard-Dx",
    "Cahn-Hilliard-Dy", "Cahn-Hilliard-Laplacian-Dx", "Cahn-Hilliard-Laplacian-Dy",
)
_RECIPE_KERNELS = (
    "Constant",
    *(f"{b}-SrcD{a}" for b in ("Laplace", "Biharmonic") for a in _AXES),
)
_INTERNAL_KERNELS = tuple(
    f"Biharmonic-D{''.join(c)}"
    for k in (2, 3) for c in combinations_with_replacement("xyz", k)
)
_REGISTERED_KERNELS = _SUPPORTED_KERNELS + _INTERNAL_KERNELS
_SLOT_WHERE = "dim=? AND kernel_type=? AND q_order=? AND source_box_level=?"
_ZIP_LOCAL_HEADER_MAGIC, _ZIP_EOCD_MAGIC = b"PK\x03\x04", b"PK\x05\x06"
_NPY_MAGIC_PREFIX = b"\x93NUMPY"
_PARALLEL_DECOMPRESS_MIN_BYTES = 4 * 1024 * 1024
_MAXWELL_WAVE_NUMBER_KEY = "maxwell_wave_number"

@dataclass(frozen=True)
class KernelSpec:
    """Identifies the kernel dimension and canonical cache name."""
    dim: int
    kernel_type: str
    @classmethod
    def from_args(cls, dim, kernel_type):
        """Normalize raw *dim* and *kernel_type* arguments."""
        if (d := int(dim)) <= 0:
            raise ValueError(f"dim must be positive, got {d}")
        return cls(dim=d, kernel_type=str(kernel_type))

@dataclass(frozen=True)
class TableDiscretization:
    """Identifies the quadrature order and source-box level of a table slot."""
    q_order: int
    source_box_level: int = 0
    @classmethod
    def from_args(cls, q_order, source_box_level=0):
        """Normalize raw *q_order* and *source_box_level* arguments."""
        q, lev = int(q_order), int(source_box_level)
        if q <= 0:
            raise ValueError(f"q_order must be positive, got {q}")
        if lev < 0:
            raise ValueError(f"source_box_level must be non-negative, got {lev}")
        return cls(q_order=q, source_box_level=lev)

@dataclass(frozen=True)
class TableRequest:
    """Composite cache key ``(kernel, discretization)`` for a table slot."""
    kernel: KernelSpec
    discretization: TableDiscretization
    @classmethod
    def from_args(cls, dim, kernel_type, q_order, source_box_level=0):
        """Build a :class:`TableRequest` from scalar slot arguments."""
        return cls(
            KernelSpec.from_args(dim, kernel_type),
            TableDiscretization.from_args(q_order, source_box_level),
        )
    @property
    def kernel_spec(self):
        """Alias for :attr:`kernel`."""
        return self.kernel
    @property
    def dim(self):
        """Spatial dimension."""
        return self.kernel.dim
    @property
    def kernel_type(self):
        """Kernel cache identifier."""
        return self.kernel.kernel_type
    @property
    def q_order(self):
        """1D quadrature order per axis."""
        return self.discretization.q_order
    @property
    def source_box_level(self):
        """Tree level of the template source box."""
        return self.discretization.source_box_level

@dataclass(frozen=True)
class TableKernelBundle:
    """Resolved kernel callable, scaling class, and sumpy kernel object."""
    kernel_func: object
    kernel_scale_type: object
    sumpy_kernel: object

@dataclass(frozen=True)
class _WindowedRequest:
    """A request the automatic builder assembles from windowed channels."""
    table: Any
    kernel: Any
    options: dict[str, Any]
    window_theta: float = 16.0

class UnverifiedBuildRoutingError(RuntimeError):
    """Raised when ``VOLUMENTIAL_DUFFY_NO_FALLBACK`` rejects a cached table."""
