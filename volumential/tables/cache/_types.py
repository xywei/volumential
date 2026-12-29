# SPDX-License-Identifier: MIT
"""Types, constants, and exceptions for the SQLite near-field table cache."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from volumential.tables.table import EXTERNAL_TABLE_BUILD_METHOD


logger = logging.getLogger("NearFieldInteractionTableManager")

_TABLE_BUILD_METHOD = "DuffyRadial"
_ACCEPTED_BUILD_METHODS = (_TABLE_BUILD_METHOD, EXTERNAL_TABLE_BUILD_METHOD)
_VALID_BUILDERS = ("auto", "identity", "duffy")
_IDENTITY_BENIGN_TABLE_KWARGS = frozenset(
    {"progress_bar", "queue", "cl_ctx", "verbose"}
)
#: Request options the automatic builder accepts for an identity build; the
#: kernel options only where they describe the ``kernel_type``'s own kernel.
_IDENTITY_AUTO_REQUEST_KWARGS = frozenset(
    {"dtype", "identity_config", "sumpy_knl", "kernel_extra_kwargs"}
)
#: Table dtypes narrower than the identity builder's float64: such a request
#: is built and stored in float64 and cast when the table is materialized.
_IDENTITY_CAST_DTYPES = (np.float32, np.complex64)
TABLE_CACHE_SCHEMA_VERSION = "5.0"

#: Largest serialized table payload, in bytes, stored as one SQLite value.
#: Larger payloads are stored in chunks of at most this size (and at most half
#: ``SQLITE_LIMIT_LENGTH``) with a CRC-32 manifest in ``payload``.
PAYLOAD_CHUNK_BYTES = 1 << 28
_PAYLOAD_MANIFEST_MAGIC = b"VLPCHNK1"

_PAYLOAD_OWNED_ATTRIBUTES = frozenset(
    {"build_routing", "build_fallback_reason", "builder_revision"}
)
_DTYPE_CONSTRAINED_PAYLOAD_ARRAYS = (
    "mode_normalizers",
    "kernel_exterior_normalizers",
)
_CHECKSUMMED_RECORD_FIELDS = (
    "n_q_points",
    "quad_order",
    "n_pairs",
    "source_box_extent",
    "case_encoding_base",
    "case_encoding_shift",
    "build_method",
    "kernel_type_cached",
)
_SUPPORTED_KERNELS = (
    "Laplace",
    "Laplace-Dx",
    "Laplace-Dy",
    "Laplace-Dz",
    "Laplace-SrcDx",
    "Laplace-SrcDy",
    "Laplace-SrcDz",
    "Biharmonic",
    "Biharmonic-Dx",
    "Biharmonic-Dy",
    "Biharmonic-Dz",
    "Biharmonic-SrcDx",
    "Biharmonic-SrcDy",
    "Biharmonic-SrcDz",
    "Constant",
    "Yukawa",
    "Yukawa-Dx",
    "Yukawa-Dy",
    "Yukawa-Dz",
    "Cahn-Hilliard",
    "Cahn-Hilliard-Laplacian",
    "Cahn-Hilliard-Dx",
    "Cahn-Hilliard-Dy",
    "Cahn-Hilliard-Laplacian-Dx",
    "Cahn-Hilliard-Laplacian-Dy",
)
#: The names above whose tables :mod:`volumential.tables.recipes` assembles.
_RECIPE_KERNELS = (
    "Constant",
    "Laplace-SrcDx",
    "Laplace-SrcDy",
    "Laplace-SrcDz",
    "Biharmonic-SrcDx",
    "Biharmonic-SrcDy",
    "Biharmonic-SrcDz",
)
#: Bases of recipes, stored and served by name but not offered as kernels: the
#: biharmonic's second and third target derivatives, the axes in increasing order.
_INTERNAL_KERNELS = (
    "Biharmonic-Dxx",
    "Biharmonic-Dxy",
    "Biharmonic-Dxz",
    "Biharmonic-Dyy",
    "Biharmonic-Dyz",
    "Biharmonic-Dzz",
    "Biharmonic-Dxxx",
    "Biharmonic-Dxxy",
    "Biharmonic-Dxxz",
    "Biharmonic-Dxyy",
    "Biharmonic-Dxyz",
    "Biharmonic-Dxzz",
    "Biharmonic-Dyyy",
    "Biharmonic-Dyyz",
    "Biharmonic-Dyzz",
    "Biharmonic-Dzzz",
)
_REGISTERED_KERNELS = _SUPPORTED_KERNELS + _INTERNAL_KERNELS
_SLOT_WHERE = "dim=? AND kernel_type=? AND q_order=? AND source_box_level=?"
_ZIP_LOCAL_HEADER_MAGIC = b"PK\x03\x04"
_ZIP_EOCD_MAGIC = b"PK\x05\x06"
_NPY_MAGIC_PREFIX = b"\x93NUMPY"
_PARALLEL_DECOMPRESS_MIN_BYTES = 4 * 1024 * 1024


# {{{ request / spec dataclasses


@dataclass(frozen=True)
class KernelSpec:
    """Identifies the kernel dimension and canonical cache name."""

    dim: int
    kernel_type: str

    @classmethod
    def from_args(cls, dim, kernel_type):
        """Normalize raw *dim* and *kernel_type* arguments."""
        d = int(dim)
        if d <= 0:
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
            kernel=KernelSpec.from_args(dim=dim, kernel_type=kernel_type),
            discretization=TableDiscretization.from_args(
                q_order=q_order, source_box_level=source_box_level
            ),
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


#: Record entry with the wave number of a Maxwell vector potential component.
_MAXWELL_WAVE_NUMBER_KEY = "maxwell_wave_number"


@dataclass(frozen=True)
class _WindowedRequest:
    """A request the automatic builder assembles from windowed channels."""

    table: object  # the WindowedTable
    kernel: object  # the sumpy kernel asked for
    options: dict  # the request's options, with the parameter as a number


class UnverifiedBuildRoutingError(RuntimeError):
    """Raised when ``VOLUMENTIAL_DUFFY_NO_FALLBACK`` rejects a cached table."""


# }}}
