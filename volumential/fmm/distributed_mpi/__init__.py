# SPDX-License-Identifier: MIT
"""Multi-node distributed 3D FMM prototype using Loopty MPI primitives.

Provides contiguous Morton-order domain decomposition across :math:`P` MPI
ranks, deterministic zero-replication symmetric List-2 and List-1 collar
schedules, non-blocking irregular halo exchange with interior/boundary M2L
compute/communication overlap, and compatibility with Volumential's 3D
translation engines (``ExpM2L``, ``TaylorM2L``, orthonormal ``Legendre``,
``SO(3)`` generalized spherical harmonics, and a zero-OpenCL pure-NumPy
orthonormal PDE-conforming CPU engine for bare MPI CPU clusters).

Key public components
---------------------
- :class:`MPICommAdapter`, :class:`InProcessMPIComm`,
  :class:`MPI4PyCommAdapter`, and :func:`auto_mpi_comm`: Pluggable
  non-blocking MPI communicator layer that delegates to
  ``loopty.pipeline.mpi`` (``MPICommAdapter`` / ``LoopbackMPIComm`` /
  ``MPI4PyComm``) when ``loopty>=0.16.2`` is installed, with a lightweight
  API-compatible fallback for pure ``mpi4py`` or in-process CI testing.
- :class:`DistributedOctreeGeometry`: Compact Morton-ordered 3D octree
  supporting uniform trees, 2:1-balanced adaptive trees, and conversion
  from :class:`~volumential._runtime.traversal.NativeTreeGeometry`.
- :class:`MortonBrickPartition`: Contiguous Morton-order partitioning of
  every octree level and leaf set across :math:`P` ranks with exact remote
  List-2 multipole collar and List-1 leaf collar extraction.
- :class:`DistributedFMMPlan`: Per-rank deterministic symmetric send/recv
  collar schedules and disjoint interior/boundary 6-cone M2L CSR splits
  with optional ``loopty.pipeline.mpi.compute_csr_halo_plan`` ISL
  verification.
- :class:`DistributedFarFieldMPI`: End-to-end distributed 3D far-field
  driver executing upward ``P2M`` + ``M2M`` (with cross-rank boundary
  reductions), overlapped per-level ``M2L`` (interior ``owned -> owned``
  overlapped with non-blocking ``irecv`` / ``isend`` of remote List-2
  collars, followed by ``waitall`` and boundary ``collar -> owned`` M2L),
  and downward ``L2L`` + ``L2P``.
"""

from __future__ import annotations

import contextlib
from typing import Any  # noqa: F401

import numpy as np  # noqa: F401

from volumential.fmm.distributed_mpi._collars import (
    ConeCSR,
    CrossRankHierarchySchedule,
    DistributedFMMPlan,
    LevelCollarPlan,
    List1CollarPlan,
    PeerCollarSchedule,
    _build_cone_csrs_from_pairs as _build_cone_csrs_from_pairs,
    _build_cross_rank_hierarchy_schedule as _build_cross_rank_hierarchy_schedule,
    _build_symmetric_peer_schedule as _build_symmetric_peer_schedule,
    _maybe_build_loopty_csr_halo as _maybe_build_loopty_csr_halo,
    verify_symmetric_collars,
)
from volumential.fmm.distributed_mpi._comm import (
    _REDUCE_OPS as _REDUCE_OPS,
    MAX_MORTON_LEVEL_3D,
    DistributedEngineKind,
    DistributedKernelType,
    InProcessMPIComm,
    InProcessMPIFabric,
    MPI4PyCommAdapter,
    MPICommAdapter,
    MPIRequest,
    _FallbackRecvRequest as _FallbackRecvRequest,
    _FallbackSendRequest as _FallbackSendRequest,
    _load_loopty_mpi as _load_loopty_mpi,
    _LooptyCommBridge as _LooptyCommBridge,
    _LooptyRequestWrapper as _LooptyRequestWrapper,
    _MPI4PyRequest as _MPI4PyRequest,
    _normalize_reduce_op as _normalize_reduce_op,
    _reduce_values as _reduce_values,
    auto_mpi_comm,
    has_loopty_mpi,
    has_mpi4py,
)
from volumential.fmm.distributed_mpi._engine import (
    DistributedFarFieldMPI,
    DistributedFMMResult,
    DistributedFMMStats,
    _compute_overlap_ratio as _compute_overlap_ratio,
)
from volumential.fmm.distributed_mpi._octree import (
    DistributedOctreeGeometry,
    _canonical_list2_cone_tables_3d as _canonical_list2_cone_tables_3d,
    _list2_offsets_by_parity_3d as _list2_offsets_by_parity_3d,
    _morton3d_compact_lut as _morton3d_compact_lut,
    _morton3d_dilate_lut as _morton3d_dilate_lut,
    decode_morton_3d,
    encode_morton_3d,
)
from volumential.fmm.distributed_mpi._operators import (
    _apply_svd_cone_m2l as _apply_svd_cone_m2l,
    _build_orthonormal_octant_m2m_3d as _build_orthonormal_octant_m2m_3d,
    _build_orthonormal_pde_basis_3d as _build_orthonormal_pde_basis_3d,
    _build_orthonormal_svd_m2l_3d as _build_orthonormal_svd_m2l_3d,
    _DistributedLevelOperators as _DistributedLevelOperators,
    _eval_norm_legendre_1d as _eval_norm_legendre_1d,
    _eval_orthonormal_pde_basis_3d as _eval_orthonormal_pde_basis_3d,
    _legendre_diff2_1d as _legendre_diff2_1d,
    _ooc_cone_cid_remap as _ooc_cone_cid_remap,
    _prepare_volumential_svd_bundle as _prepare_volumential_svd_bundle,
    _walsh_hadamard_8 as _walsh_hadamard_8,
)
from volumential.fmm.distributed_mpi._partition import (
    MortonBrickPartition,
    _lookup_morton_positions as _lookup_morton_positions,
    _partition_contiguous_ranges as _partition_contiguous_ranges,
    _query_rank_list1_pairs as _query_rank_list1_pairs,
    _query_rank_list2_pairs as _query_rank_list2_pairs,
)


__all__ = [
    "MAX_MORTON_LEVEL_3D",
    "ConeCSR",
    "CrossRankHierarchySchedule",
    "DistributedEngineKind",
    "DistributedFMMPlan",
    "DistributedFMMResult",
    "DistributedFMMStats",
    "DistributedFarFieldMPI",
    "DistributedKernelType",
    "DistributedOctreeGeometry",
    "InProcessMPIComm",
    "InProcessMPIFabric",
    "LevelCollarPlan",
    "List1CollarPlan",
    "MPI4PyCommAdapter",
    "MPICommAdapter",
    "MPIRequest",
    "MortonBrickPartition",
    "PeerCollarSchedule",
    "auto_mpi_comm",
    "decode_morton_3d",
    "encode_morton_3d",
    "has_loopty_mpi",
    "has_mpi4py",
    "verify_symmetric_collars",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
