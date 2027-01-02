# SPDX-License-Identifier: MIT
"""Multi-node distributed 3D FMM prototype using Loopty MPI primitives."""

from __future__ import annotations

import contextlib

from volumential.fmm.distributed_mpi._collars import (
    ConeCSR,
    CrossRankHierarchySchedule,
    DistributedFMMPlan,
    LevelCollarPlan,
    List1CollarPlan,
    PeerCollarSchedule,
    verify_symmetric_collars,
)
from volumential.fmm.distributed_mpi._comm import (
    MAX_MORTON_LEVEL_3D,
    DistributedEngineKind,
    DistributedKernelType,
    InProcessMPIComm,
    InProcessMPIFabric,
    MPI4PyCommAdapter,
    MPICommAdapter,
    MPIRequest,
    auto_mpi_comm,
    has_loopty_mpi,
    has_mpi4py,
)
from volumential.fmm.distributed_mpi._engine import (
    DistributedFarFieldMPI,
    DistributedFMMResult,
    DistributedFMMStats,
)
from volumential.fmm.distributed_mpi._octree import (
    DistributedOctreeGeometry,
    decode_morton_3d,
    encode_morton_3d,
)
from volumential.fmm.distributed_mpi._partition import MortonBrickPartition


__all__ = [
    "MAX_MORTON_LEVEL_3D", "ConeCSR", "CrossRankHierarchySchedule",
    "DistributedEngineKind", "DistributedFMMPlan", "DistributedFMMResult",
    "DistributedFMMStats", "DistributedFarFieldMPI", "DistributedKernelType",
    "DistributedOctreeGeometry", "InProcessMPIComm", "InProcessMPIFabric",
    "LevelCollarPlan", "List1CollarPlan", "MPI4PyCommAdapter", "MPICommAdapter",
    "MPIRequest", "MortonBrickPartition", "PeerCollarSchedule", "auto_mpi_comm",
    "decode_morton_3d", "encode_morton_3d", "has_loopty_mpi", "has_mpi4py",
    "verify_symmetric_collars",
]
for _name in __all__:
    if (_obj := globals().get(_name)) is not None and getattr(
        _obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _obj.__module__ = __name__
del _name, _obj, contextlib
