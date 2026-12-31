# SPDX-License-Identifier: MIT
"""MPI communicator adapters delegating directly to ``loopty.pipeline.mpi``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from loopty.pipeline.mpi import (
    LoopbackFabric,
    LoopbackMPIComm,
    MPI4PyComm,
    MPICommAdapter,
    MPIRequest,
    is_mpi4py_available,
)


DistributedEngineKind = Literal[
    "auto", "multipole_cpu", "exp_m2l", "taylor_m2l", "taylor_svd", "legendre", "so3"
]
DistributedKernelType = Literal["laplace", "yukawa", "helmholtz"]
MAX_MORTON_LEVEL_3D: int = 21
InProcessMPIFabric = LoopbackFabric

def has_loopty_mpi() -> bool:
    """Return ``True`` (``loopty.pipeline.mpi`` is a hard dependency)."""
    return True

def has_mpi4py() -> bool:
    """Return ``True`` when ``mpi4py`` is importable without eagerly loading it."""
    return bool(is_mpi4py_available())

class InProcessMPIComm(LoopbackMPIComm):
    """Multi-rank in-process MPI communicator backed by ``loopty.pipeline.mpi``."""

    @property
    def uses_loopty_mpi(self) -> bool:
        """Return ``True`` (backed by ``loopty.pipeline.mpi.LoopbackMPIComm``)."""
        return True

    @classmethod
    def create_world(
        cls, size: int, *, simulated_latency_s: float = 0.0,
        prefer_loopty: bool = True,
    ) -> tuple[InProcessMPIComm, ...]:
        """Create *size* peer communicators sharing one in-process fabric."""
        del prefer_loopty
        p = int(size)
        fabric = LoopbackFabric(p, simulated_latency_s=simulated_latency_s)
        return tuple(cls(rank=r, size=p, fabric=fabric) for r in range(p))

    @classmethod
    def run_world(
        cls, size: int, fn: Callable[[Any], Any], *,
        simulated_latency_s: float = 0.0, prefer_loopty: bool = True,
    ) -> list[Any]:
        """Run ``fn(comm)`` concurrently across *size* in-process MPI ranks."""
        del prefer_loopty
        return super().run_world(
            int(size), fn, simulated_latency_s=simulated_latency_s
        )

class MPI4PyCommAdapter(MPI4PyComm):
    """Real ``mpi4py`` communicator backed by ``loopty.pipeline.mpi.MPI4PyComm``."""

    @property
    def uses_loopty_mpi(self) -> bool:
        """Return ``True`` (backed by ``loopty.pipeline.mpi.MPI4PyComm``)."""
        return True

def auto_mpi_comm(comm: Any = None) -> MPICommAdapter:
    """Wrap an existing communicator or pick the default available adapter."""
    if isinstance(comm, MPICommAdapter):
        return comm
    if comm is not None:
        return MPI4PyCommAdapter(comm)
    return MPI4PyCommAdapter() if has_mpi4py() else InProcessMPIComm(rank=0, size=1)

__all__ = [
    "MAX_MORTON_LEVEL_3D", "DistributedEngineKind", "DistributedKernelType",
    "InProcessMPIComm", "InProcessMPIFabric", "MPI4PyCommAdapter",
    "MPICommAdapter", "MPIRequest", "auto_mpi_comm", "has_loopty_mpi", "has_mpi4py",
]
