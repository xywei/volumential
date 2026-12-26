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

import abc
import importlib.util
import itertools
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss


#: Supported distributed FMM translation engine identifiers.
DistributedEngineKind = Literal[
    "auto",
    "multipole_cpu",
    "exp_m2l",
    "taylor_m2l",
    "taylor_svd",
    "legendre",
    "so3",
]

#: Supported 3D PDE kernel families.
DistributedKernelType = Literal["laplace", "yukawa", "helmholtz"]

#: Maximum 3D tree level whose Morton key fits in signed ``int64``.
MAX_MORTON_LEVEL_3D: int = 21

_REDUCE_OPS = frozenset({"sum", "max", "min", "prod"})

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


# {{{ Optional Loopty MPI and mpi4py detection


@lru_cache(maxsize=1)
def _load_loopty_mpi() -> Any | None:
    """Return the ``loopty.pipeline.mpi`` module if available, else ``None``."""
    try:
        import loopty.pipeline.mpi as loopty_mpi
    except ImportError:
        return None
    return loopty_mpi


def has_loopty_mpi() -> bool:
    """Return ``True`` when ``loopty.pipeline.mpi`` is importable."""
    return _load_loopty_mpi() is not None


def has_mpi4py() -> bool:
    """Return ``True`` when ``mpi4py`` is importable without eagerly loading it."""
    return importlib.util.find_spec("mpi4py") is not None


# }}}


# {{{ Pluggable Non-Blocking MPI Communicator Adapters


class MPIRequest(abc.ABC):
    """Handle for an in-flight non-blocking MPI send or receive."""

    @abc.abstractmethod
    def wait(self) -> None:
        """Block until the associated non-blocking transfer finishes."""


class MPICommAdapter(abc.ABC):
    """Pluggable non-blocking communicator interface for distributed 3D FMM."""

    @property
    @abc.abstractmethod
    def rank(self) -> int:
        """Zero-based rank identifier of the local process."""

    @property
    @abc.abstractmethod
    def size(self) -> int:
        """Total number of ranks in the communicator."""

    @abc.abstractmethod
    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> MPIRequest:
        """Post a non-blocking send of contiguous array *buf* to *dest*."""

    @abc.abstractmethod
    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> MPIRequest:
        """Post a non-blocking receive into *buf* from *source*."""

    def waitall(self, requests: Sequence[MPIRequest]) -> None:
        """Wait for every request in *requests* to complete."""
        for req in requests:
            req.wait()

    @abc.abstractmethod
    def allreduce(self, data: Any, op: str = "sum") -> Any:
        """Perform a collective reduction across all ranks."""

    @abc.abstractmethod
    def allgather(self, data: Any) -> list[Any]:
        """Gather *data* from all ranks into an ordered list of length ``size``."""

    @abc.abstractmethod
    def barrier(self) -> None:
        """Synchronize all ranks in the communicator."""

    def neighbor_alltoallv(
        self,
        send_map: Mapping[int, np.ndarray],
        recv_map: Mapping[int, np.ndarray],
        *,
        tag_map_send: Mapping[int, int] | None = None,
        tag_map_recv: Mapping[int, int] | None = None,
        tag_base: int = 20_000,
    ) -> list[MPIRequest]:
        """Post deadlock-free non-blocking irregular neighbor exchanges.

        Posts all receives before sends and returns request handles so the
        caller can overlap interior computation before calling :meth:`waitall`.
        """
        reqs: list[MPIRequest] = []
        for peer in sorted(recv_map):
            tag = (
                tag_map_recv[peer]
                if tag_map_recv is not None and peer in tag_map_recv
                else tag_base + self.rank
            )
            reqs.append(self.irecv(recv_map[peer], source=peer, tag=tag))
        for peer in sorted(send_map):
            tag = (
                tag_map_send[peer]
                if tag_map_send is not None and peer in tag_map_send
                else tag_base + peer
            )
            reqs.append(self.isend(send_map[peer], dest=peer, tag=tag))
        return reqs


def _normalize_reduce_op(op: str) -> str:
    """Validate and normalize a collective reduction operator name."""
    key = str(op).strip().lower()
    if key not in _REDUCE_OPS:
        raise ValueError(
            f"unsupported MPI reduction op {op!r}; expected one of "
            f"{sorted(_REDUCE_OPS)}"
        )
    return key


def _reduce_values(values: list[Any], op: str) -> Any:
    """Combine a list of per-rank scalars or arrays with reduction *op*."""
    key = _normalize_reduce_op(op)
    first = values[0]
    is_arr = isinstance(first, np.ndarray)
    arrs = [np.asarray(v) for v in values]
    acc = arrs[0].copy()
    if key == "sum":
        for arr in arrs[1:]:
            acc = acc + arr
    elif key == "prod":
        for arr in arrs[1:]:
            acc = acc * arr
    elif key == "max":
        for arr in arrs[1:]:
            acc = np.maximum(acc, arr)
    else:
        for arr in arrs[1:]:
            acc = np.minimum(acc, arr)
    return acc if is_arr else acc.item()


class _LooptyRequestWrapper(MPIRequest):
    """Wrap a ``loopty.pipeline.mpi.MPIRequest`` under :class:`MPIRequest`."""

    __slots__ = ("_inner",)

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def wait(self) -> None:
        """Wait for the wrapped Loopty MPI request."""
        self._inner.wait()


class _LooptyCommBridge(MPICommAdapter):
    """Bridge any ``loopty.pipeline.mpi.MPICommAdapter`` seamlessly."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def inner(self) -> Any:
        """Return the underlying ``loopty.pipeline.mpi`` communicator."""
        return self._inner

    @property
    def rank(self) -> int:
        """Rank index reported by the underlying Loopty communicator."""
        return int(self._inner.rank)

    @property
    def size(self) -> int:
        """Communicator size reported by the underlying Loopty communicator."""
        return int(self._inner.size)

    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> MPIRequest:
        """Forward non-blocking send to Loopty's communicator."""
        return _LooptyRequestWrapper(
            self._inner.isend(np.ascontiguousarray(buf), int(dest), tag=int(tag))
        )

    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> MPIRequest:
        """Forward non-blocking receive to Loopty's communicator."""
        return _LooptyRequestWrapper(
            self._inner.irecv(buf, int(source), tag=int(tag))
        )

    def waitall(self, requests: Sequence[MPIRequest]) -> None:
        """Batch-wait all wrapped Loopty requests."""
        if not requests:
            return
        inners = [
            r._inner for r in requests if isinstance(r, _LooptyRequestWrapper)
        ]
        if len(inners) == len(requests):
            self._inner.waitall(inners)
        else:
            for req in requests:
                req.wait()

    def allreduce(self, data: Any, op: str = "sum") -> Any:
        """Forward collective reduction to Loopty's communicator."""
        return self._inner.allreduce(data, op=_normalize_reduce_op(op))

    def allgather(self, data: Any) -> list[Any]:
        """Forward collective allgather to Loopty's communicator."""
        return list(self._inner.allgather(data))

    def barrier(self) -> None:
        """Forward collective barrier to Loopty's communicator."""
        self._inner.barrier()


class _FallbackSendRequest(MPIRequest):
    """Completed in-process send request handle."""

    __slots__ = ()

    def wait(self) -> None:
        """Return immediately because the send buffer was already queued."""
        return None


class _FallbackRecvRequest(MPIRequest):
    """Deferred in-process receive request with optional simulated latency."""

    __slots__ = ("_buf", "_dest", "_done", "_fabric", "_source", "_tag")

    def __init__(
        self,
        fabric: InProcessMPIFabric,
        source: int,
        dest: int,
        tag: int,
        buf: np.ndarray,
    ) -> None:
        self._fabric = fabric
        self._source = int(source)
        self._dest = int(dest)
        self._tag = int(tag)
        self._buf = buf
        self._done = False

    def wait(self) -> None:
        """Block until the matching message arrives and copy into ``buf``."""
        if self._done:
            return
        payload, ready_at = self._fabric._pop_message(
            self._source, self._dest, self._tag
        )
        rem = ready_at - time.perf_counter()
        if rem > 0.0:
            time.sleep(rem)
        expected_bytes = int(self._buf.nbytes)
        if len(payload) != expected_bytes:
            raise RuntimeError(
                f"InProcessMPIComm recv size mismatch on "
                f"(src={self._source}, dst={self._dest}, tag={self._tag}): "
                f"got {len(payload)} bytes, expected {expected_bytes}"
            )
        if expected_bytes > 0:
            arr = np.frombuffer(payload, dtype=self._buf.dtype).reshape(
                self._buf.shape
            )
            np.copyto(self._buf, arr)
        self._done = True


class InProcessMPIFabric:
    """Thread-safe in-process message fabric for multi-rank tests without MPI."""

    def __init__(self, size: int, *, simulated_latency_s: float = 0.0) -> None:
        p = int(size)
        if p < 1:
            raise ValueError(f"size must be >= 1, got {size!r}")
        if simulated_latency_s < 0.0:
            raise ValueError("simulated_latency_s must be >= 0.0")
        self.size = p
        self.simulated_latency_s = float(simulated_latency_s)
        self._cond = threading.Condition()
        self._mailboxes: dict[
            tuple[int, int, int], deque[tuple[bytes, float]]
        ] = {}
        self._aborted: BaseException | None = None
        self._barrier_gen = 0
        self._barrier_count = 0
        self._coll_gen = 0
        self._coll_slots: dict[int, Any] = {}
        self._coll_results: dict[int, Any] = {}
        self._coll_remaining: dict[int, int] = {}

    def abort(self, exc: BaseException) -> None:
        """Abort all waiting peer threads with exception *exc*."""
        with self._cond:
            if self._aborted is None:
                self._aborted = exc
            self._cond.notify_all()

    def _check_aborted_locked(self) -> None:
        """Raise ``RuntimeError`` if another rank aborted the fabric."""
        if self._aborted is not None:
            raise RuntimeError(
                f"InProcessMPIFabric aborted by peer rank: {self._aborted!r}"
            ) from self._aborted

    def _push_message(
        self, source: int, dest: int, tag: int, payload: bytes
    ) -> None:
        """Enqueue a serialized payload with optional simulated wire delay."""
        ready_at = time.perf_counter() + self.simulated_latency_s
        with self._cond:
            self._check_aborted_locked()
            key = (source, dest, tag)
            self._mailboxes.setdefault(key, deque()).append((payload, ready_at))
            self._cond.notify_all()

    def _pop_message(
        self, source: int, dest: int, tag: int
    ) -> tuple[bytes, float]:
        """Dequeue the next matching ``(source, dest, tag)`` payload."""
        key = (source, dest, tag)
        with self._cond:
            while True:
                self._check_aborted_locked()
                queue = self._mailboxes.get(key)
                if queue:
                    return queue.popleft()
                self._cond.wait(timeout=0.05)

    def _barrier(self) -> None:
        """Generation-isolated thread barrier across all ranks."""
        if self.size == 1:
            return
        with self._cond:
            gen = self._barrier_gen
            self._barrier_count += 1
            if self._barrier_count == self.size:
                self._barrier_count = 0
                self._barrier_gen += 1
                self._cond.notify_all()
                return
            while self._barrier_gen == gen:
                self._check_aborted_locked()
                self._cond.wait(timeout=0.05)

    def _collective(
        self,
        rank: int,
        value: Any,
        combine: Callable[[list[Any]], Any],
    ) -> Any:
        """Generation-isolated collective operation across all ranks."""
        if self.size == 1:
            return combine([value])
        with self._cond:
            gen = self._coll_gen
            self._coll_slots[rank] = value
            if len(self._coll_slots) == self.size:
                ordered = [self._coll_slots[r] for r in range(self.size)]
                result = combine(ordered)
                self._coll_results[gen] = result
                self._coll_remaining[gen] = self.size - 1
                self._coll_slots.clear()
                self._coll_gen += 1
                self._cond.notify_all()
                return result
            while self._coll_gen == gen:
                self._check_aborted_locked()
                self._cond.wait(timeout=0.05)
            result = self._coll_results[gen]
            rem = self._coll_remaining[gen] - 1
            if rem <= 0:
                del self._coll_results[gen]
                del self._coll_remaining[gen]
            else:
                self._coll_remaining[gen] = rem
            return result


class InProcessMPIComm(MPICommAdapter):
    """Multi-rank in-process MPI communicator for zero-``mpi4py`` CI tests.

    Automatically delegates to ``loopty.pipeline.mpi.LoopbackMPIComm`` when
    ``loopty>=0.16.2`` is installed, and falls back to
    :class:`InProcessMPIFabric` otherwise.
    """

    def __init__(
        self,
        rank: int = 0,
        size: int = 1,
        fabric: InProcessMPIFabric | None = None,
        *,
        simulated_latency_s: float = 0.0,
        _loopty_comm: Any = None,
    ) -> None:
        r = int(rank)
        p = int(size)
        if r < 0 or p < 1 or r >= p:
            raise ValueError(f"invalid (rank={rank}, size={size})")
        self._rank = r
        self._size = p
        self._loopty_comm = _loopty_comm
        self._fabric = (
            None
            if _loopty_comm is not None
            else (
                fabric
                if fabric is not None
                else InProcessMPIFabric(p, simulated_latency_s=simulated_latency_s)
            )
        )

    @property
    def rank(self) -> int:
        """Zero-based rank identifier."""
        return self._rank

    @property
    def size(self) -> int:
        """Total number of simulated MPI ranks."""
        return self._size

    @property
    def uses_loopty_mpi(self) -> bool:
        """Return ``True`` if backed by ``loopty.pipeline.mpi``."""
        return self._loopty_comm is not None

    @classmethod
    def create_world(
        cls,
        size: int,
        *,
        simulated_latency_s: float = 0.0,
        prefer_loopty: bool = True,
    ) -> tuple[InProcessMPIComm, ...]:
        """Create *size* peer communicators sharing one in-process fabric."""
        p = int(size)
        lm = _load_loopty_mpi() if prefer_loopty else None
        if lm is not None and hasattr(lm, "LoopbackMPIComm"):
            inner_comms = lm.LoopbackMPIComm.create_world(
                p, simulated_latency_s=simulated_latency_s
            )
            return tuple(
                cls(rank=r, size=p, _loopty_comm=inner_comms[r]) for r in range(p)
            )
        fabric = InProcessMPIFabric(p, simulated_latency_s=simulated_latency_s)
        return tuple(cls(rank=r, size=p, fabric=fabric) for r in range(p))

    @classmethod
    def run_world(
        cls,
        size: int,
        fn: Callable[[InProcessMPIComm], Any],
        *,
        simulated_latency_s: float = 0.0,
        prefer_loopty: bool = True,
    ) -> list[Any]:
        """Run ``fn(comm)`` concurrently across *size* in-process MPI ranks."""
        comms = cls.create_world(
            size,
            simulated_latency_s=simulated_latency_s,
            prefer_loopty=prefer_loopty,
        )
        if len(comms) == 1:
            return [fn(comms[0])]

        results: list[Any] = [None] * len(comms)
        errors: list[BaseException | None] = [None] * len(comms)

        def _worker(r: int) -> None:
            try:
                results[r] = fn(comms[r])
            except BaseException as exc:
                errors[r] = exc
                if comms[r]._loopty_comm is not None:
                    comms[r]._loopty_comm.fabric.abort(exc)
                elif comms[r]._fabric is not None:
                    comms[r]._fabric.abort(exc)

        threads = [
            threading.Thread(
                target=_worker, args=(r,), name=f"vol-fmm-mpi-rank-{r}"
            )
            for r in range(len(comms))
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        for err in errors:
            if err is not None:
                raise err
        return results

    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> MPIRequest:
        """Post a non-blocking send of contiguous *buf* to *dest*."""
        if self._loopty_comm is not None:
            return _LooptyRequestWrapper(
                self._loopty_comm.isend(
                    np.ascontiguousarray(buf), int(dest), tag=int(tag)
                )
            )
        d = int(dest)
        if d < 0 or d >= self._size:
            raise RuntimeError(
                f"invalid dest rank {d} for comm size {self._size}"
            )
        assert self._fabric is not None
        arr = np.ascontiguousarray(buf)
        self._fabric._push_message(self._rank, d, int(tag), arr.tobytes())
        return _FallbackSendRequest()

    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> MPIRequest:
        """Post a non-blocking receive into *buf* from *source*."""
        if self._loopty_comm is not None:
            return _LooptyRequestWrapper(
                self._loopty_comm.irecv(buf, int(source), tag=int(tag))
            )
        s = int(source)
        if s < 0 or s >= self._size:
            raise RuntimeError(
                f"invalid source rank {s} for comm size {self._size}"
            )
        assert self._fabric is not None
        return _FallbackRecvRequest(self._fabric, s, self._rank, int(tag), buf)

    def waitall(self, requests: Sequence[MPIRequest]) -> None:
        """Wait for all pending non-blocking requests to complete."""
        if self._loopty_comm is not None:
            inners = [
                r._inner for r in requests if isinstance(r, _LooptyRequestWrapper)
            ]
            if len(inners) == len(requests):
                self._loopty_comm.waitall(inners)
                return
        for req in requests:
            req.wait()

    def allreduce(self, data: Any, op: str = "sum") -> Any:
        """Perform a collective reduction across all simulated ranks."""
        key = _normalize_reduce_op(op)
        if self._loopty_comm is not None:
            return self._loopty_comm.allreduce(data, op=key)
        assert self._fabric is not None
        payload = data.copy() if isinstance(data, np.ndarray) else data
        res = self._fabric._collective(
            self._rank, payload, lambda vals: _reduce_values(vals, key)
        )
        return res.copy() if isinstance(res, np.ndarray) else res

    def allgather(self, data: Any) -> list[Any]:
        """Gather *data* from every rank in rank order."""
        if self._loopty_comm is not None:
            return list(self._loopty_comm.allgather(data))
        assert self._fabric is not None
        payload = data.copy() if isinstance(data, np.ndarray) else data
        out = self._fabric._collective(self._rank, payload, list)
        return [x.copy() if isinstance(x, np.ndarray) else x for x in out]

    def barrier(self) -> None:
        """Synchronize all simulated ranks."""
        if self._loopty_comm is not None:
            self._loopty_comm.barrier()
            return
        assert self._fabric is not None
        self._fabric._barrier()


class _MPI4PyRequest(MPIRequest):
    """Wrap an ``mpi4py.MPI.Request`` handle."""

    __slots__ = ("_req",)

    def __init__(self, req: Any) -> None:
        self._req = req

    def wait(self) -> None:
        """Block until the underlying ``mpi4py`` request finishes."""
        self._req.Wait()


class MPI4PyCommAdapter(MPICommAdapter):
    """Real ``mpi4py`` non-blocking communicator backend.

    Delegates to ``loopty.pipeline.mpi.MPI4PyComm`` when ``loopty>=0.16.2`` is
    installed, or directly wraps ``mpi4py.MPI.COMM_WORLD`` otherwise.
    """

    def __init__(self, comm: Any = None) -> None:
        lm = _load_loopty_mpi()
        if lm is not None and hasattr(lm, "MPI4PyComm"):
            self._loopty_comm: Any | None = lm.MPI4PyComm(comm)
            self._mpi: Any | None = None
            self._comm: Any | None = self._loopty_comm.raw
            return

        try:
            from mpi4py import MPI
        except ImportError as exc:
            raise RuntimeError(
                "MPI4PyCommAdapter requires mpi4py; install mpi4py or use "
                "InProcessMPIComm"
            ) from exc
        self._loopty_comm = None
        self._mpi = MPI
        self._comm = MPI.COMM_WORLD if comm is None else comm

    @property
    def rank(self) -> int:
        """Zero-based MPI rank."""
        if self._loopty_comm is not None:
            return int(self._loopty_comm.rank)
        assert self._comm is not None
        return int(self._comm.Get_rank())

    @property
    def size(self) -> int:
        """Total MPI communicator size."""
        if self._loopty_comm is not None:
            return int(self._loopty_comm.size)
        assert self._comm is not None
        return int(self._comm.Get_size())

    @property
    def uses_loopty_mpi(self) -> bool:
        """Return ``True`` if backed by ``loopty.pipeline.mpi.MPI4PyComm``."""
        return self._loopty_comm is not None

    @property
    def raw(self) -> Any:
        """Return the underlying ``mpi4py.MPI.Comm`` object."""
        return self._comm

    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> MPIRequest:
        """Post a non-blocking ``MPI_Isend`` of contiguous *buf*."""
        arr = np.ascontiguousarray(buf)
        if self._loopty_comm is not None:
            return _LooptyRequestWrapper(
                self._loopty_comm.isend(arr, int(dest), tag=int(tag))
            )
        assert self._comm is not None
        return _MPI4PyRequest(
            self._comm.Isend(arr, dest=int(dest), tag=int(tag))
        )

    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> MPIRequest:
        """Post a non-blocking ``MPI_Irecv`` into contiguous *buf*."""
        if self._loopty_comm is not None:
            return _LooptyRequestWrapper(
                self._loopty_comm.irecv(buf, int(source), tag=int(tag))
            )
        assert self._comm is not None
        return _MPI4PyRequest(
            self._comm.Irecv(buf, source=int(source), tag=int(tag))
        )

    def waitall(self, requests: Sequence[MPIRequest]) -> None:
        """Complete all pending non-blocking requests via ``MPI_Waitall``."""
        if not requests:
            return
        if self._loopty_comm is not None:
            inners = [
                r._inner for r in requests if isinstance(r, _LooptyRequestWrapper)
            ]
            if len(inners) == len(requests):
                self._loopty_comm.waitall(inners)
                return
        if self._mpi is not None:
            raw_reqs = [
                r._req for r in requests if isinstance(r, _MPI4PyRequest)
            ]
            if len(raw_reqs) == len(requests):
                self._mpi.Request.Waitall(raw_reqs)
                return
        for req in requests:
            req.wait()

    def allreduce(self, data: Any, op: str = "sum") -> Any:
        """Perform a collective ``MPI_Allreduce`` across all ranks."""
        key = _normalize_reduce_op(op)
        if self._loopty_comm is not None:
            return self._loopty_comm.allreduce(data, op=key)
        assert self._mpi is not None and self._comm is not None
        mpi_op = {
            "sum": self._mpi.SUM,
            "max": self._mpi.MAX,
            "min": self._mpi.MIN,
            "prod": self._mpi.PROD,
        }[key]
        if isinstance(data, np.ndarray):
            send = np.ascontiguousarray(data)
            recv = np.empty_like(send)
            self._comm.Allreduce(send, recv, op=mpi_op)
            return recv
        return self._comm.allreduce(data, op=mpi_op)

    def allgather(self, data: Any) -> list[Any]:
        """Gather Python objects or arrays from all MPI ranks."""
        if self._loopty_comm is not None:
            return list(self._loopty_comm.allgather(data))
        assert self._comm is not None
        return list(self._comm.allgather(data))

    def barrier(self) -> None:
        """Synchronize all ranks with ``MPI_Barrier``."""
        if self._loopty_comm is not None:
            self._loopty_comm.barrier()
            return
        assert self._comm is not None
        self._comm.Barrier()


def auto_mpi_comm(comm: Any = None) -> MPICommAdapter:
    """Wrap an existing communicator or pick the default available adapter."""
    if isinstance(comm, MPICommAdapter):
        return comm
    lm = _load_loopty_mpi()
    if (
        lm is not None
        and hasattr(lm, "MPICommAdapter")
        and isinstance(comm, lm.MPICommAdapter)
    ):
        return _LooptyCommBridge(comm)
    if comm is not None:
        return MPI4PyCommAdapter(comm)
    if has_mpi4py():
        return MPI4PyCommAdapter()
    return InProcessMPIComm(rank=0, size=1)


# }}}


# {{{ 64-bit 3D Morton Encoding / Decoding & Octree Geometry


@lru_cache(maxsize=1)
def _morton3d_dilate_lut() -> np.ndarray:
    """Return a 256-entry ``uint64`` 3D bit-dilation lookup table."""
    lut = np.zeros(256, dtype=np.uint64)
    for val in range(256):
        acc = 0
        for bit in range(8):
            if (val >> bit) & 1:
                acc |= 1 << (3 * bit)
        lut[val] = np.uint64(acc)
    return lut


@lru_cache(maxsize=1)
def _morton3d_compact_lut() -> np.ndarray:
    """Return a 512-entry ``uint64`` inverse 3D bit-compaction lookup table."""
    lut = np.zeros(512, dtype=np.uint64)
    for val in range(512):
        acc = 0
        for bit in range(3):
            if (val >> (3 * bit)) & 1:
                acc |= 1 << bit
        lut[val] = np.uint64(acc)
    return lut


def encode_morton_3d(coords: np.ndarray) -> np.ndarray:
    """Encode ``(N, 3)`` nonnegative integer coordinates to ``int64`` Morton keys.

    Supports coordinates in ``[0, 2**21)`` (up to uniform level ``21``).
    """
    pts = np.asarray(coords, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3), got {pts.shape!r}")
    if pts.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if int(np.min(pts)) < 0 or int(np.max(pts)) >= (1 << MAX_MORTON_LEVEL_3D):
        raise OverflowError(
            f"3D coordinates must lie in [0, 2**{MAX_MORTON_LEVEL_3D})"
        )
    lut = _morton3d_dilate_lut()
    keys = np.zeros(pts.shape[0], dtype=np.uint64)
    for ax in range(3):
        u = pts[:, ax].astype(np.uint64, copy=False)
        dil = (
            lut[u & np.uint64(0xFF)]
            | (lut[(u >> np.uint64(8)) & np.uint64(0xFF)] << np.uint64(24))
            | (lut[(u >> np.uint64(16)) & np.uint64(0x1F)] << np.uint64(48))
        )
        keys |= dil << np.uint64(ax)
    return keys.astype(np.int64)


def decode_morton_3d(keys: np.ndarray, level: int) -> np.ndarray:
    """Decode ``int64`` 3D Morton keys at *level* into ``(N, 3)`` coordinates."""
    lev = int(level)
    if lev < 0 or lev > MAX_MORTON_LEVEL_3D:
        raise ValueError(f"level must be in [0, {MAX_MORTON_LEVEL_3D}], got {lev}")
    k = np.asarray(keys, dtype=np.int64)
    if k.ndim != 1:
        raise ValueError(f"keys must be 1D, got shape {k.shape!r}")
    if k.size == 0:
        return np.empty((0, 3), dtype=np.int64)
    if int(np.min(k)) < 0 or int(np.max(k)) >= (1 << (3 * lev)):
        raise ValueError(f"Morton key out of range [0, 8**{lev})")
    lut = _morton3d_compact_lut()
    ku = k.astype(np.uint64, copy=False)
    coords = np.zeros((k.size, 3), dtype=np.int64)
    n_chunks = max(1, (lev + 2) // 3)
    for ax in range(3):
        shifted = ku >> np.uint64(ax)
        acc = np.zeros(k.size, dtype=np.uint64)
        for ch in range(n_chunks):
            chunk_bits = (shifted >> np.uint64(9 * ch)) & np.uint64(0x1FF)
            acc |= lut[chunk_bits] << np.uint64(3 * ch)
        coords[:, ax] = acc.astype(np.int64)
    return coords


@lru_cache(maxsize=1)
def _list2_offsets_by_parity_3d() -> np.ndarray:
    """Return ``(8, 189, 3)`` exact same-level List-2 integer offsets per parity."""
    out = np.empty((8, 189, 3), dtype=np.int64)
    for pidx in range(8):
        px = pidx & 1
        py = (pidx >> 1) & 1
        pz = (pidx >> 2) & 1
        rows: list[tuple[int, int, int]] = []
        for dx in range(-2 - px, 4 - px):
            for dy in range(-2 - py, 4 - py):
                for dz in range(-2 - pz, 4 - pz):
                    if max(abs(dx), abs(dy), abs(dz)) >= 2:
                        rows.append((dx, dy, dz))
        out[pidx] = np.asarray(rows, dtype=np.int64)
    return out


@lru_cache(maxsize=1)
def _canonical_list2_cone_tables_3d() -> tuple[
    tuple[np.ndarray, ...], np.ndarray, np.ndarray
]:
    """Return 3D 6-cone local offset tables and packed ``7^3`` cone/cid LUTs.

    Matches ``volumential.fmm.exp_m2l.canonical_list2_cone_tables`` and
    ``volumential.fmm.taylor_m2l.operators.canonical_list2_cone_tables(3)``
    bit-for-bit without importing OpenCL or Loopty.
    """
    cone_lists: list[list[tuple[int, int, int]]] = [[] for _ in range(6)]
    cone_lut = np.full(343, -1, dtype=np.int32)
    cid_lut = np.full(343, -1, dtype=np.int32)

    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if max(abs(dx), abs(dy), abs(dz)) < 2:
                    continue
                if abs(dz) >= 2:
                    if dz > 0:
                        cone = 0
                        loc = (dx, dy, dz)
                    else:
                        cone = 1
                        loc = (dx, dy, -dz)
                elif abs(dy) >= 2:
                    if dy > 0:
                        cone = 2
                        loc = (dz, dx, dy)
                    else:
                        cone = 3
                        loc = (dz, dx, -dy)
                elif dx > 0:
                    cone = 4
                    loc = (dy, dz, dx)
                else:
                    cone = 5
                    loc = (dy, dz, -dx)
                packed = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                cone_lut[packed] = cone
                cid_lut[packed] = len(cone_lists[cone])
                cone_lists[cone].append(loc)

    cone_offs = tuple(np.asarray(c, dtype=np.int32) for c in cone_lists)
    return cone_offs, cone_lut, cid_lut


@dataclass(frozen=True)
class DistributedOctreeGeometry:
    """Morton-sorted 3D FMM octree geometry supporting uniform and adaptive trees.

    Every level ``l in 0..max_level`` stores its active boxes in strictly
    increasing 3D Morton order. All global leaf arrays are sorted in
    increasing fine-equivalent Morton order ``morton_key << (3 * (max_level - l))``.
    """

    nlevels: int
    root_extent: float
    root_center: tuple[float, float, float]
    level_morton_keys: tuple[np.ndarray, ...]
    level_coords: tuple[np.ndarray, ...]
    level_parent_pos: tuple[np.ndarray, ...]
    level_child_octant: tuple[np.ndarray, ...]
    level_is_leaf: tuple[np.ndarray, ...]
    leaf_levels: np.ndarray
    leaf_pos_in_level: np.ndarray
    leaf_fine_morton_keys: np.ndarray
    is_uniform: bool

    @property
    def dim(self) -> int:
        """Spatial dimension (always ``3``)."""
        return 3

    @property
    def max_level(self) -> int:
        """Deepest octree level ``nlevels - 1``."""
        return self.nlevels - 1

    @property
    def n_leaves(self) -> int:
        """Total number of leaf boxes across all levels."""
        return int(self.leaf_levels.size)

    @property
    def total_boxes(self) -> int:
        """Total number of boxes across all levels ``0..max_level``."""
        return sum(int(k.size) for k in self.level_morton_keys)

    def n_boxes_at_level(self, level: int) -> int:
        """Return the number of boxes at octree *level*."""
        return int(self.level_morton_keys[int(level)].size)

    def box_extent(self, level: int) -> float:
        """Return box side length at *level*."""
        return float(self.root_extent) * (0.5 ** int(level))

    def box_centers_at_level(self, level: int) -> np.ndarray:
        """Return ``(n_boxes_l, 3)`` physical centers for all boxes at *level*."""
        lev = int(level)
        b_l = self.box_extent(lev)
        origin = np.asarray(self.root_center, dtype=np.float64) - 0.5 * float(
            self.root_extent
        )
        return origin[None, :] + (
            self.level_coords[lev].astype(np.float64) + 0.5
        ) * b_l

    def leaf_centers(self) -> np.ndarray:
        """Return ``(n_leaves, 3)`` physical centers in global leaf Morton order."""
        out = np.empty((self.n_leaves, 3), dtype=np.float64)
        for lev in range(self.nlevels):
            mask = self.leaf_levels == lev
            if not bool(np.any(mask)):
                continue
            ctrs_l = self.box_centers_at_level(lev)
            out[mask] = ctrs_l[self.leaf_pos_in_level[mask]]
        return out

    def leaf_quadrature_points_and_weights(
        self, quad_order: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(points (n_leaves, q^3, 3), weights (n_leaves, q^3))``.

        Uses tensor-product Gauss-Legendre volume quadrature on every leaf box
        in global Morton leaf order.
        """
        q = int(quad_order)
        if q < 1:
            raise ValueError(f"quad_order must be >= 1, got {quad_order!r}")
        xi_1d, w_1d = leggauss(q)
        xi_u = 0.5 * xi_1d
        w_u = 0.5 * w_1d
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        wx, wy, wz = np.meshgrid(w_u, w_u, w_u, indexing="ij")
        ref_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        ref_w = (wx * wy * wz).ravel()
        n_q = q**3

        pts = np.empty((self.n_leaves, n_q, 3), dtype=np.float64)
        wts = np.empty((self.n_leaves, n_q), dtype=np.float64)
        ctrs = self.leaf_centers()
        for lev in range(self.nlevels):
            idx = np.flatnonzero(self.leaf_levels == lev)
            if idx.size == 0:
                continue
            b_l = self.box_extent(lev)
            pts[idx] = ctrs[idx, None, :] + b_l * ref_pts[None, :, :]
            wts[idx] = (b_l**3) * ref_w[None, :]
        return pts, wts

    @classmethod
    def uniform(
        cls,
        nlevels: int,
        *,
        root_extent: float = 2.0,
        root_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> DistributedOctreeGeometry:
        """Build a uniform 3D octree of depth ``L = nlevels - 1``."""
        nl = int(nlevels)
        if nl < 2:
            raise ValueError(f"nlevels must be >= 2, got {nlevels!r}")
        max_lev = nl - 1
        if max_lev > MAX_MORTON_LEVEL_3D:
            raise OverflowError(
                f"max_level={max_lev} exceeds MAX_MORTON_LEVEL_3D="
                f"{MAX_MORTON_LEVEL_3D}"
            )

        level_keys: list[np.ndarray] = []
        level_coords: list[np.ndarray] = []
        level_parents: list[np.ndarray] = []
        level_octs: list[np.ndarray] = []
        level_leaf: list[np.ndarray] = []

        for lev in range(nl):
            n_b = 1 << (3 * lev)
            keys = np.arange(n_b, dtype=np.int64)
            coords = decode_morton_3d(keys, lev)
            if lev == 0:
                parents = np.array([-1], dtype=np.int32)
                octs = np.array([0], dtype=np.int8)
            else:
                parents = (keys >> 3).astype(np.int32)
                octs = (keys & 7).astype(np.int8)
            is_lf = np.full(n_b, lev == max_lev, dtype=bool)
            level_keys.append(keys)
            level_coords.append(coords)
            level_parents.append(parents)
            level_octs.append(octs)
            level_leaf.append(is_lf)

        n_leaves = 1 << (3 * max_lev)
        return cls(
            nlevels=nl,
            root_extent=float(root_extent),
            root_center=(
                float(root_center[0]),
                float(root_center[1]),
                float(root_center[2]),
            ),
            level_morton_keys=tuple(level_keys),
            level_coords=tuple(level_coords),
            level_parent_pos=tuple(level_parents),
            level_child_octant=tuple(level_octs),
            level_is_leaf=tuple(level_leaf),
            leaf_levels=np.full(n_leaves, max_lev, dtype=np.int32),
            leaf_pos_in_level=np.arange(n_leaves, dtype=np.int32),
            leaf_fine_morton_keys=np.arange(n_leaves, dtype=np.int64),
            is_uniform=True,
        )

    @classmethod
    def adaptive_graded(
        cls,
        base_level: int,
        refined_level: int,
        refine_predicate: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        root_extent: float = 2.0,
        root_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> DistributedOctreeGeometry:
        """Build a 2:1-balanced adaptive 3D octree in Morton order.

        Starts from a uniform octree at *base_level*, iteratively refines
        leaves where *refine_predicate(centers)* is ``True`` up to
        *refined_level*, and enforces 2:1 level restriction across all
        colleagues.
        """
        b_lev = int(base_level)
        r_lev = int(refined_level)
        if b_lev < 1 or r_lev < b_lev:
            raise ValueError(
                f"expected 1 <= base_level <= refined_level, got "
                f"({base_level}, {refined_level})"
            )
        if r_lev > MAX_MORTON_LEVEL_3D:
            raise OverflowError(
                f"refined_level={r_lev} exceeds MAX_MORTON_LEVEL_3D="
                f"{MAX_MORTON_LEVEL_3D}"
            )
        rc = (
            float(root_center[0]),
            float(root_center[1]),
            float(root_center[2]),
        )
        if refine_predicate is None:
            # Default: refine one spatial octant near the origin
            def refine_predicate(ctrs: np.ndarray) -> np.ndarray:
                return np.linalg.norm(ctrs - np.asarray(rc), axis=1) < (
                    0.42 * float(root_extent)
                )

        # Active leaves stored as a set of (level, ix, iy, iz)
        leaves: set[tuple[int, int, int, int]] = set()
        n_side0 = 1 << b_lev
        for ix in range(n_side0):
            for iy in range(n_side0):
                for iz in range(n_side0):
                    leaves.add((b_lev, ix, iy, iz))

        origin = np.asarray(rc, dtype=np.float64) - 0.5 * float(root_extent)
        for cur_lev in range(b_lev, r_lev):
            cand = sorted(lf for lf in leaves if lf[0] == cur_lev)
            if not cand:
                break
            b_l = float(root_extent) * (0.5**cur_lev)
            coords_c = np.asarray([c[1:] for c in cand], dtype=np.float64)
            ctrs = origin[None, :] + (coords_c + 0.5) * b_l
            mask = np.asarray(refine_predicate(ctrs), dtype=bool)
            for keep, box in zip(mask, cand, strict=True):
                if not keep:
                    continue
                leaves.remove(box)
                _, ix, iy, iz = box
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            leaves.add(
                                (cur_lev + 1, 2 * ix + dx, 2 * iy + dy, 2 * iz + dz)
                            )

        # Enforce 2:1 balance: if a leaf at level l has any touching neighbor
        # at level >= l + 2, refine the coarser leaf.
        changed = True
        while changed:
            changed = False
            by_lev: dict[int, set[tuple[int, int, int]]] = {}
            for lev, ix, iy, iz in leaves:
                by_lev.setdefault(lev, set()).add((ix, iy, iz))
            to_split: list[tuple[int, int, int, int]] = []
            for lev in range(r_lev - 2, -1, -1):
                coarse_set = by_lev.get(lev)
                if not coarse_set:
                    continue
                for f_lev in range(lev + 2, r_lev + 1):
                    fine_set = by_lev.get(f_lev)
                    if not fine_set:
                        continue
                    shift = f_lev - lev
                    # A fine box (fx, fy, fz) at f_lev touches coarse box
                    # (cx, cy, cz) at lev iff its ancestor at lev is a colleague
                    # of (cx, cy, cz) and their bounding cubes intersect.
                    for fx, fy, fz in fine_set:
                        ax = fx >> shift
                        ay = fy >> shift
                        az = fz >> shift
                        # Check 3^3 colleagues around ancestor
                        for dx in (-1, 0, 1):
                            cx = ax + dx
                            if dx == -1 and (fx & ((1 << shift) - 1)) != 0:
                                continue
                            if (
                                dx == 1
                                and (fx & ((1 << shift) - 1))
                                != (1 << shift) - 1
                            ):
                                continue
                            for dy in (-1, 0, 1):
                                cy = ay + dy
                                if dy == -1 and (fy & ((1 << shift) - 1)) != 0:
                                    continue
                                if (
                                    dy == 1
                                    and (fy & ((1 << shift) - 1))
                                    != (1 << shift) - 1
                                ):
                                    continue
                                for dz in (-1, 0, 1):
                                    cz = az + dz
                                    if dz == -1 and (fz & ((1 << shift) - 1)) != 0:
                                        continue
                                    if (
                                        dz == 1
                                        and (fz & ((1 << shift) - 1))
                                        != (1 << shift) - 1
                                    ):
                                        continue
                                    if (cx, cy, cz) in coarse_set:
                                        to_split.append((lev, cx, cy, cz))
            if to_split:
                for box in set(to_split):
                    if box in leaves:
                        leaves.remove(box)
                        lev, ix, iy, iz = box
                        for dx in (0, 1):
                            for dy in (0, 1):
                                for dz in (0, 1):
                                    leaves.add(
                                        (
                                            lev + 1,
                                            2 * ix + dx,
                                            2 * iy + dy,
                                            2 * iz + dz,
                                        )
                                    )
                        changed = True

        return cls._from_leaf_set(
            leaves, root_extent=float(root_extent), root_center=rc
        )

    @classmethod
    def _from_leaf_set(
        cls,
        leaves: set[tuple[int, int, int, int]],
        *,
        root_extent: float,
        root_center: tuple[float, float, float],
    ) -> DistributedOctreeGeometry:
        """Assemble full per-level Morton hierarchy from a set of leaf tuples."""
        if not leaves:
            raise ValueError("octree leaf set must be non-empty")
        max_lev = max(lf[0] for lf in leaves)
        nlevels = max_lev + 1

        # Include all ancestors up to root
        boxes_by_lev: list[set[tuple[int, int, int]]] = [
            set() for _ in range(nlevels)
        ]
        leaf_by_lev: list[set[tuple[int, int, int]]] = [
            set() for _ in range(nlevels)
        ]
        for lev, ix, iy, iz in leaves:
            leaf_by_lev[lev].add((ix, iy, iz))
            cx, cy, cz = ix, iy, iz
            for cur in range(lev, -1, -1):
                boxes_by_lev[cur].add((cx, cy, cz))
                cx >>= 1
                cy >>= 1
                cz >>= 1

        level_keys: list[np.ndarray] = []
        level_coords: list[np.ndarray] = []
        level_parents: list[np.ndarray] = []
        level_octs: list[np.ndarray] = []
        level_leaf: list[np.ndarray] = []

        key_to_pos_prev: dict[int, int] = {}
        for lev in range(nlevels):
            coords_unsorted = np.asarray(
                sorted(boxes_by_lev[lev]), dtype=np.int64
            )
            keys_unsorted = encode_morton_3d(coords_unsorted)
            order = np.argsort(keys_unsorted, kind="stable")
            keys = np.ascontiguousarray(keys_unsorted[order], dtype=np.int64)
            coords = np.ascontiguousarray(coords_unsorted[order], dtype=np.int64)
            if lev == 0:
                parents = np.array([-1], dtype=np.int32)
                octs = np.array([0], dtype=np.int8)
            else:
                p_keys = keys >> 3
                parents = np.asarray(
                    [key_to_pos_prev[int(pk)] for pk in p_keys], dtype=np.int32
                )
                octs = (keys & 7).astype(np.int8)
            lf_set = leaf_by_lev[lev]
            is_lf = np.asarray(
                [tuple(int(v) for v in row) in lf_set for row in coords],
                dtype=bool,
            )
            level_keys.append(keys)
            level_coords.append(coords)
            level_parents.append(parents)
            level_octs.append(octs)
            level_leaf.append(is_lf)
            key_to_pos_prev = {int(k): idx for idx, k in enumerate(keys)}

        # Build global leaf table sorted by fine-equivalent Morton key
        lf_lev_list: list[int] = []
        lf_pos_list: list[int] = []
        lf_fkey_list: list[int] = []
        for lev in range(nlevels):
            shift = 3 * (max_lev - lev)
            pos_arr = np.flatnonzero(level_leaf[lev])
            for pos in pos_arr.tolist():
                lf_lev_list.append(lev)
                lf_pos_list.append(int(pos))
                lf_fkey_list.append(int(level_keys[lev][pos]) << shift)

        fkeys = np.asarray(lf_fkey_list, dtype=np.int64)
        ord_lf = np.argsort(fkeys, kind="stable")
        lf_levels = np.asarray(lf_lev_list, dtype=np.int32)[ord_lf]
        lf_pos = np.asarray(lf_pos_list, dtype=np.int32)[ord_lf]
        lf_fkeys = fkeys[ord_lf]

        is_uniform = bool(
            np.all(lf_levels == max_lev)
            and lf_levels.size == (1 << (3 * max_lev))
        )
        return cls(
            nlevels=nlevels,
            root_extent=float(root_extent),
            root_center=root_center,
            level_morton_keys=tuple(level_keys),
            level_coords=tuple(level_coords),
            level_parent_pos=tuple(level_parents),
            level_child_octant=tuple(level_octs),
            level_is_leaf=tuple(level_leaf),
            leaf_levels=lf_levels,
            leaf_pos_in_level=lf_pos,
            leaf_fine_morton_keys=lf_fkeys,
            is_uniform=is_uniform,
        )

    @classmethod
    def from_native_geometry(cls, geom: Any) -> DistributedOctreeGeometry:
        """Convert a ``NativeTreeGeometry`` (3D) into a Morton octree."""
        if int(geom.dim) != 3:
            raise ValueError(
                f"DistributedOctreeGeometry requires 3D geometry, got dim={geom.dim}"
            )
        leaf_ids = np.asarray(geom.leaf_box_ids, dtype=np.int64)
        box_levels = np.asarray(geom.box_levels, dtype=np.int32)
        box_coords = np.asarray(geom.box_coords, dtype=np.int64)
        leaves = {
            (
                int(box_levels[bid]),
                int(box_coords[bid, 0]),
                int(box_coords[bid, 1]),
                int(box_coords[bid, 2]),
            )
            for bid in leaf_ids.tolist()
        }
        root_ext = float(geom.root_extent)
        if hasattr(geom, "root_origin"):
            ro_arr = np.asarray(geom.root_origin, dtype=np.float64).ravel()
            rc_arr = ro_arr + 0.5 * root_ext
        else:
            rc_arr = np.asarray(geom.root_center, dtype=np.float64).ravel()
        return cls._from_leaf_set(
            leaves,
            root_extent=root_ext,
            root_center=(float(rc_arr[0]), float(rc_arr[1]), float(rc_arr[2])),
        )


# }}}


# {{{ MortonBrickPartition


def _partition_contiguous_ranges(
    n_items: int, comm_size: int, *, brick_size: int = 1
) -> tuple[tuple[int, int], ...]:
    """Partition ``[0, n_items)`` into *comm_size* balanced contiguous ranges."""
    n = int(n_items)
    p = int(comm_size)
    bs = max(1, int(brick_size))
    if p < 1:
        raise ValueError(f"comm_size must be >= 1, got {comm_size!r}")
    if n == 0:
        return tuple((0, 0) for _ in range(p))

    if bs > 1 and n % bs == 0 and (n // bs) >= p:
        n_bricks = n // bs
        base, rem = divmod(n_bricks, p)
        ranges: list[tuple[int, int]] = []
        cursor = 0
        for r in range(p):
            width = (base + (1 if r < rem else 0)) * bs
            ranges.append((cursor, cursor + width))
            cursor += width
        return tuple(ranges)

    base, rem = divmod(n, p)
    ranges = []
    cursor = 0
    for r in range(p):
        width = base + (1 if r < rem else 0)
        ranges.append((cursor, cursor + width))
        cursor += width
    return tuple(ranges)


@dataclass(frozen=True)
class MortonBrickPartition:
    """Contiguous Morton-order 3D FMM octree partition across :math:`P` ranks.

    Distributes every octree level and global leaf list into contiguous,
    disjoint Morton ranges ``rank_box_ranges`` with zero duplication and
    computes each rank's exact remote List-2 multipole collar and List-1 leaf
    collar.
    """

    geometry: DistributedOctreeGeometry
    comm_size: int
    coarse_level: int
    brick_size: int
    rank_leaf_ranges: tuple[tuple[int, int], ...]
    rank_box_ranges: tuple[tuple[tuple[int, int], ...], ...]

    @classmethod
    def from_geometry(
        cls,
        geometry: DistributedOctreeGeometry,
        comm_size: int,
        *,
        brick_size: int = 1,
        coarse_level: int | None = None,
    ) -> MortonBrickPartition:
        """Build and verify a contiguous Morton brick partition for *geometry*."""
        p = int(comm_size)
        if p < 1:
            raise ValueError(f"comm_size must be >= 1, got {comm_size!r}")
        bs = int(brick_size)
        if bs < 1:
            raise ValueError(f"brick_size must be >= 1, got {brick_size!r}")

        max_lev = geometry.max_level
        c_lev = min(1, max_lev) if coarse_level is None else int(coarse_level)
        if c_lev < 0 or c_lev > max_lev:
            raise ValueError(
                f"coarse_level={c_lev} out of range [0, {max_lev}]"
            )

        leaf_ranges = _partition_contiguous_ranges(
            geometry.n_leaves, p, brick_size=bs
        )

        # Fine-equivalent Morton key split points induced by leaf ranges.
        # Each box at level l is assigned to the rank owning its lexicographically
        # first fine descendant key (strictly monotone across Morton-sorted boxes!).
        split_keys: list[int] = []
        split_ranks: list[int] = []
        fkeys_leaf = geometry.leaf_fine_morton_keys
        for r, (lo, hi) in enumerate(leaf_ranges):
            if lo < hi:
                split_keys.append(int(fkeys_leaf[lo]))
                split_ranks.append(r)
        split_keys_arr = np.asarray(split_keys, dtype=np.int64)
        split_ranks_arr = np.asarray(split_ranks, dtype=np.int32)

        level_ranges: list[tuple[tuple[int, int], ...]] = []
        for lev in range(geometry.nlevels):
            keys_l = geometry.level_morton_keys[lev]
            n_l = int(keys_l.size)
            shift = 3 * (max_lev - lev)
            fine_l = keys_l << shift
            if split_keys_arr.size == 0 or n_l == 0:
                level_ranges.append(tuple((0, 0) for _ in range(p)))
                continue
            idx_s = np.searchsorted(split_keys_arr, fine_l, side="right") - 1
            idx_s = np.clip(idx_s, 0, split_keys_arr.size - 1)
            owners = split_ranks_arr[idx_s]

            # Convert monotone owner array to exact contiguous (start, end) ranges
            r_list: list[tuple[int, int]] = []
            cursor = 0
            for r in range(p):
                end = int(np.searchsorted(owners, r, side="right"))
                end = max(end, cursor)
                r_list.append((cursor, end))
                cursor = end
            level_ranges.append(tuple(r_list))

        part = cls(
            geometry=geometry,
            comm_size=p,
            coarse_level=c_lev,
            brick_size=bs,
            rank_leaf_ranges=leaf_ranges,
            rank_box_ranges=tuple(level_ranges),
        )
        part.verify()
        return part

    def verify(self) -> None:
        """Verify exact partition coverage and zero duplication across all ranks."""
        p = self.comm_size
        if len(self.rank_leaf_ranges) != p:
            raise ValueError(
                f"rank_leaf_ranges length {len(self.rank_leaf_ranges)} != {p}"
            )
        cursor = 0
        for r, (lo, hi) in enumerate(self.rank_leaf_ranges):
            if lo != cursor or hi < lo:
                raise ValueError(
                    f"non-contiguous leaf range on rank {r}: ({lo}, {hi}) "
                    f"expected start {cursor}"
                )
            cursor = hi
        if cursor != self.geometry.n_leaves:
            raise ValueError(
                f"leaf ranges end at {cursor} != n_leaves {self.geometry.n_leaves}"
            )

        for lev in range(self.geometry.nlevels):
            ranges_l = self.rank_box_ranges[lev]
            if len(ranges_l) != p:
                raise ValueError(
                    f"level {lev}: rank_box_ranges length {len(ranges_l)} != {p}"
                )
            cur = 0
            for r, (lo, hi) in enumerate(ranges_l):
                if lo != cur or hi < lo:
                    raise ValueError(
                        f"level {lev} rank {r}: non-contiguous box range "
                        f"({lo}, {hi}), expected start {cur}"
                    )
                cur = hi
            n_l = self.geometry.n_boxes_at_level(lev)
            if cur != n_l:
                raise ValueError(
                    f"level {lev}: box ranges end at {cur} != n_boxes {n_l}"
                )

    def owned_range(self, level: int, rank: int) -> tuple[int, int]:
        """Return contiguous ``(start, end)`` level-*level* box range for *rank*."""
        return self.rank_box_ranges[int(level)][int(rank)]

    def owned_leaf_range(self, rank: int) -> tuple[int, int]:
        """Return contiguous ``(start, end)`` global leaf range for *rank*."""
        return self.rank_leaf_ranges[int(rank)]

    def owned_leaf_indices(self, rank: int) -> np.ndarray:
        """Return ``int32`` global leaf indices owned by *rank*."""
        lo, hi = self.owned_leaf_range(rank)
        return np.arange(lo, hi, dtype=np.int32)

    def owner_of(self, level: int, box_pos: int) -> int:
        """Return the unique owner rank of level-*level* box position *box_pos*."""
        lev = int(level)
        pos = int(box_pos)
        n_l = self.geometry.n_boxes_at_level(lev)
        if pos < 0 or pos >= n_l:
            raise IndexError(f"box_pos {pos} out of range [0, {n_l}) at L={lev}")
        for r, (lo, hi) in enumerate(self.rank_box_ranges[lev]):
            if lo <= pos < hi:
                return r
        raise RuntimeError(f"unowned box_pos {pos} at level {lev}")

    def leaf_owner_of(self, leaf_idx: int) -> int:
        """Return the unique owner rank of global leaf index *leaf_idx*."""
        idx = int(leaf_idx)
        if idx < 0 or idx >= self.geometry.n_leaves:
            raise IndexError(
                f"leaf_idx {idx} out of range [0, {self.geometry.n_leaves})"
            )
        for r, (lo, hi) in enumerate(self.rank_leaf_ranges):
            if lo <= idx < hi:
                return r
        raise RuntimeError(f"unowned leaf_idx {idx}")

    def _owners_array_at_level(self, level: int) -> np.ndarray:
        """Return dense ``int32`` owner rank per level-*level* box position."""
        lev = int(level)
        n_l = self.geometry.n_boxes_at_level(lev)
        owners = np.empty(n_l, dtype=np.int32)
        for r, (lo, hi) in enumerate(self.rank_box_ranges[lev]):
            owners[lo:hi] = r
        return owners

    def list2_collar(self, level: int, rank: int) -> np.ndarray:
        """Return sorted remote level-*level* boxes in *rank*'s List-2 collar.

        These are the exact ghost multipoles owned by peers ``q != rank`` that
        interact via List-2 M2L with at least one box owned by *rank*.
        """
        lev = int(level)
        r = int(rank)
        lo, hi = self.owned_range(lev, r)
        if lev < 2 or lo >= hi:
            return np.empty(0, dtype=np.int32)
        _, _, remote_src, _ = _query_rank_list2_pairs(self, lev, r)
        if remote_src.size == 0:
            return np.empty(0, dtype=np.int32)
        return np.unique(remote_src).astype(np.int32)

    def list1_collar(self, rank: int) -> np.ndarray:
        """Return sorted remote global leaf indices in *rank*'s List-1 collar.

        Covers same-level colleagues as well as coarser (``dlev = -1``) and
        finer (``dlev = +1``) touching leaves on 2:1 adaptive octrees.
        """
        r = int(rank)
        lo, hi = self.owned_leaf_range(r)
        if lo >= hi:
            return np.empty(0, dtype=np.int32)
        _, _, _, bnd_s = _query_rank_list1_pairs(self, r)
        if bnd_s.size == 0:
            return np.empty(0, dtype=np.int32)
        return np.unique(bnd_s).astype(np.int32)


# }}}


# {{{ Local Neighbor Queries & Deterministic Symmetric Collar Plans


@dataclass(frozen=True)
class ConeCSR:
    """Compact ``int32`` CSR of List-2 pairs for one directional cone."""

    starts: np.ndarray  # int32, (n_tgt + 1,)
    sbox: np.ndarray  # int32, (n_pairs,)
    cid: np.ndarray  # int32, (n_pairs,)
    n_pairs: int


@dataclass(frozen=True)
class PeerCollarSchedule:
    """Deterministic symmetric send/recv schedule for a rank's remote collar."""

    rank: int
    send_peers: tuple[int, ...]
    recv_peers: tuple[int, ...]
    send_counts: Mapping[int, int]
    recv_counts: Mapping[int, int]
    send_global_indices: Mapping[int, np.ndarray]
    send_local_indices: Mapping[int, np.ndarray]
    recv_global_indices: Mapping[int, np.ndarray]
    recv_ghost_slots: Mapping[int, np.ndarray]
    tags_send: Mapping[int, int]
    tags_recv: Mapping[int, int]

    @property
    def total_send_items(self) -> int:
        """Total number of items sent across all peers."""
        return sum(int(v) for v in self.send_counts.values())

    @property
    def total_recv_items(self) -> int:
        """Total number of ghost items received across all peers."""
        return sum(int(v) for v in self.recv_counts.values())


@dataclass(frozen=True)
class LevelCollarPlan:
    """Per-level rank-local M2L plan with interior/boundary overlap split."""

    level: int
    rank: int
    owned_start: int
    owned_end: int
    collar_global_indices: np.ndarray
    collar_schedule: PeerCollarSchedule
    interior_cone_csrs: tuple[ConeCSR, ...]
    boundary_cone_csrs: tuple[ConeCSR, ...]
    interior_target_boxes: np.ndarray
    boundary_target_boxes: np.ndarray
    n_interior_pairs: int
    n_boundary_pairs: int
    loopty_csr_plan: Any | None = None

    @property
    def n_owned(self) -> int:
        """Number of owned boxes at this level."""
        return self.owned_end - self.owned_start

    @property
    def n_collar(self) -> int:
        """Number of remote ghost collar boxes received at this level."""
        return int(self.collar_global_indices.size)


@dataclass(frozen=True)
class CrossRankHierarchySchedule:
    """Cross-rank parent-child M2M/L2L boundary exchange schedule for a level.

    Empty for power-of-2 uniform trees (where every subtree below the coarse
    split is rank-local), and exact for arbitrary :math:`P` or adaptive trees.
    """

    child_level: int
    parent_level: int
    rank: int
    # Local children whose parent is owned by a remote rank
    remote_parent_peers: tuple[int, ...]
    remote_parent_global_ids: Mapping[int, np.ndarray]
    remote_parent_child_local: Mapping[int, np.ndarray]
    remote_parent_child_octant: Mapping[int, np.ndarray]
    # Owned parents that receive partial M2M from a remote child peer
    remote_child_peers: tuple[int, ...]
    remote_child_parent_global_ids: Mapping[int, np.ndarray]
    remote_child_parent_local_ids: Mapping[int, np.ndarray]
    tags_m2m_send: Mapping[int, int]
    tags_m2m_recv: Mapping[int, int]
    tags_l2l_send: Mapping[int, int]
    tags_l2l_recv: Mapping[int, int]

    @property
    def has_cross_rank_traffic(self) -> bool:
        """Return ``True`` if any parent-child edge crosses a rank boundary."""
        return bool(self.remote_parent_peers or self.remote_child_peers)


@dataclass(frozen=True)
class List1CollarPlan:
    """Per-rank List-1 near-field leaf collar schedule and pair split."""

    rank: int
    owned_leaf_start: int
    owned_leaf_end: int
    collar_global_leaves: np.ndarray
    collar_schedule: PeerCollarSchedule
    interior_target_local: np.ndarray
    interior_source_local: np.ndarray
    boundary_target_local: np.ndarray
    boundary_source_ghost: np.ndarray

    @property
    def n_interior_pairs(self) -> int:
        """Number of local ``owned -> owned`` List-1 leaf pairs."""
        return int(self.interior_target_local.size)

    @property
    def n_boundary_pairs(self) -> int:
        """Number of remote ``collar -> owned`` List-1 leaf pairs."""
        return int(self.boundary_target_local.size)


def _lookup_morton_positions(
    sorted_keys: np.ndarray, query_keys: np.ndarray
) -> np.ndarray:
    """Return index in *sorted_keys* for each *query_keys*, or ``-1`` if absent."""
    if sorted_keys.size == 0 or query_keys.size == 0:
        return np.full(query_keys.size, -1, dtype=np.int32)
    idx = np.searchsorted(sorted_keys, query_keys)
    in_b = idx < sorted_keys.size
    out = np.full(query_keys.size, -1, dtype=np.int32)
    valid = np.flatnonzero(in_b)
    if valid.size > 0:
        cand = idx[valid]
        hit = sorted_keys[cand] == query_keys[valid]
        out[valid[hit]] = cand[hit].astype(np.int32)
    return out


def _query_rank_list2_pairs(
    partition: MortonBrickPartition, level: int, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Query all same-level List-2 pairs for owned targets on *rank* at *level*.

    Returns ``(int_t_local, int_s_local, bnd_s_global, bnd_t_local)`` plus
    packed cone/cid metadata via vectorized parity lookup in ``O(n_owned)``.
    """
    geom = partition.geometry
    lo, hi = partition.owned_range(level, rank)
    n_owned = hi - lo
    empty = np.empty(0, dtype=np.int32)
    if level < 2 or n_owned == 0:
        return empty, empty, empty, empty

    keys_l = geom.level_morton_keys[level]
    coords_l = geom.level_coords[level]
    tgt_coords = coords_l[lo:hi]
    n_side = 1 << level
    off_tbl = _list2_offsets_by_parity_3d()

    t_par = (
        (tgt_coords[:, 0] & 1)
        | ((tgt_coords[:, 1] & 1) << 1)
        | ((tgt_coords[:, 2] & 1) << 2)
    ).astype(np.int32)

    int_t_list: list[np.ndarray] = []
    int_s_list: list[np.ndarray] = []
    bnd_t_list: list[np.ndarray] = []
    bnd_s_list: list[np.ndarray] = []

    is_uniform_lev = geom.is_uniform or (keys_l.size == (1 << (3 * level)))

    for pidx in range(8):
        t_loc = np.flatnonzero(t_par == pidx).astype(np.int32)
        if t_loc.size == 0:
            continue
        tc = tgt_coords[t_loc]
        cand = tc[:, None, :] + off_tbl[pidx][None, :, :]
        in_b = np.all((cand >= 0) & (cand < n_side), axis=2)
        ti_idx, sl_idx = np.nonzero(in_b)
        if ti_idx.size == 0:
            continue
        c_hit = cand[ti_idx, sl_idx]
        s_keys = encode_morton_3d(c_hit)
        if is_uniform_lev:
            s_pos = s_keys.astype(np.int32)
            found = np.ones(s_pos.size, dtype=bool)
        else:
            s_pos = _lookup_morton_positions(keys_l, s_keys)
            found = s_pos >= 0
        if not bool(np.any(found)):
            continue
        t_f = t_loc[ti_idx[found]]
        s_f = s_pos[found]
        is_int = (s_f >= lo) & (s_f < hi)
        if bool(np.any(is_int)):
            int_t_list.append(t_f[is_int])
            int_s_list.append((s_f[is_int] - lo).astype(np.int32))
        if bool(np.any(~is_int)):
            bnd_t_list.append(t_f[~is_int])
            bnd_s_list.append(s_f[~is_int].astype(np.int32))

    int_t = np.concatenate(int_t_list) if int_t_list else empty
    int_s = np.concatenate(int_s_list) if int_s_list else empty
    bnd_s = np.concatenate(bnd_s_list) if bnd_s_list else empty
    bnd_t = np.concatenate(bnd_t_list) if bnd_t_list else empty
    return int_t, int_s, bnd_s, bnd_t


def _build_cone_csrs_from_pairs(
    n_tgt: int,
    t_local: np.ndarray,
    s_local: np.ndarray,
    tgt_coords: np.ndarray,
    src_coords: np.ndarray,
) -> tuple[ConeCSR, ...]:
    """Classify ``(t_local, s_local)`` List-2 pairs into 6 directional ConeCSRs."""
    n_t = int(n_tgt)
    empty_st = np.zeros(n_t + 1, dtype=np.int32)
    empty_i = np.empty(0, dtype=np.int32)
    if t_local.size == 0 or n_t == 0:
        return tuple(ConeCSR(empty_st, empty_i, empty_i, 0) for _ in range(6))

    _, cone_lut, cid_lut = _canonical_list2_cone_tables_3d()
    diff = tgt_coords[t_local] - src_coords[s_local]
    packed = ((diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)) * 7 + (diff[:, 2] + 3)
    cones = cone_lut[packed]
    cids = cid_lut[packed]

    csrs: list[ConeCSR] = []
    for cone_id in range(6):
        mask = cones == cone_id
        if not bool(np.any(mask)):
            csrs.append(ConeCSR(empty_st.copy(), empty_i, empty_i, 0))
            continue
        ct = t_local[mask]
        cs = s_local[mask]
        cc = cids[mask]
        ord_t = np.argsort(ct, kind="stable")
        ct_s = ct[ord_t]
        cs_s = np.ascontiguousarray(cs[ord_t], dtype=np.int32)
        cc_s = np.ascontiguousarray(cc[ord_t], dtype=np.int32)
        cnts = np.bincount(ct_s, minlength=n_t)
        starts = np.zeros(n_t + 1, dtype=np.int32)
        np.cumsum(cnts, out=starts[1:])
        csrs.append(
            ConeCSR(starts=starts, sbox=cs_s, cid=cc_s, n_pairs=int(cs_s.size))
        )
    return tuple(csrs)


def _query_rank_list1_pairs(
    partition: MortonBrickPartition, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Query exact List-1 touching leaf pairs for owned leaves on *rank*.

    Handles same-level colleagues (``dlev = 0``), coarser touching leaves
    (``dlev = -1``), and finer touching leaves (``dlev = +1``) on uniform and
    2:1-balanced adaptive octrees.

    Returns ``(int_t_local, int_s_local, bnd_t_local, bnd_s_global_leaf)``.
    """
    geom = partition.geometry
    lo, hi = partition.owned_leaf_range(rank)
    n_owned = hi - lo
    empty = np.empty(0, dtype=np.int32)
    if n_owned == 0:
        return empty, empty, empty, empty

    # Map (level, morton_key) -> global leaf index for fast exact lookup
    leaf_keys_by_lev: list[np.ndarray] = []
    leaf_gidx_by_lev: list[np.ndarray] = []
    for lev in range(geom.nlevels):
        g_idx = np.flatnonzero(geom.leaf_levels == lev).astype(np.int32)
        if g_idx.size == 0:
            leaf_keys_by_lev.append(np.empty(0, dtype=np.int64))
            leaf_gidx_by_lev.append(empty)
        else:
            pos_l = geom.leaf_pos_in_level[g_idx]
            keys_l = geom.level_morton_keys[lev][pos_l]
            ord_k = np.argsort(keys_l, kind="stable")
            leaf_keys_by_lev.append(keys_l[ord_k])
            leaf_gidx_by_lev.append(g_idx[ord_k])

    same_offs = np.asarray(
        list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int64
    )
    coarser_offs = np.asarray(
        [o for o in itertools.product((-1, 0, 1), repeat=3) if any(o)],
        dtype=np.int64,
    )
    finer_offs = np.asarray(
        [
            o
            for o in itertools.product((-1, 0, 1, 2), repeat=3)
            if not all(0 <= v <= 1 for v in o)
        ],
        dtype=np.int64,
    )

    int_t_l: list[np.ndarray] = []
    int_s_l: list[np.ndarray] = []
    bnd_t_l: list[np.ndarray] = []
    bnd_s_l: list[np.ndarray] = []

    owned_levels = geom.leaf_levels[lo:hi]
    owned_pos = geom.leaf_pos_in_level[lo:hi]

    def _record(t_loc_arr: np.ndarray, s_glob_arr: np.ndarray) -> None:
        if t_loc_arr.size == 0:
            return
        is_int = (s_glob_arr >= lo) & (s_glob_arr < hi)
        if bool(np.any(is_int)):
            int_t_l.append(t_loc_arr[is_int])
            int_s_l.append((s_glob_arr[is_int] - lo).astype(np.int32))
        if bool(np.any(~is_int)):
            bnd_t_l.append(t_loc_arr[~is_int])
            bnd_s_l.append(s_glob_arr[~is_int].astype(np.int32))

    for lev in range(geom.nlevels):
        loc_mask = np.flatnonzero(owned_levels == lev).astype(np.int32)
        if loc_mask.size == 0:
            continue
        tc = geom.level_coords[lev][owned_pos[loc_mask]]
        n_side = 1 << lev

        # 1. Same-level colleagues (dlev = 0)
        if leaf_keys_by_lev[lev].size > 0:
            cand = tc[:, None, :] + same_offs[None, :, :]
            in_b = np.all((cand >= 0) & (cand < n_side), axis=2)
            ti, oi = np.nonzero(in_b)
            if ti.size > 0:
                q_keys = encode_morton_3d(cand[ti, oi])
                hit = _lookup_morton_positions(leaf_keys_by_lev[lev], q_keys)
                ok = hit >= 0
                if bool(np.any(ok)):
                    _record(loc_mask[ti[ok]], leaf_gidx_by_lev[lev][hit[ok]])

        # 2. Coarser touching leaves (dlev = -1): parent's colleagues that touch tc
        if lev > 0 and leaf_keys_by_lev[lev - 1].size > 0:
            p_coord = tc >> 1
            ch_bit = tc & 1  # 0 or 1 per axis
            n_side_c = 1 << (lev - 1)
            # Fine box tc touches coarse colleague p_coord + off iff for every
            # axis a: off[a] == 0 or (off[a] == -1 and ch_bit[a] == 0) or
            # (off[a] == +1 and ch_bit[a] == 1).
            cand_c = p_coord[:, None, :] + coarser_offs[None, :, :]
            in_b = np.all((cand_c >= 0) & (cand_c < n_side_c), axis=2)
            touch_ax = (
                (coarser_offs[None, :, :] == 0)
                | ((coarser_offs[None, :, :] == -1) & (ch_bit[:, None, :] == 0))
                | ((coarser_offs[None, :, :] == 1) & (ch_bit[:, None, :] == 1))
            )
            valid = in_b & np.all(touch_ax, axis=2)
            ti, oi = np.nonzero(valid)
            if ti.size > 0:
                q_keys = encode_morton_3d(cand_c[ti, oi])
                hit = _lookup_morton_positions(leaf_keys_by_lev[lev - 1], q_keys)
                ok = hit >= 0
                if bool(np.any(ok)):
                    _record(
                        loc_mask[ti[ok]], leaf_gidx_by_lev[lev - 1][hit[ok]]
                    )

        # 3. Finer touching leaves (dlev = +1)
        if lev + 1 < geom.nlevels and leaf_keys_by_lev[lev + 1].size > 0:
            n_side_f = 1 << (lev + 1)
            cand_f = (2 * tc)[:, None, :] + finer_offs[None, :, :]
            in_b = np.all((cand_f >= 0) & (cand_f < n_side_f), axis=2)
            ti, oi = np.nonzero(in_b)
            if ti.size > 0:
                q_keys = encode_morton_3d(cand_f[ti, oi])
                hit = _lookup_morton_positions(leaf_keys_by_lev[lev + 1], q_keys)
                ok = hit >= 0
                if bool(np.any(ok)):
                    _record(
                        loc_mask[ti[ok]], leaf_gidx_by_lev[lev + 1][hit[ok]]
                    )

    int_t = np.concatenate(int_t_l) if int_t_l else empty
    int_s = np.concatenate(int_s_l) if int_s_l else empty
    bnd_t = np.concatenate(bnd_t_l) if bnd_t_l else empty
    bnd_s = np.concatenate(bnd_s_l) if bnd_s_l else empty
    return int_t, int_s, bnd_t, bnd_s


def _build_symmetric_peer_schedule(
    *,
    rank: int,
    owned_start: int,
    remote_pairs_t_local: np.ndarray,
    remote_pairs_s_global: np.ndarray,
    owner_lookup: Callable[[int], int],
    tag_prefix: int,
) -> tuple[np.ndarray, PeerCollarSchedule]:
    """Build deterministic symmetric send/recv collar schedules from remote pairs.

    Exploits the exact symmetry of both List-2 and List-1 interaction graphs
    (``(t, s) in E <=> (s, t) in E``): every remote pair ``(t_local, s_global)``
    simultaneously identifies:

    - ``s_global`` as an item *rank* must receive from ``peer = owner(s_global)``,
    - ``owned_start + t_local`` as an item *rank* must send to ``peer``.

    Sorting both per-peer index lists in ascending global index guarantees
    exact 1-to-1 buffer alignment across ranks with zero all-to-all metadata
    exchange.
    """
    r = int(rank)
    if remote_pairs_s_global.size == 0:
        empty_i = np.empty(0, dtype=np.int32)
        sched = PeerCollarSchedule(
            rank=r,
            send_peers=(),
            recv_peers=(),
            send_counts={},
            recv_counts={},
            send_global_indices={},
            send_local_indices={},
            recv_global_indices={},
            recv_ghost_slots={},
            tags_send={},
            tags_recv={},
        )
        return empty_i, sched

    collar_globals = np.unique(remote_pairs_s_global).astype(np.int32)
    slot_map = {int(g): idx for idx, g in enumerate(collar_globals.tolist())}

    recv_by_peer: dict[int, set[int]] = {}
    send_by_peer: dict[int, set[int]] = {}
    # Cache peer lookup per unique remote box
    peer_of_box: dict[int, int] = {
        int(g): owner_lookup(int(g)) for g in collar_globals.tolist()
    }
    for t_loc, s_glob in zip(
        remote_pairs_t_local.tolist(), remote_pairs_s_global.tolist(), strict=True
    ):
        peer = peer_of_box[s_glob]
        recv_by_peer.setdefault(peer, set()).add(s_glob)
        send_by_peer.setdefault(peer, set()).add(owned_start + t_loc)

    send_peers = tuple(sorted(send_by_peer))
    recv_peers = tuple(sorted(recv_by_peer))

    send_counts: dict[int, int] = {}
    recv_counts: dict[int, int] = {}
    send_globals: dict[int, np.ndarray] = {}
    send_locals: dict[int, np.ndarray] = {}
    recv_globals: dict[int, np.ndarray] = {}
    recv_slots: dict[int, np.ndarray] = {}
    tags_send: dict[int, int] = {}
    tags_recv: dict[int, int] = {}

    for peer in send_peers:
        arr_g = np.asarray(sorted(send_by_peer[peer]), dtype=np.int32)
        send_globals[peer] = arr_g
        send_locals[peer] = (arr_g - owned_start).astype(np.int32)
        send_counts[peer] = int(arr_g.size)
        # Unique deterministic tag per (tag_prefix, src_rank, dst_rank)
        tags_send[peer] = tag_prefix + r * 1024 + peer

    for peer in recv_peers:
        arr_g = np.asarray(sorted(recv_by_peer[peer]), dtype=np.int32)
        recv_globals[peer] = arr_g
        recv_slots[peer] = np.asarray(
            [slot_map[int(g)] for g in arr_g.tolist()], dtype=np.int32
        )
        recv_counts[peer] = int(arr_g.size)
        tags_recv[peer] = tag_prefix + peer * 1024 + r

    sched = PeerCollarSchedule(
        rank=r,
        send_peers=send_peers,
        recv_peers=recv_peers,
        send_counts=send_counts,
        recv_counts=recv_counts,
        send_global_indices=send_globals,
        send_local_indices=send_locals,
        recv_global_indices=recv_globals,
        recv_ghost_slots=recv_slots,
        tags_send=tags_send,
        tags_recv=tags_recv,
    )
    return collar_globals, sched


def _build_cross_rank_hierarchy_schedule(
    partition: MortonBrickPartition, child_level: int, rank: int
) -> CrossRankHierarchySchedule:
    """Build cross-rank parent-child schedule between *child_level* and parent."""
    geom = partition.geometry
    c_lev = int(child_level)
    p_lev = c_lev - 1
    r = int(rank)

    c_lo, c_hi = partition.owned_range(c_lev, r)
    p_lo, p_hi = partition.owned_range(p_lev, r)
    parents_c = geom.level_parent_pos[c_lev]
    octs_c = geom.level_child_octant[c_lev]

    # 1. Owned children on rank r whose parent is owned by a remote peer q != r
    rp_map: dict[int, list[tuple[int, int, int]]] = {}
    for loc_i, g_c in enumerate(range(c_lo, c_hi)):
        p_glob = int(parents_c[g_c])
        p_owner = partition.owner_of(p_lev, p_glob)
        if p_owner != r:
            rp_map.setdefault(p_owner, []).append(
                (p_glob, loc_i, int(octs_c[g_c]))
            )

    remote_parent_peers = tuple(sorted(rp_map))
    rp_p_gids: dict[int, np.ndarray] = {}
    rp_c_loc: dict[int, np.ndarray] = {}
    rp_c_oct: dict[int, np.ndarray] = {}
    tags_m2m_send: dict[int, int] = {}
    tags_l2l_recv: dict[int, int] = {}
    m2m_base = 10_000 + c_lev * 2048
    l2l_base = 20_000 + c_lev * 2048

    for peer in remote_parent_peers:
        entries = rp_map[peer]
        unique_ps = sorted({e[0] for e in entries})
        rp_p_gids[peer] = np.asarray(unique_ps, dtype=np.int32)
        rp_c_loc[peer] = np.asarray([e[1] for e in entries], dtype=np.int32)
        rp_c_oct[peer] = np.asarray([e[2] for e in entries], dtype=np.int8)
        tags_m2m_send[peer] = m2m_base + r * 64 + peer
        tags_l2l_recv[peer] = l2l_base + peer * 64 + r

    # 2. Owned parents on rank r that have remote children on some peer q != r
    #    Because child ranges are contiguous and parents_c is monotone, only
    #    children whose parent lies in [p_lo, p_hi) can contribute!
    rc_map: dict[int, set[int]] = {}
    if p_lo < p_hi and parents_c.size > 0:
        c_start = int(np.searchsorted(parents_c, p_lo, side="left"))
        c_end = int(np.searchsorted(parents_c, p_hi, side="left"))
        for g_c in range(c_start, c_end):
            if c_lo <= g_c < c_hi:
                continue
            c_owner = partition.owner_of(c_lev, g_c)
            rc_map.setdefault(c_owner, set()).add(int(parents_c[g_c]))

    remote_child_peers = tuple(sorted(rc_map))
    rc_p_gids: dict[int, np.ndarray] = {}
    rc_p_lids: dict[int, np.ndarray] = {}
    tags_m2m_recv: dict[int, int] = {}
    tags_l2l_send: dict[int, int] = {}

    for peer in remote_child_peers:
        p_arr = np.asarray(sorted(rc_map[peer]), dtype=np.int32)
        rc_p_gids[peer] = p_arr
        rc_p_lids[peer] = (p_arr - p_lo).astype(np.int32)
        tags_m2m_recv[peer] = m2m_base + peer * 64 + r
        tags_l2l_send[peer] = l2l_base + r * 64 + peer

    return CrossRankHierarchySchedule(
        child_level=c_lev,
        parent_level=p_lev,
        rank=r,
        remote_parent_peers=remote_parent_peers,
        remote_parent_global_ids=rp_p_gids,
        remote_parent_child_local=rp_c_loc,
        remote_parent_child_octant=rp_c_oct,
        remote_child_peers=remote_child_peers,
        remote_child_parent_global_ids=rc_p_gids,
        remote_child_parent_local_ids=rc_p_lids,
        tags_m2m_send=tags_m2m_send,
        tags_m2m_recv=tags_m2m_recv,
        tags_l2l_send=tags_l2l_send,
        tags_l2l_recv=tags_l2l_recv,
    )


def _maybe_build_loopty_csr_halo(
    partition: MortonBrickPartition, level: int
) -> Any | None:
    """Optionally build an ISL-verified ``loopty.pipeline.mpi.CSRHaloPlan``."""
    lm = _load_loopty_mpi()
    if lm is None or not hasattr(lm, "compute_csr_halo_plan"):
        return None
    geom = partition.geometry
    n_l = geom.n_boxes_at_level(level)
    if level < 2 or n_l == 0:
        return None
    # Assemble compact global CSR for ISL verification (used for small/medium trees)
    row_ptr = [0]
    col_idx: list[int] = []
    for r in range(partition.comm_size):
        lo, hi = partition.owned_range(level, r)
        n_own = hi - lo
        if n_own == 0:
            continue
        int_t, int_s, bnd_s, bnd_t = _query_rank_list2_pairs(partition, level, r)
        rows: list[list[int]] = [[] for _ in range(n_own)]
        for t_i, s_i in zip(int_t.tolist(), int_s.tolist(), strict=True):
            rows[t_i].append(lo + s_i)
        for t_i, s_g in zip(bnd_t.tolist(), bnd_s.tolist(), strict=True):
            rows[t_i].append(s_g)
        for row in rows:
            row.sort()
            col_idx.extend(row)
            row_ptr.append(len(col_idx))
    return lm.compute_csr_halo_plan(
        n_l,
        partition.comm_size,
        row_ptr,
        col_idx,
        rank_splits=partition.rank_box_ranges[level],
        owner=f"volumential_fmm_L{level}",
    )


@dataclass(frozen=True)
class DistributedFMMPlan:
    """Rank-local distributed 3D FMM communication and execution plan.

    Stores only the local rank's owned ranges, deterministic symmetric
    List-2 and List-1 collar schedules, interior/boundary 6-cone CSR splits,
    and cross-rank hierarchy schedules—never replicating full-tree
    interaction lists across ranks.
    """

    partition: MortonBrickPartition
    rank: int
    level_plans: Mapping[int, LevelCollarPlan]
    hierarchy_schedules: Mapping[int, CrossRankHierarchySchedule]
    list1_plan: List1CollarPlan | None

    @property
    def comm_size(self) -> int:
        """Total number of MPI ranks."""
        return self.partition.comm_size

    @property
    def geometry(self) -> DistributedOctreeGeometry:
        """Underlying 3D octree geometry."""
        return self.partition.geometry

    @classmethod
    def build_for_rank(
        cls,
        partition: MortonBrickPartition,
        rank: int,
        *,
        include_list1: bool = True,
        verify_with_loopty_isl: bool = False,
    ) -> DistributedFMMPlan:
        """Construct the distributed FMM plan for a single *rank*."""
        r = int(rank)
        if r < 0 or r >= partition.comm_size:
            raise ValueError(
                f"rank={r} out of valid range [0, {partition.comm_size})"
            )
        geom = partition.geometry
        level_plans: dict[int, LevelCollarPlan] = {}
        hier_scheds: dict[int, CrossRankHierarchySchedule] = {}

        for lev in range(2, geom.nlevels):
            lo, hi = partition.owned_range(lev, r)
            n_own = hi - lo
            int_t, int_s, bnd_s_glob, bnd_t = _query_rank_list2_pairs(
                partition, lev, r
            )
            collar_globals, collar_sched = _build_symmetric_peer_schedule(
                rank=r,
                owned_start=lo,
                remote_pairs_t_local=bnd_t,
                remote_pairs_s_global=bnd_s_glob,
                owner_lookup=lambda g, lv=lev: partition.owner_of(lv, g),
                tag_prefix=40_000 + lev * 4096,
            )

            coords_l = geom.level_coords[lev]
            own_coords = coords_l[lo:hi]
            int_csrs = _build_cone_csrs_from_pairs(
                n_own, int_t, int_s, own_coords, own_coords
            )

            if collar_globals.size > 0 and bnd_t.size > 0:
                slot_idx = np.searchsorted(collar_globals, bnd_s_glob).astype(
                    np.int32
                )
                collar_coords = coords_l[collar_globals]
                bnd_csrs = _build_cone_csrs_from_pairs(
                    n_own, bnd_t, slot_idx, own_coords, collar_coords
                )
                has_remote = np.zeros(n_own, dtype=bool)
                has_remote[bnd_t] = True
            else:
                bnd_csrs = _build_cone_csrs_from_pairs(
                    n_own,
                    np.empty(0, dtype=np.int32),
                    np.empty(0, dtype=np.int32),
                    own_coords,
                    np.empty((0, 3), dtype=np.int64),
                )
                has_remote = np.zeros(n_own, dtype=bool)

            int_targets = np.flatnonzero(~has_remote).astype(np.int32)
            bnd_targets = np.flatnonzero(has_remote).astype(np.int32)

            loopty_csr = (
                _maybe_build_loopty_csr_halo(partition, lev)
                if verify_with_loopty_isl
                else None
            )

            level_plans[lev] = LevelCollarPlan(
                level=lev,
                rank=r,
                owned_start=lo,
                owned_end=hi,
                collar_global_indices=collar_globals,
                collar_schedule=collar_sched,
                interior_cone_csrs=int_csrs,
                boundary_cone_csrs=bnd_csrs,
                interior_target_boxes=int_targets,
                boundary_target_boxes=bnd_targets,
                n_interior_pairs=sum(c.n_pairs for c in int_csrs),
                n_boundary_pairs=sum(c.n_pairs for c in bnd_csrs),
                loopty_csr_plan=loopty_csr,
            )

        for c_lev in range(1, geom.nlevels):
            hier_scheds[c_lev] = _build_cross_rank_hierarchy_schedule(
                partition, c_lev, r
            )

        list1_plan: List1CollarPlan | None = None
        if include_list1:
            lf_lo, lf_hi = partition.owned_leaf_range(r)
            l1_it, l1_is, l1_bt, l1_bs_glob = _query_rank_list1_pairs(
                partition, r
            )
            l1_collar, l1_sched = _build_symmetric_peer_schedule(
                rank=r,
                owned_start=lf_lo,
                remote_pairs_t_local=l1_bt,
                remote_pairs_s_global=l1_bs_glob,
                owner_lookup=partition.leaf_owner_of,
                tag_prefix=90_000,
            )
            if l1_collar.size > 0 and l1_bs_glob.size > 0:
                l1_bs_slot = np.searchsorted(l1_collar, l1_bs_glob).astype(
                    np.int32
                )
            else:
                l1_bs_slot = np.empty(0, dtype=np.int32)
            list1_plan = List1CollarPlan(
                rank=r,
                owned_leaf_start=lf_lo,
                owned_leaf_end=lf_hi,
                collar_global_leaves=l1_collar,
                collar_schedule=l1_sched,
                interior_target_local=l1_it,
                interior_source_local=l1_is,
                boundary_target_local=l1_bt,
                boundary_source_ghost=l1_bs_slot,
            )

        return cls(
            partition=partition,
            rank=r,
            level_plans=level_plans,
            hierarchy_schedules=hier_scheds,
            list1_plan=list1_plan,
        )

    @classmethod
    def build_all_ranks(
        cls,
        partition: MortonBrickPartition,
        *,
        include_list1: bool = True,
        verify_with_loopty_isl: bool = False,
    ) -> tuple[DistributedFMMPlan, ...]:
        """Construct plans for all ranks ``0..comm_size-1`` (for testing/audit)."""
        plans = tuple(
            cls.build_for_rank(
                partition,
                r,
                include_list1=include_list1,
                verify_with_loopty_isl=verify_with_loopty_isl,
            )
            for r in range(partition.comm_size)
        )
        verify_symmetric_collars(plans)
        return plans


def verify_symmetric_collars(plans: Sequence[DistributedFMMPlan]) -> None:
    """Verify exact 1-to-1 send/recv index and count symmetry across all ranks."""
    if not plans:
        raise ValueError("plans must be non-empty")
    p = plans[0].comm_size
    if len(plans) != p:
        raise ValueError(f"expected {p} rank plans, got {len(plans)}")

    def _check_sched(
        scheds: Sequence[PeerCollarSchedule], label: str
    ) -> None:
        for src in range(p):
            s_sc = scheds[src]
            for dst in s_sc.send_peers:
                d_sc = scheds[dst]
                if src not in d_sc.recv_counts:
                    raise ValueError(
                        f"{label}: rank {src} sends to {dst}, but {dst} "
                        "has no matching recv"
                    )
                if s_sc.send_counts[dst] != d_sc.recv_counts[src]:
                    raise ValueError(
                        f"{label}: count mismatch {src}->{dst}: "
                        f"send={s_sc.send_counts[dst]} != "
                        f"recv={d_sc.recv_counts[src]}"
                    )
                if not np.array_equal(
                    s_sc.send_global_indices[dst],
                    d_sc.recv_global_indices[src],
                ):
                    raise ValueError(
                        f"{label}: global index mismatch on {src}->{dst}"
                    )
                if s_sc.tags_send[dst] != d_sc.tags_recv[src]:
                    raise ValueError(
                        f"{label}: MPI tag mismatch on {src}->{dst}"
                    )
            for src_peer in s_sc.recv_peers:
                if src not in scheds[src_peer].send_counts:
                    raise ValueError(
                        f"{label}: rank {src} expects recv from {src_peer}, "
                        "but no matching send exists"
                    )

    for lev in sorted(plans[0].level_plans):
        _check_sched(
            [pl.level_plans[lev].collar_schedule for pl in plans],
            label=f"List-2 L={lev}",
        )

    if all(pl.list1_plan is not None for pl in plans):
        _check_sched(
            [pl.list1_plan.collar_schedule for pl in plans if pl.list1_plan],
            label="List-1",
        )

    for c_lev in sorted(plans[0].hierarchy_schedules):
        for src in range(p):
            hs = plans[src].hierarchy_schedules[c_lev]
            for dst in hs.remote_parent_peers:
                hd = plans[dst].hierarchy_schedules[c_lev]
                if src not in hd.remote_child_parent_global_ids:
                    raise ValueError(
                        f"Hierarchy L={c_lev}: rank {src} sends M2M to {dst}, "
                        "but no matching recv exists"
                    )
                if not np.array_equal(
                    hs.remote_parent_global_ids[dst],
                    hd.remote_child_parent_global_ids[src],
                ):
                    raise ValueError(
                        f"Hierarchy L={c_lev}: parent ID mismatch {src}->{dst}"
                    )


# }}}


# {{{ Pure-NumPy Orthonormal PDE-Conforming 3D Operator Backend (Zero OpenCL)


def _walsh_hadamard_8(dtype: np.dtype[Any]) -> np.ndarray:
    """Return ``(8, 8)`` 3D Walsh-Hadamard sign matrix ``(-1)^popcount(k&c)``."""
    out = np.empty((8, 8), dtype=dtype)
    for k in range(8):
        for c in range(8):
            out[k, c] = -1.0 if ((k & c).bit_count() & 1) else 1.0
    return out


def _eval_norm_legendre_1d(order: int, x_unit: np.ndarray) -> np.ndarray:
    """Evaluate orthonormal Legendre polynomials on ``[-1/2, 1/2]``.

    Returns ``V`` of shape ``(len(x_unit), order + 1)`` satisfying
    ``integral_{-1/2}^{1/2} V_m(x) V_n(x) dx = delta_{mn}``.
    """
    t = 2.0 * np.asarray(x_unit, dtype=np.float64)
    p = int(order)
    vals = np.empty((t.size, p + 1), dtype=np.float64)
    vals[:, 0] = 1.0
    if p >= 1:
        vals[:, 1] = t
    for n in range(1, p):
        vals[:, n + 1] = ((2 * n + 1) * t * vals[:, n] - n * vals[:, n - 1]) / (
            n + 1
        )
    norms = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    return vals * norms[None, :]


def _legendre_diff2_1d(order: int) -> np.ndarray:
    """Return 1D second-derivative matrix in the orthonormal Legendre basis."""
    p = int(order)
    d1 = np.zeros((p + 1, p + 1), dtype=np.float64)
    for m in range(p + 1):
        for n in range(m + 1, p + 1, 2):
            d1[m, n] = 2.0 * math.sqrt((2 * m + 1) * (2 * n + 1))
    return d1 @ d1


@lru_cache(maxsize=64)
def _build_orthonormal_pde_basis_3d(
    order: int, sigma_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact ``(p+1)^2``-mode orthonormal 3D PDE-conforming Legendre basis.

    Enforces ``(Delta + sigma_b) u = 0`` independently in each of the 8
    :math:`B_3` parity sectors, returning ``(multi_indices, q_mat, parities,
    swaps)`` where ``q_mat`` has shape ``(n_full, n_modes)`` with
    ``q_mat.T @ q_mat == I``.
    """
    p = int(order)
    sig = float(f"{float(sigma_b):.12g}")
    full_idx: list[tuple[int, int, int]] = [
        (i, j, k)
        for deg in range(p + 1)
        for i in range(deg + 1)
        for j in range(deg - i + 1)
        for k in (deg - i - j,)
    ]
    n_full = len(full_idx)
    idx_map = {m: pos for pos, m in enumerate(full_idx)}
    d2 = _legendre_diff2_1d(p)

    # Assemble 3D PDE operator L = d_x^2 + d_y^2 + d_z^2 + sigma_b * I
    # mapping degree <= p polynomials into degree <= p - 2 polynomials.
    low_idx = [m for m in full_idx if sum(m) <= p - 2]
    n_low = len(low_idx)
    low_map = {m: pos for pos, m in enumerate(low_idx)}
    l_mat = np.zeros((n_low, n_full), dtype=np.float64)

    for col, (i, j, k) in enumerate(full_idx):
        if i + j + k <= p - 2 and sig != 0.0:
            l_mat[low_map[(i, j, k)], col] += sig
        for i2 in range(i):
            if d2[i2, i] != 0.0 and (i2, j, k) in low_map:
                l_mat[low_map[(i2, j, k)], col] += d2[i2, i]
        for j2 in range(j):
            if d2[j2, j] != 0.0 and (i, j2, k) in low_map:
                l_mat[low_map[(i, j2, k)], col] += d2[j2, j]
        for k2 in range(k):
            if d2[k2, k] != 0.0 and (i, j, k2) in low_map:
                l_mat[low_map[(i, j, k2)], col] += d2[k2, k]

    full_par = np.asarray(
        [(i & 1) | ((j & 1) << 1) | ((k & 1) << 2) for i, j, k in full_idx],
        dtype=np.int32,
    )
    low_par = np.asarray(
        [(i & 1) | ((j & 1) << 1) | ((k & 1) << 2) for i, j, k in low_idx],
        dtype=np.int32,
    )

    q_cols: list[np.ndarray] = []
    out_pars: list[int] = []
    for par in range(8):
        c_ids = np.flatnonzero(full_par == par)
        if c_ids.size == 0:
            continue
        r_ids = np.flatnonzero(low_par == par)
        if r_ids.size == 0:
            blk = np.zeros((n_full, c_ids.size), dtype=np.float64)
            blk[c_ids, np.arange(c_ids.size)] = 1.0
            q_cols.append(blk)
            out_pars.extend([par] * int(c_ids.size))
            continue
        l_blk = l_mat[np.ix_(r_ids, c_ids)]
        q_full, _ = np.linalg.qr(l_blk.T, mode="complete")
        n_null = int(c_ids.size) - int(r_ids.size)
        q_null = q_full[:, int(r_ids.size) :]
        assert q_null.shape[1] == n_null
        blk = np.zeros((n_full, n_null), dtype=np.float64)
        blk[c_ids, :] = q_null
        q_cols.append(blk)
        out_pars.extend([par] * n_null)

    q_mat = np.ascontiguousarray(np.hstack(q_cols), dtype=np.float64)
    parities = np.asarray(out_pars, dtype=np.int32)
    mi_arr = np.asarray(full_idx, dtype=np.int32)

    # Exact orthogonal axis swaps:
    # z -> y maps (x, y, z) -> (u, v, d) = (z, x, y), so P_i(u)P_j(v)P_k(d)
    #   = P_j(x)P_k(y)P_i(z) -> index (j, k, i).
    # z -> x maps (x, y, z) -> (u, v, d) = (y, z, x), so P_i(u)P_j(v)P_k(d)
    #   = P_k(x)P_i(y)P_j(z) -> index (k, i, j).
    perm_z2y = np.asarray([idx_map[(j, k, i)] for i, j, k in full_idx])
    perm_z2x = np.asarray([idx_map[(k, i, j)] for i, j, k in full_idx])
    w_z2y = np.ascontiguousarray(q_mat.T @ q_mat[perm_z2y, :], dtype=np.float64)
    w_z2x = np.ascontiguousarray(q_mat.T @ q_mat[perm_z2x, :], dtype=np.float64)
    swaps = np.stack([w_z2y, w_z2x], axis=0)
    return mi_arr, q_mat, parities, swaps


def _eval_orthonormal_pde_basis_3d(
    order: int,
    mi_arr: np.ndarray,
    q_mat: np.ndarray,
    pts_unit: np.ndarray,
) -> np.ndarray:
    """Evaluate the orthonormal 3D PDE-conforming basis at *pts_unit*."""
    vx = _eval_norm_legendre_1d(order, pts_unit[:, 0])
    vy = _eval_norm_legendre_1d(order, pts_unit[:, 1])
    vz = _eval_norm_legendre_1d(order, pts_unit[:, 2])
    full_v = vx[:, mi_arr[:, 0]] * vy[:, mi_arr[:, 1]] * vz[:, mi_arr[:, 2]]
    return np.ascontiguousarray(full_v @ q_mat, dtype=np.float64)


@lru_cache(maxsize=64)
def _build_orthonormal_octant_m2m_3d(
    order: int, sigma_child: float
) -> np.ndarray:
    """Build exact ``(n_modes, n_modes)`` ``(+1/4, +1/4, +1/4)`` octant M2M."""
    p = int(order)
    sig_c = float(f"{float(sigma_child):.12g}")
    sig_p = float(f"{4.0 * sig_c:.12g}")
    mi_c, q_c, _, _ = _build_orthonormal_pde_basis_3d(p, sig_c)
    mi_p, q_p, _, _ = _build_orthonormal_pde_basis_3d(p, sig_p)

    # 1D half-interval Legendre shift matrix: S1[m, n] = int P_m(x/2 + 1/4) P_n(x) dx
    xi, wi = leggauss(p + 2)
    x_c = 0.5 * xi
    w_c = 0.5 * wi
    v_c = _eval_norm_legendre_1d(p, x_c)
    v_p = _eval_norm_legendre_1d(p, 0.5 * x_c + 0.25)
    s1 = (v_p * w_c[:, None]).T @ v_c  # (p+1, p+1)

    # 3D tensor shift restricted to full degree <= p
    s3 = (
        s1[mi_p[:, 0][:, None], mi_c[:, 0][None, :]]
        * s1[mi_p[:, 1][:, None], mi_c[:, 1][None, :]]
        * s1[mi_p[:, 2][:, None], mi_c[:, 2][None, :]]
    )
    return np.ascontiguousarray(q_p.T @ s3 @ q_c, dtype=np.float64)


@lru_cache(maxsize=64)
def _build_orthonormal_svd_m2l_3d(
    order: int,
    kernel_type: str,
    param: float,
    box_extent: float,
    tol: float,
) -> dict[str, Any]:
    """Build cached 6-cone parity-blocked SVD M2L tables in pure NumPy."""
    p = int(order)
    ktype = str(kernel_type).lower()
    b_l = float(box_extent)
    is_homog = ktype == "laplace"
    eff_b = 1.0 if is_homog else float(f"{b_l:.12g}")
    ext_scale = (1.0 / b_l) if is_homog else 1.0

    param_b = 0.0 if ktype == "laplace" else float(param) * eff_b
    if ktype == "laplace":
        sigma_b = 0.0
    elif ktype == "yukawa":
        sigma_b = -(param_b**2)
    elif ktype == "helmholtz":
        sigma_b = +(param_b**2)
    else:
        raise ValueError(f"unsupported kernel_type={kernel_type!r}")

    mi, q_mat, parities, swaps = _build_orthonormal_pde_basis_3d(p, sigma_b)
    n_modes = int(q_mat.shape[1])

    # Exact L2 projection quadrature on [-1/2, 1/2]^3 (exact up to degree 2p+1)
    qm = max(p + 1, 2)
    xi, wi = leggauss(qm)
    xu = 0.5 * xi
    wu = 0.5 * wi
    gx, gy, gz = np.meshgrid(xu, xu, xu, indexing="ij")
    wx, wy, wz = np.meshgrid(wu, wu, wu, indexing="ij")
    pts_q = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    w_q = (wx * wy * wz).ravel()
    b_val = _eval_orthonormal_pde_basis_3d(p, mi, q_mat, pts_q)  # (qm^3, n_modes)
    phi = np.ascontiguousarray(b_val * w_q[:, None], dtype=np.float64)

    # 32 canonical +z quadrant offsets (0 <= du, dv <= 3, dd in {2, 3})
    q_offs = np.asarray(
        [[du, dv, dd] for dd in (2, 3) for du in range(4) for dv in range(4)],
        dtype=np.int32,
    )
    is_cplx = ktype == "helmholtz"
    dt = np.complex128 if is_cplx else np.float64
    t_quad = np.empty((32, n_modes, n_modes), dtype=dt)

    # Compact per-axis pairwise differences: avoids (N, N, 3) temporary allocs
    dx0 = pts_q[:, 0:1] - pts_q[None, :, 0]
    dy0 = pts_q[:, 1:2] - pts_q[None, :, 1]
    dz0 = pts_q[:, 2:3] - pts_q[None, :, 2]
    inv_4pi_b = 1.0 / (4.0 * math.pi * eff_b)
    for qid, (du, dv, dd) in enumerate(q_offs.tolist()):
        r = np.sqrt((dx0 + du) ** 2 + (dy0 + dv) ** 2 + (dz0 + dd) ** 2)
        if ktype == "laplace":
            g_mat = inv_4pi_b / r
        elif ktype == "yukawa":
            g_mat = inv_4pi_b * np.exp(-param_b * r) / r
        else:
            g_mat = inv_4pi_b * np.exp(1j * param_b * r) / r
        t_quad[qid] = phi.T @ g_mat @ phi

    # Parity-blocked SVD compression identical to TaylorM2L
    par_groups = [np.flatnonzero(parities == g) for g in range(8)]
    s_u_all: list[tuple[int, np.ndarray, np.ndarray]] = []
    s_v_all: list[tuple[int, np.ndarray, np.ndarray]] = []
    u_smax = 0.0
    v_smax = 0.0
    for g in range(8):
        idx_g = par_groups[g]
        if idx_g.size == 0:
            continue
        m_left = t_quad[:, idx_g, :].transpose(1, 0, 2).reshape(idx_g.size, -1)
        r_left = np.asarray(np.linalg.qr(m_left.conj().T, mode="r"))
        u_g, su_g, _ = np.linalg.svd(r_left.conj().T, full_matrices=False)
        s_u_all.append((g, u_g, su_g))
        if su_g.size:
            u_smax = max(u_smax, float(su_g[0]))

        m_right = (
            t_quad[:, :, idx_g].transpose(2, 0, 1).reshape(idx_g.size, -1).conj()
        )
        r_right = np.asarray(np.linalg.qr(m_right.conj().T, mode="r"))
        v_g, sv_g, _ = np.linalg.svd(r_right.conj().T, full_matrices=False)
        s_v_all.append((g, v_g, sv_g))
        if sv_g.size:
            v_smax = max(v_smax, float(sv_g[0]))

    thresh_u = 0.025 * float(tol) * max(u_smax, 1e-300)
    thresh_v = 0.025 * float(tol) * max(v_smax, 1e-300)
    u_cols: list[np.ndarray] = []
    v_cols: list[np.ndarray] = []
    u_pars: list[int] = []
    v_pars: list[int] = []
    for g, u_g, su_g in s_u_all:
        r_g = int(np.sum(su_g > thresh_u))
        if r_g == 0 and g == 0 and su_g.size > 0:
            r_g = 1
        if r_g > 0:
            blk = np.zeros((n_modes, r_g), dtype=dt)
            blk[par_groups[g], :] = u_g[:, :r_g]
            u_cols.append(blk)
            u_pars.extend([g] * r_g)
    for g, v_g, sv_g in s_v_all:
        r_g = int(np.sum(sv_g > thresh_v))
        if r_g == 0 and g == 0 and sv_g.size > 0:
            r_g = 1
        if r_g > 0:
            blk = np.zeros((n_modes, r_g), dtype=dt)
            blk[par_groups[g], :] = v_g[:, :r_g]
            v_cols.append(blk)
            v_pars.extend([g] * r_g)

    u_mat = np.ascontiguousarray(np.hstack(u_cols), dtype=dt)
    v_mat = np.ascontiguousarray(np.hstack(v_cols), dtype=dt)
    r_u, r_v = int(u_mat.shape[1]), int(v_mat.shape[1])
    rank = max(r_u, r_v)
    if r_u < rank:
        u_mat = np.ascontiguousarray(
            np.hstack([u_mat, np.zeros((n_modes, rank - r_u), dtype=dt)])
        )
        u_pars.extend([0] * (rank - r_u))
    if r_v < rank:
        v_mat = np.ascontiguousarray(
            np.hstack([v_mat, np.zeros((n_modes, rank - r_v), dtype=dt)])
        )
        v_pars.extend([0] * (rank - r_v))

    c_quad = np.ascontiguousarray(
        u_mat.conj().T[None, :, :] @ t_quad @ v_mat[None, :, :], dtype=dt
    )
    up = np.asarray(u_pars, dtype=np.int32)
    vp = np.asarray(v_pars, dtype=np.int32)
    u_sx = np.where((up & 1) != 0, -1.0, 1.0)
    u_sy = np.where((up & 2) != 0, -1.0, 1.0)
    u_sz = np.where((up & 4) != 0, -1.0, 1.0)
    v_sx = np.where((vp & 1) != 0, -1.0, 1.0)
    v_sy = np.where((vp & 2) != 0, -1.0, 1.0)
    v_sz = np.where((vp & 4) != 0, -1.0, 1.0)

    # Precompute signed (n_cids, rank, rank) core matrices for + and - cones
    cone_offs, _, _ = _canonical_list2_cone_tables_3d()
    c_signed_by_cone: list[np.ndarray] = []
    for cone_id in range(6):
        offs = cone_offs[cone_id]
        du, dv, dd = offs[:, 0], offs[:, 1], offs[:, 2]
        qids = (dd - 2) * 16 + np.abs(du) * 4 + np.abs(dv)
        fx = du < 0
        fy = dv < 0
        su = np.where(fx[:, None], u_sx[None, :], 1.0) * np.where(
            fy[:, None], u_sy[None, :], 1.0
        )
        sv = np.where(fx[:, None], v_sx[None, :], 1.0) * np.where(
            fy[:, None], v_sy[None, :], 1.0
        )
        cores = su[:, :, None] * c_quad[qids] * sv[:, None, :]
        c_signed_by_cone.append(
            np.ascontiguousarray(np.transpose(cores, (0, 2, 1)), dtype=dt)
        )

    v_pos = np.ascontiguousarray(v_mat.conj(), dtype=dt)
    v_neg = np.ascontiguousarray(v_mat.conj() * v_sz[None, :], dtype=dt)
    u_pos = np.ascontiguousarray(u_mat.T, dtype=dt)
    u_neg = np.ascontiguousarray(u_mat.T * u_sz[:, None], dtype=dt)

    return {
        "n_modes": n_modes,
        "rank": rank,
        "is_complex": is_cplx,
        "dtype": np.dtype(dt),
        "ext_scale": float(ext_scale),
        "w_swaps": (None, swaps[0], swaps[1]),
        "w_inv_swaps": (None, swaps[0].T, swaps[1].T),
        "v_pos": v_pos,
        "v_neg": v_neg,
        "u_pos": u_pos,
        "u_neg": u_neg,
        "c_signed_t": tuple(c_signed_by_cone),
    }


# }}}


# {{{ Unified Per-Level Translation Operator Adapter (All Volumential Engines)


def _apply_svd_cone_m2l(
    mp_src: np.ndarray,
    cone_csrs: tuple[ConeCSR, ...],
    loc_tgt: np.ndarray,
    *,
    w_swaps: tuple[np.ndarray | None, ...],
    w_inv_swaps: tuple[np.ndarray | None, ...],
    v_pos_by_ax: tuple[np.ndarray, ...],
    v_neg_by_ax: tuple[np.ndarray, ...],
    u_pos_by_ax: tuple[np.ndarray, ...],
    u_neg_by_ax: tuple[np.ndarray, ...],
    c_signed_t_by_cone: tuple[np.ndarray, ...],
    ext_scale: float,
    dtype: np.dtype[Any],
) -> None:
    """Apply vectorized 6-cone parity-blocked SVD M2L from *mp_src* to *loc_tgt*."""
    n_tgt = int(loc_tgt.shape[0])
    if n_tgt == 0 or mp_src.shape[0] == 0:
        return

    for ax in range(3):
        c_pos_id = 2 * ax
        c_neg_id = 2 * ax + 1
        has_pos = cone_csrs[c_pos_id].n_pairs > 0
        has_neg = cone_csrs[c_neg_id].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        w_fwd = w_swaps[ax]
        mp_frame = mp_src if w_fwd is None else (mp_src @ w_fwd.T)
        loc_ax = np.zeros_like(loc_tgt)

        for cone_id, v_use, u_use, is_act in (
            (c_pos_id, v_pos_by_ax[ax], u_pos_by_ax[ax], has_pos),
            (c_neg_id, v_neg_by_ax[ax], u_neg_by_ax[ax], has_neg),
        ):
            if not is_act:
                continue
            csr = cone_csrs[cone_id]
            s_red = mp_frame @ v_use  # (n_src, rank)
            rank = int(s_red.shape[1])
            t_red = np.zeros((n_tgt, rank), dtype=dtype)
            c_t = c_signed_t_by_cone[cone_id]  # (n_cids, rank, rank)

            # Group pairs by cid so each active offset is one BLAS GEMM!
            t_ids = np.repeat(
                np.arange(n_tgt, dtype=np.int32), np.diff(csr.starts)
            )
            cids = csr.cid
            sbox = csr.sbox
            ord_c = np.argsort(cids, kind="stable")
            cids_s = cids[ord_c]
            t_s = t_ids[ord_c]
            s_s = sbox[ord_c]

            uniq_cids, grp_starts = np.unique(cids_s, return_index=True)
            grp_ends = np.append(grp_starts[1:], cids_s.size)
            for cid_val, g0, g1 in zip(
                uniq_cids.tolist(), grp_starts.tolist(), grp_ends.tolist(),
                strict=True,
            ):
                contrib = s_red[s_s[g0:g1]] @ c_t[cid_val]
                np.add.at(t_red, t_s[g0:g1], contrib)

            loc_ax += ext_scale * (t_red @ u_use)

        w_inv = w_inv_swaps[ax]
        if w_inv is None:
            loc_tgt += loc_ax
        else:
            loc_tgt += loc_ax @ w_inv.T


def _prepare_volumential_svd_bundle(
    ops: Any, ext_scale: float, dtype: np.dtype[Any]
) -> dict[str, Any]:
    """Convert a Volumential ``SVDOperators`` into signed host cone tables."""
    # Reconstruct dense swaps from packed sparse swaps
    n_modes = int(ops.basis.n_modes)

    def _unpack_swap(val: np.ndarray, col: np.ndarray) -> np.ndarray:
        dense = np.zeros((n_modes, n_modes), dtype=np.float64)
        for k in range(val.shape[0]):
            rows = np.arange(n_modes, dtype=np.int32)
            dense[rows, col[k]] += val[k]
        return np.ascontiguousarray(dense, dtype=np.float64)

    w_z2y = _unpack_swap(ops.swap_z2y_val, ops.swap_z2y_col)
    w_z2x = _unpack_swap(ops.swap_z2x_val, ops.swap_z2x_col)
    cone_offs, _, _ = _canonical_list2_cone_tables_3d()

    v_pos_l: list[np.ndarray] = []
    v_neg_l: list[np.ndarray] = []
    u_pos_l: list[np.ndarray] = []
    u_neg_l: list[np.ndarray] = []
    c_signed_l: list[np.ndarray] = []

    for ax in range(3):
        cp = ops.cone_pair_ops[ax]
        v_pos = np.ascontiguousarray(cp.v_mat.conj(), dtype=dtype)
        v_neg = np.ascontiguousarray(
            cp.v_mat.conj() * cp.v_sgn_z[None, :], dtype=dtype
        )
        u_pos = np.ascontiguousarray(cp.u_mat.T, dtype=dtype)
        u_neg = np.ascontiguousarray(
            cp.u_mat.T * cp.u_sgn_z[:, None], dtype=dtype
        )
        v_pos_l.append(v_pos)
        v_neg_l.append(v_neg)
        u_pos_l.append(u_pos)
        u_neg_l.append(u_neg)

        for sign_idx in (0, 1):
            cone_id = 2 * ax + sign_idx
            offs = cone_offs[cone_id]
            du, dv, dd = offs[:, 0], offs[:, 1], offs[:, 2]
            qids = (dd - 2) * 16 + np.abs(du) * 4 + np.abs(dv)
            fx = du < 0
            fy = dv < 0
            su = np.where(fx[:, None], cp.u_sgn_x[None, :], 1.0) * np.where(
                fy[:, None], cp.u_sgn_y[None, :], 1.0
            )
            sv = np.where(fx[:, None], cp.v_sgn_x[None, :], 1.0) * np.where(
                fy[:, None], cp.v_sgn_y[None, :], 1.0
            )
            cores = su[:, :, None] * cp.c_quad[qids] * sv[:, None, :]
            c_signed_l.append(
                np.ascontiguousarray(np.transpose(cores, (0, 2, 1)), dtype=dtype)
            )

    return {
        "w_swaps": (None, w_z2y, w_z2x),
        "w_inv_swaps": (None, w_z2y.T, w_z2x.T),
        "v_pos": tuple(v_pos_l),
        "v_neg": tuple(v_neg_l),
        "u_pos": tuple(u_pos_l),
        "u_neg": tuple(u_neg_l),
        "c_signed_t": tuple(c_signed_l),
        "ext_scale": float(ext_scale),
        "dtype": dtype,
    }


@lru_cache(maxsize=4)
def _ooc_cone_cid_remap(engine_kind: str) -> tuple[np.ndarray, ...]:
    """Build exact ``(6,)`` cone-local ``cid`` remapping LUTs for OOC engines.

    Maps each distributed ``cid`` from :func:`_canonical_list2_cone_tables_3d`
    to the matching ``cid`` order expected by ``exp_m2l`` or ``taylor_m2l``
    by matching ``(du, dv, dd)`` local cone offsets 1-to-1.
    """
    dist_offs, _, _ = _canonical_list2_cone_tables_3d()
    if engine_kind == "exp_m2l":
        from volumential.fmm.exp_m2l import canonical_list2_cone_tables

        eng_offs, _, _ = canonical_list2_cone_tables()
    else:
        from volumential.fmm.taylor_m2l.operators import (
            canonical_list2_cone_tables as taylor_cone_tables,
        )

        eng_offs, _, _ = taylor_cone_tables(dim=3)

    remaps: list[np.ndarray] = []
    for cone_id in range(6):
        eng_lookup = {
            tuple(int(v) for v in row): idx
            for idx, row in enumerate(eng_offs[cone_id].tolist())
        }
        lut = np.asarray(
            [
                eng_lookup[tuple(int(v) for v in row)]
                for row in dist_offs[cone_id].tolist()
            ],
            dtype=np.int32,
        )
        remaps.append(lut)
    return tuple(remaps)


class _DistributedLevelOperators:
    """Per-level P2M, M2M, M2L, L2L, L2P operator cache for distributed 3D FMM."""

    def __init__(
        self,
        *,
        engine_kind: DistributedEngineKind,
        kernel_type: DistributedKernelType,
        param: float,
        order: int,
        tol: float,
        root_extent: float,
        quad_order: int,
        use_native_c: bool = False,
    ) -> None:
        self.kernel_type = str(kernel_type).lower()
        if self.kernel_type not in ("laplace", "yukawa", "helmholtz"):
            raise ValueError(
                f"unsupported kernel_type={kernel_type!r}; "
                "expected 'laplace', 'yukawa', or 'helmholtz'"
            )
        self.param = float(param)
        if self.kernel_type in ("yukawa", "helmholtz") and self.param <= 0.0:
            raise ValueError(
                f"{self.kernel_type} kernel requires positive wavenumber/kappa, "
                f"got {param!r}"
            )
        self.order = int(order)
        self.tol = float(tol)
        self.root_extent = float(root_extent)
        self.quad_order = int(quad_order)
        self.use_native_c = bool(use_native_c)

        resolved = str(engine_kind).lower()
        if resolved == "auto":
            resolved = "multipole_cpu"
        if resolved not in (
            "multipole_cpu",
            "exp_m2l",
            "taylor_m2l",
            "taylor_svd",
            "legendre",
            "so3",
        ):
            raise ValueError(f"unsupported engine_kind={engine_kind!r}")
        if resolved in ("exp_m2l", "taylor_m2l") and self.kernel_type == "helmholtz":
            raise ValueError(
                f"engine_kind={resolved!r} supports real Laplace/Yukawa; use "
                "'multipole_cpu', 'taylor_svd', 'legendre', or 'so3' for Helmholtz"
            )
        self.engine_kind = resolved
        self.is_complex = self.kernel_type == "helmholtz"
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.real_dtype = np.dtype(np.float64)
        self.n_modes = (self.order + 1) ** 2
        self.wh_signs = _walsh_hadamard_8(self.real_dtype)

        self._ooc_ops: Any | None = None
        if self.engine_kind in ("exp_m2l", "taylor_m2l"):
            from volumential.fmm.ooc_far_field import _HierarchicalLevelOperators

            self._ooc_ops = _HierarchicalLevelOperators(
                engine_kind=self.engine_kind,  # type: ignore[arg-type]
                dim=3,
                kernel_type=self.kernel_type,
                kappa=self.param if self.kernel_type == "yukawa" else 0.0,
                order=self.order,
                tol=self.tol,
                root_extent=self.root_extent,
                quad_order=self.quad_order,
                dtype=self.real_dtype,
                use_native_c=self.use_native_c,
            )

        self._p2m_l2p_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._m2m_cache: dict[
            int, tuple[np.ndarray, np.ndarray, list[np.ndarray]]
        ] = {}
        self._svd_cache: dict[int, dict[str, Any]] = {}
        self._parsed_taylor: Any | None = None

    def _get_parsed_taylor(self) -> Any:
        """Lazily construct ``ParsedTaylorKernel`` for Volumential Taylor engines."""
        if self._parsed_taylor is None:
            from volumential.fmm.taylor_m2l.basis import parse_taylor_kernel

            kw: dict[str, Any] = {}
            if self.kernel_type == "yukawa":
                kw["kappa"] = self.param
            elif self.kernel_type == "helmholtz":
                kw["helmholtz_k"] = self.param
            self._parsed_taylor = parse_taylor_kernel(
                kernel_type=self.kernel_type, dim=3, **kw
            )
        return self._parsed_taylor

    def _sigma_at_level(self, level: int) -> float:
        """Return dimensionless PDE shift ``sigma_b`` at *level*."""
        b_l = self.root_extent * (0.5 ** int(level))
        if self.kernel_type == "laplace":
            return 0.0
        kb = self.param * b_l
        return -(kb * kb) if self.kernel_type == "yukawa" else +(kb * kb)

    def get_p2m_l2p(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(p2m (q^3, n_modes), l2p (n_modes, q^3))`` matrices."""
        if self._ooc_ops is not None:
            return self._ooc_ops.get_p2m_l2p(level)
        hit = self._p2m_l2p_cache.get(level)
        if hit is not None:
            return hit

        xi_1d, _ = leggauss(self.quad_order)
        xi_u = 0.5 * xi_1d
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        b_l = self.root_extent * (0.5 ** int(level))

        if self.engine_kind == "multipole_cpu":
            sig = self._sigma_at_level(level)
            mi, q_mat, _, _ = _build_orthonormal_pde_basis_3d(self.order, sig)
            b_mat = _eval_orthonormal_pde_basis_3d(self.order, mi, q_mat, pts)
        elif self.engine_kind == "taylor_svd":
            from volumential.fmm.taylor_m2l.basis import (
                build_taylor_basis,
                eval_taylor_basis,
            )

            pk = self._get_parsed_taylor()
            bas = build_taylor_basis(
                self.order,
                pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_l),
                dim=3,
            )
            b_mat = eval_taylor_basis(bas, pts[:, 0], pts[:, 1], pts[:, 2])
        elif self.engine_kind == "legendre":
            from volumential.fmm.taylor_m2l.legendre_basis import (
                build_legendre_basis,
                eval_legendre_basis,
            )

            pk = self._get_parsed_taylor()
            bas = build_legendre_basis(
                self.order,
                pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_l),
                dim=3,
            )
            b_mat = eval_legendre_basis(bas, pts[:, 0], pts[:, 1], pts[:, 2])
        else:  # so3
            from volumential.fmm.taylor_m2l.rsr_m2m import (
                build_so3_basis,
                eval_so3_basis,
            )

            bas = build_so3_basis(
                self.order,
                kind=self.kernel_type,
                param_b=self.param * b_l,
            )
            b_mat = eval_so3_basis(bas, pts[:, 0], pts[:, 1], pts[:, 2])

        p2m = np.ascontiguousarray(b_mat, dtype=self.real_dtype)
        l2p = np.ascontiguousarray(b_mat.T, dtype=self.real_dtype)
        self._p2m_l2p_cache[level] = (p2m, l2p)
        return p2m, l2p

    def _get_m2m_data(
        self, child_level: int
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Return ``(t_m2m (n_modes, n_modes), parities, parity_groups)``."""
        if self._ooc_ops is not None:
            return self._ooc_ops._get_m2m_data(child_level)
        hit = self._m2m_cache.get(child_level)
        if hit is not None:
            return hit

        b_child = self.root_extent * (0.5 ** int(child_level))
        if self.engine_kind == "multipole_cpu":
            sig_c = self._sigma_at_level(child_level)
            _, _, pars, _ = _build_orthonormal_pde_basis_3d(self.order, sig_c)
            t_m2m = _build_orthonormal_octant_m2m_3d(self.order, sig_c)
        elif self.engine_kind == "taylor_svd":
            from volumential.fmm.taylor_m2l.basis import (
                build_taylor_basis,
                build_taylor_octant_m2m,
            )

            pk = self._get_parsed_taylor()
            sig_c = pk.sigma_at_extent(b_child)
            bas = build_taylor_basis(
                self.order, pde_order=pk.pde_order, sigma_b=sig_c, dim=3
            )
            t_m2m = build_taylor_octant_m2m(
                self.order, pde_order=pk.pde_order, sigma_child=sig_c, dim=3
            )
            pars = np.asarray(bas.parities, dtype=np.int32)
        elif self.engine_kind == "legendre":
            from volumential.fmm.taylor_m2l.legendre_basis import (
                build_legendre_basis,
                build_legendre_octant_m2m,
            )

            pk = self._get_parsed_taylor()
            sig_c = pk.sigma_at_extent(b_child)
            bas = build_legendre_basis(
                self.order, pde_order=pk.pde_order, sigma_b=sig_c, dim=3
            )
            t_m2m = build_legendre_octant_m2m(
                self.order, pde_order=pk.pde_order, sigma_child=sig_c, dim=3
            )
            pars = np.asarray(bas.parities, dtype=np.int32)
        else:  # so3
            from volumential.fmm.taylor_m2l.rsr_m2m import (
                build_rsr_dense_octant_m2m,
                build_rsr_m2m_operators,
                build_so3_basis,
            )

            bas = build_so3_basis(
                self.order,
                kind=self.kernel_type,
                param_b=self.param * b_child,
            )
            rsr_ops = build_rsr_m2m_operators(
                self.order,
                self.order,
                kind=self.kernel_type,
                param_child=self.param * b_child,
            )
            t_m2m = build_rsr_dense_octant_m2m(rsr_ops)
            pars = np.asarray(bas.parities, dtype=np.int32)

        t_m2m_c = np.ascontiguousarray(t_m2m, dtype=self.real_dtype)
        groups = [np.flatnonzero(pars == g).astype(np.int32) for g in range(8)]
        self._m2m_cache[child_level] = (t_m2m_c, pars, groups)
        return t_m2m_c, pars, groups

    def apply_p2m(self, leaf_weights: np.ndarray, level: int) -> np.ndarray:
        """Apply P2M on ``(n_boxes, q^3) -> (n_boxes, n_modes)``."""
        p2m, _ = self.get_p2m_l2p(level)
        return np.ascontiguousarray(leaf_weights @ p2m, dtype=self.dtype)

    def apply_l2p(self, leaf_locals: np.ndarray, level: int) -> np.ndarray:
        """Apply L2P on ``(n_boxes, n_modes) -> (n_boxes, q^3)``."""
        _, l2p = self.get_p2m_l2p(level)
        return np.ascontiguousarray(leaf_locals @ l2p, dtype=self.dtype)

    def apply_m2m_complete_morton(
        self, mp_child: np.ndarray, child_level: int
    ) -> np.ndarray:
        """Apply exact 8x Walsh-Hadamard M2M on complete Morton child blocks."""
        n_par = int(mp_child.shape[0]) // 8
        t_m2m, _, groups = self._get_m2m_data(child_level)
        ch_by_oct = mp_child.reshape((n_par, 8, self.n_modes))[:, ::-1, :]
        wh_buf = np.einsum("kc,pcm->pkm", self.wh_signs, ch_by_oct, optimize=True)
        mp_parent = np.zeros((n_par, self.n_modes), dtype=self.dtype)
        for g_out in range(8):
            rows = groups[g_out]
            if rows.size == 0:
                continue
            acc = np.zeros((n_par, rows.size), dtype=self.dtype)
            for g_in in range(8):
                cols = groups[g_in]
                if cols.size == 0:
                    continue
                k = g_in ^ g_out
                block = t_m2m[np.ix_(rows, cols)]
                acc += wh_buf[:, k, cols] @ block.T
            mp_parent[:, rows] = acc
        return mp_parent

    def apply_l2l_complete_morton(
        self, loc_parent: np.ndarray, child_level: int
    ) -> np.ndarray:
        """Apply exact adjoint 8x Walsh-Hadamard L2L onto Morton child blocks."""
        n_par = int(loc_parent.shape[0])
        t_m2m, _, groups = self._get_m2m_data(child_level)
        wh_loc = np.zeros((n_par, 8, self.n_modes), dtype=self.dtype)
        for g_in in range(8):
            cols = groups[g_in]
            if cols.size == 0:
                continue
            for g_out in range(8):
                rows = groups[g_out]
                if rows.size == 0:
                    continue
                k = g_in ^ g_out
                block = t_m2m[np.ix_(rows, cols)]
                wh_loc[:, k, cols] = loc_parent[:, rows] @ block
        ch_by_oct = np.einsum("kc,pkm->pcm", self.wh_signs, wh_loc, optimize=True)
        return np.ascontiguousarray(
            ch_by_oct[:, ::-1, :].reshape((n_par * 8, self.n_modes)),
            dtype=self.dtype,
        )

    def apply_m2m_octant_batch(
        self,
        mp_children: np.ndarray,
        morton_octants: np.ndarray,
        child_level: int,
    ) -> np.ndarray:
        """Apply exact single-child M2M for arbitrary Morton octants ``0..7``."""
        t_m2m, pars, _ = self._get_m2m_data(child_level)
        out = np.empty_like(mp_children, dtype=self.dtype)
        for m_oct in range(8):
            idx = np.flatnonzero(morton_octants == m_oct)
            if idx.size == 0:
                continue
            oct_flip = 7 ^ m_oct
            sgn = self.wh_signs[oct_flip, pars]  # (n_modes,)
            out[idx] = ((mp_children[idx] * sgn[None, :]) @ t_m2m.T) * sgn[None, :]
        return out

    def apply_l2l_octant_batch(
        self,
        loc_parents: np.ndarray,
        morton_octants: np.ndarray,
        child_level: int,
    ) -> np.ndarray:
        """Apply exact single-child L2L for arbitrary Morton octants ``0..7``."""
        t_m2m, pars, _ = self._get_m2m_data(child_level)
        out = np.empty_like(loc_parents, dtype=self.dtype)
        for m_oct in range(8):
            idx = np.flatnonzero(morton_octants == m_oct)
            if idx.size == 0:
                continue
            oct_flip = 7 ^ m_oct
            sgn = self.wh_signs[oct_flip, pars]
            out[idx] = ((loc_parents[idx] * sgn[None, :]) @ t_m2m) * sgn[None, :]
        return out

    def _get_svd_bundle(self, level: int) -> dict[str, Any]:
        """Build or fetch cached 6-cone SVD M2L operator bundle for *level*."""
        hit = self._svd_cache.get(level)
        if hit is not None:
            return hit

        b_l = self.root_extent * (0.5 ** int(level))
        if self.engine_kind == "multipole_cpu":
            raw = _build_orthonormal_svd_m2l_3d(
                self.order, self.kernel_type, self.param, b_l, self.tol
            )
            bundle = {
                "w_swaps": raw["w_swaps"],
                "w_inv_swaps": raw["w_inv_swaps"],
                "v_pos": (raw["v_pos"],) * 3,
                "v_neg": (raw["v_neg"],) * 3,
                "u_pos": (raw["u_pos"],) * 3,
                "u_neg": (raw["u_neg"],) * 3,
                "c_signed_t": raw["c_signed_t"],
                "ext_scale": raw["ext_scale"],
                "dtype": self.dtype,
            }
        else:
            pk = self._get_parsed_taylor()
            eff_b = 1.0 if pk.is_homogeneous else b_l
            ext_scale = pk.extent_scale(b_l) if pk.is_homogeneous else 1.0
            if self.engine_kind == "taylor_svd":
                from volumential.fmm.taylor_m2l.operators import (
                    build_svd_operators,
                )

                ops = build_svd_operators(
                    self.order, pk, tol=self.tol, box_extent=eff_b
                )
            elif self.engine_kind == "legendre":
                from volumential.fmm.taylor_m2l.legendre_basis import (
                    build_legendre_svd_operators,
                )

                ops = build_legendre_svd_operators(
                    self.order, pk, tol=self.tol, box_extent=eff_b
                )
            else:  # so3
                from volumential.fmm.taylor_m2l.rsr_m2m import (
                    build_so3_svd_operators,
                )

                ops = build_so3_svd_operators(
                    self.order, pk, tol=self.tol, box_extent=eff_b
                )
            bundle = _prepare_volumential_svd_bundle(ops, ext_scale, self.dtype)

        self._svd_cache[level] = bundle
        return bundle

    def apply_m2l_cones(
        self,
        mp_src: np.ndarray,
        cone_csrs: tuple[ConeCSR, ...],
        loc_tgt: np.ndarray,
        level: int,
    ) -> None:
        """Apply 6-cone M2L from *mp_src* into *loc_tgt* at *level*."""
        if all(c.n_pairs == 0 for c in cone_csrs) or loc_tgt.shape[0] == 0:
            return
        if self._ooc_ops is not None:
            from volumential.fmm.ooc_far_field import _ConeCSRChunk

            remap = _ooc_cone_cid_remap(self.engine_kind)
            ooc_csrs = tuple(
                _ConeCSRChunk(
                    c.starts,
                    c.sbox,
                    np.ascontiguousarray(remap[cone_id][c.cid], dtype=np.int32)
                    if c.n_pairs > 0
                    else c.cid,
                    c.n_pairs,
                )
                for cone_id, c in enumerate(cone_csrs)
            )
            self._ooc_ops.apply_m2l_brick(mp_src, ooc_csrs, loc_tgt, level)
            return

        bundle = self._get_svd_bundle(level)
        _apply_svd_cone_m2l(
            mp_src,
            cone_csrs,
            loc_tgt,
            w_swaps=bundle["w_swaps"],
            w_inv_swaps=bundle["w_inv_swaps"],
            v_pos_by_ax=bundle["v_pos"],
            v_neg_by_ax=bundle["v_neg"],
            u_pos_by_ax=bundle["u_pos"],
            u_neg_by_ax=bundle["u_neg"],
            c_signed_t_by_cone=bundle["c_signed_t"],
            ext_scale=bundle["ext_scale"],
            dtype=bundle["dtype"],
        )


# }}}


# {{{ DistributedFarFieldMPI: Overlapped Multi-Node 3D FMM Engine


@dataclass(frozen=True)
class DistributedFMMStats:
    """Per-rank timing, message traffic, and overlap telemetry for 3D MPI FMM."""

    rank: int
    comm_size: int
    engine_kind: str
    kernel_type: str
    overlap_enabled: bool
    used_loopty_mpi: bool
    n_owned_leaves: int
    n_owned_boxes: int
    n_list2_collar_boxes: int
    n_list1_collar_leaves: int
    n_interior_m2l_pairs: int
    n_boundary_m2l_pairs: int
    t_p2m: float
    t_m2m: float
    t_m2l_pack: float
    t_m2l_comm_post: float
    t_m2l_interior: float
    t_m2l_wait: float
    t_m2l_unpack: float
    t_m2l_boundary: float
    t_l2l: float
    t_l2p: float
    t_total: float
    bytes_sent: int
    bytes_recv: int
    overlap_ratio: float


@dataclass(frozen=True)
class DistributedFMMResult:
    """Output potentials and telemetry from one rank of a distributed FMM run."""

    local_potentials: np.ndarray
    stats: DistributedFMMStats


def _compute_overlap_ratio(
    t_interior: float, t_wait: float, bytes_sent: int, bytes_recv: int
) -> float:
    """Fraction of M2L communication window hidden behind interior M2L compute."""
    if bytes_sent + bytes_recv <= 0:
        return 0.0
    denom = float(t_interior) + float(t_wait)
    if denom <= 0.0:
        return 0.0
    return min(1.0, max(0.0, float(t_interior) / denom))


class DistributedFarFieldMPI:
    """Multi-node distributed 3D FMM far-field solver with M2L comm overlap.

    Drives:
      1. Local upward ``P2M`` on owned leaves + bottom-up ``M2M`` on owned
         subtrees (with exact cross-rank parent-child boundary reductions when
         a parent spans ranks).
      2. Per-level non-blocking List-2 multipole collar exchange
         (``irecv`` / ``isend`` via :class:`MPICommAdapter`) **overlapped**
         with interior ``owned -> owned`` 6-cone M2L, followed by ``waitall``
         and boundary ``collar -> owned`` 6-cone M2L.
      3. Top-down ``L2L`` (with cross-rank parent-to-child scatters if needed)
         and local ``L2P`` on owned leaves.

    Note
    ----
    On uniform octrees this evaluates the complete far-field potential. On
    2:1-balanced adaptive octrees this evaluates all same-level List-2 M2L
    and cross-rank M2M/L2L interactions; cross-level List-3 (``M2P``) and
    List-4 (``P2L``) adaptive interactions are handled separately.
    """

    def __init__(
        self,
        plan: DistributedFMMPlan,
        *,
        quad_order: int = 2,
        order: int = 6,
        tol: float = 1e-6,
        kernel_type: DistributedKernelType = "laplace",
        kappa: float = 0.0,
        helmholtz_k: float = 0.0,
        engine_kind: DistributedEngineKind = "auto",
        use_native_c: bool = False,
    ) -> None:
        self.plan = plan
        self.quad_order = int(quad_order)
        self.order = int(order)
        self.tol = float(tol)
        self.kernel_type: DistributedKernelType = str(kernel_type).lower()  # type: ignore[assignment]
        param = (
            float(helmholtz_k)
            if self.kernel_type == "helmholtz"
            else (float(kappa) if self.kernel_type == "yukawa" else 0.0)
        )
        self.param = param
        self._ops = _DistributedLevelOperators(
            engine_kind=engine_kind,
            kernel_type=self.kernel_type,
            param=param,
            order=self.order,
            tol=self.tol,
            root_extent=plan.geometry.root_extent,
            quad_order=self.quad_order,
            use_native_c=use_native_c,
        )

    @property
    def engine_kind(self) -> str:
        """Resolved translation engine identifier."""
        return self._ops.engine_kind

    @property
    def dtype(self) -> np.dtype[Any]:
        """Expansion and potential scalar dtype (``float64`` or ``complex128``)."""
        return self._ops.dtype

    @property
    def n_modes(self) -> int:
        """Number of multipole/local expansion modes per box."""
        return self._ops.n_modes

    def prebuild_operators(self) -> None:
        """Warm all per-level P2M/M2M/M2L/L2L/L2P operator caches before timing."""
        geom = self.plan.geometry
        for lev in range(geom.nlevels):
            if np.any(geom.leaf_levels == lev):
                self._ops.get_p2m_l2p(lev)
            if lev >= 1:
                self._ops._get_m2m_data(lev)
            if lev >= 2:
                if self._ops._ooc_ops is not None:
                    if self._ops.engine_kind == "exp_m2l":
                        self._ops._ooc_ops._get_exp_m2l_host_ops(lev)
                    else:
                        self._ops._ooc_ops._get_taylor_m2l_host_ops(lev)
                else:
                    self._ops._get_svd_bundle(lev)

    def _upward_m2m_level(
        self,
        comm: MPICommAdapter,
        child_level: int,
        mp_child: np.ndarray,
        mp_parent: np.ndarray,
        tag_offset: int,
    ) -> tuple[int, int]:
        """Accumulate M2M from *child_level* into *child_level - 1* across ranks."""
        part = self.plan.partition
        geom = part.geometry
        r = self.plan.rank
        p_lev = child_level - 1
        c_lo, c_hi = part.owned_range(child_level, r)
        p_lo, p_hi = part.owned_range(p_lev, r)
        h_sched = self.plan.hierarchy_schedules[child_level]

        bytes_sent = 0
        bytes_recv = 0

        # Fast path: uniform level with complete 8-child Morton blocks & no splits
        if (
            geom.is_uniform
            and not h_sched.has_cross_rank_traffic
            and (c_hi - c_lo) == 8 * (p_hi - p_lo)
            and (c_lo % 8 == 0)
        ):
            if p_hi > p_lo:
                mp_parent += self._ops.apply_m2m_complete_morton(
                    mp_child, child_level
                )
            return 0, 0

        # General path (adaptive trees or non-power-of-2 rank boundaries)
        parents_c = geom.level_parent_pos[child_level]
        octs_c = geom.level_child_octant[child_level]

        # 1. Local children whose parent is owned locally
        if c_hi > c_lo:
            owned_parents_c = parents_c[c_lo:c_hi]
            is_local_p = (owned_parents_c >= p_lo) & (owned_parents_c < p_hi)
            loc_idx = np.flatnonzero(is_local_p)
            if loc_idx.size > 0:
                contrib = self._ops.apply_m2m_octant_batch(
                    mp_child[loc_idx],
                    octs_c[c_lo + loc_idx],
                    child_level,
                )
                p_dest = owned_parents_c[loc_idx] - p_lo
                np.add.at(mp_parent, p_dest, contrib)

        # 2. Cross-rank boundary parent contributions (non-blocking)
        if not h_sched.has_cross_rank_traffic:
            return 0, 0

        send_map: dict[int, np.ndarray] = {}
        recv_map: dict[int, np.ndarray] = {}
        tag_send: dict[int, int] = {}
        tag_recv: dict[int, int] = {}

        for peer in h_sched.remote_parent_peers:
            p_gids = h_sched.remote_parent_global_ids[peer]
            c_loc = h_sched.remote_parent_child_local[peer]
            c_oct = h_sched.remote_parent_child_octant[peer]
            contrib = self._ops.apply_m2m_octant_batch(
                mp_child[c_loc], c_oct, child_level
            )
            p_of_c = parents_c[c_lo + c_loc]
            slot = np.searchsorted(p_gids, p_of_c)
            sbuf = np.zeros((p_gids.size, self.n_modes), dtype=self.dtype)
            np.add.at(sbuf, slot, contrib)
            send_map[peer] = sbuf
            tag_send[peer] = tag_offset + h_sched.tags_m2m_send[peer]
            bytes_sent += int(sbuf.nbytes)

        for peer in h_sched.remote_child_peers:
            n_p = int(h_sched.remote_child_parent_global_ids[peer].size)
            rbuf = np.empty((n_p, self.n_modes), dtype=self.dtype)
            recv_map[peer] = rbuf
            tag_recv[peer] = tag_offset + h_sched.tags_m2m_recv[peer]
            bytes_recv += int(rbuf.nbytes)

        reqs = comm.neighbor_alltoallv(
            send_map,
            recv_map,
            tag_map_send=tag_send,
            tag_map_recv=tag_recv,
        )
        comm.waitall(reqs)

        for peer in h_sched.remote_child_peers:
            p_lids = h_sched.remote_child_parent_local_ids[peer]
            mp_parent[p_lids] += recv_map[peer]

        return bytes_sent, bytes_recv

    def _downward_l2l_level(
        self,
        comm: MPICommAdapter,
        child_level: int,
        loc_parent: np.ndarray,
        loc_child: np.ndarray,
        tag_offset: int,
    ) -> tuple[int, int]:
        """Propagate L2L from *child_level - 1* into *child_level* across ranks."""
        part = self.plan.partition
        geom = part.geometry
        r = self.plan.rank
        p_lev = child_level - 1
        c_lo, c_hi = part.owned_range(child_level, r)
        p_lo, p_hi = part.owned_range(p_lev, r)
        h_sched = self.plan.hierarchy_schedules[child_level]

        bytes_sent = 0
        bytes_recv = 0

        if (
            geom.is_uniform
            and not h_sched.has_cross_rank_traffic
            and (c_hi - c_lo) == 8 * (p_hi - p_lo)
            and (c_lo % 8 == 0)
        ):
            if p_hi > p_lo:
                loc_child += self._ops.apply_l2l_complete_morton(
                    loc_parent, child_level
                )
            return 0, 0

        parents_c = geom.level_parent_pos[child_level]
        octs_c = geom.level_child_octant[child_level]

        # Post cross-rank parent-local receives/sends before local L2L
        send_map: dict[int, np.ndarray] = {}
        recv_map: dict[int, np.ndarray] = {}
        tag_send: dict[int, int] = {}
        tag_recv: dict[int, int] = {}

        if h_sched.has_cross_rank_traffic:
            for peer in h_sched.remote_child_peers:
                p_lids = h_sched.remote_child_parent_local_ids[peer]
                sbuf = np.ascontiguousarray(loc_parent[p_lids])
                send_map[peer] = sbuf
                tag_send[peer] = tag_offset + h_sched.tags_l2l_send[peer]
                bytes_sent += int(sbuf.nbytes)
            for peer in h_sched.remote_parent_peers:
                n_p = int(h_sched.remote_parent_global_ids[peer].size)
                rbuf = np.empty((n_p, self.n_modes), dtype=self.dtype)
                recv_map[peer] = rbuf
                tag_recv[peer] = tag_offset + h_sched.tags_l2l_recv[peer]
                bytes_recv += int(rbuf.nbytes)
            reqs = comm.neighbor_alltoallv(
                send_map,
                recv_map,
                tag_map_send=tag_send,
                tag_map_recv=tag_recv,
            )
        else:
            reqs = []

        # Local owned children whose parent is owned locally
        if c_hi > c_lo:
            owned_parents_c = parents_c[c_lo:c_hi]
            is_local_p = (owned_parents_c >= p_lo) & (owned_parents_c < p_hi)
            loc_idx = np.flatnonzero(is_local_p)
            if loc_idx.size > 0:
                p_src = owned_parents_c[loc_idx] - p_lo
                loc_child[loc_idx] += self._ops.apply_l2l_octant_batch(
                    loc_parent[p_src],
                    octs_c[c_lo + loc_idx],
                    child_level,
                )

        if reqs:
            comm.waitall(reqs)
            for peer in h_sched.remote_parent_peers:
                p_gids = h_sched.remote_parent_global_ids[peer]
                c_loc = h_sched.remote_parent_child_local[peer]
                c_oct = h_sched.remote_parent_child_octant[peer]
                p_of_c = parents_c[c_lo + c_loc]
                slot = np.searchsorted(p_gids, p_of_c)
                loc_child[c_loc] += self._ops.apply_l2l_octant_batch(
                    recv_map[peer][slot], c_oct, child_level
                )

        return bytes_sent, bytes_recv

    def exchange_list1_collar(
        self,
        comm: Any,
        local_leaf_values: np.ndarray,
        *,
        tag_base: int = 80_000,
    ) -> tuple[np.ndarray, int, int]:
        """Exchange remote List-1 ghost leaf values using non-blocking MPI.

        Returns ``(collar_values, bytes_sent, bytes_recv)`` where
        ``collar_values`` has leading dimension ``len(collar_global_leaves)``
        aligned with ``plan.list1_plan.collar_global_leaves``.
        """
        if self.plan.list1_plan is None:
            raise ValueError(
                "List-1 collar plan not built; pass include_list1=True"
            )
        adapter = auto_mpi_comm(comm)
        l1 = self.plan.list1_plan
        arr = np.ascontiguousarray(local_leaf_values)
        n_own = l1.owned_leaf_end - l1.owned_leaf_start
        if arr.shape[0] != n_own:
            raise ValueError(
                f"rank {self.plan.rank}: local_leaf_values has {arr.shape[0]} "
                f"leaves, expected {n_own}"
            )
        tail = arr.shape[1:]
        sched = l1.collar_schedule
        send_map: dict[int, np.ndarray] = {}
        recv_map: dict[int, np.ndarray] = {}
        tag_send: dict[int, int] = {}
        tag_recv: dict[int, int] = {}
        bytes_sent = 0
        bytes_recv = 0

        for peer in sched.send_peers:
            sbuf = np.ascontiguousarray(arr[sched.send_local_indices[peer]])
            send_map[peer] = sbuf
            tag_send[peer] = tag_base + sched.tags_send[peer]
            bytes_sent += int(sbuf.nbytes)
        for peer in sched.recv_peers:
            rbuf = np.empty((sched.recv_counts[peer], *tail), dtype=arr.dtype)
            recv_map[peer] = rbuf
            tag_recv[peer] = tag_base + sched.tags_recv[peer]
            bytes_recv += int(rbuf.nbytes)

        reqs = adapter.neighbor_alltoallv(
            send_map,
            recv_map,
            tag_map_send=tag_send,
            tag_map_recv=tag_recv,
        )
        adapter.waitall(reqs)

        collar = np.empty((l1.collar_global_leaves.size, *tail), dtype=arr.dtype)
        for peer in sched.recv_peers:
            collar[sched.recv_ghost_slots[peer]] = recv_map[peer]
        return collar, bytes_sent, bytes_recv

    def evaluate(
        self,
        comm: Any,
        local_leaf_weights: np.ndarray,
        *,
        overlap: bool = True,
        tag_base: int = 0,
    ) -> DistributedFMMResult:
        """Evaluate the distributed 3D FMM far-field potential on ``comm.rank``.

        Parameters
        ----------
        comm
            An :class:`MPICommAdapter`, ``loopty.pipeline.mpi.MPICommAdapter``,
            ``mpi4py.MPI.Comm``, or ``None`` (auto-detected).
        local_leaf_weights
            Array of shape ``(n_owned_leaves, quad_order**3)`` containing
            quadrature-weighted source densities on this rank's owned leaves in
            global Morton leaf order.
        overlap
            When ``True`` (default), overlaps local interior M2L computation
            (``owned -> owned``) with non-blocking ``irecv`` / ``isend`` of
            remote List-2 collars. Setting ``False`` waits for collars before
            running interior + boundary M2L (useful for overlap ablation).
        tag_base
            Optional base offset added to deterministic MPI message tags.
        """
        t_total0 = time.perf_counter()
        adapter = auto_mpi_comm(comm)
        part = self.plan.partition
        geom = part.geometry
        r = self.plan.rank
        if adapter.rank != r or adapter.size != part.comm_size:
            raise ValueError(
                f"comm (rank={adapter.rank}, size={adapter.size}) does not match "
                f"plan (rank={r}, size={part.comm_size})"
            )

        lf_lo, lf_hi = part.owned_leaf_range(r)
        n_own_leaves = lf_hi - lf_lo
        n_q = self.quad_order**3
        w_loc = np.ascontiguousarray(local_leaf_weights, dtype=self.dtype)
        if w_loc.shape != (n_own_leaves, n_q):
            raise ValueError(
                f"rank {r}: local_leaf_weights shape {w_loc.shape!r} != "
                f"expected ({n_own_leaves}, {n_q})"
            )

        # Allocate per-level owned multipoles and locals
        mp_by_lev: dict[int, np.ndarray] = {}
        loc_by_lev: dict[int, np.ndarray] = {}
        n_owned_boxes = 0
        for lev in range(geom.nlevels):
            lo, hi = part.owned_range(lev, r)
            n_own = hi - lo
            n_owned_boxes += n_own
            mp_by_lev[lev] = np.zeros((n_own, self.n_modes), dtype=self.dtype)
            loc_by_lev[lev] = np.zeros((n_own, self.n_modes), dtype=self.dtype)

        # ------------------------------------------------------------------
        # Stage 1: Upward P2M on owned leaves
        # ------------------------------------------------------------------
        t_p2m0 = time.perf_counter()
        owned_lf_levs = geom.leaf_levels[lf_lo:lf_hi]
        owned_lf_pos = geom.leaf_pos_in_level[lf_lo:lf_hi]
        for lev in range(geom.nlevels):
            idx = np.flatnonzero(owned_lf_levs == lev)
            if idx.size == 0:
                continue
            lo, _ = part.owned_range(lev, r)
            box_loc = owned_lf_pos[idx] - lo
            mp_by_lev[lev][box_loc] = self._ops.apply_p2m(w_loc[idx], lev)
        t_p2m = time.perf_counter() - t_p2m0

        # ------------------------------------------------------------------
        # Stage 2: Upward M2M (bottom-up max_level -> 2)
        # ------------------------------------------------------------------
        t_m2m0 = time.perf_counter()
        bytes_sent = 0
        bytes_recv = 0
        # No List-2 interactions exist at levels 0 and 1, so upward M2M only
        # needs to reach level 2 (or level 1 if adaptive leaves sit at level 1).
        min_up_lev = 2
        for c_lev in range(geom.max_level, min_up_lev, -1):
            bs, br = self._upward_m2m_level(
                adapter,
                c_lev,
                mp_by_lev[c_lev],
                mp_by_lev[c_lev - 1],
                tag_base,
            )
            bytes_sent += bs
            bytes_recv += br
        t_m2m = time.perf_counter() - t_m2m0

        # ------------------------------------------------------------------
        # Stage 3: Overlapped Per-Level List-2 M2L (levels 2 .. max_level)
        # ------------------------------------------------------------------
        t_pack = 0.0
        t_post = 0.0
        t_int_comp = 0.0
        t_wait = 0.0
        t_unpack = 0.0
        t_bnd_comp = 0.0
        m2l_bytes_sent = 0
        m2l_bytes_recv = 0
        n_collar_boxes = 0
        n_int_pairs = 0
        n_bnd_pairs = 0

        for lev in range(2, geom.nlevels):
            lp = self.plan.level_plans[lev]
            sched = lp.collar_schedule
            mp_own = mp_by_lev[lev]
            loc_own = loc_by_lev[lev]
            n_collar_boxes += lp.n_collar
            n_int_pairs += lp.n_interior_pairs
            n_bnd_pairs += lp.n_boundary_pairs

            # 3a. Pack remote send slabs and allocate recv buffers
            t0 = time.perf_counter()
            send_map: dict[int, np.ndarray] = {}
            recv_map: dict[int, np.ndarray] = {}
            tag_send: dict[int, int] = {}
            tag_recv: dict[int, int] = {}
            for peer in sched.send_peers:
                sbuf = np.ascontiguousarray(
                    mp_own[sched.send_local_indices[peer]]
                )
                send_map[peer] = sbuf
                tag_send[peer] = tag_base + sched.tags_send[peer]
                m2l_bytes_sent += int(sbuf.nbytes)
            for peer in sched.recv_peers:
                rbuf = np.empty(
                    (sched.recv_counts[peer], self.n_modes), dtype=self.dtype
                )
                recv_map[peer] = rbuf
                tag_recv[peer] = tag_base + sched.tags_recv[peer]
                m2l_bytes_recv += int(rbuf.nbytes)
            t_pack += time.perf_counter() - t0

            # 3b. Post non-blocking Irecv + Isend
            t0 = time.perf_counter()
            reqs = adapter.neighbor_alltoallv(
                send_map,
                recv_map,
                tag_map_send=tag_send,
                tag_map_recv=tag_recv,
            )
            t_post += time.perf_counter() - t0

            # 3c. Overlap interior M2L (owned -> owned) while messages fly!
            if overlap and lp.n_interior_pairs > 0:
                t0 = time.perf_counter()
                self._ops.apply_m2l_cones(
                    mp_own, lp.interior_cone_csrs, loc_own, lev
                )
                t_int_comp += time.perf_counter() - t0

            # 3d. Wait for all List-2 collar transfers
            t0 = time.perf_counter()
            adapter.waitall(reqs)
            t_wait += time.perf_counter() - t0

            # 3e. Unpack received remote collar multipoles
            t0 = time.perf_counter()
            mp_collar = np.empty((lp.n_collar, self.n_modes), dtype=self.dtype)
            for peer in sched.recv_peers:
                mp_collar[sched.recv_ghost_slots[peer]] = recv_map[peer]
            t_unpack += time.perf_counter() - t0

            # 3f. Compute boundary M2L (collar -> owned) [and interior if !overlap]
            t0 = time.perf_counter()
            if not overlap and lp.n_interior_pairs > 0:
                self._ops.apply_m2l_cones(
                    mp_own, lp.interior_cone_csrs, loc_own, lev
                )
            if lp.n_boundary_pairs > 0:
                self._ops.apply_m2l_cones(
                    mp_collar, lp.boundary_cone_csrs, loc_own, lev
                )
            t_bnd_comp += time.perf_counter() - t0

        bytes_sent += m2l_bytes_sent
        bytes_recv += m2l_bytes_recv

        # ------------------------------------------------------------------
        # Stage 4: Downward L2L (top-down 2 -> max_level)
        # ------------------------------------------------------------------
        t_l2l0 = time.perf_counter()
        for c_lev in range(min_up_lev + 1, geom.nlevels):
            bs, br = self._downward_l2l_level(
                adapter,
                c_lev,
                loc_by_lev[c_lev - 1],
                loc_by_lev[c_lev],
                tag_base,
            )
            bytes_sent += bs
            bytes_recv += br
        t_l2l = time.perf_counter() - t_l2l0

        # ------------------------------------------------------------------
        # Stage 5: Downward L2P on owned leaves
        # ------------------------------------------------------------------
        t_l2p0 = time.perf_counter()
        pot_loc = np.zeros((n_own_leaves, n_q), dtype=self.dtype)
        for lev in range(geom.nlevels):
            idx = np.flatnonzero(owned_lf_levs == lev)
            if idx.size == 0:
                continue
            lo, _ = part.owned_range(lev, r)
            box_loc = owned_lf_pos[idx] - lo
            pot_loc[idx] = self._ops.apply_l2p(loc_by_lev[lev][box_loc], lev)
        t_l2p = time.perf_counter() - t_l2p0

        t_total = time.perf_counter() - t_total0
        used_loopty = bool(
            getattr(adapter, "uses_loopty_mpi", False)
            or isinstance(adapter, _LooptyCommBridge)
        )
        overlap_ratio = (
            _compute_overlap_ratio(
                t_int_comp, t_wait, m2l_bytes_sent, m2l_bytes_recv
            )
            if overlap
            else 0.0
        )

        n_l1_collar = (
            int(self.plan.list1_plan.collar_global_leaves.size)
            if self.plan.list1_plan is not None
            else 0
        )
        stats = DistributedFMMStats(
            rank=r,
            comm_size=part.comm_size,
            engine_kind=self.engine_kind,
            kernel_type=self.kernel_type,
            overlap_enabled=bool(overlap),
            used_loopty_mpi=used_loopty,
            n_owned_leaves=n_own_leaves,
            n_owned_boxes=n_owned_boxes,
            n_list2_collar_boxes=n_collar_boxes,
            n_list1_collar_leaves=n_l1_collar,
            n_interior_m2l_pairs=n_int_pairs,
            n_boundary_m2l_pairs=n_bnd_pairs,
            t_p2m=t_p2m,
            t_m2m=t_m2m,
            t_m2l_pack=t_pack,
            t_m2l_comm_post=t_post,
            t_m2l_interior=t_int_comp,
            t_m2l_wait=t_wait,
            t_m2l_unpack=t_unpack,
            t_m2l_boundary=t_bnd_comp,
            t_l2l=t_l2l,
            t_l2p=t_l2p,
            t_total=t_total,
            bytes_sent=bytes_sent,
            bytes_recv=bytes_recv,
            overlap_ratio=overlap_ratio,
        )
        return DistributedFMMResult(local_potentials=pot_loc, stats=stats)


# }}}
