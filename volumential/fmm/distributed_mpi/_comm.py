# SPDX-License-Identifier: MIT
"""MPI capability detection, communicator adapters, and constants."""

from __future__ import annotations

import abc
import importlib.util
import threading
import time
from collections import deque
from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from functools import lru_cache
from typing import (
    Any,
    Literal,
)

import numpy as np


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
