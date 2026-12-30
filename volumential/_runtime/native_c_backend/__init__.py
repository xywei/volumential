# SPDX-License-Identifier: MIT
"""Loopty Native-C CPU execution backend (``backend="loopty-c"``).

Thin Layer-0 adapter delegating compilation, persistent disk caching,
shared ``CallPlan`` validation, ``BoundNativeCKernel`` dispatch, and
whole-stage ``LIRTarget`` / multi-stage ``@kernel`` lowering directly to
:mod:`loopty` ``>= 0.19.0``.

This module sits strictly at Layer 0 (:mod:`volumential._runtime`) and
contains zero FMM, DMK, or near-field table logic.
"""

from __future__ import annotations

import contextlib as contextlib
import os as os
import tempfile as tempfile
import threading as threading
from collections.abc import (
    Callable as Callable,
    Iterable as Iterable,
    Iterator as Iterator,
    Sequence as Sequence,
)
from functools import lru_cache as lru_cache, partial as partial
from pathlib import Path as Path
from types import MethodType as MethodType
from typing import Any as Any, Literal as Literal
from weakref import WeakSet as WeakSet, ref as ref

import numpy as np
from loopty import (
    Arr as Arr,
    DType as DType,
    Fin as Fin,
    Rows as Rows,
    Schedule as Schedule,
    dims as dims,
    kernel as kernel,
    reduce_sum as reduce_sum,
)
from loopty.backends import (
    disk_cache as _loopty_disk_cache,  # noqa: F401
    native_c as _loopty_nc,  # noqa: F401
)
from loopty.backends.native_c import (
    CompilerCapabilities,
    HostScratchPool,
    NativeCUnavailableError,
)

from volumential._runtime.native_c_backend._bound_calls import (
    _NUMBERS as _NUMBERS,
    DIRECT_CALLS as _DIRECT_CALLS,
    BoundCalls,
    DirectCalls,
    _bind_fixed as _bind_fixed,
    _layout as _layout,
    _read_only as _read_only,
    _Recording as _Recording,
    _root as _root,
    _same_arguments as _same_arguments,
    _snapshot as _snapshot,
    _view as _view,
    keep_pool,
    packed,
    temporary_for,
)
from volumential._runtime.native_c_backend._compiler import (
    _CACHE_LOCK as _CACHE_LOCK,
    _CC_ENV_VARS as _CC_ENV_VARS,
    _COMPILED_BY_KEY as _COMPILED_BY_KEY,
    _ENV_LOCK as _ENV_LOCK,
    _KEEPING as _KEEPING,
    _NO_CC_MSG as _NO_CC_MSG,
    _SCHEDULE_KERNEL_CACHE as _SCHEDULE_KERNEL_CACHE,
    _STAGE_SCRATCH_MAX_BYTES as _STAGE_SCRATCH_MAX_BYTES_DEFAULT,
    _STAGE_SCRATCH_POOLS as _STAGE_SCRATCH_POOLS,
    _STAGE_SCRATCH_TLS as _STAGE_SCRATCH_TLS,
    VALID_CPU_BACKENDS as _VALID_CPU_BACKENDS,
    CPUBackend as _CPUBackend,
    NativeCBackendKind as _NativeCBackendKind,
    NativeCKernel,
    _cached_kernel as _cached_kernel,
    _stage_scratch_pool as _stage_scratch_pool,
    _with_volumential_cache_dir as _with_volumential_cache_dir,
    _wrap_native_c_kernel as _wrap_native_c_kernel,
    cached_native_c_kernel,
    clear_native_c_cache,
    compile_native_c_kernel,
    compile_native_c_schedule,
    compile_native_c_stage,
    find_c_compiler,
    native_c_available,
    native_c_cache_dir,
    normalize_cpu_backend,
    probe_c_compiler,
)
from volumential._runtime.native_c_backend._contraction import (
    _b_tc as _b_tc,
    _contract_axis_native_c_kernel as _contract_axis_native_c_kernel,
    _m0_tc as _m0_tc,
    _m1_tc as _m1_tc,
    _m2_tc as _m2_tc,
    _n0_tc as _n0_tc,
    _n1_tc as _n1_tc,
    _n2_tc as _n2_tc,
    _parallelize_batch_loops as _parallelize_batch_loops,
    _prepare_out as _prepare_out,
    _T_tc as _T_tc,
    _tc2_ax0 as _tc2_ax0,
    _tc2_ax1 as _tc2_ax1,
    _tc3_ax0 as _tc3_ax0,
    _tc3_ax1 as _tc3_ax1,
    _tc3_ax2 as _tc3_ax2,
    _tensor_contract_2d_stage_native_c_kernel,  # noqa: F401
    _tensor_contract_2d_stage_schedule as _tensor_contract_2d_stage_schedule,
    _tensor_contract_3d_stage_native_c_kernel,  # noqa: F401
    _tensor_contract_3d_stage_schedule as _tensor_contract_3d_stage_schedule,
    contract_axis_native_c,
    contract_axis_native_c_schedule,
    tensor_contract_2d_stage_kernel,
    tensor_contract_3d_stage_kernel,
    tensor_contract_nd_native_c,
)
from volumential._runtime.native_c_backend._ops import (
    _PARALLEL_ZERO_BYTES as _PARALLEL_ZERO_BYTES,
    _copy_2d_contiguous_native_c_kernel as _copy_2d_contiguous_native_c_kernel,
    _gather_boxes_native_c_kernel as _gather_boxes_native_c_kernel,
    _gather_channels_1d_native_c_kernel as _gather_channels_1d_native_c_kernel,
    _gather_leaf_particles_native_c_kernel,  # noqa: F401
    _gather_unpack_fp16_boxes_native_c_kernel,  # noqa: F401
    _n_ch_g as _n_ch_g,
    _n_out_g as _n_out_g,
    _n_src_g as _n_src_g,
    _n_zero as _n_zero,
    _per_box_quantize_fp16_native_c_kernel,  # noqa: F401
    _per_box_unpack_fp16_native_c_kernel,  # noqa: F401
    _row_max_abs as _row_max_abs,
    _scatter_add_leaf_particles_native_c_kernel,  # noqa: F401
    _scatter_boxes_native_c_kernel as _scatter_boxes_native_c_kernel,
    _T_gather as _T_gather,
    _transpose_2d_native_c_kernel as _transpose_2d_native_c_kernel,
    _whole_u64 as _whole_u64,
    _zero_u64_native_c_kernel as _zero_u64_native_c_kernel,
    copy_2d_contiguous_native_c,
    gather_boxes_native_c,
    gather_channels_1d_kernel,
    gather_channels_1d_native_c,
    gather_leaf_particles_native_c,
    gather_unpack_fp16_boxes_native_c,
    per_box_rescale_native_c,
    per_box_unscale_native_c,
    scatter_add_leaf_particles_native_c,
    scatter_boxes_native_c,
    transpose_2d_native_c,
    zero_array_native_c,
    zero_u64_kernel,
)
from volumential._runtime.tensor_ops import (
    _choose_multistage_contract_order as _choose_multistage_contract_order,
    _is_complex_dtype as _is_complex_dtype,
    contract_axis_kernel as contract_axis_kernel,
    copy_2d_contiguous_kernel as copy_2d_contiguous_kernel,
    gather_boxes_kernel as gather_boxes_kernel,
    gather_leaf_particles_kernel as gather_leaf_particles_kernel,
    gather_leaf_particles_weighted_kernel as gather_leaf_particles_weighted_kernel,
    gather_unpack_fp16_boxes_kernel as gather_unpack_fp16_boxes_kernel,
    per_box_quantize_fp16_kernel as per_box_quantize_fp16_kernel,
    per_box_unpack_fp16_kernel as per_box_unpack_fp16_kernel,
    scatter_add_leaf_particles_kernel as scatter_add_leaf_particles_kernel,
    scatter_boxes_kernel as scatter_boxes_kernel,
    transpose_2d_kernel as transpose_2d_kernel,
)


#: Valid CPU execution backends supported by Volumential solvers.
VALID_CPU_BACKENDS: frozenset[str] = _VALID_CPU_BACKENDS

#: Supported CPU execution backend selector literal.
CPUBackend = _CPUBackend

#: Supported Native-C lowering backend selector literal.
NativeCBackendKind = _NativeCBackendKind

#: Cap per-call heap scratch for whole-stage 2D/3D contractions before chunking.
_STAGE_SCRATCH_MAX_BYTES: int = _STAGE_SCRATCH_MAX_BYTES_DEFAULT

#: Default unrecorded stage-driver call dispatcher.
DIRECT_CALLS: DirectCalls = _DIRECT_CALLS


class SolverCalls:
    """Per-solver pool of persistent host buffers and bound Native-C calls."""

    #: Solves after which a call that was not used is dropped.
    KEEP_SOLVES = 4

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._lock = threading.RLock()
        self._thread: int | None = None
        self._n_solve = 0
        self.scratch = HostScratchPool()
        self._pools: WeakSet[HostScratchPool] = WeakSet([self.scratch])
        self._adopted: list[ref[np.ndarray]] = []
        self._stages: dict[Any, BoundCalls] = {}
        self._calls: dict[Any, list[Any]] = {}

    def __reduce__(self) -> Any:
        return (partial(SolverCalls, enabled=self.enabled), ())

    def new_pool(self) -> HostScratchPool:
        """Return a scratch pool whose buffers stay bound across solves."""
        pool = HostScratchPool()
        self._pools.add(pool)
        return pool

    def adopt(self, arrays: Iterable[np.ndarray]) -> None:
        """Register externally owned persistent arrays with this solver."""
        self._adopted += [ref(_root(arr)) for arr in arrays]

    @property
    def active(self) -> bool:
        """Whether this thread is currently inside :meth:`solving`."""
        return self._thread == threading.get_ident()

    @contextlib.contextmanager
    def solving(self, keep: bool = True) -> Iterator[None]:
        """Keep persistent buffers and bound calls for the duration of a solve."""
        if not self.enabled:
            yield
            return
        with self._lock:
            if not keep:
                yield
                return
            outer = self._thread, getattr(_KEEPING, "calls", None)
            # Nested try/finally guarantees state restoration even if an
            # interrupt lands directly on the inner finally line.
            try:
                try:
                    self._thread = threading.get_ident()
                    _KEEPING.calls = self
                    self._n_solve += outer[0] is None
                    yield
                finally:
                    self._thread, _KEEPING.calls = outer
            finally:
                self._thread, _KEEPING.calls = outer
            if outer[0] is None:
                self._drop_unused()

    def _drop_unused(self) -> None:
        oldest = self._n_solve - self.KEEP_SOLVES
        for key in [k for k, c in self._calls.items() if c[2] < oldest]:
            del self._calls[key]

    def clear(self) -> None:
        """Drop all cached arrays, stage recordings, and bound calls."""
        with self._lock:
            for pool in self._pools:
                pool.clear()
            self._stages.clear()
            self._calls.clear()

    def empty(self, name: str, shape: Sequence[int], dtype: Any) -> np.ndarray:
        """Return persistent uninitialized workspace array *name*."""
        if not self.active:
            return np.empty(shape, dtype=dtype)
        return self.scratch.get(f"kept {name}", tuple(shape), dtype)

    def zeros(self, name: str, shape: Sequence[int], dtype: Any) -> np.ndarray:
        """Return persistent zero-filled workspace array *name*."""
        if not self.active:
            return np.zeros(shape, dtype=dtype)
        return zero_array_native_c(self.empty(name, shape, dtype))

    def hold(self, name: str, arr: Any, dtype: Any = None) -> np.ndarray:
        """Return *arr* in a persistent C-contiguous array of type *dtype*."""
        dt = arr.dtype if dtype is None else np.dtype(dtype)
        if not self.active:
            return np.ascontiguousarray(arr, dtype=dt)
        if arr.dtype == dt and arr.flags.c_contiguous and self._owns(arr):
            return arr
        out = self.empty(name, arr.shape, dt)
        np.copyto(out, arr, casting="same_kind")
        return out

    def release(self, result: Any) -> Any:
        """Return *result*, copying if backed by solver-owned scratch memory."""
        if not isinstance(result, np.ndarray):
            return result
        if result.dtype != object:
            return result.copy() if self._owns(result) else result
        out = result.copy()
        for i in np.ndindex(out.shape):
            out[i] = self.release(out[i])
        return out

    def _owns(self, arr: Any) -> bool:
        root = _root(arr)
        return any(
            root is _root(buf)
            for pool in self._pools
            for buf in pool._bufs.values()
        ) or any(root is own() for own in self._adopted)

    def run(
        self, stage: Any, driver: Callable[..., None], *args: Any, **kwargs: Any
    ) -> None:
        """Run *driver* for *stage*, replaying recorded :class:`BoundCalls`."""
        if not self.active:
            driver(*args, **kwargs)
            return
        bound = self._stages.get(stage)
        if bound is None:
            bound = self._stages[stage] = BoundCalls()
        bound.run(driver, *args, **kwargs)

    def _call(self, kern: NativeCKernel, kwargs: dict[str, Any]) -> None:
        record: _Recording | None = getattr(_KEEPING, "record", None)
        if record is not None and not record.in_step:
            record.do_not_keep()
        key = self._key(kern, kwargs)
        if key is None:
            kern.call_once(**kwargs)
            return
        kept = self._calls.get(key)
        if kept is None:
            if not all(self._owns(kwargs[n]) for n in kern.written & kwargs.keys()):
                kern.call_once(**kwargs)
                return
            try:
                bound = _bind_fixed(kern, kwargs)
            except (TypeError, ValueError):
                kern.call_once(**kwargs)
                return
            kept = self._calls[key] = [bound, tuple(kwargs.values()), 0]
        kept[2] = self._n_solve
        kept[0]()

    @staticmethod
    def _key(kern: NativeCKernel, kwargs: dict[str, Any]) -> Any:
        parts = [_layout(val) for val in kwargs.values()]
        return (
            None if any(part is None for part in parts) else (kern, *kwargs, *parts)
        )


__all__ = [
    "DIRECT_CALLS",
    "VALID_CPU_BACKENDS",
    "BoundCalls",
    "CPUBackend",
    "CompilerCapabilities",
    "DirectCalls",
    "HostScratchPool",
    "NativeCBackendKind",
    "NativeCKernel",
    "NativeCUnavailableError",
    "SolverCalls",
    "cached_native_c_kernel",
    "clear_native_c_cache",
    "compile_native_c_kernel",
    "compile_native_c_schedule",
    "compile_native_c_stage",
    "contract_axis_native_c",
    "contract_axis_native_c_schedule",
    "copy_2d_contiguous_native_c",
    "find_c_compiler",
    "gather_boxes_native_c",
    "gather_channels_1d_kernel",
    "gather_channels_1d_native_c",
    "gather_leaf_particles_native_c",
    "gather_unpack_fp16_boxes_native_c",
    "keep_pool",
    "native_c_available",
    "native_c_cache_dir",
    "normalize_cpu_backend",
    "packed",
    "per_box_rescale_native_c",
    "per_box_unscale_native_c",
    "probe_c_compiler",
    "scatter_add_leaf_particles_native_c",
    "scatter_boxes_native_c",
    "temporary_for",
    "tensor_contract_2d_stage_kernel",
    "tensor_contract_3d_stage_kernel",
    "tensor_contract_nd_native_c",
    "transpose_2d_native_c",
    "zero_array_native_c",
    "zero_u64_kernel",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
