# SPDX-License-Identifier: MIT
"""Shared Loopty Schedule/StageBundle compilation, CSR, and array dispatch."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import PrecisionBudget, Rows, Schedule, StageBundle
from loopty.runtime import num_threads as _loopty_num_threads

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


DEFAULT_EXTRA_CFLAGS: tuple[str, ...] = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)

DUMMY_F64: np.ndarray = np.zeros(1, dtype=np.float64)
DUMMY_C128: np.ndarray = np.zeros(1, dtype=np.complex128)
DUMMY_I32: np.ndarray = np.zeros(1, dtype=np.int32)
DUMMY_I64: np.ndarray = np.zeros(1, dtype=np.int64)


@contextlib.contextmanager
def thread_scope(n_threads: int) -> Iterator[None]:
    """Temporarily set Loopty OpenMP thread count when ``n_threads > 0``."""
    if int(n_threads) > 0:
        with _loopty_num_threads(int(n_threads)):
            yield
    else:
        yield


def as_f64(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``float64`` array."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def as_c128(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``complex128`` array."""
    return np.ascontiguousarray(arr, dtype=np.complex128)


def as_rc(arr: Any, is_complex: bool) -> np.ndarray:
    """Return a C-contiguous ``complex128`` or ``float64`` array."""
    return as_c128(arr) if is_complex else as_f64(arr)


def as_i32(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``int32`` array."""
    return np.ascontiguousarray(arr, dtype=np.int32)


def as_i64(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``int64`` array."""
    return np.ascontiguousarray(arr, dtype=np.int64)


def rc_pair(
    name: str, re_val: Any, im_val: Any, is_cplx: bool
) -> dict[str, Any]:
    """Return ``{name: re_val}`` or ``{name_re, name_im}`` for split-complex."""
    return (
        {f"{name}_re": re_val, f"{name}_im": im_val}
        if is_cplx
        else {name: re_val}
    )


def split_f64(
    arr: np.ndarray, is_cplx: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Split *arr* into contiguous ``(real, imag)`` float64 arrays."""
    if is_cplx:
        return as_f64(np.real(arr)), as_f64(np.imag(arr))
    return as_f64(arr), np.empty(0, dtype=np.float64)


def make_rows(offsets: np.ndarray, values: np.ndarray) -> Rows:
    """Wrap contiguous CSR ``(offsets, values)`` into an immutable ``Rows``."""
    offs = np.array(offsets, dtype=np.int64, copy=True, order="C")
    offs.setflags(write=False)
    val_arr = np.asarray(values)
    if val_arr.dtype.kind in ("i", "u"):
        vals = np.array(val_arr, copy=True, order="C")
        vals.setflags(write=False)
    else:
        vals = np.ascontiguousarray(val_arr)
    return Rows(vals, offsets=offs)


def pack_csr(
    lists: Sequence[Sequence[int] | np.ndarray],
    *,
    dtype: Any = np.int32,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack per-row index sequences into contiguous ``(row_ptr, indices)``."""
    lengths = np.array([len(row) for row in lists], dtype=dtype)
    row_ptr = np.empty(len(lists) + 1, dtype=dtype)
    row_ptr[0] = 0
    np.cumsum(lengths, out=row_ptr[1:])
    idx = (
        np.concatenate([np.asarray(row, dtype=dtype) for row in lists if len(row)])
        if int(row_ptr[-1]) > 0
        else np.empty(0, dtype=dtype)
    )
    return row_ptr, idx


def compile_stage_bundle(
    stages: dict[str, Any],
    *,
    name: str,
    extra_flags: tuple[str, ...] = DEFAULT_EXTRA_CFLAGS,
    use_from_stages: bool = False,
    compose_inner_contracts: bool = False,
    precision_budget: PrecisionBudget | None = None,
    target_tol: float | None = None,
) -> tuple[Any | None, bool]:
    """Compile a Loopty ``StageBundle`` with graceful OpenMP/native fallback."""
    for omp, nat in ((True, True), (False, True), (False, False)):
        try:
            kw: dict[str, Any] = {
                "name": name, "openmp": omp, "opt_level": 3, "native": nat,
                "extra_flags": extra_flags, "cache": True,
            }
            if compose_inner_contracts:
                kw["compose_inner_contracts"] = True
            if precision_budget is not None:
                kw["precision_budget"] = precision_budget
            if target_tol is not None:
                kw["target_tol"] = float(target_tol)
            bundle = (
                StageBundle.from_stages(stages, **kw)
                if use_from_stages
                else StageBundle(stages, **kw)
            )
            return bundle.compile(), omp
        except Exception:
            continue
    return None, False


def make_cached_registry(
    kernels: dict[str, Any],
    complex_eligible: frozenset[str],
    outer_loop: dict[str, str],
    complex_dtype_param: str,
    yukawa_kinds: frozenset[str],
    label: str,
) -> tuple[Any, Any, Any]:
    """Build ``(specialize_fn, schedule_fn, native_c_fn)`` for a registry."""

    def _spec(kind: str, dtype_str: str, *, is_yukawa: bool = False) -> Any:
        """Specialize one symbolic ``@kernel`` for dtype and flags."""
        if kind not in kernels:
            raise ValueError(f"Unknown {label} kernel kind: {kind!r}")
        kern, dt = kernels[kind], np.dtype(dtype_str)
        if kind in complex_eligible:
            return kern.specialize(**{complex_dtype_param: dt})
        if kind in yukawa_kinds:
            return kern.specialize(T_r=dt, is_yukawa=bool(is_yukawa))
        return kern.specialize(T_r=dt)

    def _eff_dt(kind: str, dtype_str: str) -> str:
        """Normalize complex dtype strings for real-only kernels."""
        return (
            "<f8"
            if kind not in complex_eligible and np.dtype(dtype_str).kind == "c"
            else dtype_str
        )

    def _apply_c(
        sched: Schedule, kind: str, dtype_str: str, *, parallel: bool
    ) -> Schedule:
        """Apply split-complex, outer OpenMP parallel, and host ISA."""
        if kind in complex_eligible and np.dtype(dtype_str).kind == "c":
            sched = sched.split_complex()
        if parallel:
            sched = sched.parallel(sched.loop(outer_loop[kind]))
        return sched.with_host_isa()

    @lru_cache(maxsize=128)
    def _sched(
        kind: str,
        dtype_str: str = "<f8",
        *,
        target: str = "c",
        parallel: bool = True,
        is_yukawa: bool = False,
    ) -> Schedule:
        """Build a checked multi-target :class:`~loopty.Schedule`."""
        edt = _eff_dt(kind, dtype_str)
        s = Schedule(_spec(kind, edt, is_yukawa=is_yukawa), target=target)
        if target == "c":
            return _apply_c(s, kind, edt, parallel=parallel)
        if kind in complex_eligible and np.dtype(edt).kind == "c":
            s = s.split_complex()
        return (
            s.on_groups(s.loop(outer_loop[kind]), axis=0)
            if target == "opencl"
            else s
        )

    @lru_cache(maxsize=128)
    def _native(
        kind: str,
        dtype_str: str = "<f8",
        *,
        parallel: bool = True,
        is_yukawa: bool = False,
    ) -> NativeCKernel:
        """Compile and cache one Native-C Loopty kernel."""
        edt = _eff_dt(kind, dtype_str)
        return compile_native_c_kernel(
            _spec(kind, edt, is_yukawa=is_yukawa),
            lambda s: _apply_c(s, kind, edt, parallel=parallel),
        ).auto_checking_once()

    return _spec, _sched, _native
