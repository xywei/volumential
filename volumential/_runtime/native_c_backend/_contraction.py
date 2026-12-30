# SPDX-License-Identifier: MIT
"""Layer-0 Native-C separable tensor contraction kernels and host drivers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Arr, DType, Fin, Schedule, dims, kernel, reduce_sum

from volumential._runtime.native_c_backend._compiler import (
    _EXTRA_CACHE_CLEARERS,
    _STAGE_SCRATCH_MAX_BYTES,
    NativeCBackendKind,
    NativeCKernel,
    _cached_kernel,
    _pkg,
    _stage_scratch_pool,
    compile_native_c_kernel,
    compile_native_c_stage,
)
from volumential._runtime.tensor_ops import (
    _choose_multistage_contract_order,
    _is_complex_dtype,
    contract_axis_kernel,
)


def _prepare_out(
    out: np.ndarray | None,
    expected_shape: tuple[int, ...],
    dtype: Any,
    *,
    accumulate: bool = False,
    check_dtype: bool = True,
) -> np.ndarray:
    """Validate an explicit C-contiguous *out* buffer or allocate a new one."""
    dt = np.dtype(dtype)
    if out is None:
        if accumulate:
            raise ValueError("accumulate=True requires an explicit out array")
        return np.empty(expected_shape, dtype=dt)
    if out.shape != expected_shape:
        raise ValueError(f"out shape {out.shape} != expected {expected_shape}")
    if not out.flags.c_contiguous or (check_dtype and out.dtype != dt):
        msg = (
            f"out must be C-contiguous {dt}, got dtype={out.dtype}"
            if check_dtype
            else "out must be C-contiguous"
        )
        raise ValueError(msg)
    return out


# Whole-stage separable 2D & 3D tensor contraction multi-stage @kernels
_b_tc, _n0_tc, _n1_tc, _n2_tc, _m0_tc, _m1_tc, _m2_tc = dims(
    "b_tc n0_tc n1_tc n2_tc m0_tc m1_tc m2_tc"
)
_T_tc = DType("T_tc")


@kernel
def _tc2_ax0(
    x: Arr[Fin[_b_tc], Fin[_n0_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_m0_tc], Fin[_n0_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Contract axis 0 of a 2D batched tensor."""
    for bi in out.dom:
        for o in out.dom[0]:
            for j in out.dom[0, 0]:
                out[bi, o, j] = reduce_sum(mat[o, p] * x[bi, p, j] for p in x.dom[0])


@kernel
def _tc2_ax1(
    x: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_m1_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Contract axis 1 of a 2D batched tensor."""
    for bi in out.dom:
        for i in out.dom[0]:
            for o in out.dom[0, 0]:
                out[bi, i, o] = reduce_sum(
                    mat[o, p] * x[bi, i, p] for p in x.dom[0, 0]
                )


@kernel
def tensor_contract_2d_stage_kernel(
    x: Arr[Fin[_b_tc], Fin[_n0_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat0: Arr[Fin[_m0_tc], Fin[_n0_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat1: Arr[Fin[_m1_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Two-stage compiled 2D separable tensor contraction with arena buffer."""
    t1: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], _T_tc]  # pyright: ignore[reportInvalidTypeForm]
    _tc2_ax0(x, mat0, t1)  # noqa: F821  # pyright: ignore[reportUnboundVariable]
    _tc2_ax1(t1, mat1, out)  # noqa: F821  # pyright: ignore[reportUnboundVariable]


@kernel
def _tc3_ax0(
    x: Arr[Fin[_b_tc], Fin[_n0_tc], Fin[_n1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_m0_tc], Fin[_n0_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Contract axis 0 of a 3D batched tensor."""
    for bi in out.dom:
        for o in out.dom[0]:
            for j in out.dom[0, 0]:
                for k in out.dom[0, 0, 0]:
                    out[bi, o, j, k] = reduce_sum(
                        mat[o, p] * x[bi, p, j, k] for p in x.dom[0]
                    )


@kernel
def _tc3_ax1(
    x: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_m1_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Contract axis 1 of a 3D batched tensor."""
    for bi in out.dom:
        for i in out.dom[0]:
            for o in out.dom[0, 0]:
                for k in out.dom[0, 0, 0]:
                    out[bi, i, o, k] = reduce_sum(
                        mat[o, p] * x[bi, i, p, k] for p in x.dom[0, 0]
                    )


@kernel
def _tc3_ax2(
    x: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_m2_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], Fin[_m2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Contract axis 2 of a 3D batched tensor."""
    for bi in out.dom:
        for i in out.dom[0]:
            for j in out.dom[0, 0]:
                for o in out.dom[0, 0, 0]:
                    out[bi, i, j, o] = reduce_sum(
                        mat[o, p] * x[bi, i, j, p] for p in x.dom[0, 0, 0]
                    )


@kernel
def tensor_contract_3d_stage_kernel(
    x: Arr[Fin[_b_tc], Fin[_n0_tc], Fin[_n1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat0: Arr[Fin[_m0_tc], Fin[_n0_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat1: Arr[Fin[_m1_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat2: Arr[Fin[_m2_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], Fin[_m2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Three-stage compiled 3D separable tensor contraction with arena buffers."""
    t1: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], Fin[_n2_tc], _T_tc]  # pyright: ignore[reportInvalidTypeForm]
    t2: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], Fin[_n2_tc], _T_tc]  # pyright: ignore[reportInvalidTypeForm]
    _tc3_ax0(x, mat0, t1)  # noqa: F821  # pyright: ignore[reportUnboundVariable]
    _tc3_ax1(t1, mat1, t2)  # noqa: F821  # pyright: ignore[reportUnboundVariable]
    _tc3_ax2(t2, mat2, out)  # noqa: F821  # pyright: ignore[reportUnboundVariable]


def _parallelize_batch_loops(sched: Schedule, names: tuple[str, ...]) -> Schedule:
    """Apply OpenMP parallelism to every stage outer loop matching *names*."""
    for lname in sched.loop_names():
        if lname in names or any(lname.startswith(f"{n}_") for n in names):
            sched = sched.parallel(sched.loop(lname))
    return sched.with_host_isa()


def _tensor_contract_2d_stage_schedule(
    kern: Any, backend: NativeCBackendKind
) -> Schedule:
    """Build a Native-C schedule for :func:`tensor_contract_2d_stage_kernel`."""
    sched = Schedule(kern, target="c")
    if backend == "loopy":
        sched = sched.expand_reduction(kern.t1)
        sched = sched.fuse(sched.loop("bi"), sched.loop("bi_0"))
        return (
            sched.parallel(sched.loop("bi")).simd(sched.loop("j")).with_host_isa()
        )
    return _parallelize_batch_loops(sched, ("bi",))


def _tensor_contract_3d_stage_schedule(
    kern: Any, backend: NativeCBackendKind
) -> Schedule:
    """Build a Native-C schedule for :func:`tensor_contract_3d_stage_kernel`."""
    sched = Schedule(kern, target="c")
    if backend == "loopy":
        sched = sched.expand_reduction(kern.t1).expand_reduction(kern.t2)
        sched = sched.fuse(sched.loop("bi"), sched.loop("bi_0"), sched.loop("bi_1"))
        return (
            sched.parallel(sched.loop("bi"))
            .simd(sched.loop("k"))
            .simd(sched.loop("k_0"))
            .with_host_isa()
        )
    return _parallelize_batch_loops(sched, ("bi",))


def _tensor_contract_2d_stage_native_c_kernel(
    dt_str: str, backend: NativeCBackendKind = "loopy"
) -> NativeCKernel:
    def _build() -> NativeCKernel:
        kern = tensor_contract_2d_stage_kernel.specialize(T_tc=np.dtype(dt_str))
        return compile_native_c_stage(
            _tensor_contract_2d_stage_schedule(kern, backend),
            backend=backend,
        )

    return _cached_kernel(("_tc2_stage", dt_str, backend), _build)


def _tensor_contract_3d_stage_native_c_kernel(
    dt_str: str, backend: NativeCBackendKind = "loopy"
) -> NativeCKernel:
    def _build() -> NativeCKernel:
        kern = tensor_contract_3d_stage_kernel.specialize(T_tc=np.dtype(dt_str))
        return compile_native_c_stage(
            _tensor_contract_3d_stage_schedule(kern, backend),
            backend=backend,
        )

    return _cached_kernel(("_tc3_stage", dt_str, backend), _build)


def contract_axis_native_c_schedule(
    x_dtype: np.dtype[Any],
    mat_dtype: np.dtype[Any],
    out_dtype: np.dtype[Any],
    *,
    take_real: bool = False,
    accumulate: bool = False,
    simd_inner: bool = True,
) -> Schedule:
    """Build a checked Native-C schedule for :func:`contract_axis_kernel`."""
    x_dt = np.dtype(x_dtype)
    mat_dt = np.dtype(mat_dtype)
    out_dt = np.dtype(out_dtype)
    k = contract_axis_kernel.specialize(
        T_x=x_dt,
        T_mat=mat_dt,
        T_out=out_dt,
        take_real=bool(take_real),
        accumulate=bool(accumulate),
    )
    use_simd = (
        bool(simd_inner)
        and not take_real
        and not _is_complex_dtype(x_dt)
        and not _is_complex_dtype(mat_dt)
        and not _is_complex_dtype(out_dt)
    )
    sched = Schedule(k, target="c")
    if not take_real:
        sched = sched.expand_reduction(k.out)
    sched = sched.parallel(k.out.b)
    if use_simd:
        sched = sched.simd(k.out.r)
    return sched.with_host_isa()


@lru_cache(maxsize=128)
def _contract_axis_native_c_kernel(
    x_dt_str: str,
    mat_dt_str: str,
    out_dt_str: str,
    take_real: bool,
    accumulate: bool,
    simd_inner: bool,
) -> NativeCKernel:
    x_dt, mat_dt, out_dt = (
        np.dtype(x_dt_str),
        np.dtype(mat_dt_str),
        np.dtype(out_dt_str),
    )
    k = contract_axis_kernel.specialize(
        T_x=x_dt,
        T_mat=mat_dt,
        T_out=out_dt,
        take_real=bool(take_real),
        accumulate=bool(accumulate),
    )
    use_simd = (
        bool(simd_inner)
        and not take_real
        and not _is_complex_dtype(x_dt)
        and not _is_complex_dtype(mat_dt)
        and not _is_complex_dtype(out_dt)
    )

    def _sched(s: Schedule) -> Schedule:
        if not take_real:
            s = s.expand_reduction(k.out)
        s = s.parallel(k.out.b)
        if use_simd:
            s = s.simd(k.out.r)
        return s.with_host_isa()

    return compile_native_c_kernel(k, _sched)


_EXTRA_CACHE_CLEARERS.append(_contract_axis_native_c_kernel.cache_clear)


def contract_axis_native_c(
    x: np.ndarray,
    mat: np.ndarray,
    *,
    out: np.ndarray | None = None,
    out_dtype: np.dtype[Any] | type | None = None,
    take_real: bool = False,
    accumulate: bool = False,
) -> np.ndarray:
    """Run 1D contraction ``out[b, o, r] (+)= sum_p mat[o, p] * x[b, p, r]``."""
    x_arr = np.ascontiguousarray(x)
    m_arr = np.ascontiguousarray(mat)
    if x_arr.ndim != 3:
        raise ValueError(
            f"x must be 3D (outer, n_in, inner), got shape {x_arr.shape}"
        )
    if m_arr.ndim != 2:
        raise ValueError(f"mat must be 2D (n_out, n_in), got shape {m_arr.shape}")
    outer_n, n_in_val, inner_n = x_arr.shape
    n_out_val, mat_in = m_arr.shape
    if mat_in != n_in_val:
        raise ValueError(
            f"contraction dimension mismatch: x has n_in={n_in_val}, "
            f"mat has {mat_in}"
        )
    if out is not None:
        eff_out_dt = np.dtype(out.dtype)
    elif out_dtype is not None:
        eff_out_dt = np.dtype(out_dtype)
    else:
        promoted = np.result_type(x_arr.dtype, m_arr.dtype)
        eff_out_dt = (
            np.real(np.empty(0, dtype=promoted)).dtype if take_real else promoted
        )
    out_arr = _prepare_out(
        out,
        (outer_n, n_out_val, inner_n),
        eff_out_dt,
        accumulate=accumulate,
        check_dtype=False,
    )
    if out_arr.size == 0:
        return out_arr
    eff_take_real = bool(
        take_real
        or (
            not _is_complex_dtype(eff_out_dt)
            and (_is_complex_dtype(x_arr.dtype) or _is_complex_dtype(m_arr.dtype))
        )
    )
    _contract_axis_native_c_kernel(
        x_arr.dtype.str,
        m_arr.dtype.str,
        eff_out_dt.str,
        eff_take_real,
        bool(accumulate),
        inner_n > 1,
    )(n_in=n_in_val, n_out=n_out_val, inner=inner_n, x=x_arr, mat=m_arr, out=out_arr)
    return out_arr


def tensor_contract_nd_native_c(
    x: np.ndarray,
    mats: Sequence[np.ndarray],
    *,
    out: np.ndarray | None = None,
    out_dtype: np.dtype[Any] | type | None = None,
    accumulate: bool = False,
    empty: Callable[[str, tuple[int, ...], Any], np.ndarray] | None = None,
) -> np.ndarray:
    """Apply separable nD tensor contraction along trailing axes in Native-C.

    For uniform real 2D/3D contractions without accumulation, dispatches the
    fused whole-stage :func:`tensor_contract_2d_stage_kernel` or
    :func:`tensor_contract_3d_stage_kernel` with heap-backed
    :class:`HostScratchPool` temporaries (avoiding C99 stack VLAs) and bounded
    batch chunking when intermediate scratch exceeds
    ``_STAGE_SCRATCH_MAX_BYTES``.
    """
    ndim = len(mats)
    if ndim < 1:
        raise ValueError("mats must contain at least one factor matrix")
    x_arr = np.ascontiguousarray(x)
    if x_arr.ndim < ndim:
        raise ValueError(f"x.ndim ({x_arr.ndim}) < len(mats) ({ndim})")
    lead_shape = x_arr.shape[:-ndim]
    in_axes = x_arr.shape[-ndim:]
    m_arrs = [np.ascontiguousarray(m) for m in mats]
    out_axes = tuple(int(m.shape[0]) for m in m_arrs)
    for ax, (m, ni) in enumerate(zip(m_arrs, in_axes, strict=True)):
        if m.ndim != 2 or int(m.shape[1]) != int(ni):
            raise ValueError(
                f"factor matrix {ax} shape {m.shape} "
                f"incompatible with input axis {ni}"
            )

    work_dt = np.result_type(x_arr.dtype, *(m.dtype for m in m_arrs))
    eff_out_dt = (
        np.dtype(out.dtype)
        if out is not None
        else (np.dtype(out_dtype) if out_dtype is not None else work_dt)
    )
    expected_shape = (*lead_shape, *out_axes)
    if out is not None:
        _prepare_out(out, expected_shape, eff_out_dt, check_dtype=False)

    lead_size = int(np.prod(lead_shape)) if lead_shape else 1
    if lead_size == 0 or any(o == 0 for o in out_axes):
        return out if out is not None else np.empty(expected_shape, dtype=eff_out_dt)

    order_str = _choose_multistage_contract_order(in_axes, out_axes)
    uniform_real = (
        not accumulate
        and ndim in (2, 3)
        and order_str == "fwd"
        and not _is_complex_dtype(eff_out_dt)
        and x_arr.dtype == eff_out_dt
        and all(m.dtype == eff_out_dt for m in m_arrs)
    )
    if uniform_real:
        out_arr = (
            out
            if out is not None
            else (
                np.empty(expected_shape, dtype=eff_out_dt)
                if empty is None
                else empty(f"axis {ndim - 1}", expected_shape, eff_out_dt)
            )
        )
        x_in = x_arr.reshape(lead_size, *in_axes)
        y_out = out_arr.reshape(lead_size, *out_axes)
        pool = _stage_scratch_pool()
        pkg = _pkg()
        max_scratch_bytes = int(
            getattr(pkg, "_STAGE_SCRATCH_MAX_BYTES", _STAGE_SCRATCH_MAX_BYTES)
            if pkg is not None
            else _STAGE_SCRATCH_MAX_BYTES
        )
        if ndim == 2:
            kern = _tensor_contract_2d_stage_native_c_kernel(eff_out_dt.str)
            box_elems = int(out_axes[0]) * int(in_axes[1])
            box_bytes = max(1, box_elems * eff_out_dt.itemsize)
            chunk_b = max(
                1, min(lead_size, max_scratch_bytes // box_bytes)
            )
            for start in range(0, lead_size, chunk_b):
                stop = min(lead_size, start + chunk_b)
                cb = stop - start
                t1 = pool.get(
                    "tc2_t1", (cb, out_axes[0], in_axes[1]), eff_out_dt
                )
                whole = start == 0 and stop == lead_size
                kern(
                    x=x_in if whole else x_in[start:stop],
                    mat0=m_arrs[0],
                    mat1=m_arrs[1],
                    out=y_out if whole else y_out[start:stop],
                    t1=t1,
                )
        else:
            kern = _tensor_contract_3d_stage_native_c_kernel(eff_out_dt.str)
            box_elems = (
                int(out_axes[0]) * int(in_axes[1]) * int(in_axes[2])
                + int(out_axes[0]) * int(out_axes[1]) * int(in_axes[2])
            )
            box_bytes = max(1, box_elems * eff_out_dt.itemsize)
            chunk_b = max(
                1, min(lead_size, max_scratch_bytes // box_bytes)
            )
            for start in range(0, lead_size, chunk_b):
                stop = min(lead_size, start + chunk_b)
                cb = stop - start
                t1 = pool.get(
                    "tc3_t1",
                    (cb, out_axes[0], in_axes[1], in_axes[2]),
                    eff_out_dt,
                )
                t2 = pool.get(
                    "tc3_t2",
                    (cb, out_axes[0], out_axes[1], in_axes[2]),
                    eff_out_dt,
                )
                whole = start == 0 and stop == lead_size
                kern(
                    x=x_in if whole else x_in[start:stop],
                    mat0=m_arrs[0],
                    mat1=m_arrs[1],
                    mat2=m_arrs[2],
                    out=y_out if whole else y_out[start:stop],
                    t1=t1,
                    t2=t2,
                )
        return out_arr

    axis_order = (
        tuple(reversed(range(ndim))) if order_str == "rev" else tuple(range(ndim))
    )
    cur = x_arr
    cur_axes = list(in_axes)
    for step_idx, ax in enumerate(axis_order):
        is_last = step_idx == ndim - 1
        outer_n = lead_size * int(np.prod(cur_axes[:ax])) if ax > 0 else lead_size
        inner_n = int(np.prod(cur_axes[ax + 1 :])) if ax + 1 < ndim else 1
        m_ax, n_in_ax, n_out_ax = m_arrs[ax], cur_axes[ax], out_axes[ax]
        cur_3d = cur.reshape(outer_n, n_in_ax, inner_n)
        if is_last and out is not None:
            contract_axis_native_c(
                cur_3d,
                m_ax,
                out=out.reshape(outer_n, n_out_ax, inner_n),
                take_real=(
                    not _is_complex_dtype(eff_out_dt)
                    and (
                        _is_complex_dtype(cur.dtype) or _is_complex_dtype(m_ax.dtype)
                    )
                ),
                accumulate=accumulate,
            )
            return out
        step_dt = eff_out_dt if is_last else np.result_type(cur.dtype, m_ax.dtype)
        nxt_3d = contract_axis_native_c(
            cur_3d,
            m_ax,
            out=(
                None
                if empty is None
                else empty(f"axis {ax}", (outer_n, n_out_ax, inner_n), step_dt)
            ),
            out_dtype=step_dt,
            take_real=(
                is_last
                and not _is_complex_dtype(step_dt)
                and (_is_complex_dtype(cur.dtype) or _is_complex_dtype(m_ax.dtype))
            ),
            accumulate=False,
        )
        cur_axes[ax] = n_out_ax
        cur = nxt_3d.reshape(*lead_shape, *cur_axes)
    return cur
