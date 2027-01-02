# SPDX-License-Identifier: MIT
"""Lazy PyOpenCL helpers, 1D quadrature/transfer caches, and device caches."""

from __future__ import annotations

import math
import sys
import weakref
from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from modepy import LegendreGaussQuadrature

from volumential._runtime.device import upload_detached_cl_array
from volumential.dmk.fast_ops import (
    build_symmetric_pw_half_inv_mats,
    build_symmetric_pw_real_mats,
)
from volumential.dmk.ops import split_neighbor_sentinels
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all


if TYPE_CHECKING:
    import pyopencl as cl

_SMALL_TREE_LEAF_THRESHOLD = 1024
_CTX_DEV_CACHE: weakref.WeakKeyDictionary[Any, dict[Any, Any]] = (
    weakref.WeakKeyDictionary()
)
_GPU_IMPORT_MSG = (
    "Install volumential[gpu] for OpenCL support "
    "(optional dependency 'pyopencl' is not installed)."
)


def _is_cl_array(obj: Any) -> bool:
    cla_mod = sys.modules.get("pyopencl.array")
    arr_cls = getattr(cla_mod, "Array", None) if cla_mod is not None else None
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl() -> tuple[Any, Any]:
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(_GPU_IMPORT_MSG) from exc
    return cl_mod, cla_mod


def _require_pyopencl_tools() -> Any:
    try:
        import pyopencl.tools as cl_tools_mod
    except ImportError as exc:
        raise ImportError(_GPU_IMPORT_MSG) from exc
    return cl_tools_mod


def _ctx_dev_bucket(queue: cl.CommandQueue) -> dict[Any, Any]:
    bucket = _CTX_DEV_CACHE.get(queue.context)
    if bucket is None:
        bucket = _CTX_DEV_CACHE[queue.context] = {}
    elif len(bucket) > 256:
        bucket.clear()
    return bucket


def _cached_ctx_entry(
    queue: cl.CommandQueue, key: Any, build_fn: Callable[[], Any]
) -> Any:
    bucket = _ctx_dev_bucket(queue)
    if (cached := bucket.get(key)) is None:
        cached = bucket[key] = build_fn()
    return cached


def _cached_dev_entry(
    queue: cl.CommandQueue | None, key: Any, build_fn: Callable[[], Any]
) -> Any:
    if queue is None:
        return build_fn()
    val = _cached_ctx_entry(queue, key, build_fn)
    if isinstance(val, tuple):
        return tuple(a.with_queue(queue) for a in val)
    return val.with_queue(queue)


def _upload_cached_host(queue: cl.CommandQueue | None, arr: np.ndarray) -> Any:
    c_arr = np.ascontiguousarray(arr)
    if queue is None:
        return c_arr
    _require_pyopencl()
    return upload_detached_cl_array(queue, c_arr)


def _upload_host(queue: cl.CommandQueue | None, arr: np.ndarray) -> Any:
    c_arr = np.ascontiguousarray(arr)
    if queue is None:
        return c_arr
    cl, cla = _require_pyopencl()
    if c_arr.nbytes == 0:
        return cla.empty(queue, c_arr.shape, dtype=c_arr.dtype)
    flags = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
    buf = cl.Buffer(queue.context, flags, hostbuf=c_arr)
    return cla.Array(queue, c_arr.shape, c_arr.dtype, data=buf)


def _upload_2d_with_t_cache(queue: cl.CommandQueue | None, mat: np.ndarray) -> Any:
    mat_c = np.ascontiguousarray(mat)
    if queue is None:
        return mat_c
    mat_dev = _upload_cached_host(queue, mat_c)
    mat_dev._vol_cached_t_dev = _upload_cached_host(  # type: ignore[attr-defined]
        queue, np.ascontiguousarray(mat_c.T)
    )
    return mat_dev


def _const_i32_dev(queue: cl.CommandQueue | None, values: tuple[int, ...]) -> Any:
    return _cached_dev_entry(
        queue, ("const_i32", values),
        lambda: _upload_cached_host(queue, np.array(values, dtype=np.int32)),
    )


@lru_cache(maxsize=64)
def _cached_q_quad_1d(q_order: int) -> tuple[np.ndarray, np.ndarray]:
    q_quad = LegendreGaussQuadrature(q_order - 1, force_dim_axis=True)
    return (
        np.ascontiguousarray(np.asarray(q_quad.nodes, dtype=np.float64).ravel()),
        np.ascontiguousarray(np.asarray(q_quad.weights, dtype=np.float64).ravel()),
    )


@lru_cache(maxsize=64)
def _proxy_nodes_1d(n_proxy: int, basis: str = "chebyshev") -> np.ndarray:
    if n_proxy < 1:
        raise ValueError(f"n_proxy must be >= 1, got {n_proxy!r}")
    if basis == "chebyshev":
        if n_proxy == 1:
            return np.zeros(1, dtype=np.float64)
        idx = 2.0 * np.arange(n_proxy, dtype=np.float64) + 1.0
        return np.ascontiguousarray(-np.cos(idx * math.pi / (2.0 * n_proxy)))
    if basis == "chebyshev_lobatto":
        if n_proxy == 1:
            return np.zeros(1, dtype=np.float64)
        idx = np.arange(n_proxy, dtype=np.float64)
        return np.ascontiguousarray(-np.cos(idx * math.pi / (n_proxy - 1.0)))
    if basis == "legendre":
        return _cached_q_quad_1d(n_proxy)[0]
    raise ValueError(f"unknown proxy_basis={basis!r}")


@lru_cache(maxsize=128)
def _cached_1d_transfer_mats(
    q_order: int, n_proxy: int, proxy_basis: str, volume_projection: bool
) -> tuple[Any, ...]:
    q_nodes, q_w = _cached_q_quad_1d(q_order)
    p_nodes = _proxy_nodes_1d(n_proxy, proxy_basis)
    m_p2q_base = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(p_nodes, q_nodes), dtype=np.float64
    )
    m_p2q = np.ascontiguousarray(m_p2q_base.T, dtype=np.float64)
    if volume_projection:
        t_g, w_g = np.polynomial.legendre.leggauss(
            max(q_order, (n_proxy + q_order) // 2 + 2)
        )
        lp = evaluate_lagrange_basis_1d_all(p_nodes, t_g) * w_g[None, :]
        lq = evaluate_lagrange_basis_1d_all(q_nodes, t_g).T
        m_p2p = np.ascontiguousarray((lp @ lq) / q_w[None, :], dtype=np.float64)
    else:
        m_p2p = m_p2q_base
    m_ref = tuple(
        np.ascontiguousarray(
            evaluate_lagrange_basis_1d_all(p_nodes, 0.5 * (p_nodes + (2 * s - 1))).T,
            dtype=np.float64,
        )
        for s in (0, 1)
    )
    m_coa = tuple(np.ascontiguousarray(m.T, dtype=np.float64) for m in m_ref)
    m_l2p = tuple(np.ascontiguousarray(mc @ m_p2p, dtype=np.float64) for mc in m_coa)
    m_p2l = tuple(np.ascontiguousarray(m_p2q @ mr, dtype=np.float64) for mr in m_ref)
    return m_p2p, m_p2q, m_ref, m_coa, m_l2p, m_p2l


@lru_cache(maxsize=128)
def _cached_p2pw_1d_mats(
    k_bytes: bytes, b_ell: float, n_proxy: int, proxy_basis: str
) -> tuple[np.ndarray, np.ndarray]:
    phase = np.outer(
        np.frombuffer(k_bytes, np.float64),
        0.5 * b_ell * _proxy_nodes_1d(n_proxy, proxy_basis),
    )
    return (
        np.ascontiguousarray(np.exp(-1j * phase), dtype=np.complex128),
        np.ascontiguousarray(np.exp(+1j * phase).T, dtype=np.complex128),
    )


@lru_cache(maxsize=128)
def _cached_shifts_1d(k_bytes: bytes, b_ell: float) -> np.ndarray:
    shifts = np.array([-1.0, 0.0, 1.0]) * b_ell
    return np.ascontiguousarray(
        np.exp(1j * np.outer(shifts, np.frombuffer(k_bytes, np.float64))),
        np.complex128,
    )


def _cached_p2pw_1d_dev(
    queue: cl.CommandQueue | None, k_arr: np.ndarray, b_ell: float,
    n_proxy: int, proxy_basis: str, complex_dtype: np.dtype,
) -> tuple[Any, Any]:
    k_b = np.ascontiguousarray(k_arr, dtype=np.float64).tobytes()

    def _build() -> tuple[Any, Any]:
        p2pw, pw2p = _cached_p2pw_1d_mats(k_b, float(b_ell), n_proxy, proxy_basis)
        dt = complex_dtype
        return (
            _upload_2d_with_t_cache(queue, np.ascontiguousarray(p2pw, dt)),
            _upload_2d_with_t_cache(queue, np.ascontiguousarray(pw2p, dt)),
        )

    return _cached_dev_entry(
        queue,
        ("p2pw_1d", k_b, float(b_ell), n_proxy, proxy_basis, complex_dtype.str),
        _build,
    )


def _cached_shifts_1d_dev(
    queue: cl.CommandQueue | None, k_arr: np.ndarray, b_ell: float,
    complex_dtype: np.dtype,
) -> tuple[Any, Any, Any]:
    k_b = np.ascontiguousarray(k_arr, dtype=np.float64).tobytes()

    def _build() -> tuple[Any, Any, Any]:
        sh = np.ascontiguousarray(
            _cached_shifts_1d(k_b, float(b_ell)), complex_dtype
        )
        return (
            _upload_cached_host(queue, sh),
            _upload_cached_host(queue, sh[2]),
            _upload_cached_host(queue, sh[0]),
        )

    return _cached_dev_entry(
        queue, ("shifts_1d", k_b, float(b_ell), complex_dtype.str), _build
    )


def _cached_sym_pw_real_mats_dev(
    queue: cl.CommandQueue | None, k_1d: np.ndarray, k_last: np.ndarray,
    b_ell: float, n_proxy: int, proxy_basis: str, real_dtype: np.dtype,
) -> tuple[Any, ...] | None:
    n_p, n_full, n_nh = int(n_proxy), int(k_1d.size), int(k_last.size)
    if (
        n_p < 2 or n_full < 3 or (n_full % 2) != 1 or n_nh != (n_full + 1) // 2
        or abs(float(k_last[0])) > 1e-14
        or not np.allclose(k_1d, -k_1d[::-1], rtol=0.0, atol=1e-12)
        or not np.allclose(k_last, k_1d[n_nh - 1 :], rtol=0.0, atol=1e-12)
    ):
        return None
    p_nodes = _proxy_nodes_1d(n_p, proxy_basis)
    if not np.allclose(p_nodes, -p_nodes[::-1], rtol=0.0, atol=1e-12):
        return None
    k_b = np.ascontiguousarray(k_last, dtype=np.float64).tobytes()
    return _cached_dev_entry(
        queue, ("sym_pw_real", k_b, float(b_ell), n_p, proxy_basis, real_dtype.str),
        lambda: tuple(
            _upload_cached_host(queue, np.ascontiguousarray(m, dtype=real_dtype))
            for m in (
                *build_symmetric_pw_real_mats(k_last, float(b_ell), p_nodes),
                *build_symmetric_pw_half_inv_mats(k_last, float(b_ell), p_nodes),
            )
        ),
    )


def _detect_contiguous_slot_slice(slots_host: np.ndarray) -> tuple[int, int] | None:
    if slots_host.size == 0:
        return None
    s0, s1 = int(slots_host[0]), int(slots_host[-1]) + 1
    if s1 - s0 != int(slots_host.size) or (
        slots_host.size > 1 and not bool(np.all(np.diff(slots_host) == 1))
    ):
        return None
    return (s0, s1)


def _cached_shift_one_dev(
    queue: cl.CommandQueue | None, n_k: int, complex_dtype: np.dtype
) -> Any:
    return _cached_dev_entry(
        queue, ("shift_one", int(n_k), complex_dtype.str),
        lambda: _upload_cached_host(queue, np.ones((1, int(n_k)), complex_dtype)),
    )


def _upload_split_neighbors(
    queue: cl.CommandQueue | None, nbr_list: list[np.ndarray]
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    pairs = [split_neighbor_sentinels(arr) for arr in nbr_list]
    return (
        tuple(_upload_host(queue, s) for s, _ in pairs),
        tuple(_upload_host(queue, h) for _, h in pairs),
    )


def _upload_pair_sids_1d(
    queue: cl.CommandQueue | None, pair_sids: np.ndarray, dim: int
) -> tuple[Any, ...]:
    if pair_sids.shape[0] == 0:
        empty = _const_i32_dev(queue, ())
        return (empty,) * dim
    return tuple(
        _upload_host(queue, np.ascontiguousarray(pair_sids[:, ax], dtype=np.int32))
        for ax in range(dim)
    )
