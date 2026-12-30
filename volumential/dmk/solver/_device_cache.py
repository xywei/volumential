# SPDX-License-Identifier: MIT
"""Lazy PyOpenCL helpers, 1D quadrature/transfer caches, and device buffer caches."""

from __future__ import annotations

import math
import sys
import weakref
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


def _is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a ``pyopencl.array.Array`` without importing
    ``pyopencl``.
    """
    cla_mod = sys.modules.get("pyopencl.array")
    if cla_mod is None:
        return False
    arr_cls = getattr(cla_mod, "Array", None)
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL DMK execution."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


def _require_pyopencl_tools() -> Any:
    """Lazily import ``pyopencl.tools`` for OpenCL memory pools."""
    try:
        import pyopencl.tools as cl_tools_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_tools_mod


_SMALL_TREE_LEAF_THRESHOLD = 1024


_CTX_DEV_CACHE: weakref.WeakKeyDictionary[Any, dict[Any, Any]] = (
    weakref.WeakKeyDictionary()
)


def _ctx_dev_bucket(queue: cl.CommandQueue) -> dict[Any, Any]:
    """Return the per-context device cache dict, auto-evicted when the context is
    GC'd.
    """
    ctx = queue.context
    bucket = _CTX_DEV_CACHE.get(ctx)
    if bucket is None:
        bucket = {}
        _CTX_DEV_CACHE[ctx] = bucket
    elif len(bucket) > 256:
        bucket.clear()
    return bucket


def _upload_cached_host(queue: cl.CommandQueue | None, arr: np.ndarray) -> Any:
    """Upload *arr* to *queue*'s context detached from *queue* for weak caching."""
    c_arr = np.ascontiguousarray(arr)
    if queue is None:
        return c_arr
    _require_pyopencl()
    return upload_detached_cl_array(queue, c_arr)


def _upload_host(queue: cl.CommandQueue | None, arr: np.ndarray) -> Any:
    """Upload a host array via ``COPY_HOST_PTR``, or keep contiguous on host if
    *queue* is ``None``.
    """
    c_arr = np.ascontiguousarray(arr)
    if queue is None:
        return c_arr
    cl, cla = _require_pyopencl()
    if c_arr.nbytes == 0:
        return cla.empty(queue, c_arr.shape, dtype=c_arr.dtype)
    buf = cl.Buffer(
        queue.context,
        cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR,
        hostbuf=c_arr,
    )
    return cla.Array(queue, c_arr.shape, c_arr.dtype, data=buf)


def _upload_2d_with_t_cache(queue: cl.CommandQueue | None, mat: np.ndarray) -> Any:
    """Upload an immutable 2D matrix and attach its C-contiguous transpose on device.
    """
    mat_c = np.ascontiguousarray(mat)
    if queue is None:
        return mat_c
    mat_dev = _upload_cached_host(queue, mat_c)
    mat_dev._vol_cached_t_dev = _upload_cached_host(
        queue, np.ascontiguousarray(mat_c.T)
    )  # type: ignore[attr-defined]
    return mat_dev


def _const_i32_dev(queue: cl.CommandQueue | None, values: tuple[int, ...]) -> Any:
    """Return a cached immutable 1D int32 device array for tiny constant index
    buffers.
    """
    if queue is None:
        return np.array(values, dtype=np.int32)
    bucket = _ctx_dev_bucket(queue)
    key = ("const_i32", values)
    cached = bucket.get(key)
    if cached is None:
        cached = _upload_cached_host(queue, np.array(values, dtype=np.int32))
        bucket[key] = cached
    return cached.with_queue(queue)


@lru_cache(maxsize=64)
def _cached_q_quad_1d(q_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached 1D Gauss-Legendre ``(nodes, weights)`` on ``[-1, 1]``."""
    q_quad = LegendreGaussQuadrature(q_order - 1, force_dim_axis=True)
    return (
        np.ascontiguousarray(np.asarray(q_quad.nodes, dtype=np.float64).ravel()),
        np.ascontiguousarray(np.asarray(q_quad.weights, dtype=np.float64).ravel()),
    )


@lru_cache(maxsize=64)
def _proxy_nodes_1d(n_proxy: int, basis: str = "chebyshev") -> np.ndarray:
    """Return sorted 1D proxy interpolation nodes in ``[-1, 1]``."""
    if n_proxy < 1:
        raise ValueError(f"n_proxy must be >= 1, got {n_proxy!r}")
    if basis == "chebyshev":
        if n_proxy == 1:
            return np.zeros(1, dtype=np.float64)
        j = np.arange(n_proxy, dtype=np.float64)
        return np.ascontiguousarray(
            -np.cos((2.0 * j + 1.0) * math.pi / (2.0 * n_proxy))
        )
    if basis == "chebyshev_lobatto":
        if n_proxy == 1:
            return np.zeros(1, dtype=np.float64)
        j = np.arange(n_proxy, dtype=np.float64)
        return np.ascontiguousarray(-np.cos(j * math.pi / (n_proxy - 1.0)))
    if basis == "legendre":
        return _cached_q_quad_1d(n_proxy)[0]
    raise ValueError(
        f"unknown proxy_basis={basis!r}; expected 'chebyshev', 'chebyshev_lobatto', "
        "or 'legendre'"
    )


@lru_cache(maxsize=128)
def _cached_1d_transfer_mats(
    q_order: int, n_proxy: int, proxy_basis: str, volume_projection: bool
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Build and cache float64 1D P2Proxy, Proxy2P, Refine, Coarsen, L2P, and P2L
    matrices.
    """
    q_nodes_1d, q_weights_1d = _cached_q_quad_1d(q_order)
    proxy_nodes = _proxy_nodes_1d(n_proxy, proxy_basis)
    m_proxy2p_base = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(proxy_nodes, q_nodes_1d), dtype=np.float64
    )
    m_proxy2p = np.ascontiguousarray(m_proxy2p_base.T, dtype=np.float64)
    if volume_projection:
        n_gl_proj = max(q_order, (n_proxy + q_order) // 2 + 2)
        t_g, w_g = np.polynomial.legendre.leggauss(n_gl_proj)
        psi_g = evaluate_lagrange_basis_1d_all(proxy_nodes, t_g)
        phi_g = evaluate_lagrange_basis_1d_all(q_nodes_1d, t_g)
        m_p2proxy = np.ascontiguousarray(
            ((psi_g * w_g[None, :]) @ phi_g.T) / q_weights_1d[None, :],
            dtype=np.float64,
        )
    else:
        m_p2proxy = m_proxy2p_base

    m_refine = tuple(
        np.ascontiguousarray(
            evaluate_lagrange_basis_1d_all(
                proxy_nodes, 0.5 * (proxy_nodes + (2 * s - 1))
            ).T,
            dtype=np.float64,
        )
        for s in (0, 1)
    )
    m_coarsen = tuple(
        np.ascontiguousarray(mat.T, dtype=np.float64) for mat in m_refine
    )
    m_l2p = tuple(
        np.ascontiguousarray(mc @ m_p2proxy, dtype=np.float64) for mc in m_coarsen
    )
    m_p2l = tuple(
        np.ascontiguousarray(m_proxy2p @ mr, dtype=np.float64) for mr in m_refine
    )
    return m_p2proxy, m_proxy2p, m_refine, m_coarsen, m_l2p, m_p2l


@lru_cache(maxsize=128)
def _cached_p2pw_1d_mats(
    k_bytes: bytes, b_ell: float, n_proxy: int, proxy_basis: str
) -> tuple[np.ndarray, np.ndarray]:
    """Build and cache float64/complex128 1D Proxy2PW and PW2Proxy matrices."""
    k_1d = np.frombuffer(k_bytes, dtype=np.float64)
    proxy_nodes = _proxy_nodes_1d(n_proxy, proxy_basis)
    phase = np.outer(k_1d, 0.5 * b_ell * proxy_nodes)
    return (
        np.ascontiguousarray(np.exp(-1j * phase), dtype=np.complex128),
        np.ascontiguousarray(np.exp(+1j * phase).T, dtype=np.complex128),
    )


@lru_cache(maxsize=128)
def _cached_shifts_1d(k_bytes: bytes, b_ell: float) -> np.ndarray:
    """Build and cache complex128 3-code ``{-1, 0, +1}`` 1D phase shifts."""
    k_1d = np.frombuffer(k_bytes, dtype=np.float64)
    deltas = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    return np.ascontiguousarray(
        np.exp(1j * np.outer(deltas * b_ell, k_1d)), dtype=np.complex128
    )


def _cached_p2pw_1d_dev(
    queue: cl.CommandQueue | None,
    k_arr: np.ndarray,
    b_ell: float,
    n_proxy: int,
    proxy_basis: str,
    complex_dtype: np.dtype,
) -> tuple[Any, Any]:
    """Return per-context cached device ``(m_p2pw, m_pw2p)`` matrices with transpose
    caches.
    """
    k_bytes = np.ascontiguousarray(k_arr, dtype=np.float64).tobytes()
    if queue is None:
        p2pw_c128, pw2p_c128 = _cached_p2pw_1d_mats(
            k_bytes, float(b_ell), n_proxy, proxy_basis
        )
        return (
            np.ascontiguousarray(p2pw_c128, dtype=complex_dtype),
            np.ascontiguousarray(pw2p_c128, dtype=complex_dtype),
        )
    bucket = _ctx_dev_bucket(queue)
    key = ("p2pw_1d", k_bytes, float(b_ell), n_proxy, proxy_basis, complex_dtype.str)
    cached = bucket.get(key)
    if cached is None:
        p2pw_c128, pw2p_c128 = _cached_p2pw_1d_mats(
            k_bytes, float(b_ell), n_proxy, proxy_basis
        )
        cached = (
            _upload_2d_with_t_cache(
                queue, np.ascontiguousarray(p2pw_c128, dtype=complex_dtype)
            ),
            _upload_2d_with_t_cache(
                queue, np.ascontiguousarray(pw2p_c128, dtype=complex_dtype)
            ),
        )
        bucket[key] = cached
    return cached[0].with_queue(queue), cached[1].with_queue(queue)


def _cached_shifts_1d_dev(
    queue: cl.CommandQueue | None,
    k_arr: np.ndarray,
    b_ell: float,
    complex_dtype: np.dtype,
) -> tuple[Any, Any, Any]:
    """Return per-context cached device ``(shifts_3xK, shift_minus, shift_plus)``
    arrays.
    """
    k_bytes = np.ascontiguousarray(k_arr, dtype=np.float64).tobytes()
    if queue is None:
        shifts_h = np.ascontiguousarray(
            _cached_shifts_1d(k_bytes, float(b_ell)), dtype=complex_dtype
        )
        return (
            shifts_h,
            np.ascontiguousarray(shifts_h[2]),
            np.ascontiguousarray(shifts_h[0]),
        )
    bucket = _ctx_dev_bucket(queue)
    key = ("shifts_1d", k_bytes, float(b_ell), complex_dtype.str)
    cached = bucket.get(key)
    if cached is None:
        shifts_h = np.ascontiguousarray(
            _cached_shifts_1d(k_bytes, float(b_ell)), dtype=complex_dtype
        )
        cached = (
            _upload_cached_host(queue, shifts_h),
            _upload_cached_host(queue, shifts_h[2]),
            _upload_cached_host(queue, shifts_h[0]),
        )
        bucket[key] = cached
    return (
        cached[0].with_queue(queue),
        cached[1].with_queue(queue),
        cached[2].with_queue(queue),
    )


def _cached_sym_pw_real_mats_dev(
    queue: cl.CommandQueue | None,
    k_1d: np.ndarray,
    k_last: np.ndarray,
    b_ell: float,
    n_proxy: int,
    proxy_basis: str,
    real_dtype: np.dtype,
) -> tuple[Any, ...] | None:
    """Return cached device real symmetric PW matrices if grid & nodes are symmetric.
    """
    n_p = int(n_proxy)
    n_full = int(k_1d.size)
    n_nh = int(k_last.size)
    if (
        n_p < 2
        or n_full < 3
        or (n_full % 2) != 1
        or n_nh != (n_full + 1) // 2
        or abs(float(k_last[0])) > 1e-14
        or not np.allclose(k_1d, -k_1d[::-1], rtol=0.0, atol=1e-12)
        or not np.allclose(k_last, k_1d[n_nh - 1 :], rtol=0.0, atol=1e-12)
    ):
        return None
    if queue is None:
        proxy_nodes = _proxy_nodes_1d(n_p, proxy_basis)
        if not np.allclose(proxy_nodes, -proxy_nodes[::-1], rtol=0.0, atol=1e-12):
            return None
        c_fwd, s_fwd, c_fwd_t, s_fwd_t, c_inv_t, s_inv_t = (
            build_symmetric_pw_real_mats(k_last, float(b_ell), proxy_nodes)
        )
        c_half, s_half = build_symmetric_pw_half_inv_mats(
            k_last, float(b_ell), proxy_nodes
        )
        return tuple(
            np.ascontiguousarray(m, dtype=real_dtype)
            for m in (
                c_fwd,
                s_fwd,
                c_fwd_t,
                s_fwd_t,
                c_inv_t,
                s_inv_t,
                c_half,
                s_half,
            )
        )
    k_bytes = np.ascontiguousarray(k_last, dtype=np.float64).tobytes()
    bucket = _ctx_dev_bucket(queue)
    key = ("sym_pw_real", k_bytes, float(b_ell), n_p, proxy_basis, real_dtype.str)
    cached = bucket.get(key)
    if cached is None:
        proxy_nodes = _proxy_nodes_1d(n_p, proxy_basis)
        if not np.allclose(proxy_nodes, -proxy_nodes[::-1], rtol=0.0, atol=1e-12):
            return None
        c_fwd, s_fwd, c_fwd_t, s_fwd_t, c_inv_t, s_inv_t = (
            build_symmetric_pw_real_mats(k_last, float(b_ell), proxy_nodes)
        )
        c_half, s_half = build_symmetric_pw_half_inv_mats(
            k_last, float(b_ell), proxy_nodes
        )
        cached = tuple(
            _upload_cached_host(queue, np.ascontiguousarray(m, dtype=real_dtype))
            for m in (
                c_fwd,
                s_fwd,
                c_fwd_t,
                s_fwd_t,
                c_inv_t,
                s_inv_t,
                c_half,
                s_half,
            )
        )
        bucket[key] = cached
    return tuple(a.with_queue(queue) for a in cached)


def _detect_contiguous_slot_slice(slots_host: np.ndarray) -> tuple[int, int] | None:
    """Return ``(start, stop)`` if *slots_host* is a non-empty contiguous unit-stride
    range.
    """
    if slots_host.size == 0:
        return None
    s0 = int(slots_host[0])
    s1 = int(slots_host[-1]) + 1
    if s1 - s0 != int(slots_host.size):
        return None
    if slots_host.size > 1 and not bool(np.all(np.diff(slots_host) == 1)):
        return None
    return (s0, s1)


def _cached_shift_one_dev(
    queue: cl.CommandQueue | None, n_k: int, complex_dtype: np.dtype
) -> Any:
    """Return a per-context cached ``(1, n_k)`` all-ones complex shift buffer."""
    if queue is None:
        return np.ones((1, int(n_k)), dtype=complex_dtype)
    bucket = _ctx_dev_bucket(queue)
    key = ("shift_one", int(n_k), complex_dtype.str)
    cached = bucket.get(key)
    if cached is None:
        cached = _upload_cached_host(
            queue, np.ones((1, int(n_k)), dtype=complex_dtype)
        )
        bucket[key] = cached
    return cached.with_queue(queue)


def _upload_split_neighbors(
    queue: cl.CommandQueue | None,
    nbr_list: list[np.ndarray],
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Split sentinel ``-1`` neighbor arrays on host and upload ``(safe_idx,
    has_nbr)``.
    """
    safe_devs, has_devs = [], []
    for arr in nbr_list:
        safe_h, has_h = split_neighbor_sentinels(arr)
        safe_devs.append(_upload_host(queue, safe_h))
        has_devs.append(_upload_host(queue, has_h))
    return tuple(safe_devs), tuple(has_devs)


def _upload_pair_sids_1d(
    queue: cl.CommandQueue | None, pair_sids: np.ndarray, dim: int
) -> tuple[Any, ...]:
    """Split 2D ``(n_pairs, dim)`` shift IDs into ``dim`` contiguous 1D device
    arrays.
    """
    if pair_sids.shape[0] == 0:
        empty_i32 = _const_i32_dev(queue, ())
        return tuple(empty_i32 for _ in range(dim))
    return tuple(
        _upload_host(queue, np.ascontiguousarray(pair_sids[:, ax], dtype=np.int32))
        for ax in range(dim)
    )
