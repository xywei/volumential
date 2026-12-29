# SPDX-License-Identifier: MIT
"""Device-resident multilevel DMK boxtree solver powered by ``loopty 0.8`` kernels.

Implements :class:`DMKBoxTreeSolver`, a Dual-Space Multilevel Kernel-Splitting
(DMK) solver operating directly on Volumential's :class:`boxtree.Tree`
(uniform or 2:1 graded adaptive boxtrees in 2D and 3D) for both scalar
(Laplace, Yukawa, Helmholtz) and vector/dyadic (Stokes, Maxwell) kernels.
"""

from __future__ import annotations

import itertools
import math
import sys
import weakref
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from modepy import LegendreGaussQuadrature

from volumential._runtime.device import (
    attach_event,
    ensure_contiguous_device,
    resolve_transform_kind,
    to_host,
)
from volumential._runtime.native_c_backend import (
    NativeCUnavailableError,
    native_c_available,
    normalize_cpu_backend,
)
from volumential._runtime.precision import (
    DEFAULT_PRECISION_POLICY,
    PrecisionPolicy,
    PrecisionReport,
    PrecisionStageError,
    PrecisionTrace,
    compute_stage_rel_l2,
    device_supports_fp16,
    per_box_rescale_device,
    per_box_unscale_device,
    resolve_precision,
)
from volumential._runtime.tensor_ops import (
    gather_boxes,
    gather_leaf_particles,
    gather_unpack_fp16_boxes,
    scatter_add_leaf_particles,
    scatter_boxes,
    tensor_contract_nd,
)
from volumential.dmk.fast_ops import (
    build_symmetric_pw_half_inv_mats,
    build_symmetric_pw_real_mats,
    dmk_gather_octant_leaves_3d,
    dmk_gather_octants_3d,
    dmk_real_contract_axis,
    dmk_scatter_octant_leaves_3d,
    dmk_scatter_octants_3d,
    dmk_sym_proxy2pw_3d,
    dmk_sym_pw2proxy_3d,
    scatter_pack_fp16_boxes,
)
from volumential.dmk.ops import (
    dmk_fill_contiguous_leaf_weights,
    dmk_fill_uniform_leaf_gather,
    dmk_permute_channels,
    dmk_verify_uniform_leaf_axis,
    pw_colleague_translate,
    pw_colleague_translate_batch,
    pw_directional_colleague_translate,
    pw_directional_colleague_translate_batch,
    split_neighbor_sentinels,
)
from volumential.dmk.splitting import DMKPlanSpec
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla


def _is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a ``pyopencl.array.Array`` without importing ``pyopencl``."""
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


#: Below this leaf count, small-tree setup uses vectorized NumPy instead of OpenCL kernels.
_SMALL_TREE_LEAF_THRESHOLD = 1024

#: Per-OpenCL-context cache for immutable 1D device operator matrices and constant buffers.
_CTX_DEV_CACHE: dict[int, dict[Any, Any]] = {}


def _ctx_dev_bucket(queue: cl.CommandQueue) -> dict[Any, Any]:
    """Return the per-context device cache dict, auto-evicted when the context is GC'd."""
    ctx = queue.context
    cid = id(ctx)
    bucket = _CTX_DEV_CACHE.get(cid)
    if bucket is None:
        bucket = {}
        _CTX_DEV_CACHE[cid] = bucket
        weakref.finalize(ctx, _CTX_DEV_CACHE.pop, cid, None)
    elif len(bucket) > 256:
        bucket.clear()
    return bucket


def _upload_host(queue: cl.CommandQueue | None, arr: np.ndarray) -> Any:
    """Upload a host array via ``COPY_HOST_PTR``, or keep contiguous on host if *queue* is ``None``."""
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
    """Upload an immutable 2D matrix and attach its C-contiguous transpose on device."""
    mat_c = np.ascontiguousarray(mat)
    if queue is None:
        return mat_c
    mat_dev = _upload_host(queue, mat_c)
    mat_dev._vol_cached_t_dev = _upload_host(queue, np.ascontiguousarray(mat_c.T))  # type: ignore[attr-defined]
    return mat_dev


def _const_i32_dev(queue: cl.CommandQueue | None, values: tuple[int, ...]) -> Any:
    """Return a cached immutable 1D int32 device array for tiny constant index buffers."""
    if queue is None:
        return np.array(values, dtype=np.int32)
    bucket = _ctx_dev_bucket(queue)
    key = ("const_i32", values)
    cached = bucket.get(key)
    if cached is None:
        cached = _upload_host(queue, np.array(values, dtype=np.int32))
        bucket[key] = cached
    return cached.with_queue(queue)


def _cached_p2pw_1d_dev(
    queue: cl.CommandQueue | None,
    k_arr: np.ndarray,
    b_ell: float,
    n_proxy: int,
    proxy_basis: str,
    complex_dtype: np.dtype,
) -> tuple[Any, Any]:
    """Return per-context cached device ``(m_p2pw, m_pw2p)`` matrices with transpose caches."""
    k_bytes = np.ascontiguousarray(k_arr, dtype=np.float64).tobytes()
    if queue is None:
        p2pw_c128, pw2p_c128 = _cached_p2pw_1d_mats(k_bytes, float(b_ell), n_proxy, proxy_basis)
        return (
            np.ascontiguousarray(p2pw_c128, dtype=complex_dtype),
            np.ascontiguousarray(pw2p_c128, dtype=complex_dtype),
        )
    bucket = _ctx_dev_bucket(queue)
    key = ("p2pw_1d", k_bytes, float(b_ell), n_proxy, proxy_basis, complex_dtype.str)
    cached = bucket.get(key)
    if cached is None:
        p2pw_c128, pw2p_c128 = _cached_p2pw_1d_mats(k_bytes, float(b_ell), n_proxy, proxy_basis)
        cached = (
            _upload_2d_with_t_cache(queue, np.ascontiguousarray(p2pw_c128, dtype=complex_dtype)),
            _upload_2d_with_t_cache(queue, np.ascontiguousarray(pw2p_c128, dtype=complex_dtype)),
        )
        bucket[key] = cached
    return cached[0].with_queue(queue), cached[1].with_queue(queue)


def _cached_shifts_1d_dev(
    queue: cl.CommandQueue | None, k_arr: np.ndarray, b_ell: float, complex_dtype: np.dtype
) -> tuple[Any, Any, Any]:
    """Return per-context cached device ``(shifts_3xK, shift_minus, shift_plus)`` arrays."""
    k_bytes = np.ascontiguousarray(k_arr, dtype=np.float64).tobytes()
    if queue is None:
        shifts_h = np.ascontiguousarray(
            _cached_shifts_1d(k_bytes, float(b_ell)), dtype=complex_dtype
        )
        return shifts_h, np.ascontiguousarray(shifts_h[2]), np.ascontiguousarray(shifts_h[0])
    bucket = _ctx_dev_bucket(queue)
    key = ("shifts_1d", k_bytes, float(b_ell), complex_dtype.str)
    cached = bucket.get(key)
    if cached is None:
        shifts_h = np.ascontiguousarray(
            _cached_shifts_1d(k_bytes, float(b_ell)), dtype=complex_dtype
        )
        cached = (
            _upload_host(queue, shifts_h),
            _upload_host(queue, shifts_h[2]),
            _upload_host(queue, shifts_h[0]),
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
    """Return cached device real symmetric PW matrices if grid & nodes are symmetric."""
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
        c_fwd, s_fwd, c_fwd_t, s_fwd_t, c_inv_t, s_inv_t = build_symmetric_pw_real_mats(
            k_last, float(b_ell), proxy_nodes
        )
        c_half, s_half = build_symmetric_pw_half_inv_mats(
            k_last, float(b_ell), proxy_nodes
        )
        return tuple(
            np.ascontiguousarray(m, dtype=real_dtype)
            for m in (c_fwd, s_fwd, c_fwd_t, s_fwd_t, c_inv_t, s_inv_t, c_half, s_half)
        )
    k_bytes = np.ascontiguousarray(k_last, dtype=np.float64).tobytes()
    bucket = _ctx_dev_bucket(queue)
    key = ("sym_pw_real", k_bytes, float(b_ell), n_p, proxy_basis, real_dtype.str)
    cached = bucket.get(key)
    if cached is None:
        proxy_nodes = _proxy_nodes_1d(n_p, proxy_basis)
        if not np.allclose(proxy_nodes, -proxy_nodes[::-1], rtol=0.0, atol=1e-12):
            return None
        c_fwd, s_fwd, c_fwd_t, s_fwd_t, c_inv_t, s_inv_t = build_symmetric_pw_real_mats(
            k_last, float(b_ell), proxy_nodes
        )
        c_half, s_half = build_symmetric_pw_half_inv_mats(
            k_last, float(b_ell), proxy_nodes
        )
        cached = tuple(
            _upload_host(queue, np.ascontiguousarray(m, dtype=real_dtype))
            for m in (c_fwd, s_fwd, c_fwd_t, s_fwd_t, c_inv_t, s_inv_t, c_half, s_half)
        )
        bucket[key] = cached
    return tuple(a.with_queue(queue) for a in cached)


def _detect_contiguous_slot_slice(slots_host: np.ndarray) -> tuple[int, int] | None:
    """Return ``(start, stop)`` if *slots_host* is a non-empty contiguous unit-stride range."""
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
        cached = _upload_host(queue, np.ones((1, int(n_k)), dtype=complex_dtype))
        bucket[key] = cached
    return cached.with_queue(queue)


@runtime_checkable
class DMKKernelProtocol(Protocol):
    """Protocol implemented by DMK kernel definitions (scalar or vector/dyadic)."""

    dim: int
    n_in: int
    n_out: int
    is_complex: bool

    def eval_local_residual(self, r_vec: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate local residual :math:`G_{\\mathrm{local}}(\\mathbf{r}; \\sigma)`."""
        ...

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate difference symbol :math:`\\hat{D}(\\mathbf{k}; \\sigma_f, \\sigma_c)`."""
        ...

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate windowed root symbol :math:`\\hat{G}_{\\mathrm{root}}(\\mathbf{k}; \\sigma_0)`."""
        ...


@dataclass(frozen=True)
class _PWSlabPlan:
    """Precomputed axis-0 slab descriptor for memory-bounded directional PW pass."""

    halo_proxy_slots_dev: cla.Array
    tgt_proxy_slots_dev: cla.Array
    inner_offset: int
    inner_count: int
    nbr_self_0_dev: cla.Array
    nbr_minus_dev: tuple[cla.Array, ...]
    has_minus_dev: tuple[cla.Array, ...]
    nbr_plus_dev: tuple[cla.Array, ...]
    has_plus_dev: tuple[cla.Array, ...]
    halo_start: int = 0
    halo_stop: int = 0
    plane_size: int = 0
    tgt_slice: tuple[int, int] | None = None


@dataclass(frozen=True)
class _PWCSRChunkPlan:
    """Precomputed target-box chunk descriptor for memory-bounded CSR PW pass."""

    src_proxy_slots_dev: cla.Array
    tgt_proxy_slots_dev: cla.Array
    csr_starts_dev: cla.Array
    pair_sbox_dev: cla.Array
    pair_sids_1d_dev: tuple[cla.Array, ...]


@dataclass(frozen=True)
class _LevelPWPlan:
    """Precomputed device-resident data for one DMK plane-wave level."""

    level: int
    box_extent: float
    n_active: int
    n_pairs: int
    active_boxes_host: np.ndarray
    active_boxes_dev: cla.Array
    csr_starts_dev: cla.Array
    pair_sbox_dev: cla.Array
    pair_sids_1d_dev: tuple[cla.Array, ...]
    shifts_1d_dev: tuple[cla.Array, ...]
    symbol_dev: cla.Array
    proxy2pw_mats_dev: tuple[cla.Array, ...]
    pw2proxy_mats_dev: tuple[cla.Array, ...]
    zero_val_host: np.ndarray
    nbr_minus_dev: tuple[cla.Array, ...] | None = None
    has_minus_dev: tuple[cla.Array, ...] | None = None
    nbr_plus_dev: tuple[cla.Array, ...] | None = None
    has_plus_dev: tuple[cla.Array, ...] | None = None
    shifts_minus_dev: tuple[cla.Array, ...] | None = None
    shifts_plus_dev: tuple[cla.Array, ...] | None = None
    grid_spans: tuple[int, ...] | None = None
    csr_starts_host: np.ndarray | None = None
    pair_sbox_host: np.ndarray | None = None
    pair_shift_ids_host: np.ndarray | None = None
    slabs: tuple[_PWSlabPlan, ...] | None = None
    csr_chunks: tuple[_PWCSRChunkPlan, ...] | None = None
    sym_real_mats_dev: tuple[cla.Array, ...] | None = None
    active_slice: tuple[int, int] | None = None


@dataclass(frozen=True)
class _OctantLevelMap:
    """Per-octant child/parent index arrays at a tree level."""

    level: int
    slot_children_dev: tuple[cla.Array | None, ...]
    slot_parents_dev: tuple[cla.Array | None, ...]
    shared_parents_dev: cla.Array | None = None
    shared_parents_slice: tuple[int, int] | None = None
    oct_children_dev: cla.Array | None = None


def _upload_split_neighbors(
    queue: cl.CommandQueue | None,
    nbr_list: list[np.ndarray],
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Split sentinel ``-1`` neighbor arrays on host and upload ``(safe_idx, has_nbr)``."""
    safe_devs, has_devs = [], []
    for arr in nbr_list:
        safe_h, has_h = split_neighbor_sentinels(arr)
        safe_devs.append(_upload_host(queue, safe_h))
        has_devs.append(_upload_host(queue, has_h))
    return tuple(safe_devs), tuple(has_devs)


def _upload_pair_sids_1d(
    queue: cl.CommandQueue | None, pair_sids: np.ndarray, dim: int
) -> tuple[Any, ...]:
    """Split 2D ``(n_pairs, dim)`` shift IDs into ``dim`` contiguous 1D device arrays."""
    if pair_sids.shape[0] == 0:
        empty_i32 = _const_i32_dev(queue, ())
        return tuple(empty_i32 for _ in range(dim))
    return tuple(
        _upload_host(queue, np.ascontiguousarray(pair_sids[:, ax], dtype=np.int32))
        for ax in range(dim)
    )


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
        return np.ascontiguousarray(-np.cos((2.0 * j + 1.0) * math.pi / (2.0 * n_proxy)))
    if basis == "chebyshev_lobatto":
        if n_proxy == 1:
            return np.zeros(1, dtype=np.float64)
        j = np.arange(n_proxy, dtype=np.float64)
        return np.ascontiguousarray(-np.cos(j * math.pi / (n_proxy - 1.0)))
    if basis == "legendre":
        return _cached_q_quad_1d(n_proxy)[0]
    raise ValueError(
        f"unknown proxy_basis={basis!r}; expected 'chebyshev', 'chebyshev_lobatto', or 'legendre'"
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
    """Build and cache float64 1D P2Proxy, Proxy2P, Refine, Coarsen, L2P, and P2L matrices."""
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
            ((psi_g * w_g[None, :]) @ phi_g.T) / q_weights_1d[None, :], dtype=np.float64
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
    m_coarsen = tuple(np.ascontiguousarray(mat.T, dtype=np.float64) for mat in m_refine)
    m_l2p = tuple(np.ascontiguousarray(mc @ m_p2proxy, dtype=np.float64) for mc in m_coarsen)
    m_p2l = tuple(np.ascontiguousarray(m_proxy2p @ mr, dtype=np.float64) for mr in m_refine)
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


def _normalize_kernel_eval(
    arr: np.ndarray, n_out: int, n_in: int, tail_shape: tuple[int, ...]
) -> np.ndarray:
    """Normalize kernel evaluation output to shape ``(n_out, n_in, *tail_shape)``."""
    arr = np.asarray(arr)
    if arr.shape == (n_out, n_in, *tail_shape):
        return np.ascontiguousarray(arr)
    if n_out == 1 and n_in == 1 and arr.shape == tail_shape:
        return np.ascontiguousarray(arr.reshape(1, 1, *tail_shape))
    if arr.shape == (*tail_shape, n_out, n_in):
        return np.ascontiguousarray(np.moveaxis(arr, (-2, -1), (0, 1)))
    raise ValueError(
        f"kernel returned shape {arr.shape}; expected "
        f"{(n_out, n_in, *tail_shape)} (or {tail_shape} for scalar)"
    )


def _resolve_plan_sigma(
    plan: DMKPlanSpec, level: int, box_extent: float | None = None
) -> float:
    """Extract splitting scale :math:`\\sigma_\\ell` for *level* from *plan*."""
    _ = box_extent
    if level == 0:
        return float(plan.root_level.sigma_fine)
    if level - 1 < len(plan.diff_levels):
        return float(plan.diff_levels[level - 1].sigma_fine)
    return float(plan.root_level.sigma_fine) * (0.5**level)


def _resolve_plan_pw_grid(
    plan: DMKPlanSpec,
    dim: int,
    level: int,
    box_extent: float,
    *,
    is_root: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(k_1d, w_1d, window_radius)`` for a root or difference level."""
    if is_root:
        if not math.isclose(
            float(plan.root_extent), float(box_extent), rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                f"DMK plan root_extent ({float(plan.root_extent)!r}) does not match "
                f"tree root_extent ({float(box_extent)!r})"
            )
        lvl = plan.root_level
        r_trunc = math.sqrt(dim) * float(box_extent)
    else:
        lvl = plan.diff_levels[level]
        if not math.isclose(
            float(lvl.box_extent), float(box_extent), rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                f"DMK plan level {level} box_extent ({float(lvl.box_extent)!r}) does not "
                f"match tree box_extent ({float(box_extent)!r})"
            )
        r_trunc = 0.0
    return (
        np.asarray(lvl.k_1d, dtype=np.float64),
        np.asarray(lvl.w_1d, dtype=np.float64) / (2.0 * math.pi),
        r_trunc,
    )


def _default_workspace_bytes(queue: cl.CommandQueue | None) -> int:
    """Choose a portable device-scaled default DMK workspace budget (bytes)."""
    dev = getattr(queue, "device", None)
    if dev is None:
        return 256 << 20
    cl, _ = _require_pyopencl()
    gmem = int(getattr(dev, "global_mem_size", 0))
    max_alloc = int(getattr(dev, "max_mem_alloc_size", 0))
    is_gpu = bool(dev.type & cl.device_type.GPU)
    if is_gpu:
        target = max(256 << 20, min(gmem // 6, 8 << 30)) if gmem > 0 else (256 << 20)
        if max_alloc > 0:
            target = min(max_alloc // 2, target)
    else:
        target = max(512 << 20, min(gmem // 16, 4 << 30)) if gmem > 0 else (512 << 20)
        if max_alloc > 0:
            target = min(max_alloc // 4, target)
    return max(1 << 20, int(target))


def _build_leaf_gather_indices(
    tree_sources: np.ndarray,
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_source_starts: np.ndarray,
    box_source_counts: np.ndarray,
    root_extent: float,
    q_nodes_1d: np.ndarray,
    *,
    order: str = "C",
    check_unique: bool = False,
) -> np.ndarray:
    """Build ``(n_leaves, n_q)`` int64 gather indices mapping points to tensor order."""
    dim = int(tree_sources.shape[0])
    q_order = int(q_nodes_1d.size)
    n_q = q_order**dim
    n_leaves = int(leaf_boxes.size)
    if n_leaves == 0:
        return np.empty((0, n_q), dtype=np.int64)

    counts = box_source_counts[leaf_boxes]
    bad = np.flatnonzero(counts != n_q)
    if bad.size > 0:
        i0 = int(bad[0])
        raise ValueError(
            f"leaf box {int(leaf_boxes[i0])} has {int(counts[i0])} points, "
            f"expected q_order**dim = {n_q}"
        )

    gather_idx = np.empty((n_leaves, n_q), dtype=np.int64)
    strides = np.array(
        [q_order**ax if order == "F" else q_order ** (dim - 1 - ax) for ax in range(dim)],
        dtype=np.int64,
    )
    begs = box_source_starts[leaf_boxes].astype(np.int64, copy=False)
    leaf_extents = root_extent * np.exp2(-box_levels[leaf_boxes].astype(np.float64))
    q_range = np.arange(n_q, dtype=np.int64)[None, :]

    chunk_size = max(1, min(n_leaves, (64 * 1024 * 1024) // max(1, n_q * q_order * 8)))
    for c0 in range(0, n_leaves, chunk_size):
        c1 = min(n_leaves, c0 + chunk_size)
        nc = c1 - c0
        sub_leaves = leaf_boxes[c0:c1]
        raw_idx = begs[c0:c1, None] + q_range
        inv_half_ext = (2.0 / leaf_extents[c0:c1])[:, None]
        centers = box_centers[:, sub_leaves]

        local_flat = np.zeros((nc, n_q), dtype=np.int64)
        for ax in range(dim):
            ref_ax = (tree_sources[ax, raw_idx] - centers[ax, :, None]) * inv_half_ext
            diffs = np.abs(ref_ax[:, :, None] - q_nodes_1d[None, None, :])
            idx_ax = np.argmin(diffs, axis=2)
            min_diffs = np.take_along_axis(diffs, idx_ax[:, :, None], axis=2)[:, :, 0]
            if float(np.max(min_diffs)) > 1e-6:
                bid = int(sub_leaves[int(np.argmax(np.max(min_diffs, axis=1)))])
                raise ValueError(
                    f"leaf box {bid} points do not lie on the {q_order}-point "
                    "tensor-product Gauss-Legendre grid"
                )
            local_flat += idx_ax * strides[ax]

        if check_unique:
            seen = np.zeros((nc, n_q), dtype=bool)
            seen[np.arange(nc, dtype=np.int64)[:, None], local_flat] = True
            if not bool(np.all(seen)):
                bid = int(sub_leaves[int(np.flatnonzero(~np.all(seen, axis=1))[0])])
                raise ValueError(
                    f"leaf box {bid} contains duplicate or missing nodes on the "
                    f"{q_order}-point tensor-product Gauss-Legendre grid"
                )

        order_chunk = np.empty((nc, n_q), dtype=np.int64)
        order_chunk[np.arange(nc, dtype=np.int64)[:, None], local_flat] = raw_idx
        gather_idx[c0:c1] = order_chunk

    return np.ascontiguousarray(gather_idx, dtype=np.int64)


def _try_build_leaf_gather_indices_device(
    queue: cl.CommandQueue | None,
    tree: Any,
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_source_starts: np.ndarray,
    box_source_counts: np.ndarray,
    root_extent: float,
    q_nodes_1d: np.ndarray,
    *,
    n_pts: int,
    idx_dtype: np.dtype,
    transform: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fast gather-index builder for uniform intra-leaf ordering.

    Uses a host NumPy fast path for small trees (``n_leaves < 1024``) to avoid
    OpenCL compile/launch latency during setup, and verifies on device for large
    trees so particle coordinates never touch host memory.
    """
    _ = idx_dtype
    if queue is None:
        return None
    _, cla = _require_pyopencl()
    dim = int(box_centers.shape[0])
    q_order = int(q_nodes_1d.size)
    n_q = q_order**dim
    n_leaves = int(leaf_boxes.size)
    if n_leaves == 0 or n_leaves * n_q != int(n_pts):
        return None
    if len(tree.sources) != dim or not all(
        isinstance(c, cla.Array) and c.flags.c_contiguous for c in tree.sources
    ):
        return None

    if np.any(box_source_counts[leaf_boxes] != n_q):
        return None

    begs = box_source_starts[leaf_boxes].astype(np.int64, copy=False)
    if np.any((begs < 0) | ((begs % n_q) != 0)):
        return None
    leaf_blocks = (begs // n_q).astype(np.int64, copy=False)
    if int(leaf_blocks.max()) >= n_leaves:
        return None
    seen_blk = np.zeros(n_leaves, dtype=bool)
    seen_blk[leaf_blocks] = True
    if not bool(np.all(seen_blk)):
        return None

    # Small-tree host NumPy fast path: download all n_pts once (tiny) and avoid
    # OpenCL kernel compile/launch overhead during setup.
    use_host_fast = n_leaves < _SMALL_TREE_LEAF_THRESHOLD
    src_host_axes = (
        [
            np.asarray(tree.sources[ax].with_queue(queue).get(queue=queue), dtype=np.float64)
            for ax in range(dim)
        ]
        if use_host_fast
        else None
    )

    bid0, beg0 = int(leaf_boxes[0]), int(begs[0])
    inv_h0 = 2.0 / (float(root_extent) * (0.5 ** int(box_levels[bid0])))
    strides = np.array([q_order ** (dim - 1 - ax) for ax in range(dim)], dtype=np.int64)
    local_flat0 = np.zeros(n_q, dtype=np.int64)
    idx_axes0: list[np.ndarray] = []
    for ax in range(dim):
        if src_host_axes is not None:
            pts0_ax = src_host_axes[ax][beg0 : beg0 + n_q]
        else:
            pts0_ax = np.asarray(
                tree.sources[ax].with_queue(queue)[beg0 : beg0 + n_q].get(queue=queue),
                dtype=np.float64,
            )
        ref_ax = (pts0_ax - float(box_centers[ax, bid0])) * inv_h0
        diffs = np.abs(ref_ax[:, None] - q_nodes_1d[None, :])
        idx_ax = np.argmin(diffs, axis=1)
        if float(np.max(diffs[np.arange(n_q), idx_ax])) > 1e-6:
            return None
        local_flat0 += idx_ax * strides[ax]
        idx_axes0.append(idx_ax)

    seen_q = np.zeros(n_q, dtype=bool)
    seen_q[local_flat0] = True
    if not bool(np.all(seen_q)):
        return None

    perm0 = np.empty(n_q, dtype=np.int64)
    perm0[local_flat0] = np.arange(n_q, dtype=np.int64)
    ref_nodes_nd = np.stack([q_nodes_1d[idx_axes0[ax][perm0]] for ax in range(dim)], axis=0)
    leaf_inv_half = 2.0 / (root_extent * np.exp2(-box_levels[leaf_boxes].astype(np.float64)))

    if src_host_axes is not None:
        for ax in range(dim):
            src_2d = src_host_axes[ax].reshape(n_leaves, n_q)
            err = (
                (src_2d[leaf_blocks][:, perm0] - box_centers[ax, leaf_boxes][:, None])
                * leaf_inv_half[:, None]
                - ref_nodes_nd[ax][None, :]
            )
            if float(np.max(np.abs(err))) > 1e-6:
                return None
    else:
        leaf_inv_half_ext_dev = cla.to_device(
            queue, np.ascontiguousarray(leaf_inv_half, dtype=np.float64)
        )
        leaf_block_dev = cla.to_device(
            queue, np.ascontiguousarray(leaf_blocks, dtype=np.int32)
        )
        perm0_i32_dev = cla.to_device(queue, np.ascontiguousarray(perm0, dtype=np.int32))
        for ax in range(dim):
            src_ax_2d = tree.sources[ax].with_queue(queue).reshape(n_leaves, n_q)
            leaf_center_ax_dev = cla.to_device(
                queue, np.ascontiguousarray(box_centers[ax, leaf_boxes], dtype=np.float64)
            )
            ref_ax_dev = cla.to_device(queue, np.ascontiguousarray(ref_nodes_nd[ax]))
            bad_dev, evt = dmk_verify_uniform_leaf_axis(
                queue,
                src_ax_2d,
                leaf_block_dev,
                perm0_i32_dev,
                leaf_center_ax_dev,
                leaf_inv_half_ext_dev,
                ref_ax_dev,
                tol=1e-6,
                transform=transform,
            )
            evt.wait()
            if bool(np.any(bad_dev.get(queue=queue) != 0)):
                return None

    return perm0, local_flat0, leaf_blocks.astype(np.int32, copy=False), begs


def _find_colleagues_at_level(
    level_boxes: np.ndarray,
    box_centers: np.ndarray,
    is_leaf: np.ndarray,
    box_extent: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric Rule-B colleague CSR for *level_boxes* (vectorized NumPy)."""
    dim = int(box_centers.shape[0])
    n_lev = int(level_boxes.size)
    empty = (
        np.empty(0, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty((0, dim), dtype=np.int32),
    )
    if n_lev == 0 or bool(np.all(is_leaf[level_boxes])):
        return empty

    lev_is_leaf = is_leaf[level_boxes]
    centers = box_centers[:, level_boxes].T
    origin = np.min(centers, axis=0)
    grid_idx = np.rint((centers - origin[None, :]) / box_extent).astype(np.int64)
    spans = np.max(grid_idx, axis=0) + 3
    strides = np.empty(dim, dtype=np.int64)
    st = 1
    for ax in range(dim - 1, -1, -1):
        strides[ax] = st
        st *= int(spans[ax])
    keys = (grid_idx + 1) @ strides
    sort_ord = np.argsort(keys)
    sorted_keys = keys[sort_ord]

    offsets = (
        np.array(np.meshgrid(*([(-1, 0, 1)] * dim), indexing="ij"), dtype=np.int64)
        .reshape(dim, -1)
        .T
    )
    pos_all = np.arange(n_lev, dtype=np.int32)
    tol = 1.01 * box_extent
    t_parts, s_parts, sid_parts = [], [], []

    for off in offsets:
        q_keys = keys - int(off @ strides)
        idx = np.searchsorted(sorted_keys, q_keys)
        in_b = idx < n_lev
        safe_idx = np.where(in_b, idx, 0)
        matched = in_b & (sorted_keys[safe_idx] == q_keys)
        if not bool(np.any(matched)):
            continue
        pos_t = pos_all[matched]
        pos_s = sort_ord[safe_idx[matched]].astype(np.int32, copy=False)
        keep = ~(lev_is_leaf[pos_t] & lev_is_leaf[pos_s])
        if not bool(np.any(keep)):
            continue
        pos_t, pos_s = pos_t[keep], pos_s[keep]
        geo_ok = np.max(np.abs(centers[pos_t] - centers[pos_s]), axis=1) <= tol
        if not bool(np.all(geo_ok)):
            pos_t, pos_s = pos_t[geo_ok], pos_s[geo_ok]
        if pos_t.size == 0:
            continue
        t_parts.append(pos_t)
        s_parts.append(pos_s)
        sid_parts.append(np.broadcast_to((off + 1).astype(np.int32), (pos_t.size, dim)))

    if not t_parts:
        return empty

    t_arr, s_arr = np.concatenate(t_parts), np.concatenate(s_parts)
    sid_arr = np.concatenate(sid_parts, axis=0)
    active_pos = np.unique(np.concatenate([t_arr, s_arr]))
    n_active = int(active_pos.size)
    pos_to_act = np.full(n_lev, -1, dtype=np.int32)
    pos_to_act[active_pos] = np.arange(n_active, dtype=np.int32)

    t_act = pos_to_act[t_arr]
    order = np.argsort(t_act, kind="stable")
    t_act = t_act[order]
    s_act = np.ascontiguousarray(pos_to_act[s_arr][order], dtype=np.int32)
    sid_arr = np.ascontiguousarray(sid_arr[order], dtype=np.int32)

    counts = np.bincount(t_act, minlength=n_active).astype(np.int32)
    csr_starts = np.empty(n_active + 1, dtype=np.int32)
    csr_starts[0] = 0
    np.cumsum(counts, out=csr_starts[1:])
    return np.ascontiguousarray(level_boxes[active_pos], dtype=np.int32), csr_starts, s_act, sid_arr


def _build_cartesian_neighbors(
    spans: tuple[int, ...],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build per-axis ``(nbr_minus, nbr_plus)`` arrays for a C-ordered Cartesian grid."""
    dim = len(spans)
    n_total = int(math.prod(spans))
    strides = [int(math.prod(spans[a + 1 :])) for a in range(dim)]
    idx = np.arange(n_total, dtype=np.int32)
    nbr_minus, nbr_plus = [], []
    for ax in range(dim):
        st, sp = strides[ax], spans[ax]
        coord = (idx // st) % sp
        nbr_minus.append(np.ascontiguousarray(np.where(coord > 0, idx - st, -1), dtype=np.int32))
        nbr_plus.append(np.ascontiguousarray(np.where(coord + 1 < sp, idx + st, -1), dtype=np.int32))
    return nbr_minus, nbr_plus


def _try_build_directional_neighbors(
    active_boxes: np.ndarray,
    box_centers: np.ndarray,
    is_leaf: np.ndarray,
    box_extent: float,
) -> tuple[np.ndarray, tuple[int, ...], list[np.ndarray], list[np.ndarray]] | None:
    """Build C-ordered Cartesian grid metadata if *active_boxes* form a complete non-leaf lattice."""
    n_active = int(active_boxes.size)
    if n_active <= 1 or np.any(is_leaf[active_boxes]):
        return None
    dim = int(box_centers.shape[0])
    centers = box_centers[:, active_boxes].T
    origin = np.min(centers, axis=0)
    coords = np.rint((centers - origin[None, :]) / box_extent).astype(np.int64)
    if np.max(np.abs((centers - origin[None, :]) - coords * box_extent)) > 1e-4 * box_extent:
        return None
    spans = tuple(int(s) for s in (np.max(coords, axis=0) + 1))
    if int(math.prod(spans)) != n_active:
        return None
    strides = np.array([int(math.prod(spans[a + 1 :])) for a in range(dim)], dtype=np.int64)
    flat_keys = coords @ strides
    if np.unique(flat_keys).size != n_active:
        return None
    ordered_active = np.ascontiguousarray(active_boxes[np.argsort(flat_keys, kind="stable")], dtype=np.int32)
    nbr_minus, nbr_plus = _build_cartesian_neighbors(spans)
    return ordered_active, spans, nbr_minus, nbr_plus


def _try_hermitian_halfspace_axis(
    k_1d: np.ndarray,
    w_1d: np.ndarray,
    *,
    is_complex: bool,
    dim: int,
    n_out: int,
    n_in: int,
    eval_probe: Callable[[tuple[np.ndarray, ...]], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k_last, w_last)`` sliced to the Hermitian half-space when exact."""
    n_pw = int(k_1d.size)
    if is_complex or n_pw < 3 or not (
        np.allclose(k_1d, -k_1d[::-1], atol=1e-12, rtol=1e-12)
        and np.allclose(w_1d, w_1d[::-1], atol=1e-12, rtol=1e-12)
    ):
        return k_1d, w_1d

    k_scale = float(k_1d[-1]) if float(k_1d[-1]) > 0.0 else 1.0
    p_vecs = np.array(
        [[(0.25 + 0.17 * a + 0.21 * j) * k_scale for j in range(3)] for a in range(dim)],
        dtype=np.float64,
    )
    s_pos = _normalize_kernel_eval(eval_probe(tuple(p_vecs)), n_out, n_in, (3,))
    s_neg = _normalize_kernel_eval(eval_probe(tuple(-p_vecs)), n_out, n_in, (3,))
    if np.iscomplexobj(s_pos) and float(np.max(np.abs(np.imag(s_pos)))) > 1e-12 * max(
        float(np.max(np.abs(s_pos))), 1.0
    ):
        return k_1d, w_1d
    if not np.allclose(s_pos, s_neg, atol=1e-12, rtol=1e-11):
        return k_1d, w_1d

    mid = n_pw // 2
    if n_pw % 2 == 1 and abs(float(k_1d[mid])) <= 1e-14 * max(k_scale, 1.0):
        w_half = np.ascontiguousarray(w_1d[mid:], dtype=np.float64).copy()
        w_half[1:] *= 2.0
        return np.ascontiguousarray(k_1d[mid:], dtype=np.float64), w_half
    if n_pw % 2 == 0 and float(k_1d[mid]) > 0.0:
        return (
            np.ascontiguousarray(k_1d[mid:], dtype=np.float64),
            np.ascontiguousarray(2.0 * w_1d[mid:], dtype=np.float64),
        )
    return k_1d, w_1d


def _build_list1_leaf_pairs(
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    root_extent: float,
    trav: Any | None,
    queue: cl.CommandQueue | None = None,
) -> list[tuple[int, int]]:
    """Return all List 1 leaf pairs ``(leaf_pos_t, leaf_pos_s)``."""
    n_leaves = int(leaf_boxes.size)
    box_to_leaf = np.full(int(box_levels.size), -1, dtype=np.int32)
    box_to_leaf[leaf_boxes] = np.arange(n_leaves, dtype=np.int32)

    if trav is not None:
        tboxes = to_host(queue, trav.target_boxes).astype(np.int32)
        starts = to_host(queue, trav.neighbor_source_boxes_starts).astype(np.int64)
        lists = to_host(queue, trav.neighbor_source_boxes_lists).astype(np.int32)
        pairs: list[tuple[int, int]] = []
        for idx, tb in enumerate(tboxes.tolist()):
            lt = int(box_to_leaf[tb])
            if lt < 0:
                continue
            for sb in lists[int(starts[idx]) : int(starts[idx + 1])].tolist():
                ls = int(box_to_leaf[sb])
                if ls >= 0:
                    pairs.append((lt, ls))
        return pairs

    if n_leaves == 0:
        return []
    centers = box_centers[:, leaf_boxes].T
    dim = int(centers.shape[1])
    leaf_levs = box_levels[leaf_boxes].astype(np.int32)
    extents = root_extent * np.exp2(-leaf_levs.astype(np.float64))
    root_origin = box_centers[:, 0] - 0.5 * root_extent

    grid_by_lev: dict[int, dict[tuple[int, ...], int]] = {}
    leaves_by_lev: dict[int, list[int]] = {}
    coords_all: list[tuple[int, ...]] = []
    for lt in range(n_leaves):
        lev = int(leaf_levs[lt])
        coord = tuple(
            int(math.floor((centers[lt, a] - root_origin[a]) / float(extents[lt])))
            for a in range(dim)
        )
        coords_all.append(coord)
        grid_by_lev.setdefault(lev, {})[coord] = lt
        leaves_by_lev.setdefault(lev, []).append(lt)

    same_offsets = list(itertools.product((-1, 0, 1), repeat=dim))
    fine_offsets = list(itertools.product((-1, 0, 1, 2), repeat=dim))
    levels_present = sorted(grid_by_lev)

    pairs = []
    for lt in range(n_leaves):
        lev_t, ext_t, c_t, coord_t = int(leaf_levs[lt]), float(extents[lt]), centers[lt], coords_all[lt]
        for lev_s in levels_present:
            g_s = grid_by_lev[lev_s]
            ext_s = float(root_extent * (0.5**lev_s))
            thresh = 0.5 * (ext_t + ext_s) + 1e-10 * min(ext_t, ext_s)
            if lev_s == lev_t:
                cands = (g_s.get(tuple(coord_t[a] + off[a] for a in range(dim))) for off in same_offsets)
            elif lev_s == lev_t - 1:
                p_coord = tuple(coord_t[a] >> 1 for a in range(dim))
                cands = (g_s.get(tuple(p_coord[a] + off[a] for a in range(dim))) for off in same_offsets)
            elif lev_s == lev_t + 1:
                cands = (g_s.get(tuple((coord_t[a] << 1) + off[a] for a in range(dim))) for off in fine_offsets)
            else:
                cands = iter(leaves_by_lev[lev_s])
            for ls in cands:
                if ls is not None and float(np.max(np.abs(centers[ls] - c_t))) <= thresh:
                    pairs.append((lt, ls))
    return pairs


def _dedup_shared_parent_devs(
    pa_hosts: list[np.ndarray | None], pa_devs: list[cla.Array | None]
) -> cla.Array | None:
    """Return shared parent-slot device array if all active octants share identical parents."""
    active = [(idx, arr) for idx, arr in enumerate(pa_hosts) if arr is not None]
    if len(active) < 2:
        return None
    first_idx, first_pa = active[0]
    if not all(np.array_equal(first_pa, arr) for _, arr in active[1:]):
        return None
    shared = pa_devs[first_idx]
    for idx, _ in active[1:]:
        pa_devs[idx] = shared
    return shared


class DMKBoxTreeSolver:
    """Device-resident multilevel DMK solver on a Volumential boxtree.

    Evaluates scalar (Laplace, Yukawa, Helmholtz) and vector/dyadic (Stokes,
    Maxwell) potentials across uniform or 2:1 graded adaptive 2D/3D boxtrees
    with optional precision-adaptive FP32/FP16/mixed execution and memory-bounded
    leaf streaming and plane-wave slab/CSR chunking.
    """

    def __init__(
        self,
        queue: cl.CommandQueue | None,
        tree: Any,
        kernel: DMKKernelProtocol,
        plan: DMKPlanSpec,
        *,
        trav: Any | None = None,
        q_order: int | None = None,
        n_proxy: int | None = None,
        transform: str = "auto",
        local_evaluator: Callable[..., Any] | None = None,
        exclude_self: bool = True,
        volume_projection: bool = False,
        dtype: np.dtype | type = np.float64,
        precision: str | None = None,
        precision_policy: PrecisionPolicy | None = None,
        return_work_dtype: bool = False,
        trace_precision: bool = False,
        max_workspace_bytes: int | None = None,
        backend: str | None = None,
        use_native_c: bool = False,
    ) -> None:
        self.backend = normalize_cpu_backend(backend, use_native_c=use_native_c)
        if self.backend == "loopty-c" and not native_c_available():
            raise NativeCUnavailableError(
                "DMKBoxTreeSolver(backend='loopty-c') requires a working C99 compiler; "
                "install gcc/clang or use backend='opencl'."
            )
        if self.backend == "opencl":
            cl, cla = _require_pyopencl()
            cl_tools = _require_pyopencl_tools()
            if queue is None:
                raise ValueError(
                    "DMKBoxTreeSolver(backend='opencl') requires an OpenCL command queue; "
                    "pass queue=... or use backend='loopty-c'."
                )
        elif queue is not None:
            cl, cla = _require_pyopencl()
            cl_tools = _require_pyopencl_tools()
        else:
            cl = cla = cl_tools = None
        self.queue: Any = queue
        self.tree = tree
        self.trav = trav
        self.kernel = kernel
        self.plan = plan
        self.transform = transform
        self.local_evaluator = local_evaluator
        self.exclude_self = bool(exclude_self)
        self.volume_projection = bool(volume_projection)
        self.return_work_dtype = bool(return_work_dtype)
        self.trace_precision = bool(trace_precision)
        self.precision_policy: PrecisionPolicy = (
            DEFAULT_PRECISION_POLICY if precision_policy is None else precision_policy
        )
        self.last_precision_trace: PrecisionTrace | None = None
        self._last_safety_margin: float | None = None
        self._fp64_trace_ref_solver: DMKBoxTreeSolver | None = None
        self._fp32_fallback_solver: DMKBoxTreeSolver | None = None
        self._user_max_workspace_bytes = max_workspace_bytes

        if max_workspace_bytes is None:
            resolved_ws = _default_workspace_bytes(queue)
        else:
            if int(max_workspace_bytes) < 1:
                raise ValueError(f"max_workspace_bytes must be >= 1, got {max_workspace_bytes!r}")
            resolved_ws = int(max_workspace_bytes)
        if queue is not None:
            assert cl is not None and cl_tools is not None
            if bool(
                getattr(queue, "properties", 0)
                & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE
            ):
                raise ValueError(
                    "DMKBoxTreeSolver requires an in-order OpenCL command queue "
                    "(OUT_OF_ORDER_EXEC_MODE_ENABLE is not supported with ImmediateAllocator)"
                )
            self._mem_pool: Any = cl_tools.MemoryPool(cl_tools.ImmediateAllocator(queue))
        else:
            self._mem_pool = None
        self.max_workspace_bytes = resolved_ws

        self.dim = int(kernel.dim)
        self.n_in = int(kernel.n_in)
        self.n_out = int(kernel.n_out)
        self.is_complex = bool(kernel.is_complex)

        legacy_dt = None
        if precision is None:
            legacy_dt = np.dtype(dtype)
            if legacy_dt not in (np.dtype(np.float32), np.dtype(np.float64)):
                raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        self.precision_report: PrecisionReport = resolve_precision(
            precision,
            eps=float(getattr(plan, "eps", 1e-7)),
            has_fp16=device_supports_fp16(getattr(queue, "device", None)),
            dtype=legacy_dt,
            is_complex=self.is_complex,
            policy=self.precision_policy,
        )
        self.precision_mode = self.precision_report.resolved
        self.real_dtype = self.precision_report.work_real_dtype
        self.complex_dtype = self.precision_report.work_complex_dtype
        self.proxy_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        self.output_accum_dtype = (
            np.dtype(np.complex128 if self.is_complex else np.float64)
            if self.precision_mode == "mixed"
            else self.proxy_dtype
        )
        self._use_fp16_storage = self.precision_mode == "fp16" and not self.is_complex
        self._root_slot_dev: Any = (
            np.zeros(1, dtype=np.int32)
            if queue is None
            else cla.to_device(queue, np.zeros(1, dtype=np.int32))
        )

        self.root_extent = float(tree.root_extent)
        box_levels = to_host(queue, tree.box_levels).astype(np.int32)
        n_boxes = int(box_levels.size)
        box_centers = to_host(queue, tree.box_centers)[:, :n_boxes].astype(np.float64)
        box_child_ids = to_host(queue, tree.box_child_ids)[:, :n_boxes].astype(np.int32)
        box_source_starts = to_host(queue, tree.box_source_starts).astype(np.int64)
        box_source_counts = to_host(queue, tree.box_source_counts_nonchild).astype(np.int32)
        if box_centers.shape[0] != self.dim:
            raise ValueError(f"tree dimension {box_centers.shape[0]} != kernel.dim {self.dim}")

        self.n_boxes = n_boxes
        self.max_level = int(np.max(box_levels)) if n_boxes > 0 else 0
        self.box_levels_host = box_levels
        self.box_centers_host = box_centers
        self.is_leaf_host = np.all(box_child_ids == 0, axis=0)
        self.leaf_boxes_host = np.flatnonzero(self.is_leaf_host).astype(np.int32)
        self.n_leaves = int(self.leaf_boxes_host.size)

        self._tree_sources_host_cache: np.ndarray | None = None
        self._user_source_ids_host_cache: np.ndarray | None = None
        self._sorted_target_ids_host_cache: np.ndarray | None = None
        self.n_pts = int(getattr(tree, "nsources", len(tree.sources[0])))

        if q_order is None:
            if self.n_leaves == 0:
                raise ValueError("tree has no leaf boxes")
            n_q0 = int(box_source_counts[self.leaf_boxes_host[0]])
            q_guess = round(n_q0 ** (1.0 / self.dim))
            if q_guess**self.dim != n_q0:
                raise ValueError(
                    f"leaf point count {n_q0} is not a {self.dim}D tensor power; pass q_order explicitly"
                )
            q_order = q_guess
        self.q_order = int(q_order)
        self.n_q = self.q_order**self.dim
        self._leaf_idx_dtype = np.dtype(np.int32 if self.n_pts < (1 << 31) else np.int64)

        q_nodes_1d, q_weights_1d = _cached_q_quad_1d(self.q_order)
        self._leaf_gather_idx_host_cache: np.ndarray | None = None
        self._leaf_gather_idx_dev_cache: cla.Array | None = None
        self._uniform_leaf_meta = _try_build_leaf_gather_indices_device(
            queue, tree, self.leaf_boxes_host, box_centers, box_levels,
            box_source_starts, box_source_counts, self.root_extent, q_nodes_1d,
            n_pts=self.n_pts, idx_dtype=self._leaf_idx_dtype, transform=self.transform,
        )
        if self._uniform_leaf_meta is None:
            self._leaf_gather_idx_host_cache = _build_leaf_gather_indices(
                self.tree_sources_host, self.leaf_boxes_host, box_centers, box_levels,
                box_source_starts, box_source_counts, self.root_extent, q_nodes_1d,
            )
        self._user_source_ids_dev_cache: cla.Array | None = None
        self._sorted_target_ids_dev_cache: cla.Array | None = None
        self.leaf_boxes_dev = _upload_host(queue, self.leaf_boxes_host)

        self.sigma_levels: list[float] = [
            _resolve_plan_sigma(plan, lev, self.root_extent * (0.5**lev))
            for lev in range(self.max_level + 1)
        ]

        self.n_proxy = int(self._select_n_proxy(kernel, plan) if n_proxy is None else n_proxy)
        self.proxy_basis = "chebyshev"
        self.proxy_nodes_host = _proxy_nodes_1d(self.n_proxy, self.proxy_basis)

        self._init_1d_transfer_mats(queue, q_weights_1d, box_levels)

        self.root_pw_plan = self._build_root_pw_plan(queue, self.proxy_nodes_host)
        raw_diff_plans = [
            self._build_diff_pw_plan(queue, lev, self.proxy_nodes_host)
            for lev in range(self.max_level)
        ]

        needs_proxy = (~self.is_leaf_host).copy()
        if self.n_boxes > 0:
            needs_proxy[0] = True
        for lp_plan in raw_diff_plans:
            if lp_plan.n_active > 0:
                needs_proxy[lp_plan.active_boxes_host] = True

        self.proxy_boxes_host = np.flatnonzero(needs_proxy).astype(np.int32)
        self.n_proxy_boxes = int(self.proxy_boxes_host.size)
        box_to_proxy_slot = np.full(self.n_boxes, -1, dtype=np.int32)
        box_to_proxy_slot[self.proxy_boxes_host] = np.arange(self.n_proxy_boxes, dtype=np.int32)
        self.box_to_proxy_slot_host = box_to_proxy_slot

        self._init_octant_and_leaf_maps(
            queue, box_levels, box_centers, box_child_ids, box_to_proxy_slot
        )
        self._init_proxy_shards(queue)

        if self._user_max_workspace_bytes is None and queue is not None:
            assert cl is not None
            dev = getattr(queue, "device", None)
            if dev is not None and bool(dev.type & cl.device_type.GPU):
                gmem = int(getattr(dev, "global_mem_size", 0))
                if gmem > 0:
                    headroom = int(0.85 * gmem) - self._estimate_persistent_device_bytes(raw_diff_plans)
                    if headroom < self.max_workspace_bytes:
                        self.max_workspace_bytes = max(1 << 20, int(0.8 * max(0, headroom)))

        self.diff_pw_plans: list[Any] = [
            self._finalize_pw_plan(queue, lp_plan, box_to_proxy_slot)
            for lp_plan in raw_diff_plans
        ]

        w_zero = [self.root_pw_plan.zero_val_host.copy()]
        for lev in range(self.max_level):
            w_zero.append(w_zero[-1] + self.diff_pw_plans[lev].zero_val_host)
        self.w_smooth_at_zero: list[np.ndarray] = w_zero

        self._list1_leaf_pairs_cache: list[tuple[int, int]] | None = (
            None
            if self.local_evaluator is not None
            else _build_list1_leaf_pairs(
                self.leaf_boxes_host, box_centers, box_levels, self.root_extent, trav, queue=queue
            )
        )

    def _select_n_proxy(self, kernel: DMKKernelProtocol, plan: DMKPlanSpec) -> int:
        """Select minimal Chebyshev proxy order satisfying the plan's accuracy tolerance."""
        import scipy.special as sp

        from volumential.dmk.kernels import DMKKernel

        use_radial_env = isinstance(kernel, DMKKernel)
        level_profiles: list[tuple[np.ndarray, np.ndarray]] = []

        def _add_profile(b_ext: float, k1: np.ndarray, eval_fn: Callable[[tuple[np.ndarray, ...]], np.ndarray]) -> None:
            k_pos = np.abs(k1[k1 >= 0.0])
            if use_radial_env:
                kg = tuple(k_pos if a == 0 else np.zeros_like(k_pos) for a in range(self.dim))
                s_raw = _normalize_kernel_eval(eval_fn(kg), self.n_out, self.n_in, (k_pos.size,))
                s_env = np.max(np.abs(s_raw), axis=(0, 1))
                env = s_env / max(float(np.max(s_env)) if s_env.size else 1.0, 1e-300)
            else:
                env = np.ones_like(k_pos)
            level_profiles.append((0.5 * b_ext * k_pos, env))

        b0 = float(self.root_extent)
        k1_r, _, win_r = _resolve_plan_pw_grid(plan, self.dim, 0, b0, is_root=True)
        _add_profile(b0, k1_r, lambda kg: kernel.eval_root_fourier(kg, self.sigma_levels[0], win_r))

        for lev in range(min(self.max_level, len(plan.diff_levels))):
            b_l = self.root_extent * (0.5**lev)
            k1_l, _, _ = _resolve_plan_pw_grid(plan, self.dim, lev, b_l, is_root=False)
            sf_l, sc_l = self.sigma_levels[lev + 1], self.sigma_levels[lev]
            _add_profile(b_l, k1_l, lambda kg, _sf=sf_l, _sc=sc_l: kernel.eval_diff_fourier(kg, _sf, _sc))

        lo = max(self.q_order, 4)
        proxy_tol = float(plan.eps) / (20.0 * self.dim)
        nonempty = [(om, env) for om, env in level_profiles if om.size > 0]
        if not nonempty:
            return lo

        def _ok(p_val: int) -> bool:
            return all(
                float(np.max(2.0 * np.abs(sp.jv(p_val, om)) * env)) <= proxy_tol
                for om, env in nonempty
            )

        if _ok(lo):
            return lo
        hi = lo
        while hi < 512 and not _ok(hi):
            lo = hi
            hi = min(512, hi * 2)
        if hi == 512 and not _ok(512):
            return 512
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _ok(mid):
                hi = mid
            else:
                lo = mid
        return hi

    def _init_1d_transfer_mats(
        self, queue: cl.CommandQueue | None, q_weights_1d: np.ndarray, box_levels: np.ndarray
    ) -> None:
        """Upload cached 1D P2Proxy/Proxy2P/Refine/Coarsen/L2P/P2L matrices and GL weights."""
        if queue is None:
            m_p2p_f64, m_p2q_f64, m_ref_f64, m_coa_f64, m_l2p_f64, m_p2l_f64 = (
                _cached_1d_transfer_mats(
                    self.q_order, self.n_proxy, self.proxy_basis, self.volume_projection
                )
            )
            dt = self.real_dtype
            m_p2p_dev: Any = np.ascontiguousarray(m_p2p_f64, dtype=dt)
            m_p2q_dev: Any = np.ascontiguousarray(m_p2q_f64, dtype=dt)
            m_ref: list[Any] = [np.ascontiguousarray(m, dtype=dt) for m in m_ref_f64]
            m_coa: list[Any] = [np.ascontiguousarray(m, dtype=dt) for m in m_coa_f64]
            m_l2p: list[Any] = [np.ascontiguousarray(m, dtype=dt) for m in m_l2p_f64]
            m_p2l: list[Any] = [np.ascontiguousarray(m, dtype=dt) for m in m_p2l_f64]
            self._m_ref_stack_dev: Any = np.ascontiguousarray(np.vstack(m_ref_f64), dtype=dt)
            self._m_coa_stack_dev: Any = np.ascontiguousarray(np.hstack(m_coa_f64), dtype=dt)
            self._m_l2p_stack_dev: Any = np.ascontiguousarray(np.hstack(m_l2p_f64), dtype=dt)
            self._m_p2l_stack_dev: Any = np.ascontiguousarray(np.vstack(m_p2l_f64), dtype=dt)
        else:
            bucket = _ctx_dev_bucket(queue)
            t_key = (
                "transfer_1d",
                self.q_order,
                self.n_proxy,
                self.proxy_basis,
                self.volume_projection,
                self.real_dtype.str,
            )
            cached = bucket.get(t_key)
            if cached is None:
                m_p2p_f64, m_p2q_f64, m_ref_f64, m_coa_f64, m_l2p_f64, m_p2l_f64 = (
                    _cached_1d_transfer_mats(
                        self.q_order, self.n_proxy, self.proxy_basis, self.volume_projection
                    )
                )
                dt = self.real_dtype
                m_ref_stack = np.ascontiguousarray(np.vstack(m_ref_f64), dtype=dt)
                m_coa_stack = np.ascontiguousarray(np.hstack(m_coa_f64), dtype=dt)
                m_l2p_stack = np.ascontiguousarray(np.hstack(m_l2p_f64), dtype=dt)
                m_p2l_stack = np.ascontiguousarray(np.vstack(m_p2l_f64), dtype=dt)
                cached = (
                    _upload_2d_with_t_cache(queue, np.ascontiguousarray(m_p2p_f64, dtype=dt)),
                    _upload_2d_with_t_cache(queue, np.ascontiguousarray(m_p2q_f64, dtype=dt)),
                    tuple(_upload_2d_with_t_cache(queue, np.ascontiguousarray(m, dtype=dt)) for m in m_ref_f64),
                    tuple(_upload_2d_with_t_cache(queue, np.ascontiguousarray(m, dtype=dt)) for m in m_coa_f64),
                    tuple(_upload_2d_with_t_cache(queue, np.ascontiguousarray(m, dtype=dt)) for m in m_l2p_f64),
                    tuple(_upload_2d_with_t_cache(queue, np.ascontiguousarray(m, dtype=dt)) for m in m_p2l_f64),
                    _upload_2d_with_t_cache(queue, m_ref_stack),
                    _upload_2d_with_t_cache(queue, m_coa_stack),
                    _upload_2d_with_t_cache(queue, m_l2p_stack),
                    _upload_2d_with_t_cache(queue, m_p2l_stack),
                )
                bucket[t_key] = cached

            m_p2p_dev = cached[0].with_queue(queue)
            m_p2q_dev = cached[1].with_queue(queue)
            m_ref = [m.with_queue(queue) for m in cached[2]]
            m_coa = [m.with_queue(queue) for m in cached[3]]
            m_l2p = [m.with_queue(queue) for m in cached[4]]
            m_p2l = [m.with_queue(queue) for m in cached[5]]
            self._m_ref_stack_dev = cached[6].with_queue(queue)
            self._m_coa_stack_dev = cached[7].with_queue(queue)
            self._m_l2p_stack_dev = cached[8].with_queue(queue)
            self._m_p2l_stack_dev = cached[9].with_queue(queue)

        self.p2proxy_mats_dev = tuple([m_p2p_dev] * self.dim)
        self.proxy2p_mats_dev = tuple([m_p2q_dev] * self.dim)

        n_octants = 1 << self.dim
        self.parent2child_mats_dev = tuple(
            tuple(m_ref[(s >> ax) & 1] for ax in range(self.dim)) for s in range(n_octants)
        )
        self.proxy2parent_mats_dev = tuple(
            tuple(m_coa[(s >> ax) & 1] for ax in range(self.dim)) for s in range(n_octants)
        )
        self.leaf2parent_mats_dev = tuple(
            tuple(m_l2p[(s >> ax) & 1] for ax in range(self.dim)) for s in range(n_octants)
        )
        self.parent2leaf_mats_dev = tuple(
            tuple(m_p2l[(s >> ax) & 1] for ax in range(self.dim)) for s in range(n_octants)
        )

        self._default_gl_weights_tree_dev: cla.Array | None = None
        if self.volume_projection:
            w_nd_unit = q_weights_1d
            for _ in range(self.dim - 1):
                w_nd_unit = np.multiply.outer(w_nd_unit, q_weights_1d)
            w_nd_flat = w_nd_unit.ravel()
            leaf_scales = (
                (0.5 * self.root_extent * np.exp2(-box_levels[self.leaf_boxes_host].astype(np.float64)))
                ** self.dim
            )
            if self._uniform_leaf_meta is not None:
                _, inv_perm0, leaf_blocks, _ = self._uniform_leaf_meta
                dfs_scales = np.empty(self.n_leaves, dtype=self.real_dtype)
                dfs_scales[leaf_blocks] = leaf_scales.astype(self.real_dtype, copy=False)
                w_raw = np.ascontiguousarray(w_nd_flat[inv_perm0], dtype=self.real_dtype)
                if self.n_leaves < _SMALL_TREE_LEAF_THRESHOLD:
                    w_tree_h = np.ascontiguousarray(
                        (dfs_scales[:, None] * w_raw[None, :]).ravel(), dtype=self.real_dtype
                    )
                    self._default_gl_weights_tree_dev = _upload_host(queue, w_tree_h)
                else:
                    self._default_gl_weights_tree_dev, _ = dmk_fill_contiguous_leaf_weights(
                        queue,
                        _upload_host(queue, dfs_scales),
                        _upload_host(queue, w_raw),
                        transform=self.transform,
                    )
            else:
                w_tree_host = np.zeros(self.n_pts, dtype=self.real_dtype)
                w_tree_host[self.leaf_gather_idx_host] = (
                    leaf_scales[:, None] * w_nd_flat[None, :]
                ).astype(self.real_dtype)
                self._default_gl_weights_tree_dev = _upload_host(queue, w_tree_host)

    def _slice_leaf_gather_dev(self, queue: cl.CommandQueue, pos_arr: np.ndarray) -> cla.Array:
        """Build device ``(len(pos_arr), n_q)`` leaf gather indices (NumPy fast path for small slices)."""
        if self._uniform_leaf_meta is not None:
            perm0, _, _, begs = self._uniform_leaf_meta
            begs_sub = begs[pos_arr]
            if pos_arr.size < _SMALL_TREE_LEAF_THRESHOLD:
                return _upload_host(
                    queue,
                    np.ascontiguousarray(
                        begs_sub[:, None] + perm0[None, :], dtype=self._leaf_idx_dtype
                    ),
                )
            sub_dev, _ = dmk_fill_uniform_leaf_gather(
                queue,
                _upload_host(queue, np.ascontiguousarray(begs_sub, dtype=self._leaf_idx_dtype)),
                _upload_host(queue, np.ascontiguousarray(perm0, dtype=self._leaf_idx_dtype)),
                idx_dtype=self._leaf_idx_dtype,
                transform=self.transform,
            )
            return sub_dev
        return _upload_host(
            queue,
            np.ascontiguousarray(self.leaf_gather_idx_host[pos_arr], dtype=self._leaf_idx_dtype),
        )

    def _init_octant_and_leaf_maps(
        self,
        queue: cl.CommandQueue,
        box_levels: np.ndarray,
        box_centers: np.ndarray,
        box_child_ids: np.ndarray,
        box_to_proxy_slot: np.ndarray,
    ) -> None:
        """Build per-level octant child/parent index maps and stored/streamed leaf partitions."""
        n_octants = 1 << self.dim
        child_parent_host = np.full(self.n_boxes, -1, dtype=np.int32)
        child_octant_host = np.full(self.n_boxes, -1, dtype=np.int32)
        self.octant_levels: list[Any] = []

        for lev in range(1, self.max_level + 1):
            parents_at_prev = np.flatnonzero((box_levels == lev - 1) & (~self.is_leaf_host)).astype(
                np.int32, copy=False
            )
            if parents_at_prev.size == 0:
                continue
            cids = box_child_ids[:, parents_at_prev]
            valid = cids != 0
            if not bool(np.any(valid)):
                continue
            v_cids = cids[valid]
            v_pids = np.broadcast_to(parents_at_prev[None, :], cids.shape)[valid]
            v_slots = np.zeros(v_cids.size, dtype=np.int32)
            for ax in range(self.dim):
                v_slots |= (box_centers[ax, v_cids] > box_centers[ax, v_pids]).astype(np.int32) << ax
            child_parent_host[v_cids] = v_pids
            child_octant_host[v_cids] = v_slots

            v_cslots = box_to_proxy_slot[v_cids]
            keep = v_cslots >= 0
            if not bool(np.any(keep)):
                continue
            kp_slots, kp_cslots = v_slots[keep], v_cslots[keep]
            kp_pslots = box_to_proxy_slot[v_pids[keep]]
            slot_ch_dev: list[cla.Array | None] = []
            slot_ch_host: list[np.ndarray | None] = []
            slot_pa_dev: list[cla.Array | None] = []
            slot_pa_host: list[np.ndarray | None] = []
            for s in range(n_octants):
                m_s = kp_slots == s
                if bool(np.any(m_s)):
                    ch_h = np.ascontiguousarray(kp_cslots[m_s], dtype=np.int32)
                    pa_h = np.ascontiguousarray(kp_pslots[m_s], dtype=np.int32)
                    slot_ch_host.append(ch_h)
                    slot_ch_dev.append(_upload_host(queue, ch_h))
                    slot_pa_host.append(pa_h)
                    slot_pa_dev.append(_upload_host(queue, pa_h))
                else:
                    slot_ch_host.append(None)
                    slot_ch_dev.append(None)
                    slot_pa_host.append(None)
                    slot_pa_dev.append(None)
            shared_pa_dev = _dedup_shared_parent_devs(slot_pa_host, slot_pa_dev)
            shared_pa_slice: tuple[int, int] | None = None
            oct_ch_dev: cla.Array | None = None
            if shared_pa_dev is not None:
                first_pa_h = next(p for p in slot_pa_host if p is not None)
                shared_pa_slice = _detect_contiguous_slot_slice(first_pa_h)
                if self.dim == 3 and all(c is not None for c in slot_ch_host):
                    stacked_ch = np.ascontiguousarray(
                        np.stack([c for c in slot_ch_host if c is not None], axis=1),
                        dtype=np.int32,
                    )
                    oct_ch_dev = _upload_host(queue, stacked_ch)
            self.octant_levels.append(
                _OctantLevelMap(
                    level=lev,
                    slot_children_dev=tuple(slot_ch_dev),
                    slot_parents_dev=tuple(slot_pa_dev),
                    shared_parents_dev=shared_pa_dev,
                    shared_parents_slice=shared_pa_slice,
                    oct_children_dev=oct_ch_dev,
                )
            )

        leaf_pslots = box_to_proxy_slot[self.leaf_boxes_host]
        stored_mask = leaf_pslots >= 0
        stored_pos = np.flatnonzero(stored_mask).astype(np.int32)
        streamed_pos = np.flatnonzero(~stored_mask).astype(np.int32)

        streamed_pos_by_slot: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(n_octants)]
        streamed_pa_by_slot: list[np.ndarray | None] = [None] * n_octants
        if streamed_pos.size > 0:
            s_bids = self.leaf_boxes_host[streamed_pos]
            s_pids, s_octs = child_parent_host[s_bids], child_octant_host[s_bids]
            s_pa_slots = np.where(s_pids >= 0, box_to_proxy_slot[np.maximum(s_pids, 0)], -1)
            bad_s = (s_pids < 0) | (s_octs < 0) | (s_pa_slots < 0)
            if bool(np.any(bad_s)):
                bi = int(np.flatnonzero(bad_s)[0])
                raise RuntimeError(
                    f"streamed leaf box {int(s_bids[bi])} has invalid parent "
                    f"{int(s_pids[bi])} / octant {int(s_octs[bi])}"
                )
            for s in range(n_octants):
                m_s = s_octs == s
                if bool(np.any(m_s)):
                    streamed_pos_by_slot[s] = streamed_pos[m_s]
                    streamed_pa_by_slot[s] = np.ascontiguousarray(s_pa_slots[m_s], dtype=np.int32)

        self._n_stored_leaves = int(stored_pos.size)
        if stored_pos.size > 0:
            self._stored_leaf_gather_idx_dev: cla.Array | None = self._slice_leaf_gather_dev(queue, stored_pos)
            self._stored_leaf_pos_dev: cla.Array | None = (
                _upload_host(queue, np.ascontiguousarray(stored_pos, dtype=np.int32))
                if self._use_fp16_storage
                else None
            )
            self._stored_leaf_proxy_slots_dev: cla.Array | None = _upload_host(
                queue, np.ascontiguousarray(leaf_pslots[stored_pos], dtype=np.int32)
            )
        else:
            self._stored_leaf_gather_idx_dev = None
            self._stored_leaf_pos_dev = None
            self._stored_leaf_proxy_slots_dev = None

        self._streamed_slot_gather_idx_dev: tuple[cla.Array | None, ...] = tuple(
            self._slice_leaf_gather_dev(queue, p) if p.size > 0 else None
            for p in streamed_pos_by_slot
        )
        self._streamed_slot_leaf_pos_dev: tuple[cla.Array | None, ...] = tuple(
            _upload_host(queue, np.ascontiguousarray(p, dtype=np.int32))
            if (self._use_fp16_storage and p.size > 0)
            else None
            for p in streamed_pos_by_slot
        )
        streamed_pa_devs: list[cla.Array | None] = [
            _upload_host(queue, pa) if pa is not None else None for pa in streamed_pa_by_slot
        ]
        self._streamed_shared_parent_slots_dev = _dedup_shared_parent_devs(
            streamed_pa_by_slot, streamed_pa_devs
        )
        self._streamed_slot_parent_slots_dev: tuple[cla.Array | None, ...] = tuple(streamed_pa_devs)
        self._streamed_shared_parent_slice: tuple[int, int] | None = None
        self._streamed_oct_gidx_dev: cla.Array | None = None
        self._streamed_oct_lpos_dev: cla.Array | None = None
        if self._streamed_shared_parent_slots_dev is not None:
            first_spa = next(p for p in streamed_pa_by_slot if p is not None)
            self._streamed_shared_parent_slice = _detect_contiguous_slot_slice(first_spa)
            if (
                self.dim == 3
                and all(p.size > 0 for p in streamed_pos_by_slot)
                and self._leaf_idx_dtype == np.dtype(np.int32)
            ):
                n_sl_s = int(first_spa.size)
                if n_sl_s * 8 * self.n_q * 4 <= (256 << 20):
                    oct_pos_flat = np.ascontiguousarray(
                        np.stack(streamed_pos_by_slot, axis=1).ravel(), dtype=np.int32
                    )
                    self._streamed_oct_gidx_dev = self._slice_leaf_gather_dev(
                        queue, oct_pos_flat
                    ).reshape(n_sl_s, 8, self.n_q)
                    if self._use_fp16_storage:
                        stacked_lpos = np.ascontiguousarray(
                            np.stack(streamed_pos_by_slot, axis=1), dtype=np.int32
                        )
                        self._streamed_oct_lpos_dev = _upload_host(queue, stacked_lpos)

    def _init_proxy_shards(self, queue: cl.CommandQueue | None) -> None:
        """Allocate persistent sharded proxy_q / proxy_u buffers (and FP16 scales if active)."""
        self._proxy_shard_plan_cache: dict[
            tuple[int, int, int], list[tuple[int, cla.Array, cla.Array]]
        ] = {}
        self._batch_proxy_cache: (
            tuple[
                int,
                tuple[cla.Array, ...],
                tuple[cla.Array, ...],
                tuple[cla.Array, ...] | None,
                tuple[cla.Array, ...] | None,
            ]
            | None
        ) = None
        self._batch_slab_cache: dict[tuple[int, int], tuple[_PWSlabPlan, ...]] = {}
        if queue is None:
            self._proxy_shard_size = max(1, self.n_proxy_boxes)
            self._proxy_q_shards: tuple[Any, ...] = ()
            self._proxy_u_shards: tuple[Any, ...] = ()
            self._proxy_q_scales: tuple[Any, ...] | None = None
            self._proxy_u_scales: tuple[Any, ...] | None = None
            self._proxy_q_dev: Any = None
            self._proxy_u_dev: Any = None
            return
        _, cla = _require_pyopencl()
        proxy_shape = (self.n_proxy,) * self.dim
        storage_dt = np.dtype(np.uint16) if self._use_fp16_storage else self.proxy_dtype
        bytes_per_proxy = max(self.n_in, self.n_out) * (self.n_proxy**self.dim) * storage_dt.itemsize
        max_alloc = int(getattr(queue.device, "max_mem_alloc_size", 0))
        shard_budget = int(0.75 * max_alloc) if max_alloc > 0 else 0
        if shard_budget > 0 and self.n_proxy_boxes * bytes_per_proxy > shard_budget:
            self._proxy_shard_size = max(1, shard_budget // max(1, bytes_per_proxy))
        else:
            self._proxy_shard_size = max(1, self.n_proxy_boxes)

        counts = (
            [0]
            if self.n_proxy_boxes == 0
            else [
                min(self.n_proxy_boxes, s0 + self._proxy_shard_size) - s0
                for s0 in range(0, self.n_proxy_boxes, self._proxy_shard_size)
            ]
        )
        self._proxy_q_shards = tuple(
            cla.empty(queue, (cnt, self.n_in, *proxy_shape), dtype=storage_dt, allocator=self._mem_pool)
            for cnt in counts
        )
        self._proxy_u_shards = tuple(
            cla.empty(queue, (cnt, self.n_out, *proxy_shape), dtype=storage_dt, allocator=self._mem_pool)
            for cnt in counts
        )
        if self._use_fp16_storage:
            self._proxy_q_scales: tuple[cla.Array, ...] | None = tuple(
                cla.empty(queue, (cnt, self.n_in), dtype=np.float32, allocator=self._mem_pool)
                for cnt in counts
            )
            self._proxy_u_scales: tuple[cla.Array, ...] | None = tuple(
                cla.empty(queue, (cnt, self.n_out), dtype=np.float32, allocator=self._mem_pool)
                for cnt in counts
            )
        else:
            self._proxy_q_scales = None
            self._proxy_u_scales = None
        self._proxy_q_dev = self._proxy_q_shards[0]
        self._proxy_u_dev = self._proxy_u_shards[0]

    @property
    def tree_sources_host(self) -> np.ndarray:
        """Tree-ordered source coordinates ``(dim, n_pts)`` on host (downloaded lazily)."""
        if self._tree_sources_host_cache is None:
            self._tree_sources_host_cache = np.ascontiguousarray(
                np.stack([to_host(self.queue, c).astype(np.float64) for c in self.tree.sources], axis=0)
            )
        return self._tree_sources_host_cache

    @property
    def user_source_ids_host(self) -> np.ndarray:
        """User-to-tree source permutation on host (downloaded lazily)."""
        if self._user_source_ids_host_cache is None:
            raw = getattr(self.tree, "user_source_ids", None)
            self._user_source_ids_host_cache = (
                to_host(self.queue, raw).astype(np.int64)
                if raw is not None
                else np.arange(self.n_pts, dtype=np.int64)
            )
        return self._user_source_ids_host_cache

    @property
    def sorted_target_ids_host(self) -> np.ndarray:
        """Tree-to-user target permutation on host (downloaded lazily)."""
        if self._sorted_target_ids_host_cache is None:
            raw = getattr(self.tree, "sorted_target_ids", None)
            if raw is not None:
                self._sorted_target_ids_host_cache = to_host(self.queue, raw).astype(np.int64)
            else:
                inv = np.empty(self.n_pts, dtype=np.int64)
                inv[self.user_source_ids_host] = np.arange(self.n_pts, dtype=np.int64)
                self._sorted_target_ids_host_cache = inv
        return self._sorted_target_ids_host_cache

    @property
    def leaf_gather_idx_host(self) -> np.ndarray:
        """Host ``(n_leaves, n_q)`` int64 leaf gather-index table (computed lazily)."""
        if self._leaf_gather_idx_host_cache is None:
            if self._uniform_leaf_meta is not None:
                perm0, _, _, begs = self._uniform_leaf_meta
                self._leaf_gather_idx_host_cache = np.ascontiguousarray(
                    begs[:, None] + perm0[None, :], dtype=np.int64
                )
            else:
                assert self._leaf_gather_idx_dev_cache is not None
                self._leaf_gather_idx_host_cache = np.ascontiguousarray(
                    self._leaf_gather_idx_dev_cache.get(queue=self.queue), dtype=np.int64
                )
        return self._leaf_gather_idx_host_cache

    @property
    def list1_leaf_pairs(self) -> list[tuple[int, int]]:
        """List 1 leaf pairs ``(leaf_pos_t, leaf_pos_s)`` (built lazily if deferred)."""
        if self._list1_leaf_pairs_cache is None:
            self._list1_leaf_pairs_cache = _build_list1_leaf_pairs(
                self.leaf_boxes_host, self.box_centers_host, self.box_levels_host,
                self.root_extent, self.trav, queue=self.queue,
            )
        return self._list1_leaf_pairs_cache

    @property
    def leaf_gather_idx_dev(self) -> cla.Array:
        """Device ``(n_leaves, n_q)`` gather-index table (uploaded lazily on first access)."""
        if self._leaf_gather_idx_dev_cache is None:
            if self._n_stored_leaves == self.n_leaves and self._stored_leaf_gather_idx_dev is not None:
                self._leaf_gather_idx_dev_cache = self._stored_leaf_gather_idx_dev
            else:
                self._leaf_gather_idx_dev_cache = self._slice_leaf_gather_dev(
                    self.queue, np.arange(self.n_leaves, dtype=np.int32)
                )
        return self._leaf_gather_idx_dev_cache

    @property
    def proxy_memory_bytes(self) -> int:
        """Total device bytes held by persistent ``proxy_q`` and ``proxy_u`` buffers."""
        total = sum(a.nbytes for a in self._proxy_q_shards) + sum(a.nbytes for a in self._proxy_u_shards)
        for scales in (self._proxy_q_scales, self._proxy_u_scales):
            if scales is not None:
                total += sum(a.nbytes for a in scales)
        return int(total)

    @property
    def fp64_proxy_memory_bytes(self) -> int:
        """Equivalent FP64 persistent proxy buffer bytes for VRAM-savings accounting."""
        fp64_item = 16 if self.is_complex else 8
        n_elem_q = sum(int(a.size) for a in self._proxy_q_shards)
        n_elem_u = sum(int(a.size) for a in self._proxy_u_shards)
        return int((n_elem_q + n_elem_u) * fp64_item)

    @property
    def precision_trace(self) -> PrecisionTrace:
        """Lightweight precision observability trace (or last recorded full trace)."""
        if self.last_precision_trace is not None:
            return self.last_precision_trace
        return PrecisionTrace(
            report=self.precision_report,
            table_bytes=self.proxy_memory_bytes,
            fp64_table_bytes=self.fp64_proxy_memory_bytes,
            dynamic_range_safety_margin=self._last_safety_margin,
            fallback_reason=self.precision_report.fallback_reason,
        )

    def _estimate_persistent_device_bytes(self, raw_diff_plans: list[_LevelPWPlan]) -> int:
        """Return persistent device footprint (bytes) allocated by this solver."""
        total = self.proxy_memory_bytes + int(self.leaf_boxes_dev.nbytes)
        for opt_arr in (
            self._default_gl_weights_tree_dev,
            self._stored_leaf_gather_idx_dev,
            self._stored_leaf_proxy_slots_dev,
            *self._streamed_slot_gather_idx_dev,
        ):
            if opt_arr is not None:
                total += int(opt_arr.nbytes)
        seen_pa_ids: set[int] = set()
        pa_groups = [self._streamed_slot_parent_slots_dev]
        for oct_map in self.octant_levels:
            total += sum(int(a.nbytes) for a in oct_map.slot_children_dev if a is not None)
            pa_groups.append(oct_map.slot_parents_dev)
        for grp in pa_groups:
            for arr in grp:
                if arr is not None and id(arr) not in seen_pa_ids:
                    seen_pa_ids.add(id(arr))
                    total += int(arr.nbytes)
        for lp in raw_diff_plans:
            total += int(
                lp.active_boxes_dev.nbytes + lp.csr_starts_dev.nbytes
                + lp.pair_sbox_dev.nbytes + lp.symbol_dev.nbytes
            )
            for seq in (lp.pair_sids_1d_dev, lp.nbr_minus_dev, lp.has_minus_dev, lp.nbr_plus_dev, lp.has_plus_dev):
                if seq is not None:
                    total += sum(int(a.nbytes) for a in seq)
        total += 3 * max(self.n_in, self.n_out) * self.n_pts * self.proxy_dtype.itemsize
        return int(total)

    def _get_perm_ids_dev(self, tree_attr: str, cache_attr: str, host_fallback: Callable[[], np.ndarray]) -> cla.Array:
        """Return cached device permutation array for zero-host-sync input/output reordering."""
        _, cla = _require_pyopencl()
        cached = getattr(self, cache_attr)
        if cached is None:
            raw = getattr(self.tree, tree_attr, None)
            if isinstance(raw, cla.Array) and raw.flags.c_contiguous and np.dtype(raw.dtype) == self._leaf_idx_dtype:
                cached = raw.with_queue(self.queue)
            elif isinstance(raw, cla.Array):
                cached = raw.with_queue(self.queue).astype(self._leaf_idx_dtype, queue=self.queue)
            else:
                cached = cla.to_device(
                    self.queue, np.ascontiguousarray(host_fallback(), dtype=self._leaf_idx_dtype)
                )
            setattr(self, cache_attr, cached)
        return cached

    def _get_user_source_ids_dev(self) -> cla.Array:
        """Return cached device ``user_source_ids`` for zero-host-sync input permutation."""
        return self._get_perm_ids_dev(
            "user_source_ids", "_user_source_ids_dev_cache", lambda: self.user_source_ids_host
        )

    def _get_sorted_target_ids_dev(self) -> cla.Array:
        """Return cached device ``sorted_target_ids`` for zero-host-sync output permutation."""
        return self._get_perm_ids_dev(
            "sorted_target_ids", "_sorted_target_ids_dev_cache", lambda: self.sorted_target_ids_host
        )

    def _permute_channels_device(
        self,
        src_dev: cla.Array,
        perm_dev: cla.Array,
        *,
        out_dtype: np.dtype,
        transform: str,
        allocator: Any | None = None,
        wait_for: list[cl.Event] | None = None,
    ) -> tuple[cla.Array, cl.Event]:
        """Permute ``(n_ch, n_pts)`` device array along axis 1 completely on device."""
        queue = self.queue
        arr = ensure_contiguous_device(queue, src_dev, wait_for=wait_for)
        if np.dtype(arr.dtype) != out_dtype:
            arr = arr.with_queue(queue).astype(out_dtype, queue=queue)
        return dmk_permute_channels(
            queue, arr, perm_dev, transform=transform, wait_for=wait_for, allocator=allocator
        )

    def _get_shard_partition(self, slots_dev: cla.Array) -> list[tuple[int, cla.Array, cla.Array]]:
        """Partition *slots_dev* by proxy buffer shard (cached per slice)."""
        _, cla = _require_pyopencl()
        key = (int(getattr(slots_dev.base_data, "int_ptr", id(slots_dev))), int(slots_dev.offset), int(slots_dev.size))
        cached = self._proxy_shard_plan_cache.get(key)
        if cached is not None:
            return cached
        slots_h = slots_dev.get(queue=self.queue).astype(np.int64, copy=False)
        shard_sz = self._proxy_shard_size
        shard_ids = slots_h // shard_sz
        parts = []
        for sid in np.unique(shard_ids).tolist():
            pos = np.flatnonzero(shard_ids == sid).astype(np.int32)
            local_slots = (slots_h[pos] - sid * shard_sz).astype(np.int32)
            parts.append(
                (
                    int(sid),
                    cla.to_device(self.queue, np.ascontiguousarray(local_slots)),
                    cla.to_device(self.queue, np.ascontiguousarray(pos)),
                )
            )
        self._proxy_shard_plan_cache[key] = parts
        return parts

    def _gather_raw_shards(
        self,
        shards: tuple[cla.Array, ...],
        slots_dev: cla.Array,
        *,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> tuple[cla.Array, cl.Event]:
        """Gather raw boxes across one or more shards without FP16 unpacking."""
        cl, cla = _require_pyopencl()
        if len(shards) == 1:
            return gather_boxes(
                self.queue, shards[0], slots_dev, transform=transform, wait_for=wait_for, allocator=allocator
            )
        parts = self._get_shard_partition(slots_dev)
        if len(parts) == 1:
            sid, local_slots, _ = parts[0]
            return gather_boxes(
                self.queue, shards[sid], local_slots, transform=transform, wait_for=wait_for, allocator=allocator
            )
        out = cla.empty(
            self.queue, (int(slots_dev.size), *shards[0].shape[1:]), dtype=shards[0].dtype, allocator=allocator
        )
        last_evt = cl.enqueue_marker(self.queue, wait_for=wait_for or None)
        for sid, local_slots, dst_pos in parts:
            sub, last_evt = gather_boxes(
                self.queue, shards[sid], local_slots, transform=transform, wait_for=[last_evt], allocator=allocator
            )
            _, last_evt = scatter_boxes(
                self.queue, sub, dst_pos, out, accumulate=False, transform=transform, wait_for=[last_evt]
            )
            del sub
        attach_event(out, last_evt)
        return out, last_evt

    def _scatter_raw_shards(
        self,
        src_dev: cla.Array,
        slots_dev: cla.Array,
        shards: tuple[cla.Array, ...],
        *,
        accumulate: bool,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> cl.Event:
        """Scatter (or add) raw boxes into one or more shards without FP16 packing."""
        cl, _ = _require_pyopencl()
        if len(shards) == 1:
            return scatter_boxes(
                self.queue, src_dev, slots_dev, shards[0],
                accumulate=accumulate, transform=transform, wait_for=wait_for,
            )[1]
        parts = self._get_shard_partition(slots_dev)
        if len(parts) == 1:
            sid, local_slots, _ = parts[0]
            return scatter_boxes(
                self.queue, src_dev, local_slots, shards[sid],
                accumulate=accumulate, transform=transform, wait_for=wait_for,
            )[1]
        last_evt = cl.enqueue_marker(self.queue, wait_for=wait_for or None)
        for sid, local_slots, src_pos in parts:
            sub, last_evt = gather_boxes(
                self.queue, src_dev, src_pos, transform=transform, wait_for=[last_evt], allocator=allocator
            )
            _, last_evt = scatter_boxes(
                self.queue, sub, local_slots, shards[sid],
                accumulate=accumulate, transform=transform, wait_for=[last_evt],
            )
            del sub
        return last_evt

    def _scales_for_shards(self, shards: tuple[cla.Array, ...]) -> tuple[cla.Array, ...] | None:
        """Return matching per-box FP16 scale shards for *shards*, if any."""
        if not self._use_fp16_storage:
            return None
        if shards is self._proxy_q_shards:
            return self._proxy_q_scales
        if shards is self._proxy_u_shards:
            return self._proxy_u_scales
        return None

    def _gather_proxy(
        self,
        shards: tuple[cla.Array, ...],
        slots_dev: cla.Array,
        *,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> tuple[cla.Array, cl.Event]:
        """Gather selected proxy boxes across one or more proxy buffer shards."""
        scale_shards = self._scales_for_shards(shards)
        if scale_shards is None:
            return self._gather_raw_shards(
                shards, slots_dev, transform=transform, wait_for=wait_for, allocator=allocator
            )
        if len(shards) == 1 and len(scale_shards) == 1:
            return gather_unpack_fp16_boxes(
                self.queue, shards[0], scale_shards[0], slots_dev,
                accumulate=False, transform=transform, wait_for=wait_for, allocator=allocator,
            )
        bits_dev, evt_b = self._gather_raw_shards(
            shards, slots_dev, transform=transform, wait_for=wait_for, allocator=allocator
        )
        scales_dev, evt_s = self._gather_raw_shards(
            scale_shards, slots_dev, transform=transform, wait_for=wait_for, allocator=allocator
        )
        n_sel, n_ch, tail = int(bits_dev.shape[0]), int(bits_dev.shape[1]), tuple(int(s) for s in bits_dev.shape[2:])
        unpacked, evt = per_box_unscale_device(
            self.queue, bits_dev.reshape(n_sel * n_ch, *tail), scales_dev.reshape(n_sel * n_ch),
            transform=transform, wait_for=[evt_b, evt_s], allocator=allocator,
        )
        del bits_dev, scales_dev
        out = unpacked.reshape(n_sel, n_ch, *tail)
        attach_event(out, evt)
        return out, evt

    def _scatter_proxy(
        self,
        src_dev: cla.Array,
        slots_dev: cla.Array,
        shards: tuple[cla.Array, ...],
        *,
        accumulate: bool,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> cl.Event:
        """Scatter (or add) proxy boxes into one or more proxy buffer shards."""
        cl, cla = _require_pyopencl()
        scale_shards = self._scales_for_shards(shards)
        if scale_shards is None:
            return self._scatter_raw_shards(
                src_dev, slots_dev, shards, accumulate=accumulate, transform=transform,
                wait_for=wait_for, allocator=allocator,
            )
        if len(shards) == 1 and len(scale_shards) == 1:
            return scatter_pack_fp16_boxes(
                self.queue,
                src_dev,
                slots_dev,
                shards[0],
                scale_shards[0],
                accumulate=accumulate,
                transform=transform,
                wait_for=wait_for,
            )
        n_sel, n_ch, tail = int(src_dev.shape[0]), int(src_dev.shape[1]), tuple(int(s) for s in src_dev.shape[2:])
        if accumulate:
            combined = cla.empty(self.queue, src_dev.shape, dtype=np.float32, allocator=allocator)
            evt_cp = cl.enqueue_copy(self.queue, combined.data, src_dev.data, wait_for=wait_for or None)
            if len(shards) == 1 and len(scale_shards) == 1:
                _, evt_acc = gather_unpack_fp16_boxes(
                    self.queue, shards[0], scale_shards[0], slots_dev,
                    out_dev=combined, accumulate=True, transform=transform,
                    wait_for=[*wait_for, evt_cp], allocator=allocator,
                )
            else:
                old_bits, evt_b = self._gather_raw_shards(
                    shards, slots_dev, transform=transform, wait_for=wait_for, allocator=allocator
                )
                old_scales, evt_s = self._gather_raw_shards(
                    scale_shards, slots_dev, transform=transform, wait_for=wait_for, allocator=allocator
                )
                _, evt_acc = per_box_unscale_device(
                    self.queue, old_bits.reshape(n_sel * n_ch, *tail), old_scales.reshape(n_sel * n_ch),
                    out_dev=combined.reshape(n_sel * n_ch, *tail), accumulate=True,
                    transform=transform, wait_for=[evt_b, evt_s, evt_cp], allocator=allocator,
                )
                del old_bits, old_scales
            pack_src, pack_wait = combined, [evt_acc]
        else:
            pack_src, pack_wait = src_dev, wait_for

        new_bits, new_scales, evt_p = per_box_rescale_device(
            self.queue, pack_src.reshape(n_sel * n_ch, *tail),
            transform=transform, wait_for=pack_wait, allocator=allocator,
        )
        if accumulate:
            del pack_src
        evt_sb = self._scatter_raw_shards(
            new_bits.reshape(n_sel, n_ch, *tail), slots_dev, shards,
            accumulate=False, transform=transform, wait_for=[evt_p], allocator=allocator,
        )
        evt_ss = self._scatter_raw_shards(
            new_scales.reshape(n_sel, n_ch), slots_dev, scale_shards,
            accumulate=False, transform=transform, wait_for=[evt_p], allocator=allocator,
        )
        del new_bits, new_scales
        return cl.enqueue_marker(self.queue, wait_for=[evt_sb, evt_ss])

    def _dump_proxy_shards_host(
        self, shards: tuple[cla.Array, ...], *, transform: str, wait_for: list[cl.Event]
    ) -> np.ndarray:
        """Read all persistent proxy boxes to host for precision tracing."""
        _, cla = _require_pyopencl()
        if self.n_proxy_boxes == 0:
            return np.zeros((0,), dtype=np.float64)
        all_slots = cla.to_device(self.queue, np.arange(self.n_proxy_boxes, dtype=np.int32))
        gathered, evt = self._gather_proxy(
            shards, all_slots, transform=transform, wait_for=wait_for, allocator=self._mem_pool
        )
        evt.wait()
        return gathered.get(queue=self.queue)

    def _get_fp32_fallback_solver(self) -> DMKBoxTreeSolver:
        """Lazily build and cache an FP32 solver for dynamic-range fallback."""
        if self._fp32_fallback_solver is not None:
            return self._fp32_fallback_solver
        fb_local = self.local_evaluator
        if (
            fb_local is not None
            and type(fb_local).__name__ == "BoxDMKLocalEvaluator"
            and getattr(fb_local, "real_dtype", np.dtype(np.float32)) != np.dtype(np.float32)
        ):
            fb_local = type(fb_local)(
                self.queue, self.tree, self.kernel, self.plan, trav=self.trav,
                q_order=self.q_order, transform=getattr(fb_local, "transform", "auto"), dtype=np.float32,
            )
        self._fp32_fallback_solver = DMKBoxTreeSolver(
            self.queue, self.tree, self.kernel, self.plan, trav=self.trav,
            q_order=self.q_order, n_proxy=self.n_proxy, transform=self.transform,
            local_evaluator=fb_local, exclude_self=self.exclude_self,
            volume_projection=self.volume_projection, precision="fp32",
            precision_policy=self.precision_policy,
            max_workspace_bytes=self._user_max_workspace_bytes,
            backend=self.backend,
        )
        return self._fp32_fallback_solver

    def _get_fp64_trace_ref_solver(self) -> DMKBoxTreeSolver:
        """Lazily build and cache an FP64 reference solver for ``trace_precision``."""
        if self._fp64_trace_ref_solver is not None:
            return self._fp64_trace_ref_solver
        ref_local = self.local_evaluator
        if (
            ref_local is not None
            and type(ref_local).__name__ == "BoxDMKLocalEvaluator"
            and getattr(ref_local, "real_dtype", np.dtype(np.float64)) != np.dtype(np.float64)
        ):
            ref_local = type(ref_local)(
                self.queue, self.tree, self.kernel, self.plan, trav=self.trav,
                q_order=self.q_order, transform=getattr(ref_local, "transform", "auto"), dtype=np.float64,
            )
        self._fp64_trace_ref_solver = DMKBoxTreeSolver(
            self.queue, self.tree, self.kernel, self.plan, trav=self.trav,
            q_order=self.q_order, n_proxy=self.n_proxy, transform=self.transform,
            local_evaluator=ref_local, exclude_self=self.exclude_self,
            volume_projection=self.volume_projection, precision="fp64",
            max_workspace_bytes=self._user_max_workspace_bytes,
            backend=self.backend,
        )
        return self._fp64_trace_ref_solver

    def free_workspace(self) -> None:
        """Release pooled temporary device buffers held by this solver."""
        self._batch_proxy_cache = None
        self._mem_pool.free_held()

    def _get_batch_proxy_shards(
        self, k_batch: int
    ) -> tuple[
        tuple[cla.Array, ...],
        tuple[cla.Array, ...],
        tuple[cla.Array, ...] | None,
        tuple[cla.Array, ...] | None,
    ]:
        """Return (and cache) proxy shards sized for *k_batch* simultaneous RHSs."""
        _, cla = _require_pyopencl()
        if k_batch == 1:
            return (
                self._proxy_q_shards,
                self._proxy_u_shards,
                self._proxy_q_scales,
                self._proxy_u_scales,
            )
        if self._batch_proxy_cache is not None and self._batch_proxy_cache[0] == k_batch:
            return self._batch_proxy_cache[1:]
        # Release any previous K cache before allocating a new K size
        self._batch_proxy_cache = None
        queue = self.queue
        proxy_shape = (self.n_proxy,) * self.dim
        storage_dt = np.dtype(np.uint16) if self._use_fp16_storage else self.proxy_dtype
        counts = [int(a.shape[0]) for a in self._proxy_q_shards]
        n_ch_in = k_batch * self.n_in
        n_ch_out = k_batch * self.n_out
        q_shards = tuple(
            cla.empty(queue, (cnt, n_ch_in, *proxy_shape), dtype=storage_dt, allocator=self._mem_pool)
            for cnt in counts
        )
        u_shards = tuple(
            cla.empty(queue, (cnt, n_ch_out, *proxy_shape), dtype=storage_dt, allocator=self._mem_pool)
            for cnt in counts
        )
        if self._use_fp16_storage:
            q_scales: tuple[cla.Array, ...] | None = tuple(
                cla.empty(queue, (cnt, n_ch_in), dtype=np.float32, allocator=self._mem_pool)
                for cnt in counts
            )
            u_scales: tuple[cla.Array, ...] | None = tuple(
                cla.empty(queue, (cnt, n_ch_out), dtype=np.float32, allocator=self._mem_pool)
                for cnt in counts
            )
        else:
            q_scales = None
            u_scales = None
        self._batch_proxy_cache = (k_batch, q_shards, u_shards, q_scales, u_scales)
        return q_shards, u_shards, q_scales, u_scales

    def _get_batch_slabs(
        self, lp: _LevelPWPlan, n_rhs: int
    ) -> tuple[_PWSlabPlan, ...] | None:
        """Build (and cache) axis-0 slabs for a directional level under multi-RHS load."""
        _, cla = _require_pyopencl()
        if lp.slabs is not None:
            return lp.slabs
        if lp.grid_spans is None or lp.grid_spans[0] < 2:
            return None
        n_k = int(math.prod(int(s) for s in lp.symbol_dev.shape[2:]))
        bytes_per_box = n_rhs * max(self.n_in, self.n_out) * n_k * self.complex_dtype.itemsize
        if 3 * lp.n_active * bytes_per_box <= self.max_workspace_bytes:
            return None
        nx, tail_spans = lp.grid_spans[0], lp.grid_spans[1:]
        plane_size = int(math.prod(tail_spans))
        max_boxes = max(1, self.max_workspace_bytes // max(1, 3 * bytes_per_box))
        slab_w = max(1, min(nx, max(1, (max_boxes // max(1, plane_size)) - 2)))
        if slab_w >= nx:
            return None
        key = (lp.level, slab_w)
        cached = self._batch_slab_cache.get(key)
        if cached is not None:
            return cached
        queue = self.queue
        active_slots = lp.active_boxes_dev.get(queue=queue).astype(np.int32, copy=False)
        slab_list: list[_PWSlabPlan] = []
        for x0 in range(0, nx, slab_w):
            x1 = min(nx, x0 + slab_w)
            h0, h1 = max(0, x0 - 1), min(nx, x1 + 1)
            inner_offset, inner_count = (x0 - h0) * plane_size, (x1 - x0) * plane_size
            nm_h, np_h = _build_cartesian_neighbors((h1 - h0, *tail_spans))
            nm_in, np_in = _build_cartesian_neighbors((x1 - x0, *tail_spans))
            nm_s = [np.ascontiguousarray(nm_h[0][inner_offset : inner_offset + inner_count]), *nm_in[1:]]
            np_s = [np.ascontiguousarray(np_h[0][inner_offset : inner_offset + inner_count]), *np_in[1:]]
            nm_safe_dev, nm_has_dev = _upload_split_neighbors(queue, nm_s)
            np_safe_dev, np_has_dev = _upload_split_neighbors(queue, np_s)
            tgt_slots_h = np.ascontiguousarray(active_slots[x0 * plane_size : x1 * plane_size])
            slab_list.append(
                _PWSlabPlan(
                    halo_proxy_slots_dev=cla.to_device(
                        queue, np.ascontiguousarray(active_slots[h0 * plane_size : h1 * plane_size])
                    ),
                    tgt_proxy_slots_dev=cla.to_device(queue, tgt_slots_h),
                    inner_offset=inner_offset,
                    inner_count=inner_count,
                    nbr_self_0_dev=cla.to_device(
                        queue, np.arange(inner_offset, inner_offset + inner_count, dtype=np.int32)
                    ),
                    nbr_minus_dev=nm_safe_dev,
                    has_minus_dev=nm_has_dev,
                    nbr_plus_dev=np_safe_dev,
                    has_plus_dev=np_has_dev,
                    halo_start=h0,
                    halo_stop=h1,
                    plane_size=plane_size,
                    tgt_slice=_detect_contiguous_slot_slice(tgt_slots_h),
                )
            )
        slabs = tuple(slab_list)
        self._batch_slab_cache[key] = slabs
        return slabs

    def _choose_k_chunk(self, n_rhs: int, max_k_chunk: int | None = None) -> int:
        """Choose safe multi-RHS batch chunk size respecting device memory limits."""
        cl, _ = _require_pyopencl()
        if n_rhs <= 1:
            return 1
        k_lim = int(n_rhs)
        if max_k_chunk is not None:
            k_lim = min(k_lim, max(1, int(max_k_chunk)))
        dev = getattr(self.queue, "device", None)
        max_alloc = int(getattr(dev, "max_mem_alloc_size", 0)) if dev is not None else 0
        gmem = int(getattr(dev, "global_mem_size", 0)) if dev is not None else 0
        is_gpu = bool(dev is not None and (dev.type & cl.device_type.GPU))
        # Ensure single-shard proxy buffers fit within device allocation and memory budgets
        storage_dt = np.dtype(np.uint16) if self._use_fp16_storage else self.proxy_dtype
        max_shard_boxes = max((int(a.shape[0]) for a in self._proxy_q_shards), default=0)
        bytes_per_k_shard = (
            max_shard_boxes * max(self.n_in, self.n_out) * (self.n_proxy**self.dim) * storage_dt.itemsize
        )
        if bytes_per_k_shard > 0:
            if max_alloc > 0:
                k_lim = min(k_lim, max(1, int(0.65 * max_alloc) // bytes_per_k_shard))
            proxy_total_budget = (
                max(256 << 20, min(gmem // 4, 4 << 30))
                if (is_gpu and gmem > 0)
                else max(self.max_workspace_bytes, 1 << 30)
            )
            k_lim = min(k_lim, max(1, proxy_total_budget // max(1, 2 * bytes_per_k_shard)))
        # Ensure minimum 3-plane directional slab or non-directional PW workspace fits
        for lp in self.diff_pw_plans:
            if lp.n_active == 0 or lp.n_pairs == 0:
                continue
            n_k = int(math.prod(int(s) for s in lp.symbol_dev.shape[2:]))
            box_pw_b = max(self.n_in, self.n_out) * n_k * self.complex_dtype.itemsize
            if lp.grid_spans is not None and lp.grid_spans[0] >= 2:
                plane_sz = int(math.prod(lp.grid_spans[1:]))
                min_slab_boxes = min(lp.n_active, 3 * plane_sz)
                k_lim = min(k_lim, max(1, self.max_workspace_bytes // max(1, 3 * min_slab_boxes * box_pw_b)))
            elif lp.slabs is None and lp.csr_chunks is None:
                k_lim = min(k_lim, max(1, self.max_workspace_bytes // max(1, 3 * lp.n_active * box_pw_b)))
        return max(1, k_lim)

    def _build_pw_level_common(
        self,
        queue: cl.CommandQueue,
        k_1d: np.ndarray,
        w_1d: np.ndarray,
        b_ell: float,
        eval_fn: Callable[[tuple[np.ndarray, ...]], np.ndarray],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        cla.Array,
        tuple[cla.Array, ...],
        tuple[cla.Array, ...],
        np.ndarray,
    ]:
        """Shared PW symbol & cached 1D Proxy2PW/PW2Proxy matrix builder for root/diff levels."""
        k_last, w_last = _try_hermitian_halfspace_axis(
            k_1d, w_1d, is_complex=self.is_complex, dim=self.dim,
            n_out=self.n_out, n_in=self.n_in, eval_probe=eval_fn,
        )
        k_axes = (*([k_1d] * (self.dim - 1)), k_last)
        w_axes = (*([w_1d] * (self.dim - 1)), w_last)
        pw_shape = tuple(int(k.size) for k in k_axes)

        k_grids = tuple(np.meshgrid(*k_axes, indexing="ij"))
        w_nd = np.prod(np.stack(np.meshgrid(*w_axes, indexing="ij"), axis=0), axis=0)
        sym = _normalize_kernel_eval(eval_fn(k_grids), self.n_out, self.n_in, pw_shape)
        sym_weighted = sym * w_nd[None, None, ...]
        zero_val = np.sum(sym_weighted, axis=tuple(range(2, 2 + self.dim)))
        if not self.is_complex:
            zero_val = np.real(zero_val)

        sym_dtype = self.complex_dtype if np.iscomplexobj(sym_weighted) else self.real_dtype
        sym_dev = _upload_host(queue, np.ascontiguousarray(sym_weighted, dtype=sym_dtype))

        m_p2pw_dev, m_pw2p_dev = _cached_p2pw_1d_dev(
            queue, k_1d, b_ell, self.n_proxy, self.proxy_basis, self.complex_dtype
        )
        m_p2pw_last_dev, m_pw2p_last_dev = (
            (m_p2pw_dev, m_pw2p_dev)
            if k_last is k_1d
            else _cached_p2pw_1d_dev(
                queue, k_last, b_ell, self.n_proxy, self.proxy_basis, self.complex_dtype
            )
        )
        sym_real_mats = (
            _cached_sym_pw_real_mats_dev(
                queue, k_1d, k_last, b_ell, self.n_proxy, self.proxy_basis, self.real_dtype
            )
            if (self.dim == 3 and not self.is_complex and k_last is not k_1d)
            else None
        )
        return (
            k_1d,
            k_last,
            sym_dev,
            (*([m_p2pw_dev] * (self.dim - 1)), m_p2pw_last_dev),
            (*([m_pw2p_dev] * (self.dim - 1)), m_pw2p_last_dev),
            np.asarray(zero_val),
            sym_real_mats,
        )

    def _build_root_pw_plan(self, queue: cl.CommandQueue, proxy_nodes: np.ndarray) -> Any:
        """Precompute root smooth kernel :math:`G_{\\mathrm{root}}` device plan."""
        _ = proxy_nodes
        b0 = self.root_extent
        k_1d, w_1d, win_r = _resolve_plan_pw_grid(self.plan, self.dim, 0, b0, is_root=True)
        k_1d, k_last, sym_dev, p2pw_mats, pw2p_mats, zero_val, sym_real_mats = self._build_pw_level_common(
            queue, k_1d, w_1d, b0,
            lambda kg: self.kernel.eval_root_fourier(kg, self.sigma_levels[0], win_r),
        )
        shift_one_full = _cached_shift_one_dev(queue, int(k_1d.size), self.complex_dtype)
        shift_one_last = (
            shift_one_full
            if k_last is k_1d
            else _cached_shift_one_dev(queue, int(k_last.size), self.complex_dtype)
        )
        zero_1_dev = _const_i32_dev(queue, (0,))
        return _LevelPWPlan(
            level=0,
            box_extent=b0,
            n_active=1,
            n_pairs=1,
            active_boxes_host=np.array([0], dtype=np.int32),
            active_boxes_dev=zero_1_dev,
            csr_starts_dev=_const_i32_dev(queue, (0, 1)),
            pair_sbox_dev=zero_1_dev,
            pair_sids_1d_dev=tuple(zero_1_dev for _ in range(self.dim)),
            shifts_1d_dev=(*([shift_one_full] * (self.dim - 1)), shift_one_last),
            symbol_dev=sym_dev,
            proxy2pw_mats_dev=p2pw_mats,
            pw2proxy_mats_dev=pw2p_mats,
            zero_val_host=zero_val,
            sym_real_mats_dev=sym_real_mats,
            active_slice=(0, 1),
        )

    def _build_diff_pw_plan(
        self, queue: cl.CommandQueue, level: int, proxy_nodes: np.ndarray
    ) -> Any:
        """Precompute difference kernel :math:`D_\\ell` device plan at *level*."""
        _ = proxy_nodes
        b_ell = self.root_extent * (0.5**level)
        k_1d, w_1d, _ = _resolve_plan_pw_grid(self.plan, self.dim, level, b_ell, is_root=False)
        sigma_c, sigma_f = self.sigma_levels[level], self.sigma_levels[level + 1]
        k_1d, k_last, sym_dev, p2pw_mats, pw2p_mats, zero_val, sym_real_mats = self._build_pw_level_common(
            queue, k_1d, w_1d, b_ell,
            lambda kg: self.kernel.eval_diff_fourier(kg, sigma_f, sigma_c),
        )

        shifts_dev, sh_m_full, sh_p_full = _cached_shifts_1d_dev(
            queue, k_1d, b_ell, self.complex_dtype
        )
        if k_last is k_1d:
            shifts_last_dev, sh_m_last, sh_p_last = shifts_dev, sh_m_full, sh_p_full
        else:
            shifts_last_dev, sh_m_last, sh_p_last = _cached_shifts_1d_dev(
                queue, k_last, b_ell, self.complex_dtype
            )

        level_boxes = np.flatnonzero(self.box_levels_host == level).astype(np.int32)
        dir_nbrs = _try_build_directional_neighbors(
            level_boxes, self.box_centers_host, self.is_leaf_host, b_ell
        )
        nbr_minus_dev = has_minus_dev = nbr_plus_dev = has_plus_dev = None
        shifts_minus_dev = shifts_plus_dev = grid_spans = None
        if dir_nbrs is not None:
            active_boxes, grid_spans, nm_list, np_list = dir_nbrs
            n_active = int(active_boxes.size)
            n_pairs = int(math.prod(3 * s - 2 for s in grid_spans))
            csr_starts_dev = _const_i32_dev(queue, (0,))
            pair_sbox_dev = _const_i32_dev(queue, ())
            pair_sids_1d_dev = tuple(_const_i32_dev(queue, ()) for _ in range(self.dim))
            nbr_minus_dev, has_minus_dev = _upload_split_neighbors(queue, nm_list)
            nbr_plus_dev, has_plus_dev = _upload_split_neighbors(queue, np_list)
            shifts_minus_dev = (*([sh_m_full] * (self.dim - 1)), sh_m_last)
            shifts_plus_dev = (*([sh_p_full] * (self.dim - 1)), sh_p_last)
            csr_starts = pair_sbox = pair_sids = None
        else:
            active_boxes, csr_starts, pair_sbox, pair_sids = _find_colleagues_at_level(
                level_boxes, self.box_centers_host, self.is_leaf_host, b_ell
            )
            n_active = int(active_boxes.size)
            n_pairs = int(csr_starts[-1]) if n_active > 0 else 0
            csr_starts_dev = _upload_host(queue, csr_starts)
            pair_sbox_dev = _upload_host(queue, pair_sbox)
            pair_sids_1d_dev = _upload_pair_sids_1d(queue, pair_sids, self.dim)

        return _LevelPWPlan(
            level=level,
            box_extent=b_ell,
            n_active=n_active,
            n_pairs=n_pairs,
            active_boxes_host=active_boxes,
            active_boxes_dev=_const_i32_dev(queue, (0,)),
            csr_starts_dev=csr_starts_dev,
            pair_sbox_dev=pair_sbox_dev,
            pair_sids_1d_dev=pair_sids_1d_dev,
            shifts_1d_dev=(*([shifts_dev] * (self.dim - 1)), shifts_last_dev),
            symbol_dev=sym_dev,
            proxy2pw_mats_dev=p2pw_mats,
            pw2proxy_mats_dev=pw2p_mats,
            zero_val_host=zero_val,
            nbr_minus_dev=nbr_minus_dev,
            has_minus_dev=has_minus_dev,
            nbr_plus_dev=nbr_plus_dev,
            has_plus_dev=has_plus_dev,
            shifts_minus_dev=shifts_minus_dev,
            shifts_plus_dev=shifts_plus_dev,
            grid_spans=grid_spans,
            csr_starts_host=csr_starts,
            pair_sbox_host=pair_sbox,
            pair_shift_ids_host=pair_sids,
            sym_real_mats_dev=sym_real_mats,
        )

    def _finalize_pw_plan(
        self, queue: cl.CommandQueue, lp_plan: _LevelPWPlan, box_to_proxy_slot: np.ndarray
    ) -> _LevelPWPlan:
        """Remap *lp_plan* to compact proxy slots and precompute memory-bounded slabs/chunks."""
        if lp_plan.n_active == 0 or lp_plan.n_pairs == 0:
            return lp_plan
        active_slots = np.ascontiguousarray(box_to_proxy_slot[lp_plan.active_boxes_host], dtype=np.int32)
        active_slots_dev = _upload_host(queue, active_slots)
        active_slice = _detect_contiguous_slot_slice(active_slots)

        n_k = int(math.prod(int(s) for s in lp_plan.symbol_dev.shape[2:]))
        bytes_per_box = max(self.n_in, self.n_out) * n_k * self.complex_dtype.itemsize
        n_pw_tensors = 3
        slabs: tuple[_PWSlabPlan, ...] | None = None
        csr_chunks: tuple[_PWCSRChunkPlan, ...] | None = None

        if n_pw_tensors * lp_plan.n_active * bytes_per_box > self.max_workspace_bytes:
            max_boxes = max(1, self.max_workspace_bytes // max(1, n_pw_tensors * bytes_per_box))
            if lp_plan.grid_spans is not None and lp_plan.grid_spans[0] >= 2:
                nx, tail_spans = lp_plan.grid_spans[0], lp_plan.grid_spans[1:]
                plane_size = int(math.prod(tail_spans))
                slab_w = max(1, min(nx, max(1, (max_boxes // max(1, plane_size)) - 2)))
                if slab_w < nx:
                    slab_list: list[_PWSlabPlan] = []
                    for x0 in range(0, nx, slab_w):
                        x1 = min(nx, x0 + slab_w)
                        h0, h1 = max(0, x0 - 1), min(nx, x1 + 1)
                        inner_offset, inner_count = (x0 - h0) * plane_size, (x1 - x0) * plane_size
                        nm_h, np_h = _build_cartesian_neighbors((h1 - h0, *tail_spans))
                        nm_in, np_in = _build_cartesian_neighbors((x1 - x0, *tail_spans))
                        nm_s = [np.ascontiguousarray(nm_h[0][inner_offset : inner_offset + inner_count]), *nm_in[1:]]
                        np_s = [np.ascontiguousarray(np_h[0][inner_offset : inner_offset + inner_count]), *np_in[1:]]
                        nm_safe_dev, nm_has_dev = _upload_split_neighbors(queue, nm_s)
                        np_safe_dev, np_has_dev = _upload_split_neighbors(queue, np_s)
                        tgt_slots_h = np.ascontiguousarray(
                            active_slots[x0 * plane_size : x1 * plane_size]
                        )
                        slab_list.append(
                            _PWSlabPlan(
                                halo_proxy_slots_dev=_upload_host(
                                    queue, np.ascontiguousarray(active_slots[h0 * plane_size : h1 * plane_size])
                                ),
                                tgt_proxy_slots_dev=_upload_host(queue, tgt_slots_h),
                                inner_offset=inner_offset,
                                inner_count=inner_count,
                                nbr_self_0_dev=_upload_host(
                                    queue, np.arange(inner_offset, inner_offset + inner_count, dtype=np.int32)
                                ),
                                nbr_minus_dev=nm_safe_dev,
                                has_minus_dev=nm_has_dev,
                                nbr_plus_dev=np_safe_dev,
                                has_plus_dev=np_has_dev,
                                halo_start=h0,
                                halo_stop=h1,
                                plane_size=plane_size,
                                tgt_slice=_detect_contiguous_slot_slice(tgt_slots_h),
                            )
                        )
                    slabs = tuple(slab_list)
            elif (
                lp_plan.nbr_minus_dev is None
                and lp_plan.csr_starts_host is not None
                and lp_plan.pair_sbox_host is not None
                and lp_plan.pair_shift_ids_host is not None
            ):
                starts_h, sbox_h, sids_h = (
                    lp_plan.csr_starts_host, lp_plan.pair_sbox_host, lp_plan.pair_shift_ids_host
                )
                tensor_budget = max(1, self.max_workspace_bytes // max(1, bytes_per_box))
                chunk_ranges: list[tuple[int, int]] = []
                t0 = 0
                while t0 < lp_plan.n_active:
                    src_set: set[int] = set()
                    t1 = t0
                    while t1 < lp_plan.n_active:
                        row_srcs = sbox_h[int(starts_h[t1]) : int(starts_h[t1 + 1])].tolist()
                        cand_n_src = len(src_set) + sum(1 for sid in row_srcs if sid not in src_set)
                        cand_n_tgt = (t1 - t0) + 1
                        if t1 > t0 and max(2 * cand_n_src, cand_n_src + cand_n_tgt, 2 * cand_n_tgt) > tensor_budget:
                            break
                        src_set.update(row_srcs)
                        t1 += 1
                    chunk_ranges.append((t0, t1))
                    t0 = t1

                if len(chunk_ranges) > 1:
                    chunk_list: list[_PWCSRChunkPlan] = []
                    for t0, t1 in chunk_ranges:
                        p0, p1 = int(starts_h[t0]), int(starts_h[t1])
                        local_starts = (starts_h[t0 : t1 + 1] - p0).astype(np.int32)
                        sub_sbox, sub_sids = sbox_h[p0:p1], sids_h[p0:p1]
                        if sub_sbox.size > 0:
                            u_src, inv = np.unique(sub_sbox, return_inverse=True)
                            src_slots, local_sbox = active_slots[u_src], inv.astype(np.int32)
                        else:
                            src_slots = np.zeros(1, dtype=np.int32)
                            local_sbox = np.empty(0, dtype=np.int32)
                            sub_sids = np.empty((0, self.dim), dtype=np.int32)
                        chunk_list.append(
                            _PWCSRChunkPlan(
                                src_proxy_slots_dev=_upload_host(queue, np.ascontiguousarray(src_slots, dtype=np.int32)),
                                tgt_proxy_slots_dev=_upload_host(
                                    queue, np.ascontiguousarray(active_slots[t0:t1], dtype=np.int32)
                                ),
                                csr_starts_dev=_upload_host(queue, np.ascontiguousarray(local_starts, dtype=np.int32)),
                                pair_sbox_dev=_upload_host(queue, np.ascontiguousarray(local_sbox, dtype=np.int32)),
                                pair_sids_1d_dev=_upload_pair_sids_1d(queue, sub_sids, self.dim),
                            )
                        )
                    csr_chunks = tuple(chunk_list)

        return replace(
            lp_plan,
            active_boxes_dev=active_slots_dev,
            slabs=slabs,
            csr_chunks=csr_chunks,
            active_slice=active_slice,
        )

    def _eval_local_direct(self, charges_tree_host: np.ndarray) -> np.ndarray:
        """Evaluate List 1 local residual :math:`G_{\\mathrm{local}}` directly on host."""
        out_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        out = np.zeros((self.n_out, self.n_pts), dtype=out_dtype)
        pts = self.tree_sources_host
        leaf_levels = self.box_levels_host[self.leaf_boxes_host]
        gidx = self.leaf_gather_idx_host
        diag = np.arange(self.n_q)

        for lt, ls in self.list1_leaf_pairs:
            t_ids, s_ids = gidx[lt], gidx[ls]
            lev_max = max(int(leaf_levels[lt]), int(leaf_levels[ls]))
            sigma = self.sigma_levels[lev_max]
            r_vec = pts[:, t_ids, None] - pts[:, None, s_ids]
            is_self = lt == ls and self.exclude_self
            if is_self:
                r_vec = r_vec.copy()
                r_vec[0, diag, diag] = 1.0
            k_raw = self.kernel.eval_local_residual(r_vec.reshape(self.dim, -1), sigma)
            k_mat = (
                _normalize_kernel_eval(k_raw, self.n_out, self.n_in, (self.n_q * self.n_q,))
                .reshape(self.n_out, self.n_in, self.n_q, self.n_q)
                .astype(out_dtype, copy=is_self)
            )
            if is_self:
                k_mat[:, :, diag, diag] = -self.w_smooth_at_zero[lev_max].astype(out_dtype, copy=False)[:, :, None]
            out[:, t_ids] += np.einsum("oijm,im->oj", k_mat, charges_tree_host[:, s_ids])
        return out

    def _eval_local_direct_batch(self, charges_tree_host: np.ndarray) -> np.ndarray:
        """Evaluate batched multi-RHS List 1 local residual directly on host."""
        n_rhs = int(charges_tree_host.shape[0])
        out_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        out = np.zeros((n_rhs, self.n_out, self.n_pts), dtype=out_dtype)
        pts = self.tree_sources_host
        leaf_levels = self.box_levels_host[self.leaf_boxes_host]
        gidx = self.leaf_gather_idx_host
        diag = np.arange(self.n_q)

        for lt, ls in self.list1_leaf_pairs:
            t_ids, s_ids = gidx[lt], gidx[ls]
            lev_max = max(int(leaf_levels[lt]), int(leaf_levels[ls]))
            sigma = self.sigma_levels[lev_max]
            r_vec = pts[:, t_ids, None] - pts[:, None, s_ids]
            is_self = lt == ls and self.exclude_self
            if is_self:
                r_vec = r_vec.copy()
                r_vec[0, diag, diag] = 1.0
            k_raw = self.kernel.eval_local_residual(r_vec.reshape(self.dim, -1), sigma)
            k_mat = (
                _normalize_kernel_eval(k_raw, self.n_out, self.n_in, (self.n_q * self.n_q,))
                .reshape(self.n_out, self.n_in, self.n_q, self.n_q)
                .astype(out_dtype, copy=is_self)
            )
            if is_self:
                k_mat[:, :, diag, diag] = -self.w_smooth_at_zero[lev_max].astype(out_dtype, copy=False)[:, :, None]
            out[:, :, t_ids] += np.einsum("oijm,rim->roj", k_mat, charges_tree_host[:, :, s_ids])
        return out

    def _coerce_to_tree_dev(
        self,
        arr: cla.Array | np.ndarray,
        *,
        in_tree_order: bool,
        expected_shape: tuple[int, ...],
        target_dtype: np.dtype,
        local_dtype: np.dtype | None,
        tf: str,
        alloc: Any,
        name: str,
        flatten_1d: bool = False,
    ) -> tuple[cla.Array, cla.Array | None]:
        """Coerce host/device array to tree-ordered device buffer (plus optional mixed-FP64 copy)."""
        _, cla = _require_pyopencl()
        queue = self.queue
        need_local = local_dtype is not None and local_dtype != target_dtype

        def _maybe_flat(a: cla.Array) -> cla.Array:
            return a.reshape(self.n_pts) if flatten_1d else a

        if isinstance(arr, cla.Array):
            if flatten_1d:
                if arr.size != self.n_pts:
                    raise ValueError(f"{name} size {arr.size} != {self.n_pts}")
            elif arr.shape != expected_shape:
                raise ValueError(f"{name} shape {arr.shape} != {expected_shape}")
            if in_tree_order:
                arr_c = ensure_contiguous_device(queue, arr)
                loc_dev = (
                    _maybe_flat(
                        arr_c
                        if np.dtype(arr_c.dtype) == local_dtype
                        else arr_c.with_queue(queue).astype(local_dtype, queue=queue)
                    )
                    if need_local
                    else None
                )
                work_dev = _maybe_flat(
                    arr_c
                    if np.dtype(arr_c.dtype) == target_dtype
                    else arr_c.with_queue(queue).astype(target_dtype, queue=queue)
                )
                return work_dev, loc_dev
            if self.n_pts < (1 << 31):
                arr_2d = ensure_contiguous_device(queue, arr).reshape(1, self.n_pts) if flatten_1d else arr
                if need_local:
                    assert local_dtype is not None
                    loc_2d, _ = self._permute_channels_device(
                        arr_2d, self._get_user_source_ids_dev(),
                        out_dtype=local_dtype, transform=tf, allocator=alloc,
                    )
                    loc_dev = _maybe_flat(loc_2d)
                    work_dev = loc_dev.with_queue(queue).astype(target_dtype, queue=queue)
                    return work_dev, loc_dev
                work_2d, _ = self._permute_channels_device(
                    arr_2d, self._get_user_source_ids_dev(),
                    out_dtype=target_dtype, transform=tf, allocator=alloc,
                )
                return _maybe_flat(work_2d), None
            arr_np = arr.get(queue=queue)
            arr_np = arr_np.ravel()[self.user_source_ids_host] if flatten_1d else arr_np[:, self.user_source_ids_host]
        else:
            arr_np = np.asarray(arr)
            if flatten_1d:
                arr_np = arr_np.ravel()
                if arr_np.size != self.n_pts:
                    raise ValueError(f"{name} size {arr_np.size} != {self.n_pts}")
                if not in_tree_order:
                    arr_np = arr_np[self.user_source_ids_host]
            else:
                if arr_np.shape != expected_shape:
                    raise ValueError(f"{name} shape {arr_np.shape} != {expected_shape}")
                if not in_tree_order:
                    arr_np = arr_np[:, self.user_source_ids_host]

        loc_dev = (
            cla.to_device(queue, np.ascontiguousarray(arr_np, dtype=local_dtype))
            if need_local
            else None
        )
        work_dev = cla.to_device(queue, np.ascontiguousarray(arr_np, dtype=target_dtype))
        return work_dev, loc_dev

    def _fill_shards_zero(
        self,
        shards: tuple[cla.Array, ...],
        scale_shards: tuple[cla.Array, ...] | None,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Zero-fill proxy buffer shards (and optional FP16 scale shards)."""
        cl, _ = _require_pyopencl()
        evts = list(wait_for)
        for shard in shards:
            shard.fill(0, queue=self.queue)
            evts.extend(getattr(shard, "events", ()))
        if scale_shards is not None:
            for sc in scale_shards:
                sc.fill(np.float32(0.0), queue=self.queue)
                evts.extend(getattr(sc, "events", ()))
        return cl.enqueue_marker(self.queue, wait_for=evts or None)

    def _load_leaf_chunk(
        self,
        charges_tree_dev: cla.Array,
        weights_tree_dev: cla.Array | None,
        gidx_slice: cla.Array,
        leaf_pos_slice: cla.Array | None,
        leaf_f16: tuple[cla.Array, cla.Array] | None,
        *,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> tuple[cla.Array, cl.Event]:
        """Gather a leaf chunk (unpacking from FP16 storage if active) and apply weights."""
        cl, _ = _require_pyopencl()
        queue = self.queue
        if leaf_f16 is not None and leaf_pos_slice is not None:
            bits_src, scales_src = leaf_f16
            f_out, ev_u = gather_unpack_fp16_boxes(
                queue, bits_src, scales_src, leaf_pos_slice,
                accumulate=False, transform=tf, wait_for=[evt], allocator=alloc,
            )
            if weights_tree_dev is not None:
                w_sub, ev_w = gather_leaf_particles(
                    queue, weights_tree_dev.reshape(1, self.n_pts), gidx_slice,
                    weights_dev=None, transform=tf, wait_for=[ev_u], allocator=alloc,
                )
                f_out.add_event(ev_u)
                w_sub.add_event(ev_w)
                if int(f_out.shape[1]) == 1:
                    f_out *= w_sub
                else:
                    w_q = w_sub[:, 0, :]
                    for ch_i in range(int(f_out.shape[1])):
                        f_out[:, ch_i, :] *= w_q
                ev_u = cl.enqueue_marker(queue, wait_for=[ev_w, *getattr(f_out, "events", ())])
                del w_sub
            return f_out, ev_u
        return gather_leaf_particles(
            queue, charges_tree_dev, gidx_slice, weights_dev=weights_tree_dev,
            transform=tf, wait_for=[evt], allocator=alloc,
        )

    def _use_sym_pw_3d(self, lp_plan: _LevelPWPlan, tf: str) -> bool:
        """Return ``True`` when *lp_plan* should use even/odd symmetric 3D PW kernels."""
        if lp_plan.sym_real_mats_dev is None or self.dim != 3 or self.is_complex:
            return False
        tf_kind, _ = resolve_transform_kind(self.queue, tf)
        return not (tf_kind == "gpu" and self.n_proxy < 16)

    def _eval_proxy2pw(
        self,
        src_proxy: cla.Array,
        lp_plan: _LevelPWPlan,
        *,
        out_pw_dev: cla.Array | None = None,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> tuple[cla.Array, cl.Event]:
        """Transform proxy boxes to plane-wave coefficients using symmetric fast path if eligible."""
        if self._use_sym_pw_3d(lp_plan, tf):
            assert lp_plan.sym_real_mats_dev is not None
            c_fwd, s_fwd, c_fwd_t, s_fwd_t = lp_plan.sym_real_mats_dev[:4]
            pw_shape = (
                int(lp_plan.symbol_dev.shape[2]),
                int(lp_plan.symbol_dev.shape[3]),
                int(lp_plan.symbol_dev.shape[4]),
            )
            return dmk_sym_proxy2pw_3d(
                self.queue,
                src_proxy,
                c_fwd,
                s_fwd,
                c_fwd_t,
                s_fwd_t,
                pw_shape=pw_shape,
                out_pw_dev=out_pw_dev,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
        return tensor_contract_nd(
            self.queue,
            src_proxy,
            lp_plan.proxy2pw_mats_dev,
            out_dev=out_pw_dev,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )

    def _eval_pw2proxy(
        self,
        loc_pw: cla.Array,
        lp_plan: _LevelPWPlan,
        *,
        out_dev: cla.Array | None = None,
        accumulate: bool = False,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> tuple[cla.Array, cl.Event]:
        """Transform plane-wave locals to proxy boxes using symmetric fast path if eligible."""
        if self._use_sym_pw_3d(lp_plan, tf):
            assert lp_plan.sym_real_mats_dev is not None
            c_inv_t, s_inv_t, c_half, s_half = lp_plan.sym_real_mats_dev[4:8]
            return dmk_sym_pw2proxy_3d(
                self.queue,
                loc_pw,
                c_inv_t,
                s_inv_t,
                c_half,
                s_half,
                n_proxy=self.n_proxy,
                out_dev=out_dev,
                accumulate=accumulate,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
        return tensor_contract_nd(
            self.queue,
            loc_pw,
            lp_plan.pw2proxy_mats_dev,
            out_dev=out_dev,
            out_dtype=self.proxy_dtype,
            accumulate=accumulate,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )

    def _octant_coarsen_3d(
        self,
        in_oct: cla.Array,
        mat_dev: cla.Array,
        n_in_ax: int,
        n_out_ax: int,
        *,
        out_dev: cla.Array | None = None,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> tuple[cla.Array, cl.Event]:
        """Tree-factored 3D octant coarsening ``(nb, ch, 2, n_in, 2, n_in, 2, n_in) -> (nb, ch, n_out^3)``."""
        n_b, n_ch = int(in_oct.shape[0]), int(in_oct.shape[1])
        mat_t_dev = getattr(mat_dev, "_vol_cached_t_dev", None)
        t0, evt = dmk_real_contract_axis(
            self.queue,
            in_oct,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            4 * n_in_ax * n_in_ax,
            2 * n_in_ax,
            n_out_ax,
            1,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        t1, evt = dmk_real_contract_axis(
            self.queue,
            t0,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            2 * n_in_ax,
            2 * n_in_ax,
            n_out_ax,
            n_out_ax,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del t0
        out_arr, evt = dmk_real_contract_axis(
            self.queue,
            t1,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            1,
            2 * n_in_ax,
            n_out_ax,
            n_out_ax * n_out_ax,
            out_dev=None if out_dev is None else out_dev.reshape(n_b * n_ch, 1, n_out_ax, n_out_ax * n_out_ax),
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del t1
        res = out_dev if out_dev is not None else out_arr.reshape(n_b, n_ch, n_out_ax, n_out_ax, n_out_ax)
        attach_event(res, evt)
        return res, evt

    def _octant_refine_3d(
        self,
        in_parent: cla.Array,
        mat_dev: cla.Array,
        n_in_ax: int,
        n_out_ax: int,
        *,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> tuple[cla.Array, cl.Event]:
        """Tree-factored 3D octant refinement ``(nb, ch, n_in^3) -> (nb, ch, 2, n_out, 2, n_out, 2, n_out)``."""
        n_b, n_ch = int(in_parent.shape[0]), int(in_parent.shape[1])
        mat_t_dev = getattr(mat_dev, "_vol_cached_t_dev", None)
        t0, evt = dmk_real_contract_axis(
            self.queue,
            in_parent,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            1,
            n_in_ax,
            2 * n_out_ax,
            n_in_ax * n_in_ax,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        t1, evt = dmk_real_contract_axis(
            self.queue,
            t0,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            2 * n_out_ax,
            n_in_ax,
            2 * n_out_ax,
            n_in_ax,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del t0
        t2, evt = dmk_real_contract_axis(
            self.queue,
            t1,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            4 * n_out_ax * n_out_ax,
            n_in_ax,
            2 * n_out_ax,
            1,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del t1
        res = t2.reshape(n_b, n_ch, 2, n_out_ax, 2, n_out_ax, 2, n_out_ax)
        attach_event(res, evt)
        return res, evt

    def _run_pw_pass(
        self,
        src_slots: cla.Array,
        tgt_slots: cla.Array,
        lp_plan: _LevelPWPlan,
        translate_fn: Callable[[cla.Array, cl.Event], tuple[cla.Array, cl.Event]],
        *,
        src_slice: tuple[int, int] | None = None,
        tgt_slice: tuple[int, int] | None = None,
        accumulate_tgt: bool = True,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> cl.Event:
        """Execute Gather -> Proxy2PW -> Translate -> PW2Proxy -> Scatter for one PW pass."""
        direct_raw = len(self._proxy_q_shards) == 1 and not self._use_fp16_storage
        if direct_raw and src_slice is not None:
            src_proxy = self._proxy_q_shards[0][src_slice[0] : src_slice[1]]
            owned_src = False
        else:
            src_proxy, evt = self._gather_proxy(
                self._proxy_q_shards, src_slots, transform=tf, wait_for=[evt], allocator=alloc
            )
            owned_src = True
        src_pw, evt = self._eval_proxy2pw(src_proxy, lp_plan, tf=tf, alloc=alloc, evt=evt)
        if owned_src:
            del src_proxy
        loc_pw, evt = translate_fn(src_pw, evt)
        del src_pw
        if direct_raw and tgt_slice is not None:
            _, evt = self._eval_pw2proxy(
                loc_pw,
                lp_plan,
                out_dev=self._proxy_u_shards[0][tgt_slice[0] : tgt_slice[1]],
                accumulate=accumulate_tgt,
                tf=tf,
                alloc=alloc,
                evt=evt,
            )
            del loc_pw
            return evt
        loc_proxy, evt = self._eval_pw2proxy(loc_pw, lp_plan, tf=tf, alloc=alloc, evt=evt)
        del loc_pw
        evt = self._scatter_proxy(
            loc_proxy, tgt_slots, self._proxy_u_shards,
            accumulate=accumulate_tgt, transform=tf, wait_for=[evt], allocator=alloc,
        )
        del loc_proxy
        return evt

    def _run_stage1_p2proxy(
        self,
        charges_tree_dev: cla.Array,
        weights_tree_dev: cla.Array | None,
        leaf_chunk: int,
        *,
        tf: str,
        alloc: Any,
        n_rhs: int = 1,
    ) -> tuple[cl.Event, tuple[cla.Array, cla.Array] | None, bool]:
        """Stage 1: Stored leaf P2Proxy + fused streamed Leaf2Parent."""
        queue = self.queue
        n_ch_in = n_rhs * self.n_in
        q_shape = (self.q_order,) * self.dim
        evt = self._fill_shards_zero(self._proxy_q_shards, self._proxy_q_scales, [])

        leaf_f16: tuple[cla.Array, cla.Array] | None = None
        if self._use_fp16_storage and self.n_leaves > 0:
            raw_leaf_flat, evt = gather_leaf_particles(
                queue, charges_tree_dev, self.leaf_gather_idx_dev,
                weights_dev=None, transform=tf, wait_for=[evt], allocator=alloc,
            )
            bits_2d, sc_1d, evt = per_box_rescale_device(
                queue, raw_leaf_flat.reshape(self.n_leaves * n_ch_in, self.n_q),
                transform=tf, wait_for=[evt], allocator=alloc,
            )
            del raw_leaf_flat
            leaf_f16 = (
                bits_2d.reshape(self.n_leaves, n_ch_in, self.n_q),
                sc_1d.reshape(self.n_leaves, n_ch_in),
            )

        if self._stored_leaf_gather_idx_dev is not None and self._stored_leaf_proxy_slots_dev is not None:
            for c0 in range(0, self._n_stored_leaves, leaf_chunk):
                c1 = min(self._n_stored_leaves, c0 + leaf_chunk)
                leaf_q, evt = self._load_leaf_chunk(
                    charges_tree_dev, weights_tree_dev,
                    self._stored_leaf_gather_idx_dev[c0:c1],
                    None if self._stored_leaf_pos_dev is None else self._stored_leaf_pos_dev[c0:c1],
                    leaf_f16, tf=tf, alloc=alloc, evt=evt,
                )
                leaf_proxy_q, evt = tensor_contract_nd(
                    queue, leaf_q.reshape(c1 - c0, n_ch_in, *q_shape), self.p2proxy_mats_dev,
                    transform=tf, wait_for=[evt], allocator=alloc,
                )
                del leaf_q
                evt = self._scatter_proxy(
                    leaf_proxy_q, self._stored_leaf_proxy_slots_dev[c0:c1], self._proxy_q_shards,
                    accumulate=False, transform=tf, wait_for=[evt], allocator=alloc,
                )
                del leaf_proxy_q

        did_chunk_work = False
        if self._streamed_shared_parent_slots_dev is not None:
            shared_pa = self._streamed_shared_parent_slots_dev
            n_sl = int(shared_pa.size)
            use_oct_factored = (
                self.dim == 3
                and not self.is_complex
                and len(self._proxy_q_shards) == 1
                and self._streamed_oct_gidx_dev is not None
            )
            if use_oct_factored:
                assert self._streamed_oct_gidx_dev is not None
                bytes_per_pa = (
                    max(8 * self.n_q, 4 * self.q_order * self.q_order * self.n_proxy, 2 * self.q_order * self.n_proxy * self.n_proxy, self.n_proxy**3)
                    * 2
                    * n_ch_in
                    * self.proxy_dtype.itemsize
                )
                oct_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_pa))
                did_chunk_work = n_sl > oct_chunk
                direct_slice = (
                    self._streamed_shared_parent_slice
                    if not self._use_fp16_storage
                    else None
                )
                for c0 in range(0, n_sl, oct_chunk):
                    c1 = min(n_sl, c0 + oct_chunk)
                    sub_gidx = self._streamed_oct_gidx_dev[c0:c1]
                    sub_lpos = (
                        None
                        if self._streamed_oct_lpos_dev is None
                        else self._streamed_oct_lpos_dev[c0:c1]
                    )
                    in_oct, evt = dmk_gather_octant_leaves_3d(
                        queue,
                        charges_tree_dev,
                        weights_tree_dev,
                        sub_gidx,
                        q_order=self.q_order,
                        leaf_f16=leaf_f16,
                        oct_lpos_dev=sub_lpos,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    if direct_slice is not None:
                        s0 = direct_slice[0] + c0
                        s1 = direct_slice[0] + c1
                        _, evt = self._octant_coarsen_3d(
                            in_oct,
                            self._m_l2p_stack_dev,
                            self.q_order,
                            self.n_proxy,
                            out_dev=self._proxy_q_shards[0][s0:s1],
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        del in_oct
                    else:
                        coarsened_pa, evt = self._octant_coarsen_3d(
                            in_oct,
                            self._m_l2p_stack_dev,
                            self.q_order,
                            self.n_proxy,
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        del in_oct
                        evt = self._scatter_proxy(
                            coarsened_pa,
                            shared_pa[c0:c1],
                            self._proxy_q_shards,
                            accumulate=False,
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                        del coarsened_pa
            else:
                did_chunk_work = n_sl > leaf_chunk
                active_slots = [
                    (slot, gidx, lpos)
                    for slot, (gidx, lpos) in enumerate(
                        zip(self._streamed_slot_gather_idx_dev, self._streamed_slot_leaf_pos_dev, strict=True)
                    )
                    if gidx is not None
                ]
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    coarsened_accum: cla.Array | None = None
                    for slot, gidx, lpos in active_slots:
                        leaf_q, evt = self._load_leaf_chunk(
                            charges_tree_dev, weights_tree_dev, gidx[c0:c1],
                            None if lpos is None else lpos[c0:c1], leaf_f16, tf=tf, alloc=alloc, evt=evt,
                        )
                        coarsened_accum, evt = tensor_contract_nd(
                            queue, leaf_q.reshape(c1 - c0, n_ch_in, *q_shape), self.leaf2parent_mats_dev[slot],
                            out_dev=coarsened_accum, accumulate=(coarsened_accum is not None),
                            transform=tf, wait_for=[evt], allocator=alloc,
                        )
                        del leaf_q
                    assert coarsened_accum is not None
                    evt = self._scatter_proxy(
                        coarsened_accum, shared_pa[c0:c1], self._proxy_q_shards,
                        accumulate=False, transform=tf, wait_for=[evt], allocator=alloc,
                    )
                    del coarsened_accum
        else:
            for slot, (gidx, pa_slots, lpos) in enumerate(
                zip(
                    self._streamed_slot_gather_idx_dev,
                    self._streamed_slot_parent_slots_dev,
                    self._streamed_slot_leaf_pos_dev,
                    strict=True,
                )
            ):
                if gidx is None or pa_slots is None:
                    continue
                n_sl = int(pa_slots.size)
                did_chunk_work = did_chunk_work or (n_sl > leaf_chunk)
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    leaf_q, evt = self._load_leaf_chunk(
                        charges_tree_dev, weights_tree_dev, gidx[c0:c1],
                        None if lpos is None else lpos[c0:c1], leaf_f16, tf=tf, alloc=alloc, evt=evt,
                    )
                    coarsened_q, evt = tensor_contract_nd(
                        queue, leaf_q.reshape(c1 - c0, n_ch_in, *q_shape), self.leaf2parent_mats_dev[slot],
                        transform=tf, wait_for=[evt], allocator=alloc,
                    )
                    del leaf_q
                    evt = self._scatter_proxy(
                        coarsened_q, pa_slots[c0:c1], self._proxy_q_shards,
                        accumulate=True, transform=tf, wait_for=[evt], allocator=alloc,
                    )
                    del coarsened_q

        if did_chunk_work and alloc.held_blocks >= 24:
            evt.wait()
            alloc.free_held()
        return evt, leaf_f16, did_chunk_work

    def _run_stage2_upward(
        self, *, tf: str, alloc: Any, evt: cl.Event, n_rhs: int = 1
    ) -> cl.Event:
        """Stage 2: Upward pass Proxy2Parent on stored proxy boxes."""
        n_ch_in = n_rhs * self.n_in
        for oct_map in reversed(self.octant_levels):
            if (
                self.dim == 3
                and not self.is_complex
                and len(self._proxy_q_shards) == 1
                and oct_map.shared_parents_dev is not None
                and oct_map.oct_children_dev is not None
            ):
                shared_pa = oct_map.shared_parents_dev
                n_pa = int(shared_pa.size)
                bytes_per_pa = 12 * n_ch_in * (self.n_proxy**3) * self.proxy_dtype.itemsize
                oct_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_pa))
                direct_slice = (
                    oct_map.shared_parents_slice if not self._use_fp16_storage else None
                )
                src_scales = (
                    self._proxy_q_scales[0] if self._proxy_q_scales is not None else None
                )
                for c0 in range(0, n_pa, oct_chunk):
                    c1 = min(n_pa, c0 + oct_chunk)
                    in_oct, evt = dmk_gather_octants_3d(
                        self.queue,
                        self._proxy_q_shards[0],
                        oct_map.oct_children_dev[c0:c1],
                        src_scales_dev=src_scales,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    if direct_slice is not None:
                        s0 = direct_slice[0] + c0
                        s1 = direct_slice[0] + c1
                        _, evt = self._octant_coarsen_3d(
                            in_oct,
                            self._m_coa_stack_dev,
                            self.n_proxy,
                            self.n_proxy,
                            out_dev=self._proxy_q_shards[0][s0:s1],
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        del in_oct
                    else:
                        coarsened_pa, evt = self._octant_coarsen_3d(
                            in_oct,
                            self._m_coa_stack_dev,
                            self.n_proxy,
                            self.n_proxy,
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        del in_oct
                        evt = self._scatter_proxy(
                            coarsened_pa,
                            shared_pa[c0:c1],
                            self._proxy_q_shards,
                            accumulate=False,
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                        del coarsened_pa
            elif oct_map.shared_parents_dev is not None:
                accum: cla.Array | None = None
                for slot, ch_dev in enumerate(oct_map.slot_children_dev):
                    if ch_dev is None:
                        continue
                    child_q, evt = self._gather_proxy(
                        self._proxy_q_shards, ch_dev, transform=tf, wait_for=[evt], allocator=alloc
                    )
                    accum, evt = tensor_contract_nd(
                        self.queue, child_q, self.proxy2parent_mats_dev[slot],
                        out_dev=accum, accumulate=(accum is not None),
                        transform=tf, wait_for=[evt], allocator=alloc,
                    )
                    del child_q
                if accum is not None:
                    evt = self._scatter_proxy(
                        accum, oct_map.shared_parents_dev, self._proxy_q_shards,
                        accumulate=True, transform=tf, wait_for=[evt], allocator=alloc,
                    )
                    del accum
            else:
                for slot, (ch_dev, pa_dev) in enumerate(
                    zip(oct_map.slot_children_dev, oct_map.slot_parents_dev, strict=True)
                ):
                    if ch_dev is None or pa_dev is None:
                        continue
                    child_q, evt = self._gather_proxy(
                        self._proxy_q_shards, ch_dev, transform=tf, wait_for=[evt], allocator=alloc
                    )
                    coarsened_q, evt = tensor_contract_nd(
                        self.queue, child_q, self.proxy2parent_mats_dev[slot],
                        transform=tf, wait_for=[evt], allocator=alloc,
                    )
                    evt = self._scatter_proxy(
                        coarsened_q, pa_dev, self._proxy_q_shards,
                        accumulate=True, transform=tf, wait_for=[evt], allocator=alloc,
                    )
        return evt

    def _run_stage3_and_4_pw(
        self, *, tf: str, alloc: Any, evt: cl.Event, n_rhs: int = 1
    ) -> tuple[cl.Event, bool]:
        """Stage 3 (Root G_root) and Stage 4 (Multilevel difference D_ell) PW passes."""
        cl, cla = _require_pyopencl()
        queue = self.queue
        n_ch_in = n_rhs * self.n_in
        n_ch_out = n_rhs * self.n_out
        evt = self._fill_shards_zero(self._proxy_u_shards, self._proxy_u_scales, [evt])

        def _csr_tr(
            spw: cla.Array,
            symbol_dev: cla.Array,
            shifts_1d_dev: tuple[cla.Array, ...],
            csr_starts_dev: cla.Array,
            pair_sbox_dev: cla.Array,
            pair_sids_1d_dev: tuple[cla.Array, ...],
            ev: cl.Event,
        ) -> tuple[cla.Array, cl.Event]:
            if n_rhs == 1:
                return pw_colleague_translate(
                    queue, spw, symbol_dev, shifts_1d_dev,
                    csr_starts_dev, pair_sbox_dev, pair_sids_1d_dev,
                    transform=tf, wait_for=[ev], allocator=alloc,
                )
            pw_sh = tuple(int(s) for s in spw.shape[2:])
            n_src_b = int(spw.shape[0])
            loc, ev_o = pw_colleague_translate_batch(
                queue,
                spw.reshape(n_src_b, n_rhs, self.n_in, *pw_sh),
                symbol_dev,
                shifts_1d_dev,
                csr_starts_dev,
                pair_sbox_dev,
                pair_sids_1d_dev,
                transform=tf,
                wait_for=[ev],
                allocator=alloc,
            )
            n_tgt_b = int(loc.shape[0])
            return loc.reshape(n_tgt_b, n_ch_out, *pw_sh), ev_o

        def _dir_tr(
            spw: cla.Array,
            symbol_dev: cla.Array,
            shifts_minus_dev: tuple[cla.Array, ...],
            shifts_plus_dev: tuple[cla.Array, ...],
            nbr_minus_dev: tuple[cla.Array, ...],
            nbr_plus_dev: tuple[cla.Array, ...],
            has_minus_dev: tuple[cla.Array, ...],
            has_plus_dev: tuple[cla.Array, ...],
            ev: cl.Event,
            *,
            inner_slice: tuple[int, int] | None = None,
            nbr_self_0_dev: cla.Array | None = None,
        ) -> tuple[cla.Array, cl.Event]:
            if n_rhs == 1:
                return pw_directional_colleague_translate(
                    queue, spw, symbol_dev, shifts_minus_dev, shifts_plus_dev,
                    nbr_minus_dev, nbr_plus_dev,
                    has_minus_dev=has_minus_dev, has_plus_dev=has_plus_dev,
                    inner_slice=inner_slice, nbr_self_0_dev=nbr_self_0_dev,
                    transform=tf, wait_for=[ev], allocator=alloc,
                )
            pw_sh = tuple(int(s) for s in spw.shape[2:])
            n_src_b = int(spw.shape[0])
            loc, ev_o = pw_directional_colleague_translate_batch(
                queue,
                spw.reshape(n_src_b, n_rhs, self.n_in, *pw_sh),
                symbol_dev,
                shifts_minus_dev,
                shifts_plus_dev,
                nbr_minus_dev,
                nbr_plus_dev,
                has_minus_dev=has_minus_dev,
                has_plus_dev=has_plus_dev,
                inner_slice=inner_slice,
                nbr_self_0_dev=nbr_self_0_dev,
                transform=tf,
                wait_for=[ev],
                allocator=alloc,
            )
            n_tgt_b = int(loc.shape[0])
            return loc.reshape(n_tgt_b, n_ch_out, *pw_sh), ev_o

        rp = self.root_pw_plan
        if self._use_fp16_storage:
            evt = self._run_pw_pass(
                self._root_slot_dev, self._root_slot_dev, rp,
                lambda src_pw, ev: _csr_tr(
                    src_pw, rp.symbol_dev, rp.shifts_1d_dev,
                    rp.csr_starts_dev, rp.pair_sbox_dev, rp.pair_sids_1d_dev, ev,
                ),
                accumulate_tgt=False,
                tf=tf, alloc=alloc, evt=evt,
            )
        else:
            root_pw_src, evt = self._eval_proxy2pw(
                self._proxy_q_shards[0][0:1], rp, tf=tf, alloc=alloc, evt=evt
            )
            root_pw_loc, evt = _csr_tr(
                root_pw_src, rp.symbol_dev, rp.shifts_1d_dev,
                rp.csr_starts_dev, rp.pair_sbox_dev, rp.pair_sids_1d_dev, evt,
            )
            _, evt = self._eval_pw2proxy(
                root_pw_loc, rp,
                out_dev=self._proxy_u_shards[0][0:1], accumulate=False,
                tf=tf, alloc=alloc, evt=evt,
            )

        heavy_workspace = False
        direct_raw = len(self._proxy_q_shards) == 1 and not self._use_fp16_storage
        for lp in self.diff_pw_plans:
            if lp.n_active == 0 or lp.n_pairs == 0:
                continue
            acc_lvl = lp.level == 0
            eff_slabs = lp.slabs if n_rhs == 1 else self._get_batch_slabs(lp, n_rhs)
            if eff_slabs is not None and lp.shifts_minus_dev is not None and lp.shifts_plus_dev is not None:
                heavy_workspace = True
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
                pw_shape = tuple(int(s) for s in lp.symbol_dev.shape[2:])
                box_pw_bytes = (
                    n_ch_in * int(math.prod(pw_shape)) * self.complex_dtype.itemsize
                )
                carry_pw: cla.Array | None = None
                prev_slab: _PWSlabPlan | None = None
                for s_idx, slab in enumerate(eff_slabs):
                    n_halo = int(slab.halo_proxy_slots_dev.size)
                    overlap_planes = (
                        max(0, prev_slab.halo_stop - slab.halo_start)
                        if (prev_slab is not None and slab.plane_size > 0)
                        else 0
                    )
                    n_ov = overlap_planes * slab.plane_size
                    if carry_pw is not None and 0 < n_ov < n_halo:
                        src_pw = cla.empty(
                            queue, (n_halo, n_ch_in, *pw_shape), dtype=self.complex_dtype, allocator=alloc
                        )
                        cp_evt = cl.enqueue_copy(
                            queue,
                            src_pw.data,
                            carry_pw.data,
                            byte_count=n_ov * box_pw_bytes,
                            wait_for=[evt],
                        )
                        del carry_pw
                        carry_pw = None
                        new_slots = slab.halo_proxy_slots_dev[n_ov:]
                        src_new, evt_new = self._gather_proxy(
                            self._proxy_q_shards, new_slots, transform=tf, wait_for=[evt], allocator=alloc
                        )
                        _, evt_p2 = self._eval_proxy2pw(
                            src_new,
                            lp,
                            out_pw_dev=src_pw[n_ov:],
                            tf=tf,
                            alloc=alloc,
                            evt=evt_new,
                        )
                        del src_new
                        evt = cl.enqueue_marker(queue, wait_for=[cp_evt, evt_p2])
                    else:
                        if carry_pw is not None:
                            del carry_pw
                            carry_pw = None
                        src_proxy, evt = self._gather_proxy(
                            self._proxy_q_shards, slab.halo_proxy_slots_dev,
                            transform=tf, wait_for=[evt], allocator=alloc,
                        )
                        src_pw, evt = self._eval_proxy2pw(
                            src_proxy, lp, tf=tf, alloc=alloc, evt=evt
                        )
                        del src_proxy

                    # Save overlapping tail planes for the next slab before translating & freeing src_pw
                    if s_idx + 1 < len(eff_slabs) and slab.plane_size > 0:
                        nxt_slab = eff_slabs[s_idx + 1]
                        nxt_ov_planes = max(0, slab.halo_stop - nxt_slab.halo_start)
                        nxt_ov = nxt_ov_planes * slab.plane_size
                        if (
                            0 < nxt_ov < n_halo
                            and nxt_ov * box_pw_bytes <= self.max_workspace_bytes // 2
                        ):
                            carry_pw = cla.empty(
                                queue,
                                (nxt_ov, n_ch_in, *pw_shape),
                                dtype=self.complex_dtype,
                                allocator=alloc,
                            )
                            cp_save = cl.enqueue_copy(
                                queue,
                                carry_pw.data,
                                src_pw.data,
                                src_offset=(n_halo - nxt_ov) * box_pw_bytes,
                                byte_count=nxt_ov * box_pw_bytes,
                                wait_for=[evt],
                            )
                            evt = cp_save

                    loc_pw, evt = _dir_tr(
                        src_pw, lp.symbol_dev, lp.shifts_minus_dev, lp.shifts_plus_dev,
                        slab.nbr_minus_dev, slab.nbr_plus_dev,
                        slab.has_minus_dev, slab.has_plus_dev, evt,
                        inner_slice=(slab.inner_offset, slab.inner_count),
                        nbr_self_0_dev=slab.nbr_self_0_dev,
                    )
                    del src_pw
                    if direct_raw and slab.tgt_slice is not None:
                        _, evt = self._eval_pw2proxy(
                            loc_pw,
                            lp,
                            out_dev=self._proxy_u_shards[0][slab.tgt_slice[0] : slab.tgt_slice[1]],
                            accumulate=acc_lvl,
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        del loc_pw
                    else:
                        loc_proxy, evt = self._eval_pw2proxy(
                            loc_pw, lp, tf=tf, alloc=alloc, evt=evt
                        )
                        del loc_pw
                        evt = self._scatter_proxy(
                            loc_proxy, slab.tgt_proxy_slots_dev, self._proxy_u_shards,
                            accumulate=acc_lvl, transform=tf, wait_for=[evt], allocator=alloc,
                        )
                        del loc_proxy
                    prev_slab = slab
                if carry_pw is not None:
                    del carry_pw
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
            elif lp.csr_chunks is not None:
                heavy_workspace = True
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
                prev_shape: tuple[int, int] | None = None
                for ch in lp.csr_chunks:
                    cur_shape = (int(ch.src_proxy_slots_dev.size), int(ch.tgt_proxy_slots_dev.size))
                    if prev_shape is not None and cur_shape != prev_shape and alloc.held_blocks > 0:
                        evt.wait()
                        alloc.free_held()
                    prev_shape = cur_shape
                    evt = self._run_pw_pass(
                        ch.src_proxy_slots_dev, ch.tgt_proxy_slots_dev, lp,
                        lambda spw, ev, _lp=lp, _ch=ch: _csr_tr(
                            spw, _lp.symbol_dev, _lp.shifts_1d_dev,
                            _ch.csr_starts_dev, _ch.pair_sbox_dev, _ch.pair_sids_1d_dev, ev,
                        ),
                        accumulate_tgt=acc_lvl,
                        tf=tf, alloc=alloc, evt=evt,
                    )
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
            else:
                use_dir = (
                    lp.nbr_minus_dev is not None
                    and lp.has_minus_dev is not None
                    and lp.nbr_plus_dev is not None
                    and lp.has_plus_dev is not None
                    and lp.shifts_minus_dev is not None
                    and lp.shifts_plus_dev is not None
                )
                if use_dir:
                    assert (
                        lp.shifts_minus_dev is not None
                        and lp.shifts_plus_dev is not None
                        and lp.nbr_minus_dev is not None
                        and lp.nbr_plus_dev is not None
                        and lp.has_minus_dev is not None
                        and lp.has_plus_dev is not None
                    )
                    tr_fn = lambda spw, ev, _lp=lp: _dir_tr(  # noqa: E731
                        spw, _lp.symbol_dev, _lp.shifts_minus_dev, _lp.shifts_plus_dev,
                        _lp.nbr_minus_dev, _lp.nbr_plus_dev,
                        _lp.has_minus_dev, _lp.has_plus_dev, ev,
                    )
                else:
                    tr_fn = lambda spw, ev, _lp=lp: _csr_tr(  # noqa: E731
                        spw, _lp.symbol_dev, _lp.shifts_1d_dev,
                        _lp.csr_starts_dev, _lp.pair_sbox_dev, _lp.pair_sids_1d_dev, ev,
                    )
                evt = self._run_pw_pass(
                    lp.active_boxes_dev, lp.active_boxes_dev, lp, tr_fn,
                    src_slice=lp.active_slice,
                    tgt_slice=lp.active_slice,
                    accumulate_tgt=acc_lvl,
                    tf=tf, alloc=alloc, evt=evt,
                )
        return evt, heavy_workspace

    def _run_stage5_downward(
        self, *, tf: str, alloc: Any, evt: cl.Event, n_rhs: int = 1
    ) -> cl.Event:
        """Stage 5: Downward pass Parent2Child on stored proxy boxes."""
        n_ch_out = n_rhs * self.n_out
        for oct_map in self.octant_levels:
            if (
                self.dim == 3
                and not self.is_complex
                and len(self._proxy_u_shards) == 1
                and oct_map.shared_parents_dev is not None
                and oct_map.oct_children_dev is not None
            ):
                shared_pa = oct_map.shared_parents_dev
                n_pa = int(shared_pa.size)
                bytes_per_pa = 12 * n_ch_out * (self.n_proxy**3) * self.proxy_dtype.itemsize
                oct_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_pa))
                direct_slice = (
                    oct_map.shared_parents_slice if not self._use_fp16_storage else None
                )
                out_scales = (
                    self._proxy_u_scales[0] if self._proxy_u_scales is not None else None
                )
                for c0 in range(0, n_pa, oct_chunk):
                    c1 = min(n_pa, c0 + oct_chunk)
                    if direct_slice is not None:
                        parent_u = self._proxy_u_shards[0][direct_slice[0] + c0 : direct_slice[0] + c1]
                        owned_pa = False
                    else:
                        parent_u, evt = self._gather_proxy(
                            self._proxy_u_shards, shared_pa[c0:c1],
                            transform=tf, wait_for=[evt], allocator=alloc,
                        )
                        owned_pa = True
                    out_oct, evt = self._octant_refine_3d(
                        parent_u,
                        self._m_ref_stack_dev,
                        self.n_proxy,
                        self.n_proxy,
                        tf=tf,
                        alloc=alloc,
                        evt=evt,
                    )
                    if owned_pa:
                        del parent_u
                    evt = dmk_scatter_octants_3d(
                        self.queue,
                        out_oct,
                        oct_map.oct_children_dev[c0:c1],
                        self._proxy_u_shards[0],
                        out_scales_dev=out_scales,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                    )
                    del out_oct
            elif oct_map.shared_parents_dev is not None:
                parent_u, evt = self._gather_proxy(
                    self._proxy_u_shards, oct_map.shared_parents_dev,
                    transform=tf, wait_for=[evt], allocator=alloc,
                )
                for slot, ch_dev in enumerate(oct_map.slot_children_dev):
                    if ch_dev is None:
                        continue
                    child_u, evt = tensor_contract_nd(
                        self.queue, parent_u, self.parent2child_mats_dev[slot],
                        transform=tf, wait_for=[evt], allocator=alloc,
                    )
                    evt = self._scatter_proxy(
                        child_u, ch_dev, self._proxy_u_shards,
                        accumulate=True, transform=tf, wait_for=[evt], allocator=alloc,
                    )
                    del child_u
                del parent_u
            else:
                for slot, (ch_dev, pa_dev) in enumerate(
                    zip(oct_map.slot_children_dev, oct_map.slot_parents_dev, strict=True)
                ):
                    if ch_dev is None or pa_dev is None:
                        continue
                    parent_u, evt = self._gather_proxy(
                        self._proxy_u_shards, pa_dev, transform=tf, wait_for=[evt], allocator=alloc
                    )
                    child_u, evt = tensor_contract_nd(
                        self.queue, parent_u, self.parent2child_mats_dev[slot],
                        transform=tf, wait_for=[evt], allocator=alloc,
                    )
                    evt = self._scatter_proxy(
                        child_u, ch_dev, self._proxy_u_shards,
                        accumulate=True, transform=tf, wait_for=[evt], allocator=alloc,
                    )
        return evt

    def _run_stage6_proxy2p(
        self, leaf_chunk: int, *, tf: str, alloc: Any, evt: cl.Event, n_rhs: int = 1
    ) -> tuple[cla.Array, cl.Event]:
        """Stage 6: Stored leaf Proxy2P + fused streamed Parent2Leaf."""
        cl, cla = _require_pyopencl()
        queue = self.queue
        n_ch_out = n_rhs * self.n_out
        out_pot_tree_dev = cla.zeros(queue, (n_ch_out, self.n_pts), dtype=self.proxy_dtype)
        evt = cl.enqueue_marker(queue, wait_for=[evt, *getattr(out_pot_tree_dev, "events", ())])

        def _eval_and_scatter(parent_u: cla.Array, mats: tuple[cla.Array, ...], gidx_slice: cla.Array, nc: int, ev: cl.Event) -> cl.Event:
            leaf_u, ev = tensor_contract_nd(
                queue, parent_u, mats, transform=tf, wait_for=[ev], allocator=alloc
            )
            _, ev = scatter_add_leaf_particles(
                queue, leaf_u.reshape(nc, n_ch_out, self.n_q), gidx_slice,
                out_pot_tree_dev, accumulate=False, transform=tf, wait_for=[ev],
            )
            del leaf_u
            return ev

        if self._stored_leaf_gather_idx_dev is not None and self._stored_leaf_proxy_slots_dev is not None:
            for c0 in range(0, self._n_stored_leaves, leaf_chunk):
                c1 = min(self._n_stored_leaves, c0 + leaf_chunk)
                leaf_proxy_u, evt = self._gather_proxy(
                    self._proxy_u_shards, self._stored_leaf_proxy_slots_dev[c0:c1],
                    transform=tf, wait_for=[evt], allocator=alloc,
                )
                evt = _eval_and_scatter(
                    leaf_proxy_u, self.proxy2p_mats_dev, self._stored_leaf_gather_idx_dev[c0:c1], c1 - c0, evt
                )
                del leaf_proxy_u

        if self._streamed_shared_parent_slots_dev is not None:
            shared_pa = self._streamed_shared_parent_slots_dev
            n_sl = int(shared_pa.size)
            use_oct_factored = (
                self.dim == 3
                and not self.is_complex
                and len(self._proxy_u_shards) == 1
                and self._streamed_oct_gidx_dev is not None
            )
            if use_oct_factored:
                assert self._streamed_oct_gidx_dev is not None
                bytes_per_pa = (
                    max(8 * self.n_q, 4 * self.q_order * self.q_order * self.n_proxy, 2 * self.q_order * self.n_proxy * self.n_proxy, self.n_proxy**3)
                    * 2
                    * n_ch_out
                    * self.proxy_dtype.itemsize
                )
                oct_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_pa))
                direct_slice = (
                    self._streamed_shared_parent_slice if not self._use_fp16_storage else None
                )
                for c0 in range(0, n_sl, oct_chunk):
                    c1 = min(n_sl, c0 + oct_chunk)
                    if direct_slice is not None:
                        parent_u = self._proxy_u_shards[0][direct_slice[0] + c0 : direct_slice[0] + c1]
                        owned_pa = False
                    else:
                        parent_u, evt = self._gather_proxy(
                            self._proxy_u_shards, shared_pa[c0:c1],
                            transform=tf, wait_for=[evt], allocator=alloc,
                        )
                        owned_pa = True
                    out_oct, evt = self._octant_refine_3d(
                        parent_u,
                        self._m_p2l_stack_dev,
                        self.n_proxy,
                        self.q_order,
                        tf=tf,
                        alloc=alloc,
                        evt=evt,
                    )
                    if owned_pa:
                        del parent_u
                    evt = dmk_scatter_octant_leaves_3d(
                        queue,
                        out_oct,
                        self._streamed_oct_gidx_dev[c0:c1],
                        out_pot_tree_dev,
                        q_order=self.q_order,
                        transform=tf,
                        wait_for=[evt],
                    )
                    del out_oct
            else:
                active_slots = [(s, g) for s, g in enumerate(self._streamed_slot_gather_idx_dev) if g is not None]
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    parent_u, evt = self._gather_proxy(
                        self._proxy_u_shards, shared_pa[c0:c1], transform=tf, wait_for=[evt], allocator=alloc
                    )
                    for slot, gidx in active_slots:
                        evt = _eval_and_scatter(parent_u, self.parent2leaf_mats_dev[slot], gidx[c0:c1], c1 - c0, evt)
                    del parent_u
        else:
            for slot, (gidx, pa_slots) in enumerate(
                zip(self._streamed_slot_gather_idx_dev, self._streamed_slot_parent_slots_dev, strict=True)
            ):
                if gidx is None or pa_slots is None:
                    continue
                n_sl = int(pa_slots.size)
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    parent_u, evt = self._gather_proxy(
                        self._proxy_u_shards, pa_slots[c0:c1], transform=tf, wait_for=[evt], allocator=alloc
                    )
                    evt = _eval_and_scatter(parent_u, self.parent2leaf_mats_dev[slot], gidx[c0:c1], c1 - c0, evt)
                    del parent_u
        return out_pot_tree_dev, evt

    def _run_stage7_external_local(
        self,
        out_pot_tree_dev: cla.Array,
        charges_tree_dev: cla.Array,
        charges_local_tree_dev: cla.Array | None,
        weights_tree_dev: cla.Array | None,
        weights_local_tree_dev: cla.Array | None,
        leaf_f16: tuple[cla.Array, cla.Array] | None,
        *,
        heavy_workspace: bool,
        tf: str,
        alloc: Any,
        evt: cl.Event,
        n_rhs: int = 1,
    ) -> cl.Event:
        """Stage 7 (external ``local_evaluator`` callback)."""
        cl, cla = _require_pyopencl()
        assert self.local_evaluator is not None
        queue = self.queue
        n_ch_in = n_rhs * self.n_in
        local_charges_dev = charges_local_tree_dev if charges_local_tree_dev is not None else charges_tree_dev
        local_weights_dev = (
            weights_local_tree_dev
            if (self.precision_mode == "mixed" and weights_local_tree_dev is not None)
            else weights_tree_dev
        )
        use_bare = (
            bool(getattr(self.local_evaluator, "_accepts_bare_density", False))
            and self._default_gl_weights_tree_dev is not None
            and weights_tree_dev is self._default_gl_weights_tree_dev
        )
        use_fp16 = leaf_f16 is not None and bool(getattr(self.local_evaluator, "_accepts_fp16_leaves", False))
        if heavy_workspace or alloc.held_blocks >= 24:
            evt.wait()
            alloc.free_held()
        elif not use_bare and not use_fp16:
            attach_event(out_pot_tree_dev, evt)

        weighted_dev: cla.Array | None = None
        if not use_bare and not use_fp16:
            if local_weights_dev is None:
                weighted_dev = local_charges_dev
            else:
                weighted_dev = cla.empty(
                    queue, (n_ch_in, self.n_pts), dtype=local_charges_dev.dtype, allocator=alloc
                )
                w_1d, c_q = local_weights_dev.with_queue(queue), local_charges_dev.with_queue(queue)
                for ch in range(n_ch_in):
                    weighted_dev[ch] = c_q[ch]
                    weighted_dev[ch] *= w_1d

        _missing = object()
        prev_tf = getattr(self, "_active_transform", _missing)
        self._active_transform = tf
        try:
            if n_rhs > 1 and bool(getattr(self.local_evaluator, "_supports_batch", False)):
                if use_fp16:
                    res_ev = self.local_evaluator.evaluate_batch(
                        self, local_charges_dev, out_pot_tree_dev, queue,
                        is_bare_density=use_bare, f_leaf_fp16=leaf_f16,
                        weights_tree_dev=weights_tree_dev, wait_for=[evt],
                    )
                elif use_bare:
                    res_ev = self.local_evaluator.evaluate_batch(
                        self, local_charges_dev, out_pot_tree_dev, queue,
                        is_bare_density=True, wait_for=[evt],
                    )
                else:
                    assert weighted_dev is not None
                    res_ev = self.local_evaluator.evaluate_batch(
                        self, weighted_dev, out_pot_tree_dev, queue, wait_for=[evt]
                    )
                if isinstance(res_ev, cl.Event):
                    evt = res_ev
                else:
                    local_evt = getattr(self.local_evaluator, "_last_event", None)
                    if local_evt is not None:
                        evt = local_evt
            elif n_rhs > 1:
                for r in range(n_rhs):
                    c_r = (
                        local_charges_dev[r * self.n_in : (r + 1) * self.n_in]
                        if (use_bare or use_fp16)
                        else weighted_dev[r * self.n_in : (r + 1) * self.n_in]  # type: ignore[index]
                    )
                    o_r = out_pot_tree_dev[r * self.n_out : (r + 1) * self.n_out]
                    if use_bare:
                        res_ev = self.local_evaluator(
                            self, c_r, o_r, queue, is_bare_density=True, wait_for=[evt]
                        )
                    else:
                        res_ev = self.local_evaluator(self, c_r, o_r, queue)
                    if isinstance(res_ev, cl.Event):
                        evt = res_ev
                    else:
                        local_evt = getattr(self.local_evaluator, "_last_event", None)
                        if local_evt is not None:
                            evt = local_evt
            elif use_fp16:
                self.local_evaluator(
                    self, local_charges_dev, out_pot_tree_dev, queue,
                    is_bare_density=use_bare, f_leaf_fp16=leaf_f16,
                    weights_tree_dev=weights_tree_dev, wait_for=[evt],
                )
                res_ev = None
            elif use_bare:
                self.local_evaluator(
                    self, local_charges_dev, out_pot_tree_dev, queue,
                    is_bare_density=True, wait_for=[evt],
                )
                res_ev = None
            else:
                assert weighted_dev is not None
                res_ev = self.local_evaluator(self, weighted_dev, out_pot_tree_dev, queue)
            if n_rhs == 1:
                if isinstance(res_ev, cl.Event):
                    evt = res_ev
                else:
                    local_evt = getattr(self.local_evaluator, "_last_event", None)
                    if local_evt is not None:
                        evt = local_evt
        finally:
            del weighted_dev
            if heavy_workspace or alloc.held_blocks >= 24:
                evt.wait()
                alloc.free_held()
            if prev_tf is _missing:
                if hasattr(self, "_active_transform"):
                    delattr(self, "_active_transform")
            else:
                self._active_transform = prev_tf
        return evt

    def evaluate(
        self,
        charges: cla.Array | np.ndarray,
        *,
        q_weights: cla.Array | np.ndarray | None = None,
        in_tree_order: bool = False,
        include_local: bool = True,
        transform: str | None = None,
        return_device: bool = False,
        return_work_dtype: bool | None = None,
        trace_precision: bool | None = None,
        _stage_snapshots: dict[str, np.ndarray] | None = None,
    ) -> cla.Array | np.ndarray:
        """Evaluate the DMK potential for input *charges*."""
        if self.backend == "loopty-c":
            from volumential.dmk._native_c import eval_dmk_solver_native_c

            return eval_dmk_solver_native_c(
                self,
                charges,
                q_weights=q_weights,
                in_tree_order=in_tree_order,
                include_local=include_local,
                return_device=return_device,
                return_work_dtype=return_work_dtype,
                trace_precision=trace_precision,
                _stage_snapshots=_stage_snapshots,
            )
        cl, cla = _require_pyopencl()
        tf = self.transform if transform is None else transform
        queue = self.queue
        alloc = self._mem_pool
        eff_return_work = self.return_work_dtype if return_work_dtype is None else bool(return_work_dtype)
        active_trace = (
            (self.trace_precision if trace_precision is None else bool(trace_precision))
            and _stage_snapshots is None
        )
        snaps: dict[str, np.ndarray] | None = (
            _stage_snapshots if _stage_snapshots is not None else ({} if active_trace else None)
        )

        # Normalize input shape to (n_in, n_pts) and resolve output dtype
        is_1d_input = False
        q_in: cla.Array | np.ndarray = charges if isinstance(charges, cla.Array) else np.asarray(charges)
        in_dtype_orig = np.dtype(q_in.dtype)
        if q_in.ndim == 1:
            if self.n_in != 1:
                raise ValueError(f"1D charges require n_in=1, got n_in={self.n_in}")
            is_1d_input = True
            q_in = q_in.reshape(1, self.n_pts)

        # Runtime dynamic-range / overflow safety guard for host inputs in narrow modes
        if (
            not isinstance(q_in, cla.Array)
            and self.precision_mode in ("fp16", "fp32", "mixed")
            and _stage_snapshots is None
        ):
            dr = self.precision_policy.check_dynamic_range(q_in, per_box=True)
            self._last_safety_margin = dr.safety_margin
            if self.precision_policy.allow_fallback:
                need_fp64 = (not dr.fp32_safe) and dr.reason != "nonfinite_values"
                need_fp32 = (
                    self.precision_mode == "fp16"
                    and not dr.fp16_safe
                    and dr.fp32_safe
                )
                if need_fp64 or need_fp32:
                    fb_mode = "fp64" if need_fp64 else "fp32"
                    fb_solver = (
                        self._get_fp64_trace_ref_solver()
                        if need_fp64
                        else self._get_fp32_fallback_solver()
                    )
                    fb_rep = resolve_precision(
                        fb_mode,
                        eps=self.precision_report.eps,
                        has_fp16=False,
                        is_complex=self.is_complex,
                        policy=self.precision_policy,
                    )
                    fb_report = PrecisionReport(
                        requested=self.precision_report.requested,
                        resolved=fb_rep.resolved,
                        work_real_dtype=fb_rep.work_real_dtype,
                        work_complex_dtype=fb_rep.work_complex_dtype,
                        storage_dtype=fb_rep.storage_dtype,
                        vram_ratio_vs_fp64=fb_rep.vram_ratio_vs_fp64,
                        stage_dtypes=fb_rep.stage_dtypes,
                        eps=self.precision_report.eps,
                        source="fallback_dynamic_range",
                        dynamic_range_safety_margin=dr.safety_margin,
                        fallback_reason=dr.reason,
                    )
                    self.last_precision_trace = PrecisionTrace(
                        report=fb_report,
                        table_bytes=fb_solver.proxy_memory_bytes,
                        fp64_table_bytes=self.fp64_proxy_memory_bytes,
                        dynamic_range_safety_margin=dr.safety_margin,
                        fallback_reason=dr.reason,
                    )
                    return fb_solver.evaluate(
                        charges,
                        q_weights=q_weights,
                        in_tree_order=in_tree_order,
                        include_local=include_local,
                        transform=tf,
                        return_device=return_device,
                        return_work_dtype=eff_return_work,
                        trace_precision=False,
                    )

        in_is_narrow = in_dtype_orig in (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.complex64))
        if self.precision_mode == "fp64" or eff_return_work:
            out_ret_dtype = self.proxy_dtype
        elif in_is_narrow:
            out_ret_dtype = np.dtype(np.complex64 if self.is_complex else np.float32)
        else:
            out_ret_dtype = np.dtype(np.complex128 if self.is_complex else np.float64)

        target_in_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        local_in_dtype = (
            np.dtype(np.complex128 if self.is_complex else np.float64)
            if self.precision_mode == "mixed"
            else None
        )
        charges_tree_dev, charges_local_tree_dev = self._coerce_to_tree_dev(
            q_in, in_tree_order=in_tree_order, expected_shape=(self.n_in, self.n_pts),
            target_dtype=target_in_dtype, local_dtype=local_in_dtype, tf=tf, alloc=alloc, name="charges",
        )

        weights_tree_dev: cla.Array | None = None
        weights_local_tree_dev: cla.Array | None = None
        if q_weights is not None:
            weights_tree_dev, weights_local_tree_dev = self._coerce_to_tree_dev(
                q_weights, in_tree_order=in_tree_order, expected_shape=(self.n_pts,),
                target_dtype=self.real_dtype,
                local_dtype=np.dtype(np.float64) if self.precision_mode == "mixed" else None,
                tf=tf, alloc=alloc, name="q_weights", flatten_1d=True,
            )
        elif self.volume_projection:
            weights_tree_dev = self._default_gl_weights_tree_dev

        bytes_per_leaf_work = (
            2 * max(self.n_in, self.n_out) * (max(self.q_order, self.n_proxy) ** self.dim) * self.proxy_dtype.itemsize
        )
        leaf_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_leaf_work))

        # Stages 1-6: P2Proxy -> Upward -> Root & Diff PW -> Downward -> Proxy2P
        evt, leaf_f16, _ = self._run_stage1_p2proxy(
            charges_tree_dev, weights_tree_dev, leaf_chunk, tf=tf, alloc=alloc
        )
        evt = self._run_stage2_upward(tf=tf, alloc=alloc, evt=evt)
        if snaps is not None:
            snaps["proxy_q_upward"] = self._dump_proxy_shards_host(
                self._proxy_q_shards, transform=tf, wait_for=[evt]
            )

        evt, heavy_workspace = self._run_stage3_and_4_pw(tf=tf, alloc=alloc, evt=evt)
        if snaps is not None:
            snaps["proxy_u_pw"] = self._dump_proxy_shards_host(
                self._proxy_u_shards, transform=tf, wait_for=[evt]
            )

        evt = self._run_stage5_downward(tf=tf, alloc=alloc, evt=evt)
        out_pot_tree_dev, evt = self._run_stage6_proxy2p(leaf_chunk, tf=tf, alloc=alloc, evt=evt)
        if snaps is not None:
            evt.wait()
            snaps["smooth_potential"] = out_pot_tree_dev.get(queue=queue)

        if self.precision_mode == "mixed" and np.dtype(out_pot_tree_dev.dtype) != self.output_accum_dtype:
            evt.wait()
            out_pot_tree_dev = out_pot_tree_dev.with_queue(queue).astype(self.output_accum_dtype, queue=queue)
            evt = cl.enqueue_marker(queue, wait_for=getattr(out_pot_tree_dev, "events", None) or None)

        # Stage 7: Leaf local residual G_local on List 1
        pot_tree_host: np.ndarray | None = None
        if include_local:
            if self.local_evaluator is not None:
                evt = self._run_stage7_external_local(
                    out_pot_tree_dev, charges_tree_dev, charges_local_tree_dev,
                    weights_tree_dev, weights_local_tree_dev, leaf_f16,
                    heavy_workspace=heavy_workspace, tf=tf, alloc=alloc, evt=evt,
                )
            else:
                if self.volume_projection:
                    raise ValueError(
                        "volume_projection=True requires a volume-consistent local_evaluator "
                        "(such as BoxDMKLocalEvaluator) when include_local=True; pass "
                        "include_local=False to evaluate only the smooth volume pass"
                    )
                evt.wait()
                local_q_dev = charges_local_tree_dev if charges_local_tree_dev is not None else charges_tree_dev
                q_host = local_q_dev.get(queue=queue)
                if weights_tree_dev is not None:
                    w_ref = weights_local_tree_dev if weights_local_tree_dev is not None else weights_tree_dev
                    q_host = q_host * w_ref.get(queue=queue)[None, :]
                pot_tree_host = out_pot_tree_dev.get(queue=queue) + self._eval_local_direct(q_host)

        del leaf_f16

        if snaps is not None:
            if pot_tree_host is None:
                evt.wait()
                snaps["total_potential"] = out_pot_tree_dev.get(queue=queue)
            else:
                snaps["total_potential"] = pot_tree_host.copy()
            if active_trace:
                self._record_precision_trace(
                    snaps, charges, q_weights=q_weights,
                    in_tree_order=in_tree_order, include_local=include_local, transform=tf,
                )

        if pot_tree_host is None:
            attach_event(out_pot_tree_dev, evt)
            if return_device:
                if in_tree_order:
                    out_cast = (
                        out_pot_tree_dev
                        if np.dtype(out_pot_tree_dev.dtype) == out_ret_dtype
                        else out_pot_tree_dev.with_queue(queue).astype(out_ret_dtype, queue=queue)
                    )
                    out_ret = out_cast.reshape(self.n_pts) if (is_1d_input and self.n_out == 1) else out_cast
                    attach_event(out_ret, evt)
                    return out_ret
                if self.n_pts < (1 << 31):
                    out_user, perm_evt = self._permute_channels_device(
                        out_pot_tree_dev, self._get_sorted_target_ids_dev(),
                        out_dtype=out_ret_dtype, transform=tf, wait_for=[evt],
                    )
                    out_ret = out_user.reshape(self.n_pts) if (is_1d_input and self.n_out == 1) else out_user
                    attach_event(out_ret, perm_evt)
                    return out_ret
            pot_tree_host = out_pot_tree_dev.get(queue=queue)

        pot_out = pot_tree_host if in_tree_order else pot_tree_host[:, self.sorted_target_ids_host]
        if np.dtype(pot_out.dtype) != out_ret_dtype:
            pot_out = pot_out.astype(out_ret_dtype, copy=False)
        if is_1d_input and self.n_out == 1:
            pot_out = pot_out.reshape(self.n_pts)
        if return_device:
            return cla.to_device(queue, np.ascontiguousarray(pot_out))
        return pot_out

    def _run_batch_chunk(
        self,
        charges_tree_chunk: cla.Array,
        charges_local_chunk: cla.Array | None,
        weights_tree_dev: cla.Array | None,
        weights_local_tree_dev: cla.Array | None,
        *,
        k_batch: int,
        include_local: bool,
        tf: str,
    ) -> tuple[cla.Array | None, np.ndarray | None, cl.Event]:
        """Execute Stages 1-7 for a contiguous ``(k_batch * n_in, n_pts)`` batch chunk."""
        cl, _ = _require_pyopencl()
        queue = self.queue
        alloc = self._mem_pool
        bytes_per_leaf_work = (
            2
            * k_batch
            * max(self.n_in, self.n_out)
            * (max(self.q_order, self.n_proxy) ** self.dim)
            * self.proxy_dtype.itemsize
        )
        leaf_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_leaf_work))

        orig_state = (
            self._proxy_q_shards,
            self._proxy_u_shards,
            self._proxy_q_scales,
            self._proxy_u_scales,
        )
        b_q, b_u, b_qs, b_us = self._get_batch_proxy_shards(k_batch)
        self._proxy_q_shards = b_q
        self._proxy_u_shards = b_u
        self._proxy_q_scales = b_qs
        self._proxy_u_scales = b_us
        try:
            evt, leaf_f16, _ = self._run_stage1_p2proxy(
                charges_tree_chunk, weights_tree_dev, leaf_chunk, tf=tf, alloc=alloc, n_rhs=k_batch
            )
            evt = self._run_stage2_upward(tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch)
            evt, heavy_workspace = self._run_stage3_and_4_pw(
                tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch
            )
            evt = self._run_stage5_downward(tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch)
            out_pot_tree_dev, evt = self._run_stage6_proxy2p(
                leaf_chunk, tf=tf, alloc=alloc, evt=evt, n_rhs=k_batch
            )
        finally:
            (
                self._proxy_q_shards,
                self._proxy_u_shards,
                self._proxy_q_scales,
                self._proxy_u_scales,
            ) = orig_state

        if self.precision_mode == "mixed" and np.dtype(out_pot_tree_dev.dtype) != self.output_accum_dtype:
            evt.wait()
            out_pot_tree_dev = out_pot_tree_dev.with_queue(queue).astype(
                self.output_accum_dtype, queue=queue
            )
            evt = cl.enqueue_marker(queue, wait_for=getattr(out_pot_tree_dev, "events", None) or None)

        pot_tree_host: np.ndarray | None = None
        if include_local:
            if self.local_evaluator is not None:
                evt = self._run_stage7_external_local(
                    out_pot_tree_dev,
                    charges_tree_chunk,
                    charges_local_chunk,
                    weights_tree_dev,
                    weights_local_tree_dev,
                    leaf_f16,
                    heavy_workspace=heavy_workspace,
                    tf=tf,
                    alloc=alloc,
                    evt=evt,
                    n_rhs=k_batch,
                )
            else:
                if self.volume_projection:
                    raise ValueError(
                        "volume_projection=True requires a volume-consistent local_evaluator "
                        "(such as BoxDMKLocalEvaluator) when include_local=True; pass "
                        "include_local=False to evaluate only the smooth volume pass"
                    )
                evt.wait()
                local_q_dev = charges_local_chunk if charges_local_chunk is not None else charges_tree_chunk
                q_host = local_q_dev.get(queue=queue).reshape(k_batch, self.n_in, self.n_pts)
                if weights_tree_dev is not None:
                    w_ref = weights_local_tree_dev if weights_local_tree_dev is not None else weights_tree_dev
                    q_host = q_host * w_ref.get(queue=queue)[None, None, :]
                pot_tree_host = (
                    out_pot_tree_dev.get(queue=queue).reshape(k_batch, self.n_out, self.n_pts)
                    + self._eval_local_direct_batch(q_host)
                ).reshape(k_batch * self.n_out, self.n_pts)

        del leaf_f16
        return (None if pot_tree_host is not None else out_pot_tree_dev), pot_tree_host, evt

    def evaluate_batch(
        self,
        charges_batch: cla.Array | np.ndarray,
        *,
        rhs_axis: int = 0,
        q_weights: cla.Array | np.ndarray | None = None,
        in_tree_order: bool = False,
        include_local: bool = True,
        transform: str | None = None,
        return_device: bool = False,
        return_work_dtype: bool | None = None,
        max_k_chunk: int | None = None,
    ) -> cla.Array | np.ndarray:
        """Evaluate the DMK potential simultaneously for ``K`` source densities.

        Accepted shapes for *charges_batch*:

        - Scalar kernels (``n_in == 1``): ``(K, n_pts)`` (``rhs_axis=0``),
          ``(n_pts, K)`` (``rhs_axis=-1``), ``(K, n_leaves, n_q)``
          (``rhs_axis=0``), or ``(n_leaves, n_q, K)`` (``rhs_axis=-1``) when
          ``n_leaves * n_q == n_pts``.
        - Vector/dyadic kernels (``n_in > 1``): ``(K, n_in, n_pts)``
          (``rhs_axis=0``) or ``(n_in, n_pts, K)`` (``rhs_axis=-1``).

        Returns an array with the matching batch layout and ``n_out`` output
        channels (omitting the channel axis when ``n_in == n_out == 1``).
        """
        if self.backend == "loopty-c" and self.queue is None:
            if return_device:
                _require_pyopencl()
                raise ValueError("return_device=True requires an OpenCL command queue.")
            arr_h = np.asarray(charges_batch)
            if rhs_axis not in (0, -1) and rhs_axis != arr_h.ndim - 1:
                raise ValueError(f"rhs_axis must be 0 or -1 (trailing), got {rhs_axis!r}")
            trailing = rhs_axis != 0
            leaf_3d = self.n_in == 1 and arr_h.ndim == 3 and self.n_leaves * self.n_q == self.n_pts
            arr_k_first = np.moveaxis(arr_h, -1, 0) if trailing else arr_h
            n_rhs_c = int(arr_k_first.shape[0])
            outs = []
            for k_idx in range(n_rhs_c):
                item = arr_k_first[k_idx].reshape(self.n_pts) if leaf_3d else arr_k_first[k_idx]
                outs.append(
                    np.asarray(
                        self.evaluate(
                            item,
                            q_weights=q_weights,
                            in_tree_order=in_tree_order,
                            include_local=include_local,
                            transform=transform,
                            return_device=False,
                            return_work_dtype=return_work_dtype,
                        )
                    )
                )
            stacked = np.stack(outs, axis=0)
            if leaf_3d and self.n_out == 1:
                stacked = stacked.reshape(n_rhs_c, self.n_leaves, self.n_q)
            return np.ascontiguousarray(np.moveaxis(stacked, 0, -1)) if trailing else np.ascontiguousarray(stacked)

        cl, cla = _require_pyopencl()
        tf = self.transform if transform is None else transform
        queue = self.queue
        alloc = self._mem_pool
        eff_return_work = self.return_work_dtype if return_work_dtype is None else bool(return_work_dtype)

        is_dev_in = isinstance(charges_batch, cla.Array)
        q_raw: cla.Array | np.ndarray = charges_batch if is_dev_in else np.asarray(charges_batch)
        in_dtype_orig = np.dtype(q_raw.dtype)

        if rhs_axis not in (0, -1) and rhs_axis != q_raw.ndim - 1:
            raise ValueError(f"rhs_axis must be 0 or -1 (trailing), got {rhs_axis!r}")
        trailing_rhs = rhs_axis != 0

        leaf_3d_mode = False
        if self.n_in == 1:
            if q_raw.ndim == 2:
                expected_pts = q_raw.shape[0] if trailing_rhs else q_raw.shape[1]
                if int(expected_pts) != self.n_pts:
                    raise ValueError(
                        f"charges_batch shape {q_raw.shape} incompatible with n_pts={self.n_pts} "
                        f"for rhs_axis={rhs_axis}"
                    )
                n_rhs = int(q_raw.shape[1] if trailing_rhs else q_raw.shape[0])
            elif q_raw.ndim == 3 and self.n_leaves * self.n_q == self.n_pts:
                if trailing_rhs:
                    if tuple(int(s) for s in q_raw.shape[:2]) != (self.n_leaves, self.n_q):
                        raise ValueError(
                            f"charges_batch shape {q_raw.shape} incompatible with "
                            f"(n_leaves={self.n_leaves}, n_q={self.n_q}, K)"
                        )
                    n_rhs = int(q_raw.shape[2])
                else:
                    if tuple(int(s) for s in q_raw.shape[1:]) != (self.n_leaves, self.n_q):
                        raise ValueError(
                            f"charges_batch shape {q_raw.shape} incompatible with "
                            f"(K, n_leaves={self.n_leaves}, n_q={self.n_q})"
                        )
                    n_rhs = int(q_raw.shape[0])
                leaf_3d_mode = True
            else:
                raise ValueError(
                    f"scalar evaluate_batch expects 2D (K, {self.n_pts}) / ({self.n_pts}, K) "
                    f"or 3D (K, {self.n_leaves}, {self.n_q}) / ({self.n_leaves}, {self.n_q}, K), "
                    f"got shape {q_raw.shape}"
                )
        else:
            if q_raw.ndim != 3:
                raise ValueError(
                    f"vector evaluate_batch expects 3D (K, {self.n_in}, {self.n_pts}) or "
                    f"({self.n_in}, {self.n_pts}, K), got shape {q_raw.shape}"
                )
            if trailing_rhs:
                if tuple(int(s) for s in q_raw.shape[:2]) != (self.n_in, self.n_pts):
                    raise ValueError(
                        f"charges_batch shape {q_raw.shape} incompatible with "
                        f"(n_in={self.n_in}, n_pts={self.n_pts}, K)"
                    )
                n_rhs = int(q_raw.shape[2])
            else:
                if tuple(int(s) for s in q_raw.shape[1:]) != (self.n_in, self.n_pts):
                    raise ValueError(
                        f"charges_batch shape {q_raw.shape} incompatible with "
                        f"(K, n_in={self.n_in}, n_pts={self.n_pts})"
                    )
                n_rhs = int(q_raw.shape[0])

        in_is_narrow = in_dtype_orig in (
            np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.complex64)
        )
        if self.precision_mode == "fp64" or eff_return_work:
            out_ret_dtype = self.proxy_dtype
        elif in_is_narrow:
            out_ret_dtype = np.dtype(np.complex64 if self.is_complex else np.float32)
        else:
            out_ret_dtype = np.dtype(np.complex128 if self.is_complex else np.float64)

        def _restore_shape(arr_2d: Any, *, is_dev: bool) -> Any:
            if self.n_in == 1 and self.n_out == 1:
                if leaf_3d_mode:
                    out3 = arr_2d.reshape(n_rhs, self.n_leaves, self.n_q)
                    if trailing_rhs:
                        if is_dev:
                            return cla.to_device(
                                queue, np.ascontiguousarray(np.moveaxis(out3.get(queue=queue), 0, -1))
                            )
                        return np.ascontiguousarray(np.moveaxis(out3, 0, -1))
                    return out3
                if trailing_rhs:
                    if is_dev:
                        return cla.to_device(
                            queue, np.ascontiguousarray(arr_2d.get(queue=queue).T)
                        )
                    return np.ascontiguousarray(arr_2d.T)
                return arr_2d.reshape(n_rhs, self.n_pts)
            out3 = arr_2d.reshape(n_rhs, self.n_out, self.n_pts)
            if trailing_rhs:
                if is_dev:
                    return cla.to_device(
                        queue, np.ascontiguousarray(np.moveaxis(out3.get(queue=queue), 0, -1))
                    )
                return np.ascontiguousarray(np.moveaxis(out3, 0, -1))
            return out3

        if n_rhs == 0:
            empty_2d = np.empty((0, self.n_pts), dtype=out_ret_dtype)
            res0 = _restore_shape(empty_2d, is_dev=False)
            return cla.to_device(queue, np.ascontiguousarray(res0)) if return_device else res0

        # Normalize to C-contiguous (n_rhs * n_in, n_pts)
        if is_dev_in:
            assert isinstance(q_raw, cla.Array)
            if trailing_rhs:
                q_host_tmp = np.moveaxis(q_raw.get(queue=queue), -1, 0)
                q_2d: cla.Array | np.ndarray = np.ascontiguousarray(
                    q_host_tmp.reshape(n_rhs * self.n_in, self.n_pts)
                )
            else:
                q_2d = ensure_contiguous_device(queue, q_raw).reshape(n_rhs * self.n_in, self.n_pts)
        else:
            q_np = np.asarray(q_raw)
            if trailing_rhs:
                q_np = np.moveaxis(q_np, -1, 0)
            q_2d = np.ascontiguousarray(q_np.reshape(n_rhs * self.n_in, self.n_pts))

        # Dynamic-range guard for host inputs in narrow precision modes
        if (
            not isinstance(q_2d, cla.Array)
            and self.precision_mode in ("fp16", "fp32", "mixed")
        ):
            dr = self.precision_policy.check_dynamic_range(q_2d, per_box=True)
            self._last_safety_margin = dr.safety_margin
            if self.precision_policy.allow_fallback:
                need_fp64 = (not dr.fp32_safe) and dr.reason != "nonfinite_values"
                need_fp32 = (
                    self.precision_mode == "fp16" and not dr.fp16_safe and dr.fp32_safe
                )
                if need_fp64 or need_fp32:
                    fb_solver = (
                        self._get_fp64_trace_ref_solver()
                        if need_fp64
                        else self._get_fp32_fallback_solver()
                    )
                    return fb_solver.evaluate_batch(
                        charges_batch,
                        rhs_axis=rhs_axis,
                        q_weights=q_weights,
                        in_tree_order=in_tree_order,
                        include_local=include_local,
                        transform=tf,
                        return_device=return_device,
                        return_work_dtype=eff_return_work,
                        max_k_chunk=max_k_chunk,
                    )

        target_in_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        local_in_dtype = (
            np.dtype(np.complex128 if self.is_complex else np.float64)
            if self.precision_mode == "mixed"
            else None
        )
        charges_tree_dev, charges_local_tree_dev = self._coerce_to_tree_dev(
            q_2d,
            in_tree_order=in_tree_order,
            expected_shape=(n_rhs * self.n_in, self.n_pts),
            target_dtype=target_in_dtype,
            local_dtype=local_in_dtype,
            tf=tf,
            alloc=alloc,
            name="charges_batch",
        )

        weights_tree_dev: cla.Array | None = None
        weights_local_tree_dev: cla.Array | None = None
        if q_weights is not None:
            weights_tree_dev, weights_local_tree_dev = self._coerce_to_tree_dev(
                q_weights,
                in_tree_order=in_tree_order,
                expected_shape=(self.n_pts,),
                target_dtype=self.real_dtype,
                local_dtype=np.dtype(np.float64) if self.precision_mode == "mixed" else None,
                tf=tf,
                alloc=alloc,
                name="q_weights",
                flatten_1d=True,
            )
        elif self.volume_projection:
            weights_tree_dev = self._default_gl_weights_tree_dev

        k_chunk = self._choose_k_chunk(n_rhs, max_k_chunk=max_k_chunk)
        if k_chunk >= n_rhs:
            out_dev_all, out_host_all, evt = self._run_batch_chunk(
                charges_tree_dev,
                charges_local_tree_dev,
                weights_tree_dev,
                weights_local_tree_dev,
                k_batch=n_rhs,
                include_local=include_local,
                tf=tf,
            )
        else:
            out_dev_all = None
            out_host_all = None
            if self.local_evaluator is not None or not include_local:
                accum_dt = (
                    self.output_accum_dtype
                    if self.precision_mode == "mixed"
                    else self.proxy_dtype
                )
                out_dev_all = cla.empty(queue, (n_rhs * self.n_out, self.n_pts), dtype=accum_dt)
            else:
                out_host_all = np.empty(
                    (n_rhs * self.n_out, self.n_pts),
                    dtype=self.complex_dtype if self.is_complex else self.real_dtype,
                )
            last_evt: cl.Event | None = None
            for k0 in range(0, n_rhs, k_chunk):
                k1 = min(n_rhs, k0 + k_chunk)
                kc = k1 - k0
                c_sub = charges_tree_dev[k0 * self.n_in : k1 * self.n_in]
                cl_sub = (
                    None
                    if charges_local_tree_dev is None
                    else charges_local_tree_dev[k0 * self.n_in : k1 * self.n_in]
                )
                sub_dev, sub_host, last_evt = self._run_batch_chunk(
                    c_sub,
                    cl_sub,
                    weights_tree_dev,
                    weights_local_tree_dev,
                    k_batch=kc,
                    include_local=include_local,
                    tf=tf,
                )
                if out_dev_all is not None:
                    assert sub_dev is not None
                    dst_slice = out_dev_all[k0 * self.n_out : k1 * self.n_out]
                    last_evt = cl.enqueue_copy(
                        queue,
                        dst_slice.base_data,
                        sub_dev.base_data,
                        dst_offset=dst_slice.offset,
                        src_offset=sub_dev.offset,
                        byte_count=sub_dev.nbytes,
                        wait_for=[last_evt],
                    )
                    del sub_dev
                else:
                    assert out_host_all is not None
                    if sub_host is not None:
                        out_host_all[k0 * self.n_out : k1 * self.n_out] = sub_host
                    else:
                        assert sub_dev is not None
                        last_evt.wait()
                        out_host_all[k0 * self.n_out : k1 * self.n_out] = sub_dev.get(queue=queue)
            assert last_evt is not None
            evt = last_evt

        if out_host_all is None:
            assert out_dev_all is not None
            attach_event(out_dev_all, evt)
            if return_device:
                if in_tree_order:
                    out_cast = (
                        out_dev_all
                        if np.dtype(out_dev_all.dtype) == out_ret_dtype
                        else out_dev_all.with_queue(queue).astype(out_ret_dtype, queue=queue)
                    )
                    out_ret = _restore_shape(out_cast, is_dev=True)
                    attach_event(out_ret, evt)
                    return out_ret
                if self.n_pts < (1 << 31):
                    out_user, perm_evt = self._permute_channels_device(
                        out_dev_all,
                        self._get_sorted_target_ids_dev(),
                        out_dtype=out_ret_dtype,
                        transform=tf,
                        wait_for=[evt],
                    )
                    out_ret = _restore_shape(out_user, is_dev=True)
                    attach_event(out_ret, perm_evt)
                    return out_ret
            out_host_all = out_dev_all.get(queue=queue)

        pot_out = out_host_all if in_tree_order else out_host_all[:, self.sorted_target_ids_host]
        if np.dtype(pot_out.dtype) != out_ret_dtype:
            pot_out = pot_out.astype(out_ret_dtype, copy=False)
        pot_ret = _restore_shape(pot_out, is_dev=False)
        if return_device:
            return cla.to_device(queue, np.ascontiguousarray(pot_ret))
        return pot_ret

    def solve_batch(
        self,
        charges_batch: cla.Array | np.ndarray,
        *,
        rhs_axis: int = 0,
        q_weights: cla.Array | np.ndarray | None = None,
        in_tree_order: bool = False,
        include_local: bool = True,
        transform: str | None = None,
        return_device: bool = False,
        return_work_dtype: bool | None = None,
        max_k_chunk: int | None = None,
    ) -> cla.Array | np.ndarray:
        """Alias for :meth:`evaluate_batch`."""
        return self.evaluate_batch(
            charges_batch,
            rhs_axis=rhs_axis,
            q_weights=q_weights,
            in_tree_order=in_tree_order,
            include_local=include_local,
            transform=transform,
            return_device=return_device,
            return_work_dtype=return_work_dtype,
            max_k_chunk=max_k_chunk,
        )

    def __call__(
        self,
        charges: cla.Array | np.ndarray,
        **kwargs: Any,
    ) -> cla.Array | np.ndarray:
        """Evaluate single-RHS or batched multi-RHS source densities.

        Dispatches to :meth:`evaluate` for single-RHS inputs (1D ``(n_pts,)``
        for scalar kernels, or 2D ``(n_in, n_pts)`` for vector kernels) and to
        :meth:`evaluate_batch` for multi-RHS inputs (2D ``(K, n_pts)`` /
        ``(n_pts, K)``, 3D ``(K, n_leaves, n_q)`` / ``(n_leaves, n_q, K)``, or
        3D ``(K, n_in, n_pts)`` / ``(n_in, n_pts, K)``).
        """
        arr = charges if _is_cl_array(charges) else np.asarray(charges)
        is_single = (
            arr.ndim == 1
            or (
                self.n_in > 1
                and arr.ndim == 2
                and tuple(int(s) for s in arr.shape) == (self.n_in, self.n_pts)
            )
        )
        if is_single and "rhs_axis" not in kwargs and "max_k_chunk" not in kwargs:
            return self.evaluate(charges, **kwargs)
        return self.evaluate_batch(charges, **kwargs)

    def _record_precision_trace(
        self,
        snaps: dict[str, np.ndarray],
        charges: cla.Array | np.ndarray,
        *,
        q_weights: cla.Array | np.ndarray | None,
        in_tree_order: bool,
        include_local: bool,
        transform: str,
    ) -> None:
        """Compare *snaps* against an FP64 reference pass and store ``last_precision_trace``."""
        if self.precision_mode == "fp64":
            ref_snaps = snaps
        else:
            ref_snaps = {}
            self._get_fp64_trace_ref_solver().evaluate(
                charges, q_weights=q_weights, in_tree_order=in_tree_order,
                include_local=include_local, transform=transform,
                return_device=False, trace_precision=False, _stage_snapshots=ref_snaps,
            )
        stage_dtype_map = {
            "proxy_q_upward": self.precision_report.stage_dtypes.get("upward", "unknown"),
            "proxy_u_pw": self.precision_report.stage_dtypes.get("pw_translate", "unknown"),
            "smooth_potential": self.precision_report.stage_dtypes.get("proxy2p", "unknown"),
            "total_potential": self.precision_report.stage_dtypes.get("output_accum", "unknown"),
        }
        entries = [
            PrecisionStageError(
                stage=name,
                dtype=stage_dtype_map[name],
                **dict(zip(("rel_l2_vs_fp64", "max_abs_vs_fp64", "ref_l2_norm"), compute_stage_rel_l2(snaps[name], ref_snaps[name]), strict=True)),
            )
            for name in stage_dtype_map
            if name in snaps and name in ref_snaps
        ]
        self.last_precision_trace = PrecisionTrace(
            report=self.precision_report,
            stages=entries,
            table_bytes=self.proxy_memory_bytes,
            fp64_table_bytes=self.fp64_proxy_memory_bytes,
            dynamic_range_safety_margin=self._last_safety_margin,
            fallback_reason=self.precision_report.fallback_reason,
        )
