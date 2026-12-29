# SPDX-License-Identifier: MIT
"""Cached Loopty native-C compilers and backend dispatch for PDE recurrences."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from loopty import Schedule

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
    native_c_available,
)
from volumential.fmm.pde_recurrence.compiled_kernels._kernels_2d import (
    l2p_laplace_2d_loopty_kernel,
    l2p_weighted_2d_loopty_kernel,
    miller_bessel_2d_loopty_kernel,
    p2m_laplace_2d_loopty_kernel,
    p2m_weighted_2d_loopty_kernel,
)
from volumential.fmm.pde_recurrence.compiled_kernels._kernels_3d import (
    affine_gauge_3d_loopty_kernel,
    apply_2term_stencil_loopty_kernel,
    l2p_laplace_3d_loopty_kernel,
    l2p_laplace_3d_mrhs_loopty_kernel,
    l2p_weighted_3d_loopty_kernel,
    miller_bessel_3d_loopty_kernel,
    p2m_laplace_3d_loopty_kernel,
    p2m_laplace_3d_mrhs_loopty_kernel,
    p2m_weighted_3d_loopty_kernel,
)
from volumential.fmm.pde_recurrence.compiled_kernels._tables import (
    MAX_FUSED_BESSEL_ORDER,
    KernelBackend,
    _SparseStencil,
)


def _resolve_backend(backend: KernelBackend) -> Literal["loopty-c", "numpy"]:
    """Resolve ``"auto"`` to ``"loopty-c"`` when a C compiler is available."""
    if backend == "auto":
        return "loopty-c" if native_c_available() else "numpy"
    if backend == "loopty-c" and not native_c_available():
        return "numpy"
    return backend


def _default_vec_w(dtype: np.dtype[Any]) -> int:
    """Choose AVX-512 SIMD lane width: 8 for FP64, 16 for FP32."""
    return 16 if np.dtype(dtype) == np.dtype(np.float32) else 8


@lru_cache(maxsize=4)
def _compile_apply_2term_stencil_c() -> NativeCKernel:
    """Compile and cache the 2-term sparse stencil kernel."""
    spec = apply_2term_stencil_loopty_kernel.specialize(T_val=np.float64)
    return compile_native_c_kernel(
        spec, lambda s: s.parallel(spec.b).with_host_isa()
    )


def _apply_sparse_right(mat: np.ndarray, stencil_t: _SparseStencil) -> np.ndarray:
    """Compute ``mat @ op`` in :math:`O(N_{\\text{box}} p^2)` using ``op.T``."""
    c0, v0, c1, v1 = stencil_t
    if mat.shape[0] == 0:
        return np.zeros_like(mat, dtype=np.float64)
    if _resolve_backend("auto") == "loopty-c":
        mat_c = np.ascontiguousarray(mat, dtype=np.float64)
        out = np.empty_like(mat_c)
        knl = _compile_apply_2term_stencil_c()
        knl(mat=mat_c, c0=c0, v0=v0, c1=c1, v1=v1, out=out)
        return out
    return mat[:, c0] * v0[None, :] + mat[:, c1] * v1[None, :]


def _select_p2m_cap(order: int) -> int:
    """Select L1 scratch order capacity for tiled 3D ``P2M``."""
    return 36 if int(order) <= 36 else MAX_FUSED_BESSEL_ORDER


def _parallel_simd_schedule(par_loop: Any) -> Callable[[Schedule], Schedule]:
    """Build a checked Loopty schedule parallelizing *par_loop* and tagging
    every inner elementwise ``v`` lane loop for SIMD vectorization in a single
    checked ``Schedule.tag`` pass.
    """

    def _build(sched: Schedule) -> Schedule:
        tags: dict[Any, str] = {par_loop: "threads"}
        for name in sched.loop_names():
            if name == "v" or name.startswith("v_"):
                tags[sched.loop(name)] = "lanes"
        return sched.tag(tags).with_host_isa()

    return _build


@lru_cache(maxsize=16)
def _compile_p2m_laplace_3d_c(
    dtype_str: str, vec_w: int, p_cap: int = 36
) -> NativeCKernel:
    """Compile cached 3D Laplace P2M Loopty schedule to native C."""
    k = p2m_laplace_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w), p_cap=int(p_cap)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.mp.b))


@lru_cache(maxsize=16)
def _compile_l2p_laplace_3d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 3D Laplace L2P Loopty schedule to native C."""
    k = l2p_laplace_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.pot.ch))


@lru_cache(maxsize=16)
def _compile_p2m_laplace_3d_mrhs_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached multi-channel 3D Laplace P2M Loopty schedule."""
    k = p2m_laplace_3d_mrhs_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.mp.b))


@lru_cache(maxsize=16)
def _compile_l2p_laplace_3d_mrhs_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached multi-channel 3D Laplace L2P Loopty schedule."""
    k = l2p_laplace_3d_mrhs_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.pot.ch))


@lru_cache(maxsize=16)
def _compile_miller_bessel_3d_c(
    dtype_str: str, vec_w: int, is_yukawa: int
) -> NativeCKernel:
    """Compile cached 3D Miller downward spherical Bessel Loopty schedule."""
    k = miller_bessel_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w), is_yukawa=int(is_yukawa)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.fn_out.ch))


@lru_cache(maxsize=16)
def _compile_p2m_weighted_3d_c(
    dtype_str: str, vec_w: int, p_cap: int = 36
) -> NativeCKernel:
    """Compile cached 3D Bessel-weighted solid-harmonic P2M Loopty schedule."""
    k = p2m_weighted_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w), p_cap=int(p_cap)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.mp.b))


@lru_cache(maxsize=16)
def _compile_l2p_weighted_3d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 3D Bessel-weighted solid-harmonic L2P Loopty schedule."""
    k = l2p_weighted_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.pot.ch))


@lru_cache(maxsize=16)
def _compile_affine_gauge_3d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 3D affine-gauge transform Loopty schedule."""
    k = affine_gauge_3d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.xt_out.ch))


@lru_cache(maxsize=16)
def _compile_p2m_laplace_2d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 2D Laplace P2M Loopty schedule."""
    k = p2m_laplace_2d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.mp.b))


@lru_cache(maxsize=16)
def _compile_l2p_laplace_2d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 2D Laplace L2P Loopty schedule."""
    k = l2p_laplace_2d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.pot.ch))


@lru_cache(maxsize=16)
def _compile_miller_bessel_2d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 2D Miller cylindrical Bessel Loopty schedule."""
    k = miller_bessel_2d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w), h_cap=96
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.fn_out.ch))


@lru_cache(maxsize=16)
def _compile_p2m_weighted_2d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 2D Helmholtz weighted P2M Loopty schedule."""
    k = p2m_weighted_2d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.mp.b))


@lru_cache(maxsize=16)
def _compile_l2p_weighted_2d_c(dtype_str: str, vec_w: int) -> NativeCKernel:
    """Compile cached 2D Helmholtz weighted L2P Loopty schedule."""
    k = l2p_weighted_2d_loopty_kernel.specialize(
        T_val=np.dtype(dtype_str), vec_w=int(vec_w)
    )
    return compile_native_c_kernel(k, _parallel_simd_schedule(k.pot.ch))
