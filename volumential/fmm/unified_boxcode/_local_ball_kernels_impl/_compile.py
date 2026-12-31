# SPDX-License-Identifier: MIT
"""Cached Native-C compiler wrappers for all local-ball layer-potential kernels."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential.fmm.unified_boxcode._local_ball_kernels_impl._build_apply import (
    local_ball_apply_2d_c_kernel,
    local_ball_apply_2d_mrhs_c_kernel,
    local_ball_apply_2d_stokeslet_c_kernel,
    local_ball_apply_2d_stokeslet_mrhs_c_kernel,
    local_ball_apply_3d_scalar_c_kernel,
    local_ball_apply_3d_scalar_mrhs_c_kernel,
    local_ball_apply_3d_stokeslet_c_kernel,
    local_ball_apply_3d_stokeslet_mrhs_c_kernel,
    local_ball_build_3d_dl_c_kernel,
    local_ball_build_3d_sl_c_kernel,
    local_ball_build_3d_stokeslet_c_kernel,
)
from volumential.fmm.unified_boxcode._local_ball_kernels_impl._cheb_qbx import (
    cheb_grad_interp_2d_c_kernel,
    cheb_grad_interp_3d_c_kernel,
    cheb_val_deriv_table_1d_c_kernel,
    qbx_p2qbxl_2d_c_kernel,
    qbx_p2qbxl_2d_mrhs_c_kernel,
    qbx_p2qbxl_3d_c_kernel,
    qbx_p2qbxl_3d_mrhs_c_kernel,
)
from volumential.fmm.unified_boxcode._local_ball_kernels_impl._p2p import (
    direct_p2p_2d_laplace_mrhs_c_kernel,
    direct_p2p_2d_stokeslet_c_kernel,
    direct_p2p_2d_stokeslet_mrhs_c_kernel,
    direct_p2p_3d_stokeslet_c_kernel,
    direct_p2p_3d_stokeslet_mrhs_c_kernel,
    direct_p2p_dl_3d_c_kernel,
    microcore_short_2d_stokeslet_c_kernel,
    microcore_short_2d_stokeslet_mrhs_c_kernel,
    microcore_short_3d_stokeslet_c_kernel,
    microcore_short_3d_stokeslet_mrhs_c_kernel,
)


@lru_cache(maxsize=8)
def compile_local_ball_apply_2d_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached 2D local-ball panel apply kernel (single-RHS)."""
    k = local_ball_apply_2d_c_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.p).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_2d_mrhs_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached 2D local-ball panel apply kernel (multi-RHS)."""
    k = local_ball_apply_2d_mrhs_c_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.p).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_2d_stokeslet_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 2D local-ball Stokeslet panel apply kernel (single-RHS)."""
    k = local_ball_apply_2d_stokeslet_c_kernel.specialize(
        T_val=np.dtype(dtype_str)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.p).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_2d_stokeslet_mrhs_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 2D local-ball Stokeslet panel apply kernel (multi-RHS)."""
    k = local_ball_apply_2d_stokeslet_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.p).with_host_isa())


@lru_cache(maxsize=16)
def compile_local_ball_build_3d_scalar_c(
    kernel_id: int, is_double: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 3D Duffy/sinh-Duffy local-ball scalar builder kernel."""
    base = (
        local_ball_build_3d_dl_c_kernel
        if int(is_double) == 1
        else local_ball_build_3d_sl_c_kernel
    )
    k = base.specialize(
        T_val=np.dtype(dtype_str),
        kernel_id=int(kernel_id),
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_build_3d_stokeslet_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 3D Duffy/sinh-Duffy local-ball Stokeslet builder kernel."""
    k = local_ball_build_3d_stokeslet_c_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_3d_scalar_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 3D quadrant local-ball scalar apply kernel."""
    k = local_ball_apply_3d_scalar_c_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_3d_scalar_mrhs_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 3D quadrant local-ball scalar multi-RHS apply kernel."""
    k = local_ball_apply_3d_scalar_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_3d_stokeslet_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 3D quadrant local-ball Stokeslet apply kernel."""
    k = local_ball_apply_3d_stokeslet_c_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_3d_stokeslet_mrhs_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 3D quadrant local-ball Stokeslet multi-RHS apply kernel."""
    k = local_ball_apply_3d_stokeslet_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=16)
def compile_direct_p2p_2d_laplace_mrhs_c(
    blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached multi-RHS 2D Laplace zero-gather direct P2P kernel."""
    k = direct_p2p_2d_laplace_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=16)
def compile_direct_p2p_2d_stokeslet_c(
    blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 2D Stokeslet zero-gather direct P2P kernel."""
    k = direct_p2p_2d_stokeslet_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=16)
def compile_direct_p2p_2d_stokeslet_mrhs_c(
    blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached multi-RHS 2D Stokeslet zero-gather direct P2P kernel."""
    k = direct_p2p_2d_stokeslet_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=32)
def compile_microcore_short_2d_stokeslet_c(
    deg_p1: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 2D Stokeslet short-range micro-core Horner P2P kernel."""
    k = microcore_short_2d_stokeslet_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk), deg_p1=int(deg_p1)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=32)
def compile_microcore_short_2d_stokeslet_mrhs_c(
    deg_p1: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached multi-RHS 2D Stokeslet short-range micro-core P2P kernel."""
    k = microcore_short_2d_stokeslet_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk), deg_p1=int(deg_p1)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=16)
def compile_direct_p2p_3d_stokeslet_c(
    blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 3D Stokeslet zero-gather direct P2P kernel."""
    k = direct_p2p_3d_stokeslet_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=16)
def compile_direct_p2p_3d_stokeslet_mrhs_c(
    blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached multi-RHS 3D Stokeslet zero-gather direct P2P kernel."""
    k = direct_p2p_3d_stokeslet_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=32)
def compile_microcore_short_3d_stokeslet_c(
    deg_p1: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 3D Stokeslet short-range micro-core Horner P2P kernel."""
    k = microcore_short_3d_stokeslet_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk), deg_p1=int(deg_p1)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=32)
def compile_microcore_short_3d_stokeslet_mrhs_c(
    deg_p1: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached multi-RHS 3D Stokeslet short-range micro-core P2P kernel."""
    k = microcore_short_3d_stokeslet_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk), deg_p1=int(deg_p1)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=16)
def compile_direct_p2p_dl_3d_c(
    kernel_id: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 3D double-layer zero-gather direct List-1 P2P kernel."""
    k = direct_p2p_dl_3d_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk), kernel_id=int(kernel_id)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=32)
def compile_cheb_val_deriv_table_c(
    q_ord_c: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 1D Chebyshev value and derivative table evaluator."""
    k = cheb_val_deriv_table_1d_c_kernel.specialize(
        T_val=np.dtype(dtype_str), q_ord=int(q_ord_c)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.i).with_host_isa())


@lru_cache(maxsize=8)
def compile_cheb_grad_interp_c(
    dim: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 2D/3D Chebyshev value and gradient interpolator."""
    base = {2: cheb_grad_interp_2d_c_kernel, 3: cheb_grad_interp_3d_c_kernel}[dim]
    k = base.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.b).with_host_isa())


@lru_cache(maxsize=32)
def compile_qbx_p2qbxl_c(
    dim: int, p_qbx: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached QBX-equivalent ``P2QBXL + QBXL2P`` reference kernel."""
    q_o = int(p_qbx) + 1
    base = {2: qbx_p2qbxl_2d_c_kernel, 3: qbx_p2qbxl_3d_c_kernel}[dim]
    k = base.specialize(T_val=np.dtype(dtype_str), blk=int(blk), q_ord=q_o)
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=32)
def compile_qbx_p2qbxl_mrhs_c(
    dim: int,
    p_qbx: int,
    n_rhs_c: int,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached multi-RHS QBX-equivalent ``P2QBXL + QBXL2P`` kernel."""
    q_o = int(p_qbx) + 1
    base = {2: qbx_p2qbxl_2d_mrhs_c_kernel, 3: qbx_p2qbxl_3d_mrhs_c_kernel}[dim]
    k = base.specialize(
        T_val=np.dtype(dtype_str),
        blk=int(blk),
        q_ord=q_o,
        n_rhs=int(n_rhs_c),
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


ALL_LOCAL_BALL_KERNELS = (
    local_ball_apply_2d_c_kernel,
    local_ball_apply_2d_mrhs_c_kernel,
    local_ball_apply_2d_stokeslet_c_kernel,
    local_ball_apply_2d_stokeslet_mrhs_c_kernel,
    local_ball_build_3d_sl_c_kernel,
    local_ball_build_3d_dl_c_kernel,
    local_ball_build_3d_stokeslet_c_kernel,
    local_ball_apply_3d_scalar_c_kernel,
    local_ball_apply_3d_scalar_mrhs_c_kernel,
    local_ball_apply_3d_stokeslet_c_kernel,
    local_ball_apply_3d_stokeslet_mrhs_c_kernel,
    direct_p2p_2d_laplace_mrhs_c_kernel,
    direct_p2p_2d_stokeslet_c_kernel,
    direct_p2p_2d_stokeslet_mrhs_c_kernel,
    direct_p2p_3d_stokeslet_c_kernel,
    direct_p2p_3d_stokeslet_mrhs_c_kernel,
    microcore_short_2d_stokeslet_c_kernel,
    microcore_short_2d_stokeslet_mrhs_c_kernel,
    microcore_short_3d_stokeslet_c_kernel,
    microcore_short_3d_stokeslet_mrhs_c_kernel,
    direct_p2p_dl_3d_c_kernel,
    cheb_val_deriv_table_1d_c_kernel,
    cheb_grad_interp_2d_c_kernel,
    cheb_grad_interp_3d_c_kernel,
    qbx_p2qbxl_2d_c_kernel,
    qbx_p2qbxl_2d_mrhs_c_kernel,
    qbx_p2qbxl_3d_c_kernel,
    qbx_p2qbxl_3d_mrhs_c_kernel,
)
