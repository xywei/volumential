# SPDX-License-Identifier: MIT
"""Host proxy-grid, octant transfer, and plane-wave helper routines."""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    gather_boxes_native_c,
    gather_channels_1d_native_c,
    gather_leaf_particles_native_c,
    gather_unpack_fp16_boxes_native_c,
    per_box_unscale_native_c,
    scatter_boxes_native_c,
    tensor_contract_nd_native_c,
)
from volumential.dmk._native_c._kernels import (
    _alloc_buf,
    _scatter_pack_fp16_knl,
)
from volumential.dmk._native_c._ops import (
    dmk_real_contract_axis_native_c,
    dmk_sym_proxy2pw_3d_native_c,
    dmk_sym_pw2proxy_3d_native_c,
)
from volumential.dmk._native_c._state import (
    _DMKNativeCState,
    _LevelPWHost,
)


def _is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a ``pyopencl.array.Array`` lazily."""
    cla_mod = sys.modules.get("pyopencl.array")
    if cla_mod is None:
        return False
    arr_cls = getattr(cla_mod, "Array", None)
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for OpenCL device transfers."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


def _coerce_to_tree_host(
    solver: Any,
    st: _DMKNativeCState,
    arr: Any,
    *,
    in_tree_order: bool,
    expected_shape: tuple[int, ...],
    target_dtype: np.dtype[Any],
    local_dtype: np.dtype[Any] | None,
    name: str,
    flatten_1d: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Coerce *arr* to contiguous host tree-order ndarray without OpenCL launches."""
    host = (
        to_host(solver.queue, arr) if _is_cl_array(arr) else np.asarray(arr)
    )
    if flatten_1d:
        host = host.ravel()
    if host.shape != expected_shape:
        raise ValueError(f"{name} has shape {host.shape}, expected {expected_shape}")
    if not in_tree_order:
        # Promote float16 (unsupported as a C99 pointer dtype) before native gather,
        # preserving the wider local dtype when mixed precision is active.
        perm_dt = (
            (local_dtype if local_dtype is not None else target_dtype)
            if np.dtype(host.dtype) == np.dtype(np.float16)
            else host.dtype
        )
        if flatten_1d:
            host_2d = np.ascontiguousarray(host.reshape(1, -1), dtype=perm_dt)
            perm_buf = st.scratch.get(
                f"in_perm_{name}", (1, st.user_source_ids.size), host_2d.dtype
            )
            host = gather_channels_1d_native_c(
                host_2d, st.user_source_ids, out=perm_buf
            ).ravel()
        else:
            host_2d = np.ascontiguousarray(host, dtype=perm_dt)
            perm_buf = st.scratch.get(
                f"in_perm_{name}",
                (int(host_2d.shape[0]), st.user_source_ids.size),
                host_2d.dtype,
            )
            host = gather_channels_1d_native_c(
                host_2d, st.user_source_ids, out=perm_buf
            )
    main_arr = np.ascontiguousarray(host, dtype=target_dtype)
    loc_arr = (
        np.ascontiguousarray(host, dtype=local_dtype)
        if local_dtype is not None
        else None
    )
    return main_arr, loc_arr


def _gather_proxy_host(
    solver: Any,
    buf: np.ndarray,
    scales: np.ndarray | None,
    slots: np.ndarray,
) -> np.ndarray:
    if scales is not None:
        n_pb, n_ch = int(buf.shape[0]), int(buf.shape[1])
        p_shape = buf.shape[2:]
        n_q = int(math.prod(p_shape))
        out = gather_unpack_fp16_boxes_native_c(
            buf.reshape(n_pb, n_ch, n_q), scales, slots
        )
        return out.reshape(int(slots.shape[0]), n_ch, *p_shape)
    return gather_boxes_native_c(buf, slots)


def _scatter_proxy_host(
    src: np.ndarray,
    slots: np.ndarray,
    dst: np.ndarray,
    scales: np.ndarray | None,
    *,
    accumulate: bool,
) -> None:
    if scales is not None:
        n_sel, n_ch = int(src.shape[0]), int(src.shape[1])
        n_dst = int(dst.shape[0])
        n_q = int(src.size // max(1, n_sel * n_ch))
        if n_sel == 0 or n_ch == 0 or n_q == 0:
            return
        _scatter_pack_fp16_knl(bool(accumulate))(
            src=src.reshape(n_sel, n_ch, n_q),
            indices=slots,
            out_bits=dst.reshape(n_dst, n_ch, n_q),
            out_scales=scales.reshape(n_dst, n_ch),
        )
        return
    scatter_boxes_native_c(src, slots, dst, accumulate=accumulate)


def _dump_proxy_host(buf: np.ndarray, scales: np.ndarray | None) -> np.ndarray:
    if scales is None:
        return buf.copy()
    n_pb, n_ch = int(buf.shape[0]), int(buf.shape[1])
    p_shape = buf.shape[2:]
    n_q = int(math.prod(p_shape))
    unpacked = per_box_unscale_native_c(
        buf.reshape(n_pb * n_ch, n_q), scales.reshape(n_pb * n_ch)
    )
    return unpacked.reshape(n_pb, n_ch, *p_shape)


def _octant_coarsen_3d_host(
    in_oct: np.ndarray,
    mat: np.ndarray,
    mat_t: np.ndarray | None,
    n_in_ax: int,
    n_out_ax: int,
    *,
    out: np.ndarray | None = None,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    n_b, n_ch = int(in_oct.shape[0]), int(in_oct.shape[1])
    dt = np.dtype(in_oct.dtype)
    t0_buf = _alloc_buf(
        pool, "oct_t0", (n_b * n_ch, 4 * n_in_ax * n_in_ax, n_out_ax), dt
    )
    t0 = dmk_real_contract_axis_native_c(
        in_oct,
        mat,
        mat_t,
        n_b * n_ch,
        4 * n_in_ax * n_in_ax,
        2 * n_in_ax,
        n_out_ax,
        1,
        out=t0_buf,
    )
    t1_buf = _alloc_buf(
        pool, "oct_t1", (n_b * n_ch, 2 * n_in_ax, n_out_ax, n_out_ax), dt
    )
    t1 = dmk_real_contract_axis_native_c(
        t0,
        mat,
        mat_t,
        n_b * n_ch,
        2 * n_in_ax,
        2 * n_in_ax,
        n_out_ax,
        n_out_ax,
        out=t1_buf,
    )
    out_3d = (
        _alloc_buf(
            pool, "oct_t2", (n_b * n_ch, 1, n_out_ax, n_out_ax * n_out_ax), dt
        )
        if out is None
        else out.reshape(n_b * n_ch, 1, n_out_ax, n_out_ax * n_out_ax)
    )
    t2 = dmk_real_contract_axis_native_c(
        t1,
        mat,
        mat_t,
        n_b * n_ch,
        1,
        2 * n_in_ax,
        n_out_ax,
        n_out_ax * n_out_ax,
        out=out_3d,
    )
    return (
        out
        if out is not None
        else t2.reshape(n_b, n_ch, n_out_ax, n_out_ax, n_out_ax)
    )


def _octant_refine_3d_host(
    in_parent: np.ndarray,
    mat: np.ndarray,
    mat_t: np.ndarray | None,
    n_in_ax: int,
    n_out_ax: int,
    *,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    n_b, n_ch = int(in_parent.shape[0]), int(in_parent.shape[1])
    dt = np.dtype(in_parent.dtype)
    t0_buf = _alloc_buf(
        pool, "oct_r0", (n_b * n_ch, 1, 2 * n_out_ax, n_in_ax * n_in_ax), dt
    )
    t0 = dmk_real_contract_axis_native_c(
        in_parent,
        mat,
        mat_t,
        n_b * n_ch,
        1,
        n_in_ax,
        2 * n_out_ax,
        n_in_ax * n_in_ax,
        out=t0_buf,
    )
    t1_buf = _alloc_buf(
        pool, "oct_r1", (n_b * n_ch, 2 * n_out_ax, 2 * n_out_ax, n_in_ax), dt
    )
    t1 = dmk_real_contract_axis_native_c(
        t0,
        mat,
        mat_t,
        n_b * n_ch,
        2 * n_out_ax,
        n_in_ax,
        2 * n_out_ax,
        n_in_ax,
        out=t1_buf,
    )
    t2_buf = _alloc_buf(
        pool, "oct_r2", (n_b * n_ch, 4 * n_out_ax * n_out_ax, 2 * n_out_ax), dt
    )
    t2 = dmk_real_contract_axis_native_c(
        t1,
        mat,
        mat_t,
        n_b * n_ch,
        4 * n_out_ax * n_out_ax,
        n_in_ax,
        2 * n_out_ax,
        1,
        out=t2_buf,
    )
    return t2.reshape(n_b, n_ch, 2, n_out_ax, 2, n_out_ax, 2, n_out_ax)


def _eval_proxy2pw_host(
    solver: Any,
    src_proxy: np.ndarray,
    lp: _LevelPWHost,
    *,
    out_pw: np.ndarray | None = None,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    if lp.sym_real_mats is not None and solver.dim == 3 and not solver.is_complex:
        c_fwd, s_fwd, c_fwd_t, s_fwd_t = lp.sym_real_mats[:4]
        pw_shape = (
            int(lp.symbol.shape[2]),
            int(lp.symbol.shape[3]),
            int(lp.symbol.shape[4]),
        )
        return dmk_sym_proxy2pw_3d_native_c(
            src_proxy,
            c_fwd,
            s_fwd,
            c_fwd_t,
            s_fwd_t,
            pw_shape=pw_shape,
            out_pw=out_pw,
            pool=pool,
        )
    return tensor_contract_nd_native_c(src_proxy, lp.proxy2pw_mats, out=out_pw)


def _eval_pw2proxy_host(
    solver: Any,
    loc_pw: np.ndarray,
    lp: _LevelPWHost,
    *,
    out: np.ndarray | None = None,
    accumulate: bool = False,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    if lp.sym_real_mats is not None and solver.dim == 3 and not solver.is_complex:
        c_inv_t, s_inv_t, c_half, s_half = lp.sym_real_mats[4:8]
        return dmk_sym_pw2proxy_3d_native_c(
            loc_pw,
            c_inv_t,
            s_inv_t,
            c_half,
            s_half,
            n_proxy=solver.n_proxy,
            out=out,
            accumulate=accumulate,
            pool=pool,
        )
    return tensor_contract_nd_native_c(
        loc_pw,
        lp.pw2proxy_mats,
        out=out,
        out_dtype=solver.proxy_dtype,
        accumulate=accumulate,
    )


def _load_leaf_chunk_host(
    solver: Any,
    charges_tree: np.ndarray,
    weights_tree: np.ndarray | None,
    gidx_slice: np.ndarray,
    leaf_pos_slice: np.ndarray | None,
    leaf_f16: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    if leaf_f16 is not None and leaf_pos_slice is not None:
        bits_h, scales_h = leaf_f16
        f_out = gather_unpack_fp16_boxes_native_c(bits_h, scales_h, leaf_pos_slice)
        if weights_tree is not None:
            w_sub = gather_leaf_particles_native_c(
                weights_tree.reshape(1, solver.n_pts), gidx_slice
            )
            if solver.n_in == 1:
                f_out *= w_sub
            else:
                f_out *= w_sub[:, 0:1, :]
        return f_out
    return gather_leaf_particles_native_c(
        charges_tree, gidx_slice, weights=weights_tree
    )
