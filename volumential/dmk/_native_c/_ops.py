# SPDX-License-Identifier: MIT
"""Host NumPy Native-C DMK operator wrappers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.native_c_backend import (
    HostScratchPool,
    zero_array_native_c,
)
from volumential.dmk._native_c._kernels import (
    _alloc_buf,
    _csr_sog_axis_knl,
    _csr_sog_reduce_knl,
    _laplacian_knl,
    _pw_axis_shift_knl,
    _pw_axis_shift_symbol_knl,
    _pw_colleague_knl,
    _real_contract_last_knl,
    _real_contract_mid_knl,
    _scaled_add_knl,
    _sog_reduce_knl,
    _sog_self_fused_knl,
    _sog_sweep_knl,
    _sym_p2pw_ax0_knl,
    _sym_p2pw_ax21_knl,
    _sym_p2pw_planar_knl,
    _sym_p2pw_real_half_knl,
    _sym_pw2p_ax0_knl,
    _sym_pw2p_ax12_knl,
    _sym_pw2p_full_knl,
    _sym_pw2p_half_real_knl,
)
from volumential.dmk.fast_ops import _CPU_SYM_PW_SCRATCH_CAP
from volumential.dmk.ops import (
    _CPU_FUSED_SOG_SELF_CAP,
    split_neighbor_sentinels,
)


def dmk_sym_proxy2pw_3d_native_c(
    src_proxy: np.ndarray,
    c_fwd: np.ndarray,
    s_fwd: np.ndarray,
    c_fwd_t: np.ndarray,
    s_fwd_t: np.ndarray,
    *,
    pw_shape: tuple[int, int, int],
    out_pw: np.ndarray | None = None,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Evaluate 3D real -> complex symmetric Proxy2PW in Native-C AVX-512."""
    n_b, n_ch = int(src_proxy.shape[0]), int(src_proxy.shape[1])
    n_p = int(src_proxy.shape[2])
    n_full, _, n_nh = pw_shape
    batch_total = n_b * n_ch
    real_dt = np.dtype(src_proxy.dtype)
    cplx_dt = np.dtype(
        np.complex64 if real_dt == np.dtype(np.float32) else np.complex128
    )
    out_arr = (
        out_pw
        if out_pw is not None
        else _alloc_buf(
            pool, "p2pw_out", (n_b, n_ch, n_full, n_full, n_nh), cplx_dt
        )
    )
    if batch_total == 0:
        return out_arr

    scratch_bytes = (4 * n_p * n_nh + 4 * n_nh) * real_dt.itemsize
    if scratch_bytes <= _CPU_SYM_PW_SCRATCH_CAP:
        t2_re = _alloc_buf(
            pool, "sym_t2_re", (batch_total, n_p, n_full, n_nh), real_dt
        )
        t2_im = _alloc_buf(
            pool, "sym_t2_im", (batch_total, n_p, n_full, n_nh), real_dt
        )
        _sym_p2pw_ax21_knl(real_dt.str, n_p, n_nh, n_full)(
            x=src_proxy.reshape(batch_total, n_p, n_p, n_p),
            c_mat_t=c_fwd_t,
            s_mat_t=s_fwd_t,
            c_mat=c_fwd,
            s_mat=s_fwd,
            out_re=t2_re,
            out_im=t2_im,
        )
        _sym_p2pw_ax0_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full)(
            in_re=t2_re,
            in_im=t2_im,
            c_mat=c_fwd,
            s_mat=s_fwd,
            out_cplx=out_arr.reshape(batch_total, n_full, n_full, n_nh),
        )
        return out_arr

    t1_re = _alloc_buf(pool, "sym_t1_re", (batch_total, n_p * n_p, n_nh), real_dt)
    t1_im = _alloc_buf(pool, "sym_t1_im", (batch_total, n_p * n_p, n_nh), real_dt)
    _sym_p2pw_real_half_knl(real_dt.str, n_p)(
        x=src_proxy.reshape(batch_total, n_p * n_p, n_p),
        c_mat_t=c_fwd_t,
        s_mat_t=s_fwd_t,
        out_re=t1_re,
        out_im=t1_im,
    )
    t2_re = _alloc_buf(pool, "sym_t2_re", (batch_total, n_p, n_full, n_nh), real_dt)
    t2_im = _alloc_buf(pool, "sym_t2_im", (batch_total, n_p, n_full, n_nh), real_dt)
    _sym_p2pw_planar_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full, False)(
        in_re=t1_re.reshape(batch_total, n_p, n_p, n_nh),
        in_im=t1_im.reshape(batch_total, n_p, n_p, n_nh),
        c_mat=c_fwd,
        s_mat=s_fwd,
        out_re=t2_re,
        out_im=t2_im,
    )
    _sym_p2pw_planar_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full, True)(
        in_re=t2_re.reshape(batch_total, 1, n_p, n_full * n_nh),
        in_im=t2_im.reshape(batch_total, 1, n_p, n_full * n_nh),
        c_mat=c_fwd,
        s_mat=s_fwd,
        out_cplx=out_arr.reshape(batch_total, 1, n_full, n_full * n_nh),
    )
    return out_arr


def dmk_sym_pw2proxy_3d_native_c(
    loc_pw: np.ndarray,
    c_inv_t: np.ndarray,
    s_inv_t: np.ndarray,
    c_half: np.ndarray,
    s_half: np.ndarray,
    *,
    n_proxy: int,
    out: np.ndarray | None = None,
    accumulate: bool = False,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Evaluate 3D complex -> real symmetric PW2Proxy in Native-C AVX-512."""
    n_b, n_ch = int(loc_pw.shape[0]), int(loc_pw.shape[1])
    n_full = int(loc_pw.shape[2])
    n_nh = int(loc_pw.shape[4])
    n_p = int(n_proxy)
    batch_total = n_b * n_ch
    real_dt = np.dtype(c_inv_t.dtype)
    cplx_dt = np.dtype(loc_pw.dtype)

    if out is None:
        if accumulate:
            raise ValueError("accumulate=True requires out")
        out_arr = _alloc_buf(
            pool, "pw2p_out", (n_b, n_ch, n_p, n_p, n_p), real_dt
        )
    else:
        out_arr = out
    if batch_total == 0:
        return out_arr

    scratch_bytes = (4 * n_nh * n_nh + 2 * n_p * n_nh) * real_dt.itemsize
    if scratch_bytes <= _CPU_SYM_PW_SCRATCH_CAP:
        t1_re = _alloc_buf(
            pool, "sym_t2_re", (batch_total, n_p, n_full, n_nh), real_dt
        )
        t1_im = _alloc_buf(
            pool, "sym_t2_im", (batch_total, n_p, n_full, n_nh), real_dt
        )
        _sym_pw2p_ax0_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full)(
            in_cplx=loc_pw.reshape(batch_total, n_full, n_full, n_nh),
            c_inv_t=c_inv_t,
            s_inv_t=s_inv_t,
            out_re=t1_re,
            out_im=t1_im,
        )
        _sym_pw2p_ax12_knl(real_dt.str, n_p, n_nh, n_full, bool(accumulate))(
            in_re=t1_re,
            in_im=t1_im,
            c_inv_t=c_inv_t,
            s_inv_t=s_inv_t,
            c_half=c_half,
            s_half=s_half,
            out_real=out_arr.reshape(batch_total, n_p, n_p, n_p),
        )
        return out_arr

    t1_re = _alloc_buf(
        pool, "sym_t2_re", (batch_total, 1, n_p, n_full * n_nh), real_dt
    )
    t1_im = _alloc_buf(
        pool, "sym_t2_im", (batch_total, 1, n_p, n_full * n_nh), real_dt
    )
    _sym_pw2p_full_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full, True)(
        in_cplx=loc_pw.reshape(batch_total, 1, n_full, n_full * n_nh),
        c_inv_t=c_inv_t,
        s_inv_t=s_inv_t,
        out_re=t1_re,
        out_im=t1_im,
    )
    t2_re = _alloc_buf(pool, "sym_t1_re", (batch_total, n_p, n_p, n_nh), real_dt)
    t2_im = _alloc_buf(pool, "sym_t1_im", (batch_total, n_p, n_p, n_nh), real_dt)
    _sym_pw2p_full_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full, False)(
        in_re=t1_re.reshape(batch_total, n_p, n_full, n_nh),
        in_im=t1_im.reshape(batch_total, n_p, n_full, n_nh),
        c_inv_t=c_inv_t,
        s_inv_t=s_inv_t,
        out_re=t2_re,
        out_im=t2_im,
    )
    _sym_pw2p_half_real_knl(real_dt.str, n_p, bool(accumulate))(
        in_re=t2_re.reshape(batch_total, n_p * n_p, n_nh),
        in_im=t2_im.reshape(batch_total, n_p * n_p, n_nh),
        c_half=c_half,
        s_half=s_half,
        out_real=out_arr.reshape(batch_total, n_p * n_p, n_p),
    )
    return out_arr


def dmk_real_contract_axis_native_c(
    x: np.ndarray,
    mat: np.ndarray,
    mat_t: np.ndarray | None,
    n_batch: int,
    outer_per_batch: int,
    n_in_val: int,
    n_out_val: int,
    inner_val: int,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized Native-C batched real 1D contraction for 3D octant transfers."""
    dt = np.dtype(x.dtype)
    out_arr = (
        out
        if out is not None
        else np.empty(
            (n_batch, outer_per_batch, n_out_val, inner_val)
            if inner_val > 1
            else (n_batch, outer_per_batch, n_out_val),
            dtype=dt,
        )
    )
    if out_arr.size == 0:
        return out_arr
    total_outer = n_batch * outer_per_batch
    if inner_val == 1 and mat_t is not None:
        _real_contract_last_knl(dt.str)(
            x=x.reshape(total_outer, 1, n_in_val),
            mat_t=mat_t,
            out=out_arr.reshape(total_outer, 1, n_out_val),
        )
    else:
        _real_contract_mid_knl(dt.str)(
            x=x.reshape(total_outer, 1, n_in_val, inner_val),
            mat=mat,
            out=out_arr.reshape(total_outer, 1, n_out_val, inner_val),
        )
    return out_arr


def pw_colleague_translate_native_c(
    src_pw: np.ndarray,
    symbol: np.ndarray,
    shifts_1d: Sequence[np.ndarray],
    csr_starts: np.ndarray,
    pair_sbox: np.ndarray,
    pair_sids_1d: Sequence[np.ndarray],
    *,
    out_pw: np.ndarray | None = None,
    accumulate: bool = False,
) -> np.ndarray:
    """Evaluate CSR diagonal plane-wave colleague translation in Native-C."""
    dim = len(shifts_1d)
    n_tgt_boxes = int(csr_starts.size) - 1
    n_out_val = int(symbol.shape[0])
    pw_shape = tuple(int(s) for s in src_pw.shape[2:])
    out_dt = np.result_type(src_pw.dtype, symbol.dtype, shifts_1d[0].dtype)
    out_arr = (
        out_pw
        if out_pw is not None
        else np.empty((n_tgt_boxes, n_out_val, *pw_shape), dtype=out_dt)
    )
    if n_tgt_boxes == 0 or out_arr.size == 0:
        return out_arr
    if pair_sbox.size == 0:
        if not accumulate:
            out_arr.fill(0)
        return out_arr

    knl = _pw_colleague_knl(
        dim,
        np.dtype(src_pw.dtype).str,
        np.dtype(symbol.dtype).str,
        np.dtype(shifts_1d[0].dtype).str,
        np.dtype(out_arr.dtype).str,
        bool(accumulate),
    )
    kw: dict[str, Any] = {
        "src_pw": src_pw,
        "symbol": symbol,
        "pair_sbox": Rows(pair_sbox, offsets=csr_starts),
        "out_pw": out_arr,
        **{f"shift{a}": shifts_1d[a] for a in range(dim)},
        **{
            f"pair_sid{a}": Rows(pair_sids_1d[a], offsets=csr_starts)
            for a in range(dim)
        },
    }
    knl(**kw)
    return out_arr


def pw_directional_colleague_translate_native_c(
    src_pw: np.ndarray,
    symbol: np.ndarray,
    shifts_minus: Sequence[np.ndarray],
    shifts_plus: Sequence[np.ndarray],
    nbr_minus: Sequence[np.ndarray],
    nbr_plus: Sequence[np.ndarray],
    *,
    has_minus: Sequence[np.ndarray],
    has_plus: Sequence[np.ndarray],
    inner_slice: tuple[int, int] | None = None,
    nbr_self_0: np.ndarray | None = None,
    out_pw: np.ndarray | None = None,
    accumulate: bool = False,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Factored 1D directional plane-wave colleague translation in Native-C."""
    dim = len(shifts_minus)
    n_in_b, n_in_val = int(src_pw.shape[0]), int(src_pw.shape[1])
    n_out_val = int(symbol.shape[0])
    pw_shape = tuple(int(s) for s in src_pw.shape[2:])
    if inner_slice is not None:
        inner_offset, n_out_b = int(inner_slice[0]), int(inner_slice[1])
        self0 = (
            nbr_self_0
            if nbr_self_0 is not None
            else np.arange(inner_offset, inner_offset + n_out_b, dtype=np.int32)
        )
    else:
        n_out_b = n_in_b
        self0 = None

    sh_dt = np.dtype(shifts_minus[0].dtype)
    mid_dt = np.result_type(src_pw.dtype, sh_dt)
    out_dt = np.result_type(src_pw.dtype, symbol.dtype, sh_dt)
    out_arr = (
        out_pw
        if out_pw is not None
        else _alloc_buf(pool, "pw_loc_out", (n_out_b, n_out_val, *pw_shape), out_dt)
    )
    if n_out_b == 0 or out_arr.size == 0:
        return out_arr

    cur = src_pw
    for ax in range(dim - 1):
        n_outer_val = int(math.prod(pw_shape[:ax])) if ax > 0 else 1
        n_ax_val = pw_shape[ax]
        n_inner_val = int(math.prod(pw_shape[ax + 1 :]))
        n_ch_outer = n_in_val * n_outer_val
        use_slice = ax == 0 and inner_slice is not None
        nxt = _alloc_buf(
            pool, f"pw_dir_nxt_{ax % 2}", (n_out_b, n_in_val, *pw_shape), mid_dt
        )
        in_boxes = n_in_b if use_slice else n_out_b
        knl = _pw_axis_shift_knl(
            np.dtype(cur.dtype).str, sh_dt.str, mid_dt.str, use_slice
        )
        kw: dict[str, Any] = {
            "pw_in": cur.reshape(in_boxes, n_ch_outer, n_ax_val, n_inner_val),
            "pw_out": nxt.reshape(n_out_b, n_ch_outer, n_ax_val, n_inner_val),
            "shift_minus": shifts_minus[ax],
            "shift_plus": shifts_plus[ax],
            "nbr_minus": nbr_minus[ax],
            "has_minus": has_minus[ax],
            "nbr_plus": nbr_plus[ax],
            "has_plus": has_plus[ax],
        }
        if use_slice:
            assert self0 is not None
            kw["nbr_self"] = self0
        knl(**kw)
        cur = nxt

    last_ax = dim - 1
    n_outer_last = int(math.prod(pw_shape[:-1]))
    n_ax_last = pw_shape[last_ax]
    sym_knl = _pw_axis_shift_symbol_knl(
        np.dtype(cur.dtype).str,
        np.dtype(symbol.dtype).str,
        sh_dt.str,
        np.dtype(out_arr.dtype).str,
        bool(accumulate),
    )
    sym_knl(
        pw_in=cur.reshape(n_out_b, n_in_val, n_outer_last, n_ax_last),
        symbol=symbol.reshape(n_out_val, n_in_val, n_outer_last, n_ax_last),
        pw_out=out_arr.reshape(n_out_b, n_out_val, n_outer_last, n_ax_last),
        shift_minus=shifts_minus[last_ax],
        shift_plus=shifts_plus[last_ax],
        nbr_minus=nbr_minus[last_ax],
        has_minus=has_minus[last_ax],
        nbr_plus=nbr_plus[last_ax],
        has_plus=has_plus[last_ax],
    )
    return out_arr


def _run_chunked_sog_sweeps_native_c(
    f_arr: np.ndarray,
    a0: np.ndarray,
    a0_t: np.ndarray,
    c_weights: np.ndarray,
    out_arr: np.ndarray,
    *,
    accumulate: bool,
    max_batch_bytes: int,
    am: np.ndarray | None = None,
    am_t: np.ndarray | None = None,
    ap: np.ndarray | None = None,
    ap_t: np.ndarray | None = None,
    nbr_minus: Sequence[np.ndarray] | None = None,
    has_minus: Sequence[np.ndarray] | None = None,
    nbr_plus: Sequence[np.ndarray] | None = None,
    has_plus: Sequence[np.ndarray] | None = None,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Run chunked directional or self-only Box-DMK SOG sweeps in Native-C."""
    is_dir = am is not None
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q = int(f_arr.shape[1])
    q_shape = (q,) * dim
    n_q = q**dim
    n_m = int(a0.shape[0])
    dt = np.dtype(f_arr.dtype)

    bytes_per_m = max(1, n_leaves * n_q * dt.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))
    buf_a = _alloc_buf(pool, "sog_buf_a", (m_chunk, n_leaves, *q_shape), dt)
    buf_b = (
        _alloc_buf(pool, "sog_buf_b", (m_chunk, n_leaves, *q_shape), dt)
        if dim > 2
        else None
    )

    first_knl = _sog_sweep_knl(dt.str, is_dir, True)
    mid_knl = _sog_sweep_knl(dt.str, is_dir, False) if dim > 2 else None

    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        cur = f_arr
        for ax in range(dim - 1):
            is_first = ax == 0
            n_outer_val, n_inner_val = q**ax, q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]  # type: ignore[index]
            knl = first_knl if is_first else mid_knl
            assert knl is not None
            kw: dict[str, Any] = {
                "x_in": (
                    cur.reshape(n_leaves, n_outer_val, q, n_inner_val)
                    if is_first
                    else cur.reshape(mc, n_leaves, n_outer_val, q, n_inner_val)
                ),
                "a0": a0[m_start:m_end],
                "x_out": dst.reshape(mc, n_leaves, n_outer_val, q, n_inner_val),
            }
            if is_dir:
                assert am is not None and ap is not None
                assert nbr_minus is not None and has_minus is not None
                assert nbr_plus is not None and has_plus is not None
                kw.update(
                    am=am[m_start:m_end],
                    ap=ap[m_start:m_end],
                    nbr_minus=nbr_minus[ax],
                    has_minus=has_minus[ax],
                    nbr_plus=nbr_plus[ax],
                    has_plus=has_plus[ax],
                )
            knl(**kw)
            cur = dst

        n_outer_last = q ** (dim - 1)
        red_knl = _sog_reduce_knl(dt.str, is_dir, bool(accumulate) or (m_start > 0))
        kw_r: dict[str, Any] = {
            "x_in": cur.reshape(mc, n_leaves, n_outer_last, q),
            "a0": a0_t[m_start:m_end],
            "c_weights": c_weights[m_start:m_end],
            "x_out": out_arr.reshape(n_leaves, n_outer_last, q),
        }
        if is_dir:
            assert am_t is not None and ap_t is not None
            assert nbr_minus is not None and has_minus is not None
            assert nbr_plus is not None and has_plus is not None
            last_ax = dim - 1
            kw_r.update(
                am=am_t[m_start:m_end],
                ap=ap_t[m_start:m_end],
                nbr_minus=nbr_minus[last_ax],
                has_minus=has_minus[last_ax],
                nbr_plus=nbr_plus[last_ax],
                has_plus=has_plus[last_ax],
            )
        red_knl(**kw_r)
    return out_arr


def box_dmk_sog_self_native_c(
    f_leaf: np.ndarray,
    a0: np.ndarray,
    c_weights: np.ndarray,
    *,
    a0_t: np.ndarray | None = None,
    out_leaf: np.ndarray | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Evaluate self-only Box-DMK SOG modes via fused L1-scratch Native-C kernel."""
    dim = f_leaf.ndim - 1
    n_leaves = int(f_leaf.shape[0])
    q = int(f_leaf.shape[1])
    n_q = q**dim
    n_m = int(a0.shape[0])
    dt = np.dtype(f_leaf.dtype)
    out_arr = (
        _alloc_buf(pool, "sog_u_leaf", f_leaf.shape, dt)
        if out_leaf is None
        else out_leaf
    )
    if n_leaves == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            zero_array_native_c(out_arr)
        return out_arr

    if (dim - 1) * n_q * dt.itemsize <= _CPU_FUSED_SOG_SELF_CAP:
        _sog_self_fused_knl(dim, q, dt.str, bool(accumulate))(
            x_in=f_leaf, a0=a0, c_weights=c_weights, x_out=out_arr
        )
        return out_arr

    a0_t_arr = (
        a0_t if a0_t is not None else np.ascontiguousarray(np.swapaxes(a0, 1, 2))
    )
    return _run_chunked_sog_sweeps_native_c(
        f_leaf,
        a0,
        a0_t_arr,
        c_weights,
        out_arr,
        accumulate=accumulate,
        max_batch_bytes=max_batch_bytes,
        pool=pool,
    )


def box_dmk_directional_sog_native_c(
    f_leaf: np.ndarray,
    a0: np.ndarray,
    am: np.ndarray,
    ap: np.ndarray,
    c_weights: np.ndarray,
    nbr_minus: Sequence[np.ndarray],
    nbr_plus: Sequence[np.ndarray],
    *,
    has_minus: Sequence[np.ndarray] | None = None,
    has_plus: Sequence[np.ndarray] | None = None,
    a0_t: np.ndarray | None = None,
    am_t: np.ndarray | None = None,
    ap_t: np.ndarray | None = None,
    out_leaf: np.ndarray | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Evaluate uniform-grid Box-DMK directional SOG sweeps in Native-C."""
    n_leaves = int(f_leaf.shape[0])
    n_m = int(a0.shape[0])
    out_arr = (
        _alloc_buf(pool, "sog_u_leaf", f_leaf.shape, f_leaf.dtype)
        if out_leaf is None
        else out_leaf
    )
    if n_leaves == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            zero_array_native_c(out_arr)
        return out_arr

    if has_minus is None:
        nb_m_safe, hm = [], []
        for arr in nbr_minus:
            s_arr, h_arr = split_neighbor_sentinels(arr)
            nb_m_safe.append(s_arr)
            hm.append(h_arr)
    else:
        nb_m_safe = list(nbr_minus)
        hm = list(has_minus)

    if has_plus is None:
        nb_p_safe, hp = [], []
        for arr in nbr_plus:
            s_arr, h_arr = split_neighbor_sentinels(arr)
            nb_p_safe.append(s_arr)
            hp.append(h_arr)
    else:
        nb_p_safe = list(nbr_plus)
        hp = list(has_plus)

    a0_t_arr = (
        a0_t if a0_t is not None else np.ascontiguousarray(np.swapaxes(a0, 1, 2))
    )
    am_t_arr = (
        am_t if am_t is not None else np.ascontiguousarray(np.swapaxes(am, 1, 2))
    )
    ap_t_arr = (
        ap_t if ap_t is not None else np.ascontiguousarray(np.swapaxes(ap, 1, 2))
    )
    return _run_chunked_sog_sweeps_native_c(
        f_leaf,
        a0,
        a0_t_arr,
        c_weights,
        out_arr,
        accumulate=accumulate,
        max_batch_bytes=max_batch_bytes,
        am=am,
        am_t=am_t_arr,
        ap=ap,
        ap_t=ap_t_arr,
        nbr_minus=nb_m_safe,
        has_minus=hm,
        nbr_plus=nb_p_safe,
        has_plus=hp,
        pool=pool,
    )


def box_dmk_csr_sog_native_c(
    f_leaf: np.ndarray,
    mats_1d: np.ndarray,
    lev_weights: np.ndarray,
    csr_starts: np.ndarray,
    pair_sbox: np.ndarray,
    pair_lev: np.ndarray,
    pair_mat_ids: np.ndarray,
    *,
    pair_ids: np.ndarray | None = None,
    out_leaf: np.ndarray | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Evaluate adaptive 2:1 CSR Box-DMK Sum-of-Gaussians in Native-C."""
    dim = f_leaf.ndim - 1
    n_leaves = int(f_leaf.shape[0])
    q = int(f_leaf.shape[1])
    q_shape = (q,) * dim
    n_q = q**dim
    n_m = int(mats_1d.shape[0])
    n_pairs = int(pair_sbox.shape[0])
    dt = np.dtype(f_leaf.dtype)
    out_arr = (
        _alloc_buf(pool, "sog_u_leaf", f_leaf.shape, dt)
        if out_leaf is None
        else out_leaf
    )
    if n_leaves == 0 or n_pairs == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            zero_array_native_c(out_arr)
        return out_arr

    pids = pair_ids if pair_ids is not None else np.arange(n_pairs, dtype=np.int32)
    bytes_per_m = max(1, n_pairs * n_q * dt.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))
    buf_a = _alloc_buf(pool, "csr_buf_a", (m_chunk, n_pairs, *q_shape), dt)
    buf_b = _alloc_buf(pool, "csr_buf_b", (m_chunk, n_pairs, *q_shape), dt)
    pmids_ax = [np.ascontiguousarray(pair_mat_ids[ax]) for ax in range(dim)]

    first_knl = _csr_sog_axis_knl(dt.str, True)
    mid_knl = _csr_sog_axis_knl(dt.str, False)

    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        mats_sub = mats_1d[m_start:m_end]
        lw_sub = lev_weights[m_start:m_end]
        cur = f_leaf
        for ax in range(dim):
            is_first = ax == 0
            n_outer_val, n_inner_val = q**ax, q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            kw: dict[str, Any] = {
                "mats_1d": mats_sub,
                "pair_mat_id": pmids_ax[ax],
                "x_out": dst.reshape(mc, n_pairs, n_outer_val, q, n_inner_val),
                "x_in": (
                    cur.reshape(n_leaves, n_outer_val, q, n_inner_val)
                    if is_first
                    else cur.reshape(mc, n_pairs, n_outer_val, q, n_inner_val)
                ),
            }
            if is_first:
                kw["pair_sbox"] = pair_sbox
                first_knl(**kw)
            else:
                mid_knl(**kw)
            cur = dst

        red_knl = _csr_sog_reduce_knl(dt.str, bool(accumulate) or (m_start > 0))
        red_knl(
            n_m=mc,
            pair_vals=cur.reshape(mc, n_pairs, n_q),
            lev_weights=lw_sub,
            pair_ids=Rows(pids, offsets=csr_starts),
            pair_lev=Rows(pair_lev, offsets=csr_starts),
            x_out=out_arr.reshape(n_leaves, n_q),
        )
    return out_arr


def box_dmk_apply_laplacian_tail_native_c(
    f_leaf: np.ndarray,
    d2: np.ndarray,
    inv_h2: np.ndarray,
    tail_gammas: Sequence[np.ndarray],
    u_leaf: np.ndarray,
    *,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Accumulate heat-semigroup tail ``sum_n gamma_n * (Delta^n f)`` in Native-C."""
    dim = f_leaf.ndim - 1
    n_leaves = int(f_leaf.shape[0])
    q = int(f_leaf.shape[1])
    n_q = q**dim
    dt = np.dtype(f_leaf.dtype)
    if n_leaves == 0 or len(tail_gammas) == 0:
        return u_leaf
    if len(tail_gammas) == 1:
        _scaled_add_knl(dt.str)(
            n_q=n_q,
            x_in=f_leaf.reshape(n_leaves, n_q),
            gamma0=tail_gammas[0],
            u_out=u_leaf.reshape(n_leaves, n_q),
        )
        return u_leaf

    buf_a = _alloc_buf(pool, "lap_buf_a", f_leaf.shape, dt)
    buf_b = (
        _alloc_buf(pool, "lap_buf_b", f_leaf.shape, dt)
        if len(tail_gammas) > 2
        else None
    )
    cur = f_leaf
    for step in range(1, len(tail_gammas)):
        add_self = step == 1
        dst = buf_a if (step % 2 == 1) else buf_b
        assert dst is not None
        knl = _laplacian_knl(dim, dt.str, add_self)
        kw: dict[str, Any] = {
            "x_in": cur,
            "d2": d2,
            "inv_h2": inv_h2,
            "gamma_lap": tail_gammas[step],
            "lap_out": dst,
            "u_out": u_leaf,
        }
        if add_self:
            kw["gamma_self"] = tail_gammas[0]
        knl(**kw)
        cur = dst
    return u_leaf
