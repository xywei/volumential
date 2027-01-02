# SPDX-License-Identifier: MIT
"""Host NumPy Native-C DMK operator wrappers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.native_c_backend import (
    HostScratchPool as _Pool,
    zero_array_native_c,
)
from volumential.dmk._native_c import _kernels as _k
from volumential.dmk.fast_ops import _sym_p2pw_driver, _sym_pw2p_driver
from volumential.dmk.ops._common import (
    _CPU_FUSED_SOG_SELF_CAP,
    split_neighbor_sentinels,
)
from volumential.dmk.ops.pw import _pw_dir_driver
from volumential.dmk.ops.sog import (
    _laplacian_tail_driver,
    _sog_dir_kw_fns,
    _sog_sweep_driver,
)


_Nd = np.ndarray
def _out(
    p: _Pool | None, sl: str, b: _Nd | None, sh: tuple[int, ...], dt: Any
) -> _Nd:
    return b if b is not None else _k._alloc_buf(p, sl, sh, dt)
def _swap_t(arr: _Nd) -> _Nd:
    return np.ascontiguousarray(np.swapaxes(arr, 1, 2))
def _empty_sog(out: _Nd, n_leaves: int, accumulate: bool) -> _Nd:
    if not accumulate and n_leaves > 0:
        zero_array_native_c(out)
    return out
def _nc_ap(pool: _Pool | None) -> Any:
    return lambda t, sh, dt: (_k._alloc_buf(pool, f"{t}_re", sh, dt),
                              _k._alloc_buf(pool, f"{t}_im", sh, dt))
def _nc_sym_run(rdt: np.dtype, cdt: np.dtype, n_p: int, n_nh: int, n_f: int) -> Any:
    def _run(tag: str, flag: bool, _i: int, _o: int, _p: Any, **kw: Any) -> None:
        no_nh = tag in ("p2pw_real_half", "pw2p_half_real")
        no_c = tag in ("p2pw_ax21", "pw2p_ax12", "p2pw_real_half", "pw2p_half_real")
        _k._sym_pw_knl(
            tag, rdt.str, None if no_c else cdt.str, n_p,
            None if no_nh else n_nh, None if no_nh else n_f, flag,
        )(**kw)
    return _run

def dmk_sym_proxy2pw_3d_native_c(
    src_proxy: _Nd, c_fwd: _Nd, s_fwd: _Nd, c_fwd_t: _Nd, s_fwd_t: _Nd, *,
    pw_shape: tuple[int, int, int], out_pw: _Nd | None = None,
    pool: _Pool | None = None,
) -> _Nd:
    """Evaluate 3D real -> complex symmetric Proxy2PW in Native-C AVX-512."""
    n_b, n_ch, n_p = (int(src_proxy.shape[i]) for i in range(3))
    n_f, _, n_nh = pw_shape
    bt, rdt = n_b * n_ch, np.dtype(src_proxy.dtype)
    cdt = np.dtype(np.complex64 if rdt == np.dtype(np.float32) else np.complex128)
    out = _out(pool, "p2pw_out", out_pw, (n_b, n_ch, n_f, n_f, n_nh), cdt)
    if bt > 0:
        _sym_p2pw_driver(
            bt, n_p, n_f, n_nh, rdt, True, src_proxy, c_fwd, s_fwd, c_fwd_t, s_fwd_t,
            out, _nc_ap(pool), _nc_sym_run(rdt, cdt, n_p, n_nh, n_f))
    return out
def dmk_sym_pw2proxy_3d_native_c(
    loc_pw: _Nd, c_inv_t: _Nd, s_inv_t: _Nd, c_half: _Nd, s_half: _Nd, *,
    n_proxy: int, out: _Nd | None = None, accumulate: bool = False,
    pool: _Pool | None = None,
) -> _Nd:
    """Evaluate 3D complex -> real symmetric PW2Proxy in Native-C AVX-512."""
    n_b, n_ch, n_f, _, n_nh = (int(loc_pw.shape[i]) for i in range(5))
    n_p, bt, acc = int(n_proxy), n_b * n_ch, bool(accumulate)
    rdt, cdt = np.dtype(c_inv_t.dtype), np.dtype(loc_pw.dtype)
    if out is None and acc:
        raise ValueError("accumulate=True requires out")
    out_a = _out(pool, "pw2p_out", out, (n_b, n_ch, n_p, n_p, n_p), rdt)
    if bt > 0:
        _sym_pw2p_driver(
            bt, n_p, n_f, n_nh, rdt, True, acc, loc_pw, c_inv_t, s_inv_t, c_half,
            s_half, out_a, _nc_ap(pool), _nc_sym_run(rdt, cdt, n_p, n_nh, n_f))
    return out_a
def dmk_real_contract_axis_native_c(
    x: _Nd, mat: _Nd, mat_t: _Nd | None, n_batch: int, outer_per_batch: int,
    n_in_val: int, n_out_val: int, inner_val: int, *, out: _Nd | None = None,
) -> _Nd:
    """Vectorized Native-C batched real 1D contraction for 3D octant transfers."""
    dt, last = np.dtype(x.dtype), (inner_val == 1 and mat_t is not None)
    sh = ((n_batch, outer_per_batch, n_out_val) if inner_val == 1
          else (n_batch, outer_per_batch, n_out_val, inner_val))
    out_a = out if out is not None else np.empty(sh, dtype=dt)
    if out_a.size > 0:
        tot = n_batch * outer_per_batch
        if last:
            _k._real_contract_knl(dt.str, True)(
                x=x.reshape(tot, 1, n_in_val), mat_t=mat_t,
                out=out_a.reshape(tot, 1, n_out_val))
        else:
            _k._real_contract_knl(dt.str, False)(
                x=x.reshape(tot, 1, n_in_val, inner_val), mat=mat,
                out=out_a.reshape(tot, 1, n_out_val, inner_val))
    return out_a
def pw_colleague_translate_native_c(
    src_pw: _Nd, symbol: _Nd, shifts_1d: Sequence[_Nd], csr_starts: _Nd,
    pair_sbox: _Nd, pair_sids_1d: Sequence[_Nd], *, out_pw: _Nd | None = None,
    accumulate: bool = False,
) -> _Nd:
    """Evaluate CSR diagonal plane-wave colleague translation in Native-C."""
    dim, n_tgt = len(shifts_1d), int(csr_starts.size) - 1
    n_out_v, pw_sh = int(symbol.shape[0]), tuple(int(s) for s in src_pw.shape[2:])
    out_dt = np.result_type(src_pw.dtype, symbol.dtype, shifts_1d[0].dtype)
    out = out_pw if out_pw is not None else np.empty(
        (n_tgt, n_out_v, *pw_sh), dtype=out_dt)
    if n_tgt == 0 or out.size == 0:
        return out
    if pair_sbox.size == 0:
        if not accumulate:
            out.fill(0)
        return out
    _k._pw_colleague_knl(
        dim, np.dtype(src_pw.dtype).str, np.dtype(symbol.dtype).str,
        np.dtype(shifts_1d[0].dtype).str, np.dtype(out.dtype).str, bool(accumulate),
    )(
        src_pw=src_pw, symbol=symbol, pair_sbox=Rows(pair_sbox, offsets=csr_starts),
        out_pw=out, **{f"shift{a}": shifts_1d[a] for a in range(dim)},
        **{f"pair_sid{a}": Rows(pair_sids_1d[a], offsets=csr_starts)
           for a in range(dim)})
    return out
def pw_directional_colleague_translate_native_c(
    src_pw: _Nd, symbol: _Nd, shifts_minus: Sequence[_Nd],
    shifts_plus: Sequence[_Nd], nbr_minus: Sequence[_Nd],
    nbr_plus: Sequence[_Nd], *, has_minus: Sequence[_Nd],
    has_plus: Sequence[_Nd], inner_slice: tuple[int, int] | None = None,
    nbr_self_0: _Nd | None = None, out_pw: _Nd | None = None,
    accumulate: bool = False, pool: _Pool | None = None,
) -> _Nd:
    """Factored 1D directional plane-wave colleague translation in Native-C."""
    dim, n_in_b = len(shifts_minus), int(src_pw.shape[0])
    n_in_v, n_out_v = int(src_pw.shape[1]), int(symbol.shape[0])
    pw_sh = tuple(int(s) for s in src_pw.shape[2:])
    if inner_slice is not None:
        off, n_out_b = int(inner_slice[0]), int(inner_slice[1])
        self0 = (nbr_self_0 if nbr_self_0 is not None
                 else np.arange(off, off + n_out_b, dtype=np.int32))
    else:
        n_out_b, self0 = n_in_b, None
    sh_dt = np.dtype(shifts_minus[0].dtype)
    mid_dt = np.result_type(src_pw.dtype, sh_dt)
    out = _out(pool, "pw_loc_out", out_pw, (n_out_b, n_out_v, *pw_sh),
               np.result_type(src_pw.dtype, symbol.dtype, sh_dt))
    if n_out_b > 0 and out.size > 0:
        _pw_dir_driver(
            dim, pw_sh, n_in_b, n_out_b, 1, n_in_v, n_out_v, False,
            inner_slice is not None, src_pw, symbol, shifts_minus, shifts_plus,
            nbr_minus, has_minus, nbr_plus, has_plus, self0, out,
            lambda ax, sh: _k._alloc_buf(pool, f"pw_dir_nxt_{ax % 2}", sh, mid_dt),
            lambda sl, cur, _ni, _p, **kw: _k._pw_axis_shift_knl(
                np.dtype(cur.dtype).str, sh_dt.str, mid_dt.str, sl)(**kw),
            lambda cur, _na, _p, **kw: _k._pw_axis_shift_symbol_knl(
                np.dtype(cur.dtype).str, np.dtype(symbol.dtype).str, sh_dt.str,
                np.dtype(out.dtype).str, bool(accumulate))(**kw))
    return out
def _nc_sog_run(
    f_arr: _Nd, n_m: int, n_l: int, n_items: int, n_axes: int, dim: int, q: int,
    dt: np.dtype, max_bytes: int, mode: str, pool: _Pool | None, tag: str,
    step_kw: Any, red_kw: Any, acc: bool,
) -> None:
    fk = _k._sog_sweep_knl(dt.str, mode, True)
    mk = _k._sog_sweep_knl(dt.str, mode, False) if n_axes > 1 else None
    def _step(is_f: bool, _ni: int, _p: Any, **kw: Any) -> None:
        knl = fk if is_f else mk
        assert knl is not None
        knl(**kw)
    _sog_sweep_driver(
        f_arr, n_m, n_l, n_items, n_axes, 1, dim, q, dt, max_bytes,
        lambda t, sh: _k._alloc_buf(pool, f"{tag}_{t}", sh, dt), _step,
        lambda m0, _p, **kw: _k._sog_reduce_knl(
            dt.str, mode, bool(acc) or (m0 > 0))(**kw), step_kw, red_kw)
def _run_chunked_sog_sweeps_native_c(
    f_arr: _Nd, a0: _Nd, a0_t: _Nd, c_weights: _Nd, out_arr: _Nd, *,
    accumulate: bool, max_batch_bytes: int, am: _Nd | None = None,
    am_t: _Nd | None = None, ap: _Nd | None = None, ap_t: _Nd | None = None,
    nbr_minus: Sequence[_Nd] | None = None, has_minus: Sequence[_Nd] | None = None,
    nbr_plus: Sequence[_Nd] | None = None, has_plus: Sequence[_Nd] | None = None,
    a0_axes: Sequence[_Nd] | None = None, am_axes: Sequence[_Nd] | None = None,
    ap_axes: Sequence[_Nd] | None = None, pool: _Pool | None = None,
) -> _Nd:
    is_dir = am is not None
    dim, n_l, q = f_arr.ndim - 1, int(f_arr.shape[0]), int(f_arr.shape[1])
    step_kw, red_kw = _sog_dir_kw_fns(
        is_dir, dim, n_l, 1, q, a0, a0_t, c_weights, out_arr, am, am_t, ap, ap_t,
        nbr_minus, has_minus, nbr_plus, has_plus, a0_axes, am_axes, ap_axes,
        accumulate, False, _swap_t)
    _nc_sog_run(
        f_arr, int(a0.shape[0]), n_l, n_l, dim - 1, dim, q, np.dtype(f_arr.dtype),
        max_batch_bytes, "dir" if is_dir else "self", pool, "sog_buf",
        step_kw, red_kw, accumulate)
    return out_arr
def box_dmk_sog_self_native_c(
    f_leaf: _Nd, a0: _Nd, c_weights: _Nd, *, a0_t: _Nd | None = None,
    out_leaf: _Nd | None = None, accumulate: bool = False,
    max_batch_bytes: int = 128 << 20, pool: _Pool | None = None,
) -> _Nd:
    """Evaluate self-only Box-DMK SOG modes via fused L1-scratch Native-C kernel."""
    dim, n_l, q = f_leaf.ndim - 1, int(f_leaf.shape[0]), int(f_leaf.shape[1])
    n_m, dt = int(a0.shape[0]), np.dtype(f_leaf.dtype)
    out = _out(pool, "sog_u_leaf", out_leaf, f_leaf.shape, dt)
    if n_l == 0 or n_m == 0:
        return _empty_sog(out, n_l, accumulate)
    if (dim - 1) * (q**dim) * dt.itemsize <= _CPU_FUSED_SOG_SELF_CAP:
        _k._sog_self_fused_knl(dim, q, dt.str, bool(accumulate))(
            x_in=f_leaf, a0=a0, c_weights=c_weights, x_out=out)
        return out
    return _run_chunked_sog_sweeps_native_c(
        f_leaf, a0, a0_t if a0_t is not None else _swap_t(a0), c_weights, out,
        accumulate=accumulate, max_batch_bytes=max_batch_bytes, pool=pool)
def box_dmk_directional_sog_native_c(
    f_leaf: _Nd, a0: _Nd, am: _Nd, ap: _Nd, c_weights: _Nd,
    nbr_minus: Sequence[_Nd], nbr_plus: Sequence[_Nd], *,
    has_minus: Sequence[_Nd] | None = None, has_plus: Sequence[_Nd] | None = None,
    a0_t: _Nd | None = None, am_t: _Nd | None = None, ap_t: _Nd | None = None,
    a0_axes: Sequence[_Nd] | None = None, am_axes: Sequence[_Nd] | None = None,
    ap_axes: Sequence[_Nd] | None = None, out_leaf: _Nd | None = None,
    accumulate: bool = False, max_batch_bytes: int = 128 << 20,
    pool: _Pool | None = None,
) -> _Nd:
    """Evaluate uniform-grid Box-DMK directional SOG sweeps in Native-C."""
    n_l, n_m = int(f_leaf.shape[0]), int(a0.shape[0])
    out = _out(pool, "sog_u_leaf", out_leaf, f_leaf.shape, f_leaf.dtype)
    if n_l == 0 or n_m == 0:
        return _empty_sog(out, n_l, accumulate)
    def _sp(ns: Sequence[_Nd], hs: Sequence[_Nd] | None) -> Any:
        if hs is not None:
            return list(ns), list(hs)
        ps = [split_neighbor_sentinels(a) for a in ns]
        return [p[0] for p in ps], [p[1] for p in ps]
    nb_m, hm = _sp(nbr_minus, has_minus)
    nb_p, hp = _sp(nbr_plus, has_plus)
    return _run_chunked_sog_sweeps_native_c(
        f_leaf, a0, a0_t if a0_t is not None else _swap_t(a0), c_weights, out,
        accumulate=accumulate, max_batch_bytes=max_batch_bytes,
        am=am, am_t=am_t if am_t is not None else _swap_t(am),
        ap=ap, ap_t=ap_t if ap_t is not None else _swap_t(ap),
        nbr_minus=nb_m, has_minus=hm, nbr_plus=nb_p, has_plus=hp,
        a0_axes=a0_axes, am_axes=am_axes, ap_axes=ap_axes, pool=pool)
def box_dmk_csr_sog_native_c(
    f_leaf: _Nd, mats_1d: _Nd, lev_weights: _Nd, csr_starts: _Nd, pair_sbox: _Nd,
    pair_lev: _Nd, pair_mat_ids: _Nd, *, mats_1d_axes: Sequence[_Nd] | None = None,
    pair_ids: _Nd | None = None, out_leaf: _Nd | None = None,
    accumulate: bool = False, max_batch_bytes: int = 128 << 20,
    pool: _Pool | None = None,
) -> _Nd:
    """Evaluate adaptive 2:1 CSR Box-DMK Sum-of-Gaussians in Native-C."""
    dim, n_l, q = f_leaf.ndim - 1, int(f_leaf.shape[0]), int(f_leaf.shape[1])
    n_q, dt = q**dim, np.dtype(f_leaf.dtype)
    n_m, n_p = int(mats_1d.shape[0]), int(pair_sbox.shape[0])
    out = _out(pool, "sog_u_leaf", out_leaf, f_leaf.shape, dt)
    if n_l == 0 or n_p == 0 or n_m == 0:
        return _empty_sog(out, n_l, accumulate)
    pids = pair_ids if pair_ids is not None else np.arange(n_p, dtype=np.int32)
    pm_ax = [np.ascontiguousarray(pair_mat_ids[ax]) for ax in range(dim)]
    _nc_sog_run(
        f_leaf, n_m, n_l, n_p, dim, dim, q, dt, max_batch_bytes, "csr",
        pool, "csr_buf",
        lambda ax, m0, m1, f: {
            "mats_1d": (
                mats_1d if mats_1d_axes is None else mats_1d_axes[ax])[m0:m1],
            "pair_mat_id": pm_ax[ax], **({"pair_sbox": pair_sbox} if f else {})},
        lambda cur, mc, m0, m1: {
            "n_m": mc, "pair_vals": cur.reshape(mc, n_p, n_q),
            "lev_weights": lev_weights[m0:m1],
            "pair_ids": Rows(pids, offsets=csr_starts),
            "pair_lev": Rows(pair_lev, offsets=csr_starts),
            "x_out": out.reshape(n_l, n_q)}, accumulate)
    return out
def box_dmk_apply_laplacian_tail_native_c(
    f_leaf: _Nd, d2: _Nd, inv_h2: _Nd, tail_gammas: Sequence[_Nd], u_leaf: _Nd, *,
    pool: _Pool | None = None,
) -> _Nd:
    """Accumulate heat-semigroup tail ``sum_n gamma_n * (Delta^n f)`` in Native-C."""
    dim, n_l, q = f_leaf.ndim - 1, int(f_leaf.shape[0]), int(f_leaf.shape[1])
    n_q, dt = q**dim, np.dtype(f_leaf.dtype)
    if n_l > 0 and tail_gammas:
        _laplacian_tail_driver(
            f_leaf, d2, inv_h2, tail_gammas, u_leaf,
            lambda t: _k._alloc_buf(pool, f"lap_buf_{t}", f_leaf.shape, dt),
            lambda: _k._scaled_add_knl(dt.str)(
                n_q=n_q, x_in=f_leaf.reshape(n_l, n_q),
                gamma0=tail_gammas[0], u_out=u_leaf.reshape(n_l, n_q)),
            lambda add_s, _p, **kw: _k._laplacian_knl(dim, dt.str, add_s)(**kw))
    return u_leaf
