# SPDX-License-Identifier: MIT
"""Unified single- and multi-RHS Box-DMK SOG sweep and Laplacian-tail launchers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows
from loopty.backends.known_faults import FaultyCompilerError

from volumential._runtime import device as _dev, tensor_ops as _top
from volumential.dmk.fast_ops import transpose_3d_batch
from volumential.dmk.ops import pw as _ln
from volumential.dmk.ops._common import (
    _CPU_FUSED_SOG_SELF_CAP,
    _get_sog_transpose_perm_dev,
    _require_pyopencl,
)


if TYPE_CHECKING:
    from pyopencl import CommandQueue as _ClQ, Event as _ClE
    from pyopencl.array import Array as _ClA

_ev, _rk, _o_sc = _dev.collect_events, _dev.resolve_transform_kind, _ln._o_sc
def _cached_t3d(cla: Any, queue: _ClQ, arr: _ClA) -> _ClA | None:
    ct: Any = getattr(arr, "_vol_cached_t3d_dev", None)
    return ct if (
        ct is not None and isinstance(ct, cla.Array) and ct.flags.c_contiguous
        and ct.shape == (arr.shape[0], arr.shape[2], arr.shape[1])
        and np.dtype(ct.dtype) == np.dtype(arr.dtype) and ct.context == queue.context
    ) else None
def _sog_out(
    q: _ClQ, out: _ClA | None, f_a: _ClA, dt: np.dtype, acc: bool, al: Any,
    alias: Sequence[Any],
) -> _ClA:
    r = _ln._resolve_out_buffer(
        q, out, f_a.shape, dt, accumulate=acc, allocator=al, name="out_leaf_dev",
        check_dtype=True, alias_arrays=alias)
    assert r is not None
    return r
def _sog_sweep_driver(
    f_arr: Any, n_m: int, n_l: int, n_items: int, n_axes: int, n_r: int, dim: int,
    q: int, dt: np.dtype, max_bytes: int, alloc: Any, run_step: Any, run_red: Any,
    step_kw: Any, red_kw: Any,
) -> Any:
    denom = 2 * max(1, n_items * n_r * (q**dim) * dt.itemsize)
    mc_max = max(1, min(n_m, max(1, int(max_bytes) // denom)))
    q_sh = (q,) * dim
    b_sh = (mc_max, n_items, *q_sh) if n_r == 1 else (mc_max, n_items, n_r, *q_sh)
    ba, bb = alloc("a", b_sh), (alloc("b", b_sh) if n_axes > 1 else None)
    st = None
    for m0 in range(0, n_m, mc_max):
        m1 = min(n_m, m0 + mc_max)
        mc, cur = m1 - m0, f_arr
        for ax in range(n_axes):
            is_f, n_o, n_i = ax == 0, n_r * (q**ax), q ** (dim - 1 - ax)
            buf = ba if ax % 2 == 0 else bb
            assert buf is not None
            dst = buf[:mc]
            xin = (cur.reshape(n_l, n_o, q, n_i) if is_f
                   else cur.reshape(mc, n_items, n_o, q, n_i))
            st = run_step(
                is_f, n_i, st, x_in=xin,
                x_out=dst.reshape(mc, n_items, n_o, q, n_i),
                **step_kw(ax, m0, m1, is_f))
            cur = dst
        st = run_red(m0, st, **red_kw(cur, mc, m0, m1))
    return st
def _sog_dir_kw_fns(
    is_dir: bool, dim: int, n_l: int, n_r: int, q: int, a0: Any, a0_t: Any, cw: Any,
    out: Any, am: Any, am_t: Any, ap: Any, ap_t: Any, nb_m: Any, hm: Any, nb_p: Any,
    hp: Any, a0_ax: Any, am_ax: Any, ap_ax: Any, acc: bool, with_chk: bool,
    swap_fn: Any = None,
) -> tuple[Any, Any]:
    n_ol, lax = n_r * (q ** (dim - 1)), dim - 1
    chk = {"checking_once": ("nbr_minus", "nbr_plus")} if with_chk else {}
    def _nbr(ax: int) -> dict[str, Any]:
        return {"nbr_minus": nb_m[ax], "has_minus": hm[ax],
                "nbr_plus": nb_p[ax], "has_plus": hp[ax], **chk}
    def _step(ax: int, m0: int, m1: int, _is_f: bool) -> dict[str, Any]:
        kw: dict[str, Any] = {"a0": (a0 if a0_ax is None else a0_ax[ax])[m0:m1]}
        if is_dir:
            kw.update(am=(am if am_ax is None else am_ax[ax])[m0:m1],
                      ap=(ap if ap_ax is None else ap_ax[ax])[m0:m1], **_nbr(ax))
        return kw
    def _red(cur: Any, mc: int, m0: int, m1: int) -> dict[str, Any]:
        def _t(at: Any, axes: Any) -> Any:
            return at[m0:m1] if (axes is None or swap_fn is None) else (
                swap_fn(axes[lax][m0:m1]))
        kw: dict[str, Any] = {
            "x_in": cur.reshape(mc, n_l, n_ol, q), "a0": _t(a0_t, a0_ax),
            "c_weights": cw[m0:m1], "x_out": out.reshape(n_l, n_ol, q),
            **({"accumulate": bool(acc) or (m0 > 0)} if with_chk else {}),
        }
        if is_dir:
            kw.update(am=_t(am_t, am_ax), ap=_t(ap_t, ap_ax), **_nbr(lax))
        return kw
    return _step, _red
def _laplacian_tail_driver(
    f_arr: Any, d2: Any, ih2: Any, gammas: Sequence[Any], u_arr: Any,
    alloc: Any, run_scaled: Any, run_lap: Any,
) -> Any:
    if len(gammas) == 1:
        return run_scaled()
    ba, bb = alloc("a"), (alloc("b") if len(gammas) > 2 else None)
    cur, st = f_arr, None
    for step in range(1, len(gammas)):
        add_s, dst = step == 1, (ba if step % 2 == 1 else bb)
        assert dst is not None
        st = run_lap(
            add_s, st, x_in=cur, d2=d2, inv_h2=ih2, gamma_lap=gammas[step],
            lap_out=dst, u_out=u_arr, **({"gamma_self": gammas[0]} if add_s else {}))
        cur = dst
    return st
def _cl_sog_run(
    queue: _ClQ, f_arr: _ClA, out_arr: _ClA, *, dim: int, n_l: int, n_items: int,
    n_axes: int, n_r: int, q: int, n_m: int, dt: np.dtype, max_bytes: int,
    kind: str, wg: int, evts: list[_ClE], allocator: Any | None, sw_s: Any,
    rd_s: Any, red_in: int, step_kw: Any, red_kw: Any,
) -> tuple[_ClA, _ClE]:
    _, cla = _require_pyopencl()
    evt = _sog_sweep_driver(
        f_arr, n_m, n_l, n_items, n_axes, n_r, dim, q, dt, max_bytes,
        lambda _t, sh: cla.empty(queue, sh, dtype=dt, allocator=allocator),
        lambda is_f, ni, p, **kw: _ln._launch_2d(
            lambda k_, iw, ow: sw_s(k_, iw, is_first=is_f, outer_wg_size=ow),
            queue, kind, wg, ni, n_items, wait_for=evts if p is None else [p], **kw),
        lambda _m0, p, **kw: _ln._launch_2d(
            rd_s, queue, kind, wg, red_in, n_l,
            wait_for=evts if p is None else [p], **kw), step_kw, red_kw,
    )
    assert evt is not None
    return _ln._att(out_arr, evt)
def _run_chunked_sog_sweeps(
    queue: _ClQ, f_arr: _ClA, a0_arr: _ClA, cw_arr: _ClA, out_arr: _ClA, *, dim: int,
    n_leaves_val: int, q_shape: tuple[int, ...], q: int, n_q_val: int, n_m_val: int,
    val_dtype: np.dtype, accumulate: bool, max_batch_bytes: int, transform_kind: str,
    wg_size: int, events: list[_ClE], allocator: Any | None, n_rhs_val: int = 1,
    am_arr: _ClA | None = None, ap_arr: _ClA | None = None,
    nb_m_safe: list[_ClA] | None = None, has_m: list[_ClA] | None = None,
    nb_p_safe: list[_ClA] | None = None, has_p: list[_ClA] | None = None,
    a0_axes: Sequence[_ClA] | None = None, am_axes: Sequence[_ClA] | None = None,
    ap_axes: Sequence[_ClA] | None = None,
) -> tuple[_ClA, _ClE]:
    del q_shape, n_q_val
    _, cla = _require_pyopencl()
    is_dir = am_arr is not None
    def _tr(arr: _ClA | None) -> tuple[_ClA | None, _ClE | None]:
        if arr is None:
            return None, None
        ct = _cached_t3d(cla, queue, arr)
        return (ct, None) if ct is not None else transpose_3d_batch(
            queue, arr, transform=transform_kind, wait_for=events,
            allocator=allocator)
    a0_t, e0 = _tr(a0_arr if a0_axes is None else a0_axes[dim - 1])
    am_t, em = _tr(am_arr if am_axes is None else am_axes[dim - 1])
    ap_t, ep = _tr(ap_arr if ap_axes is None else ap_axes[dim - 1])
    tr_ev = [e for e in (e0, em, ep) if e is not None]
    if tr_ev:
        events = [*events, *tr_ev]
    pfx = "box_dmk_sog" if is_dir else "box_dmk_sog_self"
    step_kw, red_kw = _sog_dir_kw_fns(
        is_dir, dim, n_leaves_val, n_rhs_val, q, a0_arr, a0_t, cw_arr, out_arr,
        am_arr, am_t, ap_arr, ap_t, nb_m_safe, has_m, nb_p_safe, has_p,
        a0_axes, am_axes, ap_axes, accumulate, True)
    return _cl_sog_run(
        queue, f_arr, out_arr, dim=dim, n_l=n_leaves_val, n_items=n_leaves_val,
        n_axes=dim - 1, n_r=n_rhs_val, q=q, n_m=n_m_val, dt=val_dtype,
        max_bytes=max_batch_bytes, kind=transform_kind, wg=wg_size, evts=events,
        allocator=allocator, sw_s=_o_sc(f"{pfx}_sweep_schedule"),
        rd_s=_o_sc(f"{pfx}_reduce_schedule"), red_in=q,
        step_kw=step_kw, red_kw=red_kw)
def _box_dmk_directional_sog_impl(
    queue: _ClQ, f_leaf_dev: Any, a0_dev: Any, am_dev: Any, ap_dev: Any,
    c_weights_dev: Any, nbr_minus_dev: Sequence[Any], nbr_plus_dev: Sequence[Any], *,
    is_batch: bool = False, has_minus_dev: Sequence[Any] | None = None,
    has_plus_dev: Sequence[Any] | None = None,
    a0_axes_dev: Sequence[Any] | None = None,
    am_axes_dev: Sequence[Any] | None = None,
    ap_axes_dev: Sequence[Any] | None = None, out_leaf_dev: _ClA | None = None,
    accumulate: bool = False, max_batch_bytes: int = 128 << 20,
    transform: str = "auto", wait_for: Sequence[_ClE] | None = None,
    allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    f_a, a0_a, am_a, ap_a, cw_a = _ln._ens(
        queue, wait_for, f_leaf_dev, a0_dev, am_dev, ap_dev, c_weights_dev)
    dim, n_l, n_r, q_sh, q, n_q_v, dt = _ln._validate_leaf_core(
        f_a, is_batch=is_batch)
    n_m_v = int(a0_a.shape[0])
    if (a0_a.ndim != 3 or a0_a.shape[1:] != (q, q) or am_a.shape != (n_m_v, q, q)
            or ap_a.shape != (n_m_v, q, q) or cw_a.shape != (n_m_v,)):
        raise ValueError("a0_dev, am_dev, ap_dev, and c_weights_dev shape mismatch")
    if any(np.dtype(a.dtype) != dt for a in (a0_a, am_a, ap_a, cw_a)):
        raise ValueError("all inputs to box_dmk_directional_sog must share dtype")
    kind, wg = _rk(queue, transform)
    def _prep_nb(ns: Sequence[Any], hs: Sequence[Any] | None) -> Any:
        return _ln._prepare_directional_neighbors(
            queue, ns, hs, dim=dim, n_boxes_val=n_l, transform_kind=kind,
            wg_size=wg, wait_for=wait_for, allocator=allocator)
    nb_m, hm, ev_m = _prep_nb(nbr_minus_dev, has_minus_dev)
    nb_p, hp, ev_p = _prep_nb(nbr_plus_dev, has_plus_dev)
    out_a = _sog_out(
        queue, out_leaf_dev, f_a, dt, accumulate, allocator,
        (f_a, a0_a, am_a, ap_a, cw_a, *nb_m, *nb_p, *hm, *hp,
         *nbr_minus_dev, *nbr_plus_dev))
    evts = _ev([*ev_m, *ev_p], f_a, a0_a, am_a, ap_a, cw_a, out_a,
               *nb_m, *nb_p, *hm, *hp)
    if n_l == 0 or (is_batch and n_r == 0) or n_m_v == 0:
        return _ln._finish_empty_out(
            queue, out_a, evts, fill_zero=not accumulate and n_l > 0 and n_r > 0)
    def _ax(seq: Sequence[Any] | None) -> list[_ClA] | None:
        return None if seq is None else _ln._ens(queue, wait_for, *seq)
    return _run_chunked_sog_sweeps(
        queue, f_a, a0_a, cw_a, out_a, dim=dim, n_leaves_val=n_l, q_shape=q_sh, q=q,
        n_q_val=n_q_v, n_m_val=n_m_v, val_dtype=dt, accumulate=accumulate,
        max_batch_bytes=max_batch_bytes, transform_kind=kind, wg_size=wg,
        events=evts, allocator=allocator, n_rhs_val=n_r, am_arr=am_a, ap_arr=ap_a,
        nb_m_safe=nb_m, has_m=hm, nb_p_safe=nb_p, has_p=hp,
        a0_axes=_ax(a0_axes_dev), am_axes=_ax(am_axes_dev), ap_axes=_ax(ap_axes_dev))

def box_dmk_directional_sog(*a: Any, **kw: Any) -> tuple[_ClA, _ClE]:
    """Evaluate uniform-grid Box-DMK Sum-of-Gaussians via ``dim`` sweeps."""
    return _box_dmk_directional_sog_impl(*a, is_batch=False, **kw)
def box_dmk_directional_sog_batch(*a: Any, **kw: Any) -> tuple[_ClA, _ClE]:
    """Evaluate batched multi-RHS directional Box-DMK SOG on ``(n_l, n_rhs, *q)``."""
    return _box_dmk_directional_sog_impl(*a, is_batch=True, **kw)
def box_dmk_sog_self(
    queue: _ClQ, f_leaf_dev: Any, a0_dev: Any, c_weights_dev: Any, *,
    out_leaf_dev: _ClA | None = None, accumulate: bool = False,
    max_batch_bytes: int = 128 << 20, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Evaluate self-only Box-DMK Sum-of-Gaussians modes with zero neighbor reads."""
    cl, cla = _require_pyopencl()
    f_a, a0_a, cw_a = _ln._ens(queue, wait_for, f_leaf_dev, a0_dev, c_weights_dev)
    dim, n_l, q_sh, q, n_q_v, dt = _ln._validate_leaf_cube(f_a)
    n_m_v = int(a0_a.shape[0])
    if a0_a.ndim != 3 or a0_a.shape[1:] != (q, q) or cw_a.shape != (n_m_v,):
        raise ValueError(f"a0 {a0_a.shape} / c_weights {cw_a.shape} != q={q}")
    if np.dtype(a0_a.dtype) != dt or np.dtype(cw_a.dtype) != dt:
        raise ValueError("all inputs to box_dmk_sog_self must share dtype")
    out_a = _sog_out(
        queue, out_leaf_dev, f_a, dt, accumulate, allocator, (f_a, a0_a, cw_a))
    evts = _ev(wait_for, f_a, a0_a, cw_a, out_a)
    if n_l == 0 or n_m_v == 0:
        return _ln._finish_empty_out(
            queue, out_a, evts, fill_zero=not accumulate and n_l > 0)
    kind, wg = _rk(queue, transform)
    fused_s, acc = _o_sc("box_dmk_sog_self_fused_schedule"), bool(accumulate)
    if kind == "cpu" and (dim - 1) * n_q_v * dt.itemsize <= _CPU_FUSED_SOG_SELF_CAP:
        return _ln._att(out_a, fused_s(
            dim, q, accumulate=acc, transform_kind="cpu").launch(
                queue, wait_for=evts or None, auto_events=True,
                x_in=f_a, a0=a0_a, c_weights=cw_a, x_out=out_a))
    gpu_b = _top._local_mem_budget_bytes(queue.device)
    if kind == "gpu" and dim == 3 and q >= 6:
        max_wg, ml0, ml1, ml2 = _top._device_3d_box_wg_limits(queue.device)
        chosen = next((
            w0 for w0 in (1, 2)
            if q <= ml0 and q <= ml1 and w0 <= ml2 and q * q * w0 <= max_wg
            and ((q + w0 - 1) // w0 + 3) * dt.itemsize <= 96
            and q * (q + 1) * dt.itemsize * (2 if w0 > 1 else 1)
            <= min(16 * 1024, gpu_b)
        ), None)
        if chosen is not None:
            ct = _cached_t3d(cla, queue, a0_a)
            if ct is not None:
                a0_t_3d, tr_w = ct, evts or None
            else:
                a0_tf = cla.empty(queue, (n_m_v, q * q), dtype=dt,
                                  allocator=allocator)
                tr_e = _ln._launch_2d(
                    _top.permute_leaf_local_schedule, queue, "gpu", wg, q * q, n_m_v,
                    wait_for=evts, checking_once=("local_perm",), n_q=q * q,
                    src=a0_a.reshape(n_m_v, q * q),
                    local_perm=_get_sog_transpose_perm_dev(queue, q), out=a0_tf)
                a0_t_3d, tr_w = a0_tf.reshape(n_m_v, q, q), [tr_e]
            try:
                return _ln._att(out_a, fused_s(
                    3, q, accumulate=acc, transform_kind="gpu",
                    transposed_a0=True, wg0=chosen).launch(
                        queue, wait_for=tr_w, auto_events=True,
                        x_in=f_a, a0=a0_t_3d, c_weights=cw_a, x_out=out_a))
            except cl.LogicError as exc:
                if exc.code not in (cl.status_code.INVALID_WORK_GROUP_SIZE,
                                    cl.status_code.INVALID_WORK_ITEM_SIZE):
                    raise
            except FaultyCompilerError:
                pass
    if kind == "gpu" and n_q_v * dt.itemsize <= gpu_b:
        sc = cla.empty(queue, (n_m_v, q, q), dtype=dt, allocator=allocator)
        evt = _ln._launch_2d(
            _o_sc("scale_sog_mats_schedule"), queue, "gpu", wg, q, q,
            wait_for=evts, a0=a0_a, c_weights=cw_a, out=sc)
        cur_w: list[_ClE] = [evt]
        for m_i in range(n_m_v):
            m0, mr = sc[m_i], a0_a[m_i]
            _, evt = _top.tensor_contract_nd(
                queue, f_a, (m0, mr) if dim == 2 else (m0, mr, mr), out_dev=out_a,
                accumulate=acc or (m_i > 0), transform="gpu", wait_for=cur_w,
                allocator=allocator)
            cur_w = [evt]
        return _ln._att(out_a, evt)
    return _run_chunked_sog_sweeps(
        queue, f_a, a0_a, cw_a, out_a, dim=dim, n_leaves_val=n_l, q_shape=q_sh, q=q,
        n_q_val=n_q_v, n_m_val=n_m_v, val_dtype=dt, accumulate=accumulate,
        max_batch_bytes=max_batch_bytes, transform_kind=kind, wg_size=wg,
        events=evts, allocator=allocator)
def box_dmk_sog_self_batch(
    queue: _ClQ, f_leaf_dev: Any, a0_dev: Any, c_weights_dev: Any, *,
    out_leaf_dev: _ClA | None = None, accumulate: bool = False,
    max_batch_bytes: int = 128 << 20, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Evaluate batched multi-RHS self-only Box-DMK SOG on ``(n_l, n_rhs, *q)``."""
    f_a = _dev.ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    _, n_l, n_r, q_sh, _, _, dt = _ln._validate_leaf_cube_batch(f_a)
    out_a = _sog_out(queue, out_leaf_dev, f_a, dt, accumulate, allocator, (f_a,))
    if n_l == 0 or n_r == 0:
        return _ln._finish_empty_out(
            queue, out_a, _ev(wait_for, f_a, out_a), fill_zero=False)
    _, evt = box_dmk_sog_self(
        queue, f_a.reshape(n_l * n_r, *q_sh), a0_dev, c_weights_dev,
        out_leaf_dev=out_a.reshape(n_l * n_r, *q_sh), accumulate=accumulate,
        max_batch_bytes=max_batch_bytes, transform=transform,
        wait_for=wait_for, allocator=allocator)
    return _ln._att(out_a, evt)
def _box_dmk_csr_sog_impl(
    queue: _ClQ, f_leaf_dev: Any, mats_1d_dev: Any, lev_weights_dev: Any,
    csr_starts_dev: Any, pair_sbox_dev: Any, pair_lev_dev: Any,
    pair_mat_ids_dev: Any, *, is_batch: bool = False,
    pair_ids_dev: _ClA | None = None, mats_1d_axes_dev: Sequence[Any] | None = None,
    out_leaf_dev: _ClA | None = None, accumulate: bool = False,
    max_batch_bytes: int = 128 << 20, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    _, cla = _require_pyopencl()
    f_a, m_a, lw_a, st_a, sb_a, pl_a, pm_a = _ln._ens(
        queue, wait_for, f_leaf_dev, mats_1d_dev, lev_weights_dev, csr_starts_dev,
        pair_sbox_dev, pair_lev_dev, pair_mat_ids_dev)
    dim, n_l, n_r, _, q, n_q_v, dt = _ln._validate_leaf_core(f_a, is_batch=is_batch)
    n_m_v, n_p = int(m_a.shape[0]), int(sb_a.shape[0])
    if (m_a.ndim != 4 or m_a.shape[2:] != (q, q) or lw_a.ndim != 2
            or int(lw_a.shape[0]) != n_m_v or st_a.shape != (n_l + 1,)
            or pl_a.shape != (n_p,) or pm_a.shape != (dim, n_p)):
        raise ValueError("shape mismatch in box_dmk_csr_sog")
    if np.dtype(m_a.dtype) != dt or np.dtype(lw_a.dtype) != dt:
        raise ValueError("floating-point inputs to box_dmk_csr_sog must share dtype")
    out_a = _sog_out(queue, out_leaf_dev, f_a, dt, accumulate, allocator,
                     (f_a, m_a, lw_a, st_a, sb_a, pl_a, pm_a))
    evts = _ev(wait_for, f_a, m_a, lw_a, st_a, sb_a, pl_a, pm_a, out_a)
    if n_l == 0 or (is_batch and n_r == 0) or n_p == 0 or n_m_v == 0:
        return _ln._finish_empty_out(
            queue, out_a, evts, fill_zero=not accumulate and n_l > 0 and n_r > 0)
    pids = (_ln._ec(queue, pair_ids_dev, wait_for=wait_for)
            if pair_ids_dev is not None else cla.arange(queue, n_p, dtype=np.int32))
    if pids.shape != (n_p,):
        raise ValueError(f"pair_ids_dev shape {pids.shape} != ({n_p},)")
    evts, (kind, wg) = _ev(evts, pids), _rk(queue, transform)
    pm_ax = [pm_a[ax] for ax in range(dim)]
    m_ax = (None if mats_1d_axes_dev is None
            else _ln._ens(queue, wait_for, *mats_1d_axes_dev))
    n_fq = n_r * n_q_v
    return _cl_sog_run(
        queue, f_a, out_a, dim=dim, n_l=n_l, n_items=n_p, n_axes=dim, n_r=n_r, q=q,
        n_m=n_m_v, dt=dt, max_bytes=max_batch_bytes, kind=kind, wg=wg, evts=evts,
        allocator=allocator, red_in=n_fq,
        sw_s=_o_sc("box_dmk_csr_sog_axis_schedule"),
        rd_s=_o_sc("box_dmk_csr_sog_reduce_schedule"),
        step_kw=lambda ax, m0, m1, f: {
            "mats_1d": (m_a if m_ax is None else m_ax[ax])[m0:m1],
            "pair_mat_id": pm_ax[ax],
            "checking_once": ("pair_mat_id", "pair_sbox") if f else ("pair_mat_id",),
            **({"pair_sbox": sb_a} if f else {})},
        red_kw=lambda cur, mc, m0, m1: {
            "checking_once": ("pair_ids", "pair_lev"), "n_m": mc,
            "pair_vals": cur.reshape(mc, n_p, n_fq), "lev_weights": lw_a[m0:m1],
            "pair_ids": Rows(pids, offsets=st_a),
            "pair_lev": Rows(pl_a, offsets=st_a), "x_out": out_a.reshape(n_l, n_fq),
            "accumulate": bool(accumulate) or (m0 > 0)})
def box_dmk_csr_sog(*a: Any, **kw: Any) -> tuple[_ClA, _ClE]:
    """Evaluate adaptive 2:1 CSR Box-DMK Sum-of-Gaussians completely on device."""
    return _box_dmk_csr_sog_impl(*a, is_batch=False, **kw)
def box_dmk_csr_sog_batch(*a: Any, **kw: Any) -> tuple[_ClA, _ClE]:
    """Evaluate batched multi-RHS adaptive 2:1 CSR Box-DMK SOG on device."""
    return _box_dmk_csr_sog_impl(*a, is_batch=True, **kw)
def _box_dmk_apply_laplacian_tail_impl(
    queue: _ClQ, f_leaf_dev: Any, d2_dev: Any, inv_h2_dev: Any,
    tail_gammas_dev: Sequence[Any], u_leaf_dev: _ClA, *, is_batch: bool = False,
    transform: str = "auto", wait_for: Sequence[_ClE] | None = None,
    allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    _, cla = _require_pyopencl()
    f_a, d2_a, ih2_a = _ln._ens(queue, wait_for, f_leaf_dev, d2_dev, inv_h2_dev)
    gammas = _ln._ens(queue, wait_for, *tail_gammas_dev)
    dim, n_l, n_r, _, q, n_q_v, dt = _ln._validate_leaf_core(f_a, is_batch=is_batch)
    if d2_a.shape != (q, q) or ih2_a.shape != (n_l,):
        raise ValueError("d2_dev or inv_h2_dev shape mismatch")
    if (not isinstance(u_leaf_dev, cla.Array) or not u_leaf_dev.flags.c_contiguous
            or u_leaf_dev.shape != f_a.shape or np.dtype(u_leaf_dev.dtype) != dt):
        raise ValueError("u_leaf_dev must match f_leaf_dev as C-contiguous Array")
    evts = _ev(wait_for, f_a, d2_a, ih2_a, u_leaf_dev, *gammas)
    if n_l == 0 or (is_batch and n_r == 0) or not gammas:
        return _ln._finish_empty_out(queue, u_leaf_dev, evts, fill_zero=False)
    kind, wg = _rk(queue, transform)
    sfx = "_batch" if is_batch else ""
    sh1 = (n_l, n_r, n_q_v) if is_batch else (n_l, n_q_v)
    evt = _laplacian_tail_driver(
        f_a, d2_a, ih2_a, gammas, u_leaf_dev,
        lambda _t: cla.empty(queue, f_a.shape, dtype=dt, allocator=allocator),
        lambda: _ln._launch_2d(
            _o_sc(f"box_dmk_scaled_add{sfx}_schedule"), queue, kind, wg, n_q_v, n_l,
            wait_for=evts, x_in=f_a.reshape(*sh1), gamma0=gammas[0],
            u_out=u_leaf_dev.reshape(*sh1), **({} if is_batch else {"n_q": n_q_v})),
        lambda add_s, p, **kw: _ln._launch_2d(
            lambda k_, iw, ow: _o_sc(f"box_dmk_laplacian{sfx}_schedule")(
                dim, k_, iw, add_self=add_s, outer_wg_size=ow),
            queue, kind, wg, q, n_l, wait_for=evts if p is None else [p], **kw))
    assert evt is not None
    return _ln._att(u_leaf_dev, evt)
def box_dmk_apply_laplacian_tail(*a: Any, **kw: Any) -> tuple[_ClA, _ClE]:
    """Accumulate heat-semigroup tail ``sum_{n=0}^{N} gamma_n * Delta^n f``."""
    return _box_dmk_apply_laplacian_tail_impl(*a, is_batch=False, **kw)
def box_dmk_apply_laplacian_tail_batch(*a: Any, **kw: Any) -> tuple[_ClA, _ClE]:
    """Accumulate batched multi-RHS heat-semigroup tail on ``(n_l, n_rhs, *q)``."""
    return _box_dmk_apply_laplacian_tail_impl(*a, is_batch=True, **kw)
