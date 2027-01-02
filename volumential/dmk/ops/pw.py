# SPDX-License-Identifier: MIT
"""Plane-wave colleague translation, validation, and tree-utility launchers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows, Schedule

from volumential._runtime import device as _dev
from volumential._runtime.tensor_ops import _launch_with_wg_fallback
from volumential.dmk.ops import schedules as _sc
from volumential.dmk.ops._common import (
    _ops_attr,
    _require_pyopencl,
    split_neighbor_sentinels,
)


if TYPE_CHECKING:
    from pyopencl import CommandQueue as _ClQ, Event as _ClE
    from pyopencl.array import Array as _ClA

_ev, _rk, _ec = (
    _dev.collect_events, _dev.resolve_transform_kind, _dev.ensure_contiguous_device
)
def _o_sc(name: str) -> Any:
    return _ops_attr(name, getattr(_sc, name))
def _ens(q: _ClQ, wf: Sequence[_ClE] | None, *xs: Any) -> list[_ClA]:
    return [_ec(q, x, wait_for=wf) for x in xs]
def _att(out: _ClA, evt: _ClE) -> tuple[_ClA, _ClE]:
    _dev.attach_event(out, evt)
    return out, evt
def _validate_leaf_core(
    f_arr: _ClA, *, is_batch: bool
) -> tuple[int, int, int, tuple[int, ...], int, int, np.dtype]:
    lo = 4 if is_batch else 3
    if f_arr.ndim not in (lo, lo + 1):
        raise ValueError(f"f_leaf_dev shape {f_arr.shape} invalid for 2D/3D")
    dim = f_arr.ndim - (2 if is_batch else 1)
    n_l, n_r = int(f_arr.shape[0]), (int(f_arr.shape[1]) if is_batch else 1)
    q_sh = tuple(int(s) for s in f_arr.shape[(2 if is_batch else 1) :])
    if len(set(q_sh)) != 1 or q_sh[0] < 1:
        raise ValueError(f"f_leaf_dev must have cubic q_shape >= 1, got {q_sh}")
    q = q_sh[0]
    return dim, n_l, n_r, q_sh, q, q**dim, np.dtype(f_arr.dtype)
def _validate_leaf_cube(f_arr: _ClA) -> Any:
    d, nl, _, qs, q, nq, dt = _validate_leaf_core(f_arr, is_batch=False)
    return d, nl, qs, q, nq, dt
def _validate_leaf_cube_batch(f_arr: _ClA) -> Any:
    return _validate_leaf_core(f_arr, is_batch=True)
def _validate_pw_src_sym_core(
    q: _ClQ, src: Any, sym: Any, wf: Sequence[_ClE] | None, *, is_batch: bool
) -> tuple[_ClA, _ClA, int, int, int, int, tuple[int, ...], int]:
    sa, sy = _ens(q, wf, src, sym)
    lo = 5 if is_batch else 4
    if sa.ndim not in (lo, lo + 1):
        raise ValueError(f"src_pw_dev shape {sa.shape} invalid (batch={is_batch})")
    dim = sa.ndim - (3 if is_batch else 2)
    nr = int(sa.shape[1]) if is_batch else 1
    ni = int(sa.shape[2 if is_batch else 1])
    sh = tuple(int(s) for s in sa.shape[(3 if is_batch else 2) :])
    if (sy.ndim != dim + 2 or int(sy.shape[1]) != ni
            or tuple(int(s) for s in sy.shape[2:]) != sh):
        raise ValueError(f"symbol_dev {sy.shape} != (n_out, {ni}, *{sh})")
    return sa, sy, dim, nr, ni, int(sy.shape[0]), sh, int(math.prod(sh))
def _validate_pw_src_sym_batch(q: _ClQ, s: Any, sym: Any, wf: Any) -> Any:
    return _validate_pw_src_sym_core(q, s, sym, wf, is_batch=True)
def _validate_pw_src_sym(q: _ClQ, s: Any, sym: Any, wf: Any) -> Any:
    sa, sy, d, _, ni, no, sh, nk = _validate_pw_src_sym_core(
        q, s, sym, wf, is_batch=False)
    return sa, sy, d, ni, no, sh, nk
def _resolve_out_buffer(
    q: _ClQ, out_dev: _ClA | None, sh: tuple[int, ...], dt: np.dtype | None, *,
    accumulate: bool, allocator: Any | None, name: str, check_dtype: bool = False,
    alias_arrays: Sequence[Any] = (), allocate_now: bool = True,
) -> _ClA | None:
    _, cla = _require_pyopencl()
    if out_dev is not None:
        if not isinstance(out_dev, cla.Array):
            raise TypeError(f"{name} must be a pyopencl.array.Array")
        if not out_dev.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")
        bad_dt = check_dtype and dt is not None and np.dtype(out_dev.dtype) != dt
        if out_dev.shape != sh or bad_dt:
            raise ValueError(
                f"{name} ({out_dev.shape}, {out_dev.dtype}) != ({sh}, {dt})")
        if any(isinstance(a, cla.Array) and _dev.arrays_overlap(out_dev, a)
               for a in alias_arrays):
            raise ValueError(f"{name} must not overlap input or auxiliary buffers")
        return out_dev
    if accumulate:
        raise ValueError(f"accumulate=True requires {name} to be provided")
    if not allocate_now:
        return None
    assert dt is not None
    return cla.empty(q, sh, dtype=dt, allocator=allocator)
def _finish_empty_out(
    q: _ClQ, out_arr: _ClA, evts: list[_ClE], *, fill_zero: bool
) -> tuple[_ClA, _ClE]:
    cl, _ = _require_pyopencl()
    if fill_zero:
        out_arr.fill(0, queue=q, wait_for=evts or None)
        evts = _ev(None, out_arr)
    return _att(out_arr, cl.enqueue_marker(q, wait_for=evts or None))
def _launch_2d(
    sfn: Callable[..., Schedule], q: _ClQ, kind: str, wg: int, inn: int, outn: int,
    *, wait_for: Sequence[_ClE] | None, **kw: Any,
) -> _ClE:
    w2 = _dev.choose_gpu_2d_wg(q, wg, inn, outn) if kind == "gpu" else (1, 1)
    return _launch_with_wg_fallback(
        sfn, q, kind, w2, (1, 1), wait_for=wait_for, **kw)
def _prepare_directional_neighbors(
    q: _ClQ, nbr_seq: Sequence[Any], has_seq: Sequence[Any] | None, *, dim: int,
    n_boxes_val: int, transform_kind: str, wg_size: int,
    wait_for: Sequence[_ClE] | None, allocator: Any | None,
) -> tuple[list[_ClA], list[_ClA], list[_ClE]]:
    cl, cla = _require_pyopencl()
    if len(nbr_seq) != dim:
        raise ValueError(f"expected {dim} neighbor arrays, got {len(nbr_seq)}")
    safe_l: list[_ClA] = []
    has_l: list[_ClA] = []
    if has_seq is not None:
        if len(has_seq) != dim:
            raise ValueError(f"expected {dim} mask arrays, got {len(has_seq)}")
        for ax in range(dim):
            sa, ha = _ens(q, wait_for, nbr_seq[ax], has_seq[ax])
            if np.dtype(ha.dtype) != np.int32:
                deps = _ev(wait_for, ha)
                if deps:
                    cl.enqueue_barrier(q, wait_for=deps)
                ha = ha.with_queue(q).astype(np.int32, queue=q)
            if sa.shape != (n_boxes_val,) or ha.shape != (n_boxes_val,):
                raise ValueError(f"axis {ax} nbr/mask != ({n_boxes_val},)")
            safe_l.append(sa)
            has_l.append(ha)
        return safe_l, has_l, _ev(wait_for, *safe_l, *has_l)
    evts: list[_ClE] = []
    s_fn = _o_sc("split_optional_index_schedule")
    for ax, raw in enumerate(nbr_seq):
        if not isinstance(raw, cla.Array):
            raw_np = np.asarray(raw)
            if raw_np.shape != (n_boxes_val,):
                raise ValueError(f"axis {ax} nbr {raw_np.shape} != ({n_boxes_val},)")
            sn, hn = split_neighbor_sentinels(raw_np)
            safe_l.append(cla.to_device(q, sn, allocator=allocator))
            has_l.append(cla.to_device(q, hn, allocator=allocator))
            continue
        rd = _ec(q, raw, wait_for=wait_for)
        if rd.shape != (n_boxes_val,):
            raise ValueError(f"axis {ax} nbr {rd.shape} != ({n_boxes_val},)")
        sd = cla.empty(q, (n_boxes_val,), dtype=np.int32, allocator=allocator)
        hd = cla.empty(q, (n_boxes_val,), dtype=np.int32, allocator=allocator)
        if n_boxes_val > 0:
            ev = _launch_with_wg_fallback(
                s_fn, q, transform_kind, (wg_size,), (1,),
                wait_for=_ev(wait_for, rd), raw_idx=rd, safe_idx=sd, has_nbr=hd)
            _dev.attach_event(sd, ev)
            _dev.attach_event(hd, ev)
            evts.append(ev)
        safe_l.append(sd)
        has_l.append(hd)
    return safe_l, has_l, _ev(evts, *safe_l, *has_l)
def _prepare_pair_shift_ids(
    q: _ClQ, sids_in: Any, *, dim: int, n_pairs_val: int,
    wait_for: Sequence[_ClE] | None,
) -> tuple[list[_ClA], list[_ClE]]:
    cl, cla = _require_pyopencl()
    if isinstance(sids_in, (cla.Array, np.ndarray)):
        sh = sids_in.shape
        if sids_in.ndim != 2 or int(sh[1]) != dim or int(sh[0]) != n_pairs_val:
            raise ValueError(f"pair_shift_ids {sh} != ({n_pairs_val}, {dim})")
        if isinstance(sids_in, cla.Array):
            if n_pairs_val == 0:
                return ([cla.empty(q, (0,), dtype=np.int32) for _ in range(dim)],
                        _ev(wait_for, sids_in))
            deps = _ev(wait_for, sids_in)
            if deps:
                cl.wait_for_events(deps)
            s_h = np.asarray(sids_in.get(queue=q), dtype=np.int32)
        else:
            s_h = np.asarray(sids_in, dtype=np.int32)
        sids = [cla.to_device(q, np.ascontiguousarray(s_h[:, ax], dtype=np.int32))
                for ax in range(dim)]
        return sids, _ev(wait_for, *sids)
    if len(sids_in) != dim:
        raise ValueError(f"expected {dim} shift-ID arrays")
    sids = _ens(q, wait_for, *sids_in)
    for ax, ad in enumerate(sids):
        if ad.ndim != 1 or int(ad.shape[0]) != n_pairs_val:
            raise ValueError(f"axis {ax} shift-ID {ad.shape} != ({n_pairs_val},)")
    return sids, _ev(wait_for, *sids)
def _pw_dir_driver(
    dim: int, pw_sh: tuple[int, ...], n_in_b: int, n_out_b: int, n_r: int,
    n_in_v: int, n_out_v: int, is_batch: bool, has_slice: bool, cur: Any, sym: Any,
    sh_m: Sequence[Any], sh_p: Sequence[Any], nb_m: Sequence[Any], hm: Sequence[Any],
    nb_p: Sequence[Any], hp: Sequence[Any], self0: Any, out: Any,
    alloc_mid: Any, run_shift: Any, run_sym: Any,
) -> Any:
    mid_sh = ((n_out_b, n_r, n_in_v, *pw_sh) if is_batch
              else (n_out_b, n_in_v, *pw_sh))
    st = None
    for ax in range(dim - 1):
        n_o = int(math.prod(pw_sh[:ax])) if ax > 0 else 1
        n_ax, n_i = pw_sh[ax], int(math.prod(pw_sh[ax + 1 :]))
        n_co = (n_r if is_batch else 1) * n_in_v * n_o
        use_sl, nxt = (ax == 0 and has_slice), alloc_mid(ax, mid_sh)
        st = run_shift(
            use_sl, cur, n_i, st,
            pw_in=cur.reshape(n_in_b if use_sl else n_out_b, n_co, n_ax, n_i),
            pw_out=nxt.reshape(n_out_b, n_co, n_ax, n_i),
            shift_minus=sh_m[ax], shift_plus=sh_p[ax], nbr_minus=nb_m[ax],
            has_minus=hm[ax], nbr_plus=nb_p[ax], has_plus=hp[ax],
            **({"nbr_self": self0} if use_sl else {}),
        )
        cur = nxt
    lax, n_ol, n_al = dim - 1, int(math.prod(pw_sh[:-1])), pw_sh[dim - 1]
    pi = (n_out_b, n_r, n_in_v) if is_batch else (n_out_b, n_in_v)
    po = (n_out_b, n_r, n_out_v) if is_batch else (n_out_b, n_out_v)
    return run_sym(
        cur, n_al, st, pw_in=cur.reshape(*pi, n_ol, n_al),
        symbol=sym.reshape(n_out_v, n_in_v, n_ol, n_al),
        pw_out=out.reshape(*po, n_ol, n_al), shift_minus=sh_m[lax],
        shift_plus=sh_p[lax], nbr_minus=nb_m[lax], has_minus=hm[lax],
        nbr_plus=nb_p[lax], has_plus=hp[lax],
    )
def _pw_colleague_impl(
    queue: _ClQ, src_pw_dev: Any, symbol_dev: Any, shifts_1d_dev: Any,
    csr_starts_dev: Any, pair_sbox_dev: Any, pair_shift_ids_dev: Any,
    out_pw_dev: _ClA | None = None, *, is_batch: bool = False,
    accumulate: bool = False, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    _, cla = _require_pyopencl()
    src_a, sym_a, dim, n_r, _, n_out_v, pw_sh, n_k = _validate_pw_src_sym_core(
        queue, src_pw_dev, symbol_dev, wait_for, is_batch=is_batch)
    st_a, sb_a = _ens(queue, wait_for, csr_starts_dev, pair_sbox_dev)
    if st_a.ndim != 1 or st_a.size < 1:
        raise ValueError(f"csr_starts_dev must be 1D len >= 1, got {st_a.shape}")
    n_tgt_b = int(st_a.size) - 1
    if isinstance(shifts_1d_dev, (cla.Array, np.ndarray)):
        sh_st = _ec(queue, shifts_1d_dev, wait_for=wait_for)
        if sh_st.ndim != 3 or int(sh_st.shape[0]) != dim:
            raise ValueError(f"stacked shifts_1d_dev invalid: {sh_st.shape}")
        sh_l = [sh_st[a] for a in range(dim)]
    else:
        sh_l = _ens(queue, wait_for, *shifts_1d_dev)
        if len(sh_l) != dim:
            raise ValueError(f"expected {dim} shift tables, got {len(sh_l)}")
    sh_dt = np.dtype(sh_l[0].dtype)
    for ax, sh in enumerate(sh_l):
        if (sh.ndim != 2 or int(sh.shape[1]) != pw_sh[ax]
                or np.dtype(sh.dtype) != sh_dt):
            raise ValueError(f"axis {ax} shift invalid: {sh.shape}, {sh.dtype}")
    n_p = int(sb_a.size)
    sids, sid_ev = _prepare_pair_shift_ids(
        queue, pair_shift_ids_dev, dim=dim, n_pairs_val=n_p, wait_for=wait_for)
    out_sh = ((n_tgt_b, n_r, n_out_v, *pw_sh) if is_batch
              else (n_tgt_b, n_out_v, *pw_sh))
    out_a = _resolve_out_buffer(
        queue, out_pw_dev, out_sh, np.result_type(src_a.dtype, sym_a.dtype, sh_dt),
        accumulate=accumulate, allocator=allocator, name="out_pw_dev")
    assert out_a is not None
    evts = _ev(sid_ev, src_a, sym_a, st_a, sb_a, out_a, *sh_l, *sids)
    if n_tgt_b == 0 or (is_batch and n_r == 0) or n_k == 0 or n_out_v == 0:
        return _finish_empty_out(queue, out_a, evts, fill_zero=False)
    if n_p == 0:
        return _finish_empty_out(queue, out_a, evts, fill_zero=not accumulate)
    kind, wg = _rk(queue, transform)
    sn = ("pw_colleague_translate_batch_schedule" if is_batch
          else "pw_colleague_translate_schedule")
    return _att(out_a, _launch_2d(
        lambda k_, iw, ow: _o_sc(sn)(dim, k_, iw, ow),
        queue, kind, wg, pw_sh[-1], n_tgt_b, wait_for=evts,
        checking_once=("pair_sbox", *(f"pair_sid{a}" for a in range(dim))),
        src_pw=src_a, symbol=sym_a, pair_sbox=Rows(sb_a, offsets=st_a), out_pw=out_a,
        accumulate=bool(accumulate), **{f"shift{a}": sh_l[a] for a in range(dim)},
        **{f"pair_sid{a}": Rows(sids[a], offsets=st_a) for a in range(dim)}))
def _pw_directional_impl(
    queue: _ClQ, src_pw_dev: Any, symbol_dev: Any, shifts_minus_dev: Sequence[Any],
    shifts_plus_dev: Sequence[Any], nbr_minus_dev: Sequence[Any],
    nbr_plus_dev: Sequence[Any], *, is_batch: bool = False,
    has_minus_dev: Sequence[Any] | None = None,
    has_plus_dev: Sequence[Any] | None = None,
    inner_slice: tuple[int, int] | None = None, nbr_self_0_dev: Any | None = None,
    out_pw_dev: _ClA | None = None, accumulate: bool = False,
    transform: str = "auto", wait_for: Sequence[_ClE] | None = None,
    allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    _, cla = _require_pyopencl()
    src_a, sym_a, dim, n_r, n_in_v, n_out_v, pw_sh, n_k = _validate_pw_src_sym_core(
        queue, src_pw_dev, symbol_dev, wait_for, is_batch=is_batch)
    n_in_b = int(src_a.shape[0])
    if n_in_v < 1 or n_out_v < 1:
        raise ValueError(f"channel counts must be > 0, got {n_in_v}, {n_out_v}")
    if inner_slice is not None:
        in_off, n_out_b = int(inner_slice[0]), int(inner_slice[1])
        if in_off < 0 or n_out_b < 0 or in_off + n_out_b > n_in_b:
            raise ValueError(f"inner_slice={inner_slice!r} invalid for {n_in_b}")
    else:
        in_off, n_out_b = 0, n_in_b
    sh_m = _ens(queue, wait_for, *shifts_minus_dev)
    sh_p = _ens(queue, wait_for, *shifts_plus_dev)
    if len(sh_m) != dim or len(sh_p) != dim:
        raise ValueError(f"expected {dim} shift arrays")
    sh_dt = np.dtype(sh_m[0].dtype)
    for ax in range(dim):
        if (sh_m[ax].shape != (pw_sh[ax],) or sh_p[ax].shape != (pw_sh[ax],)
                or np.dtype(sh_m[ax].dtype) != sh_dt
                or np.dtype(sh_p[ax].dtype) != sh_dt):
            raise ValueError(f"axis {ax} shift arrays invalid")
    kind, wg = _rk(queue, transform)
    def _prep_nb(ns: Sequence[Any], hs: Sequence[Any] | None) -> Any:
        return _prepare_directional_neighbors(
            queue, ns, hs, dim=dim, n_boxes_val=n_out_b, transform_kind=kind,
            wg_size=wg, wait_for=wait_for, allocator=allocator)
    nb_m, hm, ev_m = _prep_nb(nbr_minus_dev, has_minus_dev)
    nb_p, hp, ev_p = _prep_nb(nbr_plus_dev, has_plus_dev)
    nbr_self_0: _ClA | None = None
    if inner_slice is not None:
        s0 = (_ec(queue, nbr_self_0_dev, wait_for=wait_for)
              if nbr_self_0_dev is not None else cla.to_device(
                  queue, np.arange(in_off, in_off + n_out_b, dtype=np.int32),
                  allocator=allocator))
        if s0.shape != (n_out_b,):
            raise ValueError(f"nbr_self_0_dev shape {s0.shape} != ({n_out_b},)")
        nbr_self_0 = s0
    out_sh = ((n_out_b, n_r, n_out_v, *pw_sh) if is_batch
              else (n_out_b, n_out_v, *pw_sh))
    out_dt = np.result_type(src_a.dtype, sym_a.dtype, sh_dt)
    out_a = _resolve_out_buffer(
        queue, out_pw_dev, out_sh, out_dt, accumulate=accumulate,
        allocator=allocator, name="out_pw_dev", allocate_now=False, alias_arrays=(
            sym_a, *sh_m, *sh_p, *nb_m, *nb_p, *hm, *hp,
            *nbr_minus_dev, *nbr_plus_dev))
    evts = _ev([*ev_m, *ev_p], src_a, sym_a, out_a, nbr_self_0,
               *sh_m, *sh_p, *nb_m, *nb_p, *hm, *hp)
    if out_a is None:
        out_a = cla.empty(queue, out_sh, dtype=out_dt, allocator=allocator)
    if n_out_b == 0 or (is_batch and n_r == 0) or n_k == 0:
        return _finish_empty_out(queue, out_a, evts, fill_zero=False)
    mid_dt = np.result_type(src_a.dtype, sh_dt)
    sym_s = _o_sc("pw_axis_shift_symbol_batch_schedule" if is_batch
                  else "pw_axis_shift_symbol_schedule")
    def _shift(use_sl: bool, _cur: Any, n_i: int, prev: Any, **kw: Any) -> _ClE:
        s_fn = _o_sc("pw_axis_shift_slice_schedule" if use_sl
                     else "pw_axis_shift_schedule")
        chk = (("nbr_self", "nbr_minus", "nbr_plus") if use_sl
               else ("nbr_minus", "nbr_plus"))
        return _launch_2d(
            s_fn, queue, kind, wg, n_i, n_out_b,
            wait_for=evts if prev is None else [prev], checking_once=chk, **kw)
    def _sym(_cur: Any, n_al: int, prev: Any, **kw: Any) -> _ClE:
        return _launch_2d(
            sym_s, queue, kind, wg, n_al, n_out_b,
            wait_for=evts if prev is None else [prev],
            checking_once=("nbr_minus", "nbr_plus"),
            accumulate=bool(accumulate), **kw)
    return _att(out_a, _pw_dir_driver(
        dim, pw_sh, n_in_b, n_out_b, n_r, n_in_v, n_out_v, is_batch,
        inner_slice is not None, src_a, sym_a, sh_m, sh_p, nb_m, hm, nb_p, hp,
        nbr_self_0, out_a,
        lambda _ax, sh: cla.empty(queue, sh, dtype=mid_dt, allocator=allocator),
        _shift, _sym,
    ))

def pw_colleague_translate(*a: Any, **kw: Any) -> tuple[_ClA, _ClE]:
    """Evaluate diagonal colleague plane-wave translation on device."""
    return _pw_colleague_impl(*a, is_batch=False, **kw)
def pw_colleague_translate_batch(*a: Any, **kw: Any) -> tuple[_ClA, _ClE]:
    """Evaluate batched multi-RHS CSR colleague plane-wave translation on device."""
    return _pw_colleague_impl(*a, is_batch=True, **kw)
def pw_directional_colleague_translate(*a: Any, **kw: Any) -> tuple[_ClA, _ClE]:
    """Factored 1D directional plane-wave colleague translation on a grid."""
    return _pw_directional_impl(*a, is_batch=False, **kw)
def pw_directional_colleague_translate_batch(
    *a: Any, **kw: Any
) -> tuple[_ClA, _ClE]:
    """Batched multi-RHS factored 1D directional plane-wave colleague translation."""
    return _pw_directional_impl(*a, is_batch=True, **kw)

def _run_util(
    q: _ClQ, out_arr: _ClA, tf: str, evts: list[_ClE], s_name: str,
    dim2: tuple[int, int] | None, **kw: Any,
) -> tuple[_ClA, _ClE]:
    kd, wg = _rk(q, tf)
    sfn = _o_sc(s_name)
    evt = (_launch_2d(sfn, q, kd, wg, dim2[0], dim2[1], wait_for=evts, **kw)
           if dim2 is not None else _launch_with_wg_fallback(
               sfn, q, kd, (wg,), (1,), wait_for=evts, **kw))
    return _att(out_arr, evt)
def dmk_verify_uniform_leaf_axis(
    queue: _ClQ, src_ax_2d_dev: _ClA, leaf_block_dev: _ClA, perm0_dev: _ClA,
    leaf_center_ax_dev: _ClA, leaf_inv_half_ext_dev: _ClA, ref_nodes_ax_dev: _ClA, *,
    tol: float = 1e-6, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None,
) -> tuple[_ClA, _ClE]:
    """Verify on device that leaf *ax* coordinates match *perm0* within *tol*."""
    _, cla = _require_pyopencl()
    bad_d = cla.empty(queue, (int(leaf_block_dev.size),), dtype=np.int32)
    return _run_util(
        queue, bad_d, transform,
        _ev(wait_for, src_ax_2d_dev, leaf_block_dev, perm0_dev, leaf_center_ax_dev,
            leaf_inv_half_ext_dev, ref_nodes_ax_dev, bad_d),
        "dmk_verify_uniform_leaf_axis_schedule", None,
        checking_once=("leaf_block", "perm0"), n_q=int(perm0_dev.size),
        src_ax_2d=src_ax_2d_dev, leaf_block=leaf_block_dev, perm0=perm0_dev,
        leaf_center_ax=leaf_center_ax_dev, leaf_inv_half_ext=leaf_inv_half_ext_dev,
        ref_nodes_ax=ref_nodes_ax_dev, bad_counts=bad_d, tol2=np.float64(tol * tol))
def dmk_fill_uniform_leaf_gather(
    queue: _ClQ, leaf_starts_dev: _ClA, perm0_dev: _ClA, *,
    idx_dtype: np.dtype | type = np.int32, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Fill ``(n_leaves, n_q)`` gather indices ``leaf_starts[b] + perm0[k]``."""
    _, cla = _require_pyopencl()
    n_l, n_q = int(leaf_starts_dev.size), int(perm0_dev.size)
    out = cla.empty(queue, (n_l, n_q), dtype=np.dtype(idx_dtype),
                    allocator=allocator)
    return _run_util(
        queue, out, transform, _ev(wait_for, leaf_starts_dev, perm0_dev, out),
        "dmk_fill_uniform_leaf_gather_schedule", (n_q, n_l),
        n_q=n_q, leaf_starts=leaf_starts_dev, perm0=perm0_dev, gather_idx=out)
def dmk_fill_contiguous_leaf_weights(
    queue: _ClQ, dfs_leaf_scales_dev: _ClA, w_raw_order_dev: _ClA, *,
    transform: str = "auto", wait_for: Sequence[_ClE] | None = None,
    allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Fill contiguous 1D tree-order leaf quadrature weights directly on device."""
    _, cla = _require_pyopencl()
    n_l, n_q = int(dfs_leaf_scales_dev.size), int(w_raw_order_dev.size)
    out = cla.empty(queue, (n_l * n_q,), dtype=np.dtype(dfs_leaf_scales_dev.dtype),
                    allocator=allocator)
    return _run_util(
        queue, out, transform, _ev(wait_for, dfs_leaf_scales_dev,
                                   w_raw_order_dev, out),
        "dmk_fill_contiguous_leaf_weights_schedule", (n_q, n_l),
        n_q=n_q, dfs_leaf_scales=dfs_leaf_scales_dev, w_raw_order=w_raw_order_dev,
        out_weights_2d=out.reshape(n_l, n_q))
def dmk_permute_channels(
    queue: _ClQ, src_dev: _ClA, perm_dev: _ClA, *, out_dev: _ClA | None = None,
    transform: str = "auto", wait_for: Sequence[_ClE] | None = None,
    allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Permute ``(n_ch, n_pts)`` along axis 1 on device in one launch."""
    _, cla = _require_pyopencl()
    sa, pa = _ens(queue, wait_for, src_dev, perm_dev)
    if sa.ndim != 2 or pa.ndim != 1 or int(sa.shape[1]) != int(pa.shape[0]):
        raise ValueError(f"src {sa.shape} incompatible with perm {pa.shape}")
    out = out_dev if out_dev is not None else cla.empty(
        queue, sa.shape, dtype=sa.dtype, allocator=allocator)
    evts = _ev(wait_for, sa, pa, out)
    if sa.size == 0:
        return _finish_empty_out(queue, out, evts, fill_zero=False)
    return _run_util(
        queue, out, transform, evts, "dmk_permute_channels_schedule", None,
        checking_once=("perm",), src=sa, perm=pa, out=out)
