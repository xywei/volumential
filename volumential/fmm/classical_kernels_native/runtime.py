# SPDX-License-Identifier: MIT
"""Private AOT cache, SIMD tile plans, and Loopty P2P dispatchers."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from volumential._runtime.native_compile import private_native_cache_dir
from volumential.fmm._adaptive_fmm_kernels._tables import pascal_binom_table
from volumential.fmm.adaptive_native_fmm import (
    AdaptiveTree,
    _schmidt_mode_parities,
    adaptive_native_c_available,
)


_P2P_W: int = 4
_EMPTY_F64: np.ndarray = np.zeros(1, dtype=np.float64)
_EMPTY_I32: np.ndarray = np.zeros(1, dtype=np.int32)
_EMPTY_I64: np.ndarray = np.zeros(1, dtype=np.int64)
_CLASSICAL_AOT_HOLDER: list[Any] = [None]
_CLASSICAL_AOT_LOCK = threading.Lock()


def _classical_cache_dir() -> Path:
    """Return private ``0o700`` disk cache dir for classical AOT library."""
    return private_native_cache_dir(
        "classical_kernels_native", prefer_home_cache=True
    )


def classical_kernels_c_available() -> bool:
    """Return ``True`` when the Loopty Native-C backend is available."""
    return adaptive_native_c_available()


def _get_classical_aot_lib() -> Any:
    """Lazily build/load the SHA-256 verified Loopty AOT classical library."""
    if _CLASSICAL_AOT_HOLDER[0] is None:
        with _CLASSICAL_AOT_LOCK:
            if _CLASSICAL_AOT_HOLDER[0] is None:
                from volumential.fmm._classical_kernels import (
                    load_classical_aot_library,
                )

                _CLASSICAL_AOT_HOLDER[0] = load_classical_aot_library(
                    _classical_cache_dir(), auto_build=True, verify_sha256=True
                )
    return _CLASSICAL_AOT_HOLDER[0]


def _get_classical_native_kernel(kind: str, **kwargs: Any) -> Any:
    """Lazily fetch a compiled Loopty Native-C kernel."""
    from volumential.fmm._classical_kernels import native_c_classical_kernel

    return native_c_classical_kernel(kind, "<f8", **kwargs)


def _as_c(arr: np.ndarray | None, dt: Any, empty: np.ndarray) -> np.ndarray:
    """Return C-contiguous array of dtype *dt* or dummy *empty*."""
    return empty if (arr is None or arr.size == 0) else np.ascontiguousarray(arr, dt)


def _f64(arr: np.ndarray | None) -> np.ndarray:
    """Return C-contiguous ``float64`` array (or 1-element dummy)."""
    return _as_c(arr, np.float64, _EMPTY_F64)


def _f64_1d(arr: np.ndarray | None) -> np.ndarray:
    """Return 1D C-contiguous ``float64`` view (or 1-element dummy)."""
    return _f64(arr).ravel()


def _i64(arr: np.ndarray | None) -> np.ndarray:
    """Return C-contiguous ``int64`` array (or 1-element dummy)."""
    return _as_c(arr, np.int64, _EMPTY_I64)


def _split_csr_pairs(
    boxes: Any, box_offs: np.ndarray, box_src: np.ndarray, *, is_small: Any = None
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Partition box-indexed CSR pairs into ``(small, large)`` CSR tuples."""
    s_tb, s_of, s_sr, l_tb, l_of, l_sr = [], [0], [], [], [0], []
    for b_raw in boxes:
        bi = int(b_raw)
        sb_s, sb_l = [], []
        for ki in range(int(box_offs[bi]), int(box_offs[bi + 1])):
            sb = int(box_src[ki])
            (sb_s if (is_small is not None and is_small(bi, sb)) else sb_l).append(
                sb
            )
        for lst, tb_l, sr_l, of_l in (
            (sb_s, s_tb, s_sr, s_of), (sb_l, l_tb, l_sr, l_of),
        ):
            if lst:
                tb_l.append(bi)
                sr_l.extend(lst)
                of_l.append(len(sr_l))
    return (
        tuple(np.asarray(x, np.int64) for x in (s_tb, s_of, s_sr)),  # type: ignore[return-value]
        tuple(np.asarray(x, np.int64) for x in (l_tb, l_of, l_sr)),  # type: ignore[return-value]
    )


def _pack_direct_buf(
    nd: int, n_in: int, n_src: int, entries: list[tuple[int, np.ndarray]]
) -> np.ndarray:
    """Pack ``(slot, (nd, n_src))`` entries into ``(nd, n_in, n_src)``."""
    buf = np.zeros((nd, n_in, n_src))
    for slot, arr in entries:
        buf[:, slot, :] = arr
    return buf


def _run_direct_tile_core(
    aot_fn: Any, dim: int, src_arr: np.ndarray, tgt_arr: np.ndarray, nd: int,
    n_in: int, n_out: int, entry_groups: tuple[list[tuple[int, np.ndarray]], ...],
    extra_args: tuple[Any, ...],
) -> tuple[np.ndarray, ...]:
    """Run a real or complex ``W = 4`` direct AOT kernel."""
    n_src, n_tgt, n_g = int(src_arr.shape[1]), int(tgt_arr.shape[1]), len(
        entry_groups
    )
    if n_src == 0 or n_tgt == 0:
        return tuple(np.zeros((nd, n_out, n_tgt)) for _ in range(n_g))
    n_tt = (n_tgt + _P2P_W - 1) // _P2P_W
    w_tot = n_tt * _P2P_W
    t_pads = []
    for ax in range(dim):
        buf = np.zeros(w_tot)
        buf[:n_tgt] = tgt_arr[ax]
        if w_tot > n_tgt:
            buf[n_tgt:] = tgt_arr[ax, n_tgt - 1]
        t_pads.append(buf.reshape(n_tt, _P2P_W))
    outs = tuple(np.zeros((nd, n_out, n_tt, _P2P_W)) for _ in range(n_g))
    aot_fn(
        *t_pads, *(_f64(src_arr[a]) for a in range(dim)),
        *(_pack_direct_buf(nd, n_in, n_src, e) for e in entry_groups),
        *extra_args, *outs,
    )
    return tuple(o.reshape(nd, n_out, w_tot)[:, :, :n_tgt] for o in outs)


def _run_direct_real_tile(
    aot_fn: Any, dim: int, src_arr: np.ndarray, tgt_arr: np.ndarray,
    nd: int, n_in: int, n_out: int, entries: list[tuple[int, np.ndarray]],
    *extra_args: Any,
) -> np.ndarray:
    """Run a real ``W = 4`` direct AOT kernel and return ``(nd, n_out, n_tgt)``."""
    return _run_direct_tile_core(
        aot_fn, dim, src_arr, tgt_arr, nd, n_in, n_out, (entries,), extra_args
    )[0]


def _run_direct_cplx_tile(
    aot_fn: Any, dim: int, src_arr: np.ndarray, tgt_arr: np.ndarray,
    nd: int, n_in: int, n_out: int, er: list[tuple[int, np.ndarray]],
    ei: list[tuple[int, np.ndarray]], *extra_args: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a complex ``W = 4`` direct AOT kernel and return ``(fr, fi)``."""
    r, i = _run_direct_tile_core(
        aot_fn, dim, src_arr, tgt_arr, nd, n_in, n_out, (er, ei), extra_args
    )
    return r, i


@dataclass(frozen=True)
class _List1TilePlan:
    """Cached ``W = 4`` SIMD tile plan for ragged Loopty P2P kernels."""

    n_tt: int
    n_st: int
    tx: np.ndarray
    ty: np.ndarray
    tz: np.ndarray | None
    sx: np.ndarray
    sy: np.ndarray
    sz: np.ndarray | None
    tgt_lane_of_pt: np.ndarray
    src_lane_of_pt: np.ndarray
    nbr_tiles_rows: Any
    has_pairs: bool
    is_all_to_all: bool = False
    tgt_pt_idx: np.ndarray | None = None
    src_pt_idx: np.ndarray | None = None
    bound_cache: dict[Any, Any] = field(default_factory=dict)


def _pack_box_coords(
    soa: np.ndarray, dim: int, n_tot: int, n_tiles: int,
    pts: list[np.ndarray], lanes: list[np.ndarray],
    pad_pts: list[np.ndarray], pad_lanes: list[np.ndarray], full: bool,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray | None]:
    """Pack points into ``W = 4`` tiles, padding trailing lanes with box head."""
    p_idx, ln, pp, pl = (
        np.concatenate(lst) if lst else np.empty(0, np.intp)
        for lst in (pts, lanes, pad_pts, pad_lanes)
    )
    ln_out = np.zeros(n_tot, np.intp) if full else ln
    if full and p_idx.size > 0:
        ln_out[p_idx] = ln
    z0, coords = np.zeros((0, _P2P_W)), []
    for ax in range(dim):
        buf = np.zeros(max(1, n_tiles) * _P2P_W)
        if p_idx.size > 0 and n_tiles > 0:
            buf[ln] = soa[ax][p_idx]
            if pp.size > 0:
                buf[pl] = soa[ax][pp]
        coords.append(
            buf[: n_tiles * _P2P_W].reshape(n_tiles, _P2P_W) if n_tiles else z0
        )
    return coords, ln_out, (None if full else p_idx)


def _append_box_lanes(
    p0: int, cnt: int, tile_base: int,
    pts: list[np.ndarray], lanes: list[np.ndarray],
    pad_pts: list[np.ndarray], pad_lanes: list[np.ndarray],
) -> int:
    """Append point & box-head padding lane maps for one box; return tile count."""
    nt, base = (cnt + _P2P_W - 1) // _P2P_W, tile_base * _P2P_W
    pts.append(np.arange(p0, p0 + cnt, dtype=np.intp))
    lanes.append(np.arange(cnt, dtype=np.intp) + base)
    rem = nt * _P2P_W - cnt
    if rem > 0:
        pad_pts.append(np.full(rem, p0, dtype=np.intp))
        pad_lanes.append(np.arange(cnt, cnt + rem, dtype=np.intp) + base)
    return nt


def _build_tile_plan_from_pairs(
    tree: AdaptiveTree, tgt_boxes: np.ndarray, pair_offs: np.ndarray,
    pair_src: np.ndarray, *, is_full_list1: bool = False,
) -> _List1TilePlan:
    """Build a ``W = 4`` SIMD tile plan for arbitrary ``(tgt, src)`` CSR pairs."""
    from loopty import Rows

    dim, n_boxes = int(tree.dim), int(tree.n_boxes)
    if tgt_boxes.size == 0 or pair_src.size == 0:
        z0, ei = np.zeros((0, _P2P_W)), np.empty(0, np.intp)
        z3 = z0 if dim == 3 else None
        return _List1TilePlan(0, 0, z0, z0, z3, z0, z0, z3, ei, ei, None, False)

    st0_a, st1_a = np.zeros(n_boxes, np.int32), np.zeros(n_boxes, np.int32)
    n_st, sp_l, sl_l, spp_l, spl_l = 0, [], [], [], []
    for b_val in (tree.leaf_boxes if is_full_list1 else np.unique(pair_src)):
        bi = int(b_val)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 > s0:
            nt = _append_box_lanes(s0, s1 - s0, n_st, sp_l, sl_l, spp_l, spl_l)
            st0_a[bi], st1_a[bi] = n_st, n_st + nt
            n_st += nt
    sc, src_ln, src_ref = _pack_box_coords(
        tree.src_soa, dim, int(tree.n_src), n_st, sp_l, sl_l, spp_l, spl_l,
        is_full_list1,
    )

    n_tt, tp_l, tl_l, tpp_l, tpl_l, nbr_c, nbr_l, l1_pairs = (
        0, [], [], [], [], [], [], 0,
    )
    for ti in range(int(tgt_boxes.size)):
        bi = int(tgt_boxes[ti])
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1 <= t0:
            continue
        idx_o = bi if is_full_list1 else ti
        sbs = [
            int(pair_src[k])
            for k in range(int(pair_offs[idx_o]), int(pair_offs[idx_o + 1]))
            if st1_a[int(pair_src[k])] > st0_a[int(pair_src[k])]
        ]
        if not sbs and not is_full_list1:
            continue
        l1_pairs += sum(
            (t1 - t0) * (int(tree.src_end[sb]) - int(tree.src_start[sb]))
            for sb in sbs
        )
        nt = _append_box_lanes(t0, t1 - t0, n_tt, tp_l, tl_l, tpp_l, tpl_l)
        n_tt += nt
        row = (
            np.concatenate([
                np.arange(int(st0_a[sb]), int(st1_a[sb]), dtype=np.int32)
                for sb in sbs
            ])
            if sbs else np.empty(0, np.int32)
        )
        nbr_c.extend([row] * nt)
        nbr_l.extend([int(row.size)] * nt)
    tc, tgt_ln, tgt_ref = _pack_box_coords(
        tree.tgt_soa, dim, int(tree.n_tgt), n_tt, tp_l, tl_l, tpp_l, tpl_l,
        is_full_list1,
    )

    nbr_offs = np.zeros(n_tt + 1, np.int64)
    if nbr_l:
        np.cumsum(nbr_l, out=nbr_offs[1:])
    nbr_tiles = np.ascontiguousarray(
        np.concatenate(nbr_c) if nbr_c else np.empty(0, np.int32), np.int32
    )
    nbr_tiles.setflags(write=False)
    nbr_offs.setflags(write=False)
    has_pairs = bool(n_tt > 0 and n_st > 0 and nbr_tiles.size > 0)
    is_a2a = bool(
        is_full_list1 and has_pairs
        and tree.list2_boxes.size == 0
        and tree.list3_boxes.size == 0
        and tree.list4_boxes.size == 0
        and l1_pairs == int(tree.n_src) * int(tree.n_tgt)
    )
    return _List1TilePlan(
        n_tt, n_st, tc[0], tc[1], tc[2] if dim == 3 else None,
        sc[0], sc[1], sc[2] if dim == 3 else None, tgt_ln, src_ln,
        Rows(nbr_tiles, offsets=nbr_offs) if has_pairs else None,
        has_pairs, is_a2a, tgt_ref, src_ref,
    )


def _get_list1_tile_plan(tree: AdaptiveTree) -> _List1TilePlan:
    """Build (and cache on *tree*) a ``W = 4`` List-1 SIMD tile plan."""
    cached = getattr(tree, "_classical_l1_tile_plan", None)
    if cached is None:
        cached = _build_tile_plan_from_pairs(
            tree, tree.leaf_boxes, tree.list1_offsets, tree.list1_boxes,
            is_full_list1=True,
        )
        with contextlib.suppress(AttributeError, TypeError):
            tree._classical_l1_tile_plan = cached  # type: ignore[attr-defined]
    return cached


def _run_list1_tile_core(
    plan: _List1TilePlan, kind: str, nd: int, n_in: int, n_out: int,
    entries_list: tuple[list[tuple[int, np.ndarray]], ...], *, is_cplx: bool,
    spec_kw: dict[str, Any], call_kw: dict[str, Any],
) -> tuple[np.ndarray, ...] | None:
    """Run one cached real or complex ragged ``W = 4`` tile P2P kernel."""
    if not plan.has_pairs:
        return None
    bkey = (
        kind, nd, is_cplx, tuple(sorted(spec_kw.items())),
        tuple(sorted(call_kw.items())),
    )
    if bkey not in plan.bound_cache:
        n_b = 2 if is_cplx else 1
        dens = tuple(np.zeros((nd, n_in, plan.n_st, _P2P_W)) for _ in range(n_b))
        outs = tuple(np.zeros((nd, n_out, plan.n_tt, _P2P_W)) for _ in range(n_b))
        kw: dict[str, Any] = {
            "tx": plan.tx, "ty": plan.ty, "sx": plan.sx, "sy": plan.sy,
            "nbr_tile": plan.nbr_tiles_rows, **call_kw,
        }
        if is_cplx:
            kw.update(den_r=dens[0], den_i=dens[1], out_r=outs[0], out_i=outs[1])
        else:
            kw.update(src_den=dens[0], out=outs[0])
        if plan.tz is not None and plan.sz is not None:
            kw["tz"], kw["sz"] = plan.tz, plan.sz
        kn = _get_classical_native_kernel(kind, parallel=plan.n_tt >= 32, **spec_kw)
        plan.bound_cache[bkey] = (dens, outs, kn.bind(**kw))
    dens, outs, bound = plan.bound_cache[bkey]
    lane, s_idx = plan.src_lane_of_pt, plan.src_pt_idx
    for buf, ents in zip(dens, entries_list, strict=True):
        buf.fill(0.0)
        flat = buf.reshape(buf.shape[0], buf.shape[1], plan.n_st * _P2P_W)
        for slot, arr in ents:
            flat[:, slot, lane] = arr if s_idx is None else arr[:, s_idx]
    for out_t in outs:
        out_t.fill(0.0)
    bound()
    w_tot = plan.n_tt * _P2P_W
    return tuple(
        o.reshape(nd, n_out, w_tot)[:, :, plan.tgt_lane_of_pt] for o in outs
    )


def _run_list1_real_tile(
    plan: _List1TilePlan, kind: str, nd: int, n_in: int, n_out: int,
    entries: list[tuple[int, np.ndarray]], *, spec_kw: dict[str, Any],
    call_kw: dict[str, Any],
) -> np.ndarray | None:
    """Run one cached real ragged ``W = 4`` tile P2P kernel."""
    res = _run_list1_tile_core(
        plan, kind, nd, n_in, n_out, (entries,), is_cplx=False,
        spec_kw=spec_kw, call_kw=call_kw,
    )
    return None if res is None else res[0]


def _run_list1_cplx_tile(
    plan: _List1TilePlan, kind: str, nd: int, n_in: int, n_out: int,
    er_list: list[tuple[int, np.ndarray]], ei_list: list[tuple[int, np.ndarray]],
    *, spec_kw: dict[str, Any], call_kw: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Run one cached complex ragged ``W = 4`` tile P2P kernel."""
    res = _run_list1_tile_core(
        plan, kind, nd, n_in, n_out, (er_list, ei_list), is_cplx=True,
        spec_kw=spec_kw, call_kw=call_kw,
    )
    return None if res is None else (res[0], res[1])


def _scatter_scalar_out(
    flat: np.ndarray, dim: int, t_idx: np.ndarray | None,
    pot: np.ndarray, grad: np.ndarray | None, hess: np.ndarray | None,
) -> None:
    """Accumulate unpacked scalar ``(pot, grad, hess)`` into target arrays."""
    g_end, sl = 1 + dim, (slice(None) if t_idx is None else t_idx)
    pot[:, sl] += flat[:, 0, :]
    if grad is not None:
        grad[:, :, sl] += flat[:, 1:g_end, :]
    if hess is not None:
        hess[:, :, sl] += flat[:, g_end : g_end + (3 if dim == 2 else 6), :]


@lru_cache(maxsize=64)
def _helm3d_wh_tables(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(sgn_tbl, wh_m2m, wh_l2l, par_mask)`` for 3D Helmholtz."""
    pars, qs = _schmidt_mode_parities(order), np.arange(8, dtype=np.int32)[:, None]

    def _sgn(x: np.ndarray) -> np.ndarray:
        b = x & (qs ^ 7)
        return np.where(((b & 1) ^ ((b >> 1) & 1) ^ ((b >> 2) & 1)) != 0, -1.0, 1.0)

    wh_m2m = _f64(_sgn(np.arange(8, dtype=np.int32)[None, :]).T)
    return (
        _f64(_sgn(pars[None, :])), wh_m2m, np.ascontiguousarray(wh_m2m.T),
        _f64((pars[None, :] == qs).astype(np.float64)),
    )


@lru_cache(maxsize=64)
def _binom_table_2d(order: int) -> tuple[np.ndarray, ...]:
    """Return cached Pascal/index tables for 2D Laplace & Cauchy far-field."""
    p = int(order)
    binom, binom_m2l = pascal_binom_table(p), np.zeros((p + 1, p + 1))
    ks = np.arange(1, p + 1)
    for m in range(1, p + 1):
        binom_m2l[m, 1:] = binom[m + ks - 1, ks]
    inv_k, k_val = np.zeros(p + 1), np.arange(p + 1, dtype=np.float64)
    inv_k[1:] = 1.0 / ks.astype(np.float64)
    return (
        np.ascontiguousarray(binom[: p + 1, : p + 1]), binom_m2l, inv_k,
        np.where((np.arange(p + 1) & 1) == 1, -1.0, 1.0), 0.5**k_val, k_val,
        np.maximum(0.0, k_val * (k_val - 1.0)), np.maximum(0.0, k_val - 1.0),
    )


def _scalar_entries(
    q: np.ndarray | None, d: np.ndarray | None, dim: int
) -> list[tuple[int, np.ndarray]]:
    """Build ``(slot, array)`` entry list for scalar charge + dipole densities."""
    return ([] if q is None else [(0, q)]) + (
        [] if d is None else [(1 + a, d[:, a, :]) for a in range(dim)]
    )


def _run_list1_scalar_loopty(
    dim: int, tree: AdaptiveTree, qr: np.ndarray | None, dr: np.ndarray | None, *,
    pot_r: np.ndarray, grad_r: np.ndarray | None, hess_r: np.ndarray | None,
    scale: float, is_yukawa: bool = False, kappa: float = 0.0,
    is_helm: bool = False, kr: float = 0.0, ki: float = 0.0,
    qi: np.ndarray | None = None, di: np.ndarray | None = None,
    pot_i: np.ndarray | None = None, grad_i: np.ndarray | None = None,
    hess_i: np.ndarray | None = None, plan: _List1TilePlan | None = None,
) -> None:
    """Unified 2D/3D real/complex scalar List-1 P2P via ragged ``W = 4`` Loopty."""
    p_use = _get_list1_tile_plan(tree) if plan is None else plan
    nd, n_in, n_out = int(pot_r.shape[0]), 1 + dim, (6 if dim == 2 else 10)
    if is_helm:
        assert pot_i is not None
        res = _run_list1_cplx_tile(
            p_use, "list1_3d_helm", nd, n_in, n_out,
            _scalar_entries(qr, dr, 3), _scalar_entries(qi, di, 3),
            spec_kw={
                "has_chg": True, "has_dip": dr is not None, "pg": 3,
                "is_real_k": float(ki) == 0.0,
            },
            call_kw={"kr": float(kr), "ki": float(ki), "scale": float(scale)},
        )
        if res is not None:
            _scatter_scalar_out(res[0], 3, p_use.tgt_pt_idx, pot_r, grad_r, hess_r)
            _scatter_scalar_out(res[1], 3, p_use.tgt_pt_idx, pot_i, grad_i, hess_i)
        return
    kind = "list1_2d_laplace" if dim == 2 else "list1_3d_real"
    spec_kw: dict[str, Any] = (
        {"has_chg": True, "has_dip": True, "pg": 3} if dim == 2
        else {
            "is_yukawa": bool(is_yukawa), "has_chg": True,
            "has_dip": dr is not None, "pg": 3,
        }
    )
    call_kw: dict[str, Any] = {"scale": float(scale)}
    if dim == 3:
        call_kw["kappa"] = float(kappa)
    flat = _run_list1_real_tile(
        p_use, kind, nd, n_in, n_out, _scalar_entries(qr, dr, dim),
        spec_kw=spec_kw, call_kw=call_kw,
    )
    if flat is not None:
        _scatter_scalar_out(flat, dim, p_use.tgt_pt_idx, pot_r, grad_r, hess_r)
