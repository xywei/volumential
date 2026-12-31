# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Private AOT cache, tile/pair plans, and Loopty List-1 / direct / 3D compat dispatchers."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from volumential._runtime.native_compile import private_native_cache_dir
from volumential.fmm.adaptive_native_fmm import (
    AdaptiveTree,
    _run_adaptive_fmm3d_l2l_level as _run_adaptive_fmm3d_l2l_compat,
    _run_adaptive_fmm3d_m2l_axis_pair as _run_adaptive_fmm3d_m2l_compat,
    _run_adaptive_fmm3d_m2m_level as _run_adaptive_fmm3d_m2m_compat,
    _run_adaptive_fmm3d_p2m as _run_adaptive_fmm3d_p2m_compat,
    _schmidt_mode_parities,
    adaptive_native_c_available,
)


_P2P_W: int = 4
_EMPTY_F64: np.ndarray = np.zeros(1, dtype=np.float64)
_EMPTY_I32: np.ndarray = np.zeros(1, dtype=np.int32)
_EMPTY_I64: np.ndarray = np.zeros(1, dtype=np.int64)
_EMPTY_U8: np.ndarray = np.zeros(1, dtype=np.uint8)
_CLASSICAL_AOT_HOLDER: list[Any] = [None]
_CLASSICAL_AOT_LOCK = threading.Lock()
__all_compat = (_run_adaptive_fmm3d_l2l_compat, _run_adaptive_fmm3d_m2l_compat, _run_adaptive_fmm3d_m2m_compat, _run_adaptive_fmm3d_p2m_compat)


def _classical_cache_dir() -> Path:
    """Return private ``0o700`` disk cache dir for classical kernels AOT library."""
    return private_native_cache_dir("classical_kernels_native", prefer_home_cache=True)


def classical_kernels_c_available() -> bool:
    """Return ``True`` when a working C99 compiler / Loopty Native-C backend is available."""
    return adaptive_native_c_available()


def _get_classical_aot_lib() -> Any:
    """Lazily build/load the SHA-256 verified Loopty AOT classical library."""
    if _CLASSICAL_AOT_HOLDER[0] is not None:
        return _CLASSICAL_AOT_HOLDER[0]
    with _CLASSICAL_AOT_LOCK:
        if _CLASSICAL_AOT_HOLDER[0] is None:
            from volumential.fmm._classical_kernels import load_classical_aot_library

            _CLASSICAL_AOT_HOLDER[0] = load_classical_aot_library(_classical_cache_dir(), auto_build=True, verify_sha256=True)
    return _CLASSICAL_AOT_HOLDER[0]


def _get_classical_native_kernel(kind: str, **kwargs: Any) -> Any:
    """Lazily fetch a compiled Loopty Native-C kernel from ``_classical_kernels``."""
    from volumential.fmm._classical_kernels import native_c_classical_kernel

    return native_c_classical_kernel(kind, "<f8", **kwargs)


def _f64(arr: np.ndarray | None) -> np.ndarray:
    """Return C-contiguous ``float64`` array (or 1-element dummy)."""
    return _EMPTY_F64 if (arr is None or arr.size == 0) else np.ascontiguousarray(arr, dtype=np.float64)


def _f64_1d(arr: np.ndarray | None) -> np.ndarray:
    """Return 1D C-contiguous ``float64`` view (or 1-element dummy)."""
    return _f64(arr).ravel()


def _i32(arr: np.ndarray | None) -> np.ndarray:
    """Return C-contiguous ``int32`` array (or 1-element dummy)."""
    return _EMPTY_I32 if (arr is None or arr.size == 0) else np.ascontiguousarray(arr, dtype=np.int32)


def _i64(arr: np.ndarray | None) -> np.ndarray:
    """Return C-contiguous ``int64`` array (or 1-element dummy)."""
    return _EMPTY_I64 if (arr is None or arr.size == 0) else np.ascontiguousarray(arr, dtype=np.int64)


def _u8(arr: np.ndarray | None) -> np.ndarray:
    """Return C-contiguous ``uint8`` array (or 1-element dummy)."""
    return _EMPTY_U8 if (arr is None or arr.size == 0) else np.ascontiguousarray(arr, dtype=np.uint8)


def _pad_targets_w4(coords: np.ndarray, dim: int) -> tuple[list[np.ndarray], int]:
    """Pad target coordinate arrays of shape ``(dim, n_tgt)`` to ``(n_tt, 4)``."""
    n_tgt = int(coords.shape[1])
    n_tt = (n_tgt + _P2P_W - 1) // _P2P_W
    out: list[np.ndarray] = []
    for ax in range(dim):
        buf = np.zeros(n_tt * _P2P_W)
        if n_tgt > 0:
            buf[:n_tgt] = coords[ax]
            if n_tt * _P2P_W > n_tgt:
                buf[n_tgt:] = coords[ax, n_tgt - 1]
        out.append(buf.reshape(n_tt, _P2P_W))
    return out, n_tt


def _run_list1_pairs_np(tree: AdaptiveTree, fn: Callable[[int, int, int, int], None]) -> None:
    """Iterate non-empty ``(t0, t1, s0, s1)`` leaf/List-1 source-target ranges."""
    for b in tree.leaf_boxes:
        bi = int(b)
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1 <= t0:
            continue
        for ki in range(int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])):
            sb = int(tree.list1_boxes[ki])
            s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
            if s1 > s0:
                fn(t0, t1, s0, s1)


def _pack_direct_buf(nd: int, n_in: int, n_src: int, entries: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """Pack ``(slot, (nd, n_src))`` entries into ``(nd, n_in, n_src)``."""
    buf = np.zeros((nd, n_in, n_src))
    for slot, arr in entries:
        buf[:, slot, :] = arr
    return buf


def _run_direct_real_tile(
    aot_fn: Any, dim: int, src_arr: np.ndarray, tgt_arr: np.ndarray,
    nd: int, n_in: int, n_out: int, entries: list[tuple[int, np.ndarray]], *extra_args: Any,
) -> np.ndarray:
    """Run a real ``W = 4`` direct AOT kernel and return ``(nd, n_out, n_tgt)``."""
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    if n_src == 0 or n_tgt == 0:
        return np.zeros((nd, n_out, n_tgt))
    t_pads, n_tt = _pad_targets_w4(tgt_arr, dim)
    out_t = np.zeros((nd, n_out, n_tt, _P2P_W))
    aot_fn(*t_pads, *(_f64(src_arr[a]) for a in range(dim)), _pack_direct_buf(nd, n_in, n_src, entries), *extra_args, out_t)
    return out_t.reshape(nd, n_out, n_tt * _P2P_W)[:, :, :n_tgt]


def _run_direct_cplx_tile(
    aot_fn: Any, dim: int, src_arr: np.ndarray, tgt_arr: np.ndarray,
    nd: int, n_in: int, n_out: int, er: list[tuple[int, np.ndarray]], ei: list[tuple[int, np.ndarray]], *extra_args: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a complex ``W = 4`` direct AOT kernel and return ``(fr, fi)``."""
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    if n_src == 0 or n_tgt == 0:
        return np.zeros((nd, n_out, n_tgt)), np.zeros((nd, n_out, n_tgt))
    t_pads, n_tt = _pad_targets_w4(tgt_arr, dim)
    out_r, out_i = np.zeros((nd, n_out, n_tt, _P2P_W)), np.zeros((nd, n_out, n_tt, _P2P_W))
    aot_fn(*t_pads, *(_f64(src_arr[a]) for a in range(dim)), _pack_direct_buf(nd, n_in, n_src, er), _pack_direct_buf(nd, n_in, n_src, ei), *extra_args, out_r, out_i)
    return out_r.reshape(nd, n_out, n_tt * _P2P_W)[:, :, :n_tgt], out_i.reshape(nd, n_out, n_tt * _P2P_W)[:, :, :n_tgt]


@dataclass(frozen=True)
class _List1TilePlan:
    """Cached ``W = 4`` SIMD tile plan for ragged Loopty P2P box-pair kernels."""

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
    soa: np.ndarray, dim: int, n_tot: int, n_tiles: int, pts: list[np.ndarray], lanes: list[np.ndarray], full: bool
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray | None]:
    """Pack point indices into ``W = 4`` tiled coordinate arrays and lane maps."""
    p_idx = np.concatenate(pts) if pts else np.empty(0, dtype=np.intp)
    ln = np.concatenate(lanes) if lanes else np.empty(0, dtype=np.intp)
    ln_out = np.zeros(n_tot, dtype=np.intp) if full else ln
    if full and p_idx.size > 0:
        ln_out[p_idx] = ln
    z0 = np.zeros((0, _P2P_W))
    coords = []
    for ax in range(dim):
        buf = np.zeros(max(1, n_tiles) * _P2P_W)
        if p_idx.size > 0 and n_tiles > 0:
            buf[ln] = soa[ax][p_idx]
        coords.append(buf[: n_tiles * _P2P_W].reshape(n_tiles, _P2P_W) if n_tiles else z0)
    return coords, ln_out, (None if full else p_idx)


def _build_tile_plan_from_pairs(
    tree: AdaptiveTree, tgt_boxes: np.ndarray, pair_offs: np.ndarray, pair_src: np.ndarray, *, is_full_list1: bool = False
) -> _List1TilePlan:
    """Build a ``W = 4`` SIMD tile plan for arbitrary ``(tgt_box, src_box)`` CSR pairs."""
    from loopty import Rows

    dim, n_boxes = int(tree.dim), int(tree.n_boxes)
    if tgt_boxes.size == 0 or pair_src.size == 0:
        z0, ei = np.zeros((0, _P2P_W)), np.empty(0, dtype=np.intp)
        return _List1TilePlan(0, 0, z0, z0, z0 if dim == 3 else None, z0, z0, z0 if dim == 3 else None, ei, ei, None, False)

    st0_a, st1_a = np.zeros(n_boxes, dtype=np.int32), np.zeros(n_boxes, dtype=np.int32)
    n_st, sp_l, sl_l = 0, [], []
    for b_val in (tree.leaf_boxes if is_full_list1 else np.unique(pair_src)):
        bi = int(b_val)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 > s0:
            nt = (s1 - s0 + _P2P_W - 1) // _P2P_W
            st0_a[bi], st1_a[bi] = n_st, n_st + nt
            sp_l.append(np.arange(s0, s1, dtype=np.intp))
            sl_l.append(np.arange(s1 - s0, dtype=np.intp) + n_st * _P2P_W)
            n_st += nt
    sc, src_lane_of_pt, src_pt_ref = _pack_box_coords(tree.src_soa, dim, int(tree.n_src), n_st, sp_l, sl_l, is_full_list1)

    n_tt, tp_l, tl_l, nbr_c, nbr_l, l1_pairs = 0, [], [], [], [], 0
    for ti in range(int(tgt_boxes.size)):
        bi = int(tgt_boxes[ti])
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1 <= t0:
            continue
        idx_o = bi if is_full_list1 else ti
        sbs = [int(pair_src[k]) for k in range(int(pair_offs[idx_o]), int(pair_offs[idx_o + 1])) if st1_a[int(pair_src[k])] > st0_a[int(pair_src[k])]]
        if not sbs and not is_full_list1:
            continue
        l1_pairs += sum((t1 - t0) * (int(tree.src_end[sb]) - int(tree.src_start[sb])) for sb in sbs)
        nt = (t1 - t0 + _P2P_W - 1) // _P2P_W
        tp_l.append(np.arange(t0, t1, dtype=np.intp))
        tl_l.append(np.arange(t1 - t0, dtype=np.intp) + n_tt * _P2P_W)
        n_tt += nt
        row = np.concatenate([np.arange(int(st0_a[sb]), int(st1_a[sb]), dtype=np.int32) for sb in sbs]) if sbs else np.empty(0, dtype=np.int32)
        nbr_c.extend([row] * nt)
        nbr_l.extend([int(row.size)] * nt)
    tc, tgt_lane_of_pt, tgt_pt_ref = _pack_box_coords(tree.tgt_soa, dim, int(tree.n_tgt), n_tt, tp_l, tl_l, is_full_list1)

    nbr_offs = np.zeros(n_tt + 1, dtype=np.int64)
    if nbr_l:
        np.cumsum(nbr_l, out=nbr_offs[1:])
    nbr_tiles = np.ascontiguousarray(np.concatenate(nbr_c) if nbr_c else np.empty(0, dtype=np.int32), dtype=np.int32)
    nbr_tiles.setflags(write=False)
    nbr_offs.setflags(write=False)
    has_pairs = bool(n_tt > 0 and n_st > 0 and nbr_tiles.size > 0)
    is_a2a = bool(is_full_list1 and has_pairs and tree.list2_boxes.size == 0 and tree.list3_boxes.size == 0 and tree.list4_boxes.size == 0 and l1_pairs == int(tree.n_src) * int(tree.n_tgt))
    return _List1TilePlan(n_tt, n_st, tc[0], tc[1], tc[2] if dim == 3 else None, sc[0], sc[1], sc[2] if dim == 3 else None, tgt_lane_of_pt, src_lane_of_pt, Rows(nbr_tiles, offsets=nbr_offs) if has_pairs else None, has_pairs, is_a2a, tgt_pt_ref, src_pt_ref)


def _get_list1_tile_plan(tree: AdaptiveTree) -> _List1TilePlan:
    """Build (and cache on *tree*) a ``W = 4`` List-1 SIMD tile plan."""
    cached = getattr(tree, "_classical_l1_tile_plan", None)
    if cached is not None:
        return cached
    plan = _build_tile_plan_from_pairs(tree, tree.leaf_boxes, tree.list1_offsets, tree.list1_boxes, is_full_list1=True)
    with contextlib.suppress(AttributeError, TypeError):
        tree._classical_l1_tile_plan = plan  # type: ignore[attr-defined]
    return plan


def _pack_src_tiles_into(plan: _List1TilePlan, buf_4d: np.ndarray, arrays: list[tuple[int, np.ndarray]]) -> None:
    """Pack ``(nd, n_src)`` density slices in-place into pre-bound ``buf_4d``."""
    buf_4d.fill(0.0)
    flat = buf_4d.reshape(buf_4d.shape[0], buf_4d.shape[1], plan.n_st * _P2P_W)
    lane, s_idx = plan.src_lane_of_pt, plan.src_pt_idx
    for slot, arr in arrays:
        flat[:, slot, lane] = arr if s_idx is None else arr[:, s_idx]


def _pack_src_tiles(plan: _List1TilePlan, nd: int, n_comp: int, arrays: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """Pack ``(nd, n_src)`` density slices into zero-padded ``(nd, n_comp, n_st, 4)``."""
    buf = np.zeros((nd, n_comp, plan.n_st, _P2P_W))
    _pack_src_tiles_into(plan, buf, arrays)
    return buf


@dataclass(frozen=True)
class _Stream2DList1Plan:
    """Backward-compatible streaming 2D List-1 plan descriptor."""

    n_chunks: int = 0
    n_tgt_active: int = 0
    n_nbr_total: int = 0
    has_pairs: bool = False
    bound_cache: dict[Any, Any] = field(default_factory=dict)


def _get_stream2d_list1_plan(tree: AdaptiveTree, *, chunk_size: int = 16) -> _Stream2DList1Plan:
    """Return lightweight compatibility descriptor for 2D List-1 plans."""
    del chunk_size
    p = _get_list1_tile_plan(tree)
    return _Stream2DList1Plan(p.n_tt, int(tree.n_tgt), p.n_st, p.has_pairs)


def _run_list1_real_tile(
    plan: _List1TilePlan, kind: str, nd: int, n_in: int, n_out: int,
    entries: list[tuple[int, np.ndarray]], *, spec_kw: dict[str, Any], call_kw: dict[str, Any],
) -> np.ndarray | None:
    """Run one cached real ragged ``W = 4`` tile P2P kernel and unpack to ``(nd, n_out, n_pt)``."""
    if not plan.has_pairs:
        return None
    bkey = (kind, nd, tuple(sorted(spec_kw.items())), tuple(sorted(call_kw.items())))
    if bkey not in plan.bound_cache:
        src_den, out_t = np.zeros((nd, n_in, plan.n_st, _P2P_W)), np.zeros((nd, n_out, plan.n_tt, _P2P_W))
        kw = {"tx": plan.tx, "ty": plan.ty, "sx": plan.sx, "sy": plan.sy, "src_den": src_den, "nbr_tile": plan.nbr_tiles_rows, "out": out_t, **call_kw}
        if plan.tz is not None and plan.sz is not None:
            kw["tz"], kw["sz"] = plan.tz, plan.sz
        plan.bound_cache[bkey] = (src_den, out_t, _get_classical_native_kernel(kind, parallel=plan.n_tt >= 32, **spec_kw).bind(**kw))
    src_den, out_t, bound = plan.bound_cache[bkey]
    _pack_src_tiles_into(plan, src_den, entries)
    out_t.fill(0.0)
    bound()
    return out_t.reshape(nd, n_out, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]


def _run_list1_cplx_tile(
    plan: _List1TilePlan, kind: str, nd: int, n_in: int, n_out: int,
    er_list: list[tuple[int, np.ndarray]], ei_list: list[tuple[int, np.ndarray]],
    *, spec_kw: dict[str, Any], call_kw: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Run one cached complex ragged ``W = 4`` tile P2P kernel and unpack ``(fr, fi)``."""
    if not plan.has_pairs:
        return None
    bkey = (kind, nd, tuple(sorted(spec_kw.items())), tuple(sorted(call_kw.items())))
    if bkey not in plan.bound_cache:
        den_r, den_i = np.zeros((nd, n_in, plan.n_st, _P2P_W)), np.zeros((nd, n_in, plan.n_st, _P2P_W))
        out_r, out_i = np.zeros((nd, n_out, plan.n_tt, _P2P_W)), np.zeros((nd, n_out, plan.n_tt, _P2P_W))
        kw = {"tx": plan.tx, "ty": plan.ty, "sx": plan.sx, "sy": plan.sy, "den_r": den_r, "den_i": den_i, "nbr_tile": plan.nbr_tiles_rows, "out_r": out_r, "out_i": out_i, **call_kw}
        if plan.tz is not None and plan.sz is not None:
            kw["tz"], kw["sz"] = plan.tz, plan.sz
        plan.bound_cache[bkey] = (den_r, den_i, out_r, out_i, _get_classical_native_kernel(kind, parallel=plan.n_tt >= 32, **spec_kw).bind(**kw))
    den_r, den_i, out_r, out_i, bound = plan.bound_cache[bkey]
    _pack_src_tiles_into(plan, den_r, er_list)
    _pack_src_tiles_into(plan, den_i, ei_list)
    out_r.fill(0.0)
    out_i.fill(0.0)
    bound()
    return out_r.reshape(nd, n_out, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt], out_i.reshape(nd, n_out, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]


def _scatter_scalar_out(
    flat: np.ndarray, dim: int, t_idx: np.ndarray | None,
    pot: np.ndarray, grad: np.ndarray | None, hess: np.ndarray | None,
) -> None:
    """Accumulate unpacked scalar ``(pot, grad, hess)`` slices into target arrays."""
    g_end, h_end, sl = 1 + dim, 1 + dim + (3 if dim == 2 else 6), (slice(None) if t_idx is None else t_idx)
    pot[:, sl] += flat[:, 0, :]
    if grad is not None:
        grad[:, :, sl] += flat[:, 1:g_end, :]
    if hess is not None:
        hess[:, :, sl] += flat[:, g_end:h_end, :]


@lru_cache(maxsize=64)
def _helm3d_wh_tables(order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(sgn_tbl, wh_m2m, wh_l2l, par_mask)`` for 3D Helmholtz M2M/L2L."""
    pars = _schmidt_mode_parities(order)
    sgn_tbl = np.array([np.where((((pars & (q ^ 7)) & 1) ^ (((pars & (q ^ 7)) >> 1) & 1) ^ (((pars & (q ^ 7)) >> 2) & 1)) != 0, -1.0, 1.0) for q in range(8)], dtype=np.float64)
    wh_m2m = np.array([[-1.0 if (((p & (q ^ 7)) & 1) ^ (((p & (q ^ 7)) >> 1) & 1) ^ (((p & (q ^ 7)) >> 2) & 1)) else 1.0 for q in range(8)] for p in range(8)], dtype=np.float64)
    return sgn_tbl, wh_m2m, np.ascontiguousarray(wh_m2m.T), np.array([(pars == p).astype(np.float64) for p in range(8)], dtype=np.float64)


@lru_cache(maxsize=64)
def _binom_table_2d(order: int) -> tuple[np.ndarray, ...]:
    """Return cached Pascal/index tables for 2D Laplace & Cauchy Loopty far-field."""
    p = int(order)
    binom = np.zeros((2 * p + 2, 2 * p + 2))
    for n in range(2 * p + 2):
        binom[n, 0] = 1.0
        for k in range(1, n + 1):
            binom[n, k] = binom[n - 1, k - 1] + binom[n - 1, k]
    binom_m2l = np.zeros((p + 1, p + 1))
    for m in range(1, p + 1):
        binom_m2l[m, 1:] = binom[m + np.arange(1, p + 1) - 1, np.arange(1, p + 1)]
    inv_k, k_val = np.zeros(p + 1), np.arange(p + 1, dtype=np.float64)
    inv_k[1:] = 1.0 / np.arange(1, p + 1, dtype=np.float64)
    return np.ascontiguousarray(binom[: p + 1, : p + 1]), binom_m2l, inv_k, np.where((np.arange(p + 1) & 1) == 1, -1.0, 1.0), 0.5**k_val, k_val, np.maximum(0.0, k_val * (k_val - 1.0)), np.maximum(0.0, k_val - 1.0)


def _run_list1_3d_real_loopty(
    tree: AdaptiveTree, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    is_yukawa: bool, kappa: float, scale: float, pg: int,
    pot: np.ndarray, grad: np.ndarray | None, hess: np.ndarray | None, plan: _List1TilePlan | None = None,
) -> None:
    """Execute 3D Laplace/Yukawa P2P on our pre-bound ragged ``W = 4`` Loopty kernel."""
    del pg
    p_use = _get_list1_tile_plan(tree) if plan is None else plan
    entries = ([] if q_soa is None else [(0, q_soa)]) + ([] if d_soa is None else [(1 + a, d_soa[:, a, :]) for a in range(3)])
    flat = _run_list1_real_tile(p_use, "list1_3d_real", int(pot.shape[0]), 4, 10, entries, spec_kw={"is_yukawa": bool(is_yukawa), "has_chg": True, "has_dip": d_soa is not None, "pg": 3}, call_kw={"kappa": float(kappa), "scale": float(scale)})
    if flat is not None:
        _scatter_scalar_out(flat, 3, p_use.tgt_pt_idx, pot, grad, hess)


def _run_list1_2d_lap_loopty(
    tree: AdaptiveTree, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    scale: float, pg: int, pot: np.ndarray, grad: np.ndarray | None, hess: np.ndarray | None,
) -> None:
    """Execute 2D Laplace List-1 P2P on our pre-bound ragged ``W = 4`` Loopty kernel."""
    del pg
    plan = _get_list1_tile_plan(tree)
    entries = ([] if q_soa is None else [(0, q_soa)]) + ([] if d_soa is None else [(1, d_soa[:, 0, :]), (2, d_soa[:, 1, :])])
    flat = _run_list1_real_tile(plan, "list1_2d_laplace", int(pot.shape[0]), 3, 6, entries, spec_kw={"has_chg": True, "has_dip": True, "pg": 3}, call_kw={"scale": float(scale)})
    if flat is not None:
        _scatter_scalar_out(flat, 2, plan.tgt_pt_idx, pot, grad, hess)


def _run_list1_3d_helm_loopty(
    tree: AdaptiveTree, qr: np.ndarray | None, qi: np.ndarray | None, dr: np.ndarray | None, di: np.ndarray | None, *,
    kr: float, ki: float, scale: float, pg: int,
    pot_r: np.ndarray, pot_i: np.ndarray, grad_r: np.ndarray | None, grad_i: np.ndarray | None,
    hess_r: np.ndarray | None, hess_i: np.ndarray | None, plan: _List1TilePlan | None = None,
) -> None:
    """Execute 3D Helmholtz P2P on our pre-bound ragged ``W = 4`` Loopty kernel."""
    del pg
    p_use = _get_list1_tile_plan(tree) if plan is None else plan
    er = ([] if qr is None else [(0, qr)]) + ([] if dr is None else [(1 + a, dr[:, a, :]) for a in range(3)])
    ei = ([] if qi is None else [(0, qi)]) + ([] if di is None else [(1 + a, di[:, a, :]) for a in range(3)])
    res = _run_list1_cplx_tile(p_use, "list1_3d_helm", int(pot_r.shape[0]), 4, 10, er, ei, spec_kw={"has_chg": True, "has_dip": dr is not None, "pg": 3, "is_real_k": float(ki) == 0.0}, call_kw={"kr": float(kr), "ki": float(ki), "scale": float(scale)})
    if res is not None:
        _scatter_scalar_out(res[0], 3, p_use.tgt_pt_idx, pot_r, grad_r, hess_r)
        _scatter_scalar_out(res[1], 3, p_use.tgt_pt_idx, pot_i, grad_i, hess_i)
