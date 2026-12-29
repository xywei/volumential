# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Private AOT cache, tile/stream plans, and Loopty List-1 / 3D compat dispatchers."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from volumential._runtime.native_compile import private_native_cache_dir
from volumential.fmm.adaptive_native_fmm import (
    AdaptiveTree,
    _schmidt_mode_parities,
    adaptive_native_c_available,
)


_P2P_W: int = 4


_EMPTY_F64: np.ndarray = np.zeros(1, dtype=np.float64)


_EMPTY_I32: np.ndarray = np.zeros(1, dtype=np.int32)


_EMPTY_U8: np.ndarray = np.zeros(1, dtype=np.uint8)


_CLASSICAL_AOT_HOLDER: list[Any] = [None]


_CLASSICAL_AOT_LOCK = threading.Lock()


def _classical_cache_dir() -> Path:
    """Return private ``0o700`` disk cache dir for classical kernels AOT library."""
    return private_native_cache_dir(
        "classical_kernels_native", prefer_home_cache=True
    )


def classical_kernels_c_available() -> bool:
    """Return ``True`` when a working C99 compiler / Loopty Native-C backend is available."""
    return adaptive_native_c_available()


def _get_classical_aot_lib() -> Any:
    """Lazily build/load the SHA-256 verified Loopty AOT classical library."""
    lib = _CLASSICAL_AOT_HOLDER[0]
    if lib is not None:
        return lib
    with _CLASSICAL_AOT_LOCK:
        lib = _CLASSICAL_AOT_HOLDER[0]
        if lib is None:
            from volumential.fmm._classical_kernels import load_classical_aot_library

            lib = load_classical_aot_library(
                _classical_cache_dir(), auto_build=True, verify_sha256=True
            )
            _CLASSICAL_AOT_HOLDER[0] = lib
    return lib


def _get_classical_native_kernel(kind: str, **kwargs: Any) -> Any:
    """Lazily fetch a compiled Loopty Native-C kernel from ``_classical_kernels``."""
    from volumential.fmm._classical_kernels import native_c_classical_kernel

    return native_c_classical_kernel(kind, "<f8", **kwargs)


def _f64(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``float64`` array (or 1-element dummy when ``None``)."""
    if arr is None or arr.size == 0:
        return _EMPTY_F64
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``int32`` array (or 1-element dummy when ``None``)."""
    if arr is None or arr.size == 0:
        return _EMPTY_I32
    return np.ascontiguousarray(arr, dtype=np.int32)


def _u8(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``uint8`` array (or 1-element dummy when ``None``)."""
    if arr is None or arr.size == 0:
        return _EMPTY_U8
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _pad_targets_w4(coords: np.ndarray, dim: int) -> tuple[list[np.ndarray], int]:
    """Pad target coordinate arrays of shape ``(dim, n_tgt)`` to ``(n_tt, 4)``."""
    n_tgt = int(coords.shape[1])
    n_tt = (n_tgt + _P2P_W - 1) // _P2P_W
    pad_n = n_tt * _P2P_W
    out: list[np.ndarray] = []
    for ax in range(dim):
        buf = np.zeros(pad_n, dtype=np.float64)
        if n_tgt > 0:
            buf[:n_tgt] = coords[ax]
            if pad_n > n_tgt:
                buf[n_tgt:] = coords[ax, n_tgt - 1]
        out.append(buf.reshape(n_tt, _P2P_W))
    return out, n_tt


@dataclass(frozen=True)
class _List1TilePlan:
    """Cached ``W = 4`` SIMD tile plan for ragged Loopty List-1 P2P kernels."""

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
    bound_cache: dict[Any, Any] = field(default_factory=dict)


def _get_list1_tile_plan(tree: AdaptiveTree) -> _List1TilePlan:
    """Build (and cache on *tree*) a ``W = 4`` List-1 SIMD tile plan."""
    cached = getattr(tree, "_classical_l1_tile_plan", None)
    if cached is not None:
        return cached

    from loopty import Rows

    dim = int(tree.dim)
    n_boxes = int(tree.n_boxes)
    n_src = int(tree.n_src)
    n_tgt = int(tree.n_tgt)

    # 1. Assign source tiles per leaf box
    src_box_t0 = np.zeros(n_boxes, dtype=np.int32)
    src_box_t1 = np.zeros(n_boxes, dtype=np.int32)
    src_lane_of_pt = np.zeros(n_src, dtype=np.intp)
    st_cursor = 0
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        cnt = s1 - s0
        if cnt <= 0:
            continue
        nt = (cnt + _P2P_W - 1) // _P2P_W
        src_box_t0[bi] = st_cursor
        src_box_t1[bi] = st_cursor + nt
        src_lane_of_pt[s0:s1] = np.arange(cnt, dtype=np.intp) + st_cursor * _P2P_W
        st_cursor += nt
    n_st = st_cursor

    sx_flat = np.zeros(max(1, n_st) * _P2P_W, dtype=np.float64)
    sy_flat = np.zeros(max(1, n_st) * _P2P_W, dtype=np.float64)
    sz_flat = np.zeros(max(1, n_st) * _P2P_W, dtype=np.float64) if dim == 3 else None
    if n_src > 0 and n_st > 0:
        sx_flat[src_lane_of_pt] = tree.src_soa[0]
        sy_flat[src_lane_of_pt] = tree.src_soa[1]
        if sz_flat is not None:
            sz_flat[src_lane_of_pt] = tree.src_soa[2]

    # 2. Assign target tiles per leaf box and build ragged tile neighbor CSR
    tgt_lane_of_pt = np.zeros(n_tgt, dtype=np.intp)
    tt_cursor = 0
    nbr_chunks: list[np.ndarray] = []
    nbr_lens: list[int] = []
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        cnt = t1 - t0
        if cnt <= 0:
            continue
        nt = (cnt + _P2P_W - 1) // _P2P_W
        tgt_lane_of_pt[t0:t1] = np.arange(cnt, dtype=np.intp) + tt_cursor * _P2P_W
        tt_cursor += nt
        ls, le = int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
        box_st_list: list[np.ndarray] = []
        for ki in range(ls, le):
            sb = int(tree.list1_boxes[ki])
            st0, st1 = int(src_box_t0[sb]), int(src_box_t1[sb])
            if st1 > st0:
                box_st_list.append(np.arange(st0, st1, dtype=np.int32))
        row_arr = (
            np.concatenate(box_st_list)
            if box_st_list
            else np.empty(0, dtype=np.int32)
        )
        for _ in range(nt):
            nbr_chunks.append(row_arr)
            nbr_lens.append(int(row_arr.size))
    n_tt = tt_cursor

    tx_flat = np.zeros(max(1, n_tt) * _P2P_W, dtype=np.float64)
    ty_flat = np.zeros(max(1, n_tt) * _P2P_W, dtype=np.float64)
    tz_flat = np.zeros(max(1, n_tt) * _P2P_W, dtype=np.float64) if dim == 3 else None
    if n_tgt > 0 and n_tt > 0:
        tx_flat[tgt_lane_of_pt] = tree.tgt_soa[0]
        ty_flat[tgt_lane_of_pt] = tree.tgt_soa[1]
        if tz_flat is not None:
            tz_flat[tgt_lane_of_pt] = tree.tgt_soa[2]

    nbr_offsets = np.zeros(n_tt + 1, dtype=np.int64)
    if nbr_lens:
        np.cumsum(nbr_lens, out=nbr_offsets[1:])
    nbr_tiles = (
        np.concatenate(nbr_chunks) if nbr_chunks else np.empty(0, dtype=np.int32)
    )
    nbr_tiles = np.ascontiguousarray(nbr_tiles, dtype=np.int32)
    nbr_tiles.setflags(write=False)
    nbr_offsets.setflags(write=False)
    has_pairs = bool(n_tt > 0 and n_st > 0 and nbr_tiles.size > 0)
    nbr_rows = Rows(nbr_tiles, offsets=nbr_offsets) if has_pairs else None
    is_all_to_all = False
    if (
        has_pairs
        and n_src > 0
        and n_tgt > 0
        and tree.list2_boxes.size == 0
        and tree.list3_boxes.size == 0
        and tree.list4_boxes.size == 0
    ):
        l1_pt_pairs = 0
        for b_val in tree.leaf_boxes:
            bi = int(b_val)
            t_cnt = int(tree.tgt_end[bi]) - int(tree.tgt_start[bi])
            if t_cnt <= 0:
                continue
            for ki in range(
                int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
            ):
                sb = int(tree.list1_boxes[ki])
                l1_pt_pairs += t_cnt * (
                    int(tree.src_end[sb]) - int(tree.src_start[sb])
                )
        is_all_to_all = l1_pt_pairs == n_src * n_tgt

    plan = _List1TilePlan(
        n_tt=n_tt,
        n_st=n_st,
        tx=tx_flat[: n_tt * _P2P_W].reshape(n_tt, _P2P_W)
        if n_tt > 0
        else np.zeros((0, _P2P_W), dtype=np.float64),
        ty=ty_flat[: n_tt * _P2P_W].reshape(n_tt, _P2P_W)
        if n_tt > 0
        else np.zeros((0, _P2P_W), dtype=np.float64),
        tz=(
            tz_flat[: n_tt * _P2P_W].reshape(n_tt, _P2P_W)
            if (tz_flat is not None and n_tt > 0)
            else (np.zeros((0, _P2P_W), dtype=np.float64) if dim == 3 else None)
        ),
        sx=sx_flat[: n_st * _P2P_W].reshape(n_st, _P2P_W)
        if n_st > 0
        else np.zeros((0, _P2P_W), dtype=np.float64),
        sy=sy_flat[: n_st * _P2P_W].reshape(n_st, _P2P_W)
        if n_st > 0
        else np.zeros((0, _P2P_W), dtype=np.float64),
        sz=(
            sz_flat[: n_st * _P2P_W].reshape(n_st, _P2P_W)
            if (sz_flat is not None and n_st > 0)
            else (np.zeros((0, _P2P_W), dtype=np.float64) if dim == 3 else None)
        ),
        tgt_lane_of_pt=tgt_lane_of_pt,
        src_lane_of_pt=src_lane_of_pt,
        nbr_tiles_rows=nbr_rows,
        has_pairs=has_pairs,
        is_all_to_all=is_all_to_all,
    )
    with contextlib.suppress(AttributeError, TypeError):
        tree._classical_l1_tile_plan = plan  # type: ignore[attr-defined]
    return plan


def _pack_src_tiles(
    plan: _List1TilePlan, nd: int, n_comp: int, arrays: list[tuple[int, np.ndarray]]
) -> np.ndarray:
    """Pack ``(nd, n_src)`` density slices into zero-padded ``(nd, n_comp, n_st, 4)``."""
    buf = np.zeros((nd, n_comp, plan.n_st * _P2P_W), dtype=np.float64)
    lane = plan.src_lane_of_pt
    for slot, arr in arrays:
        buf[:, slot, lane] = arr
    return buf.reshape(nd, n_comp, plan.n_st, _P2P_W)


def _pack_src_tiles_into(
    plan: _List1TilePlan,
    buf_4d: np.ndarray,
    arrays: list[tuple[int, np.ndarray]],
) -> None:
    """Pack ``(nd, n_src)`` density slices in-place into pre-bound ``buf_4d``."""
    buf_4d.fill(0.0)
    flat = buf_4d.reshape(buf_4d.shape[0], buf_4d.shape[1], plan.n_st * _P2P_W)
    lane = plan.src_lane_of_pt
    for slot, arr in arrays:
        flat[:, slot, lane] = arr


@dataclass(frozen=True)
class _Stream2DList1Plan:
    """Cached load-balanced unpadded streaming List-1 plan for 2D Loopty kernels."""

    n_chunks: int
    n_tgt_active: int
    n_nbr_total: int
    tgt_idx: np.ndarray
    tgt_offs: np.ndarray
    nbr_src_idx: np.ndarray
    nbr_offs: np.ndarray
    tx_rows: Any
    ty_rows: Any
    sx_nbr_rows: Any
    sy_nbr_rows: Any
    has_pairs: bool
    bound_cache: dict[Any, Any] = field(default_factory=dict)


def _get_stream2d_list1_plan(
    tree: AdaptiveTree, *, chunk_size: int = 16
) -> _Stream2DList1Plan:
    """Build (and cache on *tree*) an unpadded streaming List-1 plan for 2D."""
    cached = getattr(tree, "_classical_stream2d_l1_plan", None)
    if cached is not None:
        return cached

    from loopty import Rows

    tgt_idx_chunks: list[np.ndarray] = []
    tgt_lens: list[int] = []
    nbr_idx_chunks: list[np.ndarray] = []
    nbr_lens: list[int] = []
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1 <= t0:
            continue
        ls, le = int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
        if le <= ls:
            continue
        src_parts: list[np.ndarray] = []
        for ki in range(ls, le):
            sb = int(tree.list1_boxes[ki])
            s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
            if s1 > s0:
                src_parts.append(np.arange(s0, s1, dtype=np.intp))
        if not src_parts:
            continue
        leaf_nbrs = (
            src_parts[0] if len(src_parts) == 1 else np.concatenate(src_parts)
        )
        for c0 in range(t0, t1, chunk_size):
            c1 = min(c0 + chunk_size, t1)
            tgt_idx_chunks.append(np.arange(c0, c1, dtype=np.intp))
            tgt_lens.append(c1 - c0)
            nbr_idx_chunks.append(leaf_nbrs)
            nbr_lens.append(int(leaf_nbrs.size))

    n_chunks = len(tgt_lens)
    has_pairs = n_chunks > 0
    tgt_offs = np.zeros(n_chunks + 1, dtype=np.int64)
    nbr_offs = np.zeros(n_chunks + 1, dtype=np.int64)
    if has_pairs:
        np.cumsum(tgt_lens, out=tgt_offs[1:])
        np.cumsum(nbr_lens, out=nbr_offs[1:])
        tgt_idx = np.ascontiguousarray(np.concatenate(tgt_idx_chunks), dtype=np.intp)
        nbr_src_idx = np.ascontiguousarray(
            np.concatenate(nbr_idx_chunks), dtype=np.intp
        )
        tx_cat = np.ascontiguousarray(tree.tgt_soa[0][tgt_idx], dtype=np.float64)
        ty_cat = np.ascontiguousarray(tree.tgt_soa[1][tgt_idx], dtype=np.float64)
        sx_cat = np.ascontiguousarray(tree.src_soa[0][nbr_src_idx], dtype=np.float64)
        sy_cat = np.ascontiguousarray(tree.src_soa[1][nbr_src_idx], dtype=np.float64)
        tgt_offs.setflags(write=False)
        nbr_offs.setflags(write=False)
        tx_rows = Rows(tx_cat, offsets=tgt_offs)
        ty_rows = Rows(ty_cat, offsets=tgt_offs)
        sx_nbr_rows = Rows(sx_cat, offsets=nbr_offs)
        sy_nbr_rows = Rows(sy_cat, offsets=nbr_offs)
    else:
        tgt_idx = np.empty(0, dtype=np.intp)
        nbr_src_idx = np.empty(0, dtype=np.intp)
        tx_rows = ty_rows = sx_nbr_rows = sy_nbr_rows = None

    plan = _Stream2DList1Plan(
        n_chunks=n_chunks,
        n_tgt_active=int(tgt_idx.size),
        n_nbr_total=int(nbr_src_idx.size),
        tgt_idx=tgt_idx,
        tgt_offs=tgt_offs,
        nbr_src_idx=nbr_src_idx,
        nbr_offs=nbr_offs,
        tx_rows=tx_rows,
        ty_rows=ty_rows,
        sx_nbr_rows=sx_nbr_rows,
        sy_nbr_rows=sy_nbr_rows,
        has_pairs=has_pairs,
    )
    with contextlib.suppress(AttributeError, TypeError):
        tree._classical_stream2d_l1_plan = plan  # type: ignore[attr-defined]
    return plan


@lru_cache(maxsize=64)
def _helm3d_wh_tables(order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(sgn_tbl, wh_m2m, wh_l2l, par_mask)`` for 3D Helmholtz M2M/L2L."""
    pars = _schmidt_mode_parities(order)
    n_sh = int(pars.size)
    sgn_tbl = np.ones((8, n_sh), dtype=np.float64)
    for q in range(8):
        neg = q ^ 7
        bits = pars & neg
        par = (bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1)
        sgn_tbl[q] = np.where(par != 0, -1.0, 1.0)
    wh_m2m = np.ones((8, 8), dtype=np.float64)
    for p_o in range(8):
        for q_o in range(8):
            bits = p_o & (q_o ^ 7)
            par = (bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1)
            wh_m2m[p_o, q_o] = -1.0 if par else 1.0
    wh_l2l = np.ascontiguousarray(wh_m2m.T, dtype=np.float64)
    par_mask = np.zeros((8, n_sh), dtype=np.float64)
    for p_o in range(8):
        par_mask[p_o, pars == p_o] = 1.0
    return sgn_tbl, wh_m2m, wh_l2l, par_mask


@lru_cache(maxsize=64)
def _binom_table_2d(
    order: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return cached Pascal/index tables for 2D Laplace & Cauchy Loopty far-field."""
    p = int(order)
    bn = 2 * p + 2
    binom = np.zeros((bn, bn), dtype=np.float64)
    for n in range(bn):
        binom[n, 0] = 1.0
        for k in range(1, n + 1):
            binom[n, k] = binom[n - 1, k - 1] + binom[n - 1, k]
    binom_p = np.ascontiguousarray(binom[: p + 1, : p + 1], dtype=np.float64)
    binom_m2l = np.zeros((p + 1, p + 1), dtype=np.float64)
    for m in range(1, p + 1):
        for ell in range(1, p + 1):
            binom_m2l[m, ell] = binom[m + ell - 1, ell]
    inv_k = np.zeros(p + 1, dtype=np.float64)
    inv_k[1:] = 1.0 / np.arange(1, p + 1, dtype=np.float64)
    alt_sgn = np.where((np.arange(p + 1) & 1) == 1, -1.0, 1.0).astype(np.float64)
    rpow = (0.5 ** np.arange(p + 1, dtype=np.float64)).astype(np.float64)
    k_val = np.arange(p + 1, dtype=np.float64)
    k2_val = np.maximum(0.0, k_val * (k_val - 1.0))
    km1_val = np.maximum(0.0, k_val - 1.0)
    return binom_p, binom_m2l, inv_k, alt_sgn, rpow, k_val, k2_val, km1_val


def _run_list1_3d_real_loopty(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    is_yukawa: bool,
    kappa: float,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> None:
    """Execute 3D Laplace/Yukawa List-1 P2P on our pre-bound ragged ``W = 4`` Loopty kernel."""
    del pg
    plan = _get_list1_tile_plan(tree)
    if not plan.has_pairs:
        return
    assert plan.tz is not None and plan.sz is not None
    nd = int(pot.shape[0])
    has_dip = d_soa is not None
    entries: list[tuple[int, np.ndarray]] = []
    if q_soa is not None:
        entries.append((0, q_soa))
    if d_soa is not None:
        entries.append((1, d_soa[:, 0, :]))
        entries.append((2, d_soa[:, 1, :]))
        entries.append((3, d_soa[:, 2, :]))
    bkey = (
        "list1_3d_real",
        nd,
        bool(is_yukawa),
        has_dip,
        float(kappa),
        float(scale),
    )
    cached = plan.bound_cache.get(bkey)
    if cached is None:
        src_den = np.zeros((nd, 4, plan.n_st, _P2P_W), dtype=np.float64)
        out_tile = np.zeros((nd, 10, plan.n_tt, _P2P_W), dtype=np.float64)
        kern = _get_classical_native_kernel(
            "list1_3d_real",
            is_yukawa=is_yukawa,
            has_chg=True,
            has_dip=has_dip,
            pg=3,
            parallel=plan.n_tt >= 32,
        )
        bound = kern.bind(
            tx=plan.tx,
            ty=plan.ty,
            tz=plan.tz,
            sx=plan.sx,
            sy=plan.sy,
            sz=plan.sz,
            src_den=src_den,
            nbr_tile=plan.nbr_tiles_rows,
            kappa=float(kappa),
            scale=float(scale),
            out=out_tile,
        )
        cached = (src_den, out_tile, bound)
        plan.bound_cache[bkey] = cached
    src_den, out_tile, bound = cached
    _pack_src_tiles_into(plan, src_den, entries)
    out_tile.fill(0.0)
    bound()
    flat = out_tile.reshape(nd, 10, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
    pot += flat[:, 0, :]
    if grad is not None:
        grad += flat[:, 1:4, :]
    if hess is not None:
        hess += flat[:, 4:10, :]


def _run_list1_2d_lap_loopty(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> None:
    """Execute 2D Laplace List-1 P2P on our pre-bound ragged ``W = 4`` Loopty kernel."""
    del pg
    plan = _get_list1_tile_plan(tree)
    if not plan.has_pairs:
        return
    nd = int(pot.shape[0])
    entries: list[tuple[int, np.ndarray]] = []
    if q_soa is not None:
        entries.append((0, q_soa))
    if d_soa is not None:
        entries.append((1, d_soa[:, 0, :]))
        entries.append((2, d_soa[:, 1, :]))
    bkey = ("list1_2d_laplace", nd, float(scale))
    cached = plan.bound_cache.get(bkey)
    if cached is None:
        src_den = np.zeros((nd, 3, plan.n_st, _P2P_W), dtype=np.float64)
        out_tile = np.zeros((nd, 6, plan.n_tt, _P2P_W), dtype=np.float64)
        kern = _get_classical_native_kernel(
            "list1_2d_laplace",
            has_chg=True,
            has_dip=True,
            pg=3,
            parallel=plan.n_tt >= 32,
        )
        bound = kern.bind(
            tx=plan.tx,
            ty=plan.ty,
            sx=plan.sx,
            sy=plan.sy,
            src_den=src_den,
            nbr_tile=plan.nbr_tiles_rows,
            scale=float(scale),
            out=out_tile,
        )
        cached = (src_den, out_tile, bound)
        plan.bound_cache[bkey] = cached
    src_den, out_tile, bound = cached
    _pack_src_tiles_into(plan, src_den, entries)
    out_tile.fill(0.0)
    bound()
    flat = out_tile.reshape(nd, 6, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
    pot += flat[:, 0, :]
    if grad is not None:
        grad += flat[:, 1:3, :]
    if hess is not None:
        hess += flat[:, 3:6, :]


def _run_list1_3d_helm_loopty(
    tree: AdaptiveTree,
    qr: np.ndarray | None,
    qi: np.ndarray | None,
    dr: np.ndarray | None,
    di: np.ndarray | None,
    *,
    kr: float,
    ki: float,
    scale: float,
    pg: int,
    pot_r: np.ndarray,
    pot_i: np.ndarray,
    grad_r: np.ndarray | None,
    grad_i: np.ndarray | None,
    hess_r: np.ndarray | None,
    hess_i: np.ndarray | None,
) -> None:
    """Execute 3D Helmholtz List-1 P2P on our pre-bound ragged ``W = 4`` Loopty kernel."""
    del pg
    plan = _get_list1_tile_plan(tree)
    if not plan.has_pairs:
        return
    assert plan.tz is not None and plan.sz is not None
    nd = int(pot_r.shape[0])
    has_dip = dr is not None
    er_list: list[tuple[int, np.ndarray]] = []
    ei_list: list[tuple[int, np.ndarray]] = []
    if qr is not None and qi is not None:
        er_list.append((0, qr))
        ei_list.append((0, qi))
    if dr is not None and di is not None:
        for ax in range(3):
            er_list.append((1 + ax, dr[:, ax, :]))
            ei_list.append((1 + ax, di[:, ax, :]))
    bkey = (
        "list1_3d_helm",
        nd,
        has_dip,
        float(kr),
        float(ki),
        float(scale),
    )
    cached = plan.bound_cache.get(bkey)
    if cached is None:
        den_r = np.zeros((nd, 4, plan.n_st, _P2P_W), dtype=np.float64)
        den_i = np.zeros((nd, 4, plan.n_st, _P2P_W), dtype=np.float64)
        out_r = np.zeros((nd, 10, plan.n_tt, _P2P_W), dtype=np.float64)
        out_i = np.zeros((nd, 10, plan.n_tt, _P2P_W), dtype=np.float64)
        kern = _get_classical_native_kernel(
            "list1_3d_helm",
            has_chg=True,
            has_dip=has_dip,
            pg=3,
            is_real_k=(float(ki) == 0.0),
            parallel=plan.n_tt >= 32,
        )
        bound = kern.bind(
            tx=plan.tx,
            ty=plan.ty,
            tz=plan.tz,
            sx=plan.sx,
            sy=plan.sy,
            sz=plan.sz,
            den_r=den_r,
            den_i=den_i,
            nbr_tile=plan.nbr_tiles_rows,
            kr=float(kr),
            ki=float(ki),
            scale=float(scale),
            out_r=out_r,
            out_i=out_i,
        )
        cached = (den_r, den_i, out_r, out_i, bound)
        plan.bound_cache[bkey] = cached
    den_r, den_i, out_r, out_i, bound = cached
    _pack_src_tiles_into(plan, den_r, er_list)
    _pack_src_tiles_into(plan, den_i, ei_list)
    out_r.fill(0.0)
    out_i.fill(0.0)
    bound()
    fr = out_r.reshape(nd, 10, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
    fi = out_i.reshape(nd, 10, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
    pot_r += fr[:, 0, :]
    pot_i += fi[:, 0, :]
    if grad_r is not None and grad_i is not None:
        grad_r += fr[:, 1:4, :]
        grad_i += fi[:, 1:4, :]
    if hess_r is not None and hess_i is not None:
        hess_r += fr[:, 4:10, :]
        hess_i += fi[:, 4:10, :]


def _run_adaptive_fmm3d_p2m_compat(
    order: int,
    nd: int,
    has_chg: int,
    has_dip: int,
    kappa: float,
    root_extent: float,
    tree: AdaptiveTree,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    a_nm: np.ndarray,
    b_nm: np.ndarray,
    sec_c: np.ndarray,
    sub_c: np.ndarray,
    ox: np.ndarray,
    cx_d: np.ndarray,
    vx: np.ndarray,
    oy: np.ndarray,
    cy_d: np.ndarray,
    vy: np.ndarray,
    oz: np.ndarray,
    cz_d: np.ndarray,
    vz: np.ndarray,
    mp: np.ndarray,
) -> None:
    """Delegate 3D real P2M to ``adaptive_native_fmm._run_adaptive_fmm3d_p2m``."""
    from volumential.fmm.adaptive_native_fmm import _run_adaptive_fmm3d_p2m

    _run_adaptive_fmm3d_p2m(
        order, nd, has_chg, has_dip, kappa, root_extent, tree,
        sx, sy, sz, q_soa, d_soa,
        a_nm, b_nm, sec_c, sub_c,
        ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz, mp,
    )


def _run_adaptive_fmm3d_m2m_compat(
    order: int,
    nd: int,
    is_laplace: int,
    b0: int,
    b1: int,
    tree: AdaptiveTree,
    pars: np.ndarray,
    t_m2m: np.ndarray,
    mp: np.ndarray,
) -> None:
    """Delegate 3D real M2M level to ``adaptive_native_fmm._run_adaptive_fmm3d_m2m_level``."""
    from volumential.fmm.adaptive_native_fmm import _run_adaptive_fmm3d_m2m_level

    _run_adaptive_fmm3d_m2m_level(
        order, nd, is_laplace, b0, b1, tree, pars, t_m2m, mp
    )


def _run_adaptive_fmm3d_l2l_compat(
    order: int,
    nd: int,
    is_laplace: int,
    b0: int,
    b1: int,
    tree: AdaptiveTree,
    pars: np.ndarray,
    t_m2m: np.ndarray,
    loc: np.ndarray,
) -> None:
    """Delegate 3D real L2L level to ``adaptive_native_fmm._run_adaptive_fmm3d_l2l_level``."""
    from volumential.fmm.adaptive_native_fmm import _run_adaptive_fmm3d_l2l_level

    _run_adaptive_fmm3d_l2l_level(
        order, nd, is_laplace, b0, b1, tree, pars, t_m2m, loc
    )


def _run_adaptive_fmm3d_m2l_compat(
    ax: int,
    order: int,
    nd: int,
    inv_h: float,
    ops: Any,
    act_s: np.ndarray,
    act_t: np.ndarray,
    ps: np.ndarray,
    psi: np.ndarray,
    pci: np.ndarray,
    ns_a: np.ndarray,
    nsi: np.ndarray,
    nci: np.ndarray,
    mp: np.ndarray,
    loc: np.ndarray,
) -> int:
    """Delegate 3D real M2L axis pair to ``adaptive_native_fmm._run_adaptive_fmm3d_m2l_axis_pair``."""
    from volumential.fmm.adaptive_native_fmm import (
        _run_adaptive_fmm3d_m2l_axis_pair,
    )

    return int(
        _run_adaptive_fmm3d_m2l_axis_pair(
            ax, order, nd, inv_h, ops,
            act_s, act_t, ps, psi, pci, ns_a, nsi, nci, mp, loc,
        )
    )
