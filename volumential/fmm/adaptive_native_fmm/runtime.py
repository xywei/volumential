# SPDX-License-Identifier: MIT
"""Lazy Loopty AOT runtime loader and tiled P2P/leaf plan builders."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from volumential._runtime.native_compile import (
    cpu_isa_fingerprint,
    private_native_cache_dir,
)
from volumential.tree.adaptive import AdaptiveBackendMode, AdaptiveTree


_SHARED_LIB_SUFFIX: str = (
    ".dylib"
    if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
)
_ADAPTIVE_AOT_CACHE: dict[str, Any] = {}


def _cpu_isa_tag() -> str:
    """Return a neutral CPU ISA fingerprint for ``-march=native`` cache keys."""
    return cpu_isa_fingerprint(include_all_flags=True)


def _cache_dir() -> Path:
    """Return private ``0o700`` disk cache dir for adaptive AOT bundles."""
    return private_native_cache_dir(
        "adaptive_native_fmm_aot", prefer_home_cache=True
    )


def _get_adaptive_kernels_mod() -> Any:
    """Lazily import :mod:`volumential.fmm._adaptive_fmm_kernels`."""
    from volumential.fmm import _adaptive_fmm_kernels as mod

    return mod


def _adaptive_aot_cache_key() -> str:
    """Compute a deterministic cache key for the adaptive AOT bundle."""
    import loopty

    mod = _get_adaptive_kernels_mod()
    mod_file = Path(mod.__file__)
    src_paths = (
        sorted(mod_file.parent.glob("*.py"))
        if mod_file.name == "__init__.py"
        else [mod_file]
    )
    h = hashlib.sha256()
    h.update(_cpu_isa_tag().encode("utf-8") + b"\0")
    h.update(str(getattr(loopty, "__version__", "0")).encode("utf-8"))
    for p in src_paths:
        h.update(b"\0" + p.name.encode("utf-8") + b"\0" + p.read_bytes())
    return h.hexdigest()[:16]


def _get_adaptive_aot_lib() -> Any:
    """Load (or build on cache miss) the SHA-256 verified adaptive AOT library."""
    key = _adaptive_aot_cache_key()
    cached = _ADAPTIVE_AOT_CACHE.get(key)
    if cached is not None:
        return cached

    from loopty.backends.aot import build_library

    from volumential._native.builder import atomic_build_and_load_aot_library

    out_dir = _cache_dir() / f"v1_{key}"
    lib_name = "adaptive_native_fmm"

    def _build_into(stage_dir: Path) -> Any:
        mod = _get_adaptive_kernels_mod()
        return build_library(
            mod.build_adaptive_fmm_aot_kernels("c"), stage_dir, name=lib_name,
            target="c", openmp=True, opt_level=3, march_native=True,
            verify_readback=True, build_shared=True,
            external_modules=mod.build_adaptive_fmm_external_modules("c"),
        )

    lib = atomic_build_and_load_aot_library(
        out_dir, lib_name, _build_into, auto_build=True, verify_sha256=True
    )
    _ADAPTIVE_AOT_CACHE[key] = lib
    return lib


def _get_adaptive_clib() -> Any:
    """Return the loaded SHA-256 verified adaptive FMM ``AOTLibrary``."""
    return _get_adaptive_aot_lib()


def adaptive_native_c_available() -> bool:
    """Return ``True`` when the Loopty AOT + Native-C adaptive engine works."""
    try:
        import loopty  # noqa: F401

        from volumential._runtime.native_c_backend import native_c_available

        if not native_c_available():
            return False
        _get_adaptive_aot_lib()
        return True
    except Exception:
        return False


def _resolve_backend(mode: AdaptiveBackendMode) -> Literal["c", "numpy"]:
    """Resolve backend mode ``'auto'`` / ``'c'`` / ``'numpy'``."""
    if mode == "numpy":
        return "numpy"
    if mode == "c":
        if not adaptive_native_c_available():
            raise RuntimeError(
                "backend='c' requested but no C99 compiler is available"
            )
        return "c"
    if mode == "auto":
        return "c" if adaptive_native_c_available() else "numpy"
    raise ValueError(f"unknown backend={mode!r}; expected 'auto', 'c', or 'numpy'")


def _ensure_f64_1d(arr: np.ndarray | None, n_min: int = 1) -> np.ndarray:
    """Return a non-empty C-contiguous ``float64`` array for AOT C calls."""
    if arr is None or arr.size == 0:
        return np.zeros(max(1, n_min), dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _ensure_i32_1d(arr: np.ndarray | None, n_min: int = 1) -> np.ndarray:
    """Return a non-empty C-contiguous ``int32`` array for AOT C calls."""
    if arr is None or arr.size == 0:
        return np.zeros(max(1, n_min), dtype=np.int32)
    return np.ascontiguousarray(arr, dtype=np.int32)


@dataclass(frozen=True)
class _LeafPointPlan:
    """Zero-copy (or packed) ragged leaf-to-point geometry plan."""

    leaf_boxes: np.ndarray
    offsets: np.ndarray
    cx: np.ndarray
    cy: np.ndarray
    cz: np.ndarray
    inv_h: np.ndarray
    inv_r: np.ndarray
    is_contiguous: bool
    gather_idx: np.ndarray | None
    min_leaf_level: int


def _gather_leaf_into(dst: np.ndarray, src: np.ndarray, lp: _LeafPointPlan) -> None:
    """Copy *src* into leaf-ordered *dst* using *lp*."""
    if lp.is_contiguous:
        dst[:] = src
    else:
        assert lp.gather_idx is not None
        dst[:] = src[lp.gather_idx]


def _scatter_leaf_add(dst: np.ndarray, src: np.ndarray, lp: _LeafPointPlan) -> None:
    """Accumulate leaf-ordered *src* back into point-ordered *dst*."""
    if lp.is_contiguous:
        dst += src
    else:
        assert lp.gather_idx is not None
        dst[lp.gather_idx] += src


def _build_leaf_point_plan(tree: AdaptiveTree, *, is_src: bool) -> _LeafPointPlan:
    """Build non-empty leaf ordering and CSR point offsets for P2M or L2P."""
    starts = tree.src_start if is_src else tree.tgt_start
    ends = tree.src_end if is_src else tree.tgt_end
    n_pts = tree.n_src if is_src else tree.n_tgt

    lf = tree.leaf_boxes
    ne_boxes = lf[(ends[lf] - starts[lf]) > 0]
    if ne_boxes.size == 0:
        ef = np.zeros(0, dtype=np.float64)
        return _LeafPointPlan(
            leaf_boxes=np.zeros(0, dtype=np.int32),
            offsets=np.zeros(1, dtype=np.int32), cx=ef, cy=ef, cz=ef, inv_h=ef,
            inv_r=ef, is_contiguous=True, gather_idx=None,
            min_leaf_level=max(1, int(tree.max_depth)),
        )

    ne_boxes = np.ascontiguousarray(
        ne_boxes[np.argsort(starts[ne_boxes], kind="mergesort")], dtype=np.int32
    )
    s0, e0 = starts[ne_boxes], ends[ne_boxes]
    offsets = np.zeros(ne_boxes.size + 1, dtype=np.int32)
    np.cumsum(e0 - s0, out=offsets[1:])

    is_contig = (
        int(s0[0]) == 0 and int(e0[-1]) == n_pts and bool(np.all(s0[1:] == e0[:-1]))
    )
    gather_idx: np.ndarray | None = None
    if not is_contig:
        gather_idx = np.ascontiguousarray(
            np.concatenate(
                [
                    np.arange(int(a), int(b), dtype=np.int32)
                    for a, b in zip(s0, e0, strict=True)
                ]
            ),
            dtype=np.int32,
        )

    lv = tree.level[ne_boxes].astype(np.int64)
    inv_h = np.ascontiguousarray(
        np.ldexp(1.0, lv) / tree.root_extent, dtype=np.float64
    )
    cz = (
        np.ascontiguousarray(tree.centers[ne_boxes, 2], dtype=np.float64)
        if tree.dim == 3
        else np.zeros(ne_boxes.size, dtype=np.float64)
    )
    return _LeafPointPlan(
        leaf_boxes=ne_boxes, offsets=offsets,
        cx=np.ascontiguousarray(tree.centers[ne_boxes, 0], dtype=np.float64),
        cy=np.ascontiguousarray(tree.centers[ne_boxes, 1], dtype=np.float64),
        cz=cz, inv_h=inv_h,
        inv_r=np.ascontiguousarray(2.0 * inv_h, dtype=np.float64),
        is_contiguous=is_contig, gather_idx=gather_idx,
        min_leaf_level=int(np.min(lv)),
    )


@dataclass(frozen=True)
class _AdaptiveTilePlan:
    """Precomputed 16-wide SIMD tile layout and List-1 CSR neighbor tiles."""

    dim: int
    n_stiles: int
    n_ttiles: int
    sx_t: np.ndarray
    sy_t: np.ndarray
    sz_t: np.ndarray
    stile_src_idx: np.ndarray
    stile_valid: np.ndarray
    tx_t: np.ndarray
    ty_t: np.ndarray
    tz_t: np.ndarray
    ttile_tgt_idx: np.ndarray
    ttile_valid_mask: np.ndarray
    ttile_is_contiguous: bool
    leaf_stile_start: np.ndarray
    leaf_stile_end: np.ndarray
    leaf_ttile_start: np.ndarray
    leaf_ttile_end: np.ndarray
    ttile_to_leaf: np.ndarray
    l1_offs: np.ndarray
    l1_nbrs: np.ndarray
    box_cx: np.ndarray
    box_cy: np.ndarray
    box_cz: np.ndarray
    box_inv_h: np.ndarray
    box_r: np.ndarray
    src_leaf_plan: _LeafPointPlan
    tgt_leaf_plan: _LeafPointPlan
    min_leaf_level: int


@dataclass(frozen=True)
class _List34TilePlan:
    """Cached List-3/List-4 M2P/P2L and P2P-fallback tile plan."""

    l3_m2p_offs: np.ndarray
    l3_m2p_sboxes: np.ndarray
    l3_has_m2p: bool
    l3_p2p_offs: np.ndarray
    l3_p2p_stiles: np.ndarray
    l3_extra_sx: np.ndarray
    l3_extra_sy: np.ndarray
    l3_extra_sz: np.ndarray
    l3_extra_src_idx: np.ndarray
    l3_extra_valid: np.ndarray
    l3_has_p2p: bool
    l4_p2p_offs: np.ndarray
    l4_p2p_stiles: np.ndarray
    l4_has_p2p: bool
    l4_p2l_tboxes: np.ndarray
    l4_p2l_cx: np.ndarray
    l4_p2l_cy: np.ndarray
    l4_p2l_cz: np.ndarray
    l4_p2l_inv_h: np.ndarray
    l4_p2l_r: np.ndarray
    l4_p2l_offs: np.ndarray
    l4_p2l_stiles: np.ndarray
    l4_has_p2l: bool


def _concat_i32(chunks: list[np.ndarray]) -> np.ndarray:
    """Concatenate a possibly empty list of 1D ``int32`` chunks."""
    if not chunks:
        return np.zeros(0, dtype=np.int32)
    if len(chunks) == 1:
        return np.ascontiguousarray(chunks[0], dtype=np.int32)
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.int32)


def _finalize_ttile_csr(
    n_tt: int, by_ta: list[np.ndarray | None]
) -> tuple[np.ndarray, np.ndarray]:
    """Convert per-target-tile arrays into CSR ``(offs, vals)``."""
    offs = np.zeros(n_tt + 1, dtype=np.int32)
    chunks: list[np.ndarray] = []
    for ta, arr in enumerate(by_ta):
        if arr is not None:
            offs[ta + 1] = arr.size
            chunks.append(arr)
    np.cumsum(offs, out=offs)
    return offs, _concat_i32(chunks)


def _pack_box_ranges_to_tiles(
    dim: int,
    coords_soa: np.ndarray,
    boxes: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    tile_w: int = 16,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
]:
    """Pack a sequence of box point ranges into fixed-width ``tile_w`` tiles."""
    counts = ends[boxes] - starts[boxes]
    n_tiles_per = (counts + (tile_w - 1)) // tile_w
    t_starts = np.zeros(boxes.size + 1, dtype=np.int32)
    np.cumsum(n_tiles_per, out=t_starts[1:])
    n_tiles = int(t_starts[-1])

    if n_tiles == 0:
        z0 = np.zeros((0, tile_w), dtype=np.float64)
        return (
            z0, z0, z0, np.zeros((0, tile_w), dtype=np.int32),
            np.zeros((0, tile_w), dtype=bool), t_starts[:-1], t_starts[1:],
            np.zeros(0, dtype=np.int32),
        )

    pt_idx = np.zeros((n_tiles, tile_w), dtype=np.int32)
    valid = np.zeros((n_tiles, tile_w), dtype=bool)
    tile_owner = np.empty(n_tiles, dtype=np.int32)

    cur_t = 0
    for bi_pos in range(int(boxes.size)):
        b = int(boxes[bi_pos])
        p0, p1, nt_b = int(starts[b]), int(ends[b]), int(n_tiles_per[bi_pos])
        for lt in range(nt_b):
            t_id = cur_t + lt
            tile_owner[t_id] = b
            a = p0 + lt * tile_w
            k = min(a + tile_w, p1) - a
            pt_idx[t_id, :k] = np.arange(a, a + k, dtype=np.int32)
            valid[t_id, :k] = True
            if k < tile_w:
                # Pad with first valid point so well-separated distances stay > 0.
                pt_idx[t_id, k:] = a
        cur_t += nt_b

    x_t = np.ascontiguousarray(coords_soa[0, pt_idx], dtype=np.float64)
    y_t = np.ascontiguousarray(coords_soa[1, pt_idx], dtype=np.float64)
    z_t = (
        np.ascontiguousarray(coords_soa[2, pt_idx], dtype=np.float64)
        if dim == 3
        else np.zeros((n_tiles, tile_w), dtype=np.float64)
    )
    return x_t, y_t, z_t, pt_idx, valid, t_starts[:-1], t_starts[1:], tile_owner


def _collect_tile_ranges(
    boxes: np.ndarray, ls: int, le: int, t_start: np.ndarray, t_end: np.ndarray
) -> list[np.ndarray]:
    """Collect non-empty ``arange(t_start[b], t_end[b])`` for ``boxes[ls:le]``."""
    out: list[np.ndarray] = []
    for k in range(ls, le):
        sb = int(boxes[k])
        s0, s1 = int(t_start[sb]), int(t_end[sb])
        if s1 > s0:
            out.append(np.arange(s0, s1, dtype=np.int32))
    return out


def _build_tile_plan(tree: AdaptiveTree) -> _AdaptiveTilePlan:
    """Construct the cached 16-wide tile layout and List-1 neighbor table."""
    src_lp = _build_leaf_point_plan(tree, is_src=True)
    tgt_lp = _build_leaf_point_plan(tree, is_src=False)
    nb, w = tree.n_boxes, 16

    sx_t, sy_t, sz_t, s_idx, s_val_b, st_s, st_e, _ = _pack_box_ranges_to_tiles(
        tree.dim, tree.src_soa, src_lp.leaf_boxes, tree.src_start, tree.src_end, w
    )
    leaf_stile_start = np.zeros(nb, dtype=np.int32)
    leaf_stile_end = np.zeros(nb, dtype=np.int32)
    if src_lp.leaf_boxes.size > 0:
        leaf_stile_start[src_lp.leaf_boxes] = st_s
        leaf_stile_end[src_lp.leaf_boxes] = st_e

    tx_t, ty_t, tz_t, t_idx, t_val_b, tt_s, tt_e, t_owner = (
        _pack_box_ranges_to_tiles(
            tree.dim, tree.tgt_soa, tgt_lp.leaf_boxes, tree.tgt_start,
            tree.tgt_end, w,
        )
    )
    leaf_ttile_start = np.zeros(nb, dtype=np.int32)
    leaf_ttile_end = np.zeros(nb, dtype=np.int32)
    if tgt_lp.leaf_boxes.size > 0:
        leaf_ttile_start[tgt_lp.leaf_boxes] = tt_s
        leaf_ttile_end[tgt_lp.leaf_boxes] = tt_e

    n_tt = int(tx_t.shape[0])
    l1_by_ta: list[np.ndarray | None] = [None] * n_tt
    for bi_pos, b_val in enumerate(tgt_lp.leaf_boxes):
        b = int(b_val)
        nbrs = _collect_tile_ranges(
            tree.list1_boxes, int(tree.list1_offsets[b]),
            int(tree.list1_offsets[b + 1]), leaf_stile_start, leaf_stile_end,
        )
        if nbrs:
            flat_b = _concat_i32(nbrs)
            for ta in range(int(tt_s[bi_pos]), int(tt_e[bi_pos])):
                l1_by_ta[ta] = flat_b
    l1_offs, l1_nbrs = _finalize_ttile_csr(n_tt, l1_by_ta)

    h_all = tree.root_extent / np.ldexp(1.0, tree.level.astype(np.int64))
    box_cz = (
        np.ascontiguousarray(tree.centers[:, 2], dtype=np.float64)
        if tree.dim == 3
        else np.zeros(nb, dtype=np.float64)
    )
    return _AdaptiveTilePlan(
        dim=tree.dim, n_stiles=int(sx_t.shape[0]), n_ttiles=n_tt,
        sx_t=sx_t, sy_t=sy_t, sz_t=sz_t, stile_src_idx=s_idx,
        stile_valid=np.ascontiguousarray(s_val_b.astype(np.float64)),
        tx_t=tx_t, ty_t=ty_t, tz_t=tz_t, ttile_tgt_idx=t_idx,
        ttile_valid_mask=t_val_b, ttile_is_contiguous=tgt_lp.is_contiguous,
        leaf_stile_start=leaf_stile_start, leaf_stile_end=leaf_stile_end,
        leaf_ttile_start=leaf_ttile_start, leaf_ttile_end=leaf_ttile_end,
        ttile_to_leaf=t_owner, l1_offs=l1_offs, l1_nbrs=l1_nbrs,
        box_cx=np.ascontiguousarray(tree.centers[:, 0], dtype=np.float64),
        box_cy=np.ascontiguousarray(tree.centers[:, 1], dtype=np.float64),
        box_cz=box_cz, box_inv_h=np.ascontiguousarray(1.0 / h_all, dtype=np.float64),
        box_r=np.ascontiguousarray(0.5 * h_all, dtype=np.float64),
        src_leaf_plan=src_lp, tgt_leaf_plan=tgt_lp,
        min_leaf_level=min(src_lp.min_leaf_level, tgt_lp.min_leaf_level),
    )


def _build_list34_tile_plan(
    tree: AdaptiveTree, plan: _AdaptiveTilePlan, l3_th: int, l4_th: int
) -> _List34TilePlan:
    """Split List-3 and List-4 into M2P/P2L and P2P-fallback tile schedules."""
    n_tt, w = plan.n_ttiles, 16

    l3_m2p_by_ta: list[np.ndarray | None] = [None] * n_tt
    l3_p2p_box_ids: list[int] = []
    l3_p2p_box_map: dict[int, int] = {}
    l3_p2p_per_leaf: dict[int, list[int]] = {}
    if tree.list3_boxes.size > 0:
        for b_val in plan.tgt_leaf_plan.leaf_boxes:
            b = int(b_val)
            m2p_s: list[int] = []
            p2p_s: list[int] = []
            for k in range(
                int(tree.list3_offsets[b]), int(tree.list3_offsets[b + 1])
            ):
                s = int(tree.list3_boxes[k])
                ns_s = int(tree.src_end[s] - tree.src_start[s])
                if ns_s <= 0:
                    continue
                if ns_s <= l3_th:
                    p2p_s.append(s)
                    if s not in l3_p2p_box_map:
                        l3_p2p_box_map[s] = len(l3_p2p_box_ids)
                        l3_p2p_box_ids.append(s)
                else:
                    m2p_s.append(s)
            if m2p_s:
                arr_m = np.asarray(m2p_s, dtype=np.int32)
                for ta in range(
                    int(plan.leaf_ttile_start[b]), int(plan.leaf_ttile_end[b])
                ):
                    l3_m2p_by_ta[ta] = arr_m
            if p2p_s:
                l3_p2p_per_leaf[b] = p2p_s
    l3_m2p_offs, l3_m2p_sboxes = _finalize_ttile_csr(n_tt, l3_m2p_by_ta)

    if l3_p2p_box_ids:
        ex_sx, ex_sy, ex_sz, ex_idx, ex_val_b, ex_ts, ex_te, _ = (
            _pack_box_ranges_to_tiles(
                tree.dim, tree.src_soa, np.asarray(l3_p2p_box_ids, dtype=np.int32),
                tree.src_start, tree.src_end, w,
            )
        )
        ex_val = np.ascontiguousarray(ex_val_b.astype(np.float64))
        l3_p2p_by_ta: list[np.ndarray | None] = [None] * n_tt
        for b, s_list in l3_p2p_per_leaf.items():
            flat_b = _concat_i32(
                [
                    np.arange(
                        int(ex_ts[l3_p2p_box_map[s]]), int(ex_te[l3_p2p_box_map[s]]),
                        dtype=np.int32,
                    )
                    for s in s_list
                ]
            )
            for ta in range(
                int(plan.leaf_ttile_start[b]), int(plan.leaf_ttile_end[b])
            ):
                l3_p2p_by_ta[ta] = flat_b
        l3_p2p_offs, l3_p2p_stiles = _finalize_ttile_csr(n_tt, l3_p2p_by_ta)
    else:
        z0 = np.zeros((0, w), dtype=np.float64)
        ex_sx = ex_sy = ex_sz = ex_val = z0
        ex_idx = np.zeros((0, w), dtype=np.int32)
        l3_p2p_offs = np.zeros(n_tt + 1, dtype=np.int32)
        l3_p2p_stiles = np.zeros(0, dtype=np.int32)

    l4_p2p_by_ta: list[np.ndarray | None] = [None] * n_tt
    l4_p2l_boxes: list[int] = []
    l4_p2l_counts: list[int] = []
    l4_p2l_chunks: list[np.ndarray] = []
    if tree.list4_boxes.size > 0:
        for b in range(tree.n_boxes):
            ls, le = int(tree.list4_offsets[b]), int(tree.list4_offsets[b + 1])
            if le <= ls:
                continue
            tiles_b = _collect_tile_ranges(
                tree.list4_boxes, ls, le, plan.leaf_stile_start, plan.leaf_stile_end
            )
            if not tiles_b:
                continue
            flat_b = _concat_i32(tiles_b)
            if (
                int(tree.is_leaf[b])
                and int(tree.tgt_end[b] - tree.tgt_start[b]) <= l4_th
            ):
                for ta in range(
                    int(plan.leaf_ttile_start[b]), int(plan.leaf_ttile_end[b])
                ):
                    l4_p2p_by_ta[ta] = flat_b
            else:
                l4_p2l_boxes.append(b)
                l4_p2l_counts.append(int(flat_b.size))
                l4_p2l_chunks.append(flat_b)
    l4_p2p_offs, l4_p2p_stiles = _finalize_ttile_csr(n_tt, l4_p2p_by_ta)

    l4_tb = np.asarray(l4_p2l_boxes, dtype=np.int32)
    l4_p2l_offs = np.zeros(l4_tb.size + 1, dtype=np.int32)
    if l4_p2l_counts:
        np.cumsum(np.asarray(l4_p2l_counts, dtype=np.int32), out=l4_p2l_offs[1:])
    l4_p2l_stiles = _concat_i32(l4_p2l_chunks)
    if l4_tb.size > 0:
        l4_cx, l4_cy, l4_cz, l4_ih, l4_r = (
            np.ascontiguousarray(arr[l4_tb])
            for arr in (
                plan.box_cx, plan.box_cy, plan.box_cz, plan.box_inv_h, plan.box_r,
            )
        )
    else:
        ef = np.zeros(0, dtype=np.float64)
        l4_cx = l4_cy = l4_cz = l4_ih = l4_r = ef

    return _List34TilePlan(
        l3_m2p_offs=l3_m2p_offs, l3_m2p_sboxes=l3_m2p_sboxes,
        l3_has_m2p=bool(l3_m2p_sboxes.size > 0), l3_p2p_offs=l3_p2p_offs,
        l3_p2p_stiles=l3_p2p_stiles, l3_extra_sx=ex_sx, l3_extra_sy=ex_sy,
        l3_extra_sz=ex_sz, l3_extra_src_idx=ex_idx, l3_extra_valid=ex_val,
        l3_has_p2p=bool(l3_p2p_stiles.size > 0), l4_p2p_offs=l4_p2p_offs,
        l4_p2p_stiles=l4_p2p_stiles, l4_has_p2p=bool(l4_p2p_stiles.size > 0),
        l4_p2l_tboxes=l4_tb, l4_p2l_cx=l4_cx, l4_p2l_cy=l4_cy, l4_p2l_cz=l4_cz,
        l4_p2l_inv_h=l4_ih, l4_p2l_r=l4_r, l4_p2l_offs=l4_p2l_offs,
        l4_p2l_stiles=l4_p2l_stiles, l4_has_p2l=bool(l4_tb.size > 0),
    )


def _unpack_tiled_into_1d(
    out_1d: np.ndarray, tiled: np.ndarray, plan: _AdaptiveTilePlan
) -> None:
    """Add valid slots of ``tiled (n_ttiles, 16)`` into ``out_1d (n_tgt,)``."""
    if plan.n_ttiles == 0:
        return
    if plan.ttile_is_contiguous:
        out_1d[:] += tiled[plan.ttile_valid_mask]
    else:
        out_1d[plan.ttile_tgt_idx[plan.ttile_valid_mask]] += tiled[
            plan.ttile_valid_mask
        ]


def _bind_lap2d_unpadded_p2p(
    tree: AdaptiveTree,
    pairs: list[tuple[int, list[int]]],
    *,
    scale: float,
    has_chg: bool,
    has_dip: bool,
) -> dict[str, Any] | None:
    """Build a load-balanced unpadded streaming 2D Laplace P2P binding."""
    active: list[tuple[int, np.ndarray, int]] = []
    for b, s_list in pairs:
        nt_b = int(tree.tgt_end[b]) - int(tree.tgt_start[b])
        if nt_b <= 0 or not s_list:
            continue
        chunks = [
            np.arange(int(tree.src_start[s]), int(tree.src_end[s]), dtype=np.int32)
            for s in s_list
            if int(tree.src_end[s]) > int(tree.src_start[s])
        ]
        if chunks:
            s_idx_b = _concat_i32(chunks)
            active.append((b, s_idx_b, nt_b * int(s_idx_b.size)))
    if not active:
        return None

    from loopty import Rows

    af_k = _get_adaptive_kernels_mod()
    works = np.asarray([w for _, _, w in active], dtype=np.int64)
    desc = np.argsort(-works, kind="stable")
    bal = np.concatenate([desc[r::4] for r in range(4)])

    t_offs = np.zeros(bal.size + 1, dtype=np.int64)
    s_offs = np.zeros(bal.size + 1, dtype=np.int64)
    t_chunks: list[np.ndarray] = []
    s_chunks: list[np.ndarray] = []
    for pos, idx in enumerate(bal):
        b, s_idx_b, _ = active[int(idx)]
        t_arr = np.arange(
            int(tree.tgt_start[b]), int(tree.tgt_end[b]), dtype=np.int32
        )
        t_chunks.append(t_arr)
        s_chunks.append(s_idx_b)
        t_offs[pos + 1] = t_offs[pos] + t_arr.size
        s_offs[pos + 1] = s_offs[pos] + s_idx_b.size

    tgt_idx, src_idx = _concat_i32(t_chunks), _concat_i32(s_chunks)
    tx_v = np.ascontiguousarray(tree.tgt_soa[0, tgt_idx], dtype=np.float64)
    ty_v = np.ascontiguousarray(tree.tgt_soa[1, tgt_idx], dtype=np.float64)
    sx_v = np.ascontiguousarray(tree.src_soa[0, src_idx], dtype=np.float64)
    sy_v = np.ascontiguousarray(tree.src_soa[1, src_idx], dtype=np.float64)
    q_v, dx_v, dy_v = (np.zeros(src_idx.size, dtype=np.float64) for _ in range(3))
    pot_v, gx_v, gy_v = (np.zeros(tgt_idx.size, dtype=np.float64) for _ in range(3))

    use_par = int(bal.size) >= 4 and int(works.sum()) >= 16384
    if has_chg and not has_dip:
        kn = af_k.native_c_adaptive_fmm_kernel(
            "list1_p2p_2d_laplace_chg_pg2", "<f8", parallel=use_par
        )
        bound = kn.bind(
            Rows(tx_v, offsets=t_offs), Rows(ty_v, offsets=t_offs),
            Rows(sx_v, offsets=s_offs), Rows(sy_v, offsets=s_offs),
            Rows(q_v, offsets=s_offs), float(scale), Rows(pot_v, offsets=t_offs),
            Rows(gx_v, offsets=t_offs), Rows(gy_v, offsets=t_offs),
        )
    else:
        kn = af_k.native_c_adaptive_fmm_kernel(
            "list1_p2p_2d_laplace_full", "<f8", parallel=use_par
        )
        bound = kn.bind(
            Rows(tx_v, offsets=t_offs), Rows(ty_v, offsets=t_offs),
            Rows(sx_v, offsets=s_offs), Rows(sy_v, offsets=s_offs),
            Rows(q_v, offsets=s_offs), Rows(dx_v, offsets=s_offs),
            Rows(dy_v, offsets=s_offs), float(scale), 1.0 if has_chg else 0.0,
            1.0 if has_dip else 0.0, Rows(pot_v, offsets=t_offs),
            Rows(gx_v, offsets=t_offs), Rows(gy_v, offsets=t_offs),
        )
    return {
        "tgt_idx": tgt_idx, "src_idx": src_idx, "q_v": q_v, "dx_v": dx_v,
        "dy_v": dy_v, "pot_v": pot_v, "gx_v": gx_v, "gy_v": gy_v, "bound": bound,
    }


def _bind_tiled_p2p_stage(
    dim: int, kappa: float, scale: float, has_chg: bool, has_dip: bool,
    tx_t: np.ndarray, ty_t: np.ndarray, tz_t: np.ndarray,
    sx_t: np.ndarray, sy_t: np.ndarray, sz_t: np.ndarray,
    q_t: np.ndarray, dx_t: np.ndarray, dy_t: np.ndarray, dz_t: np.ndarray,
    nbr_offs: np.ndarray, nbr_tiles: np.ndarray, max_dist: float,
    pot_t: np.ndarray, gx_t: np.ndarray, gy_t: np.ndarray, gz_t: np.ndarray,
) -> Any:
    """Bind one 16x16 tiled SIMD P2P stage to persistent workspace buffers."""
    del dim
    if nbr_tiles.size == 0 or tx_t.shape[0] == 0:
        return None
    from loopty import Rows

    af_k = _get_adaptive_kernels_mod()
    nbr_rows = Rows(
        np.ascontiguousarray(nbr_tiles, dtype=np.int32),
        offsets=np.ascontiguousarray(nbr_offs, dtype=np.int64),
    )
    chg_only = has_chg and not has_dip
    if kappa == 0.0:
        kind = (
            "list1_p2p_3d_laplace_chg_pg2"
            if chg_only
            else "list1_p2p_3d_laplace_full"
        )
        n_sq, neg_k_sc = 6, 0.0
    else:
        n_sq = af_k.select_yukawa_squaring_steps(kappa * max(max_dist, 1.0))
        if n_sq is not None and n_sq > 0:
            neg_k_sc = -kappa / float(1 << n_sq)
            kind = (
                "list1_p2p_3d_yukawa_ss_chg_pg2"
                if chg_only
                else "list1_p2p_3d_yukawa_ss_full"
            )
        else:
            n_sq, neg_k_sc, chg_only = 6, 0.0, False
            kind = "list1_p2p_3d_yukawa_exact_full"

    kn = af_k.native_c_adaptive_fmm_kernel(kind, "<f8", n_sq=int(n_sq))
    if chg_only:
        return kn.bind(
            tx_t, ty_t, tz_t, sx_t, sy_t, sz_t, q_t, nbr_rows, float(kappa),
            float(neg_k_sc), float(scale), pot_t, gx_t, gy_t, gz_t,
        )
    return kn.bind(
        tx_t, ty_t, tz_t, sx_t, sy_t, sz_t, q_t, dx_t, dy_t, dz_t, nbr_rows,
        float(kappa), float(neg_k_sc), float(scale), 1.0 if has_chg else 0.0,
        1.0 if has_dip else 0.0, pot_t, gx_t, gy_t, gz_t,
    )
