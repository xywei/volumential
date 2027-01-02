# SPDX-License-Identifier: MIT
"""Public adaptive tree builder (Loopty LIR StageBundle) and direct O(N^2) eval."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm._numpy_eval import _direct_eval_numpy
from volumential.fmm.adaptive_native_fmm.runtime import (
    _get_adaptive_kernels_mod,
    _resolve_backend,
)
from volumential.fmm.adaptive_native_fmm.types import (
    AdaptiveKernelKind,
    KernelNormalization,
    _infer_coord_dtype,
    _kernel_scale,
    _normalize_densities,
    _resolve_output_dtype,
    _validate_kernel_params,
)
from volumential.tree.adaptive import (
    AdaptiveBackendMode,
    AdaptiveTree,
    build_3d_cone_plans as _build_3d_cone_plans,  # noqa: F401
    build_adaptive_tree_numpy as _build_adaptive_tree_numpy,
)
from volumential.tree.geometry import (
    PointsLayout,
    compute_bounding_cube,
    normalize_points as _normalize_points,
)


class _ArenaBudget:
    """Explicit byte-budget tracker raising :class:`MemoryError` on overflow."""

    def __init__(self, limit_bytes: int) -> None:
        self.limit = int(limit_bytes) if int(limit_bytes) > 0 else (2 << 30)
        self.used = self.peak = 0

    def alloc(self, shape: Any, dtype: Any, *, zero: bool = False) -> np.ndarray:
        """Allocate a contiguous NumPy array within the remaining budget."""
        dt = np.dtype(dtype)
        nbytes = max(1, int(np.prod(shape)) * dt.itemsize)
        if self.used + nbytes > self.limit:
            raise MemoryError(
                f"Adaptive tree exceeded max_memory_bytes={self.limit}"
            )
        arr = np.zeros(shape, dtype=dt) if zero else np.empty(shape, dtype=dt)
        self.used += nbytes
        self.peak = max(self.peak, self.used)
        return arr

    def free(self, *arrs: np.ndarray | None) -> None:
        """Release accounted bytes for one or more temporary arrays."""
        for arr in arrs:
            if arr is not None:
                self.used = max(0, self.used - max(1, int(arr.nbytes)))


def _grow_array(budget: _ArenaBudget, arr: np.ndarray, new_cap: int) -> np.ndarray:
    """Grow axis-0 of *arr* to *new_cap* under *budget*."""
    out = budget.alloc((new_cap, *arr.shape[1:]), arr.dtype)
    out[: arr.shape[0]] = arr
    budget.free(arr)
    return out


def _build_empty_adaptive_tree(
    dim: int, src: np.ndarray, tgt: np.ndarray | None, *, backend: str
) -> AdaptiveTree:
    """Construct a valid zero-box :class:`AdaptiveTree` for empty inputs."""
    same = tgt is None
    tgt_use = src if same else tgt
    assert tgt_use is not None
    n_src, n_tgt = int(src.shape[1]), int(tgt_use.shape[1])
    pts_ref = src if n_src > 0 else (tgt_use if n_tgt > 0 else None)
    center, extent = (
        compute_bounding_cube(pts_ref, None, pad_rel=1.0e-9, min_extent=1.0, axis=1)
        if pts_ref is not None
        else (np.zeros(dim, dtype=np.float64), 1.0)
    )
    src_perm = np.arange(n_src, dtype=np.int32)
    src_soa = np.ascontiguousarray(src, dtype=np.float64)
    tgt_perm = src_perm if same else np.arange(n_tgt, dtype=np.int32)
    tgt_soa = src_soa if same else np.ascontiguousarray(tgt_use, dtype=np.float64)
    ei = lambda: np.zeros(0, dtype=np.int32)  # noqa: E731
    zo = lambda: np.zeros(1, dtype=np.int32)  # noqa: E731
    return AdaptiveTree(
        dim, same, n_src, n_tgt, 0, 0, 0, np.ascontiguousarray(center, np.float64),
        float(extent), ei(), ei(), np.zeros((0, 4 if dim == 2 else 8), np.int32),
        np.zeros(0, np.uint8), np.zeros((0, dim), np.int32),
        np.zeros((0, dim), np.float64), np.zeros(2, np.int32), ei(), ei(), ei(),
        ei(), ei(), src_perm, src_perm.copy(), tgt_perm, tgt_perm.copy(),
        src_soa, tgt_soa, zo(), ei(), zo(), ei(), zo(), ei(), zo(), ei(),
        0.0, 0.0, 0, backend,
    )


def _build_adaptive_tree_lir(
    dim: int, src: np.ndarray, tgt: np.ndarray | None, center: np.ndarray,
    extent: float, max_leaf_size: int, max_level: int, max_memory_bytes: int,
) -> AdaptiveTree:
    """Build an adaptive 2D/3D tree and Lists 1--4 via Loopty LIR StageBundle."""
    t0 = time.perf_counter()
    af_k = _get_adaptive_kernels_mod()
    bundle = af_k.get_adaptive_lir_bundle()
    if bundle is None:
        return _build_adaptive_tree_numpy(
            dim, src, tgt, center, extent, max_leaf_size, max_level
        )
    same = tgt is None
    n_src = int(src.shape[1])
    n_tgt = n_src if same else int(tgt.shape[1])  # type: ignore[union-attr]
    n_ch, budget = (4 if dim == 2 else 8), _ArenaBudget(max_memory_bytes)

    sx = np.ascontiguousarray(src[0], np.float64)
    sy = np.ascontiguousarray(src[1], np.float64)
    sz = np.ascontiguousarray(src[2], np.float64) if dim == 3 else sx
    if same:
        tx = ty = tz = np.zeros(1, np.float64)
    else:
        assert tgt is not None
        tx = np.ascontiguousarray(tgt[0], np.float64)
        ty = np.ascontiguousarray(tgt[1], np.float64)
        tz = np.ascontiguousarray(tgt[2], np.float64) if dim == 3 else tx

    cap = max(256, (n_src // max(1, max_leaf_size)) * 3 + 64)
    parent, level, is_leaf, ix, iy, iz, src_start, src_end, tgt_start, tgt_end = (
        budget.alloc((cap,), np.int32) for _ in range(10)
    )
    children = budget.alloc((cap, n_ch), np.int32)
    cx, cy, cz = (budget.alloc((cap,), np.float64) for _ in range(3))

    src_perm = budget.alloc((n_src,), np.int32)
    src_perm[:] = np.arange(n_src, dtype=np.int32)
    src_inv_perm = budget.alloc((n_src,), np.int32)
    tmp_src = budget.alloc((n_src,), np.int32)
    if same:
        tgt_perm, tgt_inv_perm, tmp_tgt = (
            np.zeros(1, np.int32), src_inv_perm, np.zeros(1, np.int32)
        )
    else:
        tgt_perm = budget.alloc((n_tgt,), np.int32)
        tgt_perm[:] = np.arange(n_tgt, dtype=np.int32)
        tgt_inv_perm = budget.alloc((n_tgt,), np.int32)
        tmp_tgt = budget.alloc((n_tgt,), np.int32)

    parent[0], level[0], is_leaf[0], children[0, :] = -1, 0, 0, -1
    ix[0] = iy[0] = iz[0] = 0
    cx[0], cy[0], cz[0] = (
        float(center[0]), float(center[1]), float(center[2]) if dim == 3 else 0.0
    )
    src_start[0], src_end[0], tgt_start[0], tgt_end[0] = 0, n_src, 0, n_tgt

    lvl_starts, actual_max_depth, n_boxes = [0, 1], 0, 1
    st_part = bundle["tree_level_partition"]
    st_pop = bundle["tree_populate_children"]
    st_gather = bundle["tree_gather_soa"]
    st_col, st_lists = bundle["tree_colleagues_pass"], bundle["tree_lists1234_pass"]

    for lv in range(max_level + 1):
        b0, b1 = lvl_starts[lv], lvl_starts[lv + 1]
        n_lv = b1 - b0
        if n_lv == 0:
            break
        actual_max_depth = lv
        if lv == max_level:
            is_leaf[b0:b1] = 1
            lvl_starts.append(b1)
            break
        ch_s0, ch_ns, ch_t0, ch_nt = (
            budget.alloc((n_lv, n_ch), np.int32, zero=True) for _ in range(4)
        )
        n_act = budget.alloc((n_lv,), np.int32, zero=True)
        st_part(
            dim, n_ch, b0, int(same), max_leaf_size, cx, cy, cz, src_start, src_end,
            tgt_start, tgt_end, is_leaf, sx, sy, sz, tx, ty, tz, src_perm, tmp_src,
            tgt_perm, tmp_tgt, ch_s0, ch_ns, ch_t0, ch_nt, n_act,
        )
        child_base = np.zeros(n_lv, dtype=np.int32)
        if n_lv > 1:
            np.cumsum(n_act[:-1], out=child_base[1:])
        next_cnt = int(child_base[-1]) + int(n_act[-1])
        if next_cnt == 0:
            budget.free(ch_s0, ch_ns, ch_t0, ch_nt, n_act)
            lvl_starts.append(b1)
            break
        needed = b1 + next_cnt
        if needed > cap:
            while cap < needed:
                cap *= 2
            (
                parent, level, children, is_leaf, ix, iy, iz, cx, cy, cz,
                src_start, src_end, tgt_start, tgt_end,
            ) = [
                _grow_array(budget, a, cap)
                for a in (
                    parent, level, children, is_leaf, ix, iy, iz, cx, cy, cz,
                    src_start, src_end, tgt_start, tgt_end,
                )
            ]
        st_pop(
            dim, n_ch, lv, b0, b1, 0.5 * (extent / float(1 << (lv + 1))), child_base,
            n_act, ch_s0, ch_ns, ch_t0, ch_nt, parent, level, children, is_leaf, ix,
            iy, iz, cx, cy, cz, src_start, src_end, tgt_start, tgt_end,
        )
        n_boxes = needed
        lvl_starts.append(n_boxes)
        budget.free(ch_s0, ch_ns, ch_t0, ch_nt, n_act)

    budget.free(tmp_src, None if same else tmp_tgt)
    nb = n_boxes
    (
        parent, level, children, is_leaf_i32, ix_s, iy_s, iz_s, cx_s, cy_s, cz_s,
        src_start, src_end, tgt_start, tgt_end,
    ) = [
        np.ascontiguousarray(a[:nb])
        for a in (
            parent, level, children, is_leaf, ix, iy, iz, cx, cy, cz, src_start,
            src_end, tgt_start, tgt_end,
        )
    ]
    level_box_starts = np.asarray(lvl_starts[: actual_max_depth + 2], dtype=np.int32)
    leaf_boxes = np.ascontiguousarray(np.nonzero(is_leaf_i32)[0], dtype=np.int32)

    src_soa = budget.alloc((dim, n_src), np.float64)
    st_gather(
        dim, src_perm, sx, sy, sz, src_inv_perm, src_soa[0], src_soa[1],
        np.empty(n_src) if dim == 2 else src_soa[2],
    )
    if same:
        tgt_soa, tgt_perm_out = src_soa, src_perm
    else:
        tgt_soa = budget.alloc((dim, n_tgt), np.float64)
        st_gather(
            dim, tgt_perm, tx, ty, tz, tgt_inv_perm, tgt_soa[0], tgt_soa[1],
            np.empty(n_tgt) if dim == 2 else tgt_soa[2],
        )
        tgt_perm_out = tgt_perm
    t1 = time.perf_counter()

    col_offs = budget.alloc((nb + 1,), np.int32, zero=True)
    col_cnt = budget.alloc((nb,), np.int32, zero=True)
    col_ids = budget.alloc((max(1, nb * (9 if dim == 2 else 27)),), np.int32)
    col_offs[0], col_offs[1], col_cnt[0], col_ids[0], col_cursor = 0, 1, 1, 0, 1
    for lv in range(1, actual_max_depth + 1):
        b0, b1 = int(level_box_starts[lv]), int(level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        st_col(
            dim, n_ch, b0, b1 - b0, 0, parent, children, ix_s, iy_s, iz_s, col_offs,
            col_cnt, col_ids,
        )
        col_offs[b0] = col_cursor
        np.cumsum(col_cnt[b0:b1], out=col_offs[b0 + 1 : b1 + 1])
        col_offs[b0 + 1 : b1 + 1] += col_cursor
        col_cursor = int(col_offs[b1])
        st_col(
            dim, n_ch, b0, b1 - b0, 1, parent, children, ix_s, iy_s, iz_s, col_offs,
            col_cnt, col_ids,
        )

    c1, c2, c3, c4 = (budget.alloc((nb,), np.int32, zero=True) for _ in range(4))
    l1_o, l2_o, l3_o, l4_o = (
        budget.alloc((nb + 1,), np.int32, zero=True) for _ in range(4)
    )
    d4 = tuple(np.zeros(1, np.int32) for _ in range(4))
    pow2 = af_k.POW2_TABLE
    st_lists(
        dim, n_ch, 0, pow2, parent, level, children, is_leaf_i32, ix_s, iy_s, iz_s,
        src_start, src_end, tgt_start, tgt_end, col_offs, col_ids, c1, c2, c3, c4,
        l1_o, l2_o, l3_o, l4_o, *d4,
    )
    for c_arr, o_arr in ((c1, l1_o), (c2, l2_o), (c3, l3_o), (c4, l4_o)):
        np.cumsum(c_arr, out=o_arr[1:])
    nnz = tuple(int(o[nb]) for o in (l1_o, l2_o, l3_o, l4_o))
    budget.free(c1, c2, c3, c4)
    l_bufs = tuple(budget.alloc((max(1, n),), np.int32) for n in nnz)
    st_lists(
        dim, n_ch, 1, pow2, parent, level, children, is_leaf_i32, ix_s, iy_s, iz_s,
        src_start, src_end, tgt_start, tgt_end, col_offs, col_ids, c1, c2, c3, c4,
        l1_o, l2_o, l3_o, l4_o, *l_bufs,
    )
    budget.free(col_offs, col_cnt, col_ids)
    t2 = time.perf_counter()

    c_cols = (ix_s, iy_s, iz_s) if dim == 3 else (ix_s, iy_s)
    p_cols = (cx_s, cy_s, cz_s) if dim == 3 else (cx_s, cy_s)
    lb = [
        b[:n] if n > 0 else np.empty(0, np.int32)
        for b, n in zip(l_bufs, nnz, strict=True)
    ]
    return AdaptiveTree(
        dim, same, n_src, n_tgt, nb, int(leaf_boxes.size), actual_max_depth,
        np.ascontiguousarray(center, np.float64), float(extent), parent, level,
        children, np.ascontiguousarray(is_leaf_i32, np.uint8),
        np.ascontiguousarray(np.column_stack(c_cols), np.int32),
        np.ascontiguousarray(np.column_stack(p_cols), np.float64),
        level_box_starts, leaf_boxes, src_start, src_end, tgt_start, tgt_end,
        src_perm, src_inv_perm, tgt_perm_out, tgt_inv_perm, src_soa, tgt_soa,
        l1_o, lb[0], l2_o, lb[1], l3_o, lb[2], l4_o, lb[3],
        t1 - t0, t2 - t1, budget.peak, "c",
    )


def build_adaptive_tree(
    sources: Any, targets: Any | None = None, *, max_leaf_size: int = 80,
    max_level: int = 20, max_memory_bytes: int = 2 * 1024 * 1024 * 1024,
    backend: AdaptiveBackendMode = "auto", layout: PointsLayout = "auto",
) -> AdaptiveTree:
    """Build an adaptive 2D quadtree or 3D octree with Lists 1--4."""
    src, dim = _normalize_points(sources, layout=layout, name="sources")
    if src.size > 0 and not np.all(np.isfinite(src)):
        raise ValueError("sources must contain only finite coordinates")
    tgt: np.ndarray | None = None
    if targets is not None:
        tgt, _ = _normalize_points(targets, dim=dim, layout=layout, name="targets")
        if tgt.size > 0 and not np.all(np.isfinite(tgt)):
            raise ValueError("targets must contain only finite coordinates")
    if max_leaf_size < 1:
        raise ValueError(f"max_leaf_size must be >= 1, got {max_leaf_size!r}")
    if not (1 <= max_level <= 24):
        raise ValueError(f"max_level must lie in [1, 24], got {max_level!r}")

    resolved = _resolve_backend(backend)
    if src.shape[1] == 0 or (tgt is not None and tgt.shape[1] == 0):
        return _build_empty_adaptive_tree(dim, src, tgt, backend=resolved)
    center, extent = compute_bounding_cube(
        src, tgt, pad_rel=1.0e-9, min_extent=1.0, axis=1
    )
    if resolved == "numpy":
        return _build_adaptive_tree_numpy(
            dim, src, tgt, center, extent, int(max_leaf_size), int(max_level)
        )
    return _build_adaptive_tree_lir(
        dim, src, tgt, center, float(extent), int(max_leaf_size), int(max_level),
        int(max_memory_bytes),
    )


def adaptive_direct_eval(
    sources: Any, *, targets: Any | None = None, charges: Any | None = None,
    dipoles: Any | None = None, kernel: AdaptiveKernelKind = "laplace",
    kappa: float = 0.0, helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green", pg: int = 1,
    target_indices: Any | None = None, backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto", dtype: Any | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact Loopty AOT/LIR (or NumPy fallback) 2D/3D direct summation."""
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    kap_f, k_c = _validate_kernel_params(kernel, kappa, helmholtz_k)
    out_dt = _resolve_output_dtype(
        kernel, explicit_dtype=dtype,
        coord_dtype=_infer_coord_dtype(sources, targets), charges=charges,
        dipoles=dipoles,
    )
    src, dim = _normalize_points(sources, layout=layout, name="sources")
    if src.size > 0 and not np.all(np.isfinite(src)):
        raise ValueError("sources must contain only finite coordinates")
    tgt = (
        src
        if targets is None
        else _normalize_points(targets, dim=dim, layout=layout, name="targets")[0]
    )
    if targets is not None and tgt.size > 0 and not np.all(np.isfinite(tgt)):
        raise ValueError("targets must contain only finite coordinates")
    if target_indices is not None:
        idx_raw = np.asarray(target_indices)
        idx = idx_raw if idx_raw.dtype == np.bool_ else np.asarray(idx_raw, np.int64)
        tgt = np.ascontiguousarray(tgt[:, idx], dtype=np.float64)

    q_in, d_in, nd, squeezed = _normalize_densities(
        dim, int(src.shape[1]), charges, dipoles, is_complex=(kernel == "helmholtz")
    )
    sc = _kernel_scale(dim, kernel, normalization)
    resolved = _resolve_backend(backend)
    n_src, n_tgt = int(src.shape[1]), int(tgt.shape[1])
    if n_src == 0 or n_tgt == 0:
        pot = np.zeros((nd, n_tgt), dtype=out_dt)
        grad = np.zeros((nd, dim, n_tgt), dtype=out_dt) if pg == 2 else None
    elif resolved == "numpy":
        pot, grad = _direct_eval_numpy(
            dim, src, tgt, q_in, d_in, kernel, kap_f, k_c, sc, pg
        )
    else:
        from volumential.fmm.classical_kernels_native.scalar_fmm import (
            _direct_eval_c_core,
        )

        pot, grad, _ = _direct_eval_c_core(
            dim, src, tgt, q_in, d_in, nd=nd, kernel=kernel, kappa=kap_f,
            helmholtz_k=k_c, scale=sc, pg=pg,
        )
    if pot.dtype != out_dt:
        pot = np.ascontiguousarray(pot, dtype=out_dt)
    if grad is not None and grad.dtype != out_dt:
        grad = np.ascontiguousarray(grad, dtype=out_dt)
    return (
        (pot[0], grad[0] if grad is not None else None) if squeezed else (pot, grad)
    )
