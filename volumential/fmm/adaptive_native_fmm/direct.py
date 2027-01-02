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

    def grow(self, arr: np.ndarray, new_cap: int) -> np.ndarray:
        """Grow axis-0 of *arr* to *new_cap* under budget."""
        out = self.alloc((new_cap, *arr.shape[1:]), arr.dtype)
        out[: arr.shape[0]] = arr
        self.free(arr)
        return out


def _norm_finite_pts(
    pts: Any, *, dim: int | None = None, layout: PointsLayout, name: str
) -> tuple[np.ndarray, int]:
    """Normalize point cloud and check all entries are finite."""
    arr, d = _normalize_points(pts, dim=dim, layout=layout, name=name)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite coordinates")
    return arr, d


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
        if pts_ref is not None else (np.zeros(dim), 1.0)
    )
    src_perm = np.arange(n_src, dtype=np.int32)
    src_soa = np.ascontiguousarray(src, float)
    tgt_perm = src_perm if same else np.arange(n_tgt, dtype=np.int32)
    tgt_soa = src_soa if same else np.ascontiguousarray(tgt_use, float)
    ei = lambda: np.zeros(0, np.int32)  # noqa: E731
    zo = lambda: np.zeros(1, np.int32)  # noqa: E731
    return AdaptiveTree(
        dim, same, n_src, n_tgt, 0, 0, 0, np.ascontiguousarray(center, float),
        float(extent), ei(), ei(), np.zeros((0, 4 if dim == 2 else 8), np.int32),
        np.zeros(0, np.uint8), np.zeros((0, dim), np.int32),
        np.zeros((0, dim)), np.zeros(2, np.int32), ei(), ei(), ei(), ei(), ei(),
        src_perm, src_perm.copy(), tgt_perm, tgt_perm.copy(), src_soa, tgt_soa,
        zo(), ei(), zo(), ei(), zo(), ei(), zo(), ei(), 0.0, 0.0, 0, backend,
    )


def _build_adaptive_tree_lir(
    dim: int, src: np.ndarray, tgt: np.ndarray | None, center: np.ndarray,
    extent: float, max_leaf_size: int, max_level: int, max_memory_bytes: int,
) -> AdaptiveTree:
    """Build an adaptive 2D/3D tree and Lists 1--4 via Loopty LIR StageBundle."""
    t0, af_k = time.perf_counter(), _get_adaptive_kernels_mod()
    bundle = af_k.get_adaptive_lir_bundle()
    if bundle is None:
        return _build_adaptive_tree_numpy(
            dim, src, tgt, center, extent, max_leaf_size, max_level
        )
    same, n_src = tgt is None, int(src.shape[1])
    n_tgt = n_src if same else int(tgt.shape[1])  # type: ignore[union-attr]
    n_ch, budget = (4 if dim == 2 else 8), _ArenaBudget(max_memory_bytes)
    sx, sy = np.ascontiguousarray(src[0], float), np.ascontiguousarray(src[1], float)
    sz = np.ascontiguousarray(src[2], float) if dim == 3 else None
    tx = ty = tz = None
    if not same:
        assert tgt is not None
        tx = np.ascontiguousarray(tgt[0], float)
        ty = np.ascontiguousarray(tgt[1], float)
        tz = np.ascontiguousarray(tgt[2], float) if dim == 3 else None

    cap = max(256, (n_src // max(1, max_leaf_size)) * 3 + 64)
    box_arrs = [budget.alloc((cap,), np.int32) for _ in range(10)] + [
        budget.alloc((cap, n_ch), np.int32),
        *(budget.alloc((cap,), float) for _ in range(3)),
    ]
    (
        parent, level, is_leaf, ix, iy, iz, src_start, src_end, tgt_start, tgt_end,
        children, cx, cy, cz,
    ) = box_arrs
    src_perm = budget.alloc((n_src,), np.int32)
    src_perm[:] = np.arange(n_src, dtype=np.int32)
    src_inv_perm = budget.alloc((n_src,), np.int32)
    tmp_src = budget.alloc((n_src,), np.int32)
    if same:
        tgt_perm, tgt_inv_perm, tmp_tgt = None, src_inv_perm, None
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

    lvl_starts, max_d, nb = [0, 1], 0, 1
    part_stage = (
        (
            "tree_level_partition_same_3d"
            if dim == 3 else "tree_level_partition_same_2d"
        )
        if same else (
            "tree_level_partition" if dim == 3 else "tree_level_partition_diff_2d"
        )
    )
    st_part = bundle[part_stage]
    st_pop = bundle["tree_populate_children"]
    st_gather = bundle["tree_gather_soa" if dim == 3 else "tree_gather_soa_2d"]
    st_col_cnt, st_col_fill = (
        bundle["tree_colleagues_pass"], bundle["tree_colleagues_fill"]
    )
    st_lst_cnt, st_lst_fill = (
        bundle["tree_lists1234_count"], bundle["tree_lists1234_pass"]
    )
    part_opt: tuple[Any, ...] = tuple(
        a for a in (sz, tx, ty, tz, tgt_perm, tmp_tgt) if a is not None
    )

    for lv in range(max_level + 1):
        b0, b1 = lvl_starts[lv], lvl_starts[lv + 1]
        n_lv = b1 - b0
        if n_lv == 0:
            break
        max_d = lv
        if lv == max_level:
            is_leaf[b0:b1] = 1
            lvl_starts.append(b1)
            break
        ch_s0, ch_ns, ch_t0, ch_nt = (
            budget.alloc((n_lv, n_ch), np.int32, zero=True) for _ in range(4)
        )
        n_act = budget.alloc((n_lv,), np.int32, zero=True)
        st_part(
            dim, n_ch, b0, max_leaf_size, cx, cy, cz, src_start, src_end,
            tgt_start, tgt_end, is_leaf, sx, sy, src_perm, tmp_src,
            ch_s0, ch_ns, ch_t0, ch_nt, n_act, *part_opt,
        )
        child_base = np.zeros(n_lv, np.int32)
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
            box_arrs = [budget.grow(a, cap) for a in box_arrs]
            (
                parent, level, is_leaf, ix, iy, iz, src_start, src_end, tgt_start,
                tgt_end, children, cx, cy, cz,
            ) = box_arrs
        st_pop(
            dim, n_ch, lv, b0, b1, 0.5 * (extent / float(1 << (lv + 1))), child_base,
            n_act, ch_s0, ch_ns, ch_t0, ch_nt, parent, level, children, is_leaf, ix,
            iy, iz, cx, cy, cz, src_start, src_end, tgt_start, tgt_end,
        )
        nb = needed
        lvl_starts.append(nb)
        budget.free(ch_s0, ch_ns, ch_t0, ch_nt, n_act)

    budget.free(tmp_src, None if same else tmp_tgt)
    (
        parent, level, is_leaf_i32, ix_s, iy_s, iz_s, src_start, src_end, tgt_start,
        tgt_end, children, cx_s, cy_s, cz_s,
    ) = [np.ascontiguousarray(a[:nb]) for a in box_arrs]
    level_box_starts = np.asarray(lvl_starts[: max_d + 2], np.int32)
    leaf_boxes = np.ascontiguousarray(np.nonzero(is_leaf_i32)[0], np.int32)

    src_soa = budget.alloc((dim, n_src), float)
    if dim == 3:
        st_gather(
            src_perm, sx, sy, src_inv_perm, src_soa[0], src_soa[1], sz, src_soa[2]
        )
    else:
        st_gather(src_perm, sx, sy, src_inv_perm, src_soa[0], src_soa[1])
    if same:
        tgt_soa, tgt_perm_out = src_soa, src_perm
    else:
        assert tgt_perm is not None and tx is not None and ty is not None
        tgt_soa = budget.alloc((dim, n_tgt), float)
        if dim == 3:
            st_gather(
                tgt_perm, tx, ty, tgt_inv_perm, tgt_soa[0], tgt_soa[1],
                tz, tgt_soa[2],
            )
        else:
            st_gather(tgt_perm, tx, ty, tgt_inv_perm, tgt_soa[0], tgt_soa[1])
        tgt_perm_out = tgt_perm
    t1 = time.perf_counter()

    col_offs = budget.alloc((nb + 1,), np.int32, zero=True)
    col_cnt = budget.alloc((nb,), np.int32, zero=True)
    col_ids = budget.alloc((max(1, nb * (9 if dim == 2 else 27)),), np.int32)
    col_offs[0], col_offs[1], col_cnt[0], col_ids[0], col_cur = 0, 1, 1, 0, 1
    for lv in range(1, max_d + 1):
        b0, b1 = int(level_box_starts[lv]), int(level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        st_col_cnt(
            dim, n_ch, b0, b1 - b0, parent, children, ix_s, iy_s, iz_s, col_offs,
            col_ids, col_cnt,
        )
        col_offs[b0] = col_cur
        np.cumsum(col_cnt[b0:b1], out=col_offs[b0 + 1 : b1 + 1])
        col_offs[b0 + 1 : b1 + 1] += col_cur
        col_cur = int(col_offs[b1])
        st_col_fill(
            dim, n_ch, b0, b1 - b0, parent, children, ix_s, iy_s, iz_s, col_offs,
            col_ids,
        )

    c_l = tuple(budget.alloc((nb,), np.int32, zero=True) for _ in range(4))
    o_l = tuple(budget.alloc((nb + 1,), np.int32, zero=True) for _ in range(4))
    l_base = (
        dim, n_ch, af_k.POW2_TABLE, parent, level, children, is_leaf_i32, ix_s,
        iy_s, iz_s, src_start, src_end, tgt_start, tgt_end, col_offs, col_ids, *o_l,
    )
    st_lst_cnt(*l_base, *c_l)
    for ca, oa in zip(c_l, o_l, strict=True):
        np.cumsum(ca, out=oa[1:])
    nnz = tuple(int(o[nb]) for o in o_l)
    budget.free(*c_l)
    l_bufs = tuple(budget.alloc((max(1, n),), np.int32) for n in nnz)
    st_lst_fill(*l_base, *l_bufs)
    budget.free(col_offs, col_cnt, col_ids)
    t2 = time.perf_counter()

    lb = [
        b[:n] if n > 0 else np.empty(0, np.int32)
        for b, n in zip(l_bufs, nnz, strict=True)
    ]
    return AdaptiveTree(
        dim, same, n_src, n_tgt, nb, int(leaf_boxes.size), max_d,
        np.ascontiguousarray(center, float), float(extent), parent, level, children,
        np.ascontiguousarray(is_leaf_i32, np.uint8),
        np.ascontiguousarray(
            np.column_stack((ix_s, iy_s, iz_s) if dim == 3 else (ix_s, iy_s)),
            np.int32,
        ),
        np.ascontiguousarray(
            np.column_stack((cx_s, cy_s, cz_s) if dim == 3 else (cx_s, cy_s)), float
        ),
        level_box_starts, leaf_boxes, src_start, src_end, tgt_start, tgt_end,
        src_perm, src_inv_perm, tgt_perm_out, tgt_inv_perm, src_soa, tgt_soa,
        o_l[0], lb[0], o_l[1], lb[1], o_l[2], lb[2], o_l[3], lb[3],
        t1 - t0, t2 - t1, budget.peak, "c",
    )


def build_adaptive_tree(
    sources: Any, targets: Any | None = None, *, max_leaf_size: int = 80,
    max_level: int = 20, max_memory_bytes: int = 2 * 1024 * 1024 * 1024,
    backend: AdaptiveBackendMode = "auto", layout: PointsLayout = "auto",
) -> AdaptiveTree:
    """Build an adaptive 2D quadtree or 3D octree with Lists 1--4."""
    src, dim = _norm_finite_pts(sources, layout=layout, name="sources")
    tgt = (
        None if targets is None
        else _norm_finite_pts(targets, dim=dim, layout=layout, name="targets")[0]
    )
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
    src, dim = _norm_finite_pts(sources, layout=layout, name="sources")
    tgt = (
        src if targets is None
        else _norm_finite_pts(targets, dim=dim, layout=layout, name="targets")[0]
    )
    if target_indices is not None:
        idx_raw = np.asarray(target_indices)
        idx = idx_raw if idx_raw.dtype == np.bool_ else np.asarray(idx_raw, np.int64)
        tgt = np.ascontiguousarray(tgt[:, idx], float)
    q_in, d_in, nd, squeezed = _normalize_densities(
        dim, int(src.shape[1]), charges, dipoles, is_complex=(kernel == "helmholtz")
    )
    sc = _kernel_scale(dim, kernel, normalization)
    resolved = _resolve_backend(backend)
    n_src, n_tgt = int(src.shape[1]), int(tgt.shape[1])
    if n_src == 0 or n_tgt == 0:
        pot = np.zeros((nd, n_tgt), out_dt)
        grad = np.zeros((nd, dim, n_tgt), out_dt) if pg == 2 else None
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
        pot = np.ascontiguousarray(pot, out_dt)
    if grad is not None and grad.dtype != out_dt:
        grad = np.ascontiguousarray(grad, out_dt)
    return (
        (pot[0], grad[0] if grad is not None else None) if squeezed else (pot, grad)
    )
