# SPDX-License-Identifier: MIT
"""Stage 1 DeviceTree and DeviceTreeBuilder (Morton + radix + Karras)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.device_traversal._backend import (
    _MAX_LEVEL_2D,
    _MAX_LEVEL_3D,
    _MORTON_BITS_2D,
    _MORTON_BITS_3D,
    DeviceBackend,
    ResolvedDeviceBackend,
    resolve_device_backend,
)
from volumential._runtime.device_traversal._schedules import (
    _DeviceExec,
    _exclusive_scan_exec,
    _radix_sort_exec,
)
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    _check_dim,
    _morton_dilation_lut,
    encode_morton_level_i64,
)


@dataclass
class DeviceTree:
    """Device-built quadtree (2D) or octree (3D) with ``int64`` particle ranges."""

    dim: int
    n_particles: int
    n_boxes: int
    n_leaves: int
    n_levels: int
    root_origin: np.ndarray
    root_extent: float
    particle_perm: np.ndarray
    sorted_morton: np.ndarray
    sorted_points: np.ndarray
    box_starts: np.ndarray
    box_ends: np.ndarray
    parents: np.ndarray
    children: np.ndarray
    child_octant: np.ndarray
    levels: np.ndarray
    centers: np.ndarray
    coords: np.ndarray
    leaf_box_ids: np.ndarray
    level_start_box_nrs: np.ndarray
    is_leaf_mask: np.ndarray
    backend: ResolvedDeviceBackend
    stage_timings: dict[str, float] = field(default_factory=dict)
    karras_left: np.ndarray | None = None
    karras_right: np.ndarray | None = None
    karras_parent: np.ndarray | None = None
    _geometry_cache: NativeTreeGeometry | None = field(
        default=None, init=False, repr=False
    )

    def to_native_tree_geometry(self) -> NativeTreeGeometry:
        """Convert this ``DeviceTree`` into a Layer-0 ``NativeTreeGeometry``."""
        if self._geometry_cache is None:
            self._geometry_cache = NativeTreeGeometry(
                dim=self.dim, box_centers=self.centers, box_levels=self.levels,
                level_start_box_nrs=self.level_start_box_nrs,
                root_origin=self.root_origin, root_extent=self.root_extent,
                leaf_box_ids=self.leaf_box_ids, child_box_ids=self.children,
                parent_box_ids=self.parents,
            )
        return self._geometry_cache


def _compute_bounding_box(
    pts: np.ndarray,
    origin: np.ndarray | Sequence[float] | None,
    extent: float | None,
) -> tuple[np.ndarray, float]:
    """Compute a slightly padded cubic bounding box enclosing *pts*."""
    dim = int(pts.shape[1])
    if extent is not None and float(extent) <= 0.0:
        raise ValueError(f"extent must be > 0, got {extent!r}")
    if origin is not None:
        orig = np.ascontiguousarray(np.asarray(origin, np.float64).reshape(dim))
        if extent is not None:
            return orig, float(extent)
        pmin, pmax = pts.min(axis=0), pts.max(axis=0)
        if np.any(pmin < orig):
            raise ValueError(f"origin={orig.tolist()} < min {pmin.tolist()}")
        return orig, float((float(np.max(pmax - orig)) or 1.0) * (1.0 + 1e-6))
    pmin, pmax = pts.min(axis=0), pts.max(axis=0)
    span = float(np.max(pmax - pmin)) or 1.0
    pad = 1e-6 * span
    orig = np.ascontiguousarray(pmin - pad, dtype=np.float64)
    return orig, (float(extent) if extent is not None else float(span + 2.0 * pad))


def _normalize_points(points: np.ndarray, dim: int) -> np.ndarray:
    """Validate and canonicalize *points* to C-contiguous ``(N, dim)`` float64."""
    d = _check_dim(dim)
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"points must be 2D, got shape {arr.shape!r}")
    if arr.shape[1] != d and arr.shape[0] == d:
        arr = arr.T
    if arr.shape[1] != d:
        raise ValueError(f"points shape {arr.shape!r} incompatible with dim={d}")
    if arr.shape[0] < 1:
        raise ValueError("points must contain at least one particle")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _compute_level_starts(levels: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute ``(level_start_box_nrs, n_levels)`` from sorted ``levels``."""
    n_levels = (int(levels[-1]) if levels.size > 0 else 0) + 1
    starts = np.zeros(n_levels + 1, dtype=np.int32)
    np.cumsum(np.bincount(levels, minlength=n_levels), out=starts[1:])
    return starts, n_levels


def _assemble_tree(
    *, dim: int, n_pts: int, orig: np.ndarray, ext: float, perm: np.ndarray,
    sorted_morton: np.ndarray, sorted_points: np.ndarray, box_starts: np.ndarray,
    box_ends: np.ndarray, parents: np.ndarray, children: np.ndarray,
    child_octant: np.ndarray, levels: np.ndarray, centers: np.ndarray,
    coords: np.ndarray, level_starts: np.ndarray, n_levels: int,
    backend: ResolvedDeviceBackend, timings: dict[str, float],
    karras: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> DeviceTree:
    """Assemble a validated :class:`DeviceTree` from host arrays."""
    is_leaf = (~np.any(children != 0, axis=0)).astype(np.int32)
    leaves = np.flatnonzero(is_leaf).astype(np.int32)
    kl, kr, kp = karras if karras is not None else (None, None, None)
    return DeviceTree(
        dim, n_pts, int(levels.shape[0]), int(leaves.shape[0]), n_levels,
        orig, ext, perm, sorted_morton, sorted_points, box_starts, box_ends,
        parents, children, child_octant, levels, centers, coords, leaves,
        level_starts, is_leaf, backend, timings, kl, kr, kp,
    )


def _karras_radix_tree_numpy(keys: np.ndarray) -> tuple[np.ndarray, ...]:
    """Reference pure-NumPy Karras (2012) binary radix tree implementation."""
    n, n_int = int(keys.shape[0]), int(keys.shape[0]) - 1
    left, right, lleaf, rleaf, delta_out, lo_out, hi_out, k_parent = (
        np.zeros(n_int, dtype=np.int32) for _ in range(8)
    )
    l_parent, k_list = np.zeros(n, dtype=np.int32), keys.tolist()

    def _delta(i: int, j: int) -> int:
        if j < 0 or j >= n:
            return -1
        ki, kj = k_list[i], k_list[j]
        return (
            128 - (i ^ j).bit_length() if ki == kj else 64 - (ki ^ kj).bit_length()
        )

    for i in range(n_int):
        dp, dm = _delta(i, i + 1), _delta(i, i - 1)
        d_dir, d_min = (1, dm) if dp > dm else (-1, dp)
        lmax = 2
        while _delta(i, i + lmax * d_dir) > d_min:
            lmax <<= 1
        l_val, t = 0, lmax >> 1
        while t >= 1:
            if _delta(i, i + (l_val + t) * d_dir) > d_min:
                l_val += t
            t >>= 1
        j = i + l_val * d_dir
        d_node, s, t = _delta(i, j), 0, (l_val + 1) >> 1
        while t >= 1:
            if _delta(i, i + (s + t) * d_dir) > d_node:
                s += t
            t = (t + 1) >> 1 if t > 1 else 0
        gamma = i + s * d_dir + (-1 if d_dir < 0 else 0)
        lo, hi = (i, j) if i < j else (j, i)
        left[i], right[i] = gamma, gamma + 1
        lleaf[i], rleaf[i] = int(lo == gamma), int(hi == gamma + 1)
        delta_out[i], lo_out[i], hi_out[i] = d_node, lo, hi
        (l_parent if lleaf[i] else k_parent)[gamma] = i
        (l_parent if rleaf[i] else k_parent)[gamma + 1] = i
    return left, right, lleaf, rleaf, delta_out, lo_out, hi_out, k_parent, l_parent


class DeviceTreeBuilder:
    """Stage-1 100% device-resident FMM quadtree/octree builder."""

    def __init__(
        self,
        *,
        backend: DeviceBackend = "auto",
        queue: Any | None = None,
        transform: str = "auto",
    ) -> None:
        """Initialize the tree builder with backend and OpenCL queue options."""
        self.backend: DeviceBackend = backend
        self.queue, self.transform = queue, transform

    def build(
        self,
        points: np.ndarray,
        dim: int | None = None,
        max_particles_per_leaf: int = 16,
        *,
        origin: np.ndarray | Sequence[float] | None = None,
        extent: float | None = None,
        max_level: int | None = None,
        keep_karras: bool = False,
    ) -> DeviceTree:
        """Build a level-Morton-ordered :class:`DeviceTree` from *points*."""
        if dim is None:
            raw = np.asarray(points)
            if raw.ndim != 2 or raw.shape[1] not in (2, 3):
                raise ValueError(f"cannot infer dim from shape {raw.shape!r}")
            d = int(raw.shape[1])
        else:
            d = _check_dim(dim)
        pts = _normalize_points(points, d)
        n_pts, max_ppl = int(pts.shape[0]), max(1, int(max_particles_per_leaf))
        orig, ext = _compute_bounding_box(pts, origin, extent)
        n_bits_ax = _MORTON_BITS_2D if d == 2 else _MORTON_BITS_3D
        total_bits, pad_bits = d * n_bits_ax, 64 - d * n_bits_ax
        max_ok = _MAX_LEVEL_2D if d == 2 else _MAX_LEVEL_3D
        max_lev = (
            max_ok if max_level is None else min(max(1, int(max_level)), max_ok)
        )
        resolved = resolve_device_backend(self.backend, queue=self.queue)
        timings: dict[str, float] = {}
        if n_pts <= max_ppl:
            return _assemble_tree(
                dim=d, n_pts=n_pts, orig=orig, ext=ext,
                perm=np.arange(n_pts, dtype=np.int32),
                sorted_morton=np.zeros(n_pts, dtype=np.int64),
                sorted_points=pts.copy(), box_starts=np.array([0], np.int64),
                box_ends=np.array([n_pts], np.int64),
                parents=np.array([0], np.int32),
                children=np.zeros((1 << d, 1), np.int32),
                child_octant=np.array([0], np.int32),
                levels=np.array([0], np.int32),
                centers=np.ascontiguousarray((orig + 0.5 * ext).reshape(d, 1)),
                coords=np.zeros((1, d), np.int64),
                level_starts=np.array([0, 1], np.int32), n_levels=1,
                backend=resolved, timings=timings,
            )
        if resolved in ("opencl", "loopty-c"):
            ex = _DeviceExec(resolved, queue=self.queue, transform=self.transform)
            return self._build_device(
                ex, pts, d, orig, ext, max_ppl, max_lev,
                n_bits_ax, total_bits, pad_bits, keep_karras, timings,
            )
        return self._build_numpy(
            pts, d, orig, ext, max_ppl, max_lev,
            n_bits_ax, pad_bits, keep_karras, timings,
        )

    def _build_device(
        self, ex: _DeviceExec, pts: np.ndarray, d: int, orig: np.ndarray,
        ext: float, max_ppl: int, max_lev: int, n_bits_ax: int, total_bits: int,
        pad_bits: int, keep_karras: bool, timings: dict[str, float],
    ) -> DeviceTree:
        """Execute all 4 Stage-1 sub-stages identically on Native-C or OpenCL."""
        n_pts, n_ch = int(pts.shape[0]), 1 << d
        n_int, n_nodes = n_pts - 1, 2 * n_pts - 1
        n_log = max(2, n_pts.bit_length() + 1)
        lut_d = ex.to_dev(_morton_dilation_lut(d))
        pts_d, orig_d = ex.to_dev(pts, np.float64), ex.to_dev(orig, np.float64)

        ex.finish()
        t0 = time.perf_counter()
        keys_d, vals_d = ex.empty(n_pts, np.int64), ex.empty(n_pts, np.int32)
        ex.run(
            f"morton_{d}d", n_items=n_pts, pts=pts_d, orig=orig_d, lut=lut_d,
            out_keys=keys_d, out_vals=vals_d, inv_ext=1.0 / ext,
            grid_scale=float(1 << n_bits_ax), max_coord=(1 << n_bits_ax) - 1,
        )
        ex.finish()
        timings["morton_encode"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        skeys_d, perm_d = _radix_sort_exec(ex, keys_d, vals_d, n_bits=total_bits)
        ex.finish()
        timings["radix_sort"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        k_left, k_right, k_lleaf, k_rleaf, k_delta, k_lo, k_hi = (
            ex.empty(n_int, np.int32) for _ in range(7)
        )
        ex.run(
            "karras", n_items=n_int, keys=skeys_d, out_left=k_left,
            out_right=k_right, out_left_leaf=k_lleaf, out_right_leaf=k_rleaf,
            out_delta=k_delta, out_lo=k_lo, out_hi=k_hi, n_log=n_log,
        )
        k_parent, l_parent = ex.zeros(n_int, np.int32), ex.zeros(n_pts, np.int32)
        for ch_arr, lf_arr in ((k_left, k_lleaf), (k_right, k_rleaf)):
            ex.run(
                "karras_parents", n_items=n_int, child_ids=ch_arr, is_leaf=lf_arr,
                internal_parent=k_parent, leaf_parent=l_parent,
            )
        ex.finish()
        timings["karras_radix_tree"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        k_lev, k_rep = ex.empty(n_int, np.int32), ex.empty(n_int, np.int32)
        ex.run(
            "karras_rep", n_items=n_int, k_delta=k_delta, k_parent=k_parent,
            out_lev=k_lev, out_rep=k_rep,
            dim_val=d, pad_bits=pad_bits, max_level=max_lev,
        )
        emit_cnt, start_lev, p_lo, p_hi = (
            ex.empty(n_nodes, np.int32) for _ in range(4)
        )
        ex.run(
            "karras_count", n_items=n_nodes, k_lev=k_lev, k_rep=k_rep, k_lo=k_lo,
            k_hi=k_hi, k_parent=k_parent, leaf_parent=l_parent,
            out_emit_cnt=emit_cnt, out_start_lev=start_lev,
            out_p_lo=p_lo, out_p_hi=p_hi, max_level=max_lev, max_ppl=max_ppl,
        )
        emit_off, n_boxes = _exclusive_scan_exec(ex, emit_cnt)
        emit_offsets = ex.empty(n_nodes + 1, np.int32)
        emit_offsets[:n_nodes], emit_offsets[n_nodes] = emit_off, np.int32(n_boxes)

        raw_skeys, raw_st, raw_en = (ex.empty(n_boxes, np.int64) for _ in range(3))
        raw_bidx, raw_lev = ex.empty(n_boxes, np.int32), ex.empty(n_boxes, np.int32)
        ex.run(
            "karras_emit", n_items=n_nodes, force_direct=True,
            emit_cnt_d=ex.cast_i64(emit_cnt), start_lev=start_lev,
            p_lo=p_lo, p_hi=p_hi,
            out_sort_keys=Rows(raw_skeys, offsets=emit_offsets),
            out_levels=Rows(raw_lev, offsets=emit_offsets),
            out_starts=Rows(raw_st, offsets=emit_offsets),
            out_ends=Rows(raw_en, offsets=emit_offsets),
        )
        ex.run("iota", n_items=n_boxes, out=raw_bidx)
        _, box_order = _radix_sort_exec(ex, raw_skeys, raw_bidx, n_bits=40)

        levels_d, child_oct_d = (ex.empty(n_boxes, np.int32) for _ in range(2))
        box_starts_d, box_ends_d = (ex.empty(n_boxes, np.int64) for _ in range(2))
        coords_d = ex.empty((n_boxes, d), np.int64)
        centers_d = ex.empty((d, n_boxes), np.float64)
        ex.run(
            "octree_gather", n_items=n_boxes, order=box_order, raw_levels=raw_lev,
            raw_starts=raw_st, raw_ends=raw_en, sorted_morton=skeys_d,
            out_levels=levels_d, out_starts=box_starts_d, out_ends=box_ends_d,
            out_coords=coords_d, out_centers=centers_d,
            out_child_octant=child_oct_d, root_origin=orig_d, root_extent=ext,
            n_bits_axis=n_bits_ax,
        )
        levels_h = ex.to_host(levels_d, np.int32)
        level_starts, n_levels = _compute_level_starts(levels_h)
        parents_d, child_slot_d = (ex.zeros(n_boxes, np.int32) for _ in range(2))
        children_d = ex.zeros((n_ch, n_boxes), np.int32)
        ex.run(
            "octree_link", n_items=n_boxes, box_levels=levels_d,
            box_starts=box_starts_d, child_octant=child_oct_d,
            level_starts=ex.to_dev(level_starts, np.int32),
            out_parents=parents_d, out_child_flat_slot=child_slot_d,
            out_lo_tmp=ex.empty(n_boxes, np.int32),
            out_hi_tmp=ex.empty(n_boxes, np.int32),
            n_log=max(2, n_boxes.bit_length() + 1),
        )
        if n_boxes > 1:
            slots_nr = (
                child_slot_d[1:].copy()
                if ex.is_opencl
                else np.ascontiguousarray(child_slot_d[1:])
            )
            ex.run(
                "scatter_ch", n_items=n_boxes - 1, flat_slots=slots_nr,
                box_ids=ex.to_dev(np.arange(1, n_boxes, dtype=np.int32)),
                children_flat=children_d.reshape(n_ch * n_boxes),
            )
        sorted_pts_d = ex.empty((n_pts, d), np.float64)
        ex.run(
            "reorder_pts", n_items=n_pts,
            pts_in=pts_d, perm=perm_d, pts_out=sorted_pts_d,
        )
        ex.finish()
        timings["octree_compact"] = time.perf_counter() - t0
        karras = (
            (
                ex.to_host(k_left, np.int32),
                ex.to_host(k_right, np.int32),
                ex.to_host(k_parent, np.int32),
            )
            if keep_karras
            else None
        )
        return _assemble_tree(
            dim=d, n_pts=n_pts, orig=orig, ext=ext,
            perm=ex.to_host(perm_d, np.int32),
            sorted_morton=ex.to_host(skeys_d, np.int64),
            sorted_points=ex.to_host(sorted_pts_d, np.float64),
            box_starts=ex.to_host(box_starts_d, np.int64),
            box_ends=ex.to_host(box_ends_d, np.int64),
            parents=ex.to_host(parents_d, np.int32),
            children=ex.to_host(children_d, np.int32),
            child_octant=ex.to_host(child_oct_d, np.int32),
            levels=levels_h, centers=ex.to_host(centers_d, np.float64),
            coords=ex.to_host(coords_d, np.int64), level_starts=level_starts,
            n_levels=n_levels, backend=ex.backend, timings=timings, karras=karras,
        )

    def _build_numpy(
        self, pts: np.ndarray, d: int, orig: np.ndarray, ext: float, max_ppl: int,
        max_lev: int, n_bits_ax: int, pad_bits: int, keep_karras: bool,
        timings: dict[str, float],
    ) -> DeviceTree:
        """Pure-NumPy reference implementation of Stage 1."""
        n_pts, n_ch, n_int = int(pts.shape[0]), 1 << d, int(pts.shape[0]) - 1
        t0 = time.perf_counter()
        scale = float(1 << n_bits_ax)
        coords_p = np.clip(
            np.floor((pts - orig[None, :]) / ext * scale).astype(np.int64),
            0, (1 << n_bits_ax) - 1,
        )
        raw_keys = encode_morton_level_i64(coords_p, d, n_bits_ax)
        timings["morton_encode"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        perm = np.argsort(raw_keys, kind="stable").astype(np.int32)
        sorted_keys = np.ascontiguousarray(raw_keys[perm], dtype=np.int64)
        timings["radix_sort"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        k_left, k_right, _, _, k_delta, k_lo, k_hi, k_parent, l_parent = (
            _karras_radix_tree_numpy(sorted_keys)
        )
        timings["karras_radix_tree"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        k_lev = np.clip((k_delta - pad_bits) // d, 0, max_lev)
        k_cnt = k_hi - k_lo + 1

        def _oct_rep(node: int) -> int:
            lv, cur = int(k_lev[node]), node
            for _ in range(d - 1):
                if cur == 0 or int(k_lev[p := int(k_parent[cur])]) != lv:
                    break
                cur = p
            return cur

        raw_boxes: list[tuple[int, int, int]] = []
        for i in range(n_int):
            lev_u, cnt_u = int(k_lev[i]), int(k_cnt[i])
            lo_i, hi_i = int(k_lo[i]), int(k_hi[i]) + 1
            if i == 0:
                end_l = 0 if cnt_u <= max_ppl else lev_u
                raw_boxes.extend((lv, lo_i, hi_i) for lv in range(end_l + 1))
            else:
                p0_lev = int(k_lev[p0 := int(k_parent[i])])
                if (
                    p0_lev < lev_u and p0_lev < max_lev
                    and int(k_cnt[_oct_rep(p0)]) > max_ppl
                ):
                    end_l = p0_lev + 1 if cnt_u <= max_ppl else lev_u
                    raw_boxes.extend(
                        (lv, lo_i, hi_i) for lv in range(p0_lev + 1, end_l + 1)
                    )
        for p_idx in range(n_pts):
            p0_lev = int(k_lev[p0 := int(l_parent[p_idx])])
            if p0_lev < max_lev and int(k_cnt[_oct_rep(p0)]) > max_ppl:
                raw_boxes.append((p0_lev + 1, p_idx, p_idx + 1))

        raw_boxes.sort(key=lambda t: (t[0], t[1]))
        n_boxes = len(raw_boxes)
        levels = np.asarray([b[0] for b in raw_boxes], dtype=np.int32)
        box_starts = np.asarray([b[1] for b in raw_boxes], dtype=np.int64)
        box_ends = np.asarray([b[2] for b in raw_boxes], dtype=np.int64)
        shifts = (n_bits_ax - levels.astype(np.int64))[:, None]
        coords = np.ascontiguousarray(coords_p[perm][box_starts] >> shifts, np.int64)
        h_arr = ext / (np.int64(1) << levels.astype(np.int64)).astype(np.float64)
        centers = np.ascontiguousarray(
            orig[:, None] + (coords.T.astype(np.float64) + 0.5) * h_arr[None, :]
        )
        child_octant = np.zeros(n_boxes, dtype=np.int32)
        for ax in range(d):
            child_octant |= ((coords[:, ax] & 1).astype(np.int32)) << ax
        child_octant[levels == 0] = 0

        level_starts, n_levels = _compute_level_starts(levels)
        parents = np.zeros(n_boxes, dtype=np.int32)
        children = np.zeros((n_ch, n_boxes), dtype=np.int32)
        for lv in range(1, n_levels):
            p0_s, p1_s = int(level_starts[lv - 1]), int(level_starts[lv])
            b0_s, b1_s = int(level_starts[lv]), int(level_starts[lv + 1])
            if b0_s < b1_s:
                pos = np.searchsorted(
                    box_starts[p0_s:p1_s], box_starts[b0_s:b1_s], side="right"
                )
                p_ids = (p0_s + pos - 1).astype(np.int32)
                b_ids = np.arange(b0_s, b1_s, dtype=np.int32)
                parents[b_ids], children[child_octant[b_ids], p_ids] = p_ids, b_ids
        timings["octree_compact"] = time.perf_counter() - t0
        return _assemble_tree(
            dim=d, n_pts=n_pts, orig=orig, ext=ext, perm=perm,
            sorted_morton=sorted_keys,
            sorted_points=np.ascontiguousarray(pts[perm], dtype=np.float64),
            box_starts=box_starts, box_ends=box_ends, parents=parents,
            children=children, child_octant=child_octant, levels=levels,
            centers=centers, coords=coords, level_starts=level_starts,
            n_levels=n_levels, backend="numpy", timings=timings,
            karras=(k_left, k_right, k_parent) if keep_karras else None,
        )


def build_device_tree(
    points: np.ndarray, dim: int | None = None, max_particles_per_leaf: int = 16,
    *, backend: DeviceBackend = "auto", queue: Any | None = None,
    transform: str = "auto", origin: np.ndarray | Sequence[float] | None = None,
    extent: float | None = None, max_level: int | None = None,
    keep_karras: bool = False,
) -> DeviceTree:
    """Build an FMM quadtree or octree from *points* using device compute kernels."""
    b = DeviceTreeBuilder(backend=backend, queue=queue, transform=transform)
    return b.build(
        points, dim=dim, max_particles_per_leaf=max_particles_per_leaf,
        origin=origin, extent=extent, max_level=max_level, keep_karras=keep_karras,
    )
