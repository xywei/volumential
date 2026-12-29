# SPDX-License-Identifier: MIT
"""Stage 1 DeviceTree and DeviceTreeBuilder (Morton + radix + Karras)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import (
    dataclass,
    field,
)
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import (
    to_device,
    to_host,
)
from volumential._runtime.device_traversal._backend import (
    _MAX_LEVEL_2D,
    _MAX_LEVEL_3D,
    _MORTON_BITS_2D,
    _MORTON_BITS_3D,
    DeviceBackend,
    ResolvedDeviceBackend,
    resolve_device_backend,
)
from volumential._runtime.device_traversal._primitives import (
    _device_exclusive_scan_c,
    _device_exclusive_scan_ocl_buf,
    _device_radix_sort_c,
    _device_radix_sort_ocl_bufs,
)
from volumential._runtime.device_traversal._schedules import (
    _iota_c,
    _iota_ocl,
    _karras_c,
    _karras_count_c,
    _karras_count_ocl,
    _karras_emit_c,
    _karras_emit_ocl,
    _karras_ocl,
    _karras_parents_c,
    _karras_parents_ocl,
    _karras_rep_c,
    _karras_rep_ocl,
    _launch_ocl_schedule,
    _morton_2d_c,
    _morton_2d_ocl,
    _morton_3d_c,
    _morton_3d_ocl,
    _octree_gather_c,
    _octree_gather_ocl,
    _octree_link_c,
    _octree_link_ocl,
    _reorder_pts_c,
    _reorder_pts_ocl,
    _scatter_ch_c,
    _scatter_ch_ocl,
)
from volumential._runtime.schedule import select_1d_schedule
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    _check_dim,
    _morton_dilation_lut,
)


@dataclass
class DeviceTree:
    """Device-built quadtree (2D) or octree (3D) with ``int64`` particle ranges.

    All box arrays follow level-by-level Morton order compatible with
    :class:`~volumential._runtime.traversal.NativeTreeGeometry`.
    """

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
                dim=self.dim,
                box_centers=self.centers,
                box_levels=self.levels,
                level_start_box_nrs=self.level_start_box_nrs,
                root_origin=self.root_origin,
                root_extent=self.root_extent,
                leaf_box_ids=self.leaf_box_ids,
                child_box_ids=self.children,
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
    if origin is not None and extent is not None:
        orig = np.asarray(origin, dtype=np.float64).reshape(dim)
        ext = float(extent)
        if ext <= 0.0:
            raise ValueError(f"extent must be > 0, got {extent!r}")
        return np.ascontiguousarray(orig), ext
    pmin = pts.min(axis=0)
    pmax = pts.max(axis=0)
    if origin is not None:
        orig = np.ascontiguousarray(
            np.asarray(origin, dtype=np.float64).reshape(dim)
        )
        if np.any(pmin < orig):
            raise ValueError(
                f"Supplied origin={orig.tolist()} does not enclose minimum "
                f"point coordinates {pmin.tolist()}"
            )
        span = float(np.max(pmax - orig))
        if span <= 0.0:
            span = 1.0
        ext = float(span * (1.0 + 1e-6))
        return orig, ext
    span = float(np.max(pmax - pmin))
    if span <= 0.0:
        span = 1.0
    pad = 1e-6 * span
    orig = np.ascontiguousarray(pmin - pad, dtype=np.float64)
    if extent is not None:
        ext = float(extent)
        if ext <= 0.0:
            raise ValueError(f"extent must be > 0, got {extent!r}")
        return orig, ext
    return orig, float(span + 2.0 * pad)

def _normalize_points(points: np.ndarray, dim: int) -> np.ndarray:
    """Validate and canonicalize *points* to C-contiguous ``(N, dim)`` float64."""
    d = _check_dim(dim)
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"points must be 2D, got shape {arr.shape!r}")
    if arr.shape[1] != d and arr.shape[0] == d:
        arr = arr.T
    if arr.shape[1] != d:
        raise ValueError(
            f"points shape {arr.shape!r} incompatible with dim={d}"
        )
    if arr.shape[0] < 1:
        raise ValueError("points must contain at least one particle")
    return np.ascontiguousarray(arr, dtype=np.float64)

def _compute_level_starts(levels: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute ``(level_start_box_nrs, n_levels)`` from sorted ``levels``."""
    max_lev = int(levels[-1]) if levels.size > 0 else 0
    n_levels = max_lev + 1
    counts = np.bincount(levels, minlength=n_levels)
    starts = np.zeros(n_levels + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])
    return starts, n_levels

def _build_single_box_tree(
    pts: np.ndarray,
    dim: int,
    orig: np.ndarray,
    ext: float,
    backend: ResolvedDeviceBackend,
    timings: dict[str, float],
) -> DeviceTree:
    """Construct a 1-box root-only tree when ``N <= max_particles_per_leaf``."""
    n_pts = int(pts.shape[0])
    n_ch = 1 << dim
    centers = (orig + 0.5 * ext).reshape(dim, 1)
    return DeviceTree(
        dim=dim,
        n_particles=n_pts,
        n_boxes=1,
        n_leaves=1,
        n_levels=1,
        root_origin=orig,
        root_extent=ext,
        particle_perm=np.arange(n_pts, dtype=np.int32),
        sorted_morton=np.zeros(n_pts, dtype=np.int64),
        sorted_points=pts.copy(),
        box_starts=np.array([0], dtype=np.int64),
        box_ends=np.array([n_pts], dtype=np.int64),
        parents=np.array([0], dtype=np.int32),
        children=np.zeros((n_ch, 1), dtype=np.int32),
        child_octant=np.array([0], dtype=np.int32),
        levels=np.array([0], dtype=np.int32),
        centers=np.ascontiguousarray(centers, dtype=np.float64),
        coords=np.zeros((1, dim), dtype=np.int64),
        leaf_box_ids=np.array([0], dtype=np.int32),
        level_start_box_nrs=np.array([0, 1], dtype=np.int32),
        is_leaf_mask=np.array([1], dtype=np.int32),
        backend=backend,
        stage_timings=timings,
    )

def _karras_radix_tree_numpy(
    keys: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Reference pure-NumPy Karras (2012) binary radix tree implementation."""
    n = int(keys.shape[0])
    n_int = n - 1
    left = np.zeros(n_int, dtype=np.int32)
    right = np.zeros(n_int, dtype=np.int32)
    left_leaf = np.zeros(n_int, dtype=np.int32)
    right_leaf = np.zeros(n_int, dtype=np.int32)
    delta_out = np.zeros(n_int, dtype=np.int32)
    lo_out = np.zeros(n_int, dtype=np.int32)
    hi_out = np.zeros(n_int, dtype=np.int32)
    k_parent = np.zeros(n_int, dtype=np.int32)
    l_parent = np.zeros(n, dtype=np.int32)
    k_list = keys.tolist()

    def _delta(i: int, j: int) -> int:
        if j < 0 or j >= n:
            return -1
        ki, kj = k_list[i], k_list[j]
        if ki == kj:
            xor_ij = i ^ j
            return 64 + (64 - xor_ij.bit_length())
        xor_k = ki ^ kj
        return 64 - xor_k.bit_length()

    for i in range(n_int):
        dp = _delta(i, i + 1)
        dm = _delta(i, i - 1)
        d_dir = 1 if dp > dm else -1
        d_min = dm if dp > dm else dp
        lmax = 2
        while _delta(i, i + lmax * d_dir) > d_min:
            lmax <<= 1
        l_val = 0
        t = lmax >> 1
        while t >= 1:
            if _delta(i, i + (l_val + t) * d_dir) > d_min:
                l_val += t
            t >>= 1
        j = i + l_val * d_dir
        d_node = _delta(i, j)
        s = 0
        t = (l_val + 1) >> 1
        while t >= 1:
            if _delta(i, i + (s + t) * d_dir) > d_node:
                s += t
            t = (t + 1) >> 1 if t > 1 else 0
        gamma = i + s * d_dir + (-1 if d_dir < 0 else 0)
        lo = i if i < j else j
        hi = j if i < j else i
        left[i] = gamma
        right[i] = gamma + 1
        left_leaf[i] = 1 if lo == gamma else 0
        right_leaf[i] = 1 if hi == gamma + 1 else 0
        delta_out[i] = d_node
        lo_out[i] = lo
        hi_out[i] = hi
        if left_leaf[i]:
            l_parent[gamma] = i
        else:
            k_parent[gamma] = i
        if right_leaf[i]:
            l_parent[gamma + 1] = i
        else:
            k_parent[gamma + 1] = i
    return (
        left,
        right,
        left_leaf,
        right_leaf,
        delta_out,
        lo_out,
        hi_out,
        k_parent,
        l_parent,
    )

class DeviceTreeBuilder:
    """Stage-1 100% device-resident FMM quadtree/octree builder.

    Executes 64-bit Morton encoding, multi-pass 8-bit parallel radix sort,
    Karras (2012) parallel binary radix tree construction, and level-compressed
    octree compaction on Native-C AVX-512 OpenMP or OpenCL GPU/CPU.
    """

    def __init__(
        self,
        *,
        backend: DeviceBackend = "auto",
        queue: Any | None = None,
        transform: str = "auto",
    ) -> None:
        """Initialize the tree builder with backend and OpenCL queue options."""
        self.backend = backend
        self.queue = queue
        self.transform = transform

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
            arr_raw = np.asarray(points)
            if arr_raw.ndim != 2 or arr_raw.shape[1] not in (2, 3):
                raise ValueError(
                    f"cannot infer dim from points shape {arr_raw.shape!r}"
                )
            d = int(arr_raw.shape[1])
        else:
            d = _check_dim(dim)
        pts = _normalize_points(points, d)
        n_pts = int(pts.shape[0])
        max_ppl = max(1, int(max_particles_per_leaf))
        orig, ext = _compute_bounding_box(pts, origin, extent)
        n_bits_axis = _MORTON_BITS_2D if d == 2 else _MORTON_BITS_3D
        total_bits = d * n_bits_axis
        pad_bits = 64 - total_bits
        max_allowed_lev = _MAX_LEVEL_2D if d == 2 else _MAX_LEVEL_3D
        max_lev = (
            max_allowed_lev
            if max_level is None
            else min(max(1, int(max_level)), max_allowed_lev)
        )
        resolved = resolve_device_backend(self.backend, queue=self.queue)
        timings: dict[str, float] = {}

        if n_pts <= max_ppl:
            return _build_single_box_tree(pts, d, orig, ext, resolved, timings)

        if resolved == "opencl":
            return self._build_opencl(
                pts,
                d,
                orig,
                ext,
                max_ppl,
                max_lev,
                n_bits_axis,
                total_bits,
                pad_bits,
                keep_karras,
                timings,
            )
        if resolved == "loopty-c":
            return self._build_native_c(
                pts,
                d,
                orig,
                ext,
                max_ppl,
                max_lev,
                n_bits_axis,
                total_bits,
                pad_bits,
                keep_karras,
                timings,
            )
        return self._build_numpy(
            pts,
            d,
            orig,
            ext,
            max_ppl,
            max_lev,
            n_bits_axis,
            pad_bits,
            keep_karras,
            timings,
        )

    def _build_native_c(
        self,
        pts: np.ndarray,
        d: int,
        orig: np.ndarray,
        ext: float,
        max_ppl: int,
        max_lev: int,
        n_bits_axis: int,
        total_bits: int,
        pad_bits: int,
        keep_karras: bool,
        timings: dict[str, float],
    ) -> DeviceTree:
        """Execute all 4 Stage-1 sub-stages via compiled Native-C AVX-512 OpenMP."""
        n_pts = int(pts.shape[0])
        n_int = n_pts - 1
        n_ch = 1 << d
        n_log = max(2, n_pts.bit_length() + 1)
        lut = _morton_dilation_lut(d)
        grid_scale = float(1 << n_bits_axis)
        max_coord = (1 << n_bits_axis) - 1

        # Step 1a: Morton encode
        t0 = time.perf_counter()
        keys = np.empty(n_pts, dtype=np.int64)
        vals = np.empty(n_pts, dtype=np.int32)
        px = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
        py = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
        if d == 2:
            _morton_2d_c()(
                px=px,
                py=py,
                lut2=lut,
                out_keys=keys,
                out_vals=vals,
                orig_x=float(orig[0]),
                orig_y=float(orig[1]),
                inv_ext=1.0 / ext,
                grid_scale=grid_scale,
                max_coord=max_coord,
            )
        else:
            pz = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
            _morton_3d_c()(
                px=px,
                py=py,
                pz=pz,
                lut3=lut,
                out_keys=keys,
                out_vals=vals,
                orig_x=float(orig[0]),
                orig_y=float(orig[1]),
                orig_z=float(orig[2]),
                inv_ext=1.0 / ext,
                grid_scale=grid_scale,
                max_coord=max_coord,
            )
        timings["morton_encode"] = time.perf_counter() - t0

        # Step 1b: 8-bit parallel radix sort
        t0 = time.perf_counter()
        sorted_keys, perm = _device_radix_sort_c(keys, vals, n_bits=total_bits)
        timings["radix_sort"] = time.perf_counter() - t0

        # Step 1c: Karras (2012) O(N) parallel binary radix tree
        t0 = time.perf_counter()
        k_left = np.empty(n_int, dtype=np.int32)
        k_right = np.empty(n_int, dtype=np.int32)
        k_lleaf = np.empty(n_int, dtype=np.int32)
        k_rleaf = np.empty(n_int, dtype=np.int32)
        k_delta = np.empty(n_int, dtype=np.int32)
        k_lo = np.empty(n_int, dtype=np.int32)
        k_hi = np.empty(n_int, dtype=np.int32)
        _karras_c()(
            keys=sorted_keys,
            out_left=k_left,
            out_right=k_right,
            out_left_leaf=k_lleaf,
            out_right_leaf=k_rleaf,
            out_delta=k_delta,
            out_lo=k_lo,
            out_hi=k_hi,
            n_log=n_log,
        )
        k_parent = np.zeros(n_int, dtype=np.int32)
        l_parent = np.zeros(n_pts, dtype=np.int32)
        fn_kp = _karras_parents_c()
        fn_kp(
            child_ids=k_left,
            is_leaf=k_lleaf,
            internal_parent=k_parent,
            leaf_parent=l_parent,
        )
        fn_kp(
            child_ids=k_right,
            is_leaf=k_rleaf,
            internal_parent=k_parent,
            leaf_parent=l_parent,
        )
        timings["karras_radix_tree"] = time.perf_counter() - t0

        # Step 1d: Compact Karras binary tree -> level-Morton quadtree/octree
        t0 = time.perf_counter()
        k_lev = np.empty(n_int, dtype=np.int32)
        k_rep = np.empty(n_int, dtype=np.int32)
        _karras_rep_c()(
            k_delta=k_delta,
            k_parent=k_parent,
            out_lev=k_lev,
            out_rep=k_rep,
            dim_val=d,
            pad_bits=pad_bits,
            max_level=max_lev,
        )
        n_nodes = n_int + n_pts
        emit_cnt = np.empty(n_nodes, dtype=np.int32)
        start_lev = np.empty(n_nodes, dtype=np.int32)
        p_lo = np.empty(n_nodes, dtype=np.int32)
        p_hi = np.empty(n_nodes, dtype=np.int32)
        _karras_count_c()(
            k_lev=k_lev,
            k_rep=k_rep,
            k_lo=k_lo,
            k_hi=k_hi,
            k_parent=k_parent,
            leaf_parent=l_parent,
            out_emit_cnt=emit_cnt,
            out_start_lev=start_lev,
            out_p_lo=p_lo,
            out_p_hi=p_hi,
            max_level=max_lev,
            max_ppl=max_ppl,
        )
        emit_off, n_boxes = _device_exclusive_scan_c(emit_cnt)
        emit_offsets = np.empty(n_nodes + 1, dtype=np.int32)
        emit_offsets[:n_nodes] = emit_off
        emit_offsets[n_nodes] = n_boxes
        raw_skeys = np.empty(n_boxes, dtype=np.int64)
        raw_bidx = np.empty(n_boxes, dtype=np.int32)
        raw_lev = np.empty(n_boxes, dtype=np.int32)
        raw_st = np.empty(n_boxes, dtype=np.int64)
        raw_en = np.empty(n_boxes, dtype=np.int64)
        _karras_emit_c()(
            emit_cnt_d=emit_cnt.astype(np.int64, copy=False),
            start_lev=start_lev,
            p_lo=p_lo,
            p_hi=p_hi,
            out_sort_keys=Rows(raw_skeys, offsets=emit_offsets),
            out_levels=Rows(raw_lev, offsets=emit_offsets),
            out_starts=Rows(raw_st, offsets=emit_offsets),
            out_ends=Rows(raw_en, offsets=emit_offsets),
        )
        _iota_c()(out=raw_bidx)
        # Sort boxes by (level << 32) | start_idx (40 bits -> 5 radix passes).
        _, box_order = _device_radix_sort_c(raw_skeys, raw_bidx, n_bits=40)

        levels = np.empty(n_boxes, dtype=np.int32)
        box_starts = np.empty(n_boxes, dtype=np.int64)
        box_ends = np.empty(n_boxes, dtype=np.int64)
        coords = np.empty((n_boxes, d), dtype=np.int64)
        centers = np.empty((d, n_boxes), dtype=np.float64)
        child_octant = np.empty(n_boxes, dtype=np.int32)
        _octree_gather_c()(
            order=box_order,
            raw_levels=raw_lev,
            raw_starts=raw_st,
            raw_ends=raw_en,
            sorted_morton=sorted_keys,
            out_levels=levels,
            out_starts=box_starts,
            out_ends=box_ends,
            out_coords=coords,
            out_centers=centers,
            out_child_octant=child_octant,
            root_origin=orig,
            root_extent=ext,
            n_bits_axis=n_bits_axis,
        )
        level_starts, n_levels = _compute_level_starts(levels)
        parents = np.zeros(n_boxes, dtype=np.int32)
        child_flat_slot = np.zeros(n_boxes, dtype=np.int32)
        children = np.zeros((n_ch, n_boxes), dtype=np.int32)
        lo_tmp = np.empty(n_boxes, dtype=np.int32)
        hi_tmp = np.empty(n_boxes, dtype=np.int32)
        _octree_link_c()(
            box_levels=levels,
            box_starts=box_starts,
            child_octant=child_octant,
            level_starts=level_starts,
            out_parents=parents,
            out_child_flat_slot=child_flat_slot,
            out_lo_tmp=lo_tmp,
            out_hi_tmp=hi_tmp,
            n_log=max(2, n_boxes.bit_length() + 1),
        )
        if n_boxes > 1:
            nr_ids = np.arange(1, n_boxes, dtype=np.int32)
            _scatter_ch_c()(
                flat_slots=np.ascontiguousarray(child_flat_slot[1:]),
                box_ids=nr_ids,
                children_flat=children.ravel(),
            )
        sorted_pts = np.empty((n_pts, d), dtype=np.float64)
        _reorder_pts_c()(pts_in=pts, perm=perm, pts_out=sorted_pts)
        is_leaf_mask = (~np.any(children != 0, axis=0)).astype(np.int32)
        leaf_box_ids = np.flatnonzero(is_leaf_mask).astype(np.int32)
        timings["octree_compact"] = time.perf_counter() - t0

        return DeviceTree(
            dim=d,
            n_particles=n_pts,
            n_boxes=n_boxes,
            n_leaves=int(leaf_box_ids.shape[0]),
            n_levels=n_levels,
            root_origin=orig,
            root_extent=ext,
            particle_perm=perm,
            sorted_morton=sorted_keys,
            sorted_points=sorted_pts,
            box_starts=box_starts,
            box_ends=box_ends,
            parents=parents,
            children=children,
            child_octant=child_octant,
            levels=levels,
            centers=centers,
            coords=coords,
            leaf_box_ids=leaf_box_ids,
            level_start_box_nrs=level_starts,
            is_leaf_mask=is_leaf_mask,
            backend="loopty-c",
            stage_timings=timings,
            karras_left=k_left if keep_karras else None,
            karras_right=k_right if keep_karras else None,
            karras_parent=k_parent if keep_karras else None,
        )

    def _build_opencl(
        self,
        pts: np.ndarray,
        d: int,
        orig: np.ndarray,
        ext: float,
        max_ppl: int,
        max_lev: int,
        n_bits_axis: int,
        total_bits: int,
        pad_bits: int,
        keep_karras: bool,
        timings: dict[str, float],
    ) -> DeviceTree:
        """Execute all 4 Stage-1 compute sub-stages on OpenCL device buffers.

        All Morton encoding, radix sorting, Karras radix-tree construction, and
        octree compaction kernels run on device buffers; two compact metadata
        arrays (``levels`` boundaries and ``children`` leaf masks) are synced to
        host before returning host-accessible NumPy views in :class:`DeviceTree`.
        """
        import pyopencl.array as cla

        q = self.queue
        assert q is not None
        tf = self.transform
        n_pts = int(pts.shape[0])
        n_int = n_pts - 1
        n_ch = 1 << d
        n_log = max(2, n_pts.bit_length() + 1)
        lut_dev = to_device(q, _morton_dilation_lut(d))
        grid_scale = float(1 << n_bits_axis)
        max_coord = (1 << n_bits_axis) - 1

        # Step 1a: Device Morton encode
        q.finish()
        t0 = time.perf_counter()
        keys_dev = cla.empty(q, (n_pts,), dtype=np.int64)
        vals_dev = cla.empty(q, (n_pts,), dtype=np.int32)
        px_dev = to_device(q, np.ascontiguousarray(pts[:, 0], dtype=np.float64))
        py_dev = to_device(q, np.ascontiguousarray(pts[:, 1], dtype=np.float64))
        if d == 2:
            _launch_ocl_schedule(
                select_1d_schedule(_morton_2d_ocl, q, tf),
                q,
                n_items=n_pts,
                px=px_dev,
                py=py_dev,
                lut2=lut_dev,
                out_keys=keys_dev,
                out_vals=vals_dev,
                orig_x=float(orig[0]),
                orig_y=float(orig[1]),
                inv_ext=1.0 / ext,
                grid_scale=grid_scale,
                max_coord=max_coord,
            )
        else:
            pz_dev = to_device(
                q, np.ascontiguousarray(pts[:, 2], dtype=np.float64)
            )
            _launch_ocl_schedule(
                select_1d_schedule(_morton_3d_ocl, q, tf),
                q,
                n_items=n_pts,
                px=px_dev,
                py=py_dev,
                pz=pz_dev,
                lut3=lut_dev,
                out_keys=keys_dev,
                out_vals=vals_dev,
                orig_x=float(orig[0]),
                orig_y=float(orig[1]),
                orig_z=float(orig[2]),
                inv_ext=1.0 / ext,
                grid_scale=grid_scale,
                max_coord=max_coord,
            )
        q.finish()
        timings["morton_encode"] = time.perf_counter() - t0

        # Step 1b: Device 8-bit parallel radix sort
        t0 = time.perf_counter()
        skeys_dev, perm_dev = _device_radix_sort_ocl_bufs(
            keys_dev, vals_dev, q, n_bits=total_bits, transform=tf
        )
        q.finish()
        timings["radix_sort"] = time.perf_counter() - t0

        # Step 1c: Karras (2012) parallel binary radix tree on device
        t0 = time.perf_counter()
        k_left_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_right_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_lleaf_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_rleaf_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_delta_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_lo_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_hi_dev = cla.empty(q, (n_int,), dtype=np.int32)
        _launch_ocl_schedule(
            select_1d_schedule(_karras_ocl, q, tf),
            q,
            n_items=n_int,
            keys=skeys_dev,
            out_left=k_left_dev,
            out_right=k_right_dev,
            out_left_leaf=k_lleaf_dev,
            out_right_leaf=k_rleaf_dev,
            out_delta=k_delta_dev,
            out_lo=k_lo_dev,
            out_hi=k_hi_dev,
            n_log=n_log,
        )
        k_parent_dev = cla.zeros(q, (n_int,), dtype=np.int32)
        l_parent_dev = cla.zeros(q, (n_pts,), dtype=np.int32)
        s_kp = select_1d_schedule(_karras_parents_ocl, q, tf)
        _launch_ocl_schedule(
            s_kp,
            q,
            n_items=n_int,
            child_ids=k_left_dev,
            is_leaf=k_lleaf_dev,
            internal_parent=k_parent_dev,
            leaf_parent=l_parent_dev,
        )
        _launch_ocl_schedule(
            s_kp,
            q,
            n_items=n_int,
            child_ids=k_right_dev,
            is_leaf=k_rleaf_dev,
            internal_parent=k_parent_dev,
            leaf_parent=l_parent_dev,
        )
        q.finish()
        timings["karras_radix_tree"] = time.perf_counter() - t0

        # Step 1d: Compact Karras binary tree -> level-Morton quadtree/octree
        t0 = time.perf_counter()
        k_lev_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_rep_dev = cla.empty(q, (n_int,), dtype=np.int32)
        _launch_ocl_schedule(
            select_1d_schedule(_karras_rep_ocl, q, tf),
            q,
            n_items=n_int,
            k_delta=k_delta_dev,
            k_parent=k_parent_dev,
            out_lev=k_lev_dev,
            out_rep=k_rep_dev,
            dim_val=d,
            pad_bits=pad_bits,
            max_level=max_lev,
        )
        n_nodes = n_int + n_pts
        emit_cnt_dev = cla.empty(q, (n_nodes,), dtype=np.int32)
        start_lev_dev = cla.empty(q, (n_nodes,), dtype=np.int32)
        p_lo_dev = cla.empty(q, (n_nodes,), dtype=np.int32)
        p_hi_dev = cla.empty(q, (n_nodes,), dtype=np.int32)
        _launch_ocl_schedule(
            select_1d_schedule(_karras_count_ocl, q, tf),
            q,
            n_items=n_nodes,
            k_lev=k_lev_dev,
            k_rep=k_rep_dev,
            k_lo=k_lo_dev,
            k_hi=k_hi_dev,
            k_parent=k_parent_dev,
            leaf_parent=l_parent_dev,
            out_emit_cnt=emit_cnt_dev,
            out_start_lev=start_lev_dev,
            out_p_lo=p_lo_dev,
            out_p_hi=p_hi_dev,
            max_level=max_lev,
            max_ppl=max_ppl,
        )
        emit_off_dev, n_boxes = _device_exclusive_scan_ocl_buf(
            emit_cnt_dev, q, transform=tf
        )
        emit_offsets_dev = cla.empty(q, (n_nodes + 1,), dtype=np.int32)
        emit_offsets_dev[:n_nodes] = emit_off_dev
        emit_offsets_dev[n_nodes] = np.int32(n_boxes)
        raw_skeys_dev = cla.empty(q, (n_boxes,), dtype=np.int64)
        raw_bidx_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        raw_lev_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        raw_st_dev = cla.empty(q, (n_boxes,), dtype=np.int64)
        raw_en_dev = cla.empty(q, (n_boxes,), dtype=np.int64)
        _launch_ocl_schedule(
            select_1d_schedule(_karras_emit_ocl, q, tf),
            q,
            n_items=n_nodes,
            force_direct=True,
            emit_cnt_d=emit_cnt_dev.astype(np.int64, queue=q),
            start_lev=start_lev_dev,
            p_lo=p_lo_dev,
            p_hi=p_hi_dev,
            out_sort_keys=Rows(raw_skeys_dev, offsets=emit_offsets_dev),
            out_levels=Rows(raw_lev_dev, offsets=emit_offsets_dev),
            out_starts=Rows(raw_st_dev, offsets=emit_offsets_dev),
            out_ends=Rows(raw_en_dev, offsets=emit_offsets_dev),
        )
        select_1d_schedule(_iota_ocl, q, tf).launch(q, out=raw_bidx_dev)
        _, box_order_dev = _device_radix_sort_ocl_bufs(
            raw_skeys_dev, raw_bidx_dev, q, n_bits=40, transform=tf
        )

        levels_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        box_starts_dev = cla.empty(q, (n_boxes,), dtype=np.int64)
        box_ends_dev = cla.empty(q, (n_boxes,), dtype=np.int64)
        coords_dev = cla.empty(q, (n_boxes, d), dtype=np.int64)
        centers_dev = cla.empty(q, (d, n_boxes), dtype=np.float64)
        child_oct_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        _launch_ocl_schedule(
            select_1d_schedule(_octree_gather_ocl, q, tf),
            q,
            n_items=n_boxes,
            order=box_order_dev,
            raw_levels=raw_lev_dev,
            raw_starts=raw_st_dev,
            raw_ends=raw_en_dev,
            sorted_morton=skeys_dev,
            out_levels=levels_dev,
            out_starts=box_starts_dev,
            out_ends=box_ends_dev,
            out_coords=coords_dev,
            out_centers=centers_dev,
            out_child_octant=child_oct_dev,
            root_origin=to_device(q, orig),
            root_extent=ext,
            n_bits_axis=n_bits_axis,
        )
        levels = to_host(q, levels_dev).astype(np.int32, copy=False)
        level_starts, n_levels = _compute_level_starts(levels)
        parents_dev = cla.zeros(q, (n_boxes,), dtype=np.int32)
        child_flat_slot_dev = cla.zeros(q, (n_boxes,), dtype=np.int32)
        children_dev = cla.zeros(q, (n_ch, n_boxes), dtype=np.int32)
        lo_tmp_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        hi_tmp_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        _launch_ocl_schedule(
            select_1d_schedule(_octree_link_ocl, q, tf),
            q,
            n_items=n_boxes,
            box_levels=levels_dev,
            box_starts=box_starts_dev,
            child_octant=child_oct_dev,
            level_starts=to_device(
                q, np.ascontiguousarray(level_starts, dtype=np.int32)
            ),
            out_parents=parents_dev,
            out_child_flat_slot=child_flat_slot_dev,
            out_lo_tmp=lo_tmp_dev,
            out_hi_tmp=hi_tmp_dev,
            n_log=max(2, n_boxes.bit_length() + 1),
        )
        if n_boxes > 1:
            nr_ids_dev = to_device(q, np.arange(1, n_boxes, dtype=np.int32))
            select_1d_schedule(_scatter_ch_ocl, q, tf).launch(
                q,
                flat_slots=child_flat_slot_dev[1:].copy(),
                box_ids=nr_ids_dev,
                children_flat=children_dev.reshape(n_ch * n_boxes),
            )
        sorted_pts_dev = cla.empty(q, (n_pts, d), dtype=np.float64)
        select_1d_schedule(_reorder_pts_ocl, q, tf).launch(
            q,
            pts_in=to_device(q, pts),
            perm=perm_dev,
            pts_out=sorted_pts_dev,
        )
        q.finish()
        timings["octree_compact"] = time.perf_counter() - t0

        children = to_host(q, children_dev).astype(np.int32, copy=False)
        is_leaf_mask = (~np.any(children != 0, axis=0)).astype(np.int32)
        leaf_box_ids = np.flatnonzero(is_leaf_mask).astype(np.int32)
        return DeviceTree(
            dim=d,
            n_particles=n_pts,
            n_boxes=n_boxes,
            n_leaves=int(leaf_box_ids.shape[0]),
            n_levels=n_levels,
            root_origin=orig,
            root_extent=ext,
            particle_perm=to_host(q, perm_dev).astype(np.int32, copy=False),
            sorted_morton=to_host(q, skeys_dev).astype(np.int64, copy=False),
            sorted_points=to_host(q, sorted_pts_dev).astype(
                np.float64, copy=False
            ),
            box_starts=to_host(q, box_starts_dev).astype(np.int64, copy=False),
            box_ends=to_host(q, box_ends_dev).astype(np.int64, copy=False),
            parents=to_host(q, parents_dev).astype(np.int32, copy=False),
            children=children,
            child_octant=to_host(q, child_oct_dev).astype(np.int32, copy=False),
            levels=levels,
            centers=to_host(q, centers_dev).astype(np.float64, copy=False),
            coords=to_host(q, coords_dev).astype(np.int64, copy=False),
            leaf_box_ids=leaf_box_ids,
            level_start_box_nrs=level_starts,
            is_leaf_mask=is_leaf_mask,
            backend="opencl",
            stage_timings=timings,
            karras_left=(
                to_host(q, k_left_dev).astype(np.int32, copy=False)
                if keep_karras
                else None
            ),
            karras_right=(
                to_host(q, k_right_dev).astype(np.int32, copy=False)
                if keep_karras
                else None
            ),
            karras_parent=(
                to_host(q, k_parent_dev).astype(np.int32, copy=False)
                if keep_karras
                else None
            ),
        )

    def _build_numpy(
        self,
        pts: np.ndarray,
        d: int,
        orig: np.ndarray,
        ext: float,
        max_ppl: int,
        max_lev: int,
        n_bits_axis: int,
        pad_bits: int,
        keep_karras: bool,
        timings: dict[str, float],
    ) -> DeviceTree:
        """Pure-NumPy reference implementation of Stage 1."""
        n_pts = int(pts.shape[0])
        n_int = n_pts - 1
        n_ch = 1 << d
        grid_scale = float(1 << n_bits_axis)
        max_coord = (1 << n_bits_axis) - 1

        t0 = time.perf_counter()
        coords_p = np.clip(
            np.floor((pts - orig[None, :]) / ext * grid_scale).astype(np.int64),
            0,
            max_coord,
        )
        lut = _morton_dilation_lut(d)
        n_bytes = 4 if d == 2 else 3
        raw_keys = np.zeros(n_pts, dtype=np.int64)
        for b in range(n_bytes):
            sh = np.int64(8 * b)
            chunk = lut[(coords_p[:, 0] >> sh) & 255]
            for ax in range(1, d):
                chunk = chunk | (
                    lut[(coords_p[:, ax] >> sh) & 255] << np.int64(ax)
                )
            raw_keys = raw_keys | (chunk << np.int64(8 * d * b))
        timings["morton_encode"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        perm = np.argsort(raw_keys, kind="stable").astype(np.int32)
        sorted_keys = np.ascontiguousarray(raw_keys[perm], dtype=np.int64)
        timings["radix_sort"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        (
            k_left,
            k_right,
            _,
            _,
            k_delta,
            k_lo,
            k_hi,
            k_parent,
            l_parent,
        ) = _karras_radix_tree_numpy(sorted_keys)
        timings["karras_radix_tree"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        k_lev = np.clip((k_delta - pad_bits) // d, 0, max_lev)
        k_cnt = k_hi - k_lo + 1
        raw_boxes: list[tuple[int, int, int]] = []

        def _oct_rep(node: int) -> int:
            lv = int(k_lev[node])
            cur = node
            for _ in range(d - 1):
                if cur == 0:
                    break
                p = int(k_parent[cur])
                if int(k_lev[p]) != lv:
                    break
                cur = p
            return cur

        for i in range(n_int):
            lev_u = int(k_lev[i])
            cnt_u = int(k_cnt[i])
            lo_i, hi_i = int(k_lo[i]), int(k_hi[i]) + 1
            if i == 0:
                end_l = 0 if cnt_u <= max_ppl else lev_u
                for lv in range(end_l + 1):
                    raw_boxes.append((lv, lo_i, hi_i))
            else:
                p0 = int(k_parent[i])
                p0_lev = int(k_lev[p0])
                if p0_lev < lev_u and p0_lev < max_lev:
                    rep = _oct_rep(p0)
                    if int(k_cnt[rep]) > max_ppl:
                        end_l = p0_lev + 1 if cnt_u <= max_ppl else lev_u
                        for lv in range(p0_lev + 1, end_l + 1):
                            raw_boxes.append((lv, lo_i, hi_i))
        for p_idx in range(n_pts):
            p0 = int(l_parent[p_idx])
            p0_lev = int(k_lev[p0])
            if p0_lev < max_lev:
                rep = _oct_rep(p0)
                if int(k_cnt[rep]) > max_ppl:
                    raw_boxes.append((p0_lev + 1, p_idx, p_idx + 1))

        raw_boxes.sort(key=lambda t: (t[0], t[1]))
        n_boxes = len(raw_boxes)
        levels = np.asarray([b[0] for b in raw_boxes], dtype=np.int32)
        box_starts = np.asarray([b[1] for b in raw_boxes], dtype=np.int64)
        box_ends = np.asarray([b[2] for b in raw_boxes], dtype=np.int64)
        sorted_coords_p = coords_p[perm]
        shifts = (n_bits_axis - levels.astype(np.int64))[:, None]
        coords = np.ascontiguousarray(
            sorted_coords_p[box_starts] >> shifts, dtype=np.int64
        )
        h_arr = ext / (np.int64(1) << levels.astype(np.int64)).astype(np.float64)
        centers = np.ascontiguousarray(
            orig[:, None] + (coords.T.astype(np.float64) + 0.5) * h_arr[None, :],
            dtype=np.float64,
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
            if b0_s == b1_s:
                continue
            p_starts = box_starts[p0_s:p1_s]
            c_starts = box_starts[b0_s:b1_s]
            p_rel = np.searchsorted(p_starts, c_starts, side="right") - 1
            p_ids = (p0_s + p_rel).astype(np.int32)
            b_ids = np.arange(b0_s, b1_s, dtype=np.int32)
            parents[b_ids] = p_ids
            children[child_octant[b_ids], p_ids] = b_ids

        sorted_pts = np.ascontiguousarray(pts[perm], dtype=np.float64)
        is_leaf_mask = (~np.any(children != 0, axis=0)).astype(np.int32)
        leaf_box_ids = np.flatnonzero(is_leaf_mask).astype(np.int32)
        timings["octree_compact"] = time.perf_counter() - t0
        return DeviceTree(
            dim=d,
            n_particles=n_pts,
            n_boxes=n_boxes,
            n_leaves=int(leaf_box_ids.shape[0]),
            n_levels=n_levels,
            root_origin=orig,
            root_extent=ext,
            particle_perm=perm,
            sorted_morton=sorted_keys,
            sorted_points=sorted_pts,
            box_starts=box_starts,
            box_ends=box_ends,
            parents=parents,
            children=children,
            child_octant=child_octant,
            levels=levels,
            centers=centers,
            coords=coords,
            leaf_box_ids=leaf_box_ids,
            level_start_box_nrs=level_starts,
            is_leaf_mask=is_leaf_mask,
            backend="numpy",
            stage_timings=timings,
            karras_left=k_left if keep_karras else None,
            karras_right=k_right if keep_karras else None,
            karras_parent=k_parent if keep_karras else None,
        )

def build_device_tree(
    points: np.ndarray,
    dim: int | None = None,
    max_particles_per_leaf: int = 16,
    *,
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
    origin: np.ndarray | Sequence[float] | None = None,
    extent: float | None = None,
    max_level: int | None = None,
    keep_karras: bool = False,
) -> DeviceTree:
    """Build an FMM quadtree or octree from *points* using device compute kernels.

    Executes 64-bit Morton encoding, multi-pass 8-bit parallel radix sort,
    Karras (2012) parallel binary radix tree construction, and level-Morton
    octree compaction on Native-C AVX-512 OpenMP or OpenCL GPU/CPU. On OpenCL
    devices, all compute kernels operate on device buffers with lightweight
    host metadata syncs for level boundaries and returns host-accessible arrays
    in :class:`DeviceTree`.
    """
    builder = DeviceTreeBuilder(backend=backend, queue=queue, transform=transform)
    return builder.build(
        points,
        dim=dim,
        max_particles_per_leaf=max_particles_per_leaf,
        origin=origin,
        extent=extent,
        max_level=max_level,
        keep_karras=keep_karras,
    )
