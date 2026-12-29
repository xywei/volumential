# SPDX-License-Identifier: MIT
"""DMK kernel protocol, plane-wave plan dataclasses, and tree-topology builders."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from volumential._runtime.device import to_host
from volumential.dmk.ops import (
    dmk_verify_uniform_leaf_axis,
)
from volumential.dmk.solver._device_cache import (
    _SMALL_TREE_LEAF_THRESHOLD,
    _require_pyopencl,
)
from volumential.dmk.splitting import DMKPlanSpec


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


@runtime_checkable
class DMKKernelProtocol(Protocol):
    """Protocol implemented by DMK kernel definitions (scalar or vector/dyadic)."""

    dim: int
    n_in: int
    n_out: int
    is_complex: bool

    def eval_local_residual(self, r_vec: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate local residual :math:`G_{\\mathrm{local}}(\\mathbf{r}; \\sigma)`.
        """
        ...

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate difference symbol :math:`\\hat{D}(\\mathbf{k}; \\sigma_f,
        \\sigma_c)`.
        """
        ...

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate windowed root symbol
        :math:`\\hat{G}_{\\mathrm{root}}(\\mathbf{k}; \\sigma_0)`.
        """
        ...


@dataclass(frozen=True)
class _PWSlabPlan:
    """Precomputed axis-0 slab descriptor for memory-bounded directional PW pass."""

    halo_proxy_slots_dev: pyopencl.array.Array
    tgt_proxy_slots_dev: pyopencl.array.Array
    inner_offset: int
    inner_count: int
    nbr_self_0_dev: pyopencl.array.Array
    nbr_minus_dev: tuple[pyopencl.array.Array, ...]
    has_minus_dev: tuple[pyopencl.array.Array, ...]
    nbr_plus_dev: tuple[pyopencl.array.Array, ...]
    has_plus_dev: tuple[pyopencl.array.Array, ...]
    halo_start: int = 0
    halo_stop: int = 0
    plane_size: int = 0
    tgt_slice: tuple[int, int] | None = None


@dataclass(frozen=True)
class _PWCSRChunkPlan:
    """Precomputed target-box chunk descriptor for memory-bounded CSR PW pass."""

    src_proxy_slots_dev: pyopencl.array.Array
    tgt_proxy_slots_dev: pyopencl.array.Array
    csr_starts_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_sids_1d_dev: tuple[pyopencl.array.Array, ...]


@dataclass(frozen=True)
class _LevelPWPlan:
    """Precomputed device-resident data for one DMK plane-wave level."""

    level: int
    box_extent: float
    n_active: int
    n_pairs: int
    active_boxes_host: np.ndarray
    active_boxes_dev: pyopencl.array.Array
    csr_starts_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_sids_1d_dev: tuple[pyopencl.array.Array, ...]
    shifts_1d_dev: tuple[pyopencl.array.Array, ...]
    symbol_dev: pyopencl.array.Array
    proxy2pw_mats_dev: tuple[pyopencl.array.Array, ...]
    pw2proxy_mats_dev: tuple[pyopencl.array.Array, ...]
    zero_val_host: np.ndarray
    nbr_minus_dev: tuple[pyopencl.array.Array, ...] | None = None
    has_minus_dev: tuple[pyopencl.array.Array, ...] | None = None
    nbr_plus_dev: tuple[pyopencl.array.Array, ...] | None = None
    has_plus_dev: tuple[pyopencl.array.Array, ...] | None = None
    shifts_minus_dev: tuple[pyopencl.array.Array, ...] | None = None
    shifts_plus_dev: tuple[pyopencl.array.Array, ...] | None = None
    grid_spans: tuple[int, ...] | None = None
    csr_starts_host: np.ndarray | None = None
    pair_sbox_host: np.ndarray | None = None
    pair_shift_ids_host: np.ndarray | None = None
    slabs: tuple[_PWSlabPlan, ...] | None = None
    csr_chunks: tuple[_PWCSRChunkPlan, ...] | None = None
    sym_real_mats_dev: tuple[pyopencl.array.Array, ...] | None = None
    active_slice: tuple[int, int] | None = None


@dataclass(frozen=True)
class _OctantLevelMap:
    """Per-octant child/parent index arrays at a tree level."""

    level: int
    slot_children_dev: tuple[pyopencl.array.Array | None, ...]
    slot_parents_dev: tuple[pyopencl.array.Array | None, ...]
    shared_parents_dev: pyopencl.array.Array | None = None
    shared_parents_slice: tuple[int, int] | None = None
    oct_children_dev: pyopencl.array.Array | None = None


def _normalize_kernel_eval(
    arr: np.ndarray, n_out: int, n_in: int, tail_shape: tuple[int, ...]
) -> np.ndarray:
    """Normalize kernel evaluation output to shape ``(n_out, n_in, *tail_shape)``."""
    arr = np.asarray(arr)
    if arr.shape == (n_out, n_in, *tail_shape):
        return np.ascontiguousarray(arr)
    if n_out == 1 and n_in == 1 and arr.shape == tail_shape:
        return np.ascontiguousarray(arr.reshape(1, 1, *tail_shape))
    if arr.shape == (*tail_shape, n_out, n_in):
        return np.ascontiguousarray(np.moveaxis(arr, (-2, -1), (0, 1)))
    raise ValueError(
        f"kernel returned shape {arr.shape}; expected "
        f"{(n_out, n_in, *tail_shape)} (or {tail_shape} for scalar)"
    )


def _resolve_plan_sigma(
    plan: DMKPlanSpec, level: int, box_extent: float | None = None
) -> float:
    """Extract splitting scale :math:`\\sigma_\\ell` for *level* from *plan*."""
    _ = box_extent
    if level == 0:
        return float(plan.root_level.sigma_fine)
    if level - 1 < len(plan.diff_levels):
        return float(plan.diff_levels[level - 1].sigma_fine)
    return float(plan.root_level.sigma_fine) * (0.5**level)


def _resolve_plan_pw_grid(
    plan: DMKPlanSpec,
    dim: int,
    level: int,
    box_extent: float,
    *,
    is_root: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(k_1d, w_1d, window_radius)`` for a root or difference level."""
    if is_root:
        if not math.isclose(
            float(plan.root_extent), float(box_extent), rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                f"DMK plan root_extent ({float(plan.root_extent)!r}) does not match "
                f"tree root_extent ({float(box_extent)!r})"
            )
        lvl = plan.root_level
        r_trunc = math.sqrt(dim) * float(box_extent)
    else:
        lvl = plan.diff_levels[level]
        if not math.isclose(
            float(lvl.box_extent), float(box_extent), rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                f"DMK plan level {level} box_extent ({float(lvl.box_extent)!r}) "
                "does not "
                f"match tree box_extent ({float(box_extent)!r})"
            )
        r_trunc = 0.0
    return (
        np.asarray(lvl.k_1d, dtype=np.float64),
        np.asarray(lvl.w_1d, dtype=np.float64) / (2.0 * math.pi),
        r_trunc,
    )


def _default_workspace_bytes(queue: cl.CommandQueue | None) -> int:
    """Choose a portable device-scaled default DMK workspace budget (bytes)."""
    dev = getattr(queue, "device", None)
    if dev is None:
        return 256 << 20
    cl, _ = _require_pyopencl()
    gmem = int(getattr(dev, "global_mem_size", 0))
    max_alloc = int(getattr(dev, "max_mem_alloc_size", 0))
    is_gpu = bool(dev.type & cl.device_type.GPU)
    if is_gpu:
        target = max(256 << 20, min(gmem // 6, 8 << 30)) if gmem > 0 else (256 << 20)
        if max_alloc > 0:
            target = min(max_alloc // 2, target)
    else:
        target = (
            max(512 << 20, min(gmem // 16, 4 << 30)) if gmem > 0 else (512 << 20)
        )
        if max_alloc > 0:
            target = min(max_alloc // 4, target)
    return max(1 << 20, int(target))


def _build_leaf_gather_indices(
    tree_sources: np.ndarray,
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_source_starts: np.ndarray,
    box_source_counts: np.ndarray,
    root_extent: float,
    q_nodes_1d: np.ndarray,
    *,
    order: str = "C",
    check_unique: bool = False,
) -> np.ndarray:
    """Build ``(n_leaves, n_q)`` int64 gather indices mapping points to tensor order.
    """
    dim = int(tree_sources.shape[0])
    q_order = int(q_nodes_1d.size)
    n_q = q_order**dim
    n_leaves = int(leaf_boxes.size)
    if n_leaves == 0:
        return np.empty((0, n_q), dtype=np.int64)

    counts = box_source_counts[leaf_boxes]
    bad = np.flatnonzero(counts != n_q)
    if bad.size > 0:
        i0 = int(bad[0])
        raise ValueError(
            f"leaf box {int(leaf_boxes[i0])} has {int(counts[i0])} points, "
            f"expected q_order**dim = {n_q}"
        )

    gather_idx = np.empty((n_leaves, n_q), dtype=np.int64)
    strides = np.array(
        [
            q_order**ax if order == "F" else q_order ** (dim - 1 - ax)
            for ax in range(dim)
        ],
        dtype=np.int64,
    )
    begs = box_source_starts[leaf_boxes].astype(np.int64, copy=False)
    leaf_extents = root_extent * np.exp2(-box_levels[leaf_boxes].astype(np.float64))
    q_range = np.arange(n_q, dtype=np.int64)[None, :]

    chunk_size = max(
        1, min(n_leaves, (64 * 1024 * 1024) // max(1, n_q * q_order * 8))
    )
    for c0 in range(0, n_leaves, chunk_size):
        c1 = min(n_leaves, c0 + chunk_size)
        nc = c1 - c0
        sub_leaves = leaf_boxes[c0:c1]
        raw_idx = begs[c0:c1, None] + q_range
        inv_half_ext = (2.0 / leaf_extents[c0:c1])[:, None]
        centers = box_centers[:, sub_leaves]

        local_flat = np.zeros((nc, n_q), dtype=np.int64)
        for ax in range(dim):
            ref_ax = (
                tree_sources[ax, raw_idx] - centers[ax, :, None]
            ) * inv_half_ext
            diffs = np.abs(ref_ax[:, :, None] - q_nodes_1d[None, None, :])
            idx_ax = np.argmin(diffs, axis=2)
            min_diffs = np.take_along_axis(diffs, idx_ax[:, :, None], axis=2)[
                :, :, 0
            ]
            if float(np.max(min_diffs)) > 1e-6:
                bid = int(sub_leaves[int(np.argmax(np.max(min_diffs, axis=1)))])
                raise ValueError(
                    f"leaf box {bid} points do not lie on the {q_order}-point "
                    "tensor-product Gauss-Legendre grid"
                )
            local_flat += idx_ax * strides[ax]

        if check_unique:
            seen = np.zeros((nc, n_q), dtype=bool)
            seen[np.arange(nc, dtype=np.int64)[:, None], local_flat] = True
            if not bool(np.all(seen)):
                bid = int(sub_leaves[int(np.flatnonzero(~np.all(seen, axis=1))[0])])
                raise ValueError(
                    f"leaf box {bid} contains duplicate or missing nodes on the "
                    f"{q_order}-point tensor-product Gauss-Legendre grid"
                )

        order_chunk = np.empty((nc, n_q), dtype=np.int64)
        order_chunk[np.arange(nc, dtype=np.int64)[:, None], local_flat] = raw_idx
        gather_idx[c0:c1] = order_chunk

    return np.ascontiguousarray(gather_idx, dtype=np.int64)


def _try_build_leaf_gather_indices_device(
    queue: cl.CommandQueue | None,
    tree: Any,
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_source_starts: np.ndarray,
    box_source_counts: np.ndarray,
    root_extent: float,
    q_nodes_1d: np.ndarray,
    *,
    n_pts: int,
    idx_dtype: np.dtype,
    transform: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fast gather-index builder for uniform intra-leaf ordering.

    Uses a host NumPy fast path for small trees (``n_leaves < 1024``) to avoid
    OpenCL compile/launch latency during setup, and verifies on device for large
    trees so particle coordinates never touch host memory.
    """
    _ = idx_dtype
    if queue is None:
        return None
    _, cla = _require_pyopencl()
    dim = int(box_centers.shape[0])
    q_order = int(q_nodes_1d.size)
    n_q = q_order**dim
    n_leaves = int(leaf_boxes.size)
    if n_leaves == 0 or n_leaves * n_q != int(n_pts):
        return None
    if len(tree.sources) != dim or not all(
        isinstance(c, cla.Array) and c.flags.c_contiguous for c in tree.sources
    ):
        return None

    if np.any(box_source_counts[leaf_boxes] != n_q):
        return None

    begs = box_source_starts[leaf_boxes].astype(np.int64, copy=False)
    if np.any((begs < 0) | ((begs % n_q) != 0)):
        return None
    leaf_blocks = (begs // n_q).astype(np.int64, copy=False)
    if int(leaf_blocks.max()) >= n_leaves:
        return None
    seen_blk = np.zeros(n_leaves, dtype=bool)
    seen_blk[leaf_blocks] = True
    if not bool(np.all(seen_blk)):
        return None

    # Small-tree host NumPy fast path: download all n_pts once (tiny) and avoid
    # OpenCL kernel compile/launch overhead during setup.
    use_host_fast = n_leaves < _SMALL_TREE_LEAF_THRESHOLD
    src_host_axes = (
        [
            np.asarray(
                tree.sources[ax].with_queue(queue).get(queue=queue), dtype=np.float64
            )
            for ax in range(dim)
        ]
        if use_host_fast
        else None
    )

    bid0, beg0 = int(leaf_boxes[0]), int(begs[0])
    inv_h0 = 2.0 / (float(root_extent) * (0.5 ** int(box_levels[bid0])))
    strides = np.array(
        [q_order ** (dim - 1 - ax) for ax in range(dim)], dtype=np.int64
    )
    local_flat0 = np.zeros(n_q, dtype=np.int64)
    idx_axes0: list[np.ndarray] = []
    for ax in range(dim):
        if src_host_axes is not None:
            pts0_ax = src_host_axes[ax][beg0 : beg0 + n_q]
        else:
            pts0_ax = np.asarray(
                tree.sources[ax]
                .with_queue(queue)[beg0 : beg0 + n_q]
                .get(queue=queue),
                dtype=np.float64,
            )
        ref_ax = (pts0_ax - float(box_centers[ax, bid0])) * inv_h0
        diffs = np.abs(ref_ax[:, None] - q_nodes_1d[None, :])
        idx_ax = np.argmin(diffs, axis=1)
        if float(np.max(diffs[np.arange(n_q), idx_ax])) > 1e-6:
            return None
        local_flat0 += idx_ax * strides[ax]
        idx_axes0.append(idx_ax)

    seen_q = np.zeros(n_q, dtype=bool)
    seen_q[local_flat0] = True
    if not bool(np.all(seen_q)):
        return None

    perm0 = np.empty(n_q, dtype=np.int64)
    perm0[local_flat0] = np.arange(n_q, dtype=np.int64)
    ref_nodes_nd = np.stack(
        [q_nodes_1d[idx_axes0[ax][perm0]] for ax in range(dim)], axis=0
    )
    leaf_inv_half = 2.0 / (
        root_extent * np.exp2(-box_levels[leaf_boxes].astype(np.float64))
    )

    if src_host_axes is not None:
        for ax in range(dim):
            src_2d = src_host_axes[ax].reshape(n_leaves, n_q)
            err = (
                src_2d[leaf_blocks][:, perm0] - box_centers[ax, leaf_boxes][:, None]
            ) * leaf_inv_half[:, None] - ref_nodes_nd[ax][None, :]
            if float(np.max(np.abs(err))) > 1e-6:
                return None
    else:
        leaf_inv_half_ext_dev = cla.to_device(
            queue, np.ascontiguousarray(leaf_inv_half, dtype=np.float64)
        )
        leaf_block_dev = cla.to_device(
            queue, np.ascontiguousarray(leaf_blocks, dtype=np.int32)
        )
        perm0_i32_dev = cla.to_device(
            queue, np.ascontiguousarray(perm0, dtype=np.int32)
        )
        for ax in range(dim):
            src_ax_2d = tree.sources[ax].with_queue(queue).reshape(n_leaves, n_q)
            leaf_center_ax_dev = cla.to_device(
                queue,
                np.ascontiguousarray(box_centers[ax, leaf_boxes], dtype=np.float64),
            )
            ref_ax_dev = cla.to_device(queue, np.ascontiguousarray(ref_nodes_nd[ax]))
            bad_dev, evt = dmk_verify_uniform_leaf_axis(
                queue,
                src_ax_2d,
                leaf_block_dev,
                perm0_i32_dev,
                leaf_center_ax_dev,
                leaf_inv_half_ext_dev,
                ref_ax_dev,
                tol=1e-6,
                transform=transform,
            )
            evt.wait()
            if bool(np.any(bad_dev.get(queue=queue) != 0)):
                return None

    return perm0, local_flat0, leaf_blocks.astype(np.int32, copy=False), begs


def _find_colleagues_at_level(
    level_boxes: np.ndarray,
    box_centers: np.ndarray,
    is_leaf: np.ndarray,
    box_extent: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric Rule-B colleague CSR for *level_boxes* (vectorized NumPy)."""
    dim = int(box_centers.shape[0])
    n_lev = int(level_boxes.size)
    empty = (
        np.empty(0, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty((0, dim), dtype=np.int32),
    )
    if n_lev == 0 or bool(np.all(is_leaf[level_boxes])):
        return empty

    lev_is_leaf = is_leaf[level_boxes]
    centers = box_centers[:, level_boxes].T
    origin = np.min(centers, axis=0)
    grid_idx = np.rint((centers - origin[None, :]) / box_extent).astype(np.int64)
    spans = np.max(grid_idx, axis=0) + 3
    strides = np.empty(dim, dtype=np.int64)
    st = 1
    for ax in range(dim - 1, -1, -1):
        strides[ax] = st
        st *= int(spans[ax])
    keys = (grid_idx + 1) @ strides
    sort_ord = np.argsort(keys)
    sorted_keys = keys[sort_ord]

    offsets = (
        np.array(np.meshgrid(*([(-1, 0, 1)] * dim), indexing="ij"), dtype=np.int64)
        .reshape(dim, -1)
        .T
    )
    pos_all = np.arange(n_lev, dtype=np.int32)
    tol = 1.01 * box_extent
    t_parts, s_parts, sid_parts = [], [], []

    for off in offsets:
        q_keys = keys - int(off @ strides)
        idx = np.searchsorted(sorted_keys, q_keys)
        in_b = idx < n_lev
        safe_idx = np.where(in_b, idx, 0)
        matched = in_b & (sorted_keys[safe_idx] == q_keys)
        if not bool(np.any(matched)):
            continue
        pos_t = pos_all[matched]
        pos_s = sort_ord[safe_idx[matched]].astype(np.int32, copy=False)
        keep = ~(lev_is_leaf[pos_t] & lev_is_leaf[pos_s])
        if not bool(np.any(keep)):
            continue
        pos_t, pos_s = pos_t[keep], pos_s[keep]
        geo_ok = np.max(np.abs(centers[pos_t] - centers[pos_s]), axis=1) <= tol
        if not bool(np.all(geo_ok)):
            pos_t, pos_s = pos_t[geo_ok], pos_s[geo_ok]
        if pos_t.size == 0:
            continue
        t_parts.append(pos_t)
        s_parts.append(pos_s)
        sid_parts.append(
            np.broadcast_to((off + 1).astype(np.int32), (pos_t.size, dim))
        )

    if not t_parts:
        return empty

    t_arr, s_arr = np.concatenate(t_parts), np.concatenate(s_parts)
    sid_arr = np.concatenate(sid_parts, axis=0)
    active_pos = np.unique(np.concatenate([t_arr, s_arr]))
    n_active = int(active_pos.size)
    pos_to_act = np.full(n_lev, -1, dtype=np.int32)
    pos_to_act[active_pos] = np.arange(n_active, dtype=np.int32)

    t_act = pos_to_act[t_arr]
    order = np.argsort(t_act, kind="stable")
    t_act = t_act[order]
    s_act = np.ascontiguousarray(pos_to_act[s_arr][order], dtype=np.int32)
    sid_arr = np.ascontiguousarray(sid_arr[order], dtype=np.int32)

    counts = np.bincount(t_act, minlength=n_active).astype(np.int32)
    csr_starts = np.empty(n_active + 1, dtype=np.int32)
    csr_starts[0] = 0
    np.cumsum(counts, out=csr_starts[1:])
    return (
        np.ascontiguousarray(level_boxes[active_pos], dtype=np.int32),
        csr_starts,
        s_act,
        sid_arr,
    )


def _build_cartesian_neighbors(
    spans: tuple[int, ...],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build per-axis ``(nbr_minus, nbr_plus)`` arrays for a C-ordered Cartesian
    grid.
    """
    dim = len(spans)
    n_total = int(math.prod(spans))
    strides = [int(math.prod(spans[a + 1 :])) for a in range(dim)]
    idx = np.arange(n_total, dtype=np.int32)
    nbr_minus, nbr_plus = [], []
    for ax in range(dim):
        st, sp = strides[ax], spans[ax]
        coord = (idx // st) % sp
        nbr_minus.append(
            np.ascontiguousarray(np.where(coord > 0, idx - st, -1), dtype=np.int32)
        )
        nbr_plus.append(
            np.ascontiguousarray(
                np.where(coord + 1 < sp, idx + st, -1), dtype=np.int32
            )
        )
    return nbr_minus, nbr_plus


def _try_build_directional_neighbors(
    active_boxes: np.ndarray,
    box_centers: np.ndarray,
    is_leaf: np.ndarray,
    box_extent: float,
) -> tuple[np.ndarray, tuple[int, ...], list[np.ndarray], list[np.ndarray]] | None:
    """Build C-ordered Cartesian grid metadata if *active_boxes* form a complete non-
    leaf lattice.
    """
    n_active = int(active_boxes.size)
    if n_active <= 1 or np.any(is_leaf[active_boxes]):
        return None
    dim = int(box_centers.shape[0])
    centers = box_centers[:, active_boxes].T
    origin = np.min(centers, axis=0)
    coords = np.rint((centers - origin[None, :]) / box_extent).astype(np.int64)
    if (
        np.max(np.abs((centers - origin[None, :]) - coords * box_extent))
        > 1e-4 * box_extent
    ):
        return None
    spans = tuple(int(s) for s in (np.max(coords, axis=0) + 1))
    if int(math.prod(spans)) != n_active:
        return None
    strides = np.array(
        [int(math.prod(spans[a + 1 :])) for a in range(dim)], dtype=np.int64
    )
    flat_keys = coords @ strides
    if np.unique(flat_keys).size != n_active:
        return None
    ordered_active = np.ascontiguousarray(
        active_boxes[np.argsort(flat_keys, kind="stable")], dtype=np.int32
    )
    nbr_minus, nbr_plus = _build_cartesian_neighbors(spans)
    return ordered_active, spans, nbr_minus, nbr_plus


def _try_hermitian_halfspace_axis(
    k_1d: np.ndarray,
    w_1d: np.ndarray,
    *,
    is_complex: bool,
    dim: int,
    n_out: int,
    n_in: int,
    eval_probe: Callable[[tuple[np.ndarray, ...]], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k_last, w_last)`` sliced to the Hermitian half-space when exact."""
    n_pw = int(k_1d.size)
    if (
        is_complex
        or n_pw < 3
        or not (
            np.allclose(k_1d, -k_1d[::-1], atol=1e-12, rtol=1e-12)
            and np.allclose(w_1d, w_1d[::-1], atol=1e-12, rtol=1e-12)
        )
    ):
        return k_1d, w_1d

    k_scale = float(k_1d[-1]) if float(k_1d[-1]) > 0.0 else 1.0
    p_vecs = np.array(
        [
            [(0.25 + 0.17 * a + 0.21 * j) * k_scale for j in range(3)]
            for a in range(dim)
        ],
        dtype=np.float64,
    )
    s_pos = _normalize_kernel_eval(eval_probe(tuple(p_vecs)), n_out, n_in, (3,))
    s_neg = _normalize_kernel_eval(eval_probe(tuple(-p_vecs)), n_out, n_in, (3,))
    if np.iscomplexobj(s_pos) and float(
        np.max(np.abs(np.imag(s_pos)))
    ) > 1e-12 * max(float(np.max(np.abs(s_pos))), 1.0):
        return k_1d, w_1d
    if not np.allclose(s_pos, s_neg, atol=1e-12, rtol=1e-11):
        return k_1d, w_1d

    mid = n_pw // 2
    if n_pw % 2 == 1 and abs(float(k_1d[mid])) <= 1e-14 * max(k_scale, 1.0):
        w_half = np.ascontiguousarray(w_1d[mid:], dtype=np.float64).copy()
        w_half[1:] *= 2.0
        return np.ascontiguousarray(k_1d[mid:], dtype=np.float64), w_half
    if n_pw % 2 == 0 and float(k_1d[mid]) > 0.0:
        return (
            np.ascontiguousarray(k_1d[mid:], dtype=np.float64),
            np.ascontiguousarray(2.0 * w_1d[mid:], dtype=np.float64),
        )
    return k_1d, w_1d


def _build_list1_leaf_pairs(
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    root_extent: float,
    trav: Any | None,
    queue: cl.CommandQueue | None = None,
) -> list[tuple[int, int]]:
    """Return all List 1 leaf pairs ``(leaf_pos_t, leaf_pos_s)``."""
    n_leaves = int(leaf_boxes.size)
    box_to_leaf = np.full(int(box_levels.size), -1, dtype=np.int32)
    box_to_leaf[leaf_boxes] = np.arange(n_leaves, dtype=np.int32)

    if trav is not None:
        tboxes = to_host(queue, trav.target_boxes).astype(np.int32)
        starts = to_host(queue, trav.neighbor_source_boxes_starts).astype(np.int64)
        lists = to_host(queue, trav.neighbor_source_boxes_lists).astype(np.int32)
        pairs: list[tuple[int, int]] = []
        for idx, tb in enumerate(tboxes.tolist()):
            lt = int(box_to_leaf[tb])
            if lt < 0:
                continue
            for sb in lists[int(starts[idx]) : int(starts[idx + 1])].tolist():
                ls = int(box_to_leaf[sb])
                if ls >= 0:
                    pairs.append((lt, ls))
        return pairs

    if n_leaves == 0:
        return []
    centers = box_centers[:, leaf_boxes].T
    dim = int(centers.shape[1])
    leaf_levs = box_levels[leaf_boxes].astype(np.int32)
    extents = root_extent * np.exp2(-leaf_levs.astype(np.float64))
    root_origin = box_centers[:, 0] - 0.5 * root_extent

    grid_by_lev: dict[int, dict[tuple[int, ...], int]] = {}
    leaves_by_lev: dict[int, list[int]] = {}
    coords_all: list[tuple[int, ...]] = []
    for lt in range(n_leaves):
        lev = int(leaf_levs[lt])
        coord = tuple(
            math.floor((centers[lt, a] - root_origin[a]) / float(extents[lt]))
            for a in range(dim)
        )
        coords_all.append(coord)
        grid_by_lev.setdefault(lev, {})[coord] = lt
        leaves_by_lev.setdefault(lev, []).append(lt)

    same_offsets = list(itertools.product((-1, 0, 1), repeat=dim))
    fine_offsets = list(itertools.product((-1, 0, 1, 2), repeat=dim))
    levels_present = sorted(grid_by_lev)

    pairs = []
    for lt in range(n_leaves):
        lev_t, ext_t, c_t, coord_t = (
            int(leaf_levs[lt]),
            float(extents[lt]),
            centers[lt],
            coords_all[lt],
        )
        for lev_s in levels_present:
            g_s = grid_by_lev[lev_s]
            ext_s = float(root_extent * (0.5**lev_s))
            thresh = 0.5 * (ext_t + ext_s) + 1e-10 * min(ext_t, ext_s)
            if lev_s == lev_t:
                cands = (
                    g_s.get(tuple(coord_t[a] + off[a] for a in range(dim)))
                    for off in same_offsets
                )
            elif lev_s == lev_t - 1:
                p_coord = tuple(coord_t[a] >> 1 for a in range(dim))
                cands = (
                    g_s.get(tuple(p_coord[a] + off[a] for a in range(dim)))
                    for off in same_offsets
                )
            elif lev_s == lev_t + 1:
                cands = (
                    g_s.get(tuple((coord_t[a] << 1) + off[a] for a in range(dim)))
                    for off in fine_offsets
                )
            else:
                cands = iter(leaves_by_lev[lev_s])
            for ls in cands:
                if (
                    ls is not None
                    and float(np.max(np.abs(centers[ls] - c_t))) <= thresh
                ):
                    pairs.append((lt, ls))
    return pairs


def _dedup_shared_parent_devs(
    pa_hosts: list[np.ndarray | None], pa_devs: list[pyopencl.array.Array | None]
) -> pyopencl.array.Array | None:
    """Return shared parent-slot device array if all active octants share identical
    parents.
    """
    active = [(idx, arr) for idx, arr in enumerate(pa_hosts) if arr is not None]
    if len(active) < 2:
        return None
    first_idx, first_pa = active[0]
    if not all(np.array_equal(first_pa, arr) for _, arr in active[1:]):
        return None
    shared = pa_devs[first_idx]
    for idx, _ in active[1:]:
        pa_devs[idx] = shared
    return shared
