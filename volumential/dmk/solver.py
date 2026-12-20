# SPDX-License-Identifier: MIT
"""Device-resident multilevel DMK boxtree solver powered by ``loopty 0.8`` kernels.

Implements :class:`DMKBoxTreeSolver`, a Dual-Space Multilevel Kernel-Splitting
(DMK) solver operating directly on Volumential's :class:`boxtree.Tree`
(uniform or 2:1 graded adaptive boxtrees in 2D and 3D) for both scalar
(Laplace, Yukawa, Helmholtz) and vector/dyadic (Stokes, Maxwell) kernels.

Adaptive 2:1 telescoping rule
-----------------------------
At each level :math:`\\ell \\in \\{0, \\dots, L_{\\max} - 1\\}`, the smooth
difference kernel :math:`D_\\ell = W_{\\sigma_{\\ell+1}} - W_{\\sigma_\\ell}` is
applied to every colleague pair :math:`(B_t, B_s)` at level :math:`\\ell` where
at least one of :math:`B_t, B_s` is a non-leaf box.  Under this symmetric rule:

* Every non-List-1 pair of leaves :math:`(A, B)` interacts at the finest level
  where their ancestors are colleagues and receives :math:`W_{\\sigma_s}` with
  :math:`\\operatorname{dist}(A, B) \\ge b_s \\ge r_{\\mathrm{cut}}(\\sigma_s)`.
* Every List-1 pair of leaves :math:`(A, B)` (same level or 2:1 adjacent)
  receives :math:`W_{\\sigma_{\\max(\\ell_A, \\ell_B)}}` from the multilevel pass
  and completes exact telescoping via
  :math:`G_{\\mathrm{local}}(\\sigma_{\\max(\\ell_A, \\ell_B)})`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np

import pyopencl as cl
import pyopencl.array as cla
import pyopencl.tools as cl_tools
from modepy import LegendreGaussQuadrature

from volumential._runtime.device import (
    attach_event,
    ensure_contiguous_device,
    to_host,
)
from volumential._runtime.precision import (
    PrecisionReport,
    PrecisionStageError,
    PrecisionTrace,
    compute_stage_rel_l2,
    device_supports_fp16,
    per_box_rescale_device,
    per_box_unscale_device,
    resolve_precision,
)
from volumential._runtime.tensor_ops import (
    attach_transposed_2d_cache,
    gather_boxes,
    gather_leaf_particles,
    gather_unpack_fp16_boxes,
    scatter_add_leaf_particles,
    scatter_boxes,
    tensor_contract_nd,
)
from volumential.dmk.ops import (
    dmk_fill_contiguous_leaf_weights,
    dmk_fill_uniform_leaf_gather,
    dmk_verify_uniform_leaf_axis,
    pw_colleague_translate,
    pw_directional_colleague_translate,
    split_neighbor_sentinels,
)
from volumential.dmk.splitting import DMKPlanSpec
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all


@runtime_checkable
class DMKKernelProtocol(Protocol):
    """Protocol implemented by DMK kernel definitions (scalar or vector/dyadic)."""

    dim: int
    n_in: int
    n_out: int
    is_complex: bool

    def eval_local_residual(self, r_vec: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate local residual :math:`G_{\\mathrm{local}}(\\mathbf{r}; \\sigma)`."""
        ...

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate difference symbol :math:`\\hat{D}(\\mathbf{k}; \\sigma_f, \\sigma_c)`."""
        ...

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate windowed root symbol :math:`\\hat{G}_{\\mathrm{root}}(\\mathbf{k}; \\sigma_0)`."""
        ...


@dataclass(frozen=True)
class _PWSlabPlan:
    """Precomputed axis-0 slab descriptor for memory-bounded directional PW pass."""

    halo_proxy_slots_dev: cla.Array  # (n_halo,) int32
    tgt_proxy_slots_dev: cla.Array  # (n_inner,) int32
    inner_offset: int
    inner_count: int
    nbr_self_0_dev: cla.Array  # (n_inner,) int32
    nbr_minus_dev: tuple[cla.Array, ...]
    has_minus_dev: tuple[cla.Array, ...]
    nbr_plus_dev: tuple[cla.Array, ...]
    has_plus_dev: tuple[cla.Array, ...]


@dataclass(frozen=True)
class _PWCSRChunkPlan:
    """Precomputed target-box chunk descriptor for memory-bounded CSR PW pass."""

    src_proxy_slots_dev: cla.Array  # (n_src_chunk,) int32
    tgt_proxy_slots_dev: cla.Array  # (n_tgt_chunk,) int32
    csr_starts_dev: cla.Array  # (n_tgt_chunk + 1,) int32
    pair_sbox_dev: cla.Array  # (n_pairs_chunk,) int32
    pair_sids_1d_dev: tuple[cla.Array, ...]  # dim arrays of (n_pairs_chunk,) int32


@dataclass(frozen=True)
class _LevelPWPlan:
    """Precomputed device-resident data for one DMK plane-wave level."""

    level: int
    box_extent: float
    n_active: int
    n_pairs: int
    active_boxes_host: np.ndarray  # (n_active,) int32 tree box IDs
    active_boxes_dev: cla.Array  # (n_active,) int32 proxy slot IDs
    csr_starts_dev: cla.Array  # (n_active + 1,) int32
    pair_sbox_dev: cla.Array  # (n_pairs,) int32
    pair_sids_1d_dev: tuple[cla.Array, ...]  # dim arrays of (n_pairs,) int32
    shifts_1d_dev: tuple[cla.Array, ...]  # dim arrays of (n_codes, n_pw_a)
    symbol_dev: cla.Array  # (n_out, n_in, *pw_shape)
    proxy2pw_mats_dev: tuple[cla.Array, ...]  # dim arrays of (n_pw_a, n_proxy)
    pw2proxy_mats_dev: tuple[cla.Array, ...]  # dim arrays of (n_proxy, n_pw_a)
    zero_val_host: np.ndarray  # (n_out, n_in) exact D_ell(0) from Fourier sum
    nbr_minus_dev: tuple[cla.Array, ...] | None = None
    has_minus_dev: tuple[cla.Array, ...] | None = None
    nbr_plus_dev: tuple[cla.Array, ...] | None = None
    has_plus_dev: tuple[cla.Array, ...] | None = None
    shifts_minus_dev: tuple[cla.Array, ...] | None = None
    shifts_plus_dev: tuple[cla.Array, ...] | None = None
    grid_spans: tuple[int, ...] | None = None
    csr_starts_host: np.ndarray | None = None
    pair_sbox_host: np.ndarray | None = None
    pair_shift_ids_host: np.ndarray | None = None
    slabs: tuple[_PWSlabPlan, ...] | None = None
    csr_chunks: tuple[_PWCSRChunkPlan, ...] | None = None


@dataclass(frozen=True)
class _OctantLevelMap:
    """Per-octant child/parent index arrays at a tree level."""

    level: int
    slot_children_dev: tuple[cla.Array | None, ...]  # len 2**dim
    slot_parents_dev: tuple[cla.Array | None, ...]  # len 2**dim
    shared_parents_dev: cla.Array | None = None


def _upload_split_neighbors(
    queue: cl.CommandQueue,
    nbr_list: list[np.ndarray],
) -> tuple[tuple[cla.Array, ...], tuple[cla.Array, ...]]:
    """Split sentinel ``-1`` neighbor arrays on host and upload ``(safe_idx, has_nbr)``."""
    safe_devs: list[cla.Array] = []
    has_devs: list[cla.Array] = []
    for arr in nbr_list:
        safe_h, has_h = split_neighbor_sentinels(arr)
        safe_devs.append(cla.to_device(queue, safe_h))
        has_devs.append(cla.to_device(queue, has_h))
    return tuple(safe_devs), tuple(has_devs)


def _upload_pair_sids_1d(
    queue: cl.CommandQueue,
    pair_sids: np.ndarray,
    dim: int,
) -> tuple[cla.Array, ...]:
    """Split 2D ``(n_pairs, dim)`` shift IDs into ``dim`` contiguous 1D device arrays."""
    if pair_sids.shape[0] == 0:
        return tuple(cla.empty(queue, (0,), dtype=np.int32) for _ in range(dim))
    return tuple(
        cla.to_device(queue, np.ascontiguousarray(pair_sids[:, ax], dtype=np.int32))
        for ax in range(dim)
    )


def _proxy_nodes_1d(n_proxy: int, basis: str = "chebyshev") -> np.ndarray:
    """Return sorted 1D proxy interpolation nodes in ``[-1, 1]``."""
    if n_proxy < 1:
        raise ValueError(f"n_proxy must be >= 1, got {n_proxy!r}")
    if basis == "chebyshev":
        if n_proxy == 1:
            return np.zeros(1, dtype=np.float64)
        j = np.arange(n_proxy, dtype=np.float64)
        nodes = -np.cos((2.0 * j + 1.0) * math.pi / (2.0 * n_proxy))
        return np.ascontiguousarray(nodes, dtype=np.float64)
    if basis == "chebyshev_lobatto":
        if n_proxy == 1:
            return np.zeros(1, dtype=np.float64)
        j = np.arange(n_proxy, dtype=np.float64)
        nodes = -np.cos(j * math.pi / (n_proxy - 1.0))
        return np.ascontiguousarray(nodes, dtype=np.float64)
    if basis == "legendre":
        quad = LegendreGaussQuadrature(n_proxy - 1, force_dim_axis=True)
        return np.ascontiguousarray(np.asarray(quad.nodes, dtype=np.float64).ravel())
    raise ValueError(
        f"unknown proxy_basis={basis!r}; expected 'chebyshev', 'chebyshev_lobatto', or 'legendre'"
    )


def _normalize_kernel_eval(
    arr: np.ndarray,
    n_out: int,
    n_in: int,
    tail_shape: tuple[int, ...],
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
        return (
            np.asarray(lvl.k_1d, dtype=np.float64),
            np.asarray(lvl.w_1d, dtype=np.float64) / (2.0 * math.pi),
            r_trunc,
        )
    lvl = plan.diff_levels[level]
    if not math.isclose(
        float(lvl.box_extent), float(box_extent), rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ValueError(
            f"DMK plan level {level} box_extent ({float(lvl.box_extent)!r}) does not "
            f"match tree box_extent ({float(box_extent)!r})"
        )
    return (
        np.asarray(lvl.k_1d, dtype=np.float64),
        np.asarray(lvl.w_1d, dtype=np.float64) / (2.0 * math.pi),
        0.0,
    )


def _default_workspace_bytes(queue: cl.CommandQueue) -> int:
    """Choose a portable device-scaled default DMK workspace budget (bytes)."""
    dev = getattr(queue, "device", None)
    if dev is None:
        return 256 << 20
    gmem = int(getattr(dev, "global_mem_size", 0))
    max_alloc = int(getattr(dev, "max_mem_alloc_size", 0))
    is_gpu = bool(dev.type & cl.device_type.GPU)
    if is_gpu:
        target = (
            max(256 << 20, min(gmem // 6, 8 << 30)) if gmem > 0 else (256 << 20)
        )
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
    """Build ``(n_leaves, n_q)`` int64 gather indices mapping points to tensor order."""
    dim = int(tree_sources.shape[0])
    q_order = int(q_nodes_1d.size)
    n_q = q_order**dim
    n_leaves = int(leaf_boxes.size)

    if n_leaves == 0:
        return np.empty((0, n_q), dtype=np.int64)

    counts = box_source_counts[leaf_boxes]
    bad = np.flatnonzero(counts != n_q)
    if bad.size > 0:
        bid = int(leaf_boxes[int(bad[0])])
        cnt = int(counts[int(bad[0])])
        raise ValueError(
            f"leaf box {bid} has {cnt} points, expected q_order**dim = {n_q}"
        )

    gather_idx = np.empty((n_leaves, n_q), dtype=np.int64)
    strides = np.array(
        [q_order**ax if order == "F" else q_order ** (dim - 1 - ax) for ax in range(dim)],
        dtype=np.int64,
    )
    begs = box_source_starts[leaf_boxes].astype(np.int64, copy=False)
    leaf_extents = root_extent * np.exp2(
        -box_levels[leaf_boxes].astype(np.float64)
    )
    q_range = np.arange(n_q, dtype=np.int64)[None, :]

    # Bound temporary host memory of diffs (nc, n_q, q_order) to ~64 MiB.
    bytes_per_leaf = max(1, n_q * q_order * 8)
    chunk_size = max(1, min(n_leaves, (64 * 1024 * 1024) // bytes_per_leaf))
    for c0 in range(0, n_leaves, chunk_size):
        c1 = min(n_leaves, c0 + chunk_size)
        nc = c1 - c0
        sub_leaves = leaf_boxes[c0:c1]
        raw_idx = begs[c0:c1, None] + q_range  # (nc, n_q)
        inv_half_ext = (2.0 / leaf_extents[c0:c1])[:, None]  # (nc, 1)
        centers = box_centers[:, sub_leaves]  # (dim, nc)

        local_flat = np.zeros((nc, n_q), dtype=np.int64)
        for ax in range(dim):
            ref_ax = (tree_sources[ax, raw_idx] - centers[ax, :, None]) * inv_half_ext
            diffs = np.abs(ref_ax[:, :, None] - q_nodes_1d[None, None, :])
            idx_ax = np.argmin(diffs, axis=2)
            min_diffs = np.take_along_axis(diffs, idx_ax[:, :, None], axis=2)[:, :, 0]
            if float(np.max(min_diffs)) > 1e-6:
                bad_li = int(np.argmax(np.max(min_diffs, axis=1)))
                bid = int(sub_leaves[bad_li])
                raise ValueError(
                    f"leaf box {bid} points do not lie on the {q_order}-point "
                    "tensor-product Gauss-Legendre grid"
                )
            local_flat += idx_ax * strides[ax]

        if check_unique:
            seen = np.zeros((nc, n_q), dtype=bool)
            seen[np.arange(nc, dtype=np.int64)[:, None], local_flat] = True
            if not bool(np.all(seen)):
                bad_li = int(np.flatnonzero(~np.all(seen, axis=1))[0])
                bid = int(sub_leaves[bad_li])
                raise ValueError(
                    f"leaf box {bid} contains duplicate or missing nodes on the "
                    f"{q_order}-point tensor-product Gauss-Legendre grid"
                )

        order_chunk = np.empty((nc, n_q), dtype=np.int64)
        rows = np.arange(nc, dtype=np.int64)[:, None]
        order_chunk[rows, local_flat] = raw_idx
        gather_idx[c0:c1] = order_chunk

    return np.ascontiguousarray(gather_idx, dtype=np.int64)


def _try_build_leaf_gather_indices_device(
    queue: cl.CommandQueue,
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
) -> tuple[cla.Array, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fast device-resident gather-index builder for uniform intra-leaf ordering.

    Verifies every leaf particle on device against leaf 0's local Gauss-Legendre
    permutation ``perm0`` (exact tolerance ``1e-6``) and fills
    ``gather_idx_dev (n_leaves, n_q)`` directly on device without copying
    ``tree.sources`` to host.  Returns ``None`` if the tree is non-contiguous,
    host-resident, or uses per-leaf varying intra-leaf orderings so the caller
    falls back cleanly to :func:`_build_leaf_gather_indices`.
    """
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

    counts = box_source_counts[leaf_boxes]
    if np.any(counts != n_q):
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

    # Probe leaf 0 on host (n_q points only) to discover perm0 and reference nodes.
    bid0 = int(leaf_boxes[0])
    beg0 = int(begs[0])
    ext0 = float(root_extent) * (0.5 ** int(box_levels[bid0]))
    inv_h0 = 2.0 / ext0
    strides = np.array([q_order ** (dim - 1 - ax) for ax in range(dim)], dtype=np.int64)
    local_flat0 = np.zeros(n_q, dtype=np.int64)
    idx_axes0: list[np.ndarray] = []
    for ax in range(dim):
        src_ax_dev = tree.sources[ax].with_queue(queue)
        pts0_ax = np.asarray(
            src_ax_dev[beg0 : beg0 + n_q].get(queue=queue), dtype=np.float64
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
    inv_perm0 = local_flat0  # inv_perm0[raw_k] = tensor_slot; perm0[tensor_slot] = raw_k

    # Reference coordinates in tensor order (ax, tensor_slot)
    ref_nodes_nd = np.empty((dim, n_q), dtype=np.float64)
    for ax in range(dim):
        ref_nodes_nd[ax] = q_nodes_1d[idx_axes0[ax][perm0]]

    leaf_extents = root_extent * np.exp2(-box_levels[leaf_boxes].astype(np.float64))
    leaf_inv_half_ext_dev = cla.to_device(
        queue, np.ascontiguousarray(2.0 / leaf_extents, dtype=np.float64)
    )
    leaf_block_dev = cla.to_device(
        queue, np.ascontiguousarray(leaf_blocks, dtype=np.int32)
    )
    perm0_i32_dev = cla.to_device(queue, np.ascontiguousarray(perm0, dtype=np.int32))

    # Verify all n_leaves * n_q particles on device one axis at a time.
    for ax in range(dim):
        src_ax_2d = tree.sources[ax].with_queue(queue).reshape(n_leaves, n_q)
        leaf_center_ax_dev = cla.to_device(
            queue, np.ascontiguousarray(box_centers[ax, leaf_boxes], dtype=np.float64)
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

    return perm0, inv_perm0, leaf_blocks.astype(np.int32, copy=False), begs


def _find_colleagues_at_level(
    level_boxes: np.ndarray,
    box_centers: np.ndarray,
    is_leaf: np.ndarray,
    box_extent: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric Rule-B colleague CSR for *level_boxes* (vectorized NumPy).

    Includes every colleague pair ``(bt, bs)`` at the level (including self
    ``bt == bs``) satisfying ``max_a |c_a(bt) - c_a(bs)| <= 1.01 * box_extent``
    where at least one of ``bt, bs`` is a non-leaf box.

    :returns: ``(active_boxes, csr_starts, pair_sbox_local, pair_shift_ids)``.
    """
    dim = int(box_centers.shape[0])
    n_lev = int(level_boxes.size)
    if n_lev == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, dim), dtype=np.int32),
        )

    lev_is_leaf = is_leaf[level_boxes]
    if bool(np.all(lev_is_leaf)):
        return (
            np.empty(0, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, dim), dtype=np.int32),
        )

    centers = box_centers[:, level_boxes].T  # (n_lev, dim)
    origin = np.min(centers, axis=0)
    grid_idx = np.rint((centers - origin[None, :]) / box_extent).astype(np.int64)

    # Encode lattice coordinates with a +1 guard margin on every axis so
    # subtracting any offset in {-1, 0, +1}^dim never wraps across axes.
    spans = np.max(grid_idx, axis=0) + 3
    strides = np.empty(dim, dtype=np.int64)
    st = 1
    for ax in range(dim - 1, -1, -1):
        strides[ax] = st
        st *= int(spans[ax])
    keys = (grid_idx + 1) @ strides
    sort_ord = np.argsort(keys)
    sorted_keys = keys[sort_ord]

    offsets = np.array(
        np.meshgrid(*([(-1, 0, 1)] * dim), indexing="ij"), dtype=np.int64
    ).reshape(dim, -1).T  # (3**dim, dim)

    pos_all = np.arange(n_lev, dtype=np.int32)
    tol = 1.01 * box_extent
    t_parts: list[np.ndarray] = []
    s_parts: list[np.ndarray] = []
    sid_parts: list[np.ndarray] = []

    for off in offsets:
        # source lattice = target - off => c_t - c_s = +off * box_extent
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
        pos_t = pos_t[keep]
        pos_s = pos_s[keep]
        # Geometric tolerance check
        geo_ok = np.max(np.abs(centers[pos_t] - centers[pos_s]), axis=1) <= tol
        if not bool(np.all(geo_ok)):
            pos_t = pos_t[geo_ok]
            pos_s = pos_s[geo_ok]
        if pos_t.size == 0:
            continue
        t_parts.append(pos_t)
        s_parts.append(pos_s)
        sid_row = (off + 1).astype(np.int32)
        sid_parts.append(np.broadcast_to(sid_row, (pos_t.size, dim)))

    if not t_parts:
        return (
            np.empty(0, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, dim), dtype=np.int32),
        )

    t_arr = np.concatenate(t_parts)
    s_arr = np.concatenate(s_parts)
    sid_arr = np.concatenate(sid_parts, axis=0)

    active_pos = np.unique(np.concatenate([t_arr, s_arr]))
    n_active = int(active_pos.size)
    pos_to_act = np.full(n_lev, -1, dtype=np.int32)
    pos_to_act[active_pos] = np.arange(n_active, dtype=np.int32)

    t_act = pos_to_act[t_arr]
    s_act = pos_to_act[s_arr]
    order = np.argsort(t_act, kind="stable")
    t_act = t_act[order]
    s_act = np.ascontiguousarray(s_act[order], dtype=np.int32)
    sid_arr = np.ascontiguousarray(sid_arr[order], dtype=np.int32)

    counts = np.bincount(t_act, minlength=n_active).astype(np.int32)
    csr_starts = np.empty(n_active + 1, dtype=np.int32)
    csr_starts[0] = 0
    np.cumsum(counts, out=csr_starts[1:])

    active_boxes = np.ascontiguousarray(level_boxes[active_pos], dtype=np.int32)
    return active_boxes, csr_starts, s_act, sid_arr


def _build_cartesian_neighbors(
    spans: tuple[int, ...],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build per-axis ``(nbr_minus, nbr_plus)`` arrays for a C-ordered Cartesian grid."""
    dim = len(spans)
    n_total = int(math.prod(spans))
    strides = [int(math.prod(spans[a + 1 :])) for a in range(dim)]
    idx = np.arange(n_total, dtype=np.int32)
    nbr_minus: list[np.ndarray] = []
    nbr_plus: list[np.ndarray] = []
    for ax in range(dim):
        st = strides[ax]
        sp = spans[ax]
        coord = (idx // st) % sp
        nm = np.where(coord > 0, idx - st, -1).astype(np.int32)
        np_ = np.where(coord + 1 < sp, idx + st, -1).astype(np.int32)
        nbr_minus.append(np.ascontiguousarray(nm))
        nbr_plus.append(np.ascontiguousarray(np_))
    return nbr_minus, nbr_plus


def _try_build_directional_neighbors(
    active_boxes: np.ndarray,
    box_centers: np.ndarray,
    is_leaf: np.ndarray,
    box_extent: float,
) -> tuple[np.ndarray, tuple[int, ...], list[np.ndarray], list[np.ndarray]] | None:
    """Build C-ordered Cartesian grid metadata if *active_boxes* form a complete
    non-leaf lattice rectangle.

    Returns ``(ordered_active_boxes, spans, nbr_minus, nbr_plus)`` where
    *ordered_active_boxes* is sorted lexicographically by ``(x_0, ..., x_{d-1})``
    so axis-0 slabs are contiguous, or ``None`` on mixed/sparse adaptive levels.
    """
    n_active = int(active_boxes.size)
    if n_active <= 1 or np.any(is_leaf[active_boxes]):
        return None
    dim = int(box_centers.shape[0])
    centers = box_centers[:, active_boxes].T  # (n_active, dim)
    origin = np.min(centers, axis=0)
    coords = np.rint((centers - origin[None, :]) / box_extent).astype(np.int64)
    if np.max(np.abs((centers - origin[None, :]) - coords * box_extent)) > 1e-4 * box_extent:
        return None
    spans_arr = np.max(coords, axis=0) + 1
    spans = tuple(int(s) for s in spans_arr)
    if int(math.prod(spans)) != n_active:
        return None

    strides = np.array(
        [int(math.prod(spans[a + 1 :])) for a in range(dim)], dtype=np.int64
    )
    flat_keys = coords @ strides
    if np.unique(flat_keys).size != n_active:
        return None

    perm = np.argsort(flat_keys, kind="stable")
    ordered_active = np.ascontiguousarray(active_boxes[perm], dtype=np.int32)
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
    """Return ``(k_last, w_last)`` sliced to the Hermitian half-space when exact.

    For real kernels whose Fourier symbol is real and even
    (:math:`\\hat{S}(-\\mathbf{k}) = \\hat{S}(\\mathbf{k})`), keeping only
    :math:`k_{d-1} \\ge 0` on the last axis with doubled weights for
    :math:`k_{d-1} > 0` reproduces the full inverse sum identically after
    taking the real part.
    """
    n_pw = int(k_1d.size)
    if is_complex or n_pw < 3:
        return k_1d, w_1d
    if not (
        np.allclose(k_1d, -k_1d[::-1], atol=1e-12, rtol=1e-12)
        and np.allclose(w_1d, w_1d[::-1], atol=1e-12, rtol=1e-12)
    ):
        return k_1d, w_1d

    # Probe symbol parity and reality on 3 asymmetric nonzero wavevectors
    k_scale = float(k_1d[-1]) if float(k_1d[-1]) > 0.0 else 1.0
    p_vecs = np.array(
        [[(0.25 + 0.17 * a + 0.21 * j) * k_scale for j in range(3)] for a in range(dim)],
        dtype=np.float64,
    )
    k_pos = tuple(p_vecs[a] for a in range(dim))
    k_neg = tuple(-p_vecs[a] for a in range(dim))
    s_pos = _normalize_kernel_eval(eval_probe(k_pos), n_out, n_in, (3,))
    s_neg = _normalize_kernel_eval(eval_probe(k_neg), n_out, n_in, (3,))
    if np.iscomplexobj(s_pos) and float(np.max(np.abs(np.imag(s_pos)))) > 1e-12 * max(
        float(np.max(np.abs(s_pos))), 1.0
    ):
        return k_1d, w_1d
    if not np.allclose(s_pos, s_neg, atol=1e-12, rtol=1e-11):
        return k_1d, w_1d

    mid = n_pw // 2
    if n_pw % 2 == 1 and abs(float(k_1d[mid])) <= 1e-14 * max(k_scale, 1.0):
        k_half = np.ascontiguousarray(k_1d[mid:], dtype=np.float64)
        w_half = np.ascontiguousarray(w_1d[mid:], dtype=np.float64).copy()
        w_half[1:] *= 2.0
        return k_half, w_half
    if n_pw % 2 == 0 and float(k_1d[mid]) > 0.0:
        k_half = np.ascontiguousarray(k_1d[mid:], dtype=np.float64)
        w_half = np.ascontiguousarray(2.0 * w_1d[mid:], dtype=np.float64)
        return k_half, w_half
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
    n_boxes = int(box_levels.size)
    box_to_leaf = np.full(n_boxes, -1, dtype=np.int32)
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
            a, b = int(starts[idx]), int(starts[idx + 1])
            for sb in lists[a:b].tolist():
                ls = int(box_to_leaf[sb])
                if ls >= 0:
                    pairs.append((lt, ls))
        return pairs

    # Geometric List 1 fallback: O(N_leaves) level + integer lattice hash lookup.
    # Two closed leaf boxes intersect iff max_a |c_a(A) - c_a(B)| <= 0.5*(b_A + b_B) + tol.
    if n_leaves == 0:
        return []
    centers = box_centers[:, leaf_boxes].T  # (n_leaves, dim)
    dim = int(centers.shape[1])
    leaf_levs = box_levels[leaf_boxes].astype(np.int32)
    extents = root_extent * np.exp2(-leaf_levs.astype(np.float64))
    root_origin = box_centers[:, 0] - 0.5 * root_extent

    grid_by_lev: dict[int, dict[tuple[int, ...], int]] = {}
    leaves_by_lev: dict[int, list[int]] = {}
    coords_all: list[tuple[int, ...]] = []
    for lt in range(n_leaves):
        lev = int(leaf_levs[lt])
        b_ext = float(extents[lt])
        coord = tuple(int(math.floor((centers[lt, a] - root_origin[a]) / b_ext)) for a in range(dim))
        coords_all.append(coord)
        grid_by_lev.setdefault(lev, {})[coord] = lt
        leaves_by_lev.setdefault(lev, []).append(lt)

    same_offsets = list(itertools.product((-1, 0, 1), repeat=dim))
    fine_offsets = list(itertools.product((-1, 0, 1, 2), repeat=dim))
    levels_present = sorted(grid_by_lev)

    pairs = []
    for lt in range(n_leaves):
        lev_t = int(leaf_levs[lt])
        ext_t = float(extents[lt])
        c_t = centers[lt]
        coord_t = coords_all[lt]

        for lev_s in levels_present:
            g_s = grid_by_lev[lev_s]
            if lev_s == lev_t:
                for off in same_offsets:
                    ls = g_s.get(tuple(coord_t[a] + off[a] for a in range(dim)))
                    if ls is not None:
                        thresh = ext_t + 1e-10 * ext_t
                        if float(np.max(np.abs(centers[ls] - c_t))) <= thresh:
                            pairs.append((lt, ls))
            elif lev_s == lev_t - 1:
                p_coord = tuple(coord_t[a] >> 1 for a in range(dim))
                ext_s = float(root_extent * (0.5**lev_s))
                thresh = 0.5 * (ext_t + ext_s) + 1e-10 * min(ext_t, ext_s)
                for off in same_offsets:
                    ls = g_s.get(tuple(p_coord[a] + off[a] for a in range(dim)))
                    if ls is not None and float(np.max(np.abs(centers[ls] - c_t))) <= thresh:
                        pairs.append((lt, ls))
            elif lev_s == lev_t + 1:
                ext_s = float(root_extent * (0.5**lev_s))
                thresh = 0.5 * (ext_t + ext_s) + 1e-10 * min(ext_t, ext_s)
                for off in fine_offsets:
                    ls = g_s.get(tuple((coord_t[a] << 1) + off[a] for a in range(dim)))
                    if ls is not None and float(np.max(np.abs(centers[ls] - c_t))) <= thresh:
                        pairs.append((lt, ls))
            else:
                # Non-2:1 graded level jump fallback for just that distant level
                ext_s = float(root_extent * (0.5**lev_s))
                thresh = 0.5 * (ext_t + ext_s) + 1e-10 * min(ext_t, ext_s)
                for ls in leaves_by_lev[lev_s]:
                    if float(np.max(np.abs(centers[ls] - c_t))) <= thresh:
                        pairs.append((lt, ls))
    return pairs


class DMKBoxTreeSolver:
    """Device-resident multilevel DMK solver on a Volumential boxtree.

    :arg queue: OpenCL command queue.
    :arg tree: :class:`boxtree.Tree` carrying tensor-product leaf quadrature
        nodes (e.g. from :func:`volumential.mesh.meshgen.build_geometry_info` or
        :func:`volumential.mesh.tree.build_particle_tree_from_box_tree`).
    :arg kernel: DMK kernel object implementing :class:`DMKKernelProtocol`.
    :arg plan: :class:`~volumential.dmk.splitting.DMKPlanSpec` from
        :func:`~volumential.dmk.splitting.select_dmk_parameters`.
    :arg trav: optional :class:`boxtree.traversal.FMMTraversalInfo` providing
        List 1 neighbor lists (computed geometrically when omitted).
    :arg q_order: optional 1D Gauss-Legendre quadrature order per leaf axis
        (inferred automatically from leaf point counts when omitted).
    :arg transform: Loopy transform choice (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg local_evaluator: optional custom List 1 residual callback
        ``local_evaluator(solver, charges_tree_dev, out_pot_tree_dev, queue)``
        (e.g. wrapping Volumential's precomputed ``NearFieldInteractionTable``).
    :arg exclude_self: if True (default), the built-in direct local residual
        evaluator excludes the singular self-particle term ``i == j`` by
        subtracting the exact smooth self-value :math:`W_{\\sigma}(\\mathbf{0})`.
        Set to False for non-singular smooth kernels where ``i == j`` is included.
    :arg volume_projection: if True, replace point-charge ``P2Proxy`` with the
        exact 1D Lagrange-to-proxy mass projection
        :math:`\\int_{B_s} \\psi_m(\\mathbf{y}) \\phi_j(\\mathbf{y})\\,d\\mathbf{y}`
        so Stages 1--6 integrate the smooth kernel :math:`W_\\sigma` analytically
        against the degree-``(q_order - 1)`` leaf polynomial (used by Box-DMK).
    :arg dtype: floating-point precision for proxy and potential buffers
        (default ``np.float64``).  Ignored when *precision* is explicitly set.
    :arg precision: precision-adaptive mode (``'fp64'``, ``'fp32'``,
        ``'fp16'``, ``'mixed'``, or ``'auto'``).  When ``None`` (default),
        infers ``'fp32'`` if ``dtype=np.float32`` and ``'fp64'`` otherwise.
        Geometry, quadrature nodes, and 1D polynomial/plane-wave tables are
        always computed in ``float64`` before casting to runtime dtypes.
    :arg return_work_dtype: if True, :meth:`evaluate` returns arrays in the
        solver's working dtype (e.g. ``float32`` for ``precision='fp32'`` or
        ``'fp16'``).  When False (default), output matches the caller's input
        floating-point precision (or ``float32`` if input is ``float32``).
    :arg trace_precision: if True, :meth:`evaluate` records stage-by-stage
        relative L2 errors against an FP64 reference pass in
        :attr:`last_precision_trace`.
    :arg max_workspace_bytes: optional soft cap (bytes) for temporary
        leaf-streaming chunks and plane-wave slab/chunk buffers on device.
        When ``None`` (default), scales portably from OpenCL device memory
        and ``max_mem_alloc_size``.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        kernel: DMKKernelProtocol,
        plan: DMKPlanSpec,
        *,
        trav: Any | None = None,
        q_order: int | None = None,
        n_proxy: int | None = None,
        transform: str = "auto",
        local_evaluator: Callable[..., Any] | None = None,
        exclude_self: bool = True,
        volume_projection: bool = False,
        dtype: np.dtype | type = np.float64,
        precision: str | None = None,
        return_work_dtype: bool = False,
        trace_precision: bool = False,
        max_workspace_bytes: int | None = None,
    ) -> None:
        self.queue = queue
        self.tree = tree
        self.trav = trav
        self.kernel = kernel
        self.plan = plan
        self.transform = transform
        self.local_evaluator = local_evaluator
        self.exclude_self = bool(exclude_self)
        self.volume_projection = bool(volume_projection)
        self.return_work_dtype = bool(return_work_dtype)
        self.trace_precision = bool(trace_precision)
        self.last_precision_trace: PrecisionTrace | None = None
        self._fp64_trace_ref_solver: DMKBoxTreeSolver | None = None
        self._user_max_workspace_bytes = max_workspace_bytes
        if max_workspace_bytes is None:
            resolved_ws = _default_workspace_bytes(queue)
        else:
            if int(max_workspace_bytes) < 1:
                raise ValueError(
                    f"max_workspace_bytes must be >= 1, got {max_workspace_bytes!r}"
                )
            resolved_ws = int(max_workspace_bytes)
        if bool(
            getattr(queue, "properties", 0)
            & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE
        ):
            raise ValueError(
                "DMKBoxTreeSolver requires an in-order OpenCL command queue "
                "(OUT_OF_ORDER_EXEC_MODE_ENABLE is not supported with ImmediateAllocator)"
            )
        self.max_workspace_bytes = resolved_ws
        self._mem_pool = cl_tools.MemoryPool(cl_tools.ImmediateAllocator(queue))

        self.dim = int(kernel.dim)
        self.n_in = int(kernel.n_in)
        self.n_out = int(kernel.n_out)
        self.is_complex = bool(kernel.is_complex)

        if precision is None:
            legacy_dt = np.dtype(dtype)
            if legacy_dt not in (np.dtype(np.float32), np.dtype(np.float64)):
                raise ValueError(
                    f"dtype must be float32 or float64, got {dtype!r}"
                )
        else:
            legacy_dt = None

        plan_eps = float(getattr(plan, "eps", 1e-7))
        self.precision_report: PrecisionReport = resolve_precision(
            precision,
            eps=plan_eps,
            has_fp16=device_supports_fp16(getattr(queue, "device", None)),
            dtype=legacy_dt,
            is_complex=self.is_complex,
        )
        self.precision_mode = self.precision_report.resolved
        self.real_dtype = self.precision_report.work_real_dtype
        self.complex_dtype = self.precision_report.work_complex_dtype
        self.proxy_dtype = (
            self.complex_dtype if self.is_complex else self.real_dtype
        )
        self.output_accum_dtype = (
            np.dtype(np.complex128 if self.is_complex else np.float64)
            if self.precision_mode == "mixed"
            else self.proxy_dtype
        )
        self._use_fp16_storage = (
            self.precision_mode == "fp16" and not self.is_complex
        )
        self._root_slot_dev = cla.to_device(queue, np.zeros(1, dtype=np.int32))

        # Extract tree arrays to host once during precomputation.
        self.root_extent = float(tree.root_extent)
        box_levels = to_host(queue, tree.box_levels).astype(np.int32)
        n_boxes = int(box_levels.size)
        box_centers = to_host(queue, tree.box_centers)[:, :n_boxes].astype(np.float64)
        box_child_ids = to_host(queue, tree.box_child_ids)[:, :n_boxes].astype(np.int32)
        box_source_starts = to_host(queue, tree.box_source_starts).astype(np.int64)
        box_source_counts = to_host(queue, tree.box_source_counts_nonchild).astype(
            np.int32
        )

        if box_centers.shape[0] != self.dim:
            raise ValueError(
                f"tree dimension {box_centers.shape[0]} != kernel.dim {self.dim}"
            )

        self.n_boxes = n_boxes
        self.max_level = int(np.max(box_levels)) if n_boxes > 0 else 0
        self.box_levels_host = box_levels
        self.box_centers_host = box_centers
        self.is_leaf_host = np.all(box_child_ids == 0, axis=0)
        self.leaf_boxes_host = np.flatnonzero(self.is_leaf_host).astype(np.int32)
        self.n_leaves = int(self.leaf_boxes_host.size)

        # Defer downloading large particle-sized coordinate and permutation
        # arrays until accessed on host (saves >40 GiB host RAM at 1B DOFs).
        self._tree_sources_host_cache: np.ndarray | None = None
        self._user_source_ids_host_cache: np.ndarray | None = None
        self._sorted_target_ids_host_cache: np.ndarray | None = None
        self.n_pts = int(getattr(tree, "nsources", len(tree.sources[0])))

        # Determine 1D leaf quadrature order q_order
        if q_order is None:
            if self.n_leaves == 0:
                raise ValueError("tree has no leaf boxes")
            n_q0 = int(box_source_counts[self.leaf_boxes_host[0]])
            q_guess = round(n_q0 ** (1.0 / self.dim))
            if q_guess**self.dim != n_q0:
                raise ValueError(
                    f"leaf point count {n_q0} is not a {self.dim}D tensor power; "
                    "pass q_order explicitly"
                )
            q_order = q_guess
        self.q_order = int(q_order)
        self.n_q = self.q_order**self.dim
        self._leaf_idx_dtype = np.dtype(
            np.int32 if self.n_pts < (1 << 31) else np.int64
        )

        q_quad = LegendreGaussQuadrature(self.q_order - 1, force_dim_axis=True)
        q_nodes_1d = np.ascontiguousarray(
            np.asarray(q_quad.nodes, dtype=np.float64).ravel()
        )
        self._leaf_gather_idx_host_cache: np.ndarray | None = None
        self._leaf_gather_idx_dev_cache: cla.Array | None = None
        self._uniform_leaf_meta: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None
        dev_gather = _try_build_leaf_gather_indices_device(
            queue,
            tree,
            self.leaf_boxes_host,
            box_centers,
            box_levels,
            box_source_starts,
            box_source_counts,
            self.root_extent,
            q_nodes_1d,
            n_pts=self.n_pts,
            idx_dtype=self._leaf_idx_dtype,
            transform=self.transform,
        )
        if dev_gather is not None:
            self._uniform_leaf_meta = dev_gather
        else:
            self._leaf_gather_idx_host_cache = _build_leaf_gather_indices(
                self.tree_sources_host,
                self.leaf_boxes_host,
                box_centers,
                box_levels,
                box_source_starts,
                box_source_counts,
                self.root_extent,
                q_nodes_1d,
            )
        self._user_source_ids_dev_cache: cla.Array | None = None
        self._sorted_target_ids_dev_cache: cla.Array | None = None
        self.leaf_boxes_dev = cla.to_device(queue, self.leaf_boxes_host)

        # Precompute per-level splitting scales sigma_0, ..., sigma_{max_level}
        self.sigma_levels: list[float] = [
            _resolve_plan_sigma(plan, lev, self.root_extent * (0.5**lev))
            for lev in range(self.max_level + 1)
        ]

        # Precompute 1D proxy nodes & P2Proxy / Proxy2P / Parent2Child / Proxy2Parent
        resolved_n_proxy = n_proxy
        if resolved_n_proxy is None:
            import scipy.special as sp

            from volumential.dmk.kernels import DMKKernel

            # Use the radial symbol-weighted envelope only for built-in isotropic
            # DMKKernel subclasses; retain the conservative frequency-only bound for
            # arbitrary custom DMKKernelProtocol implementations.
            use_radial_env = isinstance(kernel, DMKKernel)
            eps_tol = float(plan.eps)
            level_profiles: list[tuple[np.ndarray, np.ndarray]] = []

            # Root level 1D profile
            b0 = float(self.root_extent)
            k1_r, _, win_r = _resolve_plan_pw_grid(plan, self.dim, 0, b0, is_root=True)
            k_pos_r = np.abs(k1_r[k1_r >= 0.0])
            if use_radial_env:
                k_r_grids = tuple(
                    k_pos_r if a == 0 else np.zeros_like(k_pos_r)
                    for a in range(self.dim)
                )
                sr_raw = _normalize_kernel_eval(
                    kernel.eval_root_fourier(k_r_grids, self.sigma_levels[0], win_r),
                    self.n_out,
                    self.n_in,
                    (k_pos_r.size,),
                )
                sr_env = np.max(np.abs(sr_raw), axis=(0, 1))
                sr_max = float(np.max(sr_env)) if sr_env.size else 1.0
                env_r = sr_env / max(sr_max, 1e-300)
            else:
                env_r = np.ones_like(k_pos_r)
            level_profiles.append((0.5 * b0 * k_pos_r, env_r))

            # Difference levels actually present in the tree
            n_tree_diff_levels = min(self.max_level, len(plan.diff_levels))
            for lev in range(n_tree_diff_levels):
                b_l = self.root_extent * (0.5**lev)
                k1_l, _, _ = _resolve_plan_pw_grid(plan, self.dim, lev, b_l, is_root=False)
                k_pos_l = np.abs(k1_l[k1_l >= 0.0])
                if use_radial_env:
                    k_l_grids = tuple(
                        k_pos_l if a == 0 else np.zeros_like(k_pos_l)
                        for a in range(self.dim)
                    )
                    sc_l = self.sigma_levels[lev]
                    sf_l = self.sigma_levels[lev + 1]
                    sl_raw = _normalize_kernel_eval(
                        kernel.eval_diff_fourier(k_l_grids, sf_l, sc_l),
                        self.n_out,
                        self.n_in,
                        (k_pos_l.size,),
                    )
                    sl_env = np.max(np.abs(sl_raw), axis=(0, 1))
                    sl_max = float(np.max(sl_env)) if sl_env.size else 1.0
                    env_l = sl_env / max(sl_max, 1e-300)
                else:
                    env_l = np.ones_like(k_pos_l)
                level_profiles.append((0.5 * b_l * k_pos_l, env_l))

            p_cand = max(self.q_order, 4)
            # Account for 2 * dim 1D Chebyshev interpolations (source + target per axis).
            proxy_tol = eps_tol / (20.0 * self.dim)
            while p_cand < 512:
                worst = max(
                    float(np.max(2.0 * np.abs(sp.jv(p_cand, om)) * env))
                    for om, env in level_profiles
                    if om.size > 0
                )
                if worst <= proxy_tol:
                    break
                p_cand += 1
            resolved_n_proxy = p_cand
        self.n_proxy = int(resolved_n_proxy)
        self.proxy_basis = "chebyshev"
        proxy_nodes = _proxy_nodes_1d(self.n_proxy, self.proxy_basis)
        self.proxy_nodes_host = proxy_nodes

        m_proxy2p_base = np.ascontiguousarray(
            evaluate_lagrange_basis_1d_all(proxy_nodes, q_nodes_1d),
            dtype=np.float64,
        )  # (n_proxy, q_order)
        m_proxy2p = np.ascontiguousarray(m_proxy2p_base.T, dtype=self.real_dtype)

        self._default_gl_weights_tree_dev: cla.Array | None = None
        if self.volume_projection:
            q_weights_1d = np.ascontiguousarray(
                np.asarray(q_quad.weights, dtype=np.float64).ravel()
            )
            # Exact 1D Lagrange-to-proxy mass matrix on [-1, 1]:
            # M_vol[m, j] = int_{-1}^{1} psi_m(t) * phi_j(t) dt, divided by w_j
            # so multiplying by q_weights = (b_s/2)^d * prod(w_j) yields the
            # exact volume integral over each leaf box B_s.
            n_gl_proj = max(self.q_order, (self.n_proxy + self.q_order) // 2 + 2)
            t_g, w_g = np.polynomial.legendre.leggauss(n_gl_proj)
            psi_g = evaluate_lagrange_basis_1d_all(proxy_nodes, t_g)
            phi_g = evaluate_lagrange_basis_1d_all(q_nodes_1d, t_g)
            m_vol = (psi_g * w_g[None, :]) @ phi_g.T
            m_p2proxy = np.ascontiguousarray(
                m_vol / q_weights_1d[None, :], dtype=self.real_dtype
            )

            # Precompute exact tree-order leaf Gauss-Legendre weights for calls
            # that omit q_weights (built directly on device when uniform).
            w_nd_unit = q_weights_1d
            for _ in range(self.dim - 1):
                w_nd_unit = np.multiply.outer(w_nd_unit, q_weights_1d)
            w_nd_flat = w_nd_unit.ravel()
            leaf_half = 0.5 * self.root_extent * np.exp2(
                -box_levels[self.leaf_boxes_host].astype(np.float64)
            )
            leaf_scales = (leaf_half**self.dim).astype(np.float64)
            if self._uniform_leaf_meta is not None:
                _, inv_perm0, leaf_blocks, _ = self._uniform_leaf_meta
                dfs_leaf_scales = np.empty(self.n_leaves, dtype=self.real_dtype)
                dfs_leaf_scales[leaf_blocks] = leaf_scales.astype(
                    self.real_dtype, copy=False
                )
                w_raw_order = np.ascontiguousarray(
                    w_nd_flat[inv_perm0], dtype=self.real_dtype
                )
                w_tree_dev, _ = dmk_fill_contiguous_leaf_weights(
                    queue,
                    cla.to_device(queue, dfs_leaf_scales),
                    cla.to_device(queue, w_raw_order),
                    transform=self.transform,
                )
                self._default_gl_weights_tree_dev = w_tree_dev
            else:
                w_tree_host = np.zeros(self.n_pts, dtype=self.real_dtype)
                w_tree_host[self.leaf_gather_idx_host] = (
                    leaf_scales[:, None] * w_nd_flat[None, :]
                ).astype(self.real_dtype)
                self._default_gl_weights_tree_dev = cla.to_device(queue, w_tree_host)
        else:
            m_p2proxy = np.ascontiguousarray(m_proxy2p_base, dtype=self.real_dtype)

        m_p2proxy_dev = attach_transposed_2d_cache(
            queue, cla.to_device(queue, m_p2proxy), host_mat=m_p2proxy
        )
        m_proxy2p_dev = attach_transposed_2d_cache(
            queue, cla.to_device(queue, m_proxy2p), host_mat=m_proxy2p
        )
        self.p2proxy_mats_dev = tuple([m_p2proxy_dev] * self.dim)
        self.proxy2p_mats_dev = tuple([m_proxy2p_dev] * self.dim)

        # Two 1D refinement/coarsening matrices (left half s=0, right half s=1)
        m_refine_1d_host: list[np.ndarray] = []
        m_coarsen_1d_host: list[np.ndarray] = []
        m_refine_1d = []
        m_coarsen_1d = []
        for s in (0, 1):
            mapped = 0.5 * (proxy_nodes + (2 * s - 1))
            mat_r_f64 = np.ascontiguousarray(
                evaluate_lagrange_basis_1d_all(proxy_nodes, mapped).T,
                dtype=np.float64,
            )  # (n_proxy, n_proxy)
            m_refine_1d_host.append(mat_r_f64)
            m_coarsen_1d_host.append(np.ascontiguousarray(mat_r_f64.T))
            mat_r_dev = cla.to_device(
                queue, np.ascontiguousarray(mat_r_f64, dtype=self.real_dtype)
            )
            mat_c_dev = cla.to_device(
                queue, np.ascontiguousarray(mat_r_f64.T, dtype=self.real_dtype)
            )
            attach_transposed_2d_cache(queue, mat_r_dev, host_mat=mat_r_f64)
            attach_transposed_2d_cache(queue, mat_c_dev, host_mat=mat_r_f64.T)
            m_refine_1d.append(mat_r_dev)
            m_coarsen_1d.append(mat_c_dev)

        # Fused 1D leaf-to-parent (M_coarsen @ M_p2proxy) and parent-to-leaf
        # (M_proxy2p @ M_refine) matrices used to stream finest-level leaves
        # directly into non-leaf parents without storing leaf proxy buffers.
        m_p2proxy_f64 = m_p2proxy.astype(np.float64, copy=False)
        m_proxy2p_f64 = m_proxy2p.astype(np.float64, copy=False)
        m_l2p_1d = []
        m_p2l_1d = []
        for s in (0, 1):
            l2p_h = np.ascontiguousarray(
                m_coarsen_1d_host[s] @ m_p2proxy_f64, dtype=self.real_dtype
            )
            p2l_h = np.ascontiguousarray(
                m_proxy2p_f64 @ m_refine_1d_host[s], dtype=self.real_dtype
            )
            m_l2p_1d.append(
                attach_transposed_2d_cache(
                    queue, cla.to_device(queue, l2p_h), host_mat=l2p_h
                )
            )
            m_p2l_1d.append(
                attach_transposed_2d_cache(
                    queue, cla.to_device(queue, p2l_h), host_mat=p2l_h
                )
            )

        # Per-octant tuple of dim 1D matrices for Parent2Child, Proxy2Parent,
        # and fused Leaf2Parent / Parent2Leaf streaming.
        n_octants = 1 << self.dim
        self.parent2child_mats_dev: tuple[tuple[cla.Array, ...], ...] = tuple(
            tuple(m_refine_1d[(slot >> ax) & 1] for ax in range(self.dim))
            for slot in range(n_octants)
        )
        self.proxy2parent_mats_dev: tuple[tuple[cla.Array, ...], ...] = tuple(
            tuple(m_coarsen_1d[(slot >> ax) & 1] for ax in range(self.dim))
            for slot in range(n_octants)
        )
        self.leaf2parent_mats_dev: tuple[tuple[cla.Array, ...], ...] = tuple(
            tuple(m_l2p_1d[(slot >> ax) & 1] for ax in range(self.dim))
            for slot in range(n_octants)
        )
        self.parent2leaf_mats_dev: tuple[tuple[cla.Array, ...], ...] = tuple(
            tuple(m_p2l_1d[(slot >> ax) & 1] for ax in range(self.dim))
            for slot in range(n_octants)
        )

        # Precompute Root level (G_root) and Difference levels (D_0 .. D_{L-1})
        # PW plans first so we know exactly which boxes participate in PW passes.
        self.root_pw_plan = self._build_root_pw_plan(queue, proxy_nodes)
        raw_diff_plans = [
            self._build_diff_pw_plan(queue, lev, proxy_nodes)
            for lev in range(self.max_level)
        ]

        # Compact proxy box table: allocate proxy_q / proxy_u ONLY for non-leaf
        # boxes (plus root box 0 and any coarse adaptive leaf appearing in a
        # Rule-B difference-level colleague pair). On uniform 3D trees this cuts
        # proxy memory by ~8x (and eliminates leaf-level Proxy2Parent/Parent2Child).
        needs_proxy = (~self.is_leaf_host).copy()
        if self.n_boxes > 0:
            needs_proxy[0] = True
        for lp_plan in raw_diff_plans:
            if lp_plan.n_active > 0:
                needs_proxy[lp_plan.active_boxes_host] = True

        self.proxy_boxes_host = np.flatnonzero(needs_proxy).astype(np.int32)
        self.n_proxy_boxes = int(self.proxy_boxes_host.size)
        box_to_proxy_slot = np.full(self.n_boxes, -1, dtype=np.int32)
        box_to_proxy_slot[self.proxy_boxes_host] = np.arange(
            self.n_proxy_boxes, dtype=np.int32
        )
        self.box_to_proxy_slot_host = box_to_proxy_slot

        # Build compact per-level octant child/parent index maps (vectorized
        # NumPy) and record parent/octant for every streamed leaf box.
        child_parent_host = np.full(self.n_boxes, -1, dtype=np.int32)
        child_octant_host = np.full(self.n_boxes, -1, dtype=np.int32)
        self.octant_levels: list[Any] = []
        for lev in range(1, self.max_level + 1):
            parents_at_prev = np.flatnonzero(
                (box_levels == lev - 1) & (~self.is_leaf_host)
            ).astype(np.int32, copy=False)
            if parents_at_prev.size == 0:
                continue
            cids = box_child_ids[:, parents_at_prev]  # (n_octants, n_p)
            valid = cids != 0
            if not bool(np.any(valid)):
                continue
            p_bcast = np.broadcast_to(parents_at_prev[None, :], cids.shape)
            v_cids = cids[valid]
            v_pids = p_bcast[valid]
            v_slots = np.zeros(v_cids.size, dtype=np.int32)
            for ax in range(self.dim):
                v_slots |= (
                    (box_centers[ax, v_cids] > box_centers[ax, v_pids]).astype(np.int32)
                    << ax
                )
            child_parent_host[v_cids] = v_pids
            child_octant_host[v_cids] = v_slots

            v_cslots = box_to_proxy_slot[v_cids]
            keep_proxy = v_cslots >= 0
            if bool(np.any(keep_proxy)):
                kp_slots = v_slots[keep_proxy]
                kp_cslots = v_cslots[keep_proxy]
                kp_pslots = box_to_proxy_slot[v_pids[keep_proxy]]
                slot_ch_dev: list[cla.Array | None] = []
                slot_pa_dev: list[cla.Array | None] = []
                slot_pa_host: list[np.ndarray | None] = []
                for s in range(n_octants):
                    m_s = kp_slots == s
                    if bool(np.any(m_s)):
                        slot_ch_dev.append(
                            cla.to_device(
                                queue, np.ascontiguousarray(kp_cslots[m_s], dtype=np.int32)
                            )
                        )
                        pa_h = np.ascontiguousarray(kp_pslots[m_s], dtype=np.int32)
                        slot_pa_host.append(pa_h)
                        slot_pa_dev.append(cla.to_device(queue, pa_h))
                    else:
                        slot_ch_dev.append(None)
                        slot_pa_host.append(None)
                        slot_pa_dev.append(None)
                active_pa = [
                    (idx, arr)
                    for idx, arr in enumerate(slot_pa_host)
                    if arr is not None
                ]
                shared_pa_dev: cla.Array | None = None
                if len(active_pa) >= 2:
                    first_idx, first_pa = active_pa[0]
                    if all(np.array_equal(first_pa, arr) for _, arr in active_pa[1:]):
                        shared_pa_dev = slot_pa_dev[first_idx]
                        for idx, _ in active_pa[1:]:
                            slot_pa_dev[idx] = shared_pa_dev
                self.octant_levels.append(
                    _OctantLevelMap(
                        level=lev,
                        slot_children_dev=tuple(slot_ch_dev),
                        slot_parents_dev=tuple(slot_pa_dev),
                        shared_parents_dev=shared_pa_dev,
                    )
                )

        # Partition leaf boxes into stored leaves (have proxy slots, e.g., root-
        # only tree or adaptive boundary coarse leaves) vs. streamed leaves
        # (fused Leaf2Parent / Parent2Leaf grouped by octant) in vectorized NumPy.
        leaf_pslots = box_to_proxy_slot[self.leaf_boxes_host]
        stored_mask = leaf_pslots >= 0
        stored_leaf_pos = np.flatnonzero(stored_mask).astype(np.int32)
        stored_leaf_slots = leaf_pslots[stored_leaf_pos].astype(np.int32, copy=False)

        streamed_pos = np.flatnonzero(~stored_mask).astype(np.int32)
        streamed_pos_by_slot: list[np.ndarray] = [
            np.empty(0, dtype=np.int32) for _ in range(n_octants)
        ]
        streamed_pa_by_slot: list[np.ndarray] = [
            np.empty(0, dtype=np.int32) for _ in range(n_octants)
        ]
        if streamed_pos.size > 0:
            s_bids = self.leaf_boxes_host[streamed_pos]
            s_pids = child_parent_host[s_bids]
            s_octs = child_octant_host[s_bids]
            s_pa_slots = np.where(
                s_pids >= 0, box_to_proxy_slot[np.maximum(s_pids, 0)], -1
            )
            bad_s = (s_pids < 0) | (s_octs < 0) | (s_pa_slots < 0)
            if bool(np.any(bad_s)):
                bi = int(np.flatnonzero(bad_s)[0])
                raise RuntimeError(
                    f"streamed leaf box {int(s_bids[bi])} has invalid parent "
                    f"{int(s_pids[bi])} / octant {int(s_octs[bi])}"
                )
            for s in range(n_octants):
                m_s = s_octs == s
                if bool(np.any(m_s)):
                    streamed_pos_by_slot[s] = streamed_pos[m_s]
                    streamed_pa_by_slot[s] = s_pa_slots[m_s].astype(np.int32, copy=False)

        perm0_idx_dev: cla.Array | None = (
            cla.to_device(
                queue,
                np.ascontiguousarray(
                    self._uniform_leaf_meta[0], dtype=self._leaf_idx_dtype
                ),
            )
            if self._uniform_leaf_meta is not None
            else None
        )

        def _slice_leaf_gather_dev(pos_arr: np.ndarray) -> cla.Array:
            if self._uniform_leaf_meta is not None:
                assert perm0_idx_dev is not None
                begs_sub = cla.to_device(
                    queue,
                    np.ascontiguousarray(
                        self._uniform_leaf_meta[3][pos_arr],
                        dtype=self._leaf_idx_dtype,
                    ),
                )
                sub_dev, _ = dmk_fill_uniform_leaf_gather(
                    queue,
                    begs_sub,
                    perm0_idx_dev,
                    idx_dtype=self._leaf_idx_dtype,
                    transform=self.transform,
                )
                return sub_dev
            return cla.to_device(
                queue,
                np.ascontiguousarray(
                    self.leaf_gather_idx_host[pos_arr], dtype=self._leaf_idx_dtype
                ),
            )

        if stored_leaf_pos.size > 0:
            self._stored_leaf_gather_idx_dev: cla.Array | None = _slice_leaf_gather_dev(
                stored_leaf_pos
            )
            self._stored_leaf_pos_dev: cla.Array | None = (
                cla.to_device(
                    queue, np.ascontiguousarray(stored_leaf_pos, dtype=np.int32)
                )
                if self._use_fp16_storage
                else None
            )
            self._stored_leaf_proxy_slots_dev: cla.Array | None = cla.to_device(
                queue, np.ascontiguousarray(stored_leaf_slots, dtype=np.int32)
            )
            self._n_stored_leaves = int(stored_leaf_pos.size)
        else:
            self._stored_leaf_gather_idx_dev = None
            self._stored_leaf_pos_dev = None
            self._stored_leaf_proxy_slots_dev = None
            self._n_stored_leaves = 0

        self._streamed_slot_gather_idx_dev: tuple[cla.Array | None, ...] = tuple(
            _slice_leaf_gather_dev(pos_arr) if pos_arr.size > 0 else None
            for pos_arr in streamed_pos_by_slot
        )
        self._streamed_slot_leaf_pos_dev: tuple[cla.Array | None, ...] = tuple(
            cla.to_device(queue, np.ascontiguousarray(pos_arr, dtype=np.int32))
            if (self._use_fp16_storage and pos_arr.size > 0)
            else None
            for pos_arr in streamed_pos_by_slot
        )
        streamed_pa_devs: list[cla.Array | None] = [
            cla.to_device(queue, np.ascontiguousarray(pa_arr, dtype=np.int32))
            if pa_arr.size > 0
            else None
            for pa_arr in streamed_pa_by_slot
        ]
        active_streamed_pa = [
            (idx, pa_arr)
            for idx, pa_arr in enumerate(streamed_pa_by_slot)
            if pa_arr.size > 0
        ]
        self._streamed_shared_parent_slots_dev: cla.Array | None = None
        if len(active_streamed_pa) >= 2:
            first_idx, first_pa = active_streamed_pa[0]
            if all(np.array_equal(first_pa, arr) for _, arr in active_streamed_pa[1:]):
                self._streamed_shared_parent_slots_dev = streamed_pa_devs[first_idx]
                for idx, _ in active_streamed_pa[1:]:
                    streamed_pa_devs[idx] = self._streamed_shared_parent_slots_dev
        self._streamed_slot_parent_slots_dev: tuple[cla.Array | None, ...] = tuple(
            streamed_pa_devs
        )

        # Persistent compact proxy buffers (reused across evaluate() calls),
        # automatically sharded when total size would approach max_mem_alloc_size.
        # In ``precision='fp16'`` mode, store bit-exact IEEE-754 binary16
        # values (``uint16``, 2 B/elem) plus per-box ``float32`` scales.
        proxy_shape = (self.n_proxy,) * self.dim
        proxy_storage_dtype = (
            np.dtype(np.uint16) if self._use_fp16_storage else self.proxy_dtype
        )
        bytes_per_proxy = (
            max(self.n_in, self.n_out)
            * (self.n_proxy**self.dim)
            * proxy_storage_dtype.itemsize
        )
        max_alloc = int(getattr(queue.device, "max_mem_alloc_size", 0))
        shard_budget = int(0.75 * max_alloc) if max_alloc > 0 else 0
        if (
            shard_budget > 0
            and self.n_proxy_boxes > 0
            and self.n_proxy_boxes * bytes_per_proxy > shard_budget
        ):
            self._proxy_shard_size = max(1, shard_budget // max(1, bytes_per_proxy))
        else:
            self._proxy_shard_size = max(1, self.n_proxy_boxes)

        q_shards: list[cla.Array] = []
        u_shards: list[cla.Array] = []
        q_scales: list[cla.Array] = []
        u_scales: list[cla.Array] = []
        if self.n_proxy_boxes == 0:
            q_shards.append(
                cla.empty(
                    queue,
                    (0, self.n_in, *proxy_shape),
                    dtype=proxy_storage_dtype,
                    allocator=self._mem_pool,
                )
            )
            u_shards.append(
                cla.empty(
                    queue,
                    (0, self.n_out, *proxy_shape),
                    dtype=proxy_storage_dtype,
                    allocator=self._mem_pool,
                )
            )
            if self._use_fp16_storage:
                q_scales.append(
                    cla.empty(
                        queue,
                        (0, self.n_in),
                        dtype=np.float32,
                        allocator=self._mem_pool,
                    )
                )
                u_scales.append(
                    cla.empty(
                        queue,
                        (0, self.n_out),
                        dtype=np.float32,
                        allocator=self._mem_pool,
                    )
                )
        else:
            for s0 in range(0, self.n_proxy_boxes, self._proxy_shard_size):
                s1 = min(self.n_proxy_boxes, s0 + self._proxy_shard_size)
                q_shards.append(
                    cla.empty(
                        queue,
                        (s1 - s0, self.n_in, *proxy_shape),
                        dtype=proxy_storage_dtype,
                        allocator=self._mem_pool,
                    )
                )
                u_shards.append(
                    cla.empty(
                        queue,
                        (s1 - s0, self.n_out, *proxy_shape),
                        dtype=proxy_storage_dtype,
                        allocator=self._mem_pool,
                    )
                )
                if self._use_fp16_storage:
                    q_scales.append(
                        cla.empty(
                            queue,
                            (s1 - s0, self.n_in),
                            dtype=np.float32,
                            allocator=self._mem_pool,
                        )
                    )
                    u_scales.append(
                        cla.empty(
                            queue,
                            (s1 - s0, self.n_out),
                            dtype=np.float32,
                            allocator=self._mem_pool,
                        )
                    )
        self._proxy_q_shards: tuple[cla.Array, ...] = tuple(q_shards)
        self._proxy_u_shards: tuple[cla.Array, ...] = tuple(u_shards)
        self._proxy_q_scales: tuple[cla.Array, ...] | None = (
            tuple(q_scales) if self._use_fp16_storage else None
        )
        self._proxy_u_scales: tuple[cla.Array, ...] | None = (
            tuple(u_scales) if self._use_fp16_storage else None
        )
        self._proxy_q_dev = self._proxy_q_shards[0]
        self._proxy_u_dev = self._proxy_u_shards[0]
        self._proxy_shard_plan_cache: dict[
            tuple[int, int, int], list[tuple[int, cla.Array, cla.Array]]
        ] = {}

        # Tighten default workspace budget on GPUs after subtracting the actual
        # persistent device footprint (proxy shards, gather/octant tables, PW
        # metadata, and I/O buffers) while keeping ~15% VRAM headroom.
        if self._user_max_workspace_bytes is None:
            dev = getattr(queue, "device", None)
            if dev is not None and bool(dev.type & cl.device_type.GPU):
                gmem = int(getattr(dev, "global_mem_size", 0))
                if gmem > 0:
                    persistent_bytes = self._estimate_persistent_device_bytes(
                        raw_diff_plans
                    )
                    headroom_avail = int(0.85 * gmem) - persistent_bytes
                    if headroom_avail < self.max_workspace_bytes:
                        self.max_workspace_bytes = max(
                            1 << 20, int(0.8 * max(0, headroom_avail))
                        )

        # Finalize diff PW plans with compact proxy slot indices + optional
        # memory-bounded slabs (directional) or target chunks (CSR) using the
        # tightened workspace budget.
        self.diff_pw_plans: list[Any] = [
            self._finalize_pw_plan(queue, lp_plan, box_to_proxy_slot)
            for lp_plan in raw_diff_plans
        ]

        # Exact cumulative W_{sigma_s}(0) = G_root(0) + sum_{ell < s} D_ell(0)
        # used for exact self-exclusion on discrete point sums.
        w_zero = [self.root_pw_plan.zero_val_host.copy()]
        for lev in range(self.max_level):
            w_zero.append(w_zero[-1] + self.diff_pw_plans[lev].zero_val_host)
        self.w_smooth_at_zero: list[np.ndarray] = w_zero

        # Defer List 1 leaf pair construction when an external local_evaluator
        # handles Stage 7 (avoids ~3.5 GB host RAM and setup time at 100M+ DOFs).
        self._list1_leaf_pairs_cache: list[tuple[int, int]] | None = (
            None
            if self.local_evaluator is not None
            else _build_list1_leaf_pairs(
                self.leaf_boxes_host,
                box_centers,
                box_levels,
                self.root_extent,
                trav,
                queue=queue,
            )
        )

    @property
    def tree_sources_host(self) -> np.ndarray:
        """Tree-ordered source coordinates ``(dim, n_pts)`` on host (downloaded lazily)."""
        if self._tree_sources_host_cache is None:
            self._tree_sources_host_cache = np.ascontiguousarray(
                np.stack(
                    [
                        to_host(self.queue, c).astype(np.float64)
                        for c in self.tree.sources
                    ],
                    axis=0,
                )
            )
        return self._tree_sources_host_cache

    @property
    def user_source_ids_host(self) -> np.ndarray:
        """User-to-tree source permutation on host (downloaded lazily)."""
        if self._user_source_ids_host_cache is None:
            if getattr(self.tree, "user_source_ids", None) is not None:
                self._user_source_ids_host_cache = to_host(
                    self.queue, self.tree.user_source_ids
                ).astype(np.int64)
            else:
                self._user_source_ids_host_cache = np.arange(
                    self.n_pts, dtype=np.int64
                )
        return self._user_source_ids_host_cache

    @property
    def sorted_target_ids_host(self) -> np.ndarray:
        """Tree-to-user target permutation on host (downloaded lazily)."""
        if self._sorted_target_ids_host_cache is None:
            if getattr(self.tree, "sorted_target_ids", None) is not None:
                self._sorted_target_ids_host_cache = to_host(
                    self.queue, self.tree.sorted_target_ids
                ).astype(np.int64)
            else:
                inv = np.empty(self.n_pts, dtype=np.int64)
                inv[self.user_source_ids_host] = np.arange(self.n_pts, dtype=np.int64)
                self._sorted_target_ids_host_cache = inv
        return self._sorted_target_ids_host_cache

    @property
    def leaf_gather_idx_host(self) -> np.ndarray:
        """Host ``(n_leaves, n_q)`` int64 leaf gather-index table (computed lazily)."""
        if self._leaf_gather_idx_host_cache is None:
            if self._uniform_leaf_meta is not None:
                perm0, _, _, begs = self._uniform_leaf_meta
                self._leaf_gather_idx_host_cache = np.ascontiguousarray(
                    begs[:, None] + perm0[None, :], dtype=np.int64
                )
            else:
                assert self._leaf_gather_idx_dev_cache is not None
                self._leaf_gather_idx_host_cache = np.ascontiguousarray(
                    self._leaf_gather_idx_dev_cache.get(queue=self.queue),
                    dtype=np.int64,
                )
        return self._leaf_gather_idx_host_cache

    @property
    def list1_leaf_pairs(self) -> list[tuple[int, int]]:
        """List 1 leaf pairs ``(leaf_pos_t, leaf_pos_s)`` (built lazily if deferred)."""
        if self._list1_leaf_pairs_cache is None:
            self._list1_leaf_pairs_cache = _build_list1_leaf_pairs(
                self.leaf_boxes_host,
                self.box_centers_host,
                self.box_levels_host,
                self.root_extent,
                self.trav,
                queue=self.queue,
            )
        return self._list1_leaf_pairs_cache

    @property
    def leaf_gather_idx_dev(self) -> cla.Array:
        """Device ``(n_leaves, n_q)`` gather-index table (uploaded lazily on first access)."""
        if self._leaf_gather_idx_dev_cache is None:
            if (
                self._n_stored_leaves == self.n_leaves
                and self._stored_leaf_gather_idx_dev is not None
            ):
                self._leaf_gather_idx_dev_cache = self._stored_leaf_gather_idx_dev
            elif self._uniform_leaf_meta is not None:
                perm0, _, _, begs = self._uniform_leaf_meta
                gidx_dev, _ = dmk_fill_uniform_leaf_gather(
                    self.queue,
                    cla.to_device(
                        self.queue,
                        np.ascontiguousarray(begs, dtype=self._leaf_idx_dtype),
                    ),
                    cla.to_device(
                        self.queue,
                        np.ascontiguousarray(perm0, dtype=self._leaf_idx_dtype),
                    ),
                    idx_dtype=self._leaf_idx_dtype,
                    transform=self.transform,
                )
                self._leaf_gather_idx_dev_cache = gidx_dev
            else:
                self._leaf_gather_idx_dev_cache = cla.to_device(
                    self.queue,
                    np.ascontiguousarray(
                        self.leaf_gather_idx_host, dtype=self._leaf_idx_dtype
                    ),
                )
        return self._leaf_gather_idx_dev_cache

    @property
    def proxy_memory_bytes(self) -> int:
        """Total device bytes held by persistent ``proxy_q`` and ``proxy_u`` buffers."""
        total = sum(a.nbytes for a in self._proxy_q_shards) + sum(
            a.nbytes for a in self._proxy_u_shards
        )
        if self._proxy_q_scales is not None:
            total += sum(a.nbytes for a in self._proxy_q_scales)
        if self._proxy_u_scales is not None:
            total += sum(a.nbytes for a in self._proxy_u_scales)
        return int(total)

    def _estimate_persistent_device_bytes(
        self, raw_diff_plans: list[_LevelPWPlan]
    ) -> int:
        """Return persistent device footprint (bytes) allocated by this solver."""
        total = self.proxy_memory_bytes
        total += int(self.leaf_boxes_dev.nbytes)
        if self._default_gl_weights_tree_dev is not None:
            total += int(self._default_gl_weights_tree_dev.nbytes)
        if self._stored_leaf_gather_idx_dev is not None:
            total += int(self._stored_leaf_gather_idx_dev.nbytes)
        if self._stored_leaf_proxy_slots_dev is not None:
            total += int(self._stored_leaf_proxy_slots_dev.nbytes)
        for arr in self._streamed_slot_gather_idx_dev:
            if arr is not None:
                total += int(arr.nbytes)
        seen_pa_ids: set[int] = set()
        for arr in self._streamed_slot_parent_slots_dev:
            if arr is not None and id(arr) not in seen_pa_ids:
                seen_pa_ids.add(id(arr))
                total += int(arr.nbytes)
        for oct_map in self.octant_levels:
            for arr in oct_map.slot_children_dev:
                if arr is not None:
                    total += int(arr.nbytes)
            for arr in oct_map.slot_parents_dev:
                if arr is not None and id(arr) not in seen_pa_ids:
                    seen_pa_ids.add(id(arr))
                    total += int(arr.nbytes)
        for lp_plan in raw_diff_plans:
            total += int(lp_plan.active_boxes_dev.nbytes)
            total += int(lp_plan.csr_starts_dev.nbytes)
            total += int(lp_plan.pair_sbox_dev.nbytes)
            total += int(lp_plan.symbol_dev.nbytes)
            for arr in lp_plan.pair_sids_1d_dev:
                total += int(arr.nbytes)
            for arr_tuple in (
                lp_plan.nbr_minus_dev,
                lp_plan.has_minus_dev,
                lp_plan.nbr_plus_dev,
                lp_plan.has_plus_dev,
            ):
                if arr_tuple is not None:
                    for arr in arr_tuple:
                        total += int(arr.nbytes)
        # Account for caller-resident tree coordinates + charges/output buffers
        # (~3x particle payload during evaluate()).
        total += 3 * max(self.n_in, self.n_out) * self.n_pts * self.proxy_dtype.itemsize
        return int(total)

    def _get_user_source_ids_dev(self) -> cla.Array:
        """Return cached device ``user_source_ids`` for zero-host-sync input permutation."""
        if self._user_source_ids_dev_cache is None:
            raw = getattr(self.tree, "user_source_ids", None)
            if (
                isinstance(raw, cla.Array)
                and raw.flags.c_contiguous
                and np.dtype(raw.dtype) == self._leaf_idx_dtype
            ):
                self._user_source_ids_dev_cache = raw.with_queue(self.queue)
            elif isinstance(raw, cla.Array):
                self._user_source_ids_dev_cache = raw.with_queue(self.queue).astype(
                    self._leaf_idx_dtype, queue=self.queue
                )
            else:
                self._user_source_ids_dev_cache = cla.to_device(
                    self.queue,
                    np.ascontiguousarray(
                        self.user_source_ids_host, dtype=self._leaf_idx_dtype
                    ),
                )
        return self._user_source_ids_dev_cache

    def _get_sorted_target_ids_dev(self) -> cla.Array:
        """Return cached device ``sorted_target_ids`` for zero-host-sync output permutation."""
        if self._sorted_target_ids_dev_cache is None:
            raw = getattr(self.tree, "sorted_target_ids", None)
            if (
                isinstance(raw, cla.Array)
                and raw.flags.c_contiguous
                and np.dtype(raw.dtype) == self._leaf_idx_dtype
            ):
                self._sorted_target_ids_dev_cache = raw.with_queue(self.queue)
            elif isinstance(raw, cla.Array):
                self._sorted_target_ids_dev_cache = raw.with_queue(self.queue).astype(
                    self._leaf_idx_dtype, queue=self.queue
                )
            else:
                self._sorted_target_ids_dev_cache = cla.to_device(
                    self.queue,
                    np.ascontiguousarray(
                        self.sorted_target_ids_host, dtype=self._leaf_idx_dtype
                    ),
                )
        return self._sorted_target_ids_dev_cache

    def _permute_channels_device(
        self,
        src_dev: cla.Array,
        perm_dev: cla.Array,
        *,
        out_dtype: np.dtype,
        transform: str,
        allocator: Any | None = None,
        wait_for: list[cl.Event] | None = None,
    ) -> tuple[cla.Array, cl.Event]:
        """Permute ``(n_ch, n_pts)`` device array along axis 1 completely on device."""
        queue = self.queue
        arr = ensure_contiguous_device(queue, src_dev, wait_for=wait_for)
        if np.dtype(arr.dtype) != out_dtype:
            arr = arr.with_queue(queue).astype(out_dtype, queue=queue)
        n_ch, n_pts = int(arr.shape[0]), int(arr.shape[1])
        if n_ch == 1:
            gathered, evt = gather_boxes(
                queue,
                arr.reshape(n_pts, 1),
                perm_dev,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
            out = gathered.reshape(1, n_pts)
            attach_event(out, evt)
            return out, evt
        out = cla.empty(queue, (n_ch, n_pts), dtype=out_dtype, allocator=allocator)
        evt_list = wait_for
        last_evt: cl.Event | None = None
        for ch in range(n_ch):
            _, last_evt = gather_boxes(
                queue,
                arr[ch].reshape(n_pts, 1),
                perm_dev,
                out_dev=out[ch].reshape(n_pts, 1),
                transform=transform,
                wait_for=evt_list,
            )
            evt_list = [last_evt]
        assert last_evt is not None
        attach_event(out, last_evt)
        return out, last_evt

    def _get_shard_partition(
        self, slots_dev: cla.Array
    ) -> list[tuple[int, cla.Array, cla.Array]]:
        """Partition *slots_dev* by proxy buffer shard (cached per slice)."""
        base_ptr = int(getattr(slots_dev.base_data, "int_ptr", id(slots_dev)))
        key = (base_ptr, int(slots_dev.offset), int(slots_dev.size))
        cached = self._proxy_shard_plan_cache.get(key)
        if cached is not None:
            return cached
        slots_h = slots_dev.get(queue=self.queue).astype(np.int64, copy=False)
        shard_sz = self._proxy_shard_size
        shard_ids = slots_h // shard_sz
        parts: list[tuple[int, cla.Array, cla.Array]] = []
        for sid in np.unique(shard_ids).tolist():
            pos = np.flatnonzero(shard_ids == sid).astype(np.int32)
            local_slots = (slots_h[pos] - sid * shard_sz).astype(np.int32)
            parts.append(
                (
                    int(sid),
                    cla.to_device(self.queue, np.ascontiguousarray(local_slots)),
                    cla.to_device(self.queue, np.ascontiguousarray(pos)),
                )
            )
        self._proxy_shard_plan_cache[key] = parts
        return parts

    def _gather_raw_shards(
        self,
        shards: tuple[cla.Array, ...],
        slots_dev: cla.Array,
        *,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> tuple[cla.Array, cl.Event]:
        """Gather raw boxes across one or more shards without FP16 unpacking."""
        if len(shards) == 1:
            return gather_boxes(
                self.queue,
                shards[0],
                slots_dev,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
        parts = self._get_shard_partition(slots_dev)
        if len(parts) == 1:
            sid, local_slots, _ = parts[0]
            return gather_boxes(
                self.queue,
                shards[sid],
                local_slots,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
        tail_shape = shards[0].shape[1:]
        out = cla.empty(
            self.queue,
            (int(slots_dev.size), *tail_shape),
            dtype=shards[0].dtype,
            allocator=allocator,
        )
        cur_wait = wait_for
        last_evt = cl.enqueue_marker(self.queue, wait_for=cur_wait or None)
        for sid, local_slots, dst_pos in parts:
            sub, last_evt = gather_boxes(
                self.queue,
                shards[sid],
                local_slots,
                transform=transform,
                wait_for=[last_evt],
                allocator=allocator,
            )
            _, last_evt = scatter_boxes(
                self.queue,
                sub,
                dst_pos,
                out,
                accumulate=False,
                transform=transform,
                wait_for=[last_evt],
            )
            del sub
        attach_event(out, last_evt)
        return out, last_evt

    def _scatter_raw_shards(
        self,
        src_dev: cla.Array,
        slots_dev: cla.Array,
        shards: tuple[cla.Array, ...],
        *,
        accumulate: bool,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> cl.Event:
        """Scatter (or add) raw boxes into one or more shards without FP16 packing."""
        if len(shards) == 1:
            _, evt = scatter_boxes(
                self.queue,
                src_dev,
                slots_dev,
                shards[0],
                accumulate=accumulate,
                transform=transform,
                wait_for=wait_for,
            )
            return evt
        parts = self._get_shard_partition(slots_dev)
        if len(parts) == 1:
            sid, local_slots, _ = parts[0]
            _, evt = scatter_boxes(
                self.queue,
                src_dev,
                local_slots,
                shards[sid],
                accumulate=accumulate,
                transform=transform,
                wait_for=wait_for,
            )
            return evt
        last_evt = cl.enqueue_marker(self.queue, wait_for=wait_for or None)
        for sid, local_slots, src_pos in parts:
            sub, last_evt = gather_boxes(
                self.queue,
                src_dev,
                src_pos,
                transform=transform,
                wait_for=[last_evt],
                allocator=allocator,
            )
            _, last_evt = scatter_boxes(
                self.queue,
                sub,
                local_slots,
                shards[sid],
                accumulate=accumulate,
                transform=transform,
                wait_for=[last_evt],
            )
            del sub
        return last_evt

    def _scales_for_shards(
        self, shards: tuple[cla.Array, ...]
    ) -> tuple[cla.Array, ...] | None:
        """Return matching per-box FP16 scale shards for *shards*, if any."""
        if not self._use_fp16_storage:
            return None
        if shards is self._proxy_q_shards:
            return self._proxy_q_scales
        if shards is self._proxy_u_shards:
            return self._proxy_u_scales
        return None

    def _gather_proxy(
        self,
        shards: tuple[cla.Array, ...],
        slots_dev: cla.Array,
        *,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> tuple[cla.Array, cl.Event]:
        """Gather selected proxy boxes across one or more proxy buffer shards."""
        scale_shards = self._scales_for_shards(shards)
        if scale_shards is None:
            return self._gather_raw_shards(
                shards,
                slots_dev,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
        if len(shards) == 1 and len(scale_shards) == 1:
            return gather_unpack_fp16_boxes(
                self.queue,
                shards[0],
                scale_shards[0],
                slots_dev,
                accumulate=False,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
        bits_dev, evt_b = self._gather_raw_shards(
            shards,
            slots_dev,
            transform=transform,
            wait_for=wait_for,
            allocator=allocator,
        )
        scales_dev, evt_s = self._gather_raw_shards(
            scale_shards,
            slots_dev,
            transform=transform,
            wait_for=wait_for,
            allocator=allocator,
        )
        n_sel = int(bits_dev.shape[0])
        n_ch = int(bits_dev.shape[1])
        tail = tuple(int(s) for s in bits_dev.shape[2:])
        unpacked, evt = per_box_unscale_device(
            self.queue,
            bits_dev.reshape(n_sel * n_ch, *tail),
            scales_dev.reshape(n_sel * n_ch),
            transform=transform,
            wait_for=[evt_b, evt_s],
            allocator=allocator,
        )
        del bits_dev, scales_dev
        out = unpacked.reshape(n_sel, n_ch, *tail)
        attach_event(out, evt)
        return out, evt

    def _scatter_proxy(
        self,
        src_dev: cla.Array,
        slots_dev: cla.Array,
        shards: tuple[cla.Array, ...],
        *,
        accumulate: bool,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> cl.Event:
        """Scatter (or add) proxy boxes into one or more proxy buffer shards."""
        scale_shards = self._scales_for_shards(shards)
        if scale_shards is None:
            return self._scatter_raw_shards(
                src_dev,
                slots_dev,
                shards,
                accumulate=accumulate,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
        n_sel = int(src_dev.shape[0])
        n_ch = int(src_dev.shape[1])
        tail = tuple(int(s) for s in src_dev.shape[2:])
        if accumulate:
            combined = cla.empty(
                self.queue,
                src_dev.shape,
                dtype=np.float32,
                allocator=allocator,
            )
            evt_cp = cl.enqueue_copy(
                self.queue,
                combined.data,
                src_dev.data,
                wait_for=wait_for or None,
            )
            if len(shards) == 1 and len(scale_shards) == 1:
                _, evt_acc = gather_unpack_fp16_boxes(
                    self.queue,
                    shards[0],
                    scale_shards[0],
                    slots_dev,
                    out_dev=combined,
                    accumulate=True,
                    transform=transform,
                    wait_for=[*wait_for, evt_cp],
                    allocator=allocator,
                )
            else:
                old_bits, evt_b = self._gather_raw_shards(
                    shards,
                    slots_dev,
                    transform=transform,
                    wait_for=wait_for,
                    allocator=allocator,
                )
                old_scales, evt_s = self._gather_raw_shards(
                    scale_shards,
                    slots_dev,
                    transform=transform,
                    wait_for=wait_for,
                    allocator=allocator,
                )
                _, evt_acc = per_box_unscale_device(
                    self.queue,
                    old_bits.reshape(n_sel * n_ch, *tail),
                    old_scales.reshape(n_sel * n_ch),
                    out_dev=combined.reshape(n_sel * n_ch, *tail),
                    accumulate=True,
                    transform=transform,
                    wait_for=[evt_b, evt_s, evt_cp],
                    allocator=allocator,
                )
                del old_bits, old_scales
            pack_src = combined
            pack_wait = [evt_acc]
        else:
            pack_src = src_dev
            pack_wait = wait_for

        new_bits, new_scales, evt_p = per_box_rescale_device(
            self.queue,
            pack_src.reshape(n_sel * n_ch, *tail),
            transform=transform,
            wait_for=pack_wait,
            allocator=allocator,
        )
        if accumulate:
            del pack_src
        evt_sb = self._scatter_raw_shards(
            new_bits.reshape(n_sel, n_ch, *tail),
            slots_dev,
            shards,
            accumulate=False,
            transform=transform,
            wait_for=[evt_p],
            allocator=allocator,
        )
        evt_ss = self._scatter_raw_shards(
            new_scales.reshape(n_sel, n_ch),
            slots_dev,
            scale_shards,
            accumulate=False,
            transform=transform,
            wait_for=[evt_p],
            allocator=allocator,
        )
        del new_bits, new_scales
        return cl.enqueue_marker(self.queue, wait_for=[evt_sb, evt_ss])

    def _dump_proxy_shards_host(
        self,
        shards: tuple[cla.Array, ...],
        *,
        transform: str,
        wait_for: list[cl.Event],
    ) -> np.ndarray:
        """Read all persistent proxy boxes to host in float64/complex128 for tracing."""
        if self.n_proxy_boxes == 0:
            return np.zeros((0,), dtype=np.float64)
        all_slots = cla.to_device(
            self.queue, np.arange(self.n_proxy_boxes, dtype=np.int32)
        )
        gathered, evt = self._gather_proxy(
            shards,
            all_slots,
            transform=transform,
            wait_for=wait_for,
            allocator=self._mem_pool,
        )
        evt.wait()
        return gathered.get(queue=self.queue)

    def _get_fp64_trace_ref_solver(self) -> DMKBoxTreeSolver:
        """Lazily build and cache an FP64 reference solver for ``trace_precision``."""
        if self._fp64_trace_ref_solver is not None:
            return self._fp64_trace_ref_solver
        ref_local = self.local_evaluator
        if (
            ref_local is not None
            and type(ref_local).__name__ == "BoxDMKLocalEvaluator"
            and getattr(ref_local, "real_dtype", np.dtype(np.float64))
            != np.dtype(np.float64)
        ):
            ref_local = type(ref_local)(
                self.queue,
                self.tree,
                self.kernel,
                self.plan,
                trav=self.trav,
                q_order=self.q_order,
                transform=getattr(ref_local, "transform", "auto"),
                dtype=np.float64,
            )
        self._fp64_trace_ref_solver = DMKBoxTreeSolver(
            self.queue,
            self.tree,
            self.kernel,
            self.plan,
            trav=self.trav,
            q_order=self.q_order,
            n_proxy=self.n_proxy,
            transform=self.transform,
            local_evaluator=ref_local,
            exclude_self=self.exclude_self,
            volume_projection=self.volume_projection,
            precision="fp64",
            max_workspace_bytes=self._user_max_workspace_bytes,
        )
        return self._fp64_trace_ref_solver

    def free_workspace(self) -> None:
        """Release pooled temporary device buffers held by this solver."""
        self._mem_pool.free_held()

    def _build_root_pw_plan(
        self, queue: cl.CommandQueue, proxy_nodes: np.ndarray
    ) -> Any:
        """Precompute root smooth kernel :math:`G_{\\mathrm{root}}` device plan."""
        b0 = self.root_extent
        k_1d, w_1d, win_r = _resolve_plan_pw_grid(
            self.plan, self.dim, 0, b0, is_root=True
        )
        k_last, w_last = _try_hermitian_halfspace_axis(
            k_1d,
            w_1d,
            is_complex=self.is_complex,
            dim=self.dim,
            n_out=self.n_out,
            n_in=self.n_in,
            eval_probe=lambda kg: self.kernel.eval_root_fourier(
                kg, self.sigma_levels[0], win_r
            ),
        )
        k_axes = (*([k_1d] * (self.dim - 1)), k_last)
        w_axes = (*([w_1d] * (self.dim - 1)), w_last)
        pw_shape = tuple(int(k.size) for k in k_axes)

        k_grids = tuple(np.meshgrid(*k_axes, indexing="ij"))
        w_nd = np.prod(np.stack(np.meshgrid(*w_axes, indexing="ij"), axis=0), axis=0)

        sym_raw = self.kernel.eval_root_fourier(k_grids, self.sigma_levels[0], win_r)
        sym = _normalize_kernel_eval(sym_raw, self.n_out, self.n_in, pw_shape)
        sym_weighted = sym * w_nd[None, None, ...]
        zero_val = np.sum(sym_weighted, axis=tuple(range(2, 2 + self.dim)))
        if not self.is_complex:
            zero_val = np.real(zero_val)

        sym_dtype = self.complex_dtype if np.iscomplexobj(sym_weighted) else self.real_dtype
        sym_dev = cla.to_device(queue, np.ascontiguousarray(sym_weighted, dtype=sym_dtype))

        phase_full = np.outer(k_1d, 0.5 * b0 * proxy_nodes)
        m_p2pw_h = np.ascontiguousarray(
            np.exp(-1j * phase_full), dtype=self.complex_dtype
        )
        m_pw2p_h = np.ascontiguousarray(
            np.exp(+1j * phase_full).T, dtype=self.complex_dtype
        )
        m_p2pw_dev = attach_transposed_2d_cache(
            queue, cla.to_device(queue, m_p2pw_h), host_mat=m_p2pw_h
        )
        m_pw2p_dev = attach_transposed_2d_cache(
            queue, cla.to_device(queue, m_pw2p_h), host_mat=m_pw2p_h
        )
        if k_last is k_1d:
            m_p2pw_last_dev = m_p2pw_dev
            m_pw2p_last_dev = m_pw2p_dev
        else:
            phase_last = np.outer(k_last, 0.5 * b0 * proxy_nodes)
            m_p2pw_l_h = np.ascontiguousarray(
                np.exp(-1j * phase_last), dtype=self.complex_dtype
            )
            m_pw2p_l_h = np.ascontiguousarray(
                np.exp(+1j * phase_last).T, dtype=self.complex_dtype
            )
            m_p2pw_last_dev = attach_transposed_2d_cache(
                queue, cla.to_device(queue, m_p2pw_l_h), host_mat=m_p2pw_l_h
            )
            m_pw2p_last_dev = attach_transposed_2d_cache(
                queue, cla.to_device(queue, m_pw2p_l_h), host_mat=m_pw2p_l_h
            )

        shift_one_full = cla.to_device(
            queue, np.ones((1, int(k_1d.size)), dtype=self.complex_dtype)
        )
        shift_one_last = (
            shift_one_full
            if k_last is k_1d
            else cla.to_device(queue, np.ones((1, int(k_last.size)), dtype=self.complex_dtype))
        )
        return _LevelPWPlan(
            level=0,
            box_extent=b0,
            n_active=1,
            n_pairs=1,
            active_boxes_host=np.array([0], dtype=np.int32),
            active_boxes_dev=cla.to_device(queue, np.array([0], dtype=np.int32)),
            csr_starts_dev=cla.to_device(queue, np.array([0, 1], dtype=np.int32)),
            pair_sbox_dev=cla.to_device(queue, np.array([0], dtype=np.int32)),
            pair_sids_1d_dev=tuple(
                cla.to_device(queue, np.zeros(1, dtype=np.int32))
                for _ in range(self.dim)
            ),
            shifts_1d_dev=(*([shift_one_full] * (self.dim - 1)), shift_one_last),
            symbol_dev=sym_dev,
            proxy2pw_mats_dev=(*([m_p2pw_dev] * (self.dim - 1)), m_p2pw_last_dev),
            pw2proxy_mats_dev=(*([m_pw2p_dev] * (self.dim - 1)), m_pw2p_last_dev),
            zero_val_host=np.asarray(zero_val),
        )

    def _build_diff_pw_plan(
        self, queue: cl.CommandQueue, level: int, proxy_nodes: np.ndarray
    ) -> Any:
        """Precompute difference kernel :math:`D_\\ell` device plan at *level*."""
        b_ell = self.root_extent * (0.5**level)
        k_1d, w_1d, _ = _resolve_plan_pw_grid(
            self.plan, self.dim, level, b_ell, is_root=False
        )
        sigma_c = self.sigma_levels[level]
        sigma_f = self.sigma_levels[level + 1]
        k_last, w_last = _try_hermitian_halfspace_axis(
            k_1d,
            w_1d,
            is_complex=self.is_complex,
            dim=self.dim,
            n_out=self.n_out,
            n_in=self.n_in,
            eval_probe=lambda kg: self.kernel.eval_diff_fourier(
                kg, sigma_f, sigma_c
            ),
        )
        k_axes = (*([k_1d] * (self.dim - 1)), k_last)
        w_axes = (*([w_1d] * (self.dim - 1)), w_last)
        pw_shape = tuple(int(k.size) for k in k_axes)

        k_grids = tuple(np.meshgrid(*k_axes, indexing="ij"))
        w_nd = np.prod(np.stack(np.meshgrid(*w_axes, indexing="ij"), axis=0), axis=0)

        sym_raw = self.kernel.eval_diff_fourier(k_grids, sigma_f, sigma_c)
        sym = _normalize_kernel_eval(sym_raw, self.n_out, self.n_in, pw_shape)
        sym_weighted = sym * w_nd[None, None, ...]
        zero_val = np.sum(sym_weighted, axis=tuple(range(2, 2 + self.dim)))
        if not self.is_complex:
            zero_val = np.real(zero_val)

        sym_dtype = self.complex_dtype if np.iscomplexobj(sym_weighted) else self.real_dtype
        sym_dev = cla.to_device(queue, np.ascontiguousarray(sym_weighted, dtype=sym_dtype))

        phase_full = np.outer(k_1d, 0.5 * b_ell * proxy_nodes)
        m_p2pw_h = np.ascontiguousarray(
            np.exp(-1j * phase_full), dtype=self.complex_dtype
        )
        m_pw2p_h = np.ascontiguousarray(
            np.exp(+1j * phase_full).T, dtype=self.complex_dtype
        )
        m_p2pw_dev = attach_transposed_2d_cache(
            queue, cla.to_device(queue, m_p2pw_h), host_mat=m_p2pw_h
        )
        m_pw2p_dev = attach_transposed_2d_cache(
            queue, cla.to_device(queue, m_pw2p_h), host_mat=m_pw2p_h
        )
        if k_last is k_1d:
            m_p2pw_last_dev = m_p2pw_dev
            m_pw2p_last_dev = m_pw2p_dev
        else:
            phase_last = np.outer(k_last, 0.5 * b_ell * proxy_nodes)
            m_p2pw_l_h = np.ascontiguousarray(
                np.exp(-1j * phase_last), dtype=self.complex_dtype
            )
            m_pw2p_l_h = np.ascontiguousarray(
                np.exp(+1j * phase_last).T, dtype=self.complex_dtype
            )
            m_p2pw_last_dev = attach_transposed_2d_cache(
                queue, cla.to_device(queue, m_p2pw_l_h), host_mat=m_p2pw_l_h
            )
            m_pw2p_last_dev = attach_transposed_2d_cache(
                queue, cla.to_device(queue, m_pw2p_l_h), host_mat=m_pw2p_l_h
            )

        # 3 shift codes {-1, 0, +1} -> exp(+i * k * b_ell * delta)
        deltas = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        shifts_full = np.ascontiguousarray(
            np.exp(1j * np.outer(deltas * b_ell, k_1d)), dtype=self.complex_dtype
        )
        shifts_dev = cla.to_device(queue, shifts_full)
        if k_last is k_1d:
            shifts_last = shifts_full
            shifts_last_dev = shifts_dev
        else:
            shifts_last = np.ascontiguousarray(
                np.exp(1j * np.outer(deltas * b_ell, k_last)), dtype=self.complex_dtype
            )
            shifts_last_dev = cla.to_device(queue, shifts_last)

        level_boxes = np.flatnonzero(self.box_levels_host == level).astype(np.int32)
        dir_nbrs = _try_build_directional_neighbors(
            level_boxes, self.box_centers_host, self.is_leaf_host, b_ell
        )
        nbr_minus_dev = None
        has_minus_dev = None
        nbr_plus_dev = None
        has_plus_dev = None
        shifts_minus_dev = None
        shifts_plus_dev = None
        grid_spans: tuple[int, ...] | None = None
        if dir_nbrs is not None:
            ordered_active, grid_spans, nm_list, np_list = dir_nbrs
            active_boxes = ordered_active
            n_active = int(active_boxes.size)
            n_pairs = int(math.prod(3 * s - 2 for s in grid_spans))
            csr_starts = np.zeros(1, dtype=np.int32)
            pair_sbox = np.empty(0, dtype=np.int32)
            pair_sids = np.empty((0, self.dim), dtype=np.int32)
            nbr_minus_dev, has_minus_dev = _upload_split_neighbors(queue, nm_list)
            nbr_plus_dev, has_plus_dev = _upload_split_neighbors(queue, np_list)
            # Source at target - e_a (nbr_minus) has c_t - c_s = +b_ell -> shift code +1 (index 2).
            # Source at target + e_a (nbr_plus)  has c_t - c_s = -b_ell -> shift code -1 (index 0).
            sh_m_full = cla.to_device(queue, np.ascontiguousarray(shifts_full[2]))
            sh_p_full = cla.to_device(queue, np.ascontiguousarray(shifts_full[0]))
            if k_last is k_1d:
                sh_m_last, sh_p_last = sh_m_full, sh_p_full
            else:
                sh_m_last = cla.to_device(queue, np.ascontiguousarray(shifts_last[2]))
                sh_p_last = cla.to_device(queue, np.ascontiguousarray(shifts_last[0]))
            shifts_minus_dev = (*([sh_m_full] * (self.dim - 1)), sh_m_last)
            shifts_plus_dev = (*([sh_p_full] * (self.dim - 1)), sh_p_last)
        else:
            active_boxes, csr_starts, pair_sbox, pair_sids = _find_colleagues_at_level(
                level_boxes,
                self.box_centers_host,
                self.is_leaf_host,
                b_ell,
            )
            n_active = int(active_boxes.size)
            n_pairs = int(csr_starts[-1]) if n_active > 0 else 0

        return _LevelPWPlan(
            level=level,
            box_extent=b_ell,
            n_active=n_active,
            n_pairs=n_pairs,
            active_boxes_host=active_boxes,
            active_boxes_dev=cla.to_device(
                queue, active_boxes if n_active > 0 else np.zeros(1, dtype=np.int32)
            ),
            csr_starts_dev=cla.to_device(queue, csr_starts),
            pair_sbox_dev=cla.to_device(queue, pair_sbox),
            pair_sids_1d_dev=_upload_pair_sids_1d(queue, pair_sids, self.dim),
            shifts_1d_dev=(*([shifts_dev] * (self.dim - 1)), shifts_last_dev),
            symbol_dev=sym_dev,
            proxy2pw_mats_dev=(*([m_p2pw_dev] * (self.dim - 1)), m_p2pw_last_dev),
            pw2proxy_mats_dev=(*([m_pw2p_dev] * (self.dim - 1)), m_pw2p_last_dev),
            zero_val_host=np.asarray(zero_val),
            nbr_minus_dev=nbr_minus_dev,
            has_minus_dev=has_minus_dev,
            nbr_plus_dev=nbr_plus_dev,
            has_plus_dev=has_plus_dev,
            shifts_minus_dev=shifts_minus_dev,
            shifts_plus_dev=shifts_plus_dev,
            grid_spans=grid_spans,
            csr_starts_host=None if dir_nbrs is not None else csr_starts,
            pair_sbox_host=None if dir_nbrs is not None else pair_sbox,
            pair_shift_ids_host=None if dir_nbrs is not None else pair_sids,
        )

    def _finalize_pw_plan(
        self,
        queue: cl.CommandQueue,
        lp_plan: _LevelPWPlan,
        box_to_proxy_slot: np.ndarray,
    ) -> _LevelPWPlan:
        """Remap *lp_plan* to compact proxy slots and precompute memory-bounded slabs/chunks."""
        if lp_plan.n_active == 0 or lp_plan.n_pairs == 0:
            return lp_plan

        active_slots = np.ascontiguousarray(
            box_to_proxy_slot[lp_plan.active_boxes_host], dtype=np.int32
        )
        active_slots_dev = cla.to_device(queue, active_slots)

        pw_shape = tuple(int(s) for s in lp_plan.symbol_dev.shape[2:])
        n_k = int(math.prod(pw_shape))
        bytes_per_box = (
            max(self.n_in, self.n_out) * n_k * self.complex_dtype.itemsize
        )
        # Peak concurrent PW tensors during directional translation:
        # 3 in both 2D and 3D (caller-held src_pw + 2 interior tensors).
        n_pw_tensors = 3
        total_pw_bytes = n_pw_tensors * lp_plan.n_active * bytes_per_box
        slabs: tuple[_PWSlabPlan, ...] | None = None
        csr_chunks: tuple[_PWCSRChunkPlan, ...] | None = None

        if total_pw_bytes > self.max_workspace_bytes:
            max_boxes = max(
                1, self.max_workspace_bytes // max(1, n_pw_tensors * bytes_per_box)
            )
            if lp_plan.grid_spans is not None and lp_plan.grid_spans[0] >= 2:
                nx = lp_plan.grid_spans[0]
                tail_spans = lp_plan.grid_spans[1:]
                plane_size = int(math.prod(tail_spans))
                # Account for up to 2 halo planes along axis 0
                slab_w = max(1, min(nx, max(1, (max_boxes // max(1, plane_size)) - 2)))
                if slab_w < nx:
                    slab_list: list[_PWSlabPlan] = []
                    for x0 in range(0, nx, slab_w):
                        x1 = min(nx, x0 + slab_w)
                        h0 = max(0, x0 - 1)
                        h1 = min(nx, x1 + 1)
                        inner_offset = (x0 - h0) * plane_size
                        inner_count = (x1 - x0) * plane_size
                        h_spans = (h1 - h0, *tail_spans)
                        inner_spans = (x1 - x0, *tail_spans)
                        nm_h, np_h = _build_cartesian_neighbors(h_spans)
                        nm_in, np_in = _build_cartesian_neighbors(inner_spans)
                        # Axis 0 reads from the halo slab [0, n_halo) and writes
                        # only the interior slice [0, inner_count); axes >= 1
                        # operate purely on the trimmed interior slab.
                        nm_s = [
                            np.ascontiguousarray(
                                nm_h[0][inner_offset : inner_offset + inner_count]
                            ),
                            *nm_in[1:],
                        ]
                        np_s = [
                            np.ascontiguousarray(
                                np_h[0][inner_offset : inner_offset + inner_count]
                            ),
                            *np_in[1:],
                        ]
                        nm_safe_dev, nm_has_dev = _upload_split_neighbors(queue, nm_s)
                        np_safe_dev, np_has_dev = _upload_split_neighbors(queue, np_s)
                        halo_slots = active_slots[h0 * plane_size : h1 * plane_size]
                        tgt_slots = active_slots[x0 * plane_size : x1 * plane_size]
                        nbr_self_0_dev = cla.to_device(
                            queue,
                            np.arange(
                                inner_offset,
                                inner_offset + inner_count,
                                dtype=np.int32,
                            ),
                        )
                        slab_list.append(
                            _PWSlabPlan(
                                halo_proxy_slots_dev=cla.to_device(
                                    queue, np.ascontiguousarray(halo_slots)
                                ),
                                tgt_proxy_slots_dev=cla.to_device(
                                    queue, np.ascontiguousarray(tgt_slots)
                                ),
                                inner_offset=inner_offset,
                                inner_count=inner_count,
                                nbr_self_0_dev=nbr_self_0_dev,
                                nbr_minus_dev=nm_safe_dev,
                                has_minus_dev=nm_has_dev,
                                nbr_plus_dev=np_safe_dev,
                                has_plus_dev=np_has_dev,
                            )
                        )
                    slabs = tuple(slab_list)
            elif (
                lp_plan.nbr_minus_dev is None
                and lp_plan.csr_starts_host is not None
                and lp_plan.pair_sbox_host is not None
                and lp_plan.pair_shift_ids_host is not None
            ):
                starts_h = lp_plan.csr_starts_host
                sbox_h = lp_plan.pair_sbox_host
                sids_h = lp_plan.pair_shift_ids_host
                # Total box-PW tensors that fit inside max_workspace_bytes.
                # Peak live tensors for a CSR chunk with n_src unique sources and
                # n_tgt targets is max(2 * n_src, n_src + n_tgt, 2 * n_tgt).
                tensor_budget = max(
                    1, self.max_workspace_bytes // max(1, bytes_per_box)
                )
                chunk_ranges: list[tuple[int, int]] = []
                t0 = 0
                while t0 < lp_plan.n_active:
                    src_set: set[int] = set()
                    t1 = t0
                    while t1 < lp_plan.n_active:
                        row_srcs = sbox_h[int(starts_h[t1]) : int(starts_h[t1 + 1])]
                        cand_n_src = len(src_set)
                        for s_id in row_srcs.tolist():
                            if s_id not in src_set:
                                cand_n_src += 1
                        cand_n_tgt = (t1 - t0) + 1
                        peak_tensors = max(
                            2 * cand_n_src,
                            cand_n_src + cand_n_tgt,
                            2 * cand_n_tgt,
                        )
                        if t1 > t0 and peak_tensors > tensor_budget:
                            break
                        src_set.update(row_srcs.tolist())
                        t1 += 1
                    chunk_ranges.append((t0, t1))
                    t0 = t1

                if len(chunk_ranges) > 1:
                    chunk_list: list[_PWCSRChunkPlan] = []
                    for t0, t1 in chunk_ranges:
                        p0 = int(starts_h[t0])
                        p1 = int(starts_h[t1])
                        local_starts = (starts_h[t0 : t1 + 1] - p0).astype(np.int32)
                        sub_sbox = sbox_h[p0:p1]
                        sub_sids = sids_h[p0:p1]
                        if sub_sbox.size > 0:
                            u_src, inv = np.unique(sub_sbox, return_inverse=True)
                            src_slots = active_slots[u_src]
                            local_sbox = inv.astype(np.int32)
                        else:
                            src_slots = np.zeros(1, dtype=np.int32)
                            local_sbox = np.empty(0, dtype=np.int32)
                            sub_sids = np.empty((0, self.dim), dtype=np.int32)
                        chunk_list.append(
                            _PWCSRChunkPlan(
                                src_proxy_slots_dev=cla.to_device(
                                    queue, np.ascontiguousarray(src_slots, dtype=np.int32)
                                ),
                                tgt_proxy_slots_dev=cla.to_device(
                                    queue,
                                    np.ascontiguousarray(active_slots[t0:t1], dtype=np.int32),
                                ),
                                csr_starts_dev=cla.to_device(
                                    queue, np.ascontiguousarray(local_starts, dtype=np.int32)
                                ),
                                pair_sbox_dev=cla.to_device(
                                    queue, np.ascontiguousarray(local_sbox, dtype=np.int32)
                                ),
                                pair_sids_1d_dev=_upload_pair_sids_1d(
                                    queue, sub_sids, self.dim
                                ),
                            )
                        )
                    csr_chunks = tuple(chunk_list)

        return replace(
            lp_plan,
            active_boxes_dev=active_slots_dev,
            slabs=slabs,
            csr_chunks=csr_chunks,
        )

    def _eval_local_direct(
        self,
        charges_tree_host: np.ndarray,
    ) -> np.ndarray:
        """Evaluate List 1 local residual :math:`G_{\\mathrm{local}}` directly on host."""
        out_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        out = np.zeros((self.n_out, self.n_pts), dtype=out_dtype)

        pts = self.tree_sources_host  # (dim, n_pts)
        leaf_levels = self.box_levels_host[self.leaf_boxes_host]
        gidx = self.leaf_gather_idx_host  # (n_leaves, n_q)

        for lt, ls in self.list1_leaf_pairs:
            t_ids = gidx[lt]
            s_ids = gidx[ls]
            lev_max = max(int(leaf_levels[lt]), int(leaf_levels[ls]))
            sigma = self.sigma_levels[lev_max]

            xt = pts[:, t_ids]  # (dim, n_q)
            xs = pts[:, s_ids]  # (dim, n_q)
            r_vec = xt[:, :, None] - xs[:, None, :]  # (dim, n_q, n_q)

            if lt == ls and self.exclude_self:
                # Avoid division by zero on diagonal before replacing with -W_sigma(0)
                diag = np.arange(self.n_q)
                r_eval = r_vec.copy()
                r_eval[0, diag, diag] = 1.0
                k_raw = self.kernel.eval_local_residual(
                    r_eval.reshape(self.dim, -1), sigma
                )
                k_mat = _normalize_kernel_eval(
                    k_raw, self.n_out, self.n_in, (self.n_q * self.n_q,)
                ).reshape(self.n_out, self.n_in, self.n_q, self.n_q).astype(
                    out_dtype, copy=True
                )
                w0 = self.w_smooth_at_zero[lev_max].astype(out_dtype, copy=False)
                k_mat[:, :, diag, diag] = -w0[:, :, None]
            else:
                k_raw = self.kernel.eval_local_residual(
                    r_vec.reshape(self.dim, -1), sigma
                )
                k_mat = _normalize_kernel_eval(
                    k_raw, self.n_out, self.n_in, (self.n_q * self.n_q,)
                ).reshape(self.n_out, self.n_in, self.n_q, self.n_q).astype(
                    out_dtype, copy=False
                )

            qs = charges_tree_host[:, s_ids]  # (n_in, n_q)
            # out[:, t_ids] += sum_{ci, j} k_mat[co, ci, i, j] * qs[ci, j]
            out[:, t_ids] += np.einsum("oijm,im->oj", k_mat, qs)

        return out

    def evaluate(
        self,
        charges: cla.Array | np.ndarray,
        *,
        q_weights: cla.Array | np.ndarray | None = None,
        in_tree_order: bool = False,
        include_local: bool = True,
        transform: str | None = None,
        return_device: bool = False,
        return_work_dtype: bool | None = None,
        trace_precision: bool | None = None,
        _stage_snapshots: dict[str, np.ndarray] | None = None,
    ) -> cla.Array | np.ndarray:
        """Evaluate the DMK potential for input *charges*.

        :arg charges: charge (or density, if *q_weights* is provided) array of
            shape ``(n_pts,)`` for scalar kernels or ``(n_in, n_pts)``.
        :arg q_weights: optional shape ``(n_pts,)`` quadrature weights
            multiplied into *charges* on device.  When ``volume_projection=True``
            and *q_weights* is omitted, the canonical leaf Gauss-Legendre
            weights are applied automatically; if provided, *q_weights* should
            match the canonical leaf Gauss-Legendre weights for standard
            volume integrals.
        :arg in_tree_order: if True, *charges* (and *q_weights*) are already in
            ``tree`` particle order and the output is returned in tree order;
            otherwise user order (``tree.user_source_ids`` /
            ``tree.sorted_target_ids``) is used.
        :arg include_local: if True (default), add the List 1 local residual
            :math:`G_{\\mathrm{local}}`; set to False to return only the smooth
            multilevel contribution :math:`W_\\sigma`.
        :arg transform: override default Loopy transform (``'auto'``, ``'cpu'``,
            or ``'gpu'``).
        :arg return_device: if True, return a :class:`pyopencl.array.Array`;
            otherwise return a host :class:`numpy.ndarray`.
        :arg return_work_dtype: override the solver's ``return_work_dtype``
            setting for this call.  When True, returns the solver's working
            dtype (``float32`` in ``fp32``/``fp16`` modes); when False,
            preserves the caller's input floating-point precision.
        :arg trace_precision: override ``trace_precision`` for this call.
            When True, populates :attr:`last_precision_trace` with
            stage-by-stage relative L2 errors against an FP64 reference pass.
        :returns: potential of shape ``(n_pts,)`` when ``n_out == 1`` and input
            was 1D, or ``(n_out, n_pts)``.
        """
        tf = self.transform if transform is None else transform
        queue = self.queue
        eff_return_work = (
            self.return_work_dtype
            if return_work_dtype is None
            else bool(return_work_dtype)
        )
        active_trace = (
            (self.trace_precision if trace_precision is None else bool(trace_precision))
            and _stage_snapshots is None
        )
        snaps: dict[str, np.ndarray] | None = (
            _stage_snapshots
            if _stage_snapshots is not None
            else ({} if active_trace else None)
        )

        # Normalize input shape to (n_in, n_pts)
        is_1d_input = False
        if isinstance(charges, cla.Array):
            in_dtype_orig = np.dtype(charges.dtype)
            q_in_host = None
            q_arr_in = charges
            if q_arr_in.ndim == 1:
                if self.n_in != 1:
                    raise ValueError(
                        f"1D charges require n_in=1, got n_in={self.n_in}"
                    )
                is_1d_input = True
                q_arr_in = q_arr_in.reshape(1, self.n_pts)
        else:
            q_np = np.asarray(charges)
            in_dtype_orig = np.dtype(q_np.dtype)
            if q_np.ndim == 1:
                if self.n_in != 1:
                    raise ValueError(
                        f"1D charges require n_in=1, got n_in={self.n_in}"
                    )
                is_1d_input = True
                q_np = q_np.reshape(1, self.n_pts)
            q_in_host = q_np
            q_arr_in = None

        in_is_narrow = in_dtype_orig in (
            np.dtype(np.float16),
            np.dtype(np.float32),
            np.dtype(np.complex64),
        )
        if self.precision_mode == "fp64" or eff_return_work:
            out_ret_dtype = self.proxy_dtype
        elif in_is_narrow:
            out_ret_dtype = (
                np.dtype(np.complex64) if self.is_complex else np.dtype(np.float32)
            )
        else:
            out_ret_dtype = (
                np.dtype(np.complex128) if self.is_complex else np.dtype(np.float64)
            )

        alloc = self._mem_pool
        target_in_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        local_in_dtype = (
            np.dtype(np.complex128 if self.is_complex else np.float64)
            if self.precision_mode == "mixed"
            else target_in_dtype
        )
        charges_local_tree_dev: cla.Array | None = None
        if q_arr_in is not None:
            if q_arr_in.shape != (self.n_in, self.n_pts):
                raise ValueError(
                    f"charges shape {q_arr_in.shape} != {(self.n_in, self.n_pts)}"
                )
            if in_tree_order:
                arr_c = ensure_contiguous_device(queue, q_arr_in)
                if self.precision_mode == "mixed":
                    charges_local_tree_dev = (
                        arr_c
                        if np.dtype(arr_c.dtype) == local_in_dtype
                        else arr_c.with_queue(queue).astype(
                            local_in_dtype, queue=queue
                        )
                    )
                if np.dtype(arr_c.dtype) == target_in_dtype:
                    charges_tree_dev = arr_c
                else:
                    charges_tree_dev = arr_c.with_queue(queue).astype(
                        target_in_dtype, queue=queue
                    )
            elif self.n_pts < (1 << 31):
                if self.precision_mode == "mixed":
                    charges_local_tree_dev, _ = self._permute_channels_device(
                        q_arr_in,
                        self._get_user_source_ids_dev(),
                        out_dtype=local_in_dtype,
                        transform=tf,
                        allocator=alloc,
                    )
                    charges_tree_dev = charges_local_tree_dev.with_queue(
                        queue
                    ).astype(target_in_dtype, queue=queue)
                else:
                    charges_tree_dev, _ = self._permute_channels_device(
                        q_arr_in,
                        self._get_user_source_ids_dev(),
                        out_dtype=target_in_dtype,
                        transform=tf,
                        allocator=alloc,
                    )
            else:
                q_np = q_arr_in.get(queue=queue)[:, self.user_source_ids_host]
                if self.precision_mode == "mixed":
                    charges_local_tree_dev = cla.to_device(
                        queue, np.ascontiguousarray(q_np, dtype=local_in_dtype)
                    )
                charges_tree_dev = cla.to_device(
                    queue, np.ascontiguousarray(q_np, dtype=target_in_dtype)
                )
        else:
            assert q_in_host is not None
            if q_in_host.shape != (self.n_in, self.n_pts):
                raise ValueError(
                    f"charges shape {q_in_host.shape} != {(self.n_in, self.n_pts)}"
                )
            q_np = (
                q_in_host
                if in_tree_order
                else q_in_host[:, self.user_source_ids_host]
            )
            if self.precision_mode == "mixed":
                charges_local_tree_dev = cla.to_device(
                    queue, np.ascontiguousarray(q_np, dtype=local_in_dtype)
                )
            charges_tree_dev = cla.to_device(
                queue, np.ascontiguousarray(q_np, dtype=target_in_dtype)
            )

        weights_tree_dev: cla.Array | None = None
        weights_local_tree_dev: cla.Array | None = None
        if q_weights is not None:
            if isinstance(q_weights, cla.Array):
                if q_weights.size != self.n_pts:
                    raise ValueError(f"q_weights size {q_weights.size} != {self.n_pts}")
                if in_tree_order:
                    w_arr = ensure_contiguous_device(queue, q_weights)
                    if self.precision_mode == "mixed":
                        w_loc = (
                            w_arr
                            if np.dtype(w_arr.dtype) == np.dtype(np.float64)
                            else w_arr.with_queue(queue).astype(
                                np.float64, queue=queue
                            )
                        )
                        weights_local_tree_dev = (
                            w_loc
                            if w_loc.shape == (self.n_pts,)
                            else w_loc.reshape(self.n_pts)
                        )
                    if np.dtype(w_arr.dtype) != self.real_dtype:
                        w_arr = w_arr.with_queue(queue).astype(
                            self.real_dtype, queue=queue
                        )
                    weights_tree_dev = (
                        w_arr
                        if w_arr.shape == (self.n_pts,)
                        else w_arr.reshape(self.n_pts)
                    )
                elif self.n_pts < (1 << 31):
                    w_c = ensure_contiguous_device(queue, q_weights)
                    if self.precision_mode == "mixed":
                        w_loc_p, _ = self._permute_channels_device(
                            w_c.reshape(1, self.n_pts),
                            self._get_user_source_ids_dev(),
                            out_dtype=np.dtype(np.float64),
                            transform=tf,
                            allocator=alloc,
                        )
                        weights_local_tree_dev = w_loc_p.reshape(self.n_pts)
                        weights_tree_dev = weights_local_tree_dev.with_queue(
                            queue
                        ).astype(self.real_dtype, queue=queue)
                    else:
                        w_perm, _ = self._permute_channels_device(
                            w_c.reshape(1, self.n_pts),
                            self._get_user_source_ids_dev(),
                            out_dtype=self.real_dtype,
                            transform=tf,
                            allocator=alloc,
                        )
                        weights_tree_dev = w_perm.reshape(self.n_pts)
                else:
                    w_np = q_weights.get(queue=queue).ravel()[self.user_source_ids_host]
                    if self.precision_mode == "mixed":
                        weights_local_tree_dev = cla.to_device(
                            queue, np.ascontiguousarray(w_np, dtype=np.float64)
                        )
                    weights_tree_dev = cla.to_device(
                        queue, np.ascontiguousarray(w_np, dtype=self.real_dtype)
                    )
            else:
                w_np = to_host(queue, q_weights).ravel()
                if w_np.size != self.n_pts:
                    raise ValueError(f"q_weights size {w_np.size} != {self.n_pts}")
                if not in_tree_order:
                    w_np = w_np[self.user_source_ids_host]
                if self.precision_mode == "mixed":
                    weights_local_tree_dev = cla.to_device(
                        queue, np.ascontiguousarray(w_np, dtype=np.float64)
                    )
                weights_tree_dev = cla.to_device(
                    queue, np.ascontiguousarray(w_np, dtype=self.real_dtype)
                )
        elif self.volume_projection:
            weights_tree_dev = self._default_gl_weights_tree_dev

        q_shape = (self.q_order,) * self.dim

        # Peak per-leaf workspace across Stages 1 & 6: two concurrent tensors
        # along tensor_contract_nd sweeps between q_order^d and n_proxy^d.
        n_max_side = max(self.q_order, self.n_proxy)
        bytes_per_leaf_work = (
            2
            * max(self.n_in, self.n_out)
            * (n_max_side**self.dim)
            * self.proxy_dtype.itemsize
        )
        leaf_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_leaf_work))

        # ------------------------------------------------------------------
        # Stage 1: Stored leaf P2Proxy + fused streamed Leaf2Parent
        # ------------------------------------------------------------------
        proxy_q_shards = self._proxy_q_shards
        q_zero_evts: list[cl.Event] = []
        for shard in proxy_q_shards:
            shard.fill(0, queue=queue)
            q_zero_evts.extend(getattr(shard, "events", ()))
        if self._proxy_q_scales is not None:
            for sc_shard in self._proxy_q_scales:
                sc_shard.fill(np.float32(0.0), queue=queue)
                q_zero_evts.extend(getattr(sc_shard, "events", ()))
        evt = cl.enqueue_marker(queue, wait_for=q_zero_evts or None)

        # In ``precision='fp16'`` mode, per-box rescale leaf density into
        # 2-byte IEEE-754 binary16 ``uint16`` storage + per-box ``float32``
        # scales so arbitrary amplitudes (e.g., 1e5 or 1e-5) never overflow
        # or underflow FP16, and unpack chunks to FP32 on the fly.
        leaf_f16_bits_dev: cla.Array | None = None
        leaf_f16_scales_dev: cla.Array | None = None
        if self._use_fp16_storage and self.n_leaves > 0:
            raw_leaf_flat, evt = gather_leaf_particles(
                queue,
                charges_tree_dev,
                self.leaf_gather_idx_dev,
                weights_dev=None,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
            leaf_bits_2d, leaf_sc_1d, evt = per_box_rescale_device(
                queue,
                raw_leaf_flat.reshape(self.n_leaves * self.n_in, self.n_q),
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
            del raw_leaf_flat
            leaf_f16_bits_dev = leaf_bits_2d.reshape(
                self.n_leaves, self.n_in, self.n_q
            )
            leaf_f16_scales_dev = leaf_sc_1d.reshape(self.n_leaves, self.n_in)

        def _unpack_fp16_leaf_chunk(
            bits_src: cla.Array,
            scales_src: cla.Array,
            pos_slice: cla.Array,
            gidx_slice: cla.Array,
            wait_evt: cl.Event,
        ) -> tuple[cla.Array, cl.Event]:
            """Gather and unpack a leaf chunk from per-box FP16 storage to FP32."""
            f_out, ev_u = gather_unpack_fp16_boxes(
                queue,
                bits_src,
                scales_src,
                pos_slice,
                accumulate=False,
                transform=tf,
                wait_for=[wait_evt],
                allocator=alloc,
            )
            if weights_tree_dev is not None:
                w_sub, ev_w = gather_leaf_particles(
                    queue,
                    weights_tree_dev.reshape(1, self.n_pts),
                    gidx_slice,
                    weights_dev=None,
                    transform=tf,
                    wait_for=[ev_u],
                    allocator=alloc,
                )
                f_out.add_event(ev_u)
                w_sub.add_event(ev_w)
                if self.n_in == 1:
                    f_out *= w_sub
                else:
                    w_q = w_sub[:, 0, :]
                    for ch_i in range(self.n_in):
                        f_out[:, ch_i, :] *= w_q
                ev_u = cl.enqueue_marker(
                    queue, wait_for=[ev_w, *getattr(f_out, "events", ())]
                )
                del w_sub
            return f_out, ev_u

        if (
            self._stored_leaf_gather_idx_dev is not None
            and self._stored_leaf_proxy_slots_dev is not None
        ):
            n_st = self._n_stored_leaves
            for c0 in range(0, n_st, leaf_chunk):
                c1 = min(n_st, c0 + leaf_chunk)
                if (
                    leaf_f16_bits_dev is not None
                    and leaf_f16_scales_dev is not None
                    and self._stored_leaf_pos_dev is not None
                ):
                    leaf_q_flat, evt = _unpack_fp16_leaf_chunk(
                        leaf_f16_bits_dev,
                        leaf_f16_scales_dev,
                        self._stored_leaf_pos_dev[c0:c1],
                        self._stored_leaf_gather_idx_dev[c0:c1],
                        evt,
                    )
                else:
                    leaf_q_flat, evt = gather_leaf_particles(
                        queue,
                        charges_tree_dev,
                        self._stored_leaf_gather_idx_dev[c0:c1],
                        weights_dev=weights_tree_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                leaf_q_nd = leaf_q_flat.reshape(c1 - c0, self.n_in, *q_shape)
                leaf_proxy_q, evt = tensor_contract_nd(
                    queue,
                    leaf_q_nd,
                    self.p2proxy_mats_dev,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del leaf_q_flat, leaf_q_nd
                evt = self._scatter_proxy(
                    leaf_proxy_q,
                    self._stored_leaf_proxy_slots_dev[c0:c1],
                    proxy_q_shards,
                    accumulate=True,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del leaf_proxy_q

        did_chunk_work = False
        if self._streamed_shared_parent_slots_dev is not None:
            shared_pa = self._streamed_shared_parent_slots_dev
            n_sl = int(shared_pa.size)
            if n_sl > leaf_chunk:
                did_chunk_work = True
            active_slots = [
                (slot, gidx_dev, leaf_pos_dev)
                for slot, (gidx_dev, leaf_pos_dev) in enumerate(
                    zip(
                        self._streamed_slot_gather_idx_dev,
                        self._streamed_slot_leaf_pos_dev,
                        strict=True,
                    )
                )
                if gidx_dev is not None
            ]
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                coarsened_accum: cla.Array | None = None
                for slot, gidx_dev, leaf_pos_dev in active_slots:
                    if (
                        leaf_f16_bits_dev is not None
                        and leaf_f16_scales_dev is not None
                        and leaf_pos_dev is not None
                    ):
                        leaf_q_flat, evt = _unpack_fp16_leaf_chunk(
                            leaf_f16_bits_dev,
                            leaf_f16_scales_dev,
                            leaf_pos_dev[c0:c1],
                            gidx_dev[c0:c1],
                            evt,
                        )
                    else:
                        leaf_q_flat, evt = gather_leaf_particles(
                            queue,
                            charges_tree_dev,
                            gidx_dev[c0:c1],
                            weights_dev=weights_tree_dev,
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                    leaf_q_nd = leaf_q_flat.reshape(c1 - c0, self.n_in, *q_shape)
                    coarsened_accum, evt = tensor_contract_nd(
                        queue,
                        leaf_q_nd,
                        self.leaf2parent_mats_dev[slot],
                        out_dev=coarsened_accum,
                        accumulate=(coarsened_accum is not None),
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del leaf_q_flat, leaf_q_nd
                assert coarsened_accum is not None
                evt = self._scatter_proxy(
                    coarsened_accum,
                    shared_pa[c0:c1],
                    proxy_q_shards,
                    accumulate=True,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del coarsened_accum
        else:
            for slot, (gidx_dev, pa_slots_dev, leaf_pos_dev) in enumerate(
                zip(
                    self._streamed_slot_gather_idx_dev,
                    self._streamed_slot_parent_slots_dev,
                    self._streamed_slot_leaf_pos_dev,
                    strict=True,
                )
            ):
                if gidx_dev is None or pa_slots_dev is None:
                    continue
                n_sl = int(pa_slots_dev.size)
                if n_sl > leaf_chunk:
                    did_chunk_work = True
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    if (
                        leaf_f16_bits_dev is not None
                        and leaf_f16_scales_dev is not None
                        and leaf_pos_dev is not None
                    ):
                        leaf_q_flat, evt = _unpack_fp16_leaf_chunk(
                            leaf_f16_bits_dev,
                            leaf_f16_scales_dev,
                            leaf_pos_dev[c0:c1],
                            gidx_dev[c0:c1],
                            evt,
                        )
                    else:
                        leaf_q_flat, evt = gather_leaf_particles(
                            queue,
                            charges_tree_dev,
                            gidx_dev[c0:c1],
                            weights_dev=weights_tree_dev,
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                    leaf_q_nd = leaf_q_flat.reshape(c1 - c0, self.n_in, *q_shape)
                    coarsened_q, evt = tensor_contract_nd(
                        queue,
                        leaf_q_nd,
                        self.leaf2parent_mats_dev[slot],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del leaf_q_flat, leaf_q_nd
                    evt = self._scatter_proxy(
                        coarsened_q,
                        pa_slots_dev[c0:c1],
                        proxy_q_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del coarsened_q
        if did_chunk_work and alloc.held_blocks >= 24:
            evt.wait()
            alloc.free_held()

        # ------------------------------------------------------------------
        # Stage 2: Upward pass Proxy2Parent on stored proxy boxes
        # ------------------------------------------------------------------
        for oct_map in reversed(self.octant_levels):
            if oct_map.shared_parents_dev is not None:
                coarsened_accum_up: cla.Array | None = None
                for slot, ch_dev in enumerate(oct_map.slot_children_dev):
                    if ch_dev is None:
                        continue
                    child_q, evt = self._gather_proxy(
                        proxy_q_shards,
                        ch_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    coarsened_accum_up, evt = tensor_contract_nd(
                        queue,
                        child_q,
                        self.proxy2parent_mats_dev[slot],
                        out_dev=coarsened_accum_up,
                        accumulate=(coarsened_accum_up is not None),
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del child_q
                if coarsened_accum_up is not None:
                    evt = self._scatter_proxy(
                        coarsened_accum_up,
                        oct_map.shared_parents_dev,
                        proxy_q_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del coarsened_accum_up
            else:
                for slot, (ch_dev, pa_dev) in enumerate(
                    zip(
                        oct_map.slot_children_dev,
                        oct_map.slot_parents_dev,
                        strict=True,
                    )
                ):
                    if ch_dev is None or pa_dev is None:
                        continue
                    child_q, evt = self._gather_proxy(
                        proxy_q_shards,
                        ch_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    coarsened_q, evt = tensor_contract_nd(
                        queue,
                        child_q,
                        self.proxy2parent_mats_dev[slot],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    evt = self._scatter_proxy(
                        coarsened_q,
                        pa_dev,
                        proxy_q_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )

        if snaps is not None:
            snaps["proxy_q_upward"] = self._dump_proxy_shards_host(
                proxy_q_shards, transform=tf, wait_for=[evt]
            )

        # ------------------------------------------------------------------
        # Stage 3: Root level smooth pass G_root at level 0
        # ------------------------------------------------------------------
        proxy_u_shards = self._proxy_u_shards
        u_zero_evts: list[cl.Event] = [evt]
        for shard in proxy_u_shards:
            shard.fill(0, queue=queue)
            u_zero_evts.extend(getattr(shard, "events", ()))
        if self._proxy_u_scales is not None:
            for sc_shard in self._proxy_u_scales:
                sc_shard.fill(np.float32(0.0), queue=queue)
                u_zero_evts.extend(getattr(sc_shard, "events", ()))
        evt = cl.enqueue_marker(queue, wait_for=u_zero_evts)
        rp = self.root_pw_plan
        if self._use_fp16_storage:
            root_proxy_q, evt = self._gather_proxy(
                proxy_q_shards,
                self._root_slot_dev,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
        else:
            root_proxy_q = proxy_q_shards[0][0:1]
        root_pw_src, evt = tensor_contract_nd(
            queue,
            root_proxy_q,
            rp.proxy2pw_mats_dev,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        if self._use_fp16_storage:
            del root_proxy_q
        root_pw_loc, evt = pw_colleague_translate(
            queue,
            root_pw_src,
            rp.symbol_dev,
            rp.shifts_1d_dev,
            rp.csr_starts_dev,
            rp.pair_sbox_dev,
            rp.pair_sids_1d_dev,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        if self._use_fp16_storage:
            root_proxy_u, evt = tensor_contract_nd(
                queue,
                root_pw_loc,
                rp.pw2proxy_mats_dev,
                out_dtype=self.proxy_dtype,
                accumulate=False,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
            evt = self._scatter_proxy(
                root_proxy_u,
                self._root_slot_dev,
                proxy_u_shards,
                accumulate=True,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
            del root_proxy_u
        else:
            _, evt = tensor_contract_nd(
                queue,
                root_pw_loc,
                rp.pw2proxy_mats_dev,
                out_dev=proxy_u_shards[0][0:1],
                out_dtype=self.proxy_dtype,
                accumulate=True,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )

        # ------------------------------------------------------------------
        # Stage 4: Multilevel difference pass D_ell (levels 0 .. max_level-1)
        # ------------------------------------------------------------------
        heavy_workspace = False
        for lp_plan in self.diff_pw_plans:
            if lp_plan.n_active == 0 or lp_plan.n_pairs == 0:
                continue
            if (
                lp_plan.slabs is not None
                and lp_plan.shifts_minus_dev is not None
                and lp_plan.shifts_plus_dev is not None
            ):
                did_chunk_work = True
                heavy_workspace = True
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
                n_slabs = len(lp_plan.slabs)
                prev_halo_n: int | None = None
                for slab in lp_plan.slabs:
                    cur_halo_n = int(slab.halo_proxy_slots_dev.size)
                    if (
                        n_slabs > 1
                        and prev_halo_n is not None
                        and cur_halo_n != prev_halo_n
                        and alloc.held_blocks > 0
                    ):
                        evt.wait()
                        alloc.free_held()
                    prev_halo_n = cur_halo_n
                    src_proxy, evt = self._gather_proxy(
                        proxy_q_shards,
                        slab.halo_proxy_slots_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    src_pw, evt = tensor_contract_nd(
                        queue,
                        src_proxy,
                        lp_plan.proxy2pw_mats_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del src_proxy
                    loc_pw, evt = pw_directional_colleague_translate(
                        queue,
                        src_pw,
                        lp_plan.symbol_dev,
                        lp_plan.shifts_minus_dev,
                        lp_plan.shifts_plus_dev,
                        slab.nbr_minus_dev,
                        slab.nbr_plus_dev,
                        has_minus_dev=slab.has_minus_dev,
                        has_plus_dev=slab.has_plus_dev,
                        inner_slice=(slab.inner_offset, slab.inner_count),
                        nbr_self_0_dev=slab.nbr_self_0_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del src_pw
                    loc_proxy, evt = tensor_contract_nd(
                        queue,
                        loc_pw,
                        lp_plan.pw2proxy_mats_dev,
                        out_dtype=self.proxy_dtype,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del loc_pw
                    evt = self._scatter_proxy(
                        loc_proxy,
                        slab.tgt_proxy_slots_dev,
                        proxy_u_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del loc_proxy
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
            elif lp_plan.csr_chunks is not None:
                did_chunk_work = True
                heavy_workspace = True
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
                prev_csr_shape: tuple[int, int] | None = None
                for ch_plan in lp_plan.csr_chunks:
                    cur_csr_shape = (
                        int(ch_plan.src_proxy_slots_dev.size),
                        int(ch_plan.tgt_proxy_slots_dev.size),
                    )
                    if (
                        prev_csr_shape is not None
                        and cur_csr_shape != prev_csr_shape
                        and alloc.held_blocks > 0
                    ):
                        evt.wait()
                        alloc.free_held()
                    prev_csr_shape = cur_csr_shape
                    src_proxy, evt = self._gather_proxy(
                        proxy_q_shards,
                        ch_plan.src_proxy_slots_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    src_pw, evt = tensor_contract_nd(
                        queue,
                        src_proxy,
                        lp_plan.proxy2pw_mats_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del src_proxy
                    loc_pw, evt = pw_colleague_translate(
                        queue,
                        src_pw,
                        lp_plan.symbol_dev,
                        lp_plan.shifts_1d_dev,
                        ch_plan.csr_starts_dev,
                        ch_plan.pair_sbox_dev,
                        ch_plan.pair_sids_1d_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del src_pw
                    loc_proxy, evt = tensor_contract_nd(
                        queue,
                        loc_pw,
                        lp_plan.pw2proxy_mats_dev,
                        out_dtype=self.proxy_dtype,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del loc_pw
                    evt = self._scatter_proxy(
                        loc_proxy,
                        ch_plan.tgt_proxy_slots_dev,
                        proxy_u_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del loc_proxy
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
            else:
                src_proxy, evt = self._gather_proxy(
                    proxy_q_shards,
                    lp_plan.active_boxes_dev,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                src_pw, evt = tensor_contract_nd(
                    queue,
                    src_proxy,
                    lp_plan.proxy2pw_mats_dev,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del src_proxy
                if (
                    lp_plan.nbr_minus_dev is not None
                    and lp_plan.has_minus_dev is not None
                    and lp_plan.nbr_plus_dev is not None
                    and lp_plan.has_plus_dev is not None
                    and lp_plan.shifts_minus_dev is not None
                    and lp_plan.shifts_plus_dev is not None
                ):
                    loc_pw, evt = pw_directional_colleague_translate(
                        queue,
                        src_pw,
                        lp_plan.symbol_dev,
                        lp_plan.shifts_minus_dev,
                        lp_plan.shifts_plus_dev,
                        lp_plan.nbr_minus_dev,
                        lp_plan.nbr_plus_dev,
                        has_minus_dev=lp_plan.has_minus_dev,
                        has_plus_dev=lp_plan.has_plus_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                else:
                    loc_pw, evt = pw_colleague_translate(
                        queue,
                        src_pw,
                        lp_plan.symbol_dev,
                        lp_plan.shifts_1d_dev,
                        lp_plan.csr_starts_dev,
                        lp_plan.pair_sbox_dev,
                        lp_plan.pair_sids_1d_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                del src_pw
                loc_proxy, evt = tensor_contract_nd(
                    queue,
                    loc_pw,
                    lp_plan.pw2proxy_mats_dev,
                    out_dtype=self.proxy_dtype,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del loc_pw
                evt = self._scatter_proxy(
                    loc_proxy,
                    lp_plan.active_boxes_dev,
                    proxy_u_shards,
                    accumulate=True,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del loc_proxy

        if snaps is not None:
            snaps["proxy_u_pw"] = self._dump_proxy_shards_host(
                proxy_u_shards, transform=tf, wait_for=[evt]
            )

        # ------------------------------------------------------------------
        # Stage 5: Downward pass Parent2Child on stored proxy boxes
        # ------------------------------------------------------------------
        for oct_map in self.octant_levels:
            if oct_map.shared_parents_dev is not None:
                parent_u_shared, evt = self._gather_proxy(
                    proxy_u_shards,
                    oct_map.shared_parents_dev,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                for slot, ch_dev in enumerate(oct_map.slot_children_dev):
                    if ch_dev is None:
                        continue
                    child_u, evt = tensor_contract_nd(
                        queue,
                        parent_u_shared,
                        self.parent2child_mats_dev[slot],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    evt = self._scatter_proxy(
                        child_u,
                        ch_dev,
                        proxy_u_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del child_u
                del parent_u_shared
            else:
                for slot, (ch_dev, pa_dev) in enumerate(
                    zip(
                        oct_map.slot_children_dev,
                        oct_map.slot_parents_dev,
                        strict=True,
                    )
                ):
                    if ch_dev is None or pa_dev is None:
                        continue
                    parent_u, evt = self._gather_proxy(
                        proxy_u_shards,
                        pa_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    child_u, evt = tensor_contract_nd(
                        queue,
                        parent_u,
                        self.parent2child_mats_dev[slot],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    evt = self._scatter_proxy(
                        child_u,
                        ch_dev,
                        proxy_u_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )

        # ------------------------------------------------------------------
        # Stage 6: Stored leaf Proxy2P + fused streamed Parent2Leaf
        # ------------------------------------------------------------------
        out_pot_tree_dev = cla.zeros(
            queue, (self.n_out, self.n_pts), dtype=self.proxy_dtype
        )
        evt = cl.enqueue_marker(
            queue, wait_for=[evt, *getattr(out_pot_tree_dev, "events", ())]
        )

        if (
            self._stored_leaf_gather_idx_dev is not None
            and self._stored_leaf_proxy_slots_dev is not None
        ):
            n_st = self._n_stored_leaves
            for c0 in range(0, n_st, leaf_chunk):
                c1 = min(n_st, c0 + leaf_chunk)
                leaf_proxy_u, evt = self._gather_proxy(
                    proxy_u_shards,
                    self._stored_leaf_proxy_slots_dev[c0:c1],
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                leaf_u_nd, evt = tensor_contract_nd(
                    queue,
                    leaf_proxy_u,
                    self.proxy2p_mats_dev,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del leaf_proxy_u
                _, evt = scatter_add_leaf_particles(
                    queue,
                    leaf_u_nd.reshape(c1 - c0, self.n_out, self.n_q),
                    self._stored_leaf_gather_idx_dev[c0:c1],
                    out_pot_tree_dev,
                    accumulate=False,
                    transform=tf,
                    wait_for=[evt],
                )
                del leaf_u_nd

        if self._streamed_shared_parent_slots_dev is not None:
            shared_pa = self._streamed_shared_parent_slots_dev
            n_sl = int(shared_pa.size)
            active_slots_dn = [
                (slot, gidx_dev)
                for slot, gidx_dev in enumerate(self._streamed_slot_gather_idx_dev)
                if gidx_dev is not None
            ]
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                parent_u_shared, evt = self._gather_proxy(
                    proxy_u_shards,
                    shared_pa[c0:c1],
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                for slot, gidx_dev in active_slots_dn:
                    leaf_u_nd, evt = tensor_contract_nd(
                        queue,
                        parent_u_shared,
                        self.parent2leaf_mats_dev[slot],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    _, evt = scatter_add_leaf_particles(
                        queue,
                        leaf_u_nd.reshape(c1 - c0, self.n_out, self.n_q),
                        gidx_dev[c0:c1],
                        out_pot_tree_dev,
                        accumulate=False,
                        transform=tf,
                        wait_for=[evt],
                    )
                    del leaf_u_nd
                del parent_u_shared
        else:
            for slot, (gidx_dev, pa_slots_dev) in enumerate(
                zip(
                    self._streamed_slot_gather_idx_dev,
                    self._streamed_slot_parent_slots_dev,
                    strict=True,
                )
            ):
                if gidx_dev is None or pa_slots_dev is None:
                    continue
                n_sl = int(pa_slots_dev.size)
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    parent_u, evt = self._gather_proxy(
                        proxy_u_shards,
                        pa_slots_dev[c0:c1],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    leaf_u_nd, evt = tensor_contract_nd(
                        queue,
                        parent_u,
                        self.parent2leaf_mats_dev[slot],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del parent_u
                    _, evt = scatter_add_leaf_particles(
                        queue,
                        leaf_u_nd.reshape(c1 - c0, self.n_out, self.n_q),
                        gidx_dev[c0:c1],
                        out_pot_tree_dev,
                        accumulate=False,
                        transform=tf,
                        wait_for=[evt],
                    )
                    del leaf_u_nd

        if snaps is not None:
            evt.wait()
            snaps["smooth_potential"] = out_pot_tree_dev.get(queue=queue)

        # In ``precision='mixed'`` mode, promote the FP32 smooth multilevel
        # potential to FP64/Complex128 before adding the FP64 local residual.
        if (
            self.precision_mode == "mixed"
            and np.dtype(out_pot_tree_dev.dtype) != self.output_accum_dtype
        ):
            evt.wait()
            out_pot_tree_dev = out_pot_tree_dev.with_queue(queue).astype(
                self.output_accum_dtype, queue=queue
            )
            evt = cl.enqueue_marker(
                queue, wait_for=getattr(out_pot_tree_dev, "events", None) or None
            )

        # ------------------------------------------------------------------
        # Stage 7: Leaf local residual G_local on List 1
        # ------------------------------------------------------------------
        if include_local:
            if self.local_evaluator is not None:
                local_charges_dev = (
                    charges_local_tree_dev
                    if charges_local_tree_dev is not None
                    else charges_tree_dev
                )
                local_weights_dev = (
                    weights_local_tree_dev
                    if (
                        self.precision_mode == "mixed"
                        and weights_local_tree_dev is not None
                    )
                    else weights_tree_dev
                )
                use_bare_density = (
                    bool(getattr(self.local_evaluator, "_accepts_bare_density", False))
                    and self._default_gl_weights_tree_dev is not None
                    and weights_tree_dev is self._default_gl_weights_tree_dev
                )
                use_fp16_local = (
                    leaf_f16_bits_dev is not None
                    and leaf_f16_scales_dev is not None
                    and bool(getattr(self.local_evaluator, "_accepts_fp16_leaves", False))
                )
                if heavy_workspace or alloc.held_blocks >= 24:
                    evt.wait()
                    alloc.free_held()
                elif not use_bare_density and not use_fp16_local:
                    attach_event(out_pot_tree_dev, evt)
                weighted_dev: cla.Array | None = None
                if not use_bare_density and not use_fp16_local:
                    if local_weights_dev is None:
                        weighted_dev = local_charges_dev
                    else:
                        # Apply 1D (n_pts,) quadrature weights across every input channel
                        # without allocating intermediate unpooled arrays.
                        weighted_dev = cla.empty(
                            queue,
                            (self.n_in, self.n_pts),
                            dtype=local_charges_dev.dtype,
                            allocator=alloc,
                        )
                        w_1d = local_weights_dev.with_queue(queue)
                        c_q = local_charges_dev.with_queue(queue)
                        for ch in range(self.n_in):
                            weighted_dev[ch] = c_q[ch]
                            weighted_dev[ch] *= w_1d
                _missing = object()
                prev_tf = getattr(self, "_active_transform", _missing)
                self._active_transform = tf
                try:
                    if use_fp16_local:
                        assert leaf_f16_bits_dev is not None
                        assert leaf_f16_scales_dev is not None
                        self.local_evaluator(
                            self,
                            local_charges_dev,
                            out_pot_tree_dev,
                            queue,
                            is_bare_density=use_bare_density,
                            f_leaf_fp16=(leaf_f16_bits_dev, leaf_f16_scales_dev),
                            weights_tree_dev=weights_tree_dev,
                            wait_for=[evt],
                        )
                        local_evt = getattr(self.local_evaluator, "_last_event", None)
                        if local_evt is not None:
                            evt = local_evt
                    elif use_bare_density:
                        self.local_evaluator(
                            self,
                            local_charges_dev,
                            out_pot_tree_dev,
                            queue,
                            is_bare_density=True,
                            wait_for=[evt],
                        )
                        local_evt = getattr(self.local_evaluator, "_last_event", None)
                        if local_evt is not None:
                            evt = local_evt
                    else:
                        assert weighted_dev is not None
                        res_ev = self.local_evaluator(
                            self, weighted_dev, out_pot_tree_dev, queue
                        )
                        if isinstance(res_ev, cl.Event):
                            evt = res_ev
                        else:
                            local_evt = getattr(
                                self.local_evaluator, "_last_event", None
                            )
                            if local_evt is not None:
                                evt = local_evt
                finally:
                    del weighted_dev
                    if heavy_workspace or alloc.held_blocks >= 24:
                        evt.wait()
                        alloc.free_held()
                    if prev_tf is _missing:
                        if hasattr(self, "_active_transform"):
                            delattr(self, "_active_transform")
                    else:
                        self._active_transform = prev_tf
            else:
                if self.volume_projection:
                    raise ValueError(
                        "volume_projection=True requires a volume-consistent "
                        "local_evaluator (such as BoxDMKLocalEvaluator) when "
                        "include_local=True; pass include_local=False to evaluate "
                        "only the smooth volume pass"
                    )
                evt.wait()
                local_q_dev = (
                    charges_local_tree_dev
                    if charges_local_tree_dev is not None
                    else charges_tree_dev
                )
                q_host = local_q_dev.get(queue=queue)
                if weights_tree_dev is not None:
                    w_ref = (
                        weights_local_tree_dev
                        if weights_local_tree_dev is not None
                        else weights_tree_dev
                    )
                    q_host = q_host * w_ref.get(queue=queue)[None, :]
                local_host = self._eval_local_direct(q_host)
                pot_tree_host = out_pot_tree_dev.get(queue=queue) + local_host
                if snaps is not None:
                    snaps["total_potential"] = pot_tree_host.copy()
                if not in_tree_order:
                    pot_out_host = pot_tree_host[:, self.sorted_target_ids_host]
                else:
                    pot_out_host = pot_tree_host
                pot_out_host = np.asarray(pot_out_host, dtype=out_ret_dtype)
                if is_1d_input and self.n_out == 1:
                    pot_out_host = pot_out_host.reshape(self.n_pts)
                if active_trace:
                    assert snaps is not None
                    self._record_precision_trace(
                        snaps,
                        charges,
                        q_weights=q_weights,
                        in_tree_order=in_tree_order,
                        include_local=include_local,
                        transform=tf,
                    )
                if return_device:
                    return cla.to_device(queue, np.ascontiguousarray(pot_out_host))
                return pot_out_host

        del leaf_f16_bits_dev, leaf_f16_scales_dev

        if snaps is not None:
            evt.wait()
            snaps["total_potential"] = out_pot_tree_dev.get(queue=queue)
            if active_trace:
                self._record_precision_trace(
                    snaps,
                    charges,
                    q_weights=q_weights,
                    in_tree_order=in_tree_order,
                    include_local=include_local,
                    transform=tf,
                )

        attach_event(out_pot_tree_dev, evt)
        if return_device:
            if in_tree_order:
                out_dev_cast = (
                    out_pot_tree_dev
                    if np.dtype(out_pot_tree_dev.dtype) == out_ret_dtype
                    else out_pot_tree_dev.with_queue(queue).astype(
                        out_ret_dtype, queue=queue
                    )
                )
                out_ret = (
                    out_dev_cast.reshape(self.n_pts)
                    if (is_1d_input and self.n_out == 1)
                    else out_dev_cast
                )
                attach_event(out_ret, evt)
                return out_ret
            if self.n_pts < (1 << 31):
                out_user_dev, perm_evt = self._permute_channels_device(
                    out_pot_tree_dev,
                    self._get_sorted_target_ids_dev(),
                    out_dtype=out_ret_dtype,
                    transform=tf,
                    wait_for=[evt],
                )
                out_ret = (
                    out_user_dev.reshape(self.n_pts)
                    if (is_1d_input and self.n_out == 1)
                    else out_user_dev
                )
                attach_event(out_ret, perm_evt)
                return out_ret

        pot_tree_host = out_pot_tree_dev.get(queue=queue)
        pot_out_host = (
            pot_tree_host
            if in_tree_order
            else pot_tree_host[:, self.sorted_target_ids_host]
        )
        if np.dtype(pot_out_host.dtype) != out_ret_dtype:
            pot_out_host = pot_out_host.astype(out_ret_dtype, copy=False)
        if is_1d_input and self.n_out == 1:
            pot_out_host = pot_out_host.reshape(self.n_pts)
        if return_device:
            return cla.to_device(queue, np.ascontiguousarray(pot_out_host))
        return pot_out_host

    def _record_precision_trace(
        self,
        snaps: dict[str, np.ndarray],
        charges: cla.Array | np.ndarray,
        *,
        q_weights: cla.Array | np.ndarray | None,
        in_tree_order: bool,
        include_local: bool,
        transform: str,
    ) -> None:
        """Compare *snaps* against an FP64 reference pass and store ``last_precision_trace``."""
        if self.precision_mode == "fp64":
            ref_snaps = snaps
        else:
            ref_solver = self._get_fp64_trace_ref_solver()
            ref_snaps = {}
            ref_solver.evaluate(
                charges,
                q_weights=q_weights,
                in_tree_order=in_tree_order,
                include_local=include_local,
                transform=transform,
                return_device=False,
                trace_precision=False,
                _stage_snapshots=ref_snaps,
            )
        stage_dtype_map = {
            "proxy_q_upward": self.precision_report.stage_dtypes.get("upward", "unknown"),
            "proxy_u_pw": self.precision_report.stage_dtypes.get("pw_translate", "unknown"),
            "smooth_potential": self.precision_report.stage_dtypes.get("proxy2p", "unknown"),
            "total_potential": self.precision_report.stage_dtypes.get("output_accum", "unknown"),
        }
        entries: list[PrecisionStageError] = []
        for stage_name in (
            "proxy_q_upward",
            "proxy_u_pw",
            "smooth_potential",
            "total_potential",
        ):
            if stage_name not in snaps or stage_name not in ref_snaps:
                continue
            rel_l2, max_abs, ref_l2 = compute_stage_rel_l2(
                snaps[stage_name], ref_snaps[stage_name]
            )
            entries.append(
                PrecisionStageError(
                    stage=stage_name,
                    dtype=stage_dtype_map[stage_name],
                    rel_l2_vs_fp64=rel_l2,
                    max_abs_vs_fp64=max_abs,
                    ref_l2_norm=ref_l2,
                )
            )
        self.last_precision_trace = PrecisionTrace(
            report=self.precision_report,
            stages=entries,
        )
