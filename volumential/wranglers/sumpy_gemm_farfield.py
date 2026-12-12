# SPDX-License-Identifier: MIT
"""Level-wide batched BLAS GEMM P2M for the Sumpy FMM backend.

Every leaf box on a given tree level of a Volumential box mesh shares the same
relative tensor-product node offsets around its box center. Because P2M is
strictly linear and translation-invariant, forming multipole expansions across
all boxes of a level reduces to a single BLAS Level-3 GEMM against a small
per-level operator matrix built once using Sumpy's own ``p2m`` kernel.
"""

from __future__ import annotations

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from pytools.obj_array import new_1d as obj_array_1d

from volumential.wranglers.box_layout import _array_layout_cache_token


_OFFSET_RTOL = 1.0e-12


def _cpu_gemm_eligible(wrangler) -> bool:
    """Whether *wrangler* runs on a CPU OpenCL device with no per-source extras."""
    device = getattr(wrangler.queue, "device", None)
    if device is None or not (device.type & cl.device_type.CPU):
        return False
    if getattr(wrangler, "source_extra_kwargs", None):
        return False
    return True


def _check_level_layout(
    tree_centers: np.ndarray,
    points_host: np.ndarray,
    box_starts: np.ndarray,
    box_counts: np.ndarray,
    boxes: np.ndarray,
    root_extent: float,
    lev: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Verify uniform relative node layout across *boxes* on level *lev*.

    :returns: ``(nonempty_boxes, ref_offsets, gather_idx)`` or ``None`` if boxes
        do not share a common relative node layout.
    """
    counts = box_counts[boxes]
    nonempty = counts > 0
    boxes_ne = boxes[nonempty]
    if len(boxes_ne) == 0:
        return boxes_ne, np.empty((tree_centers.shape[0], 0)), np.empty((0, 0), dtype=np.int64)
    counts_ne = counts[nonempty]
    n_pts = int(counts_ne[0])
    if not np.all(counts_ne == n_pts):
        return None

    starts_ne = box_starts[boxes_ne].astype(np.int64)
    gather_idx = starts_ne[:, None] + np.arange(n_pts, dtype=np.int64)[None, :]
    # points_host: (dim, n_total), gather_idx: (nboxes, n_pts)
    offsets = points_host[:, gather_idx] - tree_centers[:, boxes_ne][:, :, None]
    ref_offsets = np.ascontiguousarray(offsets[:, 0, :])
    tol = _OFFSET_RTOL * float(root_extent) * (0.5**lev)
    if np.max(np.abs(offsets - ref_offsets[:, None, :])) >= tol:
        return None
    return boxes_ne, ref_offsets, np.ascontiguousarray(gather_idx, dtype=np.int64)


def _get_host_tree_geometry(wrangler):
    """Cache host copies of tree centers, sources, targets, starts, and counts."""
    cache = getattr(wrangler, "_sumpy_gemm_tree_geom", None)
    if cache is not None:
        return cache
    q = wrangler.queue
    t = wrangler.tree
    sources_h = np.stack([ax.get(q) for ax in t.sources], axis=0)
    cache = {
        "centers": t.box_centers.get(q),
        "sources": sources_h,
        "src_starts": t.box_source_starts.get(q),
        "src_counts": t.box_source_counts_nonchild.get(q),
    }
    wrangler._sumpy_gemm_tree_geom = cache
    return cache


def _build_sumpy_p2m_matrix(wrangler, lev: int, ref_offsets: np.ndarray) -> np.ndarray:
    """Build the ``(n_pts, n_mpole_coefs)`` P2M matrix for level *lev* via Sumpy's own p2m."""
    actx = wrangler._actx
    q = wrangler.queue
    dim, n_pts = ref_offsets.shape
    order = wrangler.level_orders[lev]
    p2m = wrangler.tree_indep.p2m(order)
    ncoefs = len(wrangler.tree_indep.multipole_expansion(order))

    # Create n_pts synthetic boxes centered at 0, each containing 1 unit charge at ref_offsets[:, j]
    coord_dtype = wrangler.tree.coord_dtype
    box_id_dtype = wrangler.tree.box_id_dtype
    centers = cla.zeros(q, (dim, n_pts), dtype=coord_dtype)
    sources = obj_array_1d(
        [cla.to_device(q, np.ascontiguousarray(ref_offsets[ax], dtype=coord_dtype)) for ax in range(dim)]
    )
    source_boxes = cla.to_device(q, np.arange(n_pts, dtype=box_id_dtype))
    box_starts = cla.to_device(q, np.arange(n_pts, dtype=box_id_dtype))
    box_counts = cla.to_device(q, np.ones(n_pts, dtype=box_id_dtype))
    strengths = obj_array_1d([cla.to_device(q, np.ones(n_pts, dtype=wrangler.dtype))])
    tgt_exp = cla.zeros(q, (n_pts, ncoefs), dtype=wrangler.dtype)

    kwargs = dict(wrangler.extra_kwargs)
    kwargs.update(
        sources=sources,
        box_source_starts=box_starts,
        box_source_counts_nonchild=box_counts,
    )
    res = p2m(
        actx,
        source_boxes=source_boxes,
        centers=centers,
        strengths=strengths,
        tgt_expansions=tgt_exp,
        tgt_base_ibox=0,
        rscale=wrangler.level_to_rscale(lev),
        **kwargs,
    )
    return np.ascontiguousarray(res.get(q))


def form_multipoles_gemm(
    wrangler, level_start_source_box_nrs, source_boxes, src_weights
):
    """Evaluate Sumpy P2M via one BLAS GEMM per level, or return ``None`` to fall back."""
    if not _cpu_gemm_eligible(wrangler):
        return None
    if len(src_weights) != 1 or wrangler.tree_indep.strength_usage is not None:
        return None

    q = wrangler.queue
    geom = _get_host_tree_geometry(wrangler)
    level_starts = (
        level_start_source_box_nrs.get(q)
        if hasattr(level_start_source_box_nrs, "get")
        else np.asarray(level_start_source_box_nrs)
    )
    sboxes_all = (
        source_boxes.get(q)
        if hasattr(source_boxes, "get")
        else np.asarray(source_boxes)
    )

    plan_cache = getattr(wrangler, "_sumpy_p2m_gemm_cache", None)
    if plan_cache is None:
        plan_cache = {}
        wrangler._sumpy_p2m_gemm_cache = plan_cache

    key = (
        _array_layout_cache_token(level_start_source_box_nrs, q),
        _array_layout_cache_token(source_boxes, q),
    )
    level_plans = plan_cache.get(key)
    if level_plans is None:
        level_plans = []
        for lev in range(wrangler.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            boxes = sboxes_all[start:stop]
            checked = _check_level_layout(
                geom["centers"], geom["sources"],
                geom["src_starts"], geom["src_counts"],
                boxes, wrangler.tree.root_extent, lev,
            )
            if checked is None:
                plan_cache[key] = False
                return None
            boxes_ne, ref_offsets, gather_idx = checked
            if len(boxes_ne) == 0:
                continue
            p2m_mat = _build_sumpy_p2m_matrix(wrangler, lev, ref_offsets)
            level_plans.append((lev, boxes_ne, gather_idx, p2m_mat))
        plan_cache[key] = level_plans
    elif level_plans is False:
        return None

    weights_h = (
        src_weights[0].get(q)
        if hasattr(src_weights[0], "get")
        else np.asarray(src_weights[0])
    )
    mpoles = wrangler.multipole_expansion_zeros(wrangler._actx)
    mpoles_h = np.zeros(mpoles.shape, dtype=mpoles.dtype)
    for lev, boxes_ne, gather_idx, p2m_mat in level_plans:
        level_start_ibox, view_dev = wrangler.multipole_expansions_view(mpoles, lev)
        # Map into host flat buffer using the exact same level slice
        level_offset = (view_dev.offset - mpoles.offset) // mpoles.dtype.itemsize
        ncoefs = p2m_mat.shape[1]
        n_lev_boxes = view_dev.shape[0]
        view_h = mpoles_h[level_offset : level_offset + n_lev_boxes * ncoefs].reshape(
            n_lev_boxes, ncoefs
        )
        w_box = np.asarray(weights_h[gather_idx], dtype=p2m_mat.dtype)
        view_h[boxes_ne - level_start_ibox] = w_box @ p2m_mat

    evt = cl.enqueue_copy(q, mpoles.data, mpoles_h)
    mpoles.add_event(evt)
    return mpoles
