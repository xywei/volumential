"""Opt-in Laplace List 4 P2L maps for repeated solves on a fixed tree."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

import pyopencl.array as cla
from pytools.obj_array import new_1d as obj_array_1d


@dataclass(frozen=True)
class _BoxGroup:
    """Device indices and coefficient matrix shared by translated box pairs."""

    weights: cla.Array
    outputs: cla.Array
    matrix: cla.Array
    count: int


def _unit_columns(wrangler, level, nodes, center):
    """Evaluate the actual sumpy P2L on one unit source per synthetic target."""
    queue = wrangler.queue

    def upload(x):
        return cla.to_device(queue, np.ascontiguousarray(x))

    n = nodes.shape[1]
    order = wrangler.level_orders[level]
    ncoeff = len(wrangler.tree_indep.local_expansion(order))
    ids = upload(np.arange(n, dtype=np.int32))
    target = np.broadcast_to(center[:, None], nodes.shape)
    cols = wrangler.tree_indep.p2l(order)(
        wrangler._actx,
        target_boxes=ids,
        source_box_starts=upload(np.arange(n + 1, dtype=np.int32)),
        source_box_lists=ids,
        box_source_starts=ids,
        box_source_counts_nonchild=upload(np.ones(n, dtype=np.int32)),
        centers=upload(target),
        sources=obj_array_1d([upload(x) for x in nodes]),
        strengths=obj_array_1d([upload(np.ones(n))]),
        tgt_expansions=cla.empty(queue, (n, ncoeff), np.float64),
        tgt_base_ibox=0,
        rscale=wrangler.level_to_rscale(level),
    )
    return cols.get(queue)


def build_geometry_groups(wrangler, layout, targets, starts, lists, level_starts):
    """Compose unit-source P2L columns with interpolation once per geometry."""
    q = wrangler.queue
    centers = wrangler.tree.box_centers.get(q)
    levels = wrangler.tree.box_levels.get(q)
    target_ids = targets.get(q)
    starts_host = starts.get(q)
    sources = lists.get(q)
    offsets = wrangler.local_expansions_level_starts()
    groups = []
    for level, (lo, hi) in enumerate(pairwise(level_starts)):
        grouped = {}
        for row in range(lo, hi):
            target = target_ids[row]
            for source in sources[starts_host[row] : starts_host[row + 1]]:
                if layout.box_source_counts_nonchild[source] == 0:
                    continue
                key = (levels[source], *(centers[:, target] - centers[:, source]))
                grouped.setdefault(key, []).append((target, source))

        for pairs in grouped.values():
            target, source = pairs[0]
            start = layout.box_source_starts[source]
            nfine = layout.matrix.shape[0]
            cols = _unit_columns(
                wrangler,
                level,
                layout.sources[:, start : start + nfine],
                centers[:, target],
            )
            # (fine, coefficients).T @ (fine, coarse).
            matrix = np.ascontiguousarray(cols.T @ layout.matrix)
            target_boxes, source_boxes = np.asarray(pairs, dtype=np.int64).T
            if len(np.unique(target_boxes)) != len(target_boxes):
                raise ValueError("repeated List 4 source in one target row")
            box_rows = np.searchsorted(layout.source_boxes, source_boxes)
            base = wrangler.tree_level_start_box_nrs[level]
            cells = (
                offsets[level]
                + (target_boxes - base)[:, None] * matrix.shape[0]
                + np.arange(matrix.shape[0])
            )
            groups.append(
                _BoxGroup(
                    cla.to_device(q, layout.gather[box_rows].ravel()),
                    cla.to_device(q, cells.ravel()),
                    cla.to_device(q, matrix),
                    len(pairs),
                )
            )
    return groups


def apply_geometry_groups(wrangler, groups, strengths):
    """Accumulate current strengths, visiting each target once per group."""
    actx = wrangler._actx
    result = wrangler.local_expansion_zeros(actx)
    for group in groups:
        rows = strengths.with_queue(wrangler.queue)[group.weights]
        contributions = actx.einsum(
            "kc,bc->bk", group.matrix, rows.reshape(group.count, -1)
        ).reshape(-1)
        result[group.outputs] = result[group.outputs] + contributions
    return result
