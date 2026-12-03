"""Opt-in Laplace List 4 P2L maps for repeated solves on a fixed tree."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

import pyopencl as cl
import pyopencl.array as cla
from pyopencl.tools import context_dependent_memoize
from pytools.obj_array import new_1d as obj_array_1d


@dataclass(frozen=True)
class _LevelPlan:
    """CSR source pairs and their translation matrices for one target level."""

    offsets: cla.Array
    starts: cla.Array
    matrix_ids: cla.Array
    source_rows: cla.Array
    matrices: cla.Array


@context_dependent_memoize
def _apply_program(context):
    return cl.Program(
        context,
        """
        #pragma OPENCL EXTENSION cl_khr_fp64 : enable
        __kernel void apply(__global double *out, __global const double *weights,
                long weight_offset, long weight_stride, __global const long *gather,
                __global const long *offsets, __global const long *starts,
                __global const long *matrix_ids, __global const long *source_rows,
                __global const double *matrices, long ncoeff, long ncoarse)
        {
            long row = get_global_id(0);
            long k = get_global_id(1);
            double sum = 0;
            for (long pair = starts[row]; pair < starts[row+1]; ++pair) {
                long m = (matrix_ids[pair] * ncoeff + k) * ncoarse;
                long g = source_rows[pair] * ncoarse;
                for (long c = 0; c < ncoarse; ++c)
                    sum += matrices[m+c] * weights[weight_offset + weight_stride*gather[g+c]];
            }
            out[offsets[row]+k] = sum;
        }
    """,
    ).build()


def _unit_columns(wrangler, level, nodes, center):
    """Evaluate the actual sumpy P2L on one unit source per synthetic target."""
    queue = wrangler.queue

    def upload(x):
        return cla.to_device(queue, np.ascontiguousarray(x))

    n = nodes.shape[1]
    order = wrangler.level_orders[level]
    ncoeff = len(wrangler.tree_indep.local_expansion(order))
    ids = upload(np.arange(n, dtype=np.int32))
    target = center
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


def build_geometry_groups(wrangler, layout, targets, starts, lists, *, level_starts):
    """Compose unit-source P2L columns with interpolation once per geometry."""
    q = wrangler.queue
    centers = wrangler.tree.box_centers.get(q)
    levels = wrangler.tree.box_levels.get(q)
    target_ids = targets.get(q)
    starts_host = starts.get(q)
    sources = lists.get(q)
    offsets = wrangler.local_expansions_level_starts()
    plans = []

    def upload(x):
        return cla.to_device(q, np.ascontiguousarray(x, dtype=np.int64))

    for level, (lo, hi) in enumerate(pairwise(level_starts)):
        source = sources[starts_host[lo] : starts_host[hi]]
        if not source.size:
            continue
        target = np.repeat(target_ids[lo:hi], np.diff(starts_host[lo : hi + 1]))
        valid = layout.box_source_counts_nonchild[source] != 0
        source, target = source[valid], target[valid]
        if not source.size:
            continue

        # Preserve the CSR pair order and identify representative translations.
        keys = np.column_stack(
            (levels[source], (centers[:, target] - centers[:, source]).T)
        )
        _, first, matrix_ids = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )
        nfine, ncoarse = layout.matrix.shape
        starts_fine = layout.box_source_starts[source[first]]
        order = wrangler.level_orders[level]
        ncoeff = len(wrangler.tree_indep.local_expansion(order))
        bank = np.empty((len(first), ncoeff, ncoarse))
        # Bound the synthetic P2L output to 8 MiB per batch.
        batch = max(1, (8 * 1024**2) // (8 * ncoeff * nfine))
        for begin in range(0, len(first), batch):
            end = min(begin + batch, len(first))
            fine = starts_fine[begin:end, None] + np.arange(nfine)
            nodes = layout.sources[:, fine.ravel()]
            tgt = np.repeat(centers[:, target[first[begin:end]]], nfine, axis=1)
            coeffs = _unit_columns(wrangler, level, nodes, tgt)
            coeffs = coeffs.reshape(end - begin, nfine, ncoeff)
            bank[begin:end] = coeffs.transpose(0, 2, 1) @ layout.matrix

        # Consecutive equal targets form one output row.
        row_starts = np.r_[0, np.flatnonzero(target[1:] != target[:-1]) + 1]
        cells = (
            offsets[level]
            + (
                target[row_starts].astype(np.int64)
                - wrangler.tree_level_start_box_nrs[level]
            )
            * ncoeff
        )
        plans.append(
            _LevelPlan(
                upload(cells),
                upload(np.r_[row_starts, len(target)]),
                upload(matrix_ids),
                upload(np.searchsorted(layout.source_boxes, source)),
                cla.to_device(q, bank),
            )
        )
    return upload(layout.gather), plans


def apply_geometry_groups(wrangler, groups, strengths):
    """Accumulate all source pairs with a single launch per nonempty level."""
    queue = wrangler.queue
    result = wrangler.local_expansion_zeros(wrangler._actx)
    weights = strengths.with_queue(queue)
    if weights.dtype.kind == "c":
        raise ValueError("a real Laplace geometry plan needs real strengths")
    weights = weights.astype(np.float64) if weights.dtype != np.float64 else weights
    gather, plans = groups
    kernel = cl.Kernel(_apply_program(queue.context), "apply")
    for plan in plans:
        arrays = [
            gather,
            plan.offsets,
            plan.starts,
            plan.matrix_ids,
            plan.source_rows,
            plan.matrices,
        ]
        _, ncoeff, ncoarse = plan.matrices.shape
        evt = kernel(
            queue,
            (plan.offsets.size, ncoeff),
            None,
            result.data,
            weights.base_data,
            np.int64(weights.offset // weights.dtype.itemsize),
            np.int64(weights.strides[0] // weights.dtype.itemsize),
            *(a.data for a in arrays),
            np.int64(ncoeff),
            np.int64(ncoarse),
            wait_for=[e for a in [result, weights, *arrays] for e in a.events],
        )
        result.add_event(evt)
    return result
