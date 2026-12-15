"""Opt-in Laplace List 4 P2L maps for repeated solves on a fixed tree."""

from dataclasses import dataclass
from itertools import pairwise

import loopy as lp
import numpy as np

import pyopencl.array as cla
from pyopencl.tools import context_dependent_memoize
from pytools.obj_array import new_1d as obj_array_1d

from volumential.dmk.loopy_kernels import resolve_transform_kind


@dataclass(frozen=True)
class _LevelPlan:
    """CSR source pairs and their translation matrices for one target level."""

    offsets: cla.Array
    starts: cla.Array
    matrix_ids: cla.Array
    source_rows: cla.Array
    matrices: cla.Array


@context_dependent_memoize
def _apply_executor(context, transform_kind: str, wg_size: int):
    knl = lp.make_kernel(
        [
            "{[row, k]: 0 <= row < n_rows and 0 <= k < ncoeff}",
            "{[pair]: p_start <= pair < p_end}",
            "{[c]: 0 <= c < ncoarse}",
        ],
        """
        for row, k
            <> p_start = starts[row]
            <> p_end = starts[row + 1]
            <> acc = sum(pair, sum(c,
                matrices[matrix_ids[pair], k, c]
                * weights[gather[source_rows[pair], c]]))
            out[offsets[row] + k] = acc
        end
        """,
        [
            lp.GlobalArg("out", np.float64, shape=("n_out",), offset=lp.auto),
            lp.GlobalArg(
                "weights",
                np.float64,
                shape=("n_weights",),
                dim_tags="stride:auto",
                offset=lp.auto,
            ),
            lp.GlobalArg("gather", np.int64, shape=("n_src_rows", "ncoarse"), offset=lp.auto),
            lp.GlobalArg("offsets", np.int64, shape=("n_rows",), offset=lp.auto),
            lp.GlobalArg("starts", np.int64, shape=("n_rows + 1",), offset=lp.auto),
            lp.GlobalArg("matrix_ids", np.int64, shape=("n_pairs",), offset=lp.auto),
            lp.GlobalArg("source_rows", np.int64, shape=("n_pairs",), offset=lp.auto),
            lp.GlobalArg(
                "matrices",
                np.float64,
                shape=("n_mats", "ncoeff", "ncoarse"),
                offset=lp.auto,
            ),
            lp.ValueArg(
                "n_rows, n_out, n_weights, n_src_rows, n_pairs, n_mats, ncoeff, ncoarse",
                np.int64,
            ),
        ],
        name=f"list4_geometry_apply_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_rows >= 1 and ncoeff >= 1 and ncoarse >= 1",
        silenced_warnings=["write_race(insn)", "write_race(insn_1)", "write_race(insn_2)"],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "k", wg_size, outer_tag="g.0", inner_tag="l.0")
        knl = lp.tag_inames(knl, {"row": "g.1"})
    else:
        knl = lp.tag_inames(knl, {"row": "g.0"})
    return knl.executor(context)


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
    transform_kind, wg_size = resolve_transform_kind(queue, "auto")
    executor = _apply_executor(queue.context, transform_kind, wg_size)
    for plan in plans:
        arrays = [
            gather,
            plan.offsets,
            plan.starts,
            plan.matrix_ids,
            plan.source_rows,
            plan.matrices,
        ]
        n_mats, ncoeff, ncoarse = plan.matrices.shape
        evt, _ = executor(
            queue,
            out=result,
            weights=weights,
            gather=gather,
            offsets=plan.offsets,
            starts=plan.starts,
            matrix_ids=plan.matrix_ids,
            source_rows=plan.source_rows,
            matrices=plan.matrices,
            n_rows=np.int64(plan.offsets.size),
            n_out=np.int64(result.size),
            n_weights=np.int64(weights.size),
            n_src_rows=np.int64(gather.shape[0]),
            n_pairs=np.int64(plan.matrix_ids.size),
            n_mats=np.int64(n_mats),
            ncoeff=np.int64(ncoeff),
            ncoarse=np.int64(ncoarse),
            wait_for=[e for a in [result, weights, *arrays] for e in a.events],
        )
        result.add_event(evt)
    return result
