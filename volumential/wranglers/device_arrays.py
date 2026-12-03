__copyright__ = "Copyright (C) 2017 - 2018 Xiaoyu Wei"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

__doc__ = """Device-array plumbing shared by both wrangler backends.

Command-queue discovery, index-permutation inversion and box level scaling.
"""

import numpy as np

import pyopencl as cl
import pyopencl.array


def level_to_rscale(tree, level: int) -> float:
    """Expansion rescaling factor for boxes on *level*."""
    return tree.root_extent * (2**-level)


def inverse_id_map(queue, mapped_ids) -> "np.ndarray | cl.array.Array":
    """Given a index mapping as its mapped ids, compute its inverse,
    and return the inverse by the inversely-mapped ids.
    """
    cl_array = False
    if isinstance(mapped_ids, cl.array.Array):
        cl_array = True
        mapped_ids = mapped_ids.get(queue)

    inv_ids = np.zeros_like(mapped_ids)
    inv_ids[mapped_ids] = np.arange(len(mapped_ids))

    if cl_array:
        inv_ids = cl.array.to_device(queue, inv_ids)

    return inv_ids


def tree_order_self_map(tree, mapping, queue):
    """Convert user target -> user source IDs to the tree ordering used by P2P.

    A device array already uses tree ordering. A value of -1 includes every
    source for that target.
    """
    on_device = isinstance(mapping, cl.array.Array)
    values = mapping.get(queue) if on_device else np.asarray(mapping)
    if values.shape != (tree.ntargets,) or values.dtype.kind not in "iu":
        raise ValueError("target_to_source must be an integer vector with one entry per target")
    if np.any(values < -1) or np.any(values >= tree.nsources):
        raise ValueError("target_to_source entries must be -1 or a valid source index")
    if on_device:
        return mapping

    user_to_tree_source = inverse_id_map(queue, tree.user_source_ids.get(queue))
    sorted_targets = tree.sorted_target_ids.get(queue)
    result = np.full(tree.ntargets, -1, dtype=tree.user_source_ids.dtype)
    matched = values != -1
    result[sorted_targets[matched]] = user_to_tree_source[values[matched]]
    return cl.array.to_device(queue, result)


def direct_self_map(tree, self_kwargs, queue):
    """Return tree-order exclusions, or None when all sources contribute."""
    mapping = self_kwargs.get("target_to_source")
    if mapping is not None:
        return mapping
    if tree.sources_are_targets:
        return cl.array.arange(queue, tree.ntargets, dtype=tree.user_source_ids.dtype)

    # Separate populations have independent identities even if the same
    # coordinates appear in both. Only an explicit map identifies self pairs.
    return None


def _queue_from_array_like(ary) -> "cl.CommandQueue | None":
    """Command queue carried by *ary*, looking inside object arrays."""
    if isinstance(ary, cl.array.Array):
        return ary.queue

    if isinstance(ary, np.ndarray) and ary.dtype == object:
        for entry in ary.flat:
            if isinstance(entry, cl.array.Array):
                return entry.queue

    return None


def _resolve_queue(queue, traversal, tree_indep) -> "cl.CommandQueue":
    """Return *queue*, or recover one from the array context or the tree.

    :raises TypeError: when no queue can be found.
    """
    if queue is not None:
        return queue

    setup_actx = getattr(tree_indep, "_setup_actx", None)
    actx_queue = getattr(setup_actx, "queue", None)
    if actx_queue is not None:
        return actx_queue

    tree = getattr(traversal, "tree", None)
    if tree is not None:
        for ary_name in ("box_centers", "box_levels", "targets", "sources"):
            ary = getattr(tree, ary_name, None)
            ary_queue = _queue_from_array_like(ary)
            if ary_queue is not None:
                return ary_queue

    raise TypeError(
        "queue is required when it cannot be inferred from tree_indep/traversal"
    )

# vim: filetype=pyopencl:foldmethod=marker
