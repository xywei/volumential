# SPDX-License-Identifier: MIT
"""Array-context, coordinate packing, and simplex Bernstein helpers."""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from warnings import warn

import numpy as np

import pyopencl as cl
import pyopencl.array as cla
from boxtree.array_context import (
    PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
)
from meshmode.array_context import (
    PyOpenCLArrayContext as MeshmodePyOpenCLArrayContext,
)

from volumential._runtime.device import to_device, to_host
from volumential._runtime.tensor_ops import copy_2d_contiguous


logger = logging.getLogger("volumential.mesh.interpolation")


def _as_meshmode_actx(actx):
    if isinstance(actx, MeshmodePyOpenCLArrayContext):
        return actx
    if isinstance(actx, cl.CommandQueue):
        warn(
            "Command queue passed to the interpolator. "
            "Supply an array context to enable proper caching.",
            stacklevel=3,
        )
        return MeshmodePyOpenCLArrayContext(actx)
    raise ValueError


def _get_boxtree_actx(context):
    if isinstance(context, cl.CommandQueue):
        return BoxtreePyOpenCLArrayContext(context)
    if isinstance(context, cl.Context):
        return BoxtreePyOpenCLArrayContext(cl.CommandQueue(context))
    if isinstance(context, BoxtreePyOpenCLArrayContext):
        return context
    if hasattr(context, "queue"):
        return BoxtreePyOpenCLArrayContext(context.queue)
    raise TypeError(f"unsupported context type: {type(context).__name__}")


def _stack_axis_arrays_device(queue, axes_arrays, dtype):
    """Stack *dim* 1D coordinate arrays into a contiguous ``(dim, n)`` array."""
    dim = len(axes_arrays)
    n = len(axes_arrays[0])
    out = cla.empty(queue, (dim, n), dtype=dtype)
    if n == 0:
        return out
    for ax in range(dim):
        arr = to_device(queue, axes_arrays[ax], dtype=dtype, contiguous=True)
        out[ax] = arr.reshape((n,)) if arr.strides != out[ax].strides else arr
    return out


def _prepare_box_centers_device(
    queue, box_centers, dim: int, n_boxes: int, coord_dtype
):
    """Return a C-contiguous ``(dim, n_boxes)`` device view of *box_centers*."""
    target_dtype = np.dtype(coord_dtype)
    if isinstance(box_centers, cla.Array) and box_centers.context == queue.context:
        if box_centers.shape == (dim, n_boxes):
            return to_device(
                queue, box_centers, dtype=target_dtype, contiguous=True
            )
        sliced = box_centers[:dim, :n_boxes]
        packed, _ = copy_2d_contiguous(queue, sliced)
        if np.dtype(packed.dtype) != target_dtype:
            packed = packed.astype(target_dtype, queue=queue)
        return packed
    centers_h = to_host(queue, box_centers)[:dim, :n_boxes]
    return to_device(queue, np.ascontiguousarray(centers_h, dtype=target_dtype))


def _compute_leaves_to_nodes_lookup_tol(tree, tol):
    coord_dtype = np.dtype(tree.coord_dtype)
    root_scale = max(1.0, float(abs(tree.root_extent)))
    rel_tol = 64.0 * np.finfo(coord_dtype).eps * root_scale
    nlevels = max(1, int(getattr(tree, "nlevels", 1)))
    leaf_cap = 0.25 * float(abs(tree.root_extent)) / (1 << (nlevels - 1))
    if leaf_cap > 0:
        rel_tol = min(rel_tol, leaf_cap)
    return max(float(tol), rel_tol)


def _count_missing_nodes_from_leaf_starts(leaf_starts, queue):
    if hasattr(leaf_starts, "with_queue"):
        leaf_starts = leaf_starts.with_queue(queue)
    if len(leaf_starts) <= 1:
        return 0
    missing = ((leaf_starts[1:] - leaf_starts[:-1]) == 0).astype(np.int32)
    return int(cl.array.sum(missing).get(queue))


def _make_constant_array(queue, template, value):
    ary = cl.array.empty(queue, template.shape, dtype=template.dtype)
    ary.fill(np.asarray(value, dtype=template.dtype))
    return ary


@lru_cache(maxsize=16)
def _get_from_meshmode_simplex_bernstein_indices(dim, degree):
    dim, degree = int(dim), int(degree)
    if dim == 2:
        indices = [
            (a0, a1, degree - a0 - a1)
            for a0 in range(degree + 1)
            for a1 in range(degree + 1 - a0)
        ]
    elif dim == 3:
        indices = [
            (a0, a1, a2, degree - a0 - a1 - a2)
            for a0 in range(degree + 1)
            for a1 in range(degree + 1 - a0)
            for a2 in range(degree + 1 - a0 - a1)
        ]
    else:
        raise NotImplementedError
    return np.asarray(indices, dtype=np.int32)


def _get_from_meshmode_simplex_bernstein_coefficients(bernstein_indices, dtype):
    if len(bernstein_indices) == 0:
        return np.empty(0, dtype=dtype)
    deg_fact = math.factorial(int(np.sum(bernstein_indices[0])))
    return np.asarray(
        [
            deg_fact / math.prod(math.factorial(int(e)) for e in alpha)
            for alpha in bernstein_indices
        ],
        dtype=dtype,
    )


def _map_to_simplex_barycentric(points, simplex_vertices):
    points, simplex_vertices = np.asarray(points), np.asarray(simplex_vertices)
    v0 = simplex_vertices[:, 0:1]
    bary_rest = np.linalg.solve(simplex_vertices[:, 1:] - v0, points - v0)
    return np.ascontiguousarray(
        np.vstack([1.0 - np.sum(bary_rest, axis=0, keepdims=True), bary_rest])
    )
