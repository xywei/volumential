# SPDX-License-Identifier: MIT
"""Array-context, coordinate packing, and simplex Bernstein helpers."""

from __future__ import annotations

import importlib
import logging
import math
from functools import lru_cache
from typing import Any
from warnings import warn

import numpy as np

from volumential._runtime.device import to_device, to_host
from volumential._runtime.tensor_ops import copy_2d_contiguous
from volumential.mesh._tree_kernels import _is_cl_array, _require_pyopencl


logger = logging.getLogger("volumential.mesh.interpolation")


def _require_actx_cls(mod_name: str, msg: str) -> Any:
    try:
        return importlib.import_module(mod_name).PyOpenCLArrayContext
    except ImportError as exc:
        raise ImportError(msg) from exc


def _require_boxtree_actx_cls() -> Any:
    return _require_actx_cls(
        "boxtree.array_context",
        "Box-tree interpolation requires optional GPU dependencies "
        "('boxtree' and 'pyopencl'). "
        "Install volumential[gpu] (or volumential[inducer]).",
    )


def _require_meshmode_actx_cls() -> Any:
    return _require_actx_cls(
        "meshmode.array_context",
        "Meshmode interpolation requires optional BIE/GPU dependencies "
        "('meshmode', 'arraycontext', 'pyopencl'). "
        "Install volumential[inducer] (or volumential[gpu,bie]).",
    )


def _as_meshmode_actx(actx):
    cl, _ = _require_pyopencl()
    cls = _require_meshmode_actx_cls()
    if isinstance(actx, cls):
        return actx
    if isinstance(actx, cl.CommandQueue):
        warn(
            "Command queue passed to the interpolator. "
            "Supply an array context to enable proper caching.",
            stacklevel=3,
        )
        return cls(actx)
    raise ValueError


def _get_boxtree_actx(context):
    cl, _ = _require_pyopencl()
    cls = _require_boxtree_actx_cls()
    if isinstance(context, cl.CommandQueue):
        return cls(context)
    if isinstance(context, cl.Context):
        return cls(cl.CommandQueue(context))
    if isinstance(context, cls):
        return context
    if hasattr(context, "queue"):
        return cls(context.queue)
    raise TypeError(f"unsupported context type: {type(context).__name__}")


def _stack_axis_arrays_device(queue, axes_arrays, dtype):
    _, cla = _require_pyopencl()
    dim, n = len(axes_arrays), len(axes_arrays[0])
    out = cla.empty(queue, (dim, n), dtype=dtype)
    if n > 0:
        for ax in range(dim):
            arr = to_device(queue, axes_arrays[ax], dtype=dtype, contiguous=True)
            out[ax] = arr.reshape((n,)) if arr.strides != out[ax].strides else arr
    return out


def _prepare_box_centers_device(queue, box_centers, dim: int, n_b: int, coord_dt):
    tdt = np.dtype(coord_dt)
    if _is_cl_array(box_centers) and box_centers.context == queue.context:
        if box_centers.shape == (dim, n_b):
            return to_device(queue, box_centers, dtype=tdt, contiguous=True)
        pk, _ = copy_2d_contiguous(queue, box_centers[:dim, :n_b])
        return pk if np.dtype(pk.dtype) == tdt else pk.astype(tdt, queue=queue)
    return to_device(
        queue, np.ascontiguousarray(to_host(queue, box_centers)[:dim, :n_b], tdt)
    )


def _compute_leaves_to_nodes_lookup_tol(tree, tol):
    ext = float(abs(tree.root_extent))
    rel = 64.0 * np.finfo(np.dtype(tree.coord_dtype)).eps * max(1.0, ext)
    cap = 0.25 * ext / (1 << (max(1, int(getattr(tree, "nlevels", 1))) - 1))
    return max(float(tol), min(rel, cap) if cap > 0 else rel)


def _count_missing_nodes_from_leaf_starts(leaf_starts, queue):
    _, cla = _require_pyopencl()
    if hasattr(leaf_starts, "with_queue"):
        leaf_starts = leaf_starts.with_queue(queue)
    if len(leaf_starts) <= 1:
        return 0
    zero = ((leaf_starts[1:] - leaf_starts[:-1]) == 0).astype(np.int32)
    return int(cla.sum(zero).get(queue))


def _make_constant_array(queue, template, value):
    ary = _require_pyopencl()[1].empty(queue, template.shape, dtype=template.dtype)
    ary.fill(np.asarray(value, dtype=template.dtype))
    return ary


@lru_cache(maxsize=16)
def _get_from_meshmode_simplex_bernstein_indices(dim, degree):
    dim, deg = int(dim), int(degree)
    if dim not in (2, 3):
        raise NotImplementedError
    idx = (
        [(a0, a1, deg - a0 - a1) for a0 in range(deg + 1)
         for a1 in range(deg + 1 - a0)]
        if dim == 2 else [
            (a0, a1, a2, deg - a0 - a1 - a2)
            for a0 in range(deg + 1)
            for a1 in range(deg + 1 - a0)
            for a2 in range(deg + 1 - a0 - a1)
        ]
    )
    return np.asarray(idx, dtype=np.int32)


def _get_from_meshmode_simplex_bernstein_coefficients(bernstein_indices, dtype):
    if len(bernstein_indices) == 0:
        return np.empty(0, dtype=dtype)
    dfact = math.factorial(int(np.sum(bernstein_indices[0])))
    return np.asarray(
        [
            dfact / math.prod(math.factorial(int(e)) for e in a)
            for a in bernstein_indices
        ],
        dtype=dtype,
    )


def _map_to_simplex_barycentric(points, simplex_vertices):
    pts, v = np.asarray(points), np.asarray(simplex_vertices)
    v0 = v[:, 0:1]
    rest = np.linalg.solve(v[:, 1:] - v0, pts - v0)
    return np.ascontiguousarray(
        np.vstack([1.0 - np.sum(rest, axis=0, keepdims=True), rest])
    )
