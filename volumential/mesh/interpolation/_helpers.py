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

def _require_actx_cls(mod_name: str, extra: str) -> Any:
    try:
        return importlib.import_module(mod_name).PyOpenCLArrayContext
    except ImportError as exc:
        raise ImportError(
            f"Interpolation requires {mod_name}; install volumential[{extra}]."
        ) from exc

def _require_boxtree_actx_cls() -> Any:
    return _require_actx_cls("boxtree.array_context", "gpu")

def _require_meshmode_actx_cls() -> Any:
    return _require_actx_cls("meshmode.array_context", "inducer")

def _as_meshmode_actx(actx):
    cl, _ = _require_pyopencl()
    cls = _require_meshmode_actx_cls()
    if isinstance(actx, cls):
        return actx
    if isinstance(actx, cl.CommandQueue):
        warn("Command queue passed to interpolator; supply an array context.",
             stacklevel=3)
        return cls(actx)
    raise ValueError

def _get_boxtree_actx(ctx):
    cl, _ = _require_pyopencl()
    cls = _require_boxtree_actx_cls()
    if isinstance(ctx, cls):
        return ctx
    if isinstance(ctx, cl.CommandQueue):
        return cls(ctx)
    if isinstance(ctx, cl.Context):
        return cls(cl.CommandQueue(ctx))
    if hasattr(ctx, "queue"):
        return cls(ctx.queue)
    raise TypeError(f"unsupported context type: {type(ctx).__name__}")

def _stack_axis_arrays_device(q, axes_arrays, dt):
    cl, cla = _require_pyopencl()
    dim, n = len(axes_arrays), len(axes_arrays[0])
    out = cla.empty(q, (dim, n), dtype=dt)
    if n > 0:
        row_bytes = n * out.dtype.itemsize
        for ax in range(dim):
            a = to_device(q, axes_arrays[ax], dtype=dt, contiguous=True)
            evt = cl.enqueue_copy(
                q, out.base_data, a.base_data,
                dst_offset=out.offset + ax * row_bytes,
                src_offset=a.offset, byte_count=row_bytes,
                wait_for=[*a.events, *out.events],
            )
            out.add_event(evt)
    return out

def _prepare_box_centers_device(q, bc, dim: int, nb: int, cdt):
    tdt = np.dtype(cdt)
    if _is_cl_array(bc) and bc.context == q.context:
        if bc.shape == (dim, nb):
            return to_device(q, bc, dtype=tdt, contiguous=True)
        pk, _ = copy_2d_contiguous(q, bc[:dim, :nb])
        return pk if np.dtype(pk.dtype) == tdt else pk.astype(tdt, queue=q)
    return to_device(q, np.ascontiguousarray(to_host(q, bc)[:dim, :nb], tdt))

def _tree_lookup_tol(tree, tol, *, floor_ext: bool = False) -> float:
    ext = float(abs(getattr(tree, "root_extent", 1.0)))
    ext = 1.0 if (not np.isfinite(ext) or ext == 0.0) else ext
    rel = (
        64.0 * float(np.finfo(np.dtype(tree.coord_dtype)).eps)
        * (max(1.0, ext) if floor_ext else ext)
    )
    cap = 0.25 * ext / (1 << max(int(getattr(tree, "nlevels", 1)) - 1, 0))
    if floor_ext:
        return max(float(tol), min(rel, cap) if cap > 0 else rel)
    t = max(float(tol), rel)
    return min(t, cap) if cap > 0 else t


def _compute_leaves_to_nodes_lookup_tol(tree, tol):
    return _tree_lookup_tol(tree, tol, floor_ext=True)

def _count_missing_nodes_from_leaf_starts(leaf_starts, q):
    _, cla = _require_pyopencl()
    if hasattr(leaf_starts, "with_queue"):
        leaf_starts = leaf_starts.with_queue(q)
    if len(leaf_starts) <= 1:
        return 0
    return int(cla.sum(((leaf_starts[1:] - leaf_starts[:-1]) == 0).astype(
        np.int32
    )).get(q))

def _make_constant_array(q, tmpl, val):
    a = _require_pyopencl()[1].empty(q, tmpl.shape, dtype=tmpl.dtype)
    a.fill(np.asarray(val, dtype=tmpl.dtype))
    return a

@lru_cache(maxsize=16)
def _get_from_meshmode_simplex_bernstein_indices(dim, degree):
    dim, deg = int(dim), int(degree)
    if dim not in (2, 3):
        raise NotImplementedError
    idx = ([(a, b, deg - a - b) for a in range(deg + 1)
            for b in range(deg + 1 - a)] if dim == 2 else
           [(a, b, c, deg - a - b - c) for a in range(deg + 1)
            for b in range(deg + 1 - a) for c in range(deg + 1 - a - b)])
    return np.asarray(idx, np.int32)

def _get_from_meshmode_simplex_bernstein_coefficients(bi, dt):
    if len(bi) == 0:
        return np.empty(0, dtype=dt)
    df = math.factorial(int(np.sum(bi[0])))
    return np.asarray([df / math.prod(math.factorial(int(e)) for e in a)
                       for a in bi], dtype=dt)

def _map_to_simplex_barycentric(pts, verts):
    p, v = np.asarray(pts), np.asarray(verts)
    rest = np.linalg.solve(v[:, 1:] - v[:, 0:1], p - v[:, 0:1])
    return np.ascontiguousarray(np.vstack([1.0 - np.sum(rest, 0, keepdims=True),
                                           rest]))
