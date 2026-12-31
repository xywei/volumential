# SPDX-License-Identifier: MIT
"""Target classification, ``AreaQuery`` routing, and field interpolation."""

from __future__ import annotations

import warnings
import weakref
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from arraycontext import PyOpenCLArrayContext, flatten
from arraycontext.impl.pyopencl.taggable_cl_array import to_tagged_cl_array

import pyopencl as cl
import pyopencl.array as cla
from meshmode.discretization import Discretization
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import attach_event, to_device, to_host
from volumential._runtime.tensor_ops import scatter_boxes
from volumential.mesh.interpolation import _compute_interpolation_lookup_tol


if TYPE_CHECKING:
    import pyopencl.array
    from sumpy.kernel import Kernel


@dataclass(frozen=True)
class _TargetRoutingEntry:
    n_targets: int
    in_box_indices: np.ndarray
    out_box_indices: np.ndarray
    in_box_indices_dev: pyopencl.array.Array | None
    out_box_indices_dev: pyopencl.array.Array | None
    in_box_coords_dev: Any
    out_box_coords_dev: Any
    area_starts_dev: Any
    area_lists_dev: Any
    near_boundary_out_box: bool
    min_out_dist: float

def _build_target_routing_from_coords_impl(
    self, queue: cl.CommandQueue, tgt_coords_host: np.ndarray
) -> _TargetRoutingEntry:
    tree, dim = self._ensure_tree(), self.ambient_dim
    rmin = np.asarray(self._boxtree.root_vertex, dtype=np.float64)
    rmax = rmin + float(self._boxtree.root_extent)
    tol = float(_compute_interpolation_lookup_tol(tree))
    in_m = np.all(
        (tgt_coords_host >= rmin[:, None] - tol)
        & (tgt_coords_host <= rmax[:, None] + tol), axis=0,
    )
    in_i = np.flatnonzero(in_m).astype(np.int32)
    out_i = np.flatnonzero(~in_m).astype(np.int32)

    def _up(pts: np.ndarray) -> Any:
        return obj_array_1d([
            cla.to_device(queue, np.array(pts[a], dtype=tree.coord_dtype, copy=True))
            for a in range(dim)
        ])

    in_c = a_st = a_ls = None
    if in_i.size > 0:
        from boxtree.area_query import AreaQueryBuilder
        from boxtree.array_context import (
            PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
        )

        in_c = _up(tgt_coords_host[:, in_i])
        rad = cla.to_device(queue, np.full(in_i.size, tol, dtype=tree.coord_dtype))
        bt_actx = BoxtreePyOpenCLArrayContext(queue)
        aq, evt = AreaQueryBuilder(bt_actx)(bt_actx, tree, in_c, rad)
        if evt is not None:
            evt.wait()
        a_st, a_ls = aq.leaves_near_ball_starts, aq.leaves_near_ball_lists
    out_c, near_bnd, min_d = None, False, float("inf")
    if out_i.size > 0:
        opts = tgt_coords_host[:, out_i]
        out_c = _up(opts)
        min_d = float(np.min(np.linalg.norm(
            np.maximum(0.0, rmin[:, None] - opts)
            + np.maximum(0.0, opts - rmax[:, None]), axis=0,
        )))
        near_bnd = min_d < float(self._boxtree.root_extent) * (
            0.5 ** self._active_leaf_level_range()[1]
        )
    return _TargetRoutingEntry(
        n_targets=int(tgt_coords_host.shape[1]), in_box_indices=in_i,
        out_box_indices=out_i,
        in_box_indices_dev=cla.to_device(queue, in_i) if in_i.size else None,
        out_box_indices_dev=cla.to_device(queue, out_i) if out_i.size else None,
        in_box_coords_dev=in_c, out_box_coords_dev=out_c,
        area_starts_dev=a_st, area_lists_dev=a_ls,
        near_boundary_out_box=near_bnd, min_out_dist=min_d,
    )

def _get_target_routing_impl(
    self, actx: PyOpenCLArrayContext, target_key: Hashable, target_or_discr: Any
) -> _TargetRoutingEntry:
    is_c, ck = isinstance(target_or_discr, Discretization), id(target_or_discr)
    if is_c:
        cached = self._target_routing_cache.get(ck)
        if cached is not None and cached[0]() is target_or_discr:
            return cached[1]
    q = actx.queue
    coords = np.stack(
        [to_host(q, flatten(c, actx)) for c in target_or_discr.nodes()], axis=0
    )
    entry = self._build_target_routing_from_coords(q, coords)
    if is_c:

        def _evict(_ref: weakref.ref[Any], _k: int = ck) -> None:
            cur = self._target_routing_cache.get(_k)
            if cur is not None and cur[0] is _ref:
                self._target_routing_cache.pop(_k, None)

        self._target_routing_cache[ck] = (
            weakref.ref(target_or_discr, _evict), entry
        )
    return entry

def _extract_target_coords_host_impl(
    self, actx: PyOpenCLArrayContext, targets: Any
) -> np.ndarray:
    q, dim = actx.queue, self.ambient_dim
    if isinstance(targets, cla.Array) or (
        isinstance(targets, np.ndarray) and targets.dtype != object
    ):
        arr = np.asarray(
            to_host(q, targets) if isinstance(targets, cla.Array) else targets,
            dtype=np.float64,
        )
        if arr.ndim != 2 or arr.shape[0] != dim:
            raise ValueError(
                f"targets array must have shape ({dim}, N), got {arr.shape}"
            )
        return arr
    if (
        (isinstance(targets, np.ndarray) and targets.dtype == object)
        or isinstance(targets, (list, tuple))
    ):
        comps = list(targets)
        if len(comps) != dim:
            raise ValueError(
                f"targets sequence must have length {dim}, got {len(comps)}"
            )
        hc = [np.asarray(to_host(q, c), dtype=np.float64) for c in comps]
        if any(c.ndim != 1 for c in hc):
            raise ValueError("each coordinate entry in targets must be a 1D array")
        if any(c.shape[0] != hc[0].shape[0] for c in hc):
            raise ValueError("all coordinate arrays in targets must match length")
        return np.stack(hc, axis=0)
    raise TypeError(
        "targets must be a Discretization, PointsTarget, (dim, N) array, or "
        f"sequence of coordinate arrays; got {type(targets).__name__}"
    )

def _interpolate_impl(
    self, actx: PyOpenCLArrayContext, field: Any, targets: Any
) -> Any:
    """Interpolate a box-node field onto arbitrary interior *targets*."""
    is_obj = isinstance(field, np.ndarray) and field.dtype == object
    comps = [
        self._coerce_boxtree_field(actx, c)
        for c in (field.flat if is_obj else (field,))
    ]
    if targets is self.density_discr:
        outs: list[Any] = [self.dof_from_boxtree(actx, c) for c in comps]
    else:
        is_d = isinstance(targets, Discretization)
        rt = (
            self._get_target_routing(actx, "interpolate", targets)
            if hasattr(targets, "nodes") and callable(targets.nodes)
            else self._build_target_routing_from_coords(
                actx.queue, self._extract_target_coords_host(actx, targets)
            )
        )
        if rt.out_box_indices.size > 0:
            raise ValueError(
                "VolumePotentialSource.interpolate requires all targets to lie "
                f"inside the volume bounding box; {rt.out_box_indices.size} "
                f"of {rt.n_targets} target(s) lie outside."
            )
        q, (tree, trav), outs = actx.queue, self._ensure_tree_and_traversal(), []
        for comp in comps:
            dt = np.result_type(comp.dtype, self.real_dtype)
            if rt.n_targets == 0:
                idev = cla.empty(q, 0, dtype=dt)
            else:
                cin = (
                    comp if np.dtype(comp.dtype) == dt else (
                        cla.to_device(q, np.ascontiguousarray(to_host(q, comp), dt))
                        if np.dtype(comp.dtype) == np.bool_
                        else comp.astype(dt, queue=q)
                    )
                )
                idev = self._interpolate_in_box(q, tree, trav, rt, cin, dt)
            outs.append(
                self._unflatten_flat_dof(actx, targets, idev) if is_d else idev
            )
    if is_obj:
        out_a = np.empty(field.shape, dtype=object)
        for i, val in enumerate(outs):
            out_a.flat[i] = val
        return out_a
    return outs[0]

def _eval_target_from_boxtree_impl(
    self, actx: PyOpenCLArrayContext, target_key: Hashable, target_or_discr: Any,
    target_kernel: Kernel, source_kernels: tuple[Kernel, ...],
    pot_boxtree: pyopencl.array.Array,
    densities_boxtree: list[pyopencl.array.Array], kernel_args: Mapping[str, Any],
) -> Any:
    if target_or_discr is self.density_discr:
        return self.dof_from_boxtree(actx, pot_boxtree)
    q, (tree, trav) = actx.queue, self._ensure_tree_and_traversal()
    rt = self._get_target_routing(actx, target_key, target_or_discr)
    in_p = (
        self._interpolate_in_box(
            q, tree, trav, rt, pot_boxtree, np.dtype(pot_boxtree.dtype)
        ) if rt.in_box_indices.size > 0 else None
    )
    out_p: pyopencl.array.Array | None = None
    if rt.out_box_indices.size > 0:
        if rt.near_boundary_out_box:
            warnings.warn(
                "One or more exterior (out_box) targets lie within one leaf box "
                f"width of the volume bounding box (min distance "
                f"{rt.min_out_dist:.3e}); smooth point quadrature may lose "
                "accuracy near the box boundary. Consider enlarging the "
                "bounding box.",
                UserWarning, stacklevel=3,
            )
        p2p = self.get_p2p(
            actx, target_kernels=(target_kernel,), source_kernels=source_kernels
        )
        t_out = obj_array_1d([to_tagged_cl_array(c) for c in rt.out_box_coords_dev])
        s_in = obj_array_1d([to_tagged_cl_array(c) for c in self._q_points_dev])
        out_p = to_device(
            q,
            p2p(
                actx, targets=t_out, sources=s_in,
                strength=[
                    to_tagged_cl_array(d * self._q_weights_dev)
                    for d in densities_boxtree
                ],
                **kernel_args,
            )[0],
            contiguous=True,
        )
    if rt.out_box_indices.size == 0:
        assert in_p is not None
        flat = in_p
    elif rt.in_box_indices.size == 0:
        assert out_p is not None
        flat = out_p
    else:
        assert in_p is not None and out_p is not None
        in_idx, out_idx = rt.in_box_indices_dev, rt.out_box_indices_dev
        assert in_idx is not None and out_idx is not None
        rdt = np.result_type(in_p.dtype, out_p.dtype)
        in_c = in_p if np.dtype(in_p.dtype) == rdt else in_p.astype(rdt, queue=q)
        out_c = out_p if np.dtype(out_p.dtype) == rdt else out_p.astype(rdt, queue=q)
        flat = cla.empty(q, rt.n_targets, dtype=rdt)
        _, ev = scatter_boxes(q, in_c, in_idx, flat, accumulate=False)
        _, ev = scatter_boxes(
            q, out_c, out_idx, flat, accumulate=False, wait_for=[ev]
        )
        attach_event(flat, ev)
    return (
        self._unflatten_flat_dof(actx, target_or_discr, flat)
        if isinstance(target_or_discr, Discretization)
        else to_tagged_cl_array(flat)
    )
