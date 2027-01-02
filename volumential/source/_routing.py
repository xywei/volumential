# SPDX-License-Identifier: MIT
"""Target classification, ``AreaQuery`` routing, and field interpolation."""

from __future__ import annotations

import warnings
import weakref
from dataclasses import make_dataclass
from typing import Any

import numpy as np
from arraycontext import flatten
from arraycontext.impl.pyopencl.taggable_cl_array import to_tagged_cl_array

import pyopencl.array as cla
from meshmode.discretization import Discretization
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import attach_event, to_device, to_host
from volumential._runtime.tensor_ops import scatter_boxes
from volumential.mesh.interpolation import _compute_interpolation_lookup_tol


_TargetRoutingEntry = make_dataclass(
    "_TargetRoutingEntry",
    ["n_targets", "in_box_indices", "out_box_indices", "in_box_indices_dev",
     "out_box_indices_dev", "in_box_coords_dev", "out_box_coords_dev",
     "area_starts_dev", "area_lists_dev", "near_boundary_out_box", "min_out_dist"],
    frozen=True, module=__name__,
)

def _build_target_routing_from_coords_impl(self, q, tgt_h: np.ndarray) -> Any:
    tree, dim = self._ensure_tree(), self.ambient_dim
    rmin = np.asarray(self._boxtree.root_vertex, np.float64)
    rmax = rmin + float(self._boxtree.root_extent)
    tol = float(_compute_interpolation_lookup_tol(tree))
    in_m = np.all((tgt_h >= rmin[:, None] - tol)
                  & (tgt_h <= rmax[:, None] + tol), axis=0)
    in_i = np.flatnonzero(in_m).astype(np.int32)
    out_i = np.flatnonzero(~in_m).astype(np.int32)

    def _up(pts):
        return obj_array_1d([
            cla.to_device(q, np.array(pts[a], dtype=tree.coord_dtype, copy=True))
            for a in range(dim)
        ])

    in_c = a_st = a_ls = out_c = None
    if in_i.size > 0:
        from boxtree.area_query import AreaQueryBuilder
        from boxtree.array_context import PyOpenCLArrayContext as BtActx

        in_c = _up(tgt_h[:, in_i])
        rad = cla.to_device(q, np.full(in_i.size, tol, dtype=tree.coord_dtype))
        ba = BtActx(q)
        aq, evt = AreaQueryBuilder(ba)(ba, tree, in_c, rad)
        if evt is not None:
            evt.wait()
        a_st, a_ls = aq.leaves_near_ball_starts, aq.leaves_near_ball_lists
    near_bnd, min_d = False, float("inf")
    if out_i.size > 0:
        opts = tgt_h[:, out_i]
        out_c = _up(opts)
        min_d = float(np.min(np.linalg.norm(
            np.maximum(0.0, rmin[:, None] - opts)
            + np.maximum(0.0, opts - rmax[:, None]), axis=0,
        )))
        near_bnd = min_d < float(self._boxtree.root_extent) * (
            0.5 ** self._active_leaf_level_range()[1]
        )
    return _TargetRoutingEntry(
        int(tgt_h.shape[1]), in_i, out_i,
        cla.to_device(q, in_i) if in_i.size else None,
        cla.to_device(q, out_i) if out_i.size else None,
        in_c, out_c, a_st, a_ls, near_bnd, min_d,
    )

def _get_target_routing_impl(self, actx, target_key, target_or_discr) -> Any:
    is_c, ck = isinstance(target_or_discr, Discretization), id(target_or_discr)
    if (is_c and (c := self._target_routing_cache.get(ck)) is not None
            and c[0]() is target_or_discr):
        return c[1]
    q = actx.queue
    coords = np.stack([to_host(q, flatten(c, actx))
                       for c in target_or_discr.nodes()])
    entry = self._build_target_routing_from_coords(q, coords)
    if is_c:
        def _evict(_ref, _k=ck):
            cur = self._target_routing_cache.get(_k)
            if cur is not None and cur[0] is _ref:
                self._target_routing_cache.pop(_k, None)

        self._target_routing_cache[ck] = (
            weakref.ref(target_or_discr, _evict), entry
        )
    return entry

def _extract_target_coords_host_impl(self, actx, targets) -> np.ndarray:
    q, dim = actx.queue, self.ambient_dim
    if isinstance(targets, cla.Array) or (
        isinstance(targets, np.ndarray) and targets.dtype != object
    ):
        a = np.asarray(to_host(q, targets) if isinstance(targets, cla.Array)
                       else targets, np.float64)
        if a.ndim != 2 or a.shape[0] != dim:
            raise ValueError(f"targets must have shape ({dim}, N), got {a.shape}")
        return a
    if ((isinstance(targets, np.ndarray) and targets.dtype == object)
            or isinstance(targets, (list, tuple))):
        cs = list(targets)
        if len(cs) != dim:
            raise ValueError(f"targets sequence length {len(cs)} != {dim}")
        hc = [np.asarray(to_host(q, c), np.float64) for c in cs]
        if any(c.ndim != 1 or c.shape[0] != hc[0].shape[0] for c in hc):
            raise ValueError("targets entries must be 1D arrays of equal length")
        return np.stack(hc, axis=0)
    raise TypeError(f"unsupported targets type: {type(targets).__name__}")

def _interpolate_impl(self, actx, field, targets) -> Any:
    """Interpolate a box-node field onto arbitrary interior *targets*."""
    is_obj = isinstance(field, np.ndarray) and field.dtype == object
    comps = [self._coerce_boxtree_field(actx, c)
             for c in (field.flat if is_obj else (field,))]
    if targets is self.density_discr:
        outs = [self.dof_from_boxtree(actx, c) for c in comps]
    else:
        is_d = isinstance(targets, Discretization)
        rt = (self._get_target_routing(actx, "interpolate", targets)
              if callable(getattr(targets, "nodes", None))
              else self._build_target_routing_from_coords(
                  actx.queue, self._extract_target_coords_host(actx, targets)))
        if rt.out_box_indices.size > 0:
            raise ValueError(
                "interpolate requires all targets to lie inside the volume "
                f"bounding box; {rt.out_box_indices.size}/{rt.n_targets} lie "
                "outside."
            )
        q, (tree, trav), outs = actx.queue, self._ensure_tree_and_traversal(), []
        for comp in comps:
            dt = np.result_type(comp.dtype, self.real_dtype)
            if rt.n_targets == 0:
                idev = cla.empty(q, 0, dtype=dt)
            else:
                cin = (comp if np.dtype(comp.dtype) == dt else (
                    cla.to_device(q, np.ascontiguousarray(to_host(q, comp), dt))
                    if np.dtype(comp.dtype) == np.bool_
                    else comp.astype(dt, queue=q)))
                idev = self._interpolate_in_box(q, tree, trav, rt, cin, dt)
            outs.append(
                self._unflatten_flat_dof(actx, targets, idev) if is_d else idev
            )
    if is_obj:
        out_a = np.empty(field.shape, dtype=object)
        for i, v in enumerate(outs):
            out_a.flat[i] = v
        return out_a
    return outs[0]

def _eval_target_from_boxtree_impl(
    self, actx, target_key, target_or_discr, target_kernel, source_kernels,
    pot_boxtree, densities_boxtree, kernel_args,
) -> Any:
    if target_or_discr is self.density_discr:
        return self.dof_from_boxtree(actx, pot_boxtree)
    q, (tree, trav) = actx.queue, self._ensure_tree_and_traversal()
    rt = self._get_target_routing(actx, target_key, target_or_discr)
    in_p = (self._interpolate_in_box(
        q, tree, trav, rt, pot_boxtree, np.dtype(pot_boxtree.dtype)
    ) if rt.in_box_indices.size > 0 else None)
    out_p = None
    if rt.out_box_indices.size > 0:
        if rt.near_boundary_out_box:
            warnings.warn(
                f"Exterior targets within one leaf box width (min_dist="
                f"{rt.min_out_dist:.3e}); smooth quadrature may lose accuracy.",
                UserWarning, stacklevel=3,
            )
        p2p = self.get_p2p(actx, target_kernels=(target_kernel,),
                           source_kernels=source_kernels)
        t_out = obj_array_1d([to_tagged_cl_array(c) for c in rt.out_box_coords_dev])
        s_in = obj_array_1d([to_tagged_cl_array(c) for c in self._q_points_dev])
        out_p = to_device(q, p2p(
            actx, targets=t_out, sources=s_in,
            strength=[to_tagged_cl_array(d * self._q_weights_dev)
                      for d in densities_boxtree], **kernel_args,
        )[0], contiguous=True)
    if rt.out_box_indices.size == 0:
        flat = in_p
    elif rt.in_box_indices.size == 0:
        flat = out_p
    else:
        assert in_p is not None and out_p is not None
        rdt = np.result_type(in_p.dtype, out_p.dtype)
        in_c = in_p if np.dtype(in_p.dtype) == rdt else in_p.astype(rdt, queue=q)
        out_c = out_p if np.dtype(out_p.dtype) == rdt else out_p.astype(rdt, queue=q)
        flat = cla.empty(q, rt.n_targets, dtype=rdt)
        _, ev = scatter_boxes(q, in_c, rt.in_box_indices_dev, flat, accumulate=False)
        _, ev = scatter_boxes(q, out_c, rt.out_box_indices_dev, flat,
                              accumulate=False, wait_for=[ev])
        attach_event(flat, ev)
    return (self._unflatten_flat_dof(actx, target_or_discr, flat)
            if isinstance(target_or_discr, Discretization)
            else to_tagged_cl_array(flat))
