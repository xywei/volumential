# SPDX-License-Identifier: MIT
"""Target classification, ``AreaQuery`` routing, and field interpolation."""

from __future__ import annotations

import warnings
import weakref
from collections.abc import Hashable, Mapping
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
from volumential.source._discretization import _TargetRoutingEntry


if TYPE_CHECKING:
    import pyopencl.array
    from sumpy.kernel import Kernel


def _build_target_routing_from_coords_impl(
    self,
    queue: cl.CommandQueue,
    tgt_coords_host: np.ndarray,
) -> _TargetRoutingEntry:
    """Build classification and ``AreaQuery`` routing for ``(dim, N)`` coords."""
    tree = self._ensure_tree()
    dim = self.ambient_dim
    n_targets = int(tgt_coords_host.shape[1])

    root_min = np.asarray(self._boxtree.root_vertex, dtype=np.float64)
    root_max = root_min + float(self._boxtree.root_extent)
    tol = float(_compute_interpolation_lookup_tol(tree))

    in_box_mask = np.all(
        (tgt_coords_host >= root_min[:, None] - tol)
        & (tgt_coords_host <= root_max[:, None] + tol),
        axis=0,
    )
    in_box_indices = np.flatnonzero(in_box_mask).astype(np.int32)
    out_box_indices = np.flatnonzero(~in_box_mask).astype(np.int32)

    def _upload_coords(pts: np.ndarray) -> Any:
        return obj_array_1d(
            [
                cla.to_device(
                    queue, np.array(pts[ax], dtype=tree.coord_dtype, copy=True)
                )
                for ax in range(dim)
            ]
        )

    in_box_coords_dev = area_starts_dev = area_lists_dev = None
    if in_box_indices.size > 0:
        from boxtree.area_query import AreaQueryBuilder
        from boxtree.array_context import (
            PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
        )

        in_box_coords_dev = _upload_coords(tgt_coords_host[:, in_box_indices])
        radii_dev = cla.to_device(
            queue, np.full(in_box_indices.size, tol, dtype=tree.coord_dtype)
        )
        bt_actx = BoxtreePyOpenCLArrayContext(queue)
        area_query, evt = AreaQueryBuilder(bt_actx)(
            bt_actx, tree, in_box_coords_dev, radii_dev
        )
        if evt is not None:
            evt.wait()
        area_starts_dev = area_query.leaves_near_ball_starts
        area_lists_dev = area_query.leaves_near_ball_lists

    out_box_coords_dev = None
    near_boundary_out_box = False
    min_out_dist = float("inf")
    if out_box_indices.size > 0:
        out_pts = tgt_coords_host[:, out_box_indices]
        out_box_coords_dev = _upload_coords(out_pts)
        dists = np.linalg.norm(
            np.maximum(0.0, root_min[:, None] - out_pts)
            + np.maximum(0.0, out_pts - root_max[:, None]),
            axis=0,
        )
        min_out_dist = float(np.min(dists))
        _, max_lev = self._active_leaf_level_range()
        near_boundary_out_box = min_out_dist < float(
            self._boxtree.root_extent
        ) * (0.5**max_lev)

    return _TargetRoutingEntry(
        n_targets=n_targets,
        in_box_indices=in_box_indices,
        out_box_indices=out_box_indices,
        in_box_indices_dev=(
            cla.to_device(queue, in_box_indices) if in_box_indices.size else None
        ),
        out_box_indices_dev=(
            cla.to_device(queue, out_box_indices)
            if out_box_indices.size
            else None
        ),
        in_box_coords_dev=in_box_coords_dev,
        out_box_coords_dev=out_box_coords_dev,
        area_starts_dev=area_starts_dev,
        area_lists_dev=area_lists_dev,
        near_boundary_out_box=near_boundary_out_box,
        min_out_dist=min_out_dist,
    )



def _get_target_routing_impl(
    self,
    actx: PyOpenCLArrayContext,
    target_key: Hashable,
    target_or_discr: Any,
) -> _TargetRoutingEntry:
    """Classify non-self target points into ``in_box`` and ``out_box`` and
    cache the ``AreaQuery`` lookup for immutable
    :class:`~meshmode.discretization.Discretization` targets.
    """
    is_cacheable = isinstance(target_or_discr, Discretization)
    cache_key = id(target_or_discr)
    if is_cacheable:
        cached = self._target_routing_cache.get(cache_key)
        if cached is not None:
            cached_ref, cached_entry = cached
            if cached_ref() is target_or_discr:
                return cached_entry

    queue = actx.queue
    tgt_coords_host = np.stack(
        [
            to_host(queue, flatten(coord, actx))
            for coord in target_or_discr.nodes()
        ],
        axis=0,
    )
    entry = self._build_target_routing_from_coords(queue, tgt_coords_host)
    if is_cacheable:
        def _evict(
            _ref: weakref.ref[Any],
            _k: int = cache_key,
        ) -> None:
            cur = self._target_routing_cache.get(_k)
            if cur is not None and cur[0] is _ref:
                self._target_routing_cache.pop(_k, None)

        self._target_routing_cache[cache_key] = (
            weakref.ref(target_or_discr, _evict),
            entry,
        )
    return entry



def _extract_target_coords_host_impl(
    self, actx: PyOpenCLArrayContext, targets: Any
) -> np.ndarray:
    """Extract ``(dim, N)`` host target coordinates from *targets*."""
    queue, dim = actx.queue, self.ambient_dim
    if isinstance(targets, cla.Array) or (
        isinstance(targets, np.ndarray) and targets.dtype != object
    ):
        raw = to_host(queue, targets) if isinstance(targets, cla.Array) else (
            targets
        )
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != dim:
            raise ValueError(
                f"targets array must have shape ({dim}, N), got {arr.shape}"
            )
        return arr
    if (
        isinstance(targets, np.ndarray) and targets.dtype == object
    ) or isinstance(targets, (list, tuple)):
        comps = list(targets)
        if len(comps) != dim:
            raise ValueError(
                f"targets sequence must have length {dim}, got {len(comps)}"
            )
        host_comps = [
            np.asarray(to_host(queue, c), dtype=np.float64) for c in comps
        ]
        if any(c.ndim != 1 for c in host_comps):
            raise ValueError(
                "each coordinate entry in targets must be a 1D array"
            )
        n_pts = host_comps[0].shape[0]
        if any(c.shape[0] != n_pts for c in host_comps):
            raise ValueError(
                "all coordinate arrays in targets must have equal length"
            )
        return np.stack(host_comps, axis=0)
    raise TypeError(
        "targets must be a Discretization, PointsTarget, (dim, N) array, "
        f"or sequence of coordinate arrays; got {type(targets).__name__}"
    )



def _interpolate_impl(
    self,
    actx: PyOpenCLArrayContext,
    field: Any,
    targets: Any,
) -> Any:
    """Interpolate a box-node field onto arbitrary interior *targets*.

    Uses tensor-product barycentric Lagrange interpolation on each leaf box
    via cached :mod:`boxtree` ``AreaQuery`` lookups.

    Parameters
    ----------
    actx:
        :class:`~arraycontext.PyOpenCLArrayContext` owning the OpenCL queue.
    field:
        Scalar :class:`~meshmode.dof_array.DOFArray` on ``density_discr``,
        flat 1D boxtree-ordered array (:class:`pyopencl.array.Array` or
        :class:`numpy.ndarray`), or an object array of multiple components.
    targets:
        Evaluation targets: a ``(dim, N)`` NumPy or PyOpenCL coordinate
        array, a sequence / ``obj_array_1d`` of *dim* 1D coordinate arrays,
        a :class:`~pytential.target.PointsTarget`, or a
        :class:`~meshmode.discretization.Discretization`.

    Returns
    -------
    Any
        A :class:`~meshmode.dof_array.DOFArray` when *targets* is a
        :class:`~meshmode.discretization.Discretization`, otherwise a 1D
        :class:`pyopencl.array.Array` on ``actx.queue``.  For object-array
        *field* inputs, returns a matching object array of interpolated
        components.
    """
    is_obj_field = isinstance(field, np.ndarray) and field.dtype == object
    flat_components = (
        [self._coerce_boxtree_field(actx, comp) for comp in field.flat]
        if is_obj_field
        else [self._coerce_boxtree_field(actx, field)]
    )
    if targets is self.density_discr:
        outputs: list[Any] = [
            self.dof_from_boxtree(actx, comp) for comp in flat_components
        ]
    else:
        is_discr = isinstance(targets, Discretization)
        routing = (
            self._get_target_routing(actx, ("interpolate", id(targets)), targets)
            if hasattr(targets, "nodes") and callable(targets.nodes)
            else self._build_target_routing_from_coords(
                actx.queue, self._extract_target_coords_host(actx, targets)
            )
        )
        if routing.out_box_indices.size > 0:
            raise ValueError(
                "VolumePotentialSource.interpolate requires all targets to "
                "lie inside the volume bounding box; "
                f"{routing.out_box_indices.size} of {routing.n_targets} "
                "target(s) lie outside."
            )

        queue = actx.queue
        tree, trav = self._ensure_tree_and_traversal()
        outputs = []
        for comp in flat_components:
            interp_dtype = np.result_type(comp.dtype, self.real_dtype)
            if routing.n_targets == 0:
                interp_dev = cla.empty(queue, 0, dtype=interp_dtype)
            else:
                if np.dtype(comp.dtype) == interp_dtype:
                    comp_in = comp
                elif np.dtype(comp.dtype) == np.bool_:
                    comp_in = cla.to_device(
                        queue,
                        np.ascontiguousarray(
                            to_host(queue, comp), dtype=interp_dtype
                        ),
                    )
                else:
                    comp_in = comp.astype(interp_dtype, queue=queue)
                interp_dev = self._interpolate_in_box(
                    queue, tree, trav, routing, comp_in, interp_dtype
                )
            outputs.append(
                self._unflatten_flat_dof(actx, targets, interp_dev)
                if is_discr
                else interp_dev
            )

    if is_obj_field:
        out_arr = np.empty(field.shape, dtype=object)
        for idx, val in enumerate(outputs):
            out_arr.flat[idx] = val
        return out_arr
    return outputs[0]



def _eval_target_from_boxtree_impl(
    self,
    actx: PyOpenCLArrayContext,
    target_key: Hashable,
    target_or_discr: Any,
    target_kernel: Kernel,
    source_kernels: tuple[Kernel, ...],
    pot_boxtree: pyopencl.array.Array,
    densities_boxtree: list[pyopencl.array.Array],
    kernel_args: Mapping[str, Any],
) -> Any:
    """Route a solved boxtree potential to *target_or_discr*."""
    if target_or_discr is self.density_discr:
        return self.dof_from_boxtree(actx, pot_boxtree)

    queue = actx.queue
    tree, trav = self._ensure_tree_and_traversal()
    routing = self._get_target_routing(actx, target_key, target_or_discr)

    in_pot_dev = (
        self._interpolate_in_box(
            queue, tree, trav, routing, pot_boxtree, np.dtype(pot_boxtree.dtype)
        )
        if routing.in_box_indices.size > 0
        else None
    )
    out_pot_dev: pyopencl.array.Array | None = None
    if routing.out_box_indices.size > 0:
        if routing.near_boundary_out_box:
            warnings.warn(
                "One or more exterior (out_box) targets lie within one leaf "
                "box width of the volume bounding box (min distance "
                f"{routing.min_out_dist:.3e}); smooth point quadrature may "
                "lose accuracy near the box boundary. Consider enlarging "
                "the bounding box.",
                UserWarning,
                stacklevel=3,
            )
        p2p = self.get_p2p(
            actx,
            target_kernels=(target_kernel,),
            source_kernels=source_kernels,
        )
        p2p_out = p2p(
            actx,
            targets=obj_array_1d(
                [to_tagged_cl_array(c) for c in routing.out_box_coords_dev]
            ),
            sources=obj_array_1d(
                [to_tagged_cl_array(c) for c in self._q_points_dev]
            ),
            strength=[
                to_tagged_cl_array(d * self._q_weights_dev)
                for d in densities_boxtree
            ],
            **kernel_args,
        )
        out_pot_dev = to_device(queue, p2p_out[0], contiguous=True)

    if routing.out_box_indices.size == 0:
        assert in_pot_dev is not None
        flat_result = in_pot_dev
    elif routing.in_box_indices.size == 0:
        assert out_pot_dev is not None
        flat_result = out_pot_dev
    else:
        assert in_pot_dev is not None and out_pot_dev is not None
        assert routing.in_box_indices_dev is not None
        assert routing.out_box_indices_dev is not None
        result_dtype = np.result_type(in_pot_dev.dtype, out_pot_dev.dtype)
        in_cast = (
            in_pot_dev
            if np.dtype(in_pot_dev.dtype) == result_dtype
            else in_pot_dev.astype(result_dtype, queue=queue)
        )
        out_cast = (
            out_pot_dev
            if np.dtype(out_pot_dev.dtype) == result_dtype
            else out_pot_dev.astype(result_dtype, queue=queue)
        )
        flat_result = cla.empty(queue, routing.n_targets, dtype=result_dtype)
        _, evt_in = scatter_boxes(
            queue, in_cast, routing.in_box_indices_dev, flat_result,
            accumulate=False,
        )
        _, evt_out = scatter_boxes(
            queue, out_cast, routing.out_box_indices_dev, flat_result,
            accumulate=False, wait_for=[evt_in],
        )
        attach_event(flat_result, evt_out)

    if isinstance(target_or_discr, Discretization):
        return self._unflatten_flat_dof(actx, target_or_discr, flat_result)
    return to_tagged_cl_array(flat_result)

