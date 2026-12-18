# SPDX-License-Identifier: MIT
"""Box mesh generation and box/particle layout validation.

Combines uniform/adaptive box-tree mesh generation on top of :mod:`boxtree` with
the box-local particle layout validation helpers assumed by near-field table
evaluation.
"""

from __future__ import annotations

import logging

import numpy as np
import pyopencl as cl
import pyopencl.array
from boxtree import (  # noqa: F401
    make_tree_of_boxes_root,
    refine_and_coarsen_tree_of_boxes,
    uniformly_refine_tree_of_boxes,
)
from modepy import LegendreGaussQuadrature
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import (
    _array_layout_cache_token,  # noqa: F401
    create_fp64_context,
)
from volumential._runtime.tensor_ops import count_indexed_mismatch, modulo_int
from volumential.mesh.tree import (
    BoxTree,
    QuadratureOnBoxTree,
    build_particle_tree_from_box_tree,
)

logger = logging.getLogger(__name__)


# {{{ Box mesh generators


class MeshGenBase:
    """Base class for box-tree mesh generation with Gauss-Legendre quadrature."""

    _target_dim: int | None = None

    def __init__(
        self,
        degree: int | None = None,
        nlevels: int = 1,
        a=-1,
        b=1,
        queue: cl.CommandQueue | None = None,
        *,
        q_order: int | None = None,
    ) -> None:
        if degree is not None and q_order is not None:
            raise TypeError(
                "MeshGenBase.__init__() received both 'degree' and 'q_order'"
            )
        resolved_degree = q_order if degree is None else degree
        if resolved_degree is None:
            raise TypeError(
                "MeshGenBase.__init__() missing required argument: "
                "'degree' (or 'q_order')"
            )
        if resolved_degree <= 0:
            raise ValueError(f"degree/q_order must be positive, got {resolved_degree!r}")
        if nlevels <= 0:
            raise ValueError(f"nlevels must be positive, got {nlevels!r}")
        self.degree = int(resolved_degree)
        self.quadrature_formula = LegendreGaussQuadrature(
            self.degree - 1, force_dim_axis=True
        )
        self.nlevels = int(nlevels)

        self.bound_a = np.array([a]).flatten()
        self.bound_b = np.array([b]).flatten()
        assert len(self.bound_a) == len(self.bound_b) and np.all(self.bound_a < self.bound_b)

        self.dim = len(self.bound_a)
        self.root_vertex = self.bound_a
        self.root_extent = np.max(self.bound_b - self.bound_a)
        self.queue = cl.CommandQueue(create_fp64_context()) if queue is None else queue

        self.dimension_specific_setup()
        self.n_q_points = self.degree**self.dim

        self.boxtree = BoxTree()
        self.boxtree.generate_uniform_boxtree(
            self.queue,
            nlevels=self.nlevels,
            root_extent=self.root_extent,
            root_vertex=self.root_vertex,
        )
        self.quadrature = QuadratureOnBoxTree(self.boxtree, self.quadrature_formula)

    @property
    def q_order(self) -> int:
        """Number of 1D Gauss-Legendre quadrature nodes per box axis (alias for ``degree``)."""
        return self.degree

    @property
    def leaf_boxes(self) -> np.ndarray:
        """1D integer array of leaf box IDs."""
        return self.boxtree.leaf_boxes

    @property
    def leaf_levels(self) -> np.ndarray:
        """1D integer array of refinement levels for each leaf box."""
        return self.boxtree.leaf_levels

    @property
    def leaf_centers(self) -> np.ndarray:
        """``(dim, n_leaves)`` float64 array of leaf box centers."""
        return self.boxtree.leaf_centers

    @property
    def leaf_extents(self) -> np.ndarray:
        """1D float64 array of side lengths for each leaf box."""
        return self.boxtree.leaf_extents

    def _leaf_boxes(self) -> np.ndarray:
        return self.leaf_boxes

    def _leaf_levels(self) -> np.ndarray:
        return self.leaf_levels

    def _leaf_centers(self) -> np.ndarray:
        return self.leaf_centers.T

    def _leaf_side_lengths(self) -> np.ndarray:
        return self.leaf_extents

    def dimension_specific_setup(self) -> None:
        """Promote scalar bounds to ``_target_dim`` or verify existing bounds."""
        if self._target_dim is None:
            return
        if self.dim == 1 and self._target_dim > 1:
            self.dim = self._target_dim
            self.root_vertex = np.zeros(self.dim) + self.bound_a
        else:
            assert self.dim == self._target_dim

    def get_q_points_dev(self):
        """Return the quadrature nodes as device arrays, one per axis."""
        return self.quadrature.get_q_points(self.queue)

    def get_q_points(self) -> np.ndarray:
        """Return the quadrature nodes on the host, shape ``(nnodes, dim)``."""
        return self.quadrature.get_q_points_host()

    def get_q_weights_dev(self):
        """Return the quadrature weights as a device array."""
        return self.quadrature.get_q_weights(self.queue)

    def get_q_weights(self) -> np.ndarray:
        """Return the quadrature weights on the host."""
        return self.quadrature.get_q_weights_host()

    def get_cell_measures_dev(self):
        """Return the per-cell measures as a device array."""
        return self.quadrature.get_cell_measures(self.queue)

    def get_cell_measures(self) -> np.ndarray:
        """Return the per-cell measures on the host."""
        return self.quadrature.get_cell_measures_host()

    def get_cell_centers_dev(self):
        """Return the cell centers as device arrays, one per axis."""
        return self.quadrature.get_cell_centers(self.queue)

    def get_cell_centers(self) -> np.ndarray:
        """Return the cell centers on the host, shape ``(ncells, dim)``."""
        return self.quadrature.get_cell_centers_host()

    def n_cells(self) -> int:
        """Return total box count (leaf and non-leaf) in the underlying boxtree."""
        return self.boxtree.nboxes

    def n_active_cells(self) -> int:
        """Return the number of leaf cells carrying quadrature nodes."""
        return self.boxtree.n_active_boxes

    def update_mesh(
        self,
        criteria,
        top_fraction_of_cells: float,
        bottom_fraction_of_cells: float,
    ) -> None:
        """Refine the highest-criteria cells and coarsen the lowest-criteria ones."""
        criteria = np.asarray(criteria)
        leaf_boxes = self._leaf_boxes()
        if len(criteria) != len(leaf_boxes):
            raise ValueError("criteria must match the number of active cells")
        nleaves = len(leaf_boxes)
        if nleaves == 0:
            return

        refine_count = min(nleaves, int(np.ceil(top_fraction_of_cells * nleaves)))
        coarsen_count = min(nleaves, int(np.floor(bottom_fraction_of_cells * nleaves)))
        refine_flags = np.zeros(self.boxtree.nboxes, dtype=bool)
        coarsen_flags = np.zeros(self.boxtree.nboxes, dtype=bool)
        order = np.argsort(criteria)

        if refine_count:
            refine_flags[leaf_boxes[order[-refine_count:]]] = True

        if coarsen_count:
            leaf_mask = np.zeros(self.boxtree.nboxes, dtype=bool)
            leaf_mask[leaf_boxes] = True
            parent_ids = np.asarray(self.boxtree._tree.box_parent_ids, dtype=np.int64)
            child_ids = np.asarray(self.boxtree._tree.box_child_ids, dtype=np.int64)
            candidates = np.unique(parent_ids[leaf_boxes[order[:coarsen_count]]])
            for pid in candidates[candidates >= 0]:
                siblings = child_ids[:, pid]
                if (
                    not np.any(siblings == 0)
                    and np.all(leaf_mask[siblings])
                    and not np.any(refine_flags[siblings])
                ):
                    coarsen_flags[siblings] = True

        coarsen_flags[refine_flags] = False
        self.boxtree.refine_and_coarsen(
            refine_flags=refine_flags, coarsen_flags=coarsen_flags, error_on_ignored_flags=False
        )

    def print_info(self, logging_func=logger.info) -> None:
        """Report cell and quadrature counts through *logging_func*."""
        logging_func(f"Number of cells: {self.n_cells()}")
        logging_func(f"Number of active cells: {self.n_active_cells()}")
        logging_func(f"Number of quad points per cell: {self.n_q_points}")


def make_uniform_cubic_grid(
    degree: int,
    nlevels: int = 1,
    dim: int = 2,
    queue: cl.CommandQueue | None = None,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, None]:
    """Uniform cubic grid in ``[-1, 1]^dim``."""
    if queue is None:
        queue = cl.CommandQueue(create_fp64_context())
    nlevels = kwargs.get("level", nlevels)
    mesh = {1: MeshGen1D, 2: MeshGen2D, 3: MeshGen3D}[dim](
        degree, nlevels, a=-1, b=1, queue=queue
    )
    return (mesh.get_q_points(), mesh.get_q_weights(), None)


class MeshGen1D(MeshGenBase):
    """Meshgen in 1D."""

    _target_dim = 1


class MeshGen2D(MeshGenBase):
    """Meshgen in 2D."""

    _target_dim = 2


class MeshGen3D(MeshGenBase):
    """Meshgen in 3D."""

    _target_dim = 3


def build_geometry_info(
    ctx,
    queue,
    dim: int,
    q_order: int,
    mesh,
    bbox=None,
    a=None,
    b=None,
    *,
    target_extent_factor: float = 0.0,
):
    """Build particle tree, FMM traversal, quadrature points, and weights for *mesh*."""
    expected_cls = {1: MeshGen1D, 2: MeshGen2D, 3: MeshGen3D}.get(dim)
    if expected_cls is None:
        raise ValueError("only supports 1 <= dim <= 3")
    if not isinstance(mesh, expected_cls):
        raise ValueError(f"expected {expected_cls.__name__} for dim={dim}")

    box_id_dtype = np.dtype(mesh.boxtree._tree.box_id_dtype)
    n_pts_total = int(mesh.n_active_cells()) * int(mesh.n_q_points)
    max_pid = int(np.iinfo(box_id_dtype).max)
    if n_pts_total > max_pid:
        raise OverflowError(
            f"particle count {n_pts_total} ({mesh.n_active_cells()} leaves x "
            f"{mesh.n_q_points} points) exceeds boxtree {box_id_dtype} limit "
            f"({max_pid}); reduce refinement level or quadrature order"
        )

    q_points_host = mesh.get_q_points()
    q_weights_host = mesh.get_q_weights()
    q_points = obj_array_1d(
        [cl.array.to_device(queue, np.ascontiguousarray(q_points_host[:, i])) for i in range(dim)]
    )
    q_weights = cl.array.to_device(queue, q_weights_host)

    _ = (ctx, q_order, bbox, a, b)

    from boxtree.array_context import PyOpenCLArrayContext
    from boxtree.traversal import FMMTraversalBuilder

    actx = PyOpenCLArrayContext(queue)
    tree = build_particle_tree_from_box_tree(
        actx, mesh.boxtree, q_points_host, target_extent_factor=target_extent_factor
    )
    trav, _ = FMMTraversalBuilder(actx)(actx, tree)
    return q_points, q_weights, tree, trav


# }}}


# {{{ Box/particle layout validation for near-field tables


def _compute_box_local_ids(queue, tree, n_q_points: int) -> cl.array.Array:
    """Index of each particle within its own box, in tree particle order."""
    if not getattr(tree, "sources_are_targets", False):
        raise ValueError(
            "table-based near-field evaluation requires sources and targets "
            "to coincide (tree.sources_are_targets=True)"
        )

    n_particles = int(tree.ntargets)
    n_q = int(n_q_points)
    if n_q <= 0:
        raise ValueError(f"n_q_points must be positive, got {n_q_points!r}")
    if n_particles % n_q != 0:
        raise ValueError("particle count is not divisible by box-local quadrature size")

    sorted_ids = tree.sorted_target_ids
    if queue is not None and isinstance(sorted_ids, cl.array.Array):
        local_ids, _ = modulo_int(queue, sorted_ids, n_q, out_dtype=np.int32)
        return local_ids

    sorted_host = sorted_ids.get(queue) if hasattr(sorted_ids, "get") else np.asarray(sorted_ids)
    return cl.array.to_device(queue, np.ascontiguousarray(sorted_host % n_q, dtype=np.int32))


def _validate_table_box_particle_layout(
    queue,
    tree,
    target_boxes,
    source_boxes,
    n_q_points: int,
) -> None:
    """Raise unless every active box holds exactly *n_q_points* particles."""
    n_q = int(n_q_points)
    if queue is not None and isinstance(
        tree.box_target_counts_nonchild, cl.array.Array
    ):
        bad_t = count_indexed_mismatch(
            queue, tree.box_target_counts_nonchild, target_boxes, n_q
        )
        bad_s = count_indexed_mismatch(
            queue, tree.box_target_counts_nonchild, source_boxes, n_q
        )
        if bad_t == 0 and bad_s == 0:
            return

    box_counts = tree.box_target_counts_nonchild.get(queue)

    if hasattr(target_boxes, "get"):
        target_box_ids = target_boxes.get(queue)
    else:
        target_box_ids = np.asarray(target_boxes)

    if hasattr(source_boxes, "get"):
        source_box_ids = source_boxes.get(queue)
    else:
        source_box_ids = np.asarray(source_boxes)

    target_counts = box_counts[target_box_ids]
    source_counts = box_counts[source_box_ids]

    target_ok = np.all(target_counts == n_q)
    source_ok = np.all(source_counts == n_q)
    if target_ok and source_ok:
        return

    bad_target = np.unique(target_counts[target_counts != n_q])
    bad_source = np.unique(source_counts[source_counts != n_q])

    raise ValueError(
        "table-based near-field evaluation requires exactly "
        f"{n_q} quadrature points per active source/target box; "
        f"found target counts {bad_target.tolist()} and source counts "
        f"{bad_source.tolist()}. Build the particle tree from the mesh box-tree "
        "(build_particle_tree_from_box_tree) to preserve per-cell quadrature layout."
    )


def _validate_table_box_particle_layout_cached(
    queue,
    tree,
    target_boxes,
    source_boxes,
    n_q_points: int,
    validation_cache: set | None,
) -> None:
    """Validate the box layout once per distinct ``(boxes, n_q_points)`` triple.

    *validation_cache* is a mutable set owned by the caller; pass ``None`` to
    validate unconditionally.
    """
    if validation_cache is None:
        _validate_table_box_particle_layout(
            queue,
            tree,
            target_boxes,
            source_boxes,
            n_q_points,
        )
        return

    cache_key = (
        _array_layout_cache_token(target_boxes),
        _array_layout_cache_token(source_boxes),
        int(n_q_points),
    )
    if cache_key in validation_cache:
        return

    _validate_table_box_particle_layout(
        queue,
        tree,
        target_boxes,
        source_boxes,
        n_q_points,
    )
    validation_cache.add(cache_key)


# }}}
