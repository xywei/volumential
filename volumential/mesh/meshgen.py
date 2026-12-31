# SPDX-License-Identifier: MIT
"""Box mesh generation and box/particle layout validation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from modepy import LegendreGaussQuadrature
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import (
    _array_layout_cache_token,  # noqa: F401
    _weak_set_add,
    create_fp64_context,
)
from volumential._runtime.tensor_ops import count_indexed_mismatch, modulo_int
from volumential.mesh._tree_kernels import (
    _is_cl_array,
    _require_boxtree,
    _require_pyopencl,
)
from volumential.mesh.tree import (
    BoxTree,
    QuadratureOnBoxTree,
    build_particle_tree_from_box_tree,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

logger = logging.getLogger(__name__)
_BOXTREE_LAZY_EXPORTS = frozenset({
    "make_tree_of_boxes_root",
    "refine_and_coarsen_tree_of_boxes",
    "uniformly_refine_tree_of_boxes",
})

def __getattr__(name: str) -> Any:
    """Lazily resolve optional ``boxtree`` re-exports."""
    if name in _BOXTREE_LAZY_EXPORTS:
        val = getattr(_require_boxtree(), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class MeshGenBase:
    """Base class for box-tree mesh generation with Gauss-Legendre quadrature."""

    _target_dim: int | None = None

    def __init__(
        self, degree: int | None = None, nlevels: int = 1, a=-1, b=1,
        queue: cl.CommandQueue | None = None, *, q_order: int | None = None,
    ) -> None:
        if degree is not None and q_order is not None:
            raise TypeError(
                "MeshGenBase.__init__() received both 'degree' and 'q_order'"
            )
        if (resolved := q_order if degree is None else degree) is None:
            raise TypeError(
                "MeshGenBase.__init__() missing required argument: "
                "'degree' (or 'q_order')"
            )
        if resolved <= 0:
            raise ValueError(f"degree/q_order must be positive, got {resolved!r}")
        if nlevels <= 0:
            raise ValueError(f"nlevels must be positive, got {nlevels!r}")
        self.degree, self.nlevels = int(resolved), int(nlevels)
        self.quadrature_formula = LegendreGaussQuadrature(
            self.degree - 1, force_dim_axis=True
        )
        self.bound_a, self.bound_b = np.array([a]).flatten(), np.array([b]).flatten()
        assert len(self.bound_a) == len(self.bound_b) and np.all(
            self.bound_a < self.bound_b
        )
        self.dim, self.root_vertex = len(self.bound_a), self.bound_a
        self.root_extent = np.max(self.bound_b - self.bound_a)
        self.queue = (
            _require_pyopencl()[0].CommandQueue(create_fp64_context())
            if queue is None else queue
        )
        self.dimension_specific_setup()
        self.n_q_points = self.degree**self.dim
        self.boxtree = BoxTree()
        self.boxtree.generate_uniform_boxtree(
            self.queue, nlevels=self.nlevels,
            root_extent=self.root_extent, root_vertex=self.root_vertex,
        )
        self.quadrature = QuadratureOnBoxTree(self.boxtree, self.quadrature_formula)

    @property
    def q_order(self) -> int:
        """Number of 1D Gauss-Legendre quadrature nodes per box axis."""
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

    def _leaf_boxes(self) -> np.ndarray: return self.leaf_boxes
    def _leaf_levels(self) -> np.ndarray: return self.leaf_levels
    def _leaf_centers(self) -> np.ndarray: return self.leaf_centers.T
    def _leaf_side_lengths(self) -> np.ndarray: return self.leaf_extents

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
        self, criteria, top_fraction_of_cells: float, bottom_fraction_of_cells: float
    ) -> None:
        """Refine the highest-criteria cells and coarsen the lowest-criteria ones."""
        criteria, leaves = np.asarray(criteria), self.leaf_boxes
        if len(criteria) != len(leaves):
            raise ValueError("criteria must match the number of active cells")
        if (nl := len(leaves)) == 0:
            return
        rc = min(nl, int(np.ceil(top_fraction_of_cells * nl)))
        cc = min(nl, int(np.floor(bottom_fraction_of_cells * nl)))
        rf = np.zeros(self.boxtree.nboxes, dtype=bool)
        cf = np.zeros(self.boxtree.nboxes, dtype=bool)
        order = np.argsort(criteria)
        if rc:
            rf[leaves[order[-rc:]]] = True
        if cc:
            lm = np.zeros(self.boxtree.nboxes, dtype=bool)
            lm[leaves] = True
            pids = np.asarray(self.boxtree._tree.box_parent_ids, np.int64)
            cids = np.asarray(self.boxtree._tree.box_child_ids, np.int64)
            for pid in np.unique(pids[leaves[order[:cc]]]):
                if pid >= 0:
                    sb = cids[:, pid]
                    if (
                        not np.any(sb == 0) and np.all(lm[sb])
                        and not np.any(rf[sb])
                    ):
                        cf[sb] = True
        cf[rf] = False
        self.boxtree.refine_and_coarsen(
            refine_flags=rf, coarsen_flags=cf, error_on_ignored_flags=False
        )

    def print_info(self, logging_func=logger.info) -> None:
        """Report cell and quadrature counts through *logging_func*."""
        logging_func(f"Number of cells: {self.n_cells()}")
        logging_func(f"Number of active cells: {self.n_active_cells()}")
        logging_func(f"Number of quad points per cell: {self.n_q_points}")

class MeshGen1D(MeshGenBase):
    """Meshgen in 1D."""

    _target_dim = 1

class MeshGen2D(MeshGenBase):
    """Meshgen in 2D."""

    _target_dim = 2

class MeshGen3D(MeshGenBase):
    """Meshgen in 3D."""

    _target_dim = 3

def make_uniform_cubic_grid(
    degree: int, nlevels: int = 1, dim: int = 2,
    queue: cl.CommandQueue | None = None, **kwargs,
) -> tuple[np.ndarray, np.ndarray, None]:
    """Uniform cubic grid in ``[-1, 1]^dim``."""
    if queue is None:
        queue = _require_pyopencl()[0].CommandQueue(create_fp64_context())
    mesh = {1: MeshGen1D, 2: MeshGen2D, 3: MeshGen3D}[dim](
        degree, kwargs.get("level", nlevels), a=-1, b=1, queue=queue
    )
    return (mesh.get_q_points(), mesh.get_q_weights(), None)

def build_geometry_info(
    ctx, queue, dim: int, q_order: int, mesh, bbox=None, a=None, b=None, *,
    target_extent_factor: float = 0.0,
):
    """Build particle tree, traversal, quadrature points, and weights for *mesh*."""
    if (cls := {1: MeshGen1D, 2: MeshGen2D, 3: MeshGen3D}.get(dim)) is None:
        raise ValueError("only supports 1 <= dim <= 3")
    if not isinstance(mesh, cls):
        raise ValueError(f"expected {cls.__name__} for dim={dim}")
    bid_dt = np.dtype(mesh.boxtree._tree.box_id_dtype)
    n_pts = int(mesh.n_active_cells()) * int(mesh.n_q_points)
    if n_pts > (mp := int(np.iinfo(bid_dt).max)):
        raise OverflowError(
            f"particle count {n_pts} ({mesh.n_active_cells()} leaves x "
            f"{mesh.n_q_points} points) exceeds boxtree {bid_dt} limit ({mp}); "
            "reduce refinement level or quadrature order"
        )
    _, cla = _require_pyopencl()
    qph, qwh = mesh.get_q_points(), mesh.get_q_weights()
    qp = obj_array_1d([
        cla.to_device(queue, np.ascontiguousarray(qph[:, i])) for i in range(dim)
    ])
    _ = (ctx, q_order, bbox, a, b)
    _require_boxtree()
    from boxtree.array_context import PyOpenCLArrayContext
    from boxtree.traversal import FMMTraversalBuilder

    actx = PyOpenCLArrayContext(queue)
    tree = build_particle_tree_from_box_tree(
        actx, mesh.boxtree, qph, target_extent_factor=target_extent_factor
    )
    trav, _ = FMMTraversalBuilder(actx)(actx, tree)
    return qp, cla.to_device(queue, qwh), tree, trav

def _compute_box_local_ids(queue, tree, n_q_points: int) -> pyopencl.array.Array:
    if not getattr(tree, "sources_are_targets", False):
        raise ValueError(
            "table-based near-field evaluation requires sources and targets to "
            "coincide (tree.sources_are_targets=True)"
        )
    n_pts, n_q = int(tree.ntargets), int(n_q_points)
    if n_q <= 0:
        raise ValueError(f"n_q_points must be positive, got {n_q_points!r}")
    if n_pts % n_q != 0:
        raise ValueError(
            "particle count is not divisible by box-local quadrature size"
        )
    sids = tree.sorted_target_ids
    if queue is not None and _is_cl_array(sids):
        return modulo_int(queue, sids, n_q, out_dtype=np.int32)[0]
    sh = sids.get(queue) if hasattr(sids, "get") else np.asarray(sids)
    return _require_pyopencl()[1].to_device(
        queue, np.ascontiguousarray(sh % n_q, dtype=np.int32)
    )

def _validate_table_box_particle_layout(
    queue, tree, target_boxes, source_boxes, n_q_points: int
) -> None:
    n_q, bc = int(n_q_points), tree.box_target_counts_nonchild
    if (
        queue is not None and _is_cl_array(bc)
        and count_indexed_mismatch(queue, bc, target_boxes, n_q) == 0
        and count_indexed_mismatch(queue, bc, source_boxes, n_q) == 0
    ):
        return
    bc_h = bc.get(queue)
    t_ids = target_boxes.get(queue) if hasattr(target_boxes, "get") else np.asarray(
        target_boxes
    )
    s_ids = source_boxes.get(queue) if hasattr(source_boxes, "get") else np.asarray(
        source_boxes
    )
    tc, sc = bc_h[t_ids], bc_h[s_ids]
    if np.all(tc == n_q) and np.all(sc == n_q):
        return
    raise ValueError(
        f"table-based near-field evaluation requires exactly {n_q} quadrature "
        f"points per active source/target box; found target counts "
        f"{np.unique(tc[tc != n_q]).tolist()} and source counts "
        f"{np.unique(sc[sc != n_q]).tolist()}. Build the particle tree "
        "from the mesh box-tree (build_particle_tree_from_box_tree) to preserve "
        "per-cell quadrature layout."
    )

def _validate_table_box_particle_layout_cached(
    queue, tree, target_boxes, source_boxes, n_q_points: int,
    validation_cache: set | None,
) -> None:
    if validation_cache is None:
        _validate_table_box_particle_layout(
            queue, tree, target_boxes, source_boxes, n_q_points
        )
        return
    key = (
        _array_layout_cache_token(target_boxes),
        _array_layout_cache_token(source_boxes), int(n_q_points),
    )
    if key not in validation_cache:
        _validate_table_box_particle_layout(
            queue, tree, target_boxes, source_boxes, n_q_points
        )
        _weak_set_add(validation_cache, key, (target_boxes, source_boxes))
