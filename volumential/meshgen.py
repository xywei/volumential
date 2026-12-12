# SPDX-License-Identifier: MIT
"""Box mesh generation on top of the boxtree tree-of-boxes interface."""

import logging
from pathlib import Path

import numpy as np
import pyopencl as cl
from boxtree import (  # noqa: F401
    make_tree_of_boxes_root,
    refine_and_coarsen_tree_of_boxes,
    uniformly_refine_tree_of_boxes,
)
from modepy import LegendreGaussQuadrature
from pytools.obj_array import new_1d as obj_array_1d

from volumential.tree_interactive_build import BoxTree, QuadratureOnBoxTree

logger = logging.getLogger(__name__)

#: Name of the mesh generation backend in use.
provider = "meshgen_boxtree"

_GMSH_CORNERS = {
    1: (1, [(0,), (1,)]),
    2: (3, [(0, 0), (1, 0), (1, 1), (0, 1)]),
    3: (
        5,
        [
            (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
        ],
    ),
}


class MeshGenBase:
    """Base class for box-tree mesh generation with Gauss-Legendre quadrature."""

    _target_dim: int | None = None

    def __init__(
        self,
        degree: int,
        nlevels: int,
        a=-1,
        b=1,
        queue: cl.CommandQueue | None = None,
    ) -> None:
        assert degree > 0 and nlevels > 0
        self.degree = degree
        self.quadrature_formula = LegendreGaussQuadrature(degree - 1, force_dim_axis=True)
        self.nlevels = nlevels

        self.bound_a = np.array([a]).flatten()
        self.bound_b = np.array([b]).flatten()
        assert len(self.bound_a) == len(self.bound_b) and np.all(self.bound_a < self.bound_b)

        self.dim = len(self.bound_a)
        self.root_vertex = self.bound_a
        self.root_extent = np.max(self.bound_b - self.bound_a)
        self.queue = cl.CommandQueue(cl.create_some_context()) if queue is None else queue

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

    def _leaf_boxes(self) -> np.ndarray:
        return np.asarray(self.boxtree._tree.leaf_boxes)

    def _leaf_levels(self) -> np.ndarray:
        return np.asarray(self.boxtree._tree.box_levels[self._leaf_boxes()])

    def _leaf_centers(self) -> np.ndarray:
        return np.asarray(self.boxtree._tree.box_centers[:, self._leaf_boxes()]).T

    def _leaf_side_lengths(self) -> np.ndarray:
        return self.boxtree.root_extent * np.exp2(-self._leaf_levels().astype(np.float64))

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

    def generate_gmsh(self, filename) -> None:
        """Write active boxes to a Gmsh v2 ASCII mesh file."""
        leaf_centers = self._leaf_centers()
        leaf_sizes = self._leaf_side_lengths()
        leaf_levels = self._leaf_levels()
        if len(leaf_levels) == 0:
            raise ValueError("cannot export an empty mesh")
        if np.any(leaf_levels != leaf_levels[0]):
            raise NotImplementedError(
                "generate_gmsh currently supports uniform-level box meshes only"
            )
        if self.dim not in _GMSH_CORNERS:
            raise ValueError("only supports 1 <= dim <= 3")

        h = self.root_extent / (2 ** int(leaf_levels[0]))
        root_vertex = np.asarray(self.root_vertex, dtype=float)
        elem_type, corner_offsets = _GMSH_CORNERS[self.dim]
        node_ids: dict[tuple[int, ...], int] = {}
        nodes: list[tuple[float, float, float]] = []

        def get_node_id(lattice_idx) -> int:
            key = tuple(int(i) for i in lattice_idx)
            if key not in node_ids:
                node_ids[key] = len(nodes) + 1
                coords = [root_vertex[ax] + h * key[ax] for ax in range(self.dim)]
                coords.extend([0.0] * (3 - len(coords)))
                nodes.append((coords[0], coords[1], coords[2]))
            return node_ids[key]

        elements = []
        for center, size in zip(leaf_centers, leaf_sizes, strict=True):
            if abs(size - h) > 1e-12 * max(1.0, abs(h)):
                raise NotImplementedError(
                    "generate_gmsh currently supports uniform-level box meshes only"
                )
            lower = np.rint((center - 0.5 * float(size) - root_vertex) / h).astype(np.int64)
            elements.append(
                (elem_type, [get_node_id(lower + np.asarray(off)) for off in corner_offsets])
            )

        with Path(filename).open("w", encoding="ascii") as outf:
            outf.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
            outf.write(f"$Nodes\n{len(nodes)}\n")
            for i, (x, y, z) in enumerate(nodes, start=1):
                outf.write(f"{i} {x:.17g} {y:.17g} {z:.17g}\n")
            outf.write(f"$EndNodes\n$Elements\n{len(elements)}\n")
            for i, (etype, enodes) in enumerate(elements, start=1):
                outf.write(f"{i} {etype} 2 0 0 {' '.join(map(str, enodes))}\n")
            outf.write("$EndElements\n")


def greet() -> str:
    """Return a greeting identifying the active meshgen backend."""
    return "Hello from Meshgen via BoxTree!"


def make_uniform_cubic_grid(
    degree: int,
    nlevels: int = 1,
    dim: int = 2,
    queue: cl.CommandQueue | None = None,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, None]:
    """Uniform cubic grid in ``[-1, 1]^dim``."""
    if queue is None:
        queue = cl.CommandQueue(cl.create_some_context())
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


def _square_bbox_for_treebuilder(bbox) -> np.ndarray:
    """Grow a ``(dim, 2)`` bounding box to a cube anchored at its lower corner."""
    bbox = np.asarray(bbox)
    if bbox.ndim != 2 or bbox.shape[1] != 2:
        raise ValueError("bbox must have shape (dim, 2)")
    widths = bbox[:, 1] - bbox[:, 0]
    if np.any(widths <= 0):
        raise ValueError("bbox upper bounds must exceed lower bounds")
    out = np.empty_like(bbox)
    out[:, 0] = bbox[:, 0]
    out[:, 1] = bbox[:, 0] + np.max(widths)
    return np.ascontiguousarray(out)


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

    q_points_host = mesh.get_q_points()
    q_weights_host = mesh.get_q_weights()
    q_points = obj_array_1d(
        [cl.array.to_device(queue, np.ascontiguousarray(q_points_host[:, i])) for i in range(dim)]
    )
    q_weights = cl.array.to_device(queue, q_weights_host)

    if bbox is None:
        assert np.isscalar(a) and np.isscalar(b)

    from boxtree.array_context import PyOpenCLArrayContext
    from boxtree.traversal import FMMTraversalBuilder
    from volumential.tree_interactive_build import build_particle_tree_from_box_tree

    actx = PyOpenCLArrayContext(queue)
    tree = build_particle_tree_from_box_tree(
        actx, mesh.boxtree, q_points_host, target_extent_factor=target_extent_factor
    )
    trav, _ = FMMTraversalBuilder(actx)(actx, tree)
    return q_points, q_weights, tree, trav
