# SPDX-License-Identifier: MIT
"""BoxTree <-> meshmode Discretization geometry bridge and routing metadata."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from arraycontext import PyOpenCLArrayContext, flatten

import modepy as mp
from meshmode.discretization import Discretization
from meshmode.discretization.poly_element import (
    GaussLegendreTensorProductElementGroup,
    GaussLegendreTensorProductGroupFactory,
)
from meshmode.mesh import TensorProductElementGroup, make_mesh

from volumential.mesh.tree import (
    BoxTree,
    QuadratureOnBoxTree,
    _tree_of_boxes_from_leaf_keys,
)


if TYPE_CHECKING:
    import pyopencl.array


# {{{ BoxTree <-> meshmode Discretization geometry bridge


def _local_axis_reversal_perm(dim: int, q_order: int) -> np.ndarray:
    """Return the involution mapping ``modepy`` F-order DOFs to C-order DOFs."""
    n_q = q_order**dim
    grid = np.arange(n_q, dtype=np.int32).reshape((q_order,) * dim)
    return np.ascontiguousarray(
        np.transpose(grid, tuple(reversed(range(dim)))).ravel(),
        dtype=np.int32,
    )


def _factor_leaf_permutation(
    perm: np.ndarray,
    n_leaves: int,
    n_q: int,
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    """Factor a ``(n_leaves * n_q,)`` permutation into ``(leaf_map, local_perm)``.

    Returns ``(leaf_map, local_perm, True)`` when ``perm[l * n_q + q] ==
    leaf_map[l] * n_q + local_perm[q]`` for every leaf ``l`` and local node ``q``
    (with ``leaf_map is None`` when leaves are not reordered), or
    ``(None, None, False)`` when the permutation does not factor cleanly.
    """
    if n_leaves == 0 or n_q == 0:
        return None, np.arange(n_q, dtype=np.int32), True
    perm_2d = np.asarray(perm, dtype=np.int32).reshape(n_leaves, n_q)
    leaf_part = perm_2d // n_q
    local_part = perm_2d % n_q
    if not bool(np.all(leaf_part == leaf_part[:, :1])):
        return None, None, False
    local_perm = np.ascontiguousarray(local_part[0], dtype=np.int32)
    if not bool(np.all(local_part == local_perm[None, :])):
        return None, None, False
    leaf_ids = np.ascontiguousarray(leaf_part[:, 0], dtype=np.int32)
    if bool(np.array_equal(leaf_ids, np.arange(n_leaves, dtype=np.int32))):
        return None, local_perm, True
    return leaf_ids, local_perm, True


def _build_discretization_from_boxtree(
    actx: PyOpenCLArrayContext,
    boxtree: BoxTree,
    q_order: int,
) -> tuple[Discretization, np.ndarray]:
    """Build a vertex-free tensor-product :mod:`meshmode` discretization.

    Returns ``(discr, local_perm)`` where ``local_perm`` is the involution
    mapping ``modepy`` F-order per-box DOFs to and from Volumential's boxtree
    C-order quadrature nodes.
    """
    tob = boxtree._tree
    assert tob is not None
    assert boxtree.root_extent is not None
    dim = int(tob.dimensions)
    if dim not in (1, 2, 3):
        raise ValueError(f"VolumePotentialSource supports 1 <= dim <= 3, got {dim}")
    if q_order < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order}")

    leaves = np.asarray(tob.leaf_boxes, dtype=np.int64)
    levels = np.asarray(tob.box_levels[leaves], dtype=np.int64)
    centers = np.asarray(tob.box_centers[:, leaves], dtype=np.float64)
    half_extents = (
        0.5 * float(boxtree.root_extent) * np.exp2(-levels.astype(np.float64))
    )

    shape = mp.Hypercube(dim)
    space = mp.space_for_shape(shape, 1)
    unit_corners = mp.edge_clustered_nodes_for_space(space, shape)
    corner_nodes = (
        centers[:, :, None] + half_extents[None, :, None] * unit_corners[:, None, :]
    ).astype(boxtree.coord_dtype, copy=False)

    meg = TensorProductElementGroup.make_group(
        order=1,
        vertex_indices=None,
        nodes=np.ascontiguousarray(corner_nodes),
        dim=dim,
    )
    mesh = make_mesh(
        vertices=None,
        groups=[meg],
        nodal_adjacency=False,
        facial_adjacency_groups=False,
        is_conforming=None,
        skip_element_orientation_test=True,
    )
    discr = Discretization(
        actx, mesh, GaussLegendreTensorProductGroupFactory(q_order - 1)
    )

    local_perm = _local_axis_reversal_perm(dim, q_order)
    return discr, local_perm


def _boxtree_and_perms_from_discretization(
    actx: PyOpenCLArrayContext,
    discr: Discretization,
) -> tuple[BoxTree, int, np.ndarray, np.ndarray]:
    """Reconstruct a :class:`~volumential.mesh.tree.BoxTree` and DOF maps."""
    dim = int(discr.ambient_dim)
    if discr.dim != dim:
        raise ValueError(
            "VolumePotentialSource.from_discretization requires a volume "
            f"discretization (discr.dim == discr.ambient_dim), got dim={discr.dim}, "
            f"ambient_dim={dim}"
        )
    if dim not in (1, 2, 3):
        raise ValueError(f"VolumePotentialSource supports 1 <= dim <= 3, got {dim}")
    if not discr.groups:
        raise ValueError("discr has no element groups")

    q_orders: set[int] = set()
    el_mins_list: list[np.ndarray] = []
    el_maxs_list: list[np.ndarray] = []
    for grp in discr.groups:
        if not isinstance(grp, GaussLegendreTensorProductElementGroup):
            raise TypeError(
                "VolumePotentialSource.from_discretization requires "
                "GaussLegendreTensorProductElementGroup elements, got "
                f"{type(grp).__name__}"
            )
        q_orders.add(int(grp.order) + 1)
        meg_nodes = np.asarray(grp.mesh_el_group.nodes, dtype=np.float64)
        el_mins_list.append(np.min(meg_nodes, axis=2))
        el_maxs_list.append(np.max(meg_nodes, axis=2))

    if len(q_orders) != 1:
        raise ValueError(
            "VolumePotentialSource.from_discretization requires a uniform "
            f"quadrature order across groups, got {sorted(q_orders)}"
        )
    q_order = next(iter(q_orders))

    el_mins = np.concatenate(el_mins_list, axis=1)
    el_maxs = np.concatenate(el_maxs_list, axis=1)
    el_extents = el_maxs - el_mins
    n_elements = int(el_mins.shape[1])
    if n_elements == 0:
        raise ValueError("discr has no elements")

    root_min = np.min(el_mins, axis=1)
    root_max = np.max(el_maxs, axis=1)
    root_spans = root_max - root_min
    root_extent = float(np.max(root_spans))
    if root_extent <= 0.0:
        raise ValueError("discr has degenerate bounding box")
    if not np.allclose(
        root_spans, root_extent, rtol=1e-11, atol=1e-12 * root_extent
    ):
        raise ValueError(
            "VolumePotentialSource.from_discretization requires a cubic "
            f"(equal-extent) root domain, got spans {root_spans.tolist()}"
        )

    leaf_keys: list[tuple[int, tuple[int, ...]]] = []
    key_to_el: dict[tuple[int, tuple[int, ...]], int] = {}
    volume_sum = 0.0
    for iel in range(n_elements):
        ext = el_extents[:, iel]
        h = float(np.mean(ext))
        if h <= 0.0 or not np.allclose(
            ext, h, rtol=1e-11, atol=1e-12 * root_extent
        ):
            raise ValueError(
                f"element {iel} is not an axis-aligned hypercube: "
                f"extents={ext.tolist()}"
            )
        level_f = math.log2(root_extent / h)
        level = round(level_f)
        if level < 0 or abs(level_f - level) > 1e-9:
            raise ValueError(
                f"element {iel} extent {h:g} is not a dyadic fraction of "
                f"root_extent {root_extent:g}"
            )
        center = 0.5 * (el_mins[:, iel] + el_maxs[:, iel])
        gidx_f = (center - root_min) / h - 0.5
        gidx_r = np.rint(gidx_f)
        if not np.allclose(gidx_f, gidx_r, atol=1e-8):
            raise ValueError(
                f"element {iel} center {center.tolist()} does not align with "
                "a dyadic boxtree grid"
            )
        key = (int(level), tuple(int(v) for v in gidx_r.tolist()))
        if key in key_to_el:
            raise ValueError(f"duplicate dyadic box key {key} in discretization")
        key_to_el[key] = iel
        leaf_keys.append(key)
        volume_sum += 2.0 ** (-dim * level)

    if not math.isclose(volume_sum, 1.0, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(
            "discr elements do not form a complete partition of the root box "
            f"(covered fraction={volume_sum:.12g})"
        )

    boxtree = BoxTree()
    boxtree.generate_uniform_boxtree(
        actx.queue,
        nlevels=1,
        root_extent=root_extent,  # pyright: ignore[reportArgumentType]
        root_vertex=root_min.astype(np.float64),
    )
    boxtree._tree = _tree_of_boxes_from_leaf_keys(boxtree._tree, leaf_keys)
    boxtree._sync_device_views()

    if boxtree.n_active_boxes != n_elements:
        raise ValueError(
            "discr elements are not 2:1 level-restricted: enforcing 2:1 balance "
            f"changed leaf count from {n_elements} to {boxtree.n_active_boxes}"
        )

    tob = boxtree._tree
    assert tob is not None
    assert boxtree.root_extent is not None
    leaves = np.asarray(tob.leaf_boxes, dtype=np.int64)
    levels = np.asarray(tob.box_levels[leaves], dtype=np.int64)
    centers = np.asarray(tob.box_centers[:, leaves], dtype=np.float64)
    extents = root_extent * np.exp2(-levels.astype(np.float64))

    leaf_to_el = np.empty(n_elements, dtype=np.int32)
    for l_idx in range(n_elements):
        lv = int(levels[l_idx])
        gidx = tuple(
            int(v)
            for v in np.rint(
                (centers[:, l_idx] - root_min) / extents[l_idx] - 0.5
            ).tolist()
        )
        key = (lv, gidx)
        if key not in key_to_el:
            raise ValueError(
                f"reconstructed boxtree leaf {key} not present in discretization"
            )
        leaf_to_el[l_idx] = key_to_el[key]

    n_q = q_order**dim
    local_perm = _local_axis_reversal_perm(dim, q_order)
    dof_to_boxtree = np.ascontiguousarray(
        (leaf_to_el[:, None] * n_q + local_perm[None, :]).ravel(),
        dtype=np.int32,
    )

    quad = QuadratureOnBoxTree(
        boxtree, mp.LegendreGaussQuadrature(q_order - 1, force_dim_axis=True)
    )
    q_points_host = quad.get_q_points_host()
    discr_nodes_flat = np.stack(
        [
            actx.to_numpy(flatten(coord, actx, leaf_class=None))
            for coord in discr.nodes()
        ],
        axis=-1,
    )
    max_diff = float(
        np.max(np.abs(discr_nodes_flat[dof_to_boxtree] - q_points_host))
    )
    if max_diff > 1e-11 * max(1.0, root_extent):
        # Fallback for elements with non-standard local axis orientation:
        # match each box's local DOFs by coordinate proximity.
        dof_to_boxtree = np.empty(n_elements * n_q, dtype=np.int32)
        for l_idx in range(n_elements):
            iel = int(leaf_to_el[l_idx])
            src_slice = discr_nodes_flat[iel * n_q : (iel + 1) * n_q]
            ref_slice = q_points_host[l_idx * n_q : (l_idx + 1) * n_q]
            dists = np.linalg.norm(
                ref_slice[:, None, :] - src_slice[None, :, :], axis=-1
            )
            matched = np.argmin(dists, axis=1)
            if (
                len(np.unique(matched)) != n_q
                or float(np.max(np.min(dists, axis=1)))
                > 1e-11 * max(1.0, root_extent)
            ):
                raise ValueError(
                    "discr Gauss-Legendre nodes do not coincide with boxtree "
                    f"quadrature nodes on element {iel}"
                )
            dof_to_boxtree[l_idx * n_q : (l_idx + 1) * n_q] = (
                iel * n_q + matched.astype(np.int32)
            )

    boxtree_to_dof = np.empty_like(dof_to_boxtree)
    boxtree_to_dof[dof_to_boxtree] = np.arange(len(dof_to_boxtree), dtype=np.int32)
    return boxtree, q_order, dof_to_boxtree, np.ascontiguousarray(boxtree_to_dof)


# }}}


# {{{ Cached target routing metadata


@dataclass(frozen=True)
class _TargetRoutingEntry:
    """Cached classification and AreaQuery data for a non-self target geometry."""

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


# }}}

