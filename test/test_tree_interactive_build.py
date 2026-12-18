"""Tests for interactive box-tree construction: refinement/coarsening flag
handling and remapping, topology rebuilds from geometry, unreachable-box
pruning and level restriction.
"""

import contextlib

import numpy as np
import pytest

import pyopencl as cl
from boxtree import (
    make_tree_of_boxes_root,
    refine_and_coarsen_tree_of_boxes,
    uniformly_refine_tree_of_boxes,
)

from volumential.mesh.tree import (
    BoxTree,
    QuadratureOnBoxTree,
    _box_keys_from_geometry,
    _box_paths_from_topology,
    _coarsen_tree_of_boxes_compat,
    _compute_box_flags,
    _enforce_level_restriction,
    _prune_unreachable_boxes,
    _rebuild_tob_from_geometry,
    _remap_bool_flags_by_box_key,
    _resize_bool_flags,
)


def _box_keys_from_tob(tob):
    return _box_keys_from_geometry(tob)


def _copy_tob(
    tob,
    *,
    box_centers=None,
    box_parent_ids=None,
    box_child_ids=None,
    box_levels=None,
):
    from boxtree.tree import TreeOfBoxes

    level_start_box_nrs = (
        None
        if tob.level_start_box_nrs is None
        else np.asarray(tob.level_start_box_nrs, dtype=tob.box_id_dtype)
    )

    copied_child_ids = np.asarray(
        tob.box_child_ids if box_child_ids is None else box_child_ids,
        dtype=tob.box_id_dtype,
    )

    copied_box_flags = (
        np.asarray(tob.box_flags, dtype=tob.box_flags.dtype)
        if box_child_ids is None
        else np.asarray(_compute_box_flags(copied_child_ids), dtype=tob.box_flags.dtype)
    )

    return TreeOfBoxes(
        box_centers=np.asarray(
            tob.box_centers if box_centers is None else box_centers,
            dtype=tob.coord_dtype,
        ),
        root_extent=tob.root_extent,
        box_parent_ids=np.asarray(
            tob.box_parent_ids if box_parent_ids is None else box_parent_ids,
            dtype=tob.box_id_dtype,
        ),
        box_child_ids=copied_child_ids,
        box_levels=np.asarray(
            tob.box_levels if box_levels is None else box_levels,
            dtype=tob.box_level_dtype,
        ),
        box_flags=copied_box_flags,
        level_start_box_nrs=level_start_box_nrs,
        box_id_dtype=tob.box_id_dtype,
        box_level_dtype=tob.box_level_dtype,
        coord_dtype=tob.coord_dtype,
        sources_have_extent=tob.sources_have_extent,
        targets_have_extent=tob.targets_have_extent,
        extent_norm=tob.extent_norm,
        stick_out_factor=tob.stick_out_factor,
        _is_pruned=tob._is_pruned,
    )


def _refine_corner_leaf_chain(tob, steps):
    for _ in range(steps):
        leaves = np.where(np.all(tob.box_child_ids == 0, axis=0))[0]
        keys = _box_keys_from_tob(tob)

        target_leaf = max(
            leaves,
            key=lambda ibox: (
                keys[int(ibox)][0],
                keys[int(ibox)][1][0],
                keys[int(ibox)][1][1],
            ),
        )

        refine_flags = np.zeros(tob.nboxes, dtype=bool)
        refine_flags[int(target_leaf)] = True
        tob = refine_and_coarsen_tree_of_boxes(
            tob,
            refine_flags=refine_flags,
            coarsen_flags=None,
            error_on_ignored_flags=True,
        )

    return tob


def test_box_tree_refine_and_quadrature(ctx_factory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    tree = BoxTree()
    tree.generate_uniform_boxtree(
        queue, root_vertex=np.array([-1.0, -1.0]), root_extent=2.0, nlevels=2
    )

    assert tree.n_active_boxes == 4

    refine_flags = np.zeros(tree.nboxes, dtype=bool)
    refine_flags[int(tree.active_boxes.get()[0])] = True
    coarsen_flags = np.zeros(tree.nboxes, dtype=bool)
    tree.refine_and_coarsen(refine_flags, coarsen_flags, error_on_ignored_flags=False)

    assert tree.n_active_boxes > 4

    quad = QuadratureOnBoxTree(tree)
    q_points = quad.get_q_points(queue)
    q_weights = quad.get_q_weights(queue)
    cell_centers = quad.get_cell_centers(queue)
    cell_measures = quad.get_cell_measures(queue)

    assert len(q_points) == 2
    assert q_weights.size > 0
    assert len(cell_centers) == 2
    assert cell_measures.size == tree.n_active_boxes


def test_box_tree_refinement_stays_local(ctx_factory):
    """Refining one leaf must not refine the rest of its level.

    The balancer once also required every colleague of a non-leaf box to be
    non-leaf. That rule propagates from colleague to colleague across the whole
    level, so refining any leaf made the tree uniform one level deeper.
    """
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    tree = BoxTree()
    tree.generate_uniform_boxtree(
        queue, root_vertex=np.array([-1.0, -1.0]), root_extent=2.0, nlevels=3
    )
    assert tree.n_active_boxes == 16

    refine_flags = np.zeros(tree.nboxes, dtype=bool)
    refine_flags[int(tree.active_boxes.get()[0])] = True
    tree.refine_and_coarsen(
        refine_flags, np.zeros_like(refine_flags), error_on_ignored_flags=False
    )

    # The refined leaf becomes four leaves one level deeper; its neighbours
    # are one level coarser than those, which the 2:1 condition allows.
    leaf_levels = tree.box_levels.get()[tree.active_boxes.get()]
    assert np.bincount(leaf_levels, minlength=4).tolist() == [0, 0, 15, 4]


def test_box_tree_refines_leaves_of_two_levels_in_one_call(ctx_factory):
    """One refine call on leaves of two levels puts every child in place.

    Before upstream commit 13c9db9, boxtree's
    ``refine_and_coarsen_tree_of_boxes`` gave the new children the wrong
    parent whenever one call refined more than one leaf (it tiled the list of
    refined boxes where it should have repeated it), and it did not remap
    parent and child ids after sorting the boxes by level. A child took its
    level from that wrong parent. While the refined leaves share a level, only
    the parent ids are wrong, and ``BoxTree`` rebuilds them from the geometry;
    leaves of different levels give some children the wrong level and center.
    The balancer keeps trees graded rather than uniform, so adaptive
    refinement makes such calls all the time.

    The call below splits a level-2 and a level-4 leaf. With one level-2 and
    one level-3 leaf, the tree that ``BoxTree`` rebuilds after every call
    happens to come out right; here it does not, and a stale boxtree leaves six
    leaves missing and nine that should not exist, without an error.
    """
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    root_min = np.array([-1.0, -1.0])
    root_extent = 2.0
    tree = BoxTree()
    tree.generate_uniform_boxtree(
        queue, root_vertex=root_min, root_extent=root_extent, nlevels=3
    )

    def refine_leaves_at(points):
        leaves = tree.active_boxes.get()
        levels = tree.box_levels.get()[leaves]
        centers = tree.box_centers.get()[:, leaves]
        half_sides = 0.5 * root_extent / 2.0**levels
        refine_flags = np.zeros(tree.nboxes, dtype=bool)
        for point in points:
            offsets = np.abs(centers - np.asarray(point)[:, None])
            (ileaf,) = np.flatnonzero(np.all(offsets < half_sides, axis=0))
            refine_flags[leaves[ileaf]] = True
        tree.refine_and_coarsen(
            refine_flags, np.zeros_like(refine_flags), error_on_ignored_flags=True
        )

    # 4 x 4 leaves of level 2; split the one in the lower left corner, then
    # its level-3 child in the corner. Each call refines leaves of one level.
    corner = (-0.95, -0.95)
    refine_leaves_at([corner])
    refine_leaves_at([corner])
    # One call: the level-2 leaf in the upper right corner and the level-4
    # leaf in the lower left corner. Neither split breaks the 2:1 condition,
    # so the balancer adds nothing.
    refine_leaves_at([(0.9, 0.9), corner])

    tob = tree._tree
    levels = np.asarray(tob.box_levels, dtype=np.int64)
    centers = np.asarray(tob.box_centers)
    parents = np.asarray(tob.box_parent_ids, dtype=np.int64)
    children = np.asarray(tob.box_child_ids, dtype=np.int64)
    sizes = root_extent / 2.0**levels

    # Every box but the root is one level deeper than its parent, sits in one
    # quadrant of it, and is listed among its children.
    (root,) = np.flatnonzero(parents < 0)
    assert levels[root] == 0
    for ibox in range(tob.nboxes):
        if ibox == root:
            continue
        parent = parents[ibox]
        assert levels[ibox] == levels[parent] + 1, ibox
        assert np.allclose(
            np.abs(centers[:, ibox] - centers[:, parent]), sizes[parent] / 4
        ), ibox
        assert ibox in children[:, parent], ibox

    # The leaves are the ones the three calls should have made, and the tree
    # holds nothing but them and their ancestors.
    def grid_keys(boxes):
        return {
            (
                int(levels[ibox]),
                *np.floor((centers[:, ibox] - root_min) / sizes[ibox])
                .astype(int)
                .tolist(),
            )
            for ibox in boxes
        }

    def split(key):
        level, i, j = key
        return {(level + 1, 2 * i + a, 2 * j + b) for a in (0, 1) for b in (0, 1)}

    expected_leaves = (
        ({(2, i, j) for i in range(4) for j in range(4)} - {(2, 0, 0), (2, 3, 3)})
        | (split((2, 0, 0)) - {(3, 0, 0)})
        | (split((3, 0, 0)) - {(4, 0, 0)})
        | split((2, 3, 3))
        | split((4, 0, 0))
    )
    leaves = np.flatnonzero(np.all(children == 0, axis=0))
    assert grid_keys(leaves) == expected_leaves
    assert grid_keys(tree.active_boxes.get()) == expected_leaves
    assert tob.nboxes == 1 + 4 + 16 + 4 * 4

    # The device views agree with the tree they were made from.
    assert np.array_equal(tree.box_levels.get(), levels)
    assert np.allclose(tree.box_centers.get(), centers)


def _make_2d_tree(queue, nlevels=2):
    tree = BoxTree()
    tree.generate_uniform_boxtree(queue, root_vertex=np.array([-1.0, -1.0]), root_extent=2.0, nlevels=nlevels)
    return tree


def test_box_tree_coarsen_and_flag_validation(ctx_factory):
    queue = cl.CommandQueue(ctx_factory())

    # 1) Valid leaf coarsening collapses 4 leaves back to root
    tree = _make_2d_tree(queue, 2)
    assert tree.n_active_boxes == 4
    coarsen = np.zeros(tree.nboxes, dtype=bool)
    coarsen[int(tree.active_boxes.get()[0])] = True
    tree.refine_and_coarsen(np.zeros(tree.nboxes, dtype=bool), coarsen, error_on_ignored_flags=True)
    assert tree.n_active_boxes == 1 and np.all(tree.box_levels.get() == 0)

    # 2) Coarsening non-leaf fails
    tree = _make_2d_tree(queue, 2)
    c_bad = np.zeros(tree.nboxes, dtype=bool)
    c_bad[0] = True
    with pytest.raises(ValueError, match="attempting to coarsen non-leaf"):
        tree.refine_and_coarsen(np.zeros(tree.nboxes, dtype=bool), c_bad, error_on_ignored_flags=True)

    # 3) Short flags resize cleanly; oversized flags raise
    tree.refine_and_coarsen(np.zeros(0, dtype=bool), np.zeros(1, dtype=bool), error_on_ignored_flags=True)
    assert tree.n_active_boxes == 4
    with pytest.raises(ValueError, match="flag arrays longer than the current number of boxes must be remapped"):
        tree.refine_and_coarsen(np.zeros(tree.nboxes + 1, dtype=bool), np.zeros(tree.nboxes, dtype=bool), error_on_ignored_flags=True)


def test_box_tree_mixed_refine_coarsen_remaps_coarsen_flags(ctx_factory):
    queue = cl.CommandQueue(ctx_factory())
    tree = _make_2d_tree(queue, 3)
    rng = np.random.default_rng(7)
    old_tob, scenario = tree._tree, None

    for _ in range(30):
        leaves = np.where(np.all(old_tob.box_child_ids == 0, axis=0))[0]
        if leaves.size == 0:
            break
        warm = np.zeros(old_tob.nboxes, dtype=bool)
        warm[rng.choice(leaves, size=min(2, leaves.size), replace=False)] = True
        old_tob = refine_and_coarsen_tree_of_boxes(old_tob, refine_flags=warm, coarsen_flags=None, error_on_ignored_flags=True)
        old_leaf = np.where(np.all(old_tob.box_child_ids == 0, axis=0))[0]
        parents = np.asarray(old_tob.box_parent_ids, dtype=np.int64)
        old_keys = _box_keys_from_tob(old_tob)
        cands = [
            int(lf) for lf in old_leaf
            if parents[lf] >= 0
            and not np.any(old_tob.box_child_ids[:, parents[lf]] == 0)
            and np.all(old_tob.box_child_ids[:, old_tob.box_child_ids[:, parents[lf]]] == 0)
        ]
        if not cands:
            continue
        for _ in range(80):
            clf, rlf = int(rng.choice(cands)), int(rng.choice(old_leaf))
            if rlf == clf:
                continue
            rflags = np.zeros(old_tob.nboxes, dtype=bool)
            rflags[rlf] = True
            ref_tob = refine_and_coarsen_tree_of_boxes(old_tob, refine_flags=rflags, coarsen_flags=None, error_on_ignored_flags=True)
            ref_keys = _box_keys_from_tob(ref_tob)
            mapped = {k: i for i, k in enumerate(ref_keys)}.get(old_keys[clf])
            if mapped is None or mapped == clf:
                continue
            pkey = (old_keys[clf][0] - 1, tuple(v // 2 for v in old_keys[clf][1]))
            if clf < ref_tob.nboxes and (ref_keys[clf][0] - 1, tuple(v // 2 for v in ref_keys[clf][1])) == pkey:
                continue
            cflags = np.zeros(old_tob.nboxes, dtype=bool)
            cflags[clf] = True
            try:
                _coarsen_tree_of_boxes_compat(ref_tob, _remap_bool_flags_by_box_key(cflags, old_tob, ref_tob), error_on_ignored_flags=True)
            except (RuntimeError, ValueError):
                continue
            scenario = (old_tob, rflags, clf)
            break
        if scenario is not None:
            break

    assert scenario is not None
    old_tob, refine_flags, coarsen_leaf = scenario
    coarsen_flags = np.zeros(old_tob.nboxes, dtype=bool)
    coarsen_flags[coarsen_leaf] = True
    refined_tob = refine_and_coarsen_tree_of_boxes(old_tob, refine_flags=refine_flags, coarsen_flags=None, error_on_ignored_flags=True)
    expected = _coarsen_tree_of_boxes_compat(
        refined_tob, _remap_bool_flags_by_box_key(coarsen_flags, old_tob, refined_tob), error_on_ignored_flags=True
    )
    expected = _prune_unreachable_boxes(_rebuild_tob_from_geometry(_enforce_level_restriction(_rebuild_tob_from_geometry(expected))))
    with contextlib.suppress(ValueError, RuntimeError):
        _coarsen_tree_of_boxes_compat(refined_tob, _resize_bool_flags(coarsen_flags, refined_tob.nboxes), error_on_ignored_flags=True)

    tree._tree = old_tob
    tree.refine_and_coarsen(refine_flags, coarsen_flags, error_on_ignored_flags=True)
    assert _box_keys_from_tob(tree._tree) == _box_keys_from_tob(expected)


def test_remap_coarsen_flags_uses_topology_not_geometry():
    root = make_tree_of_boxes_root((np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
    old_tob = uniformly_refine_tree_of_boxes(uniformly_refine_tree_of_boxes(root))

    old_leaves = np.where(np.all(old_tob.box_child_ids == 0, axis=0))[0]
    assert old_leaves.size > 1

    refine_flags = np.zeros(old_tob.nboxes, dtype=bool)
    refine_flags[int(old_leaves[0])] = True
    refined_tob = refine_and_coarsen_tree_of_boxes(
        old_tob,
        refine_flags=refine_flags,
        coarsen_flags=None,
        error_on_ignored_flags=True,
    )

    coarsen_flags = np.zeros(old_tob.nboxes, dtype=bool)
    coarsen_flags[int(old_leaves[-1])] = True
    remapped_flags = _remap_bool_flags_by_box_key(coarsen_flags, old_tob, refined_tob)

    old_centers_with_nonfinite = np.asarray(old_tob.box_centers).copy()
    old_centers_with_nonfinite[:, int(old_leaves[-1])] = np.array([np.nan, np.inf])
    old_tob_nonfinite = _copy_tob(old_tob, box_centers=old_centers_with_nonfinite)

    remapped_with_nonfinite = _remap_bool_flags_by_box_key(
        coarsen_flags,
        old_tob_nonfinite,
        refined_tob,
    )

    assert np.array_equal(remapped_with_nonfinite, remapped_flags)
    assert np.count_nonzero(remapped_with_nonfinite) == 1


def test_remap_coarsen_flags_prefers_descendant_leaf_when_requested():
    root = make_tree_of_boxes_root((np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
    old_tob = uniformly_refine_tree_of_boxes(uniformly_refine_tree_of_boxes(root))

    old_leaves = np.where(np.all(old_tob.box_child_ids == 0, axis=0))[0]
    assert old_leaves.size > 0
    target_leaf = int(old_leaves[0])

    refine_flags = np.zeros(old_tob.nboxes, dtype=bool)
    refine_flags[target_leaf] = True
    refined_tob = refine_and_coarsen_tree_of_boxes(
        old_tob,
        refine_flags=refine_flags,
        coarsen_flags=None,
        error_on_ignored_flags=True,
    )

    coarsen_flags = np.zeros(old_tob.nboxes, dtype=bool)
    coarsen_flags[target_leaf] = True

    remapped_default = _remap_bool_flags_by_box_key(coarsen_flags, old_tob, refined_tob)
    remapped_descendant = _remap_bool_flags_by_box_key(
        coarsen_flags,
        old_tob,
        refined_tob,
        prefer_descendant_leaf=True,
    )

    default_idx = int(np.flatnonzero(remapped_default)[0])
    descendant_ids = np.flatnonzero(remapped_descendant)

    assert not np.all(refined_tob.box_child_ids[:, default_idx] == 0)
    assert descendant_ids.size > 0

    for descendant_idx in descendant_ids:
        assert np.all(refined_tob.box_child_ids[:, int(descendant_idx)] == 0)

    old_path = _box_paths_from_topology(old_tob)[target_leaf]
    refined_paths = _box_paths_from_topology(refined_tob)
    for descendant_idx in descendant_ids:
        descendant_path = refined_paths[int(descendant_idx)]
        assert descendant_path[: len(old_path)] == old_path


def test_prune_unreachable_boxes_uses_detected_root_not_box_zero():
    root = make_tree_of_boxes_root((np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
    tob = uniformly_refine_tree_of_boxes(uniformly_refine_tree_of_boxes(root))

    nboxes = tob.nboxes
    perm = np.arange(nboxes - 1, -1, -1, dtype=np.int64)
    old_to_new = np.empty(nboxes, dtype=np.int64)
    old_to_new[perm] = np.arange(nboxes, dtype=np.int64)

    reordered_centers = np.asarray(tob.box_centers)[:, perm]
    reordered_levels = np.asarray(tob.box_levels, dtype=np.int64)[perm]

    reordered_parent_ids = np.asarray(tob.box_parent_ids, dtype=np.int64)[perm]
    reordered_parent_ids = np.where(
        reordered_parent_ids < 0,
        -1,
        old_to_new[reordered_parent_ids],
    )

    reordered_child_ids = np.asarray(tob.box_child_ids, dtype=np.int64)[:, perm]
    reordered_child_ids = np.where(
        reordered_child_ids == 0,
        0,
        old_to_new[reordered_child_ids],
    )

    assert int(np.where(reordered_parent_ids < 0)[0][0]) != 0

    orphan_id = 0
    old_parent = int(reordered_parent_ids[orphan_id])
    assert old_parent >= 0
    child_slots = np.where(reordered_child_ids[:, old_parent] == orphan_id)[0]
    assert child_slots.size == 1
    reordered_child_ids[int(child_slots[0]), old_parent] = 0

    disconnected_tob = _copy_tob(
        tob,
        box_centers=reordered_centers,
        box_parent_ids=reordered_parent_ids,
        box_child_ids=reordered_child_ids,
        box_levels=reordered_levels,
    )

    pruned = _prune_unreachable_boxes(disconnected_tob)

    assert pruned.nboxes == disconnected_tob.nboxes - 1
    assert (
        int(np.where(np.asarray(pruned.box_parent_ids, dtype=np.int64) < 0)[0][0]) == 0
    )
    assert int(np.asarray(pruned.box_levels, dtype=np.int64)[0]) == 0


def test_rebuild_tob_from_geometry_ignores_nonroot_center_collisions():
    root = make_tree_of_boxes_root((np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
    tob = uniformly_refine_tree_of_boxes(uniformly_refine_tree_of_boxes(root))

    original_nboxes = tob.nboxes
    original_keys = sorted(_box_keys_from_tob(tob))
    nonroot_ids = np.where(np.asarray(tob.box_parent_ids, dtype=np.int64) >= 0)[0]
    assert nonroot_ids.size > 0

    corrupted_centers = np.asarray(tob.box_centers).copy()
    collapsed_center = np.asarray(corrupted_centers[:, int(nonroot_ids[0])]).copy()
    corrupted_centers[:, nonroot_ids] = collapsed_center[:, None]
    corrupted_tob = _copy_tob(tob, box_centers=corrupted_centers)

    rebuilt = _rebuild_tob_from_geometry(corrupted_tob)

    assert rebuilt.nboxes == original_nboxes
    rebuilt_keys = _box_keys_from_tob(rebuilt)
    assert sorted(rebuilt_keys) == original_keys
    assert len(set(rebuilt_keys)) == rebuilt.nboxes

    rebuilt_levels = np.asarray(rebuilt.box_levels, dtype=np.int32)
    for parent_id in range(rebuilt.nboxes):
        parent_level = int(rebuilt_levels[parent_id])
        for raw_child_id in np.asarray(rebuilt.box_child_ids)[:, parent_id]:
            child_id = int(raw_child_id)
            if child_id != 0:
                assert int(rebuilt_levels[child_id]) == parent_level + 1


def test_box_paths_from_topology_prefers_unique_parent_root_when_levels_stale():
    root = make_tree_of_boxes_root((np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
    tob = uniformly_refine_tree_of_boxes(uniformly_refine_tree_of_boxes(root))

    levels = np.asarray(tob.box_levels, dtype=np.int64).copy()
    true_root_candidates = np.where(np.asarray(tob.box_parent_ids, dtype=np.int64) < 0)[
        0
    ]
    assert true_root_candidates.size == 1
    true_root = int(true_root_candidates[0])

    stale_level_root_candidates = np.where(
        np.asarray(tob.box_parent_ids, dtype=np.int64) >= 0
    )[0]
    assert stale_level_root_candidates.size > 0
    stale_level_root = int(stale_level_root_candidates[0])

    levels[true_root] = 1
    levels[stale_level_root] = 0

    stale_levels_tob = _copy_tob(tob, box_levels=levels)
    box_paths = _box_paths_from_topology(stale_levels_tob)

    assert box_paths[true_root] == ()
    assert box_paths[stale_level_root] != ()


def test_rebuild_tob_from_geometry_rejects_cyclic_child_links():
    root = make_tree_of_boxes_root((np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
    tob = uniformly_refine_tree_of_boxes(root)

    cyclic_child_ids = np.asarray(tob.box_child_ids).copy()
    reachable_children = [int(ch) for ch in cyclic_child_ids[:, 0] if int(ch) != 0]
    assert reachable_children
    cyclic_box = int(reachable_children[0])
    cyclic_child_ids[0, cyclic_box] = cyclic_box
    cyclic_tob = _copy_tob(tob, box_child_ids=cyclic_child_ids)

    with pytest.raises(
        ValueError,
        match=r"(cyclic or repeated (?:child|parent) links|multiple parent paths)",
    ):
        _rebuild_tob_from_geometry(cyclic_tob)


def test_enforce_level_restriction_balances_adjacent_leaf_levels():
    root = make_tree_of_boxes_root((np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
    tob = uniformly_refine_tree_of_boxes(root)
    tob = _refine_corner_leaf_chain(tob, 6)
    tob = _rebuild_tob_from_geometry(tob)

    initial_max_level = int(np.max(np.asarray(tob.box_levels, dtype=np.int32)))
    balanced = _enforce_level_restriction(tob)

    leaf_ids = np.where(np.all(balanced.box_child_ids == 0, axis=0))[0]
    levels = np.asarray(balanced.box_levels, dtype=np.int32)
    centers = np.asarray(balanced.box_centers)

    leaf_levels = levels[leaf_ids]
    leaf_sizes = balanced.root_extent * np.exp2(-leaf_levels.astype(np.float64))
    leaf_centers = centers[:, leaf_ids].T

    for i in range(len(leaf_ids) - 1):
        center_i = leaf_centers[i]
        size_i = leaf_sizes[i]
        level_i = int(leaf_levels[i])

        delta = np.abs(leaf_centers[i + 1 :] - center_i)
        chebyshev_dist = np.max(delta, axis=1)
        adjacency_threshold = 0.5 * (size_i + leaf_sizes[i + 1 :]) + 1.0e-15
        adjacent = chebyshev_dist <= adjacency_threshold
        if not np.any(adjacent):
            continue

        neighbor_levels = leaf_levels[i + 1 :][adjacent]
        assert np.all(np.abs(neighbor_levels - level_i) <= 1)

    assert int(np.max(levels)) <= initial_max_level
    # Balancing grades the tree away from the refined corner; it does not
    # refine the whole domain to the corner's level.
    assert np.unique(leaf_levels).size > 1
    assert leaf_ids.size < 4**initial_max_level


def test_enforce_level_restriction_nboxes_guard_is_fail_fast(monkeypatch):
    root = make_tree_of_boxes_root((np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
    tob = uniformly_refine_tree_of_boxes(root)
    tob = _refine_corner_leaf_chain(tob, 6)
    tob = _rebuild_tob_from_geometry(tob)

    monkeypatch.setenv(
        "VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES",
        str(int(tob.nboxes) - 1),
    )

    with pytest.raises(RuntimeError, match="nboxes limit exceeded"):
        _enforce_level_restriction(tob)


@pytest.mark.parametrize(
    ("dim", "nlevels", "adaptive", "target_extent_factor"),
    [
        (1, 1, False, 0.0),
        (2, 1, False, 0.5),
        (2, 4, False, 0.0),
        (2, 4, True, 0.5),
        (3, 3, False, 0.0),
        (3, 3, True, 0.25),
    ],
)
def test_build_particle_tree_loopty_invariants(
    ctx_factory, dim, nlevels, adaptive, target_extent_factor
):
    """Verify Loopty-accelerated ``build_particle_tree_from_box_tree`` invariants."""
    from collections import deque

    from boxtree.array_context import PyOpenCLArrayContext

    from volumential.mesh.tree import (
        _leaf_dfs_order,
        build_particle_tree_from_box_tree,
    )

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    actx = PyOpenCLArrayContext(queue)

    bt = BoxTree()
    bt.generate_uniform_boxtree(
        queue, root_vertex=np.full(dim, -1.0), root_extent=2.0, nlevels=nlevels
    )
    if adaptive:
        rf = np.zeros(bt.nboxes, dtype=bool)
        rf[bt.leaf_boxes[0]] = True
        rf[bt.leaf_boxes[-1]] = True
        bt.refine_and_coarsen(rf, np.zeros_like(rf))

    qbt = QuadratureOnBoxTree(bt)
    qpts = qbt.get_q_points_host()
    tree = build_particle_tree_from_box_tree(
        actx, bt, qpts, target_extent_factor=target_extent_factor
    )

    tob = bt._tree
    n_q = qpts.shape[0] // len(tob.leaf_boxes)

    # Independent BFS oracle traversing tob.box_child_ids in child-slot order
    bfs_order: list[int] = []
    bfs_q: deque[int] = deque([0])
    while bfs_q:
        ibox = bfs_q.popleft()
        bfs_order.append(ibox)
        for ch in tob.box_child_ids[:, ibox]:
            cid = int(ch)
            if cid != 0:
                bfs_q.append(cid)
    order = np.asarray(bfs_order, dtype=np.int64)
    old_to_new = np.empty(tob.nboxes, dtype=tob.box_id_dtype)
    old_to_new[order] = np.arange(tob.nboxes, dtype=tob.box_id_dtype)

    # Child/parent consistency and exact BFS level ordering
    child_ids = tree.box_child_ids.get(queue)[:, : tob.nboxes]
    parent_ids = tree.box_parent_ids.get(queue)
    assert int(parent_ids[0]) == 0
    for p in range(tob.nboxes):
        for kid in child_ids[:, p]:
            if int(kid) != 0:
                assert int(parent_ids[int(kid)]) == p

    # Exact DFS leaf ordering and particle permutation inverse
    leaf_order_old = [
        b
        for b in _leaf_dfs_order(tob.box_child_ids)
        if np.all(tob.box_child_ids[:, b] == 0)
    ]
    starts = tree.box_source_starts.get(queue)
    nonchild = tree.box_source_counts_nonchild.get(queue)
    cumul = tree.box_source_counts_cumul.get(queue)
    assert int(cumul[0]) == qpts.shape[0]
    for dfs_idx, old_b in enumerate(leaf_order_old):
        nb = int(old_to_new[old_b])
        assert int(starts[nb]) == dfs_idx * n_q
        assert int(nonchild[nb]) == n_q
        assert int(cumul[nb]) == n_q

    perm = tree.user_source_ids.get(queue)
    inv_perm = tree.sorted_target_ids.get(queue)
    assert np.array_equal(inv_perm[perm], np.arange(len(perm), dtype=inv_perm.dtype))
    for ax in range(dim):
        assert np.array_equal(tree.sources[ax].get(queue), qpts[perm, ax])

    if target_extent_factor:
        radii = tree.target_radii.get(queue)
        lower = tree.box_target_bounding_box_min.get(queue)[:, : tob.nboxes]
        upper = tree.box_target_bounding_box_max.get(queue)[:, : tob.nboxes]
        assert radii.shape == (qpts.shape[0],)
        for ax in range(dim):
            assert float(lower[ax, 0]) <= float(np.min(qpts[:, ax] - radii[inv_perm])) + 1e-14
            assert float(upper[ax, 0]) >= float(np.max(qpts[:, ax] + radii[inv_perm])) - 1e-14


def test_uniform_boxtree_edge_cases_and_max_nboxes(ctx_factory, monkeypatch):
    """Verify 1-level level_start_box_nrs, float32 root center, and nboxes guard."""
    queue = cl.CommandQueue(ctx_factory())

    # 1. Single-level uniform tree produces [0, 1] level_start_box_nrs
    bt1 = BoxTree()
    bt1.generate_uniform_boxtree(
        queue, root_vertex=np.array([-1.0, -1.0]), root_extent=2.0, nlevels=1
    )
    assert np.asarray(bt1._tree.level_start_box_nrs).tolist() == [0, 1]

    # 2. float32 root center matches make_tree_of_boxes_root across levels
    v32 = np.array([0.1, -0.3], dtype=np.float32)
    ext32 = np.float32(1.7)
    tmpl = make_tree_of_boxes_root((v32, v32 + ext32))
    bt32 = BoxTree()
    bt32.generate_uniform_boxtree(
        queue, root_vertex=v32, root_extent=ext32, nlevels=3, coord_dtype=np.float32
    )
    assert np.array_equal(bt32._tree.box_centers[:, 0], tmpl.box_centers[:, 0])

    # 3. VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES enforces nboxes cap before allocation
    monkeypatch.setenv("VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES", "4")
    with pytest.raises(RuntimeError, match="nboxes limit exceeded"):
        BoxTree().generate_uniform_boxtree(
            queue, root_vertex=np.array([-1.0, -1.0]), root_extent=2.0, nlevels=2
        )

    monkeypatch.setenv("VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES", "5")
    bt_ok = BoxTree()
    bt_ok.generate_uniform_boxtree(
        queue, root_vertex=np.array([-1.0, -1.0]), root_extent=2.0, nlevels=2
    )
    assert bt_ok.nboxes == 5


def test_tree_per_axis_int64_index_safety_and_overflow_guards(ctx_factory):
    """Verify per-axis 2D tree kernels avoid 3*N int32 wraparound & guard >= 2^31."""
    from types import SimpleNamespace

    from loopty.executor import emit_code

    from volumential._runtime.tensor_ops import _chunk_offsets, contains_nonfinite
    from volumential.mesh import _tree_kernels as tk
    from volumential.mesh.meshgen import build_geometry_info

    # 1. Per-axis tree kernels have strictly 2D (n_leaves, n_q) domains (no dim*N)
    #    and use 64-bit long arithmetic for particle/leaf range scaling.
    reorder_code = emit_code(
        tk.tree_reorder_leaf_axis_schedule("cpu").specialize(T_coord=np.float64)
    )
    assert "n_leaves" in reorder_code and "n_q" in reorder_code
    assert "dim" not in reorder_code
    bbox_code = emit_code(
        tk.tree_leaf_axis_bbox_schedule("cpu").specialize(T_coord=np.float64)
    )
    assert "n_leaves" in bbox_code and "n_q" in bbox_code
    assert "dim" not in bbox_code
    perm_code = emit_code(
        tk.tree_build_leaf_perms_schedule("cpu").specialize(T_pid=np.int32)
    )
    assert "long const n_q_val" in perm_code
    scale_code = emit_code(
        tk.tree_scale_box_ranges_schedule("cpu").specialize(T_id=np.int32)
    )
    assert "long const n_q_points" in scale_code

    # 2. Clean OverflowError when particle count exceeds int32 max (2^31 - 1)
    queue = cl.CommandQueue(ctx_factory())
    over_i32 = int(np.iinfo(np.int32).max) + 1
    with pytest.raises(OverflowError, match="int32"):
        _chunk_offsets(queue, over_i32, "cpu")
    with pytest.raises(OverflowError, match="int32"):
        tk.build_particle_tree_arrays_device(
            queue,
            old_child_ids_host=np.zeros((8, 1), dtype=np.int32),
            old_centers_host=np.zeros((3, 1), dtype=np.float64),
            old_levels_host=np.zeros(1, dtype=np.uint8),
            box_order_old_host=np.zeros(1, dtype=np.int32),
            old_to_new_host=np.zeros(1, dtype=np.int32),
            edge_children_host=np.empty(0, dtype=np.int32),
            edge_parents_host=np.empty(0, dtype=np.int32),
            bfs_level_starts_host=np.array([0, 1], dtype=np.int32),
            old_leaf_boxes_host=np.zeros(1, dtype=np.int32),
            q_points_host=SimpleNamespace(shape=(over_i32, 3)),
            root_extent=1.0,
            box_id_dtype=np.dtype(np.int32),
            box_level_dtype=np.dtype(np.uint8),
            coord_dtype=np.dtype(np.float64),
            flag_dtype=np.dtype(np.uint8),
            leaf_flag=1,
            parent_flag=2,
        )
    from volumential.mesh.meshgen import MeshGen3D

    fake_mesh = object.__new__(MeshGen3D)
    fake_mesh.boxtree = SimpleNamespace(
        _tree=SimpleNamespace(box_id_dtype=np.dtype(np.int32))
    )
    fake_mesh.n_active_cells = lambda: over_i32
    fake_mesh.n_q_points = 1
    with pytest.raises(OverflowError, match="int32"):
        build_geometry_info(queue.context, queue, dim=3, q_order=1, mesh=fake_mesh)

    # 3. Loopty contains_nonfinite detects NaN/Inf on float64 and complex128
    for arr_np, expected in (
        (np.array([1.0, -2.5, 0.0], dtype=np.float64), False),
        (np.array([1.0, np.nan, 0.0], dtype=np.float64), True),
        (np.array([1.0, -np.inf], dtype=np.float64), True),
        (np.array([1.0 + 2.0j, -3.0 + 0.0j], dtype=np.complex128), False),
        (np.array([1.0 + np.inf * 1j, 0.0 + 0.0j], dtype=np.complex128), True),
    ):
        assert contains_nonfinite(queue, cl.array.to_device(queue, arr_np)) is expected
