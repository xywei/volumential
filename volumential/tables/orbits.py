# SPDX-License-Identifier: MIT
"""List 1 interaction gallery enumeration and arithmetic ORBIT addressing.

Combines the geometric List 1 interaction gallery, closed-form arithmetic ORBIT
index/sign helpers, and the reduced-table arithmetic orbit reconstruction
builders consumed by near-field table marshalling and List 1 evaluators.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import permutations, product
from typing import Any, NamedTuple

import numpy as np


# {{{ TreeBox class
class TreeBox:
    """A minimalistic tree box used only to enumerate the gallery.

    Courtesy of: Andreas Klockner
    """

    def __init__(
        self, center: np.ndarray, radius: int, child_nlevels: int
    ) -> None:
        self.center = center
        self.radius = radius

        self.children: list[TreeBox] = []

        if child_nlevels:
            child_radius = radius // 2
            assert child_radius

            dimensions = len(center)

            for i in range(2**dimensions):
                child_center = center.copy()
                for idim in range(dimensions):
                    # 1 if that dimension bit is set, 0 if not
                    dim_indicator = int(bool(i & 1 << idim))
                    child_center[idim] += (2 * dim_indicator - 1) * child_radius

                self.children.append(
                    TreeBox(child_center, child_radius, child_nlevels - 1)
                )

    def draw(self) -> None:
        """Draw the box outline with :mod:`matplotlib` (2D boxes only)."""
        lx, ly = self.center - self.radius * 0.95
        hx, hy = self.center + self.radius * 0.95

        import matplotlib.pyplot as plt

        plt.plot([lx, lx, hx, hx, lx], [ly, hy, hy, ly, ly])


# }}} End TreeBox class


def build_tree(dimensions: int) -> TreeBox:
    """Build the four-level reference tree the gallery is enumerated on.

    Four levels deep means box centers land on a ``2**4 x 2**4`` integer grid.

    Courtesy of: Andreas Klockner
    """
    nlevels = 4
    root_radius = 2 ** (nlevels - 1)
    root = TreeBox(
        center=np.array(dimensions * [root_radius], np.int64),
        radius=root_radius,
        child_nlevels=nlevels - 1,
    )

    return root


def generate_boxes_on_level(box: TreeBox, ilevel: int) -> Iterator[TreeBox]:
    """Yield the descendants of *box* that sit *ilevel* levels below it.

    Courtesy of: Andreas Klockner
    """
    if ilevel:
        for child in box.children:
            yield from generate_boxes_on_level(child, ilevel - 1)
    else:
        yield box


def generate_boxes(box: TreeBox) -> Iterator[TreeBox]:
    """Yield *box* and all of its descendants.

    Courtesy of: Andreas Klockner
    """
    yield box

    for child in box.children:
        yield from generate_boxes(child)


def linf_dist(box1: TreeBox, box2: TreeBox) -> float:
    """Return the :math:`\\ell^\\infty` gap between two boxes (0 if adjacent).

    Courtesy of: Andreas Klockner
    """
    return np.max(np.abs(box1.center - box2.center) - (box1.radius + box2.radius))


def generate_interactions(dimensions: int) -> list[tuple[TreeBox, TreeBox]]:
    """Return every (target box, source box) pair that touches, in *dimensions*.

    Target boxes are taken from level 2 of the reference tree and kept away
    from the domain boundary, so that their neighborhoods are complete. Source
    boxes are drawn from all levels, which is what makes the gallery cover
    mixed-level interactions.

    Courtesy of: Andreas Klockner
    """
    root = build_tree(dimensions)
    root_radius = root.radius

    min_cutoff = root_radius >> 2
    max_cutoff = 2 * root_radius - min_cutoff

    target_boxes = [
        box
        for box in generate_boxes_on_level(root, 2)
        if np.min(box.center) > min_cutoff and np.max(box.center) < max_cutoff
    ]

    return [
        (tbox, sbox)
        for tbox in target_boxes
        for sbox in generate_boxes(root)
        if linf_dist(tbox, sbox) == 0
    ]


def postprocess_interactions(
    near_neighbor_interactions: Sequence[tuple[TreeBox, TreeBox]],
) -> list[tuple[int, ...]]:
    """Reduce touching box pairs to the sorted set of distinct case vectors."""
    unique_interaction_vectors = set()

    for tbox, sbox in near_neighbor_interactions:
        unique_interaction_vectors.add(tuple(tbox.center - sbox.center))

    # Add interactions within the same box
    tb0, _ = near_neighbor_interactions[0]
    unique_interaction_vectors.add(tuple(tb0.center - tb0.center))

    return sorted(unique_interaction_vectors)


class List1Gallery(NamedTuple):
    """The list 1 gallery for one dimension."""

    #: Sorted list of distinct case vectors, each a tuple of integers in units
    #: of a quarter of the target box width.
    vec_list: list[tuple[int, ...]]

    #: Maps a case vector to its index into :attr:`case_indices`.
    case_encode: Callable[[Sequence[int]], int]

    #: Lookup table from encoded case vector to case id, ``-1`` where no case
    #: vector maps to that slot.
    case_indices: np.ndarray


def generate_list1_gallery(dim: int) -> List1Gallery:
    """Generate a *list1* that serves as the gallery for all possible *list1*
    interactions with given dimension and order.

    The returned value is a :class:`List1Gallery`, which unpacks as the
    ``(vec_list, case_encode, case_indices)`` triple it has always been.
    """
    # contains each sourcebox.center-to-targetbox.center vector
    # source box is 4x4 to make all involved lengths to be integers
    vec_list = postprocess_interactions(generate_interactions(dim))

    distinct_numbers = set()
    for vec in vec_list:
        for cvc in vec:
            distinct_numbers.add(cvc)

    # contains a lookup table for case indices
    base = len(range(min(distinct_numbers), max(distinct_numbers) + 1))
    case_indices = -np.ones(base**dim, dtype=int)
    shift = -min(distinct_numbers)

    def case_encode(case_vec: Sequence[int]) -> int:
        table_id = 0
        for cvc in case_vec:
            table_id = table_id * base + (cvc + shift)
        return int(table_id)

    case_id = 0
    for vec in vec_list:
        case_indices[case_encode(vec)] = case_id
        case_id += 1

    assert len(vec_list) == case_id

    return List1Gallery(vec_list, case_encode, case_indices)


# vim: ft=pyopencl:fdm=marker


# {{{ Arithmetic ORBIT addressing


def _encode_mode_axes(axes: Sequence[int], q_order: int) -> int:
    """Pack per-axis mode indices into a single base-*q_order* mode id."""
    result = 0
    for axis_value in axes:
        result = result * int(q_order) + int(axis_value)
    return int(result)


def _decode_mode_axes(mode_id: int, q_order: int, dim: int) -> list[int]:
    """Unpack a base-*q_order* mode id into its *dim* per-axis indices."""
    axes = [0] * int(dim)
    residual = int(mode_id)
    for iaxis in range(int(dim) - 1, -1, -1):
        axes[iaxis] = residual % int(q_order)
        residual //= int(q_order)
    return axes


def _case_arithmetic_axis_descriptors(
    case_vec,
    *,
    axis_groups=None,
    direction_signs=None,
):
    case_vec = [int(val) for val in case_vec]
    dim = len(case_vec)
    axis_group_specs = tuple(
        tuple(int(axis) for axis in group)
        for group in ((tuple(range(dim)),) if axis_groups is None else axis_groups)
    )
    direction_signs = (
        np.zeros(dim, dtype=np.int8)
        if direction_signs is None
        else np.asarray(direction_signs, dtype=np.int8)
    )

    axis_perm = np.empty(dim, dtype=np.uint8)
    axis_signs = np.empty(dim, dtype=np.int8)
    axis_group_ids = np.empty(dim, dtype=np.uint8)
    next_runtime_group = 0

    active_group_specs, inactive_group_specs = [], []
    for group in axis_group_specs:
        out_axes = tuple(sorted(group))
        n_active = sum(direction_signs[ax] != 0 for ax in out_axes)
        if n_active:
            if n_active != len(out_axes):
                raise ValueError("directional arithmetic groups cannot mix active axes")
            active_group_specs.append(out_axes)
        else:
            inactive_group_specs.append(out_axes)

    if active_group_specs:
        sorted_active = tuple(sorted(ax for g in active_group_specs for ax in g))
        perm_opts = [tuple(permutations(g)) for g in active_group_specs]

        def _candidate(line_sign, permuted_groups):
            perm_map, sign_map = {}, {}
            for out_axes, perm_axes in zip(active_group_specs, permuted_groups, strict=True):
                for oa, ia in zip(out_axes, perm_axes, strict=True):
                    perm_map[oa] = ia
                    sign_map[oa] = line_sign * int(direction_signs[oa]) * int(direction_signs[ia])
            key = (
                tuple(case_vec[perm_map[ax]] * sign_map[ax] for ax in sorted_active),
                tuple(perm_map[ax] for ax in sorted_active),
            )
            return key, perm_map, sign_map

        _, best_perm, best_sign = min(
            (_candidate(ls, pg) for ls in (-1, 1) for pg in product(*perm_opts)),
            key=lambda cand: cand[0],
        )
        for oa in sorted_active:
            axis_perm[oa] = best_perm[oa]
            axis_signs[oa] = best_sign[oa]
            axis_group_ids[oa] = next_runtime_group
            next_runtime_group += 1

    for out_axes in inactive_group_specs:
        free_order = sorted(out_axes, key=lambda ax: (-abs(case_vec[ax]), ax))
        last_abs = None
        cur_group = next_runtime_group - 1
        for oa, ia in zip(out_axes, free_order, strict=True):
            val = case_vec[ia]
            if last_abs != abs(val):
                cur_group += 1
                last_abs = abs(val)
            axis_perm[oa] = ia
            axis_signs[oa] = -int(np.sign(val))
            axis_group_ids[oa] = cur_group
        next_runtime_group = cur_group + 1

    return axis_perm, axis_signs, axis_group_ids


def _canonical_case_from_axis_descriptors(case_vec, axis_perm, axis_sign):
    return [
        0 if int(s) == 0 else int(case_vec[int(ia)]) * int(s)
        for ia, s in zip(axis_perm, axis_sign, strict=True)
    ]


def _kernel_axis_preserving_arithmetic_symmetry(table, reconstruction_maps):
    dim = int(table.dim)
    fixed_axes = set()
    axis_sign_power = np.zeros(dim, dtype=np.uint8)
    direction_signs = np.zeros(dim, dtype=np.int8)
    direction_sign_axis = -1
    direction_abs_group = np.full(dim, -1, dtype=np.int16)
    direction_sign_power = np.uint8(0)
    direction_vector = None
    has_directional_source = False

    kernel = table.integral_knl
    while kernel is not None:
        cls_name = kernel.__class__.__name__
        if cls_name in {"AxisTargetDerivative", "AxisSourceDerivative"}:
            axis = int(kernel.axis)
            if not (0 <= axis < dim):
                return None
            fixed_axes.add(axis)
            axis_sign_power[axis] ^= np.uint8(1)
        elif cls_name == "DirectionalSourceDerivative":
            src_dir = getattr(kernel, "_volumential_source_direction", None)
            if src_dir is None:
                return None
            src_dir = np.asarray(src_dir, dtype=np.float64).ravel()
            if src_dir.shape != (dim,):
                return None
            direction_sign_power ^= np.uint8(1)
            if has_directional_source:
                if not np.allclose(src_dir, direction_vector):
                    return None
            else:
                active_axes = tuple(
                    int(ax)
                    for ax in np.flatnonzero(np.abs(src_dir) > 100 * np.finfo(np.float64).eps)
                )
                if not active_axes:
                    return None
                direction_signs[list(active_axes)] = np.sign(src_dir[list(active_axes)]).astype(np.int8)
                abs_groups = []
                for ax in active_axes:
                    aval = abs(float(src_dir[ax]))
                    for gid, gabs in enumerate(abs_groups):
                        if np.isclose(aval, gabs):
                            direction_abs_group[ax] = gid
                            break
                    else:
                        direction_abs_group[ax] = len(abs_groups)
                        abs_groups.append(aval)
                direction_sign_axis = active_axes[0]
                direction_vector = src_dir.copy()
                has_directional_source = True
        elif not hasattr(kernel, "inner_kernel"):
            break
        kernel = getattr(kernel, "inner_kernel", None)

    # Partition axes by direction_abs_group (active >= 0 first, then inactive -1)
    unique_gids = [int(g) for g in sorted(np.unique(direction_abs_group)) if g >= 0] + [-1]
    axis_groups_list = []
    for gid in unique_gids:
        g_axes = [ax for ax in range(dim) if int(direction_abs_group[ax]) == gid]
        axis_groups_list.extend((ax,) for ax in g_axes if ax in fixed_axes)
        free = tuple(ax for ax in g_axes if ax not in fixed_axes)
        if free:
            axis_groups_list.append(free)
    axis_groups = tuple(axis_groups_list)

    expected = set()
    for sign_tuple in product((-1, 1), repeat=dim):
        for perm_tuple in permutations(range(dim)):
            if any(perm_tuple[ax] != ax for ax in fixed_axes):
                continue
            line_sign = 1
            if has_directional_source:
                line_sign = None
                valid = True
                for oa, ia in enumerate(perm_tuple):
                    od, id_ = int(direction_signs[oa]), int(direction_signs[ia])
                    if od == 0 or id_ == 0:
                        if od != id_:
                            valid = False
                            break
                        continue
                    if int(direction_abs_group[oa]) != int(direction_abs_group[ia]):
                        valid = False
                        break
                    cand = sign_tuple[ia] * od * id_
                    if line_sign is None:
                        line_sign = cand
                    elif cand != line_sign:
                        valid = False
                        break
                if not valid or line_sign is None:
                    continue

            t_sign = line_sign if direction_sign_power else 1
            for ax in range(dim):
                if axis_sign_power[ax]:
                    t_sign *= sign_tuple[ax]
            expected.add((sign_tuple, perm_tuple, int(t_sign)))

    signatures = reconstruction_maps.get("transform_signatures")
    if signatures is None:
        return None
    actual = {
        (tuple(int(v) for v in st), tuple(int(v) for v in pt), int(ts))
        for (st, pt), ts in zip(
            signatures,
            np.asarray(reconstruction_maps["transform_signs"], dtype=np.int8),
            strict=True,
        )
    }
    if actual != expected or len(actual) != len(signatures):
        return None

    return {
        "axis_groups": axis_groups,
        "axis_sign_power": axis_sign_power,
        "axis_direction_signs": direction_signs,
        "direction_sign_axis": int(direction_sign_axis if direction_sign_power else -1),
    }


def _canonicalize_arithmetic_entry_axes(
    case_id,
    source_mode_id,
    target_point_id,
    *,
    case_axis_perm,
    case_axis_sign,
    case_axis_group,
    axis_sign_power=None,
    axis_direction_signs=None,
    direction_sign_axis=-1,
    q_order,
    dim,
):
    if axis_sign_power is None:
        axis_sign_power = np.zeros(int(dim), dtype=np.uint8)
    if axis_direction_signs is None:
        axis_direction_signs = np.zeros(int(dim), dtype=np.int8)

    source_axes_raw = _decode_mode_axes(source_mode_id, q_order, dim)
    target_axes_raw = _decode_mode_axes(target_point_id, q_order, dim)

    source_axes = []
    target_axes = []
    groups = []
    axis_signs = []
    entry_sign = 1
    for out_axis in range(int(dim)):
        in_axis = int(case_axis_perm[case_id, out_axis])
        axis_sign = int(case_axis_sign[case_id, out_axis])
        source_axis = source_axes_raw[in_axis]
        target_axis = target_axes_raw[in_axis]
        applied_axis_sign = 1

        if axis_sign < 0:
            source_axis = int(q_order) - 1 - source_axis
            target_axis = int(q_order) - 1 - target_axis
            applied_axis_sign = -1
        elif axis_sign == 0:
            flipped_source = int(q_order) - 1 - source_axis
            flipped_target = int(q_order) - 1 - target_axis
            if (flipped_source, flipped_target) < (source_axis, target_axis):
                source_axis = flipped_source
                target_axis = flipped_target
                applied_axis_sign = -1

        if int(axis_sign_power[in_axis]):
            entry_sign *= applied_axis_sign
        if int(direction_sign_axis) == out_axis:
            entry_sign *= (
                applied_axis_sign
                * int(axis_direction_signs[in_axis])
                * int(axis_direction_signs[out_axis])
            )

        source_axes.append(source_axis)
        target_axes.append(target_axis)
        groups.append(int(case_axis_group[case_id, out_axis]))
        axis_signs.append(axis_sign)

    return source_axes, target_axes, groups, axis_signs, entry_sign


def _evaluate_arithmetic_orbit_entry(
    case_id,
    source_mode_id,
    target_point_id,
    *,
    case_orbit_ranks,
    case_axis_perm,
    case_axis_sign,
    case_axis_group,
    axis_sign_power=None,
    axis_direction_signs=None,
    direction_sign_axis=-1,
    q_order,
    dim,
):
    source_axes, target_axes, groups, _, entry_sign = (
        _canonicalize_arithmetic_entry_axes(
            case_id,
            source_mode_id,
            target_point_id,
            case_axis_perm=case_axis_perm,
            case_axis_sign=case_axis_sign,
            case_axis_group=case_axis_group,
            axis_sign_power=axis_sign_power,
            axis_direction_signs=axis_direction_signs,
            direction_sign_axis=direction_sign_axis,
            q_order=q_order,
            dim=dim,
        )
    )

    def compare_swap(iaxis, jaxis):
        if groups[iaxis] != groups[jaxis]:
            return
        if (source_axes[jaxis], target_axes[jaxis]) < (
            source_axes[iaxis],
            target_axes[iaxis],
        ):
            source_axes[iaxis], source_axes[jaxis] = (
                source_axes[jaxis],
                source_axes[iaxis],
            )
            target_axes[iaxis], target_axes[jaxis] = (
                target_axes[jaxis],
                target_axes[iaxis],
            )

    if int(dim) == 2:
        compare_swap(0, 1)
    elif int(dim) == 3:
        compare_swap(0, 1)
        compare_swap(1, 2)
        compare_swap(0, 1)
        compare_swap(0, 2)
    else:
        raise NotImplementedError("scalar arithmetic ORBIT supports dim 2 or 3")

    canonical_source = _encode_mode_axes(source_axes, q_order)
    canonical_target = _encode_mode_axes(target_axes, q_order)
    n_q_points = int(q_order) ** int(dim)
    entry_id = (
        int(case_orbit_ranks[case_id]) * n_q_points * n_q_points
        + canonical_source * n_q_points
        + canonical_target
    )
    return int(entry_id), int(entry_sign)


def _rank_multiset(values: Sequence[int], alphabet_size: int) -> int:
    """Rank a sorted multiset of symbols in colex order over the alphabet."""
    values = [int(value) for value in values]
    alphabet_size = int(alphabet_size)
    rank = 0
    min_allowed = 0
    nvalues = len(values)

    for i, value in enumerate(values):
        remaining = nvalues - i - 1
        for candidate in range(min_allowed, value):
            rank += math.comb(alphabet_size - candidate + remaining - 1, remaining)
        min_allowed = value

    return int(rank)


def _compact_arithmetic_case_value_count(case_axis_sign, case_axis_group, q_order):
    case_axis_sign = np.asarray(case_axis_sign, dtype=np.int8)
    case_axis_group = np.asarray(case_axis_group, dtype=np.int64)
    pair_count = int(q_order) * int(q_order)
    folded_pair_count = (pair_count + 1) // 2
    value_count = 1

    for group_id in range(int(np.max(case_axis_group)) + 1):
        axes = np.flatnonzero(case_axis_group == group_id)
        if len(axes) == 0:
            continue
        alphabet_size = (
            folded_pair_count
            if np.any(case_axis_sign[axes] == 0)
            else pair_count
        )
        value_count *= math.comb(int(alphabet_size) + len(axes) - 1, len(axes))

    return int(value_count)


def _evaluate_compact_arithmetic_orbit_entry(
    case_id,
    source_mode_id,
    target_point_id,
    *,
    case_orbit_ranks,
    case_value_offsets,
    case_axis_perm,
    case_axis_sign,
    case_axis_group,
    axis_sign_power=None,
    axis_direction_signs=None,
    direction_sign_axis=-1,
    q_order,
    dim,
):
    source_axes, target_axes, groups, axis_signs, entry_sign = (
        _canonicalize_arithmetic_entry_axes(
            case_id,
            source_mode_id,
            target_point_id,
            case_axis_perm=case_axis_perm,
            case_axis_sign=case_axis_sign,
            case_axis_group=case_axis_group,
            axis_sign_power=axis_sign_power,
            axis_direction_signs=axis_direction_signs,
            direction_sign_axis=direction_sign_axis,
            q_order=q_order,
            dim=dim,
        )
    )

    pair_codes = [
        int(source_axis) * int(q_order) + int(target_axis)
        for source_axis, target_axis in zip(source_axes, target_axes, strict=True)
    ]
    pair_count = int(q_order) * int(q_order)
    folded_pair_count = (pair_count + 1) // 2

    group_ranks = []
    group_value_counts = []
    for group_id in range(max(groups) + 1):
        axes = [axis for axis, group in enumerate(groups) if group == group_id]
        if not axes:
            group_ranks.append(0)
            group_value_counts.append(1)
            continue

        alphabet_size = (
            folded_pair_count
            if any(axis_signs[axis] == 0 for axis in axes)
            else pair_count
        )
        group_values = sorted(pair_codes[axis] for axis in axes)
        group_ranks.append(_rank_multiset(group_values, alphabet_size))
        group_value_counts.append(
            math.comb(int(alphabet_size) + len(axes) - 1, len(axes))
        )

    compact_pair_rank = 0
    for group_rank, group_value_count in zip(
        group_ranks,
        group_value_counts,
        strict=True,
    ):
        compact_pair_rank = compact_pair_rank * int(group_value_count) + int(group_rank)

    case_rank = int(case_orbit_ranks[case_id])
    return int(case_value_offsets[case_rank]) + compact_pair_rank, int(entry_sign)


def _entry_has_odd_reconstruction_stabilizer(
    case_id,
    source_mode_id,
    target_point_id,
    reconstruction_maps,
):
    tcm = np.asarray(reconstruction_maps["transform_case_map"])
    tqm = np.asarray(reconstruction_maps["transform_qpoint_map"])
    ts = np.asarray(reconstruction_maps["transform_signs"])
    return bool(
        np.any(
            (ts < 0)
            & (tcm[:, int(case_id)] == int(case_id))
            & (tqm[:, int(source_mode_id)] == int(source_mode_id))
            & (tqm[:, int(target_point_id)] == int(target_point_id))
        )
    )


def build_arithmetic_case_metadata(
    table, arithmetic_symmetry: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Build the per-case arithmetic ORBIT descriptors for *table*.

    :arg table: A ``NearFieldInteractionTable`` from
        :mod:`volumential.tables.table`.
    :arg arithmetic_symmetry: Optional kernel symmetry description, as returned
        by the kernel analysis in the expansion wrangler. ``None`` requests the
        symmetry-free (scalar) descriptors.
    :returns: A dict of descriptor arrays and counts, or ``None`` when the
        case orbit count or the compact entry count overflows the index dtypes
        the generated kernel uses.
    """
    if arithmetic_symmetry is None:
        axis_groups = None
        axis_sign_power = np.zeros(int(table.dim), dtype=np.uint8)
        axis_direction_signs = np.zeros(int(table.dim), dtype=np.int8)
        direction_sign_axis = -1
    else:
        axis_groups = arithmetic_symmetry["axis_groups"]
        axis_sign_power = np.asarray(
            arithmetic_symmetry["axis_sign_power"], dtype=np.uint8
        )
        axis_direction_signs = np.asarray(
            arithmetic_symmetry["axis_direction_signs"], dtype=np.int8
        )
        direction_sign_axis = int(arithmetic_symmetry["direction_sign_axis"])

    case_vecs = np.asarray(table.interaction_case_vecs, dtype=np.int32)
    canonical_case_ids = np.empty(table.n_cases, dtype=np.int32)
    case_axis_perm = np.empty((table.n_cases, table.dim), dtype=np.uint8)
    case_axis_sign = np.empty((table.n_cases, table.dim), dtype=np.int8)
    case_axis_group = np.empty((table.n_cases, table.dim), dtype=np.uint8)

    for case_id, case_vec in enumerate(case_vecs):
        axis_perm, axis_sign, axis_group = _case_arithmetic_axis_descriptors(
            case_vec,
            axis_groups=axis_groups,
            direction_signs=axis_direction_signs,
        )
        canonical_vec = _canonical_case_from_axis_descriptors(
            case_vec,
            axis_perm,
            axis_sign,
        )
        canonical_case_ids[case_id] = int(
            table.case_indices[table.case_encode(canonical_vec)]
        )
        case_axis_perm[case_id, :] = axis_perm
        case_axis_sign[case_id, :] = axis_sign
        case_axis_group[case_id, :] = axis_group

    unique_canonical_case_ids = np.unique(canonical_case_ids)
    if len(unique_canonical_case_ids) > np.iinfo(np.uint16).max:
        return None

    canonical_case_rank_by_id = {
        int(case_id): rank for rank, case_id in enumerate(unique_canonical_case_ids)
    }
    case_orbit_ranks = np.empty(table.n_cases, dtype=np.uint16)
    for case_id in range(table.n_cases):
        case_orbit_ranks[case_id] = canonical_case_rank_by_id[
            int(canonical_case_ids[case_id])
        ]

    case_value_counts = np.empty(len(unique_canonical_case_ids), dtype=np.int64)
    for case_rank, canonical_case_id in enumerate(unique_canonical_case_ids):
        case_value_counts[case_rank] = _compact_arithmetic_case_value_count(
            case_axis_sign[canonical_case_id],
            case_axis_group[canonical_case_id],
            table.quad_order,
        )

    case_value_offsets_i64 = np.zeros(
        len(unique_canonical_case_ids) + 1, dtype=np.int64
    )
    case_value_offsets_i64[1:] = np.cumsum(case_value_counts, dtype=np.int64)
    if case_value_offsets_i64[-1] > np.iinfo(np.int32).max:
        return None

    return {
        "canonical_case_ids": unique_canonical_case_ids.astype(np.int32),
        "case_orbit_ranks": case_orbit_ranks,
        "case_axis_perm": case_axis_perm,
        "case_axis_sign": case_axis_sign,
        "case_axis_group": case_axis_group,
        "case_value_offsets": case_value_offsets_i64.astype(np.int32),
        "case_value_offsets_i64": case_value_offsets_i64,
        "axis_sign_power": axis_sign_power,
        "axis_direction_signs": axis_direction_signs,
        "direction_sign_axis": int(direction_sign_axis),
        "n_compact_entries": int(case_value_offsets_i64[-1]),
    }


def enumerate_scalar_arithmetic_representatives(table, metadata) -> np.ndarray:
    """List the full-table entry id of each compact arithmetic representative.

    The result is indexed by compact entry id, so ``entry_ids[i]`` is the
    ``case_id * n_pairs + source_mode_id * n_q_points + target_point_id``
    address that compact slot ``i`` stands for: canonical cases in the
    metadata's order, within a case the product over the axis groups (the
    last group fastest) of each group's sorted per-axis codes ``s q + t`` in
    lexicographic order.  Built case by case with array operations, so memory
    is the output and one case's temporaries.
    """
    q_order = int(table.quad_order)
    pair_count = q_order * q_order
    folded_pair_count = (pair_count + 1) // 2
    dim = int(table.dim)
    weights = np.array([q_order ** (dim - 1 - i) for i in range(dim)], dtype=np.int64)
    canonical_case_ids = np.asarray(metadata["canonical_case_ids"], dtype=np.int32)
    case_axis_sign = np.asarray(metadata["case_axis_sign"], dtype=np.int8)
    case_axis_group = np.asarray(metadata["case_axis_group"], dtype=np.uint8)
    case_value_offsets = np.asarray(metadata["case_value_offsets_i64"], dtype=np.int64)

    entry_ids = np.empty(int(metadata["n_compact_entries"]), dtype=np.int64)
    for case_rank, case_id_raw in enumerate(canonical_case_ids.tolist()):
        case_id = int(case_id_raw)
        case_groups = case_axis_group[case_id]
        case_signs = case_axis_sign[case_id]
        group_axes = []
        group_tuples = []
        for group_id in range(int(np.max(case_groups)) + 1):
            axes = np.flatnonzero(case_groups == group_id).astype(int).tolist()
            alphabet_size = (
                folded_pair_count if np.any(case_signs[axes] == 0) else pair_count
            )
            group_axes.append(axes)
            group_tuples.append(_multisets(alphabet_size, len(axes)))

        grids = np.meshgrid(
            *[np.arange(len(tup)) for tup in group_tuples], indexing="ij"
        )
        n_values = int(np.prod([len(tup) for tup in group_tuples]))
        code = np.zeros((n_values, dim), dtype=np.int64)
        for axes, tup, grid in zip(group_axes, group_tuples, grids, strict=True):
            picked = tup[grid.ravel()]
            for k, axis in enumerate(axes):
                code[:, axis] = picked[:, k]

        start = int(case_value_offsets[case_rank])
        entry_ids[start:start + n_values] = (
            np.int64(case_id) * np.int64(table.n_pairs)
            + ((code // q_order) @ weights) * np.int64(table.n_q_points)
            + (code % q_order) @ weights
        )

    return entry_ids


def decode_mode_axes_all(n_q: int, q_order: int, dim: int) -> np.ndarray:
    """Decode every mode id ``0..n_q-1`` into a ``(n_q, dim)`` int32 axis grid."""
    axes = np.empty((n_q, dim), dtype=np.int32)
    rem = np.arange(n_q, dtype=np.int64)
    for ax in range(dim - 1, -1, -1):
        axes[:, ax] = rem % q_order
        rem //= q_order
    return axes


def evaluate_case_compact_arithmetic_entries(
    case_id: int,
    *,
    s_raw: np.ndarray,
    t_raw: np.ndarray,
    case_orbit_ranks: np.ndarray,
    case_value_offsets: np.ndarray,
    case_axis_perm: np.ndarray,
    case_axis_sign: np.ndarray,
    case_axis_group: np.ndarray,
    axis_sign_power: np.ndarray,
    axis_direction_signs: np.ndarray,
    direction_sign_axis: int,
    q_order: int,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized compact arithmetic ORBIT mapping for the pairs of *case_id*.

    *s_raw* holds the source-mode digits as ``(n_s, 1, dim)`` and *t_raw* the
    target-point digits as ``(1, n_t, dim)``: every mode and point gives the
    whole ``(n_q, n_q)`` block, and a slice of the source modes gives a
    window of its rows.  Returns ``(entry_ids, entry_signs)`` of shape
    ``(n_s, n_t)`` with dtypes ``int64`` and ``int8``, matching
    ``_evaluate_compact_arithmetic_orbit_entry`` element-for-element.
    """
    shape = (int(s_raw.shape[0]), int(t_raw.shape[1]))
    perm = case_axis_perm[case_id]
    sgn = case_axis_sign[case_id]
    grp = case_axis_group[case_id]
    pair_count = q_order * q_order
    folded_pair_count = (pair_count + 1) // 2

    pair_codes: list[np.ndarray] = []
    entry_sign = np.ones(shape, dtype=np.int8)
    for out_ax in range(dim):
        in_ax = int(perm[out_ax])
        ax_sgn = int(sgn[out_ax])
        sa = np.broadcast_to(s_raw[:, :, in_ax], shape)
        ta = np.broadcast_to(t_raw[:, :, in_ax], shape)

        if ax_sgn < 0:
            sa = (q_order - 1) - sa
            ta = (q_order - 1) - ta
            applied: np.int8 | np.ndarray = np.int8(-1)
        elif ax_sgn == 0:
            sf = (q_order - 1) - sa
            tf = (q_order - 1) - ta
            flip = (sf < sa) | ((sf == sa) & (tf < ta))
            sa = np.where(flip, sf, sa)
            ta = np.where(flip, tf, ta)
            applied = np.where(flip, np.int8(-1), np.int8(1))
        else:
            applied = np.int8(1)

        if int(axis_sign_power[in_ax]):
            entry_sign = (entry_sign * applied).astype(np.int8, copy=False)
        if direction_sign_axis == out_ax:
            factor = int(axis_direction_signs[in_ax]) * int(
                axis_direction_signs[out_ax]
            )
            entry_sign = (entry_sign * applied * np.int8(factor)).astype(
                np.int8, copy=False
            )

        pair_codes.append((sa * q_order + ta).astype(np.int64))

    compact_rank = np.zeros(shape, dtype=np.int64)
    for g_id in range(int(np.max(grp)) + 1):
        g_axes = [ax for ax in range(dim) if int(grp[ax]) == g_id]
        if not g_axes:
            continue
        alpha = (
            folded_pair_count
            if any(int(sgn[ax]) == 0 for ax in g_axes)
            else pair_count
        )
        k = len(g_axes)
        if k == 1:
            g_cnt = alpha
            g_rank = pair_codes[g_axes[0]]
        elif k == 2:
            p0, p1 = pair_codes[g_axes[0]], pair_codes[g_axes[1]]
            lo = np.minimum(p0, p1)
            hi = np.maximum(p0, p1)
            g_cnt = (alpha * (alpha + 1)) // 2
            g_rank = g_cnt - ((alpha - lo) * (alpha - lo + 1)) // 2 + (hi - lo)
        elif k == 3:
            p0, p1, p2 = (
                pair_codes[g_axes[0]],
                pair_codes[g_axes[1]],
                pair_codes[g_axes[2]],
            )
            lo = np.minimum(np.minimum(p0, p1), p2)
            hi = np.maximum(np.maximum(p0, p1), p2)
            mid = p0 + p1 + p2 - lo - hi
            g_cnt = (alpha * (alpha + 1) * (alpha + 2)) // 6
            g_rank = (
                g_cnt
                - ((alpha - lo) * (alpha - lo + 1) * (alpha - lo + 2)) // 6
                + ((alpha - lo) * (alpha - lo + 1)) // 2
                - ((alpha - mid) * (alpha - mid + 1)) // 2
                + (hi - mid)
            )
        else:
            raise NotImplementedError("arithmetic ORBIT supports dim 2 or 3")
        compact_rank = compact_rank * g_cnt + g_rank

    entry_ids = int(case_value_offsets[int(case_orbit_ranks[case_id])]) + compact_rank
    return entry_ids, entry_sign


# }}} Arithmetic ORBIT addressing


# {{{ Arithmetic ORBIT table reconstruction


_ARITHMETIC_RECONSTRUCTION_KINDS = {
    "scalar-arithmetic-orbit",
    "signed-arithmetic-orbit",
}


#: Table entries a List 1 payload visits at once while it lays out, packs and
#: unpacks a symmetry-reduced table: a window of whole source-mode rows of
#: one case (at least one row).
ORBIT_BLOCK_WINDOW_ENTRIES = 1 << 20


def _window_rows(n_q: int, window: int) -> int:
    """Source-mode rows per window of at most *window* entries (at least one)."""
    return max(1, int(window) // max(1, int(n_q)))


def _distinct_count(ids: np.ndarray, *, chunk: int = ORBIT_BLOCK_WINDOW_ENTRIES) -> int:
    """``len(np.unique(ids))``, holding at most one sorted copy of *ids*.

    Strictly ascending ids are counted without a copy; otherwise one sorted
    copy is compared with itself shifted by one, *chunk* entries at a time.
    """
    ids = np.asarray(ids).ravel()
    n = int(ids.size)
    if n <= 1:
        return n
    step = max(1, int(chunk))
    if all(
        np.all(ids[start:start + step] > ids[start - 1:start + step - 1])
        for start in range(1, n, step)
    ):
        return n
    ordered = np.sort(ids)
    return 1 + sum(
        int(np.count_nonzero(
            ordered[start:start + step] != ordered[start - 1:start + step - 1]))
        for start in range(1, n, step)
    )


def _representative_reader(table, table_entry_ids, table_entry_scales):
    """``read(case_id, s0, s1) -> (rep, sign)`` over source rows ``s0:s1`` of a case.

    The representative and sign of every entry ``(case_id, s, t)`` with
    ``s0 <= s < s1``, flattened row-major: by the closed-form fold of the
    table's orbit structure when it has one, otherwise from the generic
    canonicalization's maps, or from caller-given per-entry arrays (the
    position of each entry's representative among the generic
    representatives, and its scale).
    """
    n_pairs = int(table.n_pairs)
    n_q = int(table.n_q_points)
    if table_entry_ids is not None:
        representative_entry_ids = np.asarray(
            table._get_orbit_canonical_info()["entry_ids"], dtype=np.int64
        )
        positions = np.asarray(table_entry_ids, dtype=np.int32)
        expected_scales = np.real(np.asarray(table_entry_scales)).astype(np.int8)

        def read_given(case_id: int, s0: int, s1: int):
            lo = case_id * n_pairs + s0 * n_q
            hi = case_id * n_pairs + s1 * n_q
            return representative_entry_ids[positions[lo:hi]], expected_scales[lo:hi]

        return read_given

    structure = (
        table._get_orbit_structure() if hasattr(table, "_get_orbit_structure") else None
    )
    if structure is not None:
        def read_folded(case_id: int, s0: int, s1: int):
            return _fold_case_rows(structure, case_id, s0, s1)

        return read_folded

    orbit_info = table._get_orbit_canonical_info()
    canonical_entry_ids = np.asarray(orbit_info["canonical_entry_ids"], dtype=np.int64)
    canonical_signs = np.real(np.asarray(orbit_info["canonical_scales"])).astype(np.int8)

    def read_generic(case_id: int, s0: int, s1: int):
        lo = case_id * n_pairs + s0 * n_q
        hi = case_id * n_pairs + s1 * n_q
        return canonical_entry_ids[lo:hi], canonical_signs[lo:hi]

    return read_generic


def _odd_stabilizer_mask(case_id, source_ids, target_ids, reconstruction_maps):
    """Whether an odd-character transform fixes each entry ``(case_id, s, t)``."""
    tcm = np.asarray(reconstruction_maps["transform_case_map"])
    tqm = np.asarray(reconstruction_maps["transform_qpoint_map"])
    ts = np.asarray(reconstruction_maps["transform_signs"])
    candidates = np.flatnonzero((ts < 0) & (tcm[:, int(case_id)] == int(case_id)))
    if candidates.size == 0:
        return np.zeros(len(source_ids), dtype=bool)
    qmaps = tqm[candidates]
    return np.any(
        (qmaps[:, source_ids] == source_ids[None, :])
        & (qmaps[:, target_ids] == target_ids[None, :]),
        axis=0,
    )


def _build_arithmetic_orbit_reconstruction(
    table,
    table_entry_ids=None,
    table_entry_scales=None,
    *,
    window: int = ORBIT_BLOCK_WINDOW_ENTRIES,
):
    """The compact arithmetic layout of a symmetry-reduced *table*, or ``None``.

    Row ``r`` of the layout stores, with its sign, the representative of the
    first entry (smallest case, then smallest pair) whose compact arithmetic
    address is ``r``; every other entry with that address must have the same
    representative, and the same sign unless an odd-character transform fixes
    it.  The entries are visited a window of source rows of one case at a
    time, cases and windows ascending, and their representatives and signs
    come from the table's closed-form orbit structure, so no array over the
    whole table is formed; the generic canonicalization serves a table
    without one.  *table_entry_ids* and *table_entry_scales*, when given, are
    per-entry arrays (positions among the generic representatives, and
    scales) read instead.

    :returns: ``None`` when the table's symmetry has no compact arithmetic
        form; otherwise the layout and its per-case descriptors.
    :raises RuntimeError: if the layout is inconsistent with the
        representatives or their signs.
    """
    if not hasattr(table, "_get_orbit_reconstruction_maps"):
        return None
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)):
        return None
    if table.dim not in (2, 3):
        return None

    reconstruction_maps = table._get_orbit_reconstruction_maps()
    arithmetic_symmetry = _kernel_axis_preserving_arithmetic_symmetry(
        table,
        reconstruction_maps,
    )
    if arithmetic_symmetry is None:
        return None

    if table.n_q_points > np.iinfo(np.uint16).max:
        return None

    meta = build_arithmetic_case_metadata(table, arithmetic_symmetry)
    if meta is None:
        return None

    case_orbit_ranks = meta["case_orbit_ranks"]
    case_axis_perm = meta["case_axis_perm"]
    case_axis_sign = meta["case_axis_sign"]
    case_axis_group = meta["case_axis_group"]
    case_value_offsets = meta["case_value_offsets"]
    axis_sign_power = meta["axis_sign_power"]
    axis_direction_signs = meta["axis_direction_signs"]
    direction_sign_axis = meta["direction_sign_axis"]
    unique_canonical_case_ids = meta["canonical_case_ids"]
    n_compact_entries = meta["n_compact_entries"]
    layout_entry_ids = np.full(n_compact_entries, -1, dtype=np.int64)
    layout_entry_scales = np.ones(n_compact_entries, dtype=np.int8)
    sign_convention_conflict_count = 0
    read = _representative_reader(table, table_entry_ids, table_entry_scales)
    if table_entry_ids is None and hasattr(table, "_get_invariant_entry_ids"):
        representative_entry_count = len(table._get_invariant_entry_ids())
    else:
        representative_entry_count = len(table._get_orbit_canonical_info()["entry_ids"])

    q_order = int(table.quad_order)
    dim = int(table.dim)
    n_q = int(table.n_q_points)
    axes_raw = decode_mode_axes_all(n_q, q_order, dim)
    t_raw = axes_raw[None, :, :]
    rows_per_window = _window_rows(n_q, window)

    for case_id in range(int(table.n_cases)):
        for s0 in range(0, n_q, rows_per_window):
            s1 = min(n_q, s0 + rows_per_window)
            rows_2d, signs_2d = evaluate_case_compact_arithmetic_entries(
                case_id,
                s_raw=axes_raw[s0:s1, None, :],
                t_raw=t_raw,
                case_orbit_ranks=case_orbit_ranks,
                case_value_offsets=case_value_offsets,
                case_axis_perm=case_axis_perm,
                case_axis_sign=case_axis_sign,
                case_axis_group=case_axis_group,
                axis_sign_power=axis_sign_power,
                axis_direction_signs=axis_direction_signs,
                direction_sign_axis=int(direction_sign_axis),
                q_order=q_order,
                dim=dim,
            )
            rows = rows_2d.ravel()
            rep_ids, rep_signs = read(case_id, s0, s1)
            lscales = (rep_signs * signs_2d.ravel()).astype(np.int8, copy=False)

            # A row takes its first writer: the smallest case, then the
            # smallest pair.  Cases and windows go in ascending order, so a
            # row first met in this window takes this window's smallest pair.
            if np.any(layout_entry_ids[rows] < 0):
                uniq_rows, first_idx = np.unique(rows, return_index=True)
                new_mask = layout_entry_ids[uniq_rows] < 0
                new_rows = uniq_rows[new_mask]
                new_first = first_idx[new_mask]
                layout_entry_ids[new_rows] = rep_ids[new_first]
                layout_entry_scales[new_rows] = lscales[new_first]

            if np.any(layout_entry_ids[rows] != rep_ids):
                raise RuntimeError("arithmetic ORBIT row layout is inconsistent")

            mismatch = np.flatnonzero(layout_entry_scales[rows] != lscales)
            if mismatch.size > 0:
                pair_ids = mismatch + s0 * n_q
                odd = _odd_stabilizer_mask(
                    case_id, pair_ids // n_q, pair_ids % n_q, reconstruction_maps
                )
                if not np.all(odd):
                    raise RuntimeError(
                        "arithmetic ORBIT row sign layout is inconsistent"
                    )
                sign_convention_conflict_count += int(mismatch.size)

    metadata_arrays = (
        case_orbit_ranks,
        case_axis_perm,
        case_axis_sign,
        case_axis_group,
        axis_sign_power,
        case_value_offsets,
    )
    if direction_sign_axis >= 0:
        metadata_arrays += (axis_direction_signs,)
    kind = (
        "signed-arithmetic-orbit"
        if np.any(axis_sign_power) or direction_sign_axis >= 0
        else "scalar-arithmetic-orbit"
    )
    unused_layout_entry_count = int(np.count_nonzero(layout_entry_ids < 0))
    used_layout_entry_ids = (
        layout_entry_ids[layout_entry_ids >= 0]
        if unused_layout_entry_count
        else layout_entry_ids
    )
    distinct_layout_entry_count = _distinct_count(used_layout_entry_ids)

    return {
        "kind": kind,
        "case_orbit_ranks": case_orbit_ranks,
        "case_axis_perm": case_axis_perm,
        "case_axis_sign": case_axis_sign,
        "case_axis_group": case_axis_group,
        "case_value_offsets": case_value_offsets,
        "axis_sign_power": axis_sign_power,
        "axis_direction_signs": axis_direction_signs,
        "direction_sign_axis": int(direction_sign_axis),
        "layout_entry_ids": layout_entry_ids,
        "layout_entry_scales": layout_entry_scales,
        "n_case_orbits": len(unique_canonical_case_ids),
        "metadata_bytes": int(sum(arr.nbytes for arr in metadata_arrays)),
        "dense_arithmetic_layout_entry_count": int(
            len(unique_canonical_case_ids) * table.n_pairs
        ),
        "compact_value_entry_count": int(n_compact_entries),
        "representative_entry_count": int(representative_entry_count),
        "distinct_layout_entry_count": distinct_layout_entry_count,
        "duplicate_layout_entry_count": int(
            len(used_layout_entry_ids) - distinct_layout_entry_count
        ),
        "unused_layout_entry_count": unused_layout_entry_count,
        "sign_convention_conflict_count": int(sign_convention_conflict_count),
    }


_build_scalar_arithmetic_orbit_reconstruction = _build_arithmetic_orbit_reconstruction


def _build_fast_scalar_arithmetic_orbit_reconstruction(table):
    """The compact layout of a scalar-symmetric reduced *table*, or ``None``.

    The layout is the table's own compact representative ids with unit
    signs; only the ids and the per-case descriptors are read, not the
    per-entry index arrays that come with them elsewhere.
    """
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)):
        return None
    if hasattr(table, "_get_scalar_arithmetic_entry_ids"):
        scalar = table._get_scalar_arithmetic_entry_ids()
        if scalar is None:
            return None
        entry_ids, metadata = scalar
    elif hasattr(table, "_get_scalar_arithmetic_invariant_entry_info"):
        invariant_info = table._get_scalar_arithmetic_invariant_entry_info()
        if invariant_info is None:
            return None
        metadata = invariant_info.get("arithmetic_metadata")
        if metadata is None:
            return None
        entry_ids = invariant_info["entry_ids"]
    else:
        return None

    layout_entry_ids = np.asarray(entry_ids, dtype=np.int64)
    layout_entry_scales = np.ones(len(layout_entry_ids), dtype=np.int8)
    axis_direction_signs = np.asarray(
        metadata["axis_direction_signs"], dtype=np.int8
    )
    direction_sign_axis = int(metadata["direction_sign_axis"])

    metadata_arrays = (
        np.asarray(metadata["case_orbit_ranks"], dtype=np.uint16),
        np.asarray(metadata["case_axis_perm"], dtype=np.uint8),
        np.asarray(metadata["case_axis_sign"], dtype=np.int8),
        np.asarray(metadata["case_axis_group"], dtype=np.uint8),
        np.asarray(metadata["axis_sign_power"], dtype=np.uint8),
        np.asarray(metadata["case_value_offsets"], dtype=np.int32),
    )
    if direction_sign_axis >= 0:
        metadata_arrays += (axis_direction_signs,)

    n_case_orbits = int(metadata_arrays[5].size - 1)
    distinct_layout_entry_count = _distinct_count(layout_entry_ids)
    return {
        "kind": "scalar-arithmetic-orbit",
        "case_orbit_ranks": metadata_arrays[0],
        "case_axis_perm": metadata_arrays[1],
        "case_axis_sign": metadata_arrays[2],
        "case_axis_group": metadata_arrays[3],
        "case_value_offsets": metadata_arrays[5],
        "axis_sign_power": metadata_arrays[4],
        "axis_direction_signs": axis_direction_signs,
        "direction_sign_axis": direction_sign_axis,
        "layout_entry_ids": layout_entry_ids,
        "layout_entry_scales": layout_entry_scales,
        "n_case_orbits": n_case_orbits,
        "metadata_bytes": int(sum(arr.nbytes for arr in metadata_arrays)),
        "dense_arithmetic_layout_entry_count": int(
            n_case_orbits * table.n_pairs
        ),
        "compact_value_entry_count": len(layout_entry_ids),
        "representative_entry_count": len(layout_entry_ids),
        "distinct_layout_entry_count": distinct_layout_entry_count,
        "duplicate_layout_entry_count": int(
            len(layout_entry_ids) - distinct_layout_entry_count
        ),
        "unused_layout_entry_count": 0,
        "sign_convention_conflict_count": 0,
    }


# {{{ Signed arithmetic orbits


#: Entries processed at once by the chunked fold and unfold.
ORBIT_CHUNK_ENTRIES = 1 << 20


@dataclass(frozen=True)
class OrbitStructure:
    """The symmetry group of a table's entries, reduced to per-case data.

    A group element ``g = (sigma, pi)`` reflects input axis ``j`` when
    ``sigma[j] = -1`` and moves input axis ``pi[i]`` to output axis ``i``:
    a mode digit becomes ``(g a)[i] = phi(sigma[pi[i]], a[pi[i]])`` with
    ``phi(-1, x) = q - 1 - x``, and a case vector ``(g c)[i] = sigma[pi[i]]
    c[pi[i]]``.  The same element acts on the source mode and the target
    point of an entry, and the table value changes by the kernel's
    character ``chi(g)`` (``+1`` or ``-1``).  The stored representative of
    an entry is the image with the smallest case id and, among the elements
    that reach that case, the smallest pair id; its sign is the character
    of the first such element in the enumeration order of the generic
    canonicalization, ``NearFieldInteractionTable._get_orbit_canonical_info``
    (the identity first on an entry that is its own representative).

    Two engines evaluate that map without any array over the whole table.
    The ``"product"`` engine serves groups that are a product of all
    reflections with the permutations fixing a set of axes, with a
    character that is a product of reflections: there the representative
    is a closed form (fold the reflection-symmetric axes to their smaller
    orientation, sort the per-axis codes within groups of equal case
    value) and so is its sign.  The ``"coset"`` engine serves every other
    closed group by visiting, per case, the few elements that reach the
    canonical case.  Build one with :func:`build_orbit_structure`.
    """

    #: Spatial dimension, 2 or 3.
    dim: int
    #: Gauss-Legendre nodes per axis.
    q_order: int
    #: Number of List 1 cases.
    n_cases: int
    #: ``"product"`` or ``"coset"``.
    engine: str
    #: Canonical case id of every case, shape ``(n_cases,)``.
    case_min: np.ndarray
    #: Reflections of every group element by input axis, shape ``(n_g + 1, dim)``;
    #: the last row is the identity.
    transform_signs: np.ndarray
    #: Permutation of every group element, shape ``(n_g + 1, dim)``.
    transform_perms: np.ndarray
    #: Character of every group element, shape ``(n_g + 1,)``.
    transform_characters: np.ndarray
    #: Offsets of each case's visiting list in :attr:`coset_transforms`.
    coset_offsets: np.ndarray
    #: Per case, the elements that map the case to its canonical case, in the
    #: order the generic canonicalization visits them (the identity first on a
    #: canonical case).
    coset_transforms: np.ndarray
    #: The input axis that feeds each output axis, per case (product engine).
    case_source_axis: np.ndarray
    #: ``+1`` keep, ``-1`` reflect, ``0`` fold each output axis (product engine).
    case_orientation: np.ndarray
    #: The group label of each output axis, axes sorted together (product engine).
    case_group: np.ndarray
    #: Per case and axis (product engine), the sign factor of an odd axis whose
    #: case component is nonzero, ``0`` for an odd axis whose sign depends on
    #: the digits, ``+1`` for an even axis.
    case_axis_tau: np.ndarray

    @property
    def n_q_points(self) -> int:
        """Modes (and target points) per box, ``q_order**dim``."""
        return int(self.q_order) ** int(self.dim)

    @property
    def n_pairs(self) -> int:
        """(source mode, target point) pairs per case."""
        return self.n_q_points**2


def _transform_maps_are_closed(
    mode_maps: np.ndarray, case_maps: np.ndarray
) -> bool:
    """Whether the transforms are closed under composition as maps.

    The same test as the generic canonicalization, which decides there
    whether the representatives are the fixed points of canonical cases.
    """
    signatures = {
        (
            np.asarray(m, dtype=np.int32).tobytes(),
            np.asarray(c, dtype=np.int32).tobytes(),
        )
        for m, c in zip(mode_maps, case_maps, strict=True)
    }
    return all(
        (
            np.asarray(m1, dtype=np.int32)[m2].tobytes(),
            np.asarray(c1, dtype=np.int32)[c2].tobytes(),
        )
        in signatures
        for m1, c1 in zip(mode_maps, case_maps, strict=True)
        for m2, c2 in zip(mode_maps, case_maps, strict=True)
    )


def _product_group_axes(
    signs: np.ndarray, perms: np.ndarray, characters: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """The fixed axes and odd axes of a product-type group, else ``None``.

    The group must be every reflection combined with every permutation that
    fixes the axes ``F`` all its elements fix, and its character the product
    of the reflections of a set ``O`` within ``F``.
    """
    n_g, dim = signs.shape
    fixed = np.all(perms == np.arange(dim)[None, :], axis=0)
    free = [ax for ax in range(dim) if not fixed[ax]]
    expected = set()
    for sign_tuple in product((-1, 1), repeat=dim):
        for perm_free in permutations(free):
            perm = list(range(dim))
            for ax, img in zip(free, perm_free, strict=True):
                perm[ax] = img
            expected.add((sign_tuple, tuple(perm)))
    actual = {
        (tuple(int(v) for v in signs[g]), tuple(int(v) for v in perms[g]))
        for g in range(n_g)
    }
    if actual != expected or len(actual) != n_g:
        return None

    identity_perm = tuple(range(dim))
    char_of = {
        (tuple(int(v) for v in signs[g]), tuple(int(v) for v in perms[g])): int(
            characters[g]
        )
        for g in range(n_g)
    }
    odd = np.zeros(dim, dtype=bool)
    for ax in range(dim):
        flip = tuple(-1 if b == ax else 1 for b in range(dim))
        odd[ax] = char_of[(flip, identity_perm)] < 0
    if np.any(odd & ~fixed):
        return None
    for g in range(n_g):
        expected_char = int(np.prod(np.where(odd, signs[g], 1)))
        if expected_char != int(characters[g]):
            return None
    return fixed, odd


def build_orbit_structure(table: Any) -> OrbitStructure | None:
    """Reduce *table*'s entry symmetry group to per-case data.

    The group is the one the generic canonicalization uses, from
    ``table._get_orbit_reconstruction_maps()``: its size is at most
    ``2**dim dim!`` and the data kept here is per case, so building it
    costs nothing near the table's size.

    :returns: an :class:`OrbitStructure`, or ``None`` when the table is not
        2D or 3D, when its transforms are not closed under composition (a
        nearly symmetric direction can admit such a set), or when their
        characters are not a homomorphism (a direction whose components are
        near the absolute tolerance of the table's symmetry test can give
        such characters); the generic canonicalization serves those tables,
        as it did before.
    :raises RuntimeError: if a transform's mode or case map is not the one
        its signature induces, which would make any closed form wrong.
    """
    dim = int(table.dim)
    if dim not in (2, 3):
        return None
    q = int(table.quad_order)
    n_cases = int(table.n_cases)
    rmaps = table._get_orbit_reconstruction_maps()
    mode_maps = np.asarray(rmaps["transform_qpoint_map"], dtype=np.int32)
    case_maps = np.asarray(rmaps["transform_case_map"], dtype=np.int64)
    characters = np.asarray(rmaps["transform_signs"], dtype=np.int8)
    signatures = rmaps["transform_signatures"]
    n_g = len(signatures)
    signs = np.array([sig[0] for sig in signatures], dtype=np.int8).reshape(n_g, dim)
    perms = np.array([sig[1] for sig in signatures], dtype=np.int8).reshape(n_g, dim)

    # The maps must be the ones the signatures induce, or no digit formula
    # reproduces them.
    axes = decode_mode_axes_all(table.n_q_points, q, dim)
    weights = np.array([q ** (dim - 1 - i) for i in range(dim)], dtype=np.int64)
    case_vecs = np.asarray(table.interaction_case_vecs, dtype=np.int64)
    for g in range(n_g):
        src = axes[:, perms[g]].astype(np.int64)
        flip = signs[g][perms[g]] < 0
        src[:, flip] = q - 1 - src[:, flip]
        if not np.array_equal(src @ weights, mode_maps[g]):
            raise RuntimeError("orbit transform mode map disagrees with its signature")
        images = case_vecs[:, perms[g]] * signs[g][perms[g]][None, :]
        image_ids = np.array(
            [table.case_indices[table.case_encode(v.tolist())] for v in images],
            dtype=np.int64,
        )
        if not np.array_equal(image_ids, case_maps[g]):
            raise RuntimeError("orbit transform case map disagrees with its signature")
    if not _transform_maps_are_closed(mode_maps, case_maps):
        return None

    # The character must be a homomorphism on a closed set of signatures;
    # where it is not, the generic maps serve the table.
    index_of = {
        (tuple(int(v) for v in signs[g]), tuple(int(v) for v in perms[g])): g
        for g in range(n_g)
    }
    signatures_closed = True
    for g in range(n_g):
        for h in range(n_g):
            # (g h)(a)[i] = (g (h a))[i]: input axis perms[h][perms[g][i]].
            comp_perm = tuple(int(perms[h][perms[g][i]]) for i in range(dim))
            comp_sign = [0] * dim
            for i in range(dim):
                j = int(perms[g][i])
                comp_sign[int(perms[h][j])] = int(signs[g][j]) * int(
                    signs[h][int(perms[h][j])]
                )
            key = (tuple(comp_sign), comp_perm)
            k = index_of.get(key)
            if k is None:
                signatures_closed = False
                continue
            if int(characters[k]) != int(characters[g]) * int(characters[h]):
                return None

    identity_row = n_g
    all_signs = np.vstack([signs, np.ones((1, dim), dtype=np.int8)])
    all_perms = np.vstack([perms, np.arange(dim, dtype=np.int8)[None, :]])
    all_chars = np.concatenate([characters, np.ones(1, dtype=np.int8)])

    case_min = np.empty(n_cases, dtype=np.int64)
    coset_lists: list[np.ndarray] = []
    for cid in range(n_cases):
        images = case_maps[:, cid]
        c_min = min(cid, int(np.min(images)))
        case_min[cid] = c_min
        matching = np.flatnonzero(images == c_min).astype(np.int32)
        if c_min == cid:
            matching = np.concatenate(
                [np.array([identity_row], dtype=np.int32), matching]
            )
        coset_lists.append(matching)
    coset_offsets = np.zeros(n_cases + 1, dtype=np.int64)
    coset_offsets[1:] = np.cumsum([len(m) for m in coset_lists])
    coset_transforms = np.concatenate(coset_lists).astype(np.int32)

    source_axis = np.empty((n_cases, dim), dtype=np.int8)
    orientation = np.empty((n_cases, dim), dtype=np.int8)
    group = np.empty((n_cases, dim), dtype=np.int8)
    axis_tau = np.ones((n_cases, dim), dtype=np.int8)

    product_axes = (
        _product_group_axes(signs, perms, characters) if signatures_closed else None
    )
    engine = "coset" if product_axes is None else "product"
    if product_axes is not None:
        fixed, odd = product_axes
        for cid in range(n_cases):
            g0 = int(coset_lists[cid][0])
            c = case_vecs[cid]
            c_canon = case_vecs[int(case_min[cid])]
            labels: dict[int, int] = {}
            for i in range(dim):
                j = int(all_perms[g0][i])
                source_axis[cid, i] = j
                orientation[cid, i] = 0 if c[j] == 0 else int(all_signs[g0][j])
                if fixed[i]:
                    group[cid, i] = i
                else:
                    key = int(c_canon[i])
                    if key not in labels:
                        labels[key] = i
                    group[cid, i] = labels[key]
            for ax in range(dim):
                if odd[ax]:
                    axis_tau[cid, ax] = 0 if c[ax] == 0 else -int(np.sign(c[ax]))
            # Fixed axes keep their input axis, and a canonical case is
            # non-positive with equal magnitudes in a group.
            if not np.all(c_canon <= 0) or np.any(
                source_axis[cid][fixed] != np.flatnonzero(fixed)
            ):
                raise RuntimeError("product orbit structure disagrees with its group")
    else:
        source_axis[:] = np.arange(dim, dtype=np.int8)[None, :]
        orientation[:] = 1
        group[:] = np.arange(dim, dtype=np.int8)[None, :]

    return OrbitStructure(
        dim=dim,
        q_order=q,
        n_cases=n_cases,
        engine=engine,
        case_min=case_min,
        transform_signs=all_signs,
        transform_perms=all_perms,
        transform_characters=all_chars,
        coset_offsets=coset_offsets,
        coset_transforms=coset_transforms,
        case_source_axis=source_axis,
        case_orientation=orientation,
        case_group=group,
        case_axis_tau=axis_tau,
    )


def _digit_weights(structure: OrbitStructure) -> np.ndarray:
    """``q**(dim - 1 - i)``, the weight of axis ``i`` in a mode id."""
    q = int(structure.q_order)
    return np.array(
        [q ** (structure.dim - 1 - i) for i in range(structure.dim)], dtype=np.int64
    )


def _split_entries(
    structure: OrbitStructure, entry_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Case ids and per-axis source and target digits of *entry_ids*."""
    q = np.int64(structure.q_order)
    n_q = np.int64(structure.n_q_points)
    n_pairs = np.int64(structure.n_pairs)
    case = entry_ids // n_pairs
    pair = entry_ids - case * n_pairs
    src = pair // n_q
    tgt = pair - src * n_q
    weights = _digit_weights(structure)
    s_dig = (src[:, None] // weights[None, :]) % q
    t_dig = (tgt[:, None] // weights[None, :]) % q
    return case, s_dig, t_dig, weights


def _fold_product(
    structure: OrbitStructure, entry_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The product engine's fold of one chunk of entry ids."""
    q = np.int64(structure.q_order)
    dim = structure.dim
    case, s_dig, t_dig, weights = _split_entries(structure, entry_ids)
    src_axis = structure.case_source_axis[case].astype(np.intp)
    orient = structure.case_orientation[case]
    s = np.take_along_axis(s_dig, src_axis, axis=1)
    t = np.take_along_axis(t_dig, src_axis, axis=1)
    s_flip = q - 1 - s
    t_flip = q - 1 - t
    flip = (orient < 0) | (
        (orient == 0) & ((s_flip < s) | ((s_flip == s) & (t_flip < t)))
    )
    s = np.where(flip, s_flip, s)
    t = np.where(flip, t_flip, t)
    code = s * q + t
    grp = structure.case_group[case]
    network = ((0, 1),) if dim == 2 else ((0, 1), (1, 2), (0, 1), (0, 2))
    for i, j in network:
        swap = (grp[:, i] == grp[:, j]) & (code[:, j] < code[:, i])
        lo = np.where(swap, code[:, j], code[:, i])
        hi = np.where(swap, code[:, i], code[:, j])
        code[:, i] = lo
        code[:, j] = hi
    s_new = (code // q) @ weights
    t_new = (code % q) @ weights
    n_q = np.int64(structure.n_q_points)
    rep = structure.case_min[case] * np.int64(structure.n_pairs) + s_new * n_q + t_new

    sign = np.ones(entry_ids.shape[0], dtype=np.int8)
    tau = structure.case_axis_tau[case]
    for ax in range(dim):
        if np.all(tau[:, ax] == 1):
            continue
        sa, ta = s_dig[:, ax], t_dig[:, ax]
        less = (sa < q - 1 - sa) | ((sa == q - 1 - sa) & (ta < q - 1 - ta))
        factor = np.where(tau[:, ax] == 0, np.where(less, 1, -1), tau[:, ax])
        sign = (sign * factor).astype(np.int8)
    sign[rep == entry_ids] = 1
    return rep, sign


def _apply_transform(
    structure: OrbitStructure,
    g: int,
    s_dig: np.ndarray,
    t_dig: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Pair ids of the images of digit rows under transform *g*."""
    q = np.int64(structure.q_order)
    perm = structure.transform_perms[g].astype(np.intp)
    flip = structure.transform_signs[g][perm] < 0
    s = s_dig[:, perm]
    t = t_dig[:, perm]
    s = np.where(flip[None, :], q - 1 - s, s)
    t = np.where(flip[None, :], q - 1 - t, t)
    return (s @ weights) * np.int64(structure.n_q_points) + (t @ weights)


def _fold_coset_case(
    structure: OrbitStructure, cid: int, entry_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The coset engine's fold of entries that all lie in case *cid*."""
    _, s_dig, t_dig, weights = _split_entries(structure, entry_ids)
    n_pairs = np.int64(structure.n_pairs)
    c_min = int(structure.case_min[cid])
    visit = structure.coset_transforms[
        structure.coset_offsets[cid]:structure.coset_offsets[cid + 1]
    ]
    best = np.full(entry_ids.shape[0], n_pairs, dtype=np.int64)
    best_sign = np.ones(entry_ids.shape[0], dtype=np.int8)
    for g in visit.tolist():
        mapped = _apply_transform(structure, int(g), s_dig, t_dig, weights)
        better = mapped < best
        best = np.where(better, mapped, best)
        best_sign = np.where(
            better, structure.transform_characters[int(g)], best_sign
        ).astype(np.int8)
    return np.int64(c_min) * n_pairs + best, best_sign


def canonicalize_entries(
    structure: OrbitStructure,
    entry_ids: np.ndarray,
    *,
    chunk: int = ORBIT_CHUNK_ENTRIES,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold full-table entry ids to their representatives and signs.

    The value of entry ``e`` is ``sign[e]`` times the value of entry
    ``rep[e]``.  The result equals the generic canonicalization's
    ``canonical_entry_ids`` and ``canonical_scales`` at *entry_ids*, and is
    computed *chunk* entries at a time, so memory is of the order of the
    output and one chunk.

    :returns: ``(rep, sign)``, ``int64`` and ``int8`` arrays of the shape of
        *entry_ids*.
    """
    ids = np.asarray(entry_ids, dtype=np.int64)
    shape = ids.shape
    ids = ids.ravel()
    rep = np.empty(ids.size, dtype=np.int64)
    sign = np.empty(ids.size, dtype=np.int8)
    step = max(1, int(chunk))
    n_pairs = np.int64(structure.n_pairs)
    for start in range(0, ids.size, step):
        part = ids[start:start + step]
        if structure.engine == "product":
            r, sg = _fold_product(structure, part)
        else:
            r = np.empty(part.size, dtype=np.int64)
            sg = np.empty(part.size, dtype=np.int8)
            case = part // n_pairs
            for cid in np.unique(case).tolist():
                sel = np.flatnonzero(case == cid)
                r[sel], sg[sel] = _fold_coset_case(structure, int(cid), part[sel])
        rep[start:start + step] = r
        sign[start:start + step] = sg
    return rep.reshape(shape), sign.reshape(shape)


def _fold_case_rows(
    structure: OrbitStructure, case_id: int, s0: int, s1: int
) -> tuple[np.ndarray, np.ndarray]:
    """The fold of every entry ``(case_id, s, t)`` with ``s0 <= s < s1``.

    Equal to :func:`canonicalize_entries` at those entries, flattened
    row-major.  With the product engine and one case, the flip of each
    output axis depends only on the source and target digits of its input
    axis, so it is read from a ``q x q`` table per axis, and the digits of
    the rows and of the targets are decoded once instead of per entry.
    """
    n_q = int(structure.n_q_points)
    n_pairs = np.int64(structure.n_pairs)
    cid = int(case_id)
    if structure.engine != "product":
        ids = np.arange(
            cid * n_pairs + s0 * n_q, cid * n_pairs + s1 * n_q, dtype=np.int64
        )
        return canonicalize_entries(structure, ids, chunk=ids.size)

    q = int(structure.q_order)
    dim = int(structure.dim)
    weights = _digit_weights(structure)
    digits = (np.arange(n_q, dtype=np.int64)[:, None] // weights[None, :]) % q
    s_dig = digits[s0:s1]

    d = np.arange(q, dtype=np.int64)
    s_tab, t_tab = d[:, None], d[None, :]
    s_fl, t_fl = q - 1 - s_tab, q - 1 - t_tab
    # (q - 1 - s, q - 1 - t) < (s, t), lexicographically.
    flip_smaller = (s_fl < s_tab) | ((s_fl == s_tab) & (t_fl < t_tab))
    # (s, t) < (q - 1 - s, q - 1 - t), lexicographically.
    less = (s_tab < s_fl) | ((s_tab == s_fl) & (t_tab < t_fl))

    codes = []
    for i in range(dim):
        j = int(structure.case_source_axis[cid, i])
        orient = int(structure.case_orientation[cid, i])
        if orient < 0:
            flip = np.ones((q, q), dtype=bool)
        elif orient == 0:
            flip = flip_smaller
        else:
            flip = np.zeros((q, q), dtype=bool)
        code_tab = np.where(flip, s_fl * q + t_fl, s_tab * q + t_tab).astype(np.int32)
        codes.append(code_tab[s_dig[:, j]][:, digits[:, j]])

    grp = structure.case_group[cid]
    network = ((0, 1),) if dim == 2 else ((0, 1), (1, 2), (0, 1), (0, 2))
    for i, j in network:
        if grp[i] == grp[j]:
            codes[i], codes[j] = (
                np.minimum(codes[i], codes[j]),
                np.maximum(codes[i], codes[j]),
            )

    all_codes = np.arange(q * q, dtype=np.int64)
    rep = np.full(
        (s1 - s0, n_q), np.int64(structure.case_min[cid]) * n_pairs, dtype=np.int64
    )
    for i in range(dim):
        w = weights[i]
        rep += ((all_codes // q) * w * n_q + (all_codes % q) * w)[codes[i]]

    sign = np.ones((s1 - s0, n_q), dtype=np.int8)
    for ax in range(dim):
        tau = int(structure.case_axis_tau[cid, ax])
        if tau == 1:
            continue
        factor = np.where(less, 1, -1) if tau == 0 else np.full((q, q), tau)
        sign = (sign * factor.astype(np.int8)[s_dig[:, ax]][:, digits[:, ax]]).astype(
            np.int8
        )
    own = (
        np.int64(cid) * n_pairs
        + np.arange(s0, s1, dtype=np.int64)[:, None] * n_q
        + np.arange(n_q, dtype=np.int64)[None, :]
    )
    sign[rep == own] = 1
    return rep.ravel(), sign.ravel()


def _multisets(alphabet: int, size: int) -> np.ndarray:
    """All sorted ``size``-tuples over ``range(alphabet)``, in lexicographic order."""
    if size == 0:
        return np.zeros((1, 0), dtype=np.int64)
    if size == 1:
        return np.arange(alphabet, dtype=np.int64)[:, None]
    if size == 2:
        i, j = np.triu_indices(alphabet)
        return np.stack([i, j], axis=1).astype(np.int64)
    if size == 3:
        r = np.arange(alphabet)
        mask = (r[:, None, None] <= r[None, :, None]) & (
            r[None, :, None] <= r[None, None, :]
        )
        return np.stack(np.nonzero(mask), axis=1).astype(np.int64)
    raise NotImplementedError("orbit multisets support at most three axes")


def _case_code_groups(
    structure: OrbitStructure, cid: int
) -> list[tuple[list[int], int]]:
    """The groups of output axes of canonical case *cid*, with their alphabets."""
    q2 = int(structure.q_order) ** 2
    groups: dict[int, list[int]] = {}
    for i in range(structure.dim):
        groups.setdefault(int(structure.case_group[cid, i]), []).append(i)
    out = []
    for label in sorted(groups):
        axes = groups[label]
        folded = any(int(structure.case_orientation[cid, i]) == 0 for i in axes)
        out.append((axes, (q2 + 1) // 2 if folded else q2))
    return out


def _product_case_representatives(structure: OrbitStructure, cid: int) -> np.ndarray:
    """The sorted representative ids of canonical case *cid* (product engine)."""
    q = np.int64(structure.q_order)
    weights = _digit_weights(structure)
    groups = _case_code_groups(structure, cid)
    tuples = [_multisets(alphabet, len(axes)) for axes, alphabet in groups]
    grids = np.meshgrid(*[np.arange(len(t)) for t in tuples], indexing="ij")
    n = int(np.prod([len(t) for t in tuples]))
    code = np.empty((n, structure.dim), dtype=np.int64)
    for (axes, _), tup, grid in zip(groups, tuples, grids, strict=True):
        picked = tup[grid.ravel()]
        for k, ax in enumerate(axes):
            code[:, ax] = picked[:, k]
    ids = (
        np.int64(cid) * np.int64(structure.n_pairs)
        + ((code // q) @ weights) * np.int64(structure.n_q_points)
        + (code % q) @ weights
    )
    ids.sort()
    return ids


def _coset_case_representatives(
    structure: OrbitStructure, cid: int, chunk: int
) -> np.ndarray:
    """The sorted representative ids of canonical case *cid* (coset engine)."""
    n_pairs = int(structure.n_pairs)
    base = np.int64(cid) * np.int64(n_pairs)
    kept: list[np.ndarray] = []
    for start in range(0, n_pairs, chunk):
        ids = base + np.arange(start, min(n_pairs, start + chunk), dtype=np.int64)
        rep, _ = _fold_coset_case(structure, cid, ids)
        kept.append(ids[rep == ids])
    return np.concatenate(kept) if kept else np.empty(0, dtype=np.int64)


def enumerate_orbit_representatives(
    structure: OrbitStructure, *, chunk: int = ORBIT_CHUNK_ENTRIES
) -> np.ndarray:
    """The full-table ids of the orbit representatives, ascending.

    The same ids, in the same order, as the generic canonicalization's
    ``entry_ids`` for a closed group.  The product engine lists them in
    closed form, case by case (multisets of per-axis codes); the coset
    engine keeps, per canonical case and *chunk* pairs at a time, the
    entries that are their own representatives.  No array over the whole
    table is formed: memory is the output (8 bytes per representative) and
    one case's or one chunk's temporaries.
    """
    parts = []
    step = max(1, int(chunk))
    for cid in range(int(structure.n_cases)):
        if int(structure.case_min[cid]) != cid:
            continue
        if structure.engine == "product":
            parts.append(_product_case_representatives(structure, cid))
        else:
            parts.append(_coset_case_representatives(structure, cid, step))
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def orbit_compact_ranks(structure: OrbitStructure, rep_ids: np.ndarray) -> np.ndarray:
    """The rank of each representative in the compact order of its orbits.

    Representatives of the product engine are ranked case by case: canonical
    cases in ascending id, and within a case the mixed radix of the
    lexicographic ranks of each group's sorted codes (the last group
    fastest).  The ranks are ``0 .. n - 1`` over the representatives of
    :func:`enumerate_orbit_representatives`, in a different order than the
    ids, and the device fold computes them without a search.

    :raises ValueError: for the coset engine, which has no closed-form rank.
    """
    if structure.engine != "product":
        raise ValueError("compact orbit ranks exist only for the product engine")
    ids = np.asarray(rep_ids, dtype=np.int64)
    q = np.int64(structure.q_order)
    case, s_dig, t_dig, _ = _split_entries(structure, ids)
    code = s_dig * q + t_dig
    offsets, value_counts = _compact_case_offsets(structure)
    ranks = offsets[case].copy()
    for cid in np.unique(case).tolist():
        sel = np.flatnonzero(case == cid)
        groups = _case_code_groups(structure, int(cid))
        rank = np.zeros(sel.size, dtype=np.int64)
        for axes, alphabet in groups:
            values = np.sort(code[sel][:, axes], axis=1)
            rank = rank * _comb(alphabet + len(axes) - 1, len(axes)) + _lex_multiset_rank(
                values, alphabet
            )
        ranks[sel] += rank
    del value_counts
    return ranks


def _comb(n: int, k: int) -> int:
    """``math.comb`` that is zero below the diagonal."""
    return math.comb(n, k) if 0 <= k <= n else 0


def _comb_array(n: np.ndarray, k: int) -> np.ndarray:
    """``C(n, k)`` elementwise for ``k`` in 1..4 and ``n >= 0``."""
    out = np.ones_like(n)
    for i in range(k):
        out = out * (n - i)
    return out // math.factorial(k)


def _lex_multiset_rank(values: np.ndarray, alphabet: int) -> np.ndarray:
    """Lexicographic rank of each sorted row of *values* among sorted tuples.

    With ``r = k - 1 - m`` the number of entries after position ``m``, the
    tuples below a row are counted position by position: those that agree
    before ``m`` and put a smaller value ``x`` at ``m`` number
    ``sum_{x = v[m-1]}^{v[m]-1} C(alphabet - x + r - 1, r)``, which telescopes
    to ``C(alphabet - v[m-1] + r, r + 1) - C(alphabet - v[m] + r, r + 1)``.
    """
    k = values.shape[1]
    rank = np.zeros(values.shape[0], dtype=np.int64)
    prev = np.zeros(values.shape[0], dtype=np.int64)
    for m in range(k):
        r = k - 1 - m
        cur = values[:, m]
        rank += _comb_array(alphabet - prev + r, r + 1) - _comb_array(
            alphabet - cur + r, r + 1
        )
        prev = cur
    return rank


def _compact_case_offsets(structure: OrbitStructure) -> tuple[np.ndarray, np.ndarray]:
    """Per case, the compact rank of its first representative, and the counts."""
    counts = np.zeros(structure.n_cases, dtype=np.int64)
    for cid in range(structure.n_cases):
        if int(structure.case_min[cid]) != cid:
            continue
        n = 1
        for axes, alphabet in _case_code_groups(structure, cid):
            n *= _comb(alphabet + len(axes) - 1, len(axes))
        counts[cid] = n
    offsets = np.zeros(structure.n_cases, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)[:-1]
    return offsets, counts


def unfold_reduced_entries(
    structure: OrbitStructure,
    stored_ids: np.ndarray,
    values: np.ndarray,
    entry_ids: np.ndarray | None = None,
    *,
    out: np.ndarray | None = None,
    chunk: int = ORBIT_CHUNK_ENTRIES,
) -> np.ndarray:
    """Expand orbit-reduced values to full-table entries.

    ``out[i] = sign(e) * values[position of rep(e)]`` for ``e = entry_ids[i]``
    (all entries, case-major, when *entry_ids* is ``None``), with the sign
    cast to the values' dtype first, as the generic reconstruction does.
    Computed *chunk* entries at a time.

    :arg stored_ids: the ascending full-table ids *values* are stored at.
    :raises RuntimeError: if a representative is not among *stored_ids*.
    """
    stored = np.asarray(stored_ids, dtype=np.int64)
    vals = np.asarray(values)
    n_full = int(structure.n_cases) * int(structure.n_pairs)
    n_out = n_full if entry_ids is None else int(np.asarray(entry_ids).size)
    if out is None:
        out = np.empty(n_out, dtype=vals.dtype)
    ids_all = None if entry_ids is None else np.asarray(entry_ids, dtype=np.int64).ravel()
    step = max(1, int(chunk))
    for start in range(0, n_out, step):
        stop = min(n_out, start + step)
        ids = (
            np.arange(start, stop, dtype=np.int64)
            if ids_all is None
            else ids_all[start:stop]
        )
        rep, sign = canonicalize_entries(structure, ids, chunk=step)
        pos = np.searchsorted(stored, rep)
        if np.any(pos >= stored.size) or not np.array_equal(stored[pos], rep):
            raise RuntimeError("orbit canonical IDs are not present in representatives")
        out[start:stop] = sign.astype(vals.dtype) * vals[pos]
    return out


# }}} Signed arithmetic orbits


# {{{ reading reduced values by full-table entry


@dataclass(frozen=True)
class ReducedEntryMap:
    """Where a symmetry-reduced table keeps the value of any full-table entry.

    The value of entry ``e`` is ``sign(e)`` times the stored value at
    position ``pos(e)`` among :attr:`stored_ids`, with ``rep(e)`` and
    ``sign(e)`` the closed-form fold of :attr:`structure`
    (:func:`canonicalize_entries`) and ``pos(e)`` the place of ``rep(e)``
    in the ascending stored ids.  It replaces the per-entry arrays a
    List 1 payload would otherwise form over every entry (a position and a
    scale for each of ``n_cases * n_pairs`` entries): entries are mapped
    only as they are read, a window at a time.  Build one with
    :func:`reduced_entry_map`.
    """

    #: The table's orbit structure.
    structure: OrbitStructure
    #: Full-table ids of the stored representatives, ascending.
    stored_ids: np.ndarray

    @property
    def n_full_entries(self) -> int:
        """Entries of the full table, ``n_cases * n_pairs``."""
        return int(self.structure.n_cases) * int(self.structure.n_pairs)

    def positions_and_signs(
        self, entry_ids: np.ndarray, *, chunk: int = ORBIT_CHUNK_ENTRIES
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stored positions and signs of *entry_ids*.

        :returns: ``(pos, sign)``, ``int64`` and ``int8`` arrays of the shape
            of *entry_ids*, so that the value of ``entry_ids[i]`` is
            ``sign[i] * values[pos[i]]``.
        :raises RuntimeError: if a representative is not stored.
        """
        rep, sign = canonicalize_entries(self.structure, entry_ids, chunk=chunk)
        pos = np.searchsorted(self.stored_ids, rep)
        if np.any(pos >= self.stored_ids.size) or not np.array_equal(
            self.stored_ids[np.minimum(pos, self.stored_ids.size - 1)], rep
        ):
            raise RuntimeError("orbit canonical IDs are not present in representatives")
        return pos, sign


def reduced_entry_map(table: Any) -> ReducedEntryMap | None:
    """The :class:`ReducedEntryMap` of a symmetry-reduced *table*, or ``None``.

    ``None`` when the table does not store orbit representatives or its
    symmetry has no orbit structure (a transform set that is not closed, a
    table that is not 2D or 3D); the generic canonicalization serves those.
    The stored ids are the representatives of the structure, the ids the
    table stores (:func:`enumerate_orbit_representatives`), ascending.
    """
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)):
        return None
    if not hasattr(table, "_get_orbit_structure"):
        return None
    structure = table._get_orbit_structure()
    if structure is None:
        return None
    stored = np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
    if stored.size > 1 and not np.all(stored[:-1] < stored[1:]):
        stored = np.sort(stored)
    return ReducedEntryMap(structure=structure, stored_ids=stored)


# }}}


# vim: filetype=pyopencl:foldmethod=marker
