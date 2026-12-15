# SPDX-License-Identifier: MIT
"""Arithmetic ORBIT addressing for near-field interaction tables.

This module owns the *arithmetic* (closed-form) variant of the ORBIT table
compression scheme. Instead of storing an explicit orbit lookup table, it
derives, per interaction case, an axis permutation, an axis sign pattern and an
axis grouping from the case vector alone. Entry addresses can then be computed
with integer arithmetic both on the host and inside the generated List 1
OpenCL kernel.

The public entry points are :func:`build_arithmetic_case_metadata`, which
builds the per-case descriptor arrays a table needs, and
:func:`enumerate_scalar_arithmetic_representatives`, which lists the full-table
entry id of every compact orbit representative.
"""

import itertools
from itertools import permutations, product
import math
from collections.abc import Sequence
from typing import Any

import numpy as np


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
        :mod:`volumential.nearfield_potential_table`.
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
    address that compact slot ``i`` stands for.
    """
    pair_count = int(table.quad_order) * int(table.quad_order)
    folded_pair_count = (pair_count + 1) // 2
    canonical_case_ids = np.asarray(metadata["canonical_case_ids"], dtype=np.int32)
    case_axis_sign = np.asarray(metadata["case_axis_sign"], dtype=np.int8)
    case_axis_group = np.asarray(metadata["case_axis_group"], dtype=np.uint8)
    case_value_offsets = np.asarray(metadata["case_value_offsets_i64"], dtype=np.int64)

    entry_ids = np.empty(int(metadata["n_compact_entries"]), dtype=np.int64)
    for case_rank, case_id_raw in enumerate(canonical_case_ids.tolist()):
        case_id = int(case_id_raw)
        group_options = []
        case_groups = case_axis_group[case_id]
        case_signs = case_axis_sign[case_id]
        for group_id in range(int(np.max(case_groups)) + 1):
            axes = np.flatnonzero(case_groups == group_id).astype(int).tolist()
            alphabet_size = (
                folded_pair_count if np.any(case_signs[axes] == 0) else pair_count
            )
            options = itertools.combinations_with_replacement(
                range(alphabet_size), len(axes)
            )
            group_options.append((axes, tuple(options)))

        out = int(case_value_offsets[case_rank])
        for combo_by_group in itertools.product(*(opts for _, opts in group_options)):
            source_axes = [0] * int(table.dim)
            target_axes = [0] * int(table.dim)
            for (axes, _), values in zip(group_options, combo_by_group, strict=True):
                for axis, pair_code in zip(axes, values, strict=True):
                    source_axes[axis] = int(pair_code) // int(table.quad_order)
                    target_axes[axis] = int(pair_code) % int(table.quad_order)

            source_mode_id = _encode_mode_axes(source_axes, table.quad_order)
            target_point_id = _encode_mode_axes(target_axes, table.quad_order)
            entry_ids[out] = (
                int(case_id) * int(table.n_pairs)
                + source_mode_id * int(table.n_q_points)
                + target_point_id
            )
            out += 1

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
    """Vectorized compact arithmetic ORBIT mapping for all ``(n_q, n_q)`` pairs of *case_id*.

    Returns ``(entry_ids, entry_signs)`` of shape ``(n_q, n_q)`` with dtypes
    ``int64`` and ``int8``, matching :func:`_evaluate_compact_arithmetic_orbit_entry`
    element-for-element.
    """
    n_q = int(s_raw.shape[0])
    perm = case_axis_perm[case_id]
    sgn = case_axis_sign[case_id]
    grp = case_axis_group[case_id]
    pair_count = q_order * q_order
    folded_pair_count = (pair_count + 1) // 2

    pair_codes: list[np.ndarray] = []
    entry_sign = np.ones((n_q, n_q), dtype=np.int8)
    for out_ax in range(dim):
        in_ax = int(perm[out_ax])
        ax_sgn = int(sgn[out_ax])
        sa = np.broadcast_to(s_raw[:, :, in_ax], (n_q, n_q))
        ta = np.broadcast_to(t_raw[:, :, in_ax], (n_q, n_q))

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

    compact_rank = np.zeros((n_q, n_q), dtype=np.int64)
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
