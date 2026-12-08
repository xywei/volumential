"""Equivalence of the arithmetic ORBIT helpers with their former wrangler copy.

:mod:`volumential.wranglers.arithmetic_orbits` used to carry its own copy of
eight helpers that :mod:`volumential.orbit_arithmetic` also defines.  The
wrangler module now imports them from the library.  The functions prefixed
``_frozen`` below are the wrangler bodies as they were before that change,
kept verbatim (line wrapping and ``noqa`` comments aside) as the reference.
Every test runs them and the live helpers, as bound in both modules, over
every case, source mode and target point of small 2D and 3D tables (q 2 and 3),
with and without sign powers and direction signs, and asserts equal outputs.
"""

__copyright__ = "Copyright (C) 2026 Xiaoyu Wei"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import itertools
import math

import numpy as np
import pytest

import volumential.nearfield_potential_table as npt
from volumential import orbit_arithmetic
from volumential.orbit_arithmetic import _decode_mode_axes, _encode_mode_axes
from volumential.wranglers import arithmetic_orbits


HELPER_NAMES = (
    "_case_arithmetic_axis_descriptors",
    "_canonical_case_from_axis_descriptors",
    "_kernel_axis_preserving_arithmetic_symmetry",
    "_evaluate_arithmetic_orbit_entry",
    "_rank_multiset",
    "_compact_arithmetic_case_value_count",
    "_evaluate_compact_arithmetic_orbit_entry",
    "_entry_has_odd_reconstruction_stabilizer",
)


# {{{ frozen copies of the former wrangler bodies


def _frozen_case_arithmetic_axis_descriptors(
    case_vec,
    *,
    axis_groups=None,
    direction_signs=None,
):
    case_vec = [int(val) for val in case_vec]
    dim = len(case_vec)
    if axis_groups is None:  # noqa: SIM108
        axis_group_specs = (tuple(range(dim)),)
    else:
        axis_group_specs = axis_groups
    axis_group_specs = tuple(
        tuple(int(axis) for axis in group) for group in axis_group_specs
    )
    direction_signs = np.zeros(dim, dtype=np.int8) if direction_signs is None else (
        np.asarray(direction_signs, dtype=np.int8)
    )

    axis_perm = np.empty(dim, dtype=np.uint8)
    axis_signs = np.empty(dim, dtype=np.int8)
    axis_group_ids = np.empty(dim, dtype=np.uint8)
    next_runtime_group = 0

    def sign_to_negative(value):
        value = int(value)
        if value > 0:
            return -1
        if value < 0:
            return 1
        return 0

    active_group_specs = []
    inactive_group_specs = []
    for group in axis_group_specs:
        out_axes = tuple(sorted(group))
        active_direction_axes = [
            axis for axis in out_axes if direction_signs[axis] != 0
        ]
        if active_direction_axes:
            if len(active_direction_axes) != len(out_axes):
                raise ValueError(
                    "directional arithmetic groups cannot mix active axes"
                )
            active_group_specs.append(out_axes)
        else:
            inactive_group_specs.append(out_axes)

    if active_group_specs:
        from itertools import permutations, product

        sorted_active_axes = tuple(
            sorted(axis for group in active_group_specs for axis in group)
        )
        permutation_options = [
            tuple(permutations(group)) for group in active_group_specs
        ]
        best_key = None
        best_axis_perm = None
        best_axis_sign = None

        for line_sign in (-1, 1):
            for permuted_groups in product(*permutation_options):
                candidate_axis_perm = {}
                candidate_axis_sign = {}
                for out_axes, permuted_axes in zip(
                    active_group_specs,
                    permuted_groups,
                    strict=True,
                ):
                    for out_axis, in_axis in zip(
                        out_axes, permuted_axes, strict=True
                    ):
                        sign = (
                            int(line_sign)
                            * int(direction_signs[out_axis])
                            * int(direction_signs[in_axis])
                        )
                        candidate_axis_perm[out_axis] = int(in_axis)
                        candidate_axis_sign[out_axis] = int(sign)

                key = (
                    tuple(
                        int(case_vec[candidate_axis_perm[axis]])
                        * int(candidate_axis_sign[axis])
                        for axis in sorted_active_axes
                    ),
                    tuple(candidate_axis_perm[axis] for axis in sorted_active_axes),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_axis_perm = candidate_axis_perm
                    best_axis_sign = candidate_axis_sign

        for out_axis in sorted_active_axes:
            axis_perm[out_axis] = best_axis_perm[out_axis]
            axis_signs[out_axis] = best_axis_sign[out_axis]
            # Avoid over-canonicalizing directional stabilizers: source/target
            # flips in active directional groups are tied by one line sign.
            axis_group_ids[out_axis] = next_runtime_group
            next_runtime_group += 1

    for out_axes in inactive_group_specs:
        free_order = sorted(
            out_axes,
            key=lambda iaxis: (-abs(case_vec[iaxis]), iaxis),
        )

        last_abs = None
        current_runtime_group = next_runtime_group - 1
        for out_axis, in_axis in zip(out_axes, free_order, strict=True):
            value = int(case_vec[in_axis])
            abs_value = abs(value)
            if last_abs != abs_value:
                current_runtime_group += 1
                last_abs = abs_value
            axis_perm[out_axis] = in_axis
            axis_signs[out_axis] = sign_to_negative(value)
            axis_group_ids[out_axis] = current_runtime_group

        next_runtime_group = current_runtime_group + 1

    return axis_perm, axis_signs, axis_group_ids


def _frozen_canonical_case_from_axis_descriptors(case_vec, axis_perm, axis_sign):
    canonical = []
    for in_axis, sign in zip(axis_perm, axis_sign, strict=True):
        value = int(case_vec[int(in_axis)])
        sign = int(sign)  # noqa: PLW2901
        canonical.append(0 if sign == 0 else value * sign)

    return canonical


def _frozen_kernel_axis_preserving_arithmetic_symmetry(table, reconstruction_maps):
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
            if axis < 0 or axis >= dim:
                return None
            fixed_axes.add(axis)
            axis_sign_power[axis] ^= np.uint8(1)
            kernel = kernel.inner_kernel
            continue

        if cls_name == "DirectionalSourceDerivative":
            source_direction = getattr(kernel, "_volumential_source_direction", None)
            if source_direction is None:
                return None
            source_direction = np.asarray(source_direction, dtype=np.float64).ravel()
            if source_direction.shape != (dim,):
                return None
            direction_sign_power ^= np.uint8(1)
            if has_directional_source:
                if not np.allclose(source_direction, direction_vector):
                    return None
                kernel = kernel.inner_kernel
                continue

            axis_candidates = np.flatnonzero(
                np.abs(source_direction) > 100 * np.finfo(np.float64).eps
            )
            if len(axis_candidates) == 0:
                return None

            active_axes = tuple(sorted(int(axis) for axis in axis_candidates))
            active_axis_list = list(active_axes)
            direction_signs[active_axis_list] = np.sign(
                source_direction[active_axis_list]
            ).astype(np.int8)
            active_abs_groups = []
            for axis in active_axes:
                abs_value = abs(float(source_direction[axis]))
                for group_id, (group_abs, group_axes) in enumerate(
                    active_abs_groups
                ):
                    if np.isclose(abs_value, group_abs):
                        group_axes.append(axis)
                        direction_abs_group[axis] = group_id
                        break
                else:
                    direction_abs_group[axis] = len(active_abs_groups)
                    active_abs_groups.append((abs_value, [axis]))
            direction_sign_axis = int(active_axes[0])
            direction_vector = source_direction.copy()
            has_directional_source = True
            kernel = kernel.inner_kernel
            continue

        if hasattr(kernel, "inner_kernel"):
            kernel = kernel.inner_kernel
            continue

        break

    from itertools import permutations, product

    if not has_directional_source:
        free_axes = tuple(axis for axis in range(dim) if axis not in fixed_axes)
        axis_groups = tuple((axis,) for axis in sorted(fixed_axes))
        if free_axes:
            axis_groups += (free_axes,)
    else:
        axis_groups = []
        for group_id in sorted(
            int(group_id)
            for group_id in np.unique(direction_abs_group)
            if group_id >= 0
        ):
            group_axes = tuple(
                axis
                for axis in range(dim)
                if int(direction_abs_group[axis]) == group_id
            )
            fixed_group_axes = tuple(
                axis for axis in group_axes if axis in fixed_axes
            )
            free_group_axes = tuple(
                axis for axis in group_axes if axis not in fixed_axes
            )
            axis_groups.extend((axis,) for axis in fixed_group_axes)
            if free_group_axes:
                axis_groups.append(free_group_axes)

        inactive_fixed_axes = tuple(
            axis
            for axis in sorted(fixed_axes)
            if int(direction_abs_group[axis]) < 0
        )
        inactive_free_axes = tuple(
            axis
            for axis in range(dim)
            if int(direction_abs_group[axis]) < 0 and axis not in fixed_axes
        )
        axis_groups.extend((axis,) for axis in inactive_fixed_axes)
        if inactive_free_axes:
            axis_groups.append(inactive_free_axes)
        axis_groups = tuple(axis_groups)

    expected = set()
    for sign_tuple in product([-1, 1], repeat=dim):
        for perm_tuple in permutations(range(dim)):
            line_sign = 1
            if not has_directional_source:
                if any(int(perm_tuple[axis]) != axis for axis in fixed_axes):
                    continue
            else:
                line_sign = None
                valid = True
                if any(int(perm_tuple[axis]) != axis for axis in fixed_axes):
                    continue
                for out_axis in range(dim):
                    in_axis = int(perm_tuple[out_axis])
                    out_dir = int(direction_signs[out_axis])
                    in_dir = int(direction_signs[in_axis])
                    if out_dir == 0 or in_dir == 0:
                        if out_dir != in_dir:
                            valid = False
                            break
                        continue
                    if int(direction_abs_group[out_axis]) != int(
                        direction_abs_group[in_axis]
                    ):
                        valid = False
                        break

                    candidate = int(sign_tuple[in_axis]) * out_dir * in_dir
                    if line_sign is None:
                        line_sign = candidate
                    elif candidate != line_sign:
                        valid = False
                        break

                if not valid or line_sign is None:
                    continue

            transform_sign = 1
            for axis in range(dim):
                if int(axis_sign_power[axis]):
                    transform_sign *= int(sign_tuple[axis])
            if int(direction_sign_power):
                transform_sign *= int(line_sign)

            expected.add(
                (
                    tuple(int(val) for val in sign_tuple),
                    tuple(int(val) for val in perm_tuple),
                    int(transform_sign),
                )
            )

    signatures = reconstruction_maps.get("transform_signatures")
    if signatures is None:
        return None

    actual = {
        (
            tuple(int(val) for val in sign_tuple),
            tuple(int(val) for val in perm_tuple),
            int(transform_sign),
        )
        for (sign_tuple, perm_tuple), transform_sign in zip(
            signatures,
            np.asarray(reconstruction_maps["transform_signs"], dtype=np.int8),
            strict=True,
        )
    }

    if actual != expected:
        return None

    if len(actual) != len(signatures):
        return None

    return {
        "axis_groups": axis_groups,
        "axis_sign_power": axis_sign_power,
        "axis_direction_signs": direction_signs,
        "direction_sign_axis": int(
            direction_sign_axis if direction_sign_power else -1
        ),
    }


def _frozen_evaluate_arithmetic_orbit_entry(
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
    if axis_sign_power is None:
        axis_sign_power = np.zeros(int(dim), dtype=np.uint8)
    if axis_direction_signs is None:
        axis_direction_signs = np.zeros(int(dim), dtype=np.int8)

    source_axes_raw = _decode_mode_axes(source_mode_id, q_order, dim)
    target_axes_raw = _decode_mode_axes(target_point_id, q_order, dim)

    source_axes = []
    target_axes = []
    groups = []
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


def _frozen_rank_multiset(values, alphabet_size):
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


def _frozen_compact_arithmetic_case_value_count(
    case_axis_sign, case_axis_group, q_order
):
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


def _frozen_evaluate_compact_arithmetic_orbit_entry(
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
        group_ranks.append(_frozen_rank_multiset(group_values, alphabet_size))
        group_value_counts.append(
            math.comb(int(alphabet_size) + len(axes) - 1, len(axes))
        )

    compact_pair_rank = 0
    for group_rank, group_value_count in zip(
        group_ranks,
        group_value_counts,
        strict=True,
    ):
        compact_pair_rank = (
            compact_pair_rank * int(group_value_count) + int(group_rank)
        )

    case_rank = int(case_orbit_ranks[case_id])
    return int(case_value_offsets[case_rank]) + compact_pair_rank, int(entry_sign)


def _frozen_entry_has_odd_reconstruction_stabilizer(
    case_id,
    source_mode_id,
    target_point_id,
    reconstruction_maps,
):
    transform_case_map = np.asarray(reconstruction_maps["transform_case_map"])
    transform_qpoint_map = np.asarray(reconstruction_maps["transform_qpoint_map"])
    transform_signs = np.asarray(reconstruction_maps["transform_signs"])

    for transform_id, transform_sign in enumerate(transform_signs):
        if int(transform_sign) >= 0:
            continue
        if int(transform_case_map[transform_id, case_id]) != int(case_id):
            continue
        if int(transform_qpoint_map[transform_id, source_mode_id]) != int(
            source_mode_id
        ):
            continue
        if int(transform_qpoint_map[transform_id, target_point_id]) != int(
            target_point_id
        ):
            continue
        return True

    return False

# }}}


def _live_variants(name):
    """The live helper *name* as bound in each module, without duplicates."""
    variants = {}
    for module in (orbit_arithmetic, arithmetic_orbits):
        func = getattr(module, name)
        variants.setdefault(id(func), func)
    return tuple(variants.values())


def _frozen(name):
    return globals()[f"_frozen{name}"]


def _q_points(q_order, dim):
    nodes = 0.5 * (np.polynomial.legendre.leggauss(q_order)[0] + 1.0)
    return np.asarray(list(itertools.product(nodes, repeat=dim)), dtype=np.float64)


def _kernel_cases(dim):
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        DirectionalSourceDerivative,
        LaplaceKernel,
    )

    def directional():
        return DirectionalSourceDerivative(LaplaceKernel(dim), "dir_vec")

    def pad(*values):
        return np.array(values + (0.0,) * (dim - len(values)))

    return {
        "scalar": (LaplaceKernel(dim), None),
        "target-derivative": (AxisTargetDerivative(0, LaplaceKernel(dim)), None),
        "source-derivative": (
            AxisSourceDerivative(dim - 1, LaplaceKernel(dim)), None),
        "mixed-derivatives": (
            AxisTargetDerivative(0, AxisSourceDerivative(1, LaplaceKernel(dim))),
            None),
        "directional-axis": (directional(), pad(1.0)),
        "directional-diagonal": (directional(), pad(1.0, 1.0)),
        "directional-unequal": (directional(), pad(1.0, 2.0)),
        "directional-repeated": (
            DirectionalSourceDerivative(directional(), "dir_vec"), pad(1.0, 2.0)),
        "directional-target-derivative": (
            AxisTargetDerivative(0, directional()), pad(1.0, 2.0)),
        **(
            {"directional-magnitude-groups": (directional(), pad(1.0, 2.0, 2.0))}
            if dim == 3 else {}
        ),
    }


_TABLES = {}


def _table(dim, q_order, kernel_case):
    key = (dim, q_order, kernel_case)
    if key not in _TABLES:
        sumpy_kernel, direction = _kernel_cases(dim)[kernel_case]
        _TABLES[key] = npt.NearFieldInteractionTable(
            quad_order=q_order,
            dim=dim,
            build_method="DuffyRadial",
            kernel_func=npt.constant_one,
            kernel_type="inv_power",
            sumpy_kernel=sumpy_kernel,
            derive_kernel_func=False,
            symmetry_source_direction=direction,
            progress_bar=False,
            precomputed_q_points=_q_points(q_order, dim),
        )
    return _TABLES[key]


def _assert_same(expected, actual):
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert expected.keys() == actual.keys()
        for key in expected:
            _assert_same(expected[key], actual[key])
    elif isinstance(expected, (tuple, list)):
        assert isinstance(actual, (tuple, list))
        assert len(expected) == len(actual)
        for exp_item, act_item in zip(expected, actual, strict=True):
            _assert_same(exp_item, act_item)
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert expected.dtype == actual.dtype
        np.testing.assert_array_equal(actual, expected)
    else:
        assert type(expected) is type(actual)
        assert expected == actual


def _call_all(name, *args, **kwargs):
    """Run the frozen and live helper *name*; return the agreed result.

    A helper that raises must raise the same exception type and message in
    every copy.
    """
    try:
        expected = _frozen(name)(*args, **kwargs)
    except Exception as exc:
        for func in _live_variants(name):
            with pytest.raises(type(exc)) as excinfo:
                func(*args, **kwargs)
            assert str(excinfo.value) == str(exc)
        raise
    for func in _live_variants(name):
        _assert_same(expected, func(*args, **kwargs))
    return expected


def _case_layout(table, axis_groups=None, direction_signs=None):
    """Per-case descriptors, orbit ranks and value offsets, as the builders do.

    Every helper call goes through :func:`_call_all`, so the layout itself is
    checked case by case.
    """
    case_vecs = np.asarray(table.interaction_case_vecs, dtype=np.int32)
    n_cases, dim = case_vecs.shape
    case_axis_perm = np.empty((n_cases, dim), dtype=np.uint8)
    case_axis_sign = np.empty((n_cases, dim), dtype=np.int8)
    case_axis_group = np.empty((n_cases, dim), dtype=np.uint8)
    canonical_case_ids = np.empty(n_cases, dtype=np.int64)
    for case_id, case_vec in enumerate(case_vecs):
        axis_perm, axis_sign, axis_group = _call_all(
            "_case_arithmetic_axis_descriptors",
            case_vec,
            axis_groups=axis_groups,
            direction_signs=direction_signs,
        )
        canonical_vec = _call_all(
            "_canonical_case_from_axis_descriptors", case_vec, axis_perm, axis_sign
        )
        canonical_case_ids[case_id] = table.case_indices[
            table.case_encode(canonical_vec)
        ]
        case_axis_perm[case_id] = axis_perm
        case_axis_sign[case_id] = axis_sign
        case_axis_group[case_id] = axis_group

    unique_ids, case_orbit_ranks = np.unique(canonical_case_ids, return_inverse=True)
    case_value_counts = [
        _call_all(
            "_compact_arithmetic_case_value_count",
            case_axis_sign[case_id],
            case_axis_group[case_id],
            table.quad_order,
        )
        for case_id in unique_ids
    ]
    for case_id in range(n_cases):
        _call_all(
            "_compact_arithmetic_case_value_count",
            case_axis_sign[case_id],
            case_axis_group[case_id],
            table.quad_order,
        )
    case_value_offsets = np.zeros(len(unique_ids) + 1, dtype=np.int64)
    case_value_offsets[1:] = np.cumsum(case_value_counts)

    return {
        "case_orbit_ranks": case_orbit_ranks.astype(np.uint16),
        "case_value_offsets": case_value_offsets.astype(np.int32),
        "case_axis_perm": case_axis_perm,
        "case_axis_sign": case_axis_sign,
        "case_axis_group": case_axis_group,
    }


def _sign_variants(dim):
    """``(direction_signs for the descriptors, sign keyword arguments)`` pairs."""
    alternating = np.array([(-1) ** axis for axis in range(dim)], dtype=np.int8)
    yield "plain", None, {}
    yield "sign-powers", None, {
        "axis_sign_power": np.ones(dim, dtype=np.uint8),
    }
    for direction_sign_axis in (0, dim - 1):
        yield f"direction-signs-{direction_sign_axis}", alternating, {
            "axis_sign_power": np.eye(dim, dtype=np.uint8)[0],
            "axis_direction_signs": alternating,
            "direction_sign_axis": direction_sign_axis,
        }


DIM_Q = [
    (2, 2),
    (2, 3),
    (3, 2),
    pytest.param(3, 3, marks=pytest.mark.slow),
]


def test_wrangler_module_binds_the_library_helpers():
    for name in HELPER_NAMES:
        assert getattr(arithmetic_orbits, name) is getattr(orbit_arithmetic, name)


def test_rank_multiset_matches_frozen_copy():
    for alphabet_size in range(1, 11):
        for length in range(1, 4):
            for values in itertools.combinations_with_replacement(
                range(alphabet_size), length
            ):
                _call_all("_rank_multiset", values, alphabet_size)


KERNEL_CASES = (
    "scalar",
    "target-derivative",
    "source-derivative",
    "mixed-derivatives",
    "directional-axis",
    "directional-diagonal",
    "directional-unequal",
    "directional-repeated",
    "directional-target-derivative",
)

SYMMETRY_CASES = [
    (dim, q_order, kernel_case)
    for dim, q_order in ((2, 2), (2, 3), (3, 2), (3, 3))
    for kernel_case in KERNEL_CASES
    + (("directional-magnitude-groups",) if dim == 3 else ())
]


@pytest.mark.parametrize(("dim", "q_order", "kernel_case"), SYMMETRY_CASES)
def test_symmetry_and_case_descriptors_match_frozen_copy(dim, q_order, kernel_case):
    table = _table(dim, q_order, kernel_case)
    reconstruction_maps = table._get_orbit_reconstruction_maps()
    symmetry = _call_all(
        "_kernel_axis_preserving_arithmetic_symmetry", table, reconstruction_maps
    )
    if kernel_case == "scalar":
        assert symmetry is not None

    _case_layout(table)
    if symmetry is not None:
        _case_layout(
            table,
            axis_groups=symmetry["axis_groups"],
            direction_signs=symmetry["axis_direction_signs"],
        )
        _case_layout(table, axis_groups=symmetry["axis_groups"])


@pytest.mark.parametrize(("dim", "q_order"), DIM_Q)
def test_entry_addresses_match_frozen_copy(dim, q_order):
    table = _table(dim, q_order, "scalar")
    n_q_points = table.n_q_points
    for _, direction_signs, sign_kwargs in _sign_variants(dim):
        layout = _case_layout(table, direction_signs=direction_signs)
        compact_layout = dict(layout)
        dense_layout = dict(layout)
        del dense_layout["case_value_offsets"]
        for case_id in range(table.n_cases):
            for source_mode_id in range(n_q_points):
                for target_point_id in range(n_q_points):
                    _call_all(
                        "_evaluate_arithmetic_orbit_entry",
                        case_id,
                        source_mode_id,
                        target_point_id,
                        **dense_layout,
                        **sign_kwargs,
                        q_order=q_order,
                        dim=dim,
                    )
                    _call_all(
                        "_evaluate_compact_arithmetic_orbit_entry",
                        case_id,
                        source_mode_id,
                        target_point_id,
                        **compact_layout,
                        **sign_kwargs,
                        q_order=q_order,
                        dim=dim,
                    )


@pytest.mark.parametrize(("dim", "q_order"), DIM_Q)
@pytest.mark.parametrize("kernel_case", ["target-derivative", "mixed-derivatives"])
def test_odd_stabilizer_matches_frozen_copy(dim, q_order, kernel_case):
    table = _table(dim, q_order, kernel_case)
    reconstruction_maps = table._get_orbit_reconstruction_maps()
    assert np.any(np.asarray(reconstruction_maps["transform_signs"]) < 0)

    n_odd = 0
    for case_id in range(table.n_cases):
        for source_mode_id in range(table.n_q_points):
            for target_point_id in range(table.n_q_points):
                n_odd += _call_all(
                    "_entry_has_odd_reconstruction_stabilizer",
                    case_id,
                    source_mode_id,
                    target_point_id,
                    reconstruction_maps,
                )
    # A reflection fixes a node index only when the order is odd, so only odd
    # orders have entries with an odd stabilizer.
    assert (n_odd > 0) == bool(q_order % 2)


def test_frozen_copies_cover_every_helper():
    for name in HELPER_NAMES:
        assert callable(_frozen(name))


# vim: filetype=pyopencl:foldmethod=marker
