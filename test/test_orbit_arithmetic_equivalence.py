# SPDX-License-Identifier: MIT
"""Mathematical invariants for arithmetic ORBIT addressing and wrangler bindings."""

import itertools
import math

import numpy as np
import pytest

import volumential.nearfield_potential_table as npt
from volumential import orbit_arithmetic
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


def _make_kernel_and_direction(dim: int, kernel_case: str):
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        DirectionalSourceDerivative,
        LaplaceKernel,
    )

    base = LaplaceKernel(dim)
    if kernel_case == "scalar":
        return base, None
    if kernel_case == "target-derivative":
        return AxisTargetDerivative(0, base), None
    if kernel_case == "source-derivative":
        return AxisSourceDerivative(dim - 1, base), None
    if kernel_case == "mixed-derivatives":
        return AxisTargetDerivative(0, AxisSourceDerivative(1, base)), None
    if kernel_case == "directional-axis":
        d = [1.0] + [0.0] * (dim - 1)
        return DirectionalSourceDerivative(base, dir_vec_name="src_dir"), d
    if kernel_case == "directional-diagonal":
        return DirectionalSourceDerivative(base, dir_vec_name="src_dir"), [1.0] * dim
    if kernel_case == "directional-unequal":
        d = [1.0, -2.0] if dim == 2 else [1.0, -2.0, 3.0]
        return DirectionalSourceDerivative(base, dir_vec_name="src_dir"), d
    if kernel_case == "directional-target-derivative":
        return AxisTargetDerivative(0, DirectionalSourceDerivative(base, dir_vec_name="src_dir")), [1.0] * dim
    if kernel_case == "directional-magnitude-groups":
        return DirectionalSourceDerivative(base, dir_vec_name="src_dir"), [1.0, -1.0, 2.0]
    raise ValueError(kernel_case)


def _table(dim: int, q_order: int, kernel_case: str):
    knl, sdir = _make_kernel_and_direction(dim, kernel_case)
    return npt.NearFieldInteractionTable(
        quad_order=q_order,
        dim=dim,
        sumpy_kernel=knl,
        derive_kernel_func=False,
        symmetry_source_direction=sdir,
    )


def test_wrangler_module_binds_the_library_helpers():
    for name in HELPER_NAMES:
        assert getattr(arithmetic_orbits, name) is getattr(orbit_arithmetic, name)


def test_rank_multiset_is_bijection():
    for alphabet_size in range(1, 10):
        for length in range(1, 4):
            combos = list(itertools.combinations_with_replacement(range(alphabet_size), length))
            ranks = [orbit_arithmetic._rank_multiset(c, alphabet_size) for c in combos]
            expected_n = math.comb(alphabet_size + length - 1, length)
            assert len(ranks) == expected_n
            assert ranks == list(range(expected_n))


KERNEL_CASES = (
    "scalar",
    "target-derivative",
    "source-derivative",
    "mixed-derivatives",
    "directional-axis",
    "directional-diagonal",
    "directional-unequal",
    "directional-target-derivative",
)

SYMMETRY_CASES = [
    (dim, q_order, kc)
    for dim, q_order in ((2, 2), (2, 3), (3, 2))
    for kc in KERNEL_CASES + (("directional-magnitude-groups",) if dim == 3 else ())
]


@pytest.mark.parametrize(("dim", "q_order", "kernel_case"), SYMMETRY_CASES)
def test_arithmetic_case_canonicalization_invariants(dim, q_order, kernel_case):
    """Canonicalization maps every case to an in-gallery canonical representative idempotently."""
    table = _table(dim, q_order, kernel_case)
    rmaps = table._get_orbit_reconstruction_maps()
    sym = orbit_arithmetic._kernel_axis_preserving_arithmetic_symmetry(table, rmaps)
    if kernel_case == "scalar":
        assert sym is not None
    if sym is None:
        return

    meta = orbit_arithmetic.build_arithmetic_case_metadata(table, sym)
    assert meta is not None
    canon_ids = set(int(c) for c in meta["canonical_case_ids"])
    assert 0 < len(canon_ids) <= table.n_cases

    for case_id, vec in enumerate(table.interaction_case_vecs):
        perm, sign, _ = orbit_arithmetic._case_arithmetic_axis_descriptors(
            vec, axis_groups=sym["axis_groups"], direction_signs=sym["axis_direction_signs"]
        )
        cvec = orbit_arithmetic._canonical_case_from_axis_descriptors(vec, perm, sign)
        cid = int(table.case_indices[table.case_encode(cvec)])
        assert cid in canon_ids
        # Idempotence: canonicalizing a canonical case fixes it.
        p2, s2, _ = orbit_arithmetic._case_arithmetic_axis_descriptors(
            cvec, axis_groups=sym["axis_groups"], direction_signs=sym["axis_direction_signs"]
        )
        assert orbit_arithmetic._canonical_case_from_axis_descriptors(cvec, p2, s2) == cvec


@pytest.mark.parametrize(("dim", "q_order", "kernel_case"), [
    (2, 2, "scalar"), (2, 3, "target-derivative"), (2, 3, "directional-diagonal"),
    (3, 2, "scalar"), (3, 2, "target-derivative"), (3, 2, "directional-magnitude-groups"),
])
def test_compact_arithmetic_orbit_agrees_with_full_group_orbits(dim, q_order, kernel_case):
    """Arithmetic compact addressing and sign factors match full orbit canonicalization."""
    table = _table(dim, q_order, kernel_case)
    table.table_data_is_symmetry_reduced = True
    orbit_info = table._get_orbit_canonical_info()
    canon_ids = orbit_info["canonical_entry_ids"]
    canon_scales = orbit_info["canonical_scales"]
    # Build table_entry_ids as local indices into representative_entry_ids
    rep_ids = orbit_info["entry_ids"]
    local_ids = np.searchsorted(rep_ids, canon_ids).astype(np.int32)
    recon = arithmetic_orbits._build_arithmetic_orbit_reconstruction(
        table, local_ids, canon_scales
    )
    assert recon is not None
    layout_ids = recon["layout_entry_ids"]
    layout_scales = recon["layout_entry_scales"]
    rmaps = table._get_orbit_reconstruction_maps()

    # Spot-check every entry for small tables (exact match to full group orbit).
    for case_id in range(table.n_cases):
        for sm in range(table.n_q_points):
            for tp in range(table.n_q_points):
                full_id = (case_id * table.n_q_points + sm) * table.n_q_points + tp
                row, sign = orbit_arithmetic._evaluate_compact_arithmetic_orbit_entry(
                    case_id, sm, tp,
                    case_orbit_ranks=recon["case_orbit_ranks"],
                    case_value_offsets=recon["case_value_offsets"],
                    case_axis_perm=recon["case_axis_perm"],
                    case_axis_sign=recon["case_axis_sign"],
                    case_axis_group=recon["case_axis_group"],
                    axis_sign_power=recon["axis_sign_power"],
                    axis_direction_signs=recon["axis_direction_signs"],
                    direction_sign_axis=recon["direction_sign_axis"],
                    q_order=q_order, dim=dim,
                )
                assert 0 <= row < recon["compact_value_entry_count"]
                assert int(layout_ids[row]) == int(canon_ids[full_id])
                if not orbit_arithmetic._entry_has_odd_reconstruction_stabilizer(case_id, sm, tp, rmaps):
                    assert int(layout_scales[row]) * int(sign) == int(np.real(canon_scales[full_id]))


@pytest.mark.parametrize(("dim", "q_order"), [(2, 2), (2, 3), (3, 2)])
@pytest.mark.parametrize("kernel_case", ["target-derivative", "mixed-derivatives"])
def test_odd_stabilizer_parity(dim, q_order, kernel_case):
    """Reflections fix a quadrature node iff q_order is odd."""
    table = _table(dim, q_order, kernel_case)
    rmaps = table._get_orbit_reconstruction_maps()
    assert np.any(np.asarray(rmaps["transform_signs"]) < 0)
    n_odd = sum(
        orbit_arithmetic._entry_has_odd_reconstruction_stabilizer(c, s, t, rmaps)
        for c in range(table.n_cases)
        for s in range(table.n_q_points)
        for t in range(table.n_q_points)
    )
    assert (n_odd > 0) == bool(q_order % 2)
