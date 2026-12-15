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


def _independent_has_odd_stabilizer(case_id: int, sm: int, tp: int, rmaps: dict) -> bool:
    """Independent group-action check for a sign-flipping stabilizer of (case_id, sm, tp)."""
    t_case = np.asarray(rmaps["transform_case_map"])
    t_qp = np.asarray(rmaps["transform_qpoint_map"])
    t_sign = np.asarray(rmaps["transform_signs"])
    return bool(
        np.any(
            (t_case[:, case_id] == case_id)
            & (t_qp[:, sm] == sm)
            & (t_qp[:, tp] == tp)
            & (t_sign < 0)
        )
    )


@pytest.mark.parametrize(("dim", "q_order", "kernel_case"), SYMMETRY_CASES)
def test_arithmetic_case_canonicalization_invariants(dim, q_order, kernel_case):
    """Canonicalization maps every case to an in-gallery canonical representative idempotently."""
    table = _table(dim, q_order, kernel_case)
    rmaps = table._get_orbit_reconstruction_maps()
    sym = orbit_arithmetic._kernel_axis_preserving_arithmetic_symmetry(table, rmaps)
    assert sym is not None, f"expected arithmetic symmetry support for {(dim, q_order, kernel_case)}"

    meta = orbit_arithmetic.build_arithmetic_case_metadata(table, sym)
    assert meta is not None
    canon_ids = set(int(c) for c in meta["canonical_case_ids"])
    assert 0 < len(canon_ids) <= table.n_cases

    mapped_cid = []
    for case_id, vec in enumerate(table.interaction_case_vecs):
        perm, sign, _ = orbit_arithmetic._case_arithmetic_axis_descriptors(
            vec, axis_groups=sym["axis_groups"], direction_signs=sym["axis_direction_signs"]
        )
        cvec = orbit_arithmetic._canonical_case_from_axis_descriptors(vec, perm, sign)
        cid = int(table.case_indices[table.case_encode(cvec)])
        assert cid in canon_ids
        mapped_cid.append(cid)
        # Idempotence: canonicalizing a canonical case fixes it.
        p2, s2, _ = orbit_arithmetic._case_arithmetic_axis_descriptors(
            cvec, axis_groups=sym["axis_groups"], direction_signs=sym["axis_direction_signs"]
        )
        assert orbit_arithmetic._canonical_case_from_axis_descriptors(cvec, p2, s2) == cvec

    # Independent orbit check: every transform in transform_case_map keeps cases in the same orbit.
    t_case = np.asarray(rmaps["transform_case_map"])
    for case_id in range(table.n_cases):
        for img_case in t_case[:, case_id]:
            assert mapped_cid[int(img_case)] == mapped_cid[case_id]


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
                if not _independent_has_odd_stabilizer(case_id, sm, tp, rmaps):
                    assert int(layout_scales[row]) * int(sign) == int(np.real(canon_scales[full_id]))


def test_compact_arithmetic_rows_match_generated_list1_kernel(fp64_queue):
    """Generated List 1 OpenCL kernel reads the exact compact rows built by host layout."""
    import pyopencl.array as cla
    from sumpy.kernel import LaplaceKernel

    from volumential.list1 import NearFieldFromCSR

    table = _table(2, 2, "scalar")
    table.table_data_is_symmetry_reduced = True
    orbit_info = table._get_orbit_canonical_info()
    rep_ids = orbit_info["entry_ids"]
    local_ids = np.searchsorted(rep_ids, orbit_info["canonical_entry_ids"]).astype(np.int32)
    recon = arithmetic_orbits._build_arithmetic_orbit_reconstruction(
        table, local_ids, orbit_info["canonical_scales"]
    )
    assert recon is not None

    # Assign distinct values to every canonical representative so any row swap fails.
    rep_values = 10.0 + np.arange(len(rep_ids), dtype=np.float64)
    compact_values = (
        rep_values[np.searchsorted(rep_ids, recon["layout_entry_ids"])]
        * recon["layout_entry_scales"]
    )
    # Verify the two 2D q=2 self-box representatives carry distinct values.
    self_case = int(table.case_indices[table.case_encode([0, 0])])
    self_rows = {
        orbit_arithmetic._evaluate_compact_arithmetic_orbit_entry(
            self_case, sm, tp,
            case_orbit_ranks=recon["case_orbit_ranks"],
            case_value_offsets=recon["case_value_offsets"],
            case_axis_perm=recon["case_axis_perm"],
            case_axis_sign=recon["case_axis_sign"],
            case_axis_group=recon["case_axis_group"],
            axis_sign_power=recon["axis_sign_power"],
            axis_direction_signs=recon["axis_direction_signs"],
            direction_sign_axis=recon["direction_sign_axis"],
            q_order=2, dim=2,
        )[0]
        for sm in range(4) for tp in range(4)
    }
    assert len(self_rows) == 3
    assert len({float(compact_values[r]) for r in self_rows}) == len(self_rows)

    ev = NearFieldFromCSR(
        LaplaceKernel(2),
        table_data_shapes={
            "n_tables": 1,
            "n_q_points": 4,
            "n_table_entries": int(recon["compact_value_entry_count"]),
            "n_cases": int(table.n_cases),
            "reconstruction_kind": "scalar-arithmetic-orbit",
            "n_arithmetic_case_orbits": int(recon["n_case_orbits"]),
            "quad_order": 2,
        },
        device=fp64_queue.device,
    )
    n_q = 4
    box_centers = cla.to_device(fp64_queue, np.zeros((2, 1), dtype=np.float64))
    box_levels = cla.to_device(fp64_queue, np.zeros(1, dtype=np.int32))
    target_boxes = cla.to_device(fp64_queue, np.zeros(1, dtype=np.int32))
    starts = cla.to_device(fp64_queue, np.array([0, 1], dtype=np.int32))
    lists = cla.to_device(fp64_queue, np.array([0], dtype=np.int32))
    box_starts = cla.to_device(fp64_queue, np.array([0], dtype=np.int32))
    box_counts = cla.to_device(fp64_queue, np.array([n_q], dtype=np.int32))
    local_q_ids = cla.to_device(fp64_queue, np.arange(n_q, dtype=np.int32))
    case_indices = cla.to_device(fp64_queue, np.asarray(table.case_indices, dtype=np.int32))
    tbl_dev = cla.to_device(fp64_queue, compact_values.reshape(1, -1))
    distinct_numbers = {cvc for vec in table.interaction_case_vecs for cvc in vec}
    enc_base = len(range(min(distinct_numbers), max(distinct_numbers) + 1))
    enc_shift = -min(distinct_numbers)
    mode_nmlz = cla.zeros(fp64_queue, (1, n_q), dtype=np.float64)
    ext_nmlz = cla.zeros(fp64_queue, (1, n_q), dtype=np.float64)

    for sm in range(n_q):
        coefs = np.zeros(n_q, dtype=np.float64)
        coefs[sm] = 1.0
        out_dev, _ = ev(
            fp64_queue,
            result=cla.zeros(fp64_queue, n_q, dtype=np.float64),
            box_centers=box_centers,
            box_levels=box_levels,
            box_source_starts=box_starts,
            box_source_counts_nonchild=box_counts,
            box_target_starts=box_starts,
            box_target_counts_nonchild=box_counts,
            source_mode_ids=local_q_ids,
            target_point_ids=local_q_ids,
            root_extent=np.float64(1.0),
            table_root_extent=np.float64(1.0),
            table_starting_level=np.int32(0),
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=starts,
            neighbor_source_boxes_lists=lists,
            mode_coefs=cla.to_device(fp64_queue, coefs),
            table_data_combined=tbl_dev,
            mode_nmlz_combined=mode_nmlz,
            exterior_mode_nmlz_combined=ext_nmlz,
            case_indices=case_indices,
            encoding_shift=np.int32(enc_shift),
            encoding_base=np.int32(enc_base),
            arithmetic_case_orbit_ranks=cla.to_device(fp64_queue, recon["case_orbit_ranks"]),
            arithmetic_case_value_offsets=cla.to_device(fp64_queue, recon["case_value_offsets"]),
            arithmetic_case_axis_perm=cla.to_device(fp64_queue, recon["case_axis_perm"]),
            arithmetic_case_axis_sign=cla.to_device(fp64_queue, recon["case_axis_sign"]),
            arithmetic_case_axis_group=cla.to_device(fp64_queue, recon["case_axis_group"]),
            arithmetic_axis_sign_power=cla.to_device(fp64_queue, recon["axis_sign_power"]),
            arithmetic_axis_direction_signs=cla.to_device(fp64_queue, recon["axis_direction_signs"]),
            arithmetic_direction_sign_axis=np.int32(recon["direction_sign_axis"]),
        )
        got = out_dev.get(fp64_queue)
        expected = np.array([
            rep_values[local_ids[(self_case * n_q + sm) * n_q + tp]]
            for tp in range(n_q)
        ])
        np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize(("dim", "q_order"), [(2, 2), (2, 3), (3, 2)])
@pytest.mark.parametrize("kernel_case", ["target-derivative", "mixed-derivatives"])
def test_odd_stabilizer_parity(dim, q_order, kernel_case):
    """Per-entry odd stabilizer matches independent group action and requires odd q_order."""
    table = _table(dim, q_order, kernel_case)
    rmaps = table._get_orbit_reconstruction_maps()
    assert np.any(np.asarray(rmaps["transform_signs"]) < 0)
    n_odd = 0
    for c in range(table.n_cases):
        for s in range(table.n_q_points):
            for t in range(table.n_q_points):
                got = orbit_arithmetic._entry_has_odd_reconstruction_stabilizer(c, s, t, rmaps)
                exp = _independent_has_odd_stabilizer(c, s, t, rmaps)
                assert got is exp
                n_odd += int(got)
    assert (n_odd > 0) == bool(q_order % 2)

    # Explicit target-movement check on 2D q=3 x-derivative: x-reflection fixes centered source
    # (1, 1) -> idx 4 and zero case [0, 0], fixes centered target idx 4, but moves off-center target idx 1.
    if dim == 2 and q_order == 3 and kernel_case == "target-derivative":
        self_case = int(table.case_indices[table.case_encode([0, 0])])
        assert orbit_arithmetic._entry_has_odd_reconstruction_stabilizer(self_case, 4, 4, rmaps) is True
        assert orbit_arithmetic._entry_has_odd_reconstruction_stabilizer(self_case, 4, 1, rmaps) is False


@pytest.mark.parametrize(("dim", "q_order"), [(2, 3), (3, 2)])
@pytest.mark.parametrize(
    "kernel_case",
    ["scalar", "target-derivative", "mixed-derivatives", "directional-diagonal"],
)
def test_vectorized_compact_arithmetic_matches_scalar(dim, q_order, kernel_case):
    """Vectorized evaluate_case_compact_arithmetic_entries matches scalar entry evaluator bit-for-bit."""
    table = _table(dim, q_order, kernel_case)
    _assert_vectorized_matches_scalar(table, dim, q_order)


def test_vectorized_compact_arithmetic_axis1_direction_and_nonclosed_group():
    """Verify non-axis-0 direction_sign_axis ([0, 1]) and non-closed directional symmetry guard."""
    from sumpy.kernel import DirectionalSourceDerivative, LaplaceKernel

    from volumential.nearfield_potential_table import NearFieldInteractionTable

    knl_y = DirectionalSourceDerivative(LaplaceKernel(2), "d")
    tbl_y = NearFieldInteractionTable(
        quad_order=3,
        dim=2,
        sumpy_kernel=knl_y,
        derive_kernel_func=False,
        table_data_is_symmetry_reduced=True,
        symmetry_source_direction=np.array([0.0, 1.0]),
    )
    _assert_vectorized_matches_scalar(tbl_y, 2, 3)

    # Nearly-symmetric 3D direction whose allclose transforms are not closed under composition
    knl_nc = DirectionalSourceDerivative(LaplaceKernel(3), "d")
    tbl_nc = NearFieldInteractionTable(
        quad_order=1,
        dim=3,
        sumpy_kernel=knl_nc,
        derive_kernel_func=False,
        table_data_is_symmetry_reduced=True,
        symmetry_source_direction=np.array([1.0, 1.000008, 1.000016]),
    )
    info = tbl_nc._get_orbit_canonical_info()
    assert np.array_equal(info["entry_ids"], np.unique(info["canonical_entry_ids"]))


def _assert_vectorized_matches_scalar(table, dim, q_order):
    rmaps = table._get_orbit_reconstruction_maps()
    sym = orbit_arithmetic._kernel_axis_preserving_arithmetic_symmetry(table, rmaps)
    assert sym is not None
    meta = orbit_arithmetic.build_arithmetic_case_metadata(table, sym)
    assert meta is not None

    n_q = int(table.n_q_points)
    axes_raw = orbit_arithmetic.decode_mode_axes_all(n_q, q_order, dim)
    s_raw = axes_raw[:, None, :]
    t_raw = axes_raw[None, :, :]

    for case_id in range(int(table.n_cases)):
        rows_v, signs_v = orbit_arithmetic.evaluate_case_compact_arithmetic_entries(
            case_id,
            s_raw=s_raw,
            t_raw=t_raw,
            case_orbit_ranks=meta["case_orbit_ranks"],
            case_value_offsets=meta["case_value_offsets"],
            case_axis_perm=meta["case_axis_perm"],
            case_axis_sign=meta["case_axis_sign"],
            case_axis_group=meta["case_axis_group"],
            axis_sign_power=meta["axis_sign_power"],
            axis_direction_signs=meta["axis_direction_signs"],
            direction_sign_axis=int(meta["direction_sign_axis"]),
            q_order=q_order,
            dim=dim,
        )
        for s in range(n_q):
            for t in range(n_q):
                r_ref, sgn_ref = orbit_arithmetic._evaluate_compact_arithmetic_orbit_entry(
                    case_id,
                    s,
                    t,
                    case_orbit_ranks=meta["case_orbit_ranks"],
                    case_value_offsets=meta["case_value_offsets"],
                    case_axis_perm=meta["case_axis_perm"],
                    case_axis_sign=meta["case_axis_sign"],
                    case_axis_group=meta["case_axis_group"],
                    axis_sign_power=meta["axis_sign_power"],
                    axis_direction_signs=meta["axis_direction_signs"],
                    direction_sign_axis=meta["direction_sign_axis"],
                    q_order=q_order,
                    dim=dim,
                )
                assert int(rows_v[s, t]) == r_ref
                assert int(signs_v[s, t]) == sgn_ref
