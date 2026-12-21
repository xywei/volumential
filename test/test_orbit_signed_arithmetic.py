# SPDX-License-Identifier: MIT
"""Arithmetic orbit representatives, fold and unfold for every symmetry group.

A near-field table stores one entry per orbit of the box symmetries that
keep its kernel, and reads any other entry as the stored image times a sign.
:func:`~volumential.tables.orbits.build_orbit_structure` reduces the group to
per-case data, from which the representatives
(:func:`~volumential.tables.orbits.enumerate_orbit_representatives`) and the
map of an entry to its representative and sign
(:func:`~volumential.tables.orbits.canonicalize_entries`) follow without any
array over the whole table.  These tests hold both to the generic
canonicalization, :meth:`NearFieldInteractionTable._get_orbit_canonical_info`,
which builds those maps over every entry and is the oracle: same ids in the
same order, same signs, for every kind of group (axis derivatives and their
chains, source derivatives, tensor components, directional derivatives along
one or several axes, the scalar group) in 2D and 3D.  They also check the
consumers of the maps, the scalar enumeration against the loop it replaces,
the rejection of inconsistent groups, and that an identity build forms no
whole-table map.
"""

from __future__ import annotations

import csv
import dataclasses
import itertools
import pathlib

import numpy as np
import pytest

from volumential.tables import orbits
from volumential.tables.orbits import (
    build_orbit_structure,
    canonicalize_entries,
    enumerate_orbit_representatives,
    orbit_compact_ranks,
    unfold_reduced_entries,
)
from volumential.tables.table import NearFieldInteractionTable


FULL = pytest.mark.full_accuracy

#: Kinds of kernel symmetry, by name, with the dimensions they exist in.
KINDS_2D = (
    "scalar",
    "target-dx",
    "target-dy",
    "source-dy",
    "target-dx-source-dy",
    "target-dx-dx",
    "tensor-01",
    "tensor-00",
    "sumpy-stokeslet-01",
    "directional-axis",
    "directional-axis-negative",
    "directional-diagonal",
    "directional-unequal",
    "directional-target-dx",
)
KINDS_3D = (
    "scalar",
    "target-dx",
    "target-dy",
    "target-dz",
    "source-dz",
    "target-dx-source-dy",
    "target-dx-dx",
    "tensor-01",
    "tensor-00",
    "tensor-stress-012",
    "tensor-stress-001",
    "sumpy-stokeslet-01",
    "sumpy-stresslet-011",
    "directional-axis",
    "directional-axis-negative",
    "directional-diagonal",
    "directional-unequal",
    "directional-magnitude-groups",
    "directional-two-axes",
    "directional-target-dx",
)

REFERENCE_DIR = pathlib.Path(__file__).parent / "reference_data"
GRADIENTS = ("Laplace-Dx", "Laplace-Dy", "Laplace-Dz")
COLUMNS = {"Laplace-Dx": "dx", "Laplace-Dy": "dy", "Laplace-Dz": "dz"}


# {{{ helpers


def _kernel(dim, kind):
    """The sumpy kernel and symmetry direction of a kind of symmetry group."""
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        DirectionalSourceDerivative,
        LaplaceKernel,
        StokesletComponentKernel,
        StressletComponentKernel,
    )

    from volumential.kernels.free_space import stokes_stress, stokes_velocity

    base = LaplaceKernel(dim)
    last = dim - 1
    directions = {
        "directional-axis": [1.0] + [0.0] * last,
        "directional-axis-negative": [0.0] * last + [-2.0],
        "directional-diagonal": [1.0] * dim,
        "directional-unequal": [1.0, -2.0] if dim == 2 else [1.0, -2.0, 3.0],
        "directional-magnitude-groups": [1.0, -1.0, 2.0],
        "directional-two-axes": [1.0, 1.0, 0.0],
    }
    if kind == "scalar":
        return base, None
    if kind.startswith("target-d") and "source" not in kind:
        axes = ["xyz".index(part[1]) for part in kind[len("target-"):].split("-")]
        knl = base
        for axis in reversed(axes):
            knl = AxisTargetDerivative(axis, knl)
        return knl, None
    if kind == "source-dy":
        return AxisSourceDerivative(1, base), None
    if kind == "source-dz":
        return AxisSourceDerivative(2, base), None
    if kind == "target-dx-source-dy":
        return AxisTargetDerivative(0, AxisSourceDerivative(1, base)), None
    if kind == "tensor-01":
        return stokes_velocity(dim, 0, 1), None
    if kind == "tensor-00":
        return stokes_velocity(dim, 0, 0), None
    if kind == "tensor-stress-012":
        return stokes_stress(dim, 0, 1, 2), None
    if kind == "tensor-stress-001":
        return stokes_stress(dim, 0, 0, 1), None
    if kind == "sumpy-stokeslet-01":
        return StokesletComponentKernel(dim, 0, 1), None
    if kind == "sumpy-stresslet-011":
        return StressletComponentKernel(dim, 0, 1, 1), None
    if kind == "directional-target-dx":
        return (AxisTargetDerivative(
            0, DirectionalSourceDerivative(base, dir_vec_name="d")), [1.0] * dim)
    if kind in directions:
        return (DirectionalSourceDerivative(base, dir_vec_name="d"),
                directions[kind])
    raise ValueError(kind)


def _table(dim, q, kind, dtype=np.float64):
    knl, direction = _kernel(dim, kind)
    return NearFieldInteractionTable(
        quad_order=q, dim=dim, sumpy_kernel=knl, derive_kernel_func=False,
        symmetry_source_direction=direction, dtype=dtype, progress_bar=False)


def _cases(dims_orders):
    return [(dim, q, kind)
            for dim, orders in dims_orders
            for q in orders
            for kind in (KINDS_2D if dim == 2 else KINDS_3D)]


def _assert_matches_generic(table, *, engines=("native", "coset")):
    """Representatives and the fold over every entry equal the generic maps."""
    info = table._get_orbit_canonical_info()
    structure = build_orbit_structure(table)
    assert structure is not None
    for engine in engines:
        st = (structure if engine == "native"
              else dataclasses.replace(structure, engine="coset"))
        reps = enumerate_orbit_representatives(st, chunk=4093)
        assert reps.dtype == np.int64
        assert np.array_equal(reps, info["entry_ids"]), engine
        all_ids = np.arange(table.n_cases * table.n_pairs, dtype=np.int64)
        rep, sign = canonicalize_entries(st, all_ids, chunk=5003)
        assert np.array_equal(rep, info["canonical_entry_ids"]), engine
        scales = sign.astype(table.dtype)
        assert np.array_equal(scales, info["canonical_scales"]), engine
        assert np.array_equal(
            np.signbit(np.real(scales)),
            np.signbit(np.real(info["canonical_scales"]))), engine
        # every representative folds to itself with sign +1
        rep_r, sign_r = canonicalize_entries(st, reps)
        assert np.array_equal(rep_r, reps)
        assert np.all(sign_r == 1)
    return structure


def _merged_scalar_enumeration(table, metadata):
    """The Python loop the vectorized scalar enumeration replaced, verbatim."""
    pair_count = int(table.quad_order) * int(table.quad_order)
    folded_pair_count = (pair_count + 1) // 2
    canonical_case_ids = np.asarray(metadata["canonical_case_ids"], dtype=np.int32)
    case_axis_sign = np.asarray(metadata["case_axis_sign"], dtype=np.int8)
    case_axis_group = np.asarray(metadata["case_axis_group"], dtype=np.uint8)
    case_value_offsets = np.asarray(metadata["case_value_offsets_i64"],
                                    dtype=np.int64)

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
        for combo_by_group in itertools.product(
                *(opts for _, opts in group_options)):
            source_axes = [0] * int(table.dim)
            target_axes = [0] * int(table.dim)
            for (axes, _), values in zip(group_options, combo_by_group, strict=True):
                for axis, pair_code in zip(axes, values, strict=True):
                    source_axes[axis] = int(pair_code) // int(table.quad_order)
                    target_axes[axis] = int(pair_code) % int(table.quad_order)

            source_mode_id = orbits._encode_mode_axes(source_axes, table.quad_order)
            target_point_id = orbits._encode_mode_axes(target_axes, table.quad_order)
            entry_ids[out] = (
                int(case_id) * int(table.n_pairs)
                + source_mode_id * int(table.n_q_points)
                + target_point_id
            )
            out += 1

    return entry_ids

# }}}


# {{{ representatives and fold against the generic canonicalization


@pytest.mark.parametrize(("dim", "q", "kind"),
                         _cases(((2, range(1, 7)), (3, (2,)))))
def test_representatives_and_fold_match_the_generic_maps(dim, q, kind):
    _assert_matches_generic(_table(dim, q, kind))


@FULL
@pytest.mark.parametrize(("dim", "q", "kind"),
                         _cases(((2, range(7, 9)), (3, (1, 3, 4, 5, 6)))))
def test_representatives_and_fold_match_the_generic_maps_to_order_six(dim, q, kind):
    # with orders 1 to 6 of the default tier in 2D and 2 in 3D, every kind
    # is checked exhaustively at orders 1 to 6 in both dimensions
    table = _table(dim, q, kind)
    _assert_matches_generic(table, engines=("native",) if q > 5 else
                            ("native", "coset"))
    from volumential.tables import table as table_module

    table_module._ORBIT_CANONICAL_CACHE.pop(table._orbit_cache_key(), None)


@pytest.mark.parametrize(("dim", "kind", "engine"), [
    (2, "scalar", "product"),
    (2, "target-dx", "product"),
    (2, "directional-diagonal", "coset"),
    (2, "directional-axis-negative", "product"),
    (3, "target-dz", "product"),
    (3, "tensor-stress-001", "product"),
    (3, "directional-two-axes", "coset"),
    (3, "directional-unequal", "coset"),
])
def test_each_group_gets_the_engine_its_structure_allows(dim, kind, engine):
    structure = build_orbit_structure(_table(dim, 2, kind))
    assert structure is not None
    assert structure.engine == engine


def test_the_fold_is_independent_of_the_chunk_and_of_the_order_of_ids():
    table = _table(3, 3, "target-dy")
    structure = build_orbit_structure(table)
    assert structure is not None
    rng = np.random.default_rng(3)
    ids = rng.integers(0, table.n_cases * table.n_pairs, 20000)
    whole = canonicalize_entries(structure, ids, chunk=1 << 30)
    for chunk in (7, 4096):
        part = canonicalize_entries(structure, ids, chunk=chunk)
        assert np.array_equal(part[0], whole[0])
        assert np.array_equal(part[1], whole[1])
    rep, sign = canonicalize_entries(structure, ids.reshape(100, 200))
    assert rep.shape == (100, 200) and sign.shape == (100, 200)
    assert np.array_equal(rep.ravel(), whole[0])


@pytest.mark.parametrize(("dim", "q"), [(2, 1), (2, 4), (3, 1), (3, 3)])
@pytest.mark.parametrize("kind", ["scalar", "target-dx", "tensor-00",
                                  "directional-axis-negative"])
def test_compact_ranks_number_the_representatives(dim, q, kind):
    structure = build_orbit_structure(_table(dim, q, kind))
    assert structure is not None and structure.engine == "product"
    reps = enumerate_orbit_representatives(structure)
    ranks = orbit_compact_ranks(structure, reps)
    assert np.array_equal(np.sort(ranks), np.arange(reps.size))


def test_compact_ranks_refuse_the_coset_engine():
    structure = build_orbit_structure(_table(3, 2, "directional-two-axes"))
    assert structure is not None and structure.engine == "coset"
    with pytest.raises(ValueError, match="product engine"):
        orbit_compact_ranks(structure, np.zeros(1, dtype=np.int64))

# }}}


# {{{ the scalar enumeration


@pytest.mark.parametrize(("dim", "q"), [(2, q) for q in range(1, 9)]
                         + [(3, q) for q in range(1, 5)])
def test_scalar_enumeration_equals_the_loop_it_replaces(dim, q):
    table = _table(dim, q, "scalar")
    metadata = orbits.build_arithmetic_case_metadata(table)
    assert metadata is not None
    got = orbits.enumerate_scalar_arithmetic_representatives(table, metadata)
    want = _merged_scalar_enumeration(table, metadata)
    assert got.dtype == np.int64
    assert np.array_equal(got, want)


@FULL
@pytest.mark.parametrize("q", [5, 6, 7, 8])
def test_scalar_enumeration_equals_the_loop_it_replaces_in_3d(q):
    table = _table(3, q, "scalar")
    metadata = orbits.build_arithmetic_case_metadata(table)
    assert metadata is not None
    got = orbits.enumerate_scalar_arithmetic_representatives(table, metadata)
    assert np.array_equal(got, _merged_scalar_enumeration(table, metadata))

# }}}


# {{{ consumers of the maps


def _generic_read(table, entry_ids):
    info = table._get_orbit_canonical_info()
    canonical = np.asarray(info["canonical_entry_ids"])[entry_ids]
    scales = np.asarray(info["canonical_scales"])[entry_ids]
    return scales * table.get_entry_data_for_full_indices(canonical)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize(("dim", "q", "kind"), [
    (2, 3, "target-dy"), (2, 3, "tensor-01"), (2, 3, "directional-unequal"),
    (3, 2, "target-dx"), (3, 2, "tensor-stress-012"),
    (3, 2, "directional-two-axes"),
])
def test_entry_reads_and_reconstruction_equal_the_generic_maps(dim, q, kind, dtype):
    table = _table(dim, q, kind, dtype=dtype)
    info = table._get_orbit_canonical_info()
    rng = np.random.default_rng(11)
    ids = np.asarray(info["entry_ids"], dtype=np.int64)
    values = rng.standard_normal(ids.size)
    if np.issubdtype(np.dtype(dtype), np.complexfloating):
        values = values + 1j * rng.standard_normal(ids.size)
    values[::7] = 0.0
    table.set_reduced_table_data(ids, values)

    full = table.reconstruct_full_table_from_symmetry()
    n_full = table.n_cases * table.n_pairs
    want = _generic_read(table, np.arange(n_full))
    assert full.dtype == want.dtype
    assert full.tobytes() == want.tobytes()

    stored = table.get_entry_data_for_full_indices(ids)
    assert table.reconstruct_full_table_from_symmetry(stored).tobytes() == \
        want.tobytes()

    for e in rng.integers(0, n_full, 200).tolist():
        got = table.get_entry_data(int(e))
        assert np.asarray(got).tobytes() == np.asarray(want[e]).tobytes()
        case, pair = divmod(int(e), table.n_pairs)
        smode, tpt = divmod(pair, table.n_q_points)
        assert table.get_entry_index(smode, tpt, case) == int(
            info["canonical_entry_ids"][e])


def test_unfold_by_chunks_into_a_given_buffer():
    table = _table(3, 2, "target-dz")
    structure = build_orbit_structure(table)
    assert structure is not None
    reps = enumerate_orbit_representatives(structure)
    values = np.arange(1.0, reps.size + 1.0)
    whole = unfold_reduced_entries(structure, reps, values)
    out = np.empty_like(whole)
    unfold_reduced_entries(structure, reps, values, out=out, chunk=999)
    assert out.tobytes() == whole.tobytes()
    some = np.array([5, 0, 8000, 3], dtype=np.int64)
    assert unfold_reduced_entries(structure, reps, values, some).tobytes() == \
        whole[some].tobytes()
    with pytest.raises(RuntimeError, match="not present"):
        unfold_reduced_entries(structure, reps[1:], values[1:])


@pytest.mark.parametrize(("dim", "q", "kind"), [
    (3, 2, "target-dx"), (2, 3, "tensor-01"), (3, 2, "scalar"),
    (3, 2, "directional-two-axes"),
])
def test_invariant_entry_ids_equal_the_generic_ids(dim, q, kind):
    table = _table(dim, q, kind)
    generic = np.asarray(table._get_orbit_canonical_info()["entry_ids"])
    ids = table._get_invariant_entry_ids()
    assert np.array_equal(np.sort(ids), generic)
    info = table._get_invariant_entry_info()
    assert np.array_equal(info["entry_ids"], ids)
    n_pairs, n_q = table.n_pairs, table.n_q_points
    assert np.array_equal(info["case_indices"], ids // n_pairs)
    assert np.array_equal(info["source_mode_indices"], (ids % n_pairs) // n_q)
    assert np.array_equal(info["target_point_indices"], ids % n_q)
    assert np.array_equal(info["mode_axes"],
                          table._get_all_mode_axes()[(ids % n_pairs) // n_q])

# }}}


# {{{ groups the closed forms must refuse


def _corrupted_maps(table, how):
    rmaps = dict(table._get_orbit_reconstruction_maps())
    signs = np.array(rmaps["transform_signs"], copy=True)
    if how == "character":
        signs[1] = -signs[1]
        rmaps["transform_signs"] = signs
    elif how == "drop":
        keep = np.arange(len(signs)) != 1
        rmaps["transform_signs"] = signs[keep]
        rmaps["transform_qpoint_map"] = rmaps["transform_qpoint_map"][keep]
        rmaps["transform_case_map"] = rmaps["transform_case_map"][keep]
        rmaps["transform_signatures"] = tuple(
            s for k, s in zip(keep, rmaps["transform_signatures"], strict=True) if k)
    elif how == "mode-map":
        qmap = np.array(rmaps["transform_qpoint_map"], copy=True)
        qmap[1] = qmap[0]
        rmaps["transform_qpoint_map"] = qmap
    return rmaps


def test_a_character_that_is_not_a_homomorphism_is_left_to_the_generic_maps(
        monkeypatch):
    table = _table(3, 2, "target-dx")
    rmaps = _corrupted_maps(table, "character")
    monkeypatch.setattr(table, "_get_orbit_reconstruction_maps", lambda: rmaps)
    assert build_orbit_structure(table) is None


def test_a_direction_near_the_symmetry_tolerance_is_left_to_the_generic_maps():
    # the symmetry test compares directions with an absolute tolerance, so a
    # direction this short admits transforms whose signs do not compose
    from sumpy.kernel import DirectionalSourceDerivative, LaplaceKernel

    table = NearFieldInteractionTable(
        quad_order=2, dim=2,
        sumpy_kernel=DirectionalSourceDerivative(LaplaceKernel(2), "d"),
        derive_kernel_func=False, progress_bar=False,
        symmetry_source_direction=np.array([6e-9, 4e-9]))
    assert build_orbit_structure(table) is None
    generic = table._get_orbit_canonical_info()
    assert np.array_equal(table._get_invariant_entry_ids(), generic["entry_ids"])
    assert table._get_invariant_entry_info() is generic


def test_maps_that_disagree_with_their_signatures_raise(monkeypatch):
    table = _table(3, 2, "target-dx")
    rmaps = _corrupted_maps(table, "mode-map")
    monkeypatch.setattr(table, "_get_orbit_reconstruction_maps", lambda: rmaps)
    with pytest.raises(RuntimeError):
        build_orbit_structure(table)


def test_a_set_that_is_not_closed_is_left_to_the_generic_maps(monkeypatch):
    table = _table(3, 2, "target-dx")
    rmaps = _corrupted_maps(table, "drop")
    monkeypatch.setattr(table, "_get_orbit_reconstruction_maps", lambda: rmaps)
    assert build_orbit_structure(table) is None


def test_a_nearly_symmetric_direction_is_left_to_the_generic_maps():
    from sumpy.kernel import DirectionalSourceDerivative, LaplaceKernel

    table = NearFieldInteractionTable(
        quad_order=1, dim=3,
        sumpy_kernel=DirectionalSourceDerivative(LaplaceKernel(3), "d"),
        derive_kernel_func=False, progress_bar=False,
        symmetry_source_direction=np.array([1.0, 1.000008, 1.000016]))
    assert build_orbit_structure(table) is None
    assert table._get_orbit_structure() is None
    generic = table._get_orbit_canonical_info()
    assert np.array_equal(table._get_invariant_entry_ids(), generic["entry_ids"])
    assert table._get_invariant_entry_info() is generic


def test_one_dimensional_tables_have_no_orbit_structure():
    table = NearFieldInteractionTable(quad_order=3, dim=1, progress_bar=False)
    assert build_orbit_structure(table) is None

# }}}


# {{{ identity builds form no whole-table map


def _forbid_generic_maps(monkeypatch):
    def refuse(self):
        raise AssertionError("the generic whole-table maps were built")

    monkeypatch.setattr(NearFieldInteractionTable, "_get_orbit_canonical_info",
                        refuse)


@pytest.mark.parametrize(("dim", "kernel_type", "q"), [
    (3, "Laplace-Dx", 3), (3, "Laplace-Dz", 2), (2, "Laplace-Dy", 4),
    (3, "Laplace", 3), (2, "Biharmonic", 3),
])
def test_identity_builds_form_no_whole_table_map(monkeypatch, dim, kernel_type, q):
    from volumential.tables.identity import (
        build_identity_table,
        identity_cardinal_rows,
    )

    _forbid_generic_maps(monkeypatch)
    table, cert = build_identity_table(dim, kernel_type, q, source_box_level=1)
    ids, values = table.get_reduced_table_data()
    assert np.all(ids[:-1] < ids[1:])
    assert cert.n_representatives == ids.size
    monkeypatch.undo()
    assert np.array_equal(ids, table._get_orbit_canonical_info()["entry_ids"])

    # each stored entry is its row's value at its mode
    n_q = table.n_q_points
    case, pair = np.divmod(ids, table.n_pairs)
    mode, target = np.divmod(pair, n_q)
    targets = table._get_case_target_points()[:, case, target].T
    rows = identity_cardinal_rows(targets, q, kernel_type=kernel_type,
                                  source_box_extent=table.source_box_extent)
    want = rows[np.arange(ids.size), mode]
    if dim == 2 and kernel_type == "Biharmonic":
        assert np.allclose(values, want, rtol=1e-13, atol=1e-15)
    else:
        assert np.max(np.abs(values - want)) <= 1e-13 * np.max(np.abs(want))

# }}}


# {{{ whole 3D gradient tables at high order


def _gradient_references(q):
    paths = [REFERENCE_DIR / "identity_laplace3d_gradient_references.csv",
             REFERENCE_DIR / "identity_laplace3d_gradient_references_extended.csv"]
    refs = []
    for path in paths:
        with open(path) as fh:
            lines = [ln for ln in fh if not ln.startswith("#")]
        for rec in csv.DictReader(lines):
            if int(rec["q_order"]) == q and int(rec["entry_id"]) >= 0:
                refs.append(rec)
    return refs


@FULL
@pytest.mark.parametrize("q", [12, 13, 14])
@pytest.mark.parametrize("kernel_type", GRADIENTS)
def test_whole_gradient_tables_at_high_order_match_references(q, kernel_type):
    from volumential.tables.identity import (
        AxisAlignedBox,
        IdentityBuildConfig,
        InverseDistanceChannel,
        build_identity_table,
    )
    from volumential.tables.identity.routes import make_route_setup

    refs = _gradient_references(q)
    assert refs
    table, cert = build_identity_table(3, kernel_type, q)
    structure = table._get_orbit_structure()
    assert structure is not None and structure.engine == "product"
    entry_ids = np.array([int(r["entry_id"]) for r in refs], dtype=np.int64)
    rep, sign = canonicalize_entries(structure, entry_ids)
    got = sign * table.get_entry_data_for_full_indices(rep)
    want = np.array([float(r[COLUMNS[kernel_type]]) for r in refs])
    axis = GRADIENTS.index(kernel_type)
    scale = make_route_setup(
        q, InverseDistanceChannel(target_derivative=axis), AxisAlignedBox(1.0),
        IdentityBuildConfig()).table_scale
    assert np.max(np.abs(got - want)) < 5e-12 * scale
    assert sum(cert.rows_by_route.values()) == cert.n_rows

# }}}


# {{{ the device fold and unfold


def _assert_device_matches_host(queue, dim, q, kind):
    """Device fold, ranks and unfold equal the host copies, both engines."""
    from volumential.tables.orbit_kernels import fold_on_queue, unfold_on_queue

    structure = build_orbit_structure(_table(dim, q, kind))
    assert structure is not None
    rng = np.random.default_rng(dim * 100 + q)
    for st in (structure, dataclasses.replace(structure, engine="coset")):
        n_cases, n_pairs = st.n_cases, st.n_pairs
        rep, sign = canonicalize_entries(
            st, np.arange(n_cases * n_pairs, dtype=np.int64))
        rep = rep.reshape(n_cases, n_pairs)
        sign = sign.reshape(n_cases, n_pairs)
        cases = np.arange(n_cases)[::-1].copy()
        window = max(1, n_pairs // 3)
        for start in range(0, n_pairs, window):
            width = min(window, n_pairs - start)
            rep_d, sign_d, rank_d = fold_on_queue(
                queue, st, cases, start, width)
            want = rep[cases, start:start + width]
            assert np.array_equal(rep_d.get(), want)
            assert np.array_equal(sign_d.get(), sign[cases, start:start + width])
            if st.engine == "product":
                assert rank_d is not None
                assert np.array_equal(
                    rank_d.get().ravel(), orbit_compact_ranks(st, want.ravel()))
            else:
                assert rank_d is None

        reps = enumerate_orbit_representatives(st)
        for dtype in (np.float64, np.float32):
            values = rng.standard_normal(reps.size).astype(dtype)
            values[::5] = 0.0
            values[1::7] = -0.0
            host = unfold_reduced_entries(st, reps, values)
            device = unfold_on_queue(queue, st, reps, values, block_entries=997)
            assert device.tobytes() == host.tobytes()


@pytest.mark.parametrize(("dim", "q", "kind"), [
    (2, 3, "target-dx-source-dy"), (3, 2, "tensor-stress-012"),
])
def test_device_fold_and_unfold_equal_the_host_copies(fp64_queue, dim, q, kind):
    _assert_device_matches_host(fp64_queue, dim, q, kind)


@FULL
@pytest.mark.parametrize(("dim", "q", "kind"), [
    *[(2, q, kind) for q in (1, 2, 3) for kind in KINDS_2D],
    *[(3, q, kind) for q in (1, 2, 3) for kind in KINDS_3D],
])
def test_device_fold_and_unfold_equal_the_host_copies_for_every_kind(
        fp64_queue, dim, q, kind):
    _assert_device_matches_host(fp64_queue, dim, q, kind)


def _first_non_representative(structure, reps):
    """The smallest full-table id that is not its own representative."""
    ids = np.arange(structure.n_cases * structure.n_pairs, dtype=np.int64)
    rep, _ = canonicalize_entries(structure, ids)
    return int(ids[rep != ids][0])


@pytest.mark.parametrize(("dim", "q", "kind"), [
    (2, 3, "target-dx"), (3, 2, "target-dx"), (2, 3, "scalar"),
])
def test_device_unfold_takes_the_representatives_and_nothing_else(
        fp64_queue, dim, q, kind):
    from volumential.tables.orbit_kernels import unfold_on_queue

    structure = build_orbit_structure(_table(dim, q, kind))
    assert structure is not None
    for st in (structure, dataclasses.replace(structure, engine="coset")):
        reps = enumerate_orbit_representatives(st)
        other = _first_non_representative(st, reps)
        swapped_first = np.sort(np.concatenate([[other], reps[1:]]))
        swapped_last = np.sort(np.concatenate([reps[:-1], [other]]))
        missing = reps[:-1].copy()
        for stored in (swapped_first, swapped_last, missing):
            values = np.ones(stored.size)
            with pytest.raises(RuntimeError, match="representatives"):
                unfold_reduced_entries(st, stored, values)
            with pytest.raises(RuntimeError, match="representatives"):
                unfold_on_queue(fp64_queue, st, stored, values,
                                block_entries=997)

        # the host copy ignores stored ids that no entry reads; the device
        # gather is typed by the representatives' count and refuses them
        superset = np.sort(np.concatenate([reps, [other]]))
        values = np.ones(superset.size)
        unfold_reduced_entries(st, superset, values)
        with pytest.raises(RuntimeError, match="representatives"):
            unfold_on_queue(fp64_queue, st, superset, values,
                            block_entries=997)
        repeated = np.sort(np.concatenate([reps, reps[:1]]))
        with pytest.raises(ValueError, match="ascending"):
            unfold_on_queue(fp64_queue, st, repeated,
                            np.ones(repeated.size), block_entries=997)


def test_device_unfold_refuses_complex_values(fp64_queue):
    from volumential.tables.orbit_kernels import unfold_on_queue

    structure = build_orbit_structure(_table(2, 2, "target-dx"))
    assert structure is not None
    reps = enumerate_orbit_representatives(structure)
    with pytest.raises(TypeError, match="real values"):
        unfold_on_queue(fp64_queue, structure, reps,
                        np.ones(reps.size, dtype=np.complex128))
    with pytest.raises(ValueError, match="window"):
        from volumential.tables.orbit_kernels import fold_on_queue

        fold_on_queue(fp64_queue, structure, [0], structure.n_pairs - 1, 2)

# }}}

# vim: fdm=marker
