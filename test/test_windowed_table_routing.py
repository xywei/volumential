# SPDX-License-Identifier: MIT
"""Helmholtz and Yukawa potential tables under the table manager's automatic builder.

* which requests go to the windowed assembly, one row per accepted request and
  per disqualifier, and the warning where a limit sends one to Duffy quadrature;
* the cache: one record per parameter value, never served for another value;
  Duffy records replaced once; read-only caches; explicit Duffy builds;
  registered tables;
* accuracy: against Duffy quadrature at orders 1 and 2 (the damped route for a
  complex wavenumber included) and against the entries of
  ``reference_data/windowed_references.csv``, up to order 8 in the full tier;
* the volume potential source at a complex wavenumber and beyond the limits.
"""

import csv
import functools
import hashlib
import logging
import pathlib
import warnings

import numpy as np
import pytest

import pyopencl as cl
from sumpy.kernel import (
    AxisSourceDerivative,
    AxisTargetDerivative,
    DirectionalSourceDerivative,
    HelmholtzKernel,
    LaplaceKernel,
    YukawaKernel,
)

from volumential.kernels.free_space import (
    maxwell_curl,
    maxwell_vector_potential,
    maxwell_wave_number,
    radial_basis,
)
from volumential.tables.cache import NearFieldInteractionTableManager, TableRequest
from volumential.tables.table import (
    EXTERNAL_TABLE_BUILD_METHOD,
    DuffyBuildConfig,
    _extract_table_kernel_provenance,
)
from volumential.tables.windowed_rke import (
    RKEWindowCoverageError,
    WindowedTable,
    assemble_windowed_parameterized_table,
    build_windowed_table,
    find_windowed_table,
)


FULL = pytest.mark.full_accuracy
REFERENCE_CSV = (
    pathlib.Path(__file__).parent / "reference_data" / "windowed_references.csv"
)
COMPLEX = {"dtype": np.complex128}


def _helmholtz(dim, k, name="k", **options):
    return {
        "sumpy_knl": HelmholtzKernel(dim, name, allow_evanescent=True),
        name: k,
        **options,
    }


def _fast_cfg():
    return DuffyBuildConfig(regular_quad_order=6, radial_quad_order=21)


def _manager(path, **options):
    return NearFieldInteractionTableManager(
        str(path), **{"root_extent": 1.0, "progress_bar": False, **options}
    )


def _records(mgr):
    """``{kernel_type: build_method}`` of the stored records."""
    return dict(
        mgr.datafile.execute(
            "SELECT kernel_type, build_method FROM nearfield_cache"
        ).fetchall()
    )


def _is_windowed(table):
    return getattr(table, "provenance_method", None) == "windowed_rke"


def _values(table):
    return table.get_reduced_table_data()[1]


# {{{ routing


_MAXWELL = {
    "sumpy_knl": maxwell_vector_potential(1, 1, wave_number=2.0 + 0.5j),
    **COMPLEX,
}


@pytest.mark.parametrize(
    (
        "cache_name",
        "dim",
        "kernel_type",
        "q_order",
        "request_kwargs",
        "manager_kwargs",
    ),
    [
        pytest.param(*row[1:], id=row[0])
        for row in [
            ("yukawa-2d", "Yukawa[lam=2.0]", 2, "Yukawa", 3, {"lam": 2.0}, {}),
            ("yukawa-3d", "Yukawa[lam=2.0]", 3, "Yukawa", 3, {"lam": 2}, {}),
            (
                "kernel-arguments",
                "Yukawa[lam=0.1]",
                2,
                "Yukawa",
                3,
                {"kernel_extra_kwargs": {"lam": np.float64(0.1), "other": None}},
                {},
            ),
            (
                "same-value-twice",
                "Yukawa[lam=0.5]",
                2,
                "Yukawa",
                3,
                {"lam": 0.5, "kernel_extra_kwargs": {"lam": np.array([0.5])}},
                {},
            ),
            (
                "yukawa-kernel",
                "Yukawa[lam=2.0]",
                2,
                "mine",
                3,
                {"sumpy_knl": YukawaKernel(2), "lam": 2.0},
                {},
            ),
            (
                "yukawa-other-argument-name",
                "Yukawa[lam=2.0]",
                2,
                "Yukawa",
                3,
                {"sumpy_knl": YukawaKernel(2, "mu"), "mu": 2.0},
                {},
            ),
            (
                "real-lam-as-complex",
                "Yukawa[lam=2.0]",
                2,
                "Yukawa",
                3,
                {"lam": 2.0 + 0.0j},
                {},
            ),
            (
                "helmholtz-2d",
                "Helmholtz[k=2.0]",
                2,
                "h",
                3,
                _helmholtz(2, 2.0, **COMPLEX),
                {},
            ),
            (
                "helmholtz-3d",
                "Helmholtz[k=2.0]",
                3,
                "h",
                3,
                _helmholtz(3, 2.0, **COMPLEX),
                {},
            ),
            (
                "helmholtz-other-argument-name",
                "Helmholtz[k=2.0]",
                2,
                "h",
                3,
                _helmholtz(2, 2.0, "kappa", **COMPLEX),
                {},
            ),
            (
                "complex-k",
                "Helmholtz[k=(2+0.5j)]",
                3,
                "h",
                3,
                _helmholtz(3, 2.0 + 0.5j, **COMPLEX),
                {},
            ),
            (
                "imaginary-k",
                "Helmholtz[k=2j]",
                2,
                "h",
                3,
                _helmholtz(2, 2.0j, **COMPLEX),
                {},
            ),
            ("maxwell-diagonal", "Helmholtz[k=(2+0.5j)]", 3, "m", 3, _MAXWELL, {}),
            ("order-limit", "Yukawa[lam=2.0]", 2, "Yukawa", 8, {"lam": 2.0}, {}),
            ("window-limit", "Yukawa[lam=16.0]", 2, "Yukawa", 3, {"lam": 16.0}, {}),
            (
                "window-limit-complex",
                "Helmholtz[k=(9.6+12.8j)]",
                2,
                "h",
                3,
                _helmholtz(2, 9.6 + 12.8j, **COMPLEX),
                {},
            ),
            (
                "float32",
                "Yukawa[lam=2.0]",
                2,
                "Yukawa",
                3,
                {"lam": 2.0, "dtype": np.float32},
                {},
            ),
            (
                "complex-yukawa",
                "Yukawa[lam=2.0]",
                2,
                "Yukawa",
                3,
                {"lam": 2.0},
                COMPLEX,
            ),
            (
                "complex64",
                "Helmholtz[k=2.0]",
                2,
                "h",
                3,
                _helmholtz(2, 2.0, dtype=np.complex64),
                {},
            ),
            (
                "options-given-as-none",
                "Yukawa[lam=2.0]",
                2,
                "Yukawa",
                3,
                {
                    "lam": 2.0,
                    "build_config": None,
                    "sumpy_knl": None,
                    "kernel_extra_kwargs": None,
                },
                {},
            ),
            (
                "benign-table-options",
                "Yukawa[lam=2.0]",
                2,
                "Yukawa",
                3,
                {"lam": 2.0},
                {"use_symmetry": True, "verbose": False},
            ),
            # one disqualifier each
            (
                "build-config",
                None,
                2,
                "Yukawa",
                3,
                {"lam": 2.0, "build_config": _fast_cfg()},
                {},
            ),
            ("no-parameter", None, 2, "Yukawa", 3, {}, {}),
            (
                "two-values",
                None,
                2,
                "Yukawa",
                3,
                {"lam": 2.0, "kernel_extra_kwargs": {"lam": 3.0}},
                {},
            ),
            ("not-a-number", None, 2, "Yukawa", 3, {"lam": "2.0"}, {}),
            (
                "other-kernel-argument",
                None,
                2,
                "Yukawa",
                3,
                {"lam": 2.0, "kernel_extra_kwargs": {"k": 1.0}},
                {},
            ),
            (
                "other-request-option",
                None,
                2,
                "Yukawa",
                3,
                {"lam": 2.0, "mp_dps": 30},
                {},
            ),
            (
                "symmetry-direction",
                None,
                2,
                "Yukawa",
                3,
                {"lam": 2.0, "symmetry_source_direction": [1.0, 0.0]},
                {},
            ),
            (
                "no-symmetry-reduction",
                None,
                2,
                "Yukawa",
                3,
                {"lam": 2.0},
                {"use_symmetry": False},
            ),
            ("float16", None, 2, "Yukawa", 3, {"lam": 2.0, "dtype": np.float16}, {}),
            ("real-table-of-helmholtz", None, 2, "h", 3, _helmholtz(2, 2.0), {}),
            (
                "name-of-another-kernel",
                None,
                2,
                "Laplace",
                3,
                {"sumpy_knl": YukawaKernel(2), "lam": 2.0},
                {},
            ),
            (
                "yukawa-name-of-helmholtz",
                None,
                2,
                "Yukawa",
                3,
                _helmholtz(2, 2.0, **COMPLEX),
                {},
            ),
            (
                "other-dimension",
                None,
                3,
                "Yukawa",
                3,
                {"sumpy_knl": YukawaKernel(2), "lam": 2.0},
                {},
            ),
            (
                "yukawa-derivative",
                "Yukawa-Dx[lam=2.0]",
                2,
                "Yukawa-Dx",
                3,
                {"lam": 2.0},
                {},
            ),
            (
                "yukawa-source-derivative",
                "Yukawa-SrcDy[lam=2.0]",
                2,
                "Yukawa-SrcDy",
                3,
                {"lam": 2.0},
                {},
            ),
            (
                "helmholtz-derivative",
                "Helmholtz-Dx[k=2.0]",
                2,
                "h",
                3,
                {
                    "sumpy_knl": AxisTargetDerivative(0, HelmholtzKernel(2)),
                    "k": 2.0,
                    **COMPLEX,
                },
                {},
            ),
            (
                "helmholtz-source-derivative-3d",
                "Helmholtz-SrcDz[k=(2+0.5j)]",
                3,
                "h",
                3,
                {
                    "sumpy_knl": AxisSourceDerivative(
                        2, HelmholtzKernel(3, allow_evanescent=True)
                    ),
                    "k": 2.0 + 0.5j,
                    **COMPLEX,
                },
                {},
            ),
            (
                "yukawa-second-derivative",
                None,
                2,
                "y2",
                3,
                {
                    "sumpy_knl": AxisTargetDerivative(
                        0, AxisTargetDerivative(1, YukawaKernel(2))
                    ),
                    "lam": 2.0,
                },
                {},
            ),
            (
                "helmholtz-mixed-derivative",
                None,
                2,
                "hm",
                3,
                {
                    "sumpy_knl": AxisTargetDerivative(
                        0, AxisSourceDerivative(1, HelmholtzKernel(2))
                    ),
                    "k": 2.0,
                    **COMPLEX,
                },
                {},
            ),
            (
                "yukawa-directional-source-derivative",
                None,
                2,
                "yd",
                3,
                {
                    "sumpy_knl": DirectionalSourceDerivative(YukawaKernel(2), "d"),
                    "lam": 2.0,
                },
                {},
            ),
            (
                "maxwell-off-diagonal",
                None,
                3,
                "m",
                3,
                {
                    "sumpy_knl": maxwell_vector_potential(0, 1, wave_number=2.0),
                    **COMPLEX,
                },
                {},
            ),
            (
                "maxwell-curl",
                None,
                3,
                "m",
                3,
                {"sumpy_knl": maxwell_curl(0, 1, wave_number=2.0), **COMPLEX},
                {},
            ),
            (
                "other-kernel",
                None,
                2,
                "g",
                3,
                {"sumpy_knl": radial_basis(2, "gaussian")},
                {},
            ),
        ]
    ],
)
def test_automatic_builder_routing_matrix(
    tmp_path, cache_name, dim, kernel_type, q_order, request_kwargs, manager_kwargs
):
    with _manager(tmp_path / "cache.sqlite", **manager_kwargs) as mgr:
        req = TableRequest.from_args(dim, kernel_type, q_order)
        windowed, reason = mgr._windowed_request(req, "auto", request_kwargs)
        assert (
            None if windowed is None else windowed.table.cache_name
        ) == cache_name
        # none of these is a matter of limits
        assert reason is None
        assert (mgr._automatic_build_method(req, request_kwargs) == "windowed") is (
            windowed is not None
        )
        # an explicit Duffy request is never rerouted
        assert mgr._windowed_request(req, "duffy", request_kwargs) == (None, None)
        assert mgr._slot_and_options(req, "duffy", request_kwargs)[:2] == (
            req,
            request_kwargs,
        )


_BEYOND_THE_LIMITS = [
    ("order", 9, {"kernel_type": "Yukawa", "lam": 2.0}, "the order 9 is above 8"),
    (
        "window",
        1,
        {"kernel_type": "Yukawa", "lam": 16.1},
        "times the box width is 16.1, above 16",
    ),
    (
        "window-complex",
        1,
        {"kernel_type": "h", **_helmholtz(2, 12.0 + 12.0j, **COMPLEX)},
        "times the box width is 16.9706",
    ),
    ("negative-lam", 1, {"kernel_type": "Yukawa", "lam": -2.0}, "is not positive"),
    ("zero-lam", 1, {"kernel_type": "Yukawa", "lam": 0.0}, "is not positive"),
    ("tiny-lam", 1, {"kernel_type": "Yukawa", "lam": 1e-200}, "too small"),
    ("infinite-lam", 1, {"kernel_type": "Yukawa", "lam": np.inf}, "is not finite"),
    (
        "complex-lam",
        1,
        {"kernel_type": "Yukawa", "lam": 2.0 + 1.0j, **COMPLEX},
        "is not real",
    ),
    (
        "negative-k",
        1,
        {"kernel_type": "h", **_helmholtz(2, -2.0, **COMPLEX)},
        "is not positive",
    ),
    (
        "growing-k",
        1,
        {"kernel_type": "h", **_helmholtz(2, 2.0 - 0.5j, **COMPLEX)},
        "negative imaginary part",
    ),
]


@pytest.mark.parametrize(
    ("q_order", "request_kwargs", "reason"),
    [pytest.param(*row[1:], id=row[0]) for row in _BEYOND_THE_LIMITS],
)
def test_a_request_beyond_a_limit_is_not_windowed_and_says_why(
    tmp_path, q_order, request_kwargs, reason
):
    options = dict(request_kwargs)
    req = TableRequest.from_args(2, options.pop("kernel_type"), q_order)
    with _manager(tmp_path / "cache.sqlite") as mgr:
        windowed, why = mgr._windowed_request(req, "auto", options)
        assert windowed is None
        assert reason in why
        assert mgr._automatic_build_method(req, options) is None
        with pytest.warns(
            RuntimeWarning, match="by Duffy quadrature, not from windowed channels"
        ):
            mgr._warn_of_duffy_fallback(req, "auto", options)


def test_the_window_limit_uses_the_box_width(tmp_path):
    with _manager(tmp_path / "cache.sqlite", root_extent=2.0) as mgr:

        def windowed(level):
            req = TableRequest.from_args(2, "Yukawa", 2, level)
            return mgr._windowed_request(req, "auto", {"lam": 16.0})[0] is not None

        assert [windowed(level) for level in range(3)] == [False, True, True]


def test_a_request_beyond_the_window_is_built_by_duffy_with_a_warning(
    ctx_factory, tmp_path
):
    queue = cl.CommandQueue(ctx_factory())
    with _manager(tmp_path / "cache.sqlite") as mgr:
        with pytest.warns(RuntimeWarning, match="is 20, above 16"):
            table, recomputed = mgr.get_table(2, "Yukawa", 1, queue=queue, lam=20.0)
        assert recomputed and table.build_method == "DuffyRadial"
        assert _records(mgr) == {"Yukawa": "DuffyRadial"}
        with pytest.warns(RuntimeWarning, match="is 21, above 16"):
            mgr.compute_and_update_table(2, "Yukawa", 1, queue=queue, lam=21.0)
        # the warning is for a build; asking for Duffy gives none
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            _, recomputed = mgr.get_table(2, "Yukawa", 1, queue=queue, lam=21.0)
            assert not recomputed
            mgr.get_table(2, "Yukawa", 1, queue=queue, lam=22.0, builder="duffy")
            mgr.get_table(
                2, "Yukawa", 1, queue=queue, lam=23.0, build_config=_fast_cfg()
            )
        # the shared slot of these Duffy tables compares the value exactly too
        with pytest.warns(RuntimeWarning, match="is 23, above 16"):
            _, recomputed = mgr.get_table(
                2, "Yukawa", 1, queue=queue, lam=np.nextafter(23.0, 24.0)
            )
        assert recomputed


@pytest.mark.parametrize(
    ("theta", "expected_window"),
    [(24.0, 32.0), (32.0, 32.0), (64.0, 64.0), (128.0, 128.0)],
)
def test_high_theta_auto_window_routing_in_manager(
    tmp_path, theta, expected_window
):
    """Manager routes theta>16 to matched power-of-two windowed RKE when auto."""
    with _manager(
        tmp_path / f"auto_{int(theta)}.sqlite", window_theta="auto"
    ) as mgr:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            tbl, recomputed = mgr.get_table(2, "Yukawa", 3, lam=theta)
        assert recomputed
        assert tbl.build_method == EXTERNAL_TABLE_BUILD_METHOD
        assert tbl.provenance_method == "windowed_rke"
        assert tbl.provenance_window_theta == expected_window
        # Second fetch hits cache cleanly
        loaded, recomputed2 = mgr.get_table(2, "Yukawa", 3, lam=theta)
        assert not recomputed2
        assert loaded.provenance_window_theta == expected_window
        np.testing.assert_array_equal(
            loaded.get_reduced_table_data()[1], tbl.get_reduced_table_data()[1]
        )

    # Per-request opt-in works on a default manager without affecting default refusal
    with _manager(tmp_path / f"req_{int(theta)}.sqlite") as mgr:
        req = TableRequest.from_args(2, "Yukawa", 3)
        assert mgr._windowed_request(req, "auto", {"lam": theta})[0] is None
        tbl, recomputed = mgr.get_table(
            2, "Yukawa", 3, lam=theta, window_theta="auto"
        )
        assert recomputed
        assert tbl.provenance_method == "windowed_rke"
        assert tbl.provenance_window_theta == expected_window
        # Above 512 still refuses cleanly in 2D, and above 128 in 3D
        win_hi, why_hi = mgr._windowed_request(
            req, "auto", {"lam": 600.0, "window_theta": "auto"}
        )
        assert win_hi is None and "above 512" in why_hi
        req3 = TableRequest.from_args(3, "Yukawa", 3)
        win_3d_hi, why_3d_hi = mgr._windowed_request(
            req3, "auto", {"lam": 200.0, "window_theta": "auto"}
        )
        assert win_3d_hi is None and "above 128" in why_3d_hi


def test_per_request_window_theta_preserves_identity_routing(tmp_path):
    """Per-request window_theta='auto' is benign for identity-routed kernels."""
    with _manager(tmp_path / "laplace_auto_wt.sqlite") as mgr:
        tbl, recomputed = mgr.get_table(2, "Laplace", 3, window_theta="auto")
        assert recomputed
        assert tbl.build_method == EXTERNAL_TABLE_BUILD_METHOD
        assert getattr(tbl, "provenance_method", None) != "windowed_rke"



# }}}


# {{{ the cache


@pytest.mark.parametrize("family", ["Yukawa", "Helmholtz", "damped", "Maxwell"])
def test_a_slot_serves_one_parameter_value_only(tmp_path, family):
    dim = 3 if family == "Maxwell" else 2

    def request(value):
        if family == "Yukawa":
            return ("Yukawa", {"lam": value})
        if family == "Maxwell":
            return (
                "m",
                {
                    "sumpy_knl": maxwell_vector_potential(0, 0, wave_number=value),
                    **COMPLEX,
                },
            )
        return (
            "h",
            _helmholtz(
                dim, value + (0.5j if family == "damped" else 0.0), **COMPLEX
            ),
        )

    # neighbours in float64, and values that agree to float32 precision
    values = [2.0, float(np.nextafter(2.0, 3.0)), 2.0 + 1e-13, 2.0 + 1e-7, 3.0]
    path = tmp_path / "cache.sqlite"
    built = []
    with _manager(path) as mgr:
        for value in values:
            name, options = request(value)
            table, recomputed = mgr.get_table(dim, name, 1, **options)
            assert recomputed and _is_windowed(table)
            assert complex(table.provenance_parameter).real == value
            built.append(_values(table))
        assert len(_records(mgr)) == len(values)
        for value, want in zip(values, built, strict=True):
            name, options = request(value)
            served, recomputed = mgr.get_table(dim, name, 1, **options)
            assert not recomputed
            loaded = mgr.load_saved_table(dim, name, 1, **options)
            (parallel,) = mgr.load_saved_tables_parallel(
                [TableRequest.from_args(dim, name, 1)], **options
            )
            for table in (served, loaded, parallel):
                assert complex(table.provenance_parameter).real == value
                np.testing.assert_array_equal(_values(table), want)
    with _manager(path, read_only=True) as mgr:
        name, options = request(2.5)
        with pytest.raises(RuntimeError, match="cache miss in read-only mode"):
            mgr.get_table(dim, name, 1, **options)
        with pytest.raises(KeyError):
            mgr.load_saved_table(dim, name, 1, **options)


def test_a_record_under_the_wrong_parameter_name_is_refused(tmp_path):
    """The parameter in the record counts, not only the slot's name."""
    with _manager(tmp_path / "cache.sqlite") as mgr:
        mgr.get_table(2, "Yukawa", 1, lam=2.0)
        mgr.get_table(3, "h", 1, **_helmholtz(3, 2.0, **COMPLEX))
        mgr.datafile.execute("PRAGMA foreign_keys = OFF")
        for table in ("nearfield_cache", "nearfield_cache_kwargs"):
            mgr.datafile.execute(
                f"UPDATE {table} SET "
                "kernel_type = replace(kernel_type, '=2.0', '=3.0')"
            )
        mgr.datafile.commit()
        maxwell = {
            "sumpy_knl": maxwell_vector_potential(0, 0, wave_number=3.0),
            **COMPLEX,
        }
        for dim, name, options in (
            (2, "Yukawa", {"lam": 3.0}),
            (3, "h", _helmholtz(3, 3.0, **COMPLEX)),
            (3, "m", maxwell),
        ):
            with pytest.raises(KeyError):
                mgr.load_saved_table(dim, name, 1, **options)
        table, recomputed = mgr.get_table(2, "Yukawa", 1, lam=3.0)
        assert recomputed and table.provenance_parameter == 3.0
        table, recomputed = mgr.get_table(3, "m", 1, **maxwell)
        assert recomputed and table.provenance_parameter == 3.0


def test_a_maxwell_record_serves_its_own_wave_number_only(ctx_factory, tmp_path):
    queue = cl.CommandQueue(ctx_factory())
    path = tmp_path / "cache.sqlite"

    def request(k):
        kernel = maxwell_vector_potential(0, 0, wave_number=k)
        return {"sumpy_knl": kernel, "queue": queue, **COMPLEX}

    with _manager(path) as mgr:
        first, _ = mgr.get_table(3, "m", 1, builder="duffy", **request(2.0))
    with _manager(path, read_only=True) as mgr:
        with pytest.warns(RuntimeWarning, match="built by Duffy quadrature"):
            table, _ = mgr.get_table(3, "m", 1, **request(2.0))
        np.testing.assert_array_equal(_values(table), _values(first))
        for builder in ("auto", "duffy"):
            with pytest.raises((KeyError, RuntimeError)):
                mgr.get_table(3, "m", 1, builder=builder, **request(3.0))
            options = {k: v for k, v in request(3.0).items() if k != "queue"}
            with pytest.raises(KeyError):
                mgr.load_saved_table(3, "m", 1, builder=builder, **options)
    with _manager(path) as mgr:
        other, recomputed = mgr.get_table(
            3, "m", 1, builder="duffy", **request(3.0)
        )
        assert recomputed and np.any(_values(other) != _values(first))
        # a record of an earlier version does not hold the wave number
        mgr.datafile.execute(
            "DELETE FROM nearfield_cache_kwargs WHERE key = 'maxwell_wave_number'"
        )
        mgr.datafile.commit()
        for k in (3.0, 2.0):
            table, recomputed = mgr.get_table(3, "m", 1, **request(k))
            assert recomputed and table.provenance_parameter == k


def test_equivalent_requests_share_one_record(tmp_path):
    k = 2.0 + 0.5j
    maxwell = maxwell_vector_potential(2, 2, wave_number=k)
    requests = [
        ("h", _helmholtz(3, k, **COMPLEX)),
        ("other-name", _helmholtz(3, k, "kappa", **COMPLEX)),
        (
            "h",
            {
                "sumpy_knl": HelmholtzKernel(3),
                "kernel_extra_kwargs": {"k": k},
                **COMPLEX,
            },
        ),
        ("maxwell", {"sumpy_knl": maxwell, **COMPLEX}),
    ]
    for first in range(len(requests)):
        with _manager(tmp_path / f"cache{first}.sqlite") as mgr:
            order = requests[first:] + requests[:first]
            tables = [
                mgr.get_table(3, name, 2, **options) for name, options in order
            ]
            assert [recomputed for _, recomputed in tables] == [
                True,
                False,
                False,
                False,
            ]
            for (_, options), (table, _) in zip(order, tables, strict=True):
                assert table.integral_knl == options["sumpy_knl"]
                np.testing.assert_array_equal(table.data, tables[0][0].data)
            assert _records(mgr) == {
                "Helmholtz[k=(2+0.5j)]": EXTERNAL_TABLE_BUILD_METHOD
            }


@pytest.mark.parametrize("dim", [2, 3])
def test_the_manager_builds_the_windowed_table(tmp_path, dim):
    with _manager(tmp_path / "cache.sqlite", root_extent=2.0) as mgr:
        table, _ = mgr.get_table(dim, "Yukawa", 3, source_box_level=1, lam=3.0)
        assert mgr.last_compute_timings["builder"] == "windowed"
        loaded, recomputed = mgr.get_table(
            dim, "Yukawa", 3, source_box_level=1, lam=3.0
        )
        assert not recomputed
    assembled, cert = assemble_windowed_parameterized_table(
        tmp_path / "other.sqlite",
        dim,
        "Yukawa",
        3,
        3.0,
        source_box_level=1,
        root_extent=2.0,
    )
    direct, provenance = build_windowed_table(
        tmp_path / "direct.sqlite",
        WindowedTable(dim, "Yukawa", 3.0),
        3,
        source_box_level=1,
        root_extent=2.0,
    )
    assert provenance["condition_number"] == cert["condition_number"]
    for got in (table, loaded, direct):
        assert got.build_method == EXTERNAL_TABLE_BUILD_METHOD
        assert got.integral_knl == YukawaKernel(dim)
        assert (got.provenance_method, got.provenance_parameter) == (
            "windowed_rke",
            3.0,
        )
        assert (got.provenance_theta, got.provenance_window_theta) == (3.0, 16.0)
        assert got.source_box_level == 1 and got.source_box_extent == 1.0
        np.testing.assert_array_equal(
            got.get_reduced_entry_ids(), assembled.get_reduced_entry_ids()
        )
        np.testing.assert_array_equal(_values(got), _values(assembled))
    np.testing.assert_array_equal(loaded.mode_normalizers, table.mode_normalizers)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.complex128])
def test_tables_of_other_dtypes_are_casts_of_the_double_precision_table(
    tmp_path, dtype
):
    path = tmp_path / "cache.sqlite"
    requests = [("Yukawa", {"lam": 2.0}, np.float64)]
    if np.dtype(dtype).kind == "c":
        requests.append(("h", _helmholtz(2, 2.0), np.complex128))
    for name, options, value_dtype in requests:
        with _manager(path) as mgr:
            narrow, recomputed = mgr.get_table(2, name, 2, dtype=dtype, **options)
            assert recomputed
            table, recomputed = mgr.get_table(
                2, name, 2, dtype=value_dtype, **options
            )
            assert not recomputed and _values(table).dtype == value_dtype
        want = _values(table).astype(dtype)
        assert _values(narrow).dtype == np.dtype(dtype)
        np.testing.assert_array_equal(_values(narrow), want)
        for read_only in (False, True):
            with _manager(path, dtype=dtype, read_only=read_only) as mgr:
                loaded, recomputed = mgr.get_table(2, name, 2, **options)
                assert not recomputed and _values(loaded).dtype == np.dtype(dtype)
                np.testing.assert_array_equal(_values(loaded), want)


def test_a_duffy_record_is_replaced_once_and_kept_for_duffy_requests(
    ctx_factory, tmp_path, caplog
):
    queue = cl.CommandQueue(ctx_factory())
    path = tmp_path / "cache.sqlite"
    with _manager(path) as mgr:
        # the record an explicit Duffy build, or an older cache, leaves
        duffy, _ = mgr.get_table(
            2, "Yukawa", 1, queue=queue, lam=2.0, build_config=_fast_cfg()
        )
        assert _records(mgr) == {"Yukawa": "DuffyRadial"}

    with _manager(path, read_only=True) as mgr:
        with pytest.warns(RuntimeWarning, match="built by Duffy quadrature"):
            table, recomputed = mgr.get_table(2, "Yukawa", 1, lam=2.0)
        assert not recomputed and table.build_method == "DuffyRadial"
        # a Duffy record of another value is not served
        with pytest.raises(RuntimeError, match="read-only mode"):
            mgr.get_table(2, "Yukawa", 1, lam=3.0)

    with _manager(path) as mgr:
        # load_saved_table never rebuilds
        assert (
            mgr.load_saved_table(2, "Yukawa", 1, lam=2.0).build_method
            == "DuffyRadial"
        )

        def replacements():
            return [
                r
                for r in caplog.records
                if "Replacing the cached table" in r.message
            ]

        with caplog.at_level(
            logging.WARNING, logger="NearFieldInteractionTableManager"
        ):
            mgr.get_table(2, "Yukawa", 1, lam=3.0)
            assert not replacements()
            for recomputes in (True, False):
                table, recomputed = mgr.get_table(2, "Yukawa", 1, lam=2.0)
                assert recomputed is recomputes and _is_windowed(table)
                assert len(replacements()) == 1
        assert "lam=2.0" in replacements()[0].message

        # an explicit Duffy request keeps its record, and replaces no other
        want = {
            "Yukawa": "DuffyRadial",
            "Yukawa[lam=2.0]": EXTERNAL_TABLE_BUILD_METHOD,
            "Yukawa[lam=3.0]": EXTERNAL_TABLE_BUILD_METHOD,
        }
        assert _records(mgr) == want
        again, recomputed = mgr.get_table(
            2, "Yukawa", 1, queue=queue, lam=2.0, builder="duffy"
        )
        assert not recomputed
        np.testing.assert_array_equal(again.data, duffy.data)
        mgr.get_table(
            2,
            "Yukawa",
            1,
            queue=queue,
            lam=2.0,
            builder="duffy",
            force_recompute=True,
        )
        mgr.get_table(2, "Yukawa", 1, queue=queue, lam=3.0, build_config=_fast_cfg())
        assert _records(mgr) == want
        table, recomputed = mgr.get_table(2, "Yukawa", 1, lam=2.0)
        assert not recomputed and _is_windowed(table)

    with _manager(path, read_only=True) as mgr, warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _is_windowed(mgr.get_table(2, "Yukawa", 1, lam=2.0)[0])


def test_a_duffy_build_under_a_parameter_name_does_not_replace_its_record(
    ctx_factory, tmp_path
):
    queue = cl.CommandQueue(ctx_factory())
    options = {"sumpy_knl": YukawaKernel(2), "lam": 2.0}
    with _manager(tmp_path / "cache.sqlite") as mgr:
        mgr.get_table(2, "Yukawa", 1, lam=2.0)
        table, _ = mgr.get_table(
            2, "Yukawa[lam=2.0]", 1, queue=queue, builder="duffy", **options
        )
        assert table.build_method == "DuffyRadial"
        table, recomputed = mgr.get_table(2, "Yukawa[lam=2.0]", 1, **options)
        assert not recomputed and _is_windowed(table)


def test_a_registered_table_is_served_and_kept(ctx_factory, tmp_path):
    queue = cl.CommandQueue(ctx_factory())
    mine, _ = assemble_windowed_parameterized_table(
        tmp_path / "mine.sqlite",
        2,
        "Yukawa",
        1,
        2.0,
        root_extent=1.0,
        smooth_quad_order=40,
    )
    with _manager(tmp_path / "cache.sqlite") as mgr:
        mgr.get_table(2, "Yukawa", 1, lam=2.0)
        mgr.register_external_table(
            2, "Yukawa", 1, mine, lam=2.0, provenance={"method": "mine"}
        )
        for _ in range(2):
            table, recomputed = mgr.get_table(2, "Yukawa", 1, lam=2.0)
            assert not recomputed and table.provenance_method == "mine"
            np.testing.assert_array_equal(_values(table), _values(mine))
            assert (
                mgr.load_saved_table(2, "Yukawa", 1, lam=2.0).provenance_method
                == "mine"
            )
            # not for a value next to it
            table, _ = mgr.get_table(2, "Yukawa", 1, lam=np.nextafter(2.0, 3.0))
            assert _is_windowed(table)
            # and not replaced by a Duffy build for its value
            mgr.get_table(2, "Yukawa", 1, queue=queue, lam=2.0, builder="duffy")
        table, recomputed = mgr.get_table(
            2, "Yukawa", 1, lam=2.0, force_recompute=True
        )
        assert recomputed and _is_windowed(table)
        table, recomputed = mgr.get_table(2, "Yukawa", 1, lam=2.0)
        assert not recomputed and _is_windowed(table)


def test_a_corrupted_record_and_force_recompute_rebuild(tmp_path):
    with _manager(tmp_path / "cache.sqlite") as mgr:
        first, _ = mgr.get_table(2, "Yukawa", 2, lam=2.0)
        mgr.datafile.execute(
            "UPDATE nearfield_cache SET payload=?", (b"not a table payload",)
        )
        mgr.datafile.commit()
        for force in (False, True):
            table, recomputed = mgr.get_table(
                2, "Yukawa", 2, lam=2.0, force_recompute=force
            )
            assert recomputed and _is_windowed(table)
            np.testing.assert_array_equal(_values(table), _values(first))
        for options in ({}, {"force_recompute": False}, {"force_recompute": True}):
            table = mgr.compute_and_update_table(2, "Yukawa", 2, lam=3.0, **options)
            assert _is_windowed(table) and table.provenance_parameter == 3.0
        assert set(_records(mgr)) == {"Yukawa[lam=2.0]", "Yukawa[lam=3.0]"}


# }}}


# {{{ recognized kernels


def test_maxwell_wave_number_is_exact():
    rng = np.random.default_rng(3)
    for re, im in [
        (2.0, 0.0),
        (0.0, 0.7),
        (-3.0, 0.5),
        *np.exp(rng.normal(0, 5, (20, 2))),
    ]:
        k = complex(re, im)
        for axis in range(3):
            assert (
                maxwell_wave_number(
                    maxwell_vector_potential(axis, axis, wave_number=k)
                )
                == k
            )
        assert (
            maxwell_wave_number(maxwell_vector_potential(0, 1, wave_number=k))
            is None
        )
        assert maxwell_wave_number(maxwell_curl(0, 1, wave_number=k)) is None
        assert maxwell_wave_number(maxwell_curl(1, 1, wave_number=k)) is None
    for kernel in (
        LaplaceKernel(3),
        HelmholtzKernel(3),
        radial_basis(3, "gaussian"),
        None,
    ):
        assert maxwell_wave_number(kernel) is None


def test_only_potentials_and_first_axis_derivatives_are_recognized():
    class Other(HelmholtzKernel):
        pass

    assert find_windowed_table(HelmholtzKernel(2), 2) == WindowedTable(
        2, "Helmholtz", 2.0
    )
    assert find_windowed_table(YukawaKernel(3), 0.1).cache_name == "Yukawa[lam=0.1]"
    assert (
        find_windowed_table(HelmholtzKernel(2), complex(-0.0, 2)).cache_name
        == "Helmholtz[k=2j]"
    )
    assert find_windowed_table(
        AxisTargetDerivative(0, YukawaKernel(2)), 2.0
    ) == WindowedTable(2, "Yukawa", 2.0, deriv_axis=0, deriv_kind="target")
    assert (
        find_windowed_table(
            AxisSourceDerivative(2, HelmholtzKernel(3)), 1.5
        ).cache_name
        == "Helmholtz-SrcDz[k=1.5]"
    )
    for kernel in (
        Other(2),
        AxisTargetDerivative(0, Other(2)),
        LaplaceKernel(2),
        AxisTargetDerivative(0, AxisTargetDerivative(1, YukawaKernel(2))),
        AxisTargetDerivative(0, AxisSourceDerivative(0, HelmholtzKernel(2))),
        DirectionalSourceDerivative(YukawaKernel(2), "d"),
        None,
    ):
        assert find_windowed_table(kernel, 2.0) is None
    for value in (None, "2", [1.0, 2.0], object()):
        assert find_windowed_table(YukawaKernel(2), value) is None


# }}}


# {{{ accuracy


_DUFFY_CASES = [
    (dim, q, family, parameter)
    for dim in (2, 3)
    for q in (1, 2)
    for family, parameter in (("Yukawa", 3.0), ("Helmholtz", 3.0))
] + [
    (2, 2, "Helmholtz", 3.0 + 1.0j),
    (3, 2, "Helmholtz", 3.0 + 1.0j),
    (3, 2, "Maxwell", 1.0 + 4.0j),
]


@pytest.mark.parametrize(("dim", "q", "family", "parameter"), _DUFFY_CASES)
def test_tables_agree_with_duffy_quadrature(
    ctx_factory, tmp_path, dim, q, family, parameter
):
    queue = cl.CommandQueue(ctx_factory())
    if family == "Yukawa":
        name, options = "Yukawa", {"lam": parameter}
    elif family == "Helmholtz":
        name, options = "h", _helmholtz(dim, parameter, **COMPLEX)
    else:
        name = "m"
        options = {
            "sumpy_knl": maxwell_vector_potential(0, 0, wave_number=parameter),
            **COMPLEX,
        }
    config = DuffyBuildConfig(regular_quad_order=24, radial_quad_order=61)
    with _manager(tmp_path / "cache.sqlite") as mgr:
        table, _ = mgr.get_table(dim, name, q, **options)
        duffy, _ = mgr.get_table(
            dim,
            name,
            q,
            queue=queue,
            builder="duffy",
            build_config=config,
            **options,
        )
    assert _is_windowed(table) and duffy.build_method == "DuffyRadial"
    scale = np.max(np.abs(duffy.data))
    assert np.max(np.abs(table.data - duffy.data)) < 1e-11 * scale


@functools.cache
def _references():
    with REFERENCE_CSV.open(encoding="ascii") as lines:
        return list(
            csv.DictReader(line for line in lines if not line.startswith("#"))
        )


@pytest.mark.parametrize("q", [3, pytest.param(8, marks=FULL)])
@pytest.mark.parametrize("dim", [2, 3])
def test_tables_match_high_precision_references(tmp_path, dim, q):
    rows = [
        r for r in _references() if (int(r["dim"]), int(r["q_order"])) == (dim, q)
    ]
    parameters = sorted(
        {(r["family"], float(r["param_re"]), float(r["param_im"])) for r in rows}
    )
    assert len(parameters) == 8
    with _manager(tmp_path / "cache.sqlite") as mgr:
        for family, re, im in parameters:
            mine = [
                r
                for r in rows
                if (r["family"], float(r["param_re"]), float(r["param_im"]))
                == (family, re, im)
            ]
            if family == "Yukawa":
                table, _ = mgr.get_table(dim, "Yukawa", q, lam=re)
            else:
                table, _ = mgr.get_table(
                    dim, "h", q, **_helmholtz(dim, complex(re, im), **COMPLEX)
                )
            assert _is_windowed(table)
            got = np.array([table.get_entry_data(int(r["entry_id"])) for r in mine])
            want = np.array(
                [complex(float(r["value_re"]), float(r["value_im"])) for r in mine]
            )
            error = np.max(np.abs(got - want)) / np.max(np.abs(_values(table)))
            print(
                f"{dim}D q={q} {family} {complex(re, im)}: "
                f"{error:.1e} of the largest entry"
            )
            # largest at the window's edge, |parameter| times the box width 16
            assert error < (3e-11 if abs(complex(re, im)) > 15 else 1e-13)


def test_the_references_are_the_generators():
    text = REFERENCE_CSV.read_text(encoding="ascii")
    generator = REFERENCE_CSV.with_name("generate_windowed_references.py")
    assert (
        f"generator sha256 {hashlib.sha256(generator.read_bytes()).hexdigest()}"
        in text
    )


# }}}


# {{{ volume potential source


def _source(actx, path, q_order, nlevels, fmm_order=12):
    from volumential.source import VolumePotentialSource

    return VolumePotentialSource.from_box(
        actx,
        q_order=q_order,
        nlevels=nlevels,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=fmm_order,
        table_cache_path=path,
    )


@pytest.mark.parametrize("k", [6.0, 6.0 + 2.0j, 4.0j])
def test_volume_potential_at_a_complex_wavenumber(fp64_queue, tmp_path, k):
    """The potential of ``(-Laplacian - k^2) u`` is the localized *u*."""
    from arraycontext import flatten

    from pytential import bind, sym

    from volumential.source import V, create_array_context

    actx = create_array_context(fp64_queue)
    source = _source(
        actx, tmp_path / "tables.sqlite", q_order=7, nlevels=4, fmm_order=20
    )
    x, y = (actx.to_numpy(flatten(c, actx)) for c in source.density_discr.nodes())
    r2 = x**2 + y**2
    a = 80.0
    u = np.exp(-a * r2)
    f = (4 * a - 4 * a**2 * r2 - k**2) * u
    nodes = source.density_discr.nodes()[0]
    f_dof = type(nodes)(
        actx, (actx.from_numpy(f.astype(complex).reshape(nodes[0].shape)),)
    )
    kernel = HelmholtzKernel(2, allow_evanescent=True)
    potential = bind(source, V(kernel, sym.var("f"), k=sym.var("k")))(
        actx, f=f_dof, k=k
    )
    error = np.max(np.abs(actx.to_numpy(flatten(potential, actx)) - u))
    print(f"k = {k}: error {error:.1e}")
    assert error < 1e-6


def test_volume_potential_source_limits(fp64_queue, tmp_path):
    from volumential.source import create_array_context

    actx = create_array_context(fp64_queue)
    source = _source(actx, tmp_path / "tables.sqlite", q_order=2, nlevels=1)
    helmholtz = HelmholtzKernel(2, allow_evanescent=True)

    def table(kernel, **arguments):
        return source._get_table_for_kernel(kernel, arguments, fp64_queue)

    # one leaf of width 1: the parameter is theta
    damped = table(helmholtz, k=9.6 + 12.8j)
    assert damped.dtype == np.complex128
    # what the Flatiron backend checks before it takes a table
    assert _extract_table_kernel_provenance(damped) == (
        "Helmholtz",
        {"k": 9.6 + 12.8j},
    )
    for kernel, arguments in (
        (YukawaKernel(2), {"lam": 16.1}),
        (helmholtz, {"k": 16.1}),
        (helmholtz, {"k": 12.0 + 12.0j}),
    ):
        with pytest.raises(RKEWindowCoverageError):
            table(kernel, **arguments)
    with pytest.raises(ValueError, match="imaginary part is not negative"):
        table(helmholtz, k=2.0 - 0.5j)
    with pytest.raises(ValueError, match="real positive"):
        table(YukawaKernel(2), lam=2.0 + 0.5j)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        table(YukawaKernel(2), lam=2.0)

    high = _source(actx, tmp_path / "tables.sqlite", q_order=9, nlevels=1)
    with pytest.warns(RuntimeWarning, match="up to order 8 only"):
        high._get_table_for_kernel(YukawaKernel(2), {"lam": 2.0}, fp64_queue)


# }}}
