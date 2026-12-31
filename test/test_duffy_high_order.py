# SPDX-License-Identifier: MIT
"""Regression tests for order-adaptive Duffy defaults, row-sum checks, and keys."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from sumpy.kernel import BiharmonicKernel, LaplaceKernel

from volumential.kernels.free_space import radial_basis
from volumential.tables.cache import (
    NearFieldInteractionTableManager,
    _deserialize_table_payload,
    _serialize_table_payload,
)
from volumential.tables.identity import build_identity_table
from volumential.tables.table import (
    DUFFY_BUILDER_REVISION,
    DUFFY_ROW_SUM_WARN_TOL,
    DuffyBuildConfig,
    NearFieldInteractionTable,
    default_duffy_quad_orders,
)


class _HostBatchedQueue:
    """Minimal sentinel queue to exercise the CPU Native-C batched Duffy builder."""


def test_default_duffy_quad_orders_and_config_resolution():
    """Default config leaves orders unset and adapts monotonically to (dim, q)."""
    cfg = DuffyBuildConfig()
    assert cfg.regular_quad_order is None
    assert cfg.radial_quad_order is None
    assert DUFFY_BUILDER_REVISION >= 3

    for dim in (1, 2, 3):
        prev_reg, prev_rad = 0, 0
        for q in (1, 2, 3, 4, 5, 6, 8, 10):
            reg, rad = default_duffy_quad_orders(dim, q)
            assert reg >= prev_reg
            assert rad >= prev_rad
            resolved = cfg.resolve(dim, q)
            assert resolved.regular_quad_order == reg
            assert resolved.radial_quad_order == rad
            resolved_auto = DuffyBuildConfig(
                regular_quad_order="auto", radial_quad_order="auto"
            ).resolve(dim, q)
            assert resolved_auto == resolved
            prev_reg, prev_rad = reg, rad

    # Explicit overrides are preserved verbatim.
    explicit = DuffyBuildConfig(regular_quad_order=14, radial_quad_order=35)
    assert explicit.resolve(2, 8) == explicit
    assert explicit.resolve(3, 4) == explicit

    # Partial override resolves only the omitted order.
    partial = DuffyBuildConfig(regular_quad_order=24).resolve(2, 8)
    assert partial.regular_quad_order == 24
    assert partial.radial_quad_order == default_duffy_quad_orders(2, 8)[1]

    # mpmath tanh-sinh automatic radial order respects the max level cap.
    mp_cfg = DuffyBuildConfig(radial_rule="tanh-sinh").resolve(2, 8)
    assert mp_cfg.regular_quad_order == 60
    assert mp_cfg.radial_quad_order == 61
    # Explicit radial override for tanh-sinh is still preserved verbatim.
    mp_explicit = DuffyBuildConfig(
        radial_rule="tanh-sinh", radial_quad_order=41
    ).resolve(2, 8)
    assert mp_explicit.radial_quad_order == 41


def test_duffy_nonfinite_row_sum_warns_and_failed_rebuild_preserves_metadata():
    """Non-finite row sums emit a warning and failed rebuilds keep prior metadata."""
    tbl = NearFieldInteractionTable(
        quad_order=2,
        dim=2,
        sumpy_kernel=LaplaceKernel(2),
        source_box_extent=1.0,
        derive_kernel_func=False,
        progress_bar=False,
    )
    good_cfg = DuffyBuildConfig(regular_quad_order=32, radial_quad_order=101)
    tbl.build_table(queue=_HostBatchedQueue(), build_config=good_cfg)
    assert tbl.duffy_build_config == good_cfg

    # A failed rebuild with an invalid radial rule must not overwrite metadata.
    with pytest.raises(ValueError, match="tanh-sinh"):
        tbl.build_table(
            queue=_HostBatchedQueue(),
            build_config=DuffyBuildConfig(
                radial_rule="invalid-rule",
                regular_quad_order=60,
                radial_quad_order=201,
            ),
        )
    assert tbl.duffy_build_config == good_cfg

    # Inject a NaN into table data -> row-sum self-check must warn and report inf.
    ids, vals = tbl.get_reduced_table_data()
    bad_vals = vals.copy()
    bad_vals[0] = np.nan
    tbl.set_reduced_table_data(ids, bad_vals)
    with pytest.warns(UserWarning, match="row-sum"):
        err = tbl._check_duffy_row_sum_consistency("tanh-sinh-fast", 32, 101, 50)
    assert err == float("inf")
    assert tbl.last_duffy_row_sum_error == float("inf")


def test_duffy_cache_key_distinguishes_quadrature_rules(tmp_path):
    """Cache keys and SQLite table cache distinguish (20, 61) vs (60, 201) rules."""
    low_cfg = DuffyBuildConfig(regular_quad_order=20, radial_quad_order=61)
    high_cfg = DuffyBuildConfig(regular_quad_order=60, radial_quad_order=201)
    default_cfg = DuffyBuildConfig()

    assert low_cfg.cache_key(2, 8) != high_cfg.cache_key(2, 8)
    assert low_cfg.cache_key() != high_cfg.cache_key()
    assert default_cfg.cache_key(2, 8) == high_cfg.cache_key(2, 8)
    assert default_cfg.cache_key(2, 3) != default_cfg.cache_key(2, 8)

    # Verify SQLite cache refuses a cached (20, 61) Duffy table when (60, 201)
    # or the order-adaptive default DuffyBuildConfig() is requested.
    queue = _HostBatchedQueue()
    db = tmp_path / "duffy_rule_key.sqlite"
    knl_opts = {"sumpy_knl": radial_basis(2, "gaussian")}

    with NearFieldInteractionTableManager(
        str(db), root_extent=1.0, progress_bar=False
    ) as mgr:
        tbl_low, rec1 = mgr.get_table(
            2, "Gaussian", q_order=2, queue=queue, build_config=low_cfg, **knl_opts
        )
        assert rec1 is True
        assert tbl_low.last_duffy_order_selection == {
            "selected_regular_quad_order": 20,
            "selected_radial_quad_order": 61,
        }

        # Payload persists the concrete Duffy quadrature rule and builder revision.
        payload = _deserialize_table_payload(_serialize_table_payload(tbl_low))
        assert int(payload["builder_revision"].item()) == DUFFY_BUILDER_REVISION
        assert int(payload["duffy_regular_quad_order"].item()) == 20
        assert int(payload["duffy_radial_quad_order"].item()) == 61
        assert str(payload["duffy_radial_rule"][0]) == "tanh-sinh-fast"

        # Same rule hits cache.
        _, rec2 = mgr.get_table(
            2, "Gaussian", q_order=2, queue=queue, build_config=low_cfg, **knl_opts
        )
        assert rec2 is False

        # Higher-order rule MUST miss and rebuild (never return cached low-order!).
        tbl_high, rec3 = mgr.get_table(
            2, "Gaussian", q_order=2, queue=queue, build_config=high_cfg, **knl_opts
        )
        assert rec3 is True
        assert tbl_high.last_duffy_order_selection == {
            "selected_regular_quad_order": 60,
            "selected_radial_quad_order": 201,
        }

        # Default adaptive DuffyBuildConfig() must also miss cached (60, 201).
        tbl_def, rec4 = mgr.get_table(
            2,
            "Gaussian",
            q_order=2,
            queue=queue,
            build_config=default_cfg,
            **knl_opts,
        )
        assert rec4 is True
        exp_reg, exp_rad = default_duffy_quad_orders(2, 2)
        assert tbl_def.last_duffy_order_selection == {
            "selected_regular_quad_order": exp_reg,
            "selected_radial_quad_order": exp_rad,
        }

        # Explicit concrete config matching the resolved adaptive default hits cache.
        _, rec5 = mgr.get_table(
            2,
            "Gaussian",
            q_order=2,
            queue=queue,
            build_config=DuffyBuildConfig(
                regular_quad_order=exp_reg, radial_quad_order=exp_rad
            ),
            **knl_opts,
        )
        assert rec5 is False

        # Simulate a legacy revision-2 implicit-default record in SQLite:
        # lookups without build_config or with default DuffyBuildConfig() must
        # invalidate and rebuild with revision 3 + order-adaptive defaults.
        tbl_rev2 = tbl_low
        tbl_rev2.builder_revision = 2
        tbl_rev2.duffy_build_config = None
        rev2_blob = _serialize_table_payload(tbl_rev2)
        mgr.datafile.execute(
            "UPDATE nearfield_cache SET payload=? WHERE kernel_type='Gaussian'",
            (rev2_blob,),
        )
        mgr.datafile.execute(
            "DELETE FROM nearfield_cache_kwargs "
            "WHERE kernel_type='Gaussian' AND key='build_config_json'"
        )
        mgr.datafile.commit()

        rebuilt, rec6 = mgr.get_table(
            2, "Gaussian", q_order=2, queue=queue, **knl_opts
        )
        assert rec6 is True
        assert rebuilt.builder_revision == DUFFY_BUILDER_REVISION
        assert rebuilt.last_duffy_order_selection == {
            "selected_regular_quad_order": exp_reg,
            "selected_radial_quad_order": exp_rad,
        }

        # Simulate a revision-2 record stored with automatic (None, None) JSON:
        # must also invalidate and rebuild under default DuffyBuildConfig().
        mgr.datafile.execute(
            "UPDATE nearfield_cache SET payload=? WHERE kernel_type='Gaussian'",
            (rev2_blob,),
        )
        mgr.datafile.execute(
            "INSERT OR REPLACE INTO nearfield_cache_kwargs "
            "(dim, kernel_type, q_order, source_box_level, key, value_type, "
            "value_text) VALUES (2, 'Gaussian', 2, 0, 'build_config_json', "
            "'str', ?)",
            (mgr._build_config_json({"build_config": default_cfg}),),
        )
        mgr.datafile.commit()

        rebuilt2, rec7 = mgr.get_table(
            2,
            "Gaussian",
            q_order=2,
            queue=queue,
            build_config=default_cfg,
            **knl_opts,
        )
        assert rec7 is True
        assert rebuilt2.builder_revision == DUFFY_BUILDER_REVISION

        # A revision-2 record with explicit integer orders (20, 61) stays valid
        # when the caller asks for that exact explicit config.
        mgr.datafile.execute(
            "UPDATE nearfield_cache SET payload=? WHERE kernel_type='Gaussian'",
            (rev2_blob,),
        )
        mgr.datafile.execute(
            "INSERT OR REPLACE INTO nearfield_cache_kwargs "
            "(dim, kernel_type, q_order, source_box_level, key, value_type, "
            "value_text) VALUES (2, 'Gaussian', 2, 0, 'build_config_json', "
            "'str', ?)",
            (mgr._build_config_json({"build_config": low_cfg}),),
        )
        mgr.datafile.commit()
        _, rec8 = mgr.get_table(
            2, "Gaussian", q_order=2, queue=queue, build_config=low_cfg, **knl_opts
        )
        assert rec8 is False


@pytest.mark.parametrize("q_order", [3, 4, 8])
def test_duffy_2d_laplace_default_matches_identity_table(q_order):
    """Default 2D Duffy Laplace tables reach <= 1e-12 across q=3, 4, 8 silently."""
    ref_ids, ref_vals = build_identity_table(2, "Laplace", q_order)[
        0
    ].get_reduced_table_data()
    tbl = NearFieldInteractionTable(
        quad_order=q_order,
        dim=2,
        sumpy_kernel=LaplaceKernel(2),
        source_box_extent=1.0,
        derive_kernel_func=False,
        progress_bar=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tbl.build_table(queue=_HostBatchedQueue())

    row_sum_warns = [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "row-sum" in str(w.message)
    ]
    assert not row_sum_warns
    assert tbl.last_duffy_row_sum_error is not None
    assert tbl.last_duffy_row_sum_error <= DUFFY_ROW_SUM_WARN_TOL

    got_ids, got_vals = tbl.get_reduced_table_data()
    assert np.array_equal(got_ids, ref_ids)
    rel_err = float(np.max(np.abs(got_vals - ref_vals)) / np.max(np.abs(ref_vals)))
    assert rel_err <= 1e-12


@pytest.mark.parametrize("q_order", [4, 8])
def test_duffy_2d_biharmonic_default_matches_identity_table(q_order):
    """Default 2D Duffy Biharmonic (r^2 log r) tables reach <= 1e-12 at q=4, 8."""
    ref_ids, ref_vals = build_identity_table(2, "Biharmonic", q_order)[
        0
    ].get_reduced_table_data()
    tbl = NearFieldInteractionTable(
        quad_order=q_order,
        dim=2,
        sumpy_kernel=BiharmonicKernel(2),
        source_box_extent=1.0,
        derive_kernel_func=False,
        progress_bar=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tbl.build_table(queue=_HostBatchedQueue())

    row_sum_warns = [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "row-sum" in str(w.message)
    ]
    assert not row_sum_warns
    got_ids, got_vals = tbl.get_reduced_table_data()
    assert np.array_equal(got_ids, ref_ids)
    rel_err = float(np.max(np.abs(got_vals - ref_vals)) / np.max(np.abs(ref_vals)))
    assert rel_err <= 1e-12


@pytest.mark.parametrize(
    ("q_order", "tol"),
    [
        (3, 1e-11),
        (4, 1e-10),
    ],
)
def test_duffy_3d_laplace_default_matches_identity_table(q_order, tol):
    """Default 3D Duffy Laplace (1/r) tables achieve tight accuracy at q=3, 4."""
    ref_ids, ref_vals = build_identity_table(3, "Laplace", q_order)[
        0
    ].get_reduced_table_data()
    tbl = NearFieldInteractionTable(
        quad_order=q_order,
        dim=3,
        sumpy_kernel=LaplaceKernel(3),
        source_box_extent=1.0,
        derive_kernel_func=False,
        progress_bar=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tbl.build_table(queue=_HostBatchedQueue())

    row_sum_warns = [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "row-sum" in str(w.message)
    ]
    assert not row_sum_warns
    assert tbl.last_duffy_row_sum_error is not None
    assert tbl.last_duffy_row_sum_error <= DUFFY_ROW_SUM_WARN_TOL

    got_ids, got_vals = tbl.get_reduced_table_data()
    assert np.array_equal(got_ids, ref_ids)
    rel_err = float(np.max(np.abs(got_vals - ref_vals)) / np.max(np.abs(ref_vals)))
    assert rel_err <= tol


def test_duffy_explicit_low_order_emits_row_sum_warning():
    """Explicit under-resolved Duffy builds emit a clear row-sum UserWarning."""
    # 2D q=8 with the legacy fixed 20/61 rule has ~1e-6 error and must warn.
    tbl_2d = NearFieldInteractionTable(
        quad_order=8,
        dim=2,
        sumpy_kernel=LaplaceKernel(2),
        source_box_extent=1.0,
        derive_kernel_func=False,
        progress_bar=False,
    )
    with pytest.warns(UserWarning, match="row-sum"):
        tbl_2d.build_table(
            queue=_HostBatchedQueue(),
            build_config=DuffyBuildConfig(
                regular_quad_order=20, radial_quad_order=61
            ),
        )
    assert tbl_2d.last_duffy_row_sum_error is not None
    assert tbl_2d.last_duffy_row_sum_error > DUFFY_ROW_SUM_WARN_TOL

    # 3D q=3 with an explicit low-order rule must also warn.
    tbl_3d = NearFieldInteractionTable(
        quad_order=3,
        dim=3,
        sumpy_kernel=LaplaceKernel(3),
        source_box_extent=1.0,
        derive_kernel_func=False,
        progress_bar=False,
    )
    with pytest.warns(UserWarning, match="row-sum"):
        tbl_3d.build_table(
            queue=_HostBatchedQueue(),
            build_config=DuffyBuildConfig(
                regular_quad_order=16, radial_quad_order=61
            ),
        )
    assert tbl_3d.last_duffy_row_sum_error is not None
    assert tbl_3d.last_duffy_row_sum_error > DUFFY_ROW_SUM_WARN_TOL
