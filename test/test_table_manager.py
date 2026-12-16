# SPDX-License-Identifier: MIT
"""High-signal tests for :mod:`volumential.tables.cache`."""

import sqlite3

import numpy as np
import pyopencl as cl
import pytest
from sumpy.kernel import AxisTargetDerivative, HelmholtzKernel, LaplaceKernel, YukawaKernel

import volumential.tables.table as npt
from volumential.tables.table import (
    DUFFY_NO_FALLBACK_ENV_VAR,
    DuffyBuildConfig,
    NearFieldInteractionTable,
)
from volumential.kernels.free_space import CahnHilliardKernel, ConstantKernel
from volumential.tables.cache import (
    EXTERNAL_TABLE_BUILD_METHOD,
    TABLE_CACHE_SCHEMA_VERSION,
    NearFieldInteractionTableManager,
    TableRequest,
    UnverifiedBuildRoutingError,
    _coerce_sqlite_int,
    _direct_build_routing,
    _external_payload_checksum,
    _serialize_table_payload,
)


def _fast_cfg():
    return DuffyBuildConfig(regular_quad_order=6, radial_quad_order=21)


def test_sqlite_cache_round_trip_and_lazy_kernel_func(ctx_factory, tmp_path, monkeypatch):
    """Cold build -> warm hit preserves data and avoids SymPy lambdification on hit."""
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    db = tmp_path / "cache.sqlite"
    cfg = _fast_cfg()

    with NearFieldInteractionTableManager(str(db), root_extent=1.0, progress_bar=False) as mgr:
        tbl1, recomputed1 = mgr.get_table(
            2, "Laplace", q_order=2, source_box_level=0, queue=queue, build_config=cfg
        )
        assert recomputed1 is True
        assert _direct_build_routing(tbl1) == "batched"
        assert mgr.cache_schema_version == TABLE_CACHE_SCHEMA_VERSION

        # Cache hit must NOT invoke sumpy_kernel_to_lambda
        def fail_lambdify(*_args, **_kwargs):
            raise AssertionError("sumpy_kernel_to_lambda should be lazy on cache hit")

        monkeypatch.setattr(npt, "sumpy_kernel_to_lambda", fail_lambdify)
        tbl2, recomputed2 = mgr.get_table(
            2, "Laplace", q_order=2, source_box_level=0, queue=queue, build_config=cfg
        )
        assert recomputed2 is False
        np.testing.assert_allclose(tbl2.data, tbl1.data, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            tbl2.mode_normalizers, tbl1.mode_normalizers, rtol=0.0, atol=0.0
        )


def test_cache_invalidation_on_config_param_and_schema_mismatch(ctx_factory, tmp_path):
    """Mismatched build_config, kernel parameter, or schema version triggers clean rebuild."""
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    db = tmp_path / "cache.sqlite"

    with NearFieldInteractionTableManager(str(db), root_extent=1.0, progress_bar=False) as mgr:
        _, rec1 = mgr.get_table(
            2, "Yukawa", q_order=2, queue=queue, lam=1.5, build_config=_fast_cfg()
        )
        assert rec1 is True
        _, rec2 = mgr.get_table(
            2, "Yukawa", q_order=2, queue=queue, lam=1.5, build_config=_fast_cfg()
        )
        assert rec2 is False

        # Different kernel parameter -> cache miss & rebuild
        _, rec3 = mgr.get_table(
            2, "Yukawa", q_order=2, queue=queue, lam=2.5, build_config=_fast_cfg()
        )
        assert rec3 is True

        # Different build_config -> cache miss & rebuild
        _, rec4 = mgr.get_table(
            2, "Yukawa", q_order=2, queue=queue, lam=2.5,
            build_config=DuffyBuildConfig(regular_quad_order=8, radial_quad_order=21),
        )
        assert rec4 is True

    # Corrupt schema_version to an older version -> manager preserves file and refuses
    conn = sqlite3.connect(str(db))
    conn.execute(
        "UPDATE nearfield_cache_meta SET value_text='4.0' WHERE key='schema_version'"
    )
    conn.commit()
    conn.close()

    with pytest.raises(RuntimeError, match="schema"):
        NearFieldInteractionTableManager(str(db), root_extent=1.0, progress_bar=False)
    # Existing rows were preserved intact
    conn = sqlite3.connect(str(db))
    assert conn.execute("SELECT COUNT(*) FROM nearfield_cache").fetchone()[0] == 1
    conn.close()

    # Cahn-Hilliard coefficient mismatch must trigger a cache miss
    db_ch = tmp_path / "ch.sqlite"
    with NearFieldInteractionTableManager(
        str(db_ch), root_extent=1.0, dtype=np.complex128, progress_bar=False
    ) as mgr:
        _, ch_rec1 = mgr.get_table(
            2, "Cahn-Hilliard", q_order=1, queue=queue, b=3.5, c=2.0, build_config=_fast_cfg()
        )
        assert ch_rec1 is True
        _, ch_rec2 = mgr.get_table(
            2, "Cahn-Hilliard", q_order=1, queue=queue, b=3.5, c=2.0, build_config=_fast_cfg()
        )
        assert ch_rec2 is False
        _, ch_rec3 = mgr.get_table(
            2, "Cahn-Hilliard", q_order=1, queue=queue, b=4.0, c=2.0, build_config=_fast_cfg()
        )
        assert ch_rec3 is True


def test_read_only_and_root_extent_guards(ctx_factory, tmp_path):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    db = tmp_path / "cache.sqlite"

    with NearFieldInteractionTableManager(str(db), root_extent=2.0, progress_bar=False) as mgr:
        mgr.get_table(2, "Constant", q_order=2, queue=queue, build_config=_fast_cfg())

    # Different root_extent raises RuntimeError
    with pytest.raises(RuntimeError, match="root_extent"):
        NearFieldInteractionTableManager(str(db), root_extent=1.0, progress_bar=False)

    # Read-only mode serves cached hits and refuses misses / force_recompute
    with NearFieldInteractionTableManager(
        str(db), root_extent=2.0, read_only=True, progress_bar=False
    ) as ro_mgr:
        tbl, rec = ro_mgr.get_table(2, "Constant", q_order=2, build_config=_fast_cfg())
        assert not rec
        assert tbl.is_built
        with pytest.raises(RuntimeError, match="read-only"):
            ro_mgr.get_table(2, "Laplace", q_order=2)
        with pytest.raises(RuntimeError, match="read-only"):
            ro_mgr.get_table(2, "Constant", q_order=2, force_recompute=True)


def test_external_table_registration_checksum_and_tamper_detection(ctx_factory, tmp_path):
    """Externally registered tables round-trip, reject bad inputs, and detect SQLite tampering."""
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    db = tmp_path / "ext.sqlite"

    # Build a valid table externally
    tbl = NearFieldInteractionTable(
        dim=2, quad_order=2, dtype=np.float64,
        sumpy_kernel=YukawaKernel(2), derive_kernel_func=False,
        source_box_extent=0.5, progress_bar=False,
    )
    tbl.build_table(queue=queue, build_config=_fast_cfg(), lam=2.0)

    with NearFieldInteractionTableManager(str(db), root_extent=1.0, progress_bar=False) as mgr:
        req = mgr.register_external_table(
            2, "Yukawa", 2, tbl, source_box_level=1,
            provenance={"method": "windowed_rke", "p_star": 6},
            lam=2.0,
        )
        assert req == TableRequest.from_args(2, "Yukawa", 2, 1)

        loaded, rec = mgr.get_table(2, "Yukawa", 2, source_box_level=1, lam=2.0)
        assert rec is False
        assert loaded.build_method == EXTERNAL_TABLE_BUILD_METHOD
        assert loaded.provenance_method == "windowed_rke"
        assert loaded.provenance_p_star == 6
        np.testing.assert_allclose(loaded.data, tbl.data)

        # Reject non-finite values
        bad = NearFieldInteractionTable(
            dim=2, quad_order=2, dtype=np.float64,
            sumpy_kernel=YukawaKernel(2), derive_kernel_func=False,
            source_box_extent=0.5, progress_bar=False,
        )
        bad.build_table(queue=queue, build_config=_fast_cfg(), lam=2.0)
        ids, vals = bad.get_reduced_table_data()
        vals = vals.copy()
        vals[0] = np.nan
        bad.set_reduced_table_data(ids, vals)
        with pytest.raises(ValueError, match="non-finite"):
            mgr.register_external_table(2, "Yukawa", 2, bad, source_box_level=1, lam=2.0)

        # Reject complex payload into float64 manager
        ctbl = NearFieldInteractionTable(
            dim=2, quad_order=2, dtype=np.complex128,
            sumpy_kernel=HelmholtzKernel(2), derive_kernel_func=False,
            source_box_extent=0.5, progress_bar=False,
        )
        ctbl.build_table(queue=queue, build_config=_fast_cfg(), k=2.0)
        with pytest.raises(ValueError, match="cannot be safely represented"):
            mgr.register_external_table(
                2, repr(HelmholtzKernel(2)), 2, ctbl, source_box_level=1,
                sumpy_knl=HelmholtzKernel(2), k=2.0,
            )

    # Reject truncated interaction gallery on registration
    with NearFieldInteractionTableManager(str(db), root_extent=1.0, progress_bar=False) as mgr:
        trunc = NearFieldInteractionTable(
            dim=2, quad_order=2, dtype=np.float64,
            sumpy_kernel=YukawaKernel(2), derive_kernel_func=False,
            source_box_extent=0.5, progress_bar=False,
        )
        trunc.build_table(queue=queue, build_config=_fast_cfg(), lam=2.0)
        trunc.interaction_case_vecs = trunc.interaction_case_vecs[:2]
        with pytest.raises(ValueError, match="interaction_case_vecs"):
            mgr.register_external_table(2, "Yukawa", 2, trunc, source_box_level=1, lam=2.0)

    # Tamper with stored numerical array data (leaving metadata & checksum untouched)
    import io

    conn = sqlite3.connect(str(db))
    raw_blob = conn.execute("SELECT payload FROM nearfield_cache").fetchone()[0]
    with np.load(io.BytesIO(raw_blob), allow_pickle=False) as zf:
        arrays = {k: zf[k].copy() for k in zf.files}
    arrays["reduced_data"][0] += 1.0
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    conn.execute("UPDATE nearfield_cache SET payload=?", (buf.getvalue(),))
    conn.commit()
    conn.close()

    with NearFieldInteractionTableManager(
        str(db), root_extent=1.0, read_only=True, progress_bar=False
    ) as ro_mgr:
        with pytest.raises(KeyError, match="checksum"):
            ro_mgr.load_saved_table(2, "Yukawa", 2, source_box_level=1, lam=2.0)

    # Restore original payload and tamper with stored provenance kwarg -> also rejected
    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE nearfield_cache SET payload=?", (raw_blob,))
    conn.execute(
        "UPDATE nearfield_cache_kwargs SET value_text='tampered' WHERE key='provenance_method'"
    )
    conn.commit()
    conn.close()

    with NearFieldInteractionTableManager(
        str(db), root_extent=1.0, read_only=True, progress_bar=False
    ) as ro_mgr:
        with pytest.raises(KeyError, match="checksum"):
            ro_mgr.load_saved_table(2, "Yukawa", 2, source_box_level=1, lam=2.0)


def test_strict_no_fallback_routing_policy(ctx_factory, tmp_path, monkeypatch):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    db = tmp_path / "strict.sqlite"

    with NearFieldInteractionTableManager(str(db), progress_bar=False) as mgr:
        tbl, _ = mgr.get_table(2, "Laplace", 2, queue=queue, build_config=_fast_cfg())
        assert _direct_build_routing(tbl) == "batched"

        monkeypatch.setenv(DUFFY_NO_FALLBACK_ENV_VAR, "1")
        # Batched cached table is accepted
        loaded, rec = mgr.get_table(2, "Laplace", 2, queue=queue, build_config=_fast_cfg())
        assert rec is False
        assert _direct_build_routing(loaded) == "batched"

        # Tamper build_routing to scalar-fallback -> rejected
        loaded.build_routing = "scalar-fallback"
        loaded.build_fallback_reason = "synthetic failure"
        blob = _serialize_table_payload(loaded)
        mgr.datafile.execute(
            "UPDATE nearfield_cache SET payload=? WHERE kernel_type='Laplace'", (blob,)
        )
        mgr.datafile.commit()

        with pytest.raises(UnverifiedBuildRoutingError):
            mgr.load_saved_table(2, "Laplace", 2, build_config=_fast_cfg())


def test_kernel_lookup_and_helpers(tmp_path):
    db = tmp_path / "k.sqlite"
    with NearFieldInteractionTableManager(str(db), progress_bar=False) as mgr:
        assert isinstance(mgr.get_sumpy_kernel(2, "Laplace"), LaplaceKernel)
        assert isinstance(mgr.get_sumpy_kernel(2, "Constant"), ConstantKernel)
        dx = mgr.get_sumpy_kernel(2, "Laplace-Dx")
        assert isinstance(dx, AxisTargetDerivative) and dx.axis == 0
        ch = mgr.get_sumpy_kernel(2, "Cahn-Hilliard", b=3.5, c=2.0)
        assert isinstance(ch, CahnHilliardKernel)
        fn = mgr.get_kernel_function(2, "Cahn-Hilliard", b=3.5, c=2.0)
        assert np.isfinite(fn(0.2, 0.0))

        with pytest.raises(TypeError, match="both b and c"):
            mgr.get_sumpy_kernel(2, "Cahn-Hilliard", b=3.5)
        with pytest.raises(ValueError, match="dimension"):
            mgr.get_sumpy_kernel(2, "Laplace-Dz")

    assert _coerce_sqlite_int(np.array([-37], dtype=np.int32).tobytes()) == -37
    assert _external_payload_checksum({"a": np.array([1.0])}) == _external_payload_checksum(
        {"a": np.array([1.0])}
    )
    req = TableRequest.from_args(2, "Laplace", 2, 0)
    assert req.kernel.dim == 2
    with pytest.raises(ValueError, match="dim must be positive"):
        TableRequest.from_args(0, "Constant", 1)


def test_legacy_auto_tune_build_config_json_compat(tmp_path):
    """Legacy SQLite rows storing removed auto_tune_* keys remain readable and recomputable."""
    import json

    db = tmp_path / "legacy_cfg.sqlite"
    cfg = _fast_cfg()
    with NearFieldInteractionTableManager(str(db), progress_bar=False) as mgr:
        mgr.get_table(2, "Laplace", 2, build_config=cfg)
        row = mgr.datafile.execute(
            "SELECT value_text FROM nearfield_cache_kwargs WHERE key='build_config_json'"
        ).fetchone()
        assert row is not None
        legacy_cfg = json.loads(row[0])
        legacy_cfg.update(
            {
                "auto_tune": False,
                "auto_tune_tol": 1e-12,
                "auto_tune_max_regular_order": 32,
                "auto_tune_max_radial_order": 81,
            }
        )
        mgr.datafile.execute(
            "UPDATE nearfield_cache_kwargs SET value_text=? WHERE key='build_config_json'",
            (json.dumps(legacy_cfg, sort_keys=True, separators=(",", ":")),),
        )
        mgr.datafile.commit()

        # Read-only lookup with matching current DuffyBuildConfig succeeds
        loaded = mgr.load_saved_table(2, "Laplace", 2, build_config=cfg)
        assert loaded is not None

        # _kwargs_with_cached_build_config preserves stored quad orders on force_recompute
        req = TableRequest.from_args(2, "Laplace", 2, 0)
        resolved = mgr._kwargs_with_cached_build_config(req, {})
        assert resolved.get("build_config") == cfg

