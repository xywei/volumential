# SPDX-License-Identifier: MIT
"""High-signal tests for :mod:`volumential.tables.cache`."""

import sqlite3

import numpy as np
import pyopencl as cl
import pytest
from sumpy.kernel import AxisTargetDerivative, BiharmonicKernel, HelmholtzKernel, LaplaceKernel, YukawaKernel

import volumential.tables.table as npt
from volumential.tables.table import (
    DUFFY_NO_FALLBACK_ENV_VAR,
    DuffyBuildConfig,
    NearFieldInteractionTable,
)
from volumential.kernels.free_space import CahnHilliardKernel, ConstantKernel, radial_basis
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


# {{{ stored records under the automatic builder

# The automatic builder takes 2D "Laplace" to the identity builder and the 2D
# Gaussian to Duffy quadrature; order 1 keeps every build here cheap.
_GAUSSIAN = {"sumpy_knl": radial_basis(2, "gaussian")}


def _slot_record(mgr, dim, kernel_type, q_order, source_box_level=0):
    """``(build_method, provenance_method, build_config_json)`` of a stored record."""
    key = (dim, kernel_type, q_order, source_box_level)
    row = mgr.datafile.execute(
        "SELECT build_method FROM nearfield_cache WHERE dim=? AND kernel_type=? "
        "AND q_order=? AND source_box_level=?",
        key,
    ).fetchone()
    if row is None:
        return None
    kwargs = dict(
        mgr.datafile.execute(
            "SELECT key, value_text FROM nearfield_cache_kwargs WHERE dim=? "
            "AND kernel_type=? AND q_order=? AND source_box_level=?",
            key,
        ).fetchall()
    )
    return (
        row[0],
        kwargs.get("provenance_method"),
        kwargs.get("build_config_json"),
    )


@pytest.mark.parametrize(
    ("dim", "kernel_type"), [(2, "Laplace"), (3, "Laplace-Dx"), (2, "Biharmonic-Dx"), (3, "Biharmonic-Dy")],
)
def test_auto_replaces_a_duffy_record_once_where_it_builds_by_identity(
    ctx_factory, tmp_path, dim, kernel_type
):
    queue = cl.CommandQueue(ctx_factory())
    db = tmp_path / "cache.sqlite"
    cfg = _fast_cfg()

    with NearFieldInteractionTableManager(str(db), root_extent=1.0, progress_bar=False) as mgr:
        # the record an explicit Duffy build, or an older cache, leaves in the slot
        duffy, _ = mgr.get_table(
            dim, kernel_type, 1, queue=queue, builder="duffy", build_config=cfg
        )
        assert duffy.build_method == "DuffyRadial"
        assert _slot_record(mgr, dim, kernel_type, 1)[0] == "DuffyRadial"

        table, recomputed = mgr.get_table(dim, kernel_type, 1)
        assert recomputed is True
        assert getattr(table, "provenance_method", None) == "identity"
        assert _slot_record(mgr, dim, kernel_type, 1)[:2] == (
            EXTERNAL_TABLE_BUILD_METHOD,
            "identity",
        )

        # once: the identity-built record is served from then on
        again, recomputed = mgr.get_table(dim, kernel_type, 1)
        assert recomputed is False
        assert getattr(again, "provenance_method", None) == "identity"
        np.testing.assert_array_equal(again.data, table.data)

        # a pair the automatic builder builds by Duffy keeps its Duffy record
        mgr.get_table(2, "Gaussian", 1, queue=queue, build_config=cfg, **_GAUSSIAN)
        gaussian, recomputed = mgr.get_table(2, "Gaussian", 1, **_GAUSSIAN)
        assert recomputed is False
        assert gaussian.build_method == "DuffyRadial"


def test_a_read_only_cache_serves_a_duffy_record_with_a_warning(ctx_factory, tmp_path):
    import warnings

    queue = cl.CommandQueue(ctx_factory())
    db = tmp_path / "cache.sqlite"
    cfg = _fast_cfg()

    with NearFieldInteractionTableManager(str(db), root_extent=1.0, progress_bar=False) as mgr:
        mgr.get_table(2, "Laplace", 1, queue=queue, build_config=cfg)
        mgr.get_table(2, "Gaussian", 1, queue=queue, build_config=cfg, **_GAUSSIAN)

    with NearFieldInteractionTableManager(
        str(db), root_extent=1.0, read_only=True, progress_bar=False
    ) as ro_mgr:
        with pytest.warns(RuntimeWarning, match="Duffy quadrature"):
            table, recomputed = ro_mgr.get_table(2, "Laplace", 1)
        assert recomputed is False
        assert table.build_method == "DuffyRadial"

        # no warning where the request asks for Duffy, or the automatic
        # builder builds the pair by Duffy itself
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            table, _ = ro_mgr.get_table(2, "Laplace", 1, build_config=cfg)
            assert table.build_method == "DuffyRadial"
            table, _ = ro_mgr.get_table(2, "Laplace", 1, builder="duffy")
            assert table.build_method == "DuffyRadial"
            table, _ = ro_mgr.get_table(2, "Gaussian", 1, **_GAUSSIAN)
            assert table.build_method == "DuffyRadial"


def test_a_rebuild_under_auto_does_not_reapply_a_cached_duffy_config(
    ctx_factory, tmp_path
):
    queue = cl.CommandQueue(ctx_factory())
    db = tmp_path / "cache.sqlite"
    cfg = _fast_cfg()

    with NearFieldInteractionTableManager(str(db), root_extent=1.0, progress_bar=False) as mgr:
        # a Duffy record whose payload fails to load
        mgr.get_table(2, "Laplace", 1, queue=queue, build_config=cfg)
        assert _slot_record(mgr, 2, "Laplace", 1)[2] is not None
        mgr.datafile.execute(
            "UPDATE nearfield_cache SET payload=? WHERE kernel_type='Laplace' AND q_order=1",
            (b"not a table payload",),
        )
        mgr.datafile.commit()

        table, recomputed = mgr.get_table(2, "Laplace", 1)
        assert recomputed is True
        assert getattr(table, "provenance_method", None) == "identity"
        assert _slot_record(mgr, 2, "Laplace", 1) == (
            EXTERNAL_TABLE_BUILD_METHOD,
            "identity",
            None,
        )

        # force_recompute rebuilds the same way
        mgr.get_table(2, "Laplace", 2, queue=queue, build_config=cfg)
        table, recomputed = mgr.get_table(2, "Laplace", 2, force_recompute=True)
        assert recomputed is True
        assert getattr(table, "provenance_method", None) == "identity"
        assert _slot_record(mgr, 2, "Laplace", 2)[:2] == (
            EXTERNAL_TABLE_BUILD_METHOD,
            "identity",
        )

        # a pair the automatic builder builds by Duffy is rebuilt with the
        # cached Duffy configuration, as before
        mgr.get_table(2, "Gaussian", 1, queue=queue, build_config=cfg, **_GAUSSIAN)
        stored_cfg = _slot_record(mgr, 2, "Gaussian", 1)[2]
        table, recomputed = mgr.get_table(
            2, "Gaussian", 1, queue=queue, force_recompute=True, **_GAUSSIAN
        )
        assert recomputed is True
        assert table.build_method == "DuffyRadial"
        assert _slot_record(mgr, 2, "Gaussian", 1) == ("DuffyRadial", None, stored_cfg)


def test_a_duffy_build_does_not_replace_the_record_auto_serves(ctx_factory, tmp_path):
    queue = cl.CommandQueue(ctx_factory())
    db = tmp_path / "cache.sqlite"
    cfg = _fast_cfg()
    identity_record = (EXTERNAL_TABLE_BUILD_METHOD, "identity", None)

    with NearFieldInteractionTableManager(str(db), root_extent=1.0, progress_bar=False) as mgr:
        identity, recomputed = mgr.get_table(2, "Laplace", 1)
        assert recomputed is True
        assert _slot_record(mgr, 2, "Laplace", 1) == identity_record

        # the explicit request gets its Duffy table, and the slot keeps the
        # identity-built record
        duffy, recomputed = mgr.get_table(
            2, "Laplace", 1, queue=queue, builder="duffy", build_config=cfg
        )
        assert recomputed is True
        assert duffy.build_method == "DuffyRadial"
        assert _slot_record(mgr, 2, "Laplace", 1) == identity_record

        served, recomputed = mgr.get_table(2, "Laplace", 1)
        assert recomputed is False
        np.testing.assert_array_equal(served.data, identity.data)

        # so a later explicit request builds its table again
        duffy2, recomputed = mgr.get_table(
            2, "Laplace", 1, queue=queue, builder="duffy", build_config=cfg
        )
        assert recomputed is True
        np.testing.assert_allclose(duffy2.data, duffy.data, rtol=1e-13, atol=0)

        # the same for the other ways to ask for a Duffy table
        for call, kwargs in (
            (mgr.get_table, {"build_config": cfg}),
            (mgr.compute_and_update_table, {"builder": "duffy", "build_config": cfg}),
        ):
            table = call(2, "Laplace", 1, queue=queue, **kwargs)
            table = table[0] if isinstance(table, tuple) else table
            assert table.build_method == "DuffyRadial"
            assert _slot_record(mgr, 2, "Laplace", 1) == identity_record

        _, recomputed = mgr.get_table(2, "Laplace", 1)
        assert recomputed is False

        # a record that automatic requests cannot load is not kept: the Duffy
        # table replaces it, and the next automatic request replaces that
        mgr.datafile.execute(
            "UPDATE nearfield_cache SET payload=? WHERE kernel_type='Laplace' AND q_order=1",
            (b"not a table payload",),
        )
        mgr.datafile.commit()
        mgr.get_table(2, "Laplace", 1, queue=queue, builder="duffy", build_config=cfg)
        assert _slot_record(mgr, 2, "Laplace", 1)[0] == "DuffyRadial"
        table, recomputed = mgr.get_table(2, "Laplace", 1)
        assert recomputed is True
        assert getattr(table, "provenance_method", None) == "identity"
        assert _slot_record(mgr, 2, "Laplace", 1) == identity_record

# }}}


# {{{ requests the automatic builder takes to the identity builder


def _same(dim, kernel_type):
    """A new object equal to the sumpy kernel of ``(dim, kernel_type)``."""
    family, _, suffix = kernel_type.partition("-")
    base = {"Laplace": LaplaceKernel, "Biharmonic": BiharmonicKernel}[family](dim)
    axis = {"": None, "Dx": 0, "Dy": 1, "Dz": 2}[suffix]
    return base if axis is None else AxisTargetDerivative(axis, base)


@pytest.mark.parametrize(
    ("by_identity", "dim", "kernel_type", "q_order", "request_kwargs", "manager_kwargs"),
    [
        pytest.param(*row[1:], id=row[0])
        for row in [
            # requests for the named pair's own table
            ("named", True, 3, "Laplace-Dx", 3, {}, {}),
            ("order-limit", True, 3, "Laplace-Dx", 14, {}, {}),
            ("own-kernel", True, 3, "Laplace-Dz", 3, {"sumpy_knl": _same(3, "Laplace-Dz")}, {}),
            ("own-kernel-2d", True, 2, "Laplace", 3, {"sumpy_knl": _same(2, "Laplace")}, {}),
            ("no-kernel-arguments", True, 3, "Laplace", 3, {"kernel_extra_kwargs": {}}, {}),
            (
                "options-given-as-none", True, 3, "Laplace", 3,
                {
                    "build_config": None, "sumpy_knl": None, "kernel_extra_kwargs": None,
                    "symmetry_source_direction": None, "identity_config": None, "dtype": None,
                },
                {},
            ),
            ("biharmonic", True, 3, "Biharmonic-Dx", 16, {}, {}),
            ("biharmonic-2d", True, 2, "Biharmonic-Dy", 16, {}, {}),
            (
                "biharmonic-own-kernel", True, 3, "Biharmonic-Dz", 3,
                {"sumpy_knl": _same(3, "Biharmonic-Dz")}, {},
            ),
            ("biharmonic-float32", True, 2, "Biharmonic-Dx", 3, {"dtype": np.float32}, {}),
            ("complex128", True, 3, "Laplace-Dx", 3, {"dtype": np.complex128}, {}),
            ("float32", True, 3, "Laplace-Dx", 3, {"dtype": np.float32}, {}),
            ("complex64", True, 2, "Laplace", 3, {"dtype": np.complex64}, {}),
            ("float32-manager", True, 3, "Laplace", 3, {}, {"dtype": np.float32}),
            ("benign-table-options", True, 3, "Laplace", 3, {}, {"use_symmetry": True, "verbose": False}),
            # one disqualifier each
            ("other-pair", False, 2, "Constant", 3, {}, {}),
            ("above-gradient-limit", False, 3, "Laplace-Dx", 15, {}, {}),
            ("above-biharmonic-limit", False, 3, "Biharmonic-Dx", 17, {}, {}),
            ("biharmonic-no-such-axis", False, 2, "Biharmonic-Dz", 3, {}, {}),
            ("biharmonic-build-config", False, 3, "Biharmonic-Dx", 3, {"build_config": _fast_cfg()}, {}),
            (
                "biharmonic-other-axis", False, 3, "Biharmonic-Dx", 3,
                {"sumpy_knl": _same(3, "Biharmonic-Dy")}, {},
            ),
            (
                "biharmonic-other-family", False, 3, "Biharmonic-Dx", 3,
                {"sumpy_knl": _same(3, "Laplace-Dx")}, {},
            ),
            ("above-max-q-order", False, 3, "Laplace", 17, {}, {}),
            ("build-config", False, 3, "Laplace-Dx", 3, {"build_config": _fast_cfg()}, {}),
            ("other-axis", False, 3, "Laplace-Dx", 3, {"sumpy_knl": _same(3, "Laplace-Dz")}, {}),
            ("other-dimension", False, 3, "Laplace", 3, {"sumpy_knl": _same(2, "Laplace")}, {}),
            ("other-family", False, 3, "Laplace", 3, {"sumpy_knl": YukawaKernel(3)}, {}),
            ("kernel-arguments", False, 3, "Laplace", 3, {"kernel_extra_kwargs": {"k": 1.0}}, {}),
            (
                "symmetry-direction", False, 3, "Laplace", 3,
                {"symmetry_source_direction": [1.0, 0.0, 0.0]}, {},
            ),
            ("other-request-option", False, 3, "Laplace", 3, {"mp_dps": 30}, {}),
            ("float16", False, 3, "Laplace", 3, {"dtype": np.float16}, {}),
            ("no-symmetry-reduction", False, 3, "Laplace", 3, {}, {"use_symmetry": False}),
            (
                "other-table-option", False, 3, "Laplace", 3, {},
                {"symmetry_source_direction": [1.0, 0.0, 0.0]},
            ),
        ]
    ],
)
def test_automatic_builder_routing_matrix(
    tmp_path, by_identity, dim, kernel_type, q_order, request_kwargs, manager_kwargs
):
    with NearFieldInteractionTableManager(
        str(tmp_path / "cache.sqlite"), root_extent=1.0, progress_bar=False, **manager_kwargs
    ) as mgr:
        req = TableRequest.from_args(dim, kernel_type, q_order)
        assert mgr._should_use_identity_builder(req, "auto", request_kwargs) is by_identity
        # an explicit Duffy request is never rerouted
        explicit = {k: v for k, v in request_kwargs.items() if k != "identity_config"}
        assert not mgr._should_use_identity_builder(req, "duffy", explicit)


@pytest.mark.parametrize(
    ("dim", "kernel_type"), [(2, "Laplace"), (3, "Laplace"), (3, "Laplace-Dx"), (2, "Biharmonic-Dy"), (3, "Biharmonic-Dx")],
)
def test_auto_builds_the_pairs_own_kernel_like_the_named_request(tmp_path, dim, kernel_type):
    knl = _same(dim, kernel_type)
    tables = {}
    for name, kwargs in (("named", {}), ("kernel", {"sumpy_knl": knl, "kernel_extra_kwargs": {}})):
        # no queue: a Duffy build of either would take the scalar route
        with NearFieldInteractionTableManager(
            str(tmp_path / f"{name}.sqlite"), root_extent=1.0, progress_bar=False
        ) as mgr:
            table, recomputed = mgr.get_table(dim, kernel_type, 2, **kwargs)
            assert recomputed is True
            assert table.provenance_method == "identity"
            assert table.integral_knl == knl
            # the record serves both spellings of the request
            for again in ({}, {"sumpy_knl": knl}, {"build_config": None, "sumpy_knl": None}):
                loaded, recomputed = mgr.get_table(dim, kernel_type, 2, **again)
                assert recomputed is False
                assert loaded.integral_knl == knl
                np.testing.assert_array_equal(loaded.data, table.data)
        tables[name] = table
    for got, want in zip(
        tables["kernel"].get_reduced_table_data(),
        tables["named"].get_reduced_table_data(),
        strict=True,
    ):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("builder", ["auto", "identity"])
@pytest.mark.parametrize(
    ("dim", "kernel_type", "dtype"),
    [
        (3, "Laplace-Dx", np.float32),
        (3, "Laplace-Dx", np.complex64),
        (3, "Laplace-Dx", np.complex128),
        (3, "Biharmonic-Dz", np.float32),
        (2, "Biharmonic-Dy", np.float32),
    ],
)
def test_identity_tables_of_other_dtypes_are_casts_of_the_float64_table(
    tmp_path, dim, kernel_type, dtype, builder
):
    from volumential.tables.identity import build_identity_table, register_identity_table

    q = 2
    ref, _ = build_identity_table(dim, kernel_type, q)
    ids, values = ref.get_reduced_table_data()

    def check(table):
        got_ids, got = table.get_reduced_table_data()
        assert table.provenance_method == "identity"
        assert got.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(got_ids, ids)
        np.testing.assert_array_equal(got, values.astype(dtype))

    path = str(tmp_path / "request.sqlite")
    with NearFieldInteractionTableManager(path, root_extent=1.0, progress_bar=False) as mgr:
        table, recomputed = mgr.get_table(dim, kernel_type, q, builder=builder, dtype=dtype)
        assert recomputed is True
        check(table)
        table, recomputed = mgr.get_table(dim, kernel_type, q, builder=builder, dtype=dtype)
        assert recomputed is False
        check(table)
        # the record keeps double precision, so it serves a later float64
        # request with the bits of the build
        table, recomputed = mgr.get_table(dim, kernel_type, q, builder=builder)
        assert recomputed is False
        assert table.dtype == np.float64
        np.testing.assert_array_equal(table.get_reduced_table_data()[1], values)

    # a manager of that dtype casts the same record, writable or not, in a
    # parallel load and after an explicit registration
    for read_only in (False, True):
        with NearFieldInteractionTableManager(
            path, root_extent=1.0, dtype=dtype, read_only=read_only, progress_bar=False
        ) as mgr:
            table, recomputed = mgr.get_table(dim, kernel_type, q, builder=builder)
            assert recomputed is False
            check(table)
            (table,) = mgr.load_saved_tables_parallel(
                [TableRequest.from_args(dim, kernel_type, q)], builder=builder
            )
            check(table)
    with NearFieldInteractionTableManager(
        str(tmp_path / "registered.sqlite"), root_extent=1.0, dtype=dtype, progress_bar=False
    ) as mgr:
        register_identity_table(mgr, dim, kernel_type, q)
        table, recomputed = mgr.get_table(dim, kernel_type, q, builder=builder)
        assert recomputed is False
        check(table)


def test_an_identity_table_beyond_the_range_of_float32_is_refused(tmp_path):
    with NearFieldInteractionTableManager(
        str(tmp_path / "cache.sqlite"), root_extent=1e30, progress_bar=False
    ) as mgr:
        # the potential's entries scale with the box area, about 1e59 here
        with pytest.raises(ValueError, match="exceed the range of dtype float32"):
            mgr.get_table(3, "Laplace", 1, dtype=np.float32)
        table, recomputed = mgr.get_table(3, "Laplace", 1)
        assert recomputed is False
        assert np.all(np.isfinite(table.get_reduced_table_data()[1]))
        with pytest.raises(KeyError, match="exceed the range of float32"):
            mgr.load_saved_table(3, "Laplace", 1, dtype=np.float32)


def test_a_float64_record_is_cast_only_for_a_request_the_identity_builds(tmp_path):
    from volumential.tables.identity import register_identity_table

    with NearFieldInteractionTableManager(
        str(tmp_path / "cache.sqlite"), root_extent=1.0, progress_bar=False
    ) as mgr:
        mgr.get_table(3, "Laplace", 1)
        mgr.load_saved_table(3, "Laplace", 1, dtype=np.float32)
        for kwargs in (
            # another kernel's table, or a dtype the identity does not cast to
            {"dtype": np.float32, "sumpy_knl": _same(3, "Laplace-Dx")},
            {"dtype": np.float16},
        ):
            with pytest.raises(KeyError, match="cannot be safely cast"):
                mgr.load_saved_table(3, "Laplace", 1, **kwargs)
        # a manager whose lookups do not cast the record cannot register it
        with NearFieldInteractionTableManager(
            str(tmp_path / "other.sqlite"), root_extent=1.0, dtype=np.float32,
            use_symmetry=False, progress_bar=False,
        ) as other:
            with pytest.raises(ValueError, match="cannot be safely represented"):
                register_identity_table(other, 3, "Laplace", 1)
            assert _slot_record(other, 3, "Laplace", 1) is None
        with pytest.raises(ValueError, match="are not cast to"):
            mgr.get_table(3, "Laplace", 2, builder="identity", dtype=np.float16)


# }}}
