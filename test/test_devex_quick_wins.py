# SPDX-License-Identifier: MIT
"""Tests for DevEx quick wins: NumPy/DOFArray helpers, XDG table cache,
auto-routed identity tables, Biharmonic cache key, MeshGen q_order alias,
build_geometry_info, and VolumePotentialSource parameter validation.
"""

from __future__ import annotations

import os
import tempfile
import warnings

import numpy as np
import pytest

import pyopencl.array as cla
from meshmode.dof_array import DOFArray
from pytential import bind, sym
from sumpy.kernel import (
    AxisTargetDerivative,
    BiharmonicKernel,
    LaplaceKernel,
    YukawaKernel,
)

from volumential import (
    DuffyBuildConfig,
    V,
    VolumePotentialSource,
    create_array_context,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.source import _default_table_cache_dir
from volumential.tables.cache import NearFieldInteractionTableManager


# {{{ 1. VolumePotentialSource NumPy / DOFArray convenience helpers


def test_volume_potential_source_numpy_and_evaluate_helpers(fp64_queue, tmp_path):
    """nodes_numpy, dof_from_numpy, to_numpy, and evaluate match bind(V(...))."""
    actx = create_array_context(fp64_queue)
    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order=3,
        nlevels=2,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=8,
        table_cache_path=tmp_path / "helpers_lap2d.sqlite",
    )

    x, y = vol_src.nodes_numpy()
    assert x.shape == (vol_src.ndofs,)
    assert y.shape == (vol_src.ndofs,)

    f_np = np.exp(-30.0 * (x * x + y * y))
    f_dof = vol_src.dof_from_numpy(f_np)
    assert isinstance(f_dof, DOFArray)
    np.testing.assert_allclose(vol_src.to_numpy(f_dof), f_np, rtol=0.0, atol=0.0)

    # Reference via explicit pytential bind + V
    knl = LaplaceKernel(2)
    u_ref_dof = bind(vol_src, V(knl, sym.var("f")))(actx, f=f_dof)
    u_ref_np = vol_src.to_numpy(u_ref_dof)

    # evaluate() accepts DOFArray, np.ndarray, and cla.Array
    u_from_dof = vol_src.evaluate(knl, f_dof)
    assert isinstance(u_from_dof, DOFArray)
    np.testing.assert_allclose(
        vol_src.to_numpy(u_from_dof), u_ref_np, rtol=1e-14, atol=1e-14
    )

    u_from_np = vol_src.evaluate(knl, f_np, to_numpy=True)
    assert isinstance(u_from_np, np.ndarray)
    np.testing.assert_allclose(u_from_np, u_ref_np, rtol=1e-14, atol=1e-14)

    f_dev = cla.to_device(fp64_queue, np.ascontiguousarray(f_np))
    u_from_dev = vol_src.evaluate(knl, f_dev, to_numpy=True)
    np.testing.assert_allclose(u_from_dev, u_ref_np, rtol=1e-14, atol=1e-14)

    # Parameterized kernel kwargs (e.g. Yukawa lam=...)
    src_dmk = vol_src.copy(backend="box_dmk", dmk_eps=1e-6)
    u_yuk_eval = src_dmk.evaluate(YukawaKernel(2), f_np, lam=2.5, to_numpy=True)
    u_yuk_ref = src_dmk.to_numpy(
        bind(src_dmk, V(YukawaKernel(2), sym.var("f"), lam=sym.var("lam")))(
            actx, f=f_dof, lam=2.5
        )
    )
    np.testing.assert_allclose(u_yuk_eval, u_yuk_ref, rtol=1e-14, atol=1e-14)

    # Shape mismatch raises clear ValueError
    with pytest.raises(ValueError, match=f"Expected {vol_src.ndofs}"):
        vol_src.dof_from_numpy(np.zeros(vol_src.ndofs + 1))
    with pytest.raises(ValueError, match=f"Expected {vol_src.ndofs}"):
        bad_dev = cla.zeros(fp64_queue, vol_src.ndofs + 1, dtype=np.float64)
        vol_src.evaluate(knl, bad_dev)


# }}}


# {{{ 2. User-scoped default SQLite table cache


def test_default_table_cache_dir_xdg_and_fallback(fp64_queue, tmp_path, monkeypatch):
    """Default SQLite cache honors XDG_CACHE_HOME with per-UID temp fallback."""
    xdg_dir = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))

    resolved = _default_table_cache_dir()
    assert resolved == os.path.join(str(xdg_dir), "volumential")
    assert os.path.isdir(resolved)

    actx = create_array_context(fp64_queue)
    vol_src = VolumePotentialSource.from_box(actx, q_order=2, nlevels=2)
    try:
        mgr = vol_src.table_manager
        assert os.path.dirname(mgr.filename) == resolved
        assert os.path.basename(mgr.filename).startswith("volumential_source_nft_re")
    finally:
        if vol_src._table_manager is not None:
            vol_src._table_manager.close()

    # Unwritable XDG_CACHE_HOME falls back to tempfile.gettempdir()/volumential-<uid>
    ro_parent = tmp_path / "blocked_file"
    ro_parent.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("XDG_CACHE_HOME", str(ro_parent))
    fallback = _default_table_cache_dir()
    expected_prefix = (
        f"volumential-{os.getuid()}" if hasattr(os, "getuid") else "volumential"
    )
    assert fallback == os.path.join(tempfile.gettempdir(), expected_prefix)
    assert os.path.isdir(fallback)


# }}}


# {{{ 3. Auto-routed identity tables and Biharmonic cache key


@pytest.mark.parametrize(
    ("dim", "kernel_type", "root_extent", "level"),
    [
        (2, "Laplace", 1.0, 0),
        (2, "Laplace-Dx", 2.0, 0),
        (2, "Biharmonic", 1.0, 1),
        (3, "Laplace", 1.0, 0),
        (3, "Laplace-Dz", 2.0, 0),
        (3, "Biharmonic", 2.0, 1),
        (2, "Biharmonic-Dy", 1.0, 1),
        (3, "Biharmonic-Dx", 2.0, 1),
    ],
)
def test_table_manager_auto_routes_to_identity_without_opencl(
    tmp_path, dim, kernel_type, root_extent, level
):
    """builder='auto' builds supported kernels via identity with no OpenCL queue."""
    db = tmp_path / f"auto_{dim}d_{kernel_type}.sqlite"
    with NearFieldInteractionTableManager(
        str(db), root_extent=root_extent, progress_bar=False
    ) as mgr:
        tbl, recomputed = mgr.get_table(
            dim, kernel_type, q_order=2, source_box_level=level
        )
        assert recomputed is True
        assert tbl.build_method == "ExternalAssembly"
        assert getattr(tbl, "provenance_method", None) == "identity"
        assert mgr.last_compute_timings["builder"] == "identity"

        # Second call is a warm cache hit
        tbl2, recomputed2 = mgr.get_table(
            dim, kernel_type, q_order=2, source_box_level=level
        )
        assert recomputed2 is False
        assert getattr(tbl2, "provenance_method", None) == "identity"
        np.testing.assert_allclose(tbl2.data, tbl.data, rtol=0.0, atol=0.0)


def test_table_manager_builder_explicit_modes_and_validation(fp64_queue, tmp_path):
    """Explicit builder='duffy'/'identity' and build_config overrides work."""
    db = tmp_path / "builder_modes.sqlite"
    fast_cfg = DuffyBuildConfig(regular_quad_order=6, radial_quad_order=21)

    with NearFieldInteractionTableManager(
        str(db), root_extent=1.0, progress_bar=False
    ) as mgr:
        # Passing build_config under builder='auto' stays on Duffy
        tbl_duffy, rec = mgr.get_table(
            2, "Laplace", q_order=2, queue=fp64_queue, build_config=fast_cfg
        )
        assert rec is True
        assert tbl_duffy.build_method == "DuffyRadial"
        assert mgr.last_compute_timings["builder"] == "duffy"

        # Explicit builder='identity' rebuilds the same slot via identity
        tbl_id, rec_id = mgr.get_table(2, "Laplace", q_order=2, builder="identity")
        assert rec_id is True
        assert getattr(tbl_id, "provenance_method", None) == "identity"

        # Explicit builder='duffy' rebuilds via Duffy
        tbl_d2, rec_d2 = mgr.get_table(
            2,
            "Laplace",
            q_order=2,
            queue=fp64_queue,
            builder="duffy",
            build_config=fast_cfg,
        )
        assert rec_d2 is True
        assert tbl_d2.build_method == "DuffyRadial"

        # Validation errors
        with pytest.raises(ValueError, match="Unknown builder"):
            mgr.get_table(2, "Laplace", q_order=2, builder="bogus")
        with pytest.raises(ValueError, match="cannot combine builder='identity'"):
            mgr.get_table(
                2, "Laplace", q_order=2, builder="identity", build_config=fast_cfg
            )
        with pytest.raises(NotImplementedError, match="builder='identity'"):
            mgr.get_table(2, "Constant", q_order=2, builder="identity")


def test_volume_potential_source_biharmonic_uses_canonical_cache_key(
    fp64_queue, tmp_path
):
    """VolumePotentialSource routes BiharmonicKernel to canonical cache slot."""
    actx = create_array_context(fp64_queue)
    cache_path = tmp_path / "biharmonic_source.sqlite"

    for dim in (2, 3):
        vol_src = VolumePotentialSource.from_box(
            actx,
            q_order=2,
            nlevels=2,
            dim=dim,
            table_cache_path=cache_path,
        )
        tbl = vol_src._get_table_for_kernel(
            BiharmonicKernel(dim), {}, fp64_queue
        )
        assert getattr(tbl, "provenance_method", None) == "identity"
        # Confirm it is stored under canonical 'Biharmonic', not repr(...)
        row = vol_src.table_manager.datafile.execute(
            "SELECT kernel_type FROM nearfield_cache WHERE dim=?", (dim,)
        ).fetchall()
        assert [r[0] for r in row] == ["Biharmonic"]


@pytest.mark.parametrize("dim", [2, 3])
def test_volume_potential_source_biharmonic_gradients_use_identity_tables(
    fp64_queue, tmp_path, monkeypatch, dim
):
    """VolumePotentialSource gets a biharmonic gradient table per level."""
    actx = create_array_context(fp64_queue)
    names = [f"Biharmonic-D{a}" for a in "xyz"[:dim]]
    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order=2,
        nlevels=2,
        dim=dim,
        table_cache_path=tmp_path / "biharmonic_gradients.sqlite",
    )
    # an adaptive tree's leaves span levels; the uniform tree has one
    levels = [1, 2]
    monkeypatch.setattr(vol_src, "_active_leaf_level_range", lambda: (1, 2))
    for axis in range(dim):
        knl = AxisTargetDerivative(axis, BiharmonicKernel(dim))
        tables = vol_src._get_table_for_kernel(knl, {}, fp64_queue)
        assert [tbl.source_box_level for tbl in tables] == levels
        for tbl in tables:
            assert tbl.provenance_method == "identity"
            assert tbl.integral_knl == knl
    rows = vol_src.table_manager.datafile.execute(
        "SELECT kernel_type, source_box_level FROM nearfield_cache"
    ).fetchall()
    want = sorted((name, level) for name in names for level in levels)
    assert sorted(map(tuple, rows)) == want


def test_volume_potential_source_reads_older_biharmonic_gradient_records(
    fp64_queue, tmp_path
):
    """A read-only cache written before these names existed is still served."""
    actx = create_array_context(fp64_queue)
    path = tmp_path / "older.sqlite"
    knl = AxisTargetDerivative(0, BiharmonicKernel(2))
    config = DuffyBuildConfig(regular_quad_order=6, radial_quad_order=21)
    level = 1

    def source(manager):
        return VolumePotentialSource.from_box(
            actx, q_order=1, nlevels=2, dim=2, table_manager=manager
        )

    with NearFieldInteractionTableManager(
        str(path), root_extent=1.0, progress_bar=False
    ) as mgr:
        # the slot earlier versions stored this kernel's Duffy table in
        mgr.get_table(
            2,
            repr(knl),
            1,
            source_box_level=level,
            sumpy_knl=knl,
            queue=fp64_queue,
            build_config=config,
        )
    with NearFieldInteractionTableManager(
        str(path), root_extent=1.0, read_only=True, progress_bar=False
    ) as mgr:
        with pytest.warns(RuntimeWarning, match="earlier version"):
            table = source(mgr)._get_table_for_kernel(knl, {}, fp64_queue)
        assert table.build_method == "DuffyRadial"
    with NearFieldInteractionTableManager(
        str(path), root_extent=1.0, progress_bar=False
    ) as mgr, warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        table = source(mgr)._get_table_for_kernel(knl, {}, fp64_queue)
        assert table.provenance_method == "identity"
    # with the new record there, a read-only cache serves it
    with NearFieldInteractionTableManager(
        str(path), root_extent=1.0, read_only=True, progress_bar=False
    ) as mgr, warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        table = source(mgr)._get_table_for_kernel(knl, {}, fp64_queue)
        assert table.provenance_method == "identity"
    # but not to a source whose build_config asks for the older record
    with NearFieldInteractionTableManager(
        str(path), root_extent=1.0, read_only=True, progress_bar=False
    ) as mgr:
        configured = VolumePotentialSource.from_box(
            actx, q_order=1, nlevels=2, dim=2, table_manager=mgr,
            build_config=config,
        )
        with pytest.warns(RuntimeWarning, match="earlier version"):
            table = configured._get_table_for_kernel(knl, {}, fp64_queue)
        assert table.build_method == "DuffyRadial"


def test_volume_potential_source_biharmonic_gradients_keep_double_precision(
    fp64_queue, tmp_path
):
    """A double precision source gets float64 tables from a float32 manager."""
    actx = create_array_context(fp64_queue)
    path = tmp_path / "single.sqlite"
    knl = AxisTargetDerivative(0, BiharmonicKernel(2))
    config = DuffyBuildConfig(regular_quad_order=6, radial_quad_order=21)
    with NearFieldInteractionTableManager(
        str(path), root_extent=1.0, progress_bar=False
    ) as mgr:
        mgr.get_table(
            2, repr(knl), 1, source_box_level=1, sumpy_knl=knl,
            queue=fp64_queue, build_config=config,
        )
    # the older float64 record first, then the table built under the new name
    for read_only in (True, False):
        with NearFieldInteractionTableManager(
            str(path), root_extent=1.0, read_only=read_only, progress_bar=False,
            dtype=np.float32,
        ) as mgr, warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            src = VolumePotentialSource.from_box(
                actx, q_order=1, nlevels=2, dim=2, table_manager=mgr
            )
            table = src._get_table_for_kernel(knl, {}, fp64_queue)
        assert table.data.dtype == np.float64
        assert (table.build_method == "DuffyRadial") == read_only


def test_volume_potential_source_3d_gradients_use_identity_tables(
    fp64_queue, tmp_path
):
    """VolumePotentialSource gets the 3D Laplace gradient tables by the identity."""
    actx = create_array_context(fp64_queue)
    kwargs = {"q_order": 2, "nlevels": 2, "dim": 3}
    vol_src = VolumePotentialSource.from_box(
        actx, table_cache_path=tmp_path / "gradient_source.sqlite", **kwargs
    )
    for axis in range(3):
        knl = AxisTargetDerivative(axis, LaplaceKernel(3))
        tbl = vol_src._get_table_for_kernel(knl, {}, fp64_queue)
        assert getattr(tbl, "provenance_method", None) == "identity"
        assert tbl.integral_knl == knl

    # a source with a build_config asks for Duffy quadrature
    duffy_src = VolumePotentialSource.from_box(
        actx, table_cache_path=tmp_path / "gradient_source_duffy.sqlite",
        build_config=DuffyBuildConfig(regular_quad_order=6, radial_quad_order=21),
        **kwargs,
    )
    tbl = duffy_src._get_table_for_kernel(
        AxisTargetDerivative(0, LaplaceKernel(3)), {}, fp64_queue
    )
    assert tbl.build_method == "DuffyRadial"


# }}}


# {{{ 4. MeshGenBase q_order alias, build_geometry_info, and source validation


def test_meshgen_q_order_alias_and_build_geometry_info(fp64_queue):
    """MeshGenBase accepts q_order= and build_geometry_info works cleanly."""
    ctx = fp64_queue.context
    for dim, cls in ((2, MeshGen2D), (3, MeshGen3D)):
        mesh = cls(q_order=3, nlevels=2, a=-0.5, b=0.5, queue=fp64_queue)
        assert mesh.degree == 3
        assert mesh.q_order == 3
        pts, wts, tree, trav = build_geometry_info(ctx, fp64_queue, dim, 3, mesh)
        assert len(pts) == dim
        assert wts.size == tree.nsources
        assert trav is not None

    with pytest.raises(TypeError, match="both 'degree' and 'q_order'"):
        MeshGen2D(3, 2, q_order=3, queue=fp64_queue)
    with pytest.raises(TypeError, match="missing required argument"):
        MeshGen2D(nlevels=2, queue=fp64_queue)


def test_volume_potential_source_eager_validation_and_warnings(fp64_queue):
    """Eager dmk_eps validation and clean warnings for incompatible parameters."""
    actx = create_array_context(fp64_queue)

    # Eager dmk_eps errors
    with pytest.raises(ValueError, match="dmk_eps must be finite and positive"):
        VolumePotentialSource.from_box(actx, q_order=2, nlevels=2, dmk_eps=0.0)
    with pytest.raises(ValueError, match="dmk_eps must be finite and positive"):
        VolumePotentialSource.from_box(actx, q_order=2, nlevels=2, dmk_eps=-1e-6)
    with pytest.raises(ValueError, match="requires dmk_eps in"):
        VolumePotentialSource.from_box(
            actx, q_order=2, nlevels=2, backend="flatiron_bdmk", dmk_eps=1e-14
        )
    with pytest.raises(ValueError, match="requires dmk_eps in"):
        VolumePotentialSource.from_box(
            actx, q_order=2, nlevels=2, backend="bdmk", dmk_eps=1.0
        )

    # Unknown extra_kwargs key emits UserWarning
    with pytest.warns(UserWarning, match="does not use extra_kwargs keys"):
        VolumePotentialSource.from_box(
            actx,
            q_order=2,
            nlevels=2,
            backend="dmk",
            extra_kwargs={"unused_key": 42},
        )

    # fmm_order on DMK backend emits UserWarning
    with pytest.warns(UserWarning, match="ignores fmm_order"):
        VolumePotentialSource.from_box(
            actx, q_order=2, nlevels=2, backend="box_dmk", fmm_order=10
        )

    # Explicit dmk_eps on sumpy backend emits UserWarning
    with pytest.warns(UserWarning, match="ignores dmk_eps"):
        VolumePotentialSource.from_box(
            actx, q_order=2, nlevels=2, backend="sumpy", dmk_eps=1e-6
        )

    # copy() switching backends without explicit incompatible args emits NO warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        src_fmm = VolumePotentialSource.from_box(
            actx, q_order=2, nlevels=2, backend="sumpy", fmm_order=8
        )
        src_dmk = src_fmm.copy(backend="box_dmk", dmk_eps=1e-7)
        _ = src_dmk.copy(backend="sumpy", fmm_order=10)
    assert not caught, (
        f"Unexpected warnings during copy(): {[str(w.message) for w in caught]}"
    )


# }}}
