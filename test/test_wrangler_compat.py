# SPDX-License-Identifier: MIT
"""Compatibility, MRO, event-chaining, and timing guards for volumential.fmm."""

import inspect
from math import isnan
from types import SimpleNamespace

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import pytest
from sumpy.fmm import SumpyTreeIndependentDataForWrangler
from sumpy.kernel import LaplaceKernel

import volumential.fmm as wr
import volumential.mesh.meshgen as box_layout
from volumential._runtime.device import SumpyTimingFuture
from volumential.fmm.driver import ExpansionWranglerInterface


def test_wranglers_public_api():
    for name in wr.__all__:
        assert hasattr(wr, name)

    assert issubclass(wr.FPNDExpansionWrangler, wr.FPNDSumpyExpansionWrangler)
    assert issubclass(wr.FPNDTreeIndependentDataForWrangler, wr.FPNDSumpyTreeIndependentDataForWrangler)
    assert issubclass(wr.FPNDSumpyExpansionWrangler, wr.NearFieldPayloadCacheMixin)
    assert issubclass(wr.FPNDFMMLibExpansionWrangler, wr.NearFieldPayloadCacheMixin)
    assert issubclass(wr.FPNDFMMLibExpansionWrangler, wr.FMMLibBatchedStagesMixin)
    assert wr.FPNDSumpyExpansionWrangler._get_cached_nearfield_payload is wr.FPNDFMMLibExpansionWrangler._get_cached_nearfield_payload


def test_mro_ordering_and_no_mixin_collisions():
    for cls in (wr.FPNDSumpyExpansionWrangler, wr.FPNDFMMLibExpansionWrangler):
        mro = cls.__mro__
        backend_base = [c for c in mro[1:] if c.__module__.startswith(("sumpy.", "boxtree."))]
        assert backend_base and mro.index(ExpansionWranglerInterface) < mro.index(backend_base[0])
        for pos, entry in enumerate(mro):
            if not entry.__name__.endswith("Mixin"):
                continue
            for name in vars(entry):
                if name.startswith("__"):
                    continue
                others = [o.__name__ for i, o in enumerate(mro) if i != pos and name in vars(o)]
                assert not others, f"{cls.__name__}.{name} collides with {others}"


def test_patching_box_layout_validator_and_fft_plan_hook(monkeypatch):
    calls = []
    monkeypatch.setattr(box_layout, "_validate_table_box_particle_layout", lambda q, t, tb, sb, nq: calls.append(int(nq)))
    boxes = np.array([0, 1], dtype=np.int32)
    box_layout._validate_table_box_particle_layout_cached(None, object(), boxes, boxes, 16, None)
    assert calls == [16]

    assert wr.FPNDSumpyTreeIndependentDataForWrangler.opencl_fft_app is SumpyTreeIndependentDataForWrangler.opencl_fft_app
    inspect.signature(wr.FPNDSumpyTreeIndependentDataForWrangler.opencl_fft_app).bind(
        object(), shape=(4,), dtype=np.dtype(np.complex128), inverse=False
    )


def test_sumpy_timing_future_events_markers_and_unprofiled():
    waited = []
    cmd = lambda name, s, e: SimpleNamespace(wait=lambda: waited.append(name), profile=SimpleNamespace(start=s, end=e))  # noqa: E731
    queue = SimpleNamespace(properties=cl.command_queue_properties.PROFILING_ENABLE)

    evts = [cmd("e1", 100, 1100), cmd("e2", 700, 1700)]
    assert SumpyTimingFuture(queue, evts)() == pytest.approx(2e-6)
    assert isnan(SumpyTimingFuture(queue, [])())

    start, end, mid = cmd("s", 1000, 1010), cmd("e", 5990, 6000), cmd("m", 2000, 2500)
    waited.clear()
    assert SumpyTimingFuture(queue, [mid], markers=(start, end))() == pytest.approx(5e-6)
    assert waited == ["m", "s", "e"]
    assert SumpyTimingFuture(queue, [], markers=(start, end))() == pytest.approx(5e-6)

    queue.properties = 0
    assert isnan(SumpyTimingFuture(queue, evts)())
    assert isnan(SumpyTimingFuture(queue, [], markers=(start, end))())
    with pytest.raises(ValueError):
        SumpyTimingFuture(queue, [], markers=(start,))

    class _NotAvail(cl.Error):
        code = cl.status_code.PROFILING_INFO_NOT_AVAILABLE
        def __init__(self): Exception.__init__(self, "profiling info not available")

    class _Unprof:
        def wait(self): pass
        @property
        def profile(self): raise _NotAvail

    queue.properties = cl.command_queue_properties.PROFILING_ENABLE
    assert isnan(SumpyTimingFuture(queue, [], markers=(_Unprof(), _Unprof()))())


def test_list1_chains_events_without_finishing_queue(ctx_factory, monkeypatch):
    import loopty.backends.compiled as loopty_compiled
    from loopty import Schedule

    from volumential.tables.list1 import (
        GroupedOrbitMatrices,
        build_list1_loopy_plan,
        execute_list1_loopy,
        upload_grouped_orbit_matrices,
    )

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    n_q = 4
    orbit_data = GroupedOrbitMatrices(
        canonical_matrices=np.eye(n_q, dtype=np.float64).reshape(1, 1, n_q, n_q),
        case_to_orbit=np.zeros(1, dtype=np.int32),
        case_fwd_perm=np.arange(n_q, dtype=np.int32).reshape(1, n_q),
        case_inv_perm=np.arange(n_q, dtype=np.int32).reshape(1, n_q),
        case_sign=np.ones(1, dtype=np.int8),
        mode_nmlz=np.ones((1, n_q), dtype=np.float64),
        exterior_mode_nmlz=np.zeros((1, n_q), dtype=np.float64),
        case_indices=np.zeros(1, dtype=np.int32),
        encoding_base=1,
        encoding_shift=0,
        n_q_points=n_q,
        n_tables=1,
        dim=2,
    )
    orbit_dev = upload_grouped_orbit_matrices(queue, orbit_data)
    plan = build_list1_loopy_plan(
        queue=queue,
        orbit_data=orbit_data,
        box_centers=np.zeros((2, 1), dtype=np.float64),
        box_levels=np.zeros(1, dtype=np.int32),
        box_target_starts=np.array([0], dtype=np.int32),
        box_target_counts=np.array([n_q], dtype=np.int32),
        particle_local_ids=np.arange(n_q, dtype=np.int32),
        target_boxes=np.zeros(1, dtype=np.int32),
        neighbor_source_boxes_starts=np.array([0, 1], dtype=np.int32),
        neighbor_source_boxes_lists=np.array([0], dtype=np.int32),
        root_extent=1.0,
        table_root_extent=1.0,
        table_starting_level=0,
        case_encoding_bias=1.0e-10,
        scaling_power=0,
        has_log_disp=False,
        per_level_tables=False,
        potential_kind=1,
    )
    assert plan is not None
    result = cla.zeros(queue, n_q, dtype=np.float64)
    coefs = cla.to_device(queue, np.arange(1.0, n_q + 1.0))
    dep_evt = cl.enqueue_marker(queue)
    coefs.add_event(dep_evt)

    seen_wait_sets: list[list[cl.Event]] = []
    launch_calls: list[bool] = []
    orig_launch = Schedule.launch
    orig_dedup = loopty_compiled._dedup_events

    def _spy_launch(self, queue, *args, auto_events=True, **kwargs):
        launch_calls.append(bool(auto_events))
        return orig_launch(self, queue, *args, auto_events=auto_events, **kwargs)

    def _spy_dedup(events):
        deduped = orig_dedup(events)
        seen_wait_sets.append(list(deduped or ()))
        return deduped

    def _forbid_finish(*args, **kwargs):
        raise AssertionError("execute_list1_loopy must not call queue.finish()")

    monkeypatch.setattr(Schedule, "launch", _spy_launch)
    for mod in (
        loopty_compiled,
        getattr(loopty_compiled, "core", None),
        getattr(loopty_compiled, "polymorphic", None),
    ):
        if mod is not None and hasattr(mod, "_dedup_events"):
            monkeypatch.setattr(mod, "_dedup_events", _spy_dedup)
    monkeypatch.setattr(cl.CommandQueue, "finish", _forbid_finish)
    out, evt = execute_list1_loopy(
        wrangler=SimpleNamespace(queue=queue),
        queue=queue,
        orbit_data=orbit_data,
        orbit_dev=orbit_dev,
        plan=plan,
        mode_coefs=coefs,
        out_pot=result,
    )
    assert launch_calls and all(launch_calls)
    assert any(dep_evt in wait_set for wait_set in seen_wait_sets)
    assert out is result and evt is not None and evt in result.events
    np.testing.assert_allclose(result.get(queue), np.arange(1.0, n_q + 1.0))


def test_fmmlib_tree_indep_get_wrangler_and_direct_eval(ctx_factory):
    """Exercise FPNDFMMLibTreeIndependentDataForWrangler.get_wrangler and direct_evaluation=True."""
    pytest.importorskip("pyfmmlib")
    from functools import partial
    from sumpy.expansion import DefaultExpansionFactory

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    dim, q_order, nlevels, fmm_order = 2, 2, 2, 6
    mesh = box_layout.MeshGen2D(q_order, nlevels, -0.5, 0.5, queue=queue)
    q_points, q_weights, tree, traversal = box_layout.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
    )

    knl = LaplaceKernel(dim)
    fake_table = SimpleNamespace(
        source_box_extent=1.0, quad_order=q_order, is_built=True
    )
    level_to_order = lambda kernel, kernel_args, tree_, lev: fmm_order  # noqa: E731

    # 1. Exercise get_wrangler with both keyword-aligned and positional arguments.
    tree_indep = wr.FPNDFMMLibTreeIndependentDataForWrangler(
        ctx, None, None, [knl], exclude_self=True
    )
    wr_kw = tree_indep.get_wrangler(
        queue,
        tree,
        np.float64,
        level_to_order,
        near_field_table=[fake_table],
        quad_order=q_order,
        potential_kind=1,
        source_extra_kwargs={},
        kernel_extra_kwargs={},
        traversal=traversal,
        pde_conforming=False,
    )
    assert isinstance(wr_kw, wr.FPNDFMMLibExpansionWrangler)
    assert wr_kw.quad_order == q_order
    assert wr_kw.potential_kind == 1
    assert wr_kw.dtype == np.float64
    assert wr_kw.near_field_table[repr(knl)] == [fake_table]

    wr_pos = tree_indep.get_wrangler(
        queue,
        tree,
        np.float64,
        level_to_order,
        [fake_table],
        q_order,
        1,
        traversal=traversal,
        pde_conforming=False,
    )
    assert isinstance(wr_pos, wr.FPNDFMMLibExpansionWrangler)
    assert wr_pos.quad_order == q_order
    assert wr_pos.dtype == np.float64
    assert wr_pos.near_field_table[repr(knl)] == [fake_table]

    # 2. Verify drive_volume_fmm(..., direct_evaluation=True) works on FMMLib
    #    (which has no tree_indep._setup_actx) and matches Sumpy direct P2P.
    assert not hasattr(tree_indep, "_setup_actx")
    coords = np.array([c.get(queue) for c in q_points])
    rho_host = np.exp(-4.0 * np.sum(coords**2, axis=0))
    weights_host = rho_host * q_weights.get(queue)

    pot_fmmlib = wr.drive_volume_fmm(
        traversal,
        wr_kw,
        weights_host,
        rho_host,
        direct_evaluation=True,
    )

    efac = DefaultExpansionFactory()
    ti_sumpy = wr.FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        partial(efac.get_multipole_expansion_class(knl), knl),
        partial(efac.get_local_expansion_class(knl), knl),
        [knl],
        exclude_self=True,
        queue=queue,
    )
    wr_sumpy = ti_sumpy.get_wrangler(
        queue,
        traversal,
        np.float64,
        level_to_order,
        near_field_table=[fake_table],
        quad_order=q_order,
        pde_conforming=False,
    )
    pot_sumpy = wr.drive_volume_fmm(
        traversal,
        wr_sumpy,
        cla.to_device(queue, weights_host),
        cla.to_device(queue, rho_host),
        direct_evaluation=True,
    )[0].get(queue)

    np.testing.assert_allclose(pot_fmmlib, pot_sumpy, rtol=1e-13, atol=1e-13)


def test_direct_evaluation_rejects_wrangler_without_target_kernels():
    """Non-Sumpy wranglers lacking tree_indep.target_kernels raise a clear error."""

    class _CustomWrangler(ExpansionWranglerInterface):
        dtype = np.float64

    trav = SimpleNamespace(
        tree=SimpleNamespace(nsources=2, ntargets=2, sources_are_targets=True)
    )
    with pytest.raises(NotImplementedError, match=r"tree_indep\.target_kernels"):
        wr.drive_volume_fmm(
            trav,
            _CustomWrangler(),
            np.ones(2),
            np.ones(2),
            direct_evaluation=True,
            reorder_sources=False,
            reorder_potentials=False,
        )


def test_nearfield_payload_cache_boundary_and_vram_hygiene(ctx_factory):
    """NearFieldPayloadCacheMixin lives in Layer-4 fmm._base and uploads no legacy GPU buffers."""
    import volumential.fmm._base as fmm_base
    import volumential.tables as tables_pkg
    from volumential.tables.list1 import (
        GroupedOrbitDeviceData,
        upload_grouped_orbit_matrices,
    )
    from volumential.tables.table import fractional_cell_constant_table

    assert wr.NearFieldPayloadCacheMixin is fmm_base.NearFieldPayloadCacheMixin
    assert not hasattr(tables_pkg, "NearFieldPayloadCacheMixin")
    assert "canon_mats_dev" in GroupedOrbitDeviceData.__dataclass_fields__
    assert "canon_mats_T_dev" in GroupedOrbitDeviceData.__dataclass_fields__

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    table = fractional_cell_constant_table(2, 0.5, 1.0)
    cache = wr.NearFieldPayloadCacheMixin()
    cache._init_nearfield_caches()
    payload = cache._get_cached_nearfield_payload(
        "vram-hygiene", queue, table, [table], np.dtype(np.float64)
    )

    # No eager legacy OpenCL buffers in the cached payload.
    assert not any(k.endswith("_dev") for k in payload)
    assert not any(isinstance(v, cla.Array) for v in payload.values())

    # Uploading canonical-orbit matrices allocates ONLY the single layout
    # optimal for the target device (never both canon_mats_dev and canon_mats_T_dev).
    orbit_data = payload["get_grouped_orbit_matrices"]()
    orbit_cpu = upload_grouped_orbit_matrices(queue, orbit_data, transform="cpu")
    assert orbit_cpu.canon_mats_dev is None
    assert isinstance(orbit_cpu.canon_mats_T_dev, cla.Array)

    orbit_gpu = upload_grouped_orbit_matrices(queue, orbit_data, transform="gpu")
    assert orbit_gpu.canon_mats_T_dev is None
    assert isinstance(orbit_gpu.canon_mats_dev, cla.Array)
