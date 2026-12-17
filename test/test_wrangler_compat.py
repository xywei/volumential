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
    import loopty.compiled as loopty_compiled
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
    monkeypatch.setattr(loopty_compiled, "_dedup_events", _spy_dedup)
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
