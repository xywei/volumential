# SPDX-License-Identifier: MIT
"""Compatibility, MRO, event-chaining, and timing guards for volumential.wranglers."""

import inspect
from math import isnan
from types import SimpleNamespace

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import pytest
from sumpy.fmm import SumpyTreeIndependentDataForWrangler
from sumpy.kernel import LaplaceKernel

import volumential.wranglers as wr
import volumential.wranglers.box_layout as box_layout
from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
from volumential.list1 import NearFieldFromCSR
from volumential.wranglers.timing import SumpyTimingFuture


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


def test_list1_chains_events_without_finishing_queue(monkeypatch):
    class _DevArr:
        def __init__(self, evt): self.events = [evt]
        def __len__(self): return 1
        def add_event(self, evt): self.events.append(evt)

    monkeypatch.setattr(cla, "Array", _DevArr)
    ev = NearFieldFromCSR(LaplaceKernel(2), {"n_tables": 2, "n_table_entries": 1, "n_q_points": 1})
    in_r, out_r, rec_r, ext_r, done = (object() for _ in range(5))
    result, queue = _DevArr(out_r), SimpleNamespace(context=object())

    def _exec(q, *, wait_for, **kw):
        assert q is queue and kw["result"] is result
        assert set(wait_for) == {in_r, out_r, rec_r, ext_r}
        return done, {"result": result}

    monkeypatch.setattr(ev, "get_cached_optimized_kernel", lambda: SimpleNamespace(default_entrypoint=SimpleNamespace(arg_dict={}), executor=lambda ctx: _exec))
    keys = (
        "box_centers", "box_levels", "box_source_counts_nonchild", "box_source_starts",
        "box_target_counts_nonchild", "box_target_starts", "case_indices",
        "mode_nmlz_combined", "exterior_mode_nmlz_combined", "mode_qpoint_map",
        "mode_case_map", "mode_case_scale", "table_entry_ids", "table_entry_scales",
        "neighbor_source_boxes_starts", "neighbor_source_boxes_lists", "mode_coefs",
        "table_data_combined", "target_boxes", "source_mode_ids", "target_point_ids",
    )
    arrays = dict.fromkeys(keys, _DevArr(in_r))
    arrays["mode_qpoint_map"] = _DevArr(rec_r)
    out, evt = ev(queue, result=result, wait_for=[ext_r], root_extent=1, table_root_extent=1, table_starting_level=0, encoding_base=1, encoding_shift=0, **arrays)
    assert out is result and evt is done and result.events == [out_r, done]
