"""Both wranglers run List 1 through :mod:`volumential.wranglers.list1_dispatch`.

The table-driven List 1 body used to be written out twice, once per backend.
These tests pin what each backend still does on its own: which tables and
keyword arguments it hands to the shared core, where the table extent and
starting level come from, and the steps it takes before and after the core.
The core keeps the List 1 evaluator on the wrangler between calls.
"""

__copyright__ = "Copyright (C) 2026 Xiaoyu Wei"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import pyopencl as cl
import pyopencl.array as cla


class _RecordingCore:
    """Stands in for ``apply_list1_tables``; records the call, adds one."""

    def __init__(self):
        self.calls = []

    def __call__(self, wrangler, **kwargs):
        self.calls.append((wrangler, kwargs))
        out_pot = kwargs["out_pot"]
        out_pot += 1
        return out_pot, "event"


def _kernel():
    from sumpy.kernel import LaplaceKernel

    return LaplaceKernel(2)


def test_sumpy_backend_hands_its_tables_and_overrides_to_the_core(monkeypatch):
    from volumential.wranglers import sumpy_backend

    core = _RecordingCore()
    monkeypatch.setattr(sumpy_backend, "apply_list1_tables", core)

    knl = _kernel()
    own_tables = [
        SimpleNamespace(source_box_extent=0.5),
        SimpleNamespace(source_box_extent=0.25),
    ]
    stub = SimpleNamespace(
        queue=object(),
        tree=SimpleNamespace(root_extent=4.0),
        near_field_table={repr(knl): own_tables},
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    method = sumpy_backend.FPNDSumpyExpansionWrangler.eval_direct_single_out_kernel
    boxes = (np.arange(3), np.arange(4), np.arange(5))
    mode_coefs = np.ones(2)

    out_pot = np.zeros(2)
    result, event = method(stub, out_pot, knl, *boxes, mode_coefs)
    assert result is out_pot
    assert event == "event"
    np.testing.assert_array_equal(result, 1)

    wrangler, kwargs = core.calls[-1]
    assert wrangler is stub
    assert kwargs["queue"] is stub.queue
    assert kwargs["tree"] is stub.tree
    assert kwargs["out_kernel"] is knl
    assert kwargs["near_field_tables"] is own_tables
    assert kwargs["list1_extra_kwargs"] is stub.list1_extra_kwargs
    assert kwargs["table_root_extent"] == 0.5
    assert kwargs["table_starting_level"] == 3
    assert kwargs["target_boxes"] is boxes[0]
    assert kwargs["neighbor_source_boxes_starts"] is boxes[1]
    assert kwargs["neighbor_source_boxes_lists"] is boxes[2]
    assert kwargs["mode_coefs"] is mode_coefs

    # Per-call overrides, as the Helmholtz split correction passes them: the
    # extent and starting level follow the first override table.
    override_tables = [SimpleNamespace(source_box_extent=1.0)]
    override_kwargs = {"kernel_displacement_code": "0.0"}
    method(
        stub, np.zeros(2), knl, *boxes, mode_coefs,
        near_field_tables=override_tables,
        list1_extra_kwargs=override_kwargs,
    )
    _, kwargs = core.calls[-1]
    assert kwargs["near_field_tables"] is override_tables
    assert kwargs["list1_extra_kwargs"] is override_kwargs
    assert kwargs["table_root_extent"] == 1.0
    assert kwargs["table_starting_level"] == 2


@pytest.mark.parametrize("output_on_device", [False, True])
def test_fmmlib_backend_moves_inputs_and_scales_the_result(
    monkeypatch, ctx_factory, output_on_device
):
    from volumential.wranglers import fmmlib_backend

    core = _RecordingCore()
    monkeypatch.setattr(fmmlib_backend, "apply_list1_tables", core)

    queue = cl.CommandQueue(ctx_factory())
    knl = _kernel()
    tables = [SimpleNamespace(source_box_extent=0.5)]
    stub = SimpleNamespace(
        queue=queue,
        device_tree=object(),
        near_field_table={repr(knl): tables},
        list1_extra_kwargs={"infer_kernel_scaling": True},
        root_table_source_box_extent=0.75,
        table_starting_level=4,
        get_scale_factor=lambda: 2.0,
    )
    method = fmmlib_backend.FPNDFMMLibExpansionWrangler.eval_direct_single_out_kernel

    out_pot = np.full(3, 3.0)
    if output_on_device:
        out_pot = cla.to_device(queue, out_pot)
    boxes = (
        np.arange(3, dtype=np.int32),
        np.arange(4, dtype=np.int32),
        np.arange(5, dtype=np.int32),
    )
    mode_coefs = np.ones(3)
    result, event = method(stub, out_pot, knl, *boxes, mode_coefs)

    assert event == "event"
    assert isinstance(result, cla.Array) is output_on_device
    host_result = result.get(queue) if output_on_device else result
    np.testing.assert_array_equal(host_result, 2.0)

    wrangler, kwargs = core.calls[-1]
    assert wrangler is stub
    assert kwargs["queue"] is queue
    assert kwargs["tree"] is stub.device_tree
    assert kwargs["near_field_tables"] is tables
    assert kwargs["list1_extra_kwargs"] is stub.list1_extra_kwargs
    assert kwargs["table_root_extent"] == 0.75
    assert kwargs["table_starting_level"] == 4
    for name, host in zip(
        (
            "target_boxes",
            "neighbor_source_boxes_starts",
            "neighbor_source_boxes_lists",
        ),
        boxes,
        strict=True,
    ):
        assert isinstance(kwargs[name], cla.Array)
        np.testing.assert_array_equal(kwargs[name].get(queue), host)
    assert isinstance(kwargs["mode_coefs"], cla.Array)
    assert isinstance(kwargs["out_pot"], cla.Array)


@pytest.mark.parametrize(
    ("configured", "is_complex", "expected"),
    [
        (np.float64, False, np.float64),
        (np.float32, False, np.float32),
        (np.complex128, False, np.float64),
        (np.complex64, False, np.float32),
        (np.float64, True, np.complex128),
        (np.float32, True, np.complex64),
        (np.complex128, True, np.complex128),
        (np.complex64, True, np.complex64),
    ],
)
def test_list1_eval_dtype(configured, is_complex, expected):
    from volumential.wranglers.list1_dispatch import _list1_eval_dtype

    knl = SimpleNamespace(is_complex_valued=is_complex)
    assert np.dtype(_list1_eval_dtype(configured, knl)) == np.dtype(expected)


def test_core_keeps_the_wranglers_list1_evaluator():
    from volumential.list1 import NearFieldFromCSR
    from volumential.wranglers.list1_dispatch import _get_list1_evaluator

    wrangler = SimpleNamespace(potential_kind=1)
    shapes = {"n_tables": 1, "n_q_points": 4, "n_table_entries": 10, "n_cases": 9}

    first = _get_list1_evaluator(wrangler, _kernel(), dict(shapes), {})
    assert isinstance(first, NearFieldFromCSR)
    assert first.potential_kind == 1
    # The same inputs on the same wrangler give the same evaluator back, so
    # its kernel, executors and level check survive between calls.
    assert _get_list1_evaluator(wrangler, _kernel(), dict(shapes), {}) is first
    assert list(wrangler._list1_evaluators.values()) == [first]

    # Other keyword arguments, or another wrangler, build their own.
    other = _get_list1_evaluator(
        wrangler, _kernel(), dict(shapes), {"case_encoding_warn_tol": 1e-3}
    )
    assert other is not first
    assert len(wrangler._list1_evaluators) == 2
    assert (
        _get_list1_evaluator(
            SimpleNamespace(potential_kind=1), _kernel(), dict(shapes), {}
        )
        is not first
    )


# vim: filetype=pyopencl:foldmethod=marker
