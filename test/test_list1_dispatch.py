# SPDX-License-Identifier: MIT
"""Both wranglers run List 1 through :mod:`volumential.wranglers.list1_dispatch`.

The table-driven List 1 body used to be written out twice, once per backend.
These tests pin what each backend still does on its own: which tables and
keyword arguments it hands to the shared core, where the table extent and
starting level come from, and the steps it takes before and after the core.
The core keeps the List 1 evaluator on the wrangler between calls.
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


def test_scaling_policy_helpers_and_backend_validation():
    from volumential.wranglers.kernel_symmetry import (
        get_kernel_scaling_policy,
        scaling_power_and_log_flag,
    )
    from volumential.wranglers.list1_dispatch import apply_list1_tables

    knl = _kernel()
    p_single = get_kernel_scaling_policy(knl, 1, {})
    assert p_single.mode == "canonical_single_table"
    assert scaling_power_and_log_flag(knl, 1, {}) == (2, True)

    p_multi = get_kernel_scaling_policy(knl, 3, {})
    assert p_multi.mode == "per_level_tables"
    assert scaling_power_and_log_flag(knl, 3, {}) == (0, False)

    with pytest.raises(ValueError, match="list1_backend"):
        apply_list1_tables(
            SimpleNamespace(),
            queue=None,
            tree=None,
            out_pot=None,
            out_kernel=knl,
            near_field_tables=[],
            list1_extra_kwargs={"list1_backend": "csr"},
            table_root_extent=1.0,
            table_starting_level=0,
            target_boxes=None,
            neighbor_source_boxes_starts=None,
            neighbor_source_boxes_lists=None,
            mode_coefs=None,
        )


# vim: filetype=pyopencl:foldmethod=marker
