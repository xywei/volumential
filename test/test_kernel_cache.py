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

__doc__ = """Tests for :class:`volumential.kernel_cache.KernelCacheWrapper`.

The wrapper reads Volumential's caching and optimization switches together
with sumpy's at call time, stores kernels in :data:`volumential.code_cache`,
and keys the kernels split over host cores on the core count they were split
for.
"""

import numpy as np
import pytest

import loopy as lp
import pymbolic as pmbl
import pyopencl as cl
import sumpy

import volumential
from volumential import box_operators, expression_eval, kernel_cache
from volumential.expression_eval import ScalarFieldExpressionEvaluation
from volumential.kernel_cache import KernelCacheWrapper


# {{{ helpers


class _RecordingCache:
    """Stand-in for a persistent dict that records every read and write."""

    def __init__(self):
        self.entries = {}
        self.reads = []
        self.writes = []

    def __getitem__(self, key):
        self.reads.append(key)
        return self.entries[key]

    def store_if_not_present(self, key, value):
        self.writes.append(key)
        self.entries.setdefault(key, value)


class _ForbiddenCache:
    """Stand-in for sumpy's code cache, which the wrapper must not use."""

    def __getitem__(self, key):
        raise AssertionError("sumpy's code cache was read")

    def store_if_not_present(self, key, value):
        raise AssertionError("sumpy's code cache was written")


class _StubKernel(KernelCacheWrapper):
    """Kernel wrapper whose kernels are plain values, so nothing compiles."""

    def __init__(self):
        self.name = "StubKernel"
        self.built = []

    def get_cache_key(self):
        return ("StubKernel", "test-only")

    def get_kernel(self):
        self.built.append("get_kernel")
        return "plain kernel"

    def get_optimized_kernel(self, **kwargs):
        self.built.append("get_optimized_kernel")
        return ("optimized kernel", tuple(sorted(kwargs.items())))


class _KernelRequestedError(Exception):
    pass


@pytest.fixture
def code_cache(monkeypatch):
    """Turn every switch on and give Volumential a recording code cache."""
    cache = _RecordingCache()
    monkeypatch.setattr(volumential, "code_cache", cache)
    monkeypatch.setattr(sumpy, "code_cache", _ForbiddenCache())
    for module in (volumential, sumpy):
        monkeypatch.setattr(module, "CACHING_ENABLED", True)
        monkeypatch.setattr(module, "OPT_ENABLED", True)
    return cache


# }}} End helpers

# {{{ caching switches


def test_kernels_are_stored_in_the_volumential_code_cache(code_cache):
    first = _StubKernel()
    knl = first.get_cached_optimized_kernel(ncpus=3)

    assert first.built == ["get_optimized_kernel"]
    assert len(code_cache.writes) == 1

    second = _StubKernel()
    assert second.get_cached_optimized_kernel(ncpus=3) == knl
    assert second.built == []
    assert code_cache.reads[-1] == code_cache.writes[0]


def test_cache_mode_off_neither_reads_nor_writes_the_code_cache(code_cache):
    stub = _StubKernel()
    with volumential.CacheMode(False):
        knl = stub.get_cached_optimized_kernel(ncpus=3)

    assert knl == ("optimized kernel", (("ncpus", 3),))
    assert stub.built == ["get_optimized_kernel"]
    assert code_cache.reads == []
    assert code_cache.writes == []


def test_set_caching_enabled_off_neither_reads_nor_writes(code_cache):
    original = volumential.CACHING_ENABLED
    try:
        volumential.set_caching_enabled(False)
        _StubKernel().get_cached_optimized_kernel()
    finally:
        volumential.set_caching_enabled(original)

    assert code_cache.reads == []
    assert code_cache.writes == []


def test_sumpy_caching_switch_still_turns_the_code_cache_off(
    code_cache, monkeypatch
):
    monkeypatch.setattr(sumpy, "CACHING_ENABLED", False)
    _StubKernel().get_cached_optimized_kernel()

    assert code_cache.reads == []
    assert code_cache.writes == []


# }}} End caching switches

# {{{ optimization switches


def test_optimization_switch_off_routes_to_get_kernel(code_cache):
    original = volumential.OPT_ENABLED
    try:
        volumential.set_optimization_enabled(False)
        plain = _StubKernel()
        assert plain.get_cached_optimized_kernel(ncpus=3) == "plain kernel"
    finally:
        volumential.set_optimization_enabled(original)

    assert plain.built == ["get_kernel"]

    optimized = _StubKernel()
    optimized.get_cached_optimized_kernel(ncpus=3)
    assert optimized.built == ["get_optimized_kernel"]

    # the key records whether the kernel was optimized
    plain_key, optimized_key = code_cache.writes
    assert plain_key[-1] is False
    assert optimized_key[-1] is True
    assert plain_key != optimized_key


def test_sumpy_optimization_switch_still_routes_to_get_kernel(
    code_cache, monkeypatch
):
    monkeypatch.setattr(sumpy, "OPT_ENABLED", False)
    stub = _StubKernel()

    assert stub.get_cached_optimized_kernel() == "plain kernel"
    assert stub.built == ["get_kernel"]


# }}} End optimization switches

# {{{ host core count in the cache key


def test_split_helper_is_shared():
    assert box_operators._split_over_boxes is kernel_cache._split_over_host_cpus


def test_split_helper_matches_a_direct_split():
    evaluator = ScalarFieldExpressionEvaluation(dim=2, expression=pmbl.var("x0"))
    expected = lp.split_iname(
        evaluator.get_kernel(), split_iname="itgt", inner_length=4, inner_tag="g.0"
    )
    assert evaluator.get_optimized_kernel(ncpus=4) == expected

    box_sum = box_operators.BoxSum(2, 3)
    expected = lp.split_iname(
        box_sum.get_kernel(), split_iname="bid", inner_length=4, inner_tag="g.0"
    )
    assert box_sum.get_optimized_kernel(ncpus=4) == expected


def test_scalar_field_eval_cache_key_records_ncpus(code_cache):
    evaluator = ScalarFieldExpressionEvaluation(
        dim=2, expression=pmbl.var("x0") * pmbl.var("x1")
    )
    evaluator.get_cached_optimized_kernel(ncpus=2)
    evaluator.get_cached_optimized_kernel(ncpus=3)

    key_2, key_3 = code_cache.writes
    assert key_2 != key_3
    assert ("ncpus", 2) in key_2
    assert ("ncpus", 3) in key_3


@pytest.mark.parametrize(
    "operator_class",
    [box_operators.BoxSum, box_operators.DiscreteLegendreTransform],
)
def test_box_operator_cache_key_records_ncpus(code_cache, operator_class):
    operator = operator_class(2, 3)
    operator.get_cached_optimized_kernel(ncpus=2)
    operator.get_cached_optimized_kernel(ncpus=3)

    key_2, key_3 = code_cache.writes
    assert key_2 != key_3
    assert ("ncpus", 2) in key_2
    assert ("ncpus", 3) in key_3


def _stop_and_record(requests):
    def get_cached_optimized_kernel(**kwargs):
        requests.append(kwargs)
        raise _KernelRequestedError

    return get_cached_optimized_kernel


def test_scalar_field_eval_call_passes_the_host_core_count(monkeypatch):
    evaluator = ScalarFieldExpressionEvaluation(dim=2, expression=pmbl.var("x0"))
    requests = []
    monkeypatch.setattr(expression_eval, "_host_cpu_count", lambda: 7)
    monkeypatch.setattr(
        evaluator, "get_cached_optimized_kernel", _stop_and_record(requests)
    )

    with pytest.raises(_KernelRequestedError):
        evaluator(None, np.zeros((2, 4)))

    assert requests == [{"ncpus": 7}]


@pytest.mark.parametrize(
    "operator_class",
    [box_operators.BoxSum, box_operators.DiscreteLegendreTransform],
)
def test_box_operator_call_passes_the_host_core_count(monkeypatch, operator_class):
    operator = operator_class(2, 3)
    requests = []
    monkeypatch.setattr(box_operators, "_host_cpu_count", lambda: 5)
    monkeypatch.setattr(box_operators, "_box_filter_multiplier", lambda *_args: None)
    monkeypatch.setattr(
        operator, "get_cached_optimized_kernel", _stop_and_record(requests)
    )

    with pytest.raises(_KernelRequestedError):
        operator(None, None, None)

    assert requests == [{"ncpus": 5}]


def test_scalar_field_eval_runs_on_device(ctx_factory, code_cache):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    x0, x1 = pmbl.var("x0"), pmbl.var("x1")
    evaluator = ScalarFieldExpressionEvaluation(dim=2, expression=x0 * x1 + 1)
    rng = np.random.default_rng(seed=7)
    points = rng.uniform(-1.0, 1.0, size=(2, 37))

    values = evaluator(queue, points)

    np.testing.assert_allclose(
        values, points[0] * points[1] + 1, rtol=1e-14, atol=1e-14
    )
    (key,) = code_cache.writes
    assert ("ncpus", kernel_cache._host_cpu_count()) in key


# }}} End host core count in the cache key

# vim: filetype=pyopencl.python:fdm=marker
