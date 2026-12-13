# SPDX-License-Identifier: MIT
"""Generated kernels are reused across calls instead of rebuilt per call."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import pytest
from pytools import memoize_method
from sumpy.kernel import HelmholtzKernel, LaplaceKernel

import volumential.nearfield_potential_table as npt
from volumential.list1 import NearFieldFromCSR
from volumential.wranglers.list1_evaluators import (
    LIST1_EVALUATOR_CACHE_MAX,
    get_list1_evaluator,
    list1_evaluator_key,
)


def test_list1_evaluator_key_and_lru_cache():
    shapes = {"n_tables": 1, "n_q_points": 4, "n_table_entries": 10, "n_cases": 9}
    key = lambda **ov: list1_evaluator_key(  # noqa: E731
        NearFieldFromCSR, **{**dict(out_kernel=LaplaceKernel(2), table_data_shapes=dict(shapes), potential_kind=1, extra_kwargs={}), **ov}
    )
    assert key() == key() and hash(key()) == hash(key())
    different = [
        key(out_kernel=LaplaceKernel(3)), key(potential_kind=2),
        key(table_data_shapes={**shapes, "n_table_entries": 11}),
        key(table_data_shapes={**shapes, "n_cases": 8}),
        key(table_data_shapes={**shapes, "reconstruction_kind": "signed-arithmetic-orbit"}),
        key(extra_kwargs={"case_encoding_warn_tol": 1e-3}),
        key(extra_kwargs={"list1_target_batch_size": 2}),
        key(extra_kwargs={"infer_kernel_scaling": False}),
    ]
    assert len({key(), *different}) == 1 + len(different)
    assert key(extra_kwargs={"case_encoding_bias": 1}) != key(extra_kwargs={"case_encoding_bias": 1.0})

    wr = SimpleNamespace()
    shapes2 = {"n_tables": 2, "n_q_points": 4, "n_table_entries": 10}
    get = lambda **kw: get_list1_evaluator(wr, LaplaceKernel(2), dict(shapes2), potential_kind=1, extra_kwargs=kw)  # noqa: E731
    first = get()
    assert get() is first and get(case_encoding_warn_tol=1e-3) is not first and get() is first
    for size in range(2, LIST1_EVALUATOR_CACHE_MAX + 2):
        get(list1_target_batch_size=size)
    assert len(wr._list1_evaluators) == LIST1_EVALUATOR_CACHE_MAX and get() is not first

    # Unhashable extra_kwargs bypass the cache
    class _Unhashable:
        __hash__ = None

    wr2 = SimpleNamespace()
    g_unh = lambda: get_list1_evaluator(wr2, LaplaceKernel(2), shapes2, potential_kind=1, extra_kwargs={"opaque": _Unhashable()})  # noqa: E731
    assert g_unh() is not g_unh() and not getattr(wr2, "_list1_evaluators", None)


def _laplace_2d_list1_setup(queue, shared_table_cache, backend):
    import volumential.meshgen as mg

    ctx, dim, q_order = queue.context, 2, 2
    mesh = mg.MeshGen2D(q_order, 3, -1.0, 1.0, queue=queue)
    _, _, tree, trav = mg.build_geometry_info(ctx, queue, dim, q_order, mesh, bbox=np.array([[-1.0, 1.0]] * dim))
    table = shared_table_cache(dim, "Laplace", q_order, queue=queue)
    knl = LaplaceKernel(dim)

    if backend == "sumpy":
        from sumpy.expansion import DefaultExpansionFactory

        from volumential.expansion_wrangler_fpnd import (
            FPNDExpansionWrangler,
            FPNDTreeIndependentDataForWrangler,
        )

        efac = DefaultExpansionFactory()
        ti = FPNDTreeIndependentDataForWrangler(
            ctx, partial(efac.get_multipole_expansion_class(knl), knl),
            partial(efac.get_local_expansion_class(knl), knl), [knl], exclude_self=True,
        )
        wrangler = FPNDExpansionWrangler(
            tree_indep=ti, queue=queue, traversal=trav, near_field_table=table,
            dtype=np.float64, fmm_level_to_order=lambda k, ka, t, lev: 4, quad_order=q_order,
        )
    else:
        pytest.importorskip("pyfmmlib")
        from volumential.expansion_wrangler_fpnd import (
            FPNDFMMLibExpansionWrangler,
            FPNDFMMLibTreeIndependentDataForWrangler,
        )

        ti = FPNDFMMLibTreeIndependentDataForWrangler(ctx, None, None, [knl], exclude_self=True)
        wrangler = FPNDFMMLibExpansionWrangler(
            ti, queue, tree, [table], np.complex128, lambda k, ka, t, lev: 4, q_order, traversal=trav,
        )

    mode_coefs = cla.to_device(queue, np.random.default_rng(1208).standard_normal(tree.nsources))
    return wrangler, trav, mode_coefs


def _list1_potential(wrangler, trav, mode_coefs, queue):
    pot, _ = wrangler.eval_direct(
        trav.target_boxes, trav.neighbor_source_boxes_starts, trav.neighbor_source_boxes_lists, mode_coefs
    )
    if isinstance(pot, np.ndarray) and pot.dtype == object:
        (pot,) = pot
    return np.array(pot.get(queue) if isinstance(pot, cla.Array) else pot, copy=True)


def _count_list1_kernel_fetches(monkeypatch):
    fetched = []
    orig = NearFieldFromCSR.get_cached_optimized_kernel

    @memoize_method
    def counting(self, **kwargs):
        fetched.append(self)
        return orig(self, **kwargs)

    monkeypatch.setattr(NearFieldFromCSR, "get_cached_optimized_kernel", counting)
    return fetched


@pytest.mark.parametrize("backend", ["sumpy", "fmmlib"])
def test_eval_direct_builds_list1_evaluator_once(fp64_queue, shared_table_cache, backend, monkeypatch):
    wrangler, trav, mode_coefs = _laplace_2d_list1_setup(fp64_queue, shared_table_cache, backend)
    wrangler.list1_extra_kwargs = {"list1_backend": "csr"}
    fetched = _count_list1_kernel_fetches(monkeypatch)
    first = _list1_potential(wrangler, trav, mode_coefs, fp64_queue)
    second = _list1_potential(wrangler, trav, mode_coefs, fp64_queue)
    assert len(fetched) == 1 and len(wrangler._list1_evaluators) == 1
    assert list(fetched[0]._executors) == [fp64_queue.context]
    assert np.all(np.isfinite(first)) and np.array_equal(second, first)


def test_changed_list1_extra_kwargs_build_new_evaluator(fp64_queue, shared_table_cache, monkeypatch):
    wrangler, trav, mode_coefs = _laplace_2d_list1_setup(fp64_queue, shared_table_cache, "sumpy")
    wrangler.list1_extra_kwargs = {"list1_backend": "csr"}
    fetched = _count_list1_kernel_fetches(monkeypatch)
    default = _list1_potential(wrangler, trav, mode_coefs, fp64_queue)
    wrangler.list1_extra_kwargs = {"list1_backend": "csr", "case_encoding_warn_tol": 0.25}
    with_tol = _list1_potential(wrangler, trav, mode_coefs, fp64_queue)
    wrangler.list1_extra_kwargs = {"list1_backend": "csr"}
    again = _list1_potential(wrangler, trav, mode_coefs, fp64_queue)
    assert len(fetched) == 2 and len(wrangler._list1_evaluators) == 2
    assert fetched[1].extra_kwargs["case_encoding_warn_tol"] == 0.25
    np.testing.assert_array_equal(with_tol, default)
    np.testing.assert_array_equal(again, default)


def test_volume_interpolation_kernel_reuse(fp64_queue, shared_table_cache):
    from volumential.volume_fmm import _get_volume_interpolation_kernel, interpolate_volume_potential

    f8 = np.dtype(np.float64)
    _get_volume_interpolation_kernel.cache_clear()
    k1 = _get_volume_interpolation_kernel(2, 3, f8, f8, f8)
    assert _get_volume_interpolation_kernel(2, 3, f8, f8, f8) is k1
    assert _get_volume_interpolation_kernel(2, 4, f8, f8, f8) is not k1
    assert _get_volume_interpolation_kernel.cache_info().misses == 2
    assert not {"dim", "q_order"} & set(k1.default_entrypoint.arg_dict)

    wrangler, trav, _ = _laplace_2d_list1_setup(fp64_queue, shared_table_cache, "sumpy")
    rng = np.random.default_rng(31)
    tgts = np.empty(2, dtype=object)
    raw = rng.uniform(-0.9, 0.9, size=(2, 50))
    for ax in range(2):
        tgts[ax] = cla.to_device(fp64_queue, raw[ax])
    pot = cla.to_device(fp64_queue, rng.standard_normal(wrangler.tree.nsources))
    _get_volume_interpolation_kernel.cache_clear()
    p1 = interpolate_volume_potential(tgts, trav, wrangler, pot).get(fp64_queue)
    p2 = interpolate_volume_potential(tgts, trav, wrangler, pot).get(fp64_queue)
    assert _get_volume_interpolation_kernel.cache_info().misses == 1
    assert np.all(np.isfinite(p1)) and np.array_equal(p2, p1)


def _duffy_table_2d(kernel_name, quad_order=2):
    knl, dtype = (LaplaceKernel(2), np.float64) if kernel_name == "laplace" else (HelmholtzKernel(2), np.complex128)
    return npt.NearFieldInteractionTable(quad_order=quad_order, dim=2, dtype=dtype, build_method="DuffyRadial", sumpy_kernel=knl, progress_bar=False)


def test_fused_duffy_program_reuse_and_hashability():
    for name in ("laplace", "helmholtz"):
        tbl = _duffy_table_2d(name)
        prog = tbl._get_fused_invariant_duffy_table_program(None, 7, 13)
        assert {"n_entries", "n_nodes"} <= set(prog.default_entrypoint.arg_dict)
        assert not {"q_order", "dim"} & set(prog.default_entrypoint.arg_dict)
        assert tbl._get_fused_invariant_duffy_table_program(None, 11, 13) is prog
        assert tbl._get_fused_invariant_duffy_table_program(None, 7, 17) is prog
        assert hash(prog) == hash(tbl._get_fused_invariant_duffy_table_program(None, 9, 13))


@pytest.mark.parametrize(("kernel_name", "quad_order", "kernel_kwargs"), [("laplace", 3, None), ("helmholtz", 2, {"k": 1.5})])
def test_fused_duffy_values_independent_of_entry_count(kernel_name, quad_order, kernel_kwargs, monkeypatch):
    import loopy as lp

    try:
        from _opencl_test_utils import create_fp64_context_or_skip
    except ImportError:
        from test._opencl_test_utils import create_fp64_context_or_skip

    # Use an isolated context/queue so prior tests cannot pre-populate the executor cache.
    queue = cl.CommandQueue(create_fp64_context_or_skip())
    tbl = _duffy_table_2d(kernel_name, quad_order)
    info = tbl._get_invariant_entry_info()
    n_total = len(info["entry_ids"])
    assert n_total > 5

    def _vals(n):
        return tbl._batched_duffy_values_for_local_indices(
            queue, info, np.arange(n, dtype=np.int64), "tanh-sinh-fast", 8, 21, 50, kernel_kwargs=kernel_kwargs
        )

    executors = []
    orig_exec = lp.TranslationUnit.executor

    def _counting_exec(self, *a, **kw):
        executors.append(self)
        return orig_exec(self, *a, **kw)

    monkeypatch.setattr(lp.TranslationUnit, "executor", _counting_exec)
    small, full = _vals(5), _vals(n_total)
    assert len(executors) == 1 and np.all(np.isfinite(full))
    np.testing.assert_array_equal(small, full[:5])

    monkeypatch.setattr(
        npt.NearFieldInteractionTable,
        "_get_fused_invariant_duffy_table_program",
        lambda self, q, ne, nn: lp.fix_parameters(self._get_fused_invariant_duffy_table_tunit(), n_entries=ne, n_nodes=nn, q_order=self.quad_order),
    )
    np.testing.assert_array_equal(_vals(5), small)
    np.testing.assert_array_equal(_vals(n_total), full)


def test_sumpy_tree_indep_for_queue_preserves_memoized_caches(ctx_factory):
    from sumpy.expansion import DefaultExpansionFactory

    from volumential.wranglers.sumpy_backend import FPNDSumpyTreeIndependentDataForWrangler

    ctx = ctx_factory()
    knl = LaplaceKernel(2)
    efac = DefaultExpansionFactory()
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        ctx, partial(efac.get_multipole_expansion_class(knl), knl),
        partial(efac.get_local_expansion_class(knl), knl), [knl],
    )
    p2m_before = ti.p2m(4)
    assert ti._for_queue(cl.CommandQueue(ctx)) is ti
    assert ti._for_queue(cl.CommandQueue(ctx)) is ti
    assert ti.p2m(4) is p2m_before


def test_list1_csr_shares_compiled_executor_across_runtime_shapes(monkeypatch):
    """NearFieldFromCSR instances differing only in runtime sizes share one compiled executor."""
    import loopy as lp

    try:
        from _opencl_test_utils import create_fp64_context_or_skip
    except ImportError:
        from test._opencl_test_utils import create_fp64_context_or_skip

    ctx = create_fp64_context_or_skip()
    knl = LaplaceKernel(2)
    ev1 = NearFieldFromCSR(
        knl,
        {
            "n_tables": 1,
            "n_q_points": 4,
            "n_table_entries": 73,
            "n_cases": 21,
            "reconstruction_kind": "scalar-arithmetic-orbit",
            "n_arithmetic_case_orbits": 6,
            "quad_order": 2,
        },
    )
    ev2 = NearFieldFromCSR(
        knl,
        {
            "n_tables": 1,
            "n_q_points": 9,
            "n_table_entries": 240,
            "n_cases": 21,
            "reconstruction_kind": "scalar-arithmetic-orbit",
            "n_arithmetic_case_orbits": 9,
            "quad_order": 3,
        },
    )
    assert ev1.get_cache_key() == ev2.get_cache_key()

    calls = []
    orig_executor = lp.TranslationUnit.executor

    def _counting_executor(self, *a, **kw):
        calls.append(self)
        return orig_executor(self, *a, **kw)

    monkeypatch.setattr(lp.TranslationUnit, "executor", _counting_executor)
    k1 = ev1.get_cached_optimized_kernel()
    k2 = ev2.get_cached_optimized_kernel()
    ex1 = ev1._get_executor(k1, ctx)
    ex2 = ev2._get_executor(k2, ctx)
    assert ex1 is ex2
    assert len(calls) == 1
