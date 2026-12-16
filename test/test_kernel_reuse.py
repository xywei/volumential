# SPDX-License-Identifier: MIT
"""Generated kernels are reused across calls instead of rebuilt per call."""

from functools import partial

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import pytest
from sumpy.kernel import HelmholtzKernel, LaplaceKernel

import volumential.tables.table as npt


def _laplace_2d_list1_setup(queue, shared_table_cache, backend):
    import volumential.mesh.meshgen as mg

    ctx, dim, q_order = queue.context, 2, 2
    mesh = mg.MeshGen2D(q_order, 3, -1.0, 1.0, queue=queue)
    _, _, tree, trav = mg.build_geometry_info(ctx, queue, dim, q_order, mesh, bbox=np.array([[-1.0, 1.0]] * dim))
    table = shared_table_cache(dim, "Laplace", q_order, queue=queue)
    knl = LaplaceKernel(dim)

    if backend == "sumpy":
        from sumpy.expansion import DefaultExpansionFactory

        from volumential.wranglers import (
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
        from volumential.wranglers import (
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


@pytest.mark.parametrize("backend", ["sumpy", "fmmlib"])
def test_eval_direct_reuses_loopty_list1_compiled_call(fp64_queue, shared_table_cache, backend):
    wrangler, trav, mode_coefs = _laplace_2d_list1_setup(fp64_queue, shared_table_cache, backend)
    first = _list1_potential(wrangler, trav, mode_coefs, fp64_queue)
    before = dict(wrangler._list1_canon_executors)
    second = _list1_potential(wrangler, trav, mode_coefs, fp64_queue)
    assert before
    assert wrangler._list1_canon_executors == before
    assert all(wrangler._list1_canon_executors[k] is v for k, v in before.items())
    assert np.all(np.isfinite(first)) and np.array_equal(second, first)


def test_volume_interpolation_kernel_reuse(fp64_queue, shared_table_cache):
    from volumential.mesh.interpolation import (
        interpolate_volume_potential,
        volume_interp_pair_schedule,
        volume_interp_reduce_schedule,
    )

    f8 = np.dtype(np.float64)
    volume_interp_pair_schedule.cache_clear()
    volume_interp_reduce_schedule.cache_clear()

    # Volume interpolation schedules are polymorphic in q_order (no q_order recompilation!)
    s2 = volume_interp_pair_schedule(2, "cpu").specialize(T_coord=f8, T_val=f8, T_out=f8)
    c1 = s2.compiled(fp64_queue.context)
    c2 = volume_interp_pair_schedule(2, "cpu").specialize(T_coord=f8, T_val=f8, T_out=f8).compiled(fp64_queue.context)
    assert c1._core is c2._core
    assert volume_interp_pair_schedule.cache_info().misses == 1

    r1 = volume_interp_reduce_schedule("cpu").specialize(T_work=f8, T_out=f8).compiled(fp64_queue.context)
    r2 = volume_interp_reduce_schedule("cpu").specialize(T_work=f8, T_out=f8).compiled(fp64_queue.context)
    assert r1._core is r2._core

    wrangler, trav, _ = _laplace_2d_list1_setup(fp64_queue, shared_table_cache, "sumpy")
    rng = np.random.default_rng(31)
    tgts = np.empty(2, dtype=object)
    raw = rng.uniform(-0.9, 0.9, size=(2, 50))
    for ax in range(2):
        tgts[ax] = cla.to_device(fp64_queue, raw[ax])
    pot = cla.to_device(fp64_queue, rng.standard_normal(wrangler.tree.nsources))
    volume_interp_pair_schedule.cache_clear()
    p1 = interpolate_volume_potential(tgts, trav, wrangler, pot).get(fp64_queue)
    p2 = interpolate_volume_potential(tgts, trav, wrangler, pot).get(fp64_queue)
    assert volume_interp_pair_schedule.cache_info().misses == 1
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


def test_list1_loopty_shares_context_compiled_core_across_queues():
    """Loopty 0.8 shares compiled OpenCL cores across queues on one context."""
    from volumential.tables.list1 import list1_canon_csr_gpu_schedule

    try:
        from _opencl_test_utils import create_fp64_context_or_skip
    except ImportError:
        from test._opencl_test_utils import create_fp64_context_or_skip

    ctx = create_fp64_context_or_skip()
    sched = list1_canon_csr_gpu_schedule("gpu").specialize(
        T_coef=np.float64, T_mat=np.float64, T_res=np.float64, accumulate=False
    )
    c1 = sched.compiled(cl.CommandQueue(ctx))
    c2 = sched.compiled(cl.CommandQueue(ctx))
    c_ctx = sched.compiled(ctx)
    assert c1._core is c2._core is c_ctx._core
