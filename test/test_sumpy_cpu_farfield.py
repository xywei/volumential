# SPDX-License-Identifier: MIT
"""Parity and codegen-reuse tests for CPU algebraic far-field and List 1 executor sharing."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import pytest
from boxtree.array_context import PyOpenCLArrayContext as BoxtreeActx
from boxtree.traversal import FMMTraversalBuilder
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.expansion import DefaultExpansionFactory
from sumpy.kernel import AxisTargetDerivative, HelmholtzKernel, LaplaceKernel, YukawaKernel

import volumential.meshgen as mg
from volumential.list1 import NearFieldFromCSR
from volumential.tree_interactive_build import (
    BoxTree,
    QuadratureOnBoxTree,
    build_particle_tree_from_box_tree,
)
from volumential.wranglers import FPNDSumpyTreeIndependentDataForWrangler

try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


def _run_five_stages(wr, trav, sw, queue):
    mp, _ = wr.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, sw)
    mp, _ = wr.coarsen_multipoles(
        trav.level_start_source_parent_box_nrs, trav.source_parent_boxes, mp
    )
    loc, _ = wr.multipole_to_local(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        trav.from_sep_siblings_starts,
        trav.from_sep_siblings_lists,
        mp,
    )
    loc2, _ = wr.refine_locals(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        loc,
    )
    pot, _ = wr.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc2)
    queue.finish()
    return mp.get(queue), loc.get(queue), loc2.get(queue), [p.get(queue) for p in pot]


@pytest.mark.parametrize(
    ("dim", "knls", "dtype", "kkwargs", "p_ord", "graded"),
    [
        (2, [LaplaceKernel(2), AxisTargetDerivative(0, LaplaceKernel(2))], np.float64, {}, 8, False),
        (2, [LaplaceKernel(2)], np.float64, {}, 6, True),
        (2, [HelmholtzKernel(2)], np.complex128, {"k": 4.0}, 8, False),
        (3, [LaplaceKernel(3), AxisTargetDerivative(2, LaplaceKernel(3))], np.float64, {}, 6, False),
        (3, [LaplaceKernel(3)], np.float64, {}, 5, True),
        (3, [YukawaKernel(3)], np.float64, {"lam": 2.0}, 6, False),
        (3, [HelmholtzKernel(3)], np.complex128, {"k": 3.0}, 5, False),
    ],
)
def test_cpu_algebraic_farfield_matches_sumpy(
    fp64_queue, monkeypatch, dim, knls, dtype, kkwargs, p_ord, graded
):
    """All 5 stages (P2M, M2M, M2L, L2L, L2P) match Sumpy reference to ~1e-13."""
    if not (fp64_queue.device.type & cl.device_type.CPU):
        pytest.skip("CPU algebraic far-field path applies to CPU OpenCL devices")

    ctx, queue = fp64_queue.context, fp64_queue
    q_order = 2 if dim == 3 else 3
    if graded:
        actx = BoxtreeActx(queue)
        bt = BoxTree()
        bt.generate_uniform_boxtree(
            queue,
            root_vertex=np.full(dim, -0.5, dtype=np.float64),
            root_extent=1.0,
            nlevels=2 if dim == 3 else 3,
        )
        for _ in range(2):
            centers = np.asarray(bt._tree.box_centers)
            is_leaf = np.all(np.asarray(bt._tree.box_child_ids) == 0, axis=0)
            flags = is_leaf & np.all(centers < 0.0, axis=0)
            bt.refine_and_coarsen(refine_flags=flags, coarsen_flags=np.zeros_like(flags))
        gl_x, gl_w = np.polynomial.legendre.leggauss(q_order)
        qbt = QuadratureOnBoxTree(bt, SimpleNamespace(nodes=gl_x, weights=gl_w))
        pts = qbt.get_q_points_host()
        tree = build_particle_tree_from_box_tree(actx, bt, pts)
        trav, _ = FMMTraversalBuilder(actx)(actx, tree)
    else:
        nlev = 4
        mesh = {2: mg.MeshGen2D, 3: mg.MeshGen3D}[dim](q_order, nlev, -0.5, 0.5, queue=queue)
        _, _, tree, trav = mg.build_geometry_info(
            ctx, queue, dim, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * dim)
        )

    fake_tbl = {
        repr(k): [SimpleNamespace(source_box_extent=1.0, quad_order=q_order, is_built=True)]
        for k in knls
    }
    efac = DefaultExpansionFactory()
    base = knls[0].get_base_kernel()
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        partial(efac.get_multipole_expansion_class(base), base),
        partial(efac.get_local_expansion_class(base), base),
        knls,
    )
    rng = np.random.default_rng(123)
    w = cla.to_device(queue, rng.normal(size=tree.nsources).astype(dtype))

    monkeypatch.setenv("VOLUMENTIAL_SUMPY_CPU_FAST", "1")
    wr_fast = ti.get_wrangler(
        queue, trav, dtype, lambda k, ka, t, lev: p_ord,
        near_field_table=fake_tbl, quad_order=q_order, kernel_extra_kwargs=kkwargs,
    )
    sw = obj_array_1d([wr_fast.reorder_sources(w)])
    mp_f, loc_f, loc2_f, pots_f = _run_five_stages(wr_fast, trav, sw, queue)

    monkeypatch.setenv("VOLUMENTIAL_SUMPY_CPU_FAST", "0")
    wr_ref = ti.get_wrangler(
        queue, trav, dtype, lambda k, ka, t, lev: p_ord,
        near_field_table=fake_tbl, quad_order=q_order, kernel_extra_kwargs=kkwargs,
    )
    mp_r, loc_r, loc2_r, pots_r = _run_five_stages(wr_ref, trav, sw, queue)

    for label, a, b in [("P2M+M2M", mp_f, mp_r), ("M2L", loc_f, loc_r), ("L2L", loc2_f, loc2_r)]:
        rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)
        assert rel < 1e-13, f"{label} rel_err={rel:.3e}"
    for i, (pf, pr) in enumerate(zip(pots_f, pots_r, strict=True)):
        rel = np.linalg.norm(pf - pr) / max(np.linalg.norm(pr), 1e-300)
        assert rel < 1e-12, f"L2P[{i}] rel_err={rel:.3e}"


def test_list1_csr_shares_compiled_executor_across_runtime_shapes(monkeypatch):
    """NearFieldFromCSR instances differing only in runtime sizes share one compiled executor."""
    import loopy as lp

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
