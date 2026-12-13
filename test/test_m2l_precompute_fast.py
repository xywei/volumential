# SPDX-License-Identifier: MIT
"""Parity, no-codegen, and fallback tests for zero-codegen M2L precompute."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pyopencl as cl
import pytest
from boxtree.array_context import PyOpenCLArrayContext as BoxtreeActx
from boxtree.traversal import FMMTraversalBuilder
from sumpy.expansion import DefaultExpansionFactory
from sumpy.expansion.m2l import VolumeTaylorM2LWithPreprocessedMultipoles
from sumpy.kernel import BiharmonicKernel, HelmholtzKernel, LaplaceKernel, YukawaKernel

import volumential.meshgen as mg
from volumential.tree_interactive_build import (
    BoxTree,
    QuadratureOnBoxTree,
    build_particle_tree_from_box_tree,
)
from volumential.wranglers import FPNDSumpyTreeIndependentDataForWrangler


def _build_tree_and_trav(ctx, queue, dim: int, graded: bool):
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
        return q_order, tree, trav

    nlev = 4
    mesh = {2: mg.MeshGen2D, 3: mg.MeshGen3D}[dim](q_order, nlev, -0.5, 0.5, queue=queue)
    _, _, tree, trav = mg.build_geometry_info(
        ctx, queue, dim, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * dim)
    )
    return q_order, tree, trav


@pytest.mark.parametrize(
    ("dim", "knl", "dtype", "kkwargs", "p_ord", "graded", "use_fft"),
    [
        (2, LaplaceKernel(2), np.float64, {}, 10, False, True),
        (2, LaplaceKernel(2), np.float64, {}, 8, True, True),
        (2, LaplaceKernel(2), np.float64, {}, 6, False, False),
        (2, HelmholtzKernel(2), np.complex128, {"k": 4.5}, 10, False, True),
        (2, HelmholtzKernel(2, allow_evanescent=True), np.complex128, {"k": 3.0 + 0.5j}, 8, False, True),
        (2, YukawaKernel(2), np.complex128, {"lam": 2.5}, 10, False, True),
        (3, LaplaceKernel(3), np.float64, {}, 8, False, True),
        (3, LaplaceKernel(3), np.float64, {}, 6, True, True),
        (3, HelmholtzKernel(3), np.complex128, {"k": 3.5}, 8, False, True),
        (3, YukawaKernel(3), np.float64, {"lam": 2.0}, 8, False, True),
        (3, YukawaKernel(3), np.float64, {"lam": 1.5}, 6, True, True),
    ],
)
def test_fast_m2l_precompute_matches_sumpy_without_codegen(
    fp64_queue, monkeypatch, dim, knl, dtype, kkwargs, p_ord, graded, use_fft
):
    """Zero-codegen M2L precompute matches Sumpy to ~1e-13 without invoking symbolic codegen."""
    ctx, queue = fp64_queue.context, fp64_queue
    q_order, _tree, trav = _build_tree_and_trav(ctx, queue, dim, graded)
    fake_tbl = {
        repr(knl): [SimpleNamespace(source_box_extent=1.0, quad_order=q_order, is_built=True)]
    }
    efac = DefaultExpansionFactory()
    local_cls = efac.get_local_expansion_class(knl)
    if use_fft:
        local_factory = partial(local_cls, knl)
    else:
        local_factory = partial(
            local_cls, knl, m2l_translation_override=VolumeTaylorM2LWithPreprocessedMultipoles()
        )
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        partial(efac.get_multipole_expansion_class(knl), knl),
        local_factory,
        [knl],
    )

    # Fast run: ensure Sumpy's symbolic M2L precompute kernel generator is NEVER called!
    def _forbid_codegen(*args, **kwargs):
        raise AssertionError("symbolic m2l_translation_class_dependent_data_kernel was invoked")

    monkeypatch.setenv("VOLUMENTIAL_SUMPY_FAST_M2L_PRECOMPUTE", "1")
    wr_fast = ti.get_wrangler(
        queue,
        trav,
        dtype,
        lambda k, ka, t, lev: p_ord,
        near_field_table=fake_tbl,
        quad_order=q_order,
        kernel_extra_kwargs=kkwargs,
    )
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(ti, "m2l_translation_class_dependent_data_kernel", _forbid_codegen)
        fast_list = wr_fast.multipole_to_local_precompute()

    # Reference stock Sumpy run
    monkeypatch.setenv("VOLUMENTIAL_SUMPY_FAST_M2L_PRECOMPUTE", "0")
    wr_ref = ti.get_wrangler(
        queue,
        trav,
        dtype,
        lambda k, ka, t, lev: p_ord,
        near_field_table=fake_tbl,
        quad_order=q_order,
        kernel_extra_kwargs=kkwargs,
    )
    ref_list = wr_ref.multipole_to_local_precompute()

    assert len(fast_list) == len(ref_list)
    checked_nonempty = 0
    for lev, (arr_f, arr_r) in enumerate(zip(fast_list, ref_list, strict=True)):
        hf = arr_f.get(queue)
        hr = arr_r.get(queue)
        assert hf.shape == hr.shape
        assert hf.dtype == hr.dtype
        if hr.size == 0:
            continue
        checked_nonempty += 1
        rel = np.linalg.norm(hf - hr) / max(np.linalg.norm(hr), 1e-300)
        tol = 1e-11 if p_ord >= 10 else 1e-12
        assert rel < tol, f"lev={lev} rel_err={rel:.3e}"
    assert checked_nonempty >= 1


def test_fast_m2l_precompute_falls_back_for_unsupported_kernel(fp64_queue, monkeypatch):
    """Unsupported kernels (e.g. BiharmonicKernel) fall back cleanly to Sumpy."""
    ctx, queue = fp64_queue.context, fp64_queue
    q_order, _tree, trav = _build_tree_and_trav(ctx, queue, dim=2, graded=False)
    knl = BiharmonicKernel(2)
    fake_tbl = {
        repr(knl): [SimpleNamespace(source_box_extent=1.0, quad_order=q_order, is_built=True)]
    }
    efac = DefaultExpansionFactory()
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        partial(efac.get_multipole_expansion_class(knl), knl),
        partial(efac.get_local_expansion_class(knl), knl),
        [knl],
    )
    monkeypatch.setenv("VOLUMENTIAL_SUMPY_FAST_M2L_PRECOMPUTE", "1")
    wr = ti.get_wrangler(
        queue,
        trav,
        np.float64,
        lambda k, ka, t, lev: 4,
        near_field_table=fake_tbl,
        quad_order=q_order,
    )
    from volumential.wranglers.m2l_precompute import multipole_to_local_precompute_fast

    assert multipole_to_local_precompute_fast(wr) is None
    res = wr.multipole_to_local_precompute()
    assert len(res) == trav.tree.nlevels
    if queue.device.type & cl.device_type.CPU:
        assert any(arr.size > 0 for arr in res)


def test_fast_m2l_precompute_works_on_non_cpu_device_via_run_opencl_fft(fp64_queue, monkeypatch):
    """On non-CPU devices, zero-codegen precompute uploads once and uses run_opencl_fft."""
    import volumential.wranglers.m2l_precompute as m2lp

    ctx, queue = fp64_queue.context, fp64_queue
    q_order, _tree, trav = _build_tree_and_trav(ctx, queue, dim=2, graded=False)
    knl = LaplaceKernel(2)
    fake_tbl = {
        repr(knl): [SimpleNamespace(source_box_extent=1.0, quad_order=q_order, is_built=True)]
    }
    efac = DefaultExpansionFactory()
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        partial(efac.get_multipole_expansion_class(knl), knl),
        partial(efac.get_local_expansion_class(knl), knl),
        [knl],
    )

    monkeypatch.setenv("VOLUMENTIAL_SUMPY_FAST_M2L_PRECOMPUTE", "1")
    wr_cpu = ti.get_wrangler(
        queue, trav, np.float64, lambda k, ka, t, lev: 6,
        near_field_table=fake_tbl, quad_order=q_order,
    )
    ref_list = [arr.get(queue) for arr in wr_cpu.multipole_to_local_precompute()]

    fft_calls = []
    monkeypatch.setattr(m2lp, "_cpu_fast_enabled", lambda wr: False)
    wr_gpu = ti.get_wrangler(
        queue, trav, np.float64, lambda k, ka, t, lev: 6,
        near_field_table=fake_tbl, quad_order=q_order,
    )
    orig_fft = wr_gpu.run_opencl_fft

    def _spy_fft(actx, input_vec, inverse=False, wait_for=None):
        fft_calls.append((input_vec.shape, inverse))
        return orig_fft(actx, input_vec, inverse=inverse, wait_for=wait_for)

    monkeypatch.setattr(wr_gpu, "run_opencl_fft", _spy_fft)
    monkeypatch.setattr(
        ti,
        "m2l_translation_class_dependent_data_kernel",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("codegen invoked")),
    )
    gpu_list = [arr.get(queue) for arr in wr_gpu.multipole_to_local_precompute()]

    assert len(fft_calls) >= 1
    for hg, hr in zip(gpu_list, ref_list, strict=True):
        assert hg.shape == hr.shape
        if hr.size > 0:
            assert np.linalg.norm(hg - hr) / max(np.linalg.norm(hr), 1e-300) < 1e-13

