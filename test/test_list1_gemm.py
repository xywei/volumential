# SPDX-License-Identifier: MIT
"""Parity, caching, and edge-case tests for portable Loopy canonical-orbit List 1."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import pyopencl as cl
import pyopencl.array as cla
from boxtree.array_context import PyOpenCLArrayContext as BoxtreeActx
from boxtree.traversal import FMMTraversalBuilder
from sumpy.expansion import DefaultExpansionFactory
from sumpy.kernel import AxisTargetDerivative, HelmholtzKernel, LaplaceKernel

import volumential.meshgen as mg
from volumential.rke_table_assembly import assemble_windowed_parameterized_table
from volumential.table_manager import NearFieldInteractionTableManager
from volumential.tree_interactive_build import (
    BoxTree,
    QuadratureOnBoxTree,
    build_particle_tree_from_box_tree,
)
from volumential.wranglers import (
    FPNDExpansionWrangler,
    FPNDTreeIndependentDataForWrangler,
)

try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


def _eval_pair(
    ctx,
    queue,
    trav,
    knl,
    tables,
    q_order,
    dtype,
    kextra=None,
    pot_kind=1,
    transform="auto",
    backend="loopy",
):
    ef = DefaultExpansionFactory()
    ti = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(ef.get_multipole_expansion_class(knl), knl),
        partial(ef.get_local_expansion_class(knl), knl),
        [knl],
        exclude_self=True,
    )
    rng = np.random.default_rng(123)
    src = rng.standard_normal(trav.tree.nsources).astype(dtype)
    if np.iscomplexobj(src):
        src = (src + 1j * rng.standard_normal(trav.tree.nsources)).astype(dtype)
    src_dev = cla.to_device(queue, src)

    w_loopy = FPNDExpansionWrangler(
        ti, queue, trav, dtype, lambda *_: 8, tables, q_order,
        potential_kind=pot_kind, kernel_extra_kwargs=kextra or {},
        list1_extra_kwargs={"list1_backend": backend, "list1_transform": transform},
    )
    w_csr = FPNDExpansionWrangler(
        ti, queue, trav, dtype, lambda *_: 8, tables, q_order,
        potential_kind=pot_kind, kernel_extra_kwargs=kextra or {},
        list1_extra_kwargs={"list1_backend": "csr"},
    )
    (p_loopy,), _ = w_loopy.eval_direct(
        trav.target_boxes,
        trav.neighbor_source_boxes_starts,
        trav.neighbor_source_boxes_lists,
        src_dev,
    )
    (p_csr,), _ = w_csr.eval_direct(
        trav.target_boxes,
        trav.neighbor_source_boxes_starts,
        trav.neighbor_source_boxes_lists,
        src_dev,
    )
    queue.finish()

    # Verify a non-None device CSR plan was built and the requested transform launched.
    payloads = list(w_loopy._nearfield_device_payload_cache.values())
    assert payloads, "expected cached nearfield payload"
    plans = payloads[-1].get("list1_loopy_plans", {})
    assert any(p is not None for p in plans.values()), "expected non-None Loopy List 1 plan"
    launched_transforms = {
        k[-1] for k in getattr(w_loopy, "_list1_canon_executors", {}) if k[0] == "list1_canon_csr"
    }
    if transform in ("cpu", "gpu"):
        assert transform in launched_transforms, (
            f"expected {transform!r} transform to launch, got {launched_transforms!r}"
        )
    else:
        assert launched_transforms, "expected a Loopy List 1 transform to launch"

    return p_loopy.get(queue), p_csr.get(queue), w_loopy


@pytest.mark.parametrize("transform", ["cpu", "gpu"])
@pytest.mark.parametrize(
    ("dim", "kernel_name", "q_order", "nlevels"),
    [
        (2, "Laplace", 4, 4),
        (2, "Laplace-Dx", 4, 4),
        (3, "Laplace", 3, 3),
    ],
)
def test_list1_loopy_matches_csr_uniform(tmp_path, dim, kernel_name, q_order, nlevels, transform):
    """Both CPU and GPU Loopy canonical-orbit transforms match OpenCL CSR to machine precision."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    mesh = (
        mg.MeshGen2D(q_order, nlevels, -0.5, 0.5, queue=queue)
        if dim == 2
        else mg.MeshGen3D(q_order, nlevels, -0.5, 0.5, queue=queue)
    )
    _, _, _, trav = mg.build_geometry_info(
        ctx, queue, dim, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * dim)
    )
    with NearFieldInteractionTableManager(
        str(tmp_path / "t.sqlite"), root_extent=1.0, progress_bar=False
    ) as mgr:
        tbl, _ = mgr.get_table(dim, kernel_name, q_order, queue=queue)

    knl = (
        AxisTargetDerivative(0, LaplaceKernel(dim))
        if kernel_name == "Laplace-Dx"
        else LaplaceKernel(dim)
    )
    p_loopy, p_csr, _ = _eval_pair(
        ctx, queue, trav, knl, tbl, q_order, np.float64, transform=transform
    )
    np.testing.assert_allclose(p_loopy, p_csr, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("transform", ["cpu", "gpu"])
def test_list1_loopy_matches_csr_adaptive_2d_and_multilevel_helmholtz(tmp_path, transform):
    """Loopy canonical-orbit matches CSR on a 2:1 graded adaptive tree for single-table Laplace (with rank-1 log disp) and multi-level complex128 Helmholtz."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    q_order = 4
    bt = BoxTree()
    bt.generate_uniform_boxtree(
        queue, root_vertex=np.array([-0.5, -0.5]), root_extent=1.0, nlevels=3
    )
    # Refine one quadrant twice with 2:1 level restriction to produce a 3-level graded tree
    for _ in range(2):
        centers = bt.box_centers.get(queue)
        is_leaf = np.all(bt._tree.box_child_ids == 0, axis=0)
        flags = is_leaf & (centers[0] > 0.0) & (centers[1] > 0.0)
        bt.refine_and_coarsen(flags, np.zeros(len(flags), dtype=bool))

    gl_x, gl_w = np.polynomial.legendre.leggauss(q_order)
    qbt = QuadratureOnBoxTree(bt, SimpleNamespace(nodes=gl_x, weights=gl_w))
    actx = BoxtreeActx(queue)
    tree = build_particle_tree_from_box_tree(actx, bt, qbt.get_q_points_host())
    trav, _ = FMMTraversalBuilder(actx)(actx, tree)
    levels = tree.box_levels.get(queue)[trav.source_boxes.get(queue)]
    min_lev, max_lev = int(np.min(levels)), int(np.max(levels))
    assert max_lev > min_lev, "expected multi-level adaptive tree"

    # 1. Single-table 2D Laplace (tests rank-1 log displacement across distinct box levels)
    with NearFieldInteractionTableManager(
        str(tmp_path / "lap.sqlite"), root_extent=1.0, progress_bar=False
    ) as mgr:
        t_lap, _ = mgr.get_table(2, "Laplace", q_order, queue=queue)
    p_l, p_c, _ = _eval_pair(
        ctx, queue, trav, LaplaceKernel(2), t_lap, q_order, np.float64, transform=transform
    )
    np.testing.assert_allclose(p_l, p_c, rtol=1e-13, atol=1e-14)

    # 2. Exterior potential (potential_kind == 2) + legacy backend='gemm' alias
    t_lap_ext = t_lap
    orig_ext = t_lap_ext.kernel_exterior_normalizers
    try:
        t_lap_ext.kernel_exterior_normalizers = np.linspace(0.5, 1.5, t_lap_ext.n_q_points)
        p_ext_l, p_ext_c, _ = _eval_pair(
            ctx,
            queue,
            trav,
            LaplaceKernel(2),
            t_lap_ext,
            q_order,
            np.float64,
            pot_kind=2,
            transform=transform,
            backend="gemm",
        )
        np.testing.assert_allclose(p_ext_l, p_ext_c, rtol=1e-13, atol=1e-14)
    finally:
        t_lap_ext.kernel_exterior_normalizers = orig_ext

    # 3. Multi-level complex128 2D Helmholtz tables
    helm_tables = [
        assemble_windowed_parameterized_table(
            tmp_path / "helm.sqlite", 2, "Helmholtz", q_order, 3.0,
            source_box_level=lev, root_extent=1.0,
        )[0]
        for lev in range(min_lev, max_lev + 1)
    ]
    p_lh, p_ch, _ = _eval_pair(
        ctx,
        queue,
        trav,
        HelmholtzKernel(2),
        helm_tables,
        q_order,
        np.complex128,
        kextra={"k": 3.0},
        transform=transform,
    )
    np.testing.assert_allclose(p_lh, p_ch, rtol=1e-13, atol=1e-14)


def test_list1_loopy_rejects_unknown_backend_and_transform(tmp_path):
    """Unknown list1_backend or list1_transform raises ValueError."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    mesh = mg.MeshGen2D(2, 2, -0.5, 0.5, queue=queue)
    _, _, tree, trav = mg.build_geometry_info(
        ctx, queue, 2, 2, mesh, bbox=np.array([[-0.5, 0.5]] * 2)
    )
    with NearFieldInteractionTableManager(
        str(tmp_path / "t.sqlite"), root_extent=1.0, progress_bar=False
    ) as mgr:
        tbl, _ = mgr.get_table(2, "Laplace", 2, queue=queue)
    knl = LaplaceKernel(2)
    ef = DefaultExpansionFactory()
    ti = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(ef.get_multipole_expansion_class(knl), knl),
        partial(ef.get_local_expansion_class(knl), knl),
        [knl],
        exclude_self=True,
    )
    src = cla.zeros(queue, tree.nsources, dtype=np.float64)

    for bad_kwargs, match in [
        ({"list1_backend": "bogus"}, "list1_backend"),
        ({"list1_backend": "loopy", "list1_transform": "bogus"}, "list1_transform"),
        ({"list1_backend": "csr", "list1_transform": "bogus"}, "list1_transform"),
    ]:
        wrangler = FPNDExpansionWrangler(
            ti, queue, trav, np.float64, lambda *_: 6, tbl, 2,
            list1_extra_kwargs=bad_kwargs,
        )
        with pytest.raises(ValueError, match=match):
            wrangler.eval_direct(
                trav.target_boxes,
                trav.neighbor_source_boxes_starts,
                trav.neighbor_source_boxes_lists,
                src,
            )


def test_list1_loopy_accepts_nonzero_offset_device_views(tmp_path):
    """Nonzero-offset contiguous cl.array views match offset-zero buffers."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    q_order = 3
    mesh = mg.MeshGen2D(q_order, 3, -0.5, 0.5, queue=queue)
    _, _, tree, trav = mg.build_geometry_info(
        ctx, queue, 2, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * 2)
    )
    with NearFieldInteractionTableManager(
        str(tmp_path / "t.sqlite"), root_extent=1.0, progress_bar=False
    ) as mgr:
        tbl, _ = mgr.get_table(2, "Laplace", q_order, queue=queue)
    knl = LaplaceKernel(2)
    ef = DefaultExpansionFactory()
    ti = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(ef.get_multipole_expansion_class(knl), knl),
        partial(ef.get_local_expansion_class(knl), knl),
        [knl],
        exclude_self=True,
    )
    wr = FPNDExpansionWrangler(
        ti, queue, trav, np.float64, lambda *_: 6, tbl, q_order,
        list1_extra_kwargs={"list1_backend": "loopy"},
    )
    rng = np.random.default_rng(9)
    raw = rng.standard_normal(tree.nsources)
    padded = cla.to_device(queue, np.concatenate([[999.0], raw]))
    sliced = padded[1:]
    assert sliced.offset > 0
    (p_ref,), _ = wr.eval_direct(
        trav.target_boxes,
        trav.neighbor_source_boxes_starts,
        trav.neighbor_source_boxes_lists,
        cla.to_device(queue, raw),
    )
    (p_view,), _ = wr.eval_direct(
        trav.target_boxes,
        trav.neighbor_source_boxes_starts,
        trav.neighbor_source_boxes_lists,
        sliced,
    )
    queue.finish()
    np.testing.assert_allclose(p_view.get(queue), p_ref.get(queue), rtol=1e-14, atol=1e-14)
