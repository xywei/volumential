# SPDX-License-Identifier: MIT
"""Unit tests for the ergonomic Volumential public API building blocks."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
from arraycontext import flatten

import pyopencl as cl
import pyopencl.array as cla
from meshmode.discretization import Discretization
from meshmode.discretization.poly_element import (
    InterpolatoryQuadratureSimplexGroupFactory,
)
from meshmode.mesh.generation import ellipse, make_curve_mesh
from pytential import GeometryCollection, bind, sym
from pytential.array_context import PyOpenCLArrayContext
from pytential.target import PointsTarget
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.expansion import DefaultExpansionFactory
from sumpy.kernel import AxisTargetDerivative, LaplaceKernel, StokesletKernel

import volumential
from volumential import (
    MeshGen2D,
    MeshGen3D,
    NearFieldInteractionTableManager,
    V,
    VolumePotentialSource,
    create_array_context,
    create_fp64_context,
    drive_volume_fmm,
)
from volumential._runtime.device import device_supports_fp64
from volumential.fmm import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    make_volume_fmm_wrangler,
)
from volumential.mesh import BoxTree, adapt_boxtree, build_geometry_info
from volumential.tables import DuffyBuildConfig


@pytest.fixture
def fast_build_config():
    """Fast, accurate Duffy build config for ergonomics unit tests."""
    return DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=14,
        radial_quad_order=32,
    )


# {{{ 1. Public FP64 OpenCL context & ArrayContext helpers


def test_create_fp64_context_and_array_context(fp64_queue):
    """Verify ``create_fp64_context`` and ``create_array_context``."""
    ctx = create_fp64_context()
    assert isinstance(ctx, cl.Context)
    assert len(ctx.devices) == 1
    assert device_supports_fp64(ctx.devices[0])

    # Default creation (queue=None)
    actx_default = create_array_context()
    assert isinstance(actx_default, PyOpenCLArrayContext)
    assert device_supports_fp64(actx_default.queue.device)

    # Default creation with profiling=True
    actx_prof = create_array_context(profiling=True)
    assert isinstance(actx_prof, PyOpenCLArrayContext)
    assert bool(
        actx_prof.queue.properties
        & cl.command_queue_properties.PROFILING_ENABLE
    )

    # Explicit existing queue
    actx_explicit = create_array_context(fp64_queue)
    assert actx_explicit.queue is fp64_queue

    # Explicit non-profiling queue rejects profiling=True
    non_prof_q = cl.CommandQueue(fp64_queue.context)
    with pytest.raises(ValueError, match="PROFILING_ENABLE"):
        create_array_context(non_prof_q, profiling=True)

    # Explicit profiling queue accepts profiling=True
    prof_q = cl.CommandQueue(
        fp64_queue.context,
        properties=cl.command_queue_properties.PROFILING_ENABLE,
    )
    actx_prof_explicit = create_array_context(prof_q, profiling=True)
    assert actx_prof_explicit.queue is prof_q

    assert volumential.create_fp64_context is create_fp64_context
    assert volumential.create_array_context is create_array_context


# }}}


# {{{ 2. Generic sumpy kernel fallback (StokesletKernel) in VolumePotentialSource


def test_generic_sumpy_kernel_stokeslet_2d(
    fp64_queue, tmp_path, fast_build_config
):
    """Evaluate 2D Stokeslet velocity via ``VolumePotentialSource`` + ``V``."""
    actx = create_array_context(fp64_queue)
    mu = 1.5
    alpha = 28.0
    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order=5,
        nlevels=4,
        bbox=((-1.0, 1.0), (-1.0, 1.0)),
        fmm_order=6,
        table_cache_path=tmp_path / "nft_stokes_generic.sqlite",
        build_config=fast_build_config,
    )
    places = GeometryCollection({"vol": vol_src}, auto_where=("vol", "vol"))

    nodes = vol_src.density_discr.nodes()
    x = actx.to_numpy(flatten(nodes[0], actx))
    y = actx.to_numpy(flatten(nodes[1], actx))
    r2 = x * x + y * y
    psi = np.exp(-alpha * r2)
    ux_ex = -2.0 * alpha * y * psi
    lap_fac = 8.0 * (alpha**2) * (2.0 - alpha * r2) * psi
    fx_np = mu * y * lap_fac
    fy_np = -mu * x * lap_fac

    shape = nodes[0][0].shape
    fx_dof = type(nodes[0])(actx, (actx.from_numpy(fx_np.reshape(shape)),))
    fy_dof = type(nodes[0])(actx, (actx.from_numpy(fy_np.reshape(shape)),))

    # u_x = G_{00}[f_x] + G_{01}[f_y] using generic sumpy StokesletKernel
    g00 = StokesletKernel(2, 0, 0)
    g01 = StokesletKernel(2, 0, 1)
    fx_sym = sym.var("fx")
    fy_sym = sym.var("fy")
    mu_sym = sym.var("mu")
    expr_ux = V(g00, fx_sym, mu=mu_sym) + V(g01, fy_sym, mu=mu_sym)

    ux_dof = bind(places, expr_ux)(actx, fx=fx_dof, fy=fy_dof, mu=mu)
    ux_num = actx.to_numpy(flatten(ux_dof, actx))
    rel_err = float(np.linalg.norm(ux_num - ux_ex)) / float(
        np.linalg.norm(ux_ex)
    )
    assert rel_err < 5e-3, f"2D Stokeslet u_x relative error: {rel_err:.3e}"


# }}}


# {{{ 3. VolumePotentialSource.interpolate


@pytest.mark.parametrize("dim", [2, 3])
def test_volume_potential_source_interpolate_2d_and_3d(fp64_queue, dim):
    """Verify ``VolumePotentialSource.interpolate`` across target & field types."""
    actx = create_array_context(fp64_queue)
    q_order = 5
    nlevels = 3 if dim == 2 else 2
    bbox = tuple((-0.5, 0.5) for _ in range(dim))
    vol_src = VolumePotentialSource.from_box(actx, q_order, nlevels, bbox=bbox)

    def poly_field(coords: np.ndarray) -> np.ndarray:
        # Exact polynomial of degree <= q_order - 1 per axis
        val = (
            1.0
            + 2.0 * coords[0]
            - 0.5 * coords[1] ** 2
            + 0.75 * coords[0] * coords[1] ** 3
        )
        if dim == 3:
            val = val + 0.4 * coords[2] ** 2 - 0.3 * coords[0] * coords[2]
        return val

    # Build both DOFArray field and flat boxtree-ordered array field
    nodes = vol_src.density_discr.nodes()
    coords_dof = np.stack(
        [actx.to_numpy(flatten(nodes[ax], actx)) for ax in range(dim)], axis=0
    )
    vals_dof_flat = poly_field(coords_dof)
    u_dof = type(nodes[0])(
        actx, (actx.from_numpy(vals_dof_flat.reshape(nodes[0][0].shape)),)
    )
    u_bt_np = poly_field(vol_src._q_points_host.T)
    u_bt_dev = cla.to_device(actx.queue, np.ascontiguousarray(u_bt_np))

    rng = np.random.default_rng(2026 + dim)
    pts_np = rng.uniform(-0.45, 0.45, size=(dim, 35))
    exact = poly_field(pts_np)

    # 1) (dim, N) NumPy array + DOFArray field
    res_np = vol_src.interpolate(actx, u_dof, pts_np)
    assert isinstance(res_np, cla.Array)
    assert np.max(np.abs(res_np.get(actx.queue) - exact)) < 1e-13

    # 2) (dim, N) PyOpenCL array + flat boxtree cla.Array field
    pts_dev = cla.to_device(actx.queue, np.ascontiguousarray(pts_np))
    res_dev = vol_src.interpolate(actx, u_bt_dev, pts_dev)
    assert isinstance(res_dev, cla.Array)
    assert np.max(np.abs(res_dev.get(actx.queue) - exact)) < 1e-13

    # 3) list / obj_array_1d of coordinate arrays + NumPy boxtree field
    pts_list = [pts_np[ax] for ax in range(dim)]
    res_list = vol_src.interpolate(actx, u_bt_np, pts_list)
    assert np.max(np.abs(res_list.get(actx.queue) - exact)) < 1e-13

    pts_oa = obj_array_1d(
        [
            cla.to_device(actx.queue, np.ascontiguousarray(pts_np[ax]))
            for ax in range(dim)
        ]
    )
    res_oa = vol_src.interpolate(actx, u_dof, pts_oa)
    assert np.max(np.abs(res_oa.get(actx.queue) - exact)) < 1e-13

    # 4) PointsTarget
    pt_target = PointsTarget(actx.from_numpy(pts_np))
    res_pt = vol_src.interpolate(actx, u_dof, pt_target)
    assert isinstance(res_pt, cla.Array)
    assert np.max(np.abs(res_pt.get(actx.queue) - exact)) < 1e-13

    # 5) Multi-component object array field
    field_vec = obj_array_1d([u_dof, 2.0 * u_dof])
    res_vec = vol_src.interpolate(actx, field_vec, pt_target)
    assert isinstance(res_vec, np.ndarray) and res_vec.dtype == object
    assert len(res_vec) == 2
    assert np.max(np.abs(res_vec[0].get(actx.queue) - exact)) < 1e-13
    assert np.max(np.abs(res_vec[1].get(actx.queue) - 2.0 * exact)) < 1e-13

    # 6) Discretization target (density_discr identity + curved 2D boundary)
    res_self = vol_src.interpolate(actx, u_bt_dev, vol_src.density_discr)
    assert np.max(np.abs(actx.to_numpy(flatten(res_self - u_dof, actx)))) < 1e-14

    if dim == 2:
        bdry_mesh = make_curve_mesh(
            lambda t: 0.25 * ellipse(1.0, t),
            np.linspace(0.0, 1.0, 17),
            order=4,
        )
        bdry_discr = Discretization(
            actx, bdry_mesh, InterpolatoryQuadratureSimplexGroupFactory(4)
        )
        res_bdry = vol_src.interpolate(actx, u_dof, bdry_discr)
        bnodes = bdry_discr.nodes()
        bcoords = np.stack(
            [actx.to_numpy(flatten(bnodes[ax], actx)) for ax in range(2)],
            axis=0,
        )
        assert (
            np.max(
                np.abs(
                    actx.to_numpy(flatten(res_bdry, actx)) - poly_field(bcoords)
                )
            )
            < 1e-13
        )

    # 7) Out-of-box targets raise ValueError
    out_pts = np.full((dim, 2), 1.5, dtype=np.float64)
    with pytest.raises(ValueError, match="lie inside the volume bounding box"):
        vol_src.interpolate(actx, u_dof, out_pts)


# }}}


# {{{ 4. BoxTree leaf-geometry API, copy(), refine_leaves(), adapt_boxtree()


@pytest.mark.parametrize("dim", [2, 3])
def test_boxtree_leaf_api_copy_refine_leaves_and_meshgen(fp64_queue, dim):
    """Verify public ``BoxTree`` leaf properties, ``copy``, and ``refine_leaves``."""
    bt = BoxTree()
    bt.generate_uniform_boxtree(
        fp64_queue,
        root_vertex=np.full(dim, -0.5, dtype=np.float64),
        root_extent=1.0,
        nlevels=2,
    )
    n_expected = 2**dim
    assert bt.leaf_boxes.shape == (n_expected,)
    assert bt.leaf_levels.shape == (n_expected,)
    assert np.all(bt.leaf_levels == 1)
    assert bt.leaf_centers.shape == (dim, n_expected)
    assert bt.leaf_centers.dtype == np.float64
    assert bt.leaf_extents.shape == (n_expected,)
    assert np.allclose(bt.leaf_extents, 0.5)

    # Deep copy is independent of mutations
    bt_copy = bt.copy()
    mask = np.zeros(n_expected, dtype=bool)
    mask[0] = True
    bt_copy.refine_leaves(mask)
    assert bt.n_active_boxes == n_expected
    assert bt_copy.n_active_boxes == n_expected - 1 + (2**dim)
    assert np.max(bt_copy.leaf_levels) == 2

    # MeshGen forwarding
    mg_cls = MeshGen2D if dim == 2 else MeshGen3D
    mg = mg_cls(3, 2, -0.5, 0.5, queue=fp64_queue)
    assert np.array_equal(mg.leaf_boxes, mg.boxtree.leaf_boxes)
    assert np.array_equal(mg.leaf_levels, mg.boxtree.leaf_levels)
    assert np.array_equal(mg.leaf_centers, mg.boxtree.leaf_centers)
    assert np.array_equal(mg.leaf_extents, mg.boxtree.leaf_extents)
    assert mg.leaf_centers.shape == (dim, n_expected)


def test_adapt_boxtree_max_level_and_max_leaves_rollback(fp64_queue):
    """Verify ``adapt_boxtree`` handles ``max_level`` and ``max_leaves`` rollback."""
    bt = BoxTree()
    bt.generate_uniform_boxtree(
        fp64_queue,
        root_vertex=np.array([-0.5, -0.5]),
        root_extent=1.0,
        nlevels=2,
    )
    orig_leaves = bt.n_active_boxes

    def mark_origin_leaf(tree: BoxTree) -> np.ndarray:
        dists = np.linalg.norm(tree.leaf_centers, axis=0)
        return dists <= np.min(dists) + 1e-12

    # 1) Stop via max_level without mutating input tree
    adapted_lev, n_passes_lev = adapt_boxtree(
        bt, mark_origin_leaf, max_level=3, max_passes=10
    )
    assert bt.n_active_boxes == orig_leaves
    assert n_passes_lev == 2
    assert int(np.max(adapted_lev.leaf_levels)) == 3

    # 2) Rollback when a pass would exceed max_leaves
    budget = 16
    adapted_budget, n_passes_budget = adapt_boxtree(
        bt,
        lambda tree: np.ones(tree.n_active_boxes, dtype=bool),
        max_leaves=budget,
        max_passes=10,
    )
    # 4 -> 16 (fits) -> 64 (exceeds 16, rolled back!)
    assert n_passes_budget == 1
    assert adapted_budget.n_active_boxes == 16
    assert int(np.max(adapted_budget.leaf_levels)) == 2


# }}}


# {{{ 5. Low-level factory make_volume_fmm_wrangler


def test_make_volume_fmm_wrangler_sumpy_parity(
    fp64_queue, tmp_path, fast_build_config
):
    """Verify ``make_volume_fmm_wrangler`` matches manual Sumpy wrangler setup."""
    q_order = 4
    nlevels = 3
    fmm_order = 8
    mesh = MeshGen2D(q_order, nlevels, -0.5, 0.5, queue=fp64_queue)
    q_pts, q_w, tree, trav = build_geometry_info(
        fp64_queue.context, fp64_queue, 2, q_order, mesh, a=-0.5, b=0.5
    )

    knl = LaplaceKernel(2)
    knl_dx = AxisTargetDerivative(0, knl)
    tknls = [knl, knl_dx]

    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_wrangler_factory.sqlite"),
        root_extent=1.0,
        queue=fp64_queue,
    )
    tbl_pot, _ = tm.get_table(
        2, "Laplace", q_order, queue=fp64_queue, build_config=fast_build_config
    )
    tbl_dx, _ = tm.get_table(
        2,
        "Laplace-Dx",
        q_order,
        queue=fp64_queue,
        build_config=fast_build_config,
    )
    tbl_dict = {repr(knl): tbl_pot, repr(knl_dx): tbl_dx}

    # Manual construction
    ef = DefaultExpansionFactory()
    mpole_cls = ef.get_multipole_expansion_class(knl)
    local_cls = ef.get_local_expansion_class(knl)
    tree_indep = FPNDSumpyTreeIndependentDataForWrangler(
        fp64_queue.context,
        partial(mpole_cls, knl),
        partial(local_cls, knl),
        tknls,
        exclude_self=True,
        queue=fp64_queue,
    )
    manual_wrangler = FPNDSumpyExpansionWrangler(
        tree_indep=tree_indep,
        queue=fp64_queue,
        traversal=trav,
        dtype=np.float64,
        fmm_level_to_order=lambda _k, _ka, _t, _lev: fmm_order,
        near_field_table=tbl_dict,
        quad_order=q_order,
        self_extra_kwargs={
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        },
        pde_conforming="auto",
    )

    # Factory construction
    factory_wrangler = make_volume_fmm_wrangler(
        fp64_queue,
        trav,
        tknls,
        tbl_dict,
        q_order,
        fmm_order=fmm_order,
        backend="sumpy",
    )

    x = q_pts[0].get(fp64_queue)
    y = q_pts[1].get(fp64_queue)
    f_host = np.exp(-50.0 * (x * x + y * y))
    f_dev = cla.to_device(fp64_queue, f_host)
    sw_dev = f_dev * q_w

    out_manual = drive_volume_fmm(trav, manual_wrangler, sw_dev, f_dev)
    out_factory = drive_volume_fmm(trav, factory_wrangler, sw_dev, f_dev)

    for idx in range(2):
        diff = np.max(
            np.abs(
                out_manual[idx].get(fp64_queue)
                - out_factory[idx].get(fp64_queue)
            )
        )
        assert diff < 1e-14

    # Validation checks
    with pytest.raises(TypeError, match="may not specify both"):
        make_volume_fmm_wrangler(
            fp64_queue,
            trav,
            knl,
            tbl_pot,
            q_order,
            fmm_order=8,
            fmm_level_to_order=lambda *_: 8,
        )
    with pytest.raises(ValueError, match="Unknown FMM wrangler backend"):
        make_volume_fmm_wrangler(
            fp64_queue,
            trav,
            knl,
            tbl_pot,
            q_order,
            backend="bogus",  # type: ignore[arg-type]
        )


# }}}
