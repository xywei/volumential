# SPDX-License-Identifier: MIT
"""Unit tests for the ergonomic Volumential public API building blocks."""

from __future__ import annotations

import gc
from functools import partial
from types import SimpleNamespace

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
from sumpy.kernel import (
    AxisTargetDerivative,
    DirectionalSourceDerivative,
    HelmholtzKernel,
    LaplaceKernel,
    StokesletKernel,
    YukawaKernel,
)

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
from volumential.kernels.symmetry import (
    get_kernel_scaling_policy,
    inferred_scaling_spec,
    scaling_power_and_log_flag,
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


def test_make_volume_fmm_wrangler_fmmlib_forwards_traversal(
    fp64_queue, monkeypatch
):
    """Verify ``make_volume_fmm_wrangler(..., backend='fmmlib')`` forwards
    ``traversal``.
    """
    import volumential.fmm.fmmlib as fmmlib_mod

    captured: dict[str, object] = {}

    class _DummyTreeIndep:
        def __init__(self, *args, **kwargs):
            captured["tree_indep_args"] = (args, kwargs)

    class _DummyWrangler:
        def __init__(self, **kwargs):
            if "traversal" not in kwargs:
                raise TypeError("FMMLib wrangler requires traversal")
            captured["wrangler_kwargs"] = kwargs

    monkeypatch.setattr(
        fmmlib_mod, "FPNDFMMLibTreeIndependentDataForWrangler", _DummyTreeIndep
    )
    monkeypatch.setattr(
        fmmlib_mod, "FPNDFMMLibExpansionWrangler", _DummyWrangler
    )

    dummy_tree = SimpleNamespace(dimensions=2)
    dummy_trav = SimpleNamespace(tree=dummy_tree)
    wrangler = make_volume_fmm_wrangler(
        fp64_queue,
        dummy_trav,
        LaplaceKernel(2),
        near_field_table=object(),
        quad_order=3,
        fmm_order=8,
        backend="fmmlib",
    )
    assert isinstance(wrangler, _DummyWrangler)
    assert captured["wrangler_kwargs"]["traversal"] is dummy_trav
    assert captured["wrangler_kwargs"]["tree"] is dummy_tree


# }}}


# {{{ 6. Edge-case & PR review regression tests


def test_create_array_context_rejects_non_fp64_queue():
    """Explicit queues on non-fp64 devices raise ``RuntimeError``."""
    fake_device = SimpleNamespace(
        name="MockFP32Device",
        extensions="",
        double_fp_config=0,
    )
    fake_queue = SimpleNamespace(device=fake_device, properties=0)
    with pytest.raises(RuntimeError, match="fp64"):
        create_array_context(fake_queue)  # type: ignore[arg-type]


def test_boxtree_refine_leaves_error_keeps_host_and_device_in_sync(fp64_queue):
    """Failed ``refine_leaves`` leaves host and device trees untouched."""
    bt = BoxTree()
    bt.generate_uniform_boxtree(
        fp64_queue,
        root_vertex=np.array([-0.5, -0.5]),
        root_extent=1.0,
        nlevels=2,
    )
    orig_nboxes = bt.nboxes
    orig_leaves = bt.leaf_boxes.copy()
    orig_centers = bt.box_centers.get(fp64_queue).copy()

    refine_mask = np.array([True, False, False, False], dtype=bool)
    coarsen_mask = np.array([False, True, False, False], dtype=bool)
    with pytest.raises(RuntimeError):
        bt.refine_leaves(
            refine_mask,
            coarsen_mask=coarsen_mask,
            error_on_ignored_flags=True,
        )

    assert bt.nboxes == orig_nboxes
    assert bt.n_active_boxes == 4
    assert np.array_equal(bt.leaf_boxes, orig_leaves)
    assert np.array_equal(bt.active_boxes.get(fp64_queue), orig_leaves)
    assert bt.box_levels.get(fp64_queue).shape == (orig_nboxes,)
    assert np.array_equal(bt.box_centers.get(fp64_queue), orig_centers)


def test_adapt_boxtree_stops_before_level_restriction_cap(
    fp64_queue, monkeypatch
):
    """``adapt_boxtree`` checks ``max_leaves`` before invoking ``refine_leaves``."""
    bt = BoxTree()
    bt.generate_uniform_boxtree(
        fp64_queue,
        root_vertex=np.array([-0.5, -0.5]),
        root_extent=1.0,
        nlevels=2,
    )
    monkeypatch.setenv("VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES", "5")
    adapted, n_passes = adapt_boxtree(
        bt,
        lambda tree: np.ones(tree.n_active_boxes, dtype=bool),
        max_leaves=4,
    )
    assert n_passes == 0
    assert adapted.n_active_boxes == 4


def test_yukawa_derivative_rejects_complex_lambda_and_accepts_real(
    fp64_queue, tmp_path, fast_build_config
):
    """Yukawa derivatives reject complex ``lam`` and pass real ``lam`` cleanly."""
    actx = create_array_context(fp64_queue)
    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order=3,
        nlevels=2,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=6,
        table_cache_path=tmp_path / "nft_yukawa_deriv.sqlite",
        build_config=fast_build_config,
    )
    knl_dx = AxisTargetDerivative(0, YukawaKernel(2))
    op = bind(vol_src, V(knl_dx, sym.var("f"), lam=sym.var("lam")))

    nodes = vol_src.density_discr.nodes()
    x, y = actx.thaw(nodes)
    f_dof = actx.np.exp(-40.0 * (x**2 + y**2))

    with pytest.raises(ValueError, match="real screening parameter"):
        op(actx, f=f_dof, lam=1.0 + 1.0j)

    u_dx = op(actx, f=f_dof, lam=2.0)
    u_dx_np = actx.to_numpy(flatten(u_dx, actx))
    assert np.all(np.isfinite(u_dx_np))
    assert np.max(np.abs(u_dx_np)) > 0.0


def test_generic_complex_helmholtz_derivative_and_custom_b_param(
    fp64_queue, tmp_path, fast_build_config
):
    """Generic Duffy path handles complex kernels with real ``k`` and ``b`` param."""
    actx = create_array_context(fp64_queue)

    # 1) 2D Helmholtz derivative with helmholtz_k_name="b" must not collide
    # with Cahn-Hilliard's b kwarg and must build/reload a complex table.
    vol_src_b = VolumePotentialSource.from_box(
        actx,
        q_order=3,
        nlevels=2,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=6,
        table_cache_path=tmp_path / "nft_helm2d_b.sqlite",
        build_config=fast_build_config,
    )
    knl_b = AxisTargetDerivative(0, HelmholtzKernel(2, helmholtz_k_name="b"))
    tbl_b = vol_src_b._get_table_for_kernel(knl_b, {"b": 1.5}, fp64_queue)
    assert np.issubdtype(np.dtype(tbl_b.dtype), np.complexfloating)
    _, vals_b = tbl_b.get_reduced_table_data()
    assert np.all(np.isfinite(vals_b))
    assert np.max(np.abs(np.imag(vals_b))) > 0.0

    # Reload the cached complex table from SQLite via a fresh source
    vol_src_b_reload = VolumePotentialSource.from_box(
        actx,
        q_order=3,
        nlevels=2,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=6,
        table_cache_path=tmp_path / "nft_helm2d_b.sqlite",
        build_config=fast_build_config,
    )
    tbl_b_reload = vol_src_b_reload._get_table_for_kernel(
        knl_b, {"b": 1.5}, fp64_queue
    )
    assert np.issubdtype(np.dtype(tbl_b_reload.dtype), np.complexfloating)
    _, vals_b_reload = tbl_b_reload.get_reduced_table_data()
    assert np.allclose(vals_b, vals_b_reload, rtol=1e-14)

    # 2) End-to-end 2D Helmholtz derivative with real k=1.5 via generic Duffy
    vol_src_2d = VolumePotentialSource.from_box(
        actx,
        q_order=3,
        nlevels=2,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=6,
        table_cache_path=tmp_path / "nft_helm2d_dx.sqlite",
        build_config=fast_build_config,
    )
    knl_2d = AxisTargetDerivative(0, HelmholtzKernel(2))
    op_2d = bind(vol_src_2d, V(knl_2d, sym.var("f"), k=sym.var("k")))
    x, y = actx.thaw(vol_src_2d.density_discr.nodes())
    f_2d = actx.np.exp(-40.0 * (x**2 + y**2))
    out_2d = op_2d(actx, f=f_2d, k=1.5)
    out_2d_np = actx.to_numpy(flatten(out_2d, actx))
    assert np.iscomplexobj(out_2d_np)
    assert np.all(np.isfinite(out_2d_np))
    assert np.max(np.abs(np.imag(out_2d_np))) > 0.0

    # 3) 3D Helmholtz derivative with real k=2.0 uses complex table dtype
    vol_src_3d = VolumePotentialSource.from_box(
        actx,
        q_order=2,
        nlevels=1,
        bbox=((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=6,
        table_cache_path=tmp_path / "nft_helm3d_dx.sqlite",
        build_config=DuffyBuildConfig(
            radial_rule="tanh-sinh-fast",
            regular_quad_order=8,
            radial_quad_order=21,
        ),
    )
    knl_3d = AxisTargetDerivative(0, HelmholtzKernel(3))
    tbl_3d = vol_src_3d._get_table_for_kernel(knl_3d, {"k": 2.0}, fp64_queue)
    assert np.issubdtype(np.dtype(tbl_3d.dtype), np.complexfloating)


def test_inferred_scaling_spec_nested_derivatives(fp64_queue, tmp_path):
    """Nested derivatives subtract total derivative depth from extent power."""
    lap2 = LaplaceKernel(2)
    lap3 = LaplaceKernel(3)
    d1_lap3 = AxisTargetDerivative(0, lap3)
    d2_lap3 = AxisTargetDerivative(0, AxisTargetDerivative(1, lap3))
    mixed_lap2 = AxisTargetDerivative(0, DirectionalSourceDerivative(lap2))

    assert inferred_scaling_spec(lap2) == (2, True)
    assert inferred_scaling_spec(lap3) == (2, False)
    assert inferred_scaling_spec(d1_lap3) == (1, False)
    assert inferred_scaling_spec(d2_lap3) == (0, False)
    assert inferred_scaling_spec(mixed_lap2) == (0, False)

    policy = get_kernel_scaling_policy(d2_lap3, 1)
    assert policy.mode == "canonical_single_table"
    assert policy.scaling_code == "1.0"
    assert policy.displacement_code == "0.0"
    assert scaling_power_and_log_flag(d2_lap3, 1) == (0, False)

    # Verify scale invariance on a level-1 leaf vs level-0 root table for
    # AxisTargetDerivative(0, AxisTargetDerivative(1, LaplaceKernel(3)))
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=8,
        radial_quad_order=21,
    )
    with NearFieldInteractionTableManager(
        str(tmp_path / "nft_d2_lap3.sqlite"),
        root_extent=1.0,
        queue=fp64_queue,
    ) as tm:
        tbl_lev0, _ = tm.get_table(
            3,
            "lap3_dxy",
            2,
            source_box_level=0,
            sumpy_knl=d2_lap3,
            queue=fp64_queue,
            build_config=cfg,
        )
        tbl_lev1, _ = tm.get_table(
            3,
            "lap3_dxy",
            2,
            source_box_level=1,
            sumpy_knl=d2_lap3,
            queue=fp64_queue,
            build_config=cfg,
        )
    # Power 0 means level-1 table entries equal level-0 entries (ratio^0 == 1)
    _, vals0 = tbl_lev0.get_reduced_table_data()
    _, vals1 = tbl_lev1.get_reduced_table_data()
    assert np.allclose(vals1, vals0, rtol=1e-10, atol=1e-12)


def test_interpolate_points_target_mutation_and_discr_weakref(fp64_queue):
    """``PointsTarget`` is not cached; ``Discretization`` cache uses weakrefs."""
    actx = create_array_context(fp64_queue)
    vol_src = VolumePotentialSource.from_box(
        actx, q_order=2, nlevels=1, bbox=((-0.5, 0.5), (-0.5, 0.5))
    )
    field = np.ones(vol_src.ndofs, dtype=np.float64)

    coords_dev = cla.to_device(
        fp64_queue, np.array([[0.0], [0.0]], dtype=np.float64)
    )
    pt_target = PointsTarget(coords_dev)
    res_in = vol_src.interpolate(actx, field, pt_target).get(fp64_queue)
    assert np.allclose(res_in, [1.0])

    # Mutate PointsTarget coordinates in place to lie outside [-0.5, 0.5]^2
    coords_dev.set(np.array([[2.0], [0.0]], dtype=np.float64), queue=fp64_queue)
    with pytest.raises(ValueError, match="lie inside the volume bounding box"):
        vol_src.interpolate(actx, field, pt_target)

    # Discretization target is cached via weakref and evicted on GC
    bdry_mesh = make_curve_mesh(
        lambda t: 0.25 * ellipse(1.0, t),
        np.linspace(0.0, 1.0, 9),
        order=2,
    )
    bdry_discr = Discretization(
        actx, bdry_mesh, InterpolatoryQuadratureSimplexGroupFactory(2)
    )
    vol_src.interpolate(actx, field, bdry_discr)
    assert id(bdry_discr) in vol_src._target_routing_cache
    del bdry_discr
    gc.collect()
    assert len(vol_src._target_routing_cache) == 0


def test_from_boxtree_snapshots_tree_against_caller_mutation(fp64_queue):
    """Mutating a caller's ``BoxTree`` after ``from_boxtree`` is isolated."""
    actx = create_array_context(fp64_queue)
    bt = BoxTree()
    bt.generate_uniform_boxtree(
        fp64_queue,
        root_vertex=np.array([-0.5, -0.5]),
        root_extent=1.0,
        nlevels=2,
    )
    vol_src = VolumePotentialSource.from_boxtree(actx, bt, q_order=3)
    assert vol_src.boxtree.n_active_boxes == 4

    # Refine the caller's tree after construction
    bt.refine_leaves(np.array([True, False, False, False], dtype=bool))
    assert bt.n_active_boxes == 7
    assert vol_src.boxtree.n_active_boxes == 4

    # Interpolation on vol_src still succeeds on the snapshotted 4-leaf tree
    field = np.full(vol_src.ndofs, 3.25, dtype=np.float64)
    val = vol_src.interpolate(
        actx, field, np.array([[0.0], [0.0]], dtype=np.float64)
    ).get(fp64_queue)
    assert np.allclose(val, [3.25])


def test_interpolate_integer_and_boolean_fields_promote_to_float(fp64_queue):
    """Integer and boolean fields promote to floating point in ``interpolate``."""
    actx = create_array_context(fp64_queue)
    vol_src = VolumePotentialSource.from_box(
        actx, q_order=2, nlevels=1, bbox=((-0.5, 0.5), (-0.5, 0.5))
    )
    center = np.array([[0.0], [0.0]], dtype=np.float64)

    int_field = np.array([0, 0, 1, 1], dtype=np.int64)
    out_int = vol_src.interpolate(actx, int_field, center)
    assert out_int.dtype == np.float64
    assert np.allclose(out_int.get(fp64_queue), [0.5])

    bool_field = np.array([False, False, True, True], dtype=bool)
    out_bool = vol_src.interpolate(actx, bool_field, center)
    assert out_bool.dtype == np.float64
    assert np.allclose(out_bool.get(fp64_queue), [0.5])

    empty_targets = np.empty((2, 0), dtype=np.float64)
    out_empty = vol_src.interpolate(actx, int_field, empty_targets)
    assert out_empty.dtype == np.float64
    assert out_empty.shape == (0,)


# }}}
