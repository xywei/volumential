# SPDX-License-Identifier: MIT
"""End-to-end :mod:`pytential` interop tests for :mod:`volumential.source`."""

from __future__ import annotations

import numpy as np
import pytest
from arraycontext import flatten

import pytential
from meshmode.discretization import Discretization
from meshmode.discretization.poly_element import (
    GaussLegendreTensorProductGroupFactory,
    InterpolatoryQuadratureSimplexGroupFactory,
)
from meshmode.mesh import TensorProductElementGroup
from meshmode.mesh.generation import (
    ellipse,
    generate_regular_rect_mesh,
    make_curve_mesh,
)
from pytential import GeometryCollection, bind, sym
from pytential.array_context import PyOpenCLArrayContext
from pytential.linalg.gmres import gmres
from pytential.qbx import QBXLayerPotentialSource
from pytential.target import PointsTarget
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.kernel import HelmholtzKernel, LaplaceKernel

from volumential import V, VolumePotentialSource
from volumential.mesh import MeshGen2D, MeshGen3D
from volumential.mesh.tree import BoxTree
from volumential.source import VolumePotentialPreprocessor
from volumential.tables.table import DuffyBuildConfig


@pytest.fixture
def pytential_actx(fp64_queue):
    """Return a :mod:`pytential` ``PyOpenCLArrayContext`` on FP64 PoCL."""
    return PyOpenCLArrayContext(fp64_queue)


@pytest.fixture(scope="module")
def shared_interop_cache(tmp_path_factory):
    """Shared SQLite table cache across tests in this module for fast runs."""
    return tmp_path_factory.mktemp("pytential_interop") / "nft_interop.sqlite"


@pytest.fixture
def fast_build_config():
    """Fast, accurate Duffy build config for unit/interop tests."""
    return DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=16,
        radial_quad_order=40,
    )


def _eval_gaussian_2d_exact(x, y, alpha=160.0):
    """Return ``(u, f, gx, gy)`` for ``u = exp(-alpha r^2)``, ``-Delta u = f``."""
    r2 = x * x + y * y
    u = np.exp(-alpha * r2)
    f = 4.0 * alpha * (1.0 - alpha * r2) * u
    gx = -2.0 * alpha * x * u
    gy = -2.0 * alpha * y * u
    return u, f, gx, gy


# {{{ 1. Node coordinate & quadrature weight parity across constructors


@pytest.mark.parametrize("dim,q_order,nlevels", [(2, 4, 2), (3, 3, 2)])
def test_node_and_weight_parity_from_box(pytential_actx, dim, q_order, nlevels):
    """Exact (< 1e-15) coordinate and weight parity in 2D and 3D for ``from_box``."""
    actx = pytential_actx
    bbox = tuple((-0.5, 0.5) for _ in range(dim))
    vol_src = VolumePotentialSource.from_box(actx, q_order, nlevels, bbox=bbox)
    discr = vol_src.density_discr

    assert vol_src.ambient_dim == dim
    assert vol_src.dim == dim
    assert discr.mesh.vertices is None
    assert discr.ndofs == (2 ** (dim * (nlevels - 1))) * (q_order**dim)

    # Check exact node coordinate parity after boxtree_from_dof
    bt_pts_host = vol_src._q_points_host
    discr_nodes = discr.nodes()
    for ax in range(dim):
        mapped = vol_src.boxtree_from_dof(actx, actx.thaw(discr_nodes[ax])).get(
            actx.queue
        )
        assert np.max(np.abs(mapped - bt_pts_host[:, ax])) < 1e-15

    # Round-trip dof_from_boxtree -> boxtree_from_dof
    rng = np.random.default_rng(1234 + dim)
    raw = rng.standard_normal(vol_src.ndofs)
    dof_ary = vol_src.dof_from_boxtree(actx, raw)
    roundtrip = vol_src.boxtree_from_dof(actx, dof_ary).get(actx.queue)
    assert np.max(np.abs(roundtrip - raw)) < 1e-15

    # Check exact volume quadrature weight parity
    waa = bind(discr, sym.weights_and_area_elements(dim, dim=dim))(actx)
    waa_bt = vol_src.boxtree_from_dof(actx, waa).get(actx.queue)
    assert np.max(np.abs(waa_bt - vol_src._q_weights_host)) < 1e-15

    # Check sym.integral and pytential.norm natively on density_discr
    ones = actx.np.ones_like(actx.thaw(discr_nodes[0]))
    vol_int = bind(discr, sym.integral(dim, dim, sym.var("f")))(actx, f=ones)
    assert abs(float(actx.to_numpy(vol_int)) - 1.0) < 1e-14
    vol_norm = pytential.norm(discr, ones, p=2)
    assert abs(float(actx.to_numpy(vol_norm)) - 1.0) < 1e-14


@pytest.mark.parametrize("dim", [2, 3])
def test_constructors_meshgen_boxtree_discretization_and_copy(pytential_actx, dim):
    """Verify ``from_meshgen``, ``from_boxtree``, ``from_discretization``, copy."""
    actx = pytential_actx
    q_order = 3
    nlevels = 2

    # from_meshgen
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mg = mesh_cls(q_order, nlevels, -0.5, 0.5, queue=actx.queue)
    src_mg = VolumePotentialSource.from_meshgen(actx, mg)
    for ax in range(dim):
        mapped = src_mg.boxtree_from_dof(
            actx, actx.thaw(src_mg.density_discr.nodes()[ax])
        ).get(actx.queue)
        assert np.max(np.abs(mapped - mg.get_q_points()[:, ax])) < 1e-15

    # from_boxtree with adaptive 2:1-balanced refinement
    bt = BoxTree()
    bt.generate_uniform_boxtree(
        actx.queue,
        nlevels=2,
        root_extent=1.0,
        root_vertex=np.full(dim, -0.5, dtype=np.float64),
    )
    refine_flags = np.zeros(bt.nboxes, dtype=bool)
    coarsen_flags = np.zeros(bt.nboxes, dtype=bool)
    refine_flags[int(bt._tree.leaf_boxes[0])] = True
    bt.refine_and_coarsen(refine_flags=refine_flags, coarsen_flags=coarsen_flags)
    src_bt = VolumePotentialSource.from_boxtree(actx, bt, q_order)
    assert src_bt.boxtree.n_active_boxes == bt.n_active_boxes
    for ax in range(dim):
        mapped = src_bt.boxtree_from_dof(
            actx, actx.thaw(src_bt.density_discr.nodes()[ax])
        ).get(actx.queue)
        assert np.max(np.abs(mapped - src_bt._q_points_host[:, ax])) < 1e-15

    # from_discretization with meshmode's regular rect mesh (distinct element order)
    rect_mesh = generate_regular_rect_mesh(
        a=(-0.5,) * dim,
        b=(0.5,) * dim,
        nelements_per_axis=(2,) * dim,
        group_cls=TensorProductElementGroup,
    )
    rect_discr = Discretization(
        actx, rect_mesh, GaussLegendreTensorProductGroupFactory(q_order - 1)
    )
    src_discr = VolumePotentialSource.from_discretization(actx, rect_discr)
    assert src_discr.density_discr is rect_discr
    for ax in range(dim):
        mapped = src_discr.boxtree_from_dof(
            actx, actx.thaw(rect_discr.nodes()[ax])
        ).get(actx.queue)
        assert np.max(np.abs(mapped - src_discr._q_points_host[:, ax])) < 1e-15

    # copy preserves geometry and applies parameter overrides
    src_copy = src_mg.copy(backend="dmk", fmm_order=8)
    assert src_copy.density_discr is src_mg.density_discr
    assert src_copy.backend == "dmk"
    assert src_copy.fmm_level_to_order(None, None, None, 0) == 8


# }}}


# {{{ 2. Direct symbolic eval, gradients, target routing, deduplication & backends


def test_direct_symbolic_eval_vol_bdry_outbox_and_grad(
    pytential_actx, shared_interop_cache, fast_build_config
):
    """Verify ``sym.S``, ``V``, ``sym.grad``, target routing, and deduplication."""
    actx = pytential_actx
    knl = LaplaceKernel(2)
    q_order = 6
    nlevels = 4
    alpha = 80.0
    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order,
        nlevels,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=12,
        table_cache_path=shared_interop_cache,
        build_config=fast_build_config,
    )

    # Interior boundary curve inside [-0.5, 0.5]^2
    bdry_mesh = make_curve_mesh(
        lambda t: 0.15 * ellipse(1.0, t),
        np.linspace(0.0, 1.0, 25),
        order=4,
    )
    bdry_discr = Discretization(
        actx, bdry_mesh, InterpolatoryQuadratureSimplexGroupFactory(4)
    )

    # Far exterior points (well outside 1 leaf width of [-0.5, 0.5]^2)
    out_pts = np.array(
        [[0.9, -0.95, 0.0, 1.1], [0.2, -0.8, 1.05, -0.9]], dtype=np.float64
    )
    out_target = PointsTarget(actx.from_numpy(out_pts))

    # Mixed in_box + out_box target
    mixed_pts = np.array(
        [[0.05, -0.1, 0.9, -1.0], [-0.08, 0.12, 0.1, 0.85]], dtype=np.float64
    )
    mixed_target = PointsTarget(actx.from_numpy(mixed_pts))

    places = GeometryCollection(
        {
            "vol": vol_src,
            "bdry": bdry_discr,
            "ext": out_target,
            "mixed": mixed_target,
        },
        auto_where=("vol", "vol"),
    )

    # Build source density f = -Delta(exp(-alpha r^2)) on vol
    vol_nodes = vol_src.density_discr.nodes()
    xv = actx.to_numpy(flatten(vol_nodes[0], actx))
    yv = actx.to_numpy(flatten(vol_nodes[1], actx))
    u_vol_ref_flat, f_vol_flat, gx_vol_ref_flat, gy_vol_ref_flat = (
        _eval_gaussian_2d_exact(xv, yv, alpha=alpha)
    )
    f_dof = actx.np.zeros_like(actx.thaw(vol_nodes[0]))
    f_dof = type(f_dof)(
        actx,
        (actx.from_numpy(f_vol_flat.reshape(f_dof[0].shape)),),
    )

    # Evaluate sym.S(..., qbx_forced_limit=None) and volumential.V(...) together
    # across vol, bdry, ext, and mixed targets, verifying single-solve deduplication!
    solve_calls = 0
    orig_eval = vol_src._eval_volume_potentials_boxtree

    def counting_eval(*args, **kwargs):
        nonlocal solve_calls
        solve_calls += 1
        return orig_eval(*args, **kwargs)

    vol_src._eval_volume_potentials_boxtree = counting_eval
    try:
        f_sym = sym.var("f")
        expr_multi = obj_array_1d(
            [
                V(knl, f_sym, source="vol", target="vol"),
                sym.S(
                    knl,
                    f_sym,
                    qbx_forced_limit=None,
                    source="vol",
                    target="bdry",
                ),
                V(knl, f_sym, source="vol", target="ext"),
                V(knl, f_sym, source="vol", target="mixed"),
            ]
        )
        u_vol, u_bdry, u_ext, u_mixed = bind(places, expr_multi)(actx, f=f_dof)
    finally:
        vol_src._eval_volume_potentials_boxtree = orig_eval

    assert solve_calls == 1, (
        "Expected single deduplicated volume solve across 4 targets, "
        f"got {solve_calls}"
    )

    # 1) vol -> vol accuracy
    u_vol_np = actx.to_numpy(flatten(u_vol, actx))
    rel_vol = np.linalg.norm(u_vol_np - u_vol_ref_flat) / np.linalg.norm(
        u_vol_ref_flat
    )
    assert rel_vol < 1e-5, f"vol -> vol relative error too large: {rel_vol:.3e}"

    # 2) vol -> bdry accuracy
    xb = actx.to_numpy(flatten(bdry_discr.nodes()[0], actx))
    yb = actx.to_numpy(flatten(bdry_discr.nodes()[1], actx))
    u_bdry_ref, _, _, _ = _eval_gaussian_2d_exact(xb, yb, alpha=alpha)
    u_bdry_np = actx.to_numpy(flatten(u_bdry, actx))
    rel_bdry = np.linalg.norm(u_bdry_np - u_bdry_ref) / np.linalg.norm(u_bdry_ref)
    assert rel_bdry < 1e-4, f"vol -> bdry relative error too large: {rel_bdry:.3e}"

    # 3) vol -> out_box accuracy (u_exact ~ 0 outside [-0.5, 0.5]^2 for alpha=80)
    u_ext_ref, _, _, _ = _eval_gaussian_2d_exact(out_pts[0], out_pts[1], alpha=alpha)
    u_ext_np = actx.to_numpy(u_ext)
    assert np.max(np.abs(u_ext_np - u_ext_ref)) < 1e-6

    # 4) vol -> mixed (in_box + out_box) accuracy
    u_mix_ref, _, _, _ = _eval_gaussian_2d_exact(
        mixed_pts[0], mixed_pts[1], alpha=alpha
    )
    u_mix_np = actx.to_numpy(u_mixed)
    assert np.max(np.abs(u_mix_np - u_mix_ref)) < 1e-5

    # 5) Near-boundary out_box target emits a clear UserWarning
    near_out = PointsTarget(
        actx.from_numpy(np.array([[0.52], [0.0]], dtype=np.float64))
    )
    places_near = GeometryCollection(
        {"vol": vol_src, "near_ext": near_out}, auto_where=("vol", "near_ext")
    )
    with pytest.warns(UserWarning, match="within one leaf box width"):
        bind(places_near, V(knl, sym.var("f")))(actx, f=f_dof)

    # 6) Gradient via sym.grad(2, V(knl, f))
    grad_expr = sym.grad(2, V(knl, sym.var("f"), source="vol", target="vol"))
    grad_val = bind(places, grad_expr)(actx, f=f_dof)
    gx_np = actx.to_numpy(flatten(grad_val[0], actx))
    gy_np = actx.to_numpy(flatten(grad_val[1], actx))
    rel_gx = np.linalg.norm(gx_np - gx_vol_ref_flat) / np.linalg.norm(
        gx_vol_ref_flat
    )
    rel_gy = np.linalg.norm(gy_np - gy_vol_ref_flat) / np.linalg.norm(
        gy_vol_ref_flat
    )
    assert rel_gx < 2e-4, f"grad_x error too large: {rel_gx:.3e}"
    assert rel_gy < 2e-4, f"grad_y error too large: {rel_gy:.3e}"


def test_backend_selection_parity_sumpy_dmk_box_dmk(
    pytential_actx, shared_interop_cache, fast_build_config
):
    """Verify ``sumpy``, ``dmk``, and ``box_dmk`` backends agree."""
    actx = pytential_actx
    knl = LaplaceKernel(2)
    q_order = 6
    nlevels = 4
    alpha = 80.0
    bbox = ((-0.5, 0.5), (-0.5, 0.5))
    cache_path = shared_interop_cache

    src_sumpy = VolumePotentialSource.from_box(
        actx,
        q_order,
        nlevels,
        bbox=bbox,
        backend="sumpy",
        fmm_order=12,
        table_cache_path=cache_path,
        build_config=fast_build_config,
    )
    src_dmk = src_sumpy.copy(backend="dmk", dmk_eps=1e-8)
    src_box_dmk = src_sumpy.copy(backend="box_dmk", dmk_eps=1e-7)

    vol_nodes = src_sumpy.density_discr.nodes()
    xv = actx.to_numpy(flatten(vol_nodes[0], actx))
    yv = actx.to_numpy(flatten(vol_nodes[1], actx))
    u_ref, f_flat, _, _ = _eval_gaussian_2d_exact(xv, yv, alpha=alpha)
    f_dof = type(vol_nodes[0])(
        actx, (actx.from_numpy(f_flat.reshape(vol_nodes[0][0].shape)),)
    )

    expr = V(knl, sym.var("f"))
    u_sumpy = actx.to_numpy(flatten(bind(src_sumpy, expr)(actx, f=f_dof), actx))
    u_dmk = actx.to_numpy(flatten(bind(src_dmk, expr)(actx, f=f_dof), actx))
    u_box_dmk = actx.to_numpy(flatten(bind(src_box_dmk, expr)(actx, f=f_dof), actx))

    norm_ref = np.linalg.norm(u_ref)
    assert np.linalg.norm(u_sumpy - u_ref) / norm_ref < 1e-5
    assert np.linalg.norm(u_dmk - u_sumpy) / norm_ref < 1e-6
    assert np.linalg.norm(u_box_dmk - u_sumpy) / norm_ref < 1e-5


# }}}


# {{{ 3. Coupled Poisson-Dirichlet BVP in ONE GeometryCollection (vol + QBX bdry)


def test_coupled_poisson_dirichlet_bvp_with_qbx(
    pytential_actx, shared_interop_cache, fast_build_config
):
    """Solve ``-Delta u = f`` in a disk via ``u = V[f] + D[mu]``."""
    actx = pytential_actx
    knl = LaplaceKernel(2)

    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order=6,
        nlevels=3,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=12,
        table_cache_path=shared_interop_cache,
        build_config=fast_build_config,
    )

    radius = 0.3
    bdry_mesh = make_curve_mesh(
        lambda t: radius * ellipse(1.0, t),
        np.linspace(0.0, 1.0, 33),
        order=5,
    )
    bdry_discr = Discretization(
        actx, bdry_mesh, InterpolatoryQuadratureSimplexGroupFactory(5)
    )
    qbx_src = QBXLayerPotentialSource(
        bdry_discr,
        fine_order=20,
        qbx_order=5,
        fmm_order=False,
    )

    # Interior test targets strictly inside the disk of radius 0.3
    theta = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    eval_pts = np.vstack(
        [
            np.concatenate([0.12 * np.cos(theta), 0.22 * np.cos(theta + 0.2)]),
            np.concatenate([0.12 * np.sin(theta), 0.22 * np.sin(theta + 0.2)]),
        ]
    )
    eval_target = PointsTarget(actx.from_numpy(eval_pts))

    places = GeometryCollection(
        {"vol": vol_src, "bdry": qbx_src, "eval": eval_target},
        auto_where=("bdry", "bdry"),
    )

    # Verify VolumePotentialPreprocessor leaves QBX IntG qbx_forced_limit untouched
    mu_sym = sym.var("mu")
    f_sym = sym.var("f")
    coupled_test_expr = (
        sym.D(knl, mu_sym, source="bdry", target="bdry", qbx_forced_limit=-1)
        + V(knl, f_sym, source="vol", target="bdry")
    )
    preprocessed = VolumePotentialPreprocessor("vol", places)(coupled_test_expr)
    qbx_child, vol_child = preprocessed.children
    assert qbx_child.qbx_forced_limit == -1
    assert vol_child.qbx_forced_limit is None

    # Exact solution: u(x, y) = sin(2x) cos(3y) + 0.5 (x^2 - y^2) + 0.3 x y
    # Satisfies -Delta u = 13 sin(2x) cos(3y) inside the disk (no compact support
    # requirement: V[f] is an exact particular solution on [-0.5, 0.5]^2 and
    # D[mu] supplies the harmonic correction matching the Dirichlet data).
    def exact_u(x, y):
        return (
            np.sin(2.0 * x) * np.cos(3.0 * y)
            + 0.5 * (x * x - y * y)
            + 0.3 * x * y
        )

    def exact_f(x, y):
        return 13.0 * np.sin(2.0 * x) * np.cos(3.0 * y)

    vol_nodes = vol_src.density_discr.nodes()
    xv = actx.to_numpy(flatten(vol_nodes[0], actx))
    yv = actx.to_numpy(flatten(vol_nodes[1], actx))
    f_flat = exact_f(xv, yv)
    f_dof = type(vol_nodes[0])(
        actx, (actx.from_numpy(f_flat.reshape(vol_nodes[0][0].shape)),)
    )

    bdry_nodes = places.get_discretization("bdry").nodes()
    xb = actx.to_numpy(flatten(bdry_nodes[0], actx))
    yb = actx.to_numpy(flatten(bdry_nodes[1], actx))
    g_dof = type(bdry_nodes[0])(
        actx, (actx.from_numpy(exact_u(xb, yb).reshape(bdry_nodes[0][0].shape)),)
    )

    # Step 1: evaluate RHS = g - V[f]|_bdry
    v_on_bdry = bind(places, V(knl, f_sym, source="vol", target="bdry"))(
        actx, f=f_dof
    )
    rhs = g_dof - v_on_bdry

    # Step 2: solve interior Dirichlet BIE D[mu]|_{bdry^-} = rhs via gmres
    bie_op = bind(
        places,
        sym.D(knl, mu_sym, source="bdry", target="bdry", qbx_forced_limit=-1),
    )
    scipy_op = bie_op.scipy_op(actx, "mu", dtype=np.float64, domains=["bdry"])
    gmres_res = gmres(scipy_op, rhs, tol=1e-10)
    mu_sol = gmres_res.solution

    # Step 3: evaluate u = V[f] + D[mu] at interior evaluation points in ONE call
    u_eval_expr = V(knl, f_sym, source="vol", target="eval") + sym.D(
        knl, mu_sym, source="bdry", target="eval", qbx_forced_limit=None
    )
    u_eval = actx.to_numpy(
        bind(places, u_eval_expr)(actx, f=f_dof, mu=mu_sol)
    )
    u_exact = exact_u(eval_pts[0], eval_pts[1])
    rel_err = np.linalg.norm(u_eval - u_exact) / np.linalg.norm(u_exact)
    assert rel_err < 1e-6, f"Coupled Poisson-Dirichlet BVP error: {rel_err:.3e}"


# }}}


# {{{ 4. Helmholtz Lippmann-Schwinger Volume Integral Equation via GMRES


def test_helmholtz_lippmann_schwinger_vie_gmres(pytential_actx, tmp_path):
    """Solve ``(I + k^2 V_k[q * u]) = u_inc`` via ``scipy_op`` and ``gmres``."""
    actx = pytential_actx
    k_val = 2.5
    knl = HelmholtzKernel(2)

    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order=3,
        nlevels=3,
        bbox=((-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=10,
        table_cache_path=tmp_path / "nft_helmholtz_vie.sqlite",
    )
    places = GeometryCollection({"vol": vol_src}, auto_where=("vol", "vol"))

    vol_nodes = vol_src.density_discr.nodes()
    xv = actx.to_numpy(flatten(vol_nodes[0], actx))
    yv = actx.to_numpy(flatten(vol_nodes[1], actx))
    r2 = xv * xv + yv * yv

    # Smooth compactly supported contrast q(x) and incident plane wave u_inc(x)
    q_np = 0.4 * np.exp(-40.0 * r2)
    u_inc_np = np.exp(1j * k_val * xv)

    shape = vol_nodes[0][0].shape
    q_dof = type(vol_nodes[0])(actx, (actx.from_numpy(q_np.reshape(shape)),))
    u_inc_dof = type(vol_nodes[0])(
        actx, (actx.from_numpy(u_inc_np.astype(np.complex128).reshape(shape)),)
    )

    u_sym = sym.var("u")
    q_sym = sym.var("q")
    k_sym = sym.var("k")
    vie_expr = u_sym + (k_sym**2) * V(
        knl, q_sym * u_sym, source="vol", target="vol", k=k_sym
    )
    bound_vie = bind(places, vie_expr)

    scipy_op = bound_vie.scipy_op(
        actx,
        "u",
        dtype=np.complex128,
        domains=["vol"],
        q=q_dof,
        k=k_val,
    )
    gmres_res = gmres(scipy_op, u_inc_dof, tol=1e-8)
    u_sol = gmres_res.solution

    # Verify VIE residual < 1e-6 and non-trivial scattered field
    lhs = bound_vie(actx, u=u_sol, q=q_dof, k=k_val)
    resid = pytential.norm(vol_src.density_discr, lhs - u_inc_dof, p=2)
    rhs_norm = pytential.norm(vol_src.density_discr, u_inc_dof, p=2)
    rel_resid = float(actx.to_numpy(resid / rhs_norm))
    assert rel_resid < 1e-6, f"Lippmann-Schwinger VIE residual: {rel_resid:.3e}"

    scattered_norm = float(
        actx.to_numpy(
            pytential.norm(vol_src.density_discr, u_sol - u_inc_dof, p=2) / rhs_norm
        )
    )
    assert scattered_norm > 1e-3, "Expected non-trivial scattered wave field"


# }}}
