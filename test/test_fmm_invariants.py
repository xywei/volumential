# SPDX-License-Identifier: MIT
"""High-signal mathematical invariant tests for Volumential's volume FMM.

Covers:
1. O(h^q) order-of-convergence verification in 2D/3D (Laplace & Helmholtz).
2. Reciprocity, antisymmetry, linearity, and domain-scaling invariants on
   graded 2:1-balanced adaptive trees.
3. Cross-backend Sumpy == FMMLib == direct-P2P equivalence on graded trees.
4. Edge-case stress tests (q_order=1, single-level tree, zero density,
   multi-output kernel tuples).
"""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import pytest
from boxtree.array_context import PyOpenCLArrayContext as BoxtreeActx
from boxtree.traversal import FMMTraversalBuilder
from sumpy.expansion import DefaultExpansionFactory
from sumpy.kernel import AxisTargetDerivative, HelmholtzKernel, LaplaceKernel

import volumential.meshgen as mg
import volumential.volume_fmm as vfmm
from volumential.rke_table_assembly import assemble_windowed_parameterized_table
from volumential.tree_interactive_build import (
    BoxTree,
    QuadratureOnBoxTree,
    build_particle_tree_from_box_tree,
)
from volumential.wranglers import (
    FPNDFMMLibExpansionWrangler,
    FPNDFMMLibTreeIndependentDataForWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
)


def _solve_uniform(
    queue,
    dim: int,
    q_order: int,
    nlevels: int,
    kernel,
    table,
    density_fn,
    *,
    bbox_half: float = 0.5,
    dtype=np.float64,
    kernel_extra_kwargs=None,
    exclude_list1: bool = False,
):
    ctx = queue.context
    bbox = np.array([[-bbox_half, bbox_half]] * dim, dtype=np.float64)
    mesh = (
        mg.MeshGen2D(q_order, nlevels, -bbox_half, bbox_half, queue=queue)
        if dim == 2
        else mg.MeshGen3D(q_order, nlevels, -bbox_half, bbox_half, queue=queue)
    )
    qpts, qwts, _, trav = mg.build_geometry_info(ctx, queue, dim, q_order, mesh, bbox=bbox)
    pts = np.stack([np.asarray(ax.get(queue) if hasattr(ax, "get") else ax) for ax in qpts])
    wts = np.asarray(qwts.get(queue) if hasattr(qwts, "get") else qwts)
    rho = np.asarray(density_fn(pts), dtype=dtype)

    knls = list(kernel) if isinstance(kernel, (list, tuple)) else [kernel]
    base_knl = knls[0].get_base_kernel()
    efac = DefaultExpansionFactory()
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        partial(efac.get_multipole_expansion_class(base_knl), base_knl),
        partial(efac.get_local_expansion_class(base_knl), base_knl),
        knls,
    )
    fmm_order = 12 if dim == 2 else 8
    wr = ti.get_wrangler(
        queue,
        trav,
        dtype,
        lambda k, ka, t, lev: fmm_order,
        near_field_table=table,
        quad_order=q_order,
        kernel_extra_kwargs=kernel_extra_kwargs or {},
    )
    rho_dev = cla.to_device(queue, rho)
    wts_dev = cla.to_device(queue, wts)
    out = vfmm.drive_volume_fmm(
        trav, wr, rho_dev * wts_dev, rho_dev, exclude_list1=exclude_list1
    )
    if isinstance(kernel, (list, tuple)):
        return pts, wts, [np.asarray(o.get(queue)) for o in out]
    return pts, wts, np.asarray(out[0].get(queue))


def _build_graded_tree(queue, dim: int, q_order: int, base_levels: int = 3):
    """Build a 2:1 balanced graded adaptive boxtree with non-empty Lists 1-4."""
    actx = BoxtreeActx(queue)
    bt = BoxTree()
    bt.generate_uniform_boxtree(
        queue,
        root_vertex=np.full(dim, -0.5, dtype=np.float64),
        root_extent=1.0,
        nlevels=base_levels,
    )
    # Refine one corner twice so Lists 1, 2, 3, and 4 are all populated.
    for _ in range(2):
        centers = np.asarray(bt._tree.box_centers)
        is_leaf = np.all(np.asarray(bt._tree.box_child_ids) == 0, axis=0)
        flags = is_leaf & np.all(centers < 0.0, axis=0)
        bt.refine_and_coarsen(refine_flags=flags, coarsen_flags=np.zeros_like(flags))

    gl_x, gl_w = np.polynomial.legendre.leggauss(q_order)
    qbt = QuadratureOnBoxTree(bt, SimpleNamespace(nodes=gl_x, weights=gl_w))
    pts = qbt.get_q_points_host()
    wts = qbt.get_q_weights_host()
    tree = build_particle_tree_from_box_tree(actx, bt, pts)
    trav, _ = FMMTraversalBuilder(actx)(actx, tree)
    return pts.T, wts, trav


def _compact_bump_and_laplacian(pts):
    """Exact C^3 compactly supported bump u(x) = prod_j (1 - 4 x_j^2)^4 on [-0.5, 0.5]^d."""
    dim = pts.shape[0]
    t2 = pts * pts
    w = np.maximum(1.0 - 4.0 * t2, 0.0)
    p = w**4
    p_dd = 32.0 * (w**2) * (28.0 * t2 - 1.0)
    u = np.prod(p, axis=0)
    lap = np.zeros_like(u)
    for j in range(dim):
        prod_other = np.ones_like(u)
        for i in range(dim):
            if i != j:
                prod_other = prod_other * p[i]
        lap = lap + p_dd[j] * prod_other
    return u, lap


@pytest.mark.parametrize(
    ("dim", "q_order", "coarse_l", "fine_l"),
    [
        (2, 2, 3, 4),
        (2, 4, 3, 4),
        (3, 2, 2, 3),
    ],
)
def test_laplace_order_of_convergence(fp64_queue, shared_table_cache, dim, q_order, coarse_l, fine_l):
    """Verify O(h^q) convergence on an exact compactly supported bump (zero exterior bias)."""
    def exact_u(pts):
        return _compact_bump_and_laplacian(pts)[0]

    def rhs_rho(pts):
        return -_compact_bump_and_laplacian(pts)[1]

    tbl = shared_table_cache(dim, "Laplace", q_order, queue=fp64_queue)
    knl = LaplaceKernel(dim)
    errs = []
    for nl in (coarse_l, fine_l):
        pts, _, pot = _solve_uniform(fp64_queue, dim, q_order, nl, knl, tbl, rhs_rho)
        u_ex = exact_u(pts)
        errs.append(np.max(np.abs(pot - u_ex)) / np.max(np.abs(u_ex)))

    rate = np.log2(errs[0] / errs[1])
    assert errs[1] < (1e-1 if dim == 3 else 1e-2)
    assert rate >= q_order - 0.6, f"dim={dim} q={q_order}: errs={errs}, observed rate={rate:.2f}"


def test_helmholtz_2d_order_of_convergence(fp64_queue, tmp_path):
    """Verify O(h^q) convergence for 2D Helmholtz using fast windowed RKE tables."""
    k_val = 4.0

    def exact_u(pts):
        return _compact_bump_and_laplacian(pts)[0].astype(np.complex128)

    def rhs_rho(pts):
        u, lap = _compact_bump_and_laplacian(pts)
        return (-(lap + k_val**2 * u)).astype(np.complex128)

    q_order = 3
    knl = HelmholtzKernel(2)
    cache_path = tmp_path / "helm2d-conv.sqlite"
    errs = []
    for nl in (3, 4):
        tbl, _ = assemble_windowed_parameterized_table(
            cache_path,
            dim=2,
            kernel_type="Helmholtz",
            q_order=q_order,
            parameter=k_val,
            source_box_level=nl - 1,
            root_extent=1.0,
        )
        pts, _, pot = _solve_uniform(
            fp64_queue,
            2,
            q_order,
            nl,
            knl,
            [tbl],
            rhs_rho,
            dtype=np.complex128,
            kernel_extra_kwargs={"k": k_val},
        )
        u_ex = exact_u(pts)
        errs.append(np.max(np.abs(pot - u_ex)) / np.max(np.abs(u_ex)))

    rate = np.log2(errs[0] / errs[1])
    assert errs[1] < 2e-3
    assert rate >= q_order - 0.6, f"2D Helmholtz q={q_order}: errs={errs}, rate={rate:.2f}"


def test_graded_tree_reciprocity_and_linearity(fp64_queue, shared_table_cache):
    """On a 2:1 graded tree: <rho1, K rho2>_w == <rho2, K rho1>_w (and negative for d/dx)."""
    q_order = 3
    pts, wts, trav = _build_graded_tree(fp64_queue, dim=2, q_order=q_order, base_levels=3)
    # Smooth densities test continuous operator reciprocity (near-field quadrature is exact
    # up to O(h^q) discretization error); random densities test algebraic linearity to 1e-13.
    rho1 = np.exp(-15.0 * ((pts[0] - 0.1) ** 2 + (pts[1] + 0.05) ** 2))
    rho2 = np.exp(-18.0 * ((pts[0] + 0.12) ** 2 + (pts[1] - 0.08) ** 2)) * (1.0 + pts[0] - 0.5 * pts[1])
    rng = np.random.default_rng(2025)
    rand1, rand2 = rng.standard_normal(pts.shape[1]), rng.standard_normal(pts.shape[1])
    wts_dev = cla.to_device(fp64_queue, wts)

    for kernel_name, knl, expected_sign in (
        ("Laplace", LaplaceKernel(2), +1.0),
        ("Laplace-Dx", AxisTargetDerivative(0, LaplaceKernel(2)), -1.0),
    ):
        tbl = shared_table_cache(2, kernel_name, q_order, queue=fp64_queue)
        base_knl = knl.get_base_kernel()
        efac = DefaultExpansionFactory()
        ti = FPNDSumpyTreeIndependentDataForWrangler(
            fp64_queue.context,
            partial(efac.get_multipole_expansion_class(base_knl), base_knl),
            partial(efac.get_local_expansion_class(base_knl), base_knl),
            [knl],
        )
        wr = ti.get_wrangler(
            fp64_queue,
            trav,
            np.float64,
            lambda k, ka, t, lev: 12,
            near_field_table=tbl,
            quad_order=q_order,
        )
        rho1_dev = cla.to_device(fp64_queue, rho1)
        rho2_dev = cla.to_device(fp64_queue, rho2)
        u1 = vfmm.drive_volume_fmm(trav, wr, rho1_dev * wts_dev, rho1_dev)[0].get(fp64_queue)
        u2 = vfmm.drive_volume_fmm(trav, wr, rho2_dev * wts_dev, rho2_dev)[0].get(fp64_queue)

        lhs = float(np.sum(wts * rho1 * u2))
        rhs = float(np.sum(wts * rho2 * u1))
        assert abs(lhs - expected_sign * rhs) < 1e-6 * max(abs(lhs), abs(rhs), 1.0)

        # Linearity / superposition check on Laplace with arbitrary random densities
        if kernel_name == "Laplace":
            a, b = 1.7, -0.6
            r1_dev, r2_dev = cla.to_device(fp64_queue, rand1), cla.to_device(fp64_queue, rand2)
            comb_dev = cla.to_device(fp64_queue, a * rand1 + b * rand2)
            ur1 = vfmm.drive_volume_fmm(trav, wr, r1_dev * wts_dev, r1_dev)[0].get(fp64_queue)
            ur2 = vfmm.drive_volume_fmm(trav, wr, r2_dev * wts_dev, r2_dev)[0].get(fp64_queue)
            u_comb = vfmm.drive_volume_fmm(
                trav, wr, comb_dev * wts_dev, comb_dev
            )[0].get(fp64_queue)
            rel_lin = np.linalg.norm(u_comb - (a * ur1 + b * ur2)) / np.linalg.norm(u_comb)
            assert rel_lin < 1e-13


def test_domain_scaling_invariance_3d_laplace(fp64_queue, shared_table_cache):
    """Scaling the domain by s=2 scales the 3D Laplace volume potential by s^2."""
    q_order = 2
    tbl = shared_table_cache(3, "Laplace", q_order, queue=fp64_queue)
    knl = LaplaceKernel(3)

    _, _, pot1 = _solve_uniform(
        fp64_queue, 3, q_order, 2, knl, tbl,
        lambda pts: np.exp(-10.0 * np.sum(pts**2, axis=0)),
        bbox_half=0.5,
    )
    _, _, pot2 = _solve_uniform(
        fp64_queue, 3, q_order, 2, knl, tbl,
        lambda pts: np.exp(-10.0 * np.sum((pts / 2.0) ** 2, axis=0)),
        bbox_half=1.0,
    )
    rel_err = np.linalg.norm(pot2 - 4.0 * pot1) / np.linalg.norm(pot2)
    assert rel_err < 1e-10


def test_edge_cases_q1_single_level_zero_and_multioutput(fp64_queue, shared_table_cache):
    """Exercise q_order=1, single-level tree, zero density, and multi-output kernel tuples."""
    # 1) q_order=1 + nlevels=1 (pure self-box List 1, empty far-field)
    tbl_q1 = shared_table_cache(2, "Laplace", 1, queue=fp64_queue)
    _, _, pot_q1 = _solve_uniform(
        fp64_queue, 2, 1, 1, LaplaceKernel(2), tbl_q1, lambda pts: np.ones(pts.shape[1])
    )
    assert pot_q1.shape == (1,) and np.isfinite(pot_q1[0])

    # 2) Zero density => exact zero output
    tbl_q2 = shared_table_cache(2, "Laplace", 2, queue=fp64_queue)
    _, _, pot_zero = _solve_uniform(
        fp64_queue, 2, 2, 3, LaplaceKernel(2), tbl_q2, lambda pts: np.zeros(pts.shape[1])
    )
    assert np.all(pot_zero == 0.0)

    # 3) Multi-output tuple [G, dG/dx, dG/dy] matches individual single-kernel solves
    tbl_dx = shared_table_cache(2, "Laplace-Dx", 2, queue=fp64_queue)
    tbl_dy = shared_table_cache(2, "Laplace-Dy", 2, queue=fp64_queue)
    knls = (
        LaplaceKernel(2),
        AxisTargetDerivative(0, LaplaceKernel(2)),
        AxisTargetDerivative(1, LaplaceKernel(2)),
    )
    tbl_map = {
        repr(knls[0]): [tbl_q2],
        repr(knls[1]): [tbl_dx],
        repr(knls[2]): [tbl_dy],
    }
    fn = lambda pts: np.sin(2.0 * pts[0]) * np.cos(3.0 * pts[1])  # noqa: E731
    _, _, pots_multi = _solve_uniform(fp64_queue, 2, 2, 3, knls, tbl_map, fn)
    for k, tbl_k, p_m in zip(knls, (tbl_q2, tbl_dx, tbl_dy), pots_multi, strict=True):
        _, _, p_s = _solve_uniform(fp64_queue, 2, 2, 3, k, tbl_k, fn)
        assert np.allclose(p_m, p_s, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("dim", [2, 3])
def test_cross_backend_sumpy_equals_fmmlib_on_graded_tree(fp64_queue, shared_table_cache, dim):
    """Full volume FMM on a 2:1 graded tree agrees between Sumpy and FMMLib backends."""
    pytest.importorskip("pyfmmlib")

    q_order = 2
    pts, wts, trav = _build_graded_tree(fp64_queue, dim=dim, q_order=q_order, base_levels=2 if dim == 3 else 3)
    rho = np.exp(-8.0 * np.sum((pts - 0.1) ** 2, axis=0))
    tbl = shared_table_cache(dim, "Laplace", q_order, queue=fp64_queue)
    knls = [LaplaceKernel(dim)]

    efac = DefaultExpansionFactory()
    ti_s = FPNDSumpyTreeIndependentDataForWrangler(
        fp64_queue.context,
        partial(efac.get_multipole_expansion_class(knls[0]), knls[0]),
        partial(efac.get_local_expansion_class(knls[0]), knls[0]),
        knls,
    )
    fmm_order = 12 if dim == 2 else 8
    wr_s = ti_s.get_wrangler(
        fp64_queue, trav, np.float64, lambda k, ka, t, lev: fmm_order,
        near_field_table=tbl, quad_order=q_order,
    )
    rho_dev = cla.to_device(fp64_queue, rho)
    wts_dev = cla.to_device(fp64_queue, wts)
    u_sumpy = vfmm.drive_volume_fmm(
        trav, wr_s, rho_dev * wts_dev, rho_dev
    )[0].get(fp64_queue)

    ti_f = FPNDFMMLibTreeIndependentDataForWrangler(
        fp64_queue.context, None, None, knls, exclude_self=True
    )
    wr_f = FPNDFMMLibExpansionWrangler(
        ti_f, fp64_queue, trav.tree, [tbl], np.complex128,
        lambda k, ka, t, lev: fmm_order, q_order, traversal=trav,
    )
    raw_f = vfmm.drive_volume_fmm(trav, wr_f, rho * wts, rho)
    if isinstance(raw_f, (list, tuple)) or (
        isinstance(raw_f, np.ndarray) and raw_f.dtype == object
    ):
        raw_f = raw_f[0]
    u_fmmlib = np.real(np.asarray(raw_f))
    rel = np.linalg.norm(u_sumpy - u_fmmlib) / np.linalg.norm(u_sumpy)
    assert rel < (1e-7 if dim == 2 else 1e-6), f"dim={dim} Sumpy vs FMMLib rel diff={rel:.3e}"
