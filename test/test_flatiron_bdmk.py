# SPDX-License-Identifier: MIT
"""Tests for the Flatiron ``BoxDMK`` (``libboxdmk``) backend and interop."""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
from arraycontext import flatten
from numpy.polynomial.legendre import leggauss
from scipy.special import k0, k1

from pytential import bind, sym
from pytential.array_context import PyOpenCLArrayContext
from sumpy.kernel import LaplaceKernel, YukawaKernel

from volumential import V, VolumePotentialSource
from volumential.dmk import (
    BDMK_KERNEL_IDS,
    BDMK_SUMPY_SCALES,
    BDMKResult,
    BDMKTreeLayout,
    FlatironBoxDMKSolver,
    LaplaceDMKKernel,
    YukawaDMKKernel,
    boxtree_to_bdmk_tree,
    load_boxdmk_library,
    make_box_dmk_solver,
    make_flatiron_bdmk_solver,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.table import DuffyBuildConfig


def _build_boxtree(
    queue,
    *,
    dim: int,
    q: int,
    level: int,
    adaptive: bool = False,
    a: float = 0.5,
    b: float = 2.5,
):
    """Build a uniform or 2:1-graded adaptive boxtree on ``[a, b]^dim``."""
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q, level, a=a, b=b, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        center = np.full(dim, 0.5 * (a + b), dtype=np.float64)
        r = np.linalg.norm(ctrs - center[None, :], axis=1)
        mesh.update_mesh(
            -r, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
        )
    q_pts, q_w, tree, trav = build_geometry_info(
        queue.context, queue, dim, q, mesh, a=a, b=b
    )
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)
    return pts_np, w_np, tree, trav


def _gaussian_solution_derivatives(
    dim: int,
    x_shifted: np.ndarray,
    *,
    alpha: float,
    lam: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return exact ``(f, u, grad, hess)`` for ``u = exp(-alpha |x|^2)``.

    Satisfies ``(-Delta + lam^2) u = f`` with Hessian ordering matching
    Flatiron ``BoxDMK``: ``(xx, xy, yy)`` in 2D and
    ``(xx, yy, zz, xy, xz, yz)`` in 3D.
    """
    r2 = np.sum(x_shifted * x_shifted, axis=0)
    u = np.exp(-alpha * r2)
    f = (2.0 * dim * alpha - 4.0 * (alpha**2) * r2 + lam * lam) * u
    grad = -2.0 * alpha * x_shifted * u[None, :]

    if dim == 2:
        x, y = x_shifted[0], x_shifted[1]
        hxx = (4.0 * alpha * alpha * x * x - 2.0 * alpha) * u
        hxy = (4.0 * alpha * alpha * x * y) * u
        hyy = (4.0 * alpha * alpha * y * y - 2.0 * alpha) * u
        hess = np.stack([hxx, hxy, hyy], axis=0)
    else:
        x, y, z = x_shifted[0], x_shifted[1], x_shifted[2]
        a2 = 4.0 * alpha * alpha
        hxx = (a2 * x * x - 2.0 * alpha) * u
        hyy = (a2 * y * y - 2.0 * alpha) * u
        hzz = (a2 * z * z - 2.0 * alpha) * u
        hxy = (a2 * x * y) * u
        hxz = (a2 * x * z) * u
        hyz = (a2 * y * z) * u
        hess = np.stack([hxx, hyy, hzz, hxy, hxz, hyz], axis=0)
    return f, u, grad, hess


def _reconstruct_bdmk_leaf_nodes(
    ndim: int,
    norder: int,
    nboxes: int,
    itree: np.ndarray,
    iptr: np.ndarray,
    centers: np.ndarray,
    boxsize: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct F-order Gauss-Legendre leaf nodes & weights from BDMK tree."""
    xi, wi = leggauss(norder)
    mesh = np.meshgrid(*([xi] * ndim), indexing="ij")
    xi_f = np.stack([m.ravel(order="F") for m in mesh], axis=0)  # (ndim, npbox)
    w_mesh = np.meshgrid(*([wi] * ndim), indexing="ij")
    w_ref_f = np.ones(norder**ndim, dtype=np.float64)
    for wm in w_mesh:
        w_ref_f *= wm.ravel(order="F")

    ilevel = itree[iptr[1] - 1 : iptr[2] - 1]
    nchild = itree[iptr[3] - 1 : iptr[4] - 1]
    leaves = np.flatnonzero(nchild == 0)

    n_leaves = int(leaves.size)
    npbox = norder**ndim
    pts_all = np.empty((ndim, npbox, n_leaves), dtype=np.float64)
    w_all = np.empty((npbox, n_leaves), dtype=np.float64)
    for li, b in enumerate(leaves.tolist()):
        bs = float(boxsize[int(ilevel[b])])
        pts_all[:, :, li] = centers[:, b : b + 1] + 0.5 * bs * xi_f
        w_all[:, li] = ((0.5 * bs) ** ndim) * w_ref_f
    return leaves, pts_all, w_all


def _make_analytical_bdmk_mock(
    alphas: tuple[float, ...],
    *,
    verify_far_quadrature: bool = True,
):
    """Build a faithful unnormalized ``boxdmk_bdmk`` mock for Gaussian RHSs.

    Reconstructs leaf Gauss-Legendre nodes purely from Fortran ``itree``,
    ``iptr``, ``centers``, ``boxsize``, and ``norder``; verifies ``fvals``
    agrees with the Gaussian source density; and writes raw (unnormalized)
    ``BoxDMK`` potential, gradient, and Hessian outputs.
    """

    def _mock_bdmk(
        *,
        nd,
        ndim,
        eps,
        ikernel,
        beta,
        ipoly,
        norder,
        npbox,
        nboxes,
        nlevels,
        ltree,
        itree,
        iptr,
        centers,
        boxsize,
        fvals,
        ifpgh,
        pot,
        grad,
        hess,
        ntarg,
        targs,
        ifpghtarg,
        pote,
        grade,
        hesse,
        tottimeinfo,
    ):
        _ = eps, ipoly, nlevels
        assert ltree == len(itree)
        assert iptr[7] == ltree + 1
        assert fvals.flags.f_contiguous
        assert centers.flags.f_contiguous
        assert pot.flags.f_contiguous
        assert nd == len(alphas)

        knl_name = {0: "yukawa", 1: "laplace", 2: "sqrt_laplace"}[ikernel]
        lam = float(beta) if ikernel == 0 else 0.0
        inv_scale = 1.0 / BDMK_SUMPY_SCALES[(knl_name, ndim)]

        leaves, pts_all, w_all = _reconstruct_bdmk_leaf_nodes(
            ndim, norder, nboxes, itree, iptr, centers, boxsize
        )
        pts_flat = pts_all.reshape(ndim, -1)
        w_flat = w_all.ravel()

        for rhs_i, alpha in enumerate(alphas):
            f_exp, u_exp, g_exp, h_exp = _gaussian_solution_derivatives(
                ndim, pts_flat, alpha=alpha, lam=lam
            )
            f_got = fvals[rhs_i, :, leaves].T.ravel()
            np.testing.assert_allclose(f_got, f_exp, rtol=1e-12, atol=1e-13)

            n_leaves = len(leaves)
            pot[rhs_i, :, leaves] = (
                inv_scale * u_exp.reshape(npbox, n_leaves)
            ).T
            if ifpgh >= 2:
                g_box = (inv_scale * g_exp).reshape(ndim, npbox, n_leaves)
                for li, b in enumerate(leaves.tolist()):
                    grad[rhs_i, :, :, b] = g_box[:, :, li]
            if ifpgh >= 3:
                nhess = ndim * (ndim + 1) // 2
                h_box = (inv_scale * h_exp).reshape(nhess, npbox, n_leaves)
                for li, b in enumerate(leaves.tolist()):
                    hess[rhs_i, :, :, b] = h_box[:, :, li]

            if ntarg > 0 and ifpghtarg >= 1:
                t_pts = targs[:, :ntarg]
                _, ut, gt, ht = _gaussian_solution_derivatives(
                    ndim, t_pts, alpha=alpha, lam=lam
                )
                pote[rhs_i, :ntarg] = inv_scale * ut
                if ifpghtarg >= 2:
                    grade[rhs_i, :, :ntarg] = inv_scale * gt
                if ifpghtarg >= 3:
                    hesse[rhs_i, :, :ntarg] = inv_scale * ht

                if verify_far_quadrature:
                    # Independent raw BoxDMK quadrature check at off-grid targets:
                    # dx[:, t, s] = x_t - y_s
                    dx = t_pts[:, :, None] - pts_flat[:, None, :]
                    r2 = np.sum(dx * dx, axis=0)
                    r = np.sqrt(r2)
                    if np.all(r > 0.3):
                        if ikernel == 1:
                            g_raw = np.log(r) if ndim == 2 else 1.0 / r
                            dg_over_r = (
                                1.0 / r2 if ndim == 2 else -1.0 / (r2 * r)
                            )
                        elif ndim == 2:
                            g_raw = k0(lam * r)
                            dg_over_r = -lam * k1(lam * r) / r
                        else:
                            exp_lr = np.exp(-lam * r)
                            g_raw = exp_lr / r
                            dg_over_r = -exp_lr * (1.0 + lam * r) / (r2 * r)
                        wf = w_flat * f_got
                        p_quad = g_raw @ wf
                        np.testing.assert_allclose(
                            pote[rhs_i, :ntarg], p_quad, rtol=1e-4, atol=1e-6
                        )
                        if ifpghtarg >= 2:
                            g_quad = np.einsum("ats,ts,s->at", dx, dg_over_r, wf)
                            np.testing.assert_allclose(
                                grade[rhs_i, :, :ntarg],
                                g_quad,
                                rtol=1e-4,
                                atol=1e-6,
                            )

        tottimeinfo[0] = 0.001

    return _mock_bdmk


# ---------------------------------------------------------------------------
# 1. Tree conversion invariants & exact F-order <-> C-order node parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "q_order", "nlevels", "adaptive"),
    [
        (2, 4, 3, False),
        (2, 4, 3, True),
        (3, 3, 2, False),
        (3, 3, 2, True),
    ],
)
def test_boxtree_to_bdmk_tree_structure_and_node_parity(
    fp64_queue, dim, q_order, nlevels, adaptive
):
    """Verify ``iptr``, ``laddr``, child signs, colleagues, and F-order parity."""
    _, _, tree, _ = _build_boxtree(
        fp64_queue,
        dim=dim,
        q=q_order,
        level=nlevels,
        adaptive=adaptive,
        a=0.5,
        b=2.5,
    )
    layout = boxtree_to_bdmk_tree(fp64_queue, tree, q_order=q_order)
    assert isinstance(layout, BDMKTreeLayout)

    mc = 1 << dim
    mnbors = 3**dim
    nboxes = layout.nboxes
    nlev = layout.nlevels
    iptr = layout.iptr
    itree = layout.itree

    # Exact 1-based iptr offsets matching tree_vol_coeffs.f
    assert int(iptr[0]) == 1
    assert int(iptr[1]) == 2 * (nlev + 1) + 1
    assert int(iptr[2]) == int(iptr[1]) + nboxes
    assert int(iptr[3]) == int(iptr[2]) + nboxes
    assert int(iptr[4]) == int(iptr[3]) + nboxes
    assert int(iptr[5]) == int(iptr[4]) + mc * nboxes
    assert int(iptr[6]) == int(iptr[5]) + nboxes
    assert int(iptr[7]) == int(iptr[6]) + mnbors * nboxes
    assert layout.ltree == int(iptr[7]) - 1
    assert len(itree) == layout.ltree

    laddr = itree[iptr[0] - 1 : iptr[1] - 1].reshape((2, nlev + 1), order="F")
    ilevel = itree[iptr[1] - 1 : iptr[2] - 1]
    iparent = itree[iptr[2] - 1 : iptr[3] - 1]
    nchild = itree[iptr[3] - 1 : iptr[4] - 1]
    ichild = itree[iptr[4] - 1 : iptr[5] - 1].reshape((mc, nboxes), order="F")
    ncoll = itree[iptr[5] - 1 : iptr[6] - 1]
    coll = itree[iptr[6] - 1 : iptr[7] - 1].reshape((mnbors, nboxes), order="F")

    # Root box is 1-based box 1 centered at origin
    np.testing.assert_allclose(layout.centers[:, 0], 0.0, atol=1e-15)
    assert int(iparent[0]) == -1
    assert int(ilevel[0]) == 0
    assert layout.boxsize[0] == pytest.approx(2.0)

    # Level ranges in laddr are contiguous, 1-based, and partition 1..nboxes
    visited: list[int] = []
    for lev in range(nlev + 1):
        lo, hi = int(laddr[0, lev]), int(laddr[1, lev])
        for b1 in range(lo, hi + 1):
            assert int(ilevel[b1 - 1]) == lev
            visited.append(b1)
    assert visited == list(range(1, nboxes + 1))

    # Parent/child links and get_child_box_sign octant slot convention
    for b in range(nboxes):
        nc = int(nchild[b])
        children_b = [int(ichild[s, b]) for s in range(mc) if int(ichild[s, b]) > 0]
        assert len(children_b) == nc
        for slot in range(mc):
            c1 = int(ichild[slot, b])
            if c1 == -1:
                continue
            c = c1 - 1
            assert int(iparent[c]) == b + 1
            assert int(ilevel[c]) == int(ilevel[b]) + 1
            diff = layout.centers[:, c] - layout.centers[:, b]
            expected_slot = sum((1 << d) for d in range(dim) if diff[d] > 0.0)
            assert slot == expected_slot

    # Colleague completeness and symmetry at every level
    for lev in range(nlev + 1):
        bs = float(layout.boxsize[lev])
        lo, hi = int(laddr[0, lev]) - 1, int(laddr[1, lev])
        for b in range(lo, hi):
            got_colls = {int(coll[k, b]) for k in range(int(ncoll[b]))}
            assert (b + 1) in got_colls
            expected_colls = {
                c + 1
                for c in range(lo, hi)
                if float(np.max(np.abs(layout.centers[:, b] - layout.centers[:, c])))
                <= 1.5 * bs
            }
            assert got_colls == expected_colls
            for c1 in got_colls:
                c = c1 - 1
                c_colls = {int(coll[k, c]) for k in range(int(ncoll[c]))}
                assert (b + 1) in c_colls

    # Exact (< 1e-15) F-order <-> C-order leaf Gauss-Legendre coordinate parity
    leaves, pts_f_shifted, _ = _reconstruct_bdmk_leaf_nodes(
        dim, q_order, nboxes, itree, iptr, layout.centers, layout.boxsize
    )
    np.testing.assert_array_equal(leaves, layout.leaf_bdmk_boxes)
    tree_sources = np.stack(
        [tree.sources[d].get(fp64_queue) for d in range(dim)], axis=0
    )
    for li in range(len(leaves)):
        phys_from_bdmk = pts_f_shifted[:, :, li] + layout.root_center[:, None]
        phys_from_tree = tree_sources[:, layout.leaf_f_gather_idx[li]]
        assert float(np.max(np.abs(phys_from_bdmk - phys_from_tree))) < 1e-15


# ---------------------------------------------------------------------------
# 2. FlatironBoxDMKSolver: normalization, multi-RHS, grad/hess, off-grid targets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "kernel_name", "lam"),
    [
        (2, "laplace", None),
        (3, "laplace", None),
        (2, "yukawa", 1.8),
        (3, "yukawa", 1.5),
    ],
)
def test_flatiron_bdmk_solver_normalization_multirhs_and_targets(
    fp64_queue, dim, kernel_name, lam
):
    """Verify Sumpy normalization, multi-RHS ``nd=2``, ``ifpgh=1..3``, targets."""
    assert BDMK_KERNEL_IDS[kernel_name] == (0 if kernel_name == "yukawa" else 1)

    q = 4
    level = 4 if dim == 2 else 3
    pts_np, _, tree, trav = _build_boxtree(
        fp64_queue, dim=dim, q=q, level=level, adaptive=False, a=0.5, b=2.5
    )
    root_center = np.full(dim, 1.5, dtype=np.float64)
    pts_shifted = pts_np - root_center[:, None]

    alpha_1 = 12.0 if dim == 2 else 8.0
    alpha_2 = 9.0 if dim == 2 else 6.0
    lam_val = 0.0 if lam is None else lam
    f1, u1, g1, h1 = _gaussian_solution_derivatives(
        dim, pts_shifted, alpha=alpha_1, lam=lam_val
    )
    f2, u2, g2, h2 = _gaussian_solution_derivatives(
        dim, pts_shifted, alpha=alpha_2, lam=lam_val
    )

    knl = (
        LaplaceDMKKernel(dim)
        if kernel_name == "laplace"
        else YukawaDMKKernel(dim, lam=lam_val)
    )

    # 1. Single-RHS ifpgh=1 returns potential array directly and matches Box-DMK
    solver_1 = make_flatiron_bdmk_solver(
        fp64_queue,
        tree,
        knl,
        q_order=q,
        eps=1e-9,
        backend=_make_analytical_bdmk_mock((alpha_1,)),
    )
    assert isinstance(solver_1, FlatironBoxDMKSolver)
    assert solver_1.backend_scale == pytest.approx(
        BDMK_SUMPY_SCALES[(kernel_name, dim)], rel=1e-15
    )

    pot_1 = solver_1.evaluate(f1, return_device=False)
    np.testing.assert_allclose(pot_1, u1, rtol=1e-13, atol=1e-14)

    # Cross-check against Volumential's native table-free Box-DMK solver
    native_bdmk = make_box_dmk_solver(
        fp64_queue, tree, knl, trav=trav, eps=1e-7, q_order=q
    )
    u_native = native_bdmk.evaluate(f1, return_device=False)
    rel_diff = np.linalg.norm(pot_1 - u_native) / np.linalg.norm(u_native)
    assert rel_diff < (2e-3 if dim == 2 else 5e-2)

    # 2. Multi-RHS (nd=2) + ifpgh=3 + off-grid exterior targets (ifpghtarg=2)
    t_offsets = list(itertools.product((-0.85, 0.85), repeat=dim))[:4]
    targs_phys = root_center[:, None] + np.array(t_offsets, dtype=np.float64).T
    targs_shifted = targs_phys - root_center[:, None]
    _, ut1, gt1, _ = _gaussian_solution_derivatives(
        dim, targs_shifted, alpha=alpha_1, lam=lam_val
    )
    _, ut2, gt2, _ = _gaussian_solution_derivatives(
        dim, targs_shifted, alpha=alpha_2, lam=lam_val
    )

    solver_2 = make_flatiron_bdmk_solver(
        fp64_queue,
        tree,
        knl,
        q_order=q,
        eps=1e-9,
        backend=_make_analytical_bdmk_mock((alpha_1, alpha_2)),
    )
    f_multi = np.stack([f1, f2], axis=0)
    res = solver_2.evaluate(
        f_multi,
        ifpgh=3,
        targets=targs_phys,
        ifpghtarg=2,
        return_device=False,
    )
    assert isinstance(res, BDMKResult)
    assert res.pot.shape == (2, pts_np.shape[1])
    assert res.grad is not None and res.grad.shape == (2, dim, pts_np.shape[1])
    nhess = dim * (dim + 1) // 2
    assert res.hess is not None and res.hess.shape == (2, nhess, pts_np.shape[1])
    assert res.pote is not None and res.pote.shape == (2, targs_phys.shape[1])
    assert res.grade is not None and res.grade.shape == (
        2,
        dim,
        targs_phys.shape[1],
    )
    assert res.hesse is None
    assert res.timeinfo is not None and res.timeinfo[0] > 0.0

    np.testing.assert_allclose(res.pot, np.stack([u1, u2], axis=0), rtol=1e-13)
    np.testing.assert_allclose(res.grad, np.stack([g1, g2], axis=0), rtol=1e-13)
    np.testing.assert_allclose(res.hess, np.stack([h1, h2], axis=0), rtol=1e-13)
    np.testing.assert_allclose(res.pote, np.stack([ut1, ut2], axis=0), rtol=1e-13)
    np.testing.assert_allclose(res.grade, np.stack([gt1, gt2], axis=0), rtol=1e-13)


def test_load_boxdmk_library_missing_raises_helpful_import_error(monkeypatch):
    """Missing ``libboxdmk`` raises ``ImportError`` with BoxDMK instructions."""
    monkeypatch.setenv("BOXDMK_LIB", "/nonexistent/path/to/libboxdmk_missing.so")
    monkeypatch.delenv("BDMK_LIB", raising=False)
    with pytest.raises(ImportError, match="flatironinstitute/BoxDMK"):
        load_boxdmk_library()

    with pytest.raises(ImportError, match="BOXDMK_LIB"):
        load_boxdmk_library("/nonexistent/libboxdmk_explicit.so")


# ---------------------------------------------------------------------------
# 3. End-to-end pytential interop via VolumePotentialSource
# ---------------------------------------------------------------------------


def test_volume_potential_source_flatiron_bdmk_and_pdmk_interop(
    fp64_queue, tmp_path
):
    """Test ``flatiron_bdmk``/``bdmk`` (pot + grad + Yukawa) & ``flatiron_pdmk``."""
    actx = PyOpenCLArrayContext(fp64_queue)
    alpha = 40.0
    bbox = ((-0.5, 0.5), (-0.5, 0.5))

    # 1. backend="flatiron_bdmk" for Laplace potential AND sym.grad
    vol_bdmk = VolumePotentialSource.from_box(
        actx,
        q_order=5,
        nlevels=4,
        bbox=bbox,
        backend="flatiron_bdmk",
        dmk_eps=1e-9,
        extra_kwargs={
            "backend": _make_analytical_bdmk_mock(
                (alpha,), verify_far_quadrature=False
            )
        },
    )
    nodes = vol_bdmk.density_discr.nodes()
    x_np = actx.to_numpy(flatten(nodes[0], actx))
    y_np = actx.to_numpy(flatten(nodes[1], actx))
    pts = np.stack([x_np, y_np], axis=0)
    f_np, u_ex, g_ex, _ = _gaussian_solution_derivatives(2, pts, alpha=alpha)

    shape = nodes[0][0].shape
    f_dof = type(nodes[0])(actx, (actx.from_numpy(f_np.reshape(shape)),))

    knl_lap = LaplaceKernel(2)
    u_dof = bind(vol_bdmk, V(knl_lap, sym.var("f")))(actx, f=f_dof)
    u_got = actx.to_numpy(flatten(u_dof, actx))
    np.testing.assert_allclose(u_got, u_ex, rtol=1e-12, atol=1e-13)

    # First-order target gradient via sym.grad(2, V(...)) -> ifpgh=2
    grad_dof = bind(vol_bdmk, sym.grad(2, V(knl_lap, sym.var("f"))))(actx, f=f_dof)
    gx_got = actx.to_numpy(flatten(grad_dof[0], actx))
    gy_got = actx.to_numpy(flatten(grad_dof[1], actx))
    np.testing.assert_allclose(gx_got, g_ex[0], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(gy_got, g_ex[1], rtol=1e-12, atol=1e-13)

    # 2. Alias backend="bdmk" with YukawaKernel(2)
    lam_val = 2.2
    f_yuk, u_yuk, _, _ = _gaussian_solution_derivatives(
        2, pts, alpha=alpha, lam=lam_val
    )
    f_yuk_dof = type(nodes[0])(actx, (actx.from_numpy(f_yuk.reshape(shape)),))
    vol_bdmk_alias = vol_bdmk.copy(backend="bdmk")
    knl_yuk = YukawaKernel(2)
    u_yuk_dof = bind(
        vol_bdmk_alias,
        V(knl_yuk, sym.var("f"), lam=sym.var("lam")),
    )(actx, f=f_yuk_dof, lam=lam_val)
    u_yuk_got = actx.to_numpy(flatten(u_yuk_dof, actx))
    np.testing.assert_allclose(u_yuk_got, u_yuk, rtol=1e-12, atol=1e-13)

    # 3. backend="flatiron_pdmk" (alias of "pydmk") with strict unit-box official
    # 10-arg mock and persistent tree reuse
    tree_counts = {"create": 0, "update": 0, "eval": 0, "destroy": 0}
    trees: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _lap2_raw(r_2d: np.ndarray, chg: np.ndarray) -> np.ndarray:
        dx = r_2d[:, :, None] - r_2d[:, None, :]
        r = np.sqrt(np.sum(dx * dx, axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            mat = np.log(r)
        np.fill_diagonal(mat, 0.0)
        return mat @ chg

    def _official_pdmk(
        comm, params, n_src, r_src, charge, normal, n_trg, r_trg, pot_src, pot_trg
    ):
        _ = comm, normal, n_trg, r_trg, pot_trg
        r_2d = r_src.reshape(n_src, params.n_dim).T
        assert np.all(r_2d >= 0.0) and np.all(r_2d < 1.0)
        pot_src[:] = _lap2_raw(r_2d, charge)
        return 0

    def _t_create(comm, params, n_src, r_src, charge, normal, n_trg, r_trg):
        _ = comm, normal, n_trg, r_trg
        r_2d = r_src.reshape(n_src, params.n_dim).T.copy()
        assert np.all(r_2d >= 0.0) and np.all(r_2d < 1.0)
        tree_counts["create"] += 1
        tid = tree_counts["create"]
        trees[tid] = (r_2d, np.array(charge, dtype=np.float64, copy=True))
        return tid

    def _t_update(tid, charge, normal):
        _ = normal
        tree_counts["update"] += 1
        r_2d, _ = trees[tid]
        trees[tid] = (r_2d, np.array(charge, dtype=np.float64, copy=True))
        return 0

    def _t_eval(tid, pot_src, pot_trg):
        _ = pot_trg
        tree_counts["eval"] += 1
        r_2d, chg = trees[tid]
        pot_src[:] = _lap2_raw(r_2d, chg)
        return 0

    def _t_destroy(tid):
        tree_counts["destroy"] += 1
        trees.pop(tid, None)

    tree_api = SimpleNamespace(
        pdmk_tree_create=_t_create,
        pdmk_tree_update_charges=_t_update,
        pdmk_tree_eval=_t_eval,
        pdmk_tree_destroy=_t_destroy,
    )

    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=12,
        radial_quad_order=25,
    )
    vol_pdmk = VolumePotentialSource.from_box(
        actx,
        q_order=5,
        nlevels=4,
        bbox=bbox,
        backend="flatiron_pdmk",
        dmk_eps=1e-9,
        table_cache_path=tmp_path / "nft_flatiron_pdmk_interop.sqlite",
        build_config=cfg,
        extra_kwargs={
            "backend": _official_pdmk,
            "tree_api": tree_api,
            "reuse_tree": True,
        },
    )
    bound_pdmk = bind(vol_pdmk, V(knl_lap, sym.var("f")))
    u_pdmk_1 = actx.to_numpy(flatten(bound_pdmk(actx, f=f_dof), actx))
    u_pdmk_2 = actx.to_numpy(flatten(bound_pdmk(actx, f=2.0 * f_dof), actx))

    rel_err = np.linalg.norm(u_pdmk_1 - u_ex) / np.linalg.norm(u_ex)
    assert rel_err < 2e-3, f"flatiron_pdmk Laplace rel_err={rel_err:.3e}"
    np.testing.assert_allclose(u_pdmk_2, 2.0 * u_pdmk_1, rtol=1e-12, atol=1e-13)
    assert tree_counts["create"] == 1
    assert tree_counts["update"] == 2
    assert tree_counts["eval"] == 2
    assert math.isfinite(float(np.max(np.abs(u_pdmk_1))))
