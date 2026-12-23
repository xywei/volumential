# SPDX-License-Identifier: MIT
"""Tests for the Flatiron ``fmm2dpy`` / ``fmm3dpy`` volume-FMM bridge and ``finufft`` hook."""

from __future__ import annotations

import sys
from functools import partial
from types import SimpleNamespace

import numpy as np
import pyopencl.array as cla
import pytest
from scipy.special import hankel1
from sumpy.expansion import DefaultExpansionFactory
import sumpy.kernel as sk

from volumential.kernels.free_space import _fixed
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.table import DuffyBuildConfig
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    FlatironFMMVolumeSolver,
    make_bhfmm2d_scalar_adapter,
    make_finufft_smooth_backend,
    make_flatiron_fmm_solver,
    stokes_near_field_tables,
)


try:
    import fmm2dpy as _fmm2dpy
    _HAS_FMM2DPY = True
    _HAS_FMM2DPY_BHFMM2D = hasattr(_fmm2dpy, "bhfmm2d")
except ImportError:
    _fmm2dpy = None  # type: ignore[assignment]
    _HAS_FMM2DPY = False
    _HAS_FMM2DPY_BHFMM2D = False

try:
    import fmm3dpy as _fmm3dpy
    _HAS_FMM3DPY = True
except ImportError:
    _fmm3dpy = None  # type: ignore[assignment]
    _HAS_FMM3DPY = False


# ---------------------------------------------------------------------------
# Exact direct-sum mock backends mimicking Flatiron fmm2dpy / fmm3dpy APIs
# ---------------------------------------------------------------------------


def _mock_lfmm2d(*, eps, sources, charges, pg=1):
    """Exact direct sum mimicking ``fmm2dpy.lfmm2d`` (returns ``sum_{j!=i} q_j log r``)."""
    _ = eps, pg
    dx = sources[0, :, None] - sources[0, None, :]
    dy = sources[1, :, None] - sources[1, None, :]
    r = np.hypot(dx, dy)
    with np.errstate(divide="ignore"):
        mat = np.log(r)
    np.fill_diagonal(mat, 0.0)
    return SimpleNamespace(pot=mat @ charges)


def _mock_lfmm3d_raw(*, eps, sources, charges, pg=1):
    """Exact direct sum mimicking ``fmm3dpy.lfmm3d`` v1.x (returns ``sum_{j!=i} q_j / r``)."""
    _ = eps, pg
    d = sources[:, :, None] - sources[:, None, :]
    r = np.sqrt(np.sum(d * d, axis=0))
    with np.errstate(divide="ignore"):
        mat = 1.0 / r
    np.fill_diagonal(mat, 0.0)
    return SimpleNamespace(pot=mat @ charges)


def _mock_lfmm3d_v2(*, eps, sources, charges, pg=1):
    """Exact direct sum mimicking ``fmm3dpy.lfmm3d`` v2.1+ (includes ``1/(4*pi)``)."""
    out = _mock_lfmm3d_raw(eps=eps, sources=sources, charges=charges, pg=pg)
    return SimpleNamespace(pot=out.pot / (4.0 * np.pi))


def _mock_hfmm2d(*, eps, zk, sources, charges, pg=1):
    """Exact direct sum mimicking ``fmm2dpy.hfmm2d`` (returns ``sum_{j!=i} q_j H_0^(1)(k r)``)."""
    _ = eps, pg
    dx = sources[0, :, None] - sources[0, None, :]
    dy = sources[1, :, None] - sources[1, None, :]
    r = np.hypot(dx, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        mat = hankel1(0, zk * r)
    np.fill_diagonal(mat, 0.0)
    return SimpleNamespace(pot=mat @ charges)


def _mock_hfmm3d(*, eps, zk, sources, charges, pg=1):
    """Exact direct sum mimicking ``fmm3dpy.hfmm3d`` (returns ``sum_{j!=i} q_j exp(i k r)/r``)."""
    _ = eps, pg
    d = sources[:, :, None] - sources[:, None, :]
    r = np.sqrt(np.sum(d * d, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        mat = np.exp(1j * zk * r) / r
    np.fill_diagonal(mat, 0.0)
    return SimpleNamespace(pot=mat @ charges)


def _mock_bfmm2d(*, eps, sources, charges, pg=1):
    """Exact direct sum for a scalar 2D biharmonic backend (returns ``sum_{j!=i} q_j r^2 log r``)."""
    _ = eps, pg
    dx = sources[0, :, None] - sources[0, None, :]
    dy = sources[1, :, None] - sources[1, None, :]
    r2 = dx * dx + dy * dy
    r = np.sqrt(r2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mat = r2 * np.log(r)
    np.fill_diagonal(mat, 0.0)
    return SimpleNamespace(pot=mat @ charges)


def _mock_bhfmm2d(
    *,
    eps,
    sources,
    charges=None,
    dipoles=None,
    targets=None,
    pg=0,
    pgt=0,
    nd=1,
):
    """Exact direct sum matching upstream ``fmm2dpy.bhfmm2d`` API and kernel.

    Upstream ``fmm2dpy.bhfmm2d`` (``flatironinstitute/fmm2d`` ``src/biharmonic/bhkernels2d.f``)
    evaluates:

        u(z_i) = sum_{j != i} [2 * c1_j * log|z_i - z_j| + c2_j * (z_i - z_j) / conj(z_i - z_j)]

    with complex ``charges`` of shape ``(2, N)`` when ``nd == 1`` or ``(nd, 2, N)``
    when ``nd > 1``, returning an object with ``pot`` and ``ier``.
    """
    _ = eps, dipoles, targets, pgt
    assert sources.shape[0] == 2
    ns = sources.shape[1]
    assert pg == 1
    assert charges is not None
    charges_arr = np.asarray(charges, dtype=np.complex128)
    if nd == 1:
        assert charges_arr.shape == (2, ns)
        c_nd = charges_arr.reshape(1, 2, ns)
    else:
        assert charges_arr.shape == (nd, 2, ns)
        c_nd = charges_arr

    z = sources[0] + 1j * sources[1]
    zdis = z[:, None] - z[None, :]
    r = np.abs(zdis)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_r = np.log(r)
        ratio_z = zdis / np.conj(zdis)
    np.fill_diagonal(log_r, 0.0)
    np.fill_diagonal(ratio_z, 0.0)

    pot = np.empty((nd, ns), dtype=np.complex128)
    for d in range(nd):
        pot[d] = 2.0 * (log_r @ c_nd[d, 0]) + (ratio_z @ c_nd[d, 1])
    if nd == 1:
        pot = pot.reshape(ns)
    return SimpleNamespace(pot=pot, grad=None, pottarg=None, gradtarg=None, ier=0)


def _mock_bhfmm2d_nd1_only(*, eps, sources, charges=None, pg=1):
    """Exact direct sum matching upstream ``fmm2dpy.bhfmm2d`` for ``(2, N)`` ``nd=1`` calls only."""
    return _mock_bhfmm2d(eps=eps, sources=sources, charges=charges, pg=pg, nd=1)


def _mock_stfmm2d(*, eps, sources, stoklet, ifppreg=1):
    """Exact direct sum mimicking ``fmm2dpy.stfmm2d`` (unnormalized ``(-I log r + r r^T / r^2)``)."""
    _ = eps, ifppreg
    dx = sources[0, :, None] - sources[0, None, :]
    dy = sources[1, :, None] - sources[1, None, :]
    r2 = dx * dx + dy * dy
    r = np.sqrt(r2)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_r = np.log(r)
        g00 = -log_r + (dx * dx) / r2
        g01 = (dx * dy) / r2
        g11 = -log_r + (dy * dy) / r2
    for g in (g00, g01, g11):
        np.fill_diagonal(g, 0.0)
    u0 = g00 @ stoklet[0] + g01 @ stoklet[1]
    u1 = g01 @ stoklet[0] + g11 @ stoklet[1]
    return SimpleNamespace(pot=np.vstack([u0, u1]))


def _mock_stfmm3d(*, eps, sources, stoklet, ifppreg=1):
    """Exact direct sum mimicking ``fmm3dpy.stfmm3d`` (unnormalized ``(I/r + r r^T / r^3)``)."""
    _ = eps, ifppreg
    d = sources[:, :, None] - sources[:, None, :]
    r2 = np.sum(d * d, axis=0)
    r = np.sqrt(r2)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_r = 1.0 / r
        inv_r3 = inv_r / r2
        u = np.zeros_like(stoklet)
        for i in range(3):
            for j in range(3):
                gij = d[i] * d[j] * inv_r3
                if i == j:
                    gij = gij + inv_r
                np.fill_diagonal(gij, 0.0)
                u[i] += gij @ stoklet[j]
    return SimpleNamespace(pot=u)


# ---------------------------------------------------------------------------
# Helpers: meshes, tables, Sumpy reference FMM, and manufactured Gaussians
# ---------------------------------------------------------------------------


def _build_mesh(queue, *, dim: int, q: int, level: int, adaptive: bool = False):
    a, b = -1.0, 1.0
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q, level, a=a, b=b, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        r = np.linalg.norm(ctrs, axis=1)
        mesh.update_mesh(-r, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0)
    q_pts, q_w, tree, trav = build_geometry_info(
        queue.context, queue, dim, q, mesh, a=a, b=b
    )
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)
    return pts_np, w_np, tree, trav


def _exact_list1_plus_direct_far(
    queue,
    tree,
    trav,
    knl,
    tbl,
    q: int,
    f_np: np.ndarray,
    w_np: np.ndarray,
    eval_green_fn,
    *,
    kernel_extra_kwargs: dict | None = None,
    list1_extra_kwargs: dict | None = None,
):
    """Reference potential = uncompressed Volumential List 1 + exact far-field point sum."""
    factory = DefaultExpansionFactory()
    base = knl.get_base_kernel()
    mp_cls = factory.get_multipole_expansion_class(base)
    loc_cls = factory.get_local_expansion_class(base)
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        queue.context,
        partial(mp_cls, base),
        partial(loc_cls, base),
        [knl],
        exclude_self=True,
    )
    dtype = np.complex128 if knl.is_complex_valued else np.float64
    wrangler = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        dtype,
        lambda *a: 6,
        tbl,
        q,
        kernel_extra_kwargs=kernel_extra_kwargs or {},
        list1_extra_kwargs=list1_extra_kwargs or {},
        list4_upsampling=1,
        pde_conforming=False,
    )
    f_dev = cla.to_device(queue, f_np.astype(dtype))
    sw_dev = cla.to_device(queue, (f_np * w_np).astype(dtype))
    (u_list1_dev,) = drive_volume_fmm(trav, wrangler, sw_dev, f_dev, list1_only=True)
    u_list1 = u_list1_dev.get(queue)

    # Exact far-field point sum (all pairs outside List 1)
    dim = int(tree.dimensions)
    n_pts = int(tree.nsources)
    src_tree = np.stack([tree.sources[a].get(queue) for a in range(dim)], axis=0)
    u_ids = tree.user_source_ids.get(queue)
    s_ids = tree.sorted_target_ids.get(queue)
    fw_tree = (f_np * w_np)[u_ids].astype(dtype)

    tboxes = trav.target_boxes.get(queue)
    nstarts = trav.neighbor_source_boxes_starts.get(queue)
    nlists = trav.neighbor_source_boxes_lists.get(queue)
    b_tstarts = tree.box_target_starts.get(queue)
    b_tcounts = tree.box_target_counts_nonchild.get(queue)
    b_sstarts = tree.box_source_starts.get(queue)
    b_scounts = tree.box_source_counts_nonchild.get(queue)

    far_mask = np.ones((n_pts, n_pts), dtype=bool)
    for ti_idx, tb in enumerate(tboxes):
        ts, tc = int(b_tstarts[tb]), int(b_tcounts[tb])
        for sb in nlists[int(nstarts[ti_idx]) : int(nstarts[ti_idx + 1])]:
            ss, sc = int(b_sstarts[sb]), int(b_scounts[sb])
            far_mask[ts : ts + tc, ss : ss + sc] = False

    u_far_tree = np.zeros(n_pts, dtype=dtype)
    rows, cols = np.nonzero(far_mask)
    if rows.size:
        dx = src_tree[:, rows] - src_tree[:, cols]
        g_vals = eval_green_fn(dx)
        np.add.at(u_far_tree, rows, g_vals * fw_tree[cols])
    return u_list1 + u_far_tree[s_ids]


def _sumpy_scalar_fmm(
    queue,
    trav,
    knl,
    tbl,
    q: int,
    f_np: np.ndarray,
    w_np: np.ndarray,
    *,
    p_fmm: int = 12,
    kernel_extra_kwargs: dict | None = None,
    list1_extra_kwargs: dict | None = None,
):
    factory = DefaultExpansionFactory()
    base = knl.get_base_kernel()
    mp_cls = factory.get_multipole_expansion_class(base)
    loc_cls = factory.get_local_expansion_class(base)
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        queue.context,
        partial(mp_cls, base),
        partial(loc_cls, base),
        [knl],
        exclude_self=True,
    )
    dtype = np.complex128 if knl.is_complex_valued else np.float64
    wrangler = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        dtype,
        lambda *a: p_fmm,
        tbl,
        q,
        kernel_extra_kwargs=kernel_extra_kwargs or {},
        list1_extra_kwargs=list1_extra_kwargs or {},
        list4_upsampling=1,
        pde_conforming=False,
    )
    f_dev = cla.to_device(queue, f_np.astype(dtype))
    sw_dev = cla.to_device(queue, (f_np * w_np).astype(dtype))
    (res_dev,) = drive_volume_fmm(trav, wrangler, sw_dev, f_dev)
    return res_dev.get(queue)


def _exact_gaussian_laplace(dim: int, pts: np.ndarray, alpha: float = 12.0):
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-alpha * r2)
    f = (2.0 * dim * alpha - 4.0 * (alpha**2) * r2) * u
    return f, u


def _exact_gaussian_helmholtz(dim: int, pts: np.ndarray, k: float, alpha: float = 12.0):
    f_lap, u = _exact_gaussian_laplace(dim, pts, alpha=alpha)
    return f_lap - (k * k) * u, u


def _exact_gaussian_biharmonic_2d(pts: np.ndarray, alpha: float = 14.0):
    # BiharmonicKernel(2) = r^2 log(r) / (8*pi) solves Delta^2 u = f!
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-alpha * r2)
    # Delta u = (4*a^2*r^2 - 4*a) u
    # Delta^2 u = (16*a^4*r^4 - 64*a^3*r^2 + 32*a^2) u
    f = (16.0 * (alpha**4) * (r2**2) - 64.0 * (alpha**3) * r2 + 32.0 * (alpha**2)) * u
    return f, u


# ---------------------------------------------------------------------------
# Accuracy & Sumpy-parity tests across all 7 Flatiron kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True])
def test_flatiron_2d_laplace_uniform_and_adaptive(fp64_queue, tmp_path, adaptive):
    q, level = 4, 4 if not adaptive else 3
    pts_np, w_np, tree, trav = _build_mesh(
        fp64_queue, dim=2, q=q, level=level, adaptive=adaptive
    )
    f_np, u_ex = _exact_gaussian_laplace(2, pts_np)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_fl_l2d_{int(adaptive)}.sqlite"),
        root_extent=2.0,
        queue=fp64_queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=16, radial_quad_order=35
    )
    tbl, _ = tm.get_table(2, "Laplace", q, queue=fp64_queue, build_config=cfg)

    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "laplace", tbl, backend=_mock_lfmm2d
    )
    assert solver.backend_scale == pytest.approx(-1.0 / (2.0 * np.pi), rel=1e-14)

    u_flat = solver.evaluate(f_np)
    u_ref = _exact_list1_plus_direct_far(
        fp64_queue,
        tree,
        trav,
        sk.LaplaceKernel(2),
        tbl,
        q,
        f_np,
        w_np,
        lambda dx: (-0.5 / np.pi) * np.log(np.hypot(dx[0], dx[1])),
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    u_sumpy = _sumpy_scalar_fmm(
        fp64_queue,
        trav,
        sk.LaplaceKernel(2),
        tbl,
        q,
        f_np,
        w_np,
        p_fmm=14,
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )

    rel_ref = np.linalg.norm(u_flat - u_ref) / np.linalg.norm(u_ref)
    rel_sumpy = np.linalg.norm(u_flat - u_sumpy) / np.linalg.norm(u_sumpy)
    rel_exact = np.linalg.norm(u_flat - u_ex) / np.linalg.norm(u_ex)
    assert rel_ref < 1e-13, f"2D Laplace vs exact split ref err={rel_ref:.3e}"
    assert rel_sumpy < 1e-8, f"2D Laplace vs Sumpy FMM err={rel_sumpy:.3e}"
    assert rel_exact < 2e-3, f"2D Laplace vs exact err={rel_exact:.3e}"

    # Verify fused M_corr == M_vol - M_pt_quad and self diagonal zero invariants
    corr = solver._scalar_corr
    assert corr is not None
    np.testing.assert_allclose(
        corr.canonical_corr_matrices,
        corr.canonical_vol_matrices - corr.canonical_pt_quad_matrices,
        atol=1e-15,
    )
    for so in corr.self_orbit_indices:
        for lev_i in range(corr.canonical_pt_quad_matrices.shape[0]):
            np.testing.assert_array_equal(
                np.diag(corr.canonical_pt_quad_matrices[lev_i, so]), 0.0
            )


@pytest.mark.parametrize(
    ("mock_fn", "expected_scale"),
    [
        (_mock_lfmm3d_raw, 1.0 / (4.0 * np.pi)),
        (_mock_lfmm3d_v2, 1.0),
    ],
)
def test_flatiron_3d_laplace_auto_calibration(fp64_queue, tmp_path, mock_fn, expected_scale):
    q, level = 3, 3
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=3, q=q, level=level)
    f_np, u_ex = _exact_gaussian_laplace(3, pts_np, alpha=8.0)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_fl_l3d.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=8, radial_quad_order=15
    )
    tbl, _ = tm.get_table(3, "Laplace", q, queue=fp64_queue, build_config=cfg)

    solver = FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, sk.LaplaceKernel(3), tbl, backend=mock_fn
    )
    assert solver.backend_scale == pytest.approx(expected_scale, rel=1e-14)
    u_flat = solver.evaluate(f_np)
    u_ref = _exact_list1_plus_direct_far(
        fp64_queue,
        tree,
        trav,
        sk.LaplaceKernel(3),
        tbl,
        q,
        f_np,
        w_np,
        lambda dx: 1.0 / (4.0 * np.pi * np.sqrt(np.sum(dx * dx, axis=0))),
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    assert np.linalg.norm(u_flat - u_ref) / np.linalg.norm(u_ref) < 1e-13
    assert np.linalg.norm(u_flat - u_ex) / np.linalg.norm(u_ex) < 5e-2


@pytest.mark.parametrize(("dim", "q", "level", "mock_fn", "expected_scale"), [
    (2, 4, 4, _mock_hfmm2d, 0.25j),
    (3, 3, 3, _mock_hfmm3d, 1.0 / (4.0 * np.pi)),
])
def test_flatiron_helmholtz_2d_and_3d(
    fp64_queue, tmp_path, dim, q, level, mock_fn, expected_scale
):
    hk = 1.5
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=dim, q=q, level=level)
    f_np, u_ex = _exact_gaussian_helmholtz(dim, pts_np, k=hk, alpha=(12.0 if dim == 2 else 8.0))

    knl = sk.HelmholtzKernel(dim)
    leaf_lev = int(np.max(tree.box_levels.get(fp64_queue)))
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_fl_h{dim}d.sqlite"),
        root_extent=2.0,
        dtype=np.complex128,
        queue=fp64_queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=10 if dim == 2 else 6,
        radial_quad_order=25 if dim == 2 else 15,
    )
    tbl, _ = tm.get_table(
        dim,
        "Helmholtz",
        q,
        sumpy_knl=knl,
        source_box_level=leaf_lev,
        k=hk,
        queue=fp64_queue,
        build_config=cfg,
    )

    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, knl, tbl, helmholtz_k=hk, backend=mock_fn
    )
    assert solver.backend_scale == pytest.approx(expected_scale, rel=1e-13)
    u_flat = solver.evaluate(f_np)
    if dim == 2:
        g_fn = lambda dx: 0.25j * hankel1(0, hk * np.hypot(dx[0], dx[1]))
    else:
        g_fn = lambda dx: np.exp(1j * hk * np.sqrt(np.sum(dx * dx, axis=0))) / (
            4.0 * np.pi * np.sqrt(np.sum(dx * dx, axis=0))
        )
    u_ref = _exact_list1_plus_direct_far(
        fp64_queue,
        tree,
        trav,
        knl,
        tbl,
        q,
        f_np,
        w_np,
        g_fn,
        kernel_extra_kwargs={"k": hk},
    )
    assert np.linalg.norm(u_flat - u_ref) / np.linalg.norm(u_ref) < 1e-13
    assert np.linalg.norm(u_flat.real - u_ex) / np.linalg.norm(u_ex) < (
        2e-3 if dim == 2 else 5e-2
    )


@pytest.mark.parametrize("adaptive", [False, True])
def test_flatiron_2d_biharmonic_uniform_and_adaptive(fp64_queue, tmp_path, adaptive):
    q, level = 4, 4 if not adaptive else 3
    pts_np, _, tree, trav = _build_mesh(
        fp64_queue, dim=2, q=q, level=level, adaptive=adaptive
    )
    f_np, u_ex = _exact_gaussian_biharmonic_2d(pts_np, alpha=14.0)

    knl = sk.BiharmonicKernel(2)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_fl_b2d_{int(adaptive)}.sqlite"),
        root_extent=2.0,
        queue=fp64_queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=16, radial_quad_order=35
    )
    tbl, _ = tm.get_table(2, "Biharmonic", q, queue=fp64_queue, build_config=cfg)

    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "biharmonic", tbl, backend=_mock_bfmm2d
    )
    assert solver.backend_scale == pytest.approx(1.0 / (8.0 * np.pi), rel=1e-14)
    u_flat = solver.evaluate(f_np)

    # Exact analytic Biharmonic Gaussian check
    rel_ex = np.linalg.norm(u_flat - u_ex) / np.linalg.norm(u_ex)
    assert rel_ex < 2e-2, f"2D Biharmonic (adaptive={adaptive}) vs exact err={rel_ex:.3e}"


@pytest.mark.parametrize("adaptive", [False, True])
def test_flatiron_2d_biharmonic_native_bhfmm2d_adapter(
    fp64_queue, tmp_path, monkeypatch, adaptive
):
    """Verify native ``fmm2dpy.bhfmm2d`` adapter with ``backend=None`` end-to-end."""
    q, level = 4, 4 if not adaptive else 3
    pts_np, _, tree, trav = _build_mesh(
        fp64_queue, dim=2, q=q, level=level, adaptive=adaptive
    )
    f_np, u_ex = _exact_gaussian_biharmonic_2d(pts_np, alpha=14.0)

    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_fl_bh_native_{int(adaptive)}.sqlite"),
        root_extent=2.0,
        queue=fp64_queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=16, radial_quad_order=35
    )
    tbl, _ = tm.get_table(2, "Biharmonic", q, queue=fp64_queue, build_config=cfg)

    # Inject realistic upstream fmm2dpy.bhfmm2d mock so backend=None exercises the native path
    monkeypatch.setitem(sys.modules, "fmm2dpy", SimpleNamespace(bhfmm2d=_mock_bhfmm2d))

    solver_native = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "biharmonic", tbl
    )
    assert solver_native.backend_scale == pytest.approx(1.0 / (8.0 * np.pi), rel=1e-13)
    u_native = solver_native.evaluate(f_np)

    # Exact parity with direct scalar r^2 log(r) backend (< 1e-13) and analytic Gaussian
    solver_scalar = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "biharmonic", tbl, backend=_mock_bfmm2d
    )
    u_scalar = solver_scalar.evaluate(f_np)
    rel_scalar = np.linalg.norm(u_native - u_scalar) / np.linalg.norm(u_scalar)
    rel_ex = np.linalg.norm(u_native - u_ex) / np.linalg.norm(u_ex)
    assert rel_scalar < 1e-13, f"native bhfmm2d adapter vs scalar err={rel_scalar:.3e}"
    assert rel_ex < 2e-2, f"native bhfmm2d adapter vs exact err={rel_ex:.3e}"

    if not adaptive:
        # Also verify the (2, N) nd=1 fallback path and shifted-domain translation invariance
        solver_nd1 = FlatironFMMVolumeSolver(
            fp64_queue,
            tree,
            trav,
            "biharmonic",
            tbl,
            backend=make_bhfmm2d_scalar_adapter(_mock_bhfmm2d_nd1_only),
        )
        assert solver_nd1.backend_scale == pytest.approx(1.0 / (8.0 * np.pi), rel=1e-13)
        u_nd1 = solver_nd1.evaluate(f_np)
        assert np.linalg.norm(u_nd1 - u_scalar) / np.linalg.norm(u_scalar) < 1e-13

        adapter = make_bhfmm2d_scalar_adapter(_mock_bhfmm2d)
        rng = np.random.default_rng(7)
        pts_shifted = rng.uniform(-1.0, 1.0, size=(2, 32)) + np.array([[1234.5], [-678.9]])
        q_rand = rng.standard_normal(32)
        got_shifted = adapter(eps=1e-12, sources=pts_shifted, charges=q_rand, pg=1)
        ref_shifted = _mock_bfmm2d(eps=1e-12, sources=pts_shifted, charges=q_rand, pg=1).pot
        np.testing.assert_allclose(got_shifted, ref_shifted, rtol=1e-12, atol=1e-12)


def test_flatiron_2d_biharmonic_calibration_rejects_wrong_kernel(
    fp64_queue, tmp_path, monkeypatch
):
    """Multi-displacement calibration must reject non-(r^2 log r) or contaminated kernels."""
    _, _, tree, trav = _build_mesh(fp64_queue, dim=2, q=3, level=2)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_fl_bh_neg.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=12, radial_quad_order=25
    )
    tbl_bih, _ = tm.get_table(2, "Biharmonic", 3, queue=fp64_queue, build_config=cfg)

    # 1. Pure log(r) kernel instead of r^2 log(r)
    with pytest.raises(ValueError, match="multi-displacement"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "biharmonic", tbl_bih, backend=_mock_lfmm2d
        )

    # 2. Spurious log(r) contamination: r^2 log(r) + 0.05 * log(r)
    def _mock_contaminated_log(*, eps, sources, charges, pg=1):
        out_bh = _mock_bfmm2d(eps=eps, sources=sources, charges=charges, pg=pg).pot
        out_lap = _mock_lfmm2d(eps=eps, sources=sources, charges=charges, pg=pg).pot
        return SimpleNamespace(pot=out_bh + 0.05 * out_lap, ier=0)

    with pytest.raises(ValueError, match="multi-displacement"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "biharmonic", tbl_bih, backend=_mock_contaminated_log
        )

    # 3. Spurious additive constant: r^2 log(r) + 0.05
    def _mock_contaminated_const(*, eps, sources, charges, pg=1):
        out_bh = _mock_bfmm2d(eps=eps, sources=sources, charges=charges, pg=pg).pot
        n = sources.shape[1]
        ones_offdiag = np.ones((n, n), dtype=np.float64) - np.eye(n, dtype=np.float64)
        return SimpleNamespace(pot=out_bh + 0.05 * (ones_offdiag @ charges), ier=0)

    with pytest.raises(ValueError, match="multi-displacement"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "biharmonic", tbl_bih, backend=_mock_contaminated_const
        )

    # 4. Anisotropic channel contamination: r^2 log(r) + 0.05 * Re((z - z_j)/conj(z - z_j))
    def _mock_contaminated_aniso(*, eps, sources, charges, pg=1):
        out_bh = _mock_bfmm2d(eps=eps, sources=sources, charges=charges, pg=pg).pot
        z = sources[0] + 1j * sources[1]
        zdis = z[:, None] - z[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            aniso = np.real(zdis / np.conj(zdis))
        np.fill_diagonal(aniso, 0.0)
        return SimpleNamespace(pot=out_bh + 0.05 * (aniso @ charges), ier=0)

    with pytest.raises(ValueError, match="multi-displacement"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "biharmonic", tbl_bih, backend=_mock_contaminated_aniso
        )

    # 5. Nonzero ier from upstream bhfmm2d raises RuntimeError
    def _mock_bhfmm2d_err(*, eps, sources, charges=None, pg=1, nd=1):
        _ = eps, pg
        ns = sources.shape[1]
        shape = (ns,) if nd == 1 else (nd, ns)
        return SimpleNamespace(pot=np.zeros(shape, dtype=np.complex128), ier=7)

    monkeypatch.setitem(
        sys.modules, "fmm2dpy", SimpleNamespace(bhfmm2d=_mock_bhfmm2d_err)
    )
    with pytest.raises(RuntimeError, match="ier=7"):
        FlatironFMMVolumeSolver(fp64_queue, tree, trav, "biharmonic", tbl_bih)


@pytest.mark.parametrize(("dim", "q", "level", "mock_fn"), [
    (2, 3, 3, _mock_stfmm2d),
    (3, 2, 3, _mock_stfmm3d),
])
def test_flatiron_stokes_2d_and_3d_matches_sumpy(fp64_queue, tmp_path, dim, q, level, mock_fn):
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=dim, q=q, level=level)
    r2 = np.sum(pts_np * pts_np, axis=0)
    env = np.exp(-10.0 * r2)
    f_vec = np.stack(
        [(1.0 + 0.5 * a + pts_np[a]) * env for a in range(dim)], axis=0
    )

    leaf_lev = int(np.max(tree.box_levels.get(fp64_queue)))
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_fl_st{dim}d.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=10 if dim == 2 else 6,
        radial_quad_order=21 if dim == 2 else 11,
    )
    stokes_knls = {}
    stokes_tables = {}
    for i in range(dim):
        for j in range(i, dim):
            knl_ij = _fixed(sk.StokesletKernel(dim, i, j), (i, j), mu=1.0)
            stokes_knls[(i, j)] = knl_ij
            tbl, _ = tm.get_table(
                dim,
                repr(knl_ij),
                q,
                sumpy_knl=knl_ij,
                source_box_level=leaf_lev,
                queue=fp64_queue,
                build_config=cfg,
            )
            stokes_tables[(i, j)] = tbl

    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "stokes", stokes_tables, backend=mock_fn
    )
    # Auto-detected Sumpy's negative Stokeslet sign from StokesletKernel tables!
    assert solver.stokes_sign == -1.0
    u_flat = solver.evaluate(f_vec)
    assert u_flat.shape == (dim, pts_np.shape[1])

    # Compare against exact Volumential List 1 + exact far-field direct sum (< 1e-13!)
    u_ref = np.zeros_like(u_flat)
    for i in range(dim):
        for j in range(dim):
            key = (min(i, j), max(i, j))
            knl_ij = stokes_knls[key]
            tbl_ij = stokes_tables[key]
            if dim == 2:
                g_fn = lambda dx, _i=i, _j=j: (-0.25 / np.pi) * (
                    (-np.log(np.hypot(dx[0], dx[1])) if _i == _j else 0.0)
                    + (dx[_i] * dx[_j]) / (dx[0] ** 2 + dx[1] ** 2)
                )
            else:
                g_fn = lambda dx, _i=i, _j=j: (-0.125 / np.pi) * (
                    (1.0 / np.sqrt(np.sum(dx * dx, axis=0)) if _i == _j else 0.0)
                    + (dx[_i] * dx[_j]) / (np.sum(dx * dx, axis=0) ** 1.5)
                )
            u_ref[i] += _exact_list1_plus_direct_far(
                fp64_queue, tree, trav, knl_ij, tbl_ij, q, f_vec[j], w_np, g_fn
            )
    rel_err = np.linalg.norm(u_flat - u_ref) / np.linalg.norm(u_ref)
    assert rel_err < 1e-13, f"{dim}D Stokes vs exact split ref err={rel_err:.3e}"


@pytest.mark.parametrize(("dim", "q", "level", "backend", "bar"), [
    (2, 5, 4, _mock_stfmm2d, 2e-3),
    (3, 3, 3, _mock_stfmm3d, 1e-1),
    pytest.param(3, 3, 3, None, 1e-1, marks=pytest.mark.skipif(
        not (_HAS_FMM3DPY and hasattr(_fmm3dpy, "stfmm3d")),
        reason="fmm3dpy with stfmm3d is not installed")),
])
def test_flatiron_stokes_solve_with_automatic_tables(
    fp64_queue, tmp_path, dim, q, level, backend, bar
):
    # tables of level 0, assembled without Duffy quadrature; the solver
    # rescales them to the leaf level, with the logarithm's constant in 2D
    pts, _, tree, trav = _build_mesh(fp64_queue, dim=dim, q=q, level=level)
    mu, alpha = 1.7, 12.0
    r2 = np.sum(pts * pts, axis=0)
    psi = np.exp(-alpha * r2)
    # u = curl(psi e_z), without pressure; f = mu Lap u for Sumpy's sign
    lap = (4 * alpha**2 * r2 - 2 * (dim + 2) * alpha) * psi
    u, f = np.zeros_like(pts), np.zeros_like(pts)
    u[0], u[1] = -2 * alpha * pts[1] * psi, 2 * alpha * pts[0] * psi
    f[0], f[1] = -2 * alpha * mu * pts[1] * lap, 2 * alpha * mu * pts[0] * lap

    with NearFieldInteractionTableManager(
        str(tmp_path / "nft.sqlite"), root_extent=2.0, progress_bar=False
    ) as tm:
        tables = stokes_near_field_tables(tm, dim, q, mu=mu)
        assert sorted(tables) == [(i, j) for i in range(dim) for j in range(i, dim)]
        for table in tables.values():
            assert table.provenance_method == "recipe"
        _, recomputed = tm.get_table(
            dim, repr(tables[0, 1].integral_knl), q,
            sumpy_knl=tables[0, 1].integral_knl)
        assert not recomputed

    kwargs = {} if backend is None else {"backend": backend}
    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "stokes", tables, mu=mu, **kwargs
    )
    assert solver.stokes_sign == -1.0
    error = np.linalg.norm(solver.evaluate(f) - u) / np.linalg.norm(u)
    assert error < bar


# ---------------------------------------------------------------------------
# Validation, error messages, and optional finufft hook
# ---------------------------------------------------------------------------


def test_flatiron_validation_and_missing_package_error(fp64_queue, tmp_path, monkeypatch):
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=2, q=3, level=2)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_fl_val.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=12, radial_quad_order=25
    )
    tbl, _ = tm.get_table(2, "Laplace", 3, queue=fp64_queue, build_config=cfg)

    with pytest.raises(ValueError, match="Unsupported Flatiron FMM"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "yukawa", tbl, backend=_mock_lfmm2d
        )

    with pytest.raises(ValueError, match="helmholtz_k"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "helmholtz", tbl, backend=_mock_hfmm2d
        )

    with pytest.raises(ValueError, match="eps"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "laplace", tbl, eps=-1.0, backend=_mock_lfmm2d
        )

    with pytest.raises(ValueError, match="backend_scale"):
        FlatironFMMVolumeSolver(
            fp64_queue,
            tree,
            trav,
            "laplace",
            tbl,
            backend=_mock_lfmm2d,
            backend_scale="invalid",
        )

    # Simulate missing fmm2dpy package -> clear ImportError with install hint
    import builtins

    real_import = builtins.__import__

    def _block_fmm2dpy(name, *args, **kwargs):
        if name in ("fmm2dpy", "finufft"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_fmm2dpy)
    with pytest.raises(ImportError, match="pip install fmm2dpy"):
        FlatironFMMVolumeSolver(fp64_queue, tree, trav, "laplace", tbl)
    with pytest.raises(ImportError, match="pip install finufft"):
        make_finufft_smooth_backend(2, lambda k: np.ones(k.shape[1]), n_modes=8, domain_extent=2.0)

    # Missing fmm2dpy package -> clear ImportError for 2D Biharmonic too
    tbl_bih, _ = tm.get_table(2, "Biharmonic", 3, queue=fp64_queue, build_config=cfg)
    with pytest.raises(ImportError, match="pip install fmm2dpy"):
        FlatironFMMVolumeSolver(fp64_queue, tree, trav, "biharmonic", tbl_bih)

    # fmm2dpy installed without bhfmm2d attribute -> clear ImportError mentioning bhfmm2d
    monkeypatch.setattr(builtins, "__import__", real_import)
    monkeypatch.setitem(sys.modules, "fmm2dpy", SimpleNamespace(lfmm2d=_mock_lfmm2d))
    with pytest.raises(ImportError, match="bhfmm2d"):
        FlatironFMMVolumeSolver(fp64_queue, tree, trav, "biharmonic", tbl_bih)

    # Nonzero ier from backend must raise RuntimeError (#9)
    def _mock_lfmm2d_err(*, eps, sources, charges, pg=1):
        _ = eps, sources, pg
        return SimpleNamespace(pot=np.zeros_like(charges), ier=4)

    with pytest.raises(RuntimeError, match="ier=4"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "laplace", tbl, backend=_mock_lfmm2d_err
        )

    # potential_kind=2 rejects tables without valid positive finite exterior normalizers (#10)
    with pytest.raises(ValueError, match="kernel_exterior_normalizers"):
        FlatironFMMVolumeSolver(
            fp64_queue,
            tree,
            trav,
            "laplace",
            tbl,
            backend=_mock_lfmm2d,
            potential_kind=2,
        )

    # Explicit canonical weights accepted; non-canonical weights rejected (#16)
    solver = FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, "laplace", tbl, backend=_mock_lfmm2d
    )
    f_test = np.ones(pts_np.shape[1], dtype=np.float64)
    u_default = solver.evaluate(f_test)
    u_explicit = solver.evaluate(f_test, weights=w_np)
    np.testing.assert_allclose(u_explicit, u_default, rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="canonical leaf Gauss-Legendre"):
        solver.evaluate(f_test, weights=w_np * 1.1)


def test_flatiron_provenance_and_stokes_edge_cases(fp64_queue, tmp_path):
    """Verify table provenance (#13), Stokes sign error (#12), and (1, dim, N) squeeze (#14)."""
    import copy

    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=2, q=3, level=2)
    leaf_lev = int(np.max(tree.box_levels.get(fp64_queue)))
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_fl_prov.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tm_c = NearFieldInteractionTableManager(
        str(tmp_path / "nft_fl_prov_c.sqlite"),
        root_extent=2.0,
        dtype=np.complex128,
        queue=fp64_queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=10, radial_quad_order=21
    )

    # Mismatched Helmholtz k table rejected (#13)
    knl_h = sk.HelmholtzKernel(2)
    tbl_h_k15, _ = tm_c.get_table(
        2,
        "Helmholtz",
        3,
        sumpy_knl=knl_h,
        source_box_level=leaf_lev,
        k=1.5,
        queue=fp64_queue,
        build_config=cfg,
    )
    with pytest.raises(ValueError, match="parameter k="):
        FlatironFMMVolumeSolver(
            fp64_queue,
            tree,
            trav,
            "helmholtz",
            tbl_h_k15,
            helmholtz_k=2.5,
            backend=_mock_hfmm2d,
        )

    # Mismatched scalar kernel family rejected (#13)
    tbl_lap, _ = tm.get_table(2, "Laplace", 3, queue=fp64_queue, build_config=cfg)
    with pytest.raises(ValueError, match="kernel family"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "biharmonic", tbl_lap, backend=_mock_bfmm2d
        )

    # Custom cache key alias (e.g. "custom-laplace") with real Laplace kernel is accepted
    tbl_custom_tag, _ = tm.get_table(
        2,
        "custom-laplace",
        3,
        sumpy_knl=sk.LaplaceKernel(2),
        queue=fp64_queue,
        build_config=cfg,
    )
    solver_custom_tag = FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, "laplace", tbl_custom_tag, backend=_mock_lfmm2d
    )
    assert solver_custom_tag.kernel_name == "laplace"

    # Directly constructed table carrying integral_knl (without kernel_func._sumpy_knl) is accepted
    tbl_direct = copy.copy(tbl_lap)
    tbl_direct._table_cache_request_kernel_type = None
    tbl_direct.integral_knl = sk.LaplaceKernel(2)
    tbl_direct.kernel_func = None
    solver_direct_prov = FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, "laplace", tbl_direct, backend=_mock_lfmm2d
    )
    assert solver_direct_prov.kernel_name == "laplace"

    # Stokes tables at mu=1.0
    stokes_tables = {}
    for i in range(2):
        for j in range(i, 2):
            knl_ij = _fixed(sk.StokesletKernel(2, i, j), (i, j), mu=1.0)
            tbl_ij, _ = tm.get_table(
                2,
                repr(knl_ij),
                3,
                sumpy_knl=knl_ij,
                source_box_level=leaf_lev,
                queue=fp64_queue,
                build_config=cfg,
            )
            stokes_tables[(i, j)] = tbl_ij

    # Stokes (1, dim, N) leading singleton axis squeezed cleanly (#14)
    def _mock_stfmm2d_3d_out(*, eps, sources, stoklet, ifppreg=1):
        out = _mock_stfmm2d(
            eps=eps, sources=sources, stoklet=stoklet, ifppreg=ifppreg
        )
        return SimpleNamespace(pot=out.pot[None, :, :], ier=0)

    solver_2d = FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, "stokes", stokes_tables, backend=_mock_stfmm2d
    )
    solver_3d_out = FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, "stokes", stokes_tables, backend=_mock_stfmm2d_3d_out
    )
    f_vec = np.ones((2, pts_np.shape[1]), dtype=np.float64)
    np.testing.assert_allclose(
        solver_3d_out.evaluate(f_vec), solver_2d.evaluate(f_vec), rtol=1e-14, atol=1e-14
    )

    # Stokes sign inference raises when kernel_func is missing or mismatched (#12)
    t00_no_kf = copy.copy(stokes_tables[(0, 0)])
    t00_no_kf.kernel_func = None
    bad_no_kf = dict(stokes_tables)
    bad_no_kf[(0, 0)] = t00_no_kf
    with pytest.raises(ValueError, match="stokes_sign"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "stokes", bad_no_kf, backend=_mock_stfmm2d
        )

    t00_weird = copy.copy(stokes_tables[(0, 0)])
    t00_weird.kernel_func = lambda x, y: 123.456
    bad_weird = dict(stokes_tables)
    bad_weird[(0, 0)] = t00_weird
    with pytest.raises(ValueError, match="stokes_sign"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "stokes", bad_weird, backend=_mock_stfmm2d
        )

    # Mismatched Stokes component table rejected (#13)
    swapped_tables = {
        (0, 0): stokes_tables[(0, 0)],
        (0, 1): stokes_tables[(0, 0)],  # wrong component for (0, 1)
        (1, 0): stokes_tables[(0, 0)],
        (1, 1): stokes_tables[(1, 1)],
    }
    with pytest.raises(ValueError, match="component \\(0, 1\\)"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "stokes", swapped_tables, backend=_mock_stfmm2d
        )

    # Mismatched Stokes viscosity mu rejected even with explicit stokes_sign (#13)
    with pytest.raises(ValueError, match="mu=2.5"):
        FlatironFMMVolumeSolver(
            fp64_queue,
            tree,
            trav,
            "stokes",
            stokes_tables,
            mu=2.5,
            stokes_sign=-1.0,
            backend=_mock_stfmm2d,
        )


def test_bhfmm2d_adapter_rejects_legacy_fmm2dpy_005_single_channel_api():
    """Legacy fmm2dpy 0.0.5 (nd, N) bhfmm2d raises NotImplementedError, not AssertionError."""

    def _legacy_bhfmm2d_005(*, eps, sources, charges=None, pg=0, nd=1):
        _ = eps, pg
        n = sources.shape[1]
        assert charges is not None and charges.shape == (nd, n)
        return SimpleNamespace(pot=np.zeros((nd, n), dtype=np.complex128), ier=0)

    adapter = make_bhfmm2d_scalar_adapter(_legacy_bhfmm2d_005)
    pts = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 1.5]], dtype=np.float64)
    q = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(NotImplementedError, match="fmm2dpy 0.0.5"):
        adapter(eps=1e-10, sources=pts, charges=q, pg=1)


def test_finufft_smooth_backend_hook_exact_fourier_convolution():
    """Verify ``make_finufft_smooth_backend`` via an exact direct-DFT mock of finufft."""

    class _MockFinufft:
        @staticmethod
        def nufft2d1(x, y, c, n_modes, isign=-1, eps=1e-12):
            _ = eps
            mx, my = n_modes
            kx = np.arange(mx) - mx // 2
            ky = np.arange(my) - my // 2
            ex = np.exp(1j * isign * kx[:, None] * x[None, :])
            ey = np.exp(1j * isign * ky[:, None] * y[None, :])
            return (ex * c[None, :]) @ ey.T

        @staticmethod
        def nufft2d2(x, y, f_hat, isign=+1, eps=1e-12):
            _ = eps
            mx, my = f_hat.shape
            kx = np.arange(mx) - mx // 2
            ky = np.arange(my) - my // 2
            ex = np.exp(1j * isign * kx[:, None] * x[None, :])
            ey = np.exp(1j * isign * ky[:, None] * y[None, :])
            return np.einsum("ab,an,bn->n", f_hat, ex, ey)

    L = 2.0 * np.pi
    sigma = 0.4
    backend = make_finufft_smooth_backend(
        2,
        lambda k: np.exp(-0.5 * (sigma**2) * np.sum(k * k, axis=0)),
        n_modes=16,
        domain_extent=L,
        finufft_module=_MockFinufft,
    )
    rng = np.random.default_rng(12)
    pts = rng.uniform(0.0, L, size=(2, 25))
    charges = rng.standard_normal(25)
    got = backend(sources=pts, charges=charges)
    assert got.shape == (25,)
    # Check exactness against direct periodic Fourier series sum
    k1 = np.arange(16) - 8
    kx, ky = np.meshgrid(k1, k1, indexing="ij")
    hat = np.exp(-0.5 * (sigma**2) * (kx**2 + ky**2)) / (L**2)
    ref = np.zeros(25, dtype=np.complex128)
    for ix in range(16):
        for iy in range(16):
            mode_val = np.sum(
                charges * np.exp(-1j * (kx[ix, iy] * pts[0] + ky[ix, iy] * pts[1]))
            )
            ref += hat[ix, iy] * mode_val * np.exp(
                1j * (kx[ix, iy] * pts[0] + ky[ix, iy] * pts[1])
            )
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(not _HAS_FMM2DPY, reason="fmm2dpy not installed")
def test_live_fmm2dpy_laplace_volume_solve(fp64_queue, tmp_path):
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=2, q=4, level=3)
    f_np, u_ex = _exact_gaussian_laplace(2, pts_np)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_live_fmm2d.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl, _ = tm.get_table(2, "Laplace", 4, queue=fp64_queue)
    solver = make_flatiron_fmm_solver(fp64_queue, tree, trav, "laplace", tbl, eps=1e-10)
    u = solver.evaluate(f_np)
    assert np.linalg.norm(u - u_ex) / np.linalg.norm(u_ex) < 2e-4


@pytest.mark.skipif(
    not _HAS_FMM2DPY_BHFMM2D,
    reason="fmm2dpy with bhfmm2d not installed",
)
def test_live_fmm2dpy_biharmonic_volume_solve(fp64_queue, tmp_path):
    pts_np, _, tree, trav = _build_mesh(fp64_queue, dim=2, q=4, level=3)
    f_np, u_ex = _exact_gaussian_biharmonic_2d(pts_np, alpha=14.0)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_live_fmm2d_bh.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl, _ = tm.get_table(2, "Biharmonic", 4, queue=fp64_queue)
    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "biharmonic", tbl, eps=1e-10
    )
    assert solver.backend_scale == pytest.approx(1.0 / (8.0 * np.pi), rel=1e-8)
    u = solver.evaluate(f_np)
    assert np.linalg.norm(u - u_ex) / np.linalg.norm(u_ex) < 2e-2


@pytest.mark.skipif(not _HAS_FMM3DPY, reason="fmm3dpy not installed")
def test_live_fmm3dpy_laplace_volume_solve(fp64_queue, tmp_path):
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=3, q=3, level=2)
    f_np, u_ex = _exact_gaussian_laplace(3, pts_np)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_live_fmm3d.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl, _ = tm.get_table(3, "Laplace", 3, queue=fp64_queue)
    solver = make_flatiron_fmm_solver(fp64_queue, tree, trav, "laplace", tbl, eps=1e-10)
    u = solver.evaluate(f_np)
    assert np.linalg.norm(u - u_ex) / np.linalg.norm(u_ex) < 5e-3
