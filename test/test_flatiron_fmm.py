# SPDX-License-Identifier: MIT
"""Tests for the Flatiron ``fmm2dpy`` / ``fmm3dpy`` volume-FMM bridge and ``finufft``."""

from __future__ import annotations

import builtins
import copy
import sys
from functools import partial
from types import SimpleNamespace

import numpy as np
import pyopencl.array as cla
import pytest
import sumpy.kernel as sk
from sumpy.expansion import DefaultExpansionFactory

from volumential.fmm import (
    FlatironFMMVolumeSolver,
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    make_bhfmm2d_scalar_adapter,
    make_finufft_smooth_backend,
    make_flatiron_fmm_solver,
    stokes_near_field_tables,
)
from volumential.fmm.driver import drive_volume_fmm
from volumential.kernels.free_space import _fixed
from volumential.kernels.registry import resolve_kernel
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


try:
    import fmm2dpy as _fmm2dpy
    _HAS_FMM2DPY, _HAS_FMM2DPY_BHFMM2D = True, hasattr(_fmm2dpy, "bhfmm2d")
except ImportError:
    _fmm2dpy, _HAS_FMM2DPY, _HAS_FMM2DPY_BHFMM2D = None, False, False

try:
    import fmm3dpy as _fmm3dpy
    _HAS_FMM3DPY = True
except ImportError:
    _fmm3dpy, _HAS_FMM3DPY = None, False


def _direct_mock(kernel: str, dim: int, scale: float | complex = 1.0):
    """Exact direct-sum mock backed by the canonical kernel registry."""
    spec = resolve_kernel(kernel)
    if kernel == "stokes":
        def _st(*, eps, sources, stoklet, ifppreg=1):
            _ = eps, ifppreg
            d = (sources[:, :, None] - sources[:, None, :]).transpose(1, 2, 0)
            g = scale * spec.fundamental_solution_numpy(d, dim=dim, param=1.0)
            return SimpleNamespace(pot=np.einsum("mnij,jn->im", g, stoklet))
        return _st

    if kernel == "helmholtz":
        def _h(*, eps, zk, sources, charges, pg=1):
            _ = eps, pg
            d = (sources[:, :, None] - sources[:, None, :]).transpose(1, 2, 0)
            g = scale * spec.fundamental_solution_numpy(d, dim=dim, param=zk)
            return SimpleNamespace(pot=g @ charges)
        return _h

    def _s(*, eps, sources, charges, pg=1):
        _ = eps, pg
        d = (sources[:, :, None] - sources[:, None, :]).transpose(1, 2, 0)
        g = scale * spec.fundamental_solution_numpy(d, dim=dim)
        return SimpleNamespace(pot=g @ charges)
    return _s


_mock_lfmm2d = _direct_mock("laplace", 2, -2.0 * np.pi)
_mock_lfmm3d_raw = _direct_mock("laplace", 3, 4.0 * np.pi)
_mock_lfmm3d_v2 = _direct_mock("laplace", 3, 1.0)
_mock_hfmm2d = _direct_mock("helmholtz", 2, -4.0j)
_mock_hfmm3d = _direct_mock("helmholtz", 3, 4.0 * np.pi)
_mock_bfmm2d = _direct_mock("biharmonic", 2, 8.0 * np.pi)
_mock_stfmm2d = _direct_mock("stokes", 2, 4.0 * np.pi)
_mock_stfmm3d = _direct_mock("stokes", 3, 8.0 * np.pi)


def _mock_bhfmm2d(
    *, eps, sources, charges=None, dipoles=None, targets=None, pg=0, pgt=0, nd=1
):
    """Exact direct sum matching upstream ``fmm2dpy.bhfmm2d`` API and kernel."""
    _ = eps, dipoles, targets, pgt
    ns = sources.shape[1]
    assert sources.shape[0] == 2 and pg == 1 and charges is not None
    c = np.asarray(charges, np.complex128)
    c_nd = c.reshape(1, 2, ns) if nd == 1 else c
    assert c_nd.shape == (nd, 2, ns)
    z = sources[0] + 1j * sources[1]
    zdis = z[:, None] - z[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_r, ratio_z = np.log(np.abs(zdis)), zdis / np.conj(zdis)
    np.fill_diagonal(log_r, 0.0)
    np.fill_diagonal(ratio_z, 0.0)
    pot = np.stack([2.0 * (log_r @ c_nd[d, 0]) + (ratio_z @ c_nd[d, 1]) for d in range(nd)])
    return SimpleNamespace(
        pot=pot.reshape(ns) if nd == 1 else pot,
        grad=None, pottarg=None, gradtarg=None, ier=0,
    )


def _mock_bhfmm2d_nd1_only(*, eps, sources, charges=None, pg=1):
    return _mock_bhfmm2d(eps=eps, sources=sources, charges=charges, pg=pg, nd=1)


def _build_mesh(queue, *, dim: int, q: int, level: int, adaptive: bool = False):
    mesh = (MeshGen2D if dim == 2 else MeshGen3D)(q, level, a=-1.0, b=1.0, queue=queue)
    if adaptive:
        mesh.update_mesh(-np.linalg.norm(mesh.get_cell_centers(), axis=1), 0.25, 0.0)
    q_pts, q_w, tree, trav = build_geometry_info(
        queue.context, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    return (
        np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0),
        q_w.get(queue), tree, trav,
    )


def _make_sumpy_wrangler(
    queue, trav, knl, tbl, q: int, *, p_fmm: int = 6,
    kernel_extra_kwargs=None, list1_extra_kwargs=None,
):
    fac, base = DefaultExpansionFactory(), knl.get_base_kernel()
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        queue.context, partial(fac.get_multipole_expansion_class(base), base),
        partial(fac.get_local_expansion_class(base), base), [knl], exclude_self=True,
    )
    dt = np.complex128 if knl.is_complex_valued else np.float64
    return FPNDSumpyExpansionWrangler(
        ti, queue, trav, dt, lambda *a: p_fmm, tbl, q,
        kernel_extra_kwargs=kernel_extra_kwargs or {},
        list1_extra_kwargs=list1_extra_kwargs or {},
        list4_upsampling=1, pde_conforming=False,
    ), dt


def _exact_list1_plus_direct_far(
    queue, tree, trav, knl, tbl, q: int, f_np, w_np, eval_green_fn,
    *, kernel_extra_kwargs=None, list1_extra_kwargs=None,
):
    wrangler, dt = _make_sumpy_wrangler(
        queue, trav, knl, tbl, q,
        kernel_extra_kwargs=kernel_extra_kwargs, list1_extra_kwargs=list1_extra_kwargs,
    )
    (u_l1_dev,) = drive_volume_fmm(
        trav, wrangler, cla.to_device(queue, (f_np * w_np).astype(dt)),
        cla.to_device(queue, f_np.astype(dt)), list1_only=True,
    )
    dim, n_pts = int(tree.dimensions), int(tree.nsources)
    src_t = np.stack([tree.sources[a].get(queue) for a in range(dim)], axis=0)
    fw_t = (f_np * w_np)[tree.user_source_ids.get(queue)].astype(dt)
    tboxes, nstarts, nlists = (
        trav.target_boxes.get(queue), trav.neighbor_source_boxes_starts.get(queue),
        trav.neighbor_source_boxes_lists.get(queue),
    )
    bts, btc, bss, bsc = (
        tree.box_target_starts.get(queue), tree.box_target_counts_nonchild.get(queue),
        tree.box_source_starts.get(queue), tree.box_source_counts_nonchild.get(queue),
    )
    far = np.ones((n_pts, n_pts), dtype=bool)
    for ti_idx, tb in enumerate(tboxes):
        ts, tc = int(bts[tb]), int(btc[tb])
        for sb in nlists[int(nstarts[ti_idx]) : int(nstarts[ti_idx + 1])]:
            far[ts : ts + tc, int(bss[sb]) : int(bss[sb]) + int(bsc[sb])] = False
    u_far = np.zeros(n_pts, dtype=dt)
    rows, cols = np.nonzero(far)
    if rows.size:
        np.add.at(u_far, rows, eval_green_fn(src_t[:, rows] - src_t[:, cols]) * fw_t[cols])
    return u_l1_dev.get(queue) + u_far[tree.sorted_target_ids.get(queue)]


def _sumpy_scalar_fmm(
    queue, trav, knl, tbl, q: int, f_np, w_np, *, p_fmm: int = 12,
    kernel_extra_kwargs=None, list1_extra_kwargs=None,
):
    wrangler, dt = _make_sumpy_wrangler(
        queue, trav, knl, tbl, q, p_fmm=p_fmm,
        kernel_extra_kwargs=kernel_extra_kwargs, list1_extra_kwargs=list1_extra_kwargs,
    )
    (res_dev,) = drive_volume_fmm(
        trav, wrangler, cla.to_device(queue, (f_np * w_np).astype(dt)),
        cla.to_device(queue, f_np.astype(dt)),
    )
    return res_dev.get(queue)


def _exact_gaussian(kind: str, dim: int, pts: np.ndarray, alpha: float = 12.0, k: float = 0.0):
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-alpha * r2)
    if kind == "biharmonic":
        return (16.0 * (alpha**4) * (r2**2) - 64.0 * (alpha**3) * r2 + 32.0 * (alpha**2)) * u, u
    return (2.0 * dim * alpha - 4.0 * (alpha**2) * r2 - k * k) * u, u


def _get_tbl(
    tmp_path, db: str, queue, dim: int, label: str, q: int,
    *, reg=16, rad=35, dtype=np.float64, **kw,
):
    tm = NearFieldInteractionTableManager(
        str(tmp_path / db), root_extent=2.0, dtype=dtype, queue=queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=reg, radial_quad_order=rad
    )
    return tm.get_table(dim, label, q, queue=queue, build_config=cfg, **kw)[0]


@pytest.mark.parametrize("adaptive", [False, True])
def test_flatiron_2d_laplace_uniform_and_adaptive(fp64_queue, tmp_path, adaptive):
    q, level = 4, 3 if adaptive else 4
    pts_np, w_np, tree, trav = _build_mesh(
        fp64_queue, dim=2, q=q, level=level, adaptive=adaptive
    )
    f_np, u_ex = _exact_gaussian("laplace", 2, pts_np)
    tbl = _get_tbl(tmp_path, f"l2d_{int(adaptive)}.sqlite", fp64_queue, 2, "Laplace", q)
    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "laplace", tbl, backend=_mock_lfmm2d
    )
    assert solver.backend_scale == pytest.approx(-0.5 / np.pi, rel=1e-14)
    u_flat = solver.evaluate(f_np)
    u_ref = _exact_list1_plus_direct_far(
        fp64_queue, tree, trav, sk.LaplaceKernel(2), tbl, q, f_np, w_np,
        lambda dx: (-0.5 / np.pi) * np.log(np.hypot(dx[0], dx[1])),
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    u_sumpy = _sumpy_scalar_fmm(
        fp64_queue, trav, sk.LaplaceKernel(2), tbl, q, f_np, w_np, p_fmm=14,
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    assert np.linalg.norm(u_flat - u_ref) / np.linalg.norm(u_ref) < 1e-13
    assert np.linalg.norm(u_flat - u_sumpy) / np.linalg.norm(u_sumpy) < 1e-8
    assert np.linalg.norm(u_flat - u_ex) / np.linalg.norm(u_ex) < 2e-3

    corr = solver._scalar_corr
    assert corr is not None
    np.testing.assert_allclose(
        corr.canonical_corr_matrices,
        corr.canonical_vol_matrices - corr.canonical_pt_quad_matrices, atol=1e-15,
    )
    for so in corr.self_orbit_indices:
        for lev_i in range(corr.canonical_pt_quad_matrices.shape[0]):
            np.testing.assert_array_equal(np.diag(corr.canonical_pt_quad_matrices[lev_i, so]), 0.0)


@pytest.mark.parametrize(
    ("mock_fn", "expected_scale"),
    [(_mock_lfmm3d_raw, 0.25 / np.pi), (_mock_lfmm3d_v2, 1.0)],
)
def test_flatiron_3d_laplace_auto_calibration(fp64_queue, tmp_path, mock_fn, expected_scale):
    q, level = 3, 3
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=3, q=q, level=level)
    f_np, u_ex = _exact_gaussian("laplace", 3, pts_np, alpha=8.0)
    tbl = _get_tbl(tmp_path, "l3d.sqlite", fp64_queue, 3, "Laplace", q, reg=8, rad=15)
    solver = FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, sk.LaplaceKernel(3), tbl, backend=mock_fn
    )
    assert solver.backend_scale == pytest.approx(expected_scale, rel=1e-14)
    u_flat = solver.evaluate(f_np)
    u_ref = _exact_list1_plus_direct_far(
        fp64_queue, tree, trav, sk.LaplaceKernel(3), tbl, q, f_np, w_np,
        lambda dx: 1.0 / (4.0 * np.pi * np.sqrt(np.sum(dx * dx, axis=0))),
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    assert np.linalg.norm(u_flat - u_ref) / np.linalg.norm(u_ref) < 1e-13
    assert np.linalg.norm(u_flat - u_ex) / np.linalg.norm(u_ex) < 5e-2


@pytest.mark.parametrize(("dim", "q", "level", "mock_fn", "expected_scale"), [
    (2, 4, 4, _mock_hfmm2d, 0.25j),
    (3, 3, 3, _mock_hfmm3d, 0.25 / np.pi),
])
def test_flatiron_helmholtz_2d_and_3d(
    fp64_queue, tmp_path, dim, q, level, mock_fn, expected_scale
):
    hk = 1.5
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=dim, q=q, level=level)
    f_np, u_ex = _exact_gaussian("helmholtz", dim, pts_np, alpha=(12.0 if dim == 2 else 8.0), k=hk)
    knl, leaf_lev = sk.HelmholtzKernel(dim), int(np.max(tree.box_levels.get(fp64_queue)))
    tbl = _get_tbl(
        tmp_path, f"h{dim}d.sqlite", fp64_queue, dim, "Helmholtz", q,
        reg=10 if dim == 2 else 6, rad=25 if dim == 2 else 15,
        dtype=np.complex128, sumpy_knl=knl, source_box_level=leaf_lev, k=hk,
    )
    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, knl, tbl, helmholtz_k=hk, backend=mock_fn
    )
    assert solver.backend_scale == pytest.approx(expected_scale, rel=1e-13)
    u_flat = solver.evaluate(f_np)
    spec = resolve_kernel("helmholtz")
    u_ref = _exact_list1_plus_direct_far(
        fp64_queue, tree, trav, knl, tbl, q, f_np, w_np,
        lambda dx: spec.fundamental_solution_numpy(dx.T, dim=dim, param=hk, diag_tol_sq=0.0),
        kernel_extra_kwargs={"k": hk},
    )
    assert np.linalg.norm(u_flat - u_ref) / np.linalg.norm(u_ref) < 1e-13
    assert np.linalg.norm(u_flat.real - u_ex) / np.linalg.norm(u_ex) < (
        2e-3 if dim == 2 else 5e-2
    )


@pytest.mark.parametrize("adaptive", [False, True])
def test_flatiron_2d_biharmonic_uniform_and_adaptive(fp64_queue, tmp_path, adaptive):
    q, level = 4, 3 if adaptive else 4
    pts_np, _, tree, trav = _build_mesh(
        fp64_queue, dim=2, q=q, level=level, adaptive=adaptive
    )
    f_np, u_ex = _exact_gaussian("biharmonic", 2, pts_np, alpha=14.0)
    tbl = _get_tbl(tmp_path, f"b2d_{int(adaptive)}.sqlite", fp64_queue, 2, "Biharmonic", q)
    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "biharmonic", tbl, backend=_mock_bfmm2d
    )
    assert solver.backend_scale == pytest.approx(1.0 / (8.0 * np.pi), rel=1e-14)
    assert np.linalg.norm(solver.evaluate(f_np) - u_ex) / np.linalg.norm(u_ex) < 2e-2


@pytest.mark.parametrize("adaptive", [False, True])
def test_flatiron_2d_biharmonic_native_bhfmm2d_adapter(
    fp64_queue, tmp_path, monkeypatch, adaptive
):
    """Verify native ``fmm2dpy.bhfmm2d`` adapter with ``backend=None`` end-to-end."""
    q, level = 4, 3 if adaptive else 4
    pts_np, _, tree, trav = _build_mesh(
        fp64_queue, dim=2, q=q, level=level, adaptive=adaptive
    )
    f_np, u_ex = _exact_gaussian("biharmonic", 2, pts_np, alpha=14.0)
    tbl = _get_tbl(tmp_path, f"bh_nat_{int(adaptive)}.sqlite", fp64_queue, 2, "Biharmonic", q)
    monkeypatch.setitem(sys.modules, "fmm2dpy", SimpleNamespace(bhfmm2d=_mock_bhfmm2d))

    solver_nat = make_flatiron_fmm_solver(fp64_queue, tree, trav, "biharmonic", tbl)
    assert solver_nat.backend_scale == pytest.approx(1.0 / (8.0 * np.pi), rel=1e-13)
    u_nat = solver_nat.evaluate(f_np)
    u_sc = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "biharmonic", tbl, backend=_mock_bfmm2d
    ).evaluate(f_np)
    assert np.linalg.norm(u_nat - u_sc) / np.linalg.norm(u_sc) < 1e-13
    assert np.linalg.norm(u_nat - u_ex) / np.linalg.norm(u_ex) < 2e-2

    if not adaptive:
        solver_nd1 = FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "biharmonic", tbl,
            backend=make_bhfmm2d_scalar_adapter(_mock_bhfmm2d_nd1_only),
        )
        assert solver_nd1.backend_scale == pytest.approx(1.0 / (8.0 * np.pi), rel=1e-13)
        assert np.linalg.norm(solver_nd1.evaluate(f_np) - u_sc) / np.linalg.norm(u_sc) < 1e-13

        rng = np.random.default_rng(7)
        pts_sh = rng.uniform(-1.0, 1.0, (2, 32)) + np.array([[1234.5], [-678.9]])
        q_rand = rng.standard_normal(32)
        got = make_bhfmm2d_scalar_adapter(_mock_bhfmm2d)(
            eps=1e-12, sources=pts_sh, charges=q_rand, pg=1
        )
        ref = _mock_bfmm2d(eps=1e-12, sources=pts_sh, charges=q_rand, pg=1).pot
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_flatiron_2d_biharmonic_calibration_rejects_wrong_kernel(
    fp64_queue, tmp_path, monkeypatch
):
    """Multi-displacement calibration rejects non-(r^2 log r) or contaminated kernels."""
    _, _, tree, trav = _build_mesh(fp64_queue, dim=2, q=3, level=2)
    tbl_bih = _get_tbl(
        tmp_path, "bh_neg.sqlite", fp64_queue, 2, "Biharmonic", 3, reg=12, rad=25
    )

    def _contam_log(*, eps, sources, charges, pg=1):
        return SimpleNamespace(
            pot=_mock_bfmm2d(eps=eps, sources=sources, charges=charges, pg=pg).pot
            + 0.05 * _mock_lfmm2d(eps=eps, sources=sources, charges=charges, pg=pg).pot,
            ier=0,
        )

    def _contam_const(*, eps, sources, charges, pg=1):
        n = sources.shape[1]
        return SimpleNamespace(
            pot=_mock_bfmm2d(eps=eps, sources=sources, charges=charges, pg=pg).pot
            + 0.05 * ((np.ones((n, n)) - np.eye(n)) @ charges), ier=0,
        )

    def _contam_aniso(*, eps, sources, charges, pg=1):
        z = sources[0] + 1j * sources[1]
        zdis = z[:, None] - z[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            aniso = np.real(zdis / np.conj(zdis))
        np.fill_diagonal(aniso, 0.0)
        return SimpleNamespace(
            pot=_mock_bfmm2d(eps=eps, sources=sources, charges=charges, pg=pg).pot
            + 0.05 * (aniso @ charges), ier=0,
        )

    for bad_be in (_mock_lfmm2d, _contam_log, _contam_const, _contam_aniso):
        with pytest.raises(ValueError, match="multi-displacement"):
            FlatironFMMVolumeSolver(
                fp64_queue, tree, trav, "biharmonic", tbl_bih, backend=bad_be
            )

    def _bh_err(*, eps, sources, charges=None, pg=1, nd=1):
        _ = eps, pg
        ns = sources.shape[1]
        return SimpleNamespace(
            pot=np.zeros((ns,) if nd == 1 else (nd, ns), np.complex128), ier=7
        )

    monkeypatch.setitem(sys.modules, "fmm2dpy", SimpleNamespace(bhfmm2d=_bh_err))
    with pytest.raises(RuntimeError, match="ier=7"):
        FlatironFMMVolumeSolver(fp64_queue, tree, trav, "biharmonic", tbl_bih)


@pytest.mark.parametrize(("dim", "q", "level", "mock_fn"), [
    (2, 3, 3, _mock_stfmm2d), (3, 2, 3, _mock_stfmm3d),
])
def test_flatiron_stokes_2d_and_3d_matches_sumpy(
    fp64_queue, tmp_path, dim, q, level, mock_fn
):
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=dim, q=q, level=level)
    env = np.exp(-10.0 * np.sum(pts_np * pts_np, axis=0))
    f_vec = np.stack([(1.0 + 0.5 * a + pts_np[a]) * env for a in range(dim)], axis=0)
    leaf_lev = int(np.max(tree.box_levels.get(fp64_queue)))
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"st{dim}d.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=10 if dim == 2 else 6,
        radial_quad_order=21 if dim == 2 else 11,
    )
    stokes_knls, stokes_tables = {}, {}
    for i in range(dim):
        for j in range(i, dim):
            knl_ij = _fixed(sk.StokesletKernel(dim, i, j), (i, j), mu=1.0)
            stokes_knls[(i, j)] = knl_ij
            stokes_tables[(i, j)] = tm.get_table(
                dim, repr(knl_ij), q, sumpy_knl=knl_ij,
                source_box_level=leaf_lev, queue=fp64_queue, build_config=cfg,
            )[0]
    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "stokes", stokes_tables, backend=mock_fn
    )
    assert solver.stokes_sign == -1.0
    u_flat = solver.evaluate(f_vec)
    assert u_flat.shape == (dim, pts_np.shape[1])

    spec, u_ref = resolve_kernel("stokes"), np.zeros_like(u_flat)
    for i in range(dim):
        for j in range(dim):
            key = (min(i, j), max(i, j))
            u_ref[i] += _exact_list1_plus_direct_far(
                fp64_queue, tree, trav, stokes_knls[key], stokes_tables[key], q,
                f_vec[j], w_np,
                lambda dx, _i=i, _j=j: -spec.fundamental_solution_numpy(
                    dx.T, dim=dim, param=1.0, diag_tol_sq=0.0
                )[:, _i, _j],
            )
    assert np.linalg.norm(u_flat - u_ref) / np.linalg.norm(u_ref) < 1e-13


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
    pts, _, tree, trav = _build_mesh(fp64_queue, dim=dim, q=q, level=level)
    mu, alpha = 1.7, 12.0
    r2 = np.sum(pts * pts, axis=0)
    psi = np.exp(-alpha * r2)
    lap = (4 * alpha**2 * r2 - 2 * (dim + 2) * alpha) * psi
    u, f = np.zeros_like(pts), np.zeros_like(pts)
    u[0], u[1] = -2 * alpha * pts[1] * psi, 2 * alpha * pts[0] * psi
    f[0], f[1] = -2 * alpha * mu * pts[1] * lap, 2 * alpha * mu * pts[0] * lap

    with NearFieldInteractionTableManager(
        str(tmp_path / "nft.sqlite"), root_extent=2.0, progress_bar=False
    ) as tm:
        tables = stokes_near_field_tables(tm, dim, q, mu=mu)
        assert sorted(tables) == [(i, j) for i in range(dim) for j in range(i, dim)]
        assert all(t.provenance_method == "recipe" for t in tables.values())
        _, recomputed = tm.get_table(
            dim, repr(tables[0, 1].integral_knl), q, sumpy_knl=tables[0, 1].integral_knl
        )
        assert not recomputed

    kw = {} if backend is None else {"backend": backend}
    solver = make_flatiron_fmm_solver(
        fp64_queue, tree, trav, "stokes", tables, mu=mu, **kw
    )
    assert solver.stokes_sign == -1.0
    assert np.linalg.norm(solver.evaluate(f) - u) / np.linalg.norm(u) < bar


def test_flatiron_validation_and_missing_package_error(fp64_queue, tmp_path, monkeypatch):
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=2, q=3, level=2)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "val.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=12, radial_quad_order=25
    )
    tbl = tm.get_table(2, "Laplace", 3, queue=fp64_queue, build_config=cfg)[0]
    tbl_bih = tm.get_table(2, "Biharmonic", 3, queue=fp64_queue, build_config=cfg)[0]

    for knl, kw, pat in (
        ("yukawa", {"backend": _mock_lfmm2d}, "Unsupported Flatiron FMM"),
        ("helmholtz", {"backend": _mock_hfmm2d}, "helmholtz_k"),
        ("laplace", {"eps": -1.0, "backend": _mock_lfmm2d}, "eps"),
        ("laplace", {"backend": _mock_lfmm2d, "backend_scale": "invalid"}, "backend_scale"),
        ("laplace", {"backend": _mock_lfmm2d, "potential_kind": 2}, "kernel_exterior_normalizers"),
    ):
        with pytest.raises(ValueError, match=pat):
            FlatironFMMVolumeSolver(fp64_queue, tree, trav, knl, tbl, **kw)

    real_import = builtins.__import__
    def _block(name, *a, **k):
        if name in ("fmm2dpy", "finufft"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _block)
    with pytest.raises(ImportError, match="pip install fmm2dpy"):
        FlatironFMMVolumeSolver(fp64_queue, tree, trav, "laplace", tbl)
    with pytest.raises(ImportError, match="pip install finufft"):
        make_finufft_smooth_backend(2, lambda k: np.ones(k.shape[1]), n_modes=8, domain_extent=2.0)
    with pytest.raises(ImportError, match="pip install fmm2dpy"):
        FlatironFMMVolumeSolver(fp64_queue, tree, trav, "biharmonic", tbl_bih)

    monkeypatch.setattr(builtins, "__import__", real_import)
    monkeypatch.setitem(sys.modules, "fmm2dpy", SimpleNamespace(lfmm2d=_mock_lfmm2d))
    with pytest.raises(ImportError, match="bhfmm2d"):
        FlatironFMMVolumeSolver(fp64_queue, tree, trav, "biharmonic", tbl_bih)

    with pytest.raises(RuntimeError, match="ier=4"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "laplace", tbl,
            backend=lambda *, eps, sources, charges, pg=1: SimpleNamespace(
                pot=np.zeros_like(charges), ier=4
            ),
        )

    solver = FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, "laplace", tbl, backend=_mock_lfmm2d
    )
    f_test = np.ones(pts_np.shape[1], dtype=np.float64)
    np.testing.assert_allclose(
        solver.evaluate(f_test, weights=w_np), solver.evaluate(f_test), rtol=1e-14, atol=1e-14
    )
    with pytest.raises(ValueError, match="canonical leaf Gauss-Legendre"):
        solver.evaluate(f_test, weights=w_np * 1.1)


def test_flatiron_provenance_and_stokes_edge_cases(fp64_queue, tmp_path):
    """Verify table provenance (#13), Stokes sign error (#12), and (1,dim,N) squeeze (#14)."""
    pts_np, _, tree, trav = _build_mesh(fp64_queue, dim=2, q=3, level=2)
    leaf_lev = int(np.max(tree.box_levels.get(fp64_queue)))
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=10, radial_quad_order=21
    )
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "prov.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl_h = _get_tbl(
        tmp_path, "prov_c.sqlite", fp64_queue, 2, "Helmholtz", 3, reg=10, rad=21,
        dtype=np.complex128, sumpy_knl=sk.HelmholtzKernel(2),
        source_box_level=leaf_lev, k=1.5,
    )
    with pytest.raises(ValueError, match="parameter k="):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "helmholtz", tbl_h, helmholtz_k=2.5, backend=_mock_hfmm2d
        )

    tbl_lap = tm.get_table(2, "Laplace", 3, queue=fp64_queue, build_config=cfg)[0]
    with pytest.raises(ValueError, match="kernel family"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "biharmonic", tbl_lap, backend=_mock_bfmm2d
        )

    tbl_tag = tm.get_table(
        2, "custom-laplace", 3, sumpy_knl=sk.LaplaceKernel(2),
        queue=fp64_queue, build_config=cfg,
    )[0]
    assert FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, "laplace", tbl_tag, backend=_mock_lfmm2d
    ).kernel_name == "laplace"

    tbl_direct = copy.copy(tbl_lap)
    tbl_direct._table_cache_request_kernel_type = None
    tbl_direct.integral_knl, tbl_direct.kernel_func = sk.LaplaceKernel(2), None
    assert FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, "laplace", tbl_direct, backend=_mock_lfmm2d
    ).kernel_name == "laplace"

    st_tbls = {}
    for i in range(2):
        for j in range(i, 2):
            knl_ij = _fixed(sk.StokesletKernel(2, i, j), (i, j), mu=1.0)
            st_tbls[(i, j)] = tm.get_table(
                2, repr(knl_ij), 3, sumpy_knl=knl_ij, source_box_level=leaf_lev,
                queue=fp64_queue, build_config=cfg,
            )[0]

    s2d = FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, "stokes", st_tbls, backend=_mock_stfmm2d
    )
    s3d_out = FlatironFMMVolumeSolver(
        fp64_queue, tree, trav, "stokes", st_tbls,
        backend=lambda **kw: SimpleNamespace(pot=_mock_stfmm2d(**kw).pot[None, :, :], ier=0),
    )
    f_vec = np.ones((2, pts_np.shape[1]), dtype=np.float64)
    np.testing.assert_allclose(s3d_out.evaluate(f_vec), s2d.evaluate(f_vec), rtol=1e-14, atol=1e-14)

    for patch_kf in (None, lambda x, y: 123.456):
        bad = dict(st_tbls)
        bad[(0, 0)] = copy.copy(st_tbls[(0, 0)])
        bad[(0, 0)].kernel_func = patch_kf
        with pytest.raises(ValueError, match="stokes_sign"):
            FlatironFMMVolumeSolver(fp64_queue, tree, trav, "stokes", bad, backend=_mock_stfmm2d)

    swapped = {(0, 0): st_tbls[(0, 0)], (0, 1): st_tbls[(0, 0)],
               (1, 0): st_tbls[(0, 0)], (1, 1): st_tbls[(1, 1)]}
    with pytest.raises(ValueError, match="component \\(0, 1\\)"):
        FlatironFMMVolumeSolver(fp64_queue, tree, trav, "stokes", swapped, backend=_mock_stfmm2d)

    with pytest.raises(ValueError, match="mu=2.5"):
        FlatironFMMVolumeSolver(
            fp64_queue, tree, trav, "stokes", st_tbls, mu=2.5,
            stokes_sign=-1.0, backend=_mock_stfmm2d,
        )


def test_bhfmm2d_adapter_rejects_legacy_fmm2dpy_005_single_channel_api():
    """Legacy fmm2dpy 0.0.5 (nd, N) bhfmm2d raises NotImplementedError."""
    def _legacy_005(*, eps, sources, charges=None, pg=0, nd=1):
        _ = eps, pg
        assert charges is not None and charges.shape == (nd, sources.shape[1])
        return SimpleNamespace(pot=np.zeros((nd, sources.shape[1]), np.complex128), ier=0)

    adapter = make_bhfmm2d_scalar_adapter(_legacy_005)
    pts = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 1.5]])
    with pytest.raises(NotImplementedError, match="fmm2dpy 0.0.5"):
        adapter(eps=1e-10, sources=pts, charges=np.array([1.0, 0.0, 0.0]), pg=1)


def test_finufft_smooth_backend_hook_exact_fourier_convolution():
    """Verify ``make_finufft_smooth_backend`` via an exact direct-DFT mock."""
    class _MockFinufft:
        @staticmethod
        def nufft2d1(x, y, c, n_modes, isign=-1, eps=1e-12):
            _ = eps
            kx, ky = (np.arange(m) - m // 2 for m in n_modes)
            return (np.exp(1j * isign * kx[:, None] * x) * c) @ np.exp(
                1j * isign * ky[:, None] * y
            ).T

        @staticmethod
        def nufft2d2(x, y, f_hat, isign=+1, eps=1e-12):
            _ = eps
            kx, ky = (np.arange(m) - m // 2 for m in f_hat.shape)
            return np.einsum(
                "ab,an,bn->n", f_hat, np.exp(1j * isign * kx[:, None] * x),
                np.exp(1j * isign * ky[:, None] * y),
            )

    L, sigma = 2.0 * np.pi, 0.4
    backend = make_finufft_smooth_backend(
        2, lambda k: np.exp(-0.5 * sigma**2 * np.sum(k * k, axis=0)),
        n_modes=16, domain_extent=L, finufft_module=_MockFinufft,
    )
    rng = np.random.default_rng(12)
    pts, charges = rng.uniform(0.0, L, (2, 25)), rng.standard_normal(25)
    got = backend(sources=pts, charges=charges)
    assert got.shape == (25,)
    k1 = np.arange(16) - 8
    kx, ky = np.meshgrid(k1, k1, indexing="ij")
    hat = np.exp(-0.5 * sigma**2 * (kx**2 + ky**2)) / (L**2)
    phase = np.exp(1j * (kx.ravel()[:, None] * pts[0] + ky.ravel()[:, None] * pts[1]))
    ref = (hat.ravel() * (phase.conj() @ charges)) @ phase
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(not _HAS_FMM2DPY, reason="fmm2dpy not installed")
def test_live_fmm2dpy_laplace_volume_solve(fp64_queue, tmp_path):
    pts_np, _, tree, trav = _build_mesh(fp64_queue, dim=2, q=4, level=3)
    f_np, u_ex = _exact_gaussian("laplace", 2, pts_np)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "live_fmm2d.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl = tm.get_table(2, "Laplace", 4, queue=fp64_queue)[0]
    u = make_flatiron_fmm_solver(fp64_queue, tree, trav, "laplace", tbl, eps=1e-10).evaluate(f_np)
    assert np.linalg.norm(u - u_ex) / np.linalg.norm(u_ex) < 2e-4


@pytest.mark.skipif(
    not _HAS_FMM2DPY_BHFMM2D, reason="fmm2dpy with bhfmm2d not installed"
)
def test_live_fmm2dpy_biharmonic_volume_solve(fp64_queue, tmp_path):
    pts_np, _, tree, trav = _build_mesh(fp64_queue, dim=2, q=4, level=3)
    f_np, u_ex = _exact_gaussian("biharmonic", 2, pts_np, alpha=14.0)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "live_fmm2d_bh.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl = tm.get_table(2, "Biharmonic", 4, queue=fp64_queue)[0]
    solver = make_flatiron_fmm_solver(fp64_queue, tree, trav, "biharmonic", tbl, eps=1e-10)
    assert solver.backend_scale == pytest.approx(1.0 / (8.0 * np.pi), rel=1e-8)
    assert np.linalg.norm(solver.evaluate(f_np) - u_ex) / np.linalg.norm(u_ex) < 2e-2


@pytest.mark.skipif(not _HAS_FMM3DPY, reason="fmm3dpy not installed")
def test_live_fmm3dpy_laplace_volume_solve(fp64_queue, tmp_path):
    pts_np, _, tree, trav = _build_mesh(fp64_queue, dim=3, q=3, level=2)
    f_np, u_ex = _exact_gaussian("laplace", 3, pts_np)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "live_fmm3d.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl = tm.get_table(3, "Laplace", 3, queue=fp64_queue)[0]
    u = make_flatiron_fmm_solver(fp64_queue, tree, trav, "laplace", tbl, eps=1e-10).evaluate(f_np)
    assert np.linalg.norm(u - u_ex) / np.linalg.norm(u_ex) < 5e-3
