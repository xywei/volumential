# SPDX-License-Identifier: MIT
"""Tests for the optional Flatiron ``pydmk`` backend and DMK benchmark reference."""

from __future__ import annotations

import builtins
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import k0
import sumpy.kernel as sk

from volumential.dmk import (
    DMKBoxTreeSolver,
    DMKComparisonResult,
    LaplaceDMKKernel,
    PYDMK_KERNEL_IDS,
    PyDMKParticleSolver,
    PyDMKVolumeSolver,
    YukawaDMKKernel,
    compare_with_pydmk,
    make_pydmk_volume_solver,
    make_volume_dmk_solver,
    select_dmk_parameters,
)
from volumential.dmk.pydmk_backend import _load_pydmk_routine
from volumential.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.nearfield_potential_table import DuffyBuildConfig
from volumential.table_manager import NearFieldInteractionTableManager


try:
    _load_pydmk_routine("pdmk")
    _HAS_PYDMK = True
except ImportError:
    _HAS_PYDMK = False


# ---------------------------------------------------------------------------
# Exact direct-sum mock mimicking Flatiron pydmk.pdmk
# ---------------------------------------------------------------------------


def _mock_pdmk(*, sources, charges, ikernel, eps=1e-9, beta=None, iperiod=0, ifpgh=1):
    """Exact free-space direct sum mimicking ``pydmk.pdmk`` across ikernel in {0, 1, 2}."""
    _ = eps, iperiod, ifpgh
    dim = sources.shape[0]
    d = sources[:, :, None] - sources[:, None, :]
    r2 = np.sum(d * d, axis=0)
    r = np.sqrt(r2)
    with np.errstate(divide="ignore", invalid="ignore"):
        if ikernel == 0:
            assert beta is not None and beta > 0.0
            # Unnormalized Yukawa: K_0(beta*r) in 2D, exp(-beta*r)/r in 3D
            mat = k0(beta * r) if dim == 2 else np.exp(-beta * r) / r
        elif ikernel == 1:
            # Unnormalized Laplace: log(r) in 2D, 1/r in 3D
            mat = np.log(r) if dim == 2 else 1.0 / r
        elif ikernel == 2:
            # Unnormalized sqrt-Laplace: 1/r in 2D, 1/r^2 in 3D
            mat = 1.0 / r if dim == 2 else 1.0 / r2
        else:
            raise ValueError(f"Unsupported ikernel={ikernel}")
    np.fill_diagonal(mat, 0.0)
    return SimpleNamespace(pot=mat @ charges)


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


def _exact_gaussian(dim: int, pts: np.ndarray, *, alpha: float = 20.0, lam: float = 0.0):
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-alpha * r2)
    f = (2.0 * dim * alpha - 4.0 * (alpha**2) * r2 + lam * lam) * u
    return f, u


# ---------------------------------------------------------------------------
# Unit tests: PyDMKParticleSolver, kernel mapping, bdmk hook, error handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kernel", "dim", "lam", "expected_ikernel", "expected_scale"),
    [
        ("yukawa", 2, 1.8, 0, 1.0 / (2.0 * np.pi)),
        ("yukawa", 3, 1.8, 0, 1.0 / (4.0 * np.pi)),
        ("laplace", 2, None, 1, -1.0 / (2.0 * np.pi)),
        ("laplace", 3, None, 1, 1.0 / (4.0 * np.pi)),
        ("sqrt_laplace", 2, None, 2, 1.0 / (2.0 * np.pi)),
        ("sqrt_laplace", 3, None, 2, 1.0 / (2.0 * np.pi * np.pi)),
    ],
)
def test_pydmk_particle_solver_kernels_and_scaling(
    kernel, dim, lam, expected_ikernel, expected_scale
):
    assert PYDMK_KERNEL_IDS[kernel] == expected_ikernel
    solver = PyDMKParticleSolver(
        kernel, dim=dim, lam=lam, eps=1e-10, backend=_mock_pdmk
    )
    assert solver.ikernel == expected_ikernel
    assert solver.backend_scale == pytest.approx(expected_scale, rel=1e-13)

    rng = np.random.default_rng(42 + dim + expected_ikernel)
    pts = rng.uniform(-0.8, 0.8, size=(dim, 24))
    chg = rng.standard_normal(24)
    got = solver.evaluate(pts, chg)
    ref = expected_scale * _mock_pdmk(
        sources=pts, charges=chg, ikernel=expected_ikernel, beta=lam
    ).pot
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)


def test_pydmk_bdmk_hook_and_validation(monkeypatch):
    seen = {}

    def _mock_bdmk(tree_data, **kwargs):
        seen["tree_data"] = tree_data
        seen["kwargs"] = kwargs
        return np.array([1.0, 2.0])

    ps = PyDMKParticleSolver(
        YukawaDMKKernel(3, lam=2.5),
        eps=1e-8,
        backend=_mock_pdmk,
        bdmk_backend=_mock_bdmk,
    )
    res = ps.evaluate_box_source("dummy_tree")
    np.testing.assert_array_equal(res, [1.0, 2.0])
    assert seen["kwargs"] == {"ikernel": 0, "eps": 1e-8, "beta": 2.5}

    with pytest.raises(ValueError, match="Unsupported pydmk kernel"):
        PyDMKParticleSolver("helmholtz", dim=2, backend=_mock_pdmk)
    with pytest.raises(ValueError, match="lam must be finite and positive"):
        PyDMKParticleSolver("yukawa", dim=2, lam=0.0, backend=_mock_pdmk)
    with pytest.raises(ValueError, match="eps"):
        PyDMKParticleSolver("laplace", dim=2, eps=0.0, backend=_mock_pdmk)

    real_import = builtins.__import__

    def _block_pydmk(name, *args, **kwargs):
        if name in ("pydmk", "dmk"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_pydmk)
    with pytest.raises(ImportError, match="flatironinstitute/dmk"):
        PyDMKParticleSolver("laplace", dim=3)


def test_pydmk_official_10arg_dmk_signature_and_iperiod():
    """Exercise official Flatiron dmk 1.0.0 10-arg pdmk signature (#4) & iperiod (#5)."""
    seen_calls: list[dict] = []

    def _official_pdmk(
        comm, params, n_src, r_src, charge, normal, n_trg, r_trg, pot_src, pot_trg
    ):
        _ = normal, n_trg, r_trg, pot_trg
        assert comm is None
        assert r_src.flags.c_contiguous
        assert r_src.shape == (n_src * params.n_dim,)
        assert params.eval_src == 1
        assert params.n_per_leaf > 0
        assert charge.shape == (n_src,)
        assert pot_src.shape == (n_src,)
        r_2d = r_src.reshape(n_src, params.n_dim).T
        if n_src == 2:
            # Calibration probe points must lie strictly inside [0, 1)^dim
            assert np.all(r_2d >= 0.0) and np.all(r_2d < 1.0)
        seen_calls.append({
            "dim": params.n_dim,
            "kernel": params.kernel,
            "fparam": params.fparam,
            "iperiod": params.iperiod,
            "n_src": n_src,
        })
        out = _mock_pdmk(
            sources=r_2d,
            charges=charge,
            ikernel=params.kernel,
            eps=params.eps,
            beta=params.fparam,
            iperiod=params.iperiod,
        ).pot
        pot_src[:] = out
        return 0

    # Test Laplace, Yukawa, and sqrt_laplace through the 10-argument signature
    for knl, dim, lam in [("laplace", 2, None), ("yukawa", 3, 1.7), ("sqrt_laplace", 2, None)]:
        solver = PyDMKParticleSolver(
            knl, dim=dim, lam=lam, eps=1e-10, backend=_official_pdmk
        )
        rng = np.random.default_rng(7 + dim)
        pts = rng.uniform(-0.8, 0.8, size=(dim, 12))
        chg = rng.standard_normal(12)
        got = solver.evaluate(pts, chg)
        ref = PyDMKParticleSolver(
            knl, dim=dim, lam=lam, eps=1e-10, backend=_mock_pdmk
        ).evaluate(pts, chg)
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)
    assert any(c["kernel"] == 0 and c["fparam"] == 1.7 for c in seen_calls)

    # Nonzero status code from official 10-arg signature raises RuntimeError
    def _official_pdmk_fail(
        comm, params, n_src, r_src, charge, normal, n_trg, r_trg, pot_src, pot_trg
    ):
        _ = comm, params, n_src, r_src, charge, normal, n_trg, r_trg, pot_src, pot_trg
        return 2

    with pytest.raises(RuntimeError, match="nonzero status 2"):
        PyDMKParticleSolver("laplace", dim=2, backend=_official_pdmk_fail)

    # Positional retry must preserve iperiod when supported and reject nonzero iperiod otherwise (#5)
    seen_iperiod: list[int] = []

    def _positional_with_iperiod(sources, charges, *, ikernel, eps, iperiod=0, beta=None):
        seen_iperiod.append(iperiod)
        return _mock_pdmk(
            sources=sources, charges=charges, ikernel=ikernel, eps=eps, beta=beta
        ).pot

    ps_per = PyDMKParticleSolver(
        "laplace", dim=2, iperiod=1, backend=_positional_with_iperiod
    )
    assert ps_per.backend_scale == pytest.approx(-1.0 / (2.0 * np.pi), rel=1e-13)
    assert seen_iperiod and all(v == 1 for v in seen_iperiod)

    def _positional_no_iperiod(sources, charges, *, ikernel, eps, beta=None):
        return _mock_pdmk(
            sources=sources, charges=charges, ikernel=ikernel, eps=eps, beta=beta
        ).pot

    # iperiod=0 succeeds via positional retry
    ps_free = PyDMKParticleSolver(
        "laplace", dim=2, iperiod=0, backend=_positional_no_iperiod
    )
    assert ps_free.backend_scale == pytest.approx(-1.0 / (2.0 * np.pi), rel=1e-13)

    # iperiod=1 must NOT silently fall back to free-space mode
    with pytest.raises(ValueError, match="does not accept 'iperiod'"):
        PyDMKParticleSolver(
            "laplace", dim=2, iperiod=1, backend=_positional_no_iperiod
        )


def test_pydmk_volume_table_provenance_and_weights_validation(fp64_queue, tmp_path):
    """Reject mismatched Yukawa lam (#6) and non-canonical explicit weights (#7)."""
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=2, q=3, level=2)
    leaf_lev = int(np.max(tree.box_levels.get(fp64_queue)))
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_pydmk_val.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=10, radial_quad_order=21
    )
    tbl_yuk_16, _ = tm.get_table(
        2,
        "Yukawa",
        3,
        sumpy_knl=sk.YukawaKernel(2),
        source_box_level=leaf_lev,
        lam=1.6,
        queue=fp64_queue,
        build_config=cfg,
    )
    tbl_lap, _ = tm.get_table(2, "Laplace", 3, queue=fp64_queue, build_config=cfg)

    # Mismatched Yukawa lam rejected (#6)
    with pytest.raises(ValueError, match="parameter lam="):
        PyDMKVolumeSolver(
            fp64_queue,
            tree,
            trav,
            YukawaDMKKernel(2, lam=2.4),
            tbl_yuk_16,
            backend=_mock_pdmk,
        )

    # Mismatched kernel family rejected (#6)
    with pytest.raises(ValueError, match="kernel family"):
        PyDMKVolumeSolver(
            fp64_queue,
            tree,
            trav,
            YukawaDMKKernel(2, lam=1.6),
            tbl_lap,
            backend=_mock_pdmk,
        )

    # Canonical explicit weights accepted; non-canonical weights rejected (#7)
    vol = PyDMKVolumeSolver(
        fp64_queue, tree, trav, LaplaceDMKKernel(2), tbl_lap, backend=_mock_pdmk
    )
    f_test = np.ones(pts_np.shape[1], dtype=np.float64)
    u_default = vol.evaluate(f_test)
    u_explicit = vol.evaluate(f_test, weights=w_np)
    np.testing.assert_allclose(u_explicit, u_default, rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="canonical leaf Gauss-Legendre"):
        vol.evaluate(f_test, weights=w_np * 0.9)


# ---------------------------------------------------------------------------
# End-to-end volume-potential accuracy & comparison with Volumential Loopy DMK
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "kernel_name", "q", "level", "adaptive"),
    [
        (2, "laplace", 4, 4, False),
        (2, "laplace", 4, 3, True),
        (3, "laplace", 3, 3, False),
        (2, "yukawa", 4, 4, False),
        (3, "yukawa", 3, 3, False),
    ],
)
def test_pydmk_volume_solver_and_compare_with_loopy_dmk(
    fp64_queue, tmp_path, dim, kernel_name, q, level, adaptive
):
    lam = 1.6 if kernel_name == "yukawa" else 0.0
    pts_np, w_np, tree, trav = _build_mesh(
        fp64_queue, dim=dim, q=q, level=level, adaptive=adaptive
    )
    f_np, u_ex = _exact_gaussian(
        dim, pts_np, alpha=(12.0 if dim == 2 else 8.0), lam=lam
    )

    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_pydmk_{kernel_name}_{dim}d_{int(adaptive)}.sqlite"),
        root_extent=2.0,
        queue=fp64_queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=10 if dim == 2 else 6,
        radial_quad_order=25 if dim == 2 else 15,
    )

    if kernel_name == "laplace":
        dmk_knl = LaplaceDMKKernel(dim)
        tbl, _ = tm.get_table(dim, "Laplace", q, queue=fp64_queue, build_config=cfg)
    else:
        dmk_knl = YukawaDMKKernel(dim, lam=lam)
        sknl = sk.YukawaKernel(dim)
        leaf_lev = int(np.max(tree.box_levels.get(fp64_queue)))
        tbl, _ = tm.get_table(
            dim,
            "Yukawa",
            q,
            sumpy_knl=sknl,
            source_box_level=leaf_lev,
            lam=lam,
            queue=fp64_queue,
            build_config=cfg,
        )

    vol_dmk = make_volume_dmk_solver(
        fp64_queue, tree, trav, dmk_knl, tbl, eps=1e-9, quad_order=q
    )
    pydmk_vol = make_pydmk_volume_solver(
        fp64_queue,
        tree,
        trav,
        dmk_knl,
        tbl,
        eps=1e-9,
        quad_order=q,
        backend=_mock_pdmk,
    )
    assert isinstance(pydmk_vol, PyDMKVolumeSolver)

    cmp_res = compare_with_pydmk(
        vol_dmk, pydmk_vol, f_np, weights=w_np, n_warmup=1, n_runs=2
    )
    assert isinstance(cmp_res, DMKComparisonResult)
    assert cmp_res.volumential_time_s > 0.0
    assert cmp_res.pydmk_time_s > 0.0
    assert cmp_res.speedup > 0.0
    assert cmp_res.rel_l2_error < 1e-7, (
        f"{dim}D {kernel_name} (adaptive={adaptive}) Loopy DMK vs pydmk "
        f"rel_l2={cmp_res.rel_l2_error:.3e}"
    )
    assert cmp_res.rel_linf_error < 1e-6, (
        f"{dim}D {kernel_name} (adaptive={adaptive}) Loopy DMK vs pydmk "
        f"rel_linf={cmp_res.rel_linf_error:.3e}"
    )

    # Check both against exact analytic Gaussian solution
    exact_tol = 2e-3 if dim == 2 else 5e-2
    err_ex = np.linalg.norm(cmp_res.pydmk_pot - u_ex) / np.linalg.norm(u_ex)
    assert err_ex < exact_tol, f"{dim}D {kernel_name} vs exact Gaussian err={err_ex:.3e}"


def test_compare_with_pydmk_particle_mode(fp64_queue):
    """Cross-check particle-mode Loopy DMKBoxTreeSolver against PyDMKParticleSolver."""
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=2, q=3, level=3)
    rng = np.random.default_rng(123)
    charges = rng.standard_normal(pts_np.shape[1]) * w_np
    dmk_knl = LaplaceDMKKernel(2)
    max_lev = int(np.max(tree.box_levels.get(fp64_queue)))
    plan = select_dmk_parameters(2, dmk_knl, float(tree.root_extent), max_lev, eps=1e-9)
    loopy_dmk = DMKBoxTreeSolver(fp64_queue, tree, dmk_knl, plan, trav=trav, q_order=3)
    pydmk_pt = PyDMKParticleSolver("laplace", dim=2, eps=1e-9, backend=_mock_pdmk)

    cmp_res = compare_with_pydmk(loopy_dmk, pydmk_pt, charges, n_warmup=1, n_runs=2)
    assert cmp_res.rel_l2_error < 1e-7
    assert cmp_res.rel_linf_error < 1e-6


@pytest.mark.skipif(not _HAS_PYDMK, reason="pydmk not installed")
def test_live_pydmk_laplace_cross_check(fp64_queue, tmp_path):
    pts_np, w_np, tree, trav = _build_mesh(fp64_queue, dim=2, q=4, level=3)
    f_np, u_ex = _exact_gaussian(2, pts_np, alpha=20.0)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_live_pydmk.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl, _ = tm.get_table(2, "Laplace", 4, queue=fp64_queue)
    dmk_knl = LaplaceDMKKernel(2)
    vol_dmk = make_volume_dmk_solver(fp64_queue, tree, trav, dmk_knl, tbl, eps=1e-9)
    pydmk_vol = make_pydmk_volume_solver(fp64_queue, tree, trav, dmk_knl, tbl, eps=1e-9)
    cmp_res = compare_with_pydmk(vol_dmk, pydmk_vol, f_np, weights=w_np, n_warmup=1, n_runs=2)
    assert cmp_res.rel_l2_error < 1e-7
    assert np.linalg.norm(cmp_res.pydmk_pot - u_ex) / np.linalg.norm(u_ex) < 5e-4
