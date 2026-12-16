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
    PersistentPDMKTree,
    PyDMKParticleSolver,
    PyDMKVolumeSolver,
    StokesDMKKernel,
    YukawaDMKKernel,
    compare_with_pydmk,
    make_pydmk_volume_solver,
    make_volume_dmk_solver,
    select_dmk_parameters,
)
from volumential.dmk.pydmk_backend import _load_pydmk_routine
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.table import DuffyBuildConfig
from volumential.tables.cache import NearFieldInteractionTableManager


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


# ---------------------------------------------------------------------------
# Flatiron dmk 1.0.0 upgrades: unit-box rescaling, persistent tree, GPU, grad,
# and 3D vector/dipole kernels
# ---------------------------------------------------------------------------


def _eval_direct_dmk10(
    *,
    sources: np.ndarray,
    charges: np.ndarray,
    normals: np.ndarray | None,
    ikernel: int,
    eval_src: int,
    beta: float | None = None,
) -> np.ndarray:
    """Exact direct evaluator mimicking Flatiron ``dmk`` 1.0.0 conventions.

    Returns a flat interleaved 1D array matching ``pot_src`` in ``dmk.pdmk``.
    """
    from scipy.special import k1

    dim, n_src = sources.shape
    # dx[:, i, j] = x_i - x_j
    dx = sources[:, :, None] - sources[:, None, :]
    r2 = np.sum(dx * dx, axis=0)
    r = np.sqrt(r2)

    if ikernel in (0, 1, 2):
        chg = charges.reshape(n_src)
        with np.errstate(divide="ignore", invalid="ignore"):
            if ikernel == 0:
                assert beta is not None and beta > 0.0
                if dim == 2:
                    g = k0(beta * r)
                    # d/dr K_0(beta r) = -beta K_1(beta r)
                    dg_over_r = -beta * k1(beta * r) / r
                else:
                    exp_br = np.exp(-beta * r)
                    g = exp_br / r
                    dg_over_r = -exp_br * (1.0 + beta * r) / (r2 * r)
            elif ikernel == 1:
                if dim == 2:
                    g = np.log(r)
                    dg_over_r = 1.0 / r2
                else:
                    g = 1.0 / r
                    dg_over_r = -1.0 / (r2 * r)
            elif dim == 2:
                g = 1.0 / r
                dg_over_r = -1.0 / (r2 * r)
            else:
                g = 1.0 / r2
                dg_over_r = -2.0 / (r2 * r2)
        np.fill_diagonal(g, 0.0)
        pot = g @ chg
        if eval_src == 1:
            return pot
        assert eval_src == 2
        np.fill_diagonal(dg_over_r, 0.0)
        grad = np.einsum("aij,ij,j->ai", dx, dg_over_r, chg)
        packed = np.empty((n_src, 1 + dim), dtype=np.float64)
        packed[:, 0] = pot
        packed[:, 1:] = grad.T
        return packed.ravel()

    assert dim == 3
    vec_chg = charges.reshape(n_src, 3).T  # (3, n_src)
    with np.errstate(divide="ignore", invalid="ignore"):
        if ikernel == 3:
            # Unnormalized 3D Stokeslet: (I/r + dx dx^T / r^3) f
            inv_r = 1.0 / r
            inv_r3 = 1.0 / (r2 * r)
            np.fill_diagonal(inv_r, 0.0)
            np.fill_diagonal(inv_r3, 0.0)
            dot_df = np.einsum("aij,aj->ij", dx, vec_chg)
            vel = np.einsum("ij,aj->ai", inv_r, vec_chg) + np.einsum(
                "aij,ij->ai", dx, inv_r3 * dot_df
            )
            return np.ascontiguousarray(vel.T, dtype=np.float64).ravel()

        if ikernel == 4:
            # Unnormalized 3D Stresslet: (dx.q)(dx.n) dx / r^5
            assert normals is not None
            vec_nrm = normals.reshape(n_src, 3).T
            inv_r5 = 1.0 / (r2 * r2 * r)
            np.fill_diagonal(inv_r5, 0.0)
            dot_dq = np.einsum("aij,aj->ij", dx, vec_chg)
            dot_dn = np.einsum("aij,aj->ij", dx, vec_nrm)
            vel = np.einsum("aij,ij->ai", dx, inv_r5 * dot_dq * dot_dn)
            return np.ascontiguousarray(vel.T, dtype=np.float64).ravel()

        if ikernel == 5:
            # Unnormalized 3D Laplace dipole: (dx . mu) / r^3
            inv_r3 = 1.0 / (r2 * r)
            inv_r5 = 1.0 / (r2 * r2 * r)
            np.fill_diagonal(inv_r3, 0.0)
            np.fill_diagonal(inv_r5, 0.0)
            dot_dmu = np.einsum("aij,aj->ij", dx, vec_chg)
            pot = np.sum(dot_dmu * inv_r3, axis=1)
            if eval_src == 1:
                return pot
            assert eval_src == 2
            # grad_x ((dx . mu)/r^3) = mu / r^3 - 3 (dx . mu) dx / r^5
            grad = np.einsum("ij,aj->ai", inv_r3, vec_chg) - 3.0 * np.einsum(
                "aij,ij->ai", dx, dot_dmu * inv_r5
            )
            packed = np.empty((n_src, 4), dtype=np.float64)
            packed[:, 0] = pot
            packed[:, 1:] = grad.T
            return packed.ravel()

    raise ValueError(f"Unsupported ikernel={ikernel}")


def _make_strict_unit_box_official_pdmk(records: list[dict] | None = None):
    """Build an official 10-arg ``pdmk`` mock asserting ``r_src`` in ``[0, 1)^d``."""

    def _strict_pdmk(
        comm, params, n_src, r_src, charge, normal, n_trg, r_trg, pot_src, pot_trg
    ):
        _ = n_trg, r_trg, pot_trg
        assert comm is None
        assert r_src.flags.c_contiguous
        r_2d = r_src.reshape(n_src, params.n_dim).T
        assert np.all(r_2d >= 0.0) and np.all(r_2d < 1.0), (
            f"dmk 1.0.0 requires all particle coords in [0, 1)^d; "
            f"got min={r_2d.min(axis=1)}, max={r_2d.max(axis=1)}"
        )
        if records is not None:
            records.append(
                {
                    "n_dim": int(params.n_dim),
                    "kernel": int(params.kernel),
                    "eval_src": int(params.eval_src),
                    "eval_path": int(params.eval_path),
                    "gpu_device_id": int(params.gpu_device_id),
                    "fparam": params.fparam,
                    "n_src": int(n_src),
                }
            )
        pot_src[:] = _eval_direct_dmk10(
            sources=r_2d,
            charges=charge,
            normals=normal,
            ikernel=int(params.kernel),
            eval_src=int(params.eval_src),
            beta=params.fparam,
        )
        return 0

    return _strict_pdmk


@pytest.mark.parametrize(
    ("kernel_name", "dim", "lam", "lo", "hi"),
    [
        ("laplace", 2, None, -2.5, 1.5),
        ("laplace", 3, None, -1.0, 3.0),
        ("yukawa", 2, 1.75, -2.5, 1.5),
        ("yukawa", 3, 1.4, -1.0, 3.0),
        ("sqrt_laplace", 2, None, -2.0, 2.5),
        ("sqrt_laplace", 3, None, -1.5, 2.5),
    ],
)
def test_pydmk_unit_box_rescaling_and_grad_on_non_unit_domains(
    kernel_name, dim, lam, lo, hi
):
    """Exact unit-box ``[0, 1)^d`` coordinate & kernel rescaling for pot + grad."""
    records: list[dict] = []
    strict_pdmk = _make_strict_unit_box_official_pdmk(records)

    solver = PyDMKParticleSolver(
        kernel_name,
        dim=dim,
        lam=lam,
        eps=1e-10,
        ifgrad=True,
        backend=strict_pdmk,
    )
    rng = np.random.default_rng(100 + dim + PYDMK_KERNEL_IDS[kernel_name])
    pts = rng.uniform(lo, hi, size=(dim, 16))
    chg = rng.standard_normal(16)

    pot, grad = solver.evaluate_with_grad(pts, chg)
    pot_only = solver.evaluate(pts, chg)
    np.testing.assert_allclose(pot_only, pot, rtol=1e-13, atol=1e-14)

    # Exact physical reference evaluated directly on unscaled physical coords
    raw_ref = _eval_direct_dmk10(
        sources=pts,
        charges=chg,
        normals=None,
        ikernel=PYDMK_KERNEL_IDS[kernel_name],
        eval_src=2,
        beta=lam,
    ).reshape(16, 1 + dim)
    pot_ref = solver.backend_scale * raw_ref[:, 0]
    grad_ref = solver.backend_scale * raw_ref[:, 1:].T

    np.testing.assert_allclose(pot, pot_ref, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(grad, grad_ref, rtol=1e-12, atol=1e-13)
    assert any(r["eval_src"] == 2 and r["n_src"] == 16 for r in records)


def test_pydmk_persistent_tree_reuse_particle_and_volume(fp64_queue, tmp_path):
    """Verify ``pdmk_tree_create`` / ``update_charges`` / ``eval`` / ``destroy``."""
    counts = {"create": 0, "update": 0, "eval": 0, "destroy": 0}
    trees: dict[int, dict] = {}
    next_id = 1

    def _tree_create(comm, params, n_src, r_src, charge, normal, n_trg, r_trg):
        nonlocal next_id
        _ = comm, n_trg, r_trg
        r_2d = r_src.reshape(n_src, params.n_dim).T.copy()
        assert np.all(r_2d >= 0.0) and np.all(r_2d < 1.0)
        tid = next_id
        next_id += 1
        counts["create"] += 1
        trees[tid] = {
            "params": params,
            "n_src": int(n_src),
            "r_2d": r_2d,
            "charge": np.array(charge, dtype=np.float64, copy=True),
            "normal": None if normal is None else np.array(normal, dtype=np.float64, copy=True),
        }
        return tid

    def _tree_update(handle, charge, normal):
        assert handle in trees
        counts["update"] += 1
        trees[handle]["charge"] = np.array(charge, dtype=np.float64, copy=True)
        trees[handle]["normal"] = (
            None if normal is None else np.array(normal, dtype=np.float64, copy=True)
        )
        return 0

    def _tree_eval(handle, pot_src, pot_trg):
        _ = pot_trg
        assert handle in trees
        counts["eval"] += 1
        st = trees[handle]
        p = st["params"]
        pot_src[:] = _eval_direct_dmk10(
            sources=st["r_2d"],
            charges=st["charge"],
            normals=st["normal"],
            ikernel=int(p.kernel),
            eval_src=int(p.eval_src),
            beta=p.fparam,
        )
        return 0

    def _tree_destroy(handle):
        assert handle in trees
        counts["destroy"] += 1
        del trees[handle]

    tree_ns = SimpleNamespace(
        pdmk_tree_create=_tree_create,
        pdmk_tree_update_charges=_tree_update,
        pdmk_tree_eval=_tree_eval,
        pdmk_tree_destroy=_tree_destroy,
    )
    strict_pdmk = _make_strict_unit_box_official_pdmk()

    # 1. Particle solver with persistent tree on off-center 2D Laplace domain
    ps = PyDMKParticleSolver(
        "laplace", dim=2, eps=1e-10, backend=strict_pdmk, tree_api=tree_ns
    )
    assert ps.has_tree_api
    rng = np.random.default_rng(77)
    pts = rng.uniform(-2.0, 2.0, size=(2, 14))
    c1 = rng.standard_normal(14)
    c2 = rng.standard_normal(14)

    with ps.create_tree(pts, ifgrad=True) as ptree:
        assert isinstance(ptree, PersistentPDMKTree)
        assert not ptree.is_closed
        u1, g1 = ptree.evaluate_with_grad(c1)
        u2 = ptree.evaluate(c2)
        u1_ref, g1_ref = ps.evaluate_with_grad(pts, c1)
        u2_ref = ps.evaluate(pts, c2)
        np.testing.assert_allclose(u1, u1_ref, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(g1, g1_ref, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(u2, u2_ref, rtol=1e-12, atol=1e-13)
    assert ptree.is_closed
    assert counts == {"create": 1, "update": 2, "eval": 2, "destroy": 1}

    # 2. PyDMKVolumeSolver builds persistent tree once and reuses across solves
    pts_np, _, tree, trav = _build_mesh(fp64_queue, dim=2, q=3, level=2)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_pydmk_tree_reuse.sqlite"),
        root_extent=2.0,
        queue=fp64_queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=10, radial_quad_order=21
    )
    tbl, _ = tm.get_table(2, "Laplace", 3, queue=fp64_queue, build_config=cfg)

    with make_pydmk_volume_solver(
        fp64_queue,
        tree,
        trav,
        LaplaceDMKKernel(2),
        tbl,
        eps=1e-9,
        quad_order=3,
        reuse_tree=True,
        backend=strict_pdmk,
        tree_api=tree_ns,
    ) as vol_solver:
        f1 = np.ones(pts_np.shape[1], dtype=np.float64)
        f2 = np.cos(pts_np[0]) * np.sin(pts_np[1])
        v1 = vol_solver.evaluate(f1)
        v2 = vol_solver.evaluate(f2)
        # Reference one-shot solver without tree reuse
        ref_solver = make_pydmk_volume_solver(
            fp64_queue,
            tree,
            trav,
            LaplaceDMKKernel(2),
            tbl,
            eps=1e-9,
            quad_order=3,
            reuse_tree=False,
            backend=strict_pdmk,
        )
        np.testing.assert_allclose(v1, ref_solver.evaluate(f1), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(v2, ref_solver.evaluate(f2), rtol=1e-12, atol=1e-13)

    # Volume solver created 1 persistent tree, ran 2 solves, destroyed on exit
    assert counts == {"create": 2, "update": 4, "eval": 4, "destroy": 2}


def test_pydmk_gpu_eval_path_and_3d_vector_dipole_kernels():
    """Verify ``eval_path='gpu'``, ``gpu_device_id``, and 3D vector/dipole kernels."""
    assert PYDMK_KERNEL_IDS == {
        "yukawa": 0,
        "laplace": 1,
        "sqrt_laplace": 2,
        "stokeslet": 3,
        "stresslet": 4,
        "laplace_dipole": 5,
    }

    # 1. eval_path="gpu" passes EvalPath.GPU (1) and gpu_device_id on 3D free-space scalar
    records: list[dict] = []
    strict_pdmk = _make_strict_unit_box_official_pdmk(records)
    ps_gpu = PyDMKParticleSolver(
        "laplace",
        dim=3,
        eps=1e-8,
        eval_path="gpu",
        gpu_device_id=2,
        backend=strict_pdmk,
    )
    rng = np.random.default_rng(55)
    pts3 = rng.uniform(-1.5, 2.0, size=(3, 10))
    chg3 = rng.standard_normal(10)
    out_gpu = ps_gpu.evaluate(pts3, chg3)
    gpu_solve_recs = [r for r in records if r["n_src"] == 10]
    assert len(gpu_solve_recs) == 1
    assert gpu_solve_recs[0]["eval_path"] == 1
    assert gpu_solve_recs[0]["gpu_device_id"] == 2
    out_cpu = PyDMKParticleSolver(
        "laplace", dim=3, eps=1e-8, eval_path="cpu", backend=strict_pdmk
    ).evaluate(pts3, chg3)
    np.testing.assert_allclose(out_gpu, out_cpu, rtol=1e-13, atol=1e-14)

    # GPU validation errors: 2D, periodic, and non-scalar kernels rejected
    with pytest.raises(ValueError, match="only supported in 3D"):
        PyDMKParticleSolver("laplace", dim=2, eval_path="gpu", backend=strict_pdmk)
    with pytest.raises(ValueError, match="non-periodic"):
        PyDMKParticleSolver(
            "laplace", dim=3, iperiod=1, eval_path="gpu", backend=strict_pdmk
        )
    with pytest.raises(ValueError, match="scalar kernel"):
        PyDMKParticleSolver("stokeslet", dim=3, eval_path="gpu", backend=strict_pdmk)

    # 2. 3D-only validation for stokeslet, stresslet, laplace_dipole
    for knl_3d in ("stokeslet", "stresslet", "laplace_dipole"):
        with pytest.raises(ValueError, match="only supported in 3D"):
            PyDMKParticleSolver(knl_3d, dim=2, backend=strict_pdmk)
    with pytest.raises(ValueError, match="only supported in 3D"):
        PyDMKParticleSolver(StokesDMKKernel(2), backend=strict_pdmk)

    # 3. Stokeslet, Stresslet, and Laplace dipole evaluation + unit-box rescaling
    vec_q = rng.standard_normal((3, 10))
    vec_n = rng.standard_normal((3, 10))

    stokes_solver = PyDMKParticleSolver(StokesDMKKernel(3), backend=strict_pdmk)
    assert stokes_solver.ikernel == 3
    vel_stokes = stokes_solver.evaluate(pts3, vec_q)
    ref_stokes = (
        stokes_solver.backend_scale
        * _eval_direct_dmk10(
            sources=pts3,
            charges=np.ascontiguousarray(vec_q.T).ravel(),
            normals=None,
            ikernel=3,
            eval_src=3,
        ).reshape(10, 3).T
    )
    np.testing.assert_allclose(vel_stokes, ref_stokes, rtol=1e-12, atol=1e-13)

    stress_solver = PyDMKParticleSolver("stresslet", backend=strict_pdmk)
    assert stress_solver.ikernel == 4
    vel_stress = stress_solver.evaluate(pts3, vec_q, normals=vec_n)
    ref_stress = (
        stress_solver.backend_scale
        * _eval_direct_dmk10(
            sources=pts3,
            charges=np.ascontiguousarray(vec_q.T).ravel(),
            normals=np.ascontiguousarray(vec_n.T).ravel(),
            ikernel=4,
            eval_src=3,
        ).reshape(10, 3).T
    )
    np.testing.assert_allclose(vel_stress, ref_stress, rtol=1e-12, atol=1e-13)

    dip_solver = PyDMKParticleSolver("laplace_dipole", ifgrad=True, backend=strict_pdmk)
    assert dip_solver.ikernel == 5
    pot_dip, grad_dip = dip_solver.evaluate_with_grad(pts3, vec_q)
    ref_dip = (
        dip_solver.backend_scale
        * _eval_direct_dmk10(
            sources=pts3,
            charges=np.ascontiguousarray(vec_q.T).ravel(),
            normals=None,
            ikernel=5,
            eval_src=2,
        ).reshape(10, 4)
    )
    np.testing.assert_allclose(pot_dip, ref_dip[:, 0], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(grad_dip, ref_dip[:, 1:].T, rtol=1e-12, atol=1e-13)


def test_pydmk_periodic_wrapping_and_large_offset_rescaling():
    """Verify periodic modulo-1 wrapping (#13) and large-offset precision (#14)."""
    from volumential.dmk.pydmk_backend import _rescale_to_unit_box

    # 1. Periodic mode wraps modulo 1 without rescaling the periodic box length
    seen_periodic_r: list[np.ndarray] = []

    def _periodic_pdmk(
        comm, params, n_src, r_src, charge, normal, n_trg, r_trg, pot_src, pot_trg
    ):
        _ = comm, normal, n_trg, r_trg, pot_trg
        r_2d = r_src.reshape(n_src, params.n_dim).T
        assert np.all(r_2d >= 0.0) and np.all(r_2d < 1.0)
        seen_periodic_r.append(r_2d.copy())
        # Periodic minimum-image distance kernel on [0, 1)^dim
        dx = r_2d[:, :, None] - r_2d[:, None, :]
        dx -= np.rint(dx)
        r = np.sqrt(np.sum(dx * dx, axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            mat = np.log(r)
        np.fill_diagonal(mat, 0.0)
        pot_src[:] = mat @ charge
        return 0

    ps_per = PyDMKParticleSolver(
        "laplace", dim=2, iperiod=1, eps=1e-10, backend=_periodic_pdmk
    )
    pts_base = np.array([[0.25, 0.625], [0.25, 0.625]], dtype=np.float64)
    pts_shifted = np.array([[0.875, 1.25], [0.875, 1.25]], dtype=np.float64)
    chg = np.array([1.3, -0.7], dtype=np.float64)

    u_base = ps_per.evaluate(pts_base, chg)
    u_shifted = ps_per.evaluate(pts_shifted, chg)
    np.testing.assert_allclose(u_shifted, u_base, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(
        seen_periodic_r[-1], np.array([[0.875, 0.25], [0.875, 0.25]]), atol=1e-15
    )

    # 2. Large shared coordinate offset (~2**52) stays strictly inside (0, 1)^d
    base_off = float(2**52)
    pts_huge = np.array(
        [
            [base_off + 1.0, base_off + 10001.0, base_off + 4001.0],
            [base_off + 1.0, base_off + 10001.0, base_off + 7001.0],
        ],
        dtype=np.float64,
    )
    scaled, _, scale_l = _rescale_to_unit_box(pts_huge)
    assert np.all(scaled > 0.0) and np.all(scaled < 1.0)
    assert scale_l == pytest.approx(10000.0 * (1.0 + 1e-4), rel=1e-14)

    strict_pdmk = _make_strict_unit_box_official_pdmk()
    ps_huge = PyDMKParticleSolver("laplace", dim=2, backend=strict_pdmk)
    chg3 = np.array([1.0, -0.4, 0.8], dtype=np.float64)
    u_huge = ps_huge.evaluate(pts_huge, chg3)
    u_local = ps_huge.evaluate(pts_huge - base_off, chg3)
    np.testing.assert_allclose(u_huge, u_local, rtol=1e-12, atol=1e-13)


def test_pydmk_square_grad_threading_positional_fallback_and_tree_rescale():
    """Verify square grad (#15), tree lock (#16), pos-only (#17), create_tree (#18)."""
    from concurrent.futures import ThreadPoolExecutor
    import time

    from volumential.dmk.pydmk_backend import _extract_pydmk_pot_and_grad

    # 1. Square (dim=2, n_src=2) component-first grad is NOT erroneously transposed
    asym_grad = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    pot_in = np.array([10.0, 20.0], dtype=np.float64)
    pot_out, grad_out = _extract_pydmk_pot_and_grad(
        SimpleNamespace(pot=pot_in, grad=asym_grad), dim=2, n_src=2
    )
    np.testing.assert_array_equal(pot_out, pot_in)
    np.testing.assert_array_equal(grad_out, asym_grad)

    # 2. PersistentPDMKTree thread safety: concurrent evaluates cannot mix charges
    shared_state: dict[str, np.ndarray] = {}

    def _t_create(comm, params, n_src, r_src, charge, normal, n_trg, r_trg):
        _ = comm, params, n_src, normal, n_trg, r_trg
        shared_state["r"] = r_src.copy()
        shared_state["c"] = np.array(charge, dtype=np.float64, copy=True)
        return 1

    def _t_update(handle, charge, normal):
        _ = handle, normal
        shared_state["c"] = np.array(charge, dtype=np.float64, copy=True)
        time.sleep(0.01)
        return 0

    def _t_eval(handle, pot_src, pot_trg):
        _ = handle, pot_trg
        pot_src[:] = 3.0 * shared_state["c"]
        return 0

    def _t_destroy(handle):
        _ = handle
        shared_state.clear()

    lock_tree_api = SimpleNamespace(
        pdmk_tree_create=_t_create,
        pdmk_tree_update_charges=_t_update,
        pdmk_tree_eval=_t_eval,
        pdmk_tree_destroy=_t_destroy,
    )
    strict_pdmk = _make_strict_unit_box_official_pdmk()
    ps_lock = PyDMKParticleSolver(
        "laplace",
        dim=2,
        backend=strict_pdmk,
        tree_api=lock_tree_api,
        backend_scale=1.0,
    )
    pts_u = np.array([[0.2, 0.6, 0.8], [0.3, 0.5, 0.7]], dtype=np.float64)
    with ps_lock.create_tree(pts_u) as ptree:
        charge_vecs = [
            np.full(3, float(k + 1), dtype=np.float64) for k in range(8)
        ]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(ptree.evaluate, charge_vecs))
        for c_vec, got in zip(charge_vecs, results, strict=True):
            np.testing.assert_allclose(got, 3.0 * c_vec, rtol=1e-14, atol=1e-14)

    # 3. Positional-only legacy callable preserves ifpgh=2 and normals (#17)
    seen_pos: list[dict] = []

    def _pos_only_pdmk(
        sources, charges, /, *, ikernel, eps, ifpgh=1, normals=None, beta=None, iperiod=0
    ):
        _ = eps, beta, iperiod
        seen_pos.append({"ikernel": ikernel, "ifpgh": ifpgh, "has_normals": normals is not None})
        n_src = sources.shape[1]
        if ikernel == 1:
            packed = _eval_direct_dmk10(
                sources=sources,
                charges=charges,
                normals=None,
                ikernel=1,
                eval_src=ifpgh,
            )
            if ifpgh == 2:
                arr = packed.reshape(n_src, 1 + sources.shape[0])
                return SimpleNamespace(pot=arr[:, 0], grad=arr[:, 1:].T)
            return SimpleNamespace(pot=packed)
        assert ikernel == 4 and normals is not None
        vel = _eval_direct_dmk10(
            sources=sources,
            charges=np.ascontiguousarray(charges.T).ravel(),
            normals=np.ascontiguousarray(normals.T).ravel(),
            ikernel=4,
            eval_src=3,
        ).reshape(n_src, 3).T
        return SimpleNamespace(pot=vel)

    ps_pos_grad = PyDMKParticleSolver(
        "laplace", dim=2, ifgrad=True, backend=_pos_only_pdmk
    )
    rng = np.random.default_rng(91)
    pts2 = rng.uniform(-0.5, 0.5, size=(2, 6))
    chg2 = rng.standard_normal(6)
    pot_g, grad_g = ps_pos_grad.evaluate_with_grad(pts2, chg2)
    assert any(c["ikernel"] == 1 and c["ifpgh"] == 2 for c in seen_pos)
    ref_g = _eval_direct_dmk10(
        sources=pts2, charges=chg2, normals=None, ikernel=1, eval_src=2
    ).reshape(6, 3)
    np.testing.assert_allclose(pot_g, ps_pos_grad.backend_scale * ref_g[:, 0], rtol=1e-13)
    np.testing.assert_allclose(grad_g, ps_pos_grad.backend_scale * ref_g[:, 1:].T, rtol=1e-13)

    ps_pos_stress = PyDMKParticleSolver("stresslet", backend=_pos_only_pdmk)
    pts3 = rng.uniform(-0.5, 0.5, size=(3, 5))
    q3 = rng.standard_normal((3, 5))
    n3 = rng.standard_normal((3, 5))
    vel_s = ps_pos_stress.evaluate(pts3, q3, normals=n3)
    assert any(c["ikernel"] == 4 and c["has_normals"] for c in seen_pos)
    ref_s = (
        ps_pos_stress.backend_scale
        * _eval_direct_dmk10(
            sources=pts3,
            charges=np.ascontiguousarray(q3.T).ravel(),
            normals=np.ascontiguousarray(n3.T).ravel(),
            ikernel=4,
            eval_src=3,
        ).reshape(5, 3).T
    )
    np.testing.assert_allclose(vel_s, ref_s, rtol=1e-13)

    # 4. create_tree honors rescale_to_unit_box=False on injected tree_api (#18)
    captured_tree_init: dict[str, object] = {}

    def _cap_create(comm, params, n_src, r_src, charge, normal, n_trg, r_trg):
        _ = comm, charge, normal, n_trg, r_trg
        captured_tree_init["r_2d"] = r_src.reshape(n_src, params.n_dim).T.copy()
        captured_tree_init["fparam"] = params.fparam
        return 7

    cap_api = SimpleNamespace(
        pdmk_tree_create=_cap_create,
        pdmk_tree_update_charges=lambda h, c, n: 0,
        pdmk_tree_eval=lambda h, ps, pt: 0,
        pdmk_tree_destroy=lambda h: None,
    )
    ps_no_rescale = PyDMKParticleSolver(
        "yukawa",
        dim=2,
        lam=1.9,
        rescale_to_unit_box=False,
        backend=_mock_pdmk,
        tree_api=cap_api,
    )
    pts_out = np.array([[-2.0, 2.5], [-1.5, 3.0]], dtype=np.float64)
    with ps_no_rescale.create_tree(pts_out) as pt_nr:
        assert pt_nr.scale_l == 1.0
        np.testing.assert_allclose(captured_tree_init["r_2d"], pts_out, atol=1e-15)
        assert captured_tree_init["fparam"] == pytest.approx(1.9)

    # Simulate non-injected (native) tree_api with rescale_to_unit_box=False
    ps_no_rescale._tree_api_injected = False
    with pytest.raises(ValueError, match=r"\[0, 1\)\^dim"):
        ps_no_rescale.create_tree(pts_out)
