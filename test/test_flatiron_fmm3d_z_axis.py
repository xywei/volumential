# SPDX-License-Identifier: MIT
"""Tests for the FMM3D 3D Laplace z-axis ``pg=2`` / ``pgt=2`` workaround."""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import sumpy.kernel as sk

from volumential.fmm.flatiron import (
    _FMM3D_LAPLACE_PG2_EPS_THRESHOLD,
    FlatironFMMVolumeSolver,
    _call_fmm3d_laplace,
    _resolve_fmm3d_laplace_pg,
    make_flatiron_fmm_solver,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager


def _build_mesh(queue, *, dim: int, q: int, level: int):
    a, b = -1.0, 1.0
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q, level, a=a, b=b, queue=queue)
    q_pts, q_w, tree, trav = build_geometry_info(
        queue.context, queue, dim, q, mesh, a=a, b=b
    )
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)
    return pts_np, w_np, tree, trav


def _direct_laplace3d_pot(sources: np.ndarray, charges: np.ndarray) -> np.ndarray:
    d = sources[:, :, None] - sources[:, None, :]
    r = np.sqrt(np.sum(d * d, axis=0))
    with np.errstate(divide="ignore"):
        mat = 1.0 / (4.0 * np.pi * r)
    np.fill_diagonal(mat, 0.0)
    return mat @ charges


def _direct_laplace2d_pot(sources: np.ndarray, charges: np.ndarray) -> np.ndarray:
    dx = sources[0, :, None] - sources[0, None, :]
    dy = sources[1, :, None] - sources[1, None, :]
    r = np.hypot(dx, dy)
    with np.errstate(divide="ignore"):
        mat = np.log(r)
    np.fill_diagonal(mat, 0.0)
    return mat @ charges


def _direct_helmholtz3d_pot(
    sources: np.ndarray, charges: np.ndarray, zk: complex
) -> np.ndarray:
    d = sources[:, :, None] - sources[:, None, :]
    r = np.sqrt(np.sum(d * d, axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        mat = np.exp(1j * zk * r) / (4.0 * np.pi * r)
    np.fill_diagonal(mat, 0.0)
    return mat @ charges


def _build_z_axis_probe_cloud():
    """Construct a clustered 3D point cloud with probes near vertical z-lines.

    The bounding box is ``[-1, 1]^3`` (enforced by two zero-charge corner
    points).  A dense far cluster with positive charges creates a strong
    transverse gradient across the opposite octant, while zero-charge filler
    points force FMM3D to subdivide that octant into level-2/3 boxes.  Probes
    are placed at sideways offsets of ``1e-9`` to ``1e-7`` box widths from the
    vertical ``z``-lines through those box centers.
    """
    rng = np.random.default_rng(12345)
    corners = np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)

    n_far = 800
    src_far = np.vstack(
        [
            rng.uniform(-0.45, -0.05, n_far),
            rng.uniform(0.05, 0.45, n_far),
            rng.uniform(0.05, 0.45, n_far),
        ]
    )
    chg_far = rng.uniform(0.5, 1.5, n_far)

    n_near = 600
    src_near = np.vstack(
        [
            rng.uniform(0.52, 0.98, n_near),
            rng.uniform(0.02, 0.48, n_near),
            rng.uniform(0.02, 0.48, n_near),
        ]
    )
    chg_near = np.zeros(n_near, dtype=np.float64)

    probes_list = []
    for xc, yc, zc, h in (
        (0.75, 0.25, 0.25, 0.5),
        (0.625, 0.125, 0.375, 0.25),
        (0.625, 0.375, 0.375, 0.25),
    ):
        for rel_d in (1e-9, 3e-9, 1e-8, 3e-8, 1e-7):
            d = rel_d * h
            for dz in (0.2 * h, 0.45 * h, -0.45 * h):
                probes_list.append([xc + d, yc, zc + dz])
    probes = np.asfortranarray(np.array(probes_list, dtype=np.float64).T)

    src_base = np.asfortranarray(np.hstack([corners, src_far, src_near]))
    chg_base = np.concatenate([np.zeros(2, dtype=np.float64), chg_far, chg_near])

    sources_all = np.asfortranarray(np.hstack([src_base, probes]))
    charges_all = np.concatenate(
        [chg_base, np.zeros(probes.shape[1], dtype=np.float64)]
    )

    # Exact direct sum at every probe point (only src_far has nonzero charge)
    ref = np.empty(probes.shape[1], dtype=np.float64)
    for k in range(probes.shape[1]):
        diff = probes[:, k : k + 1] - src_far
        r = np.sqrt(np.sum(diff * diff, axis=0))
        ref[k] = np.sum(chg_far / r) / (4.0 * np.pi)

    return src_base, chg_base, probes, sources_all, charges_all, ref


@pytest.mark.parametrize(
    ("eps", "pg", "pgt", "expected"),
    [
        # Below threshold: upgrade 1 -> 2, preserve 0, 2, 3
        (1e-12, 1, 0, (2, 0)),
        (1e-10, 1, 0, (2, 0)),
        (1e-9, 0, 1, (0, 2)),
        (math.nextafter(_FMM3D_LAPLACE_PG2_EPS_THRESHOLD, 0.0), 1, 1, (2, 2)),
        (1e-10, 0, 0, (0, 0)),
        (1e-10, 2, 2, (2, 2)),
        (1e-10, 3, 3, (3, 3)),
        # At or above threshold: keep potential-only flags as 1
        (_FMM3D_LAPLACE_PG2_EPS_THRESHOLD, 1, 0, (1, 0)),
        (_FMM3D_LAPLACE_PG2_EPS_THRESHOLD, 0, 1, (0, 1)),
        (_FMM3D_LAPLACE_PG2_EPS_THRESHOLD, 1, 1, (1, 1)),
        (1e-7, 1, 1, (1, 1)),
        (1e-6, 1, 0, (1, 0)),
    ],
)
def test_resolve_fmm3d_laplace_pg_threshold_and_flags(eps, pg, pgt, expected):
    assert _resolve_fmm3d_laplace_pg(eps, pg=pg, pgt=pgt) == expected


def test_call_fmm3d_laplace_routes_pg_and_pgt_with_mock():
    calls: list[dict[str, object]] = []

    def _spy_lfmm3d(**kwargs):
        calls.append(kwargs)
        n_src = kwargs["sources"].shape[1]
        pot = np.zeros(n_src, dtype=np.float64) if kwargs.get("pg", 0) >= 1 else None
        grad = (
            np.zeros((3, n_src), dtype=np.float64)
            if kwargs.get("pg", 0) >= 2
            else None
        )
        targs = kwargs.get("targets")
        pottarg = (
            np.zeros(targs.shape[1], dtype=np.float64)
            if targs is not None and kwargs.get("pgt", 0) >= 1
            else None
        )
        gradtarg = (
            np.zeros((3, targs.shape[1]), dtype=np.float64)
            if targs is not None and kwargs.get("pgt", 0) >= 2
            else None
        )
        return SimpleNamespace(
            pot=pot, grad=grad, pottarg=pottarg, gradtarg=gradtarg, ier=0
        )

    src = np.asfortranarray(np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]))
    chg = np.array([1.0, -1.0], dtype=np.float64)
    trg = np.asfortranarray(np.array([[0.5], [0.2], [0.1]]))

    # Sources-only calls
    _call_fmm3d_laplace(_spy_lfmm3d, eps=1e-10, sources=src, charges=chg, pg=1)
    assert calls[-1]["pg"] == 2
    assert "targets" not in calls[-1]
    assert "pgt" not in calls[-1]

    _call_fmm3d_laplace(_spy_lfmm3d, eps=1e-8, sources=src, charges=chg, pg=1)
    assert calls[-1]["pg"] == 1
    assert "pgt" not in calls[-1]

    # Separate-target calls
    _call_fmm3d_laplace(
        _spy_lfmm3d, eps=1e-10, sources=src, charges=chg, targets=trg, pg=0, pgt=1
    )
    assert calls[-1]["pg"] == 0
    assert calls[-1]["pgt"] == 2

    _call_fmm3d_laplace(
        _spy_lfmm3d, eps=1e-10, sources=src, charges=chg, targets=trg, pg=1, pgt=1
    )
    assert calls[-1]["pg"] == 2
    assert calls[-1]["pgt"] == 2

    _call_fmm3d_laplace(
        _spy_lfmm3d, eps=1e-8, sources=src, charges=chg, targets=trg, pg=0, pgt=1
    )
    assert calls[-1]["pg"] == 0
    assert calls[-1]["pgt"] == 1


def test_flatiron_solver_3d_laplace_pg2_routing_mocked(
    fp64_queue, tmp_path, monkeypatch
):
    """Verify 3D Laplace routes to ``pg=2`` iff ``eps < 1e-8``."""
    pts_np, _, tree, trav = _build_mesh(fp64_queue, dim=3, q=2, level=2)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_zaxis.sqlite"),
        root_extent=2.0,
        queue=fp64_queue,
    )
    tbl, _ = tm.get_table(3, "Laplace", 2, queue=fp64_queue)
    f_np = np.exp(-6.0 * np.sum(pts_np * pts_np, axis=0))

    for eps, expected_pg in (
        (1e-12, 2),
        (1e-10, 2),
        (9.9e-9, 2),
        (1e-8, 1),
        (1e-7, 1),
    ):
        seen_pg: list[int] = []

        def _spy_lfmm3d(*, eps, sources, charges, pg=1, _seen=seen_pg):
            _ = eps
            _seen.append(pg)
            pot = _direct_laplace3d_pot(sources, charges)
            # Return a dummy gradient when pg == 2 to confirm it is discarded
            grad = (
                np.full((3, sources.shape[1]), 12345.0, dtype=np.float64)
                if pg == 2
                else None
            )
            return SimpleNamespace(pot=pot, grad=grad, ier=0)

        # Test through the default fmm3dpy loader path (backend=None)
        monkeypatch.setitem(
            sys.modules, "fmm3dpy", SimpleNamespace(lfmm3d=_spy_lfmm3d)
        )
        solver = make_flatiron_fmm_solver(
            fp64_queue, tree, trav, sk.LaplaceKernel(3), tbl, eps=eps
        )
        assert solver.backend_scale == pytest.approx(1.0, rel=1e-14)
        u = solver.evaluate(f_np)
        assert u.shape == (pts_np.shape[1],)
        assert np.all(np.isfinite(u))
        assert len(seen_pg) >= 2
        assert all(flag == expected_pg for flag in seen_pg)


def test_flatiron_solver_non_3d_laplace_keeps_pg1_below_threshold(
    fp64_queue, tmp_path
):
    """2D Laplace and 3D Helmholtz keep ``pg=1`` even when ``eps < 1e-8``."""
    # 2D Laplace at eps=1e-12 -> pg=1
    pts2, _, tree2, trav2 = _build_mesh(fp64_queue, dim=2, q=2, level=2)
    tm2 = NearFieldInteractionTableManager(
        str(tmp_path / "nft_l2d_pg1.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl2, _ = tm2.get_table(2, "Laplace", 2, queue=fp64_queue)
    seen_2d: list[int] = []

    def _spy_lfmm2d(*, eps, sources, charges, pg=1):
        _ = eps
        seen_2d.append(pg)
        return SimpleNamespace(pot=_direct_laplace2d_pot(sources, charges), ier=0)

    solver2 = FlatironFMMVolumeSolver(
        fp64_queue, tree2, trav2, "laplace", tbl2, eps=1e-12, backend=_spy_lfmm2d
    )
    solver2.evaluate(np.ones(pts2.shape[1], dtype=np.float64))
    assert seen_2d and all(flag == 1 for flag in seen_2d)

    # 3D Helmholtz at eps=1e-12 -> pg=1
    pts3, _, tree3, trav3 = _build_mesh(fp64_queue, dim=3, q=2, level=2)
    leaf_lev = int(np.max(tree3.box_levels.get(fp64_queue)))
    tm3 = NearFieldInteractionTableManager(
        str(tmp_path / "nft_h3d_pg1.sqlite"),
        root_extent=2.0,
        dtype=np.complex128,
        queue=fp64_queue,
    )
    knl_h = sk.HelmholtzKernel(3)
    tbl3, _ = tm3.get_table(
        3,
        "Helmholtz",
        2,
        sumpy_knl=knl_h,
        source_box_level=leaf_lev,
        k=1.5,
        queue=fp64_queue,
    )
    seen_h3: list[int] = []

    def _spy_hfmm3d(*, eps, zk, sources, charges, pg=1):
        _ = eps
        seen_h3.append(pg)
        return SimpleNamespace(
            pot=_direct_helmholtz3d_pot(sources, charges, zk), ier=0
        )

    solver3 = FlatironFMMVolumeSolver(
        fp64_queue,
        tree3,
        trav3,
        knl_h,
        tbl3,
        eps=1e-12,
        helmholtz_k=1.5,
        backend=_spy_hfmm3d,
    )
    solver3.evaluate(np.ones(pts3.shape[1], dtype=np.complex128))
    assert seen_h3 and all(flag == 1 for flag in seen_h3)


def test_live_fmm3d_laplace_z_axis_accuracy_sources_and_targets(
    fp64_queue, tmp_path
):
    """Live ``fmm3dpy`` test for targets 1e-9..1e-7 box widths off z-lines."""
    fmm3dpy = pytest.importorskip("fmm3dpy")

    src_base, chg_base, probes, sources_all, charges_all, ref = (
        _build_z_axis_probe_cloud()
    )
    max_ref = float(np.max(np.abs(ref)))
    probe_slice = slice(sources_all.shape[1] - probes.shape[1], sources_all.shape[1])

    # Build a live solver with eps=1e-10 (backend=None -> fmm3dpy.lfmm3d)
    pts3, _, tree3, trav3 = _build_mesh(fp64_queue, dim=3, q=2, level=2)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_live_zaxis.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl, _ = tm.get_table(3, "Laplace", 2, queue=fp64_queue)
    solver = make_flatiron_fmm_solver(
        fp64_queue, tree3, trav3, "laplace", tbl, eps=1e-10
    )

    # 1. Sources-as-targets through the bridge (pg=2, grad discarded)
    pot_bridge = solver.backend_scale * solver._call_backend(
        sources_all, charges_all
    )
    assert pot_bridge.shape == (sources_all.shape[1],)
    rel_err_bridge = float(np.max(np.abs(pot_bridge[probe_slice] - ref))) / max_ref
    assert rel_err_bridge < 1e-11, (
        f"3D Laplace bridge near z-lines failed: rel_err={rel_err_bridge:.3e}"
    )

    # 2. Separate targets through _call_fmm3d_laplace (auto-upgraded pgt=1 -> pgt=2)
    out_targ = _call_fmm3d_laplace(
        fmm3dpy.lfmm3d,
        eps=1e-10,
        sources=src_base,
        charges=chg_base,
        targets=probes,
        pg=0,
        pgt=1,
    )
    pottarg = solver.backend_scale * np.asarray(out_targ.pottarg, dtype=np.float64)
    rel_err_targ = float(np.max(np.abs(pottarg - ref))) / max_ref
    assert rel_err_targ < 1e-11, (
        f"3D Laplace separate-target bridge failed: rel_err={rel_err_targ:.3e}"
    )

    # 3. End-to-end volume solve parity against exact direct-sum backend
    def _direct_backend(*, eps, sources, charges, pg=1):
        _ = eps, pg
        return SimpleNamespace(pot=_direct_laplace3d_pot(sources, charges), ier=0)

    ref_solver = make_flatiron_fmm_solver(
        fp64_queue, tree3, trav3, "laplace", tbl, eps=1e-10, backend=_direct_backend
    )
    f_np = np.exp(-4.0 * np.sum(pts3 * pts3, axis=0))
    u_vol = solver.evaluate(f_np)
    u_ref = ref_solver.evaluate(f_np)
    assert np.linalg.norm(u_vol - u_ref) / np.linalg.norm(u_ref) < 1e-11
