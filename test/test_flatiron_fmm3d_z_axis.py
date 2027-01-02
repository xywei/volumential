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
from volumential.kernels.registry import resolve_kernel
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager


def _build_mesh(queue, *, dim: int, q: int, level: int):
    cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = cls(q, level, a=-1.0, b=1.0, queue=queue)
    q_pts, q_w, tree, trav = build_geometry_info(
        queue.context, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    return (
        np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0),
        q_w.get(queue), tree, trav,
    )


def _direct_pot(
    kernel: str, dim: int, sources: np.ndarray, charges: np.ndarray,
    *, param=None, scale: float = 1.0,
) -> np.ndarray:
    d = (sources[:, :, None] - sources[:, None, :]).transpose(1, 2, 0)
    g = scale * resolve_kernel(kernel).fundamental_solution_numpy(
        d, dim=dim, param=param
    )
    return g @ charges


def _build_z_axis_probe_cloud():
    """Clustered 3D point cloud with probes 1e-9..1e-7 box widths off z-lines."""
    rng = np.random.default_rng(12345)
    corners = np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
    src_far = np.vstack([
        rng.uniform(-0.45, -0.05, 800), rng.uniform(0.05, 0.45, 800),
        rng.uniform(0.05, 0.45, 800),
    ])
    chg_far = rng.uniform(0.5, 1.5, 800)
    src_near = np.vstack([
        rng.uniform(0.52, 0.98, 600), rng.uniform(0.02, 0.48, 600),
        rng.uniform(0.02, 0.48, 600),
    ])
    probes = np.asfortranarray(np.array([
        [xc + rel_d * h, yc, zc + dz]
        for xc, yc, zc, h in (
            (0.75, 0.25, 0.25, 0.5), (0.625, 0.125, 0.375, 0.25),
            (0.625, 0.375, 0.375, 0.25),
        )
        for rel_d in (1e-9, 3e-9, 1e-8, 3e-8, 1e-7)
        for dz in (0.2 * h, 0.45 * h, -0.45 * h)
    ], np.float64).T)
    src_base = np.asfortranarray(np.hstack([corners, src_far, src_near]))
    chg_base = np.concatenate([np.zeros(2), chg_far, np.zeros(600)])
    sources_all = np.asfortranarray(np.hstack([src_base, probes]))
    charges_all = np.concatenate([chg_base, np.zeros(probes.shape[1])])
    diff = probes[:, :, None] - src_far[:, None, :]
    ref = (1.0 / (4.0 * np.pi * np.sqrt(np.sum(diff * diff, axis=0)))) @ chg_far
    return src_base, chg_base, probes, sources_all, charges_all, ref


@pytest.mark.parametrize(("eps", "pg", "pgt", "expected"), [
    (1e-12, 1, 0, (2, 0)), (1e-10, 1, 0, (2, 0)), (1e-9, 0, 1, (0, 2)),
    (math.nextafter(_FMM3D_LAPLACE_PG2_EPS_THRESHOLD, 0.0), 1, 1, (2, 2)),
    (1e-10, 0, 0, (0, 0)), (1e-10, 2, 2, (2, 2)), (1e-10, 3, 3, (3, 3)),
    (_FMM3D_LAPLACE_PG2_EPS_THRESHOLD, 1, 0, (1, 0)),
    (_FMM3D_LAPLACE_PG2_EPS_THRESHOLD, 0, 1, (0, 1)),
    (_FMM3D_LAPLACE_PG2_EPS_THRESHOLD, 1, 1, (1, 1)),
    (1e-7, 1, 1, (1, 1)), (1e-6, 1, 0, (1, 0)),
])
def test_resolve_fmm3d_laplace_pg_threshold_and_flags(eps, pg, pgt, expected):
    assert _resolve_fmm3d_laplace_pg(eps, pg=pg, pgt=pgt) == expected


def test_call_fmm3d_laplace_routes_pg_and_pgt_with_mock():
    calls: list[dict[str, object]] = []

    def _spy(**kw):
        calls.append(kw)
        ns, targs = kw["sources"].shape[1], kw.get("targets")
        nt = 0 if targs is None else targs.shape[1]
        pg, pgt = kw.get("pg", 0), kw.get("pgt", 0)
        return SimpleNamespace(
            pot=np.zeros(ns) if pg >= 1 else None,
            grad=np.zeros((3, ns)) if pg >= 2 else None,
            pottarg=np.zeros(nt) if targs is not None and pgt >= 1 else None,
            gradtarg=np.zeros((3, nt)) if targs is not None and pgt >= 2 else None,
            ier=0,
        )

    src = np.asfortranarray(np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]))
    chg = np.array([1.0, -1.0])
    trg = np.asfortranarray(np.array([[0.5], [0.2], [0.1]]))

    for eps, targs, pg, pgt, exp_pg, exp_pgt in (
        (1e-10, None, 1, 0, 2, None),
        (1e-8, None, 1, 0, 1, None),
        (1e-10, trg, 0, 1, 0, 2),
        (1e-10, trg, 1, 1, 2, 2),
        (1e-8, trg, 0, 1, 0, 1),
    ):
        _call_fmm3d_laplace(
            _spy, eps=eps, sources=src, charges=chg, targets=targs, pg=pg, pgt=pgt
        )
        assert calls[-1]["pg"] == exp_pg
        if exp_pgt is None:
            assert "targets" not in calls[-1] and "pgt" not in calls[-1]
        else:
            assert calls[-1]["pgt"] == exp_pgt


def test_flatiron_solver_3d_laplace_pg2_routing_mocked(
    fp64_queue, tmp_path, monkeypatch
):
    """Verify 3D Laplace routes to ``pg=2`` iff ``eps < 1e-8``."""
    pts_np, _, tree, trav = _build_mesh(fp64_queue, dim=3, q=2, level=2)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "zaxis.sqlite"), root_extent=2.0, queue=fp64_queue
    )
    tbl = tm.get_table(3, "Laplace", 2, queue=fp64_queue)[0]
    f_np = np.exp(-6.0 * np.sum(pts_np * pts_np, axis=0))

    cases = ((1e-12, 2), (1e-10, 2), (9.9e-9, 2), (1e-8, 1), (1e-7, 1))
    for eps, expected_pg in cases:
        seen_pg: list[int] = []

        def _spy(*, eps, sources, charges, pg=1, _seen=seen_pg):
            _ = eps
            _seen.append(pg)
            return SimpleNamespace(
                pot=_direct_pot("laplace", 3, sources, charges),
                grad=np.full((3, sources.shape[1]), 12345.0) if pg == 2 else None,
                ier=0,
            )

        monkeypatch.setitem(sys.modules, "fmm3dpy", SimpleNamespace(lfmm3d=_spy))
        solver = make_flatiron_fmm_solver(
            fp64_queue, tree, trav, sk.LaplaceKernel(3), tbl, eps=eps
        )
        assert solver.backend_scale == pytest.approx(1.0, rel=1e-14)
        u = solver.evaluate(f_np)
        assert u.shape == (pts_np.shape[1],) and np.all(np.isfinite(u))
        assert len(seen_pg) >= 2 and all(flag == expected_pg for flag in seen_pg)


def test_flatiron_solver_non_3d_laplace_keeps_pg1_below_threshold(
    fp64_queue, tmp_path
):
    """2D Laplace and 3D Helmholtz keep ``pg=1`` even when ``eps < 1e-8``."""
    pts2, _, tree2, trav2 = _build_mesh(fp64_queue, dim=2, q=2, level=2)
    tbl2 = NearFieldInteractionTableManager(
        str(tmp_path / "l2d.sqlite"), root_extent=2.0, queue=fp64_queue
    ).get_table(2, "Laplace", 2, queue=fp64_queue)[0]
    seen_2d: list[int] = []
    FlatironFMMVolumeSolver(
        fp64_queue, tree2, trav2, "laplace", tbl2, eps=1e-12,
        backend=lambda *, eps, sources, charges, pg=1: (
            seen_2d.append(pg),
            SimpleNamespace(
                pot=_direct_pot("laplace", 2, sources, charges, scale=-2.0 * np.pi),
                ier=0,
            ),
        )[1],
    ).evaluate(np.ones(pts2.shape[1]))
    assert seen_2d and all(flag == 1 for flag in seen_2d)

    pts3, _, tree3, trav3 = _build_mesh(fp64_queue, dim=3, q=2, level=2)
    knl_h = sk.HelmholtzKernel(3)
    leaf_lev = int(np.max(tree3.box_levels.get(fp64_queue)))
    tbl3 = NearFieldInteractionTableManager(
        str(tmp_path / "h3d.sqlite"), root_extent=2.0, dtype=np.complex128,
        queue=fp64_queue,
    ).get_table(
        3, "Helmholtz", 2, sumpy_knl=knl_h, source_box_level=leaf_lev, k=1.5,
        queue=fp64_queue,
    )[0]
    seen_h3: list[int] = []
    FlatironFMMVolumeSolver(
        fp64_queue, tree3, trav3, knl_h, tbl3, eps=1e-12, helmholtz_k=1.5,
        backend=lambda *, eps, zk, sources, charges, pg=1: (
            seen_h3.append(pg),
            SimpleNamespace(
                pot=_direct_pot("helmholtz", 3, sources, charges, param=zk), ier=0
            ),
        )[1],
    ).evaluate(np.ones(pts3.shape[1], np.complex128))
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
    probe_sl = slice(sources_all.shape[1] - probes.shape[1], sources_all.shape[1])

    pts3, _, tree3, trav3 = _build_mesh(fp64_queue, dim=3, q=2, level=2)
    tbl = NearFieldInteractionTableManager(
        str(tmp_path / "live.sqlite"), root_extent=2.0, queue=fp64_queue
    ).get_table(3, "Laplace", 2, queue=fp64_queue)[0]
    solver = make_flatiron_fmm_solver(
        fp64_queue, tree3, trav3, "laplace", tbl, eps=1e-10
    )

    pot_br = solver.backend_scale * solver._call_backend(sources_all, charges_all)
    assert pot_br.shape == (sources_all.shape[1],)
    assert float(np.max(np.abs(pot_br[probe_sl] - ref))) / max_ref < 1e-11

    out_t = _call_fmm3d_laplace(
        fmm3dpy.lfmm3d, eps=1e-10, sources=src_base, charges=chg_base,
        targets=probes, pg=0, pgt=1,
    )
    pottarg = solver.backend_scale * np.asarray(out_t.pottarg, np.float64)
    assert float(np.max(np.abs(pottarg - ref))) / max_ref < 1e-11

    ref_solver = make_flatiron_fmm_solver(
        fp64_queue, tree3, trav3, "laplace", tbl, eps=1e-10,
        backend=lambda *, eps, sources, charges, pg=1: SimpleNamespace(
            pot=_direct_pot("laplace", 3, sources, charges), ier=0
        ),
    )
    f_np = np.exp(-4.0 * np.sum(pts3 * pts3, axis=0))
    u_vol, u_ref = solver.evaluate(f_np), ref_solver.evaluate(f_np)
    assert np.linalg.norm(u_vol - u_ref) / np.linalg.norm(u_ref) < 1e-11
