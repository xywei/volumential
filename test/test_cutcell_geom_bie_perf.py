# SPDX-License-Identifier: MIT
"""Parity, seam-preservation, and Loopty StageBundle tests for cut-cell geometry
and surface BIE acceleration.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm import cutcell_local_fit as clf
from volumential.fmm.cutcell_local_fit import (
    _geom_kernels as gk,
    surface_bie,
)
from volumential.fmm.cutcell_local_fit.surface_bie import (
    _NEAR_PANEL_BIE_CACHE,
    _SELF_PANEL_DUFFY_CACHE,
    _build_near_panel_bie_correction,
    _build_self_panel_duffy_matrices,
    _eval_double_layer_interior,
    _solve_surface_double_layer_bie,
)


def _with_compiled_disabled(fn):
    """Run *fn* with compiled Loopty stages temporarily disabled."""
    gk._get_compiled_stages()
    saved_stages = gk._BUNDLE_STATE["stages"]
    saved_attempted = gk._BUNDLE_STATE["attempted"]
    gk._BUNDLE_STATE["stages"] = None
    gk._BUNDLE_STATE["attempted"] = True
    try:
        return fn()
    finally:
        gk._BUNDLE_STATE["stages"] = saved_stages
        gk._BUNDLE_STATE["attempted"] = saved_attempted


def test_geom_kernels_zero_raw_c_and_loc_budget() -> None:
    """Verify ``_geom_kernels.py`` uses zero raw C/CDLL harnesses and < 1,500 LOC."""
    src_path = Path(gk.__file__).resolve()
    text = src_path.read_text(encoding="utf-8")
    assert len(text.splitlines()) < 1500
    tree = ast.parse(text)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not ({"ctypes", "subprocess", "loopy"} & imported)
    assert "CDLL" not in text

    # Confirm surface_bie.py preserves zero .kind attribute branching
    bie_tree = ast.parse(
        Path(surface_bie.__file__).resolve().read_text(encoding="utf-8")
    )
    for node in ast.walk(bie_tree):
        if isinstance(node, ast.Attribute) and node.attr == "kind":
            raise AssertionError(
                f"surface_bie.py must not access .kind (L{node.lineno})"
            )


def test_all_geom_bie_schedules_lower_and_compile() -> None:
    """Every registered geometry/BIE stage lowers to OpenMP C99 cleanly."""
    if not native_c_available() or not hasattr(gk.loopty, "StageBundle"):
        pytest.skip("Requires C compiler and loopty.StageBundle (>=0.20.1)")
    for stage_name in gk._CUTCELL_GEOM_STAGES:
        sched = gk.cutcell_geom_schedule(stage_name)
        src = sched.emit_c(openmp=True)
        assert "#pragma omp" in src, f"Expected OpenMP pragma in {stage_name}"
    stages = gk._get_compiled_stages()
    assert stages is not None
    assert set(stages) == set(gk._CUTCELL_GEOM_STAGES)


@pytest.mark.parametrize(
    "body_name",
    ("rotated_torus", "wavy_torus", "lobed_star", "offset_ball"),
)
def test_compiled_geom_and_bie_parity_against_numpy(body_name: str) -> None:
    """Compiled Loopty stages match the pure-NumPy reference to ``<= 1e-13``."""
    stages = gk._get_compiled_stages()
    if stages is None:
        pytest.skip("Compiled StageBundle unavailable in this environment")

    rng = np.random.default_rng(2026)
    body = clf.make_benchmark_body(body_name)
    a_dom, b_dom = body.param_domain
    ch = rng.integers(0, body.n_charts, size=128, dtype=np.int64)
    u = rng.uniform(a_dom, b_dom, size=128)
    v = rng.uniform(a_dom, b_dom, size=128)
    pts = rng.uniform(-0.85, 0.85, size=(128, 3))

    # 1. eval_jet parity
    jet_c = body.eval_jet(ch, u, v)
    jet_n = _with_compiled_disabled(lambda: body.eval_jet(ch, u, v))
    np.testing.assert_allclose(jet_c, jet_n, rtol=1.0e-13, atol=1.0e-13)

    # 2. find_foot_points parity (both rounding-slack and legacy/abs-eig paths)
    foot_c = body.find_foot_points(pts, sample_spacing=0.06)
    foot_n = _with_compiled_disabled(
        lambda: body.find_foot_points(pts, sample_spacing=0.06)
    )
    assert foot_c.n_flagged == 0
    assert foot_c.max_miss < 1.0e-13
    np.testing.assert_allclose(foot_c.foot, foot_n.foot, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(
        foot_c.depth, foot_n.depth, rtol=1.0e-13, atol=1.0e-13
    )
    np.testing.assert_allclose(
        foot_c.normal, foot_n.normal, rtol=1.0e-13, atol=1.0e-13
    )

    # Exercise abs_eigenvalue_step=True directly from perturbed nearest-chart
    # foot points (matching stage-2 Hessian recovery without crossing into the
    # opposite-hemisphere gnomonic tan(+-pi/2) pole on star charts).
    ch_ae = foot_c.chart[:32]
    u_ae0 = foot_c.params[:32, 0] + 0.08
    v_ae0 = foot_c.params[:32, 1] - 0.08
    u_ae_c, v_ae_c, jet_ae_c = body._newton_batch(
        pts[:32], ch_ae, u_ae0, v_ae0, max_iter=20, abs_eigenvalue_step=True
    )
    u_ae_n, v_ae_n, jet_ae_n = _with_compiled_disabled(
        lambda: body._newton_batch(
            pts[:32], ch_ae, u_ae0, v_ae0, max_iter=20, abs_eigenvalue_step=True
        )
    )
    np.testing.assert_allclose(
        jet_ae_c[:, 0, :], jet_ae_n[:, 0, :], rtol=1.0e-12, atol=1.0e-12
    )
    assert np.all(np.isfinite(u_ae_c)) and np.all(np.isfinite(v_ae_c))
    assert np.all(np.isfinite(u_ae_n)) and np.all(np.isfinite(v_ae_n))

    # 3. Self-panel Duffy, near-panel BIE, and interior double-layer parity
    mesh = body.build_base_panels(0.55, order=6)
    _SELF_PANEL_DUFFY_CACHE.clear()
    _NEAR_PANEL_BIE_CACHE.clear()
    sc_c = _build_self_panel_duffy_matrices(mesh, duffy_order=8)
    nc_c = _build_near_panel_bie_correction(mesh)

    cand = rng.uniform(-0.9, 0.9, size=(800, 3))
    ins = cand[body.eval_inside_indicator(cand, sample_spacing=0.06) > 0.02][:24]
    ft = body.find_foot_points(ins[:12], sample_spacing=0.06)
    tgts = np.concatenate([ins, ft.foot - 0.01 * ft.normal], axis=0)
    mu = np.ones(mesh.n_nodes, dtype=np.float64) + 0.15 * np.sin(
        mesh.nodes.reshape(-1, 3)[:, 0]
    )
    dl_c = _eval_double_layer_interior(mesh, mu, tgts, duffy_order=10)

    def _run_numpy_bie():
        _SELF_PANEL_DUFFY_CACHE.clear()
        _NEAR_PANEL_BIE_CACHE.clear()
        return (
            _build_self_panel_duffy_matrices(mesh, duffy_order=8),
            _build_near_panel_bie_correction(mesh),
            _eval_double_layer_interior(mesh, mu, tgts, duffy_order=10),
        )

    sc_n, nc_n, dl_n = _with_compiled_disabled(_run_numpy_bie)
    np.testing.assert_allclose(sc_c, sc_n, rtol=1.0e-13, atol=1.0e-13)
    diff_nc = nc_c - nc_n
    max_nc = float(np.max(np.abs(diff_nc.data))) if diff_nc.nnz else 0.0
    assert max_nc < 1.0e-13
    np.testing.assert_allclose(dl_c, dl_n, rtol=1.0e-13, atol=1.0e-13)


def test_compiled_torus_seam_harmonic_accuracy_le_1e12() -> None:
    """Compiled interior DL reproduces a harmonic field across torus seams."""
    torus = clf.make_benchmark_body("rotated_torus")
    mesh = torus.build_base_panels(0.32, order=14)
    pole = torus.center + np.array([0.0, 0.0, 2.5], dtype=np.float64)

    def u_harm(x: np.ndarray) -> np.ndarray:
        return 1.0 / np.linalg.norm(x - pole[None, :], axis=-1)

    b_surf = u_harm(mesh.nodes.reshape(-1, 3))
    mu, _ = _solve_surface_double_layer_bie(
        mesh, b_surf, fmm_tol=1.0e-13, gmres_tol=1.0e-13, duffy_order=16
    )

    seam_uv = np.array(
        [
            [-0.03, 0.06],
            [-0.015, -0.008],
            [0.001, 2.0 * math.pi - 0.004],
            [2.0 * math.pi + 0.02, 1.5],
        ],
        dtype=np.float64,
    )
    depths = np.array([0.01, 0.0005, 0.002, 0.005], dtype=np.float64)
    jet = torus.eval_jet(
        np.zeros(len(seam_uv), dtype=np.int64), seam_uv[:, 0], seam_uv[:, 1]
    )
    nrms, _ = torus.eval_normals_and_area(jet)
    seam_tgts = jet[:, 0, :] - depths[:, None] * nrms

    val = _eval_double_layer_interior(mesh, mu, seam_tgts, fmm_tol=1.0e-13)
    exact = u_harm(seam_tgts)
    rel_err = float(np.max(np.abs(val - exact)) / np.max(np.abs(b_surf)))
    assert rel_err < 1.0e-12
