# SPDX-License-Identifier: MIT
"""Wave-10c Phase 1 tests: tolerance-adaptive fmm_order, List 4, and Orbit-SVD."""

from __future__ import annotations

import numpy as np
import pytest

import pyopencl as cl
import pyopencl.array as cla
import sumpy.kernel as sknl

from volumential.fmm.driver import drive_volume_fmm, make_volume_fmm_wrangler
from volumential.fmm.pde_conforming import (
    PDEConformingConfig,
    resolve_orbit_svd_tol,
    select_fmm_order,
    select_list4_upsampling,
)
from volumential.fmm.pde_conforming._projected_cache import (
    _svd_compress_orbit_matrix,
    is_orbit_svd_profitable,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


@pytest.fixture(scope="module")
def _wave10c_cl() -> tuple[cl.Context, cl.CommandQueue]:
    """Shared FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


def _build_problem(
    ctx: cl.Context,
    queue: cl.CommandQueue,
    *,
    dim: int,
    q_order: int,
    n_levels: int,
    adaptive_steps: int = 0,
):
    """Build a smooth + oscillatory test density on a uniform or adaptive mesh."""
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q_order, n_levels, a=-0.5, b=0.5, queue=queue)
    for _ in range(adaptive_steps):
        centers = mesh.get_cell_centers()
        dist = np.linalg.norm(centers - 0.12, axis=1)
        mesh.update_mesh(
            -dist, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
        )
    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    f_src = (
        np.exp(-25.0 * np.sum((pts - 0.12) ** 2, axis=1))
        + 0.7
        * np.sin(5.0 * pts[:, 0] + 3.0 * pts[:, 1])
        * np.exp(-8.0 * np.sum((pts + 0.18) ** 2, axis=1))
    ).astype(np.float64)
    _, _, tree, trav = build_geometry_info(
        ctx, queue, dim, q_order, mesh, a=-0.5, b=0.5
    )
    return tree, trav, pts, f_src, w_np


# ---------------------------------------------------------------------------
# 1. Pure unit tests: select_fmm_order, select_list4_upsampling, config
# ---------------------------------------------------------------------------


def test_select_fmm_order_calibration_and_monotonicity() -> None:
    """Verify calibrated Laplace, Yukawa, derivative, and Helmholtz orders."""
    tols = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-9, 1e-12]
    for dim in (2, 3):
        knl = sknl.LaplaceKernel(dim)
        orders = [select_fmm_order(t, dim, knl) for t in tols]
        assert orders == sorted(orders), f"non-monotone {dim}D orders: {orders}"

    # Calibrated 3D Laplace milestones
    knl3 = sknl.LaplaceKernel(3)
    assert select_fmm_order(1e-2, 3, knl3) == 3
    assert select_fmm_order(1e-3, 3, knl3) == 4
    assert select_fmm_order(1e-5, 3, knl3) == 7
    assert select_fmm_order(1e-9, 3, knl3) == 13
    assert select_fmm_order(1e-12, 3, knl3) == 18

    # Calibrated 2D Laplace milestones
    knl2 = sknl.LaplaceKernel(2)
    assert select_fmm_order(1e-2, 2, knl2) == 3
    assert select_fmm_order(1e-5, 2, knl2) == 6
    assert select_fmm_order(1e-9, 2, knl2) == 12

    # Yukawa matches Laplace; derivatives and 4th-order PDEs add margin
    yuk3 = sknl.YukawaKernel(3)
    assert select_fmm_order(
        1e-5, 3, yuk3, kernel_extra_kwargs={"lam": 4.0}
    ) == select_fmm_order(1e-5, 3, knl3)
    grad3 = sknl.AxisTargetDerivative(0, knl3)
    assert select_fmm_order(1e-5, 3, grad3) == select_fmm_order(1e-5, 3, knl3) + 1
    bih3 = sknl.BiharmonicKernel(3)
    assert select_fmm_order(1e-5, 3, bih3) == select_fmm_order(1e-5, 3, knl3) + 1

    # Helmholtz wavenumber-aware excess bandwidth
    helm3 = sknl.HelmholtzKernel(3)
    p_lap = select_fmm_order(1e-5, 3, knl3)
    p_k2 = select_fmm_order(
        1e-5, 3, helm3, kernel_extra_kwargs={"k": 2.0}, box_extent=0.25
    )
    p_k8 = select_fmm_order(
        1e-5, 3, helm3, kernel_extra_kwargs={"k": 8.0}, box_extent=0.25
    )
    p_k8_big = select_fmm_order(
        1e-5, 3, helm3, kernel_extra_kwargs={"k": 8.0}, box_extent=0.5, max_order=32
    )
    p_imag = select_fmm_order(
        1e-5, 3, helm3, kernel_extra_kwargs={"k": 4.0j}, box_extent=0.25
    )
    assert p_lap < p_k2 < p_k8 < p_k8_big
    assert p_imag == p_lap

    # Extra order & clamping
    assert select_fmm_order(1e-2, 3, knl3, extra_order=2) == 5
    assert select_fmm_order(1e-2, 3, knl3, min_order=5) == 5
    assert select_fmm_order(1e-12, 3, knl3, max_order=12) == 12

    # Validation
    for bad_tol in (0.0, -1e-5, 1.0, 2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            select_fmm_order(bad_tol, 3)
    with pytest.raises(TypeError, match="tol"):
        select_fmm_order(True, 3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dim"):
        select_fmm_order(1e-5, 4)
    with pytest.raises(ValueError, match="max_order"):
        select_fmm_order(1e-5, 3, min_order=8, max_order=4)


def test_select_list4_upsampling_and_resolve_orbit_svd_tol() -> None:
    """Verify adaptive List 4 upsampling and Orbit-SVD tolerance resolution."""
    assert select_list4_upsampling(1e-2, 3) == 1.0
    assert select_list4_upsampling(1e-3, 3) == 1.0
    assert select_list4_upsampling(1e-4, 3) == 1.25
    assert select_list4_upsampling(1e-5, 3) == 1.25
    assert select_list4_upsampling(1e-6, 3) == 1.5
    assert select_list4_upsampling(1e-9, 3) == 1.5
    with pytest.raises(ValueError, match="dim"):
        select_list4_upsampling(1e-2, 1)

    # Orbit-SVD tolerance resolution
    assert (
        resolve_orbit_svd_tol(None, precision_mode="fp32", precision_tol=1e-5)
        is None
    )
    assert resolve_orbit_svd_tol(
        "auto", precision_mode="fp16", precision_tol=1e-2, dim=3, quad_order=6
    ) == pytest.approx(1e-3)
    assert resolve_orbit_svd_tol(
        "auto", precision_mode="fp32", precision_tol=1e-5, dim=3, quad_order=6
    ) == pytest.approx(1e-6)
    assert resolve_orbit_svd_tol(
        "auto", precision_mode="fp64", precision_tol=1e-9, dim=3, quad_order=8
    ) == pytest.approx(1e-10)
    assert (
        resolve_orbit_svd_tol(
            "auto", precision_mode="fp64", precision_tol=1e-9, dim=3, quad_order=6
        )
        is None
    )
    # Explicit list1_svd_tol=None disables "auto", while explicit float overrides it
    assert (
        resolve_orbit_svd_tol(
            "auto",
            precision_mode="fp32",
            precision_tol=1e-5,
            list1_svd_tol=None,
            dim=3,
            quad_order=6,
        )
        is None
    )
    assert resolve_orbit_svd_tol(
        1e-4,
        precision_mode="fp64",
        list1_svd_tol=None,
        dim=2,
        quad_order=4,
    ) == pytest.approx(1e-4)
    # Default FP64 without precision_tol preserves legacy q>=8 rule
    assert resolve_orbit_svd_tol(
        "auto", precision_mode="fp64", precision_tol=None, dim=3, quad_order=8
    ) == pytest.approx(1e-12)
    assert (
        resolve_orbit_svd_tol(
            "auto", precision_mode="fp64", precision_tol=None, dim=3, quad_order=6
        )
        is None
    )
    # Device-aware gating: CPU orbit-resident keeps fused CSR in fp32/fp64,
    # activates Orbit-SVD in fp16; GPU activates across all tiers.
    assert (
        resolve_orbit_svd_tol(
            "auto",
            precision_mode="fp32",
            precision_tol=1e-5,
            dim=3,
            quad_order=6,
            device_kind="cpu",
            orbit_resident=True,
        )
        is None
    )
    assert (
        resolve_orbit_svd_tol(
            "auto",
            precision_mode="fp16",
            precision_tol=1e-2,
            dim=3,
            quad_order=6,
            device_kind="cpu",
            orbit_resident=True,
        )
        == pytest.approx(1e-3)
    )
    assert (
        resolve_orbit_svd_tol(
            "auto",
            precision_mode="fp32",
            precision_tol=1e-5,
            dim=3,
            quad_order=6,
            device_kind="gpu",
            orbit_resident=True,
        )
        == pytest.approx(1e-6)
    )


def test_pde_conforming_config_wave10c_validation() -> None:
    """Verify new PDEConformingConfig fields and backwards-compatible defaults."""
    default_cfg = PDEConformingConfig()
    assert default_cfg.list1_svd_tol == 1e-12
    assert default_cfg.orbit_svd_tol == "auto"
    assert default_cfg.fmm_order is None
    assert default_cfg.list4_upsampling is None

    cfg = PDEConformingConfig(
        orbit_svd_tol=1e-4, fmm_order="auto", list4_upsampling="auto"
    )
    assert cfg.orbit_svd_tol == 1e-4
    assert cfg.fmm_order == "auto"
    assert cfg.list4_upsampling == "auto"
    assert (
        PDEConformingConfig(
            orbit_svd_tol=None, fmm_order=6, list4_upsampling=1.25
        ).fmm_order
        == 6
    )

    with pytest.raises(ValueError, match="orbit_svd_tol"):
        PDEConformingConfig(orbit_svd_tol="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="orbit_svd_tol"):
        PDEConformingConfig(orbit_svd_tol=1.5)
    with pytest.raises(ValueError, match="fmm_order"):
        PDEConformingConfig(fmm_order="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fmm_order"):
        PDEConformingConfig(fmm_order=0)
    with pytest.raises(TypeError, match="fmm_order"):
        PDEConformingConfig(fmm_order=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="list4_upsampling"):
        PDEConformingConfig(list4_upsampling="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="list4_upsampling"):
        PDEConformingConfig(list4_upsampling=0.5)
    with pytest.raises(TypeError, match="list4_upsampling"):
        PDEConformingConfig(list4_upsampling=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. FLOP-profitability gating & Orbit-SVD compression unit tests
# ---------------------------------------------------------------------------


def test_orbit_svd_flop_profitability_gating() -> None:
    """Verify FLOP gating accepts low-rank orbits and keeps high-rank ones dense."""
    n_src, n_tgt = 208, 182
    breakeven = (n_src * n_tgt) / (n_src + n_tgt)  # 97.067
    assert is_orbit_svd_profitable(n_src, n_tgt, 0, rank_ratio=0.65) is True
    assert is_orbit_svd_profitable(n_src, n_tgt, 63, rank_ratio=0.65) is True
    assert is_orbit_svd_profitable(n_src, n_tgt, 64, rank_ratio=0.65) is False
    assert (
        is_orbit_svd_profitable(n_src, n_tgt, int(breakeven), rank_ratio=1.0) is True
    )
    assert (
        is_orbit_svd_profitable(n_src, n_tgt, int(breakeven) + 1, rank_ratio=1.0)
        is False
    )

    rng = np.random.default_rng(20261222)

    # Low-rank matrix compresses to exact rank 12 with accurate reconstruction
    u_true = rng.standard_normal((n_src, 12))
    v_true = rng.standard_normal((12, n_tgt))
    low_rank_mat = (u_true @ v_true) + 1e-6 * rng.standard_normal((n_src, n_tgt))
    res = _svd_compress_orbit_matrix(
        low_rank_mat,
        svd_tol=1e-3,
        svd_rank_ratio=0.65,
        out_dtype=np.dtype(np.float32),
    )
    assert res is not None
    u_o, v_o = res
    assert u_o.shape == (n_src, 12)
    assert v_o.shape == (12, n_tgt)
    assert u_o.dtype == np.dtype(np.float32)
    rel_err = float(
        np.linalg.norm(
            u_o.astype(np.float64) @ v_o.astype(np.float64) - low_rank_mat
        )
        / np.linalg.norm(low_rank_mat)
    )
    assert rel_err < 1e-3

    # Full-rank well-conditioned matrix must stay dense (returns None)
    q1, _ = np.linalg.qr(rng.standard_normal((n_src, n_tgt)), mode="reduced")
    dense_mat = q1 * np.linspace(1.0, 0.2, n_tgt)[None, :]
    assert (
        _svd_compress_orbit_matrix(
            dense_mat,
            svd_tol=1e-3,
            svd_rank_ratio=0.65,
            out_dtype=np.dtype(np.float32),
        )
        is None
    )

    # Complex low-rank matrix compresses cleanly to complex64
    c_mat = (
        rng.standard_normal((n_src, 8)) + 1j * rng.standard_normal((n_src, 8))
    ) @ (rng.standard_normal((8, n_tgt)) + 1j * rng.standard_normal((8, n_tgt)))
    c_res = _svd_compress_orbit_matrix(
        c_mat, svd_tol=1e-4, svd_rank_ratio=0.65, out_dtype=np.dtype(np.complex64)
    )
    assert c_res is not None
    assert c_res[0].shape == (n_src, 8)
    assert c_res[0].dtype == np.dtype(np.complex64)

    # Zero matrix compresses to rank 0
    z_res = _svd_compress_orbit_matrix(
        np.zeros((n_src, n_tgt), dtype=np.float64),
        svd_tol=1e-3,
        svd_rank_ratio=0.65,
        out_dtype=np.dtype(np.float32),
    )
    assert z_res is not None and z_res[0].shape == (n_src, 0)


# ---------------------------------------------------------------------------
# 3. End-to-end wrangler wiring, accuracy, and Orbit-SVD compression tests
# ---------------------------------------------------------------------------


def test_driver_fmm_order_auto_and_backward_compatibility(
    _wave10c_cl, tmp_path
) -> None:
    """Verify ``fmm_order='auto'``, implicit precision wiring, and int override."""
    ctx, queue = _wave10c_cl
    q_order = 4
    _tree, trav, _pts, f_src, w_np = _build_problem(
        ctx, queue, dim=3, q_order=q_order, n_levels=3
    )
    knl = sknl.LaplaceKernel(3)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "lap3d_wiring.sqlite"),
        root_extent=1.0,
        queue=queue,
        progress_bar=False,
    )
    tbl, _ = tm.get_table(
        3,
        "Laplace",
        q_order=q_order,
        sumpy_knl=knl,
        source_box_level=2,
        queue=queue,
        builder="identity",
    )

    # Explicit integer fmm_order is strictly preserved even with precision="auto"
    w_explicit = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q_order,
        fmm_order=6,
        precision="auto",
        precision_tol=1e-2,
    )
    assert getattr(w_explicit, "selected_fmm_order", None) == 6

    # Omitting fmm_order with precision_tol auto-calibrates both fmm_order and list4
    w_auto_1e2 = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q_order,
        precision="auto",
        precision_tol=1e-2,
        pde_conforming=PDEConformingConfig(orbit_resident_tables=True),
    )
    assert getattr(w_auto_1e2, "selected_fmm_order", None) == 3
    assert w_auto_1e2.list4_upsampling == 1.0

    # Explicit fmm_order="auto" with tol=1e-5
    w_auto_1e5 = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q_order,
        fmm_order="auto",
        precision="auto",
        precision_tol=1e-5,
        pde_conforming=PDEConformingConfig(orbit_resident_tables=True),
    )
    assert getattr(w_auto_1e5, "selected_fmm_order", None) == 7
    assert w_auto_1e5.list4_upsampling == 1.25

    # Invalid arguments raise clear errors
    with pytest.raises(TypeError, match="fmm_level_to_order"):
        make_volume_fmm_wrangler(
            queue,
            trav,
            knl,
            tbl,
            quad_order=q_order,
            fmm_order="auto",
            fmm_level_to_order=lambda *_: 6,
        )
    with pytest.raises(ValueError, match="fmm_order"):
        make_volume_fmm_wrangler(
            queue,
            trav,
            knl,
            tbl,
            quad_order=q_order,
            fmm_order="bogus",  # type: ignore[arg-type]
        )

    # Reference FP64 pass at high order (p=10)
    w_ref = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q_order,
        fmm_order=10,
        pde_conforming=PDEConformingConfig(
            orbit_resident_tables=True, orbit_svd_tol=None
        ),
    )
    sw64 = cla.to_device(queue, np.ascontiguousarray(f_src * w_np, dtype=np.float64))
    sf64 = cla.to_device(queue, np.ascontiguousarray(f_src, dtype=np.float64))
    pot_ref = drive_volume_fmm(trav, w_ref, sw64, sf64)[0].get(queue=queue)

    # Verify accuracy strictly meets <= tol at 1e-5 (FP32) and 1e-2 (FP16-mixed)
    for w_tier, tol_target in ((w_auto_1e5, 1e-5), (w_auto_1e2, 1e-2)):
        dt = np.dtype(w_tier.dtype)
        sw = cla.to_device(queue, np.ascontiguousarray(f_src * w_np, dtype=dt))
        sf = cla.to_device(queue, np.ascontiguousarray(f_src, dtype=dt))
        pot = drive_volume_fmm(trav, w_tier, sw, sf)[0].get(queue=queue)
        assert np.all(np.isfinite(pot))
        rel = float(np.linalg.norm(pot - pot_ref) / np.linalg.norm(pot_ref))
        assert rel <= tol_target, f"tol={tol_target:.0e}: achieved rel_l2={rel:.3e}"


def test_3d_laplace_q6_orbit_svd_compression_and_accuracy(
    _wave10c_cl, tmp_path
) -> None:
    """Verify Orbit-SVD compresses canonical B3 orbits at q=6 and meets tol."""
    ctx, queue = _wave10c_cl
    q_order = 6
    _tree, trav, _pts, f_src, w_np = _build_problem(
        ctx, queue, dim=3, q_order=q_order, n_levels=2, adaptive_steps=1
    )
    knl = sknl.LaplaceKernel(3)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "lap3d_q6_adapt.sqlite"),
        root_extent=1.0,
        queue=queue,
        progress_bar=False,
    )
    tbl, _ = tm.get_table(
        3,
        "Laplace",
        q_order=q_order,
        sumpy_knl=knl,
        source_box_level=1,
        queue=queue,
        builder="identity",
    )

    sw64 = cla.to_device(queue, np.ascontiguousarray(f_src * w_np, dtype=np.float64))
    sf64 = cla.to_device(queue, np.ascontiguousarray(f_src, dtype=np.float64))
    w_ref = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q_order,
        fmm_order=8,
        pde_conforming=PDEConformingConfig(
            orbit_resident_tables="auto", orbit_svd_tol=None
        ),
    )
    eng_ref = w_ref._pde_conforming_engine
    assert eng_ref is not None and eng_ref.ensure_ready()
    assert eng_ref.uses_orbit_resident_list1 is True
    assert eng_ref.uses_svd_list1 is False
    pot_ref = drive_volume_fmm(trav, w_ref, sw64, sf64)[0].get(queue=queue)

    # tol=1e-5 (FP32 explicit Orbit-SVD) and tol=1e-2 (FP16-mixed auto Orbit-SVD)
    for tol, req_prec, exp_order, exp_l4, req_svd_tol, min_svd_orbits in (
        (1e-5, "auto", 7, 1.25, 1e-6, 6),
        (1e-2, "fp16_mixed", 3, 1.0, "auto", 9),
    ):
        w = make_volume_fmm_wrangler(
            queue,
            trav,
            knl,
            tbl,
            quad_order=q_order,
            fmm_order="auto",
            precision=req_prec,
            precision_tol=tol,
            pde_conforming=PDEConformingConfig(
                orbit_resident_tables="auto",
                orbit_svd_tol=req_svd_tol,  # type: ignore[arg-type]
            ),
        )
        assert getattr(w, "selected_fmm_order", None) == exp_order
        assert w.list4_upsampling == exp_l4
        eng = w._pde_conforming_engine
        assert eng is not None and eng.ensure_ready()
        assert eng.uses_orbit_resident_list1 is True
        assert eng.uses_svd_list1 is True
        assert len(eng.orbit_svd_ranks) >= min_svd_orbits
        for rank in eng.orbit_svd_ranks.values():
            assert is_orbit_svd_profitable(
                eng.n_src,
                eng.n_tgt_H,
                rank,
                rank_ratio=eng.config.list1_svd_rank_ratio,
            )
        # Massive VRAM shrinkage from Orbit-SVD + narrow precision
        assert eng.table_bytes < 0.35 * eng_ref.table_bytes

        dt = np.dtype(w.dtype)
        sw = cla.to_device(queue, np.ascontiguousarray(f_src * w_np, dtype=dt))
        sf = cla.to_device(queue, np.ascontiguousarray(f_src, dtype=dt))
        pot = drive_volume_fmm(trav, w, sw, sf)[0].get(queue=queue)
        assert np.all(np.isfinite(pot))
        rel = float(np.linalg.norm(pot - pot_ref) / np.linalg.norm(pot_ref))
        assert rel <= tol, f"adaptive 3D q=6 tol={tol:.0e}: rel_l2={rel:.3e}"


def test_3d_helmholtz_adaptive_order_and_orbit_svd(_wave10c_cl, tmp_path) -> None:
    """Verify wavenumber-aware ``fmm_order='auto'`` and Helmholtz Orbit-SVD."""
    ctx, queue = _wave10c_cl
    q_order = 4
    k_val = 2.0
    _tree, trav, _pts, f_src, w_np = _build_problem(
        ctx, queue, dim=3, q_order=q_order, n_levels=3
    )
    knl = sknl.HelmholtzKernel(3)
    kkw = {"k": k_val}
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "helm3d_q4.sqlite"),
        root_extent=1.0,
        queue=queue,
        progress_bar=False,
    )
    duffy_cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=4,
        radial_quad_order=8,
    )
    tbl, _ = tm.get_table(
        3,
        "Helmholtz",
        q_order=q_order,
        sumpy_knl=knl,
        source_box_level=2,
        queue=queue,
        dtype=np.complex128,
        builder="duffy",
        build_config=duffy_cfg,
        **kkw,
    )

    sw64 = cla.to_device(
        queue, np.ascontiguousarray(f_src * w_np, dtype=np.complex128)
    )
    sf64 = cla.to_device(queue, np.ascontiguousarray(f_src, dtype=np.complex128))
    w_ref = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q_order,
        fmm_order=6,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(
            orbit_resident_tables=True, orbit_svd_tol=None
        ),
    )
    pot_ref = drive_volume_fmm(trav, w_ref, sw64, sf64)[0].get(queue=queue)

    w_1e2 = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q_order,
        fmm_order="auto",
        precision="fp16_mixed",
        precision_tol=1e-2,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(orbit_resident_tables=True),
    )
    assert getattr(w_1e2, "selected_fmm_order", 0) > select_fmm_order(
        1e-2, 3, sknl.LaplaceKernel(3)
    )
    eng_1e2 = w_1e2._pde_conforming_engine
    assert eng_1e2 is not None and eng_1e2.ensure_ready()
    assert eng_1e2.uses_svd_list1 is True

    sw32 = cla.to_device(
        queue, np.ascontiguousarray(f_src * w_np, dtype=np.complex64)
    )
    sf32 = cla.to_device(queue, np.ascontiguousarray(f_src, dtype=np.complex64))
    pot_1e2 = drive_volume_fmm(trav, w_1e2, sw32, sf32)[0].get(queue=queue)
    assert np.all(np.isfinite(pot_1e2))
    rel_1e2 = float(np.linalg.norm(pot_1e2 - pot_ref) / np.linalg.norm(pot_ref))
    assert rel_1e2 <= 1e-2, f"3D Helmholtz tol=1e-2: rel_l2={rel_1e2:.3e}"
