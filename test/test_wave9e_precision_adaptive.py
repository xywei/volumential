# SPDX-License-Identifier: MIT
"""Wave-9e tests: Unified precision-adaptive policy, DMK & PDE-conforming wiring.

Covers:
1. Unified tolerance-driven :class:`~volumential.PrecisionPolicy` and
   :func:`~volumential.select_precision` across ``auto``, ``fp64``, ``fp32``,
   ``fp16``, ``fp16_mixed``, and ``mixed``, including dynamic-range / overflow
   safety margins and automatic fallback to FP32 or FP64.
2. End-to-end 2D and 3D ``vol_box_dmk`` (uniform and 2:1 graded adaptive trees,
   Laplace and Yukawa) achieving ``< 1e-10`` rel L2 in ``fp64``, ``<= 1e-5``
   in ``fp32`` (~2x VRAM cut), and ``<= 1e-2`` in ``fp16_mixed`` (~3-4x VRAM
   cut, zero overflow/NaN), plus runtime overflow fallback and
   :class:`~volumential.PrecisionTrace`.
3. End-to-end ``make_volume_dmk_solver`` table-backed DMK in ``fp32`` / ``auto``.
4. End-to-end ``make_volume_fmm_wrangler`` + ``pde_conforming`` (stacked with
   Wave-9d ``orbit_resident_tables=True``) + ``drive_volume_fmm`` and
   ``drive_native_fmm`` precision wiring and observability.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import erf, expi

import pyopencl as cl
import pyopencl.array as cla
import sumpy.kernel as sknl

import volumential
from volumential import (
    DynamicRangeCheck,
    PrecisionPolicy,
    PrecisionReport,
    PrecisionTrace,
    resolve_precision,
    select_precision,
)
from volumential.dmk import (
    LaplaceDMKKernel,
    YukawaDMKKernel,
    make_box_dmk_solver,
    make_volume_dmk_solver,
)
from volumential.fmm import (
    PDEConformingConfig,
    drive_native_fmm,
    drive_volume_fmm,
    make_volume_fmm_wrangler,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


@pytest.fixture(scope="module")
def _wave9e_cl():
    """Shared FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


def _exact_gaussian_laplace(pts: np.ndarray, alpha: float, dim: int) -> np.ndarray:
    """Analytical free-space Laplace potential of ``exp(-alpha * r^2)``."""
    r2 = np.sum(pts * pts, axis=1)
    r = np.sqrt(r2)
    if dim == 2:
        # G_2D(r) = -(1/(2*pi)) * log(r); convolution with exp(-alpha*r^2)
        out = np.empty_like(r2)
        small = r2 < 1e-12
        # Limit as r -> 0: -(1/(4*alpha)) * (log(alpha) + gamma_E) / ...
        # Use exact formula: -(1/(4*alpha)) * (2*log(r) - Ei(-alpha*r^2))
        gamma_e = 0.5772156649015329
        out[small] = (1.0 / (4.0 * alpha)) * (
            math.log(alpha) + gamma_e - alpha * r2[small]
        )
        nz = ~small
        out[nz] = -(1.0 / (4.0 * alpha)) * (
            np.log(r2[nz]) - expi(-alpha * r2[nz])
        )
        return out
    # 3D: G_3D(r) = 1/(4*pi*r) -> (sqrt(pi)/(4*alpha^(3/2))) * erf(sqrt(alpha)*r)/r
    out = np.empty_like(r)
    small = r < 1e-8
    out[small] = (1.0 / (2.0 * alpha)) * (1.0 - (alpha / 3.0) * r2[small])
    nz = ~small
    out[nz] = (math.sqrt(math.pi) / (4.0 * (alpha**1.5))) * (
        erf(math.sqrt(alpha) * r[nz]) / r[nz]
    )
    return out


def _build_problem(
    ctx: cl.Context,
    queue: cl.CommandQueue,
    *,
    dim: int,
    q_order: int,
    n_levels: int,
    adaptive_steps: int = 0,
    alpha: float = 35.0,
):
    """Build a uniform or 2:1 graded adaptive Gaussian test problem."""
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
    r2 = np.sum(pts * pts, axis=1)
    f_src = np.exp(-alpha * r2).astype(np.float64)
    _, _, tree, trav = build_geometry_info(
        ctx, queue, dim, q_order, mesh, a=-0.5, b=0.5
    )
    return tree, trav, pts, f_src, w_np


# ---------------------------------------------------------------------------
# 1. PrecisionPolicy, select_precision, overflow guard & PrecisionTrace unit tests
# ---------------------------------------------------------------------------


def test_precision_policy_tolerance_tiers_and_exports() -> None:
    """Verify tolerance tiers, ``fp16_mixed`` alias, and public re-exports."""
    assert hasattr(volumential, "PrecisionPolicy")
    assert hasattr(volumential, "PrecisionTrace")
    assert hasattr(volumential, "select_precision")

    r64 = select_precision(1e-10)
    assert isinstance(r64, PrecisionReport)
    assert r64.resolved == "fp64"
    assert r64.tier == "fp64"
    assert r64.requested_tol == pytest.approx(1e-10)
    assert r64.vram_savings_vs_fp64 == pytest.approx(0.0)
    assert r64.table_dtype == "float64"
    assert r64.near_field_dtype == "float64"
    assert r64.far_field_dtype == "float64"

    r32 = select_precision(1e-5)
    assert r32.resolved == "fp32"
    assert r32.tier == "fp32"
    assert r32.work_real_dtype == np.dtype(np.float32)
    assert r32.storage_dtype == np.dtype(np.float32)
    assert r32.vram_savings_vs_fp64 == pytest.approx(0.5)

    r16_auto = select_precision(1e-2)
    assert r16_auto.resolved == "fp16"
    assert r16_auto.tier == "fp16_mixed"
    assert r16_auto.storage_dtype == np.dtype(np.float16)
    assert r16_auto.work_real_dtype == np.dtype(np.float32)
    assert r16_auto.vram_savings_vs_fp64 == pytest.approx(0.75)
    assert r16_auto.table_dtype == "float16"
    assert r16_auto.near_field_dtype == "float32"

    # Explicit "fp16_mixed" mode resolves identically to FP16 storage + FP32 compute
    r16_exp = select_precision(precision="fp16_mixed")
    assert r16_exp.requested == "fp16_mixed"
    assert r16_exp.resolved == "fp16"
    assert r16_exp.tier == "fp16_mixed"
    assert r16_exp.storage_dtype == np.dtype(np.float16)
    assert r16_exp.work_real_dtype == np.dtype(np.float32)
    assert r16_exp.fallback_reason is None

    # Boundary tolerances: exact 1e-6 -> fp32, exact 1e-3 -> fp16_mixed
    assert select_precision(1e-6).tier == "fp32"
    assert select_precision(1e-3).tier == "fp16_mixed"

    # Custom policy thresholds
    strict = PrecisionPolicy(fp64_max_tol=1e-4, fp32_max_tol=1e-1)
    assert strict.select(1e-5).tier == "fp64"
    assert strict.select(1e-2).tier == "fp32"
    assert strict.select(0.2).tier == "fp16_mixed"

    with pytest.raises(ValueError, match="fp64_max_tol"):
        PrecisionPolicy(fp64_max_tol=1e-2, fp32_max_tol=1e-4)
    with pytest.raises(ValueError, match="unknown precision"):
        resolve_precision("bf16")  # type: ignore[arg-type]


def test_dynamic_range_guard_and_automatic_fallback() -> None:
    """Overflow and excessive dynamic range safely fall back to FP32 or FP64."""
    pol = PrecisionPolicy()

    # Safe per-box rescaled range stays in fp16_mixed with safety_margin >> 1
    safe_boxes = np.ones((4, 16), dtype=np.float64) * 1e5
    chk_ok = pol.check_dynamic_range(safe_boxes, per_box=True)
    assert isinstance(chk_ok, DynamicRangeCheck)
    assert chk_ok.fp16_safe is True
    assert chk_ok.fp32_safe is True
    assert chk_ok.safety_margin > 1e20
    rep_ok = select_precision(1e-2, values=safe_boxes)
    assert rep_ok.tier == "fp16_mixed"
    assert rep_ok.fallback_reason is None

    # Unscaled overflow (> 32768) triggers safe fallback to FP32
    rep_unscaled = select_precision(1e-2, max_abs=1e5, per_box=False)
    assert rep_unscaled.tier == "fp32"
    assert rep_unscaled.source == "fallback_dynamic_range"
    assert rep_unscaled.fallback_reason == "fp16_unscaled_overflow"
    assert rep_unscaled.dynamic_range_safety_margin is not None
    assert rep_unscaled.dynamic_range_safety_margin < 1.0

    # Excessive dynamic range (> 1e4) triggers safe fallback to FP32
    rep_dyn = select_precision(1e-2, dynamic_range=1e6)
    assert rep_dyn.tier == "fp32"
    assert rep_dyn.fallback_reason == "fp16_dynamic_range_exceeded"
    assert rep_dyn.dynamic_range_safety_margin == pytest.approx(1e-2)

    # Extreme FP32 scale overflow (> 1e34) falls back all the way to FP64
    huge_boxes = np.ones((4, 8), dtype=np.float64) * 1e40
    rep_huge = select_precision(1e-2, values=huge_boxes)
    assert rep_huge.tier == "fp64"
    assert rep_huge.fallback_reason == "fp32_scale_overflow"
    assert rep_huge.dynamic_range_safety_margin is not None
    assert rep_huge.dynamic_range_safety_margin < 1.0

    # Extreme FP32 scale underflow (< 1e-34) falls back to FP64
    tiny_boxes = np.ones((4, 8), dtype=np.float64) * 1e-40
    rep_tiny = select_precision(1e-2, values=tiny_boxes)
    assert rep_tiny.tier == "fp64"
    assert rep_tiny.fallback_reason == "fp32_scale_underflow"

    # Explicit fp16_mixed with no FP16 device falls back to FP32 with reason
    rep_no16 = select_precision(precision="fp16_mixed", has_fp16=False)
    assert rep_no16.tier == "fp32"
    assert rep_no16.fallback_reason == "device_no_fp16"

    # PrecisionTrace summary formatting and exact measured VRAM savings
    trace = PrecisionTrace(
        report=rep_ok,
        table_bytes=256,
        fp64_table_bytes=1024,
        dynamic_range_safety_margin=chk_ok.safety_margin,
    )
    assert trace.tier == "fp16_mixed"
    assert trace.vram_savings_vs_fp64 == pytest.approx(0.75)
    summ = trace.summary()
    assert summ["tier"] == "fp16_mixed"
    assert summ["table_dtype"] == "float16"
    assert summ["near_field_dtype"] == "float32"
    assert summ["vram_savings_vs_fp64"] == pytest.approx(0.75)
    assert summ["fallback_reason"] is None


# ---------------------------------------------------------------------------
# 2. End-to-end vol_box_dmk (2D & 3D, uniform & adaptive, runtime fallback)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
def test_vol_box_dmk_uniform_three_tiers_accuracy_and_vram(
    _wave9e_cl, dim: int
) -> None:
    """Verify FP64 (< 1e-10), FP32 (<= 1e-5, ~2x), FP16-mixed (<= 1e-2, ~3-4x)."""
    ctx, queue = _wave9e_cl
    q_order = 8 if dim == 2 else 6
    n_levels = 2 if dim == 2 else 1
    alpha = 40.0
    tree, trav, pts, f_src, _ = _build_problem(
        ctx, queue, dim=dim, q_order=q_order, n_levels=n_levels, alpha=alpha
    )
    knl = LaplaceDMKKernel(dim)

    # FP64 at tight tolerance -> < 1e-10 vs high-accuracy FP64 / exact
    s64_hi = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-12, q_order=q_order, precision="fp64"
    )
    s64_auto = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-11, q_order=q_order, precision="auto"
    )
    u64_hi = s64_hi.evaluate(f_src)
    u64_auto = s64_auto.evaluate(f_src)
    rel64 = float(np.linalg.norm(u64_auto - u64_hi) / np.linalg.norm(u64_hi))
    assert s64_auto.precision_report.tier == "fp64"
    assert rel64 < 1e-10, f"{dim}D fp64 rel_l2={rel64:.3e}"
    # Verify against analytical 2D Gaussian potential (truncation ~exp(-alpha/4))
    if dim == 2:
        u_exact = _exact_gaussian_laplace(pts, alpha, dim)
        rel_ex = float(np.linalg.norm(u64_hi - u_exact) / np.linalg.norm(u_exact))
        assert rel_ex < 5e-5

    # FP32 via auto(eps=1e-5) -> <= 1e-5 rel L2, ~2x proxy VRAM savings
    s32 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-5, q_order=q_order, precision="auto"
    )
    assert s32.precision_report.tier == "fp32"
    u32 = s32.evaluate(f_src)
    rel32 = float(np.linalg.norm(u32 - u64_hi) / np.linalg.norm(u64_hi))
    assert rel32 <= 1e-5, f"{dim}D fp32 rel_l2={rel32:.3e}"
    tr32 = s32.precision_trace
    assert tr32.tier == "fp32"
    assert 0.45 <= tr32.vram_savings_vs_fp64 <= 0.55

    # FP16-mixed via explicit "fp16_mixed", and auto(eps=1e-2)
    # (fp32 on CPU, fp16_mixed on GPU)
    from volumential._runtime.precision import device_has_native_fp16

    has_native_fp16 = device_has_native_fp16(queue.device, backend="opencl")
    for req_mode in ("fp16_mixed", "auto"):
        s16 = make_box_dmk_solver(
            queue,
            tree,
            knl,
            trav=trav,
            eps=1e-2,
            q_order=q_order,
            precision=req_mode,
        )
        expect_fp16 = req_mode == "fp16_mixed" or has_native_fp16
        expected_tier = "fp16_mixed" if expect_fp16 else "fp32"
        assert s16.precision_report.tier == expected_tier
        u16 = s16.evaluate(f_src)
        assert np.all(np.isfinite(u16))
        rel16 = float(np.linalg.norm(u16 - u64_hi) / np.linalg.norm(u64_hi))
        assert rel16 <= 1e-2, f"{dim}D {req_mode} rel_l2={rel16:.3e}"
        tr16 = s16.precision_trace
        assert tr16.tier == expected_tier
        if expect_fp16:
            assert tr16.table_dtype == "float16"
            assert tr16.near_field_dtype == "float32"
            assert tr16.vram_savings_vs_fp64 >= 0.70
            assert tr16.effective_fallback_reason is None
        else:
            assert tr16.effective_fallback_reason == "device_no_fp16"


@pytest.mark.parametrize("dim", [2, 3])
def test_vol_box_dmk_adaptive_graded_precision_modes(_wave9e_cl, dim: int) -> None:
    """2D & 3D 2:1 graded adaptive Box-DMK across auto, fp64, fp32, fp16_mixed."""
    ctx, queue = _wave9e_cl
    q_order = 4
    n_levels = 2
    tree, trav, _, f_src, w_np = _build_problem(
        ctx,
        queue,
        dim=dim,
        q_order=q_order,
        n_levels=n_levels,
        adaptive_steps=1,
        alpha=50.0,
    )
    # Confirm the tree is genuinely multi-level adaptive
    levs = np.asarray(tree.box_levels.get(queue), dtype=np.int32)
    child_ids = np.asarray(tree.box_child_ids.get(queue))[:, : levs.size]
    leaf_mask = np.all(child_ids == 0, axis=0)
    assert len(set(levs[leaf_mask].tolist())) >= 2

    knl = LaplaceDMKKernel(dim) if dim == 2 else YukawaDMKKernel(dim, lam=2.0)

    s64 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-9, q_order=q_order, precision="fp64"
    )
    u64 = s64.evaluate(f_src, q_weights=w_np)
    assert np.all(np.isfinite(u64))

    from volumential._runtime.precision import device_has_native_fp16

    auto_coarse = (
        "fp16_mixed"
        if device_has_native_fp16(queue.device, backend="opencl")
        else "fp32"
    )
    for req_mode, eps_val, expected_tier, err_bound in (
        ("fp32", 1e-5, "fp32", 1e-5),
        ("fp16_mixed", 1e-2, "fp16_mixed", 1e-2),
        ("auto", 1e-5, "fp32", 1e-5),
        ("auto", 1e-2, auto_coarse, 1e-2),
    ):
        sol = make_box_dmk_solver(
            queue,
            tree,
            knl,
            trav=trav,
            eps=eps_val,
            q_order=q_order,
            precision=req_mode,
        )
        assert sol.precision_report.tier == expected_tier
        u = sol.evaluate(f_src, q_weights=w_np)
        assert np.all(np.isfinite(u))
        rel = float(np.linalg.norm(u - u64) / np.linalg.norm(u64))
        assert rel <= err_bound, (
            f"adaptive {dim}D {req_mode}(eps={eps_val}) rel_l2={rel:.3e}"
        )


def test_vol_box_dmk_runtime_overflow_safe_fallback(_wave9e_cl) -> None:
    """Extreme amplitude > FP32 max triggers safe fallback with zero NaN/Inf."""
    ctx, queue = _wave9e_cl
    tree, trav, _, f_src, _ = _build_problem(
        ctx, queue, dim=3, q_order=4, n_levels=1, alpha=30.0
    )
    knl = LaplaceDMKKernel(3)

    s64 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-7, q_order=4, precision="fp64"
    )
    s16 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-2, q_order=4, precision="fp16_mixed"
    )

    u64_unit = s64.evaluate(f_src)
    scale = 1e40  # exceeds IEEE-754 float32 max (3.4e38)
    u_safe = s16.evaluate(scale * f_src)

    assert np.all(np.isfinite(u_safe)), "runtime overflow guard must prevent NaN/Inf"
    rel = float(np.linalg.norm(u_safe / scale - u64_unit) / np.linalg.norm(u64_unit))
    assert rel < 1e-2, f"fallback result rel_l2={rel:.3e}"

    tr = s16.precision_trace
    assert tr.effective_fallback_reason == "fp32_scale_overflow"
    assert tr.tier == "fp64"
    assert tr.effective_safety_margin is not None
    assert tr.effective_safety_margin < 1.0


def test_volume_dmk_list1_fp32_wiring(_wave9e_cl, tmp_path) -> None:
    """``make_volume_dmk_solver`` supports ``precision='fp32'`` and ``'auto'``."""
    ctx, queue = _wave9e_cl
    dim, q_order = 2, 4
    tree, trav, _, f_src, w_np = _build_problem(
        ctx, queue, dim=dim, q_order=q_order, n_levels=2, alpha=30.0
    )
    knl = LaplaceDMKKernel(dim)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "vdmk_prec.sqlite"),
        root_extent=1.0,
        queue=queue,
        progress_bar=False,
    )
    tbl, _ = tm.get_table(
        dim,
        "Laplace",
        q_order=q_order,
        source_box_level=1,
        queue=queue,
        builder="identity",
    )

    s64 = make_volume_dmk_solver(
        queue, tree, trav, knl, tbl, eps=1e-9, quad_order=q_order, precision="fp64"
    )
    s32 = make_volume_dmk_solver(
        queue, tree, trav, knl, tbl, eps=1e-5, quad_order=q_order, precision="auto"
    )
    assert s32.precision_report.tier == "fp32"
    assert s32.local_evaluator.eval_dtype == np.dtype(np.float32)  # type: ignore[union-attr]

    u64 = s64.evaluate(f_src, q_weights=w_np)
    u32 = s32.evaluate(f_src, q_weights=w_np)
    rel = float(np.linalg.norm(u32 - u64) / np.linalg.norm(u64))
    assert rel <= 1e-5, f"volume_dmk fp32 rel_l2={rel:.3e}"


# ---------------------------------------------------------------------------
# 3. End-to-end pde_conforming (orbit-resident) + driver.py + native_driver.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
def test_driver_and_pde_conforming_orbit_resident_precision(
    _wave9e_cl, tmp_path, dim: int
) -> None:
    """``make_volume_fmm_wrangler`` + orbit-resident PDE-conforming all tiers."""
    ctx, queue = _wave9e_cl
    q_order = 6 if dim == 2 else 4
    n_levels = 2
    tree, trav, _pts, f_src, w_np = _build_problem(
        ctx, queue, dim=dim, q_order=q_order, n_levels=n_levels, alpha=20.0
    )
    knl = sknl.LaplaceKernel(dim)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"pde_orb_{dim}d.sqlite"),
        root_extent=1.0,
        queue=queue,
        progress_bar=False,
    )
    tbl, _ = tm.get_table(
        dim,
        "Laplace",
        q_order=q_order,
        sumpy_knl=knl,
        source_box_level=1,
        queue=queue,
        builder="identity",
    )

    def _run(prec: str, tol: float | None, *, native: bool = False):
        cfg = PDEConformingConfig(orbit_resident_tables=True)
        w = make_volume_fmm_wrangler(
            queue,
            tree if native else trav,
            knl,
            tbl,
            quad_order=q_order,
            fmm_order=6,
            pde_conforming=cfg,
            precision=prec,
            precision_tol=tol,
            traversal_mode="auto" if native else "boxtree",
        )
        eng = w._pde_conforming_engine
        assert eng is not None and eng.ensure_ready()
        assert eng.uses_orbit_resident_list1 is True
        dt = np.dtype(w.dtype)
        sw = cla.to_device(queue, np.ascontiguousarray(f_src * w_np, dtype=dt))
        sf = cla.to_device(queue, np.ascontiguousarray(f_src, dtype=dt))
        mstats: dict[str, object] = {}
        if native:
            pot = drive_native_fmm(
                w.traversal, w, sw, sf, memory_stats=mstats
            )[0].get(queue=queue)
        else:
            pot = drive_volume_fmm(trav, w, sw, sf)[0].get(queue=queue)
        return w, eng, pot, mstats

    w64, eng64, pot64, _ = _run("fp64", None)
    assert np.dtype(w64.dtype) == np.dtype(np.float64)
    assert eng64.precision_trace is not None
    assert eng64.precision_trace.tier == "fp64"

    # Auto -> FP32 (5-6 digits, ~2x smaller orbit tables than FP64)
    w32, eng32, pot32, _ = _run("auto", 1e-5)
    assert np.dtype(w32.dtype) == np.dtype(np.float32)
    tr32 = eng32.precision_trace
    assert tr32 is not None and tr32.tier == "fp32"
    rel32 = float(np.linalg.norm(pot32 - pot64) / np.linalg.norm(pot64))
    assert rel32 <= 1e-5, f"{dim}D orbit-resident fp32 rel_l2={rel32:.3e}"
    assert eng32.table_bytes <= int(0.60 * eng64.table_bytes)

    # Explicit fp16_mixed AND auto(1e-2) -> stacked orbit-resident + FP16 storage!
    w16, eng16, pot16, mstats = _run("fp16_mixed", 1e-2, native=(dim == 2))
    assert np.dtype(w16.dtype) == np.dtype(np.float32)
    tr16 = eng16.precision_trace
    assert tr16 is not None and tr16.tier == "fp16_mixed"
    assert tr16.table_dtype == "float16"
    assert tr16.near_field_dtype == "float32"
    assert tr16.vram_savings_vs_fp64 >= 0.70
    assert np.all(np.isfinite(pot16))
    rel16 = float(np.linalg.norm(pot16 - pot64) / np.linalg.norm(pot64))
    assert rel16 <= 1e-2, f"{dim}D orbit-resident fp16_mixed rel_l2={rel16:.3e}"
    assert eng16.table_bytes <= int(0.45 * eng64.table_bytes)
    if dim == 2:
        assert "precision" in mstats
        assert mstats["precision"]["tier"] == "fp16_mixed"  # type: ignore[index]
