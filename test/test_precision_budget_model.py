# SPDX-License-Identifier: MIT
"""Unit tests for the declarative ``BoxCodePrecisionModel`` and budget invariants."""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from volumential._runtime import precision as prec_mod
from volumential._runtime.precision import (
    AUTO_FP32_MAX_EPS,
    AUTO_FP64_MAX_EPS,
    DEFAULT_PRECISION_MODEL,
    DEFAULT_PRECISION_POLICY,
    FP16_MAX_NORMAL,
    FP16_MIN_NORMAL,
    FP32_MAX_NORMAL,
    FP32_MIN_NORMAL,
    LINEAR_RESCALE_MAX_ABS,
    LINEAR_RESCALE_MIN_ABS,
    VALID_PRECISION_MODES,
    BoxCodePrecisionModel,
    DynamicRangeCheck,
    PrecisionBudgetEvaluation,
    PrecisionPolicy,
    PrecisionReport,
    PrecisionStageError,
    PrecisionTrace,
    auto_precision_tol_for_quad_order,
    check_geometry_fp32_safe,
    compute_linear_rescale_factor,
    compute_stage_rel_l2,
    device_has_native_fp16,
    device_is_cpu,
    device_supports_fp16,
    fp16_compressed_table_safe,
    per_box_rescale,
    per_box_unscale,
    resolve_precision,
    select_precision,
)


def test_public_exports_backwards_compatible() -> None:
    """Every historical symbol remains exported from ``_runtime.precision``."""
    expected = {
        "AUTO_FP32_MAX_EPS",
        "AUTO_FP64_MAX_EPS",
        "DEFAULT_PRECISION_MODEL",
        "DEFAULT_PRECISION_POLICY",
        "FP16_MAX_NORMAL",
        "FP16_MIN_NORMAL",
        "FP32_MAX_NORMAL",
        "FP32_MIN_NORMAL",
        "LINEAR_RESCALE_MAX_ABS",
        "LINEAR_RESCALE_MIN_ABS",
        "VALID_PRECISION_MODES",
        "BoxCodePrecisionModel",
        "DynamicRangeCheck",
        "PrecisionBudgetEvaluation",
        "PrecisionMode",
        "PrecisionPolicy",
        "PrecisionReport",
        "PrecisionStageError",
        "PrecisionTier",
        "PrecisionTrace",
        "ResolvedPrecisionMode",
        "auto_precision_tol_for_quad_order",
        "check_geometry_fp32_safe",
        "compute_linear_rescale_factor",
        "compute_stage_rel_l2",
        "device_has_native_fp16",
        "device_is_cpu",
        "device_supports_fp16",
        "fp16_compressed_table_safe",
        "per_box_rescale",
        "per_box_rescale_device",
        "per_box_unscale",
        "per_box_unscale_device",
        "resolve_precision",
        "select_precision",
    }
    assert expected.issubset(set(prec_mod.__all__))
    assert frozenset(
        {"auto", "fp64", "fp32", "fp16", "fp16_mixed", "mixed"}
    ) == VALID_PRECISION_MODES
    assert math.isclose(FP16_MAX_NORMAL, 65504.0)
    assert math.isclose(FP16_MIN_NORMAL, 2.0**-14)
    assert FP32_MAX_NORMAL > 1e38
    assert FP32_MIN_NORMAL < 1e-37
    assert math.isclose(LINEAR_RESCALE_MIN_ABS, 1e-12)
    assert math.isclose(LINEAR_RESCALE_MAX_ABS, 1e12)


def test_analytical_rounding_floor_composition() -> None:
    """Composed floor equals max of leaf, table, basis, and accumulation floors."""
    u16 = 0.5 * float(np.finfo(np.float16).eps)
    u32 = 0.5 * float(np.finfo(np.float32).eps)
    u64 = 0.5 * float(np.finfo(np.float64).eps)
    model = DEFAULT_PRECISION_MODEL

    # Unconditioned low-order 3D fp16
    ev_low = model.evaluate_floor(
        "fp16", tol=1e-3, dim=3, quad_order=8, pde_conforming=True
    )
    assert isinstance(ev_low, PrecisionBudgetEvaluation)
    assert ev_low.meets_tol is True
    assert ev_low.conditioned_fp16 is False
    assert ev_low.stage_floors["leaf"] == pytest.approx(u16)
    assert ev_low.stage_floors["table"] == pytest.approx(u16)
    assert ev_low.stage_floors["basis"] == pytest.approx(u32)
    assert ev_low.stage_floors["accum"] == pytest.approx(u32)
    assert ev_low.composed_floor == pytest.approx(max(ev_low.stage_floors.values()))

    # High-order 2D q=15 crosses FP16 amplification onset (0.28 * 15^2 = 63 >= 60)
    ev_2d_15 = model.evaluate_floor(
        "fp16", tol=1e-3, dim=2, quad_order=15, pde_conforming=True
    )
    assert ev_2d_15.conditioned_fp16 is True
    assert ev_2d_15.meets_tol is False
    assert ev_2d_15.stage_floors["leaf"] == pytest.approx(2.0 * (0.28 * 225.0) * u16)
    assert ev_2d_15.stage_floors["table"] == pytest.approx(
        ev_2d_15.stage_floors["leaf"]
    )
    assert ev_2d_15.composed_floor == pytest.approx(ev_2d_15.stage_floors["leaf"])

    # High-order 3D q=14 crosses FP16 and FP32 onsets (0.15 * 14^3 = 411.6 >= 400)
    ev_3d_14 = model.evaluate_floor(
        "fp32", tol=1e-5, dim=3, quad_order=14, pde_conforming=True
    )
    assert ev_3d_14.conditioned_fp32 is True
    assert ev_3d_14.meets_tol is False
    assert ev_3d_14.stage_floors["basis"] == pytest.approx(
        2.0 * (0.15 * 14**3) * u32
    )
    assert ev_3d_14.composed_floor == pytest.approx(ev_3d_14.stage_floors["basis"])

    # Relaxed tol=1e-4 at 3D q=14 exceeds the fp32 basis floor (~4.9e-5)
    ev_3d_14_ok = model.evaluate_floor(
        "fp32", tol=1e-4, dim=3, quad_order=14, pde_conforming=True
    )
    assert ev_3d_14_ok.meets_tol is True

    # fp64 floor sits at u_64
    ev_64 = model.evaluate_floor(
        "fp64", tol=1e-12, dim=3, quad_order=16, pde_conforming=True
    )
    assert ev_64.meets_tol is True
    assert ev_64.composed_floor == pytest.approx(u64)


def test_coupled_promotion_invariant_no_split_brain() -> None:
    """Coupled promotion never leaves leaf density in fp16 while tables are fp32."""
    fmt_rank = {"fp16": 0, "fp32": 1, "fp64": 2}
    model = BoxCodePrecisionModel()

    for dim in (1, 2, 3, 4):
        for q in (4, 8, 10, 11, 12, 14, 15, 16, 20, 24):
            for tol in (1e-9, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
                for has_fp16 in (False, True):
                    for pde in (False, True):
                        ev = model.promote_coupled(
                            "fp16",
                            tol=tol,
                            has_fp16=has_fp16,
                            dim=dim,
                            quad_order=q,
                            pde_conforming=pde,
                        )
                        # Structural coupled-promotion invariant:
                        fmts = ev.coupled_formats
                        assert fmts["leaf"] == fmts["table"]
                        assert fmt_rank[fmts["accum"]] >= fmt_rank[fmts["table"]]
                        assert fmt_rank[fmts["basis"]] >= fmt_rank[fmts["accum"]]
                        assert ev.meets_tol is True
                        if not has_fp16:
                            assert ev.mode != "fp16"
                            assert fmts["leaf"] != "fp16"
                            assert fmts["table"] != "fp16"


def test_declarative_resolve_precision_coupled_and_warnings() -> None:
    """``resolve_precision`` promotes coupled stages and warns on FP16 floors."""
    # Auto with quad_order + dim + pde_conforming resolves in one call
    r_3d_q14 = resolve_precision(
        "auto", eps=1e-6, dim=3, quad_order=14, pde_conforming=True
    )
    assert r_3d_q14.resolved == "fp64"
    assert r_3d_q14.fallback_reason == "high_order_fp32_conditioning"
    assert r_3d_q14.storage_dtype == np.dtype(np.float64)

    r_2d_q15 = resolve_precision(
        "auto", eps=1e-3, dim=2, quad_order=15, pde_conforming=True
    )
    assert r_2d_q15.resolved == "fp32"
    assert r_2d_q15.fallback_reason == "high_order_fp16_conditioning"
    assert r_2d_q15.storage_dtype == np.dtype(np.float32)

    # Explicit fp16_mixed with high-order floor emits one UserWarning and promotes
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r_exp = resolve_precision(
            "fp16_mixed", eps=1e-3, dim=2, quad_order=16, pde_conforming=True
        )
    assert r_exp.resolved == "fp32"
    assert r_exp.source == "fallback_tol_floor"
    assert r_exp.fallback_reason == "high_order_fp16_table_promoted_fp32"
    assert r_exp.storage_dtype == np.dtype(np.float32)
    assert len(wrec) == 1
    assert issubclass(wrec[0].category, UserWarning)
    assert "binary16" in str(wrec[0].message)

    # Explicit fp16_mixed with tol < fp64_max_tol promotes directly to fp64
    with warnings.catch_warnings(record=True) as wrec64:
        warnings.simplefilter("always")
        r_exp64 = resolve_precision("fp16_mixed", eps=1e-8)
    assert r_exp64.resolved == "fp64"
    assert r_exp64.fallback_reason == "fp16_tol_below_floor"
    assert len(wrec64) == 1

    # select_precision forwards warn_on_tol_floor cleanly
    with warnings.catch_warnings(record=True) as w_quiet:
        warnings.simplefilter("always")
        r_quiet = select_precision(
            1e-5, precision="fp16_mixed", warn_on_tol_floor=False
        )
    assert r_quiet.resolved == "fp32"
    assert len(w_quiet) == 0

    # Geometry guard directly inside resolve_precision
    r_geom = resolve_precision(
        "fp32", dim=3, root_extent=1e-12, min_level=3, max_level=3
    )
    assert r_geom.resolved == "fp64"
    assert r_geom.fallback_reason == "geometry_scale_underflow"

    no_fb = PrecisionPolicy(allow_fallback=False)
    with pytest.raises(OverflowError, match="Domain geometry scale"):
        resolve_precision(
            "fp32",
            dim=3,
            root_extent=1e-12,
            min_level=3,
            max_level=3,
            policy=no_fb,
        )


def test_loopty_precision_budget_integration_or_clean_fallback() -> None:
    """``to_loopty_budget`` builds a Loopty PrecisionBudget on >=0.22.0 or None."""
    budget = DEFAULT_PRECISION_MODEL.to_loopty_budget(
        "fp32", target_tol=1e-5, dim=3, quad_order=10, pde_conforming=True
    )
    try:
        from loopty.verify.precision.budget import PrecisionBudget
    except Exception:
        assert budget is None
    else:
        assert isinstance(budget, PrecisionBudget)
        assert budget.target_tol == pytest.approx(1e-5)
        assert budget.input_formats["leaf_density"] == "fp32"
        assert budget.input_formats["near_tables"] == "fp32"
        assert budget.cond_factors["near_field"] == pytest.approx(0.15 * 10**3)


def test_legacy_helpers_parity_and_telemetry() -> None:
    """Legacy helpers and telemetry objects preserve exact #545/#558 semantics."""
    # CPU / GPU detection
    cpu_dev = SimpleNamespace(type=1 << 1)
    gpu_dev = SimpleNamespace(type=1 << 2)
    assert device_supports_fp16(cpu_dev) is True
    assert device_is_cpu(cpu_dev, backend="opencl") is True
    assert device_is_cpu(gpu_dev, backend="opencl") is False
    assert device_is_cpu(gpu_dev, backend="loopty-c") is True
    assert device_has_native_fp16(cpu_dev, backend="opencl") is False
    assert device_has_native_fp16(gpu_dev, backend="opencl") is True

    # #545/#558 order thresholds
    for q in (8, 12, 14):
        assert fp16_compressed_table_safe(1e-3, quad_order=q, dim=2)
    for q in (15, 16, 24):
        assert not fp16_compressed_table_safe(1e-3, quad_order=q, dim=2)
    for q in (4, 8, 10):
        assert fp16_compressed_table_safe(1e-3, quad_order=q, dim=3)
    for q in (11, 12, 16):
        assert not fp16_compressed_table_safe(1e-3, quad_order=q, dim=3)
    assert (
        auto_precision_tol_for_quad_order(1e-6, quad_order=14, dim=3)
        < AUTO_FP64_MAX_EPS
    )
    assert (
        AUTO_FP64_MAX_EPS
        <= auto_precision_tol_for_quad_order(1e-3, quad_order=15, dim=2)
        < AUTO_FP32_MAX_EPS
    )

    # Host rescaling & telemetry
    arr = np.array([[1e6, -5e5, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    f16, sc = per_box_rescale(arr)
    rec = per_box_unscale(f16, sc, out_dtype=np.float64)
    rel, max_abs, ref_l2 = compute_stage_rel_l2(rec, arr)
    assert rel < 1e-3
    assert max_abs >= 0.0 and ref_l2 > 0.0
    assert compute_linear_rescale_factor([arr]) == 1.0
    assert check_geometry_fp32_safe(1.0, dim=3, min_level=1, max_level=4).fp32_safe

    rep = DEFAULT_PRECISION_POLICY.select(1e-5)
    tr = PrecisionTrace(
        report=rep,
        stages=[PrecisionStageError("list1", "float32", rel, max_abs, ref_l2)],
        table_bytes=512,
        fp64_table_bytes=1024,
    )
    assert isinstance(rep, PrecisionReport)
    assert rep.to_dict()["tier"] == "fp32"
    assert tr.summary()["vram_savings_vs_fp64"] == pytest.approx(0.5)
    assert isinstance(
        DEFAULT_PRECISION_POLICY.check_dynamic_range(arr), DynamicRangeCheck
    )
