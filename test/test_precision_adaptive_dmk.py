# SPDX-License-Identifier: MIT
"""Tests for precision-adaptive mode (FP64/FP32/FP16/mixed/auto) in vol_box_dmk."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, Schedule, decided_facts, emit_code
from loopty.perf.cost_model import analyze_schedule

import pyopencl as cl

from volumential._runtime.precision import (
    PrecisionReport,
    PrecisionTrace,
    per_box_rescale,
    per_box_rescale_device,
    per_box_unscale,
    per_box_unscale_device,
    resolve_precision,
)
from volumential._runtime.tensor_ops import (
    fused_3d_box_contract_plan,
    per_box_absmax_schedule,
    per_box_quantize_fp16_schedule,
    per_box_unpack_fp16_schedule,
)
from volumential.dmk import (
    LaplaceDMKKernel,
    make_box_dmk_solver,
    ops as dmk_ops,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


# ---------------------------------------------------------------------------
# 1. Shared precision resolver & per-box FP16 rescaling tests
# ---------------------------------------------------------------------------


def test_resolve_precision_rules_and_reports() -> None:
    """Verify deterministic precision resolution across all modes and tolerances."""
    rep_def = resolve_precision()
    assert isinstance(rep_def, PrecisionReport)
    assert rep_def.requested == "fp64"
    assert rep_def.resolved == "fp64"
    assert rep_def.work_real_dtype == np.dtype(np.float64)
    assert rep_def.work_complex_dtype == np.dtype(np.complex128)
    assert rep_def.storage_dtype == np.dtype(np.float64)
    assert rep_def.vram_ratio_vs_fp64 == 1.0
    assert rep_def.stage_dtypes["geometry"] == "float64"
    assert rep_def.stage_dtypes["tables"] == "float64"

    rep_legacy32 = resolve_precision(None, dtype=np.float32)
    assert rep_legacy32.resolved == "fp32"
    assert rep_legacy32.work_real_dtype == np.dtype(np.float32)
    assert rep_legacy32.work_complex_dtype == np.dtype(np.complex64)
    assert rep_legacy32.vram_ratio_vs_fp64 == 0.5

    rep_auto_9 = resolve_precision("auto", eps=1e-9)
    rep_auto_5 = resolve_precision("auto", eps=1e-5)
    rep_auto_2 = resolve_precision("auto", eps=1e-2)
    assert rep_auto_9.resolved == "fp64"
    assert rep_auto_5.resolved == "fp32"
    assert rep_auto_2.resolved == "fp16"
    assert rep_auto_2.storage_dtype == np.dtype(np.float16)
    assert rep_auto_2.work_real_dtype == np.dtype(np.float32)
    assert rep_auto_2.vram_ratio_vs_fp64 == 0.25

    rep_no_fp16 = resolve_precision("auto", eps=1e-2, has_fp16=False)
    assert rep_no_fp16.resolved == "fp32"

    rep_mix = resolve_precision("mixed", eps=1e-6)
    assert rep_mix.resolved == "mixed"
    assert rep_mix.stage_dtypes["p2pw"] == "complex64"
    assert rep_mix.stage_dtypes["local"] == "float64"
    assert rep_mix.stage_dtypes["output_accum"] == "float64"

    with pytest.raises(ValueError, match="unknown precision"):
        resolve_precision("fp8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eps must be positive"):
        resolve_precision("auto", eps=-1.0)


def test_per_box_rescale_host_and_device_extreme_ranges() -> None:
    """Per-box FP16 rescale/unscale avoids overflow/underflow from 1e-30 to 1e+30."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    rng = np.random.default_rng(123)
    scales_in = np.array(
        [1e5, 1e-5, 0.0, 1.0, 1e12, 1e-12, 1e30, 1e-30, -3.5, 42.0],
        dtype=np.float32,
    )
    raw = rng.standard_normal((scales_in.size, 64)).astype(np.float32) * (
        scales_in[:, None]
    )
    raw[3, :6] = np.array(
        [0.0, 1.0, -1.0, 2.0**-14, 2.0**-15, 2.0**-24], dtype=np.float32
    )

    # Host round-trip
    f16_h, sc_h = per_box_rescale(raw)
    assert f16_h.dtype == np.dtype(np.float16)
    assert sc_h.dtype == np.dtype(np.float32)
    rec_h = per_box_unscale(f16_h, sc_h, out_dtype=np.float32)
    assert np.all(np.isfinite(rec_h))
    assert np.all(rec_h[2] == 0.0)

    # Device round-trip (bit-exact IEEE-754 binary16 view parity)
    bits_dev, sc_dev, evt = per_box_rescale_device(queue, raw)
    assert bits_dev.dtype == np.dtype(np.uint16)
    assert bits_dev.nbytes == raw.size * 2
    rec_dev, evt2 = per_box_unscale_device(queue, bits_dev, sc_dev, wait_for=[evt])
    evt2.wait()

    bits_host = bits_dev.get(queue)
    sc_host = sc_dev.get(queue)
    rec_host = rec_dev.get(queue)
    assert np.all(np.isfinite(rec_host))
    # Device binary16 bits match NumPy float16 view bit-for-bit on unpack
    rec_via_np = bits_host.view(np.float16).astype(np.float32) * sc_host[:, None]
    assert np.max(np.abs(rec_host - rec_via_np)) == 0.0

    for b in range(raw.shape[0]):
        ref_b = raw[b].astype(np.float64)
        nrm = float(np.linalg.norm(ref_b))
        err = float(np.linalg.norm(rec_host[b].astype(np.float64) - ref_b))
        rel = err / nrm if nrm > 0.0 else err
        assert rel < 1e-3, f"box {b} (scale={scales_in[b]}) rel={rel:.3e}"


# ---------------------------------------------------------------------------
# 2. Zero-double OpenCL C & 0 REFUTED obligations for FP32 / FP16 kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("s_in", "s_out", "x_dt", "m_dt", "o_dt", "max_nc0"),
    [
        ((8, 8, 8), (13, 13, 7), np.float32, np.complex64, np.complex64, 1),
        ((13, 13, 7), (8, 8, 8), np.complex64, np.complex64, np.float32, 1),
        ((12, 12, 12), (19, 19, 10), np.float32, np.complex64, np.complex64, 1),
        ((19, 19, 10), (12, 12, 12), np.complex64, np.complex64, np.float32, 1),
        ((16, 16, 16), (25, 25, 13), np.float32, np.complex64, np.complex64, 3),
        ((25, 25, 13), (16, 16, 16), np.complex64, np.complex64, np.float32, 1),
    ],
)
def test_fp32_3d_box_fused_zero_double_and_zero_refuted(
    s_in: tuple[int, int, int],
    s_out: tuple[int, int, int],
    x_dt: type,
    m_dt: type,
    o_dt: type,
    max_nc0: int,
) -> None:
    """FP32/Complex64 1-WG-per-box OpenCL C uses no ``double`` and has 0 REFUTED."""
    plan = fused_3d_box_contract_plan(
        s_in,
        s_out,
        x_dtype=x_dt,
        mat_dtype=m_dt,
        out_dtype=o_dt,
        local_mem_budget=49152,
    )
    assert plan is not None
    sched, n_c0 = plan
    assert n_c0 <= max_nc0

    code = emit_code(sched)
    body = code.split("__kernel", 1)[-1]
    assert "double" not in body, f"Unexpected double promotion in FP32 code:\n{body}"

    rep = analyze_schedule(sched, device="generic_gpu")
    hi = [w for w in rep.warnings if w.severity == "high"]
    assert not hi, f"Unexpected high-severity GPU warnings: {hi}"

    oracle = IslOracle()
    for fact in decided_facts(sched._traced):
        assert fact.status is not Status.REFUTED, fact
        if fact.status is Status.ASSUMED:
            verdict = oracle.decide(fact.term)
            assert verdict.ok, f"{fact} -> {verdict}"


def test_dmk_and_fp16_kernels_zero_double_in_fp32() -> None:
    """All DMK runtime kernels and FP16 pack/unpack kernels emit zero ``double``."""
    f32, c64 = np.float32, np.complex64
    t_val = dmk_ops.T_val
    t_src = dmk_ops.T_src
    t_sym = dmk_ops.T_sym
    t_shift = dmk_ops.T_shift
    t_out = dmk_ops.T_out

    schedules = [
        (
            "pw_axis_shift",
            Schedule(
                dmk_ops.pw_axis_shift_kernel.specialize(
                    {t_src: c64, t_shift: c64, t_out: c64}
                ),
                target="opencl",
            ),
        ),
        (
            "pw_axis_shift_slice",
            Schedule(
                dmk_ops.pw_axis_shift_slice_kernel.specialize(
                    {t_src: c64, t_shift: c64, t_out: c64}
                ),
                target="opencl",
            ),
        ),
        (
            "pw_axis_shift_symbol",
            Schedule(
                dmk_ops.pw_axis_shift_symbol_kernel.specialize(
                    {t_src: c64, t_sym: f32, t_shift: c64, t_out: c64}
                ),
                target="opencl",
            ),
        ),
        (
            "sog_sweep_first",
            Schedule(
                dmk_ops.box_dmk_sog_sweep_first_kernel.specialize({t_val: f32}),
                target="opencl",
            ),
        ),
        (
            "sog_sweep_mid",
            Schedule(
                dmk_ops.box_dmk_sog_sweep_mid_kernel.specialize({t_val: f32}),
                target="opencl",
            ),
        ),
        (
            "sog_reduce",
            Schedule(
                dmk_ops.box_dmk_sog_reduce_kernel.specialize({t_val: f32}),
                target="opencl",
            ),
        ),
        ("per_box_absmax_gpu", per_box_absmax_schedule("gpu")),
        ("per_box_quantize_fp16_gpu", per_box_quantize_fp16_schedule("gpu", 64, 1)),
        ("per_box_unpack_fp16_gpu", per_box_unpack_fp16_schedule("gpu", 64, 1)),
    ]
    for name, sc in schedules:
        body = emit_code(sc).split("__kernel", 1)[-1]
        assert "double" not in body, f"{name} unexpectedly promoted to double"


# ---------------------------------------------------------------------------
# 3. End-to-end 2D & 3D vol_box_dmk precision-adaptive accuracy & VRAM tests
# ---------------------------------------------------------------------------


def _build_box_dmk_problem(
    ctx: cl.Context,
    queue: cl.CommandQueue,
    dim: int,
    q_order: int,
    n_levels: int = 1,
):
    """Build a smooth Gaussian volume test problem on a 2D or 3D uniform tree."""
    if dim == 2:
        mesh = MeshGen2D(q_order, n_levels, a=-0.5, b=0.5, queue=queue)
    else:
        mesh = MeshGen3D(q_order, n_levels, a=-0.5, b=0.5, queue=queue)
    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    r2 = np.sum(pts * pts, axis=1)
    f_src = np.exp(-35.0 * r2).astype(np.float64)
    _, _, tree, trav = build_geometry_info(
        ctx, queue, dim, q_order, mesh, a=-0.5, b=0.5
    )
    return tree, trav, f_src, w_np


def test_vol_box_dmk_fp64_bit_exact_default() -> None:
    """``precision='fp64'`` is bit-for-bit identical to default behavior."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    tree, trav, f_src, w_np = _build_box_dmk_problem(ctx, queue, 3, q_order=6)
    knl = LaplaceDMKKernel(3)

    s_default = make_box_dmk_solver(queue, tree, knl, trav=trav, eps=1e-7, q_order=6)
    s_fp64 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-7, q_order=6, precision="fp64"
    )
    u_default = s_default.evaluate(f_src, q_weights=w_np)
    u_fp64 = s_fp64.evaluate(f_src, q_weights=w_np)
    assert u_default.dtype == np.dtype(np.float64)
    assert u_fp64.dtype == np.dtype(np.float64)
    assert np.array_equal(u_default, u_fp64)
    assert s_fp64.precision_report.resolved == "fp64"


@pytest.mark.parametrize(
    ("dim", "q_order"),
    [(2, 6), (3, 6), (3, 8)],
)
def test_vol_box_dmk_fp32_accuracy_and_vram(dim: int, q_order: int) -> None:
    """``precision='fp32'`` achieves ``rel_l2 < 1e-5`` and 2x lower proxy memory."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    tree, trav, f_src, _ = _build_box_dmk_problem(ctx, queue, dim, q_order=q_order)
    knl = LaplaceDMKKernel(dim)

    s64 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-5, q_order=q_order, precision="fp64"
    )
    s32 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-5, q_order=q_order, precision="fp32"
    )
    u64 = s64.evaluate(f_src)
    u32 = s32.evaluate(f_src)
    assert u32.dtype == np.dtype(np.float64)  # matches caller's float64 input
    rel = float(np.linalg.norm(u32 - u64) / np.linalg.norm(u64))
    assert rel < 1e-5, f"{dim}D q={q_order} fp32 rel_l2={rel:.3e}"

    # Verify ~2x lower persistent proxy buffer memory vs FP64
    mem_ratio = s32.proxy_memory_bytes / s64.proxy_memory_bytes
    assert 0.45 <= mem_ratio <= 0.55, (
        f"expected ~0.5x proxy memory, got {mem_ratio:.3f}"
    )

    # Verify return_work_dtype=True and float32 input preserve float32 output
    u32_work = s32.evaluate(f_src, return_work_dtype=True)
    u32_f32in = s32.evaluate(f_src.astype(np.float32))
    assert u32_work.dtype == np.dtype(np.float32)
    assert u32_f32in.dtype == np.dtype(np.float32)


@pytest.mark.parametrize("dim", [2, 3])
def test_vol_box_dmk_fp16_accuracy_vram_and_extreme_amplitudes(dim: int) -> None:
    """``precision='fp16'`` hits ``rel_l2 < 5e-3`` at ``1e5`` and ``1e-5`` scale."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    tree, trav, f_src, w_np = _build_box_dmk_problem(ctx, queue, dim, q_order=6)
    knl = LaplaceDMKKernel(dim)

    s64 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-2, q_order=6, precision="fp64"
    )
    s16 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-2, q_order=6, precision="fp16"
    )
    u64 = s64.evaluate(f_src)
    u16 = s16.evaluate(f_src)
    assert np.all(np.isfinite(u16))
    rel = float(np.linalg.norm(u16 - u64) / np.linalg.norm(u64))
    assert rel < 5e-3, f"{dim}D fp16 rel_l2={rel:.3e}"

    # Explicit q_weights path also uses per-box FP16 cleanly
    u16_w = s16.evaluate(f_src, q_weights=w_np)
    assert np.all(np.isfinite(u16_w))
    rel_w = float(np.linalg.norm(u16_w - u64) / np.linalg.norm(u64))
    assert rel_w < 5e-3, f"{dim}D fp16 (q_weights) rel_l2={rel_w:.3e}"

    # Extreme amplitude scaling: 1e5 * rho and 1e-5 * rho must NOT overflow/underflow
    for amp in (1e5, 1e-5):
        u16_amp = s16.evaluate(amp * f_src)
        assert np.all(np.isfinite(u16_amp)), f"NaN/Inf for amplitude={amp}"
        rel_amp = float(
            np.linalg.norm(u16_amp - amp * u64) / np.linalg.norm(amp * u64)
        )
        assert rel_amp < 5e-3, f"{dim}D fp16 amp={amp} rel_l2={rel_amp:.3e}"

    # Persistent proxy memory is ~0.25x of FP64 (2 B/elem + 4 B/box scale)
    mem_ratio = s16.proxy_memory_bytes / s64.proxy_memory_bytes
    assert mem_ratio < 0.30, f"expected ~0.25x proxy memory, got {mem_ratio:.3f}"


def test_vol_box_dmk_mixed_auto_and_trace_precision() -> None:
    """Verify ``mixed`` accuracy, ``auto`` eps dispatch, and ``trace_precision``."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    # Use a 2-level 3D tree where the local 1/h^2 Laplacian tail is stronger
    tree, trav, f_src, _ = _build_box_dmk_problem(
        ctx, queue, 3, q_order=6, n_levels=2
    )
    knl = LaplaceDMKKernel(3)

    s64 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-7, q_order=6, precision="fp64"
    )
    s32 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-7, q_order=6, precision="fp32"
    )
    smix = make_box_dmk_solver(
        queue,
        tree,
        knl,
        trav=trav,
        eps=1e-7,
        q_order=6,
        precision="mixed",
        trace_precision=True,
    )
    u64 = s64.evaluate(f_src)
    u32 = s32.evaluate(f_src)
    umix = smix.evaluate(f_src)

    rel_32 = float(np.linalg.norm(u32 - u64) / np.linalg.norm(u64))
    rel_mix = float(np.linalg.norm(umix - u64) / np.linalg.norm(u64))
    assert rel_mix < 1e-6, f"mixed rel_l2={rel_mix:.3e}"
    # Mixed keeps local residual + output accumulation in FP64
    assert rel_mix <= max(rel_32 * 1.15, 5e-7), (
        f"mixed ({rel_mix:.3e}) should match/improve on fp32 ({rel_32:.3e})"
    )

    trace = smix.last_precision_trace
    assert isinstance(trace, PrecisionTrace)
    t_dict = trace.as_dict()
    for stage_name in (
        "proxy_q_upward",
        "proxy_u_pw",
        "smooth_potential",
        "total_potential",
    ):
        assert stage_name in t_dict
        assert np.isfinite(t_dict[stage_name]["rel_l2_vs_fp64"])
    assert t_dict["total_potential"]["rel_l2_vs_fp64"] == pytest.approx(
        rel_mix, rel=1e-3, abs=1e-12
    )

    # Auto mode dispatches across eps in {1e-9, 1e-5, 1e-2}
    from volumential._runtime.precision import device_has_native_fp16

    auto_coarse = (
        "fp16" if device_has_native_fp16(queue.device, backend="opencl") else "fp32"
    )
    for eps_val, expected_mode, tol in (
        (1e-9, "fp64", 1e-12),
        (1e-5, "fp32", 1e-5),
        (1e-2, auto_coarse, 5e-3),
    ):
        s_auto = make_box_dmk_solver(
            queue, tree, knl, trav=trav, eps=eps_val, q_order=6, precision="auto"
        )
        assert s_auto.precision_report.resolved == expected_mode
        s_ref = make_box_dmk_solver(
            queue, tree, knl, trav=trav, eps=eps_val, q_order=6, precision="fp64"
        )
        u_auto = s_auto.evaluate(f_src)
        u_ref = s_ref.evaluate(f_src)
        rel_a = float(np.linalg.norm(u_auto - u_ref) / np.linalg.norm(u_ref))
        assert rel_a < tol, (
            f"auto(eps={eps_val}) -> {expected_mode}: rel={rel_a:.3e}"
        )
