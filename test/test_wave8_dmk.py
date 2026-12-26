# SPDX-License-Identifier: MIT
"""Wave-8c tests: 1-WG-per-box zero-amplification 3D DMK ``p2pw``/``pw2p``."""

from __future__ import annotations

import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import PerformanceWarning, emit_code
from loopty.perf.cost_model import analyze_schedule

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.tensor_ops import (
    fused_3d_box_contract_plan,
    fused_3d_box_contract_schedule,
    tensor_contract_nd,
)
from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


_DMK_3D_SHAPES = [
    # p2pw (float64 -> complex128) across q = 6, 8, 12, 14, 16
    (
        "p2pw_q6",
        (6, 6, 6),
        (11, 11, 6),
        np.float64,
        np.complex128,
        np.complex128,
        False,
    ),
    (
        "p2pw_q8",
        (9, 9, 9),
        (13, 13, 7),
        np.float64,
        np.complex128,
        np.complex128,
        False,
    ),
    (
        "p2pw_q12",
        (12, 12, 12),
        (17, 17, 9),
        np.float64,
        np.complex128,
        np.complex128,
        False,
    ),
    (
        "p2pw_q14",
        (14, 14, 14),
        (21, 21, 11),
        np.float64,
        np.complex128,
        np.complex128,
        False,
    ),
    (
        "p2pw_q16",
        (16, 16, 16),
        (25, 25, 13),
        np.float64,
        np.complex128,
        np.complex128,
        False,
    ),
    # pw2p (complex128 -> float64, take_real=True) across q = 6, 8, 12, 14, 16
    (
        "pw2p_q6",
        (11, 11, 6),
        (6, 6, 6),
        np.complex128,
        np.complex128,
        np.float64,
        True,
    ),
    (
        "pw2p_q8",
        (13, 13, 7),
        (9, 9, 9),
        np.complex128,
        np.complex128,
        np.float64,
        True,
    ),
    (
        "pw2p_q12",
        (17, 17, 9),
        (12, 12, 12),
        np.complex128,
        np.complex128,
        np.float64,
        True,
    ),
    (
        "pw2p_q14",
        (21, 21, 11),
        (14, 14, 14),
        np.complex128,
        np.complex128,
        np.float64,
        True,
    ),
    (
        "pw2p_q16",
        (25, 25, 13),
        (16, 16, 16),
        np.complex128,
        np.complex128,
        np.float64,
        True,
    ),
]


def _rand_arr(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    """Return a reproducible contiguous real or complex test array."""
    dt = np.dtype(dtype)
    if dt.kind == "c":
        return np.ascontiguousarray(
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
            dtype=dt,
        )
    return np.ascontiguousarray(rng.standard_normal(shape), dtype=dt)


def _mock_gpu(local_mem_size: int = 65536, max_wg: int = 1024):
    """Create a portable mock OpenCL GPU descriptor for codegen tests."""
    return SimpleNamespace(
        type=cl.device_type.GPU,
        local_mem_size=local_mem_size,
        max_work_group_size=max_wg,
        max_work_item_sizes=(max_wg, max_wg, 64),
    )


@pytest.mark.parametrize(
    ("label", "s_in", "s_out", "x_dt", "m_dt", "o_dt", "_take_real"),
    _DMK_3D_SHAPES,
)
@pytest.mark.parametrize("max_wg", [1024, 256])
def test_3d_box_fused_codegen_zero_amplification_and_cost_model(
    label: str,
    s_in: tuple[int, int, int],
    s_out: tuple[int, int, int],
    x_dt,
    m_dt,
    o_dt,
    _take_real: bool,
    max_wg: int,
) -> None:
    """Verify 1-WG-per-box codegen (1x ``x`` read, no ``gid(1)``, padded ``__local``,
    constant-index unrolled ``acc[...]``) and 0 high-severity cost-model warnings.
    """
    gpu = _mock_gpu(local_mem_size=65536, max_wg=max_wg)
    plan = fused_3d_box_contract_plan(
        s_in,
        s_out,
        x_dtype=x_dt,
        mat_dtype=m_dt,
        out_dtype=o_dt,
        accumulate=False,
        cl_device=gpu,
    )
    assert plan is not None, f"{label} max_wg={max_wg} returned None"
    sched, n_c0 = plan
    assert sched.buildable == (True, ""), (label, max_wg, sched.buildable)
    refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
    assert not refuted, (label, max_wg, refuted)

    # Single-pass 1.0x read on all pw2p q=6..16 and p2pw q=6..12 on discrete GPU
    if max_wg >= 512 and (
        label.startswith("pw2p_")
        or label in ("p2pw_q6", "p2pw_q8", "p2pw_q12")
    ):
        assert n_c0 == 1, f"{label}: expected single-pass n_c0=1, got {n_c0}"

    code = emit_code(sched)
    assert code.count("__kernel") == 1, f"{label}: expected 1 fused __kernel"
    body = code.split("__kernel", 1)[1]
    assert "gid(0)" in body or "get_group_id(0)" in body, (
        f"{label}: expected box index on gid(0)/get_group_id(0)"
    )
    assert "gid(1)" not in body and "get_group_id(1)" not in body, (
        f"{label}: unexpected gid(1)/get_group_id(1) amplification"
    )
    x_loads = code.count("x[")
    assert x_loads == 1, (
        f"{label}: expected single plane-streaming x[...] load, found {x_loads}"
    )
    j1b_loops = code.count("for (int j1_b")
    max_j1b = (
        1
        if s_out[1] * s_out[2] <= max_wg
        else (s_out[1] + max(1, max_wg // s_out[2]) - 1)
        // max(1, max_wg // s_out[2])
    )
    assert 1 <= j1b_loops <= max_j1b, (
        f"{label}: expected <= {max_j1b} axis-1 j1_b loop(s), found {j1b_loops}"
    )
    expected_t0_elems = s_in[1] * (s_out[2] + 1)
    assert f"t0_window[{expected_t0_elems}]" in code, (
        f"{label}: expected +1 padded __local t0_window[{expected_t0_elems}]"
    )
    # Every register accumulator index acc[...] must be compile-time constant
    # (only integer literals and OpenCL cast intrinsics, no loop variables).
    allowed_tokens = {"as_int", "convert_uint", "as_long", "convert_ulong"}
    dyn_acc = [
        m.group(0)
        for m in re.finditer(r"\bacc\[([^\]]+)\]", code)
        if any(
            ident not in allowed_tokens
            for ident in re.findall(r"[A-Za-z_]\w*", m.group(1))
        )
    ]
    assert not dyn_acc, f"{label}: dynamic acc indexing causes spills: {dyn_acc[:4]}"

    rep = analyze_schedule(
        sched, device="generic_gpu", shape_hints={"nb": 1024, "n_c0": n_c0}
    )
    # One box per work-group is what this test pins; at order 6 that is 36
    # work-items, which cannot fill whole warps, and Loopty >= 0.15 says so.
    # Packing boxes to avoid it is tested with the packed schedules.
    hi_warnings = [
        w for w in rep.warnings
        if w.severity == "high"
        and not (s_out[1] * s_out[2] == 36 and w.code == "WARP_TAIL_WASTE")
    ]
    assert not hi_warnings, f"{label} max_wg={max_wg} high warnings: {hi_warnings}"
    assert rep.local_mem_bytes <= 12288
    assert rep.private_mem_bytes <= 128
    assert rep.strided_global_reads == 0
    assert rep.strided_global_writes == 0
    assert rep.barrier_count <= 2


@pytest.mark.parametrize(
    ("label", "s_in", "s_out", "x_dt", "m_dt", "o_dt", "take_real"),
    _DMK_3D_SHAPES,
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_3d_box_fused_dmk_contraction_parity(
    label: str,
    s_in: tuple[int, int, int],
    s_out: tuple[int, int, int],
    x_dt,
    m_dt,
    o_dt,
    take_real: bool,
    accumulate: bool,
) -> None:
    """1-WG-per-box 3D GPU ``p2pw``/``pw2p`` matches NumPy < 1e-13 across q=6..16."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    sched = fused_3d_box_contract_schedule(
        s_in,
        s_out,
        x_dtype=x_dt,
        mat_dtype=m_dt,
        out_dtype=o_dt,
        accumulate=accumulate,
        cl_device=queue.device,
    )
    assert sched is not None, f"{label}: expected 1-WG-per-box schedule"

    rng = np.random.default_rng(8100 + s_in[0] * 19 + s_out[0] + int(accumulate))
    nb = 2
    x_np = _rand_arr(rng, (nb, *s_in), x_dt)
    mats_np = [_rand_arr(rng, (s_out[ax], s_in[ax]), m_dt) for ax in range(3)]
    out_init = _rand_arr(rng, (nb, *s_out), o_dt)

    ref = np.einsum("bijk,ai,cj,dk->bacd", x_np, mats_np[0], mats_np[1], mats_np[2])
    if take_real:
        ref = ref.real
    ref = ref.astype(o_dt, copy=False)
    if accumulate:
        ref = out_init + ref

    x_dev = cla.to_device(queue, x_np)
    mats_dev = [cla.to_device(queue, m) for m in mats_np]
    out_dev = cla.to_device(queue, out_init.copy())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PerformanceWarning)
        _, evt = tensor_contract_nd(
            queue,
            x_dev,
            mats_dev,
            out_dev=out_dev,
            accumulate=accumulate,
            transform="gpu",
        )
        evt.wait()
    perf_warns = [w for w in caught if issubclass(w.category, PerformanceWarning)]
    assert not perf_warns, f"{label} emitted PerformanceWarning: {perf_warns}"

    got = out_dev.get(queue=queue)
    rel_err = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1.0)
    assert rel_err < 1e-13, f"{label} accum={accumulate} rel_err={rel_err:.3e}"


def test_3d_box_fused_edge_cases_and_fallbacks() -> None:
    """Verify graceful ``None`` returns on tiny local memory or mismatched dtypes."""
    tiny_gpu = _mock_gpu(local_mem_size=1024, max_wg=256)
    assert (
        fused_3d_box_contract_schedule(
            (9, 9, 9),
            (13, 13, 7),
            x_dtype=np.float64,
            mat_dtype=np.complex128,
            out_dtype=np.complex128,
            cl_device=tiny_gpu,
        )
        is None
    )
    # Complex x with real mat: dw != df -> None; tensor_contract_nd falls back
    assert (
        fused_3d_box_contract_plan(
            (8, 8, 8),
            (8, 8, 8),
            x_dtype=np.complex128,
            mat_dtype=np.float64,
            out_dtype=np.complex128,
        )
        is None
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(8201)
    x_np = _rand_arr(rng, (2, 8, 8, 8), np.complex128)
    mats_np = [_rand_arr(rng, (8, 8), np.float64) for _ in range(3)]
    ref = np.einsum("bijk,ai,cj,dk->bacd", x_np, mats_np[0], mats_np[1], mats_np[2])
    out_dev, evt = tensor_contract_nd(
        queue,
        cla.to_device(queue, x_np),
        [cla.to_device(queue, m) for m in mats_np],
        transform="gpu",
    )
    evt.wait()
    rel_err = np.linalg.norm(out_dev.get(queue=queue) - ref) / np.linalg.norm(ref)
    assert rel_err < 1e-13


@pytest.mark.parametrize("q_order", [6, 8])
def test_3d_box_dmk_gpu_zero_amplification_end_to_end_parity(q_order: int) -> None:
    """End-to-end 3D ``vol_box_dmk`` GPU (1-WG-per-box) matches CPU."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    dim = 3
    mesh = MeshGen3D(q_order, 1, a=-0.5, b=0.5, queue=queue)
    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    r2 = np.sum(pts * pts, axis=1)
    f_src = np.exp(-35.0 * r2).astype(np.float64)

    _, _, tree, trav = build_geometry_info(
        ctx, queue, dim, q_order, mesh, a=-0.5, b=0.5
    )
    solver = make_box_dmk_solver(
        queue, tree, LaplaceDMKKernel(dim), trav=trav, eps=1e-6, q_order=q_order
    )
    u_cpu = solver.evaluate(f_src, q_weights=w_np, transform="cpu")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PerformanceWarning)
        u_gpu = solver.evaluate(f_src, q_weights=w_np, transform="gpu")
    box_perf_warns = [
        w
        for w in caught
        if issubclass(w.category, PerformanceWarning)
        and "contract_3d_box_fused" in str(w.message)
    ]
    assert not box_perf_warns, (
        f"q={q_order} contract_3d_box_fused emitted PerformanceWarning: "
        f"{box_perf_warns}"
    )

    rel_err = np.linalg.norm(u_gpu - u_cpu) / max(np.linalg.norm(u_cpu), 1.0)
    assert rel_err < 1e-12, (
        f"3D Box-DMK q={q_order} GPU vs CPU rel_err={rel_err:.3e}"
    )
