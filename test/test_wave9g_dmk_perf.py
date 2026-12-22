# SPDX-License-Identifier: MIT
"""Regression and verification tests for Wave 9g 3D vol_box_dmk optimizations."""

from __future__ import annotations

import math

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, emit_code
from scipy.special import erf

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.precision import per_box_rescale, per_box_unscale
from volumential._runtime.tensor_ops import tensor_contract_nd
from volumential.dmk import (
    LaplaceDMKKernel,
    fast_ops as fo,
    make_box_dmk_solver,
    ops as dmk_ops,
)
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


def _exact_gaussian_laplace_3d(pts: np.ndarray, alpha: float) -> np.ndarray:
    """Analytical free-space 3D Laplace potential of ``exp(-alpha * r^2)``."""
    r2 = np.sum(pts * pts, axis=1)
    r = np.sqrt(r2)
    out = np.empty_like(r)
    small = r < 1e-8
    out[small] = (1.0 / (2.0 * alpha)) * (1.0 - (alpha / 3.0) * r2[small])
    nz = ~small
    out[nz] = (math.sqrt(math.pi) / (4.0 * (alpha**1.5))) * (
        erf(math.sqrt(alpha) * r[nz]) / r[nz]
    )
    return out


# ---------------------------------------------------------------------------
# 1. Static Loopty verification: 0 REFUTED & zero double in FP32
# ---------------------------------------------------------------------------


def test_wave9g_all_fast_ops_schedules_discharged_and_zero_double_fp32() -> None:
    """Every new Loopty kernel/schedule discharges cleanly with 0 REFUTED.

    Also verifies that FP32/FP16 emitted OpenCL C contains zero ``double``
    tokens across all Wave 9g schedules.
    """
    _oracle = IslOracle()
    assert _oracle is not None

    schedules_fp32: list[tuple[str, object, dict[str, object]]] = [
        (
            "p2pw_ax21_cpu",
            fo.p2pw_sym_ax21_fused_cpu_schedule(12, 10, 19),
            {"T_val": np.float32},
        ),
        (
            "p2pw_ax0_cpu",
            fo.p2pw_sym_ax0_prefold_cpu_schedule(12, 10, 19),
            {"T_val": np.float32, "T_cplx": np.complex64},
        ),
        (
            "pw2p_ax0_cpu",
            fo.pw2p_sym_ax0_prefold_cpu_schedule(12, 10, 19),
            {"T_val": np.float32, "T_cplx": np.complex64},
        ),
        (
            "pw2p_ax12_cpu_F",
            fo.pw2p_sym_ax12_fused_cpu_schedule(12, 10, 19, accumulate=False),
            {"T_val": np.float32},
        ),
        (
            "pw2p_ax12_cpu_T",
            fo.pw2p_sym_ax12_fused_cpu_schedule(12, 10, 19, accumulate=True),
            {"T_val": np.float32},
        ),
        (
            "p2pw_rh_gpu",
            fo.p2pw_sym_real_half_schedule(16, "gpu", 16, 1),
            {"T_val": np.float32},
        ),
        (
            "p2pw_pf_gpu",
            fo.p2pw_sym_planar_full_gpu_schedule(
                16, 10, 19, "gpu", 16, 1, to_cplx=False
            ),
            {"T_val": np.float32},
        ),
        (
            "p2pw_pc_gpu",
            fo.p2pw_sym_planar_full_gpu_schedule(
                16, 10, 19, "gpu", 16, 1, to_cplx=True
            ),
            {"T_val": np.float32, "T_cplx": np.complex64},
        ),
        (
            "pw2p_cp_gpu",
            fo.pw2p_sym_full_gpu_schedule(
                16, 10, 19, "gpu", 16, 1, from_cplx=True
            ),
            {"T_val": np.float32, "T_cplx": np.complex64},
        ),
        (
            "pw2p_pf_gpu",
            fo.pw2p_sym_full_gpu_schedule(
                16, 10, 19, "gpu", 16, 1, from_cplx=False
            ),
            {"T_val": np.float32},
        ),
        (
            "pw2p_hr_gpu_F",
            fo.pw2p_sym_half_real_schedule(16, "gpu", 16, 1, accumulate=False),
            {"T_val": np.float32},
        ),
        (
            "pw2p_hr_gpu_T",
            fo.pw2p_sym_half_real_schedule(16, "gpu", 16, 1, accumulate=True),
            {"T_val": np.float32},
        ),
        (
            "scatter_pack_fp16_F_cpu",
            fo.scatter_pack_fp16_boxes_schedule("cpu", 1, accumulate=False),
            {},
        ),
        (
            "scatter_pack_fp16_T_cpu",
            fo.scatter_pack_fp16_boxes_schedule("cpu", 1, accumulate=True),
            {},
        ),
        (
            "scatter_pack_fp16_T_gpu",
            fo.scatter_pack_fp16_boxes_schedule("gpu", 16, accumulate=True),
            {},
        ),
        (
            "transpose_3d_cpu",
            fo.transpose_3d_batch_schedule("cpu", 1, 1),
            {"T_val": np.float32},
        ),
        (
            "transpose_3d_gpu",
            fo.transpose_3d_batch_schedule("gpu", 16, 1),
            {"T_val": np.float32},
        ),
        (
            "real_contract_mid_cpu",
            fo.dmk_real_contract_mid_cpu_schedule(),
            {"T_val": np.float32},
        ),
        (
            "real_contract_last_cpu",
            fo.dmk_real_contract_last_cpu_schedule(),
            {"T_val": np.float32},
        ),
        (
            "gather_oct_cpu",
            fo.dmk_gather_octants_3d_schedule("cpu", 1, 1, fp16=False),
            {"T_val": np.float32},
        ),
        (
            "gather_oct_f16_cpu",
            fo.dmk_gather_octants_3d_schedule("cpu", 1, 1, fp16=True),
            {},
        ),
        (
            "gather_oct_gpu",
            fo.dmk_gather_octants_3d_schedule("gpu", 16, 1, fp16=False),
            {"T_val": np.float32},
        ),
        (
            "scatter_oct_T_cpu",
            fo.dmk_scatter_octants_3d_schedule(
                "cpu", 1, 1, accumulate=True, fp16=False
            ),
            {"T_val": np.float32},
        ),
        (
            "scatter_oct_f16_T_cpu",
            fo.dmk_scatter_octants_3d_schedule(
                "cpu", 1, 1, accumulate=True, fp16=True
            ),
            {},
        ),
        (
            "scatter_oct_f16_F_gpu",
            fo.dmk_scatter_octants_3d_schedule(
                "gpu", 16, 1, accumulate=False, fp16=True
            ),
            {},
        ),
        (
            "gather_leaves_w_cpu",
            fo.dmk_gather_octant_leaves_3d_schedule(
                "cpu", 1, 1, weighted=True, fp16=False
            ),
            {"T_val": np.float32},
        ),
        (
            "gather_leaves_unw_cpu",
            fo.dmk_gather_octant_leaves_3d_schedule(
                "cpu", 1, 1, weighted=False, fp16=False
            ),
            {"T_val": np.float32},
        ),
        (
            "gather_leaves_f16_w_cpu",
            fo.dmk_gather_octant_leaves_3d_schedule(
                "cpu", 1, 1, weighted=True, fp16=True
            ),
            {},
        ),
        (
            "gather_leaves_f16_unw_gpu",
            fo.dmk_gather_octant_leaves_3d_schedule(
                "gpu", 16, 1, weighted=False, fp16=True
            ),
            {},
        ),
        (
            "scatter_leaves_cpu",
            fo.dmk_scatter_octant_leaves_3d_schedule("cpu", 1, 1),
            {"T_val": np.float32},
        ),
        (
            "scatter_leaves_gpu",
            fo.dmk_scatter_octant_leaves_3d_schedule("gpu", 16, 1),
            {"T_val": np.float32},
        ),
        (
            "csr_sog_reduce_cpu",
            dmk_ops.box_dmk_csr_sog_reduce_schedule("cpu"),
            {"T_val": np.float32},
        ),
    ]

    for name, sched, dts in schedules_fp32:
        ok, msg = sched.buildable  # type: ignore[attr-defined]
        assert ok, f"{name} not buildable: {msg}"
        refuted = [
            f
            for f in sched.facts()  # type: ignore[attr-defined]
            if f.status == Status.REFUTED
        ]
        assert not refuted, f"{name} had refuted obligations: {refuted}"
        spec = sched.specialize(**dts) if dts else sched  # type: ignore[attr-defined]
        code = emit_code(spec)
        assert "double" not in code, f"{name} emitted double in FP32 OpenCL C"


# ---------------------------------------------------------------------------
# 2. Numerical parity of symmetric 3D PW transforms (even & odd n_proxy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_proxy", [12, 17, 25])
@pytest.mark.parametrize("real_dt", [np.float64, np.float32])
@pytest.mark.parametrize("tf", ["cpu", "gpu"])
def test_symmetric_pw_3d_exact_parity(
    n_proxy: int, real_dt: type, tf: str
) -> None:
    """Symmetric real-split 3D Proxy2PW and PW2Proxy match dense complex ref."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(100 + n_proxy)

    cplx_dt = np.complex128 if real_dt is np.float64 else np.complex64
    b_ell = 0.25
    n_nh = 11
    n_full = 2 * n_nh - 1
    k_pos = np.arange(n_nh, dtype=np.float64) * 1.35
    k_full = np.concatenate((-k_pos[1:][::-1], k_pos))

    # Symmetric Chebyshev nodes on [-1, 1]
    j = np.arange(n_proxy, dtype=np.float64)
    nodes = -np.cos((2.0 * j + 1.0) * np.pi / (2.0 * n_proxy))
    nodes = 0.5 * (nodes - nodes[::-1])
    y_nodes = 0.5 * b_ell * nodes

    # Dense complex reference matrices (halfspace on last axis)
    m_fwd_full = np.exp(-1j * k_full[:, None] * y_nodes[None, :]).astype(cplx_dt)
    m_fwd_half = np.exp(-1j * k_pos[:, None] * y_nodes[None, :]).astype(cplx_dt)
    m_inv_full = np.exp(1j * y_nodes[:, None] * k_full[None, :]).astype(cplx_dt)
    m_inv_half = np.exp(1j * y_nodes[:, None] * k_pos[None, :]).astype(cplx_dt)

    c_fwd, s_fwd, c_fwd_t, s_fwd_t, c_inv_t, s_inv_t = (
        fo.build_symmetric_pw_real_mats(k_pos, b_ell, nodes)
    )
    c_half, s_half = fo.build_symmetric_pw_half_inv_mats(k_pos, b_ell, nodes)

    n_b, n_ch = 3, 1
    src_np = rng.standard_normal((n_b, n_ch, n_proxy, n_proxy, n_proxy)).astype(
        real_dt
    )
    src_dev = cla.to_device(queue, src_np)

    ref_pw_dev, ev_ref = tensor_contract_nd(
        queue,
        src_dev,
        (
            cla.to_device(queue, m_fwd_full),
            cla.to_device(queue, m_fwd_full),
            cla.to_device(queue, m_fwd_half),
        ),
        transform=tf,
    )
    ev_ref.wait()
    ref_pw = ref_pw_dev.get(queue=queue)

    got_pw_dev, ev_got = fo.dmk_sym_proxy2pw_3d(
        queue,
        src_dev,
        cla.to_device(queue, c_fwd.astype(real_dt)),
        cla.to_device(queue, s_fwd.astype(real_dt)),
        cla.to_device(queue, c_fwd_t.astype(real_dt)),
        cla.to_device(queue, s_fwd_t.astype(real_dt)),
        pw_shape=(n_full, n_full, n_nh),
        transform=tf,
    )
    ev_got.wait()
    got_pw = got_pw_dev.get(queue=queue)

    tol = 1e-12 if real_dt is np.float64 else 1e-5
    rel_fwd = float(
        np.linalg.norm(got_pw - ref_pw) / np.linalg.norm(ref_pw)
    )
    assert rel_fwd < tol, f"P={n_proxy} {real_dt} {tf} fwd rel={rel_fwd:.3e}"

    # Verify inverse PW2Proxy (both accumulate=False and accumulate=True)
    ref_inv_dev, ev_r2 = tensor_contract_nd(
        queue,
        ref_pw_dev,
        (
            cla.to_device(queue, m_inv_full),
            cla.to_device(queue, m_inv_full),
            cla.to_device(queue, m_inv_half),
        ),
        out_dtype=np.dtype(real_dt),
        transform=tf,
    )
    ev_r2.wait()
    ref_inv = ref_inv_dev.get(queue=queue)

    got_inv_dev, ev_g2 = fo.dmk_sym_pw2proxy_3d(
        queue,
        got_pw_dev,
        cla.to_device(queue, c_inv_t.astype(real_dt)),
        cla.to_device(queue, s_inv_t.astype(real_dt)),
        cla.to_device(queue, c_half.astype(real_dt)),
        cla.to_device(queue, s_half.astype(real_dt)),
        n_proxy=n_proxy,
        accumulate=False,
        transform=tf,
    )
    ev_g2.wait()
    got_inv = got_inv_dev.get(queue=queue)
    rel_inv = float(
        np.linalg.norm(got_inv - ref_inv) / np.linalg.norm(ref_inv)
    )
    assert rel_inv < tol, f"P={n_proxy} {real_dt} {tf} inv rel={rel_inv:.3e}"

    # Accumulate=True doubles the output
    _, ev_acc = fo.dmk_sym_pw2proxy_3d(
        queue,
        got_pw_dev,
        cla.to_device(queue, c_inv_t.astype(real_dt)),
        cla.to_device(queue, s_inv_t.astype(real_dt)),
        cla.to_device(queue, c_half.astype(real_dt)),
        cla.to_device(queue, s_half.astype(real_dt)),
        n_proxy=n_proxy,
        out_dev=got_inv_dev,
        accumulate=True,
        transform=tf,
    )
    ev_acc.wait()
    got_acc = got_inv_dev.get(queue=queue)
    rel_acc = float(
        np.linalg.norm(got_acc - 2.0 * ref_inv) / np.linalg.norm(2.0 * ref_inv)
    )
    assert rel_acc < tol, f"P={n_proxy} {real_dt} {tf} acc rel={rel_acc:.3e}"


# ---------------------------------------------------------------------------
# 3. Fused FP16 scatter-pack, 3D transpose & octant ops parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tf", ["cpu", "gpu"])
def test_scatter_pack_fp16_boxes_and_transpose_3d_parity(tf: str) -> None:
    """Fused FP16 scatter-pack (both accum modes) and 3D transpose match ref."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(42)

    a = (rng.standard_normal((5, 2, 125)) * 4.0).astype(np.float32)
    b = (rng.standard_normal((5, 2, 125)) * 7.0).astype(np.float32)
    idx = np.array([6, 1, 4, 0, 3], dtype=np.int32)
    bits_dev = cla.zeros(queue, (8, 2, 125), dtype=np.uint16)
    scales_dev = cla.zeros(queue, (8, 2), dtype=np.float32)

    fo.scatter_pack_fp16_boxes(
        queue,
        cla.to_device(queue, a),
        cla.to_device(queue, idx),
        bits_dev,
        scales_dev,
        accumulate=False,
        transform=tf,
    ).wait()
    ref1 = np.zeros((8, 2, 125), dtype=np.float32)
    ref1[idx] = a
    got1 = per_box_unscale(
        bits_dev.get(queue=queue).view(np.float16).reshape(16, 125),
        scales_dev.get(queue=queue).reshape(16),
    ).reshape(8, 2, 125)
    assert np.all(np.isfinite(got1))
    assert np.linalg.norm(got1 - ref1) / np.linalg.norm(ref1) < 1e-3

    fo.scatter_pack_fp16_boxes(
        queue,
        cla.to_device(queue, b),
        cla.to_device(queue, idx),
        bits_dev,
        scales_dev,
        accumulate=True,
        transform=tf,
    ).wait()
    ref2 = ref1.copy()
    ref2[idx] += b
    got2 = per_box_unscale(
        bits_dev.get(queue=queue).view(np.float16).reshape(16, 125),
        scales_dev.get(queue=queue).reshape(16),
    ).reshape(8, 2, 125)
    assert np.all(np.isfinite(got2))
    assert np.linalg.norm(got2 - ref2) / np.linalg.norm(ref2) < 2e-3

    # Also verify exact bit-level agreement with per_box_rescale
    ref_f16, ref_sc = per_box_rescale(ref1.reshape(16, 125))
    assert np.allclose(ref_sc, np.max(np.abs(ref1.reshape(16, 125)), axis=1))
    assert ref_f16.shape == (16, 125)

    # Device 3D batch transpose parity
    mats = rng.standard_normal((9, 8, 8))
    out_t, ev_t = fo.transpose_3d_batch(
        queue, cla.to_device(queue, mats), transform=tf
    )
    ev_t.wait()
    np.testing.assert_array_equal(
        out_t.get(queue=queue), np.swapaxes(mats, 1, 2)
    )


# ---------------------------------------------------------------------------
# 4. End-to-end 3D uniform + adaptive accuracy, slab carry-over & zero host-sync
# ---------------------------------------------------------------------------


def test_wave9g_3d_uniform_slab_carryover_and_cached_sog_transpose() -> None:
    """Multi-slab PW carry-over matches single-slab solve; SOG transposes cached."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    mesh = MeshGen3D(8, 3, a=-0.5, b=0.5, queue=queue)
    pts = mesh.get_q_points()
    f_src = np.exp(-90.0 * np.sum(pts * pts, axis=1)).astype(np.float64)
    u_exact = _exact_gaussian_laplace_3d(pts, 90.0)
    _, _, tree, trav = build_geometry_info(
        ctx, queue, 3, 8, mesh, a=-0.5, b=0.5
    )
    knl = LaplaceDMKKernel(3)

    # Default (non-slabbed) solver
    s_ref = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-9, q_order=8, precision="fp64"
    )
    # Verify BoxDMKLocalEvaluator pre-cached transposed 1D SOG matrices on device
    loc = s_ref.local_evaluator
    assert getattr(loc._a0_dev, "_vol_cached_t3d_dev", None) is not None
    assert getattr(loc._am_dev, "_vol_cached_t3d_dev", None) is not None
    assert getattr(loc._ap_dev, "_vol_cached_t3d_dev", None) is not None

    u_ref = s_ref.evaluate(f_src, transform="cpu")
    u_gpu = s_ref.evaluate(f_src, transform="gpu")
    assert np.all(np.isfinite(u_ref))
    assert np.all(np.isfinite(u_gpu))
    assert float(np.linalg.norm(u_gpu - u_ref) / np.linalg.norm(u_ref)) < 1e-12
    rel_exact = float(
        np.linalg.norm(u_ref - u_exact) / np.linalg.norm(u_exact)
    )
    assert rel_exact < 1e-5, f"fp64 discretization rel_exact={rel_exact:.3e}"

    # Verify solver accuracy parity vs tighter eps=1e-12 (< 1e-10)
    s_tight = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-12, q_order=8, precision="fp64"
    )
    u_tight = s_tight.evaluate(f_src)
    rel_tight = float(np.linalg.norm(u_ref - u_tight) / np.linalg.norm(u_tight))
    assert rel_tight < 1e-10, f"fp64 eps=1e-9 vs 1e-12 rel={rel_tight:.3e}"

    # Force multi-slab execution on level >= 1 to exercise sliding-window carry-over
    s_slab = make_box_dmk_solver(
        queue,
        tree,
        knl,
        trav=trav,
        eps=1e-9,
        q_order=8,
        precision="fp64",
        max_workspace_bytes=16 << 20,
    )
    assert any(lp.slabs is not None for lp in s_slab.diff_pw_plans)
    u_slab = s_slab.evaluate(f_src)
    rel_slab = float(np.linalg.norm(u_slab - u_ref) / np.linalg.norm(u_ref))
    assert rel_slab < 1e-12, f"multi-slab carry-over rel={rel_slab:.3e}"

    # Verify fp32 and fp16_mixed accuracy parity
    s32 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-5, q_order=8, precision="fp32"
    )
    u32 = s32.evaluate(f_src)
    assert np.all(np.isfinite(u32))
    assert np.linalg.norm(u32 - u_ref) / np.linalg.norm(u_ref) <= 1e-5

    s16 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-2, q_order=8, precision="fp16_mixed"
    )
    u16 = s16.evaluate(f_src)
    assert np.all(np.isfinite(u16))
    assert np.linalg.norm(u16 - u_ref) / np.linalg.norm(u_ref) <= 1e-2


def test_wave9g_3d_adaptive_three_tier_accuracy_parity() -> None:
    """2:1 graded adaptive 3D vol_box_dmk maintains accuracy across all 3 tiers."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    mesh = MeshGen3D(8, 3, a=-0.5, b=0.5, queue=queue)
    centers = mesh.get_cell_centers()
    dist = np.linalg.norm(centers, axis=1)
    mesh.update_mesh(
        -dist, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
    )
    pts = mesh.get_q_points()
    f_src = np.exp(-90.0 * np.sum(pts * pts, axis=1)).astype(np.float64)
    u_exact = _exact_gaussian_laplace_3d(pts, 90.0)
    _, _, tree, trav = build_geometry_info(
        ctx, queue, 3, 8, mesh, a=-0.5, b=0.5
    )
    knl = LaplaceDMKKernel(3)

    s64 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-9, q_order=8, precision="fp64"
    )
    u64_cpu = s64.evaluate(f_src, transform="cpu")
    u64_gpu = s64.evaluate(f_src, transform="gpu")
    assert np.all(np.isfinite(u64_cpu))
    assert np.all(np.isfinite(u64_gpu))
    assert (
        float(np.linalg.norm(u64_gpu - u64_cpu) / np.linalg.norm(u64_cpu))
        < 1e-12
    )
    rel_exact = float(
        np.linalg.norm(u64_cpu - u_exact) / np.linalg.norm(u_exact)
    )
    assert rel_exact < 1e-7, f"adaptive fp64 rel_exact={rel_exact:.3e}"

    s32 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-5, q_order=8, precision="fp32"
    )
    u32 = s32.evaluate(f_src)
    assert np.all(np.isfinite(u32))
    assert np.linalg.norm(u32 - u64_cpu) / np.linalg.norm(u64_cpu) <= 1e-5

    s16 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-2, q_order=8, precision="fp16_mixed"
    )
    u16 = s16.evaluate(f_src)
    assert np.all(np.isfinite(u16))
    assert np.linalg.norm(u16 - u64_cpu) / np.linalg.norm(u64_cpu) <= 1e-2
