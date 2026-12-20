# SPDX-License-Identifier: MIT
"""Wave-8g tests: 3D real->real fusion, FP32 M2L/occupancy, fused FP16 gather-unpack,
and zero-warning DMK SOG schedules.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, facts_for
from loopty.cost_model import analyze_schedule
from loopty.executor import emit_code

import pyopencl as cl
import pyopencl.array as cla
import sumpy.kernel as sknl

from volumential._runtime.precision import per_box_rescale_device
from volumential._runtime.schedule import specialize_schedule
from volumential._runtime.tensor_ops import (
    attach_transposed_2d_cache,
    fused_3d_box_contract_plan,
    gather_unpack_fp16_boxes,
    gather_unpack_fp16_boxes_kernel,
    gather_unpack_fp16_boxes_schedule,
    per_box_unpack_fp16,
    tensor_contract_nd,
)
from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver, ops as dmk_ops
from volumential.fmm.driver import drive_volume_fmm, make_volume_fmm_wrangler
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_conforming.kernels import (
    _choose_gpu_stream_tile_b,
    _choose_svd_tile_b,
)
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


@pytest.fixture(scope="module")
def _w8g_cl_queue():
    """Shared fp64 OpenCL context and command queue for Wave-8g tests."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


# {{{ 1. P0 #1: 3D real->real 1-WG-per-box fusion + cached transpose


@pytest.mark.parametrize(
    ("s_in", "s_out"),
    [
        ((6, 6, 6), (9, 9, 9)),
        ((8, 8, 8), (9, 9, 9)),
        ((9, 9, 9), (8, 8, 8)),
        ((9, 9, 9), (9, 9, 9)),
        ((12, 12, 12), (12, 12, 12)),
    ],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_3d_real_to_real_box_fused_parity_and_cached_transpose(
    _w8g_cl_queue, s_in: tuple[int, int, int], s_out: tuple[int, int, int], dtype
) -> None:
    """3D real->real contractions use 1-WG-per-box with cached a2_t & 0 warnings."""
    _ctx, queue = _w8g_cl_queue
    plan = fused_3d_box_contract_plan(
        s_in,
        s_out,
        x_dtype=dtype,
        mat_dtype=dtype,
        out_dtype=dtype,
        accumulate=False,
        local_mem_budget=49152,
    )
    assert plan is not None
    sched, nc0 = plan
    rep = analyze_schedule(
        sched, device="generic_gpu", shape_hints={"nb": 1024, "n_c0": nc0}
    )
    assert rep.private_mem_bytes <= 128
    assert not [w for w in rep.warnings if w.severity == "high"], rep.warnings

    rng = np.random.default_rng(123)
    nb = 8
    x_h = rng.standard_normal((nb, *s_in)).astype(dtype)
    mats_h = [
        rng.standard_normal((s_out[a], s_in[a])).astype(dtype) for a in range(3)
    ]
    ref = np.einsum("nijk,ai,bj,ck->nabc", x_h, mats_h[0], mats_h[1], mats_h[2])

    x_d = cla.to_device(queue, x_h)
    mats_plain = tuple(cla.to_device(queue, m) for m in mats_h)
    mats_cached = tuple(
        attach_transposed_2d_cache(queue, cla.to_device(queue, m), host_mat=m)
        for m in mats_h
    )
    out_plain, ev1 = tensor_contract_nd(queue, x_d, mats_plain)
    out_cached, ev2 = tensor_contract_nd(queue, x_d, mats_cached)
    ev1.wait()
    ev2.wait()

    got_plain = out_plain.get(queue=queue)
    got_cached = out_cached.get(queue=queue)
    assert np.array_equal(got_plain, got_cached)
    tol = 1e-13 if dtype is np.float64 else 1e-5
    rel = float(np.linalg.norm(got_cached - ref) / np.linalg.norm(ref))
    assert rel < tol, f"{s_in}->{s_out} {dtype}: rel_err={rel:.3e}"


# }}}


# {{{ 2. P0 #2: FP32 tile_b=16 occupancy + native FP32/Complex64 M2L wrangler


def test_fp32_tile_b_16_and_native_fp32_m2l_wrangler(
    tmp_path, _w8g_cl_queue
) -> None:
    """FP32 uses tile_b=16 and make_volume_fmm_wrangler defaults to f32/c64."""
    ctx, queue = _w8g_cl_queue
    for max_wg in (1024, 256):
        fake_q = SimpleNamespace(
            device=SimpleNamespace(max_work_group_size=max_wg, local_mem_size=49152)
        )
        tb_f32 = _choose_gpu_stream_tile_b(
            fake_q, 324, np.dtype(np.float32), n_src=280
        )
        assert tb_f32 == 16
        assert (
            _choose_svd_tile_b(
                fake_q, "gpu", tb_f32, np.dtype(np.float32), use_tiled=True
            )
            == 16
        )

    # End-to-end make_volume_fmm_wrangler native FP32 / Complex64 M2L check
    q = 6
    mesh = MeshGen3D(q, 2, a=-0.5, b=0.5, queue=queue)
    q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, queue, 3, q, mesh, a=-0.5, b=0.5
    )
    pts = np.stack([q_pts[d].get(queue=queue) for d in range(3)], axis=0)
    qw = q_w.get(queue=queue)
    rho = np.ascontiguousarray(
        np.exp(-15.0 * np.sum((pts - 0.05) ** 2, axis=0)), dtype=np.float64
    )

    knl = sknl.LaplaceKernel(3)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "lap3d_q6.sqlite"),
        root_extent=1.0,
        dtype=np.float64,
        queue=queue,
        progress_bar=False,
    )
    tbl, _ = tm.get_table(
        3,
        "Laplace",
        q_order=q,
        sumpy_knl=knl,
        source_box_level=1,
        queue=queue,
        builder="identity",
    )

    w64 = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q,
        fmm_order=6,
        pde_conforming=PDEConformingConfig(precision="fp64"),
    )
    w32 = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q,
        fmm_order=6,
        pde_conforming=PDEConformingConfig(precision="fp32"),
    )
    w_auto32 = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q,
        fmm_order=6,
        pde_conforming=PDEConformingConfig(precision="auto", precision_tol=1e-5),
    )
    w_mix = make_volume_fmm_wrangler(
        queue,
        trav,
        knl,
        tbl,
        quad_order=q,
        fmm_order=6,
        pde_conforming=PDEConformingConfig(precision="mixed"),
    )
    assert np.dtype(w64.dtype) == np.dtype(np.float64)
    assert np.dtype(w32.dtype) == np.dtype(np.float32)
    assert np.dtype(w_auto32.dtype) == np.dtype(np.float32)
    assert np.dtype(w_mix.dtype) == np.dtype(np.float64)

    p64 = drive_volume_fmm(
        trav,
        w64,
        cla.to_device(queue, np.ascontiguousarray(rho * qw, dtype=np.float64)),
        cla.to_device(queue, rho),
    )[0].get(queue=queue)
    p32 = drive_volume_fmm(
        trav,
        w32,
        cla.to_device(queue, np.ascontiguousarray(rho * qw, dtype=np.float32)),
        cla.to_device(queue, rho.astype(np.float32)),
    )[0].get(queue=queue)
    assert p32.dtype == np.dtype(np.float32)
    rel = float(np.linalg.norm(p32 - p64) / np.linalg.norm(p64))
    assert rel < 1e-5, f"native FP32 M2L sumpy_pde rel_l2={rel:.3e}"


# }}}


# {{{ 3. P1 #3: Fused gather_unpack_fp16_boxes kernel


def test_gather_unpack_fp16_boxes_obligations_zero_double_and_parity(
    _w8g_cl_queue,
) -> None:
    """Fused FP16 gather-unpack: 0 REFUTED, 0 double, 0 warnings, 1e-30..1e30."""
    _ctx, queue = _w8g_cl_queue
    oracle = IslOracle()
    double_tok = re.compile(r"\bdouble\b")
    for accum in (False, True):
        kern = gather_unpack_fp16_boxes_kernel.specialize(accumulate=accum)
        for fact in facts_for(kern.term):
            assert fact.status is not Status.REFUTED, fact
            if fact.status is Status.ASSUMED:
                verdict = oracle.decide(fact.term)
                assert verdict.ok, f"{fact} -> {verdict}"
        sched = gather_unpack_fp16_boxes_schedule("gpu", 64, 1, accumulate=accum)
        assert double_tok.search(emit_code(sched)) is None
        rep = analyze_schedule(
            sched,
            device="generic_gpu",
            shape_hints={"n_src": 512, "n_sel": 256, "n_ch": 2, "n_q": 512},
        )
        assert not [w for w in rep.warnings if w.severity == "high"], rep.warnings

    rng = np.random.default_rng(99)
    n_src, n_ch, n_q = 32, 2, 216
    indices = np.array([31, 0, 17, 5, 17, 12, 3, 29], dtype=np.int32)
    base = rng.standard_normal((n_src, n_ch, n_q)).astype(np.float32)

    for scale in (1.0, 1e30, 1e-30):
        x_f32 = np.ascontiguousarray(base * np.float32(scale), dtype=np.float32)
        bits_2d, sc_1d, ev_p = per_box_rescale_device(
            queue, x_f32.reshape(n_src * n_ch, n_q)
        )
        ev_p.wait()
        bits_3d = bits_2d.reshape(n_src, n_ch, n_q)
        sc_2d = sc_1d.reshape(n_src, n_ch)

        # Reference: unpack all then slice
        ref_all, ev_r = per_box_unpack_fp16(queue, bits_2d, sc_1d)
        ev_r.wait()
        ref_sel = ref_all.get(queue=queue).reshape(n_src, n_ch, n_q)[indices]

        # Fused gather + unpack (overwrite)
        got_d, ev_g = gather_unpack_fp16_boxes(queue, bits_3d, sc_2d, indices)
        ev_g.wait()
        got = got_d.get(queue=queue)
        assert np.all(np.isfinite(got))
        assert np.array_equal(got, ref_sel)
        rel = float(
            np.linalg.norm(
                got.astype(np.float64) - x_f32[indices].astype(np.float64)
            )
            / np.linalg.norm(x_f32[indices].astype(np.float64))
        )
        assert rel < 1e-3, f"scale={scale:.0e} rel={rel:.3e}"

        # Fused gather + unpack (accumulate=True)
        init = rng.standard_normal(got.shape).astype(np.float32) * np.float32(scale)
        acc_d = cla.to_device(queue, init.copy())
        _, ev_a = gather_unpack_fp16_boxes(
            queue, bits_3d, sc_2d, indices, out_dev=acc_d, accumulate=True
        )
        ev_a.wait()
        acc_got = acc_d.get(queue=queue).astype(np.float64)
        acc_ref = init.astype(np.float64) + ref_sel.astype(np.float64)
        assert np.all(np.isfinite(acc_got))
        rel_acc = float(
            np.linalg.norm(acc_got - acc_ref) / np.linalg.norm(acc_ref)
        )
        assert rel_acc < 1e-6, f"scale={scale:.0e} acc rel={rel_acc:.3e}"


def test_vol_box_dmk_3d_fp16_fused_gather_end_to_end(_w8g_cl_queue) -> None:
    """End-to-end 3D vol_box_dmk fp16 with fused gather-unpack & scale invariance."""
    ctx, queue = _w8g_cl_queue
    q = 6
    mesh = MeshGen3D(q, 2, a=-0.5, b=0.5, queue=queue)
    q_pts, _q_w, tree, trav = build_geometry_info(
        ctx, queue, 3, q, mesh, a=-0.5, b=0.5
    )
    pts = np.stack([q_pts[d].get(queue=queue) for d in range(3)], axis=0)
    rho = np.ascontiguousarray(
        np.exp(-15.0 * np.sum((pts - 0.05) ** 2, axis=0)), dtype=np.float64
    )
    knl = LaplaceDMKKernel(3)
    s64 = make_box_dmk_solver(queue, tree, knl, trav=trav, eps=1e-6, q_order=q)
    s16 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-3, q_order=q, precision="fp16"
    )
    u64 = s64.evaluate(rho)
    for sc in (1.0, 1e5, 1e-5):
        u16 = s16.evaluate(rho * sc)
        assert np.all(np.isfinite(u16))
        rel = float(np.linalg.norm(u16 / sc - u64) / np.linalg.norm(u64))
        assert rel < 5e-3, f"3D DMK fp16 (sc={sc:.0e}) rel_l2={rel:.3e}"


# }}}


# {{{ 4. P2 #4: Zero high-severity GPU warnings on scale_sog_mats & sog_reduce


def test_dmk_sog_auxiliary_gpu_schedules_zero_high_warnings() -> None:
    """Verify scale_sog_mats & box_dmk_sog*_reduce emit 0 high GPU warnings."""
    for dt in (np.float64, np.float32):
        s_scale = specialize_schedule(
            dmk_ops.scale_sog_mats_schedule("gpu", 8, 8), ("T_val", dt)
        )
        rep_s = analyze_schedule(
            s_scale, device="generic_gpu", shape_hints={"n_m": 8, "q_ord": 8}
        )
        assert not [w for w in rep_s.warnings if w.severity == "high"], (
            rep_s.warnings
        )

        for sched_fn in (
            dmk_ops.box_dmk_sog_reduce_schedule,
            dmk_ops.box_dmk_sog_self_reduce_schedule,
        ):
            s_red = specialize_schedule(
                sched_fn("gpu", 64, 1), ("T_val", dt), ("accumulate", True)
            )
            rep_r = analyze_schedule(
                s_red,
                device="generic_gpu",
                shape_hints={"n_boxes": 512, "n_outer": 64, "q_ord": 8, "n_m": 8},
            )
            assert rep_r.strided_global_reads == 0
            assert rep_r.strided_global_writes == 0
            assert not [w for w in rep_r.warnings if w.severity == "high"], (
                rep_r.warnings
            )


# }}}
