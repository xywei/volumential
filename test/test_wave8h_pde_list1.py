# SPDX-License-Identifier: MIT
"""Tests for Wave-8h 2D outer-product register-blocked 3D PDE List 1 kernels."""

from __future__ import annotations

import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, decided_facts, emit_code
from loopty.perf.cost_model import analyze_schedule

import pyopencl as cl
import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sknl

from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_conforming.kernels import (
    PDEList1SVDFactors,
    _choose_gpu_outer_product_params,
    build_pde_list1_cpu_plan,
    build_pde_list1_stream_plan,
    pde_compressed_list1_gpu_outer_schedule,
    pde_compressed_list1_gpu_tiled_tail_schedule,
    pde_list1_svd_project_outer_gpu_schedule,
    pde_list1_svd_project_tail_gpu_schedule,
    pde_list1_svd_reconstruct_outer_gpu_schedule,
    pde_list1_svd_reconstruct_tail_gpu_schedule,
    pde_stream_case_list1_outer_gpu_schedule,
    pde_stream_case_list1_tiled_schedule,
    run_compressed_list1_csr,
    run_resident_hybrid_list1,
    run_streamed_list1,
    run_svd_list1_steps,
)
from volumential.fmm.sumpy import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
)
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager


def _make_queue() -> cl.CommandQueue:
    """Create a non-interactive PyOpenCL queue from the active test context."""
    ctx = cl.create_some_context(interactive=False)
    return cl.CommandQueue(ctx)


def _rand_arr(
    rng: np.random.Generator, shape: tuple[int, ...], dtype: np.dtype
) -> np.ndarray:
    """Return a contiguous random real or complex array of *dtype*."""
    dt = np.dtype(dtype)
    if dt.kind == "c":
        real_dt = np.float32 if dt == np.dtype(np.complex64) else np.float64
        return (
            rng.standard_normal(shape).astype(real_dt)
            + 1j * rng.standard_normal(shape).astype(real_dt)
        ).astype(dt)
    return rng.standard_normal(shape).astype(dt)


def _build_synthetic_csr(
    rng: np.random.Generator,
    n_tboxes: int,
    n_cases: int,
    n_pairs_per_box: int,
    dtype: np.dtype,
    *,
    include_empty: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic shared-stencil CSR List 1 adjacency table."""
    counts = np.full(n_tboxes, n_pairs_per_box, dtype=np.int32)
    if include_empty and n_tboxes > 2:
        counts[-1] = 0
    starts = np.zeros(n_tboxes + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])
    n_pairs = int(starts[-1])
    sbox = rng.integers(0, n_tboxes, size=n_pairs, dtype=np.int32)
    cid = np.empty(n_pairs, dtype=np.int32)
    for b in range(n_tboxes):
        a, c = int(starts[b]), int(starts[b + 1])
        cid[a:c] = np.arange(c - a, dtype=np.int32) % n_cases
    scale = _rand_arr(rng, (n_pairs,), dtype)
    return starts, sbox, cid, scale


def _reference_list1(
    src_l2: np.ndarray,
    t_cases_t: np.ndarray,
    starts: np.ndarray,
    sbox: np.ndarray,
    cid: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Compute exact NumPy reference List 1 output in float64/complex128."""
    n_tboxes = int(starts.size) - 1
    n_tgt = int(t_cases_t.shape[2])
    acc_dt = np.complex128 if np.dtype(src_l2.dtype).kind == "c" else np.float64
    out = np.zeros((n_tboxes, n_tgt), dtype=acc_dt)
    for b in range(n_tboxes):
        for p in range(int(starts[b]), int(starts[b + 1])):
            out[b] += (
                scale[p].astype(acc_dt)
                * src_l2[int(sbox[p])].astype(acc_dt)
                @ t_cases_t[int(cid[p])].astype(acc_dt)
            )
    return out


@pytest.mark.parametrize(
    ("name", "sched_fn", "args"),
    [
        ("resident_outer_f64", pde_compressed_list1_gpu_outer_schedule, (4, 2, 64)),
        (
            "resident_outer_f64_wg32",
            pde_compressed_list1_gpu_outer_schedule,
            (4, 2, 32),
        ),
        ("resident_outer_f32", pde_compressed_list1_gpu_outer_schedule, (4, 4, 32)),
        ("resident_outer_c128", pde_compressed_list1_gpu_outer_schedule, (2, 2, 64)),
        ("resident_outer_c64", pde_compressed_list1_gpu_outer_schedule, (4, 2, 32)),
        ("resident_tail", pde_compressed_list1_gpu_tiled_tail_schedule, (8, 64)),
        ("stream_outer_f64", pde_stream_case_list1_outer_gpu_schedule, (4, 2, 64)),
        ("stream_outer_c128", pde_stream_case_list1_outer_gpu_schedule, (2, 2, 64)),
        ("svd_proj_outer", pde_list1_svd_project_outer_gpu_schedule, (4, 2, 32)),
        ("svd_proj_tail", pde_list1_svd_project_tail_gpu_schedule, (8, 64)),
        (
            "svd_recon_outer",
            pde_list1_svd_reconstruct_outer_gpu_schedule,
            (4, 2, 32),
        ),
        ("svd_recon_tail", pde_list1_svd_reconstruct_tail_gpu_schedule, (8, 64)),
    ],
)
@pytest.mark.parametrize(
    "val_dtype",
    [np.float64, np.float32, np.complex128, np.complex64],
)
def test_wave8h_obligations_codegen_and_fp32_purity(
    name: str, sched_fn, args: tuple[int, ...], val_dtype: type
) -> None:
    """Verify 0 REFUTED facts, <=64 B private regs, and zero double in FP32/C64."""
    dt = np.dtype(val_dtype)
    if "outer" in name:
        tb, th, _wg = args
        if tb * th * dt.itemsize > 64:
            pytest.skip("config exceeds 64 B private budget for this dtype")
    sched = sched_fn(*args, val_dtype=dt)
    assert sched.buildable == (True, ""), f"{name} ({dt}): {sched.buildable}"

    oracle = IslOracle()
    for fact in decided_facts(sched._source.term):
        assert fact.status is not Status.REFUTED, fact
        if fact.status is Status.ASSUMED:
            verdict = oracle.decide(fact.term)
            assert verdict.ok, f"{name}: {fact} -> {verdict}"
    sch_refuted = [f for f in sched.facts() if f.status.name == "REFUTED"]
    assert not sch_refuted, f"{name} schedule refuted: {sch_refuted}"

    code = emit_code(sched)
    if dt in (np.dtype(np.float32), np.dtype(np.complex64)):
        body = re.sub(r"#pragma OPENCL EXTENSION cl_khr_fp64: enable", "", code)
        assert not re.search(r"\bdouble\b", body), (
            f"Unexpected double token in {dt.name} code for {name}"
        )

    if "outer" in name:
        tb, th, _wg = args
        assert tb * th * dt.itemsize <= 64
        m_acc = re.search(r"\bacc\[(\d+)\]", code)
        assert m_acc is not None
        assert int(m_acc.group(1)) * dt.itemsize <= 64
        # Every private register accumulator acc[...] index must remain strictly
        # 32-bit compile-time constant (no 64-bit casts or dynamic loop indices
        # that would force register spilling).
        allowed_acc_tokens = {"as_int", "convert_uint"}
        k_body = code.split("__kernel", 1)[-1]
        for m_idx in re.finditer(r"\bacc\[([^\]]+)\]", k_body):
            idx_expr = m_idx.group(1)
            assert "as_long" not in idx_expr and "convert_ulong" not in idx_expr, (
                f"64-bit index in private acc[...] of {name}: {m_idx.group(0)}"
            )
            bad_idents = [
                ident
                for ident in re.findall(r"[A-Za-z_]\w*", idx_expr)
                if ident not in allowed_acc_tokens
            ]
            assert not bad_idents, (
                f"Dynamic index {bad_idents} in acc[...] of {name}: {m_idx.group(0)}"
            )
        for line in code.splitlines():
            if "T_case[" in line:
                # loopty>=0.16.2 emits overflow-safe wrapping 64-bit pointer
                # arithmetic as_long(convert_ulong(...)) for symbolic array
                # dimensions; guard against bare unguarded 64-bit casts or
                # unintended double scalar promotion inside the inner loop.
                t_idx = line.split("T_case[", 1)[1]
                assert "as_long(convert_ulong(" in t_idx, (
                    f"Missing wrapping 64-bit index on T_case in {name}: {line}"
                )
            if "src_l2[" in line or "u_H[" in line:
                assert "as_long" in line, (
                    f"Missing 64-bit index on large box buffer in {name}: {line}"
                )
        # Verify Loopty static cost model reports <=64 B private & 0 high warnings.
        rep_gen = analyze_schedule(sched, device="generic_gpu")
        assert rep_gen.private_mem_bytes <= 64, (
            f"{name} ({dt}): generic_gpu private_mem_bytes="
            f"{rep_gen.private_mem_bytes} > 64"
        )
        assert not rep_gen.high_warnings, (
            f"{name} ({dt}): generic_gpu high warnings={rep_gen.high_warnings}"
        )
        queue = _make_queue()
        if int(queue.device.type) & int(cl.device_type.GPU):
            report = analyze_schedule(sched, device=queue.device)
            assert report.private_mem_bytes <= 64, (
                f"{name} ({dt}): private_mem_bytes={report.private_mem_bytes} > 64"
            )
            assert not report.high_warnings, (
                f"{name} ({dt}): high-severity warnings={report.high_warnings}"
            )


def test_choose_gpu_outer_product_params_policy() -> None:
    """Verify <=64 B dtype-aware budget, divisibility, and mode routing."""
    fake_igpu = SimpleNamespace(
        device=SimpleNamespace(
            max_work_group_size=256, max_work_item_sizes=(256, 256, 256)
        )
    )
    fake_discrete = SimpleNamespace(
        device=SimpleNamespace(
            max_work_group_size=1024, max_work_item_sizes=(1024, 1024, 64)
        )
    )

    # Single-precision stays on Wave-8g single-launch high-occupancy tiling.
    for mode_name in ("resident", "stream", "svd_proj", "svd_recon"):
        assert (
            _choose_gpu_outer_product_params(
                fake_igpu, 16, 400, np.dtype(np.float32), mode=mode_name
            )
            is None
        )
        assert (
            _choose_gpu_outer_product_params(
                fake_igpu, 8, 400, np.dtype(np.complex64), mode=mode_name
            )
            is None
        )

    assert _choose_gpu_outer_product_params(
        fake_igpu, 8, 400, np.dtype(np.float64), mode="resident"
    ) == (4, 2, 32)
    assert _choose_gpu_outer_product_params(
        fake_igpu, 8, 196, np.dtype(np.float64), mode="resident"
    ) == (4, 2, 32)
    assert _choose_gpu_outer_product_params(
        fake_discrete, 24, 400, np.dtype(np.float64), mode="resident"
    ) == (4, 2, 64)
    assert _choose_gpu_outer_product_params(
        fake_discrete, 24, 625, np.dtype(np.float64), mode="resident"
    ) == (4, 2, 32)
    assert _choose_gpu_outer_product_params(
        fake_discrete, 12, 400, np.dtype(np.complex128), mode="resident"
    ) == (2, 2, 64)

    assert _choose_gpu_outer_product_params(
        fake_igpu, 8, 400, np.dtype(np.float64), mode="stream"
    ) == (4, 2, 32)
    assert _choose_gpu_outer_product_params(
        fake_discrete, 24, 400, np.dtype(np.float64), mode="stream"
    ) == (4, 2, 64)
    assert (
        _choose_gpu_outer_product_params(
            fake_igpu, 8, 196, np.dtype(np.float64), mode="stream"
        )
        is None
    )
    assert _choose_gpu_outer_product_params(
        fake_discrete, 12, 400, np.dtype(np.complex128), mode="stream"
    ) == (2, 2, 64)

    assert (
        _choose_gpu_outer_product_params(
            fake_igpu, 8, 64, np.dtype(np.float64), mode="svd_proj"
        )
        is None
    )
    assert _choose_gpu_outer_product_params(
        fake_igpu, 8, 128, np.dtype(np.float64), mode="svd_proj"
    ) == (4, 2, 32)
    assert (
        _choose_gpu_outer_product_params(
            fake_igpu, 8, 96, np.dtype(np.float64), mode="svd_proj"
        )
        is None
    )
    assert (
        _choose_gpu_outer_product_params(
            fake_igpu, 8, 400, np.dtype(np.float64), mode="svd_recon"
        )
        is None
    )
    assert _choose_gpu_outer_product_params(
        fake_igpu, 8, 625, np.dtype(np.float64), mode="svd_recon"
    ) == (4, 2, 32)
    assert _choose_gpu_outer_product_params(
        fake_discrete, 12, 400, np.dtype(np.complex128), mode="svd_recon"
    ) == (2, 2, 64)


@pytest.mark.parametrize(
    ("val_dtype", "plan_tb", "n_tgt", "rtol"),
    [
        (np.float64, 8, 196, 1e-13),
        (np.float64, 8, 400, 1e-13),
        (np.float32, 16, 196, 1e-5),
        (np.float32, 16, 400, 1e-5),
        (np.complex128, 4, 205, 1e-13),
        (np.complex64, 8, 400, 1e-5),
    ],
)
def test_wave8h_resident_csr_parity_and_zero_warnings(
    val_dtype: type, plan_tb: int, n_tgt: int, rtol: float
) -> None:
    """Verify resident outer-product + tail parity and zero GPU perf warnings."""
    queue = _make_queue()
    rng = np.random.default_rng(101 + n_tgt)
    dt = np.dtype(val_dtype)
    n_tboxes = plan_tb * 4 + 3
    n_src = 48
    n_cases = 5
    starts, sbox, cid, scale = _build_synthetic_csr(
        rng, n_tboxes, n_cases, 4, dt, include_empty=True
    )
    src_h = _rand_arr(rng, (n_tboxes, n_src), dt)
    t_cases_h = _rand_arr(rng, (n_cases, n_src, n_tgt), dt)
    ref = _reference_list1(src_h, t_cases_h, starts, sbox, cid, scale)

    src_d = cla.to_device(queue, src_h)
    t_cases_d = cla.to_device(queue, t_cases_h)
    starts_d = cla.to_device(queue, starts)
    sbox_d = cla.to_device(queue, sbox)
    cid_d = cla.to_device(queue, cid)
    scale_d = cla.to_device(queue, scale)
    u_d = cla.zeros(queue, (n_tboxes, n_tgt), dtype=dt)
    cpu_plan = build_pde_list1_cpu_plan(
        queue, starts, sbox, cid, scale, tile_b=plan_tb
    )
    assert cpu_plan is not None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        evt = run_compressed_list1_csr(
            queue,
            src_d,
            t_cases_d,
            starts_d,
            sbox_d,
            cid_d,
            scale_d,
            u_d,
            n_pairs=int(starts[-1]),
            cpu_plan=cpu_plan,
        )
        evt.wait()

    perf_warns = [
        str(w.message)
        for w in caught
        if "PerformanceWarning" in type(w.message).__name__
    ]
    assert not perf_warns, f"Unexpected GPU performance warnings: {perf_warns}"

    got = u_d.get(queue=queue)
    rel_err = float(
        np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-30)
    )
    assert rel_err < rtol, f"resident rel_err={rel_err:.2e} >= {rtol}"


@pytest.mark.parametrize(
    ("val_dtype", "plan_tb", "n_tgt", "rtol"),
    [
        (np.float64, 8, 256, 1e-13),
        (np.float64, 8, 400, 1e-13),
        (np.float32, 16, 400, 1e-5),
        (np.complex128, 4, 300, 1e-13),
        (np.complex64, 8, 400, 1e-5),
    ],
)
def test_wave8h_streamed_and_hybrid_parity(
    val_dtype: type, plan_tb: int, n_tgt: int, rtol: float
) -> None:
    """Verify streamed and resident-hybrid outer-product paths match reference."""
    queue = _make_queue()
    rng = np.random.default_rng(202 + n_tgt)
    dt = np.dtype(val_dtype)
    n_tboxes = plan_tb * 3 + 5
    n_src = 40
    n_cases = 4
    starts, sbox, cid, scale = _build_synthetic_csr(
        rng, n_tboxes, n_cases, 3, dt, include_empty=False
    )
    src_h = _rand_arr(rng, (n_tboxes, n_src), dt)
    t_cases_h = _rand_arr(rng, (n_cases, n_src, n_tgt), dt)
    ref = _reference_list1(src_h, t_cases_h, starts, sbox, cid, scale)

    stream_plan = build_pde_list1_stream_plan(
        queue, starts, sbox, cid, scale, tile_b=plan_tb
    )
    src_d = cla.to_device(queue, src_h)
    t_cases_d = cla.to_device(queue, t_cases_h)
    u_stream_d = cla.zeros(
        queue, (stream_plan.n_tboxes + stream_plan.pad_rows, n_tgt), dtype=dt
    )
    u_hybrid_d = cla.zeros(
        queue, (stream_plan.n_tboxes + stream_plan.pad_rows, n_tgt), dtype=dt
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_streamed_list1(queue, src_d, t_cases_h, stream_plan, u_stream_d).wait()
        run_resident_hybrid_list1(
            queue, src_d, t_cases_d, stream_plan, u_hybrid_d
        ).wait()

    perf_warns = [
        str(w.message)
        for w in caught
        if "PerformanceWarning" in type(w.message).__name__
    ]
    assert not perf_warns, f"Unexpected GPU performance warnings: {perf_warns}"

    for tag, got in (
        ("stream", u_stream_d.get(queue=queue)[:n_tboxes]),
        ("hybrid", u_hybrid_d.get(queue=queue)[:n_tboxes]),
    ):
        rel_err = float(
            np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-30)
        )
        assert rel_err < rtol, f"{tag} rel_err={rel_err:.2e} >= {rtol}"


@pytest.mark.parametrize(
    ("val_dtype", "plan_tb", "rtol"),
    [
        (np.float64, 8, 1e-13),
        (np.float32, 16, 1e-5),
        (np.complex128, 4, 1e-13),
        (np.complex64, 8, 1e-5),
    ],
)
@pytest.mark.parametrize("resident_factors", [True, False])
def test_wave8h_svd_heterogeneous_ranks_parity(
    val_dtype: type, plan_tb: int, rtol: float, resident_factors: bool
) -> None:
    """Verify SVD outer-product + fallback parity across exact, tail, small ranks."""
    queue = _make_queue()
    rng = np.random.default_rng(303)
    dt = np.dtype(val_dtype)
    n_tboxes = plan_tb * 3 + 2
    n_src = 160
    n_tgt = 400
    # Mix exact mod-64 (64, 128), small-tail (140), awkward (96), and tiny (24).
    ranks_list = [64, 96, 128, 140, 24]
    n_cases = len(ranks_list)
    starts, sbox, cid, scale = _build_synthetic_csr(
        rng, n_tboxes, n_cases, n_cases, dt
    )
    src_h = _rand_arr(rng, (n_tboxes, n_src), dt)
    factors_host: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    t_dense = np.empty((n_cases, n_src, n_tgt), dtype=dt)
    for c, r in enumerate(ranks_list):
        u_c = _rand_arr(rng, (n_src, r), dt) * np.float32(0.1)
        v_c = _rand_arr(rng, (r, n_tgt), dt) * np.float32(0.1)
        factors_host[c] = (u_c, v_c)
        t_dense[c] = (u_c @ v_c).astype(dt)

    ref = _reference_list1(src_h, t_dense, starts, sbox, cid, scale)
    stream_plan = build_pde_list1_stream_plan(
        queue, starts, sbox, cid, scale, tile_b=plan_tb
    )
    factors_dev = (
        {
            c: (cla.to_device(queue, uv[0]), cla.to_device(queue, uv[1]))
            for c, uv in factors_host.items()
        }
        if resident_factors
        else None
    )
    svd_factors = PDEList1SVDFactors(
        ranks=dict(enumerate(ranks_list)),
        factors_host=None if resident_factors else factors_host,
        factors_dev=factors_dev,
        n_src=n_src,
        n_tgt=n_tgt,
    )

    src_d = cla.to_device(queue, src_h)
    u_d = cla.zeros(
        queue, (stream_plan.n_tboxes + stream_plan.pad_rows, n_tgt), dtype=dt
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_svd_list1_steps(
            queue, src_d, svd_factors, stream_plan, stream_plan.steps, u_d
        ).wait()

    perf_warns = [
        str(w.message)
        for w in caught
        if "PerformanceWarning" in type(w.message).__name__
    ]
    assert not perf_warns, f"Unexpected GPU performance warnings: {perf_warns}"

    got = u_d.get(queue=queue)[:n_tboxes]
    rel_err = float(
        np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-30)
    )
    assert rel_err < rtol, f"svd rel_err={rel_err:.2e} >= {rtol}"


def test_wave8h_end_to_end_3d_sumpy_pde_parity(tmp_path, monkeypatch) -> None:
    """Verify end-to-end 3D sumpy_pde Laplace q=6 parity in FP64 and FP32."""
    import volumential.fmm.pde_conforming.kernels as pde_kernels

    queue = _make_queue()
    ctx = queue.context
    dim = 3
    q_order = 6
    mesh = MeshGen3D(q_order, 2, a=-0.5, b=0.5, queue=queue)
    q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, queue, dim, q_order, mesh, a=-0.5, b=0.5
    )
    pts = np.stack([q_pts[d].get(queue=queue) for d in range(dim)], axis=0)
    q_weights = q_w.get(queue=queue)
    rho_np = np.exp(-3.0 * np.sum(pts**2, axis=0))

    knl = sknl.LaplaceKernel(dim)
    dtype = np.dtype(np.float64)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "lap3d_q6.sqlite"),
        root_extent=1.0,
        dtype=dtype,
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

    def _solve(cfg: PDEConformingConfig | None) -> np.ndarray:
        ti = FPNDSumpyTreeIndependentDataForWrangler(
            ctx,
            multipole_expansion_factory=lambda o, use_rscale=True: (
                sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                    knl, o, use_rscale=use_rscale
                )
            ),
            local_expansion_factory=lambda o, use_rscale=True: (
                sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                    knl, o, use_rscale=use_rscale
                )
            ),
            target_kernels=[knl],
        )
        w = FPNDSumpyExpansionWrangler(
            ti,
            queue,
            trav,
            dtype,
            lambda *_: 6,
            {repr(knl): tbl},
            q_order,
            pde_conforming=cfg,
        )
        src_w = cla.to_device(
            queue, np.ascontiguousarray(rho_np * q_weights, dtype=dtype)
        )
        mode_c = cla.to_device(queue, np.ascontiguousarray(rho_np, dtype=dtype))
        return drive_volume_fmm(trav, w, src_w, mode_c)[0].get(queue=queue)

    pot_f64_outer = _solve(PDEConformingConfig(precision="fp64"))
    pot_f32_outer = _solve(PDEConformingConfig(precision="fp32"))
    with monkeypatch.context() as mp:
        mp.setattr(
            pde_kernels, "_choose_gpu_outer_product_params", lambda *a, **kw: None
        )
        pot_f64_base = _solve(PDEConformingConfig(precision="fp64"))
        pot_f32_base = _solve(PDEConformingConfig(precision="fp32"))

    ref_norm = max(float(np.max(np.abs(pot_f64_base))), 1e-30)
    err_f64 = float(np.max(np.abs(pot_f64_outer - pot_f64_base))) / ref_norm
    err_f32 = float(np.max(np.abs(pot_f32_outer - pot_f32_base))) / ref_norm
    err_f32_vs_f64 = float(np.max(np.abs(pot_f32_outer - pot_f64_base))) / ref_norm
    assert err_f64 < 1e-13, f"3D sumpy_pde fp64 outer vs base rel_err={err_f64:.2e}"
    assert err_f32 < 1e-6, f"3D sumpy_pde fp32 outer vs base rel_err={err_f32:.2e}"
    assert err_f32_vs_f64 < 2e-5, (
        f"3D sumpy_pde fp32 vs fp64 rel_err={err_f32_vs_f64:.2e}"
    )

    # Verify exact single-case outer-product vs tiled parity at 3D q=6 dims.
    rng = np.random.default_rng(404)
    n_b, n_s, n_t = 32, 120, 196
    src_h = _rand_arr(rng, (n_b, n_s), dtype)
    t_case_h = _rand_arr(rng, (n_s, n_t), dtype)
    tb_d = cla.to_device(queue, np.arange(n_b, dtype=np.int32).reshape(-1, 8))
    sb_d = cla.to_device(
        queue, rng.integers(0, n_b, size=(n_b // 8, 8), dtype=np.int32)
    )
    sc_d = cla.to_device(queue, _rand_arr(rng, (n_b // 8, 8), dtype))
    src_d = cla.to_device(queue, src_h)
    t_case_d = cla.to_device(queue, t_case_h)
    u_base = cla.zeros(queue, (n_b, n_t), dtype=dtype)
    u_outer = cla.zeros(queue, (n_b, n_t), dtype=dtype)
    pde_stream_case_list1_tiled_schedule(8, 64, val_dtype=dtype).launch(
        queue,
        n_src=n_s,
        n_tgt=n_t,
        n_h=n_t,
        t_h_offset=0,
        u_h_offset=0,
        src_l2=src_d,
        T_case=t_case_d,
        tbox_idx=tb_d,
        sbox_idx=sb_d,
        scale=sc_d,
        u_H=u_base,
    ).wait()
    pde_stream_case_list1_outer_gpu_schedule(8, 2, 32, val_dtype=dtype).launch(
        queue,
        n_src=n_s,
        n_tgt=n_t,
        n_gh=n_t // 64,
        src_l2=src_d,
        T_case=t_case_d,
        tbox_idx=tb_d,
        sbox_idx=sb_d,
        scale=sc_d,
        u_H=u_outer,
    ).wait()
    pde_stream_case_list1_tiled_schedule(8, 64, val_dtype=dtype).launch(
        queue,
        n_src=n_s,
        n_tgt=n_t,
        n_h=n_t % 64,
        t_h_offset=(n_t // 64) * 64,
        u_h_offset=(n_t // 64) * 64,
        src_l2=src_d,
        T_case=t_case_d,
        tbox_idx=tb_d,
        sbox_idx=sb_d,
        scale=sc_d,
        u_H=u_outer,
    ).wait()
    k_err = float(
        np.max(np.abs(u_outer.get() - u_base.get()))
        / max(float(np.max(np.abs(u_base.get()))), 1e-30)
    )
    assert k_err < 1e-13, f"3D q=6 stream outer vs tiled rel_err={k_err:.2e}"


@pytest.mark.parametrize(
    ("val_dtype", "tb", "th"),
    [
        (np.float32, 8, 4),
        (np.complex64, 4, 4),
    ],
)
def test_wave8h_direct_single_precision_outer_kernels_parity(
    val_dtype: type, tb: int, th: int
) -> None:
    """Verify direct FP32/Complex64 outer-product kernels match exact reference."""
    queue = _make_queue()
    rng = np.random.default_rng(505)
    dt = np.dtype(val_dtype)
    wg_h = 32
    bn = th * wg_h
    n_b, n_s, n_t, n_r, n_p = 32, 48, bn + 19, bn + 11, 3
    src_h = _rand_arr(rng, (n_b, n_s), dt)
    t_cases_h = _rand_arr(rng, (n_p, n_s, n_t), dt)
    u_case_h = _rand_arr(rng, (n_s, n_r), dt) * np.float32(0.1)
    v_case_h = _rand_arr(rng, (n_r, n_t), dt) * np.float32(0.1)
    tbox_h = np.arange(n_b, dtype=np.int32).reshape(-1, tb)
    sbox_h = rng.integers(0, n_b, size=(n_b // tb, tb), dtype=np.int32)
    sc_h = _rand_arr(rng, (n_b // tb, tb), dt)
    psb_h = rng.integers(0, n_b, size=(n_b // tb, n_p, tb), dtype=np.int32)
    psc_h = _rand_arr(rng, (n_b // tb, n_p, tb), dt)
    pc_h = np.arange(n_p, dtype=np.int32)

    src_d = cla.to_device(queue, src_h)
    t_cases_d = cla.to_device(queue, t_cases_h)
    u_case_d = cla.to_device(queue, u_case_h)
    v_case_d = cla.to_device(queue, v_case_h)
    tb_d = cla.to_device(queue, tbox_h)
    sb_d = cla.to_device(queue, sbox_h)
    sc_d = cla.to_device(queue, sc_h)
    psb_d = cla.to_device(queue, psb_h)
    psc_d = cla.to_device(queue, psc_h)
    pc_d = cla.to_device(queue, pc_h)

    # 1. Resident outer-product + tail
    u_res = cla.zeros(queue, (n_b, n_t), dtype=dt)
    pde_compressed_list1_gpu_outer_schedule(tb, th, wg_h, val_dtype=dt).launch(
        queue,
        n_src=n_s,
        n_tgt=n_t,
        n_gh=n_t // bn,
        src_l2=src_d,
        T_cases_T=t_cases_d,
        tbox_idx=tb_d.reshape(-1, 1, tb),
        pair_sbox=psb_d.reshape(-1, n_p, 1, tb),
        pair_case_idx=pc_d,
        pair_scale=psc_d.reshape(-1, n_p, 1, tb),
        u_H=u_res,
    ).wait()
    pde_compressed_list1_gpu_tiled_tail_schedule(tb, 64, val_dtype=dt).launch(
        queue,
        n_src=n_s,
        n_tgt=n_t,
        n_h=n_t % bn,
        h_offset=(n_t // bn) * bn,
        src_l2=src_d,
        T_cases_T=t_cases_d,
        tbox_idx=tb_d,
        pair_sbox=psb_d,
        pair_case_idx=pc_d,
        pair_scale=psc_d,
        u_H=u_res,
    ).wait()
    acc_dt = np.complex128 if dt.kind == "c" else np.float64
    ref_res = np.zeros((n_b, n_t), dtype=acc_dt)
    for g in range(n_b // tb):
        for p in range(n_p):
            for bi in range(tb):
                ref_res[tbox_h[g, bi]] += (
                    psc_h[g, p, bi].astype(acc_dt)
                    * src_h[psb_h[g, p, bi]].astype(acc_dt)
                    @ t_cases_h[p].astype(acc_dt)
                )
    err_res = float(
        np.max(np.abs(u_res.get() - ref_res))
        / max(float(np.max(np.abs(ref_res))), 1e-30)
    )
    assert err_res < 1e-5, f"direct {dt} resident outer err={err_res:.2e}"

    # 2. Streamed outer-product + tail
    u_str = cla.zeros(queue, (n_b, n_t), dtype=dt)
    pde_stream_case_list1_outer_gpu_schedule(tb, th, wg_h, val_dtype=dt).launch(
        queue,
        n_src=n_s,
        n_tgt=n_t,
        n_gh=n_t // bn,
        src_l2=src_d,
        T_case=t_cases_d[0],
        tbox_idx=tb_d,
        sbox_idx=sb_d,
        scale=sc_d,
        u_H=u_str,
    ).wait()
    pde_stream_case_list1_tiled_schedule(tb, 64, val_dtype=dt).launch(
        queue,
        n_src=n_s,
        n_tgt=n_t,
        n_h=n_t % bn,
        t_h_offset=(n_t // bn) * bn,
        u_h_offset=(n_t // bn) * bn,
        src_l2=src_d,
        T_case=t_cases_d[0],
        tbox_idx=tb_d,
        sbox_idx=sb_d,
        scale=sc_d,
        u_H=u_str,
    ).wait()
    ref_str = np.zeros((n_b, n_t), dtype=acc_dt)
    for g in range(n_b // tb):
        for bi in range(tb):
            ref_str[tbox_h[g, bi]] += (
                sc_h[g, bi].astype(acc_dt)
                * src_h[sbox_h[g, bi]].astype(acc_dt)
                @ t_cases_h[0].astype(acc_dt)
            )
    err_str = float(
        np.max(np.abs(u_str.get() - ref_str))
        / max(float(np.max(np.abs(ref_str))), 1e-30)
    )
    assert err_str < 1e-5, f"direct {dt} stream outer err={err_str:.2e}"

    # 3. SVD proj + recon outer-product + tails
    tmp_d = cla.empty(queue, (n_b // tb, tb, n_r), dtype=dt)
    u_svd = cla.zeros(queue, (n_b, n_t), dtype=dt)
    pde_list1_svd_project_outer_gpu_schedule(tb, th, wg_h, val_dtype=dt).launch(
        queue,
        n_src=n_s,
        n_rank=n_r,
        n_gk=n_r // bn,
        src_l2=src_d,
        U_case=u_case_d,
        sbox_idx=sb_d,
        scale=sc_d,
        tmp=tmp_d,
    ).wait()
    pde_list1_svd_project_tail_gpu_schedule(tb, 64, val_dtype=dt).launch(
        queue,
        n_src=n_s,
        n_rank=n_r,
        n_k=n_r % bn,
        k_offset=(n_r // bn) * bn,
        src_l2=src_d,
        U_case=u_case_d,
        sbox_idx=sb_d,
        scale=sc_d,
        tmp=tmp_d,
    ).wait()
    pde_list1_svd_reconstruct_outer_gpu_schedule(tb, th, wg_h, val_dtype=dt).launch(
        queue,
        n_rank=n_r,
        n_tgt=n_t,
        n_gh=n_t // bn,
        tmp=tmp_d,
        V_case=v_case_d,
        tbox_idx=tb_d,
        u_H=u_svd,
    ).wait()
    pde_list1_svd_reconstruct_tail_gpu_schedule(tb, 64, val_dtype=dt).launch(
        queue,
        n_rank=n_r,
        n_tgt=n_t,
        n_h=n_t % bn,
        h_offset=(n_t // bn) * bn,
        tmp=tmp_d,
        V_case=v_case_d,
        tbox_idx=tb_d,
        u_H=u_svd,
    ).wait()
    ref_svd = np.zeros((n_b, n_t), dtype=acc_dt)
    uv_ref = u_case_h.astype(acc_dt) @ v_case_h.astype(acc_dt)
    for g in range(n_b // tb):
        for bi in range(tb):
            ref_svd[tbox_h[g, bi]] += (
                sc_h[g, bi].astype(acc_dt)
                * src_h[sbox_h[g, bi]].astype(acc_dt)
                @ uv_ref
            )
    err_svd = float(
        np.max(np.abs(u_svd.get() - ref_svd))
        / max(float(np.max(np.abs(ref_svd))), 1e-30)
    )
    assert err_svd < 1e-5, f"direct {dt} svd outer err={err_svd:.2e}"
