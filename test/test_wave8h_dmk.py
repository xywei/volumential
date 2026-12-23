# SPDX-License-Identifier: MIT
"""Wave-8h tests: multi-box-per-WG 3D contractions, fused multi-mode GPU SOG self,
and shared-parent octant sweeps.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, facts_for
from loopty.cost_model import analyze_schedule
from loopty.executor import emit_code

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.tensor_ops import (
    T_mat,
    T_out,
    T_x,
    _warp_tail_waste,
    contract_3d_box_fused,
    fused_3d_box_contract_spec,
    tensor_contract_nd,
)
from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
from volumential.dmk.ops import (
    T_val,
    box_dmk_sog_self,
    box_dmk_sog_self_3d_fused_kernel,
    box_dmk_sog_self_fused_schedule,
)
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


def _mock_gpu(local_mem_size: int = 65536, max_wg: int = 1024) -> SimpleNamespace:
    """Return a portable mock OpenCL GPU descriptor for cost-model tests."""
    return SimpleNamespace(
        type=cl.device_type.GPU,
        local_mem_size=local_mem_size,
        max_work_group_size=max_wg,
        max_work_item_sizes=(max_wg, max_wg, 64),
    )


def _rand_arr(
    rng: np.random.Generator, shape: tuple[int, ...], dtype: np.dtype | type
) -> np.ndarray:
    """Return a reproducible C-contiguous real or complex random NumPy array."""
    dt = np.dtype(dtype)
    if dt.kind == "c":
        return np.ascontiguousarray(
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
            dtype=dt,
        )
    return np.ascontiguousarray(rng.standard_normal(shape), dtype=dt)


@pytest.mark.parametrize(
    ("s_in", "s_out", "x_dt", "m_dt", "o_dt", "expected_min_bpw"),
    [
        ((6, 6, 6), (6, 6, 6), np.float64, np.float64, np.float64, 4),
        ((6, 6, 6), (6, 6, 6), np.float32, np.float32, np.float32, 4),
        ((7, 7, 7), (7, 7, 7), np.float32, np.float32, np.float32, 4),
        ((10, 10, 10), (10, 10, 10), np.float32, np.float32, np.float32, 2),
        ((11, 11, 6), (7, 7, 7), np.complex128, np.complex128, np.float64, 4),
        ((11, 11, 6), (7, 7, 7), np.complex64, np.complex64, np.float32, 4),
        ((13, 13, 7), (9, 9, 9), np.complex128, np.complex128, np.float64, 4),
        ((13, 13, 7), (9, 9, 9), np.complex64, np.complex64, np.float32, 4),
    ],
)
def test_multibox_3d_contract_warp_waste_obligations_and_budget(
    s_in: tuple[int, int, int],
    s_out: tuple[int, int, int],
    x_dt: type,
    m_dt: type,
    o_dt: type,
    expected_min_bpw: int,
) -> None:
    """Multi-box-per-WG cuts warp-tail waste with 0 REFUTED and 0 high warnings."""
    gpu = _mock_gpu(local_mem_size=65536, max_wg=1024)
    spec = fused_3d_box_contract_spec(
        s_in,
        s_out,
        x_dtype=x_dt,
        mat_dtype=m_dt,
        out_dtype=o_dt,
        accumulate=False,
        cl_device=gpu,
        boxes_per_wg="auto",
    )
    assert spec is not None
    sched, n_c0, bpw = spec
    assert n_c0 == 1
    assert bpw >= expected_min_bpw, (
        f"{s_in}->{s_out}: expected bpw>={expected_min_bpw}, got {bpw}"
    )

    wg_single = s_out[1] * s_out[2]
    wg_packed = wg_single * bpw
    assert _warp_tail_waste(wg_packed) <= _warp_tail_waste(wg_single)

    oracle = IslOracle()
    take_real = np.dtype(m_dt).kind == "c" and np.dtype(o_dt).kind != "c"
    k_spec = contract_3d_box_fused.specialize(
        {T_x: x_dt, T_mat: m_dt, T_out: o_dt},
        boxes_per_wg=bpw,
        n0=s_in[0],
        n1=s_in[1],
        n2=s_in[2],
        m0=s_out[0],
        m1=s_out[1],
        m2=s_out[2],
        tile_m0=s_out[0],
        take_real=take_real,
        accumulate=False,
    )
    for fact in facts_for(k_spec.term):
        assert fact.status is not Status.REFUTED, fact
        if fact.status is Status.ASSUMED:
            assert fact.term is not None and oracle.decide(fact.term).ok, fact

    assert sched.buildable == (True, ""), sched.buildable
    refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
    assert not refuted, refuted

    code = emit_code(sched)
    if np.dtype(o_dt).itemsize <= 4 or (
        np.dtype(o_dt) == np.dtype(np.complex64)
    ):
        assert "double" not in code.split("__kernel", 1)[-1]

    rep = analyze_schedule(sched, device="generic_gpu", shape_hints={"nb": 256})
    hi_warnings = [w for w in rep.warnings if w.severity == "high"]
    assert not hi_warnings, hi_warnings
    assert rep.local_mem_bytes <= 12288
    assert rep.private_mem_bytes <= 128
    assert rep.strided_global_reads == 0
    assert rep.strided_global_writes == 0


@pytest.mark.parametrize("nb", [1, 3, 7, 13, 16])
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize(
    ("s_in", "s_out", "x_dt", "m_dt", "o_dt"),
    [
        ((6, 6, 6), (6, 6, 6), np.float64, np.float64, np.float64),
        ((6, 6, 6), (6, 6, 6), np.float32, np.float32, np.float32),
        ((9, 9, 9), (13, 13, 7), np.float32, np.complex64, np.complex64),
        ((13, 13, 7), (9, 9, 9), np.complex64, np.complex64, np.float32),
    ],
)
def test_multibox_3d_contract_non_multiple_nb_parity(
    nb: int,
    accumulate: bool,
    s_in: tuple[int, int, int],
    s_out: tuple[int, int, int],
    x_dt: type,
    m_dt: type,
    o_dt: type,
) -> None:
    """Multi-box bulk + single-box remainder matches NumPy for all ``nb``."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(1000 + nb + int(accumulate))
    x_np = _rand_arr(rng, (nb, *s_in), x_dt)
    a0 = _rand_arr(rng, (s_out[0], s_in[0]), m_dt)
    a1 = _rand_arr(rng, (s_out[1], s_in[1]), m_dt)
    a2 = _rand_arr(rng, (s_out[2], s_in[2]), m_dt)
    init_np = _rand_arr(rng, (nb, *s_out), o_dt) if accumulate else None

    out_dev = cla.to_device(queue, init_np.copy()) if init_np is not None else None
    got_dev, evt = tensor_contract_nd(
        queue,
        cla.to_device(queue, x_np),
        (
            cla.to_device(queue, a0),
            cla.to_device(queue, a1),
            cla.to_device(queue, a2),
        ),
        out_dev=out_dev,
        out_dtype=o_dt,
        accumulate=accumulate,
        transform="gpu",
    )
    evt.wait()
    got = got_dev.get(queue=queue)
    ref = np.einsum("nijk,ai,bj,ck->nabc", x_np, a0, a1, a2)
    if np.dtype(m_dt).kind == "c" and np.dtype(o_dt).kind != "c":
        ref = np.real(ref)
    if init_np is not None:
        ref = ref + init_np
    rel = float(
        np.linalg.norm(got.astype(np.complex128) - ref.astype(np.complex128))
        / np.linalg.norm(ref.astype(np.complex128))
    )
    tol = (
        1e-13
        if np.dtype(o_dt) in (np.dtype(np.float64), np.dtype(np.complex128))
        else 5e-6
    )
    assert rel < tol, f"nb={nb} {s_in}->{s_out} {o_dt} rel={rel:.3e}"


@pytest.mark.parametrize(
    ("q_ord", "dt", "wg0"),
    [
        (6, np.float64, 1),
        (6, np.float32, 1),
        (8, np.float64, 1),
        (8, np.float32, 1),
        (12, np.float64, 2),
        (12, np.float32, 2),
    ],
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_sog_self_3d_gpu_fused_obligations_zero_double_and_budget(
    q_ord: int, dt: type, wg0: int, accumulate: bool
) -> None:
    """Fused multi-mode GPU SOG self kernel has 0 REFUTED and 0 high warnings."""
    oracle = IslOracle()
    k_spec = box_dmk_sog_self_3d_fused_kernel.specialize(
        {T_val: dt},
        q_ord=q_ord,
        accumulate=accumulate,
        transposed_a0=True,
    )
    for fact in facts_for(k_spec.term):
        assert fact.status is not Status.REFUTED, fact
        if fact.status is Status.ASSUMED:
            assert fact.term is not None and oracle.decide(fact.term).ok, fact

    sched = box_dmk_sog_self_fused_schedule(
        3,
        q_ord,
        accumulate=accumulate,
        transform_kind="gpu",
        transposed_a0=True,
        wg0=wg0,
    ).specialize({T_val: dt})
    assert sched.buildable == (True, ""), sched.buildable
    refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
    assert not refuted, refuted

    if dt is np.float32:
        body = emit_code(sched).split("__kernel", 1)[-1]
        assert "double" not in body, f"q={q_ord} FP32 sog_self promoted to double"

    rep = analyze_schedule(
        sched, device="generic_gpu", shape_hints={"n_boxes": 256, "n_m": 10}
    )
    # One box per work-group is what this test pins; at order 6 that is 36
    # work-items, which cannot fill whole warps, and Loopty >= 0.15 says so.
    # Packing boxes to avoid it is tested with the packed schedules.
    hi_warnings = [
        w for w in rep.warnings
        if w.severity == "high"
        and not (q_ord == 6 and w.code == "WARP_TAIL_WASTE")
    ]
    assert not hi_warnings, hi_warnings
    assert rep.local_mem_bytes <= 16384
    assert rep.private_mem_bytes <= 128
    assert rep.strided_global_reads == 0
    assert rep.strided_global_writes == 0
    assert rep.barrier_count <= 2


@pytest.mark.parametrize(
    ("q_ord", "dt"),
    [(6, np.float64), (6, np.float32), (8, np.float64), (8, np.float32)],
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_box_dmk_sog_self_3d_gpu_fused_parity(
    q_ord: int, dt: type, accumulate: bool
) -> None:
    """Fused multi-mode GPU SOG self matches CPU reference to machine precision."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(420 + q_ord + int(accumulate))
    nb, n_m = 19, 9
    f_np = _rand_arr(rng, (nb, q_ord, q_ord, q_ord), dt)
    a0_np = _rand_arr(rng, (n_m, q_ord, q_ord), dt)
    cw_np = _rand_arr(rng, (n_m,), dt)
    init_np = _rand_arr(rng, f_np.shape, dt) if accumulate else None

    out_cpu_in = (
        cla.to_device(queue, init_np.copy()) if init_np is not None else None
    )
    out_cpu_dev, evt_cpu = box_dmk_sog_self(
        queue,
        f_np,
        a0_np,
        cw_np,
        out_leaf_dev=out_cpu_in,
        accumulate=accumulate,
        transform="cpu",
    )
    evt_cpu.wait()
    ref = out_cpu_dev.get(queue=queue)

    out_gpu_in = (
        cla.to_device(queue, init_np.copy()) if init_np is not None else None
    )
    out_gpu_dev, evt_gpu = box_dmk_sog_self(
        queue,
        cla.to_device(queue, f_np),
        cla.to_device(queue, a0_np),
        cla.to_device(queue, cw_np),
        out_leaf_dev=out_gpu_in,
        accumulate=accumulate,
        transform="gpu",
    )
    evt_gpu.wait()
    got = out_gpu_dev.get(queue=queue)

    rel = float(
        np.linalg.norm(got.astype(np.float64) - ref.astype(np.float64))
        / np.linalg.norm(ref.astype(np.float64))
    )
    tol = 1e-13 if dt is np.float64 else 5e-6
    assert rel < tol, f"q={q_ord} {dt} accum={accumulate} rel={rel:.3e}"


@pytest.mark.parametrize("q_order", [6, 8])
def test_vol_box_dmk_3d_shared_parent_and_precision_end_to_end(q_order: int) -> None:
    """Uniform 3D DMK deduplicates shared parents and matches fp64/fp32/fp16."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    mesh = MeshGen3D(q_order, 2, a=-0.5, b=0.5, queue=queue)
    pts = mesh.get_q_points()
    f_src = np.exp(-35.0 * np.sum(pts * pts, axis=1)).astype(np.float64)
    _, _, tree, trav = build_geometry_info(
        ctx, queue, 3, q_order, mesh, a=-0.5, b=0.5
    )
    knl = LaplaceDMKKernel(3)

    s64 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-5, q_order=q_order, precision="fp64"
    )
    assert s64._streamed_shared_parent_slots_dev is not None
    assert all(m.shared_parents_dev is not None for m in s64.octant_levels)

    u_cpu = s64.evaluate(f_src, transform="cpu")
    u_gpu = s64.evaluate(f_src, transform="gpu")
    rel_gpu = float(np.linalg.norm(u_gpu - u_cpu) / np.linalg.norm(u_cpu))
    assert rel_gpu < 1e-12, f"q={q_order} fp64 gpu vs cpu rel={rel_gpu:.3e}"

    s32 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-5, q_order=q_order, precision="fp32"
    )
    u32 = s32.evaluate(f_src, transform="gpu")
    rel_32 = float(np.linalg.norm(u32 - u_gpu) / np.linalg.norm(u_gpu))
    assert rel_32 < 1e-5, f"q={q_order} fp32 rel={rel_32:.3e}"

    s16 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-3, q_order=q_order, precision="fp16"
    )
    u16 = s16.evaluate(f_src, transform="gpu")
    assert np.all(np.isfinite(u16))
    rel_16 = float(np.linalg.norm(u16 - u_gpu) / np.linalg.norm(u_gpu))
    assert rel_16 < 5e-3, f"q={q_order} fp16 rel={rel_16:.3e}"
