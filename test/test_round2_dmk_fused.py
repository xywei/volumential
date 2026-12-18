# SPDX-License-Identifier: MIT
"""Round-2 Batch 3A tests: fused ``__local`` DMK contractions & SOG optimization."""

from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from loopty.executor import emit_code

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime import tensor_ops
from volumential._runtime.tensor_ops import (
    _choose_contract_order,
    fused_tensor_contract_schedule,
    gather_boxes,
    gather_leaf_particles,
    scatter_add_leaf_particles,
    scatter_boxes,
    tensor_contract_nd,
)
from volumential.dmk import ops as dmk_ops
from volumential.dmk.ops import (
    box_dmk_csr_sog,
    box_dmk_directional_sog,
    box_dmk_sog_self,
    pw_colleague_translate,
)


@pytest.fixture
def cl_ctx_queue(fp64_queue):
    """Shared FP64 OpenCL context and command queue."""
    return fp64_queue.context, fp64_queue


def _mock_gpu(local_mem_size: int = 65536, max_wg: int = 256):
    """Create a portable mock OpenCL GPU descriptor for codegen tests."""
    return SimpleNamespace(
        type=cl.device_type.GPU,
        local_mem_size=local_mem_size,
        max_work_group_size=max_wg,
        max_work_item_sizes=(max_wg, max_wg, 64),
    )


def test_optimal_contraction_axis_order():
    """Verify Hermitian half-spectrum axis order in s4_p2pw and s4_pw2p."""
    # 3D s4_p2pw: (9, 9, 9) -> (13, 13, 7) contracts axis 2 (9 -> 7) first
    assert _choose_contract_order((9, 9, 9), (13, 13, 7)) == "rev"
    assert _choose_contract_order((12, 12, 12), (17, 17, 9)) == "rev"
    # 3D s4_pw2p: (13, 13, 7) -> (9, 9, 9) contracts axis 0 (13 -> 9) first
    assert _choose_contract_order((13, 13, 7), (9, 9, 9)) == "fwd"
    assert _choose_contract_order((17, 17, 9), (12, 12, 12)) == "fwd"
    # 2D s4_p2pw & s4_pw2p
    assert _choose_contract_order((9, 9), (13, 7)) == "rev"
    assert _choose_contract_order((13, 7), (9, 9)) == "fwd"


@pytest.mark.parametrize(
    (
        "label",
        "ndim",
        "s_in",
        "s_out",
        "x_dt",
        "m_dt",
        "o_dt",
        "local_mem",
        "expect_order",
    ),
    [
        # 3D s4_p2pw eps=1e-6: rev order, __local t0 = 9.07 KiB + private t1
        (
            "3d_p2pw_e6_48k",
            3,
            (9, 9, 9),
            (13, 13, 7),
            np.float64,
            np.complex128,
            np.complex128,
            49152,
            "rev",
        ),
        # 3D s4_p2pw eps=1e-9: rev order, __local t0 = 20.7 KiB (fits 48 KiB GPU)
        (
            "3d_p2pw_e9_48k",
            3,
            (12, 12, 12),
            (17, 17, 9),
            np.float64,
            np.complex128,
            np.complex128,
            49152,
            "rev",
        ),
        # 3D real expanding s1_p2proxy and small s6_eval stay fused on GPU
        (
            "3d_s1_p2proxy",
            3,
            (8, 8, 8),
            (9, 9, 9),
            np.float64,
            np.float64,
            np.float64,
            49152,
            "rev",
        ),
        (
            "3d_s6_eval_small",
            3,
            (6, 6, 6),
            (4, 4, 4),
            np.float64,
            np.float64,
            np.float64,
            49152,
            "rev",
        ),
        # 2D s4_p2pw & s4_pw2p stay fused across all stages
        (
            "2d_p2pw",
            2,
            (9, 9),
            (13, 7),
            np.float64,
            np.complex128,
            np.complex128,
            49152,
            "rev",
        ),
        (
            "2d_pw2p",
            2,
            (13, 7),
            (9, 9),
            np.complex128,
            np.complex128,
            np.float64,
            49152,
            "fwd",
        ),
    ],
)
def test_fused_local_gpu_codegen_and_obligations(
    label, ndim, s_in, s_out, x_dt, m_dt, o_dt, local_mem, expect_order
):
    """Verify single-kernel ``__local`` GPU codegen and 0 REFUTED obligations."""
    assert _choose_contract_order(s_in, s_out) == expect_order
    gpu = _mock_gpu(local_mem_size=local_mem, max_wg=256)
    sched = fused_tensor_contract_schedule(
        ndim,
        s_in,
        s_out,
        x_dtype=x_dt,
        mat_dtype=m_dt,
        out_dtype=o_dt,
        transform_kind="gpu",
        cl_device=gpu,
    )
    assert sched is not None, f"expected fused __local schedule for {label}"
    assert sched.buildable == (True, ""), (label, sched.buildable)
    refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
    assert not refuted, (label, refuted)
    code = emit_code(sched)
    assert code.count("__kernel") == 1, f"{label}: expected 1 fused __kernel"
    assert "__local" in code, f"{label}: expected __local scratchpad in OpenCL C"


@pytest.mark.parametrize(
    ("label", "s_in", "s_out", "x_dt", "m_dt", "o_dt", "local_mem"),
    [
        # 3D s4_pw2p (take_real=True) routes to 3 coalesced sweeps on GPU
        (
            "3d_pw2p_e6",
            (13, 13, 7),
            (9, 9, 9),
            np.complex128,
            np.complex128,
            np.float64,
            49152,
        ),
        (
            "3d_pw2p_e9",
            (17, 17, 9),
            (12, 12, 12),
            np.complex128,
            np.complex128,
            np.float64,
            65536,
        ),
        # 3D s6_eval with n_in >= 512 and n_in >= n_out routes to 3 sweeps on GPU
        (
            "3d_s6_eval_p9",
            (9, 9, 9),
            (8, 8, 8),
            np.float64,
            np.float64,
            np.float64,
            49152,
        ),
        (
            "3d_s6_eval_p12",
            (12, 12, 12),
            (8, 8, 8),
            np.float64,
            np.float64,
            np.float64,
            65536,
        ),
    ],
)
def test_fused_local_gpu_3d_shrinking_and_pw2p_route_to_3sweep(
    label, s_in, s_out, x_dt, m_dt, o_dt, local_mem
):
    """Verify 3D GPU s4_pw2p and large shrinking s6_eval route to 3-sweep path."""
    gpu = _mock_gpu(local_mem_size=local_mem, max_wg=256)
    sched_gpu = fused_tensor_contract_schedule(
        3,
        s_in,
        s_out,
        x_dtype=x_dt,
        mat_dtype=m_dt,
        out_dtype=o_dt,
        transform_kind="gpu",
        cl_device=gpu,
    )
    assert sched_gpu is None, f"expected 3-sweep fallback on GPU for {label}"
    # CPU fused private path remains available when within scratchpad budget
    if label in ("3d_pw2p_e6", "3d_s6_eval_p9"):
        sched_cpu = fused_tensor_contract_schedule(
            3,
            s_in,
            s_out,
            x_dtype=x_dt,
            mat_dtype=m_dt,
            out_dtype=o_dt,
            transform_kind="cpu",
            cl_device=gpu,
        )
        assert sched_cpu is not None and sched_cpu.buildable == (True, "")


def test_fused_local_budget_and_wg_portability():
    """Verify portable local_mem_size // 2 cap and max_work_group_size clamping."""
    # Tiny 4 KiB GPU local_mem -> budget = 2 KiB -> safe fallback (None)
    tiny_gpu = _mock_gpu(local_mem_size=4096, max_wg=256)
    assert (
        fused_tensor_contract_schedule(
            3,
            (9, 9, 9),
            (13, 13, 7),
            x_dtype=np.float64,
            mat_dtype=np.complex128,
            out_dtype=np.complex128,
            transform_kind="gpu",
            cl_device=tiny_gpu,
        )
        is None
    )

    # Small max_wg=64 GPU still generates a buildable fused __local kernel
    small_wg_gpu = _mock_gpu(local_mem_size=65536, max_wg=64)
    sched = fused_tensor_contract_schedule(
        3,
        (9, 9, 9),
        (13, 13, 7),
        x_dtype=np.float64,
        mat_dtype=np.complex128,
        out_dtype=np.complex128,
        transform_kind="gpu",
        cl_device=small_wg_gpu,
    )
    assert sched is not None
    assert sched.buildable == (True, "")
    code = emit_code(sched)
    assert code.count("__kernel") == 1 and "__local" in code


@pytest.mark.parametrize("accumulate", [False, True])
def test_tensor_contract_nd_sequential_fallback_parity(
    cl_ctx_queue, monkeypatch, accumulate
):
    """Verify sequential contract_axis fallback when fused schedule returns None."""
    _, queue = cl_ctx_queue
    rng = np.random.default_rng(2027)

    # Force fused_tensor_contract_schedule -> None by zeroing the local-mem budget.
    monkeypatch.setattr(
        tensor_ops, "_local_mem_budget_bytes", lambda *_args, **_kwargs: 0
    )
    assert (
        fused_tensor_contract_schedule(
            3,
            (9, 9, 9),
            (13, 13, 7),
            x_dtype=np.float64,
            mat_dtype=np.complex128,
            out_dtype=np.complex128,
            accumulate=accumulate,
            transform_kind="gpu",
            cl_device=queue.device,
        )
        is None
    )

    sweep_calls = 0
    orig_contract_axis = tensor_ops.contract_axis

    def _counting_contract_axis(*args, **kwargs):
        nonlocal sweep_calls
        sweep_calls += 1
        return orig_contract_axis(*args, **kwargs)

    monkeypatch.setattr(tensor_ops, "contract_axis", _counting_contract_axis)

    # Reverse-order 3D shape: s4_p2pw (9, 9, 9) f64 -> (13, 13, 7) c128
    assert _choose_contract_order((9, 9, 9), (13, 13, 7)) == "rev"
    x_p = rng.standard_normal((3, 9, 9, 9))
    mats_p2pw = [
        rng.standard_normal((m, 9)) + 1j * rng.standard_normal((m, 9))
        for m in (13, 13, 7)
    ]
    ref_pw = np.einsum("pi,qj,rk,bijk->bpqr", *mats_p2pw, x_p)
    init_pw = rng.standard_normal(ref_pw.shape) + 1j * rng.standard_normal(
        ref_pw.shape
    )
    out_pw_dev = cla.to_device(queue, init_pw.copy()) if accumulate else None
    got_pw, evt = tensor_contract_nd(
        queue,
        x_p,
        mats_p2pw,
        out_dev=out_pw_dev,
        accumulate=accumulate,
        transform="gpu",
    )
    evt.wait()
    assert sweep_calls == 3, f"Expected 3 sequential sweeps, got {sweep_calls}"
    exp_pw = init_pw + ref_pw if accumulate else ref_pw
    rel_pw = np.linalg.norm(got_pw.get() - exp_pw) / np.linalg.norm(exp_pw)
    assert rel_pw < 1e-13, f"rev fallback acc={accumulate} rel={rel_pw:.3e}"

    # Forward-order 3D shape: s4_pw2p (13, 13, 7) c128 -> (9, 9, 9) f64
    assert _choose_contract_order((13, 13, 7), (9, 9, 9)) == "fwd"
    sweep_calls = 0
    mats_pw2p = [
        rng.standard_normal((9, m)) + 1j * rng.standard_normal((9, m))
        for m in (13, 13, 7)
    ]
    ref_p = np.einsum("ip,jq,kr,bpqr->bijk", *mats_pw2p, ref_pw).real
    init_p = rng.standard_normal(ref_p.shape)
    out_p_dev = cla.to_device(queue, init_p.copy()) if accumulate else None
    got_p, evt = tensor_contract_nd(
        queue,
        ref_pw,
        mats_pw2p,
        out_dev=out_p_dev,
        out_dtype=np.float64,
        accumulate=accumulate,
        transform="gpu",
    )
    evt.wait()
    assert sweep_calls == 3, f"Expected 3 sequential sweeps, got {sweep_calls}"
    exp_p = init_p + ref_p if accumulate else ref_p
    rel_p = np.linalg.norm(got_p.get() - exp_p) / np.linalg.norm(exp_p)
    assert rel_p < 1e-13, f"fwd fallback acc={accumulate} rel={rel_p:.3e}"


@pytest.mark.parametrize("transform", ["cpu", "gpu"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_tensor_contract_nd_dmk_shapes_parity(cl_ctx_queue, transform, accumulate):
    """Verify < 1e-13 parity for 3D DMK s4_p2pw, s4_pw2p, and s1_p2proxy."""
    _, queue = cl_ctx_queue
    rng = np.random.default_rng(2026)

    # 3D s4_p2pw: (B, 9, 9, 9) f64 -> (B, 13, 13, 7) c128
    x_p = rng.standard_normal((4, 9, 9, 9))
    mats_p2pw = [
        rng.standard_normal((m, 9)) + 1j * rng.standard_normal((m, 9))
        for m in (13, 13, 7)
    ]
    ref_pw = np.einsum("pi,qj,rk,bijk->bpqr", *mats_p2pw, x_p)
    init_pw = rng.standard_normal(ref_pw.shape) + 1j * rng.standard_normal(
        ref_pw.shape
    )
    out_pw_dev = cla.to_device(queue, init_pw.copy()) if accumulate else None
    got_pw, evt = tensor_contract_nd(
        queue,
        x_p,
        mats_p2pw,
        out_dev=out_pw_dev,
        accumulate=accumulate,
        transform=transform,
    )
    evt.wait()
    exp_pw = init_pw + ref_pw if accumulate else ref_pw
    rel_pw = np.linalg.norm(got_pw.get() - exp_pw) / np.linalg.norm(exp_pw)
    assert rel_pw < 1e-13, (
        f"3D s4_p2pw ({transform}, acc={accumulate}) rel={rel_pw:.3e}"
    )

    # 3D s4_pw2p: (B, 13, 13, 7) c128 -> (B, 9, 9, 9) f64 (take_real=True)
    mats_pw2p = [
        rng.standard_normal((9, m)) + 1j * rng.standard_normal((9, m))
        for m in (13, 13, 7)
    ]
    ref_p = np.einsum("pi,qj,rk,bijk->bpqr", *mats_pw2p, ref_pw).real
    init_p = rng.standard_normal(ref_p.shape)
    out_p_dev = cla.to_device(queue, init_p.copy()) if accumulate else None
    got_p, evt = tensor_contract_nd(
        queue,
        ref_pw,
        mats_pw2p,
        out_dev=out_p_dev,
        out_dtype=np.float64,
        accumulate=accumulate,
        transform=transform,
    )
    evt.wait()
    assert got_p.dtype == np.float64
    exp_p = init_p + ref_p if accumulate else ref_p
    rel_p = np.linalg.norm(got_p.get() - exp_p) / np.linalg.norm(exp_p)
    assert rel_p < 1e-13, (
        f"3D s4_pw2p ({transform}, acc={accumulate}) rel={rel_p:.3e}"
    )

    # 3D s1_p2proxy: (B, 8, 8, 8) f64 -> (B, 9, 9, 9) f64
    x_q = rng.standard_normal((4, 8, 8, 8))
    mats_q2p = [rng.standard_normal((9, 8)) for _ in range(3)]
    ref_q2p = np.einsum("pi,qj,rk,bijk->bpqr", *mats_q2p, x_q)
    out_q2p_dev = cla.to_device(queue, init_p.copy()) if accumulate else None
    got_q2p, evt = tensor_contract_nd(
        queue,
        x_q,
        mats_q2p,
        out_dev=out_q2p_dev,
        accumulate=accumulate,
        transform=transform,
    )
    evt.wait()
    exp_q2p = init_p + ref_q2p if accumulate else ref_q2p
    rel_q2p = np.linalg.norm(got_q2p.get() - exp_q2p) / np.linalg.norm(exp_q2p)
    assert rel_q2p < 1e-13, f"3D s1_p2proxy rel={rel_q2p:.3e}"


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("transform", ["cpu", "gpu"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_box_dmk_sog_self_and_nbr_optimized_parity(
    cl_ctx_queue, dim, transform, accumulate
):
    """Verify fused SOG self (CPU scratch + GPU __local) and vectorized SOG nbr."""
    _, queue = cl_ctx_queue
    rng = np.random.default_rng(707 + dim)
    q = 8 if dim == 2 else 6
    grid_shape = (3, 3) if dim == 2 else (2, 2, 2)
    coords = list(itertools.product(*[range(s) for s in grid_shape]))
    c2i = {c: i for i, c in enumerate(coords)}
    n_leaves = len(coords)
    n_m = 5

    f_leaf = rng.standard_normal((n_leaves, *([q] * dim)))
    a0 = rng.standard_normal((n_m, q, q))
    am = rng.standard_normal((n_m, q, q))
    ap = rng.standard_normal((n_m, q, q))
    cw = rng.uniform(0.2, 1.5, size=(n_m,))
    init = rng.standard_normal(f_leaf.shape)

    # 1. Self-only SOG exact reference
    ref_self = init.copy() if accumulate else np.zeros_like(f_leaf)
    for m in range(n_m):
        if dim == 2:
            ref_self += cw[m] * np.einsum("ai,bj,nij->nab", a0[m], a0[m], f_leaf)
        else:
            ref_self += cw[m] * np.einsum(
                "ai,bj,ck,nijk->nabc", a0[m], a0[m], a0[m], f_leaf
            )
    out_self_dev = cla.to_device(queue, init.copy()) if accumulate else None
    got_self, evt = box_dmk_sog_self(
        queue,
        f_leaf,
        a0,
        cw,
        out_leaf_dev=out_self_dev,
        accumulate=accumulate,
        transform=transform,
    )
    evt.wait()
    rel_self = np.linalg.norm(got_self.get() - ref_self) / np.linalg.norm(ref_self)
    assert rel_self < 1e-13, (
        f"sog_self {dim}D {transform} acc={accumulate} rel={rel_self:.3e}"
    )

    # 2. Directional neighbor SOG exact reference (with int64 neighbor indices)
    nbr_m, has_m, nbr_p, has_p = [], [], [], []
    for ax in range(dim):
        nm = np.zeros(n_leaves, dtype=np.int64)
        hm = np.zeros(n_leaves, dtype=np.int32)
        np_ = np.zeros(n_leaves, dtype=np.int64)
        hp = np.zeros(n_leaves, dtype=np.int32)
        for i, c in enumerate(coords):
            cm = tuple(c[k] - (1 if k == ax else 0) for k in range(dim))
            cp = tuple(c[k] + (1 if k == ax else 0) for k in range(dim))
            if cm in c2i:
                nm[i] = c2i[cm]
                hm[i] = 1
            if cp in c2i:
                np_[i] = c2i[cp]
                hp[i] = 1
        nbr_m.append(nm)
        has_m.append(hm)
        nbr_p.append(np_)
        has_p.append(hp)

    mats_by_off = {-1: ap, 0: a0, 1: am}
    ref_nbr = init.copy() if accumulate else np.zeros_like(f_leaf)
    for bt, ct in enumerate(coords):
        for off in itertools.product((-1, 0, 1), repeat=dim):
            cs = tuple(ct[k] - off[k] for k in range(dim))
            if cs not in c2i:
                continue
            bs = c2i[cs]
            for m in range(n_m):
                tmp = f_leaf[bs]
                for ax in range(dim):
                    tmp = np.moveaxis(
                        np.tensordot(mats_by_off[off[ax]][m], tmp, axes=([1], [ax])),
                        0,
                        ax,
                    )
                ref_nbr[bt] += cw[m] * tmp

    out_nbr_dev = cla.to_device(queue, init.copy()) if accumulate else None
    got_nbr, evt = box_dmk_directional_sog(
        queue,
        f_leaf,
        a0,
        am,
        ap,
        cw,
        nbr_m,
        nbr_p,
        has_minus_dev=has_m,
        has_plus_dev=has_p,
        out_leaf_dev=out_nbr_dev,
        accumulate=accumulate,
        transform=transform,
    )
    evt.wait()
    rel_nbr = np.linalg.norm(got_nbr.get() - ref_nbr) / np.linalg.norm(ref_nbr)
    assert rel_nbr < 1e-13, (
        f"sog_nbr {dim}D {transform} acc={accumulate} rel={rel_nbr:.3e}"
    )


def test_native_int64_index_polymorphism_without_casts(cl_ctx_queue):
    """Verify loopty 0.10 native int64 index support in tensor_ops and dmk.ops."""
    _, queue = cl_ctx_queue
    rng = np.random.default_rng(11)

    src = rng.standard_normal((8, 4))
    idx64 = cla.to_device(queue, np.array([5, 1, 7, 2], dtype=np.int64))
    gathered, evt = gather_boxes(queue, src, idx64, transform="cpu")
    evt.wait()
    assert np.array_equal(gathered.get(), src[idx64.get()])

    dst = cla.zeros(queue, (8, 4), dtype=np.float64)
    _, evt = scatter_boxes(
        queue, gathered, idx64, dst, accumulate=False, transform="cpu"
    )
    evt.wait()
    assert np.array_equal(dst.get()[idx64.get()], src[idx64.get()])

    vals = rng.standard_normal((2, 12))
    gidx64 = cla.to_device(queue, rng.permutation(12).reshape(3, 4).astype(np.int64))
    lp_dev, evt = gather_leaf_particles(queue, vals, gidx64, transform="cpu")
    evt.wait()
    out_pts = cla.zeros(queue, (2, 12), dtype=np.float64)
    _, evt = scatter_add_leaf_particles(
        queue, lp_dev, gidx64, out_pts, accumulate=False
    )
    evt.wait()
    assert np.allclose(out_pts.get(), vals, atol=1e-14)

    # CSR PW translate and CSR SOG with int64 offsets & indices
    src_pw = rng.standard_normal((2, 1, 3, 3)) + 1j * rng.standard_normal(
        (2, 1, 3, 3)
    )
    sym = rng.standard_normal((1, 1, 3, 3))
    sh = [
        rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        for _ in range(2)
    ]
    starts64 = cla.to_device(queue, np.array([0, 2, 3], dtype=np.int64))
    sbox64 = cla.to_device(queue, np.array([0, 1, 1], dtype=np.int64))
    sids64 = [
        cla.to_device(queue, np.array([1, 2, 0], dtype=np.int64)),
        cla.to_device(queue, np.array([0, 1, 2], dtype=np.int64)),
    ]
    out_pw, evt = pw_colleague_translate(
        queue, src_pw, sym, sh, starts64, sbox64, sids64, transform="cpu"
    )
    evt.wait()
    assert out_pw.shape == (2, 1, 3, 3) and np.all(np.isfinite(out_pw.get()))

    f_leaf = rng.standard_normal((2, 3, 3))
    mats = rng.standard_normal((2, 3, 3, 3))
    lw = rng.standard_normal((2, 1))
    plev64 = cla.to_device(queue, np.array([0, 0, 0], dtype=np.int64))
    pmids64 = cla.to_device(queue, np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int64))
    out_sog, evt = box_dmk_csr_sog(
        queue, f_leaf, mats, lw, starts64, sbox64, plev64, pmids64, transform="cpu"
    )
    evt.wait()
    assert out_sog.shape == (2, 3, 3) and np.all(np.isfinite(out_sog.get()))


def test_box_dmk_directional_sog_absent_neighbor_masks_nan_from_box0(cl_ctx_queue):
    """Verify absent neighbors mapped to safe index 0 do not propagate NaN/Inf."""
    _, queue = cl_ctx_queue
    rng = np.random.default_rng(707)
    gshape = (3, 3, 3)
    q = 2
    n_m = 2
    n_leaves = int(np.prod(gshape))
    f_clean = rng.standard_normal((n_leaves, q, q, q))
    f_poison = f_clean.copy()
    f_poison[0, 0, 0, 0] = np.nan
    f_poison[0, 1, 1, 1] = np.inf

    a0 = rng.standard_normal((n_m, q, q))
    am = rng.standard_normal((n_m, q, q))
    ap = rng.standard_normal((n_m, q, q))
    cw = rng.uniform(0.2, 1.0, size=(n_m,))
    coords = list(itertools.product(*[range(s) for s in gshape]))
    c2i = {c: i for i, c in enumerate(coords)}
    nm: list[np.ndarray] = []
    np_: list[np.ndarray] = []
    for ax in range(3):
        a_m = np.full(n_leaves, -1, dtype=np.int32)
        a_p = np.full(n_leaves, -1, dtype=np.int32)
        for i, c in enumerate(coords):
            cm = tuple(c[k] - (1 if k == ax else 0) for k in range(3))
            cp = tuple(c[k] + (1 if k == ax else 0) for k in range(3))
            if cm in c2i:
                a_m[i] = c2i[cm]
            if cp in c2i:
                a_p[i] = c2i[cp]
        nm.append(a_m)
        np_.append(a_p)

    # Corner box (2, 2, 2) = index 26 is at Chebyshev distance 2 from box 0
    # and has absent + neighbors on all 3 axes (safe_idx == 0, has_plus == 0).
    far_box = n_leaves - 1
    assert all(np_[ax][far_box] == -1 for ax in range(3))

    for transform in ("cpu", "gpu"):
        ref, e_ref = box_dmk_directional_sog(
            queue, f_clean, a0, am, ap, cw, nm, np_, transform=transform
        )
        got, e_got = box_dmk_directional_sog(
            queue, f_poison, a0, am, ap, cw, nm, np_, transform=transform
        )
        e_ref.wait()
        e_got.wait()
        ref_far = ref.get()[far_box]
        got_far = got.get()[far_box]
        assert np.all(np.isfinite(got_far)), (
            f"{transform}: NaN/Inf leaked from box 0 into box {far_box}"
        )
        rel = np.linalg.norm(got_far - ref_far) / np.linalg.norm(ref_far)
        assert rel < 1e-13, f"{transform}: far box rel={rel:.3e}"


def test_loopty_09_glue_deleted():
    """Verify deleted legacy glue stays gone in tensor_ops.py and dmk/ops.py."""
    for mod in (tensor_ops, dmk_ops):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "# noqa: F821" not in src, f"F821 suppression in {mod.__file__}"
        assert "UP037" not in src, f"UP037 suppression in {mod.__file__}"
        assert "_COMPILED_LOCKS" not in src, f"_COMPILED_LOCKS in {mod.__file__}"
        assert "DMKExecutorCache" not in src, f"DMKExecutorCache in {mod.__file__}"
        assert "_as_i32_indices" not in src, f"_as_i32_indices in {mod.__file__}"
        assert "threading.Lock" not in src, f"threading.Lock in {mod.__file__}"
