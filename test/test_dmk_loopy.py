# SPDX-License-Identifier: MIT
"""Unit, Loopty verification, and end-to-end tests for the DMK engine."""

from __future__ import annotations

import gc
import warnings
from pathlib import Path

import numpy as np
import pytest

import loopy as lp
import pyopencl as cl
import pyopencl.array as cla
from lanky.ledger import Status
from loopty import IslOracle, decided_facts
from loopty.backends.compiled import SlowCall

import volumential.dmk as dmk_pkg
from volumential.dmk import (
    LaplaceDMKKernel,
    StokesDMKKernel,
    ops as dmk_ops,
    select_dmk_parameters,
)
from volumential.dmk.ops import (
    contract_axis,
    gather_boxes,
    gather_leaf_particles,
    pw_colleague_translate,
    pw_directional_colleague_translate,
    scatter_add_leaf_particles,
    scatter_boxes,
    tensor_contract_nd,
)
from volumential.dmk.solver import DMKBoxTreeSolver
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info


@pytest.fixture
def cl_ctx_queue(fp64_queue):
    """Shared FP64 OpenCL context and command queue for DMK tests."""
    return fp64_queue.context, fp64_queue


def _assert_all_obligations_decided(kern, schedules) -> None:
    """Assert 0 REFUTED facts and every term/schedule obligation is decided."""
    oracle = IslOracle()
    term_facts = decided_facts(kern.term)
    assert term_facts, f"expected non-empty facts for {kern.term.name}"
    for fact in term_facts:
        assert fact.status is not Status.REFUTED, fact
        if fact.status is Status.DECIDED:
            continue
        assert fact.status is Status.ASSUMED, fact
        verdict = oracle.decide(fact.term)
        assert verdict.ok, f"{kern.term.name} {fact.kind}: {fact.statement} -> {verdict}"

    for sched in schedules:
        assert sched.buildable == (True, ""), (sched, sched.buildable)
        sched_facts = sched.facts()
        assert sched_facts, f"expected non-empty schedule facts for {sched}"
        for fact in sched_facts:
            assert fact.status is not Status.REFUTED, fact
            if fact.kind == "assumption":
                assert fact.status is Status.ASSUMED, fact
            else:
                assert fact.status is Status.DECIDED, fact


def test_no_raw_loopy_in_dmk_package() -> None:
    """Verify zero raw loopy imports or manual WeakKeyDictionary caches in volumential/dmk/."""
    dmk_root = Path(dmk_pkg.__file__).resolve().parent
    py_files = sorted(dmk_root.glob("*.py"))
    assert py_files
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        assert "import loopy" not in src, f"raw import loopy found in {path}"
        assert "loopy.make_kernel" not in src, f"raw loopy.make_kernel found in {path}"
        assert "_bind_kernel_dtypes" not in src, f"legacy _bind_kernel_dtypes found in {path}"
        assert "WeakKeyDictionary" not in src, f"manual WeakKeyDictionary found in {path}"


def test_dmk_ops_loopty_obligations_and_schedules() -> None:
    """All top-level volumential.dmk.ops @kernels and CPU/GPU schedules discharge with 0 REFUTED."""
    _assert_all_obligations_decided(
        dmk_ops.split_optional_index_kernel,
        [
            dmk_ops.split_optional_index_schedule("cpu"),
            dmk_ops.split_optional_index_schedule("gpu", 16),
        ],
    )
    for accum in (False, True):
        _assert_all_obligations_decided(
            dmk_ops.pw_colleague_translate_2d_kernel.specialize(accumulate=accum),
            [
                dmk_ops.pw_colleague_translate_schedule(2, "cpu").specialize(
                    accumulate=accum
                ),
                dmk_ops.pw_colleague_translate_schedule(2, "gpu", 16).specialize(
                    accumulate=accum
                ),
            ],
        )
        _assert_all_obligations_decided(
            dmk_ops.pw_colleague_translate_3d_kernel.specialize(accumulate=accum),
            [
                dmk_ops.pw_colleague_translate_schedule(3, "cpu").specialize(
                    accumulate=accum
                ),
                dmk_ops.pw_colleague_translate_schedule(3, "gpu", 16).specialize(
                    accumulate=accum
                ),
            ],
        )
        _assert_all_obligations_decided(
            dmk_ops.pw_axis_shift_symbol_kernel.specialize(accumulate=accum),
            [
                dmk_ops.pw_axis_shift_symbol_schedule("cpu").specialize(
                    accumulate=accum
                ),
                dmk_ops.pw_axis_shift_symbol_schedule("gpu", 16).specialize(
                    accumulate=accum
                ),
            ],
        )
        _assert_all_obligations_decided(
            dmk_ops.box_dmk_sog_reduce_kernel.specialize(accumulate=accum),
            [
                dmk_ops.box_dmk_sog_reduce_schedule("cpu").specialize(
                    accumulate=accum
                ),
                dmk_ops.box_dmk_sog_reduce_schedule("gpu", 16).specialize(
                    accumulate=accum
                ),
            ],
        )
        _assert_all_obligations_decided(
            dmk_ops.box_dmk_csr_sog_reduce_kernel.specialize(accumulate=accum),
            [
                dmk_ops.box_dmk_csr_sog_reduce_schedule("cpu").specialize(
                    accumulate=accum
                ),
                dmk_ops.box_dmk_csr_sog_reduce_schedule("gpu", 16).specialize(
                    accumulate=accum
                ),
            ],
        )

    _assert_all_obligations_decided(
        dmk_ops.pw_axis_shift_kernel,
        [
            dmk_ops.pw_axis_shift_schedule("cpu"),
            dmk_ops.pw_axis_shift_schedule("gpu", 16),
        ],
    )
    _assert_all_obligations_decided(
        dmk_ops.box_dmk_sog_sweep_first_kernel,
        [
            dmk_ops.box_dmk_sog_sweep_schedule("cpu", is_first=True),
            dmk_ops.box_dmk_sog_sweep_schedule("gpu", 16, is_first=True),
        ],
    )
    _assert_all_obligations_decided(
        dmk_ops.box_dmk_sog_sweep_mid_kernel,
        [
            dmk_ops.box_dmk_sog_sweep_schedule("cpu", is_first=False),
            dmk_ops.box_dmk_sog_sweep_schedule("gpu", 16, is_first=False),
        ],
    )
    _assert_all_obligations_decided(
        dmk_ops.box_dmk_csr_sog_axis_first_kernel,
        [
            dmk_ops.box_dmk_csr_sog_axis_schedule("cpu", is_first=True),
            dmk_ops.box_dmk_csr_sog_axis_schedule("gpu", 16, is_first=True),
        ],
    )
    _assert_all_obligations_decided(
        dmk_ops.box_dmk_csr_sog_axis_mid_kernel,
        [
            dmk_ops.box_dmk_csr_sog_axis_schedule("cpu", is_first=False),
            dmk_ops.box_dmk_csr_sog_axis_schedule("gpu", 16, is_first=False),
        ],
    )
    _assert_all_obligations_decided(
        dmk_ops.box_dmk_laplacian_2d_self_kernel,
        [
            dmk_ops.box_dmk_laplacian_schedule(2, "cpu", add_self=True),
            dmk_ops.box_dmk_laplacian_schedule(2, "gpu", 16, add_self=True),
        ],
    )
    _assert_all_obligations_decided(
        dmk_ops.box_dmk_laplacian_2d_step_kernel,
        [
            dmk_ops.box_dmk_laplacian_schedule(2, "cpu", add_self=False),
            dmk_ops.box_dmk_laplacian_schedule(2, "gpu", 16, add_self=False),
        ],
    )
    _assert_all_obligations_decided(
        dmk_ops.box_dmk_laplacian_3d_self_kernel,
        [
            dmk_ops.box_dmk_laplacian_schedule(3, "cpu", add_self=True),
            dmk_ops.box_dmk_laplacian_schedule(3, "gpu", 16, add_self=True),
        ],
    )
    _assert_all_obligations_decided(
        dmk_ops.box_dmk_laplacian_3d_step_kernel,
        [
            dmk_ops.box_dmk_laplacian_schedule(3, "cpu", add_self=False),
            dmk_ops.box_dmk_laplacian_schedule(3, "gpu", 16, add_self=False),
        ],
    )
    _assert_all_obligations_decided(
        dmk_ops.box_dmk_scaled_add_kernel,
        [
            dmk_ops.box_dmk_scaled_add_schedule("cpu"),
            dmk_ops.box_dmk_scaled_add_schedule("gpu", 16),
        ],
    )


def _direct_eval_all(kernel, points_host: np.ndarray, charges_host: np.ndarray) -> np.ndarray:
    """Exact O(N^2) direct evaluation excluding self (i == j) for testing."""
    n_pts = points_host.shape[0]
    pts = points_host.T  # (dim, n_pts)
    q = charges_host.reshape(kernel.n_in, n_pts)
    out_dtype = np.complex128 if getattr(kernel, "is_complex", False) else np.float64
    out = np.zeros((kernel.n_out, n_pts), dtype=out_dtype)
    block = 256
    for i0 in range(0, n_pts, block):
        i1 = min(n_pts, i0 + block)
        blk = i1 - i0
        r_vec = pts[:, i0:i1, None] - pts[:, None, :]  # (dim, blk, n_pts)
        local_idx = np.arange(blk)
        global_idx = np.arange(i0, i1)
        r_vec[0, local_idx, global_idx] = 1.0  # avoid 0/0 on diagonal
        if hasattr(kernel, "eval_free_space"):
            k_raw = kernel.eval_free_space(r_vec.reshape(pts.shape[0], -1))
            if k_raw.ndim == 1:
                k_blk = k_raw.reshape(1, 1, blk, n_pts)
            else:
                k_blk = k_raw.reshape(kernel.n_out, kernel.n_in, blk, n_pts)
        else:
            k_blk = kernel.eval_direct(r_vec)
            if k_blk.ndim == 2:
                k_blk = k_blk[None, None, :, :]
        k_blk = k_blk.copy()
        k_blk[:, :, local_idx, global_idx] = 0.0
        out[:, i0:i1] = np.einsum("oijm,im->oj", k_blk, q)
    return out.reshape(n_pts) if charges_host.ndim == 1 and kernel.n_out == 1 else out


# ---------------------------------------------------------------------------
# 1. Unit tests for volumential/dmk/ops.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "transform"),
    [(2, "cpu"), (3, "cpu"), (3, "gpu")],
)
def test_tensor_contract_nd_real_and_complex(cl_ctx_queue, transform, dim):
    """Verify 2D & 3D separable tensor contractions on CPU and GPU transforms."""
    _, queue = cl_ctx_queue
    rng = np.random.default_rng(123 + dim)

    in_axes = (5, 7) if dim == 2 else (4, 6, 5)
    out_axes = (8, 6) if dim == 2 else (7, 5, 8)
    n_boxes, n_ch = 5, 3

    x_real = rng.standard_normal((n_boxes, n_ch, *in_axes))
    mats_real = [rng.standard_normal((no, ni)) for no, ni in zip(out_axes, in_axes, strict=True)]
    mats_cplx = [
        rng.standard_normal((no, ni)) + 1j * rng.standard_normal((no, ni))
        for no, ni in zip(out_axes, in_axes, strict=True)
    ]

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=lp.LoopyWarning)
        warnings.filterwarnings("error", category=SlowCall)
        # Real -> real (e.g. P2Proxy / Proxy2Parent / Parent2Child)
        out_r, evt = tensor_contract_nd(
            queue, x_real, mats_real, transform=transform
        )
        evt.wait()
        if dim == 2:
            ref_r = np.einsum("ip,jq,bcpq->bcij", *mats_real, x_real)
        else:
            ref_r = np.einsum("ip,jq,kr,bcpqr->bcijk", *mats_real, x_real)
        assert np.max(np.abs(out_r.get() - ref_r)) < 1e-13

        # Real -> complex (Proxy2PW)
        out_c, evt = tensor_contract_nd(
            queue, x_real, mats_cplx, transform=transform
        )
        evt.wait()
        if dim == 2:
            ref_c = np.einsum("ip,jq,bcpq->bcij", *mats_cplx, x_real)
        else:
            ref_c = np.einsum("ip,jq,kr,bcpqr->bcijk", *mats_cplx, x_real)
        assert np.max(np.abs(out_c.get() - ref_c)) < 1e-13

        # Complex -> real direct extraction (PW2Proxy for real kernels)
        mats_back = [m.conj().T for m in mats_cplx]
        out_back_real, evt = tensor_contract_nd(
            queue,
            out_c,
            mats_back,
            out_dtype=np.float64,
            transform=transform,
        )
        evt.wait()
        if dim == 2:
            ref_back = np.einsum("ip,jq,bcpq->bcij", *mats_back, ref_c).real
        else:
            ref_back = np.einsum("ip,jq,kr,bcpqr->bcijk", *mats_back, ref_c).real
        assert out_back_real.dtype == np.float64
        rel_back = np.max(np.abs(out_back_real.get() - ref_back)) / np.max(np.abs(ref_back))
        assert rel_back < 1e-13


@pytest.mark.parametrize("transform", ["cpu", "gpu"])
def test_contract_axis_offset_views_and_accumulate(cl_ctx_queue, transform):
    """Verify offset=lp.auto views, accumulate=True, and shape-agnostic caching."""
    _, queue = cl_ctx_queue
    rng = np.random.default_rng(77)

    x_full = cla.to_device(queue, rng.standard_normal((10, 5, 7)))
    m_full = cla.to_device(queue, rng.standard_normal((12, 5)))
    out_init = rng.standard_normal((9, 6, 7))
    out_full = cla.to_device(queue, out_init.copy())

    # Non-zero offset slices
    x_view = x_full[3:7]  # (4, 5, 7), offset > 0
    m_view = m_full[2:8]  # (6, 5), offset > 0
    out_view = out_full[2:6]  # (4, 6, 7), offset > 0
    assert x_view.offset > 0 and m_view.offset > 0 and out_view.offset > 0

    _, evt = contract_axis(
        queue,
        x_view,
        m_view,
        4,
        5,
        6,
        7,
        out_dev=out_view,
        accumulate=True,
        transform=transform,
    )
    evt.wait()
    ref = out_init[2:6] + np.einsum("op,bpr->bor", m_full.get()[2:8], x_full.get()[3:7])
    assert np.max(np.abs(out_view.get() - ref)) < 1e-13
    # Ensure surrounding entries outside the view were untouched
    assert np.array_equal(out_full.get()[:2], out_init[:2])
    assert np.array_equal(out_full.get()[6:], out_init[6:])

    # Shape-agnostic: call with completely different (outer, n_in, n_out, inner)
    x2 = cla.to_device(queue, rng.standard_normal((3, 9, 2)))
    m2 = cla.to_device(queue, rng.standard_normal((4, 9)))
    out2 = cla.zeros(queue, (3, 4, 2), dtype=np.float64)
    _, evt2 = contract_axis(
        queue, x2, m2, 3, 9, 4, 2, out_dev=out2, accumulate=True, transform=transform
    )
    evt2.wait()
    assert np.max(np.abs(out2.get() - np.einsum("op,bpr->bor", m2.get(), x2.get()))) < 1e-13


@pytest.mark.parametrize(
    ("transform", "dim", "channels", "dtype_pair"),
    [
        ("cpu", 2, (1, 1), (np.complex128, np.float64)),
        ("gpu", 2, (3, 3), (np.complex64, np.complex64)),
        ("cpu", 3, (1, 1), (np.complex64, np.complex64)),
        ("cpu", 3, (3, 3), (np.complex128, np.float64)),
        ("gpu", 3, (1, 1), (np.complex128, np.float64)),
        ("gpu", 3, (3, 3), (np.complex64, np.complex64)),
    ],
)
def test_pw_colleague_translate(cl_ctx_queue, transform, dim, channels, dtype_pair):
    """Verify 2D & 3D pw_colleague_translate for scalar and 3x3 matrix symbols."""
    _, queue = cl_ctx_queue
    rng = np.random.default_rng(2026 + dim + channels[0])
    pw_dtype, sym_dtype = dtype_pair
    n_in, n_out = channels
    pw_shape = (6, 8) if dim == 2 else (5, 6, 7)
    n_src, n_tgt = 7, 5

    def _rand_arr(shape, dt):
        if np.issubdtype(dt, np.complexfloating):
            return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dt)
        return rng.standard_normal(shape).astype(dt)

    src_pw = _rand_arr((n_src, n_in, *pw_shape), pw_dtype)
    sym = _rand_arr((n_out, n_in, *pw_shape), sym_dtype)
    shifts = [_rand_arr((3, s), pw_dtype) for s in pw_shape]
    # Include an empty CSR row (bt=2 has 0 colleagues)
    csr_starts = np.array([0, 3, 5, 5, 8, 10], dtype=np.int32)
    pair_sbox = rng.integers(0, n_src, size=10, dtype=np.int32)
    pair_sids = rng.integers(0, 3, size=(10, dim), dtype=np.int32)

    ref = np.zeros((n_tgt, n_out, *pw_shape), dtype=np.complex128)
    for bt in range(n_tgt):
        for p in range(csr_starts[bt], csr_starts[bt + 1]):
            if dim == 2:
                sh = shifts[0][pair_sids[p, 0]][:, None] * shifts[1][pair_sids[p, 1]][None, :]
                ref[bt] += np.einsum("oiab,iab->oab", sym, src_pw[pair_sbox[p]]) * sh[None]
            else:
                sh = (
                    shifts[0][pair_sids[p, 0]][:, None, None]
                    * shifts[1][pair_sids[p, 1]][None, :, None]
                    * shifts[2][pair_sids[p, 2]][None, None, :]
                )
                ref[bt] += np.einsum("oiabc,iabc->oabc", sym, src_pw[pair_sbox[p]]) * sh[None]

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=lp.LoopyWarning)
        warnings.filterwarnings("error", category=SlowCall)
        # Also test non-zero offset view on src_pw
        src_padded = np.concatenate([np.zeros_like(src_pw[:2]), src_pw], axis=0)
        src_dev_view = cla.to_device(queue, src_padded)[2:]
        assert src_dev_view.offset > 0

        out_dev, evt = pw_colleague_translate(
            queue,
            src_dev_view,
            sym,
            shifts,
            csr_starts,
            pair_sbox,
            pair_sids,
            transform=transform,
        )
        evt.wait()
        tol = 1e-13 if pw_dtype == np.complex128 else 2e-5
        assert np.max(np.abs(out_dev.get() - ref)) < tol


def test_weakref_executor_sharing_and_cleanup(cl_ctx_queue):
    """Verify weakref per-context sharing via ``Schedule.launch`` without strong leaks."""
    from loopty.backends.compiled import _CONTEXT_CACHE

    from volumential._runtime.tensor_ops import contract_axis_schedule

    ctx, queue = cl_ctx_queue

    def _extract_cores(handle):
        if hasattr(handle, "_core"):
            return (handle._core,)
        return tuple(v._core for v in handle._cache.values())

    # 1. Loopty 0.9 Schedule.launch caches weakly per context and reuses compiled core
    x = cla.zeros(queue, (2, 3, 4), dtype=np.float64)
    m = cla.zeros(queue, (5, 3), dtype=np.float64)
    _, e1 = contract_axis(queue, x, m, 2, 3, 5, 4, transform="cpu")
    e1.wait()

    sched_ca = contract_axis_schedule("cpu", 1, 1)
    assert ctx in _CONTEXT_CACHE
    assert ctx in sched_ca._launch_cache
    ca_handles_1 = dict(sched_ca._launch_cache[ctx])
    assert () in ca_handles_1
    ca_cores_1 = {k: _extract_cores(h) for k, h in ca_handles_1.items()}
    assert all(len(cs) > 0 for cs in ca_cores_1.values())

    _, e2 = contract_axis(queue, x, m, 2, 3, 5, 4, transform="cpu")
    e2.wait()
    assert set(sched_ca._launch_cache[ctx]) == set(ca_handles_1)
    for k, handle in ca_handles_1.items():
        cur_handle = sched_ca._launch_cache[ctx][k]
        assert cur_handle is handle
        cur_cores = _extract_cores(cur_handle)
        assert len(cur_cores) == len(ca_cores_1[k])
        assert all(c2 is c1 for c1, c2 in zip(ca_cores_1[k], cur_cores, strict=True))

    # 2. DMK ops Loopty kernels also share compiled cores weakly via _CONTEXT_CACHE
    n_pw = 4
    src_pw = cla.zeros(queue, (1, 1, n_pw, n_pw), dtype=np.complex128)
    sym_pw = cla.zeros(queue, (1, 1, n_pw, n_pw), dtype=np.float64)
    shift_1d = cla.to_device(queue, np.ones((3, n_pw), dtype=np.complex128))
    starts = cla.to_device(queue, np.array([0, 1], dtype=np.int32))
    src_boxes = cla.to_device(queue, np.array([0], dtype=np.int32))
    shift_ids = cla.to_device(queue, np.array([[1, 1]], dtype=np.int32))
    _, pe1 = pw_colleague_translate(
        queue,
        src_pw,
        sym_pw,
        [shift_1d, shift_1d],
        starts,
        src_boxes,
        shift_ids,
        transform="cpu",
    )
    pe1.wait()

    sched_pw = dmk_ops.pw_colleague_translate_schedule(2, "cpu", 1, 1)
    assert ctx in sched_pw._launch_cache
    assert ctx in _CONTEXT_CACHE
    pw_handles_1 = dict(sched_pw._launch_cache[ctx])
    assert () in pw_handles_1
    pw_cores_1 = {k: _extract_cores(h) for k, h in pw_handles_1.items()}
    assert any(len(cs) > 0 for cs in pw_cores_1.values())

    _, pe2 = pw_colleague_translate(
        queue,
        src_pw,
        sym_pw,
        [shift_1d, shift_1d],
        starts,
        src_boxes,
        shift_ids,
        transform="cpu",
    )
    pe2.wait()
    assert set(sched_pw._launch_cache[ctx]) == set(pw_handles_1)
    for k, handle in pw_handles_1.items():
        cur_handle = sched_pw._launch_cache[ctx][k]
        assert cur_handle is handle
        cur_cores = _extract_cores(cur_handle)
        assert len(cur_cores) == len(pw_cores_1[k])
        assert all(c2 is c1 for c1, c2 in zip(pw_cores_1[k], cur_cores, strict=True))
    gc.collect()


@pytest.mark.parametrize("transform", ["cpu", "gpu"])
def test_gather_scatter_kernels(cl_ctx_queue, transform):
    """Verify device-resident box and leaf particle gather/scatter kernels."""
    _, queue = cl_ctx_queue
    rng = np.random.default_rng(99)

    src = rng.standard_normal((10, 2, 4, 4))
    idx = np.array([7, 1, 9, 3], dtype=np.int32)
    g_dev, evt = gather_boxes(queue, src, idx, transform=transform)
    evt.wait()
    assert np.array_equal(g_dev.get(), src[idx])

    dst = cla.zeros(queue, (10, 2, 4, 4), dtype=np.float64)
    _, evt = scatter_boxes(queue, g_dev, idx, dst, accumulate=True, transform=transform)
    _, evt = scatter_boxes(queue, g_dev, idx, dst, accumulate=True, transform=transform, wait_for=[evt])
    evt.wait()
    expected = np.zeros_like(src)
    expected[idx] = 2.0 * src[idx]
    assert np.max(np.abs(dst.get() - expected)) < 1e-14

    vals = rng.standard_normal((2, 24))
    weights = rng.standard_normal(24)
    gidx = rng.permutation(24).reshape(4, 6).astype(np.int64)
    lp_dev, evt = gather_leaf_particles(
        queue, vals, gidx, weights_dev=weights, transform=transform
    )
    evt.wait()
    assert np.max(np.abs(lp_dev.get() - (vals * weights[None, :])[:, gidx].transpose(1, 0, 2))) < 1e-14

    out_pts = cla.zeros(queue, (2, 24), dtype=np.float64)
    _, evt = scatter_add_leaf_particles(
        queue, lp_dev, gidx, out_pts, accumulate=False, transform=transform
    )
    evt.wait()
    assert np.max(np.abs(out_pts.get() - vals * weights[None, :])) < 1e-14


# ---------------------------------------------------------------------------
# 2. End-to-end DMKBoxTreeSolver tests (2D uniform, 2D adaptive, 3D scalar & Stokes)
# ---------------------------------------------------------------------------


def test_dmk_solver_2d_uniform_laplace_cpu_and_gpu(cl_ctx_queue):
    """End-to-end 2D uniform boxtree Laplace DMK vs direct (< 1e-8) and CPU/GPU parity."""
    ctx, queue = cl_ctx_queue
    q_order = 4
    nlevels = 4  # 8x8 = 64 leaves, 1024 points
    mesh = MeshGen2D(q_order, nlevels, a=-1.0, b=1.0, queue=queue)
    _, q_weights_dev, tree, trav = build_geometry_info(
        ctx, queue, 2, q_order, mesh, a=-1.0, b=1.0
    )
    pts = mesh.get_q_points()
    w = q_weights_dev.get()
    # Smooth compactly-supported Gaussian source density
    rho = np.exp(-12.0 * ((pts[:, 0] - 0.15) ** 2 + (pts[:, 1] + 0.2) ** 2)) - 0.6 * np.exp(
        -18.0 * ((pts[:, 0] + 0.35) ** 2 + (pts[:, 1] - 0.25) ** 2)
    )
    charges = rho * w

    kernel = LaplaceDMKKernel(2)
    max_lev = int(np.max(tree.box_levels.get(queue)))
    plan = select_dmk_parameters(2, kernel, float(tree.root_extent), max_lev, eps=1e-9)

    solver = DMKBoxTreeSolver(queue, tree, kernel, plan, trav=trav, transform="cpu")
    pot_cpu = solver.evaluate(charges, transform="cpu")
    pot_gpu = solver.evaluate(charges, transform="gpu")
    pot_ref = _direct_eval_all(kernel, pts, charges)

    rel_err = np.linalg.norm(pot_cpu - pot_ref) / np.linalg.norm(pot_ref)
    cpu_gpu_diff = np.max(np.abs(pot_cpu - pot_gpu))
    assert rel_err < 1e-8, f"2D uniform Laplace rel_err={rel_err:.3e}"
    assert cpu_gpu_diff < 1e-13, f"2D CPU/GPU parity diff={cpu_gpu_diff:.3e}"

    # Verify q_weights device multiplication matches pre-multiplied charges
    pot_w = solver.evaluate(rho, q_weights=w, transform="cpu")
    assert np.max(np.abs(pot_w - pot_cpu)) < 1e-14


def test_dmk_solver_2d_adaptive_graded_laplace(cl_ctx_queue):
    """End-to-end 2D 2:1 graded adaptive boxtree Laplace DMK vs direct (< 1e-8)."""
    ctx, queue = cl_ctx_queue
    q_order = 4
    mesh = MeshGen2D(q_order, 3, a=-1.0, b=1.0, queue=queue)

    # Locally refine around (0.2, -0.15) twice -> 2:1 graded adaptive tree with 3 leaf levels!
    for _ in range(2):
        centers = mesh.get_cell_centers()
        dist = np.linalg.norm(centers - np.array([[0.2, -0.15]]), axis=1)
        mesh.update_mesh(-dist, top_fraction_of_cells=0.2, bottom_fraction_of_cells=0.0)

    leaf_levels = np.asarray(mesh.boxtree._tree.box_levels[mesh.boxtree._tree.leaf_boxes])
    assert len(np.unique(leaf_levels)) >= 3, "expected multi-level 2:1 graded adaptive tree"

    _, q_weights_dev, tree, trav = build_geometry_info(
        ctx, queue, 2, q_order, mesh, a=-1.0, b=1.0
    )
    pts = mesh.get_q_points()
    charges = (
        np.exp(-25.0 * ((pts[:, 0] - 0.2) ** 2 + (pts[:, 1] + 0.15) ** 2))
        + 0.4 * np.cos(2.5 * pts[:, 0]) * np.sin(2.0 * pts[:, 1])
    ) * q_weights_dev.get()

    kernel = LaplaceDMKKernel(2)
    max_lev = int(np.max(tree.box_levels.get(queue)))
    plan = select_dmk_parameters(2, kernel, float(tree.root_extent), max_lev, eps=1e-9)

    solver = DMKBoxTreeSolver(queue, tree, kernel, plan, trav=trav)
    pot_cpu = solver.evaluate(charges, transform="cpu")
    pot_gpu = solver.evaluate(charges, transform="gpu")
    pot_ref = _direct_eval_all(kernel, pts, charges)

    rel_err = np.linalg.norm(pot_cpu - pot_ref) / np.linalg.norm(pot_ref)
    assert rel_err < 1e-8, f"2D adaptive Laplace rel_err={rel_err:.3e}"
    assert np.max(np.abs(pot_cpu - pot_gpu)) < 1e-13


def test_dmk_solver_3d_uniform_laplace_and_stokes(cl_ctx_queue):
    """End-to-end 3D scalar Laplace AND 3x3 vector Stokeslet DMK vs direct (< 1e-7)."""
    ctx, queue = cl_ctx_queue
    q_order = 2
    nlevels = 3  # 4x4x4 = 64 leaves, 512 points
    mesh = MeshGen3D(q_order, nlevels, a=-1.0, b=1.0, queue=queue)
    _, q_weights_dev, tree, trav = build_geometry_info(
        ctx, queue, 3, q_order, mesh, a=-1.0, b=1.0
    )
    pts = mesh.get_q_points()
    w = q_weights_dev.get()

    # --- 3D Scalar Laplace ---
    rho = np.exp(-8.0 * np.sum((pts - np.array([[0.1, -0.15, 0.2]])) ** 2, axis=1))
    charges_lap = rho * w
    lap3d = LaplaceDMKKernel(3)
    max_lev = int(np.max(tree.box_levels.get(queue)))
    plan_lap3d = select_dmk_parameters(3, lap3d, float(tree.root_extent), max_lev, eps=1e-8)
    solver_lap = DMKBoxTreeSolver(queue, tree, lap3d, plan_lap3d, trav=trav)
    pot_lap_cpu = solver_lap.evaluate(charges_lap, transform="cpu")
    pot_lap_gpu = solver_lap.evaluate(charges_lap, transform="gpu")
    pot_lap_ref = _direct_eval_all(lap3d, pts, charges_lap)

    rel_err_lap = np.linalg.norm(pot_lap_cpu - pot_lap_ref) / np.linalg.norm(pot_lap_ref)
    assert rel_err_lap < 1e-7, f"3D Laplace rel_err={rel_err_lap:.3e}"
    assert np.max(np.abs(pot_lap_cpu - pot_lap_gpu)) < 1e-13

    # --- 3D Vector Stokeslet (3x3 dyadic) on compact 2x2x2 tree ---
    mesh_s = MeshGen3D(q_order, 2, a=-1.0, b=1.0, queue=queue)
    _, q_w_s_dev, tree_s, trav_s = build_geometry_info(
        ctx, queue, 3, q_order, mesh_s, a=-1.0, b=1.0
    )
    pts_s = mesh_s.get_q_points()
    w_s = q_w_s_dev.get()
    rho_s = np.exp(-8.0 * np.sum((pts_s - np.array([[0.1, -0.15, 0.2]])) ** 2, axis=1))
    forces = np.stack(
        [
            rho_s * np.cos(1.5 * pts_s[:, 0]),
            rho_s * np.sin(1.2 * pts_s[:, 1]),
            rho_s * (0.5 - pts_s[:, 2]),
        ],
        axis=0,
    ) * w_s[None, :]
    stokes3d = StokesDMKKernel(3)
    max_lev_s = int(np.max(tree_s.box_levels.get(queue)))
    plan_stokes = select_dmk_parameters(
        3, stokes3d, float(tree_s.root_extent), max_lev_s, eps=1e-8
    )
    solver_stokes = DMKBoxTreeSolver(
        queue, tree_s, stokes3d, plan_stokes, trav=trav_s
    )
    vel_cpu = solver_stokes.evaluate(forces, transform="cpu")
    vel_gpu = solver_stokes.evaluate(forces, transform="gpu")
    vel_ref = _direct_eval_all(stokes3d, pts_s, forces)

    rel_err_stokes = np.linalg.norm(vel_cpu - vel_ref) / np.linalg.norm(vel_ref)
    assert rel_err_stokes < 1e-7, f"3D Stokeslet rel_err={rel_err_stokes:.3e}"
    assert np.max(np.abs(vel_cpu - vel_gpu)) < 1e-13
    solver_lap.free_workspace()
    solver_stokes.free_workspace()
    gc.collect()


def test_dmk_solver_local_evaluator_hook_and_smooth_only(cl_ctx_queue):
    """Verify include_local=False and custom local_evaluator callback integration."""
    ctx, queue = cl_ctx_queue
    mesh = MeshGen2D(3, 3, a=-1.0, b=1.0, queue=queue)
    _, q_weights_dev, tree, trav = build_geometry_info(
        ctx, queue, 2, 3, mesh, a=-1.0, b=1.0
    )
    charges = np.ones(mesh.get_q_points().shape[0], dtype=np.float64) * q_weights_dev.get()
    kernel = LaplaceDMKKernel(2)
    max_lev = int(np.max(tree.box_levels.get(queue)))
    plan = select_dmk_parameters(2, kernel, float(tree.root_extent), max_lev, eps=1e-6)

    called = {"count": 0}

    def custom_local(solver, charges_tree_dev, out_pot_tree_dev, q):
        called["count"] += 1
        out_pot_tree_dev += 42.0

    solver = DMKBoxTreeSolver(
        queue, tree, kernel, plan, trav=trav, local_evaluator=custom_local
    )
    smooth_only = solver.evaluate(charges, include_local=False)
    assert called["count"] == 0

    with_hook = solver.evaluate(charges, include_local=True)
    assert called["count"] == 1
    assert np.max(np.abs((with_hook - smooth_only) - 42.0)) < 1e-13


@pytest.fixture(scope="module")
def _dmk_e2e_trees(fp64_queue):
    """Module-shared uniform 2D and 3D trees for multi-kernel DMK tests."""
    queue = fp64_queue
    ctx = queue.context
    trees = {}
    for dim, nlevels, q_order in ((2, 3, 3), (3, 2, 2)):
        mesh = (MeshGen2D if dim == 2 else MeshGen3D)(
            q_order, nlevels, a=-0.5, b=0.5, queue=queue
        )
        _, _, tree, trav = build_geometry_info(
            ctx, queue, dim, q_order, mesh, a=-0.5, b=0.5
        )
        max_lev = int(np.max(tree.box_levels.get(queue)))
        pts = np.vstack([c.get(queue) for c in tree.sources]).T
        trees[(dim, nlevels, q_order)] = (tree, trav, max_lev, pts)
    return trees


@pytest.mark.parametrize(
    ("kernel_factory", "nlevels", "q_order", "eps", "tol", "check_gpu"),
    [
        pytest.param(lambda: __import__("volumential.dmk", fromlist=["LaplaceDMKKernel"]).LaplaceDMKKernel(2), 3, 3, 1e-6, 1e-7, True, id="laplace-2d"),
        pytest.param(lambda: __import__("volumential.dmk", fromlist=["YukawaDMKKernel"]).YukawaDMKKernel(2, lam=1.7), 3, 3, 1e-6, 1e-7, False, id="yukawa-2d"),
        pytest.param(lambda: __import__("volumential.dmk", fromlist=["StokesDMKKernel"]).StokesDMKKernel(2), 3, 3, 1e-6, 1e-7, False, id="stokes-2d"),
        pytest.param(lambda: __import__("volumential.dmk", fromlist=["HelmholtzDMKKernel"]).HelmholtzDMKKernel(2, k=2.3), 3, 3, 1e-6, 1e-7, True, id="helmholtz-2d"),
        pytest.param(lambda: __import__("volumential.dmk", fromlist=["LaplaceDMKKernel"]).LaplaceDMKKernel(3), 2, 2, 1e-6, 1e-7, False, id="laplace-3d"),
        pytest.param(lambda: __import__("volumential.dmk", fromlist=["YukawaDMKKernel"]).YukawaDMKKernel(3, lam=1.7), 2, 2, 1e-6, 1e-7, False, id="yukawa-3d"),
        pytest.param(lambda: __import__("volumential.dmk", fromlist=["StokesDMKKernel"]).StokesDMKKernel(3), 2, 2, 1e-6, 1e-7, True, id="stokes-3d"),
        pytest.param(lambda: __import__("volumential.dmk", fromlist=["HelmholtzDMKKernel"]).HelmholtzDMKKernel(3, k=2.3), 2, 2, 1e-6, 1e-7, False, id="helmholtz-3d"),
        pytest.param(lambda: __import__("volumential.dmk", fromlist=["MaxwellDMKKernel"]).MaxwellDMKKernel(k=2.3), 2, 2, 1e-5, 1e-6, True, id="maxwell-3d"),
    ],
)
def test_dmk_solver_end_to_end_all_five_kernel_families(
    cl_ctx_queue, _dmk_e2e_trees, kernel_factory, nlevels, q_order, eps, tol, check_gpu
):
    """End-to-end DMKBoxTreeSolver + select_dmk_parameters matches direct sum across all 5 kernel families."""
    from volumential.dmk import select_dmk_parameters

    _, queue = cl_ctx_queue
    knl = kernel_factory()
    dim = knl.dim
    tree, trav, max_lev, pts = _dmk_e2e_trees[(dim, nlevels, q_order)]
    plan = select_dmk_parameters(dim, knl, float(tree.root_extent), max_lev, eps=eps)
    solver = DMKBoxTreeSolver(queue, tree, knl, plan, trav=trav, q_order=q_order)

    rng = np.random.default_rng(42)
    n_pts = tree.nsources
    dtype = np.complex128 if knl.is_complex else np.float64
    weights = (
        rng.standard_normal(n_pts).astype(dtype)
        if knl.n_in == 1
        else rng.standard_normal((knl.n_in, n_pts)).astype(dtype)
    )

    u_cpu = solver.evaluate(weights, in_tree_order=True, transform="cpu")
    u_ref = _direct_eval_all(knl, pts, weights)

    rel_err = np.linalg.norm(u_cpu - u_ref) / np.linalg.norm(u_ref)
    assert rel_err < tol, f"rel_err={rel_err:.3e} exceeded tol={tol:.1e}"
    if check_gpu:
        u_gpu = solver.evaluate(weights, in_tree_order=True, transform="gpu")
        assert np.linalg.norm(u_cpu - u_gpu) / max(np.linalg.norm(u_cpu), 1e-300) < 1e-12
    solver.free_workspace()
    del solver
    gc.collect()


def test_contract_axis_validation_and_non_contiguous(cl_ctx_queue):
    """Verify negative-dim rejection, Fortran/strided device inputs, and n_in==0."""
    _, queue = cl_ctx_queue
    x_host = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    m_host = np.arange(5 * 3, dtype=np.float64).reshape(5, 3)

    with pytest.raises(ValueError, match="non-negative"):
        contract_axis(queue, x_host, m_host, -1, 3, 5, 4)

    # Fortran-order (non-C-contiguous) pyopencl.array input
    x_f = cla.to_device(queue, np.asfortranarray(x_host))
    assert not x_f.flags.c_contiguous
    out_dev, evt = contract_axis(queue, x_f, m_host, 2, 3, 5, 4, transform="cpu")
    evt.wait()
    expected = np.einsum("on,inj->ioj", m_host, x_host)
    assert np.allclose(out_dev.get(queue=queue), expected, atol=1e-13)

    # Zero reduction axis zeroes pre-filled output buffer
    pre = cla.to_device(queue, np.full((2, 5, 4), 7.0, dtype=np.float64))
    z_x = cla.zeros(queue, (2, 0, 4), dtype=np.float64)
    z_m = cla.zeros(queue, (5, 0), dtype=np.float64)
    out0, evt0 = contract_axis(
        queue, z_x, z_m, 2, 0, 5, 4, out_dev=pre, accumulate=False
    )
    evt0.wait()
    assert np.array_equal(out0.get(queue=queue), np.zeros((2, 5, 4)))


def test_dmk_solver_fallback_detached_and_weighted_multichannel(cl_ctx_queue):
    """Verify trav=None List 1 fallback, detached device inputs, weighted multi-channel hook, and plan extent check."""
    from volumential.dmk import LaplaceDMKKernel, StokesDMKKernel, select_dmk_parameters

    ctx, queue = cl_ctx_queue
    # Adaptive 2D tree: trav=None lattice List 1 matches trav-based List 1
    mesh = MeshGen2D(2, 2, a=-0.5, b=0.5, queue=queue)
    centers = mesh.get_cell_centers()
    dist = np.linalg.norm(centers - np.array([[0.15, -0.15]]), axis=1)
    mesh.update_mesh(-dist, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0)
    _, q_weights_dev, tree, trav = build_geometry_info(
        ctx, queue, 2, 2, mesh, a=-0.5, b=0.5
    )
    max_lev = int(np.max(tree.box_levels.get(queue)))
    lap = LaplaceDMKKernel(2)
    plan = select_dmk_parameters(2, lap, float(tree.root_extent), max_lev, eps=1e-6)

    s_trav = DMKBoxTreeSolver(queue, tree, lap, plan, trav=trav, q_order=2)
    s_notrav = DMKBoxTreeSolver(queue, tree, lap, plan, trav=None, q_order=2)
    assert set(s_trav.list1_leaf_pairs) == set(s_notrav.list1_leaf_pairs)

    # Detached (with_queue(None)) device charges and weights
    rng = np.random.default_rng(7)
    q_np = rng.standard_normal(tree.nsources)
    q_detached = cla.to_device(queue, q_np).with_queue(None)
    w_detached = q_weights_dev.with_queue(None)
    u_host = s_trav.evaluate(q_np, q_weights=q_weights_dev.get(queue=queue), in_tree_order=True)
    u_det = s_trav.evaluate(q_detached, q_weights=w_detached, in_tree_order=True)
    assert np.allclose(u_det, u_host, atol=1e-13, rtol=1e-13)

    # Multi-channel (Stokes 2D, n_in=2) local_evaluator hook with 1D q_weights
    stokes = StokesDMKKernel(2)
    s_plan = select_dmk_parameters(2, stokes, float(tree.root_extent), max_lev, eps=1e-6)
    seen = {}

    def hook(solver, weighted_dev, out_pot_dev, q):
        seen["weighted"] = weighted_dev.get(queue=q).copy()

    s_stokes = DMKBoxTreeSolver(
        queue, tree, stokes, s_plan, trav=trav, q_order=2, local_evaluator=hook
    )
    f_np = rng.standard_normal((2, tree.nsources))
    w_np = q_weights_dev.get(queue=queue)
    s_stokes.evaluate(f_np, q_weights=q_weights_dev, in_tree_order=True, include_local=True)
    assert np.allclose(seen["weighted"], f_np * w_np[None, :], atol=1e-14)

    # Mismatched plan root_extent rejected
    bad_plan = select_dmk_parameters(2, lap, float(tree.root_extent) * 2.0, max_lev, eps=1e-6)
    with pytest.raises(ValueError, match="root_extent"):
        DMKBoxTreeSolver(queue, tree, lap, bad_plan, trav=trav, q_order=2)


@pytest.mark.parametrize(
    ("dim", "n_ch", "transform"),
    [
        (2, 1, "cpu"),
        (2, 3, "gpu"),
        (3, 1, "gpu"),
        (3, 3, "cpu"),
    ],
)
def test_pw_directional_matches_csr_colleague_translate(cl_ctx_queue, dim, n_ch, transform):
    """Verify factored 1D directional PW colleague translation matches CSR to machine precision."""
    import itertools

    _, queue = cl_ctx_queue
    rng = np.random.default_rng(77 + dim * 10 + n_ch)
    side = 3
    coords = list(itertools.product(range(side), repeat=dim))
    n_boxes = len(coords)
    coord_to_idx = {c: i for i, c in enumerate(coords)}

    pw_shape = (5, 3) if dim == 2 else (4, 4, 3)  # non-cubic (Hermitian half-space shape)
    src_pw = (
        rng.standard_normal((n_boxes, n_ch, *pw_shape))
        + 1j * rng.standard_normal((n_boxes, n_ch, *pw_shape))
    ).astype(np.complex128)
    symbol = (
        rng.standard_normal((n_ch, n_ch, *pw_shape))
        + 1j * rng.standard_normal((n_ch, n_ch, *pw_shape))
    ).astype(np.complex128)

    # Shift tables per axis: deltas [-1, 0, +1]
    deltas = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    shifts_full = []
    shifts_minus = []
    shifts_plus = []
    for ax in range(dim):
        k_ax = rng.standard_normal(pw_shape[ax])
        sh = np.exp(1j * np.outer(deltas, k_ax)).astype(np.complex128)
        shifts_full.append(sh)
        shifts_minus.append(np.ascontiguousarray(sh[2]))  # source = target - 1 -> off = +1
        shifts_plus.append(np.ascontiguousarray(sh[0]))  # source = target + 1 -> off = -1

    # Build directional neighbor arrays
    nbr_minus = []
    nbr_plus = []
    for ax in range(dim):
        nm = np.full(n_boxes, -1, dtype=np.int32)
        np_ = np.full(n_boxes, -1, dtype=np.int32)
        for i, c in enumerate(coords):
            cm = tuple(c[a] - (1 if a == ax else 0) for a in range(dim))
            cp = tuple(c[a] + (1 if a == ax else 0) for a in range(dim))
            if cm in coord_to_idx:
                nm[i] = coord_to_idx[cm]
            if cp in coord_to_idx:
                np_[i] = coord_to_idx[cp]
        nbr_minus.append(nm)
        nbr_plus.append(np_)

    # Build equivalent full 3^dim CSR neighbor list
    csr_starts = [0]
    pair_sbox = []
    pair_sids = []
    offsets = list(itertools.product((-1, 0, 1), repeat=dim))
    for c_t in coords:
        for off in offsets:
            c_s = tuple(c_t[a] - off[a] for a in range(dim))
            if c_s in coord_to_idx:
                pair_sbox.append(coord_to_idx[c_s])
                pair_sids.append(tuple(off[a] + 1 for a in range(dim)))
        csr_starts.append(len(pair_sbox))

    out_csr, e1 = pw_colleague_translate(
        queue,
        src_pw,
        symbol,
        shifts_full,
        np.asarray(csr_starts, dtype=np.int32),
        np.asarray(pair_sbox, dtype=np.int32),
        np.asarray(pair_sids, dtype=np.int32),
        transform=transform,
    )
    out_dir, e2 = pw_directional_colleague_translate(
        queue,
        src_pw,
        symbol,
        shifts_minus,
        shifts_plus,
        nbr_minus,
        nbr_plus,
        transform=transform,
    )
    e1.wait()
    e2.wait()
    ref = out_csr.get(queue=queue)
    got = out_dir.get(queue=queue)
    rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel < 1e-13, f"directional vs CSR rel_err={rel:.3e}"


def test_dmk_compact_proxy_memory_and_slab_csr_chunking(cl_ctx_queue):
    """Verify non-leaf proxy compression, slab/CSR PW chunking, root-only trees, and free_workspace."""
    from volumential.dmk import LaplaceDMKKernel, select_dmk_parameters

    ctx, queue = cl_ctx_queue
    rng = np.random.default_rng(2026)

    # 1. 3D uniform tree (L=2 -> 64 leaves, 9 non-leaves): ~8x smaller proxy table
    #    and exact parity between single-shot and slab-chunked directional PW + streamed leaves.
    mesh3 = MeshGen3D(2, 3, a=-0.5, b=0.5, queue=queue)
    _, _, tree3, trav3 = build_geometry_info(ctx, queue, 3, 2, mesh3, a=-0.5, b=0.5)
    lap3 = LaplaceDMKKernel(3)
    max_lev3 = int(np.max(tree3.box_levels.get(queue)))
    plan3 = select_dmk_parameters(3, lap3, float(tree3.root_extent), max_lev3, eps=1e-5)

    s3_full = DMKBoxTreeSolver(queue, tree3, lap3, plan3, trav=trav3, q_order=2)
    s3_chunk = DMKBoxTreeSolver(
        queue, tree3, lap3, plan3, trav=trav3, q_order=2, max_workspace_bytes=1
    )
    assert s3_full.n_proxy_boxes == s3_full.n_boxes - s3_full.n_leaves
    assert s3_full.n_proxy_boxes < s3_full.n_boxes // 4
    assert s3_full._n_stored_leaves == 0
    assert s3_full._leaf_gather_idx_dev_cache is None
    assert s3_full.proxy_memory_bytes == (
        s3_full._proxy_q_dev.nbytes + s3_full._proxy_u_dev.nbytes
    )
    assert all(p.slabs is None for p in s3_full.diff_pw_plans)
    assert any(p.slabs is not None for p in s3_chunk.diff_pw_plans)

    q3 = rng.standard_normal(tree3.nsources)
    for tf in ("cpu", "gpu"):
        u_full = s3_full.evaluate(q3, in_tree_order=True, include_local=False, transform=tf)
        u_chunk = s3_chunk.evaluate(q3, in_tree_order=True, include_local=False, transform=tf)
        rel = np.linalg.norm(u_chunk - u_full) / np.linalg.norm(u_full)
        assert rel < 1e-13, f"3D slab-chunked ({tf}) rel_err={rel:.3e}"

    # free_workspace() releases pooled temporaries without affecting subsequent calls
    s3_full.free_workspace()
    u_after_free = s3_full.evaluate(q3, in_tree_order=True, include_local=False, transform="cpu")
    u_ref_cpu = s3_chunk.evaluate(q3, in_tree_order=True, include_local=False, transform="cpu")
    assert np.linalg.norm(u_after_free - u_ref_cpu) / np.linalg.norm(u_ref_cpu) < 1e-13

    # 2. 2D uniform tree (nlevels=3 -> L=2 has 4x4 directional grid): multi-slab parity
    mesh2 = MeshGen2D(2, 4, a=-0.5, b=0.5, queue=queue)
    _, _, tree2, trav2 = build_geometry_info(ctx, queue, 2, 2, mesh2, a=-0.5, b=0.5)
    lap2 = LaplaceDMKKernel(2)
    max_lev2 = int(np.max(tree2.box_levels.get(queue)))
    plan2 = select_dmk_parameters(2, lap2, float(tree2.root_extent), max_lev2, eps=1e-6)

    s2_full = DMKBoxTreeSolver(queue, tree2, lap2, plan2, trav=trav2, q_order=2)
    s2_chunk = DMKBoxTreeSolver(
        queue, tree2, lap2, plan2, trav=trav2, q_order=2, max_workspace_bytes=1
    )
    assert any(p.slabs is not None and len(p.slabs) >= 2 for p in s2_chunk.diff_pw_plans)
    q2 = rng.standard_normal(tree2.nsources)
    u_full = s2_full.evaluate(q2, in_tree_order=True, include_local=False, transform="cpu")
    u_chunk = s2_chunk.evaluate(q2, in_tree_order=True, include_local=False, transform="cpu")
    rel = np.linalg.norm(u_chunk - u_full) / np.linalg.norm(u_full)
    assert rel < 1e-13, f"2D uniform slab-chunked (cpu) rel_err={rel:.3e}"

    # 3. 2D 2:1 graded adaptive tree: mixed stored coarse leaves + streamed fine leaves
    #    and chunked CSR plane-wave translation exact parity.
    mesh_ad = MeshGen2D(2, 3, a=-0.5, b=0.5, queue=queue)
    centers = mesh_ad.get_cell_centers()
    dist = np.linalg.norm(centers - np.array([[0.15, -0.15]]), axis=1)
    mesh_ad.update_mesh(-dist, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0)
    _, _, tree_ad, trav_ad = build_geometry_info(ctx, queue, 2, 2, mesh_ad, a=-0.5, b=0.5)
    max_lev_ad = int(np.max(tree_ad.box_levels.get(queue)))
    plan_ad = select_dmk_parameters(2, lap2, float(tree_ad.root_extent), max_lev_ad, eps=1e-6)

    sad_full = DMKBoxTreeSolver(queue, tree_ad, lap2, plan_ad, trav=trav_ad, q_order=2)
    sad_chunk = DMKBoxTreeSolver(
        queue, tree_ad, lap2, plan_ad, trav=trav_ad, q_order=2, max_workspace_bytes=1
    )
    assert sad_chunk._n_stored_leaves > 0
    assert any(p.csr_chunks is not None for p in sad_chunk.diff_pw_plans)
    q_ad = rng.standard_normal(tree_ad.nsources)
    u_full = sad_full.evaluate(q_ad, in_tree_order=True, include_local=False, transform="gpu")
    u_chunk = sad_chunk.evaluate(q_ad, in_tree_order=True, include_local=False, transform="gpu")
    rel = np.linalg.norm(u_chunk - u_full) / np.linalg.norm(u_full)
    assert rel < 1e-13, f"2D adaptive CSR-chunked (gpu) rel_err={rel:.3e}"

    # 4. Root-only tree (max_level == 0): single stored leaf works cleanly
    mesh_root = MeshGen2D(3, 1, a=-0.5, b=0.5, queue=queue)
    _, _, tree_root, trav_root = build_geometry_info(
        ctx, queue, 2, 3, mesh_root, a=-0.5, b=0.5
    )
    plan_root = select_dmk_parameters(2, lap2, float(tree_root.root_extent), 0, eps=1e-6)
    s_root = DMKBoxTreeSolver(queue, tree_root, lap2, plan_root, trav=trav_root, q_order=3)
    assert s_root.max_level == 0
    assert s_root.n_proxy_boxes == 1
    assert s_root._n_stored_leaves == 1
    assert s_root.leaf_gather_idx_dev is s_root._stored_leaf_gather_idx_dev
    q_root = rng.standard_normal(tree_root.nsources)
    u_root = s_root.evaluate(q_root, in_tree_order=True, include_local=True, transform="cpu")
    assert u_root.shape == (tree_root.nsources,) and np.all(np.isfinite(u_root))

    # 5. Invalid max_workspace_bytes and out-of-order queues rejected
    with pytest.raises(ValueError, match="max_workspace_bytes"):
        DMKBoxTreeSolver(
            queue, tree_root, lap2, plan_root, q_order=3, max_workspace_bytes=0
        )
    try:
        ooo_queue = cl.CommandQueue(
            ctx, properties=cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE
        )
    except cl.LogicError:
        ooo_queue = None
    if ooo_queue is not None:
        with pytest.raises(ValueError, match="in-order"):
            DMKBoxTreeSolver(ooo_queue, tree_root, lap2, plan_root, q_order=3)
