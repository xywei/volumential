# SPDX-License-Identifier: MIT
"""Round-2 Batch 3B tests: cooperative ``__local`` GPU List-1, unified CPU
``expand_reduction``, portable device-limit checks, and PDE-conforming parity.
"""

from __future__ import annotations

import gc
import os
import re
import time
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import Rows, Schedule, emit_code
from loopty.perf.tools import inspect as loopty_inspect

import pyopencl as cl
import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sknl

from volumential._runtime.schedule import (
    compute_degree_bucket_edges as _compute_degree_bucket_edges,
)
from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_conforming.kernels import (
    _choose_local_list1_params,
    build_pde_list1_gpu_plan,
    pde_compressed_list1_csr,
    pde_compressed_list1_csr_schedule,
    pde_compressed_list1_local_gpu_schedule,
    run_compressed_list1_csr,
)
from volumential.fmm.sumpy import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.list1 import (
    GroupedOrbitDeviceData,
    GroupedOrbitMatrices,
    List1CanonicalCSRPlan,
    _choose_list1_local_params,
    execute_list1_loopy,
    list1_canon_local_gpu_schedule,
)
from volumential.tables.table import DuffyBuildConfig


@pytest.fixture(scope="module")
def _r2_geom_cache(fp64_queue):
    """Module-shared geometry/traversal cache for end-to-end parity tests."""
    cache: dict[tuple[int, int, int], tuple[np.ndarray, object, object]] = {}

    def _get(dim: int, q_order: int, level: int):
        key = (dim, q_order, level)
        if key not in cache:
            a, b = -1.0, 1.0
            mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
            mesh = mesh_cls(q_order, level, a=a, b=b, queue=fp64_queue)
            _, q_w, tree, trav = build_geometry_info(
                fp64_queue.context, fp64_queue, dim, q_order, mesh, a=a, b=b
            )
            cache[key] = (q_w.get(queue=fp64_queue), tree, trav)
        return cache[key]

    yield _get
    cache.clear()
    gc.collect()


# {{{ 1. Codegen, local-barrier proof & portability unit tests


def test_pde_compressed_list1_local_gpu_codegen_and_obligations() -> None:
    """Cooperative ``__local`` GPU schedule emits barriers and coalesced loads."""
    sched = pde_compressed_list1_local_gpu_schedule(256, 256, 64)
    assert sched.buildable == (True, "")
    facts = sched.facts()
    assert not any(f.status is Status.REFUTED for f in facts)
    assert any(
        f.kind == "local-barriers" and f.status is Status.DECIDED for f in facts
    )

    code = emit_code(sched.specialize(T_val=np.float64))
    assert "reqd_work_group_size(64, 1, 1)" in code
    assert "__local double x_loc_window[256];" in code
    assert "__local double y_loc[256];" in code
    assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") >= 2
    assert "T_cases_T[" in code
    assert "lid(0)" in code

    # Complex128 (Helmholtz) polymorphism also emits clean __local cdouble_t
    code_c = emit_code(sched.specialize(T_val=np.complex128))
    assert "__local cdouble_t x_loc_window[256];" in code_c
    assert "__local cdouble_t y_loc[256];" in code_c


def test_pde_compressed_list1_unified_cpu_expand_reduction_codegen() -> None:
    """Unified CPU schedule expands ``reduce_sum`` with unit-stride inner ``h``."""
    sched = pde_compressed_list1_csr_schedule("cpu")
    assert sched.buildable == (True, "")
    facts = sched.facts()
    assert not any(f.status is Status.REFUTED for f in facts)
    code = emit_code(sched.specialize(T_val=np.float64))
    p_m = re.search(r"\bfor \((?:int|long) p = 0;", code)
    m_m = re.search(r"\bfor \((?:int|long) m = 0;", code)
    h_m = re.search(r"\bfor \((?:int|long) h = 0;", code)
    p_pos = p_m.start() if p_m is not None else -1
    m_pos = m_m.start() if m_m is not None else -1
    h_pos = h_m.start() if h_m is not None else -1
    assert 0 < p_pos < m_pos < h_pos, (
        f"Expected loop nest p -> m -> h, got {(p_pos, m_pos, h_pos)}"
    )


def test_list1_canon_local_gpu_codegen_and_obligations() -> None:
    """Standard List-1 GPU schedule emits ``__local`` staging & L1-hot mats."""
    for accum in (False, True):
        sched = list1_canon_local_gpu_schedule(
            512, 64, np.float64, accumulate=accum
        )
        assert sched.buildable == (True, "")
        facts = sched.facts()
        assert not any(f.status is Status.REFUTED for f in facts)
        assert any(
            f.kind == "local-barriers" and f.status is Status.DECIDED
            for f in facts
        )
        code = emit_code(
            sched.specialize(
                T_coef=np.float64, T_mat=np.float64, T_res=np.float64
            )
        )
        assert "reqd_work_group_size(64, 1, 1)" in code
        assert "__local double x_loc_window[512];" in code
        assert "__local double y_loc[512];" in code
        assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") >= 2
        assert "canon_mats[" in code
        assert "canon_mats_T[" not in code


def test_portable_device_limit_selection_and_fallback() -> None:
    """Portable ``__local`` selectors respect GPU local memory and WG limits."""
    # Standard modern GPU (48 KiB local, 1024 max WG):
    # Cooperative __local staging is selected only for n_src <= 144 and n_tgt <= 64
    # (2D q <= 12 & 3D q <= 4); larger 3D stencils route to flat CSR (None).
    q_gpu = SimpleNamespace(
        device=SimpleNamespace(local_mem_size=49152, max_work_group_size=1024)
    )
    assert _choose_local_list1_params(q_gpu, 16, 20, 8) == (64, 64, 32)
    assert _choose_local_list1_params(q_gpu, 45, 38, 8) == (64, 64, 32)
    assert _choose_local_list1_params(q_gpu, 144, 64, 8) == (256, 64, 32)
    assert _choose_local_list1_params(q_gpu, 145, 64, 8) is None
    assert _choose_local_list1_params(q_gpu, 144, 65, 8) is None
    assert _choose_local_list1_params(q_gpu, 216, 144, 8) is None
    assert _choose_local_list1_params(q_gpu, 400, 256, 8) is None
    assert _choose_list1_local_params(q_gpu, 512, 8) == (512, 128)
    assert _choose_list1_local_params(q_gpu, 64, 8) == (64, 64)

    # Constrained GPU (16 KiB local, 64 max WG) clamps WG and falls back
    q_small = SimpleNamespace(
        device=SimpleNamespace(local_mem_size=16384, max_work_group_size=64)
    )
    assert _choose_local_list1_params(q_small, 144, 64, 8) == (256, 64, 32)
    assert _choose_local_list1_params(q_small, 216, 144, 8) is None
    assert _choose_list1_local_params(q_small, 1000, 8) is None
    assert _choose_list1_local_params(q_small, 256, 8) == (256, 64)

    # Tiny local memory (< (256 + 64) * 8 * 2 = 5120 bytes) falls back cleanly
    q_tiny = SimpleNamespace(
        device=SimpleNamespace(local_mem_size=4096, max_work_group_size=64)
    )
    assert _choose_local_list1_params(q_tiny, 144, 64, 8) is None

    # Per-axis limit smaller than max_work_group_size must cap axis-0 lanes
    q_axis = SimpleNamespace(
        device=SimpleNamespace(
            local_mem_size=49152,
            max_work_group_size=256,
            max_work_item_sizes=(16, 16, 16),
        )
    )
    assert _choose_local_list1_params(q_axis, 45, 38, 8) == (64, 64, 16)
    assert _choose_list1_local_params(q_axis, 64, 8) == (64, 16)

    # Uniform 3D degree distribution gets exact 0%-padding buckets
    counts_3d = np.array([27] * 500 + [18] * 100 + [12] * 24 + [8] * 8)
    assert _compute_degree_bucket_edges(counts_3d) == [
        (8, 8),
        (12, 12),
        (18, 18),
        (27, 27),
    ]
    # Adaptive distribution coalesces into bounded geometric buckets
    counts_adapt = np.arange(0, 90, dtype=np.int32)
    edges = _compute_degree_bucket_edges(counts_adapt)
    assert 1 < len(edges) <= 16
    assert edges[0][0] == 1 and edges[-1][1] == 89


# }}}


# {{{ 2. Kernel-level numerical parity (CPU vs GPU __local vs NumPy reference)


@pytest.mark.parametrize(
    ("dtype", "with_empty_and_adaptive"),
    [(np.float64, False), (np.float64, True), (np.complex128, True)],
)
def test_pde_compressed_list1_cpu_and_local_gpu_match_reference(
    fp64_queue, dtype, with_empty_and_adaptive
) -> None:
    """Unified CPU and cooperative ``__local`` GPU List-1 match NumPy < 1e-14."""
    queue = fp64_queue
    rng = np.random.default_rng(1234 if dtype == np.float64 else 5678)

    n_active = 40
    n_tboxes = 36
    n_src = 45
    n_tgt = 38
    n_cases = 11

    if with_empty_and_adaptive:
        counts = rng.choice([0, 1, 4, 9, 17, 27], size=n_tboxes).astype(np.int32)
        counts[0] = 0
        counts[1] = 27
    else:
        counts = np.full(n_tboxes, 9, dtype=np.int32)

    starts = np.zeros(n_tboxes + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])
    n_pairs = int(starts[-1])

    def _rand(shape):
        if dtype == np.complex128:
            return (
                rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
            ).astype(dtype)
        return rng.standard_normal(shape).astype(dtype)

    src_l2 = _rand((n_active, n_src))
    t_cases_t = _rand((n_cases, n_src, n_tgt))
    pair_sbox = rng.integers(0, n_active, size=n_pairs, dtype=np.int32)
    pair_cid = rng.integers(0, n_cases, size=n_pairs, dtype=np.int32)
    pair_scale = _rand((n_pairs,))
    box_disp = _rand((n_active,))

    # Exact NumPy reference
    ref = np.zeros((n_tboxes, n_tgt), dtype=dtype)
    for ti in range(n_tboxes):
        for p in range(starts[ti], starts[ti + 1]):
            ref[ti] += pair_scale[p] * (
                src_l2[pair_sbox[p]] @ t_cases_t[pair_cid[p]]
            )
            ref[ti, 0] += box_disp[pair_sbox[p]]

    src_dev = cla.to_device(queue, src_l2)
    t_dev = cla.to_device(queue, t_cases_t)
    starts_dev = cla.to_device(queue, starts)
    sbox_dev = cla.to_device(queue, pair_sbox)
    cid_dev = cla.to_device(queue, pair_cid)
    scale_dev = cla.to_device(queue, pair_scale)
    disp_dev = cla.to_device(queue, box_disp)
    gpu_plan = build_pde_list1_gpu_plan(
        queue, starts, pair_sbox, pair_cid, pair_scale
    )

    for tf, pass_plan in (("cpu", None), ("gpu", gpu_plan), ("gpu", None)):
        u_h_dev = cla.to_device(queue, _rand((n_tboxes, n_tgt)))
        evt = run_compressed_list1_csr(
            queue,
            src_dev,
            t_dev,
            starts_dev,
            sbox_dev,
            cid_dev,
            scale_dev,
            u_h_dev,
            n_pairs=n_pairs,
            box_disp_mass_dev=disp_dev,
            gpu_plan=pass_plan,
            transform=tf,
        )
        evt.wait()
        got = u_h_dev.get(queue=queue)
        rel_err = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1.0)
        assert rel_err < 1e-14, f"tf={tf} rel_err={rel_err:.3e}"


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_pde_compressed_list1_cpu_tiled_matches_reference(
    fp64_queue, dtype
) -> None:
    """CPU tiled List-1 matches NumPy on shared, adaptive, and empty rows."""
    from volumential.fmm.pde_conforming.kernels import build_pde_list1_cpu_plan

    queue = fp64_queue
    rng = np.random.default_rng(2026)

    n_src_boxes, n_src, n_tgt, n_cases = 24, 15, 72, 9
    # Mix of: shared 5-box pattern (1 tile of 4 + 1 remainder), shared 8-box
    # pattern (2 full tiles of 4), distinct adaptive patterns, and empty boxes.
    patterns = [
        [0, 2, 5, 7],
        [0, 2, 5, 7],
        [0, 2, 5, 7],
        [0, 2, 5, 7],
        [0, 2, 5, 7],
        [],
        [1, 3, 4],
        [1, 3, 4],
        [1, 3, 4],
        [1, 3, 4],
        [1, 3, 4],
        [1, 3, 4],
        [1, 3, 4],
        [1, 3, 4],
        [8, 6],
        [0, 1],
        [],
    ]
    n_tboxes = len(patterns)
    starts = np.zeros(n_tboxes + 1, dtype=np.int32)
    cids_list: list[int] = []
    for i, pat in enumerate(patterns):
        cids_list.extend(pat)
        starts[i + 1] = len(cids_list)
    n_pairs = len(cids_list)
    pair_cid = np.asarray(cids_list, dtype=np.int32)
    pair_sbox = rng.integers(0, n_src_boxes, size=n_pairs, dtype=np.int32)

    def _rand(shape):
        arr = rng.standard_normal(shape)
        if dtype == np.complex128:
            arr = arr + 1j * rng.standard_normal(shape)
        return np.ascontiguousarray(arr, dtype=dtype)

    pair_scale = _rand((n_pairs,))

    src_l2 = _rand((n_src_boxes, n_src))
    t_cases_t = _rand((n_cases, n_src, n_tgt))
    box_disp = _rand((n_src_boxes,))

    ref = np.zeros((n_tboxes, n_tgt), dtype=dtype)
    for ti in range(n_tboxes):
        for p in range(starts[ti], starts[ti + 1]):
            ref[ti] += pair_scale[p] * (
                src_l2[pair_sbox[p]] @ t_cases_t[pair_cid[p]]
            )
            ref[ti, 0] += box_disp[pair_sbox[p]]

    cpu_plan = build_pde_list1_cpu_plan(
        queue, starts, pair_sbox, pair_cid, pair_scale, tile_b=4
    )
    assert len(cpu_plan.buckets) >= 2
    assert cpu_plan.rem_tbox_idx_dev is not None
    assert int(cpu_plan.rem_tbox_idx_dev.size) >= 3
    assert cpu_plan.has_empty_boxes is True

    u_h_dev = cla.to_device(queue, _rand((n_tboxes, n_tgt)))
    evt = run_compressed_list1_csr(
        queue,
        cla.to_device(queue, src_l2),
        cla.to_device(queue, t_cases_t),
        cla.to_device(queue, starts),
        cla.to_device(queue, pair_sbox),
        cla.to_device(queue, pair_cid),
        cla.to_device(queue, pair_scale),
        u_h_dev,
        n_pairs=n_pairs,
        box_disp_mass_dev=cla.to_device(queue, box_disp),
        cpu_plan=cpu_plan,
        transform="cpu",
    )
    evt.wait()
    got = u_h_dev.get(queue=queue)
    rel_err = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1.0)
    assert rel_err < 1e-14, f"cpu_tiled rel_err={rel_err:.3e}"


@pytest.mark.parametrize(
    ("accumulate", "mat_dtype", "index_dtype"),
    [
        (False, np.float64, np.int32),
        (True, np.float64, np.int64),
        (False, np.complex128, np.int64),
        (True, np.complex128, np.int32),
    ],
)
def test_list1_canon_local_gpu_matches_cpu_and_reference(
    fp64_queue, accumulate, mat_dtype, index_dtype
) -> None:
    """Standard List-1 GPU matches CPU & reference with int32/int64 indices."""
    queue = fp64_queue
    rng = np.random.default_rng(777)

    n_q = 27
    n_tboxes = 12
    n_pts = n_tboxes * n_q
    n_mats = 3
    n_cases = 5

    mats = rng.standard_normal((1, n_mats, n_q, n_q))
    if mat_dtype == np.complex128:
        mats = (mats + 1j * rng.standard_normal((1, n_mats, n_q, n_q))).astype(
            np.complex128
        )
    mats_flat = np.ascontiguousarray(mats.reshape(-1, n_q, n_q))
    mats_t = np.ascontiguousarray(np.swapaxes(mats_flat, -1, -2))
    fwd = np.stack([rng.permutation(n_q).astype(np.int32) for _ in range(n_cases)])
    inv = np.argsort(fwd, axis=1).astype(np.int32)

    counts = np.array([0, 3, 7, 1, 7, 4, 0, 9, 2, 7, 5, 3], dtype=np.int32)
    starts = np.zeros(n_tboxes + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])
    n_pairs = int(starts[-1])

    pair_sbox = rng.integers(0, n_tboxes, size=n_pairs, dtype=np.int32)
    pair_mat = rng.integers(0, n_mats, size=n_pairs, dtype=np.int32)
    pair_case = rng.integers(0, n_cases, size=n_pairs, dtype=np.int32)
    pair_scale = rng.standard_normal(n_pairs).astype(np.float64)

    gather_idx = rng.permutation(n_pts).astype(index_dtype).reshape(n_tboxes, n_q)
    mode_coefs = rng.standard_normal(n_pts).astype(np.float64)
    init_pot = rng.standard_normal(n_pts).astype(mat_dtype)
    if mat_dtype == np.complex128:
        init_pot = init_pot + 1j * rng.standard_normal(n_pts)

    ref = init_pot.copy() if accumulate else np.zeros_like(init_pot)
    for ti in range(n_tboxes):
        for p in range(starts[ti], starts[ti + 1]):
            s_idx = gather_idx[pair_sbox[p], inv[pair_case[p]]]
            xs = pair_scale[p] * mode_coefs[s_idx]
            for t in range(n_q):
                ref[gather_idx[ti, t]] += np.dot(
                    xs, mats_flat[pair_mat[p], :, fwd[pair_case[p], t]]
                )

    orbit_data = GroupedOrbitMatrices(
        canonical_matrices=mats,
        case_to_orbit=np.zeros(n_cases, dtype=np.int32),
        case_fwd_perm=fwd,
        case_inv_perm=inv,
        case_sign=np.ones(n_cases, dtype=np.int8),
        mode_nmlz=np.ones((1, n_q), dtype=mat_dtype),
        exterior_mode_nmlz=np.zeros((1, n_q), dtype=mat_dtype),
        case_indices=np.zeros(1, dtype=np.int32),
        encoding_base=1,
        encoding_shift=0,
        n_q_points=n_q,
        n_tables=1,
        dim=3,
    )
    orbit_dev = GroupedOrbitDeviceData(
        canon_mats_T_dev=cla.to_device(queue, mats_t),
        case_inv_perm_dev=cla.to_device(queue, inv),
        case_fwd_perm_dev=cla.to_device(queue, fwd),
        mode_nmlz0_dev=cla.to_device(queue, np.ones(n_q, dtype=mat_dtype)),
        exterior_mode_nmlz_dev=cla.to_device(
            queue, np.zeros((1, n_q), dtype=mat_dtype)
        ),
    )
    gidx_dev = cla.to_device(queue, gather_idx)
    plan = List1CanonicalCSRPlan(
        n_active_boxes=n_tboxes,
        n_tboxes=n_tboxes,
        n_pairs=n_pairs,
        box_gather_idx_dev=gidx_dev,
        target_gather_idx_dev=gidx_dev,
        csr_starts_dev=cla.to_device(queue, starts),
        pair_sbox_dev=cla.to_device(queue, pair_sbox),
        pair_mat_id_dev=cla.to_device(queue, pair_mat),
        pair_case_dev=cla.to_device(queue, pair_case),
        pair_scale_dev=cla.to_device(queue, pair_scale),
        disp_source_factor_dev=None,
        target_ext_table_lev_dev=None,
        target_ext_scale_dev=None,
    )

    wrangler = SimpleNamespace()
    for tf in ("cpu", "gpu"):
        out_dev = cla.to_device(queue, init_pot.copy())
        res_dev, evt = execute_list1_loopy(
            wrangler=wrangler,
            queue=queue,
            orbit_data=orbit_data,
            orbit_dev=orbit_dev,
            plan=plan,
            mode_coefs=cla.to_device(queue, mode_coefs),
            out_pot=out_dev,
            transform=tf,
            accumulate=accumulate,
        )
        evt.wait()
        got = res_dev.get(queue=queue)
        rel_err = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1.0)
        assert rel_err < 1e-14, f"tf={tf} rel_err={rel_err:.3e}"

    exec_keys = list(getattr(wrangler, "_list1_canon_executors", {}).keys())
    assert any(
        k[0] == "list1_canon_csr" and k[1] == "local" and k[-1] == "gpu"
        for k in exec_keys
    )
    assert queue.context in plan._gpu_plan_cache
    assert not hasattr(wrangler, "_list1_canon_gpu_plans")


def test_round2_list1_edge_cases_and_safety(fp64_queue) -> None:
    """Verify zero-size pairs, in-place CSR updates, strided/offset views & no-op."""
    queue = fp64_queue

    # 1. Zero-size pair arrays with gpu_plan=None must not dereference .data
    n_tboxes, n_src, n_tgt = 3, 4, 4
    src_dev = cla.to_device(queue, np.ones((2, n_src), dtype=np.float64))
    t_dev = cla.to_device(queue, np.ones((1, n_src, n_tgt), dtype=np.float64))
    starts_zero = cla.to_device(queue, np.zeros(n_tboxes + 1, dtype=np.int32))
    empty_i32 = cla.empty(queue, (0,), dtype=np.int32)
    empty_f64 = cla.empty(queue, (0,), dtype=np.float64)
    u_zero = cla.to_device(queue, np.full((n_tboxes, n_tgt), 7.0, dtype=np.float64))
    evt = run_compressed_list1_csr(
        queue,
        src_dev,
        t_dev,
        starts_zero,
        empty_i32,
        empty_i32,
        empty_f64,
        u_zero,
        n_pairs=0,
        transform="gpu",
    )
    evt.wait()
    np.testing.assert_array_equal(u_zero.get(queue=queue), 0.0)

    # 2. Mutating CSR scale buffer in place with gpu_plan=None takes effect
    starts_1 = cla.to_device(queue, np.array([0, 0, 1], dtype=np.int32))
    sbox_1 = cla.to_device(queue, np.array([0], dtype=np.int32))
    cid_1 = cla.to_device(queue, np.array([0], dtype=np.int32))
    scale_1 = cla.to_device(queue, np.array([1.0], dtype=np.float64))
    u_mut = cla.empty(queue, (2, n_tgt), dtype=np.float64)
    run_compressed_list1_csr(
        queue,
        src_dev,
        t_dev,
        starts_1,
        sbox_1,
        cid_1,
        scale_1,
        u_mut,
        n_pairs=1,
        transform="gpu",
    ).wait()
    np.testing.assert_allclose(u_mut.get(queue=queue)[1], 4.0)

    scale_1.set(np.array([2.0], dtype=np.float64), queue=queue)
    run_compressed_list1_csr(
        queue,
        src_dev,
        t_dev,
        starts_1,
        sbox_1,
        cid_1,
        scale_1,
        u_mut,
        n_pairs=1,
        transform="gpu",
    ).wait()
    np.testing.assert_allclose(u_mut.get(queue=queue)[1], 8.0)

    # 3. Strided view backing[:, :1] and offset view backing[1:] with empty rows
    backing_s = cla.to_device(
        queue, np.array([[9.0, 99.0], [8.0, 88.0]], dtype=np.float64)
    )
    t_1col = cla.to_device(queue, np.ones((1, n_src, 1), dtype=np.float64))
    run_compressed_list1_csr(
        queue,
        src_dev,
        t_1col,
        starts_1,
        sbox_1,
        cid_1,
        scale_1,
        backing_s[:, :1],
        n_pairs=1,
        transform="gpu",
    ).wait()
    got_s = backing_s.get(queue=queue)
    np.testing.assert_allclose(got_s[:, 0], [0.0, 8.0])
    np.testing.assert_allclose(got_s[:, 1], [99.0, 88.0])

    backing_o = cla.to_device(
        queue,
        np.array([[77.0, 77.0], [5.0, 5.0], [6.0, 6.0]], dtype=np.float64),
    )
    t_2col = cla.to_device(queue, np.ones((1, n_src, 2), dtype=np.float64))
    run_compressed_list1_csr(
        queue,
        src_dev,
        t_2col,
        starts_1,
        sbox_1,
        cid_1,
        scale_1,
        backing_o[1:],
        n_pairs=1,
        transform="gpu",
    ).wait()
    got_o = backing_o.get(queue=queue)
    np.testing.assert_allclose(got_o[0], [77.0, 77.0])
    np.testing.assert_allclose(got_o[1], [0.0, 0.0])
    np.testing.assert_allclose(got_o[2], [8.0, 8.0])


# }}}


# {{{ 3. End-to-end PDE-conforming FMM CPU vs GPU __local parity across PDEs


@pytest.mark.parametrize(
    ("dim", "q_order", "level", "knl_name", "knl", "kextra", "out_knls"),
    [
        (2, 4, 2, "Laplace", sknl.LaplaceKernel(2), {}, None),
        (
            2,
            4,
            2,
            "Helmholtz",
            sknl.HelmholtzKernel(2, helmholtz_k_name="k"),
            {"k": 1.7},
            None,
        ),
        (3, 3, 2, "Laplace", sknl.LaplaceKernel(3), {}, None),
        (
            3,
            3,
            2,
            "Yukawa",
            sknl.YukawaKernel(3, yukawa_lambda_name="lam"),
            {"lam": 1.3},
            None,
        ),
        (
            3,
            3,
            2,
            "Laplace",
            sknl.LaplaceKernel(3),
            {},
            [
                sknl.LaplaceKernel(3),
                sknl.AxisTargetDerivative(0, sknl.LaplaceKernel(3)),
            ],
        ),
    ],
)
def test_end_to_end_pde_conforming_fmm_cpu_vs_local_gpu_parity(
    fp64_queue,
    shared_table_cache,
    _r2_geom_cache,
    monkeypatch,
    dim,
    q_order,
    level,
    knl_name,
    knl,
    kextra,
    out_knls,
) -> None:
    """End-to-end PDE-conforming FMM matches < 1e-13 between CPU & GPU local."""
    queue = fp64_queue
    ctx = queue.context
    q_w_host, tree, trav = _r2_geom_cache(dim, q_order, level)

    dtype = np.complex128 if knl.is_complex_valued else np.float64
    build_cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=12 if dim == 2 else 6,
        radial_quad_order=25 if dim == 2 else 11,
    )
    eval_knls = out_knls if out_knls is not None else [knl]
    leaf_level = int(tree.nlevels) - 1
    tables_arg = {}
    for ek in eval_knls:
        tbl = shared_table_cache(
            dim,
            repr(ek),
            q_order,
            source_box_level=leaf_level,
            root_extent=2.0,
            dtype=dtype,
            queue=queue,
            sumpy_knl=ek,
            build_config=build_cfg,
            **kextra,
        )
        tables_arg[repr(ek)] = tbl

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
        target_kernels=eval_knls,
    )

    rng = np.random.default_rng(2026)
    n_pts = int(tree.nsources)
    density = rng.standard_normal(n_pts)
    if dtype == np.complex128:
        density = (density + 1j * rng.standard_normal(n_pts)).astype(dtype)
    src_weights = cla.to_device(
        queue, np.ascontiguousarray(density * q_w_host, dtype=dtype)
    )
    mode_coefs = cla.to_device(
        queue, np.ascontiguousarray(density, dtype=dtype)
    )

    results = {}
    launched_by_tf: dict[str, list[str]] = {"cpu": [], "gpu": []}
    orig_launch = Schedule.launch

    for tf in ("cpu", "gpu"):
        launched = launched_by_tf[tf]

        def _record_launch(self, q, *args, _rec=launched, **kwargs):
            _rec.append(self.term.name)
            return orig_launch(self, q, *args, **kwargs)

        monkeypatch.setattr(Schedule, "launch", _record_launch)
        wrangler = FPNDSumpyExpansionWrangler(
            ti,
            queue,
            trav,
            dtype,
            lambda *_: 6 if dim == 3 else 8,
            tables_arg,
            q_order,
            kernel_extra_kwargs=kextra,
            pde_conforming=PDEConformingConfig(enabled=True, transform=tf),
        )
        assert wrangler._pde_conforming_engine is not None
        assert wrangler._pde_conforming_engine.ensure_ready()
        pot = drive_volume_fmm(
            trav,
            wrangler,
            src_weights,
            mode_coefs,
        )
        results[tf] = [p.get(queue=queue) for p in pot]

    assert any(
        name.startswith("pde_compressed_list1_local_gpu")
        for name in launched_by_tf["gpu"]
    ), f"Expected cooperative __local List-1 on GPU, saw {launched_by_tf['gpu']!r}"
    assert not any(
        name.startswith("pde_compressed_list1_csr")
        for name in launched_by_tf["gpu"]
    ), f"Unexpected ragged CSR fallback on GPU: {launched_by_tf['gpu']!r}"

    for k_idx, (p_cpu, p_gpu) in enumerate(
        zip(results["cpu"], results["gpu"], strict=True)
    ):
        rel_err = np.linalg.norm(p_cpu - p_gpu) / max(np.linalg.norm(p_cpu), 1.0)
        assert rel_err < 1e-13, (
            f"kernel {k_idx} CPU vs GPU __local rel_err={rel_err:.3e}"
        )


# }}}


# {{{ 4. Local PoCL CPU microbenchmark sanity check (zero regression)


def test_pocl_cpu_expand_reduction_faster_than_unexpanded(fp64_queue) -> None:
    """Unified CPU ``expand_reduction`` matches unexpanded reduction (< 1e-14).

    Set ``VOLUMENTIAL_RUN_TIMING_TESTS=1`` on an OpenCL CPU device to also
    enforce the wall-clock speedup assertion.
    """
    queue = fp64_queue
    rng = np.random.default_rng(99)

    n_tboxes, n_src, n_tgt, n_cases, deg = 256, 64, 64, 9, 9
    n_pairs = n_tboxes * deg
    src_dev = cla.to_device(queue, rng.standard_normal((n_tboxes, n_src)))
    t_dev = cla.to_device(queue, rng.standard_normal((n_cases, n_src, n_tgt)))
    starts = np.arange(0, n_pairs + 1, deg, dtype=np.int32)
    starts_dev = cla.to_device(queue, starts)
    sbox_dev = cla.to_device(
        queue, rng.integers(0, n_tboxes, size=n_pairs, dtype=np.int32)
    )
    cid_dev = cla.to_device(
        queue, rng.integers(0, n_cases, size=n_pairs, dtype=np.int32)
    )
    scale_dev = cla.to_device(queue, rng.standard_normal(n_pairs))
    u_fast = cla.empty(queue, (n_tboxes, n_tgt), dtype=np.float64)
    u_naive = cla.empty(queue, (n_tboxes, n_tgt), dtype=np.float64)

    sched_fast = pde_compressed_list1_csr_schedule("cpu")
    sched_naive = Schedule(pde_compressed_list1_csr, target="opencl").on_groups(
        pde_compressed_list1_csr.ti
    )

    kw_base = {
        "n_src": n_src,
        "n_tgt": n_tgt,
        "src_l2": src_dev,
        "T_cases_T": t_dev,
        "pair_sbox": Rows(sbox_dev, offsets=starts_dev),
        "pair_case_idx": Rows(cid_dev, offsets=starts_dev),
        "pair_scale": Rows(scale_dev, offsets=starts_dev),
    }

    sched_fast.launch(queue, u_H=u_fast, **kw_base).wait()
    sched_naive.launch(queue, u_H=u_naive, **kw_base).wait()

    rel_err = np.linalg.norm(u_fast.get() - u_naive.get()) / max(
        np.linalg.norm(u_naive.get()), 1.0
    )
    assert rel_err < 1e-14

    if (
        os.environ.get("VOLUMENTIAL_RUN_TIMING_TESTS") == "1"
        and bool(queue.device.type & cl.device_type.CPU)
    ):
        t0 = time.perf_counter()
        for _ in range(3):
            sched_fast.launch(queue, u_H=u_fast, **kw_base).wait()
        t_fast = (time.perf_counter() - t0) / 3

        t0 = time.perf_counter()
        for _ in range(3):
            sched_naive.launch(queue, u_H=u_naive, **kw_base).wait()
        t_naive = (time.perf_counter() - t0) / 3

        assert t_fast < t_naive, (
            f"Expected expand_reduction CPU ({t_fast * 1e3:.2f} ms) "
            f"< naive ({t_naive * 1e3:.2f} ms)"
        )


def test_wave4_pde_compressed_list1_gpu_tiled_large_3d_parity(
    fp64_queue,
) -> None:
    """Wave-4 register-tiled GPU List 1 handles unbounded 3D bases (< 1e-13)."""
    from volumential.fmm.pde_conforming.kernels import (
        build_pde_list1_cpu_plan,
        pde_compressed_list1_gpu_tiled_schedule,
    )

    queue = fp64_queue
    rng = np.random.default_rng(2026)

    # Verify codegen has zero __local, zero barriers, coalesced T_cases_T reads.
    rep = loopty_inspect(
        pde_compressed_list1_gpu_tiled_schedule(8, 64).specialize(
            {"T_val": np.float64}
        )
    )
    assert rep.local_mem_bytes == 0
    assert "T_cases_T[" in rep.code
    assert "reqd_work_group_size(64, 1, 1)" in rep.code

    # Large 3D q=6/q=8-sized stencils (exceeding local_gpu's 144/64 cap)
    # with empty boxes + remainder boxes + shared-stencil interior buckets.
    for dtype, tile_b, n_src, n_tgt in (
        (np.float64, 8, 208, 196),
        (np.complex128, 4, 160, 140),
    ):
        n_tboxes = 35  # 32 interior (groups of 8 or 4), 2 rem, 1 empty
        n_active = 40
        n_cases = 12
        starts = [0]
        sbox_l: list[int] = []
        cid_l: list[int] = []
        scale_l: list[complex | float] = []
        shared_cids = [0, 3, 5, 7, 2, 11, 4]
        for ti in range(n_tboxes):
            if ti == 0:
                starts.append(starts[-1])
                continue
            cids = shared_cids if ti <= 32 else [1, 2, 3]
            for c in cids:
                sbox_l.append(int(rng.integers(0, n_active)))
                cid_l.append(c)
                val = rng.standard_normal()
                if np.issubdtype(dtype, np.complexfloating):
                    val = val + 1j * rng.standard_normal()
                scale_l.append(val)
            starts.append(len(sbox_l))

        starts_h = np.asarray(starts, dtype=np.int32)
        sbox_h = np.asarray(sbox_l, dtype=np.int32)
        cid_h = np.asarray(cid_l, dtype=np.int32)
        scale_h = np.asarray(scale_l, dtype=dtype)

        def _rand(shape, dt=dtype):
            if np.issubdtype(dt, np.complexfloating):
                return (
                    rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
                ).astype(dt)
            return rng.standard_normal(shape).astype(dt)

        src_h = _rand((n_active, n_src))
        t_h = _rand((n_cases, n_src, n_tgt))
        plan = build_pde_list1_cpu_plan(
            queue, starts_h, sbox_h, cid_h, scale_h, tile_b=tile_b
        )
        assert plan is not None and plan.buckets and plan.has_empty_boxes
        assert plan.rem_tbox_idx_dev is not None

        u_gpu = cla.to_device(queue, np.full((n_tboxes, n_tgt), 99.0, dtype=dtype))
        u_cpu = cla.empty(queue, (n_tboxes, n_tgt), dtype=dtype)
        kw = {
            "src_l2_dev": cla.to_device(queue, src_h),
            "T_cases_T_dev": cla.to_device(queue, t_h),
            "csr_starts_dev": cla.to_device(queue, starts_h),
            "pair_sbox_dev": cla.to_device(queue, sbox_h),
            "pair_case_idx_dev": cla.to_device(queue, cid_h),
            "pair_scale_dev": cla.to_device(queue, scale_h),
            "n_pairs": len(sbox_l),
            "cpu_plan": plan,
        }
        run_compressed_list1_csr(queue, u_H_dev=u_gpu, transform="gpu", **kw).wait()
        run_compressed_list1_csr(queue, u_H_dev=u_cpu, transform="cpu", **kw).wait()
        got_gpu = u_gpu.get(queue=queue)
        got_cpu = u_cpu.get(queue=queue)
        np.testing.assert_array_equal(got_gpu[0], 0.0)
        rel_err = np.linalg.norm(got_gpu - got_cpu) / np.linalg.norm(got_cpu)
        assert rel_err < 1e-13, f"dtype={dtype} rel_err={rel_err:.3e}"


def test_wave4_dmk_multistage_order_and_last_axis_gpu_parity(
    fp64_queue,
) -> None:
    """Wave-4 multi-stage order picks ``fwd`` for ``s6_eval`` & matches CPU."""
    from volumential._runtime.tensor_ops import (
        _choose_multistage_contract_order,
        contract_axis,
        tensor_contract_nd,
    )

    assert _choose_multistage_contract_order((30, 30, 30), (8, 8, 8)) == "fwd"
    assert _choose_multistage_contract_order((12, 12, 12), (8, 8, 8)) == "fwd"
    assert _choose_multistage_contract_order((8, 8, 8), (30, 30, 30)) == "rev"
    assert _choose_multistage_contract_order((13, 13, 7), (9, 9, 9)) == "fwd"
    assert _choose_multistage_contract_order((9, 9, 9), (13, 13, 7)) == "rev"

    queue = fp64_queue
    rng = np.random.default_rng(123)

    # Test inner_size == 1 GPU cooperative __local path on s4_pw2p & s6_eval shapes
    for outer_n, n_in, n_out, x_dt, m_dt, o_dt, accum in (
        (160, 7, 9, np.complex128, np.complex128, np.float64, False),
        (160, 9, 12, np.complex128, np.complex128, np.float64, True),
        (128, 26, 30, np.complex128, np.complex128, np.float64, False),
        (128, 30, 8, np.float64, np.float64, np.float64, False),
    ):
        def _mk(shape, dt):
            if np.issubdtype(dt, np.complexfloating):
                return (
                    rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
                ).astype(dt)
            return rng.standard_normal(shape).astype(dt)

        x_h = _mk((outer_n, n_in, 1), x_dt)
        m_h = _mk((n_out, n_in), m_dt)
        init_h = _mk((outer_n, n_out, 1), o_dt) if accum else None
        out_gpu_in = cla.to_device(queue, init_h.copy()) if accum else None
        out_cpu_in = cla.to_device(queue, init_h.copy()) if accum else None
        res_gpu, ev_g = contract_axis(
            queue,
            cla.to_device(queue, x_h),
            cla.to_device(queue, m_h),
            outer_n,
            n_in,
            n_out,
            1,
            out_dev=out_gpu_in,
            out_dtype=o_dt,
            accumulate=accum,
            transform="gpu",
        )
        res_cpu, ev_c = contract_axis(
            queue,
            cla.to_device(queue, x_h),
            cla.to_device(queue, m_h),
            outer_n,
            n_in,
            n_out,
            1,
            out_dev=out_cpu_in,
            out_dtype=o_dt,
            accumulate=accum,
            transform="cpu",
        )
        ev_g.wait()
        ev_c.wait()
        got_g = res_gpu.get(queue=queue)
        got_c = res_cpu.get(queue=queue)
        rel_err = np.linalg.norm(got_g - got_c) / np.linalg.norm(got_c)
        assert rel_err < 1e-13, f"({n_in}->{n_out}) rel_err={rel_err:.3e}"

    # Full 3D multi-stage s4_pw2p & s6_eval CPU vs GPU parity
    x_pw = (
        rng.standard_normal((4, 13, 13, 7))
        + 1j * rng.standard_normal((4, 13, 13, 7))
    ).astype(np.complex128)
    mats_pw = [
        (rng.standard_normal((9, s)) + 1j * rng.standard_normal((9, s))).astype(
            np.complex128
        )
        for s in (13, 13, 7)
    ]
    g_pw, ev1 = tensor_contract_nd(
        queue, x_pw, mats_pw, out_dtype=np.float64, transform="gpu"
    )
    c_pw, ev2 = tensor_contract_nd(
        queue, x_pw, mats_pw, out_dtype=np.float64, transform="cpu"
    )
    ev1.wait()
    ev2.wait()
    assert (
        np.linalg.norm(g_pw.get() - c_pw.get()) / np.linalg.norm(c_pw.get()) < 1e-13
    )

    x_s6 = rng.standard_normal((4, 12, 12, 12)).astype(np.float64)
    mats_s6 = [rng.standard_normal((8, 12)).astype(np.float64) for _ in range(3)]
    g_s6, ev3 = tensor_contract_nd(queue, x_s6, mats_s6, transform="gpu")
    c_s6, ev4 = tensor_contract_nd(queue, x_s6, mats_s6, transform="cpu")
    ev3.wait()
    ev4.wait()
    assert (
        np.linalg.norm(g_s6.get() - c_s6.get()) / np.linalg.norm(c_s6.get()) < 1e-13
    )


# }}}


# {{{ 7. Wave-5: 2D GPU List-1 GEMM, parity-block GPU GEMM, bucket coalescing


@pytest.mark.parametrize(
    ("dtype", "tile_b", "n_src"),
    [(np.float64, 24, 32), (np.float64, 24, 37), (np.complex128, 12, 37)],
)
def test_pde_compressed_list1_gpu_tiled_wide_matches_reference(
    fp64_queue, dtype, tile_b, n_src
) -> None:
    """Wide register-tiled GPU List-1 (24-box f64 / 12-box c128) matches NumPy."""
    from volumential.fmm.pde_conforming.kernels import (
        build_pde_list1_cpu_plan,
        run_compressed_list1_csr,
    )

    queue = fp64_queue
    seed = 5050 + int(n_src) + (1 if dtype == np.complex128 else 0)
    rng = np.random.default_rng(seed)

    n_active = 96
    n_tgt = 140
    n_cases = 13
    # 2 full tiles + 3 remainder + 2 empty boxes
    patterns: list[list[int]] = [[0, 2, 5, 7, 11] for _ in range(2 * tile_b)]
    patterns.extend([[1, 3, 4], [2, 6], [0, 9, 12], [], []])
    n_tboxes = len(patterns)
    starts = np.zeros(n_tboxes + 1, dtype=np.int32)
    cids_list: list[int] = []
    for i, pat in enumerate(patterns):
        cids_list.extend(pat)
        starts[i + 1] = len(cids_list)
    n_pairs = len(cids_list)
    pair_cid = np.asarray(cids_list, dtype=np.int32)
    pair_sbox = rng.integers(0, n_active, size=n_pairs, dtype=np.int32)

    def _rand(shape):
        arr = rng.standard_normal(shape)
        if dtype == np.complex128:
            arr = arr + 1j * rng.standard_normal(shape)
        return arr.astype(dtype)

    src_l2 = _rand((n_active, n_src))
    t_cases_t = _rand((n_cases, n_src, n_tgt))
    pair_scale = _rand((n_pairs,))

    ref = np.zeros((n_tboxes, n_tgt), dtype=dtype)
    for ti in range(n_tboxes):
        for p in range(starts[ti], starts[ti + 1]):
            ref[ti] += pair_scale[p] * (
                src_l2[pair_sbox[p]] @ t_cases_t[pair_cid[p]]
            )

    tiled_plan = build_pde_list1_cpu_plan(
        queue, starts, pair_sbox, pair_cid, pair_scale, tile_b=tile_b
    )
    assert tiled_plan is not None

    u_h_dev = cla.to_device(queue, _rand((n_tboxes, n_tgt)))
    evt = run_compressed_list1_csr(
        queue,
        cla.to_device(queue, src_l2),
        cla.to_device(queue, t_cases_t),
        cla.to_device(queue, starts),
        cla.to_device(queue, pair_sbox),
        cla.to_device(queue, pair_cid),
        cla.to_device(queue, pair_scale),
        u_h_dev,
        n_pairs=n_pairs,
        cpu_plan=tiled_plan,
        transform="gpu",
    )
    evt.wait()
    got = u_h_dev.get(queue=queue)
    rel_err = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1.0)
    assert rel_err < 1e-13, f"dtype={dtype} n_src={n_src} rel_err={rel_err:.3e}"


@pytest.mark.parametrize(
    ("dtype", "mode"),
    [
        (np.float64, "plain"),
        (np.float64, "accum"),
        (np.complex128, "accum"),
        (np.complex128, "box_scale"),
    ],
)
def test_pde_parity_block_gemm_gpu_matches_reference(
    fp64_queue, dtype, mode
) -> None:
    """Coalesced GPU parity-block GEMM matches NumPy on full + remainder boxes."""
    from volumential.fmm.pde_conforming.basis import _pack_parity_matrix
    from volumential.fmm.pde_conforming.kernels import run_parity_matvec

    queue = fp64_queue
    rng = np.random.default_rng(7070 if dtype == np.float64 else 8080)

    n_par = 8
    n_oct = 27
    n_out = n_par * n_oct
    n_in = 132
    n_boxes = 37  # non-multiple of tile_b=8/16 to exercise remainder fallback

    def _rand(shape):
        arr = rng.standard_normal(shape)
        if dtype == np.complex128:
            arr = arr + 1j * rng.standard_normal(shape)
        return arr.astype(dtype)

    mat = np.zeros((n_out, n_in), dtype=dtype)
    for s in range(n_par):
        cols = np.arange(s, n_in, n_par)
        mat[s * n_oct : (s + 1) * n_oct, cols] = _rand((n_oct, cols.size))
    # Also include an all-zero row (e.g. odd-q coordinate-plane node)
    mat[n_oct, :] = 0.0

    pmat = _pack_parity_matrix(queue, mat, tol=0.0, n_par_blocks=n_par)
    assert pmat.block_mat_t_dev is not None
    assert pmat.block_col_idx_dev is not None

    x = _rand((n_boxes + 5, n_in))
    src_idx = rng.permutation(n_boxes + 5)[:n_boxes].astype(np.int32)
    dst_idx = rng.permutation(n_boxes + 3)[:n_boxes].astype(np.int32)
    init_out = _rand((n_boxes + 3, n_out))
    box_scale = _rand((n_boxes,))

    ref = init_out.copy()
    prod = x[src_idx] @ mat.T
    if mode == "plain":
        ref[dst_idx] = prod
    elif mode == "accum":
        ref[dst_idx] += prod
    else:
        ref[dst_idx] = box_scale[:, None] * prod

    out_dev = cla.to_device(queue, init_out)
    evt = run_parity_matvec(
        queue,
        cla.to_device(queue, x),
        pmat,
        out_dev,
        src_idx_dev=cla.to_device(queue, src_idx),
        dst_idx_dev=cla.to_device(queue, dst_idx),
        box_scale_dev=(
            cla.to_device(queue, box_scale) if mode == "box_scale" else None
        ),
        accumulate=(mode == "accum"),
        transform="gpu",
    )
    evt.wait()
    got = out_dev.get(queue=queue)
    rel_err = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1.0)
    assert rel_err < 1e-13, f"dtype={dtype} mode={mode} rel_err={rel_err:.3e}"


def test_degree_bucket_coalescing_and_3d_rev_local_t1() -> None:
    """Small GPU degree buckets coalesce and 3D rev GPU keeps t1 in __local__."""
    from loopty import emit_code

    from volumential._runtime.schedule import compute_degree_bucket_edges
    from volumential._runtime.tensor_ops import fused_tensor_contract_schedule

    # Uniform 2D L=8 tree: 4 corners (deg 4), 1016 edges (deg 6), 64516 interior
    counts_2d = np.array([9] * 64516 + [6] * 1016 + [4] * 4, dtype=np.int32)
    assert compute_degree_bucket_edges(
        counts_2d, max_pad_fraction=0.125, min_bucket_boxes=64
    ) == [(4, 9)]

    # 3D reverse fused GPU schedule for (9,9,9)->(13,13,7) puts t1 in __local
    sched = fused_tensor_contract_schedule(
        3,
        (9, 9, 9),
        (13, 13, 7),
        x_dtype=np.float64,
        mat_dtype=np.complex128,
        out_dtype=np.complex128,
        transform_kind="gpu",
        local_mem_budget=32768,
    )
    assert sched is not None
    code = emit_code(sched)
    assert "__local cdouble_t t0_window[" in code
    assert "__local cdouble_t t1_window[" in code
    assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") == 1


# }}}
