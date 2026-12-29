# SPDX-License-Identifier: MIT
"""Wave-8a tests: Adaptive orbit-level low-rank SVD for 3D ``sumpy_pde`` List-1.

Verifies:
1. ``PDEConformingConfig`` validation for ``list1_svd_tol`` and
   ``list1_svd_rank_ratio``.
2. Complete Loopty obligation discharge (``0 REFUTED``), fast tracing
   (``< 2 s``), zero dynamic private indexing, and zero cost-model warnings on
   ``pde_list1_svd_project`` and ``pde_list1_svd_reconstruct`` across CPU/GPU
   and ``float64``/``complex128`` schedules.
3. Exact parity (``< 1e-13``) of the two-stage SVD kernels in both resident
   and double-buffered streamed (``loopty.stream_batches``) modes, including
   multi-round duplicate ``(tbox, case_id)`` steps, hybrid dense+SVD mixes,
   rank-0 cases, and rank-1 displacement accumulation.
4. Orbit-level single-SVD factorization invariant (one SVD per canonical
   off-diagonal orbit, self case stays dense) and real FLOP & byte reduction
   on 3D edge and corner cases.
5. End-to-end 3D ``q=6, 8, 10`` Laplace (``float64``) and Helmholtz
   (``complex128``) FMM numerical parity (``< 1e-11`` rel L2) vs dense List-1
   across resident and streamed paths.
"""

from __future__ import annotations

import re
import time
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, decided_facts, emit_code
from loopty.perf.tools import assert_perf_budget

import pyopencl as cl
import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sknl

from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm.pde_conforming.basis import _build_1d_gl_to_cheb
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_conforming.engine import (
    _factorize_orbit_low_rank,
    _project_orbit_cases,
)
from volumential.fmm.pde_conforming.kernels import (
    PDEList1SVDFactors,
    build_pde_list1_stream_plan,
    pde_list1_svd_project,
    pde_list1_svd_project_schedule,
    pde_list1_svd_reconstruct,
    pde_list1_svd_reconstruct_schedule,
    run_resident_hybrid_list1,
    run_streamed_list1,
)
from volumential.fmm.sumpy import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
)
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


def _rand_arr(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    """Return a contiguous random float64 or complex128 array."""
    arr = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        arr = arr + 1j * rng.standard_normal(shape)
    return np.ascontiguousarray(arr, dtype=dtype)


def _list1_pair_flops(eng) -> tuple[int, int]:
    """Return ``(dense_flops, effective_flops)`` for target kernel 0 List-1 pairs."""
    st = eng._target_states[0]
    n_src = int(eng.n_src)
    n_tgt = int(eng.n_tgt_H)
    dense_per_pair = 2 * n_src * n_tgt
    if st.svd_factors is None or st.stream_plan is None:
        total_dense = int(st.plan.n_pairs) * dense_per_pair
        return total_dense, total_dense
    ranks = st.svd_factors.ranks
    total_dense = 0
    total_eff = 0
    for step in st.stream_plan.steps:
        np_step = int(step.n_pairs)
        total_dense += np_step * dense_per_pair
        if step.case_id in ranks:
            r_c = int(ranks[step.case_id])
            total_eff += np_step * (2 * r_c * (n_src + n_tgt))
        else:
            total_eff += np_step * dense_per_pair
    return total_dense, total_eff


@pytest.fixture(scope="module")
def _wave8_cl_queue():
    """Shared fp64 OpenCL context and command queue for Wave-8a tests."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


@pytest.fixture(scope="module")
def _wave8_3d_geom(_wave8_cl_queue):
    """Module-scoped cache of 3D nlevels=2 mesh and traversal per ``q_order``."""
    ctx, queue = _wave8_cl_queue
    cache: dict[int, tuple[np.ndarray, np.ndarray, object]] = {}

    def _get(q_order: int):
        q_i = int(q_order)
        if q_i not in cache:
            mesh = MeshGen3D(q_i, 2, a=-0.5, b=0.5, queue=queue)
            q_pts, q_w, _tree, trav = build_geometry_info(
                ctx, queue, 3, q_i, mesh, a=-0.5, b=0.5
            )
            pts = np.stack([q_pts[d].get(queue=queue) for d in range(3)], axis=0)
            q_weights = q_w.get(queue=queue)
            cache[q_i] = (pts, q_weights, trav)
        return cache[q_i]

    return _get


@pytest.fixture(scope="module")
def _wave8_3d_tables(tmp_path_factory, _wave8_cl_queue):
    """Module-scoped cache of 3D q=6,8,10 Laplace & Helmholtz tables."""
    _ctx, queue = _wave8_cl_queue
    root_dir = tmp_path_factory.mktemp("wave8_svd_tables")
    cache: dict[tuple[str, int], object] = {}

    def _get(knl_name: str, q_order: int):
        key = (knl_name, int(q_order))
        if key in cache:
            return cache[key]
        if knl_name == "laplace3d":
            knl = sknl.LaplaceKernel(3)
            dtype = np.float64
            kextra: dict[str, object] = {}
            tm = NearFieldInteractionTableManager(
                str(root_dir / f"lap3d_q{q_order}.sqlite"),
                root_extent=1.0,
                dtype=dtype,
                queue=queue,
                progress_bar=False,
            )
            tbl, _ = tm.get_table(
                3,
                "Laplace",
                q_order=q_order,
                sumpy_knl=knl,
                source_box_level=1,
                queue=queue,
                builder="identity",
            )
        else:
            knl = sknl.HelmholtzKernel(3, helmholtz_k_name="k")
            dtype = np.complex128
            kextra = {"k": 1.2}
            tm = NearFieldInteractionTableManager(
                str(root_dir / f"helm3d_q{q_order}.sqlite"),
                root_extent=1.0,
                dtype=dtype,
                queue=queue,
                progress_bar=False,
            )
            # Lightweight quadrature builds 3D Helmholtz tables quickly while
            # exercising exact algebraic SVD vs dense parity on the same table.
            build_cfg = DuffyBuildConfig(
                radial_rule="tanh-sinh-fast",
                regular_quad_order=2,
                radial_quad_order=3,
            )
            tbl, _ = tm.get_table(
                3,
                repr(knl),
                q_order=q_order,
                sumpy_knl=knl,
                source_box_level=1,
                queue=queue,
                build_config=build_cfg,
                **kextra,
            )
        cache[key] = (knl, dtype, kextra, tbl)
        return cache[key]

    return _get


# {{{ 1. Config validation & Loopty static verification


def test_list1_svd_config_validation() -> None:
    """Validate ``list1_svd_tol`` and ``list1_svd_rank_ratio`` validation."""
    default_cfg = PDEConformingConfig()
    assert default_cfg.list1_svd_tol == 1e-12
    assert default_cfg.list1_svd_rank_ratio == 0.65

    assert PDEConformingConfig(list1_svd_tol=None).list1_svd_tol is None
    assert PDEConformingConfig(list1_svd_tol=1e-10).list1_svd_tol == 1e-10
    assert PDEConformingConfig(list1_svd_rank_ratio=0.5).list1_svd_rank_ratio == 0.5
    assert PDEConformingConfig(list1_svd_rank_ratio=1.0).list1_svd_rank_ratio == 1.0

    for bad_type in (True, "1e-12"):
        with pytest.raises(TypeError, match="list1_svd_tol"):
            PDEConformingConfig(list1_svd_tol=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="list1_svd_rank_ratio"):
            PDEConformingConfig(list1_svd_rank_ratio=bad_type)  # type: ignore[arg-type]

    for bad_tol in (0.0, -1e-12, 1.0, 2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="list1_svd_tol"):
            PDEConformingConfig(list1_svd_tol=bad_tol)

    for bad_ratio in (0.0, -0.1, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="list1_svd_rank_ratio"):
            PDEConformingConfig(list1_svd_rank_ratio=bad_ratio)


def test_svd_loopty_obligations_tracing_and_cost_model() -> None:
    """Verify 0 REFUTED obligations, < 2s tracing, zero spills, and 0 warnings."""
    oracle = IslOracle()
    dyn_y = re.compile(r"\by\[[^\]]*\bbi(?:0|_out)?\b")

    for kern in (pde_list1_svd_project, pde_list1_svd_reconstruct):
        tfacts = decided_facts(kern.term)
        assert tfacts
        for fact in tfacts:
            assert fact.status is not Status.REFUTED, fact
            if fact.status is Status.ASSUMED:
                verdict = oracle.decide(fact.term)
                assert verdict.ok, f"{kern.term.name}: {fact} -> {verdict}"

    pde_list1_svd_project_schedule.cache_clear()
    pde_list1_svd_reconstruct_schedule.cache_clear()

    cpu_configs = [
        (1, np.float64),
        (4, np.float64),
        (1, np.complex128),
        (4, np.complex128),
    ]
    for tb, dt in cpu_configs:
        for sched_fn in (
            pde_list1_svd_project_schedule,
            pde_list1_svd_reconstruct_schedule,
        ):
            t0 = time.perf_counter()
            sched = sched_fn("cpu", tb, val_dtype=dt)
            elapsed = time.perf_counter() - t0
            assert elapsed < 2.0, f"CPU schedule tracing took {elapsed:.2f}s"
            assert sched.buildable == (True, ""), sched.buildable
            sfacts = sched.facts()
            assert sfacts
            for fact in sfacts:
                assert fact.status is not Status.REFUTED, fact
                if fact.kind == "assumption":
                    assert fact.status is Status.ASSUMED, fact
                else:
                    assert fact.status is Status.DECIDED, fact
            code = emit_code(sched)
            assert not [ln for ln in code.splitlines() if dyn_y.search(ln)], code

    gpu_configs = [
        (8, 64, np.float64, 64, 40.0),
        (8, 128, np.float64, 64, 40.0),
        (16, 128, np.float64, 128, 25.0),
        (4, 64, np.complex128, 64, 40.0),
        (4, 128, np.complex128, 64, 40.0),
        (8, 128, np.complex128, 128, 30.0),
        (16, 128, np.float32, 64, 30.0),
        (8, 128, np.complex64, 64, 40.0),
    ]
    hints = {
        "n_g": 128,
        "n_src": 784,
        "n_rank": 192,
        "n_tgt": 676,
        "n_tboxes": 3072,
        "n_active_boxes": 3072,
    }
    for tb, wg, dt, max_priv, min_occ in gpu_configs:
        for sched_fn in (
            pde_list1_svd_project_schedule,
            pde_list1_svd_reconstruct_schedule,
        ):
            t0 = time.perf_counter()
            sched = sched_fn("gpu", tb, wg, val_dtype=dt)
            elapsed = time.perf_counter() - t0
            assert elapsed < 2.0, f"GPU schedule tracing took {elapsed:.2f}s"
            assert sched.buildable == (True, ""), sched.buildable
            for fact in sched.facts():
                assert fact.status is not Status.REFUTED, fact
                if fact.kind == "assumption":
                    assert fact.status is Status.ASSUMED, fact
                else:
                    assert fact.status is Status.DECIDED, fact
            code = emit_code(sched)
            assert not [ln for ln in code.splitlines() if dyn_y.search(ln)], code
            rep = assert_perf_budget(
                sched,
                device="generic_gpu",
                shape_hints=hints,
                max_local_bytes=0,
                max_private_bytes=max_priv,
                min_occupancy_pct=min_occ,
                max_strided_reads=0,
                max_strided_writes=0,
                max_barriers=0,
                allow_warnings=False,
            )
            high_warns = [w for w in rep.warnings if w.severity == "high"]
            assert not high_warns, rep.warnings


# }}}


# {{{ 2. Direct two-stage Loopty SVD kernel parity (resident & streamed)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("with_duplicate_tbox_cases", [False, True])
def test_svd_two_stage_kernels_resident_and_streamed_parity(
    dtype, with_duplicate_tbox_cases: bool
) -> None:
    """Two-stage SVD kernels match NumPy < 1e-13 across CPU/GPU paths."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(8010 if dtype == np.float64 else 8011)

    n_active = 53
    n_tboxes = 47  # Prime so never divisible by tile_b=4 or 8
    n_src = 73
    n_tgt = 89
    n_cases = 6

    counts = rng.choice([0, 1, 3, 5, 6], size=n_tboxes).astype(np.int32)
    counts[0] = 0
    counts[1] = 6
    starts = np.zeros(n_tboxes + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])
    n_pairs = int(starts[-1])

    pair_sbox = rng.integers(0, n_active, size=n_pairs, dtype=np.int32)
    if with_duplicate_tbox_cases:
        pair_cid = rng.integers(0, n_cases, size=n_pairs, dtype=np.int32)
        pair_cid[starts[1] : starts[1] + 4] = 2
    else:
        cids_list: list[int] = []
        for ti in range(n_tboxes):
            cids_list.extend(
                rng.choice(n_cases, size=int(counts[ti]), replace=False).tolist()
            )
        pair_cid = np.asarray(cids_list, dtype=np.int32)

    pair_scale = _rand_arr(rng, (n_pairs,), dtype)
    src_l2 = _rand_arr(rng, (n_active, n_src), dtype)
    box_disp = _rand_arr(rng, (n_active,), dtype)

    # Hybrid mix: cases 0, 1 stay dense; cases 2, 3, 4 are low-rank; case 5 is rank-0
    dense_host: dict[int, np.ndarray] = {
        0: _rand_arr(rng, (n_src, n_tgt), dtype),
        1: _rand_arr(rng, (n_src, n_tgt), dtype),
    }
    svd_ranks = {2: 19, 3: 31, 4: 11, 5: 0}
    svd_host: dict[int, tuple[np.ndarray, np.ndarray]] = {
        cid: (
            _rand_arr(rng, (n_src, r), dtype),
            _rand_arr(rng, (r, n_tgt), dtype),
        )
        for cid, r in svd_ranks.items()
    }
    t_full: dict[int, np.ndarray] = {
        **dense_host,
        **{cid: u @ v for cid, (u, v) in svd_host.items()},
    }

    ref = np.zeros((n_tboxes, n_tgt), dtype=dtype)
    for ti in range(n_tboxes):
        for p in range(starts[ti], starts[ti + 1]):
            ref[ti] += pair_scale[p] * (
                src_l2[pair_sbox[p]] @ t_full[int(pair_cid[p])]
            )
            ref[ti, 0] += box_disp[pair_sbox[p]]

    src_dev = cla.to_device(queue, src_l2)
    disp_dev = cla.to_device(queue, box_disp)
    starts_dev = cla.to_device(queue, starts)
    sbox_dev = cla.to_device(queue, pair_sbox)

    dense_dev = {cid: cla.to_device(queue, mat) for cid, mat in dense_host.items()}
    svd_dev = {
        cid: (cla.to_device(queue, u), cla.to_device(queue, v))
        for cid, (u, v) in svd_host.items()
    }
    factors_host = PDEList1SVDFactors(
        ranks=svd_ranks,
        factors_host=svd_host,
        dense_case_ids=frozenset(dense_host.keys()),
        n_src=n_src,
        n_tgt=n_tgt,
    )
    factors_dev = PDEList1SVDFactors(
        ranks=svd_ranks,
        factors_dev=svd_dev,
        dense_case_ids=frozenset(dense_host.keys()),
        n_src=n_src,
        n_tgt=n_tgt,
    )

    plan_cpu = build_pde_list1_stream_plan(
        queue, starts, pair_sbox, pair_cid, pair_scale, tile_b=4
    )
    plan_gpu = build_pde_list1_stream_plan(
        queue, starts, pair_sbox, pair_cid, pair_scale, tile_b=8
    )

    for mode, tf, splan, use_pad in (
        ("resident", "cpu", plan_cpu, True),
        ("resident", "gpu", plan_gpu, True),
        ("streamed", "cpu", plan_cpu, True),
        ("streamed", "gpu", plan_gpu, True),
        ("streamed", "gpu", plan_gpu, False),
    ):
        nrows = n_tboxes + (splan.pad_rows if use_pad else 0)
        u_full = cla.to_device(queue, _rand_arr(rng, (nrows, n_tgt), dtype))
        if mode == "resident":
            evt = run_resident_hybrid_list1(
                queue,
                src_dev,
                dense_dev,
                splan,
                u_full,
                svd_factors=factors_dev,
                box_disp_mass_dev=disp_dev,
                csr_starts_dev=starts_dev,
                pair_sbox_dev=sbox_dev,
                n_pairs=n_pairs,
                transform=tf,
            )
        else:
            evt = run_streamed_list1(
                queue,
                src_dev,
                dense_host,
                splan,
                u_full,
                svd_factors=factors_host,
                box_disp_mass_dev=disp_dev,
                csr_starts_dev=starts_dev,
                pair_sbox_dev=sbox_dev,
                n_pairs=n_pairs,
                transform=tf,
            )
        evt.wait()
        got = u_full[:n_tboxes].get(queue=queue)
        err = float(np.linalg.norm(got - ref)) / max(float(np.linalg.norm(ref)), 1.0)
        assert err < 1e-13, f"{mode}/{tf}/pad={use_pad} rel_err={err:.3e}"


# }}}


# {{{ 3. Orbit-level single-SVD invariant & real 3D FLOP/byte reduction


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_orbit_svd_single_factorization_and_self_stays_dense(dtype) -> None:
    """Each canonical off-diagonal orbit factorizes once; self stays dense."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    dt = np.dtype(dtype)
    rng = np.random.default_rng(8020 if dt == np.float64 else 8021)

    n_q, n_src, n_tgt = 128, 100, 96
    c_to_tbl = rng.permutation(n_q).astype(np.int64)
    sw_tbl = rng.uniform(0.2, 1.5, size=(n_q,)).astype(np.float64)

    # Orbit 0: self (low-rank on purpose, MUST STILL STAY DENSE!)
    # Orbit 1: low-rank off-diagonal (rank 18, 4 members) -> MUST COMPRESS!
    # Orbit 2: full-rank off-diagonal (3 members) -> MUST STAY DENSE!
    r_true = 18
    a_lr = _rand_arr(rng, (n_q, r_true), dt)
    b_lr = _rand_arr(rng, (r_true, n_q), dt)
    m_lr = (sw_tbl[:, None] * (a_lr @ b_lr)) / sw_tbl[None, :]
    m_self = m_lr.copy()
    m_full = _rand_arr(rng, (n_q, n_q), dt)

    orbit_mats = {(0, 0): m_self, (0, 1): m_lr, (0, 2): m_full}
    unpack_counts: dict[tuple[int, int], int] = {}

    def _unpack(tlev: int, oid: int) -> np.ndarray:
        unpack_counts[(tlev, oid)] = unpack_counts.get((tlev, oid), 0) + 1
        return orbit_mats[(tlev, oid)].copy()

    n_cases = 8
    orbit_meta = SimpleNamespace(
        case_fwd_perm=[
            rng.permutation(n_q).astype(np.int64) for _ in range(n_cases)
        ],
        case_sign=np.ones(n_cases, dtype=np.float64),
    )
    keys_by_orbit = {
        (0, 0): [(0, 0, 0)],
        (0, 1): [(1, 0, 1), (2, 0, 2), (3, 0, 3), (4, 0, 4)],
        (0, 2): [(5, 0, 5), (6, 0, 6), (7, 0, 7)],
    }
    v_src = _rand_arr(rng, (n_q, n_src), np.float64)
    p_h = _rand_arr(rng, (n_tgt, n_q), dt)
    s_act = _rand_arr(rng, (n_q, n_src), dt)
    tables = [SimpleNamespace(source_box_extent=0.5)]

    # Dense reference
    t_dense = np.empty((n_cases, n_src, n_tgt), dtype=dt)
    _project_orbit_cases(
        queue,
        None,
        keys_by_orbit=keys_by_orbit,
        unpack_orbit_matrix=lambda tl, oi: orbit_mats[(tl, oi)].copy(),
        orbit_meta=orbit_meta,
        c_to_tbl=c_to_tbl,
        V_src=v_src,
        P_H_base_unit=p_h,
        P_H_base_by_lev={},
        is_homogeneous=True,
        self_cids={0},
        tables=tables,
        S_up_unit_by_alpha={(0, 0, 0): (s_act, s_act)},
        S_up_lev_by_alpha={},
        d_alpha=(0, 0, 0),
        d_sgn=1.0,
        up_pow=2,
        inv_scale_factor=0.5,
        T_cases_T_host=t_dense,
        use_gpu_gemm=False,
    )

    # Orbit-SVD path
    dense_out: dict[int, np.ndarray] = {}
    svd_out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    _project_orbit_cases(
        queue,
        None,
        keys_by_orbit=keys_by_orbit,
        unpack_orbit_matrix=_unpack,
        orbit_meta=orbit_meta,
        c_to_tbl=c_to_tbl,
        V_src=v_src,
        P_H_base_unit=p_h,
        P_H_base_by_lev={},
        is_homogeneous=True,
        self_cids={0},
        tables=tables,
        S_up_unit_by_alpha={(0, 0, 0): (s_act, s_act)},
        S_up_lev_by_alpha={},
        d_alpha=(0, 0, 0),
        d_sgn=1.0,
        up_pow=2,
        inv_scale_factor=0.5,
        T_cases_T_host=None,
        use_gpu_gemm=False,
        sw_tbl=sw_tbl,
        svd_tol=1e-12,
        svd_rank_ratio=0.65,
        svd_factors_out=svd_out,
        dense_cases_out=dense_out,
        n_tgt_H_override=n_tgt,
        out_dtype_override=dt,
    )

    # Every canonical orbit is unpacked exactly once
    assert unpack_counts == {(0, 0): 1, (0, 1): 1, (0, 2): 1}
    # Self (0) and full-rank (5, 6, 7) stay dense; low-rank orbit (1..4) compresses
    assert set(dense_out.keys()) == {0, 5, 6, 7}
    assert set(svd_out.keys()) == {1, 2, 3, 4}
    for cid in (0, 5, 6, 7):
        np.testing.assert_allclose(
            dense_out[cid], t_dense[cid], rtol=1e-13, atol=1e-13
        )
    for cid in (1, 2, 3, 4):
        u_c, v_c = svd_out[cid]
        r_c = int(u_c.shape[1])
        assert r_c == r_true
        assert r_c * (n_src + n_tgt) < 0.65 * n_src * n_tgt
        err = float(np.linalg.norm(u_c @ v_c - t_dense[cid])) / max(
            float(np.linalg.norm(t_dense[cid])), 1.0
        )
        assert err < 1e-12, f"orbit member cid={cid} rel_err={err:.3e}"


def test_3d_edge_and_corner_real_flop_and_byte_reduction(
    _wave8_cl_queue, _wave8_3d_geom, _wave8_3d_tables
) -> None:
    """Assert real FLOP and byte reduction on 3D q=10 corner and edge orbits."""
    ctx, queue = _wave8_cl_queue

    q_order = 10
    knl, dtype, kextra, tbl = _wave8_3d_tables("laplace3d", q_order)
    xi, w1d, _, _ = _build_1d_gl_to_cheb(q_order)
    w_c = np.multiply.outer(np.multiply.outer(w1d, w1d), w1d).ravel()
    pts_tbl = (
        np.asarray(tbl.q_points, dtype=np.float64).T / float(tbl.source_box_extent)
        - 0.5
    )
    strides = np.array([q_order**2, q_order, 1], dtype=np.int64)
    tbl_to_c = sum(
        np.argmin(np.abs(pts_tbl[ax, :, None] - xi[None, :]), axis=1) * strides[ax]
        for ax in range(3)
    )
    sw_tbl = np.ascontiguousarray(np.sqrt(w_c[tbl_to_c]), dtype=np.float64)

    _pts, _qw, trav = _wave8_3d_geom(q_order)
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
    # 1. Default config (tol=1e-12, ratio=0.65): compresses 3D q=10 corners
    w_def = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        dtype,
        lambda *_: 2,
        {repr(knl): tbl},
        q_order,
        kernel_extra_kwargs=kextra,
        pde_conforming=PDEConformingConfig(
            enabled=True,
            list1_svd_tol=1e-12,
            list1_svd_rank_ratio=0.65,
        ),
    )
    eng_def = w_def._pde_conforming_engine
    assert eng_def is not None and eng_def.ensure_ready()
    assert eng_def.uses_orbit_resident_list1 is False
    assert eng_def.resolved_orbit_svd_tol == pytest.approx(1e-12)
    assert eng_def.uses_svd_list1 is True
    assert eng_def.table_bytes < eng_def.table_dense_bytes
    dense_flops, eff_flops = _list1_pair_flops(eng_def)
    assert eff_flops < dense_flops
    n_src, n_tgt = eng_def.n_src, eng_def.n_tgt_H
    assert len(eng_def.svd_case_ranks) >= 8  # All 8 corner cases compressed
    for r_c in eng_def.svd_case_ranks.values():
        assert r_c * (n_src + n_tgt) < 0.65 * n_src * n_tgt

    # 2. Direct orbit check on BOTH corner (-4,-4,-4) and edge (-4,-4,0) orbits
    payload = next(iter(w_def._nearfield_device_payload_cache.values()))
    om = payload["get_orbit_metadata"]()
    unpack = payload["unpack_orbit_matrix"]
    checked_orbits: dict[str, tuple[int, float]] = {}
    for oid in range(om.n_orbits):
        c0 = int(om.canon_cases[oid])
        vec = tuple(int(v) for v in tbl.interaction_case_vecs[c0])
        if vec == (-4, -4, -4):
            res = _factorize_orbit_low_rank(
                unpack(0, oid),
                sw_tbl,
                inv_scale_factor=1.0,
                svd_tol=1e-12,
                svd_rank_ratio=0.65,
                n_src=n_src,
                n_tgt_H=n_tgt,
            )
            assert res is not None
            r_corner = res[2]
            ratio_corner = r_corner * (n_src + n_tgt) / (n_src * n_tgt)
            assert ratio_corner < 0.60, f"corner ratio={ratio_corner:.3f}"
            checked_orbits["corner"] = (r_corner, ratio_corner)
        elif vec == (-4, -4, 0):
            res = _factorize_orbit_low_rank(
                unpack(0, oid),
                sw_tbl,
                inv_scale_factor=1.0,
                svd_tol=1e-10,
                svd_rank_ratio=0.65,
                n_src=n_src,
                n_tgt_H=n_tgt,
            )
            assert res is not None
            r_edge = res[2]
            ratio_edge = r_edge * (n_src + n_tgt) / (n_src * n_tgt)
            assert ratio_edge < 0.65, f"edge ratio={ratio_edge:.3f}"
            checked_orbits["edge"] = (r_edge, ratio_edge)

    assert set(checked_orbits.keys()) == {"corner", "edge"}


# }}}


# {{{ 4. End-to-end 3D q=6, 8, 10 Laplace & Helmholtz FMM parity vs dense


@pytest.mark.parametrize("knl_name", ["laplace3d", "helmholtz3d"])
@pytest.mark.parametrize("q_order", [6, 8, 10])
def test_end_to_end_3d_svd_parity_laplace_and_helmholtz(
    _wave8_cl_queue, _wave8_3d_geom, _wave8_3d_tables, knl_name: str, q_order: int
) -> None:
    """End-to-end 3D q=6,8,10 Laplace & Helmholtz FMM SVD parity (< 1e-11 rel L2)."""
    ctx, queue = _wave8_cl_queue

    knl, dtype, kextra, tbl = _wave8_3d_tables(knl_name, q_order)
    pts, q_weights, trav = _wave8_3d_geom(q_order)

    r2 = np.sum((pts - np.array([[0.05], [-0.03], [0.02]])) ** 2, axis=0)
    density = np.exp(-30.0 * r2)
    if np.dtype(dtype).kind == "c":
        density = density * (1.0 + 0.25j * np.cos(4.0 * pts[0]))
    density = np.ascontiguousarray(density, dtype=dtype)
    src_weights = cla.to_device(
        queue, np.ascontiguousarray(density * q_weights, dtype=dtype)
    )
    mode_coefs = cla.to_device(queue, density)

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

    def _run_fmm(cfg: PDEConformingConfig):
        w = FPNDSumpyExpansionWrangler(
            ti,
            queue,
            trav,
            dtype,
            lambda *_: 2,
            {repr(knl): tbl},
            q_order,
            kernel_extra_kwargs=kextra,
            pde_conforming=cfg,
        )
        eng = w._pde_conforming_engine
        assert eng is not None and eng.ensure_ready()
        pot = drive_volume_fmm(trav, w, src_weights, mode_coefs)[0].get(queue=queue)
        assert eng._mem_pool.held_blocks == 0
        return eng, pot

    # Dense reference (list1_svd_tol=None) using the same case-step accumulation
    # order as hybrid/streamed SVD so IEEE-754 summation-order differences at
    # high harmonic degree (deg_H=25) do not mask true SVD truncation accuracy.
    eng_dense, pot_dense = _run_fmm(
        PDEConformingConfig(
            enabled=True,
            list1_svd_tol=None,
            list1_stream_threshold_bytes=1,
        )
    )
    assert eng_dense.uses_svd_list1 is False
    assert eng_dense.table_bytes == eng_dense.table_dense_bytes
    ref_norm = max(float(np.linalg.norm(pot_dense)), 1e-30)

    # At q=8, corner rank ratio at tol=1e-12 is ~0.75, so use ratio=0.85 to
    # actively exercise SVD compression at q=8 alongside default ratio=0.65 at q=10.
    rank_ratio = 0.85 if q_order == 8 else 0.65

    # Resident SVD
    eng_res, pot_res = _run_fmm(
        PDEConformingConfig(
            enabled=True,
            list1_svd_tol=1e-12,
            list1_svd_rank_ratio=rank_ratio,
            list1_stream_threshold_bytes=1 << 30,
        )
    )
    # Streamed SVD (forced via list1_stream_threshold_bytes=1)
    eng_str, pot_str = _run_fmm(
        PDEConformingConfig(
            enabled=True,
            list1_svd_tol=1e-12,
            list1_svd_rank_ratio=rank_ratio,
            list1_stream_threshold_bytes=1,
        )
    )

    if q_order == 6:
        # Auto-SVD only enables for 3D q >= 8
        assert eng_res.uses_svd_list1 is False
        assert eng_str.uses_svd_list1 is False
    else:
        assert eng_res.uses_svd_list1 is True
        assert eng_str.uses_svd_list1 is True
        assert eng_res.table_bytes < eng_res.table_dense_bytes
        assert eng_res.table_device_bytes == eng_res.table_bytes
        assert eng_str.table_device_bytes == 0
        assert eng_str.table_bytes == eng_res.table_bytes
        assert eng_str.uses_streamed_list1 is True
        dense_flops, eff_flops = _list1_pair_flops(eng_res)
        assert eff_flops < dense_flops

    err_res = float(np.linalg.norm(pot_res - pot_dense)) / ref_norm
    err_str = float(np.linalg.norm(pot_str - pot_dense)) / ref_norm
    err_rs = float(np.linalg.norm(pot_str - pot_res)) / ref_norm

    assert err_res < 1e-11, (
        f"{knl_name} q={q_order} resident SVD rel_err={err_res:.3e}"
    )
    assert err_str < 1e-11, (
        f"{knl_name} q={q_order} streamed SVD rel_err={err_str:.3e}"
    )
    assert err_rs < 1e-13, (
        f"{knl_name} q={q_order} streamed vs resident={err_rs:.3e}"
    )


# }}}
