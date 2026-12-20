# SPDX-License-Identifier: MIT
"""Wave-7 roofline tests: case-grouped 2D ``__local`` List-1 GEMM, slab-fused
3D DMK ``p2pw``/``pw2p`` contractions, GPU orbit-by-orbit compression, and
Python-3.12-safe ``pde_verify_canonical_weights``.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
from loopty.executor import emit_code

import pyopencl as cl
import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sknl

from volumential._runtime.tensor_ops import (
    fused_3d_slab_contract_schedule,
    tensor_contract_nd,
)
from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm.pde_conforming.basis import _eval_conforming_taylor_basis_numpy
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_conforming.engine import _project_orbit_cases
from volumential.fmm.pde_conforming.kernels import (
    _choose_gpu_gemm_list1_params,
    build_pde_list1_stream_plan,
    pad_2d_host_for_gemm,
    pde_dense_gemm_gpu_schedule,
    pde_stream_case_list1_gemm_schedule,
    run_dense_gemm_gpu,
    run_resident_case_list1_gpu,
    run_streamed_list1,
    run_verify_canonical_weights,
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


# {{{ 1. Case-grouped 2D __local K-tiled GEMM (streamed & resident)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("with_duplicate_tbox_cases", [False, True])
def test_case_list1_gemm_streamed_and_resident_parity(
    dtype, with_duplicate_tbox_cases: bool
) -> None:
    """Verify ``pde_stream_case_list1_gemm`` matches NumPy < 1e-13 in both
    streamed and zero-copy resident modes.

    Exercises non-multiple ``n_src`` (K-tail), non-multiple ``n_tgt`` (H-tail
    epilogue), non-multiple ``n_tboxes`` (padded rows), empty target rows,
    multi-round symmetry-folded duplicate ``(tbox, case_id)`` pairs, and
    optional rank-1 displacement accumulation.
    """
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(7010 if dtype == np.float64 else 7011)

    n_active = 97
    n_tboxes = 131  # Prime so never divisible by bm=64, 32, or 16
    n_src = 75  # Non-multiple of bk=16 and bk=8 (exercises K-tail)
    n_tgt = 149  # Non-multiple of bn=64, 32, and 16 (exercises H-tail epilogue)
    n_cases = 5 if with_duplicate_tbox_cases else 11

    gemm_params = _choose_gpu_gemm_list1_params(
        queue, n_src, n_tgt, np.dtype(dtype), allow_small_gpu=True
    )
    if gemm_params is None:
        pytest.skip("OpenCL device does not support 2D GEMM work-groups")
    tile_b = int(gemm_params[0] * gemm_params[1])

    counts = rng.choice([0, 1, 3, 6, 9], size=n_tboxes).astype(np.int32)
    counts[0] = 0
    counts[1] = 9
    starts = np.zeros(n_tboxes + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])
    n_pairs = int(starts[-1])

    pair_sbox = rng.integers(0, n_active, size=n_pairs, dtype=np.int32)
    if with_duplicate_tbox_cases:
        pair_cid = rng.integers(0, n_cases, size=n_pairs, dtype=np.int32)
        pair_cid[starts[1] : starts[1] + 5] = 0
    else:
        cids_list: list[int] = []
        for ti in range(n_tboxes):
            cids_list.extend(
                rng.choice(n_cases, size=int(counts[ti]), replace=False).tolist()
            )
        pair_cid = np.asarray(cids_list, dtype=np.int32)

    pair_scale = _rand_arr(rng, (n_pairs,), dtype)
    src_l2 = _rand_arr(rng, (n_active, n_src), dtype)
    t_cases_t = _rand_arr(rng, (n_cases, n_src, n_tgt), dtype)
    box_disp = _rand_arr(rng, (n_active,), dtype)

    ref = np.zeros((n_tboxes, n_tgt), dtype=dtype)
    for ti in range(n_tboxes):
        for p in range(starts[ti], starts[ti + 1]):
            ref[ti] += pair_scale[p] * (
                src_l2[pair_sbox[p]] @ t_cases_t[pair_cid[p]]
            )
            ref[ti, 0] += box_disp[pair_sbox[p]]

    src_dev = cla.to_device(queue, src_l2)
    t_cases_dev = cla.to_device(queue, t_cases_t)
    disp_dev = cla.to_device(queue, box_disp)
    starts_dev = cla.to_device(queue, starts)
    sbox_dev = cla.to_device(queue, pair_sbox)

    plan = build_pde_list1_stream_plan(
        queue, starts, pair_sbox, pair_cid, pair_scale, tile_b=tile_b
    )
    if with_duplicate_tbox_cases:
        assert len(plan.steps) > n_cases

    # A. Streamed case-GEMM via loopty.stream_batches
    u_stream = cla.empty(queue, (n_tboxes + plan.pad_rows, n_tgt), dtype=dtype)
    evt_s = run_streamed_list1(
        queue,
        src_dev,
        t_cases_t,
        plan,
        u_stream,
        box_disp_mass_dev=disp_dev,
        csr_starts_dev=starts_dev,
        pair_sbox_dev=sbox_dev,
        n_pairs=n_pairs,
        transform="gpu",
        force_gemm=True,
    )
    evt_s.wait()
    got_s = u_stream.get(queue=queue)[:n_tboxes]
    err_s = np.linalg.norm(got_s - ref) / max(np.linalg.norm(ref), 1.0)
    assert err_s < 1e-13, f"streamed case-GEMM rel_err={err_s:.3e}"

    # B. Resident zero-copy case-GEMM
    u_res = cla.empty(queue, (n_tboxes + plan.pad_rows, n_tgt), dtype=dtype)
    evt_r = run_resident_case_list1_gpu(
        queue,
        src_dev,
        t_cases_dev,
        plan,
        u_res,
        box_disp_mass_dev=disp_dev,
        csr_starts_dev=starts_dev,
        pair_sbox_dev=sbox_dev,
        n_pairs=n_pairs,
        force_gemm=True,
    )
    evt_r.wait()
    got_r = u_res.get(queue=queue)[:n_tboxes]
    err_r = np.linalg.norm(got_r - ref) / max(np.linalg.norm(ref), 1.0)
    assert err_r < 1e-13, f"resident case-GEMM rel_err={err_r:.3e}"


@pytest.mark.parametrize("knl_name", ["laplace3d", "helmholtz3d"])
def test_end_to_end_3d_sumpy_pde_resident_and_streamed_case_gemm(
    tmp_path, knl_name: str
) -> None:
    """End-to-end 3D ``q=6`` Laplace & Helmholtz FMM parity across CPU,
    GPU resident, and GPU streamed paths (< 1e-13).
    """
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    dim = 3
    q_order = 6 if knl_name == "laplace3d" else 3
    nlevels = 2
    mesh = MeshGen3D(q_order, nlevels, a=-0.5, b=0.5, queue=queue)
    _, q_w, tree, trav = build_geometry_info(
        ctx, queue, dim, q_order, mesh, a=-0.5, b=0.5
    )

    if knl_name == "laplace3d":
        knl = sknl.LaplaceKernel(3)
        kextra: dict[str, object] = {}
        dtype = np.float64
    else:
        knl = sknl.HelmholtzKernel(3, helmholtz_k_name="k")
        kextra = {"k": 1.2}
        dtype = np.complex128

    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"wave7_{knl_name}.sqlite"),
        root_extent=1.0,
        dtype=dtype,
        queue=queue,
    )
    # Lightweight quadrature builds the 3D q=6 table in ~2s; this test verifies
    # exact algebraic FMM parity (< 1e-13) across CPU/GPU resident & streamed.
    build_cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=4,
        radial_quad_order=6,
    )
    leaf_level = int(tree.nlevels) - 1
    tbl, _ = tm.get_table(
        dim,
        repr(knl),
        q_order=q_order,
        sumpy_knl=knl,
        source_box_level=leaf_level,
        queue=queue,
        build_config=build_cfg,
        **kextra,
    )
    tables_arg = {repr(knl): tbl}

    rng = np.random.default_rng(7020 if knl_name == "laplace3d" else 7021)
    q_weights = q_w.get(queue=queue)
    density = _rand_arr(rng, (int(tree.nsources),), dtype)
    src_weights = cla.to_device(
        queue, np.ascontiguousarray(density * q_weights, dtype=dtype)
    )
    mode_coefs = cla.to_device(queue, np.ascontiguousarray(density, dtype=dtype))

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

    def _run(tf: str, thresh: int):
        w = FPNDSumpyExpansionWrangler(
            ti,
            queue,
            trav,
            dtype,
            lambda *_: 4,
            tables_arg,
            q_order,
            kernel_extra_kwargs=kextra,
            pde_conforming=PDEConformingConfig(
                enabled=True,
                transform=tf,
                list1_stream_threshold_bytes=thresh,
            ),
        )
        eng = w._pde_conforming_engine
        assert eng is not None and eng.ensure_ready()
        pot = [
            p.get(queue=queue)
            for p in drive_volume_fmm(trav, w, src_weights, mode_coefs)
        ]
        assert eng._mem_pool.held_blocks == 0
        return eng, pot

    eng_cpu, pot_cpu = _run("cpu", 128 * 1024 * 1024)
    eng_gpu_res, pot_gpu_res = _run("gpu", 128 * 1024 * 1024)
    eng_gpu_str, pot_gpu_str = _run("gpu", 1)

    assert eng_cpu.uses_streamed_list1 is False
    assert eng_gpu_res.uses_streamed_list1 is False
    assert eng_gpu_res.table_device_bytes == eng_cpu.table_bytes > 0
    assert eng_gpu_str.uses_streamed_list1 is True
    assert eng_gpu_str.table_device_bytes == 0

    for label, pot_got in (
        ("gpu_resident", pot_gpu_res),
        ("gpu_streamed", pot_gpu_str),
    ):
        for p_ref, p_got in zip(pot_cpu, pot_got, strict=True):
            rel_err = np.linalg.norm(p_got - p_ref) / max(np.linalg.norm(p_ref), 1.0)
            assert rel_err < 1e-13, f"{knl_name} {label} rel_err={rel_err:.3e}"


# }}}


# {{{ 2. Slab-fused 3D DMK p2pw / pw2p contractions


@pytest.mark.parametrize(
    ("s_in", "s_out", "x_dt", "m_dt", "o_dt", "take_real"),
    [
        # p2pw across q = 6, 8, 12, 14, 16
        ((7, 7, 7), (11, 11, 6), np.float64, np.complex128, np.complex128, False),
        ((9, 9, 9), (13, 13, 7), np.float64, np.complex128, np.complex128, False),
        (
            (12, 12, 12),
            (17, 17, 9),
            np.float64,
            np.complex128,
            np.complex128,
            False,
        ),
        (
            (14, 14, 14),
            (21, 21, 11),
            np.float64,
            np.complex128,
            np.complex128,
            False,
        ),
        (
            (16, 16, 16),
            (25, 25, 13),
            np.float64,
            np.complex128,
            np.complex128,
            False,
        ),
        # pw2p (take_real=True) across q = 6, 8, 12, 14, 16
        ((11, 11, 6), (7, 7, 7), np.complex128, np.complex128, np.float64, True),
        ((13, 13, 7), (9, 9, 9), np.complex128, np.complex128, np.float64, True),
        (
            (17, 17, 9),
            (12, 12, 12),
            np.complex128,
            np.complex128,
            np.float64,
            True,
        ),
        (
            (21, 21, 11),
            (14, 14, 14),
            np.complex128,
            np.complex128,
            np.float64,
            True,
        ),
        (
            (25, 25, 13),
            (16, 16, 16),
            np.complex128,
            np.complex128,
            np.float64,
            True,
        ),
    ],
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_3d_slab_fused_dmk_contraction_parity(
    s_in: tuple[int, int, int],
    s_out: tuple[int, int, int],
    x_dt,
    m_dt,
    o_dt,
    take_real: bool,
    accumulate: bool,
) -> None:
    """Slab-fused 3D GPU ``p2pw``/``pw2p`` matches NumPy < 1e-13 across q=6..16."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    sched = fused_3d_slab_contract_schedule(
        s_in,
        s_out,
        x_dtype=x_dt,
        mat_dtype=m_dt,
        out_dtype=o_dt,
        accumulate=accumulate,
        local_mem_budget=int(queue.device.local_mem_size),
    )
    assert sched is not None

    rng = np.random.default_rng(7100 + s_in[0] * 17 + s_out[0] + int(accumulate))
    nb = 2
    x_np = _rand_arr(rng, (nb, *s_in), x_dt)
    mats_np = [
        _rand_arr(rng, (s_out[ax], s_in[ax]), m_dt) for ax in range(3)
    ]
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
    _, evt = tensor_contract_nd(
        queue,
        x_dev,
        mats_dev,
        out_dev=out_dev,
        accumulate=accumulate,
        transform="gpu",
    )
    evt.wait()
    got = out_dev.get(queue=queue)
    rel_err = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1.0)
    assert rel_err < 1e-13, (
        f"{s_in}->{s_out} accum={accumulate} rel_err={rel_err:.3e}"
    )


def test_3d_box_dmk_gpu_slab_fused_end_to_end_parity() -> None:
    """End-to-end 3D ``vol_box_dmk`` GPU (slab-fused ``p2pw``/``pw2p``)
    matches CPU (< 1e-12).
    """
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    dim = 3
    q_order = 6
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
    u_gpu = solver.evaluate(f_src, q_weights=w_np, transform="gpu")
    rel_err = np.linalg.norm(u_gpu - u_cpu) / max(np.linalg.norm(u_cpu), 1.0)
    assert rel_err < 1e-12, f"3D Box-DMK GPU vs CPU rel_err={rel_err:.3e}"


# }}}


# {{{ 3. GPU dense GEMM & orbit-by-orbit compression


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_dense_gemm_gpu_and_orbit_projection_parity(dtype) -> None:
    """Verify ``run_dense_gemm_gpu`` and GPU ``_project_orbit_cases`` match
    CPU < 1e-13.
    """
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    dt = np.dtype(dtype)

    n_q = 216  # 3D q=6
    gemm_params = _choose_gpu_gemm_list1_params(
        queue, n_q, n_q, dt, allow_small_gpu=True
    )
    if gemm_params is None:
        pytest.skip("OpenCL device does not support 2D GEMM work-groups")
    tile = int(gemm_params[0] * gemm_params[1])

    rng = np.random.default_rng(7200 if dt == np.float64 else 7201)
    # A. Direct run_dense_gemm_gpu with non-multiple dimensions
    m_sz, k_sz, n_sz = 139, 216, 173
    a_np = _rand_arr(rng, (m_sz, k_sz), dt)
    b_np = _rand_arr(rng, (k_sz, n_sz), dt)
    a_dev = cla.to_device(queue, pad_2d_host_for_gemm(a_np, tile, tile, dt))
    b_dev = cla.to_device(queue, pad_2d_host_for_gemm(b_np, tile, tile, dt))
    c_dev = cla.empty(queue, (a_dev.shape[0], b_dev.shape[1]), dtype=dt)
    evt = run_dense_gemm_gpu(queue, a_dev, b_dev, c_dev, gemm_params)
    evt.wait()
    c_got = c_dev.get(queue=queue)[:m_sz, :n_sz]
    c_ref = a_np @ b_np
    err_gemm = np.linalg.norm(c_got - c_ref) / max(np.linalg.norm(c_ref), 1.0)
    assert err_gemm < 1e-13, f"run_dense_gemm_gpu rel_err={err_gemm:.3e}"

    # B. _project_orbit_cases GPU vs CPU for both n_tgt_h <= n_src and > n_src
    c_to_tbl = rng.permutation(n_q).astype(np.int64)
    n_cases = 5
    orbit_mats = {
        (0, 0): _rand_arr(rng, (n_q, n_q), dt),
        (0, 1): _rand_arr(rng, (n_q, n_q), dt),
    }
    orbit_meta = SimpleNamespace(
        case_fwd_perm=[
            rng.permutation(n_q).astype(np.int64) for _ in range(n_cases)
        ],
        case_sign=np.array([1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64),
    )
    keys_by_orbit = {
        (0, 0): [(0, 0, 0), (1, 0, 1)],
        (0, 1): [(2, 0, 2), (3, 0, 3), (4, 0, 4)],
    }
    tables = [SimpleNamespace(source_box_extent=0.5)]

    for n_src, n_tgt_h in ((140, 121), (121, 169)):
        v_src = _rand_arr(rng, (n_q, n_src), np.float64)
        p_h_unit = _rand_arr(rng, (n_tgt_h, n_q), dt)
        s_act = _rand_arr(rng, (n_q, n_src), dt)
        s_up = {(0, 0, 0): (s_act, s_act)}

        out_cpu = np.empty((n_cases, n_src, n_tgt_h), dtype=dt)
        out_gpu = np.empty((n_cases, n_src, n_tgt_h), dtype=dt)

        used_cpu = _project_orbit_cases(
            queue,
            None,
            keys_by_orbit=keys_by_orbit,
            unpack_orbit_matrix=lambda tlev, oid: orbit_mats[(tlev, oid)].copy(),
            orbit_meta=orbit_meta,
            c_to_tbl=c_to_tbl,
            V_src=v_src,
            P_H_base_unit=p_h_unit,
            P_H_base_by_lev={},
            is_homogeneous=True,
            self_cids={0},
            tables=tables,
            S_up_unit_by_alpha=s_up,
            S_up_lev_by_alpha={},
            d_alpha=(0, 0, 0),
            d_sgn=1.0,
            up_pow=2,
            inv_scale_factor=0.25,
            T_cases_T_host=out_cpu,
            use_gpu_gemm=False,
        )
        used_gpu = _project_orbit_cases(
            queue,
            None,
            keys_by_orbit=keys_by_orbit,
            unpack_orbit_matrix=lambda tlev, oid: orbit_mats[(tlev, oid)].copy(),
            orbit_meta=orbit_meta,
            c_to_tbl=c_to_tbl,
            V_src=v_src,
            P_H_base_unit=p_h_unit,
            P_H_base_by_lev={},
            is_homogeneous=True,
            self_cids={0},
            tables=tables,
            S_up_unit_by_alpha=s_up,
            S_up_lev_by_alpha={},
            d_alpha=(0, 0, 0),
            d_sgn=1.0,
            up_pow=2,
            inv_scale_factor=0.25,
            T_cases_T_host=out_gpu,
            use_gpu_gemm=True,
        )
        assert used_cpu is False
        assert used_gpu is True
        rel_err = np.linalg.norm(out_gpu - out_cpu) / max(
            np.linalg.norm(out_cpu), 1.0
        )
        assert rel_err < 1e-13, (
            f"orbit GPU vs CPU ({n_src}, {n_tgt_h}) rel_err={rel_err:.3e}"
        )


# }}}


# {{{ 4. Python-3.12-safe affine-window pde_verify_canonical_weights


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("transform", ["cpu", "gpu"])
def test_verify_canonical_weights_single_pass_parity(dtype, transform: str) -> None:
    """Affine-window ``pde_verify_canonical_weights`` matches exact max."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(7300 if dtype == np.float64 else 7301)

    n_act = 523  # Non-multiple of n_slots=256 and 64
    n_q = 149  # Non-multiple of n_lanes=64
    n_pts = n_act * n_q + 17

    box_gidx = rng.integers(0, n_pts, size=(n_act, n_q), dtype=np.int32)
    inv_w = rng.uniform(0.5, 2.0, size=(n_q,)).astype(np.float64)
    inv_vol = rng.uniform(0.25, 4.0, size=(n_act,)).astype(np.float64)
    src_f = _rand_arr(rng, (n_pts,), dtype)
    src_w = _rand_arr(rng, (n_pts,), dtype)

    f_at = src_f[box_gidx]
    w_at = src_w[box_gidx]
    diff_arr = w_at * (inv_vol[:, None] * inv_w[None, :]) - f_at
    if np.dtype(dtype).kind == "c":
        diff_ref = float(np.max(np.abs(diff_arr.real) + np.abs(diff_arr.imag)))
        ref_ref = float(np.max(np.abs(f_at.real) + np.abs(f_at.imag)))
    else:
        diff_ref = float(np.max(np.abs(diff_arr)))
        ref_ref = float(np.max(np.abs(f_at)))

    diff_got, ref_got = run_verify_canonical_weights(
        queue,
        cla.to_device(queue, src_w),
        cla.to_device(queue, src_f),
        cla.to_device(queue, box_gidx),
        cla.to_device(queue, inv_w),
        cla.to_device(queue, inv_vol),
        transform=transform,
    )
    assert abs(diff_got - diff_ref) <= 1e-13 * max(diff_ref, 1.0)
    assert abs(ref_got - ref_ref) <= 1e-13 * max(ref_ref, 1.0)


# }}}


# {{{ 5. Wave-7b emitted-C codegen & _spatial_constant_* basis regression checks


@pytest.mark.parametrize(
    ("rm", "wm", "rn", "wn", "bk", "dt"),
    [
        (4, 16, 4, 16, 16, np.float64),
        (2, 16, 2, 16, 8, np.complex128),
    ],
)
def test_gemm_emitted_c_unrolled_and_bank_conflict_padded(
    rm: int, wm: int, rn: int, wn: int, bk: int, dt
) -> None:
    """Both case-GEMM and dense-GEMM emit +1 padded ``__local`` tiles and
    zero dynamic indexing on ``acc[...]`` (including ``bk=8 < wg_m=16``).
    """
    bm, bn = rm * wm, rn * wn
    exp_a = f"a_loc_window[{bm * (bk + 1)}]"
    exp_b = f"b_loc_window[{bk * (bn + 1)}]"
    dyn_acc = re.compile(r"acc\[[^\]]*\b[rc](?:0|_c|_r|_w)\b")

    for sched in (
        pde_stream_case_list1_gemm_schedule(rm, wm, rn, wn, bk, val_dtype=dt),
        pde_dense_gemm_gpu_schedule(rm, wm, rn, wn, bk, val_dtype=dt),
    ):
        assert sched.buildable == (True, ""), sched.buildable
        code = emit_code(sched)
        assert exp_a in code, f"missing padded {exp_a}"
        assert exp_b in code, f"missing padded {exp_b}"
        bad = [line.strip() for line in code.splitlines() if dyn_acc.search(line)]
        assert not bad, f"dynamic acc[...] indexing found: {bad[:3]}"


def test_fast_taylor_probe_substitutes_spatial_constants() -> None:
    """Fast NumPy Taylor probe substitutes ``_spatial_constant_<name>`` cleanly."""
    rng = np.random.default_rng(7400)
    pts2 = rng.uniform(-0.4, 0.4, size=(2, 16))
    pts3 = rng.uniform(-0.4, 0.4, size=(3, 27))
    for knl, pts, kkw in (
        (sknl.StokesletComponentKernel(2, 0, 0), pts2, {"mu": 1.5}),
        (sknl.StokesletComponentKernel(3, 0, 1), pts3, {"mu": 2.0}),
        (sknl.ElasticityComponentKernel(2, 0, 0), pts2, {"mu": 1.5, "nu": 0.3}),
        (sknl.BrinkmanletComponentKernel(2, 0, 0), pts2, {"mu": 1.5, "k": 2.0}),
    ):
        loc = sel.LinearPDEConformingVolumeTaylorLocalExpansion(knl, order=4)
        res = _eval_conforming_taylor_basis_numpy(
            loc, knl, pts, 1.0, kernel_extra_kwargs=kkw
        )
        assert res is not None and np.all(np.isfinite(res))


# }}}
