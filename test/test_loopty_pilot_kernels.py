# SPDX-License-Identifier: MIT
"""Verification and parity tests for the Loopty List 4 and List 1 pilot kernels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import pytest
from lanky.ledger import Status
from loopty import Arr, Rows
from loopty.oracle import IslOracle
from loopty.typing import facts_for

from volumential.wranglers import list1_gemm, list4_geometry
from volumential.wranglers._list_loopty_kernels import (
    copy_1d_to_strided,
    ensure_contiguous_1d,
    list1_box_disp_mass_schedule,
    list1_canon_csr_cpu_staged_schedule,
    list1_canon_csr_schedule,
    list1_target_init_schedule,
    list4_geometry_apply,
    list4_geometry_schedule,
    make_list1_box_disp_mass_kernel,
    make_list1_canon_csr_cpu_staged_kernel,
    make_list1_canon_csr_kernel,
    make_list1_target_init_kernel,
    reverse_elements_bytes,
    reverse_elements_bytes_schedule,
)

try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


def _assert_all_obligations_decided(kern, schedules) -> None:
    """Assert 0 REFUTED facts and every term/schedule obligation is decided."""
    oracle = IslOracle()
    term_facts = facts_for(kern.term)
    assert term_facts, f"expected non-empty facts for {kern.term.name}"
    for fact in term_facts:
        assert fact.status is not Status.REFUTED, fact
        if fact.status is Status.DECIDED:
            continue
        assert fact.status is Status.ASSUMED, fact
        verdict = oracle.decide(fact.term)
        assert verdict.ok, f"{fact.kind}: {fact.statement} -> {verdict}"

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


def _random_array(rng: np.random.Generator, shape: tuple[int, ...], dtype: np.dtype):
    dt = np.dtype(dtype)
    if np.issubdtype(dt, np.complexfloating):
        re = rng.standard_normal(shape)
        im = rng.standard_normal(shape)
        return (re + 1j * im).astype(dt)
    return rng.standard_normal(shape).astype(dt)


def test_no_raw_loopy_make_kernel_in_migrated_wranglers() -> None:
    """Verify zero raw lp.make_kernel calls remain in list4_geometry and list1_gemm."""
    for mod in (list4_geometry, list1_gemm):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "make_kernel(" not in src, f"raw make_kernel found in {mod.__file__}"


def test_list4_geometry_obligations_and_schedules() -> None:
    """All List 4 geometry kernel and CPU/GPU schedule obligations are decided."""
    schedules = [
        list4_geometry_schedule("cpu"),
        list4_geometry_schedule("gpu", wg_size=1, split_k=False),
        list4_geometry_schedule("gpu", wg_size=4, split_k=True),
    ]
    _assert_all_obligations_decided(list4_geometry_apply, schedules)


@pytest.mark.parametrize(
    ("coef_dtype", "nmlz_dtype", "work_dtype"),
    [
        (np.float32, np.float32, np.float32),
        (np.float64, np.float64, np.float64),
        (np.complex64, np.complex64, np.complex64),
        (np.complex128, np.complex128, np.complex128),
        (np.complex128, np.float64, np.complex128),
    ],
)
def test_list1_box_disp_mass_obligations_and_schedule(
    coef_dtype, nmlz_dtype, work_dtype
) -> None:
    """All List 1 box displacement mass kernel and schedule obligations are decided."""
    kern = make_list1_box_disp_mass_kernel(coef_dtype, nmlz_dtype, work_dtype)
    sched = list1_box_disp_mass_schedule(coef_dtype, nmlz_dtype, work_dtype)
    _assert_all_obligations_decided(kern, [sched])


@pytest.mark.parametrize(
    ("coef_dtype", "mat_dtype", "res_dtype"),
    [
        (np.float32, np.float32, np.float32),
        (np.float64, np.float64, np.float64),
        (np.complex64, np.complex64, np.complex64),
        (np.complex128, np.complex128, np.complex128),
        (np.complex128, np.float64, np.complex128),
        (np.float64, np.complex128, np.complex128),
    ],
)
@pytest.mark.parametrize("has_disp", [False, True])
@pytest.mark.parametrize("has_ext", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_list1_canon_csr_obligations_and_schedules(
    coef_dtype, mat_dtype, res_dtype, has_disp, has_ext, accumulate
) -> None:
    """Every List 1 canonical-orbit CSR kernel variant and CPU/GPU schedule is decided."""
    kern = make_list1_canon_csr_kernel(
        coef_dtype,
        mat_dtype,
        res_dtype,
        has_disp=has_disp,
        has_ext=has_ext,
        accumulate=accumulate,
    )
    schedules = [
        list1_canon_csr_schedule(
            coef_dtype,
            mat_dtype,
            res_dtype,
            has_disp=has_disp,
            has_ext=has_ext,
            accumulate=accumulate,
            transform_kind="cpu",
        ),
        list1_canon_csr_schedule(
            coef_dtype,
            mat_dtype,
            res_dtype,
            has_disp=has_disp,
            has_ext=has_ext,
            accumulate=accumulate,
            transform_kind="gpu",
        ),
    ]
    _assert_all_obligations_decided(kern, schedules)


@pytest.mark.parametrize(
    ("transform_kind", "wg_size", "split_k"),
    [
        ("cpu", 1, False),
        ("gpu", 1, False),
        ("gpu", 4, True),
    ],
)
def test_list4_geometry_native_matches_opencl_and_offset_views(
    transform_kind: str, wg_size: int, split_k: bool
) -> None:
    """Native Python execution matches OpenCL on nonzero-offset level slices."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(101)

    n_out_boxes, n_rows, ncoeff, ncoarse = 9, 5, 10, 4
    n_weights, n_src_rows, n_mats = 24, 7, 3
    starts = np.array([0, 2, 2, 5, 6, 9], dtype=np.int32)
    counts = np.diff(starts).astype(np.int64)
    n_pairs = int(starts[-1])
    mat_ids = rng.integers(0, n_mats, size=n_pairs, dtype=np.int32)
    src_rows = rng.integers(0, n_src_rows, size=n_pairs, dtype=np.int32)
    dst_box = np.array([7, 1, 5, 0, 8], dtype=np.int32)
    gather = rng.integers(0, n_weights, size=(n_src_rows, ncoarse), dtype=np.int32)
    weights = rng.standard_normal(n_weights)
    matrices = rng.standard_normal((n_mats, ncoeff, ncoarse))

    out_native = np.zeros((n_out_boxes, ncoeff), dtype=np.float64)
    list4_geometry_apply(
        out=out_native,
        weights=weights,
        gather=gather,
        dst_box=dst_box,
        pairs=counts,
        matrix_ids=Arr.ragged(counts, mat_ids),
        source_rows=Arr.ragged(counts, src_rows),
        matrices=matrices,
    )

    pad = 3
    weights_buf = cla.to_device(queue, np.concatenate([np.full(pad, -7.0), weights]))
    weights_view = weights_buf[pad:]
    assert weights_view.offset > 0

    out_full = cla.zeros(queue, (pad + n_out_boxes) * ncoeff, np.float64)
    out_level = out_full[pad * ncoeff :].reshape(n_out_boxes, ncoeff)
    assert out_level.offset > 0

    sched = list4_geometry_schedule(transform_kind, wg_size, split_k=split_k)
    compiled = sched.compiled(queue).checking_once(
        "gather", "dst_box", "pairs", "matrix_ids", "source_rows"
    )
    gather_d = cla.to_device(queue, gather)
    dst_box_d = cla.to_device(queue, dst_box)
    counts_d = cla.to_device(queue, counts)
    starts_d = cla.to_device(queue, starts)
    mat_ids_d = cla.to_device(queue, mat_ids)
    src_rows_d = cla.to_device(queue, src_rows)
    matrices_d = cla.to_device(queue, matrices)

    for _ in range(2):
        compiled(
            out=out_level,
            weights=weights_view,
            gather=gather_d,
            dst_box=dst_box_d,
            pairs=counts_d,
            matrix_ids=Rows(mat_ids_d, offsets=starts_d),
            source_rows=Rows(src_rows_d, offsets=starts_d),
            matrices=matrices_d,
        )
    np.testing.assert_allclose(out_level.get(queue), out_native, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(out_full[: pad * ncoeff].get(queue), 0.0)


@pytest.mark.parametrize(
    ("coef_dtype", "nmlz_dtype", "work_dtype", "rtol"),
    [
        (np.float32, np.float32, np.float32, 1e-5),
        (np.float64, np.float64, np.float64, 1e-12),
        (np.complex64, np.complex64, np.complex64, 1e-5),
        (np.complex128, np.complex128, np.complex128, 1e-12),
    ],
)
def test_list1_box_disp_mass_native_matches_opencl(
    coef_dtype, nmlz_dtype, work_dtype, rtol: float
) -> None:
    """Native Python execution matches OpenCL for list1_box_disp_mass."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(202)

    n_active, n_q = 6, 4
    n_pts = n_active * n_q + 5
    mode_coefs = _random_array(rng, (n_pts,), coef_dtype)
    box_gather = rng.integers(0, n_pts, size=(n_active, n_q), dtype=np.int32)
    mode_nmlz0 = _random_array(rng, (n_q,), nmlz_dtype)
    disp_factor = rng.standard_normal(n_active)

    kern = make_list1_box_disp_mass_kernel(coef_dtype, nmlz_dtype, work_dtype)
    out_native = np.zeros(n_active, dtype=work_dtype)
    kern(
        mode_coefs=mode_coefs,
        box_gather_idx=box_gather,
        mode_nmlz0=mode_nmlz0,
        disp_source_factor=disp_factor,
        box_disp_mass=out_native,
    )

    # Nonzero-offset view on mode_coefs
    pad = 2
    mc_buf = cla.to_device(
        queue, np.concatenate([np.zeros(pad, dtype=coef_dtype), mode_coefs])
    )
    mc_view = mc_buf[pad:]
    assert mc_view.offset > 0

    sched = list1_box_disp_mass_schedule(coef_dtype, nmlz_dtype, work_dtype)
    compiled = sched.compiled(queue).checking_once("box_gather_idx")
    out_dev = cla.empty(queue, (n_active,), dtype=work_dtype)
    compiled(
        mode_coefs=mc_view,
        box_gather_idx=cla.to_device(queue, box_gather),
        mode_nmlz0=cla.to_device(queue, mode_nmlz0),
        disp_source_factor=cla.to_device(queue, disp_factor),
        box_disp_mass=out_dev,
    )
    np.testing.assert_allclose(out_dev.get(queue), out_native, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize(
    ("coef_dtype", "mat_dtype", "res_dtype", "rtol"),
    [
        (np.float32, np.float32, np.float32, 1e-5),
        (np.float64, np.float64, np.float64, 1e-12),
        (np.complex64, np.complex64, np.complex64, 1e-5),
        (np.complex128, np.complex128, np.complex128, 1e-12),
    ],
)
@pytest.mark.parametrize("has_disp", [False, True])
@pytest.mark.parametrize("has_ext", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_list1_canon_csr_native_matches_opencl(
    transform_kind: str,
    coef_dtype,
    mat_dtype,
    res_dtype,
    rtol: float,
    has_disp: bool,
    has_ext: bool,
    accumulate: bool,
) -> None:
    """Native Python execution matches OpenCL for all List 1 canonical-orbit CSR variants."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(303)

    n_tboxes, n_active, n_q, n_mats, n_cases, n_tables = 4, 6, 4, 3, 5, 2
    n_pts = n_active * n_q + 3
    # Include an empty CSR row to verify zero-length row handling
    starts = np.array([0, 2, 2, 5, 7], dtype=np.int32)
    counts = np.diff(starts).astype(np.int64)
    n_pairs = int(starts[-1])

    canon_mats_T = _random_array(rng, (n_mats, n_q, n_q), mat_dtype)
    mode_coefs = _random_array(rng, (n_pts,), coef_dtype)
    init_res = _random_array(rng, (n_pts,), res_dtype)

    case_fwd = np.vstack([rng.permutation(n_q) for _ in range(n_cases)]).astype(np.int32)
    case_inv = np.argsort(case_fwd, axis=1).astype(np.int32)
    perm_pts = rng.permutation(n_pts).astype(np.int32)
    box_gather = perm_pts[: n_active * n_q].reshape(n_active, n_q)
    target_gather = box_gather[:n_tboxes].copy()
    pair_sbox = rng.integers(0, n_active, size=n_pairs, dtype=np.int32)
    pair_mat_id = rng.integers(0, n_mats, size=n_pairs, dtype=np.int32)
    pair_case = rng.integers(0, n_cases, size=n_pairs, dtype=np.int32)
    pair_scale = rng.standard_normal(n_pairs)

    work_dtype = np.result_type(coef_dtype, mat_dtype)
    extra_native = {}
    extra_dev = {}
    if has_disp:
        box_disp = _random_array(rng, (n_active,), work_dtype)
        extra_native["box_disp_mass"] = box_disp
        extra_dev["box_disp_mass"] = cla.to_device(queue, box_disp)
    if has_ext:
        ext_nmlz = _random_array(rng, (n_tables, n_q), mat_dtype)
        ext_tlev = rng.integers(0, n_tables, size=n_tboxes, dtype=np.int32)
        ext_scale = rng.standard_normal(n_tboxes)
        extra_native.update(
            ext_nmlz=ext_nmlz,
            target_ext_table_lev=ext_tlev,
            target_ext_scale=ext_scale,
        )
        extra_dev.update(
            ext_nmlz=cla.to_device(queue, ext_nmlz),
            target_ext_table_lev=cla.to_device(queue, ext_tlev),
            target_ext_scale=cla.to_device(queue, ext_scale),
        )

    kern = make_list1_canon_csr_kernel(
        coef_dtype,
        mat_dtype,
        res_dtype,
        has_disp=has_disp,
        has_ext=has_ext,
        accumulate=accumulate,
    )
    res_native = init_res.copy()
    kern(
        canon_mats_T=canon_mats_T,
        mode_coefs=mode_coefs,
        result=res_native,
        case_inv_perm=case_inv,
        case_fwd_perm=case_fwd,
        box_gather_idx=box_gather,
        target_gather_idx=target_gather,
        pairs=counts,
        pair_sbox=Arr.ragged(counts, pair_sbox),
        pair_mat_id=Arr.ragged(counts, pair_mat_id),
        pair_case=Arr.ragged(counts, pair_case),
        pair_scale=Arr.ragged(counts, pair_scale),
        **extra_native,
    )

    # Nonzero-offset device slices on mode_coefs and result
    pad = 2
    mc_buf = cla.to_device(
        queue, np.concatenate([np.zeros(pad, dtype=coef_dtype), mode_coefs])
    )
    res_buf = cla.to_device(
        queue, np.concatenate([np.full(pad, 3, dtype=res_dtype), init_res])
    )
    mc_view = mc_buf[pad:]
    res_view = res_buf[pad:]
    assert mc_view.offset > 0 and res_view.offset > 0

    sched = list1_canon_csr_schedule(
        coef_dtype,
        mat_dtype,
        res_dtype,
        has_disp=has_disp,
        has_ext=has_ext,
        accumulate=accumulate,
        transform_kind=transform_kind,
    )
    compiled = sched.compiled(queue).checking_once()
    starts_d = cla.to_device(queue, starts)
    compiled(
        canon_mats_T=cla.to_device(queue, canon_mats_T),
        mode_coefs=mc_view,
        result=res_view,
        case_inv_perm=cla.to_device(queue, case_inv),
        case_fwd_perm=cla.to_device(queue, case_fwd),
        box_gather_idx=cla.to_device(queue, box_gather),
        target_gather_idx=cla.to_device(queue, target_gather),
        pairs=cla.to_device(queue, counts),
        pair_sbox=Rows(cla.to_device(queue, pair_sbox), offsets=starts_d),
        pair_mat_id=Rows(cla.to_device(queue, pair_mat_id), offsets=starts_d),
        pair_case=Rows(cla.to_device(queue, pair_case), offsets=starts_d),
        pair_scale=Rows(cla.to_device(queue, pair_scale), offsets=starts_d),
        **extra_dev,
    )
    np.testing.assert_allclose(res_view.get(queue), res_native, rtol=rtol, atol=rtol)
    np.testing.assert_array_equal(
        res_buf[:pad].get(queue), np.full(pad, 3, dtype=res_dtype)
    )


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_list1_canon_csr_zero_pairs(transform_kind: str, accumulate: bool) -> None:
    """Zero-pair plans execute cleanly for both overwrite and accumulate modes."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    n_tboxes, n_q, n_mats, n_cases = 3, 4, 2, 2
    n_pts = n_tboxes * n_q

    sched = list1_canon_csr_schedule(
        np.float64,
        np.float64,
        np.float64,
        has_disp=False,
        has_ext=False,
        accumulate=accumulate,
        transform_kind=transform_kind,
    )
    compiled = sched.compiled(queue).checking_once()
    init = np.arange(1, n_pts + 1, dtype=np.float64)
    res_d = cla.to_device(queue, init.copy())
    starts_d = cla.to_device(queue, np.zeros(n_tboxes + 1, dtype=np.int32))
    empty_i32 = cla.empty(queue, (0,), np.int32)
    empty_f64 = cla.empty(queue, (0,), np.float64)

    compiled(
        canon_mats_T=cla.to_device(queue, np.ones((n_mats, n_q, n_q))),
        mode_coefs=cla.to_device(queue, np.ones(n_pts)),
        result=res_d,
        case_inv_perm=cla.to_device(
            queue, np.tile(np.arange(n_q, dtype=np.int32), (n_cases, 1))
        ),
        case_fwd_perm=cla.to_device(
            queue, np.tile(np.arange(n_q, dtype=np.int32), (n_cases, 1))
        ),
        box_gather_idx=cla.to_device(
            queue, np.arange(n_pts, dtype=np.int32).reshape(n_tboxes, n_q)
        ),
        target_gather_idx=cla.to_device(
            queue, np.arange(n_pts, dtype=np.int32).reshape(n_tboxes, n_q)
        ),
        pairs=cla.to_device(queue, np.zeros(n_tboxes, dtype=np.int64)),
        pair_sbox=Rows(empty_i32, offsets=starts_d),
        pair_mat_id=Rows(empty_i32, offsets=starts_d),
        pair_case=Rows(empty_i32, offsets=starts_d),
        pair_scale=Rows(empty_f64, offsets=starts_d),
    )
    expected = init if accumulate else np.zeros_like(init)
    np.testing.assert_array_equal(res_d.get(queue), expected)


def test_ensure_contiguous_1d_zero_copy_offset_and_strided_copy() -> None:
    """Contiguous offset views are zero-copy; strided views copy cleanly on device."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    raw = np.arange(12, dtype=np.float64)
    buf = cla.to_device(queue, raw)

    offset_view = buf[3:9]
    assert offset_view.offset > 0 and offset_view.flags.c_contiguous
    assert ensure_contiguous_1d(queue, offset_view) is offset_view

    strided_view = buf[1::2]
    assert not strided_view.flags.c_contiguous
    copied = ensure_contiguous_1d(queue, strided_view)
    assert copied is not strided_view and copied.flags.c_contiguous
    np.testing.assert_array_equal(copied.get(queue), raw[1::2])


def test_execute_list1_loopy_promotes_integer_mode_coefs() -> None:
    """Integer mode_coefs (e.g. int64 indicator densities) promote cleanly to float."""
    from types import SimpleNamespace

    from volumential.wranglers.list1_gemm import (
        GroupedOrbitDeviceData,
        GroupedOrbitMatrices,
        List1CanonicalCSRPlan,
        execute_list1_loopy,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    n_q = 4
    n_tboxes = 2
    n_pts = n_tboxes * n_q

    canon_mat = np.arange(1, n_q * n_q + 1, dtype=np.float64).reshape(1, n_q, n_q)
    canon_mat_T = np.ascontiguousarray(np.swapaxes(canon_mat, -1, -2))
    perm = np.arange(n_q, dtype=np.int32).reshape(1, n_q)
    gather = np.arange(n_pts, dtype=np.int64).reshape(n_tboxes, n_q)

    orbit_data = GroupedOrbitMatrices(
        canonical_matrices=canon_mat.reshape(1, 1, n_q, n_q),
        case_to_orbit=np.zeros(1, dtype=np.int32),
        case_fwd_perm=perm,
        case_inv_perm=perm,
        case_sign=np.ones(1, dtype=np.int8),
        mode_nmlz=np.ones((1, n_q), dtype=np.float64),
        exterior_mode_nmlz=np.zeros((1, n_q), dtype=np.float64),
        case_indices=np.zeros(1, dtype=np.int32),
        encoding_base=1,
        encoding_shift=0,
        n_q_points=n_q,
        n_tables=1,
        dim=2,
    )
    orbit_dev = GroupedOrbitDeviceData(
        canon_mats_dev=cla.to_device(queue, canon_mat),
        canon_mats_T_dev=cla.to_device(queue, canon_mat_T),
        case_inv_perm_dev=cla.to_device(queue, perm),
        case_fwd_perm_dev=cla.to_device(queue, perm),
        mode_nmlz0_dev=cla.to_device(queue, np.ones(n_q, dtype=np.float64)),
        exterior_mode_nmlz_dev=cla.to_device(queue, np.zeros((1, n_q), dtype=np.float64)),
    )
    plan = List1CanonicalCSRPlan(
        n_active_boxes=n_tboxes,
        n_tboxes=n_tboxes,
        n_pairs=2,
        box_gather_idx_dev=cla.to_device(queue, gather),
        target_gather_idx_dev=cla.to_device(queue, gather),
        csr_starts_dev=cla.to_device(queue, np.array([0, 1, 2], dtype=np.int32)),
        pair_sbox_dev=cla.to_device(queue, np.array([0, 1], dtype=np.int32)),
        pair_mat_id_dev=cla.to_device(queue, np.array([0, 0], dtype=np.int32)),
        pair_case_dev=cla.to_device(queue, np.array([0, 0], dtype=np.int32)),
        pair_scale_dev=cla.to_device(queue, np.array([1.0, 2.0], dtype=np.float64)),
        disp_source_factor_dev=None,
        target_ext_table_lev_dev=None,
        target_ext_scale_dev=None,
    )

    wrangler = SimpleNamespace()
    coefs_i64 = cla.to_device(queue, np.arange(1, n_pts + 1, dtype=np.int64))
    coefs_f64 = cla.to_device(queue, np.arange(1, n_pts + 1, dtype=np.float64))
    out_i64 = cla.zeros(queue, (n_pts,), dtype=np.float64)
    out_f64 = cla.zeros(queue, (n_pts,), dtype=np.float64)

    execute_list1_loopy(
        wrangler=wrangler,
        queue=queue,
        orbit_data=orbit_data,
        orbit_dev=orbit_dev,
        plan=plan,
        mode_coefs=coefs_i64,
        out_pot=out_i64,
    )
    execute_list1_loopy(
        wrangler=wrangler,
        queue=queue,
        orbit_data=orbit_data,
        orbit_dev=orbit_dev,
        plan=plan,
        mode_coefs=coefs_f64,
        out_pot=out_f64,
    )
    np.testing.assert_allclose(out_i64.get(queue), out_f64.get(queue), rtol=1e-13, atol=1e-13)


def test_reverse_and_zero_stride_1d_views() -> None:
    """Negative-stride views gather/scatter on device; zero-stride reads 1 element."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    _assert_all_obligations_decided(
        reverse_elements_bytes, [reverse_elements_bytes_schedule()]
    )

    raw = np.arange(12, dtype=np.float64)
    buf = cla.to_device(queue, raw)

    # Full reversed view and strided reversed slice
    for view, expected in [
        (buf[::-1], raw[::-1]),
        (buf[10:1:-2], raw[10:1:-2]),
    ]:
        assert view.strides[0] < 0
        gathered = ensure_contiguous_1d(queue, view)
        np.testing.assert_array_equal(gathered.get(queue), expected)

    # Scatter back into reversed view and strided reversed slice without disturbing neighbors
    dst_host = np.full(12, -5.0, dtype=np.float64)
    dst_buf = cla.to_device(queue, dst_host.copy())
    src_vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    src_dev = cla.to_device(queue, src_vals)
    evt = copy_1d_to_strided(queue, src_dev, dst_buf[10:1:-2])
    evt.wait()
    expected_dst = dst_host.copy()
    expected_dst[10:1:-2] = src_vals
    np.testing.assert_array_equal(dst_buf.get(queue), expected_dst)

    # Zero-stride (broadcast) 1D view
    bcast = cla.Array(
        queue,
        (5,),
        np.float64,
        data=buf.base_data,
        offset=3 * np.dtype(np.float64).itemsize,
        strides=(0,),
    )
    np.testing.assert_array_equal(
        ensure_contiguous_1d(queue, bcast).get(queue), np.full(5, 3.0)
    )
    with pytest.raises(ValueError, match="zero-stride"):
        copy_1d_to_strided(queue, src_dev, bcast)


@pytest.mark.parametrize("has_disp", [False, True])
@pytest.mark.parametrize("has_ext", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_list1_cpu_staged_obligations_and_private_window(
    has_disp: bool, has_ext: bool, accumulate: bool
) -> None:
    """Staged CPU List 1 schedules discharge obligations and stage x_s in private memory."""
    from loopty.executor import emit_code

    init_kern = make_list1_target_init_kernel(
        np.float64,
        np.float64,
        np.float64,
        has_disp=has_disp,
        has_ext=has_ext,
        accumulate=accumulate,
    )
    init_sched = list1_target_init_schedule(
        np.float64,
        np.float64,
        np.float64,
        has_disp=has_disp,
        has_ext=has_ext,
        accumulate=accumulate,
    )
    _assert_all_obligations_decided(init_kern, [init_sched])

    if not has_disp and not has_ext and not accumulate:
        staged_kern = make_list1_canon_csr_cpu_staged_kernel(
            np.float64, np.float64, np.float64
        )
        staged_sched = list1_canon_csr_cpu_staged_schedule(
            16, np.float64, np.float64, np.float64
        )
        _assert_all_obligations_decided(staged_kern, [staged_sched])
        code = emit_code(staged_sched)
        assert "double x_s_window[16];" in code


def test_execute_list1_loopy_reversed_output_and_override_cache() -> None:
    """execute_list1_loopy scatters into reversed outputs and bounds override-queue caches."""
    from types import SimpleNamespace

    from volumential.wranglers.list1_gemm import (
        GroupedOrbitDeviceData,
        GroupedOrbitMatrices,
        List1CanonicalCSRPlan,
        _MAX_OVERRIDE_QUEUE_CACHE,
        execute_list1_loopy,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    n_q = 4
    n_tboxes = 2
    n_pts = n_tboxes * n_q

    canon_mat = np.arange(1, n_q * n_q + 1, dtype=np.float64).reshape(1, n_q, n_q)
    canon_mat_T = np.ascontiguousarray(np.swapaxes(canon_mat, -1, -2))
    perm = np.arange(n_q, dtype=np.int32).reshape(1, n_q)
    gather = np.arange(n_pts, dtype=np.int64).reshape(n_tboxes, n_q)

    orbit_data = GroupedOrbitMatrices(
        canonical_matrices=canon_mat.reshape(1, 1, n_q, n_q),
        case_to_orbit=np.zeros(1, dtype=np.int32),
        case_fwd_perm=perm,
        case_inv_perm=perm,
        case_sign=np.ones(1, dtype=np.int8),
        mode_nmlz=np.ones((1, n_q), dtype=np.float64),
        exterior_mode_nmlz=np.zeros((1, n_q), dtype=np.float64),
        case_indices=np.zeros(1, dtype=np.int32),
        encoding_base=1,
        encoding_shift=0,
        n_q_points=n_q,
        n_tables=1,
        dim=2,
    )
    orbit_dev = GroupedOrbitDeviceData(
        canon_mats_dev=cla.to_device(queue, canon_mat),
        canon_mats_T_dev=cla.to_device(queue, canon_mat_T),
        case_inv_perm_dev=cla.to_device(queue, perm),
        case_fwd_perm_dev=cla.to_device(queue, perm),
        mode_nmlz0_dev=cla.to_device(queue, np.ones(n_q, dtype=np.float64)),
        exterior_mode_nmlz_dev=cla.to_device(queue, np.zeros((1, n_q), dtype=np.float64)),
    )
    plan = List1CanonicalCSRPlan(
        n_active_boxes=n_tboxes,
        n_tboxes=n_tboxes,
        n_pairs=2,
        box_gather_idx_dev=cla.to_device(queue, gather),
        target_gather_idx_dev=cla.to_device(queue, gather),
        csr_starts_dev=cla.to_device(queue, np.array([0, 1, 2], dtype=np.int32)),
        pair_sbox_dev=cla.to_device(queue, np.array([0, 1], dtype=np.int32)),
        pair_mat_id_dev=cla.to_device(queue, np.array([0, 0], dtype=np.int32)),
        pair_case_dev=cla.to_device(queue, np.array([0, 0], dtype=np.int32)),
        pair_scale_dev=cla.to_device(queue, np.array([1.0, 2.0], dtype=np.float64)),
        disp_source_factor_dev=None,
        target_ext_table_lev_dev=None,
        target_ext_scale_dev=None,
    )

    wrangler = SimpleNamespace(queue=queue)
    coefs_host = np.arange(1, n_pts + 1, dtype=np.float64)
    coefs_rev_buf = cla.to_device(queue, coefs_host[::-1].copy())
    coefs_rev = coefs_rev_buf[::-1]

    for accumulate in (False, True):
        init_host = np.arange(10, 10 + n_pts, dtype=np.float64)
        out_contig = cla.to_device(queue, init_host.copy())
        out_rev_buf = cla.to_device(queue, init_host[::-1].copy())
        out_rev = out_rev_buf[::-1]

        _, evt_c = execute_list1_loopy(
            wrangler=wrangler,
            queue=queue,
            orbit_data=orbit_data,
            orbit_dev=orbit_dev,
            plan=plan,
            mode_coefs=cla.to_device(queue, coefs_host),
            out_pot=out_contig,
            accumulate=accumulate,
        )
        _, evt_r = execute_list1_loopy(
            wrangler=wrangler,
            queue=queue,
            orbit_data=orbit_data,
            orbit_dev=orbit_dev,
            plan=plan,
            mode_coefs=coefs_rev,
            out_pot=out_rev,
            accumulate=accumulate,
        )
        evt_c.wait()
        evt_r.wait()
        np.testing.assert_allclose(
            out_rev_buf.get(queue)[::-1],
            out_contig.get(queue),
            rtol=1e-13,
            atol=1e-13,
        )

    # Transient override queues stay bounded by _MAX_OVERRIDE_QUEUE_CACHE
    for _ in range(_MAX_OVERRIDE_QUEUE_CACHE + 4):
        q_override = cl.CommandQueue(ctx)
        out_tmp = cla.zeros(q_override, (n_pts,), dtype=np.float64)
        _, evt = execute_list1_loopy(
            wrangler=wrangler,
            queue=q_override,
            orbit_data=orbit_data,
            orbit_dev=orbit_dev,
            plan=plan,
            mode_coefs=cla.to_device(q_override, coefs_host),
            out_pot=out_tmp,
        )
        evt.wait()
    assert len(wrangler._list1_canon_override_executors) <= _MAX_OVERRIDE_QUEUE_CACHE


def test_execute_list1_loopy_cpu_staged_matches_independent_native_reference() -> None:
    """Staged CPU execute_list1_loopy matches independent native reference with precomputed plan fields."""
    from types import SimpleNamespace

    from volumential.wranglers.list1_gemm import (
        GroupedOrbitDeviceData,
        GroupedOrbitMatrices,
        List1CanonicalCSRPlan,
        execute_list1_loopy,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(707)
    n_tboxes, n_active, n_q, n_mats, n_cases = 4, 5, 6, 3, 4
    n_pts = n_active * n_q

    canon_mats = rng.standard_normal((n_mats, n_q, n_q))
    canon_mats_T = np.ascontiguousarray(np.swapaxes(canon_mats, -1, -2))
    case_inv = np.stack([rng.permutation(n_q).astype(np.int32) for _ in range(n_cases)])
    case_fwd = np.stack([rng.permutation(n_q).astype(np.int32) for _ in range(n_cases)])
    box_gather = np.arange(n_pts, dtype=np.int64).reshape(n_active, n_q)
    target_gather = box_gather[:n_tboxes].copy()
    starts = np.array([0, 3, 3, 5, 8], dtype=np.int32)
    counts_i32 = np.diff(starts).astype(np.int32)
    counts_i64 = counts_i32.astype(np.int64)
    n_pairs = int(starts[-1])
    pair_sbox = rng.integers(0, n_active, size=n_pairs, dtype=np.int32)
    pair_mat_id = rng.integers(0, n_mats, size=n_pairs, dtype=np.int32)
    pair_case = rng.integers(0, n_cases, size=n_pairs, dtype=np.int32)
    pair_scale = rng.standard_normal(n_pairs)
    mode_coefs = rng.standard_normal(n_pts)
    init_res = rng.standard_normal(n_pts)

    orbit_data = GroupedOrbitMatrices(
        canonical_matrices=canon_mats.reshape(1, n_mats, n_q, n_q),
        case_to_orbit=np.zeros(n_cases, dtype=np.int32),
        case_fwd_perm=case_fwd,
        case_inv_perm=case_inv,
        case_sign=np.ones(n_cases, dtype=np.int8),
        mode_nmlz=np.ones((1, n_q), dtype=np.float64),
        exterior_mode_nmlz=np.zeros((1, n_q), dtype=np.float64),
        case_indices=np.zeros(1, dtype=np.int32),
        encoding_base=1,
        encoding_shift=0,
        n_q_points=n_q,
        n_tables=1,
        dim=2,
    )
    orbit_dev = GroupedOrbitDeviceData(
        canon_mats_dev=cla.to_device(queue, canon_mats),
        canon_mats_T_dev=cla.to_device(queue, canon_mats_T),
        case_inv_perm_dev=cla.to_device(queue, case_inv),
        case_fwd_perm_dev=cla.to_device(queue, case_fwd),
        mode_nmlz0_dev=cla.to_device(queue, np.ones(n_q, dtype=np.float64)),
        exterior_mode_nmlz_dev=cla.to_device(queue, np.zeros((1, n_q), dtype=np.float64)),
    )
    pair_sbox_d = cla.to_device(queue, pair_sbox)
    pair_mat_id_d = cla.to_device(queue, pair_mat_id)
    pair_case_d = cla.to_device(queue, pair_case)
    pair_scale_d = cla.to_device(queue, pair_scale)
    plan = List1CanonicalCSRPlan(
        n_active_boxes=n_active,
        n_tboxes=n_tboxes,
        n_pairs=n_pairs,
        box_gather_idx_dev=cla.to_device(queue, box_gather),
        target_gather_idx_dev=cla.to_device(queue, target_gather),
        csr_starts_dev=cla.to_device(queue, starts),
        pair_sbox_dev=pair_sbox_d,
        pair_mat_id_dev=pair_mat_id_d,
        pair_case_dev=pair_case_d,
        pair_scale_dev=pair_scale_d,
        disp_source_factor_dev=None,
        target_ext_table_lev_dev=None,
        target_ext_scale_dev=None,
        box_gather_idx_i32_dev=cla.to_device(queue, box_gather.astype(np.int32)),
        target_gather_idx_i32_dev=cla.to_device(queue, target_gather.astype(np.int32)),
        csr_counts_dev=cla.to_device(queue, counts_i64),
        csr_counts_i32_dev=cla.to_device(queue, counts_i32),
        max_pairs=int(counts_i32.max()) + 1,
        pair_sbox_rows_dev=pair_sbox_d,
        pair_mat_id_rows_dev=pair_mat_id_d,
        pair_case_rows_dev=pair_case_d,
        pair_scale_rows_dev=pair_scale_d,
    )

    wrangler = SimpleNamespace(queue=queue)
    for accumulate in (False, True):
        ref_kern = make_list1_canon_csr_kernel(
            np.float64,
            np.float64,
            np.float64,
            has_disp=False,
            has_ext=False,
            accumulate=accumulate,
        )
        res_ref = init_res.copy()
        ref_kern(
            canon_mats_T=canon_mats_T,
            mode_coefs=mode_coefs,
            result=res_ref,
            case_inv_perm=case_inv,
            case_fwd_perm=case_fwd,
            box_gather_idx=box_gather.astype(np.int32),
            target_gather_idx=target_gather.astype(np.int32),
            pairs=counts_i64,
            pair_sbox=Arr.ragged(counts_i64, pair_sbox),
            pair_mat_id=Arr.ragged(counts_i64, pair_mat_id),
            pair_case=Arr.ragged(counts_i64, pair_case),
            pair_scale=Arr.ragged(counts_i64, pair_scale),
        )
        out_dev = cla.to_device(queue, init_res.copy())
        _, evt = execute_list1_loopy(
            wrangler=wrangler,
            queue=queue,
            orbit_data=orbit_data,
            orbit_dev=orbit_dev,
            plan=plan,
            mode_coefs=cla.to_device(queue, mode_coefs),
            out_pot=out_dev,
            transform="cpu",
            accumulate=accumulate,
        )
        evt.wait()
        np.testing.assert_allclose(out_dev.get(queue), res_ref, rtol=1e-12, atol=1e-12)




