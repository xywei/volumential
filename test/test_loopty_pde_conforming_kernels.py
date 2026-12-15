# SPDX-License-Identifier: MIT
"""Verification and parity tests for the Loopty PDE-conforming kernels."""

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

from volumential.wranglers import fmmlib_pde_conforming, pde_conforming
from volumential.wranglers._pde_conforming_loopty_kernels import (
    batched_matvec_schedule,
    compressed_list1_csr_schedule,
    direct_add_l2p_schedule,
    extract_modes_schedule,
    gather_scale_slice_schedule,
    make_batched_matvec_kernel,
    make_compressed_list1_csr_kernel,
    make_direct_add_l2p_kernel,
    make_extract_modes_kernel,
    make_gather_scale_slice_kernel,
    make_octant_butterfly_scatter_kernel,
    make_parity_batched_matvec_kernel,
    octant_butterfly_scatter_schedule,
    parity_batched_matvec_schedule,
    run_batched_matvec,
    run_compressed_list1_csr,
    run_direct_add_l2p,
    run_extract_modes,
    run_gather_scale_slice,
    run_octant_butterfly_scatter,
    run_parity_batched_matvec,
)
from volumential.wranglers.pde_conforming import _pack_parity_matrix

try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


ALL_DTYPES = [
    (np.float32, 1e-5),
    (np.float64, 1e-12),
    (np.complex64, 1e-5),
    (np.complex128, 1e-12),
]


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
            assert fact.status is Status.DECIDED, fact


def _random_array(rng: np.random.Generator, shape: tuple[int, ...], dtype: np.dtype):
    dt = np.dtype(dtype)
    if np.issubdtype(dt, np.complexfloating):
        re = rng.standard_normal(shape)
        im = rng.standard_normal(shape)
        return (re + 1j * im).astype(dt)
    return rng.standard_normal(shape).astype(dt)


def test_no_raw_loopy_in_pde_conforming_wranglers() -> None:
    """Verify zero raw make_kernel( calls and no import loopy remain."""
    for mod in (pde_conforming, fmmlib_pde_conforming):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "make_kernel(" not in src, f"raw make_kernel found in {mod.__file__}"
        assert "import loopy" not in src, f"import loopy found in {mod.__file__}"


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_extract_modes_obligations(dtype) -> None:
    kern = make_extract_modes_kernel(dtype)
    schedules = [
        extract_modes_schedule(dtype, "cpu"),
        extract_modes_schedule(dtype, "gpu", wg_size=4),
    ]
    _assert_all_obligations_decided(kern, schedules)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("has_box_scale", [False, True])
@pytest.mark.parametrize("has_out_scale", [False, True])
@pytest.mark.parametrize("has_box_indices", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_batched_matvec_obligations(
    dtype, has_box_scale, has_out_scale, has_box_indices, accumulate
) -> None:
    kern = make_batched_matvec_kernel(
        dtype,
        has_box_scale=has_box_scale,
        has_out_scale=has_out_scale,
        has_box_indices=has_box_indices,
        accumulate=accumulate,
    )
    schedules = [
        batched_matvec_schedule(
            dtype,
            has_box_scale=has_box_scale,
            has_out_scale=has_out_scale,
            has_box_indices=has_box_indices,
            accumulate=accumulate,
            transform_kind="cpu",
        ),
        batched_matvec_schedule(
            dtype,
            has_box_scale=has_box_scale,
            has_out_scale=has_out_scale,
            has_box_indices=has_box_indices,
            accumulate=accumulate,
            transform_kind="gpu",
            wg_size=4,
        ),
    ]
    _assert_all_obligations_decided(kern, schedules)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("has_box_scale", [False, True])
@pytest.mark.parametrize("has_out_scale", [False, True])
@pytest.mark.parametrize("has_box_indices", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_parity_batched_matvec_obligations(
    dtype, has_box_scale, has_out_scale, has_box_indices, accumulate
) -> None:
    kern = make_parity_batched_matvec_kernel(
        dtype,
        has_box_scale=has_box_scale,
        has_out_scale=has_out_scale,
        has_box_indices=has_box_indices,
        accumulate=accumulate,
    )
    schedules = [
        parity_batched_matvec_schedule(
            dtype,
            has_box_scale=has_box_scale,
            has_out_scale=has_out_scale,
            has_box_indices=has_box_indices,
            accumulate=accumulate,
            transform_kind="cpu",
        ),
        parity_batched_matvec_schedule(
            dtype,
            has_box_scale=has_box_scale,
            has_out_scale=has_out_scale,
            has_box_indices=has_box_indices,
            accumulate=accumulate,
            transform_kind="gpu",
            wg_size=4,
        ),
    ]
    _assert_all_obligations_decided(kern, schedules)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("accumulate", [False, True])
def test_octant_butterfly_scatter_obligations(dtype, accumulate) -> None:
    kern = make_octant_butterfly_scatter_kernel(dtype, accumulate=accumulate)
    schedules = [
        octant_butterfly_scatter_schedule(
            dtype, accumulate=accumulate, transform_kind="cpu"
        ),
        octant_butterfly_scatter_schedule(
            dtype, accumulate=accumulate, transform_kind="gpu", wg_size=4
        ),
    ]
    _assert_all_obligations_decided(kern, schedules)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("has_disp", [False, True])
def test_compressed_list1_csr_obligations(dtype, has_disp) -> None:
    kern = make_compressed_list1_csr_kernel(dtype, has_disp=has_disp)
    schedules = [
        compressed_list1_csr_schedule(
            dtype, has_disp=has_disp, transform_kind="cpu"
        ),
        compressed_list1_csr_schedule(
            dtype, has_disp=has_disp, transform_kind="gpu", split_h=False
        ),
        compressed_list1_csr_schedule(
            dtype, has_disp=has_disp, transform_kind="gpu", wg_size=4, split_h=True
        ),
    ]
    _assert_all_obligations_decided(kern, schedules)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_direct_add_l2p_and_gather_scale_slice_obligations(dtype) -> None:
    kern_add = make_direct_add_l2p_kernel(dtype)
    _assert_all_obligations_decided(
        kern_add,
        [
            direct_add_l2p_schedule(dtype, "cpu"),
            direct_add_l2p_schedule(dtype, "gpu", wg_size=4),
        ],
    )
    kern_slice = make_gather_scale_slice_kernel(dtype)
    _assert_all_obligations_decided(
        kern_slice,
        [
            gather_scale_slice_schedule(dtype, "cpu"),
            gather_scale_slice_schedule(dtype, "gpu", wg_size=4),
        ],
    )


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize(("dtype", "rtol"), ALL_DTYPES)
def test_extract_modes_native_matches_opencl(transform_kind: str, dtype, rtol: float) -> None:
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(11)

    n_boxes, n_q, n_modes = 5, 16, 10
    x = _random_array(rng, (n_boxes, n_q), dtype)
    mode_idx = rng.choice(n_q, size=n_modes, replace=False).astype(np.int32)

    kern = make_extract_modes_kernel(dtype)
    out_native = np.zeros((n_boxes, n_modes), dtype=dtype)
    kern(x=x, mode_idx=mode_idx, out=out_native)

    # Nonzero-offset view on x
    pad = 2
    x_buf = cla.to_device(
        queue, np.vstack([np.zeros((pad, n_q), dtype=dtype), x])
    )
    x_view = x_buf[pad:]
    assert x_view.offset > 0

    sched = extract_modes_schedule(dtype, transform_kind, wg_size=4)
    compiled = sched.compiled(queue).checking_once()
    out_dev = cla.empty(queue, (n_boxes, n_modes), dtype=dtype)
    mode_idx_d = cla.to_device(queue, mode_idx)
    for _ in range(2):
        compiled(x=x_view, mode_idx=mode_idx_d, out=out_dev)
    np.testing.assert_allclose(out_dev.get(queue), out_native, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize(("dtype", "rtol"), [(np.float64, 1e-12), (np.complex128, 1e-12)])
@pytest.mark.parametrize("has_box_scale", [False, True])
@pytest.mark.parametrize("has_out_scale", [False, True])
@pytest.mark.parametrize("has_box_indices", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_batched_matvec_native_matches_opencl(
    transform_kind: str,
    dtype,
    rtol: float,
    has_box_scale: bool,
    has_out_scale: bool,
    has_box_indices: bool,
    accumulate: bool,
) -> None:
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(22)

    n_boxes, n_x_boxes, n_out_boxes, n_in, n_out = 4, 7, 6, 5, 6
    x_rows = n_x_boxes if has_box_indices else n_boxes
    o_rows = n_out_boxes if has_box_indices else n_boxes
    x = _random_array(rng, (x_rows, n_in), dtype)
    mat = _random_array(rng, (n_out, n_in), dtype)
    init_out = _random_array(rng, (o_rows, n_out), dtype)

    extra_nat = {}
    extra_dev = {}
    if has_box_indices:
        src_idx = rng.integers(0, n_x_boxes, size=n_boxes, dtype=np.int32)
        dst_idx = rng.choice(n_out_boxes, size=n_boxes, replace=False).astype(np.int32)
        extra_nat.update(src_idx=src_idx, dst_idx=dst_idx)
        extra_dev.update(
            src_idx=cla.to_device(queue, src_idx),
            dst_idx=cla.to_device(queue, dst_idx),
        )
    if has_box_scale:
        bs = _random_array(rng, (n_boxes,), dtype)
        extra_nat["box_scale"] = bs
        extra_dev["box_scale"] = cla.to_device(queue, bs)
    if has_out_scale:
        os_ = _random_array(rng, (n_out,), dtype)
        extra_nat["out_scale"] = os_
        extra_dev["out_scale"] = cla.to_device(queue, os_)

    kern = make_batched_matvec_kernel(
        dtype,
        has_box_scale=has_box_scale,
        has_out_scale=has_out_scale,
        has_box_indices=has_box_indices,
        accumulate=accumulate,
    )
    out_nat = init_out.copy()
    kern(x=x, mat=mat, out=out_nat, **extra_nat)

    pad = 2
    out_buf = cla.to_device(
        queue, np.vstack([np.full((pad, n_out), 7, dtype=dtype), init_out])
    )
    out_view = out_buf[pad:]
    assert out_view.offset > 0

    sched = batched_matvec_schedule(
        dtype,
        has_box_scale=has_box_scale,
        has_out_scale=has_out_scale,
        has_box_indices=has_box_indices,
        accumulate=accumulate,
        transform_kind=transform_kind,
        wg_size=4,
    )
    compiled = sched.compiled(queue).checking_once()
    compiled(
        x=cla.to_device(queue, x),
        mat=cla.to_device(queue, mat),
        out=out_view,
        **extra_dev,
    )
    np.testing.assert_allclose(out_view.get(queue), out_nat, rtol=rtol, atol=rtol)
    np.testing.assert_array_equal(
        out_buf[:pad].get(queue), np.full((pad, n_out), 7, dtype=dtype)
    )


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize(("dtype", "rtol"), ALL_DTYPES)
@pytest.mark.parametrize("has_box_indices", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_parity_batched_matvec_native_matches_opencl_including_empty_rows(
    transform_kind: str, dtype, rtol: float, has_box_indices: bool, accumulate: bool
) -> None:
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(33)

    n_boxes, n_x_boxes, n_out_boxes, n_in, n_out = 4, 6, 7, 8, 6
    x_rows = n_x_boxes if has_box_indices else n_boxes
    o_rows = n_out_boxes if has_box_indices else n_boxes
    x = _random_array(rng, (x_rows, n_in), dtype)
    # Build a sparse parity-like matrix with an explicitly empty row (row 2)
    mat_dense = _random_array(rng, (n_out, n_in), dtype)
    mat_dense[2, :] = 0
    mat_dense[mat_dense != 0] *= (rng.random(mat_dense.shape)[mat_dense != 0] > 0.5)
    pmat = _pack_parity_matrix(queue, mat_dense, tol=0.0)

    init_out = _random_array(rng, (o_rows, n_out), dtype)
    box_scale = _random_array(rng, (n_boxes,), dtype)
    out_scale = _random_array(rng, (n_out,), dtype)

    row_counts_h = pmat.row_counts_dev.get(queue)
    mat_vals_h = pmat.mat_vals_rows_dev.get(queue)
    col_idx_h = pmat.col_idx_rows_dev.get(queue)

    extra_nat = dict(box_scale=box_scale, out_scale=out_scale)
    extra_dev = dict(
        box_scale=cla.to_device(queue, box_scale),
        out_scale=cla.to_device(queue, out_scale),
    )
    if has_box_indices:
        src_idx = rng.integers(0, n_x_boxes, size=n_boxes, dtype=np.int32)
        dst_idx = rng.choice(n_out_boxes, size=n_boxes, replace=False).astype(np.int32)
        extra_nat.update(src_idx=src_idx, dst_idx=dst_idx)
        extra_dev.update(
            src_idx=cla.to_device(queue, src_idx),
            dst_idx=cla.to_device(queue, dst_idx),
        )

    kern = make_parity_batched_matvec_kernel(
        dtype,
        has_box_scale=True,
        has_out_scale=True,
        has_box_indices=has_box_indices,
        accumulate=accumulate,
    )
    out_nat = init_out.copy()
    kern(
        x=x,
        row_nnz=row_counts_h,
        mat_vals=Arr.ragged(row_counts_h, mat_vals_h),
        col_idx=Arr.ragged(row_counts_h, col_idx_h),
        out=out_nat,
        **extra_nat,
    )

    pad = 3
    out_buf = cla.to_device(
        queue, np.vstack([np.full((pad, n_out), 5, dtype=dtype), init_out])
    )
    out_view = out_buf[pad:]
    assert out_view.offset > 0

    sched = parity_batched_matvec_schedule(
        dtype,
        has_box_scale=True,
        has_out_scale=True,
        has_box_indices=has_box_indices,
        accumulate=accumulate,
        transform_kind=transform_kind,
        wg_size=4,
    )
    compiled = sched.compiled(queue).checking_once()
    compiled(
        x=cla.to_device(queue, x),
        row_nnz=pmat.row_counts_dev,
        mat_vals=Rows(pmat.mat_vals_rows_dev, offsets=pmat.row_starts_dev),
        col_idx=Rows(pmat.col_idx_rows_dev, offsets=pmat.row_starts_dev),
        out=out_view,
        **extra_dev,
    )
    np.testing.assert_allclose(out_view.get(queue), out_nat, rtol=rtol, atol=rtol)
    np.testing.assert_array_equal(
        out_buf[:pad].get(queue), np.full((pad, n_out), 5, dtype=dtype)
    )

    # All-zero parity sparse matrix (n_nnz_actual == 0)
    pmat_zero = _pack_parity_matrix(queue, np.zeros((n_out, n_in), dtype=dtype), tol=0.0)
    out_zero = cla.to_device(queue, init_out.copy())
    compiled(
        x=cla.to_device(queue, x),
        row_nnz=pmat_zero.row_counts_dev,
        mat_vals=Rows(pmat_zero.mat_vals_rows_dev, offsets=pmat_zero.row_starts_dev),
        col_idx=Rows(pmat_zero.col_idx_rows_dev, offsets=pmat_zero.row_starts_dev),
        out=out_zero,
        **extra_dev,
    )
    expected_zero = init_out.copy()
    if not accumulate:
        if has_box_indices:
            expected_zero[extra_nat["dst_idx"]] = 0
        else:
            expected_zero[:] = 0
    np.testing.assert_allclose(out_zero.get(queue), expected_zero, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize(("dtype", "rtol"), ALL_DTYPES)
@pytest.mark.parametrize("accumulate", [False, True])
def test_octant_butterfly_scatter_native_matches_opencl(
    transform_kind: str, dtype, rtol: float, accumulate: bool
) -> None:
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(44)

    n_boxes, n_par, n_oct, n_q = 4, 4, 3, 9
    n_pts = n_boxes * n_q + 5
    y_oct = _random_array(rng, (n_boxes, n_par, n_oct), dtype)
    node_oct_idx = rng.integers(0, n_oct, size=n_q, dtype=np.int32)
    node_par_signs = rng.choice([-1.0, 1.0], size=(n_q, n_par)).astype(dtype)
    tgt_gidx = rng.permutation(n_pts)[: n_boxes * n_q].reshape(n_boxes, n_q).astype(np.int32)
    init_pot = _random_array(rng, (n_pts,), dtype)

    kern = make_octant_butterfly_scatter_kernel(dtype, accumulate=accumulate)
    pot_nat = init_pot.copy()
    kern(
        y_oct=y_oct,
        node_oct_idx=node_oct_idx,
        node_par_signs=node_par_signs,
        tgt_gidx=tgt_gidx,
        pot=pot_nat,
    )

    pad = 3
    pot_buf = cla.to_device(
        queue, np.concatenate([np.full(pad, 2, dtype=dtype), init_pot])
    )
    pot_view = pot_buf[pad:]
    assert pot_view.offset > 0

    sched = octant_butterfly_scatter_schedule(
        dtype, accumulate=accumulate, transform_kind=transform_kind, wg_size=4
    )
    compiled = sched.compiled(queue).checking_once()
    compiled(
        y_oct=cla.to_device(queue, y_oct),
        node_oct_idx=cla.to_device(queue, node_oct_idx),
        node_par_signs=cla.to_device(queue, node_par_signs),
        tgt_gidx=cla.to_device(queue, tgt_gidx),
        pot=pot_view,
    )
    np.testing.assert_allclose(pot_view.get(queue), pot_nat, rtol=rtol, atol=rtol)
    np.testing.assert_array_equal(
        pot_buf[:pad].get(queue), np.full(pad, 2, dtype=dtype)
    )


@pytest.mark.parametrize(
    ("transform_kind", "wg_size", "split_h"),
    [
        ("cpu", 1, False),
        ("gpu", 1, False),
        ("gpu", 4, True),
    ],
)
@pytest.mark.parametrize(("dtype", "rtol"), ALL_DTYPES)
@pytest.mark.parametrize("has_disp", [False, True])
def test_compressed_list1_csr_native_matches_opencl(
    transform_kind: str, wg_size: int, split_h: bool, dtype, rtol: float, has_disp: bool
) -> None:
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(55)

    n_active, n_tboxes, n_src, n_tgt, n_cases = 6, 4, 5, 10, 3
    starts = np.array([0, 2, 2, 5, 7], dtype=np.int32)
    counts = np.diff(starts).astype(np.int64)
    n_pairs = int(starts[-1])

    src_l2 = _random_array(rng, (n_active, n_src), dtype)
    T_cases_T = _random_array(rng, (n_cases, n_src, n_tgt), dtype)
    pair_sbox = rng.integers(0, n_active, size=n_pairs, dtype=np.int32)
    pair_cid = rng.integers(0, n_cases, size=n_pairs, dtype=np.int32)
    pair_scale = _random_array(rng, (n_pairs,), dtype)

    extra_nat = {}
    extra_dev = {}
    if has_disp:
        bdm = _random_array(rng, (n_active,), dtype)
        extra_nat["box_disp_mass"] = bdm
        extra_dev["box_disp_mass"] = cla.to_device(queue, bdm)

    kern = make_compressed_list1_csr_kernel(dtype, has_disp=has_disp)
    u_nat = np.zeros((n_tboxes, n_tgt), dtype=dtype)
    kern(
        src_l2=src_l2,
        T_cases_T=T_cases_T,
        pairs=counts,
        pair_sbox=Arr.ragged(counts, pair_sbox),
        pair_cid=Arr.ragged(counts, pair_cid),
        pair_scale=Arr.ragged(counts, pair_scale),
        u_H=u_nat,
        **extra_nat,
    )

    sched = compressed_list1_csr_schedule(
        dtype,
        has_disp=has_disp,
        transform_kind=transform_kind,
        wg_size=wg_size,
        split_h=split_h,
    )
    compiled = sched.compiled(queue).checking_once()
    starts_d = cla.to_device(queue, starts)
    u_dev = cla.empty(queue, (n_tboxes, n_tgt), dtype=dtype)
    compiled(
        src_l2=cla.to_device(queue, src_l2),
        T_cases_T=cla.to_device(queue, T_cases_T),
        pairs=cla.to_device(queue, counts),
        pair_sbox=Rows(cla.to_device(queue, pair_sbox), offsets=starts_d),
        pair_cid=Rows(cla.to_device(queue, pair_cid), offsets=starts_d),
        pair_scale=Rows(cla.to_device(queue, pair_scale), offsets=starts_d),
        u_H=u_dev,
        **extra_dev,
    )
    np.testing.assert_allclose(u_dev.get(queue), u_nat, rtol=rtol, atol=rtol)

    # Zero-pair CSR plan produces exact zeros
    starts_zero = cla.to_device(queue, np.zeros(n_tboxes + 1, dtype=np.int32))
    counts_zero = cla.to_device(queue, np.zeros(n_tboxes, dtype=np.int64))
    u_zero = cla.to_device(queue, np.ones((n_tboxes, n_tgt), dtype=dtype))
    compiled(
        src_l2=cla.to_device(queue, src_l2),
        T_cases_T=cla.to_device(queue, T_cases_T),
        pairs=counts_zero,
        pair_sbox=Rows(cla.empty(queue, (0,), np.int32), offsets=starts_zero),
        pair_cid=Rows(cla.empty(queue, (0,), np.int32), offsets=starts_zero),
        pair_scale=Rows(cla.empty(queue, (0,), dtype), offsets=starts_zero),
        u_H=u_zero,
        **extra_dev,
    )
    np.testing.assert_array_equal(u_zero.get(queue), np.zeros((n_tboxes, n_tgt), dtype=dtype))


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize(("dtype", "rtol"), ALL_DTYPES)
def test_direct_add_l2p_and_gather_scale_slice_native_matches_opencl(
    transform_kind: str, dtype, rtol: float
) -> None:
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(66)

    n_lev, n_loc_boxes, n_loc_coeffs, n_tboxes, n_tgt_h, n_copy = 4, 7, 11, 8, 9, 6
    local_exps = _random_array(rng, (n_loc_boxes, n_loc_coeffs), dtype)
    tgt_pos = rng.choice(n_tboxes, size=n_lev, replace=False).astype(np.int32)
    loc_idx = rng.integers(0, n_loc_boxes, size=n_lev, dtype=np.int32)
    h_scale = _random_array(rng, (n_copy,), dtype)
    init_u = _random_array(rng, (n_tboxes, n_tgt_h), dtype)

    # 1. direct_add_l2p on nonzero-offset local_exps view
    kern_add = make_direct_add_l2p_kernel(dtype)
    u_nat = init_u.copy()
    kern_add(
        local_exps=local_exps,
        tgt_pos=tgt_pos,
        loc_idx=loc_idx,
        h_scale=h_scale,
        u_H=u_nat,
    )

    pad = 2
    loc_buf = cla.to_device(
        queue, np.vstack([np.zeros((pad, n_loc_coeffs), dtype=dtype), local_exps])
    )
    loc_view = loc_buf[pad:]
    assert loc_view.offset > 0

    sched_add = direct_add_l2p_schedule(dtype, transform_kind, wg_size=4)
    c_add = sched_add.compiled(queue).checking_once()
    u_dev = cla.to_device(queue, init_u.copy())
    c_add(
        local_exps=loc_view,
        tgt_pos=cla.to_device(queue, tgt_pos),
        loc_idx=cla.to_device(queue, loc_idx),
        h_scale=cla.to_device(queue, h_scale),
        u_H=u_dev,
    )
    np.testing.assert_allclose(u_dev.get(queue), u_nat, rtol=rtol, atol=rtol)

    # 2. gather_scale_slice with both offset=0 and offset>0
    kern_sl = make_gather_scale_slice_kernel(dtype)
    sched_sl = gather_scale_slice_schedule(dtype, transform_kind, wg_size=4)
    c_sl = sched_sl.compiled(queue).checking_once()
    loc_idx_d = cla.to_device(queue, loc_idx)
    for slice_offset, n_slice in [(0, n_loc_coeffs), (3, 5)]:
        sc = _random_array(rng, (n_slice,), dtype)
        out_nat = np.zeros((n_lev, n_slice), dtype=dtype)
        kern_sl(
            local_exps=local_exps,
            loc_idx=loc_idx,
            slice_scale=sc,
            slice_offset=slice_offset,
            slice_out=out_nat,
        )
        out_dev = cla.empty(queue, (n_lev, n_slice), dtype=dtype)
        c_sl(
            local_exps=loc_view,
            loc_idx=loc_idx_d,
            slice_scale=cla.to_device(queue, sc),
            slice_offset=slice_offset,
            slice_out=out_dev,
        )
        np.testing.assert_allclose(out_dev.get(queue), out_nat, rtol=rtol, atol=rtol)


def test_empty_box_and_zero_slice_runners_are_safe() -> None:
    """All high-level runners handle n_boxes == 0 / n_slice == 0 cleanly."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    class _Owner:
        pass

    owner = _Owner()
    dt = np.float64

    evts = [
        run_extract_modes(
            owner,
            queue,
            cla.empty(queue, (0, 4), dt),
            cla.to_device(queue, np.arange(2, dtype=np.int32)),
            cla.empty(queue, (0, 2), dt),
            transform_kind="cpu",
            wg_size=1,
        ),
        run_batched_matvec(
            owner,
            queue,
            cla.empty(queue, (0, 3), dt),
            cla.to_device(queue, np.ones((2, 3), dtype=dt)),
            cla.empty(queue, (0, 2), dt),
            transform_kind="gpu",
            wg_size=4,
        ),
        run_parity_batched_matvec(
            owner,
            queue,
            cla.empty(queue, (0, 3), dt),
            _pack_parity_matrix(queue, np.ones((2, 3), dtype=dt), tol=0.0),
            cla.empty(queue, (0, 2), dt),
            transform_kind="gpu",
            wg_size=4,
        ),
        run_octant_butterfly_scatter(
            owner,
            queue,
            cla.empty(queue, (0, 4), dt),
            cla.to_device(queue, np.zeros(4, dtype=np.int32)),
            cla.to_device(queue, np.ones((4, 2), dtype=dt)),
            cla.empty(queue, (0, 4), np.int32),
            cla.to_device(queue, np.zeros(4, dtype=dt)),
            n_par=2,
            n_oct=2,
            accumulate=False,
            transform_kind="gpu",
            wg_size=4,
        ),
        run_compressed_list1_csr(
            owner,
            queue,
            cla.empty(queue, (0, 3), dt),
            cla.to_device(queue, np.ones((1, 3, 2), dtype=dt)),
            cla.empty(queue, (0,), np.int64),
            cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            cla.empty(queue, (0,), np.int32),
            cla.empty(queue, (0,), np.int32),
            cla.empty(queue, (0,), dt),
            cla.empty(queue, (0, 2), dt),
            transform_kind="gpu",
            wg_size=4,
        ),
        run_direct_add_l2p(
            owner,
            queue,
            cla.to_device(queue, np.ones((2, 4), dtype=dt)),
            cla.empty(queue, (0,), np.int32),
            cla.empty(queue, (0,), np.int32),
            cla.to_device(queue, np.ones(3, dtype=dt)),
            cla.to_device(queue, np.zeros((2, 4), dtype=dt)),
            transform_kind="gpu",
            wg_size=4,
        ),
        run_gather_scale_slice(
            owner,
            queue,
            cla.to_device(queue, np.ones((2, 4), dtype=dt)),
            cla.empty(queue, (0,), np.int32),
            cla.to_device(queue, np.ones(3, dtype=dt)),
            0,
            cla.empty(queue, (0, 3), dt),
            transform_kind="gpu",
            wg_size=4,
        ),
    ]
    cl.wait_for_events(evts)
