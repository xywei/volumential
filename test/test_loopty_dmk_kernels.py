# SPDX-License-Identifier: MIT
"""Verification and native-vs-OpenCL parity tests for the Loopty DMK kernels."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import pytest
from lanky.ledger import Status
from loopty import Arr, Rows
from loopty.compiled import SlowCall
from loopty.oracle import IslOracle
from loopty.typing import facts_for

from volumential.dmk import loopy_kernels
from volumential.dmk._dmk_loopty_kernels import (
    contract_axis_schedule,
    csr_counts_from_starts,
    csr_counts_from_starts_schedule,
    csr_sog_axis_schedule,
    csr_sog_reduce_schedule,
    fill_iota_i32,
    fill_iota_i32_schedule,
    gather_boxes_schedule,
    gather_leaf_particles_schedule,
    leaf_laplacian_step_schedule,
    leaf_scaled_add_schedule,
    make_contract_axis_kernel,
    make_csr_sog_axis_kernel,
    make_csr_sog_reduce_kernel,
    make_gather_boxes_kernel,
    make_gather_leaf_particles_kernel,
    make_leaf_laplacian_step_kernel,
    make_leaf_scaled_add_kernel,
    make_pw_axis_shift_kernel,
    make_pw_axis_shift_symbol_kernel,
    make_pw_colleague_translate_kernel,
    make_scatter_boxes_kernel,
    make_scatter_leaf_particles_kernel,
    make_sog_axis_reduce_kernel,
    make_sog_axis_sweep_kernel,
    pw_axis_shift_schedule,
    pw_axis_shift_symbol_schedule,
    pw_colleague_translate_schedule,
    scatter_boxes_schedule,
    scatter_leaf_particles_schedule,
    sog_axis_reduce_schedule,
    sog_axis_sweep_schedule,
    split_optional_index,
    split_optional_index_schedule,
    unpack_shift_ids_2d,
    unpack_shift_ids_3d,
    unpack_shift_ids_schedule,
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
            assert fact.status is Status.DECIDED, fact


def _random_array(rng: np.random.Generator, shape: tuple[int, ...], dtype: np.dtype):
    dt = np.dtype(dtype)
    if np.issubdtype(dt, np.complexfloating):
        re = rng.standard_normal(shape)
        im = rng.standard_normal(shape)
        return (re + 1j * im).astype(dt)
    return rng.standard_normal(shape).astype(dt)


# ---------------------------------------------------------------------------
# 1. Static hygiene & formal obligation verification across all DMK kernels
# ---------------------------------------------------------------------------


def test_no_raw_loopy_make_kernel_in_dmk_loopy_kernels() -> None:
    """Verify zero raw lp.make_kernel calls and no loopy import remain in loopy_kernels.py."""
    src = Path(loopy_kernels.__file__).read_text(encoding="utf-8")
    assert "make_kernel(" not in src, "raw make_kernel found in loopy_kernels.py"
    assert "import loopy" not in src, "import loopy found in loopy_kernels.py"


def test_helper_kernels_obligations_and_schedules() -> None:
    """All device index/CSR helper kernels and CPU/GPU schedules are decided."""
    cases = [
        (
            split_optional_index,
            [
                split_optional_index_schedule("cpu"),
                split_optional_index_schedule("gpu", wg_size=4),
            ],
        ),
        (
            csr_counts_from_starts,
            [
                csr_counts_from_starts_schedule("cpu"),
                csr_counts_from_starts_schedule("gpu", wg_size=4),
            ],
        ),
        (
            unpack_shift_ids_2d,
            [
                unpack_shift_ids_schedule(2, "cpu"),
                unpack_shift_ids_schedule(2, "gpu", wg_size=4),
            ],
        ),
        (
            unpack_shift_ids_3d,
            [
                unpack_shift_ids_schedule(3, "cpu"),
                unpack_shift_ids_schedule(3, "gpu", wg_size=4),
            ],
        ),
        (
            fill_iota_i32,
            [
                fill_iota_i32_schedule("cpu"),
                fill_iota_i32_schedule("gpu", wg_size=4),
            ],
        ),
    ]
    for kern, scheds in cases:
        _assert_all_obligations_decided(kern, scheds)


@pytest.mark.parametrize(
    ("x_dtype", "mat_dtype", "out_dtype"),
    [
        (np.float32, np.float32, np.float32),
        (np.float64, np.float64, np.float64),
        (np.complex64, np.complex64, np.complex64),
        (np.complex128, np.complex128, np.complex128),
        (np.float64, np.complex128, np.complex128),
        (np.complex128, np.complex128, np.float64),
        (np.complex64, np.complex64, np.float32),
    ],
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_contract_axis_obligations_and_schedules(
    x_dtype, mat_dtype, out_dtype, accumulate: bool
) -> None:
    """All contract_axis variants and CPU/GPU schedules are formally decided."""
    kern = make_contract_axis_kernel(
        x_dtype, mat_dtype, out_dtype, accumulate=accumulate
    )
    scheds = [
        contract_axis_schedule(
            x_dtype,
            mat_dtype,
            out_dtype,
            accumulate=accumulate,
            transform_kind="cpu",
        ),
        contract_axis_schedule(
            x_dtype,
            mat_dtype,
            out_dtype,
            accumulate=accumulate,
            transform_kind="gpu",
            wg_size=4,
        ),
    ]
    _assert_all_obligations_decided(kern, scheds)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(
    ("src_dtype", "sym_dtype", "shift_dtype", "out_dtype"),
    [
        (np.complex128, np.float64, np.complex128, np.complex128),
        (np.complex128, np.complex128, np.complex128, np.complex128),
        (np.complex64, np.float32, np.complex64, np.complex64),
        (np.complex64, np.complex64, np.complex64, np.complex64),
    ],
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_pw_colleague_translate_obligations_and_schedules(
    dim: int, src_dtype, sym_dtype, shift_dtype, out_dtype, accumulate: bool
) -> None:
    """All 2D/3D CSR pw_colleague_translate kernels and CPU/GPU schedules are decided."""
    kern = make_pw_colleague_translate_kernel(
        dim, src_dtype, sym_dtype, shift_dtype, out_dtype, accumulate=accumulate
    )
    scheds = [
        pw_colleague_translate_schedule(
            dim,
            src_dtype,
            sym_dtype,
            shift_dtype,
            out_dtype,
            accumulate=accumulate,
            transform_kind="cpu",
        ),
        pw_colleague_translate_schedule(
            dim,
            src_dtype,
            sym_dtype,
            shift_dtype,
            out_dtype,
            accumulate=accumulate,
            transform_kind="gpu",
            wg_size=4,
        ),
    ]
    _assert_all_obligations_decided(kern, scheds)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_gather_scatter_obligations_and_schedules(dtype) -> None:
    """Box and leaf-particle gather/scatter kernels and CPU/GPU schedules are decided."""
    _assert_all_obligations_decided(
        make_gather_boxes_kernel(dtype),
        [
            gather_boxes_schedule(dtype, "cpu"),
            gather_boxes_schedule(dtype, "gpu", wg_size=4),
        ],
    )
    for acc in (False, True):
        _assert_all_obligations_decided(
            make_scatter_boxes_kernel(dtype, accumulate=acc),
            [
                scatter_boxes_schedule(dtype, accumulate=acc, transform_kind="cpu"),
                scatter_boxes_schedule(
                    dtype, accumulate=acc, transform_kind="gpu", wg_size=4
                ),
            ],
        )
        _assert_all_obligations_decided(
            make_scatter_leaf_particles_kernel(dtype, dtype, accumulate=acc),
            [
                scatter_leaf_particles_schedule(
                    dtype, dtype, accumulate=acc, transform_kind="cpu"
                ),
                scatter_leaf_particles_schedule(
                    dtype, dtype, accumulate=acc, transform_kind="gpu", wg_size=4
                ),
            ],
        )
    for w_dt in (None, np.float64 if dtype in (np.float64, np.complex128) else np.float32):
        _assert_all_obligations_decided(
            make_gather_leaf_particles_kernel(dtype, w_dt, dtype),
            [
                gather_leaf_particles_schedule(
                    dtype, w_dt, dtype, transform_kind="cpu"
                ),
                gather_leaf_particles_schedule(
                    dtype, w_dt, dtype, transform_kind="gpu", wg_size=4
                ),
            ],
        )


@pytest.mark.parametrize(
    ("val_dtype", "sym_dtype", "shift_dtype", "out_dtype"),
    [
        (np.complex128, np.float64, np.complex128, np.complex128),
        (np.complex128, np.complex128, np.complex128, np.complex128),
        (np.complex64, np.complex64, np.complex64, np.complex64),
    ],
)
def test_directional_pw_obligations_and_schedules(
    val_dtype, sym_dtype, shift_dtype, out_dtype
) -> None:
    """Directional PW shift and fused shift+symbol kernels and schedules are decided."""
    mid_dt = np.result_type(val_dtype, shift_dtype)
    _assert_all_obligations_decided(
        make_pw_axis_shift_kernel(val_dtype, shift_dtype, mid_dt),
        [
            pw_axis_shift_schedule(
                val_dtype, shift_dtype, mid_dt, transform_kind="cpu"
            ),
            pw_axis_shift_schedule(
                val_dtype, shift_dtype, mid_dt, transform_kind="gpu", wg_size=4
            ),
        ],
    )
    for acc in (False, True):
        _assert_all_obligations_decided(
            make_pw_axis_shift_symbol_kernel(
                val_dtype, sym_dtype, shift_dtype, out_dtype, accumulate=acc
            ),
            [
                pw_axis_shift_symbol_schedule(
                    val_dtype,
                    sym_dtype,
                    shift_dtype,
                    out_dtype,
                    accumulate=acc,
                    transform_kind="cpu",
                ),
                pw_axis_shift_symbol_schedule(
                    val_dtype,
                    sym_dtype,
                    shift_dtype,
                    out_dtype,
                    accumulate=acc,
                    transform_kind="gpu",
                    wg_size=4,
                ),
            ],
        )


@pytest.mark.parametrize("val_dtype", [np.float32, np.float64, np.complex128])
def test_box_dmk_sog_and_laplacian_obligations_and_schedules(val_dtype) -> None:
    """Box-DMK directional SOG, CSR SOG, and Laplacian tail kernels/schedules are decided."""
    for is_first in (False, True):
        _assert_all_obligations_decided(
            make_sog_axis_sweep_kernel(val_dtype, is_first=is_first),
            [
                sog_axis_sweep_schedule(
                    val_dtype, is_first=is_first, transform_kind="cpu"
                ),
                sog_axis_sweep_schedule(
                    val_dtype, is_first=is_first, transform_kind="gpu", wg_size=4
                ),
            ],
        )
        _assert_all_obligations_decided(
            make_csr_sog_axis_kernel(val_dtype, is_first=is_first),
            [
                csr_sog_axis_schedule(
                    val_dtype, is_first=is_first, transform_kind="cpu"
                ),
                csr_sog_axis_schedule(
                    val_dtype, is_first=is_first, transform_kind="gpu", wg_size=4
                ),
            ],
        )
    for acc in (False, True):
        _assert_all_obligations_decided(
            make_sog_axis_reduce_kernel(val_dtype, accumulate=acc),
            [
                sog_axis_reduce_schedule(
                    val_dtype, accumulate=acc, transform_kind="cpu"
                ),
                sog_axis_reduce_schedule(
                    val_dtype, accumulate=acc, transform_kind="gpu", wg_size=4
                ),
            ],
        )
        _assert_all_obligations_decided(
            make_csr_sog_reduce_kernel(val_dtype, accumulate=acc),
            [
                csr_sog_reduce_schedule(
                    val_dtype, accumulate=acc, transform_kind="cpu"
                ),
                csr_sog_reduce_schedule(
                    val_dtype, accumulate=acc, transform_kind="gpu", wg_size=4
                ),
            ],
        )
    for dim in (2, 3):
        for add_self in (False, True):
            _assert_all_obligations_decided(
                make_leaf_laplacian_step_kernel(dim, val_dtype, add_self=add_self),
                [
                    leaf_laplacian_step_schedule(
                        dim, val_dtype, add_self=add_self, transform_kind="cpu"
                    ),
                    leaf_laplacian_step_schedule(
                        dim,
                        val_dtype,
                        add_self=add_self,
                        transform_kind="gpu",
                        wg_size=4,
                    ),
                ],
            )
    _assert_all_obligations_decided(
        make_leaf_scaled_add_kernel(val_dtype),
        [
            leaf_scaled_add_schedule(val_dtype, transform_kind="cpu"),
            leaf_scaled_add_schedule(val_dtype, transform_kind="gpu", wg_size=4),
        ],
    )


# ---------------------------------------------------------------------------
# 2. Native Python vs OpenCL compiled parity (including offset views & zero pairs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize(
    ("x_dtype", "mat_dtype", "out_dtype", "rtol"),
    [
        (np.float32, np.float32, np.float32, 1e-5),
        (np.float64, np.float64, np.float64, 1e-12),
        (np.complex64, np.complex64, np.complex64, 1e-5),
        (np.complex128, np.complex128, np.complex128, 1e-12),
        (np.complex128, np.complex128, np.float64, 1e-12),
    ],
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_contract_axis_native_matches_opencl_offset(
    transform_kind: str, x_dtype, mat_dtype, out_dtype, rtol: float, accumulate: bool
) -> None:
    """Native Python matches OpenCL for contract_axis (including complex->real & offsets)."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(401)

    outer, n_in, n_out, inner = 3, 5, 4, 6
    x = _random_array(rng, (outer, n_in, inner), x_dtype)
    mat = _random_array(rng, (n_out, n_in), mat_dtype)
    init_out = _random_array(rng, (outer, n_out, inner), out_dtype)

    kern = make_contract_axis_kernel(
        x_dtype, mat_dtype, out_dtype, accumulate=accumulate
    )
    out_native = init_out.copy()
    kern(x=x, mat=mat, out=out_native)

    pad = 2
    x_buf = cla.to_device(
        queue, np.concatenate([np.zeros((pad, n_in, inner), dtype=x_dtype), x], axis=0)
    )
    out_buf = cla.to_device(
        queue,
        np.concatenate(
            [np.full((pad, n_out, inner), 3, dtype=out_dtype), init_out], axis=0
        ),
    )
    x_view = x_buf[pad:]
    out_view = out_buf[pad:]
    assert x_view.offset > 0 and out_view.offset > 0

    sched = contract_axis_schedule(
        x_dtype,
        mat_dtype,
        out_dtype,
        accumulate=accumulate,
        transform_kind=transform_kind,
        wg_size=4 if transform_kind == "gpu" else 1,
    )
    compiled = sched.compiled(queue)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlowCall)
        compiled(x=x_view, mat=cla.to_device(queue, mat), out=out_view)
    np.testing.assert_allclose(out_view.get(queue), out_native, rtol=rtol, atol=rtol)
    np.testing.assert_array_equal(
        out_buf[:pad].get(queue), np.full((pad, n_out, inner), 3, dtype=out_dtype)
    )


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("accumulate", [False, True])
def test_pw_colleague_translate_native_matches_opencl(
    transform_kind: str, dim: int, accumulate: bool
) -> None:
    """Native Python matches OpenCL for 2D/3D CSR pw_colleague_translate with empty rows."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(500 + dim)

    n_src, n_tgt, n_in, n_out = 5, 4, 2, 3
    pw_shape = (4, 5) if dim == 2 else (3, 4, 5)
    src_pw = _random_array(rng, (n_src, n_in, *pw_shape), np.complex128)
    symbol = _random_array(rng, (n_out, n_in, *pw_shape), np.float64)
    shifts = [_random_array(rng, (3, s), np.complex128) for s in pw_shape]
    starts = np.array([0, 2, 2, 5, 7], dtype=np.int32)
    counts = np.diff(starts).astype(np.int64)
    n_pairs = int(starts[-1])
    pair_sbox = rng.integers(0, n_src, size=n_pairs, dtype=np.int32)
    pair_sids = [rng.integers(0, 3, size=n_pairs, dtype=np.int32) for _ in range(dim)]
    init_out = _random_array(rng, (n_tgt, n_out, *pw_shape), np.complex128)

    kern = make_pw_colleague_translate_kernel(
        dim, np.complex128, np.float64, np.complex128, np.complex128, accumulate=accumulate
    )
    out_native = init_out.copy()
    native_kw = {
        "src_pw": src_pw,
        "symbol": symbol,
        "shift0": shifts[0],
        "shift1": shifts[1],
        "pairs": counts,
        "pair_sbox": Arr.ragged(counts, pair_sbox),
        "pair_sid0": Arr.ragged(counts, pair_sids[0]),
        "pair_sid1": Arr.ragged(counts, pair_sids[1]),
        "out_pw": out_native,
    }
    if dim == 3:
        native_kw["shift2"] = shifts[2]
        native_kw["pair_sid2"] = Arr.ragged(counts, pair_sids[2])
    kern(**native_kw)

    sched = pw_colleague_translate_schedule(
        dim,
        np.complex128,
        np.float64,
        np.complex128,
        np.complex128,
        accumulate=accumulate,
        transform_kind=transform_kind,
        wg_size=4 if transform_kind == "gpu" else 1,
    )
    compiled = sched.compiled(queue).checking_once()
    starts_d = cla.to_device(queue, starts)
    out_dev = cla.to_device(queue, init_out.copy())
    dev_kw = {
        "src_pw": cla.to_device(queue, src_pw),
        "symbol": cla.to_device(queue, symbol),
        "shift0": cla.to_device(queue, shifts[0]),
        "shift1": cla.to_device(queue, shifts[1]),
        "pairs": cla.to_device(queue, counts),
        "pair_sbox": Rows(cla.to_device(queue, pair_sbox), offsets=starts_d),
        "pair_sid0": Rows(cla.to_device(queue, pair_sids[0]), offsets=starts_d),
        "pair_sid1": Rows(cla.to_device(queue, pair_sids[1]), offsets=starts_d),
        "out_pw": out_dev,
    }
    if dim == 3:
        dev_kw["shift2"] = cla.to_device(queue, shifts[2])
        dev_kw["pair_sid2"] = Rows(cla.to_device(queue, pair_sids[2]), offsets=starts_d)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlowCall)
        compiled(**dev_kw)
    np.testing.assert_allclose(out_dev.get(queue), out_native, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_pw_colleague_translate_zero_pairs(
    transform_kind: str, accumulate: bool
) -> None:
    """Zero-pair CSR plan works cleanly via pw_colleague_translate."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    n_src, n_tgt, n_in, n_out = 3, 4, 1, 1
    pw_shape = (3, 4)
    src_pw = np.ones((n_src, n_in, *pw_shape), dtype=np.complex128)
    sym = np.ones((n_out, n_in, *pw_shape), dtype=np.float64)
    shifts = [np.ones((3, s), dtype=np.complex128) for s in pw_shape]
    starts = np.zeros(n_tgt + 1, dtype=np.int32)
    empty_sbox = np.empty((0,), dtype=np.int32)
    empty_sids = np.empty((0, 2), dtype=np.int32)
    init = np.full((n_tgt, n_out, *pw_shape), 5.0 + 1.0j, dtype=np.complex128)
    out_dev = cla.to_device(queue, init.copy())

    res, evt = loopy_kernels.pw_colleague_translate(
        queue,
        src_pw,
        sym,
        shifts,
        starts,
        empty_sbox,
        empty_sids,
        out_pw_dev=out_dev,
        accumulate=accumulate,
        transform=transform_kind,
    )
    evt.wait()
    expected = init if accumulate else np.zeros_like(init)
    np.testing.assert_array_equal(res.get(queue), expected)


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
def test_directional_pw_and_sog_native_matches_opencl(transform_kind: str) -> None:
    """Native Python matches OpenCL for directional PW shift+sym, SOG sweep/reduce, CSR SOG, and Laplacian."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(606)
    wg = 4 if transform_kind == "gpu" else 1

    # --- 1. pw_axis_shift_symbol ---
    n_boxes, n_in, n_out, n_outer, n_ax = 4, 2, 2, 3, 5
    pw_in = _random_array(rng, (n_boxes, n_in, n_outer, n_ax), np.complex128)
    sym = _random_array(rng, (n_out, n_in, n_outer, n_ax), np.complex128)
    sh_m = _random_array(rng, (n_ax,), np.complex128)
    sh_p = _random_array(rng, (n_ax,), np.complex128)
    nbr_m = np.array([0, 0, 1, 2], dtype=np.int32)
    has_m = np.array([0, 1, 1, 1], dtype=np.int32)
    nbr_p = np.array([1, 2, 3, 0], dtype=np.int32)
    has_p = np.array([1, 1, 1, 0], dtype=np.int32)

    k_pws = make_pw_axis_shift_symbol_kernel(
        np.complex128, np.complex128, np.complex128, np.complex128, accumulate=False
    )
    out_nat = np.zeros((n_boxes, n_out, n_outer, n_ax), dtype=np.complex128)
    k_pws(
        pw_in=pw_in,
        symbol=sym,
        pw_out=out_nat,
        shift_minus=sh_m,
        shift_plus=sh_p,
        nbr_minus=nbr_m,
        has_minus=has_m,
        nbr_plus=nbr_p,
        has_plus=has_p,
    )
    c_pws = (
        pw_axis_shift_symbol_schedule(
            np.complex128,
            np.complex128,
            np.complex128,
            np.complex128,
            accumulate=False,
            transform_kind=transform_kind,
            wg_size=wg,
        )
        .compiled(queue)
        .checking_once()
    )
    out_dev = cla.empty(queue, out_nat.shape, np.complex128)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlowCall)
        c_pws(
            pw_in=cla.to_device(queue, pw_in),
            symbol=cla.to_device(queue, sym),
            pw_out=out_dev,
            shift_minus=cla.to_device(queue, sh_m),
            shift_plus=cla.to_device(queue, sh_p),
            nbr_minus=cla.to_device(queue, nbr_m),
            has_minus=cla.to_device(queue, has_m),
            nbr_plus=cla.to_device(queue, nbr_p),
            has_plus=cla.to_device(queue, has_p),
        )
    np.testing.assert_allclose(out_dev.get(queue), out_nat, rtol=1e-12, atol=1e-12)

    # --- 2. sog_axis_sweep (is_first=True) & sog_axis_reduce ---
    n_m, q = 3, 4
    f_leaf = rng.standard_normal((n_boxes, 1, q, q))
    a0 = rng.standard_normal((n_m, q, q))
    am = rng.standard_normal((n_m, q, q))
    ap = rng.standard_normal((n_m, q, q))
    cw = rng.standard_normal((n_m,))

    k_sw = make_sog_axis_sweep_kernel(np.float64, is_first=True)
    mid_nat = np.zeros((n_m, n_boxes, 1, q, q), dtype=np.float64)
    k_sw(
        x_in=f_leaf,
        a0=a0,
        am=am,
        ap=ap,
        nbr_minus=nbr_m,
        has_minus=has_m,
        nbr_plus=nbr_p,
        has_plus=has_p,
        x_out=mid_nat,
    )
    c_sw = (
        sog_axis_sweep_schedule(
            np.float64, is_first=True, transform_kind=transform_kind, wg_size=wg
        )
        .compiled(queue)
        .checking_once()
    )
    mid_dev = cla.empty(queue, mid_nat.shape, np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlowCall)
        c_sw(
            x_in=cla.to_device(queue, f_leaf),
            a0=cla.to_device(queue, a0),
            am=cla.to_device(queue, am),
            ap=cla.to_device(queue, ap),
            nbr_minus=cla.to_device(queue, nbr_m),
            has_minus=cla.to_device(queue, has_m),
            nbr_plus=cla.to_device(queue, nbr_p),
            has_plus=cla.to_device(queue, has_p),
            x_out=mid_dev,
        )
    np.testing.assert_allclose(mid_dev.get(queue), mid_nat, rtol=1e-12, atol=1e-12)

    k_red = make_sog_axis_reduce_kernel(np.float64, accumulate=False)
    red_nat = np.zeros((n_boxes, q, q), dtype=np.float64)
    k_red(
        x_in=mid_nat.reshape(n_m, n_boxes, q, q),
        a0=a0,
        am=am,
        ap=ap,
        c_weights=cw,
        nbr_minus=nbr_m,
        has_minus=has_m,
        nbr_plus=nbr_p,
        has_plus=has_p,
        x_out=red_nat,
    )
    c_red = (
        sog_axis_reduce_schedule(
            np.float64, accumulate=False, transform_kind=transform_kind, wg_size=wg
        )
        .compiled(queue)
        .checking_once()
    )
    red_dev = cla.empty(queue, red_nat.shape, np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlowCall)
        c_red(
            x_in=mid_dev.reshape(n_m, n_boxes, q, q),
            a0=cla.to_device(queue, a0),
            am=cla.to_device(queue, am),
            ap=cla.to_device(queue, ap),
            c_weights=cla.to_device(queue, cw),
            nbr_minus=cla.to_device(queue, nbr_m),
            has_minus=cla.to_device(queue, has_m),
            nbr_plus=cla.to_device(queue, nbr_p),
            has_plus=cla.to_device(queue, has_p),
            x_out=red_dev,
        )
    np.testing.assert_allclose(red_dev.get(queue), red_nat, rtol=1e-12, atol=1e-12)

    # --- 3. csr_sog_reduce with empty row ---
    n_pairs, n_levs, n_q = 5, 2, q * q
    starts = np.array([0, 2, 2, 4, 5], dtype=np.int32)
    counts = np.diff(starts).astype(np.int64)
    iota = np.arange(n_pairs, dtype=np.int32)
    pair_lev = rng.integers(0, n_levs, size=n_pairs, dtype=np.int32)
    pair_vals = rng.standard_normal((n_m, n_pairs, n_q))
    lev_weights = rng.standard_normal((n_m, n_levs))

    k_cred = make_csr_sog_reduce_kernel(np.float64, accumulate=False)
    cred_nat = np.zeros((n_boxes, n_q), dtype=np.float64)
    k_cred(
        n_m=n_m,
        pair_vals=pair_vals,
        lev_weights=lev_weights,
        pairs=counts,
        pair_ids=Arr.ragged(counts, iota),
        pair_lev=Arr.ragged(counts, pair_lev),
        x_out=cred_nat,
    )
    c_cred = (
        csr_sog_reduce_schedule(
            np.float64, accumulate=False, transform_kind=transform_kind, wg_size=wg
        )
        .compiled(queue)
        .checking_once()
    )
    starts_d = cla.to_device(queue, starts)
    cred_dev = cla.empty(queue, cred_nat.shape, np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlowCall)
        c_cred(
            n_m=n_m,
            pair_vals=cla.to_device(queue, pair_vals),
            lev_weights=cla.to_device(queue, lev_weights),
            pairs=cla.to_device(queue, counts),
            pair_ids=Rows(cla.to_device(queue, iota), offsets=starts_d),
            pair_lev=Rows(cla.to_device(queue, pair_lev), offsets=starts_d),
            x_out=cred_dev,
        )
    np.testing.assert_allclose(cred_dev.get(queue), cred_nat, rtol=1e-12, atol=1e-12)

    # --- 4. leaf_laplacian_step (3D, add_self=True) ---
    x3 = rng.standard_normal((n_boxes, q, q, q))
    d2 = rng.standard_normal((q, q))
    ih2 = rng.uniform(1.0, 4.0, size=n_boxes)
    gl = rng.standard_normal(n_boxes)
    gs = rng.standard_normal(n_boxes)
    u_init = rng.standard_normal((n_boxes, q, q, q))

    k_lap = make_leaf_laplacian_step_kernel(3, np.float64, add_self=True)
    lap_nat = np.zeros_like(x3)
    u_nat = u_init.copy()
    k_lap(
        x_in=x3,
        d2=d2,
        inv_h2=ih2,
        gamma_lap=gl,
        gamma_self=gs,
        lap_out=lap_nat,
        u_out=u_nat,
    )
    c_lap = leaf_laplacian_step_schedule(
        3, np.float64, add_self=True, transform_kind=transform_kind, wg_size=wg
    ).compiled(queue)
    lap_dev = cla.empty(queue, x3.shape, np.float64)
    u_dev = cla.to_device(queue, u_init.copy())
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlowCall)
        c_lap(
            x_in=cla.to_device(queue, x3),
            d2=cla.to_device(queue, d2),
            inv_h2=cla.to_device(queue, ih2),
            gamma_lap=cla.to_device(queue, gl),
            gamma_self=cla.to_device(queue, gs),
            lap_out=lap_dev,
            u_out=u_dev,
        )
    np.testing.assert_allclose(lap_dev.get(queue), lap_nat, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u_dev.get(queue), u_nat, rtol=1e-12, atol=1e-12)
