# SPDX-License-Identifier: MIT
"""Verification and parity tests for colocated ``loopty 0.8`` kernels.

Covers:
- :mod:`volumential.fmm.list4` (``list4_geometry_apply``),
- :mod:`volumential.fmm.pde_conforming.kernels` (all 10 PDE-conforming kernels),
- :mod:`volumential.tables.list1` (``list1_box_disp_mass``,
  ``list1_zero_targets``, ``list1_add_disp``, ``list1_add_ext``,
  ``list1_canon_csr_cpu_staged``, ``list1_canon_csr_gpu``),
- :mod:`volumential._runtime.tensor_ops` (``contract_axis_kernel``,
  ``gather_boxes_kernel``, ``scatter_boxes_kernel``,
  ``gather_leaf_particles_kernel``, ``gather_leaf_particles_weighted_kernel``,
  ``scatter_add_leaf_particles_kernel``).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import pytest
from lanky.ledger import Status
from loopty import Arr, IslOracle, Rows, decided_facts

from volumential._runtime import tensor_ops
from volumential.fmm import driver as fmm_driver, list4 as fmm_list4
from volumential.fmm.list4 import (
    list4_geometry_apply,
    list4_geometry_schedule,
)
from volumential.fmm.pde_conforming import kernels as pde_kernels
from volumential.mesh import interpolation as mesh_interp
from volumential._runtime.tensor_ops import (
    contract_axis,
    contract_axis_kernel,
    contract_axis_schedule,
    gather_boxes,
    gather_boxes_kernel,
    gather_boxes_schedule,
    gather_leaf_particles,
    gather_leaf_particles_kernel,
    gather_leaf_particles_schedule,
    gather_leaf_particles_weighted_kernel,
    scatter_add_leaf_particles,
    scatter_add_leaf_particles_kernel,
    scatter_add_leaf_particles_schedule,
    scatter_boxes,
    scatter_boxes_kernel,
    scatter_boxes_schedule,
    tensor_contract_nd,
)
from volumential.tables import list1 as list1_gemm
from volumential.tables.list1 import (
    GroupedOrbitDeviceData,
    GroupedOrbitMatrices,
    List1CanonicalCSRPlan,
    execute_list1_loopy,
    list1_add_disp,
    list1_add_disp_schedule,
    list1_add_ext,
    list1_add_ext_schedule,
    list1_box_disp_mass,
    list1_box_disp_mass_schedule,
    list1_canon_csr_cpu_staged,
    list1_canon_csr_cpu_staged_schedule,
    list1_canon_csr_gpu,
    list1_canon_csr_gpu_schedule,
    list1_zero_targets,
    list1_zero_targets_schedule,
)

try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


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


def test_no_raw_loopy_make_kernel_in_migrated_modules() -> None:
    """Verify zero raw lp.make_kernel or loopy imports remain in migrated modules and volumential/fmm/."""
    import ast

    def _has_loopy_import(py_path: Path) -> bool:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "loopy" or alias.name.startswith("loopy."):
                        return True
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module == "loopy" or node.module.startswith("loopy."))
            ):
                return True
        return False

    fmm_root = Path(fmm_driver.__file__).resolve().parent
    fmm_py_files = sorted(fmm_root.rglob("*.py"))
    assert fmm_py_files, "expected Python modules under volumential/fmm/"
    for py_path in fmm_py_files:
        src = py_path.read_text(encoding="utf-8")
        assert "make_kernel(" not in src, f"raw make_kernel found in {py_path}"
        assert not _has_loopy_import(py_path), f"raw loopy import found in {py_path}"
    for mod in (fmm_list4, list1_gemm, tensor_ops, mesh_interp, fmm_driver, pde_kernels):
        py_path = Path(mod.__file__)
        src = py_path.read_text(encoding="utf-8")
        assert "make_kernel(" not in src, f"raw make_kernel found in {py_path}"
    for mod in (mesh_interp, fmm_driver, pde_kernels):
        py_path = Path(mod.__file__)
        assert not _has_loopy_import(py_path), f"raw loopy import found in {py_path}"


def test_list4_geometry_obligations_and_schedules() -> None:
    """All List 4 count-free Ragged kernel and CPU/GPU schedule obligations are decided."""
    schedules = [
        list4_geometry_schedule("cpu"),
        list4_geometry_schedule("gpu", wg_size=1, split_k=False),
        list4_geometry_schedule("gpu", wg_size=4, split_k=True),
    ]
    _assert_all_obligations_decided(list4_geometry_apply, schedules)


def test_list1_generic_obligations_and_schedules() -> None:
    """All generic top-level List 1 @kernels and schedules discharge with 0 REFUTED."""
    from loopty import emit_code

    _assert_all_obligations_decided(
        list1_box_disp_mass, [list1_box_disp_mass_schedule()]
    )
    _assert_all_obligations_decided(
        list1_zero_targets,
        [list1_zero_targets_schedule("cpu"), list1_zero_targets_schedule("gpu")],
    )
    for accum in (False, True):
        _assert_all_obligations_decided(
            list1_add_disp.specialize(accumulate=accum),
            [
                list1_add_disp_schedule("cpu").specialize(accumulate=accum),
                list1_add_disp_schedule("gpu").specialize(accumulate=accum),
            ],
        )
        _assert_all_obligations_decided(
            list1_add_ext.specialize(accumulate=accum),
            [
                list1_add_ext_schedule("cpu").specialize(accumulate=accum),
                list1_add_ext_schedule("gpu").specialize(accumulate=accum),
            ],
        )
        _assert_all_obligations_decided(
            list1_canon_csr_gpu.specialize(accumulate=accum),
            [
                list1_canon_csr_gpu_schedule("cpu").specialize(accumulate=accum),
                list1_canon_csr_gpu_schedule("gpu").specialize(accumulate=accum),
            ],
        )

    staged_sched = list1_canon_csr_cpu_staged_schedule(
        16, np.float64, np.float64, np.float64, np.float64
    )
    _assert_all_obligations_decided(
        list1_canon_csr_cpu_staged.specialize(
            T_coef=np.float64,
            T_mat=np.float64,
            T_res=np.float64,
            T_work=np.float64,
        ),
        [staged_sched],
    )
    code = emit_code(staged_sched)
    assert "double x_s[16];" in code


def test_runtime_tensor_ops_obligations_and_schedules() -> None:
    """All _runtime.tensor_ops top-level @kernels discharge with 0 REFUTED."""
    for take_real in (False, True):
        for accum in (False, True):
            _assert_all_obligations_decided(
                contract_axis_kernel.specialize(
                    take_real=take_real, accumulate=accum
                ),
                [
                    contract_axis_schedule("cpu").specialize(
                        take_real=take_real, accumulate=accum
                    ),
                    contract_axis_schedule("gpu", 16).specialize(
                        take_real=take_real, accumulate=accum
                    ),
                ],
            )
    _assert_all_obligations_decided(
        gather_boxes_kernel,
        [gather_boxes_schedule("cpu"), gather_boxes_schedule("gpu", 16)],
    )
    for accum in (False, True):
        _assert_all_obligations_decided(
            scatter_boxes_kernel.specialize(accumulate=accum),
            [
                scatter_boxes_schedule("cpu").specialize(accumulate=accum),
                scatter_boxes_schedule("gpu", 16).specialize(accumulate=accum),
            ],
        )
        _assert_all_obligations_decided(
            scatter_add_leaf_particles_kernel.specialize(accumulate=accum),
            [
                scatter_add_leaf_particles_schedule("cpu").specialize(accumulate=accum),
                scatter_add_leaf_particles_schedule("gpu", 16).specialize(
                    accumulate=accum
                ),
            ],
        )
    _assert_all_obligations_decided(
        gather_leaf_particles_kernel,
        [
            gather_leaf_particles_schedule("cpu", weighted=False),
            gather_leaf_particles_schedule("gpu", 16, weighted=False),
        ],
    )
    _assert_all_obligations_decided(
        gather_leaf_particles_weighted_kernel,
        [
            gather_leaf_particles_schedule("cpu", weighted=True),
            gather_leaf_particles_schedule("gpu", 16, weighted=True),
        ],
    )


@pytest.mark.parametrize(
    ("transform_kind", "wg_size", "split_k"),
    [
        ("cpu", 1, False),
        ("gpu", 1, False),
        ("gpu", 4, True),
    ],
)
def test_list4_geometry_count_free_ragged_and_offset_views(
    transform_kind: str, wg_size: int, split_k: bool
) -> None:
    """Count-free Ragged List 4 native execution matches OpenCL on nonzero-offset views."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(101)

    n_out_boxes, n_rows, ncoeff, ncoarse = 9, 5, 10, 4
    n_weights, n_src_rows, n_mats, n_octants = 24, 7, 3, 8
    starts = np.array([0, 2, 2, 5, 6, 9], dtype=np.int32)
    n_pairs = int(starts[-1])
    mat_ids = rng.integers(0, n_mats, size=n_pairs, dtype=np.int32)
    octant_ids = rng.integers(0, n_octants, size=n_pairs, dtype=np.int32)
    src_rows = rng.integers(0, n_src_rows, size=n_pairs, dtype=np.int32)
    dst_box = np.array([7, 1, 5, 0, 8], dtype=np.int32)
    gather = rng.integers(0, n_weights, size=(n_src_rows, ncoarse), dtype=np.int32)
    weights = rng.standard_normal(n_weights)
    matrices = rng.standard_normal((n_mats, ncoeff, ncoarse))
    signs = rng.choice([-1.0, 1.0], size=(n_octants, ncoeff)).astype(np.float64)
    perms = np.stack(
        [rng.permutation(ncoarse).astype(np.int32) for _ in range(n_octants)]
    )

    out_native = np.zeros((n_out_boxes, ncoeff), dtype=np.float64)
    list4_geometry_apply(
        out=out_native,
        weights=weights,
        gather=gather,
        dst_box=dst_box,
        matrix_ids=Arr.ragged(offsets=starts, values=mat_ids),
        octant_ids=Arr.ragged(offsets=starts, values=octant_ids),
        source_rows=Arr.ragged(offsets=starts, values=src_rows),
        matrices=matrices,
        signs=signs,
        perms=perms,
    )

    pad = 3
    weights_buf = cla.to_device(queue, np.concatenate([np.full(pad, -7.0), weights]))
    weights_view = weights_buf[pad:]
    assert weights_view.offset > 0

    out_full = cla.zeros(queue, (pad + n_out_boxes) * ncoeff, np.float64)
    out_level = out_full[pad * ncoeff :].reshape(n_out_boxes, ncoeff)
    assert out_level.offset > 0

    sched = list4_geometry_schedule(transform_kind, wg_size, split_k=split_k)
    compiled = sched.compiled(ctx).checking_once(
        "gather", "dst_box", "matrix_ids", "octant_ids", "source_rows", "perms"
    )
    gather_d = cla.to_device(queue, gather)
    dst_box_d = cla.to_device(queue, dst_box)
    starts_d = cla.to_device(queue, starts)
    mat_ids_d = cla.to_device(queue, mat_ids)
    octant_ids_d = cla.to_device(queue, octant_ids)
    src_rows_d = cla.to_device(queue, src_rows)
    matrices_d = cla.to_device(queue, matrices)
    signs_d = cla.to_device(queue, signs)
    perms_d = cla.to_device(queue, perms)

    for _ in range(2):
        compiled(
            queue=queue,
            out=out_level,
            weights=weights_view,
            gather=gather_d,
            dst_box=dst_box_d,
            matrix_ids=Rows(mat_ids_d, offsets=starts_d),
            octant_ids=Rows(octant_ids_d, offsets=starts_d),
            source_rows=Rows(src_rows_d, offsets=starts_d),
            matrices=matrices_d,
            signs=signs_d,
            perms=perms_d,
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
def test_list1_box_disp_mass_polymorphic_native_matches_opencl(
    coef_dtype, nmlz_dtype, work_dtype, rtol: float
) -> None:
    """Polymorphic list1_box_disp_mass matches native Python across real/complex dtypes."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(202)

    n_active, n_q = 6, 4
    n_pts = n_active * n_q + 5
    mode_coefs = _random_array(rng, (n_pts,), coef_dtype)
    box_gather = rng.integers(0, n_pts, size=(n_active, n_q), dtype=np.int32)
    mode_nmlz0 = _random_array(rng, (n_q,), nmlz_dtype)
    disp_factor = rng.standard_normal(n_active)

    spec = list1_box_disp_mass.specialize(
        T_coef=coef_dtype, T_mat=nmlz_dtype, T_work=work_dtype
    )
    out_native = np.zeros(n_active, dtype=work_dtype)
    spec(
        n_q=n_q,
        mode_coefs=mode_coefs,
        box_gather_idx=box_gather,
        mode_nmlz0=mode_nmlz0,
        disp_source_factor=disp_factor,
        box_disp_mass=out_native,
    )

    pad = 2
    mc_buf = cla.to_device(
        queue, np.concatenate([np.zeros(pad, dtype=coef_dtype), mode_coefs])
    )
    mc_view = mc_buf[pad:]
    assert mc_view.offset > 0

    compiled = list1_box_disp_mass_schedule().compiled(ctx).checking_once("box_gather_idx")
    out_dev = cla.empty(queue, (n_active,), dtype=work_dtype)
    compiled(
        queue=queue,
        n_q=n_q,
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
@pytest.mark.parametrize("accumulate", [False, True])
def test_list1_canon_csr_gpu_count_free_ragged_matches_native(
    transform_kind: str,
    coef_dtype,
    mat_dtype,
    res_dtype,
    rtol: float,
    accumulate: bool,
) -> None:
    """Count-free Ragged list1_canon_csr_gpu matches native Python across dtypes & modes."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(303)

    n_tboxes, n_active, n_q, n_mats, n_cases = 4, 6, 4, 3, 5
    n_pts = n_active * n_q + 3
    starts = np.array([0, 2, 2, 5, 7], dtype=np.int32)
    n_pairs = int(starts[-1])

    canon_mats = _random_array(rng, (n_mats, n_q, n_q), mat_dtype)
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

    spec = list1_canon_csr_gpu.specialize(
        T_coef=coef_dtype, T_mat=mat_dtype, T_res=res_dtype, accumulate=accumulate
    )
    res_native = init_res.copy()
    spec(
        n_q=n_q,
        canon_mats=canon_mats,
        mode_coefs=mode_coefs,
        result=res_native,
        case_inv_perm=case_inv,
        case_fwd_perm=case_fwd,
        box_gather_idx=box_gather,
        target_gather_idx=target_gather,
        pair_sbox=Arr.ragged(offsets=starts, values=pair_sbox),
        pair_mat_id=Arr.ragged(offsets=starts, values=pair_mat_id),
        pair_case=Arr.ragged(offsets=starts, values=pair_case),
        pair_scale=Arr.ragged(offsets=starts, values=pair_scale),
    )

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

    compiled = list1_canon_csr_gpu_schedule(transform_kind).compiled(ctx).checking_once()
    starts_d = cla.to_device(queue, starts)
    compiled(
        queue=queue,
        n_q=n_q,
        canon_mats=cla.to_device(queue, canon_mats),
        mode_coefs=mc_view,
        result=res_view,
        case_inv_perm=cla.to_device(queue, case_inv),
        case_fwd_perm=cla.to_device(queue, case_fwd),
        box_gather_idx=cla.to_device(queue, box_gather),
        target_gather_idx=cla.to_device(queue, target_gather),
        pair_sbox=Rows(cla.to_device(queue, pair_sbox), offsets=starts_d),
        pair_mat_id=Rows(cla.to_device(queue, pair_mat_id), offsets=starts_d),
        pair_case=Rows(cla.to_device(queue, pair_case), offsets=starts_d),
        pair_scale=Rows(cla.to_device(queue, pair_scale), offsets=starts_d),
        accumulate=accumulate,
    )
    np.testing.assert_allclose(res_view.get(queue), res_native, rtol=rtol, atol=rtol)
    np.testing.assert_array_equal(
        res_buf[:pad].get(queue), np.full(pad, 3, dtype=res_dtype)
    )


@pytest.mark.parametrize("transform_kind", ["cpu", "gpu"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_list1_canon_csr_zero_pairs(transform_kind: str, accumulate: bool) -> None:
    """Zero-pair count-free Ragged plans execute cleanly for overwrite and accumulate."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    n_tboxes, n_q, n_mats, n_cases = 3, 4, 2, 2
    n_pts = n_tboxes * n_q

    compiled = list1_canon_csr_gpu_schedule(transform_kind).compiled(ctx).checking_once()
    init = np.arange(1, n_pts + 1, dtype=np.float64)
    res_d = cla.to_device(queue, init.copy())
    starts_d = cla.to_device(queue, np.zeros(n_tboxes + 1, dtype=np.int32))
    empty_i32 = cla.empty(queue, (0,), np.int32)
    empty_f64 = cla.empty(queue, (0,), np.float64)

    compiled(
        queue=queue,
        n_q=n_q,
        canon_mats=cla.to_device(queue, np.ones((n_mats, n_q, n_q))),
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
        pair_sbox=Rows(empty_i32, offsets=starts_d),
        pair_mat_id=Rows(empty_i32, offsets=starts_d),
        pair_case=Rows(empty_i32, offsets=starts_d),
        pair_scale=Rows(empty_f64, offsets=starts_d),
        accumulate=accumulate,
    )
    expected = init if accumulate else np.zeros_like(init)
    np.testing.assert_array_equal(res_d.get(queue), expected)


def _make_tiny_list1_problem(queue: cl.CommandQueue):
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
        canon_mats_T_dev=cla.to_device(queue, canon_mat_T),
        case_inv_perm_dev=cla.to_device(queue, perm),
        case_fwd_perm_dev=cla.to_device(queue, perm),
        mode_nmlz0_dev=cla.to_device(queue, np.ones(n_q, dtype=np.float64)),
        exterior_mode_nmlz_dev=cla.to_device(
            queue, np.zeros((1, n_q), dtype=np.float64)
        ),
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
    return n_pts, orbit_data, orbit_dev, plan


def test_execute_list1_loopy_promotes_integer_mode_coefs() -> None:
    """Read-only integer mode_coefs promote natively via loopty 0.8."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    n_pts, orbit_data, orbit_dev, plan = _make_tiny_list1_problem(queue)

    wrangler = SimpleNamespace()
    coefs_i64 = cla.to_device(queue, np.arange(1, n_pts + 1, dtype=np.int64))
    coefs_f64 = cla.to_device(queue, np.arange(1, n_pts + 1, dtype=np.float64))
    out_i64 = cla.zeros(queue, (n_pts,), dtype=np.float64)
    out_f64 = cla.zeros(queue, (n_pts,), dtype=np.float64)

    for tf in ("cpu", "gpu"):
        execute_list1_loopy(
            wrangler=wrangler,
            queue=queue,
            orbit_data=orbit_data,
            orbit_dev=orbit_dev,
            plan=plan,
            mode_coefs=coefs_i64,
            out_pot=out_i64,
            transform=tf,
        )
        execute_list1_loopy(
            wrangler=wrangler,
            queue=queue,
            orbit_data=orbit_data,
            orbit_dev=orbit_dev,
            plan=plan,
            mode_coefs=coefs_f64,
            out_pot=out_f64,
            transform=tf,
        )
        np.testing.assert_allclose(
            out_i64.get(queue), out_f64.get(queue), rtol=1e-13, atol=1e-13
        )

    # Non-unit strided and reversed integer views must pack their logical elements.
    interleaved = np.empty(2 * n_pts, dtype=np.int32)
    interleaved[0::2] = np.arange(1, n_pts + 1, dtype=np.int32)
    interleaved[1::2] = 999
    coefs_strided = cla.to_device(queue, interleaved)[::2]
    coefs_rev_strided = cla.to_device(queue, interleaved[::-1].copy())[::-2]
    for view in (coefs_strided, coefs_rev_strided):
        for tf in ("cpu", "gpu"):
            out_s = cla.zeros(queue, (n_pts,), dtype=np.float64)
            execute_list1_loopy(
                wrangler=wrangler,
                queue=queue,
                orbit_data=orbit_data,
                orbit_dev=orbit_dev,
                plan=plan,
                mode_coefs=view,
                out_pot=out_s,
                transform=tf,
            )
            np.testing.assert_allclose(
                out_s.get(queue), out_f64.get(queue), rtol=1e-13, atol=1e-13
            )


def test_execute_list1_loopy_native_reversed_views_and_multi_queue() -> None:
    """loopty 0.8 handles reversed OpenCL views zero-copy and shares context builds across queues."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    n_pts, orbit_data, orbit_dev, plan = _make_tiny_list1_problem(queue)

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

    # Calling with many transient queues in the same context adds ZERO new cache entries.
    before_keys = set(wrangler._list1_canon_executors)
    for _ in range(6):
        q_other = cl.CommandQueue(ctx)
        out_tmp = cla.zeros(q_other, (n_pts,), dtype=np.float64)
        _, evt = execute_list1_loopy(
            wrangler=wrangler,
            queue=q_other,
            orbit_data=orbit_data,
            orbit_dev=orbit_dev,
            plan=plan,
            mode_coefs=cla.to_device(q_other, coefs_host),
            out_pot=out_tmp,
        )
        evt.wait()
    assert set(wrangler._list1_canon_executors) == before_keys


def test_execute_list1_loopy_cpu_and_gpu_match_independent_reference() -> None:
    """Staged CPU and count-free GPU execute_list1_loopy match exact NumPy reference."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(707)

    n_tboxes, n_active, n_q, n_mats, n_cases, n_tables = 4, 6, 4, 3, 5, 2
    n_pts = n_active * n_q + 5
    starts = np.array([0, 2, 2, 5, 8], dtype=np.int32)
    counts_i32 = np.diff(starts).astype(np.int32)
    n_pairs = int(starts[-1])

    canon_mats_T = rng.standard_normal((n_mats, n_q, n_q))
    canon_mats = np.ascontiguousarray(np.swapaxes(canon_mats_T, -1, -2))
    mode_coefs = rng.standard_normal(n_pts)
    init_res = rng.standard_normal(n_pts)
    case_fwd = np.vstack([rng.permutation(n_q) for _ in range(n_cases)]).astype(np.int32)
    case_inv = np.argsort(case_fwd, axis=1).astype(np.int32)
    perm_pts = rng.permutation(n_pts).astype(np.int32)
    box_gather = perm_pts[: n_active * n_q].reshape(n_active, n_q)
    target_gather = box_gather[:n_tboxes].copy()
    pair_sbox = rng.integers(0, n_active, size=n_pairs, dtype=np.int32)
    pair_mat_id = rng.integers(0, n_mats, size=n_pairs, dtype=np.int32)
    pair_case = rng.integers(0, n_cases, size=n_pairs, dtype=np.int32)
    pair_scale = rng.standard_normal(n_pairs)
    mode_nmlz0 = rng.standard_normal(n_q)
    disp_factor = rng.standard_normal(n_active)
    ext_nmlz = rng.standard_normal((n_tables, n_q))
    ext_tlev = rng.integers(0, n_tables, size=n_tboxes, dtype=np.int32)
    ext_scale = rng.standard_normal(n_tboxes)

    orbit_data = GroupedOrbitMatrices(
        canonical_matrices=canon_mats.reshape(1, n_mats, n_q, n_q),
        case_to_orbit=np.zeros(n_cases, dtype=np.int32),
        case_fwd_perm=case_fwd,
        case_inv_perm=case_inv,
        case_sign=np.ones(n_cases, dtype=np.int8),
        mode_nmlz=mode_nmlz0.reshape(1, n_q),
        exterior_mode_nmlz=ext_nmlz,
        case_indices=np.zeros(1, dtype=np.int32),
        encoding_base=1,
        encoding_shift=0,
        n_q_points=n_q,
        n_tables=n_tables,
        dim=2,
    )
    orbit_dev = GroupedOrbitDeviceData(
        canon_mats_T_dev=cla.to_device(queue, canon_mats_T),
        case_inv_perm_dev=cla.to_device(queue, case_inv),
        case_fwd_perm_dev=cla.to_device(queue, case_fwd),
        mode_nmlz0_dev=cla.to_device(queue, mode_nmlz0),
        exterior_mode_nmlz_dev=cla.to_device(queue, ext_nmlz),
    )
    pair_sbox_d = cla.to_device(queue, pair_sbox)
    pair_mat_id_d = cla.to_device(queue, pair_mat_id)
    pair_case_d = cla.to_device(queue, pair_case)
    pair_scale_d = cla.to_device(queue, pair_scale)
    plan = List1CanonicalCSRPlan(
        n_active_boxes=n_active,
        n_tboxes=n_tboxes,
        n_pairs=n_pairs,
        box_gather_idx_dev=cla.to_device(queue, box_gather.astype(np.int64)),
        target_gather_idx_dev=cla.to_device(queue, target_gather.astype(np.int64)),
        csr_starts_dev=cla.to_device(queue, starts),
        pair_sbox_dev=pair_sbox_d,
        pair_mat_id_dev=pair_mat_id_d,
        pair_case_dev=pair_case_d,
        pair_scale_dev=pair_scale_d,
        disp_source_factor_dev=cla.to_device(queue, disp_factor),
        target_ext_table_lev_dev=cla.to_device(queue, ext_tlev),
        target_ext_scale_dev=cla.to_device(queue, ext_scale),
        box_gather_idx_i32_dev=cla.to_device(queue, box_gather),
        target_gather_idx_i32_dev=cla.to_device(queue, target_gather),
        csr_counts_i32_dev=cla.to_device(queue, counts_i32),
        max_pairs=int(counts_i32.max()) + 1,
        pair_sbox_rows_dev=pair_sbox_d,
        pair_mat_id_rows_dev=pair_mat_id_d,
        pair_case_rows_dev=pair_case_d,
        pair_scale_rows_dev=pair_scale_d,
    )

    box_disp = disp_factor * np.sum(mode_coefs[box_gather] * mode_nmlz0[None, :], axis=1)
    wrangler = SimpleNamespace(queue=queue)
    for accumulate in (False, True):
        ref = init_res.copy()
        for ti in range(n_tboxes):
            acc = np.zeros(n_q, dtype=np.float64)
            for p in range(int(starts[ti]), int(starts[ti + 1])):
                sb = int(pair_sbox[p])
                mid = int(pair_mat_id[p])
                cid = int(pair_case[p])
                x_s = pair_scale[p] * mode_coefs[box_gather[sb, case_inv[cid]]]
                acc += canon_mats_T[mid, case_fwd[cid]] @ x_s
                acc += box_disp[sb]
            acc += (
                mode_coefs[target_gather[ti]]
                * ext_nmlz[ext_tlev[ti]]
                * ext_scale[ti]
            )
            if accumulate:
                ref[target_gather[ti]] += acc
            else:
                ref[target_gather[ti]] = acc

        for tf in ("cpu", "gpu"):
            out_dev = cla.to_device(queue, init_res.copy())
            _, evt = execute_list1_loopy(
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
            np.testing.assert_allclose(
                out_dev.get(queue), ref, rtol=1e-12, atol=1e-12
            )


@pytest.mark.parametrize("transform", ["cpu", "gpu"])
def test_runtime_tensor_ops_opencl_parity(transform: str) -> None:
    """All _runtime.tensor_ops wrappers match NumPy on both CPU and GPU schedules."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(909)

    # 1. contract_axis + tensor_contract_nd (complex -> real extraction + accumulate)
    x = (rng.standard_normal((3, 4, 5)) + 1j * rng.standard_normal((3, 4, 5))).astype(
        np.complex128
    )
    m0 = (rng.standard_normal((6, 4)) + 1j * rng.standard_normal((6, 4))).astype(
        np.complex128
    )
    m1 = (rng.standard_normal((2, 5)) + 1j * rng.standard_normal((2, 5))).astype(
        np.complex128
    )
    out_nd, _ = tensor_contract_nd(
        queue, x, [m0, m1], out_dtype=np.float64, transform=transform
    )
    ref_nd = np.real(np.einsum("ij,kl,bjl->bik", m0, m1, x))
    np.testing.assert_allclose(out_nd.get(queue), ref_nd, rtol=1e-12, atol=1e-12)

    # contract_axis accumulate
    acc_out = cla.to_device(queue, np.ones((3, 6, 5), dtype=np.complex128))
    contract_axis(
        queue,
        x,
        m0,
        3,
        4,
        6,
        5,
        out_dev=acc_out,
        accumulate=True,
        transform=transform,
    )
    np.testing.assert_allclose(
        acc_out.get(queue), 1.0 + np.einsum("op,bpr->bor", m0, x), rtol=1e-12
    )

    # 2. gather_boxes & scatter_boxes (int64 indices + overwrite/accumulate)
    src = rng.standard_normal((8, 3, 2))
    idx = np.array([5, 1, 7, 2], dtype=np.int64)
    gathered, _ = gather_boxes(queue, src, idx, transform=transform)
    np.testing.assert_allclose(gathered.get(queue), src[idx])

    dst = cla.to_device(queue, np.ones_like(src))
    scatter_boxes(queue, gathered, idx, dst, accumulate=True, transform=transform)
    want_dst = np.ones_like(src)
    want_dst[idx] += src[idx]
    np.testing.assert_allclose(dst.get(queue), want_dst, rtol=1e-12)

    # 3. gather_leaf_particles (unweighted & weighted) + scatter_add_leaf_particles
    vals = rng.standard_normal((2, 20))
    wts = rng.standard_normal(20)
    gidx = rng.permutation(20).astype(np.int64)[:12].reshape(3, 4)

    g_raw, _ = gather_leaf_particles(queue, vals, gidx, transform=transform)
    np.testing.assert_allclose(
        g_raw.get(queue), vals[:, gidx].transpose(1, 0, 2), rtol=1e-12
    )

    g_wt, _ = gather_leaf_particles(
        queue, vals, gidx, weights_dev=wts, transform=transform
    )
    np.testing.assert_allclose(
        g_wt.get(queue),
        vals[:, gidx].transpose(1, 0, 2) * wts[gidx][:, None, :],
        rtol=1e-12,
    )

    out_p = cla.zeros(queue, (2, 20), np.float64)
    scatter_add_leaf_particles(
        queue, g_wt, gidx, out_p, accumulate=True, transform=transform
    )
    want_p = np.zeros_like(vals)
    for leaf in range(3):
        want_p[:, gidx[leaf]] += g_wt.get(queue)[leaf]
    np.testing.assert_allclose(out_p.get(queue), want_p, rtol=1e-12)


def test_mesh_interpolation_obligations_and_schedules() -> None:
    """All 6 mesh.interpolation Loopty @kernels discharge obligations with 0 REFUTED."""
    _assert_all_obligations_decided(
        mesh_interp.from_meshmode_resampling,
        [
            mesh_interp.from_meshmode_resampling_schedule("cpu"),
            mesh_interp.from_meshmode_resampling_schedule("gpu", 64),
        ],
    )
    for dim in (2, 3):
        _assert_all_obligations_decided(
            mesh_interp.from_meshmode_map.specialize(dim=dim),
            [
                mesh_interp.from_meshmode_map_schedule(dim, "cpu"),
                mesh_interp.from_meshmode_map_schedule(dim, "gpu", 64),
            ],
        )
        _assert_all_obligations_decided(
            mesh_interp.from_meshmode_basis.specialize(dim=dim),
            [
                mesh_interp.from_meshmode_basis_schedule(dim, "cpu"),
                mesh_interp.from_meshmode_basis_schedule(dim, "gpu", 64),
            ],
        )
        _assert_all_obligations_decided(
            mesh_interp.simplex_lookup.specialize(dim=dim),
            [
                mesh_interp.simplex_lookup_schedule(dim, "cpu"),
                mesh_interp.simplex_lookup_schedule(dim, "gpu", 64),
            ],
        )
    for dim in (1, 2, 3):
        _assert_all_obligations_decided(
            mesh_interp.volume_interp_pair.specialize(dim=dim),
            [
                mesh_interp.volume_interp_pair_schedule(dim, "cpu"),
                mesh_interp.volume_interp_pair_schedule(dim, "gpu", 64),
            ],
        )
    _assert_all_obligations_decided(
        mesh_interp.volume_interp_reduce,
        [
            mesh_interp.volume_interp_reduce_schedule("cpu"),
            mesh_interp.volume_interp_reduce_schedule("gpu", 64),
        ],
    )


def test_pde_conforming_kernels_obligations_and_schedules() -> None:
    """All 10 PDE-conforming Loopty 0.8 @kernels discharge obligations with 0 REFUTED."""
    _assert_all_obligations_decided(
        pde_kernels.pde_extract_modes,
        [
            pde_kernels.pde_extract_modes_schedule("cpu"),
            pde_kernels.pde_extract_modes_schedule("gpu", 16),
        ],
    )
    _assert_all_obligations_decided(
        pde_kernels.pde_box_disp_mass,
        [
            pde_kernels.pde_box_disp_mass_schedule("cpu"),
            pde_kernels.pde_box_disp_mass_schedule("gpu", 16),
        ],
    )
    _assert_all_obligations_decided(
        pde_kernels.pde_parity_matvec_box_scale,
        [
            pde_kernels.pde_parity_matvec_box_scale_schedule("cpu"),
            pde_kernels.pde_parity_matvec_box_scale_schedule("gpu", 16),
        ],
    )
    for accum in (False, True):
        _assert_all_obligations_decided(
            pde_kernels.pde_parity_matvec.specialize(accumulate=accum),
            [
                pde_kernels.pde_parity_matvec_schedule("cpu").specialize(
                    accumulate=accum
                ),
                pde_kernels.pde_parity_matvec_schedule("gpu", 16).specialize(
                    accumulate=accum
                ),
            ],
        )
        _assert_all_obligations_decided(
            pde_kernels.pde_parity_matvec_out_scale.specialize(accumulate=accum),
            [
                pde_kernels.pde_parity_matvec_out_scale_schedule("cpu").specialize(
                    accumulate=accum
                ),
                pde_kernels.pde_parity_matvec_out_scale_schedule(
                    "gpu", 16
                ).specialize(accumulate=accum),
            ],
        )
        _assert_all_obligations_decided(
            pde_kernels.pde_octant_butterfly_scatter.specialize(accumulate=accum),
            [
                pde_kernels.pde_octant_butterfly_scatter_schedule("cpu").specialize(
                    accumulate=accum
                ),
                pde_kernels.pde_octant_butterfly_scatter_schedule(
                    "gpu", 16
                ).specialize(accumulate=accum),
            ],
        )
    _assert_all_obligations_decided(
        pde_kernels.pde_compressed_list1_csr,
        [
            pde_kernels.pde_compressed_list1_csr_schedule("cpu"),
            pde_kernels.pde_compressed_list1_csr_schedule("gpu", 16),
        ],
    )
    _assert_all_obligations_decided(
        pde_kernels.pde_compressed_list1_add_disp,
        [
            pde_kernels.pde_compressed_list1_add_disp_schedule("cpu"),
            pde_kernels.pde_compressed_list1_add_disp_schedule("gpu", 16),
        ],
    )
    _assert_all_obligations_decided(
        pde_kernels.pde_direct_add_l2p,
        [
            pde_kernels.pde_direct_add_l2p_schedule("cpu"),
            pde_kernels.pde_direct_add_l2p_schedule("gpu", 16),
        ],
    )
    _assert_all_obligations_decided(
        pde_kernels.pde_gather_scale_slice,
        [
            pde_kernels.pde_gather_scale_slice_schedule("cpu"),
            pde_kernels.pde_gather_scale_slice_schedule("gpu", 16),
        ],
    )


@pytest.mark.parametrize("transform", ["cpu", "gpu"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_pde_conforming_kernels_opencl_parity(transform: str, dtype) -> None:
    """All PDE-conforming Loopty 0.8 wrappers match NumPy across real/complex and CPU/GPU."""
    from volumential.fmm.pde_conforming.basis import (
        _build_octant_butterfly_meta,
        _pack_parity_matrix,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(1203)
    dt = np.dtype(dtype)

    # 1. extract_modes & box_disp_mass
    n_boxes, n_q, n_modes = 5, 9, 6
    x = _random_array(rng, (n_boxes, n_q), dt)
    mode_idx = np.array([0, 2, 4, 5, 7, 8], dtype=np.int32)
    out_modes = cla.empty(queue, (n_boxes, n_modes), dtype=dt)
    pde_kernels.run_extract_modes(
        queue,
        cla.to_device(queue, x),
        cla.to_device(queue, mode_idx),
        out_modes,
        transform=transform,
    ).wait()
    np.testing.assert_allclose(out_modes.get(queue), x[:, mode_idx], rtol=1e-12)

    disp_w = _random_array(rng, (n_modes,), dt)
    box_sc = _random_array(rng, (n_boxes,), dt)
    disp_out = cla.empty(queue, (n_boxes,), dtype=dt)
    pde_kernels.run_box_disp_mass(
        queue,
        out_modes,
        cla.to_device(queue, disp_w),
        cla.to_device(queue, box_sc),
        disp_out,
        transform=transform,
    ).wait()
    np.testing.assert_allclose(
        disp_out.get(queue), box_sc * (x[:, mode_idx] @ disp_w), rtol=1e-12
    )

    # 2. parity_matvec (plain, box_scale, out_scale + accumulate, including empty CSR row)
    mat = _random_array(rng, (4, n_modes), dt)
    mat[2, :] = 0
    pmat = _pack_parity_matrix(queue, mat, tol=0.0)
    src_idx = np.array([3, 0, 4], dtype=np.int32)
    dst_idx = np.array([2, 0, 3], dtype=np.int32)
    init_pm = np.full((5, 4), 7.25, dtype=dt)
    out_pm = cla.to_device(queue, init_pm.copy())
    pde_kernels.run_parity_matvec(
        queue,
        out_modes,
        pmat,
        out_pm,
        src_idx_dev=cla.to_device(queue, src_idx),
        dst_idx_dev=cla.to_device(queue, dst_idx),
        out_scale_dev=cla.to_device(queue, np.array([1, 2, 3, 4], dtype=dt)),
        accumulate=False,
        transform=transform,
    ).wait()
    want_pm = init_pm.copy()
    want_pm[dst_idx] = (x[src_idx][:, mode_idx] @ mat.T) * np.array([1, 2, 3, 4], dtype=dt)
    np.testing.assert_allclose(out_pm.get(queue), want_pm, rtol=1e-12)

    # 3. octant_butterfly_scatter
    om = _build_octant_butterfly_meta(queue, dim=2, q=3, dtype=dt)
    y_oct = _random_array(rng, (2, om.n_par * om.n_oct), dt)
    tgt_gidx = rng.permutation(30).astype(np.int32)[: 2 * om.n_q].reshape(2, om.n_q)
    pot = cla.zeros(queue, (30,), dtype=dt)
    pde_kernels.run_octant_butterfly_scatter(
        queue,
        cla.to_device(queue, y_oct),
        om,
        cla.to_device(queue, tgt_gidx),
        pot,
        accumulate=False,
        transform=transform,
    ).wait()
    want_pot = np.zeros(30, dtype=dt)
    y3 = y_oct.reshape(2, om.n_par, om.n_oct)
    for b in range(2):
        for t in range(om.n_q):
            want_pot[tgt_gidx[b, t]] = np.sum(
                om.node_par_signs_host[t] * y3[b, :, om.node_oct_idx_host[t]]
            )
    np.testing.assert_allclose(pot.get(queue), want_pot, rtol=1e-12)

    # 4. compressed_list1_csr + disp + direct_add_l2p + gather_scale_slice
    n_tboxes, n_tgt, n_cases = 3, 4, 2
    starts = np.array([0, 2, 2, 3], dtype=np.int32)
    pair_sbox = np.array([1, 4, 0], dtype=np.int32)
    pair_cid = np.array([0, 1, 1], dtype=np.int32)
    pair_sc = _random_array(rng, (3,), dt)
    T_cases_T = _random_array(rng, (n_cases, n_modes, n_tgt), dt)
    u_H = cla.empty(queue, (n_tboxes, n_tgt), dtype=dt)
    pde_kernels.run_compressed_list1_csr(
        queue,
        out_modes,
        cla.to_device(queue, T_cases_T),
        cla.to_device(queue, starts),
        cla.to_device(queue, pair_sbox),
        cla.to_device(queue, pair_cid),
        cla.to_device(queue, pair_sc),
        u_H,
        n_pairs=3,
        box_disp_mass_dev=disp_out,
        transform=transform,
    ).wait()
    want_uH = np.zeros((n_tboxes, n_tgt), dtype=dt)
    disp_host = disp_out.get(queue)
    xm = x[:, mode_idx]
    for ti in range(n_tboxes):
        for p in range(starts[ti], starts[ti + 1]):
            want_uH[ti] += pair_sc[p] * (xm[pair_sbox[p]] @ T_cases_T[pair_cid[p]])
            want_uH[ti, 0] += disp_host[pair_sbox[p]]
    np.testing.assert_allclose(u_H.get(queue), want_uH, rtol=1e-12)

    loc_exps = _random_array(rng, (4, 6), dt)
    tgt_pos = np.array([2, 0], dtype=np.int32)
    loc_idx = np.array([3, 1], dtype=np.int32)
    h_sc = _random_array(rng, (3,), dt)
    pde_kernels.run_direct_add_l2p(
        queue,
        cla.to_device(queue, loc_exps),
        cla.to_device(queue, tgt_pos),
        cla.to_device(queue, loc_idx),
        cla.to_device(queue, h_sc),
        u_H,
        n_copy=3,
        transform=transform,
    ).wait()
    want_uH[tgt_pos, :3] += h_sc[None, :] * loc_exps[loc_idx, :3]
    np.testing.assert_allclose(u_H.get(queue), want_uH, rtol=1e-12)

    sl_sc = _random_array(rng, (2,), dt)
    sl_out = cla.empty(queue, (2, 2), dtype=dt)
    pde_kernels.run_gather_scale_slice(
        queue,
        cla.to_device(queue, loc_exps),
        cla.to_device(queue, loc_idx),
        cla.to_device(queue, sl_sc),
        sl_out,
        slice_offset=3,
        n_slice=2,
        transform=transform,
    ).wait()
    np.testing.assert_allclose(
        sl_out.get(queue), sl_sc[None, :] * loc_exps[loc_idx, 3:5], rtol=1e-12
    )


def test_strict_acyclic_package_layering_and_no_cross_imports() -> None:
    """Verify strict acyclic layering, zero legacy wrangler paths, and zero fmm<->dmk cross-imports."""
    import ast
    import volumential

    pkg_root = Path(volumential.__file__).resolve().parent

    # Verify deleted legacy modules remain absent
    assert not (pkg_root / "wranglers").exists()
    assert not (pkg_root / "volume_fmm.py").exists()
    assert not (pkg_root / "expansion_wrangler_interface.py").exists()

    def _imported_modules(py_path: Path) -> set[str]:
        rel = py_path.relative_to(pkg_root).with_suffix("")
        cur_pkg = ["volumential", *rel.parts[:-1]]
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mods.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    up = max(0, node.level - 1)
                    base_parts = cur_pkg[: len(cur_pkg) - up] if up else list(cur_pkg)
                    if node.module:
                        base_parts.extend(node.module.split("."))
                    base = ".".join(base_parts)
                else:
                    base = node.module or ""
                if base:
                    mods.add(base)
                    for alias in node.names:
                        if alias.name != "*":
                            mods.add(f"{base}.{alias.name}")
        return mods

    layer_forbidden = {
        "_runtime": (
            "volumential.kernels",
            "volumential.tree",
            "volumential.mesh",
            "volumential.tables",
            "volumential.fmm",
            "volumential.dmk",
            "volumential.extensions",
        ),
        "kernels": (
            "volumential.tree",
            "volumential.mesh",
            "volumential.tables",
            "volumential.fmm",
            "volumential.dmk",
            "volumential.extensions",
        ),
        "tree": (
            "volumential.mesh",
            "volumential.tables",
            "volumential.fmm",
            "volumential.dmk",
            "volumential.extensions",
        ),
        "mesh": (
            "volumential.tables",
            "volumential.fmm",
            "volumential.dmk",
            "volumential.extensions",
        ),
        "tables": (
            "volumential.fmm",
            "volumential.dmk",
            "volumential.extensions",
        ),
        "dmk": ("volumential.fmm",),
        "fmm": ("volumential.dmk", "volumential.extensions"),
    }

    violations = []
    for subpkg, forbidden in layer_forbidden.items():
        for py_path in sorted((pkg_root / subpkg).rglob("*.py")):
            for mod in _imported_modules(py_path):
                for forb in forbidden:
                    if mod == forb or mod.startswith(forb + "."):
                        violations.append((str(py_path.relative_to(pkg_root)), mod))
    assert not violations, f"package layering violations: {violations}"

    # Verify windowed_rke subpackage is self-contained with an acyclic import DAG
    wrke_dir = pkg_root / "tables" / "windowed_rke"
    assert wrke_dir.is_dir(), f"expected windowed_rke subpackage at {wrke_dir}"
    wrke_files = sorted(wrke_dir.glob("*.py"))
    assert wrke_files, f"expected Python modules under {wrke_dir}"
    wrke_prefix = "volumential.tables.windowed_rke"
    wrke_stems = {p.stem for p in wrke_files}
    wrke_graph: dict[str, set[str]] = {}
    for py_path in wrke_files:
        mods = _imported_modules(py_path)
        stem = py_path.stem
        if stem != "__init__":
            assert wrke_prefix not in mods, (
                f"{py_path.relative_to(pkg_root)} imports {wrke_prefix}"
            )
            assert f"{wrke_prefix}.{stem}" not in mods, (
                f"{py_path.relative_to(pkg_root)} imports itself"
            )
        deps: set[str] = set()
        for mod in mods:
            if mod.startswith(wrke_prefix + "."):
                sub = mod.split(".")[3]
                if sub in wrke_stems and sub != stem:
                    deps.add(sub)
        wrke_graph[stem] = deps

    state: dict[str, int] = {}

    def _visit_wrke(node: str) -> None:
        state[node] = 1
        for nxt in sorted(wrke_graph[node]):
            st = state.get(nxt, 0)
            assert st != 1, f"circular import in windowed_rke: {node} -> {nxt}"
            if st == 0:
                _visit_wrke(nxt)
        state[node] = 2

    for node in sorted(wrke_graph):
        if state.get(node, 0) == 0:
            _visit_wrke(node)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32])
@pytest.mark.parametrize("n_val", [0, 7])
def test_invert_permutation_uint32_and_empty(fp64_queue, dtype, n_val) -> None:
    """Verify ``invert_permutation`` handles ``uint32`` and ``n == 0`` natively."""
    q = fp64_queue
    perm = np.array([3, 0, 6, 1, 5, 2, 4][:n_val], dtype=dtype)
    src_dev = cla.to_device(q, perm)
    inv_dev, evt = tensor_ops.invert_permutation(q, src_dev)
    evt.wait()
    assert inv_dev.dtype == np.dtype(dtype)
    assert inv_dev.shape == (n_val,)
    assert evt in inv_dev.events
    expected = np.argsort(perm).astype(dtype)
    assert np.array_equal(inv_dev.get(q), expected)


def test_zero_size_native_loopty_launches(fp64_queue) -> None:
    """Verify zero-size launches return valid ``(out, evt)`` via Loopty 0.11."""
    q = fp64_queue
    # pack_int_to_inexact
    out_p = tensor_ops.pack_int_to_inexact(
        q, cla.empty(q, (0,), dtype=np.int32), np.float64
    )
    assert out_p.shape == (0,) and out_p.dtype == np.float64

    # gather_boxes & scatter_boxes
    g_out, g_evt = tensor_ops.gather_boxes(
        q, cla.empty(q, (4, 3), dtype=np.float64), cla.empty(q, (0,), dtype=np.int32)
    )
    g_evt.wait()
    assert g_out.shape == (0, 3) and g_evt in g_out.events

    s_dst = cla.zeros(q, (4, 3), dtype=np.float64)
    s_out, s_evt = tensor_ops.scatter_boxes(
        q,
        cla.empty(q, (0, 3), dtype=np.float64),
        cla.empty(q, (0,), dtype=np.int32),
        s_dst,
    )
    s_evt.wait()
    assert s_out is s_dst and s_evt in s_dst.events

    # gather_leaf_particles & scatter_add_leaf_particles
    vals = cla.empty(q, (2, 8), dtype=np.float64)
    gidx = cla.empty(q, (0, 4), dtype=np.int32)
    gl_out, gl_evt = tensor_ops.gather_leaf_particles(q, vals, gidx)
    gl_evt.wait()
    assert gl_out.shape == (0, 2, 4) and gl_evt in gl_out.events
    sl_out, sl_evt = tensor_ops.scatter_add_leaf_particles(q, gl_out, gidx, vals)
    sl_evt.wait()
    assert sl_out is vals and sl_evt in vals.events

    # copy_2d_contiguous & permute_leaf_dofs
    c_out, c_evt = tensor_ops.copy_2d_contiguous(
        q, cla.empty(q, (0, 4), dtype=np.float64)
    )
    c_evt.wait()
    assert c_out.shape == (0, 4) and c_evt in c_out.events

    p_out, p_evt = tensor_ops.permute_leaf_dofs(
        q,
        cla.empty(q, (0, 4), dtype=np.float64),
        cla.to_device(q, np.arange(4, dtype=np.int32)),
    )
    p_evt.wait()
    assert p_out.shape == (0, 4) and p_evt in p_out.events

    # PDE-conforming zero-size launch wrappers
    ext_out = cla.empty(q, (0, 2), dtype=np.float64)
    ext_evt = pde_kernels.run_extract_modes(
        q,
        cla.empty(q, (0, 4), dtype=np.float64),
        cla.to_device(q, np.array([0, 1], dtype=np.int32)),
        ext_out,
    )
    ext_evt.wait()
    assert ext_evt in ext_out.events

    dm_out = cla.empty(q, (0,), dtype=np.float64)
    dm_evt = pde_kernels.run_box_disp_mass(
        q,
        cla.empty(q, (0, 4), dtype=np.float64),
        cla.to_device(q, np.ones(4, dtype=np.float64)),
        cla.empty(q, (0,), dtype=np.float64),
        dm_out,
    )
    dm_evt.wait()
    assert dm_evt in dm_out.events

    le = cla.empty(q, (4, 6), dtype=np.float64)
    uh = cla.empty(q, (4, 6), dtype=np.float64)
    l2p_evt = pde_kernels.run_direct_add_l2p(
        q,
        le,
        cla.empty(q, (0,), dtype=np.int32),
        cla.empty(q, (0,), dtype=np.int32),
        cla.to_device(q, np.ones(6, dtype=np.float64)),
        uh,
        n_copy=6,
    )
    l2p_evt.wait()
    assert l2p_evt in uh.events

    gs_out = cla.empty(q, (0, 3), dtype=np.float64)
    gs_evt = pde_kernels.run_gather_scale_slice(
        q,
        le,
        cla.empty(q, (0,), dtype=np.int32),
        cla.to_device(q, np.ones(3, dtype=np.float64)),
        gs_out,
        slice_offset=0,
        n_slice=3,
    )
    gs_evt.wait()
    assert gs_evt in gs_out.events
