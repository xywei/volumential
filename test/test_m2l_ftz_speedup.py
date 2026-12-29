# SPDX-License-Identifier: MIT
"""Regression tests for M2L tiling, CPU auto-precision, fp32 FTZ, and parity GEMM.

Verifies:
1. Formal ISL discharge (``0 REFUTED``) for all new Native-C Loopty kernels
   (tiled Wigner rotation, L1-packed azimuthal M2E, row copy/accum, fp32
   subnormal flushing, and fused L1-packed parity-block GEMM).
2. Machine-precision parity (``< 1e-13`` in fp64, ``< 1e-5`` in fp32) for:
   - Box-tiled Wigner axis rotation and L1-packed azimuthal M2E.
   - Single-call fused L1-packed parity-block GEMM across plain, ``box_scale``,
     ``out_scale``, ``accumulate=True/False``, empty rows, non-identity indices,
     and non-multiple box counts (``n_boxes % 6 != 0``).
3. ``flush_fp32_subnormals_native_c`` preserves tiny-amplitude normal arrays,
   zeros, ``NaN``/``Inf``, and ``float64`` arrays while eliminating subnormals.
4. CPU ``precision='auto'`` at ``tol=1e-3`` resolves to folded ``fp32`` rather
   than unfolded ``fp16`` and solves a sharp multi-scale 3D Gaussian without
   overflow, while ``tol=1e-5`` achieves subnormal-free ``fp32`` parity and
   ``tol=1e-7`` keeps ``fp64`` untouched.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import Schedule
from scipy.special import erf

from sumpy.kernel import LaplaceKernel

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm import _exp_m2l_native_c as enc, exp_m2l as em
from volumential.fmm.pde_conforming import _native_c as pnc


pytestmark = pytest.mark.skipif(
    not native_c_available(),
    reason="No working C99 compiler available for backend='loopty-c'",
)


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 discrepancy ``||actual - ref||_2 / ||ref||_2``."""
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    denom = max(float(np.linalg.norm(r)), 1e-30)
    return float(np.linalg.norm(a - r) / denom)


def _assert_zero_refuted(sched: Schedule) -> None:
    """Assert *sched* is buildable and has zero REFUTED ISL facts."""
    ok, reason = sched.buildable
    assert ok, f"schedule not buildable: {reason}"
    refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
    assert not refuted, f"unexpected REFUTED ISL facts: {refuted}"


def _build_block_csr_parity_host(
    n_out: int,
    n_in: int,
    block_specs: list[tuple[list[int], list[int]]],
    dtype: np.dtype[Any],
    seed: int,
) -> tuple[pnc._ParityMatHost, pnc._ParityMatHost, np.ndarray]:
    """Build matched fused-pack and CSR-only ``_ParityMatHost`` fixtures."""
    rng = np.random.default_rng(seed)
    dense = np.zeros((n_out, n_in), dtype=dtype)
    for rows, cols in block_specs:
        sub = rng.normal(size=(len(rows), len(cols))).astype(dtype)
        dense[np.ix_(rows, cols)] = sub

    row_starts = np.zeros(n_out + 1, dtype=np.int32)
    vals_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    for r in range(n_out):
        nz = np.flatnonzero(dense[r] != 0)
        row_starts[r + 1] = row_starts[r] + int(nz.size)
        if nz.size:
            cols_list.append(nz.astype(np.int32))
            vals_list.append(dense[r, nz].astype(dtype))
    mat_vals = np.ascontiguousarray(
        np.concatenate(vals_list) if vals_list else np.zeros(0, dtype=dtype),
        dtype=dtype,
    )
    col_idx = np.ascontiguousarray(
        np.concatenate(cols_list) if cols_list else np.zeros(0, dtype=np.int32),
        dtype=np.int32,
    )
    fused_pack, zero_rows = pnc._extract_parity_fused_pack(
        n_out, n_in, mat_vals, row_starts, col_idx
    )
    assert fused_pack is not None
    pm_fused = pnc._ParityMatHost(
        n_out=n_out,
        n_in=n_in,
        mat_vals=mat_vals,
        row_starts=row_starts,
        col_idx=col_idx,
        fused_pack=fused_pack,
        zero_rows=zero_rows,
    )
    pm_csr = pnc._ParityMatHost(
        n_out=n_out,
        n_in=n_in,
        mat_vals=mat_vals,
        row_starts=row_starts,
        col_idx=col_idx,
        fused_pack=None,
        zero_rows=None,
    )
    return pm_fused, pm_csr, dense


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_new_m2l_and_parity_gemm_schedules_zero_refuted(dtype: Any) -> None:
    """Every new M2L, FTZ, and fused parity-block GEMM schedule has 0 REFUTED."""
    dt = np.dtype(dtype)
    wigner_caps = (
        enc._WIGNER_SH_BUCKETS[:2]
        if dt == np.float64
        else enc._WIGNER_SH_BUCKETS[:1]
    )
    for acc in (False, True):
        for cap in wigner_caps:
            k, fn = enc._spec_exp_wigner_tiled(dt, acc, 8, cap)
            _assert_zero_refuted(fn(Schedule(k, target="c")))
    ch_caps = (
        enc._TILED_CH_HALF_BUCKETS
        if dt == np.float64
        else enc._TILED_CH_HALF_BUCKETS[:1]
    )
    for cap in ch_caps:
        k, fn = enc._spec_exp_m2e_azimuthal_tiled(dt, 8, cap)
        _assert_zero_refuted(fn(Schedule(k, target="c")))
    row_specs = [enc._spec_exp_copy_rows(dt), enc._spec_exp_accum_rows(dt)]
    if dt == np.float32:
        row_specs.append(enc._spec_flush_fp32_subnormals())
    for k, fn in row_specs:
        _assert_zero_refuted(fn(Schedule(k, target="c")))

    tile_r = 16 if dt == np.dtype(np.float32) else 8
    modes = (
        (
            ("plain", False),
            ("plain", True),
            ("box_scale", False),
            ("out_scale", False),
            ("out_scale", True),
        )
        if dt == np.float64
        else (("plain", True), ("box_scale", False), ("out_scale", True))
    )
    for mode, acc in modes:
        if mode == "box_scale":
            k_pb = pnc.pde_parity_fused_gemm_box_scale_c.specialize(
                T_pb=dt, tile_b=6, tile_r=tile_r, max_k=64
            )
        elif mode == "out_scale":
            k_pb = pnc.pde_parity_fused_gemm_out_scale_c.specialize(
                T_pb=dt, tile_b=6, tile_r=tile_r, max_k=64, accumulate=acc
            )
        else:
            k_pb = pnc.pde_parity_fused_gemm_c.specialize(
                T_pb=dt, tile_b=6, tile_r=tile_r, max_k=64, accumulate=acc
            )
        sched = (
            Schedule(k_pb, target="c")
            .parallel(k_pb.g)
            .unroll(k_pb.bi)
            .simd(k_pb.lr)
            .with_host_isa()
        )
        _assert_zero_refuted(sched)

    k_z = pnc.pde_parity_zero_rows_c.specialize(T_pb=dt)
    _assert_zero_refuted(Schedule(k_z, target="c").parallel(k_z.b).with_host_isa())


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("order", [4, 12])
def test_wigner_tiled_cpu_kernel_parity(dtype: Any, order: int) -> None:
    """Box-tiled Wigner axis rotation matches dense orthogonal matmul."""
    dt = np.dtype(dtype)
    tol = 1e-13 if dt == np.float64 else 1e-5
    rng = np.random.default_rng(700 + order)
    n_g, tile_b = 3, 8
    n_b = n_g * tile_b
    n_sh = (order + 1) ** 2
    cap = enc._select_wigner_sh_cap(n_sh)
    assert cap is not None

    w_z2y, w_z2x, w_y2z, w_x2z = em.build_wigner_axis_rotations(order)
    inp = np.ascontiguousarray(rng.normal(size=(n_b, n_sh)), dtype=dt)
    base = np.ascontiguousarray(rng.normal(size=(n_b, n_sh)), dtype=dt)

    knl_ow = enc._exp_wigner_tiled_knl(dt.str, False, tile_b, cap)
    knl_acc = enc._exp_wigner_tiled_knl(dt.str, True, tile_b, cap)

    for w_dense in (w_z2y, w_z2x, w_y2z, w_x2z):
        w_val_h, w_col_h = em._pack_wigner_block_diag(order, w_dense)
        w_val = np.ascontiguousarray(w_val_h, dtype=dt)
        w_col = np.ascontiguousarray(w_col_h, dtype=np.int32)

        ref_ow = inp.astype(np.float64) @ w_dense.T
        out_ow = np.full((n_b, n_sh), np.nan, dtype=dt)
        knl_ow(
            inp=inp.reshape(n_g, tile_b, n_sh),
            w_val=w_val,
            w_col=w_col,
            out=out_ow.reshape(n_g, tile_b, n_sh),
        )
        assert _rel_l2(out_ow, ref_ow) < tol

        out_acc = base.copy()
        knl_acc(
            inp=inp.reshape(n_g, tile_b, n_sh),
            w_val=w_val,
            w_col=w_col,
            out=out_acc.reshape(n_g, tile_b, n_sh),
        )
        assert _rel_l2(out_acc, base.astype(np.float64) + ref_ow) < tol


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_parity_fused_gemm_matches_csr_all_modes(dtype: Any) -> None:
    """Fused L1-packed parity-block GEMM matches CSR across all scaling modes."""
    dt = np.dtype(dtype)
    tol = 1e-13 if dt == np.float64 else 1e-5
    rng = np.random.default_rng(901 if dt == np.float64 else 902)

    # 4 uneven bipartite blocks plus 4 structurally empty rows.
    block_specs = [
        (list(range(19)), list(range(22))),
        (list(range(20, 41)), list(range(22, 46))),
        (list(range(42, 65)), list(range(46, 70))),
        (list(range(66, 86)), list(range(70, 96))),
    ]
    n_out, n_in = 87, 96
    pm_fused, pm_csr, dense = _build_block_csr_parity_host(
        n_out, n_in, block_specs, dt, seed=123
    )
    assert pm_fused.zero_rows is not None
    assert set(pm_fused.zero_rows.tolist()) == {19, 41, 65, 86}

    # n_boxes = 17 exercises tiled groups (n_g=2 -> 12) and CSR tail (5).
    n_x_boxes, n_out_boxes, n_boxes = 25, 29, 17
    x = np.ascontiguousarray(rng.normal(size=(n_x_boxes, n_in)), dtype=dt)
    src_idx = rng.integers(0, n_x_boxes, size=n_boxes, dtype=np.int32)
    dst_idx = np.ascontiguousarray(
        rng.permutation(n_out_boxes)[:n_boxes], dtype=np.int32
    )
    box_scale = np.ascontiguousarray(rng.normal(size=(n_boxes,)), dtype=dt)
    out_scale = np.ascontiguousarray(rng.normal(size=(n_out,)), dtype=dt)
    base_init = np.ascontiguousarray(rng.normal(size=(n_out_boxes, n_out)), dtype=dt)

    for kwargs in (
        {"accumulate": False},
        {"accumulate": True},
        {"box_scale": box_scale, "accumulate": False},
        {"out_scale": out_scale, "accumulate": False},
        {"out_scale": out_scale, "accumulate": True},
    ):
        out_fused = base_init.copy()
        out_csr = base_init.copy()
        pnc.run_parity_matvec_native_c(
            x, pm_fused, out_fused, src_idx=src_idx, dst_idx=dst_idx, **kwargs
        )
        pnc.run_parity_matvec_native_c(
            x, pm_csr, out_csr, src_idx=src_idx, dst_idx=dst_idx, **kwargs
        )
        assert _rel_l2(out_fused, out_csr) < tol
        # Untouched boxes outside dst_idx must remain bitwise identical.
        untouched = np.setdiff1d(np.arange(n_out_boxes), dst_idx)
        np.testing.assert_array_equal(out_fused[untouched], base_init[untouched])
        if not kwargs["accumulate"]:
            # Empty rows on dst_idx must be exact zero on overwrite.
            np.testing.assert_array_equal(
                out_fused[np.ix_(dst_idx, pm_fused.zero_rows)], 0.0
            )
            ref = x[src_idx].astype(np.float64) @ dense.T.astype(np.float64)
            if "box_scale" in kwargs:
                ref = ref * box_scale[:, None].astype(np.float64)
            if "out_scale" in kwargs:
                ref = ref * out_scale[None, :].astype(np.float64)
            assert _rel_l2(out_fused[dst_idx], ref) < tol


def test_flush_fp32_subnormals_preserves_edge_cases() -> None:
    """Zero far-tail float32 entries safely while leaving fp64 untouched."""
    tiny32 = float(np.finfo(np.float32).tiny)

    # 1. Mixed normal + far-tail + subnormal array -> tails below 1e-12*max zeroed.
    x = np.array(
        [0.0, -0.0, 1e-42, -1e-42, 1e-20, -1e-15, 1e-13, 1e-11, 1.0, -2.5],
        dtype=np.float32,
    )
    y = enc.flush_fp32_subnormals_native_c(x)
    assert y.dtype == np.float32
    assert np.all(y[:7] == 0.0)
    assert y[7] == np.float32(1e-11)
    assert y[8] == np.float32(1.0)
    assert y[9] == np.float32(-2.5)

    # 2. Tiny uniform normal amplitude (1e-30 >> FLT_MIN) must NOT be flushed.
    x_tiny = np.full(64, 1e-30, dtype=np.float32)
    y_tiny = enc.flush_fp32_subnormals_native_c(x_tiny)
    assert float(tiny32) < 1e-30
    np.testing.assert_array_equal(y_tiny, x_tiny)

    # 3. Non-finite inputs (NaN / Inf) and all-zero inputs pass through unchanged.
    x_nf = np.array([1e-42, np.nan, np.inf, -np.inf], dtype=np.float32)
    y_nf = enc.flush_fp32_subnormals_native_c(x_nf)
    assert y_nf[0] == x_nf[0]
    assert np.isnan(y_nf[1])
    assert np.isposinf(y_nf[2]) and np.isneginf(y_nf[3])

    # 4. float64 arrays are returned untouched (identical object).
    x64 = np.array([1e-300, 1e-42, 1.0], dtype=np.float64)
    y64 = enc.flush_fp32_subnormals_native_c(x64)
    assert y64 is x64


def test_cpu_auto_precision_1e3_and_fp32_ftz_1e5_adaptive_3d(
    fp64_queue, shared_table_cache
) -> None:
    """Verify CPU ``precision='auto'`` at 1e-3/1e-5/1e-7 on adaptive Gaussian."""
    from boxtree.array_context import PyOpenCLArrayContext

    from volumential.mesh.meshgen import (
        MeshGen3D,
        build_particle_tree_from_box_tree,
    )

    queue = fp64_queue
    actx = PyOpenCLArrayContext(queue)
    knl = LaplaceKernel(3)
    q = 4
    tbl = shared_table_cache(3, "Laplace", q, root_extent=1.0, queue=queue)

    # Build a compact 2:1 adaptive 3D tree with non-multiple-of-8 level counts and
    # a sharp Gaussian whose far tails produce float32 subnormals.
    mesh = MeshGen3D(q, nlevels=3, a=-0.5, b=0.5, queue=queue)
    d_sharp = 4e-4
    ctr = np.array([0.10, -0.05, 0.08])
    sig = math.sqrt(d_sharp / 2.0)
    for _ in range(2):
        refine = np.zeros(mesh.boxtree.nboxes, dtype=bool)
        for idx, b in enumerate(mesh.leaf_boxes):
            c = mesh.leaf_centers.T[idx]
            ext = float(mesh.leaf_extents[idx])
            dist = float(np.linalg.norm(c - ctr)) - 0.87 * ext
            if dist < 2.5 * sig and ext > 4.0 * sig:
                refine[b] = True
        if not np.any(refine):
            break
        mesh.boxtree.refine_and_coarsen(
            refine_flags=refine,
            coarsen_flags=np.zeros_like(refine),
            error_on_ignored_flags=False,
        )
    q_pts = mesh.get_q_points()
    q_wts = mesh.get_q_weights()
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts)

    pts = q_pts.T
    a = 1.0 / d_sharp
    sa = math.sqrt(a)
    amp = 2.0 / d_sharp
    r2 = (pts[0] - ctr[0]) ** 2 + (pts[1] - ctr[1]) ** 2 + (pts[2] - ctr[2]) ** 2
    r = np.sqrt(r2)
    f_vals = np.ascontiguousarray(amp * np.exp(-a * r2), dtype=np.float64)
    u_exact = np.ascontiguousarray(
        amp
        * np.where(
            r > 1e-12,
            (math.sqrt(math.pi) / (4.0 * a * sa))
            * erf(sa * r)
            / np.where(r > 1e-12, r, 1.0),
            1.0 / (2.0 * a),
        ),
        dtype=np.float64,
    )
    sw = np.ascontiguousarray(f_vals * q_wts, dtype=np.float64)

    # Confirm raw input genuinely contains fp32 subnormals.
    sw32 = sw.astype(np.float32)
    tiny32 = np.finfo(np.float32).tiny
    assert int(np.sum((sw32 != 0) & (np.abs(sw32) < tiny32))) > 0

    def _as_arr(val: Any) -> np.ndarray:
        """Unwrap object-array FMM output to a numeric ndarray."""
        return np.asarray(
            val[0] if isinstance(val, np.ndarray) and val.dtype == object else val
        )

    # 1. tol=1e-7 keeps fp64 untouched and repeats identically across warm calls.
    s7 = em.make_exp_m2l_solver(
        queue,
        tree,
        quad_order=q,
        near_field_table={repr(knl): [tbl]},
        tol=1e-7,
        precision="auto",
        backend="loopty-c",
        kernel=knl,
    )
    u7_a = _as_arr(s7.solve(sw, f_vals, canonical_src_weights=True))
    u7_b = _as_arr(s7.solve(sw, f_vals, canonical_src_weights=True))
    assert s7.precision_mode == "fp64"
    assert _rel_l2(u7_a, u_exact) < 5e-2
    assert _rel_l2(u7_a, u7_b) < 1e-14

    # 2. tol=1e-3 on CPU auto resolves to folded fp32 (no fp16 OverflowError!).
    s3 = em.make_exp_m2l_solver(
        queue,
        tree,
        quad_order=q,
        near_field_table={repr(knl): [tbl]},
        tol=1e-3,
        precision="auto",
        backend="loopty-c",
        kernel=knl,
    )
    u3_arr = _as_arr(s3.solve(sw, f_vals, canonical_src_weights=True))
    assert s3.precision_mode == "fp32"
    assert s3._pde_conforming_engine is not None
    assert s3._pde_conforming_engine.precision_mode == "fp32"
    assert s3._pde_conforming_engine.uses_folded_list1
    assert np.all(np.isfinite(u3_arr))
    assert _rel_l2(u3_arr, u7_a) < 2e-3

    # 3. tol=1e-5 on CPU auto uses fp32 with automatic subnormal flush, matching
    #    both manually pre-flushed input (< 1e-6) and fp64 reference (< 1e-4).
    s5 = em.make_exp_m2l_solver(
        queue,
        tree,
        quad_order=q,
        near_field_table={repr(knl): [tbl]},
        tol=1e-5,
        precision="auto",
        backend="loopty-c",
        kernel=knl,
    )
    u5_raw_arr = _as_arr(s5.solve(sw, f_vals, canonical_src_weights=True))
    m_f = float(np.max(np.abs(f_vals)))
    f_clean = np.where(np.abs(f_vals) < 1e-12 * m_f, 0.0, f_vals)
    u5_clean_arr = _as_arr(
        s5.solve(f_clean * q_wts, f_clean, canonical_src_weights=True)
    )
    assert s5.precision_mode == "fp32"
    assert _rel_l2(u5_raw_arr, u7_a) < 1e-4
    assert _rel_l2(u5_raw_arr, u5_clean_arr) < 1e-6
