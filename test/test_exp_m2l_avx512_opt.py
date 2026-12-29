# SPDX-License-Identifier: MIT
"""Tests for AVX-512 Native-C microkernel optimizations in 3D :mod:`exp_m2l`.

Verifies:
1. Formal ISL discharge (``0 REFUTED``, ``buildable == (True, '')``) across all
   ``ExpM2L`` Native-C schedules (``fp64`` and ``fp32``, all scratch buckets).
2. Direct microkernel parity against exact NumPy references for:
   - Unit-stride AVX-512 AXPY Wigner axis rotations (``W_z2y``, ``W_z2x``,
     ``W_y2z``, ``W_x2z``, overwrite and accumulate).
   - Box-tiled (``tile_b=8``) and untiled gather-free parity-split radial
     ``M2E`` and ``E2L`` (including ``n_b % 8 != 0`` tails, ``n_b < 8``, and
     the degenerate ``order=0`` case with zero odd channels).
   - Box-tiled (``tile_b=8``) and ring-contiguous parity-packed azimuthal
     ``M2E`` and ``E2L`` across all 3 axes (``±z``, ``±y``, ``±x``) for both
     3D Laplace and 3D Yukawa.
3. End-to-end 3D volume FMM parity against OpenCL ``ExpM2L`` on uniform and
   2:1 adaptive trees for 3D Laplace and 3D Yukawa in ``fp64`` (``< 1e-14``)
   and ``fp32`` (``< 1e-6``).
"""

from __future__ import annotations

import gc
import math
from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import Rows, Schedule

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm import _exp_m2l_native_c as enc, exp_m2l as em


pytestmark = pytest.mark.skipif(
    not native_c_available(),
    reason="No working C99 compiler available for backend='loopty-c'",
)
FULL = pytest.mark.full_accuracy


_END_TO_END_PLAN_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}


@lru_cache(maxsize=8)
def _cached_wigner_rotations(order: int):
    return em.build_wigner_axis_rotations(order)


@lru_cache(maxsize=16)
def _cached_quad_and_ops(q_tol: float, kappa_b: float, order: int):
    rule = em.build_exp_m2l_quadrature(q_tol, kappa_b=kappa_b)
    ops_h = em.build_m2e_e2l_operators(order, rule)
    return rule, ops_h


@lru_cache(maxsize=16)
def _cached_rsr_and_octant(order: int, kappa_b_child: float):
    rsr_ops = em.build_exp_rsr_m2m_operators(order, kappa_b_child=kappa_b_child)
    t_m2m = em.build_octant_m2m_matrix(order, kappa_b_child=kappa_b_child)
    return rsr_ops, t_m2m


def _cached_3d_mesh_plan(
    cl_ctx: Any, *, q_order: int, nlevels: int, adaptive: bool
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    key = (id(cl_ctx), q_order, nlevels, adaptive)
    if key in _END_TO_END_PLAN_CACHE:
        return _END_TO_END_PLAN_CACHE[key]
    import pyopencl as cl
    from sumpy.array_context import PyOpenCLArrayContext

    from volumential.fmm.native_driver import build_native_fmm_plan
    from volumential.mesh.meshgen import MeshGen3D
    from volumential.mesh.tree import build_particle_tree_from_box_tree

    queue = cl.CommandQueue(cl_ctx)
    actx = PyOpenCLArrayContext(queue)
    mesh = MeshGen3D(q_order, nlevels, a=-1.0, b=1.0, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        r = np.linalg.norm(ctrs, axis=1)
        mesh.update_mesh(
            -r, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
        )
    q_pts_h = mesh.get_q_points()
    w_np = np.asarray(mesh.get_q_weights(), dtype=np.float64)
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    plan = build_native_fmm_plan(tree, traversal_mode="implicit_morton", queue=queue)
    pts = np.asarray(q_pts_h, dtype=np.float64)
    if pts.shape[0] == 3 and pts.shape[1] != 3:
        pts = pts.T
    res = (queue, plan, pts, w_np)
    _END_TO_END_PLAN_CACHE[key] = res
    return res


@pytest.fixture(scope="module", autouse=True)
def _release_heavy_exp_m2l_caches_after_module() -> Any:
    """Release heavy compiled Native-C / GPU caches at module teardown so xdist
    CI workers stay well below memory-guard thresholds on subsequent test files.
    """
    yield
    for attr in (
        "_exp_rsr_cyclic_m2m_knl",
        "_exp_rsr_cyclic_l2l_knl",
        "_exp_rsr_m2m_fused_knl",
        "_exp_rsr_l2l_fused_knl",
        "exp_rsr_cyclic_m2m_gpu_schedule",
        "exp_rsr_cyclic_l2l_gpu_schedule",
        "exp_rsr_cyclic_m2m_unpack_gpu_schedule",
        "exp_rsr_cyclic_l2l_scatter_gpu_schedule",
    ):
        fn = getattr(enc, attr, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()
    enc._GPU_CYCLIC_CL_CACHE.clear()
    _END_TO_END_PLAN_CACHE.clear()
    _cached_wigner_rotations.cache_clear()
    _cached_quad_and_ops.cache_clear()
    _cached_rsr_and_octant.cache_clear()
    gc.collect()


@pytest.fixture(scope="module")
def _shared_fp64_cl_ctx() -> Any:
    """Share a single FP64 OpenCL context across OpenCL tests in this module."""
    try:
        from _opencl_test_utils import create_fp64_context_or_skip
    except ImportError:
        from test._opencl_test_utils import create_fp64_context_or_skip

    return create_fp64_context_or_skip()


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


def _build_host_radial_pack(
    ops_h: em.M2EE2LOperators, dt: np.dtype[Any]
) -> dict[str, Any]:
    """Pack zero-padding-free radial tables from *ops_h* matching host mirror."""
    n_sh = ops_h.n_sh
    n_ch = ops_h.n_ch
    n_lam = ops_h.n_lam
    rad_even_val = np.ascontiguousarray(
        np.transpose(ops_h.rad_even_val, (1, 2, 0)), dtype=dt
    )
    rad_even_col = np.ascontiguousarray(ops_h.rad_even_col.T, dtype=np.int32)
    rad_odd_val = np.ascontiguousarray(
        np.transpose(ops_h.rad_odd_val, (1, 2, 0)), dtype=dt
    )
    rad_odd_col = np.ascontiguousarray(ops_h.rad_odd_col.T, dtype=np.int32)
    rad_e2l_val = np.ascontiguousarray(ops_h.rad_e2l_val.T, dtype=dt)
    sh_to_ch = np.ascontiguousarray(ops_h.sh_to_ch, dtype=np.int32)
    sh_z_par = np.ascontiguousarray(ops_h.sh_z_par, dtype=dt)

    ev_offsets = np.zeros(n_ch + 1, dtype=np.int32)
    od_offsets = np.zeros(n_ch + 1, dtype=np.int32)
    ev_sh_list: list[int] = []
    od_sh_list: list[int] = []
    m2e_ev_cols: list[np.ndarray] = []
    m2e_od_cols: list[np.ndarray] = []
    e2l_ev_cols: list[np.ndarray] = []
    e2l_od_cols: list[np.ndarray] = []
    for ch in range(n_ch):
        ev_sh_ids = [
            sh
            for sh in range(n_sh)
            if int(sh_to_ch[sh]) == ch and float(sh_z_par[sh]) > 0.0
        ]
        od_sh_ids = [
            sh
            for sh in range(n_sh)
            if int(sh_to_ch[sh]) == ch and float(sh_z_par[sh]) < 0.0
        ]
        for r_i, sh in enumerate(ev_sh_ids):
            assert int(rad_even_col[r_i, ch]) == sh
            ev_sh_list.append(sh)
            m2e_ev_cols.append(rad_even_val[:, r_i, ch])
            e2l_ev_cols.append(rad_e2l_val[:, sh])
        for r_i, sh in enumerate(od_sh_ids):
            assert int(rad_odd_col[r_i, ch]) == sh
            od_sh_list.append(sh)
            m2e_od_cols.append(rad_odd_val[:, r_i, ch])
            e2l_od_cols.append(rad_e2l_val[:, sh])
        ev_offsets[ch + 1] = len(ev_sh_list)
        od_offsets[ch + 1] = len(od_sh_list)

    n_sh_ev = len(ev_sh_list)
    n_sh_od = len(od_sh_list)
    return {
        "rad_even_val": rad_even_val,
        "rad_even_col": rad_even_col,
        "rad_odd_val": rad_odd_val,
        "rad_odd_col": rad_odd_col,
        "rad_e2l_val": rad_e2l_val,
        "sh_to_ch": sh_to_ch,
        "sh_z_par": sh_z_par,
        "ev_id_rows": Rows(np.arange(n_sh_ev, dtype=np.int32), offsets=ev_offsets),
        "od_id_rows": Rows(np.arange(n_sh_od, dtype=np.int32), offsets=od_offsets),
        "ev_sh_flat": np.ascontiguousarray(ev_sh_list, dtype=np.int32),
        "od_sh_flat": np.ascontiguousarray(od_sh_list, dtype=np.int32),
        "rad_m2e_ev": (
            np.ascontiguousarray(np.stack(m2e_ev_cols, axis=1), dtype=dt)
            if n_sh_ev > 0
            else np.zeros((n_lam, 0), dtype=dt)
        ),
        "rad_m2e_od": (
            np.ascontiguousarray(np.stack(m2e_od_cols, axis=1), dtype=dt)
            if n_sh_od > 0
            else np.zeros((n_lam, 0), dtype=dt)
        ),
        "rad_e2l_ev": (
            np.ascontiguousarray(np.stack(e2l_ev_cols, axis=1), dtype=dt)
            if n_sh_ev > 0
            else np.zeros((n_lam, 0), dtype=dt)
        ),
        "rad_e2l_od": (
            np.ascontiguousarray(np.stack(e2l_od_cols, axis=1), dtype=dt)
            if n_sh_od > 0
            else np.zeros((n_lam, 0), dtype=dt)
        ),
    }


# ---------------------------------------------------------------------------
# 1. ISL Verification Gates (All Schedules + Scratch Buckets)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype", [np.float64, pytest.param(np.float32, marks=FULL)]
)
def test_exp_m2l_avx512_schedules_zero_refuted(dtype: Any) -> None:
    """Every ExpM2L Native-C schedule and scratch bucket has 0 REFUTED ISL facts."""
    dt = np.dtype(dtype)
    scheds = enc.all_exp_native_c_schedules(dt)
    assert len(scheds) >= 35
    for sched in scheds:
        _assert_zero_refuted(sched)
    for cap in enc._TILED_SH_HALF_BUCKETS:
        _assert_zero_refuted(enc._build_exp_m2e_radial_tiled_sched(dt, 8, cap))
        _assert_zero_refuted(
            enc._build_exp_e2l_radial_tiled_sched(dt, False, 8, cap)
        )
        _assert_zero_refuted(enc._build_exp_e2l_radial_tiled_sched(dt, True, 8, cap))
    del scheds
    gc.collect()


def test_exp_m2l_avx512_schedules_zero_refuted_fp32_smoke() -> None:
    """Representative fp32 ExpM2L schedules & boundary buckets discharge ISL."""
    dt = np.dtype(np.float32)
    for spec in (
        enc._spec_exp_p2m(dt),
        enc._spec_exp_wigner_tiled(dt, False, 8),
        enc._spec_exp_rsr_cyclic_m2m(dt, 8, 400),
    ):
        _assert_zero_refuted(enc._sched_from_spec(spec))
    for cap in (enc._TILED_SH_HALF_BUCKETS[0], enc._TILED_SH_HALF_BUCKETS[-1]):
        _assert_zero_refuted(enc._build_exp_m2e_radial_tiled_sched(dt, 8, cap))
        _assert_zero_refuted(enc._build_exp_e2l_radial_tiled_sched(dt, True, 8, cap))
    gc.collect()


# ---------------------------------------------------------------------------
# 2. Pure-CPU Microkernel Parity (NumPy Reference)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("order", [4, 12, 16])
def test_wigner_axpy_cpu_kernel_parity(dtype: Any, order: int) -> None:
    """Unit-stride AVX-512 AXPY Wigner kernel matches dense orthogonal matmul."""
    dt = np.dtype(dtype)
    tol = 1e-13 if dt == np.float64 else 1e-5
    rng = np.random.default_rng(100 + order)
    n_b = 19
    n_sh = (order + 1) ** 2

    w_z2y, w_z2x, w_y2z, w_x2z = _cached_wigner_rotations(order)
    inp = np.ascontiguousarray(rng.normal(size=(n_b, n_sh)), dtype=dt)
    base = np.ascontiguousarray(rng.normal(size=(n_b, n_sh)), dtype=dt)

    knl_ow = enc._exp_wigner_knl(dt.str, False)
    knl_acc = enc._exp_wigner_knl(dt.str, True)

    for w_dense in (w_z2y, w_z2x, w_y2z, w_x2z):
        w_val_h, w_col_h = em._pack_wigner_block_diag(order, w_dense)
        w_val = np.ascontiguousarray(w_val_h, dtype=dt)
        w_col = np.ascontiguousarray(w_col_h, dtype=np.int32)

        ref_ow = inp.astype(np.float64) @ w_dense.T
        out_ow = np.full((n_b, n_sh), np.nan, dtype=dt)
        knl_ow(inp=inp, w_val=w_val, w_col=w_col, out=out_ow)
        assert _rel_l2(out_ow, ref_ow) < tol

        out_acc = base.copy()
        knl_acc(inp=inp, w_val=w_val, w_col=w_col, out=out_acc)
        assert _rel_l2(out_acc, base.astype(np.float64) + ref_ow) < tol


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kappa_b", [0.0, 1.5])
@pytest.mark.parametrize("order,n_b", [(0, 16), (6, 3), (9, 11), (16, 16)])
def test_radial_m2e_and_e2l_tiled_and_untiled_parity(
    dtype: Any, kappa_b: float, order: int, n_b: int
) -> None:
    """Tiled & untiled radial M2E and E2L match exact NumPy contractions."""
    dt = np.dtype(dtype)
    tol = 1e-13 if dt == np.float64 else 1e-5
    rng = np.random.default_rng(200 + order + int(10 * kappa_b))

    q_tol = 1e-6 if order <= 10 else 1e-9
    _rule, ops_h = _cached_quad_and_ops(q_tol, kappa_b, order)
    pack = _build_host_radial_pack(ops_h, dt)
    n_sh = ops_h.n_sh
    n_ch = ops_h.n_ch
    n_lam = ops_h.n_lam

    mpole = np.ascontiguousarray(rng.normal(size=(n_b, n_sh)), dtype=dt)

    # Exact NumPy M2E radial reference
    c_pos_ref = np.zeros((n_b, n_lam, n_ch), dtype=np.float64)
    c_neg_ref = np.zeros((n_b, n_lam, n_ch), dtype=np.float64)
    for ch in range(n_ch):
        ev = np.einsum(
            "lr,br->bl",
            ops_h.rad_even_val[ch],
            mpole[:, ops_h.rad_even_col[ch]].astype(np.float64),
        )
        od = np.einsum(
            "lr,br->bl",
            ops_h.rad_odd_val[ch],
            mpole[:, ops_h.rad_odd_col[ch]].astype(np.float64),
        )
        c_pos_ref[:, :, ch] = ev + od
        c_neg_ref[:, :, ch] = ev - od

    # Untiled radial M2E
    c_pos_u = np.full((n_b, n_lam, n_ch), np.nan, dtype=dt)
    c_neg_u = np.full((n_b, n_lam, n_ch), np.nan, dtype=dt)
    enc._exp_m2e_rad_knl(dt.str)(
        mpole=mpole,
        rad_even_val=pack["rad_even_val"],
        rad_even_col=pack["rad_even_col"],
        rad_odd_val=pack["rad_odd_val"],
        rad_odd_col=pack["rad_odd_col"],
        c_pos=c_pos_u,
        c_neg=c_neg_u,
    )
    assert _rel_l2(c_pos_u, c_pos_ref) < tol
    assert _rel_l2(c_neg_u, c_neg_ref) < tol

    # Tiled radial M2E (for n_b >= 8)
    tile_b = 8
    sh_cap = enc._select_tiled_sh_half_cap(
        int(pack["ev_sh_flat"].size), int(pack["od_sh_flat"].size)
    )
    assert sh_cap is not None
    if n_b >= tile_b:
        n_g = n_b // tile_b
        n_main = n_g * tile_b
        c_pos_t = np.full((n_g, n_lam, n_ch, tile_b), np.nan, dtype=dt)
        c_neg_t = np.full((n_g, n_lam, n_ch, tile_b), np.nan, dtype=dt)
        enc._exp_m2e_rad_tiled_knl(dt.str, tile_b, sh_cap)(
            mpole=mpole[:n_main].reshape(n_g, tile_b, n_sh),
            ev_id=pack["ev_id_rows"],
            od_id=pack["od_id_rows"],
            ev_sh_flat=pack["ev_sh_flat"],
            od_sh_flat=pack["od_sh_flat"],
            rad_ev_val=pack["rad_m2e_ev"],
            rad_od_val=pack["rad_m2e_od"],
            c_pos_t=c_pos_t,
            c_neg_t=c_neg_t,
        )
        c_pos_got = np.transpose(c_pos_t, (0, 3, 1, 2)).reshape(n_main, n_lam, n_ch)
        c_neg_got = np.transpose(c_neg_t, (0, 3, 1, 2)).reshape(n_main, n_lam, n_ch)
        assert _rel_l2(c_pos_got, c_pos_ref[:n_main]) < tol
        assert _rel_l2(c_neg_got, c_neg_ref[:n_main]) < tol

    # Exact NumPy E2L radial reference
    d_pos = np.ascontiguousarray(rng.normal(size=(n_b, n_lam, n_ch)), dtype=dt)
    d_neg = np.ascontiguousarray(rng.normal(size=(n_b, n_lam, n_ch)), dtype=dt)
    inv_b = float(1.0 / (4.0 * math.pi * 0.25))
    loc_ref = np.zeros((n_b, n_sh), dtype=np.float64)
    for sh in range(n_sh):
        ch = int(ops_h.sh_to_ch[sh])
        sgn = float(ops_h.sh_z_par[sh])
        comb = d_pos[:, :, ch].astype(np.float64) + sgn * d_neg[:, :, ch].astype(
            np.float64
        )
        loc_ref[:, sh] = inv_b * (comb @ ops_h.rad_e2l_val[sh])

    base_loc = np.ascontiguousarray(rng.normal(size=(n_b, n_sh)), dtype=dt)

    # Untiled radial E2L (overwrite & accumulate)
    loc_u_ow = np.full((n_b, n_sh), np.nan, dtype=dt)
    enc._exp_e2l_rad_knl(dt.str, False)(
        d_pos=d_pos,
        d_neg=d_neg,
        rad_adj=pack["rad_e2l_val"],
        sh_to_ch=pack["sh_to_ch"],
        sh_z_par=pack["sh_z_par"],
        inv_box_ext=inv_b,
        loc_out=loc_u_ow,
    )
    assert _rel_l2(loc_u_ow, loc_ref) < tol

    loc_u_acc = base_loc.copy()
    enc._exp_e2l_rad_knl(dt.str, True)(
        d_pos=d_pos,
        d_neg=d_neg,
        rad_adj=pack["rad_e2l_val"],
        sh_to_ch=pack["sh_to_ch"],
        sh_z_par=pack["sh_z_par"],
        inv_box_ext=inv_b,
        loc_out=loc_u_acc,
    )
    assert _rel_l2(loc_u_acc, base_loc.astype(np.float64) + loc_ref) < tol

    # Tiled radial E2L (overwrite & accumulate)
    if n_b >= tile_b:
        n_g = n_b // tile_b
        n_main = n_g * tile_b
        d_pos_t = np.ascontiguousarray(
            np.transpose(
                d_pos[:n_main].reshape(n_g, tile_b, n_lam, n_ch), (0, 2, 3, 1)
            )
        )
        d_neg_t = np.ascontiguousarray(
            np.transpose(
                d_neg[:n_main].reshape(n_g, tile_b, n_lam, n_ch), (0, 2, 3, 1)
            )
        )
        loc_t_ow = np.full((n_g, tile_b, n_sh), np.nan, dtype=dt)
        enc._exp_e2l_rad_tiled_knl(dt.str, False, tile_b, sh_cap)(
            d_pos_t=d_pos_t,
            d_neg_t=d_neg_t,
            ev_id=pack["ev_id_rows"],
            od_id=pack["od_id_rows"],
            rad_e2l_ev=pack["rad_e2l_ev"],
            rad_e2l_od=pack["rad_e2l_od"],
            ev_sh_flat=pack["ev_sh_flat"],
            od_sh_flat=pack["od_sh_flat"],
            inv_box_ext=inv_b,
            loc_out=loc_t_ow,
        )
        assert _rel_l2(loc_t_ow.reshape(n_main, n_sh), loc_ref[:n_main]) < tol

        loc_t_acc = base_loc[:n_main].reshape(n_g, tile_b, n_sh).copy()
        enc._exp_e2l_rad_tiled_knl(dt.str, True, tile_b, sh_cap)(
            d_pos_t=d_pos_t,
            d_neg_t=d_neg_t,
            ev_id=pack["ev_id_rows"],
            od_id=pack["od_id_rows"],
            rad_e2l_ev=pack["rad_e2l_ev"],
            rad_e2l_od=pack["rad_e2l_od"],
            ev_sh_flat=pack["ev_sh_flat"],
            od_sh_flat=pack["od_sh_flat"],
            inv_box_ext=inv_b,
            loc_out=loc_t_acc,
        )
        assert (
            _rel_l2(
                loc_t_acc.reshape(n_main, n_sh),
                base_loc[:n_main].astype(np.float64) + loc_ref[:n_main],
            )
            < tol
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kappa_b", [0.0, 1.2])
@pytest.mark.parametrize("order", [0, 9, 16])
def test_azimuthal_m2e_and_e2l_tiled_and_ring_parity(
    dtype: Any, kappa_b: float, order: int
) -> None:
    """Box-tiled and ring-contiguous parity-packed azimuthal M2E/E2L match NumPy."""
    dt = np.dtype(dtype)
    tol = 1e-13 if dt == np.float64 else 1e-5
    rng = np.random.default_rng(300 + order + int(10 * kappa_b))

    q_tol = 1e-6 if order <= 10 else 1e-9
    rule, ops_h = _cached_quad_and_ops(q_tol, kappa_b, order)
    n_b = 19  # exercises 2 full tiles (16) + 3-box remainder tail
    tile_b = 8
    n_g = n_b // tile_b
    n_main = n_g * tile_b
    n_lam = ops_h.n_lam
    n_ch = ops_h.n_ch
    ch_re_idx = np.ascontiguousarray(ops_h.ch_re_idx, dtype=np.int32)
    ch_im_idx = np.ascontiguousarray(ops_h.ch_im_idx, dtype=np.int32)

    c_ring = np.ascontiguousarray(rng.normal(size=(n_b, n_lam, n_ch)), dtype=dt)
    c_ring_t = np.ascontiguousarray(
        np.transpose(c_ring[:n_main].reshape(n_g, tile_b, n_lam, n_ch), (0, 2, 3, 1))
    )

    for ax in range(3):
        n_exp = rule.mode_counts_by_axis[ax]
        starts = np.ascontiguousarray(rule.ring_starts_by_axis[ax], dtype=np.int32)
        rm_rows = Rows(np.arange(n_exp, dtype=np.int32), offsets=starts)
        rom = rule.ring_of_mode_by_axis[ax]

        az_m2e_re_pt = np.ascontiguousarray(ops_h.az_m2e_re_by_axis[ax], dtype=dt)
        az_m2e_im_pt = np.ascontiguousarray(ops_h.az_m2e_im_by_axis[ax], dtype=dt)
        az_m2e_re_p = np.ascontiguousarray(az_m2e_re_pt.T, dtype=dt)
        az_m2e_im_p = np.ascontiguousarray(az_m2e_im_pt.T, dtype=dt)

        # Reference M2E azimuthal
        w_re_ref = np.zeros((n_b, n_exp), dtype=np.float64)
        w_im_ref = np.zeros((n_b, n_exp), dtype=np.float64)
        for mu in range(n_exp):
            j = int(rom[mu])
            if ch_re_idx.size > 0:
                w_re_ref[:, mu] = (
                    c_ring[:, j, ch_re_idx].astype(np.float64)
                    @ ops_h.az_m2e_re_by_axis[ax][mu]
                )
            if ch_im_idx.size > 0:
                w_im_ref[:, mu] = (
                    c_ring[:, j, ch_im_idx].astype(np.float64)
                    @ ops_h.az_m2e_im_by_axis[ax][mu]
                )

        # Tiled + ring-remainder M2E azimuthal
        w_re_got = np.full((n_b, n_exp), np.nan, dtype=dt)
        w_im_got = np.full((n_b, n_exp), np.nan, dtype=dt)
        enc._exp_m2e_az_tiled_knl(dt.str, tile_b)(
            c_ring_t=c_ring_t,
            ring_mode_idx=rm_rows,
            ch_re_idx=ch_re_idx,
            ch_im_idx=ch_im_idx,
            az_re_t=az_m2e_re_pt,
            az_im_t=az_m2e_im_pt,
            w_re=w_re_got[:n_main].reshape(n_g, tile_b, n_exp),
            w_im=w_im_got[:n_main].reshape(n_g, tile_b, n_exp),
        )
        enc._exp_m2e_az_ring_knl(dt.str)(
            c_ring=c_ring[n_main:],
            ring_mode_idx=rm_rows,
            ch_re_idx=ch_re_idx,
            ch_im_idx=ch_im_idx,
            az_re=az_m2e_re_p,
            az_im=az_m2e_im_p,
            w_re=w_re_got[n_main:],
            w_im=w_im_got[n_main:],
        )
        assert _rel_l2(w_re_got, w_re_ref) < tol
        if ch_im_idx.size > 0:
            assert _rel_l2(w_im_got, w_im_ref) < tol
        else:
            assert np.all(w_im_got == 0.0)

        # Reference E2L azimuthal
        v_re = np.ascontiguousarray(rng.normal(size=(n_b, n_exp)), dtype=dt)
        v_im = np.ascontiguousarray(rng.normal(size=(n_b, n_exp)), dtype=dt)
        az_e2l = ops_h.az_e2l_by_axis[ax]
        az_e2l_re_pt = np.ascontiguousarray(az_e2l[:, ch_re_idx], dtype=dt)
        az_e2l_im_pt = np.ascontiguousarray(az_e2l[:, ch_im_idx], dtype=dt)
        az_e2l_re_p = np.ascontiguousarray(az_e2l_re_pt.T, dtype=dt)
        az_e2l_im_p = np.ascontiguousarray(az_e2l_im_pt.T, dtype=dt)

        d_ring_ref = np.zeros((n_b, n_lam, n_ch), dtype=np.float64)
        for j in range(n_lam):
            s0, s1 = int(starts[j]), int(starts[j + 1])
            if ch_re_idx.size > 0:
                d_ring_ref[:, j, ch_re_idx] = (
                    v_re[:, s0:s1].astype(np.float64) @ az_e2l[s0:s1, ch_re_idx]
                )
            if ch_im_idx.size > 0:
                d_ring_ref[:, j, ch_im_idx] = (
                    v_im[:, s0:s1].astype(np.float64) @ az_e2l[s0:s1, ch_im_idx]
                )

        # Tiled + ring-remainder E2L azimuthal
        d_ring_t = np.full((n_g, n_lam, n_ch, tile_b), np.nan, dtype=dt)
        enc._exp_e2l_az_tiled_knl(dt.str, tile_b)(
            v_re=v_re[:n_main].reshape(n_g, tile_b, n_exp),
            v_im=v_im[:n_main].reshape(n_g, tile_b, n_exp),
            ring_mode_idx=rm_rows,
            ch_re_idx=ch_re_idx,
            ch_im_idx=ch_im_idx,
            az_adj_re_t=az_e2l_re_pt,
            az_adj_im_t=az_e2l_im_pt,
            d_ring_t=d_ring_t,
        )
        d_ring_rem = np.full((n_b - n_main, n_lam, n_ch), np.nan, dtype=dt)
        enc._exp_e2l_az_ring_knl(dt.str)(
            v_re=v_re[n_main:],
            v_im=v_im[n_main:],
            ring_mode_idx=rm_rows,
            ch_re_idx=ch_re_idx,
            ch_im_idx=ch_im_idx,
            az_adj_re=az_e2l_re_p,
            az_adj_im=az_e2l_im_p,
            d_ring=d_ring_rem,
        )
        d_ring_got = np.concatenate(
            [
                np.transpose(d_ring_t, (0, 3, 1, 2)).reshape(n_main, n_lam, n_ch),
                d_ring_rem,
            ],
            axis=0,
        )
        assert _rel_l2(d_ring_got, d_ring_ref) < tol


# ---------------------------------------------------------------------------
# 3. End-to-End OpenCL vs Native-C Parity (Uniform & Adaptive, Laplace & Yukawa)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("kernel_kind", ["laplace", "yukawa"])
@pytest.mark.parametrize(
    "precision,tol,parity_bound",
    [
        ("fp64", 1e-9, 1e-14),
        ("fp32", 1e-5, 1e-6),
    ],
)
def test_exp_m2l_avx512_end_to_end_opencl_parity(
    _shared_fp64_cl_ctx: Any,
    adaptive: bool,
    kernel_kind: str,
    precision: str,
    tol: float,
    parity_bound: float,
) -> None:
    """Optimized AVX-512 Native-C ExpM2L matches OpenCL across trees & kernels."""
    import pyopencl.array as cla
    import sumpy.kernel as sk

    from volumential._runtime.device import to_host
    from volumential.fmm.exp_m2l import make_exp_m2l_solver

    q_order = 4
    nlevels = 2 if adaptive else 3
    queue, plan, pts, w_np = _cached_3d_mesh_plan(
        _shared_fp64_cl_ctx, q_order=q_order, nlevels=nlevels, adaptive=adaptive
    )
    r2 = (pts[:, 0] - 0.12) ** 2 + (pts[:, 1] + 0.08) ** 2 + (pts[:, 2] - 0.05) ** 2
    in_dt = np.float64 if precision == "fp64" else np.float32
    f_user = np.ascontiguousarray(
        np.exp(-8.0 * r2)
        * (1.0 + 0.3 * pts[:, 0] - 0.2 * pts[:, 1] + 0.15 * pts[:, 2]),
        dtype=in_dt,
    )
    fw_user = np.ascontiguousarray(f_user.astype(np.float64) * w_np, dtype=in_dt)

    if kernel_kind == "laplace":
        knl: Any = sk.LaplaceKernel(3)
        ekw: dict[str, Any] = {}
    else:
        knl = sk.YukawaKernel(3)
        ekw = {"lam": 1.25}

    s_ocl = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=q_order,
        kernel=knl,
        tol=tol,
        precision=precision,  # type: ignore[arg-type]
        use_merge_shift=True,
        kernel_extra_kwargs=ekw,
        pde_conforming=False,
        backend="opencl",
    )
    s_nc = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=q_order,
        kernel=knl,
        tol=tol,
        precision=precision,  # type: ignore[arg-type]
        use_merge_shift=True,
        kernel_extra_kwargs=ekw,
        pde_conforming=False,
        backend="loopty-c",
    )

    out_ocl = s_ocl.solve(fw_user, f_user, exclude_list1=True)
    out_nc = s_nc.solve(fw_user, f_user, exclude_list1=True)
    pot_ocl = np.asarray(
        to_host(queue, out_ocl) if isinstance(out_ocl, cla.Array) else out_ocl,
        dtype=np.float64,
    )
    pot_nc = np.asarray(
        to_host(queue, out_nc) if isinstance(out_nc, cla.Array) else out_nc,
        dtype=np.float64,
    )
    rel = _rel_l2(pot_nc, pot_ocl)
    assert rel < parity_bound, (
        f"adaptive={adaptive}, kernel={kernel_kind}, precision={precision}: "
        f"rel_l2={rel:.3e} >= {parity_bound:.1e}"
    )
    del s_ocl, s_nc, out_ocl, out_nc
    gc.collect()


# ---------------------------------------------------------------------------
# 4. O(p^3) 4-Diagonal Rotate-z-Shift-Rotate (RSR) M2M & L2L Verification
# ---------------------------------------------------------------------------


def test_exp_m2l_m2m_mode_resolution_and_validation() -> None:
    """Verify ``m2m_mode`` auto breakeven threshold and config validation."""
    assert em.AUTO_EXP_RSR_ORDER_THRESHOLD == 10
    assert em.resolve_exp_m2m_mode("auto", 6) == "dense_wh"
    assert em.resolve_exp_m2m_mode("auto", 9) == "dense_wh"
    assert em.resolve_exp_m2m_mode("auto", 10) == "rotate_shift_rotate"
    assert em.resolve_exp_m2m_mode("auto", 16) == "rotate_shift_rotate"
    assert em.resolve_exp_m2m_mode("dense_wh", 24) == "dense_wh"
    assert em.resolve_exp_m2m_mode("rotate_shift_rotate", 6) == (
        "rotate_shift_rotate"
    )
    with pytest.raises(ValueError, match="unknown m2m_mode"):
        em.resolve_exp_m2m_mode("bogus", 12)
    with pytest.raises(ValueError, match="unknown m2m_mode"):
        em.ExpM2LConfig(m2m_mode="bogus")


_RSR_DEFAULT_CASES = frozenset({
    (np.float64, 0.0, 10),
    (np.float64, 0.0, 18),
    (np.float64, 1.0, 10),
    (np.float64, 1.0, 18),
    (np.float32, 0.0, 10),
    (np.float32, 1.0, 10),
})


@pytest.mark.parametrize(
    ("dtype", "kappa_b_child", "order"),
    [
        (dt, kb, order)
        if (dt, kb, order) in _RSR_DEFAULT_CASES
        else pytest.param(dt, kb, order, marks=FULL)
        for dt in (np.float64, np.float32)
        for kb in (0.0, 1.0)
        for order in (6, 10, 14, 18, 24)
    ],
)
def test_exp_rsr_m2m_l2l_native_c_parity_and_adjoint(
    dtype: Any, kappa_b_child: float, order: int
) -> None:
    """4-diagonal O(p^3) RSR M2M & L2L match dense_wh, NumPy, and exact adjoint."""
    from volumential._runtime.native_c_backend import HostScratchPool

    dt = np.dtype(dtype)
    parity_tol = 1e-14 if dt == np.float64 else 1e-6
    rng = np.random.default_rng(700 + order + int(10 * kappa_b_child))
    n_sh = (order + 1) ** 2
    # 11 parents = 8 (lockstep AVX-512 tile_p=8) + 3 (tile_p=1 remainder)
    n_par = 11

    # Adaptive-like partial octant occupancy (some children missing)
    c_ids = np.zeros((n_par, 8), dtype=np.int32)
    c_val = np.zeros((n_par, 8), dtype=dt)
    ac_p_list: list[int] = []
    ac_o_list: list[int] = []
    ac_d_list: list[int] = []
    cid_next = 0
    for pi in range(n_par):
        for oc in range(8):
            if (pi + oc) % 5 == 0:
                continue
            c_ids[pi, oc] = cid_next
            c_val[pi, oc] = dt.type(1.0)
            ac_p_list.append(pi)
            ac_o_list.append(oc)
            ac_d_list.append(cid_next)
            cid_next += 1
    n_ch = cid_next
    p_loc = np.arange(n_par, dtype=np.int32)
    ac_p = np.asarray(ac_p_list, dtype=np.int32)
    ac_o = np.asarray(ac_o_list, dtype=np.int32)
    ac_d = np.asarray(ac_d_list, dtype=np.int32)

    rsr_ops, t_m2m = _cached_rsr_and_octant(order, kappa_b_child)
    assert rsr_ops.is_cyclic == (kappa_b_child == 0.0)
    if order >= 14:
        assert rsr_ops.table_bytes_f64 < t_m2m.nbytes

    wh_h = np.ascontiguousarray(em._walsh_hadamard_8(), dtype=dt)
    pars = em._sh_mode_parities(order)
    par_xor = np.ascontiguousarray(
        np.bitwise_xor(pars[:, None], pars[None, :]), dtype=np.int32
    )
    par_groups = [np.flatnonzero(pars == kp).astype(np.int32) for kp in range(8)]
    k_max = max(int(g.size) for g in par_groups)
    t_l2l_v = np.zeros((8, k_max, n_sh), dtype=dt)
    t_l2l_r = np.zeros((8, k_max, n_sh), dtype=np.int32)
    for mu in range(n_sh):
        pmu = int(pars[mu])
        for k in range(8):
            rows = par_groups[k ^ pmu]
            if rows.size:
                t_l2l_v[k, : rows.size, mu] = t_m2m[rows, mu].astype(dt)
                t_l2l_r[k, : rows.size, mu] = rows

    # Physical regular solid-harmonic multipoles and decaying parent locals
    mc_64 = np.empty((n_ch, n_sh), dtype=np.float64)
    for bi in range(n_ch):
        pts = rng.uniform(-0.45, 0.45, size=(6, 3))
        wts = rng.normal(size=6)
        mc_64[bi] = (
            em.eval_regular_solid_harmonics(
                order, pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=kappa_b_child
            ).T
            @ wts
        )
    mc = np.ascontiguousarray(mc_64, dtype=dt)

    # Decaying far-field local expansion from exterior points at |x| ~ 2.0
    lp_64 = np.empty((n_par, n_sh), dtype=np.float64)
    for pi in range(n_par):
        dirs = rng.normal(size=(6, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        ext = 2.0 * dirs
        wts = rng.normal(size=6)
        lp_64[pi] = (
            em.eval_singular_solid_harmonics(
                order,
                ext[:, 0],
                ext[:, 1],
                ext[:, 2],
                kappa_b=2.0 * kappa_b_child,
            ).T
            @ wts
        )
    lp = np.ascontiguousarray(lp_64, dtype=dt)

    class _HostHPlan:
        def __init__(self) -> None:
            self.n_parents = n_par
            self.n_active_children = n_ch
            self.child_ids_dev = c_ids
            self.child_valid_dev = c_val
            self.parent_local_ids_dev = p_loc
            self.active_child_parent_dev = ac_p
            self.active_child_oct_dev = ac_o
            self.active_child_dst_dev = ac_d
            self.t_m2m_dev = np.ascontiguousarray(t_m2m.T, dtype=dt)
            self.t_l2l_val_dev = t_l2l_v
            self.t_l2l_row_dev = t_l2l_r
            self.use_rsr_m2m = True
            self.rsr_ops = rsr_ops

    hplan = _HostHPlan()
    pool = HostScratchPool()

    mp_wh = np.zeros((n_par, n_sh), dtype=dt)
    enc.run_exp_m2m_native_c(None, hplan, wh_h, par_xor, mc, mp_wh, pool)
    mp_rsr = np.zeros((n_par, n_sh), dtype=dt)
    enc.run_exp_rsr_m2m_native_c(None, hplan, mc, mp_rsr, pool)
    mp_np = np.zeros((n_par, n_sh), dtype=dt)
    em.apply_exp_rsr_m2m_numpy(rsr_ops, mc, c_ids, c_val, p_loc, mp_np)

    lc_wh = np.zeros((n_ch, n_sh), dtype=dt)
    enc.run_exp_l2l_native_c(None, hplan, wh_h, lp, lc_wh, pool)
    lc_rsr = np.zeros((n_ch, n_sh), dtype=dt)
    enc.run_exp_rsr_l2l_native_c(None, hplan, lp, lc_rsr, pool)
    lc_np = np.zeros((n_ch, n_sh), dtype=dt)
    em.apply_exp_rsr_l2l_numpy(rsr_ops, lp, p_loc, ac_p, ac_o, ac_d, lc_np)

    assert _rel_l2(mp_rsr, mp_wh) < parity_tol
    assert _rel_l2(mp_rsr, mp_np) < parity_tol
    assert _rel_l2(lc_rsr, lc_wh) < parity_tol
    assert _rel_l2(lc_rsr, lc_np) < parity_tol

    lhs = float(np.sum(mp_rsr.astype(np.float64) * lp.astype(np.float64)))
    rhs = float(np.sum(mc.astype(np.float64) * lc_rsr.astype(np.float64)))
    adj_denom = max(
        float(np.linalg.norm(mp_rsr.astype(np.float64)))
        * float(np.linalg.norm(lp.astype(np.float64))),
        1e-30,
    )
    assert abs(lhs - rhs) / adj_denom < parity_tol


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_exp_rsr_gpu_shared_mem_schedules_zero_refuted_and_perf_budget(
    dtype: Any,
) -> None:
    """GPU OpenCL/CUDA workgroup shared-memory cyclic RSR schedules pass ISL
    (0 REFUTED) and ``assert_perf_budget`` (0 strided R/W, <= 48 KiB local, 0 warns).
    """
    from lanky import Status
    from loopty.perf.tools import assert_perf_budget

    dt = np.dtype(dtype)
    scheds = enc.all_exp_rsr_gpu_schedules(dt)
    assert len(scheds) == 4
    hints = {
        "n_par_e": 512,
        "n_par_box_e": 512,
        "n_ch_box_e": 4096,
        "n_act_ch_e": 4096,
        "n_sh_e": 361,
        "n_deg_e": 19,
        "n_ch_e": 37,
    }
    for idx, sched in enumerate(scheds):
        refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
        assert not refuted, f"GPU RSR schedule #{idx} ({dt}) REFUTED: {refuted}"
        rep = assert_perf_budget(
            sched,
            device="generic_gpu",
            shape_hints=hints,
            max_local_bytes=48 * 1024,
            max_strided_reads=0,
            max_strided_writes=0,
            allow_warnings=False,
        )
        assert not rep.warnings, f"GPU RSR schedule #{idx} warnings: {rep.warnings}"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("order", [10, pytest.param(14, marks=FULL), 18])
def test_exp_rsr_cyclic_opencl_shared_mem_parity(
    _shared_fp64_cl_ctx: Any, dtype: Any, order: int
) -> None:
    """Workgroup shared-memory OpenCL cyclic M2M & L2L match dense_wh & adjoint."""
    import pyopencl as cl
    import pyopencl.array as cla

    from volumential._runtime.device import to_host
    from volumential._runtime.native_c_backend import HostScratchPool

    queue = cl.CommandQueue(_shared_fp64_cl_ctx)
    dt = np.dtype(dtype)
    n_sh = (order + 1) ** 2
    caps = enc._select_gpu_cyclic_deg_cap(order, dt)
    if caps is None or (
        enc._select_gpu_cyclic_wg_dims(
            queue, order + 1, 2 * order + 1, n_sh, caps[0], caps[1], dt
        )
        is None
    ):
        pytest.skip(
            f"OpenCL device lacks local-mem/WG capacity for order={order}, {dt}"
        )
    parity_tol = 1e-14 if dt == np.float64 else 1e-6
    rng = np.random.default_rng(900 + order)
    n_par = 5

    c_ids = np.zeros((n_par, 8), dtype=np.int32)
    c_val = np.zeros((n_par, 8), dtype=dt)
    ac_p_list: list[int] = []
    ac_o_list: list[int] = []
    ac_d_list: list[int] = []
    cid_next = 0
    for pi in range(n_par):
        for oc in range(8):
            if (pi + oc) % 7 == 0:
                continue
            c_ids[pi, oc] = cid_next
            c_val[pi, oc] = dt.type(1.0)
            ac_p_list.append(pi)
            ac_o_list.append(oc)
            ac_d_list.append(cid_next)
            cid_next += 1
    n_ch = cid_next
    p_loc = np.arange(n_par, dtype=np.int32)
    ac_p = np.asarray(ac_p_list, dtype=np.int32)
    ac_o = np.asarray(ac_o_list, dtype=np.int32)
    ac_d = np.asarray(ac_d_list, dtype=np.int32)

    rsr_ops, t_m2m = _cached_rsr_and_octant(order, 0.0)
    wh_h = np.ascontiguousarray(em._walsh_hadamard_8(), dtype=dt)
    pars = em._sh_mode_parities(order)
    par_xor = np.ascontiguousarray(
        np.bitwise_xor(pars[:, None], pars[None, :]), dtype=np.int32
    )
    par_groups = [np.flatnonzero(pars == kp).astype(np.int32) for kp in range(8)]
    k_max = max(int(g.size) for g in par_groups)
    t_l2l_v = np.zeros((8, k_max, n_sh), dtype=dt)
    t_l2l_r = np.zeros((8, k_max, n_sh), dtype=np.int32)
    for mu in range(n_sh):
        pmu = int(pars[mu])
        for k in range(8):
            rows = par_groups[k ^ pmu]
            if rows.size:
                t_l2l_v[k, : rows.size, mu] = t_m2m[rows, mu].astype(dt)
                t_l2l_r[k, : rows.size, mu] = rows

    mc = np.ascontiguousarray(rng.normal(size=(n_ch, n_sh)) * 0.2, dtype=dt)
    lp = np.ascontiguousarray(rng.normal(size=(n_par, n_sh)) * 0.2, dtype=dt)

    class _DevHPlan:
        def __init__(self) -> None:
            self.n_parents = n_par
            self.n_active_children = n_ch
            self.child_ids_dev = cla.to_device(queue, c_ids)
            self.child_valid_dev = cla.to_device(queue, c_val)
            self.parent_local_ids_dev = cla.to_device(queue, p_loc)
            self.active_child_parent_dev = cla.to_device(queue, ac_p)
            self.active_child_oct_dev = cla.to_device(queue, ac_o)
            self.active_child_dst_dev = cla.to_device(queue, ac_d)
            self.t_m2m_dev = np.ascontiguousarray(t_m2m.T, dtype=dt)
            self.t_l2l_val_dev = t_l2l_v
            self.t_l2l_row_dev = t_l2l_r
            self.use_rsr_m2m = True
            self.rsr_ops = rsr_ops

    import pyopencl.tools as cl_tools

    mem_pool = cl_tools.MemoryPool(cl_tools.ImmediateAllocator(queue))
    hplan = _DevHPlan()
    mc_dev = cla.to_device(queue, mc)
    mp_dev = cla.zeros(queue, (n_par, n_sh), dtype=dt)
    e_m = enc.run_exp_rsr_cyclic_m2m_opencl(
        queue, hplan, mc_dev, mp_dev, allocator=mem_pool
    )
    assert e_m is not None
    e_m.wait()
    mp_cl = np.asarray(to_host(queue, mp_dev), dtype=dt)

    lp_dev = cla.to_device(queue, lp)
    lc_dev = cla.zeros(queue, (n_ch, n_sh), dtype=dt)
    e_l = enc.run_exp_rsr_cyclic_l2l_opencl(
        queue, hplan, lp_dev, lc_dev, allocator=mem_pool
    )
    assert e_l is not None
    e_l.wait()
    mem_pool.free_held()
    e_l.wait()
    lc_cl = np.asarray(to_host(queue, lc_dev), dtype=dt)

    pool = HostScratchPool()
    mp_wh = np.zeros((n_par, n_sh), dtype=dt)
    enc.run_exp_m2m_native_c(queue, hplan, wh_h, par_xor, mc, mp_wh, pool)
    lc_wh = np.zeros((n_ch, n_sh), dtype=dt)
    enc.run_exp_l2l_native_c(queue, hplan, wh_h, lp, lc_wh, pool)

    assert _rel_l2(mp_cl, mp_wh) < parity_tol
    assert _rel_l2(lc_cl, lc_wh) < parity_tol
    lhs = float(np.sum(mp_cl.astype(np.float64) * lp.astype(np.float64)))
    rhs = float(np.sum(mc.astype(np.float64) * lc_cl.astype(np.float64)))
    denom = max(
        float(np.linalg.norm(mp_cl.astype(np.float64)))
        * float(np.linalg.norm(lp.astype(np.float64))),
        1e-30,
    )
    assert abs(lhs - rhs) / denom < parity_tol


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("kernel_kind", ["laplace", "yukawa"])
@pytest.mark.parametrize(
    "precision,order,tol,parity_bound",
    [
        ("fp64", 10, 1e-6, 1e-14),
        ("fp64", 18, 1e-9, 1e-14),
        ("fp32", 10, 1e-5, 1e-6),
    ],
)
def test_exp_m2l_rsr_vs_dense_wh_end_to_end_parity(
    _shared_fp64_cl_ctx: Any,
    adaptive: bool,
    kernel_kind: str,
    precision: str,
    order: int,
    tol: float,
    parity_bound: float,
) -> None:
    """End-to-end 3D ExpM2L RSR matches dense_wh on uniform & adaptive trees."""
    import pyopencl.array as cla
    import sumpy.kernel as sk

    from volumential._runtime.device import to_host
    from volumential.fmm.exp_m2l import make_exp_m2l_solver

    q_order = 3
    # MeshGen3D(..., nlevels=4) creates levels 0..3 so uniform M2M
    # (range(nlevels-2, 1, -1)) and L2L (range(2, nlevels-1)) execute;
    # adaptive=True starts at nlevels=3 and refines 25% of cells to level 3.
    nlevels = 3 if adaptive else 4
    queue, plan, pts, w_np = _cached_3d_mesh_plan(
        _shared_fp64_cl_ctx, q_order=q_order, nlevels=nlevels, adaptive=adaptive
    )
    r2 = (pts[:, 0] - 0.12) ** 2 + (pts[:, 1] + 0.08) ** 2 + (pts[:, 2] - 0.05) ** 2
    in_dt = np.float64 if precision == "fp64" else np.float32
    f_user = np.ascontiguousarray(
        np.exp(-8.0 * r2)
        * (1.0 + 0.3 * pts[:, 0] - 0.2 * pts[:, 1] + 0.15 * pts[:, 2]),
        dtype=in_dt,
    )
    fw_user = np.ascontiguousarray(f_user.astype(np.float64) * w_np, dtype=in_dt)

    if kernel_kind == "laplace":
        knl: Any = sk.LaplaceKernel(3)
        ekw: dict[str, Any] = {}
    else:
        knl = sk.YukawaKernel(3)
        ekw = {"lam": 1.25}

    s_wh = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=q_order,
        kernel=knl,
        tol=tol,
        order=order,
        precision=precision,  # type: ignore[arg-type]
        use_merge_shift=True,
        kernel_extra_kwargs=ekw,
        pde_conforming=False,
        backend="loopty-c",
        m2m_mode="dense_wh",
    )
    s_rsr = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=q_order,
        kernel=knl,
        tol=tol,
        order=order,
        precision=precision,  # type: ignore[arg-type]
        use_merge_shift=True,
        kernel_extra_kwargs=ekw,
        pde_conforming=False,
        backend="loopty-c",
        m2m_mode="rotate_shift_rotate",
    )
    assert s_wh.m2m_mode == "dense_wh"
    assert s_rsr.m2m_mode == "rotate_shift_rotate"
    assert s_rsr.nlevels >= 4, (
        f"Expected >= 4 levels so M2M/L2L hierarchy runs, got {s_rsr.nlevels}"
    )

    tdata_rsr: dict[str, Any] = {}
    out_wh = s_wh.solve(fw_user, f_user, exclude_list1=True)
    out_rsr = s_rsr.solve(fw_user, f_user, exclude_list1=True, timing_data=tdata_rsr)
    assert "coarsen_multipoles" in tdata_rsr and "refine_locals" in tdata_rsr
    active_rsr_levels = [
        lvl
        for lvl, hp in s_rsr._hier_plans.items()
        if hp.use_rsr_m2m and hp.n_parents > 0 and hp.n_active_children > 0
    ]
    assert len(active_rsr_levels) >= 1, (
        "Expected at least one active RSR hierarchy level to execute during solve"
    )
    pot_wh = np.asarray(
        to_host(queue, out_wh) if isinstance(out_wh, cla.Array) else out_wh,
        dtype=np.float64,
    )
    pot_rsr = np.asarray(
        to_host(queue, out_rsr) if isinstance(out_rsr, cla.Array) else out_rsr,
        dtype=np.float64,
    )
    rel = _rel_l2(pot_rsr, pot_wh)
    assert rel < parity_bound, (
        f"RSR vs dense_wh adaptive={adaptive}, kernel={kernel_kind}, "
        f"p={order}, prec={precision}: rel_l2={rel:.3e} >= {parity_bound:.1e}"
    )
    del s_wh, s_rsr, out_wh, out_rsr
    gc.collect()


def test_exp_e2l_radial_zero_input_extreme_extent_no_nan() -> None:
    """Applying ``inv_box_ext`` after radial contraction avoids FP32 Inf*0=NaN."""
    n_boxes, n_lam, n_ch, n_sh = 2, 3, 2, 4
    d_pos = np.zeros((n_boxes, n_lam, n_ch), dtype=np.float32)
    d_neg = np.zeros((n_boxes, n_lam, n_ch), dtype=np.float32)
    rad_adj = np.full((n_lam, n_sh), np.float32(2.0e4), dtype=np.float32)
    sh_to_ch = np.array([0, 0, 1, 1], dtype=np.int32)
    sh_z_par = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
    inv_box_ext = np.float32(8.0e34)  # inv_box_ext * 2e4 overflows FP32 (> 3.4e38)
    loc_out = np.ones((n_boxes, n_sh), dtype=np.float32)
    knl = enc._exp_e2l_rad_knl(np.dtype(np.float32).str, False)
    knl(
        d_pos=d_pos,
        d_neg=d_neg,
        rad_adj=rad_adj,
        sh_to_ch=sh_to_ch,
        sh_z_par=sh_z_par,
        inv_box_ext=inv_box_ext,
        loc_out=loc_out,
    )
    assert np.all(np.isfinite(loc_out))
    np.testing.assert_array_equal(loc_out, np.zeros_like(loc_out))


def test_exp_yukawa_z_shift_large_gamma_no_cancellation() -> None:
    """High-order large-gamma Yukawa Z_m[0, 0] matches exact analytic i_m ratio."""
    import math

    gamma_c = 40.0
    p = 26
    z_m = em._compute_exp_z_shift_block(p, p, gamma_c)
    a = np.array([2.0 * gamma_c * (math.sqrt(3.0) / 4.0)], dtype=np.float64)
    ref = (2.0**-p) * float(em._scaled_spherical_in_ratio(p, a)[0])
    rel = abs(float(z_m[0, 0]) - ref) / abs(ref)
    assert rel < 1e-12, f"p=m=26, gamma_c=40 Z_m[0,0] rel_err={rel:.3e}"


def test_gpu_cyclic_wg_dims_guard_respects_device_limits() -> None:
    """GPU cyclic work-group selector adapts to 256-item or low-local-mem devices."""

    class _FakeDev:
        def __init__(
            self, max_wg: int, max_local: int, max_wi: tuple[int, int, int]
        ) -> None:
            self.max_work_group_size = max_wg
            self.local_mem_size = max_local
            self.max_work_item_sizes = max_wi

    class _FakeQueue:
        def __init__(self, dev: _FakeDev) -> None:
            self.device = dev

    dt = np.dtype(np.float64)
    q256 = _FakeQueue(_FakeDev(256, 48 * 1024, (256, 256, 64)))
    dims = enc._select_gpu_cyclic_wg_dims(q256, 19, 37, 361, 19, 37, dt)
    assert dims is not None
    wg_ch, wg_deg, wg_ep = dims
    assert wg_ch * wg_deg <= 256
    assert wg_ep <= 256

    q_small_mem = _FakeQueue(_FakeDev(1024, 16 * 1024, (1024, 1024, 64)))
    assert (
        enc._select_gpu_cyclic_wg_dims(q_small_mem, 19, 37, 361, 19, 37, dt) is None
    )


def test_resolve_exp_m2m_mode_gpu_smem_occupancy_crossover() -> None:
    """OpenCL GPU ``m2m_mode='auto'`` gates cyclic RSR on half of local_mem_size."""
    import pyopencl as cl

    class _FakeGPU:
        def __init__(self, local_mem_size: int) -> None:
            self.type = int(cl.device_type.GPU)
            self.local_mem_size = local_mem_size

    gpu_48k = _FakeGPU(48 * 1024)
    gpu_96k = _FakeGPU(96 * 1024)

    # 48 KiB GPU: p=18 fp64 needs 44,992 B (> 24 KiB) -> dense_wh under auto,
    # while p=18 fp32 (22,496 B <= 24 KiB) and p=10 fp64 (14,784 B <= 24 KiB)
    # select rotate_shift_rotate.
    assert (
        em.resolve_exp_m2m_mode(
            "auto", 18, backend="opencl", device=gpu_48k, dtype=np.float64
        )
        == "dense_wh"
    )
    assert (
        em.resolve_exp_m2m_mode(
            "auto", 18, backend="opencl", device=gpu_48k, dtype=np.float32
        )
        == "rotate_shift_rotate"
    )
    assert (
        em.resolve_exp_m2m_mode(
            "auto", 10, backend="opencl", device=gpu_48k, dtype=np.float64
        )
        == "rotate_shift_rotate"
    )
    # 96 KiB GPU: p=18 fp64 (44,992 B <= 48 KiB) selects rotate_shift_rotate.
    assert (
        em.resolve_exp_m2m_mode(
            "auto", 18, backend="opencl", device=gpu_96k, dtype=np.float64
        )
        == "rotate_shift_rotate"
    )
    # Yukawa on OpenCL GPU falls back to dense_wh under auto; explicit override wins.
    assert (
        em.resolve_exp_m2m_mode(
            "auto",
            18,
            backend="opencl",
            device=gpu_96k,
            dtype=np.float64,
            kappa=1.0,
        )
        == "dense_wh"
    )
    assert (
        em.resolve_exp_m2m_mode(
            "rotate_shift_rotate",
            18,
            backend="opencl",
            device=gpu_48k,
            dtype=np.float64,
        )
        == "rotate_shift_rotate"
    )
    # CPU loopty-c keeps p* = 10 regardless of device.
    assert (
        em.resolve_exp_m2m_mode(
            "auto", 18, backend="loopty-c", device=gpu_48k, dtype=np.float64
        )
        == "rotate_shift_rotate"
    )
