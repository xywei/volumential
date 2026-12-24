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

import math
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


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_exp_m2l_avx512_schedules_zero_refuted(dtype: Any) -> None:
    """Every ExpM2L Native-C schedule and scratch bucket has 0 REFUTED ISL facts."""
    dt = np.dtype(dtype)
    scheds = enc.all_exp_native_c_schedules(dt)
    assert len(scheds) >= 29
    for sched in scheds:
        _assert_zero_refuted(sched)
    for cap in enc._TILED_SH_HALF_BUCKETS:
        _assert_zero_refuted(enc._build_exp_m2e_radial_tiled_sched(dt, 8, cap))
        _assert_zero_refuted(
            enc._build_exp_e2l_radial_tiled_sched(dt, False, 8, cap)
        )
        _assert_zero_refuted(enc._build_exp_e2l_radial_tiled_sched(dt, True, 8, cap))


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

    w_z2y, w_z2x, w_y2z, w_x2z = em.build_wigner_axis_rotations(order)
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
    rule = em.build_exp_m2l_quadrature(q_tol, kappa_b=kappa_b)
    ops_h = em.build_m2e_e2l_operators(order, rule)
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
    rule = em.build_exp_m2l_quadrature(q_tol, kappa_b=kappa_b)
    ops_h = em.build_m2e_e2l_operators(order, rule)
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
    adaptive: bool,
    kernel_kind: str,
    precision: str,
    tol: float,
    parity_bound: float,
) -> None:
    """Optimized AVX-512 Native-C ExpM2L matches OpenCL across trees & kernels."""
    import pyopencl as cl
    import pyopencl.array as cla
    import sumpy.kernel as sk
    from sumpy.array_context import PyOpenCLArrayContext

    from volumential._runtime.device import to_host
    from volumential.fmm.exp_m2l import make_exp_m2l_solver
    from volumential.fmm.native_driver import build_native_fmm_plan
    from volumential.mesh.meshgen import MeshGen3D
    from volumential.mesh.tree import build_particle_tree_from_box_tree

    try:
        from _opencl_test_utils import create_fp64_context_or_skip
    except ImportError:
        from test._opencl_test_utils import create_fp64_context_or_skip

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    actx = PyOpenCLArrayContext(queue)

    q_order = 4
    nlevels = 2 if adaptive else 3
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
