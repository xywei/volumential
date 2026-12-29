# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Pure ``Real``-polymorphic Loopty kernels and checked schedules for Wave-11 Taylor
M2L.

Every ``@kernel`` in this module is:

- I/O-only in its parameter list (body-local ``scratch(...)`` only),
- ``Real``-polymorphic over floating dtypes (supporting FP64, FP32, and
  per-box rescaled IEEE-754 FP16-mixed E2E storage with FP32 accumulation),
- formally verified with ``IslOracle()`` (``0 REFUTED``) and ``lanky check``,
- compliant with both ``loopty==0.14.x`` and ``loopty==0.15.x`` (``0 [idiom]``
  warnings, ``0`` strided reads/writes, ``0 WARP_TAIL_WASTE`` under
  ``assert_perf_budget``).
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import bit_and, exp2, rshift, where

from volumential._runtime.device import collect_events, inner_opencl_context
from volumential._runtime.schedule import (
    parallel_2d,
    select_2d_schedule,
    specialize_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl


# Symbolic dimensions and polymorphic floating dtypes
(
    n_pts,
    n_boxes,
    n_src_boxes,
    n_tgt_boxes,
    n_out_boxes,
    n_parents,
    n_children,
    n_orth,
    n_slabs,
    n_merge_k,
    n_q,
    n_modes,
    n_f_slots,
    k_sparse,
    k_par_l2l,
    n_lam,
    n_m,
    n_ch_p,
    n_jm,
    n_p_even,
    n_p_odd,
    n_rad,
    n_rmax,
    n_exp,
    n_cids,
    n_quad,
    n_rank,
    n_cases,
    n_in_dim,
    n_out_dim,
    n_sec_ev,
    n_sec_od,
    n_ch_pm,
) = dims(
    "n_pts n_boxes n_src_boxes n_tgt_boxes n_out_boxes n_parents n_children "
    "n_orth n_slabs n_merge_k n_q n_modes n_f_slots k_sparse k_par_l2l n_lam "
    "n_m n_ch_p n_jm n_p_even n_p_odd n_rad n_rmax n_exp n_cids n_quad "
    "n_rank n_cases n_in_dim n_out_dim n_sec_ev n_sec_od n_ch_pm"
)

pairs = Ragged("pairs")

T_val = DType("T_val", default=Real, kind="floating")
T_mat = DType("T_mat", default=Real, kind="floating")
T_out = DType("T_out", default=Real, kind="floating")


def _unpack_fp16_expr(bits: Any, scale: Any) -> Any:
    """Pure Loopty tracing helper unpacking IEEE-754 binary16 ``uint16`` with
    scale."""
    sign = rshift(bits, np.uint16(15))
    exp_u = let(bit_and(rshift(bits, np.uint16(10)), np.uint16(31)))
    mant_u = bit_and(bits, np.uint16(1023))
    mag = where(
        exp_u > np.uint16(0),
        (np.float32(1.0) + mant_u * np.float32(1.0 / 1024.0))
        * exp2(exp_u - np.float32(15.0)),
        mant_u * np.float32(1.0 / 16777216.0),
    )
    signed_s = where(sign != np.uint16(0), np.float32(0.0) - scale, scale)
    return mag * signed_s


# ---------------------------------------------------------------------------
# 1. Leaf P2M / L2P and 8x Walsh-Hadamard Octant Butterfly M2M / L2L
# ---------------------------------------------------------------------------


@kernel
def taylor_p2m_volume_kernel(
    src_weights: Arr[Fin[n_pts], T_val],
    box_gidx: Arr[Fin[n_boxes], Fin[n_q], Fin[n_pts]],
    p2m_mat: Arr[Fin[n_q], Fin[n_modes], T_mat],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    mpole: Arr[Fin[n_out_boxes], Fin[n_modes], T_out],
):
    """Form PDE-compressed Cartesian Taylor multipoles from leaf ``q^3`` weights."""
    for b in box_gidx.dom:
        for m in p2m_mat.dom[0]:
            mpole[dst_idx[b], m] = reduce_sum(
                p2m_mat[q, m] * src_weights[box_gidx[b, q]] for q in p2m_mat.dom
            )


@kernel
def taylor_octant_wh_forward_kernel(
    mpole_child: Arr[Fin[n_src_boxes], Fin[n_modes], T_val],
    child_ids: Arr[Fin[n_parents], Fin[n_orth], Fin[n_src_boxes]],
    child_valid: Arr[Fin[n_parents], Fin[n_orth], T_mat],
    wh_signs: Arr[Fin[n_orth], Fin[n_orth], T_mat],
    wh_buf: Arr[Fin[n_parents], Fin[n_orth], Fin[n_modes], T_out],
):
    """Apply :math:`2^d`-point :math:`B_d` Walsh--Hadamard butterfly across
    child Taylor multipoles."""
    for p in wh_buf.dom:
        for k in wh_buf.dom[p]:
            for mu in wh_buf.dom[p, k]:
                wh_buf[p, k, mu] = reduce_sum(
                    (wh_signs[k, c] * child_valid[p, c])
                    * mpole_child[child_ids[p, c], mu]
                    for c in child_ids.dom[p]
                )


@kernel
def taylor_m2m_apply_wh_kernel(
    wh_buf: Arr[Fin[n_parents], Fin[n_orth], Fin[n_in_dim], T_val],
    t_m2m: Arr[Fin[n_in_dim], Fin[n_out_dim], T_mat],
    par_xor: Arr[Fin[n_in_dim], Fin[n_out_dim], Fin[n_orth]],
    dst_parent: Arr[Fin[n_parents], Distinct[Fin[n_out_boxes]]],
    mpole_parent: Arr[Fin[n_out_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply canonical ``(+,...,+)`` orthant M2M matrix to Walsh--Hadamard
    modes (supports both square and rectangular per-level adaptive orders)."""
    for p in wh_buf.dom:
        for nu in t_m2m.dom[0]:
            val = reduce_sum(
                t_m2m[mu, nu] * wh_buf[p, par_xor[mu, nu], mu] for mu in t_m2m.dom
            )
            if accumulate:
                mpole_parent[dst_parent[p], nu] += val
            else:
                mpole_parent[dst_parent[p], nu] = val


@kernel
def taylor_l2l_apply_wh_kernel(
    loc_parent: Arr[Fin[n_src_boxes], Fin[n_in_dim], T_val],
    src_parent: Arr[Fin[n_parents], Fin[n_src_boxes]],
    t_l2l_val: Arr[Fin[n_orth], Fin[k_par_l2l], Fin[n_out_dim], T_mat],
    t_l2l_row: Arr[Fin[n_orth], Fin[k_par_l2l], Fin[n_out_dim], Fin[n_in_dim]],
    wh_loc: Arr[Fin[n_parents], Fin[n_orth], Fin[n_out_dim], T_out],
):
    """Project parent local expansions into :math:`2^d` packed orthant
    Walsh--Hadamard sectors (supports rectangular per-level adaptive orders).
    """
    for p in wh_loc.dom:
        for k in wh_loc.dom[p]:
            for mu in wh_loc.dom[p, k]:
                wh_loc[p, k, mu] = reduce_sum(
                    t_l2l_val[k, r, mu]
                    * loc_parent[src_parent[p], t_l2l_row[k, r, mu]]
                    for r in t_l2l_val.dom[k]
                )


@kernel
def taylor_octant_wh_backward_kernel(
    wh_loc: Arr[Fin[n_parents], Fin[n_orth], Fin[n_modes], T_val],
    wh_signs: Arr[Fin[n_orth], Fin[n_orth], T_mat],
    child_parent_idx: Arr[Fin[n_children], Fin[n_parents]],
    child_oct: Arr[Fin[n_children], Fin[n_orth]],
    child_dst: Arr[Fin[n_children], Distinct[Fin[n_out_boxes]]],
    loc_child: Arr[Fin[n_out_boxes], Fin[n_modes], T_out],
):
    """Reconstruct child Taylor local expansions via inverse :math:`2^d`-point
    Walsh--Hadamard."""
    for i in child_dst.dom:
        for mu in loc_child.dom[0]:
            p = child_parent_idx[i]
            c = child_oct[i]
            loc_child[child_dst[i], mu] += reduce_sum(
                wh_signs[k, c] * wh_loc[p, k, mu] for k in wh_signs.dom
            )


@kernel
def taylor_l2p_volume_kernel(
    loc: Arr[Fin[n_src_boxes], Fin[n_modes], T_val],
    src_idx: Arr[Fin[n_boxes], Fin[n_src_boxes]],
    l2p_mat: Arr[Fin[n_modes], Fin[n_q], T_mat],
    box_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pot: Arr[Fin[n_pts], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Evaluate PDE-compressed Cartesian Taylor local expansions at leaf ``q^3``
    nodes.
    """
    for b in src_idx.dom:
        for q in l2p_mat.dom[0]:
            val = reduce_sum(l2p_mat[m, q] * loc[src_idx[b], m] for m in l2p_mat.dom)
            if accumulate:
                pot[box_gidx[b, q]] += val
            else:
                pot[box_gidx[b, q]] = val


# ---------------------------------------------------------------------------
# 2. Sparse Block Apply (Cartesian Axis Swaps & Monomial <-> Fourier Blocks)
# ---------------------------------------------------------------------------


@kernel
def taylor_sparse_apply_kernel(
    inp: Arr[Fin[n_boxes], Fin[n_in_dim], T_val],
    w_val: Arr[Fin[k_sparse], Fin[n_out_dim], T_mat],
    w_col: Arr[Fin[k_sparse], Fin[n_out_dim], Fin[n_in_dim]],
    scale: T_mat,
    out: Arr[Fin[n_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply a packed sparse block matrix (Cartesian axis swaps, C2F, or F2C)."""
    for b in out.dom:
        for r in out.dom[b]:
            val = scale * reduce_sum(
                w_val[k, r] * inp[b, w_col[k, r]] for k in w_val.dom
            )
            if accumulate:
                out[b, r] += val
            else:
                out[b, r] = val


# ---------------------------------------------------------------------------
# 3. Flagship Register-Resident ``monomial_exp`` Kernels (T2E / E2E / E2T)
# ---------------------------------------------------------------------------


@kernel
def taylor_t2e_bessel_radial_kernel(
    mp_frame: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    w_ev: Arr[Fin[n_sec_ev], Fin[n_lam], Fin[n_ch_p], T_mat],
    idx_ev: Arr[Fin[n_sec_ev], Fin[n_ch_p], Fin[n_modes]],
    w_od: Arr[Fin[n_sec_od], Fin[n_lam], Fin[n_ch_p], T_mat],
    idx_od: Arr[Fin[n_sec_od], Fin[n_ch_p], Fin[n_modes]],
    c_pos: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
    c_neg: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
):
    """Evaluate paired ``+d`` and ``-d`` Spherical Bessel radial T2E rings.

    Maps parity-blocked (or :math:`L_z`-decoupled) orthonormal Legendre
    multipoles directly into directional Fourier ring buffers ``c_pos`` and
    ``c_neg`` with unit-stride ``c`` accesses and zero monomials.
    """
    for b in c_pos.dom:
        for j in c_pos.dom[b]:
            for c in c_pos.dom[b, j]:
                ev = reduce_sum(
                    w_ev[k, j, c] * mp_frame[b, idx_ev[k, c]] for k in w_ev.dom
                )
                od = reduce_sum(
                    w_od[k, j, c] * mp_frame[b, idx_od[k, c]] for k in w_od.dom
                )
                c_pos[b, j, c] = ev + od
                c_neg[b, j, c] = ev - od


@kernel
def taylor_e2t_bessel_radial_kernel(
    d_pos: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    d_neg: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    w_e2t: Arr[Fin[n_ch_pm], Fin[n_lam], Fin[n_modes], T_mat],
    ch_cs: Arr[Fin[n_ch_pm], Fin[n_modes], Fin[2]],
    ch_m: Arr[Fin[n_ch_pm], Fin[n_modes], Fin[n_m]],
    pz_sgn: Arr[Fin[n_modes], T_mat],
    scale: T_mat,
    loc_out: Arr[Fin[n_boxes], Fin[n_modes], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Contract paired ``+d`` and ``-d`` azimuthal rings into Legendre local
    modes via Spherical Bessel radial adjoint.

    When :math:`L_z` decoupling is active (or in 1D/2D), ``n_ch_pm == 1`` and
    the contraction executes in :math:`O(n_\\lambda p^2)` FLOPs per box.
    """
    for b in loc_out.dom:
        for mu in loc_out.dom[b]:
            sgn = pz_sgn[mu]
            val = scale * reduce_sum(
                w_e2t[k, j, mu]
                * (
                    sgn * d_pos[b, ch_cs[k, mu], j, ch_m[k, mu]]
                    + d_neg[b, ch_cs[k, mu], j, ch_m[k, mu]]
                )
                for k in w_e2t.dom
                for j in d_pos.dom[b, 0]
            )
            if accumulate:
                loc_out[b, mu] += val
            else:
                loc_out[b, mu] = val


@kernel
def taylor_t2e_radial_horner_kernel(
    f_buf: Arr[Fin[n_boxes], Fin[2], Fin[n_rad], Fin[n_ch_p], T_val],
    lam_pows: Arr[Fin[5], Fin[n_lam], T_mat],
    s_rho: Arr[Fin[n_lam], T_mat],
    ch_bits_lsb: Arr[Fin[5], Fin[n_ch_p], np.int32],
    c_pos: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
    c_neg: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
):
    """Evaluate 2nd-order monomial T2E radial polynomials via register Horner.

    Zero ``lam_pow_deg`` tables: reads only 1D ``lam_pows`` and ``s_rho[j]``,
    evaluates the polynomial in ``lam^2`` by Horner's rule across descending
    radial slots, and scales by ``lam^m`` via 5-bit binary powers with ``c``
    innermost for 100% coalesced GPU loads and AVX SIMD vectorization on CPU.
    """
    nr = f_buf.dom[0, 0].size
    acc = Arr.zeros(
        (c_pos.dom.size, c_pos.dom[0].size, nr, c_pos.dom[0, 0].size, 2),
        dtype=T_out,
    )
    for b in c_pos.dom:
        for j in c_pos.dom[b]:
            for r in f_buf.dom[b, 0]:
                for c in c_pos.dom[b, j]:
                    if r == 0:
                        acc[b, j, r, c, 0] = f_buf[b, 0, r, c]
                        acc[b, j, r, c, 1] = f_buf[b, 1, r, c]
                    else:
                        acc[b, j, r, c, 0] = (
                            acc[b, j, r - 1, c, 0] * lam_pows[1, j]
                            + f_buf[b, 0, r, c]
                        )
                        acc[b, j, r, c, 1] = (
                            acc[b, j, r - 1, c, 1] * lam_pows[1, j]
                            + f_buf[b, 1, r, c]
                        )
                    if r == nr - 1:
                        lm = (
                            where(ch_bits_lsb[0, c] != 0, lam_pows[0, j], 1.0)
                            * where(ch_bits_lsb[1, c] != 0, lam_pows[1, j], 1.0)
                            * where(ch_bits_lsb[2, c] != 0, lam_pows[2, j], 1.0)
                            * where(ch_bits_lsb[3, c] != 0, lam_pows[3, j], 1.0)
                            * where(ch_bits_lsb[4, c] != 0, lam_pows[4, j], 1.0)
                        )
                        ev = lm * acc[b, j, r, c, 0]
                        od = (lm * s_rho[j]) * acc[b, j, r, c, 1]
                        c_pos[b, j, c] = ev + od
                        c_neg[b, j, c] = ev - od


@kernel
def taylor_t2e_biharmonic_radial_horner_kernel(
    f_buf: Arr[Fin[n_boxes], Fin[4], Fin[n_rad], Fin[n_ch_p], T_val],
    lam_pows: Arr[Fin[5], Fin[n_lam], T_mat],
    s_rho: Arr[Fin[n_lam], T_mat],
    ch_bits_lsb: Arr[Fin[5], Fin[n_ch_p], np.int32],
    c_pos0: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
    c_neg0: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
    c_pos1: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
    c_neg1: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch_p], T_out],
):
    """Evaluate 4th-order Biharmonic 2-channel T2E radial polynomials via
    register Horner directly from 1D ``lam_pows`` and ``s_rho``.
    """
    nr = f_buf.dom[0, 0].size
    acc = Arr.zeros(
        (c_pos0.dom.size, c_pos0.dom[0].size, nr, c_pos0.dom[0, 0].size, 4),
        dtype=T_out,
    )
    for b in c_pos0.dom:
        for j in c_pos0.dom[b]:
            for r in f_buf.dom[b, 0]:
                for c in c_pos0.dom[b, j]:
                    if r == 0:
                        acc[b, j, r, c, 0] = f_buf[b, 0, r, c]
                        acc[b, j, r, c, 1] = f_buf[b, 1, r, c]
                        acc[b, j, r, c, 2] = f_buf[b, 2, r, c]
                        acc[b, j, r, c, 3] = f_buf[b, 3, r, c]
                    else:
                        acc[b, j, r, c, 0] = (
                            acc[b, j, r - 1, c, 0] * lam_pows[1, j]
                            + f_buf[b, 0, r, c]
                        )
                        acc[b, j, r, c, 1] = (
                            acc[b, j, r - 1, c, 1] * lam_pows[1, j]
                            + f_buf[b, 1, r, c]
                        )
                        acc[b, j, r, c, 2] = (
                            acc[b, j, r - 1, c, 2] * lam_pows[1, j]
                            + f_buf[b, 2, r, c]
                        )
                        acc[b, j, r, c, 3] = (
                            acc[b, j, r - 1, c, 3] * lam_pows[1, j]
                            + f_buf[b, 3, r, c]
                        )
                    if r == nr - 1:
                        sr = s_rho[j]
                        sr2 = sr * sr
                        sr3 = sr2 * sr
                        lm = (
                            where(ch_bits_lsb[0, c] != 0, lam_pows[0, j], 1.0)
                            * where(ch_bits_lsb[1, c] != 0, lam_pows[1, j], 1.0)
                            * where(ch_bits_lsb[2, c] != 0, lam_pows[2, j], 1.0)
                            * where(ch_bits_lsb[3, c] != 0, lam_pows[3, j], 1.0)
                            * where(ch_bits_lsb[4, c] != 0, lam_pows[4, j], 1.0)
                        )
                        p0 = lm * acc[b, j, r, c, 0]
                        p1 = (lm * sr) * acc[b, j, r, c, 1]
                        p2 = (lm * sr2) * acc[b, j, r, c, 2]
                        p3 = (lm * sr3) * acc[b, j, r, c, 3]
                        ev0 = p0 + p2
                        od0 = p1 + p3
                        c_pos0[b, j, c] = ev0 + od0
                        c_neg0[b, j, c] = ev0 - od0
                        ev1 = -2.0 * p2
                        od1 = -p1 - 3.0 * p3
                        c_pos1[b, j, c] = ev1 + od1
                        c_neg1[b, j, c] = ev1 - od1


@kernel
def taylor_t2e_azimuthal_rec_kernel(
    c_ring: Arr[Fin[n_boxes], Fin[n_lam], Fin[2], Fin[n_m], T_val],
    ring_of_mode: Arr[Fin[n_exp], Fin[n_lam]],
    cos_phi: Arr[Fin[n_exp], T_mat],
    sin_phi: Arr[Fin[n_exp], T_mat],
    c2_mode: Arr[Fin[n_exp], T_mat],
    s2_mode: Arr[Fin[n_exp], T_mat],
    sgn2_mode: Arr[Fin[n_exp], T_mat],
    coef2_mode: Arr[Fin[n_exp], T_mat],
    even_m_rev: Arr[Fin[n_p_even], Fin[n_m]],
    odd_m_rev: Arr[Fin[n_p_odd], Fin[n_m]],
    zero_m: Arr[Fin[1], Fin[n_m]],
    w_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    w_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
):
    """Synthesize directional exponential modes via Reinsch Goertzel--Clenshaw.

    Zero dense ``az_re`` / ``az_im`` tables and zero inner-loop trig calls:
    reads only 1D per-mode recurrence scalars and evaluates even and odd
    azimuthal harmonic sums via contracted 2-slot Reinsch shift registers.
    """
    n_pe = even_m_rev.dom.size
    n_po = odd_m_rev.dom.size
    se = Arr.zeros((w_re.dom.size, w_re.dom[0].size, n_pe, 4), dtype=T_out)
    so = Arr.zeros((w_re.dom.size, w_re.dom[0].size, n_po, 4), dtype=T_out)
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j = ring_of_mode[mu]
            m0 = zero_m[0]
            c1 = let(cos_phi[mu])
            s1 = let(sin_phi[mu])
            c2 = let(c2_mode[mu])
            s2 = let(s2_mode[mu])
            sgn2 = let(sgn2_mode[mu])
            coef2 = let(coef2_mode[mu])
            for e in even_m_rev.dom:
                me = even_m_rev[e]
                if e == 0:
                    se[b, mu, e, 0] = c_ring[b, j, 0, me]
                    se[b, mu, e, 1] = c_ring[b, j, 0, me]
                    se[b, mu, e, 2] = c_ring[b, j, 1, me]
                    se[b, mu, e, 3] = c_ring[b, j, 1, me]
                else:
                    se[b, mu, e, 0] = (
                        c_ring[b, j, 0, me]
                        + coef2 * se[b, mu, e - 1, 1]
                        + sgn2 * se[b, mu, e - 1, 0]
                    )
                    se[b, mu, e, 1] = se[b, mu, e, 0] + sgn2 * se[b, mu, e - 1, 1]
                    se[b, mu, e, 2] = (
                        c_ring[b, j, 1, me]
                        + coef2 * se[b, mu, e - 1, 3]
                        + sgn2 * se[b, mu, e - 1, 2]
                    )
                    se[b, mu, e, 3] = se[b, mu, e, 2] + sgn2 * se[b, mu, e - 1, 3]
                if e == n_pe - 1:
                    w_re[b, mu] = (
                        c_ring[b, j, 0, m0]
                        + sgn2 * se[b, mu, e, 0]
                        + (c2 - sgn2) * se[b, mu, e, 1]
                        + s2 * se[b, mu, e, 3]
                    )
            for o in odd_m_rev.dom:
                mo = odd_m_rev[o]
                if o == 0:
                    so[b, mu, o, 0] = c_ring[b, j, 0, mo]
                    so[b, mu, o, 1] = c_ring[b, j, 0, mo]
                    so[b, mu, o, 2] = c_ring[b, j, 1, mo]
                    so[b, mu, o, 3] = c_ring[b, j, 1, mo]
                else:
                    so[b, mu, o, 0] = (
                        c_ring[b, j, 0, mo]
                        + coef2 * so[b, mu, o - 1, 1]
                        + sgn2 * so[b, mu, o - 1, 0]
                    )
                    so[b, mu, o, 1] = so[b, mu, o, 0] + sgn2 * so[b, mu, o - 1, 1]
                    so[b, mu, o, 2] = (
                        c_ring[b, j, 1, mo]
                        + coef2 * so[b, mu, o - 1, 3]
                        + sgn2 * so[b, mu, o - 1, 2]
                    )
                    so[b, mu, o, 3] = so[b, mu, o, 2] + sgn2 * so[b, mu, o - 1, 3]
                if o == n_po - 1:
                    oc = where(
                        sgn2 > 0.0,
                        so[b, mu, o, 0],
                        2.0 * so[b, mu, o, 1] - so[b, mu, o, 0],
                    )
                    os_ = where(
                        sgn2 > 0.0,
                        2.0 * so[b, mu, o, 3] - so[b, mu, o, 2],
                        so[b, mu, o, 2],
                    )
                    w_im[b, mu] = oc * c1 + os_ * s1


@kernel
def taylor_e2e_sep_csr_kernel(
    w_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    dec_pow: Arr[Fin[2], Fin[n_exp], T_mat],
    u_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    u_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    cid_du_abs: Arr[Fin[n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[n_cids], T_mat],
    cid_dv_abs: Arr[Fin[n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[n_cids], T_mat],
    cid_dd_idx: Arr[Fin[n_cids], Fin[2]],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Separable 1D-factored diagonal E2E shift & accumulate across CSR cousins.

    Replaces ``98 x 2 x n_exp`` dense shift tables with tiny 1D L1/L2-resident
    factor tables (``18 x n_exp`` total, 11x smaller) and evaluates all 3D
    shifts in registers at high GPU occupancy.
    """
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                ua = cid_du_abs[c]
                va = cid_dv_abs[c]
                d_val = dec_pow[cid_dd_idx[c], mu]
                ur = u_re_pow[ua, mu]
                ui = cid_du_sgn[c] * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = cid_dv_sgn[c] * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                wr = w_re[s, mu]
                wi = w_im[s, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu] = acc[0]
            v_im[t, mu] = acc[1]


@kernel
def taylor_e2e_sep_fp16_csr_kernel(
    w_re_bits: Arr[Fin[n_src_boxes], Fin[n_exp], np.uint16],
    w_im_bits: Arr[Fin[n_src_boxes], Fin[n_exp], np.uint16],
    w_re_scales: Arr[Fin[n_src_boxes], np.float32],
    w_im_scales: Arr[Fin[n_src_boxes], np.float32],
    dec_pow: Arr[Fin[2], Fin[n_exp], np.float32],
    u_re_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    u_im_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    v_re_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    v_im_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    cid_du_abs: Arr[Fin[n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[n_cids], np.float32],
    cid_dv_abs: Arr[Fin[n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[n_cids], np.float32],
    cid_dd_idx: Arr[Fin[n_cids], Fin[2]],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], np.float32],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], np.float32],
):
    """Separable 1D-factored E2E unpacking FP16 modes with FP32 accumulation."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=np.float32)
            acc[0] = np.float32(0.0)
            acc[1] = np.float32(0.0)
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                ua = cid_du_abs[c]
                va = cid_dv_abs[c]
                d_val = dec_pow[cid_dd_idx[c], mu]
                ur = u_re_pow[ua, mu]
                ui = cid_du_sgn[c] * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = cid_dv_sgn[c] * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                wr = _unpack_fp16_expr(w_re_bits[s, mu], w_re_scales[s])
                wi = _unpack_fp16_expr(w_im_bits[s, mu], w_im_scales[s])
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu] = acc[0]
            v_im[t, mu] = acc[1]


@kernel
def taylor_e2e_biharmonic_sep_csr_kernel(
    w0_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w0_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w1_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w1_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    f_dd_pow: Arr[Fin[2], Fin[n_exp], T_mat],
    dec_pow: Arr[Fin[2], Fin[n_exp], T_mat],
    u_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    u_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    cid_du_abs: Arr[Fin[n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[n_cids], T_mat],
    cid_dv_abs: Arr[Fin[n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[n_cids], T_mat],
    cid_dd_idx: Arr[Fin[n_cids], Fin[2]],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v0_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v0_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v1_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v1_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """2-channel symbolic ``(1 + lam*z) exp(-lam*z)`` Biharmonic separable E2E."""
    for t in v0_re.dom:
        for mu in v0_re.dom[t]:
            acc = scratch(Fin[4], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            acc[2] = 0.0
            acc[3] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                ua = cid_du_abs[c]
                va = cid_dv_abs[c]
                di = cid_dd_idx[c]
                d_val = dec_pow[di, mu]
                fd = f_dd_pow[di, mu]
                ur = u_re_pow[ua, mu]
                ui = cid_du_sgn[c] * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = cid_dv_sgn[c] * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                w0r = w0_re[s, mu]
                w0i = w0_im[s, mu]
                c0r = fd * w0r + w1_re[s, mu]
                c0i = fd * w0i + w1_im[s, mu]
                acc[0] += pr * c0r - pi * c0i
                acc[1] += pr * c0i + pi * c0r
                acc[2] += pr * w0r - pi * w0i
                acc[3] += pr * w0i + pi * w0r
            v0_re[t, mu] = acc[0]
            v0_im[t, mu] = acc[1]
            v1_re[t, mu] = acc[2]
            v1_im[t, mu] = acc[3]


@kernel
def taylor_biharmonic_monopole_csr_kernel(
    mpole: Arr[Fin[n_src_boxes], Fin[n_modes], T_val],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    zero_mode: Arr[Fin[1], Fin[n_modes]],
    const_scale: T_mat,
    loc: Arr[Fin[n_tgt_boxes], Fin[n_modes], T_out],
):
    """Accumulate the analytic Biharmonic ``C_const * M_0`` monopole term across
    cousins.
    """
    for t in pair_sbox.dom:
        m0 = zero_mode[0]
        s_m0 = reduce_sum(mpole[pair_sbox[t, j], m0] for j in pair_sbox.dom[t])
        loc[t, m0] += const_scale * s_m0


@kernel
def taylor_e2e_merge_kernel(
    w_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    slab_children: Arr[Fin[n_slabs], Fin[n_merge_k], Fin[n_src_boxes]],
    slab_valid: Arr[Fin[n_slabs], Fin[n_merge_k], T_mat],
    sh_re: Arr[Fin[n_merge_k], Fin[n_exp], T_mat],
    sh_im: Arr[Fin[n_merge_k], Fin[n_exp], T_mat],
    u_re: Arr[Fin[n_slabs], Fin[n_exp], T_out],
    u_im: Arr[Fin[n_slabs], Fin[n_exp], T_out],
):
    """Merge 2 or 4 child exponential arrays into parent-slab representations."""
    for sl in u_re.dom:
        for mu in u_re.dom[sl]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for c in slab_children.dom[sl]:
                sc = slab_children[sl, c]
                val = slab_valid[sl, c]
                wr = val * w_re[sc, mu]
                wi = val * w_im[sc, mu]
                pr = sh_re[c, mu]
                pi = sh_im[c, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            u_re[sl, mu] = acc[0]
            u_im[sl, mu] = acc[1]


@kernel
def taylor_e2e_split_z_kernel(
    q_re: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    q_im: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    tgt_slab0: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_slab1: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_has1: Arr[Fin[n_tgt_boxes], T_mat],
    tgt_use_decay0: Arr[Fin[n_tgt_boxes], np.int32],
    tgt_xy_id: Arr[Fin[n_tgt_boxes], Fin[4]],
    decay_one: Arr[Fin[n_exp], T_mat],
    xy_re: Arr[Fin[4], Fin[n_exp], T_mat],
    xy_im: Arr[Fin[4], Fin[n_exp], T_mat],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Distribute shifted ``±z`` parent slabs back to child target boxes."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            s0 = tgt_slab0[t]
            s1 = tgt_slab1[t]
            h1 = tgt_has1[t]
            d0 = where(tgt_use_decay0[t] != 0, decay_one[mu], 1.0)
            ar = d0 * q_re[s0, mu] + h1 * q_re[s1, mu]
            ai = d0 * q_im[s0, mu] + h1 * q_im[s1, mu]
            xy = tgt_xy_id[t]
            pr = xy_re[xy, mu]
            pi = xy_im[xy, mu]
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def taylor_e2e_split_y_kernel(
    q_re: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    q_im: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    tgt_slab: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_x_id: Arr[Fin[n_tgt_boxes], Fin[2]],
    x_re: Arr[Fin[2], Fin[n_exp], T_mat],
    x_im: Arr[Fin[2], Fin[n_exp], T_mat],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Distribute shifted ``±y`` 1D-merged slabs back to child target boxes."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            sl = tgt_slab[t]
            xi = tgt_x_id[t]
            ar = q_re[sl, mu]
            ai = q_im[sl, mu]
            pr = x_re[xi, mu]
            pi = x_im[xi, mu]
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def taylor_e2t_azimuthal_rec_kernel(
    v_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    ring_mode_rev_idx: Arr[Fin[n_lam], Fin[n_rmax], Fin[n_exp]],
    ring_valid: Arr[Fin[n_lam], Fin[n_rmax], T_mat],
    jm_ring: Arr[Fin[n_jm], Fin[n_lam]],
    jm_is_odd: Arr[Fin[n_jm], np.int32],
    reinsch_coeff: Arr[Fin[n_jm], T_mat],
    reinsch_sgn: Arr[Fin[n_jm], T_mat],
    cos_out_scale: Arr[Fin[n_jm], T_mat],
    sin_out_scale: Arr[Fin[n_jm], T_mat],
    d_out: Arr[Fin[n_boxes], Fin[2], Fin[n_jm], T_out],
):
    """Single-launch adjoint azimuthal Reinsch Goertzel--Clenshaw recurrence.

    Zero dense ``az_adj`` tables, zero trig calls, and zero bucket splits:
    runs one stabilized zero-mod-2 contracted recurrence across all flattened
    ``(ring, m)`` pairs per cone and writes coalesced cosine and sine outputs
    directly.
    """
    n_rm = ring_mode_rev_idx.dom[0].size
    st = Arr.zeros((d_out.dom.size, n_rm, jm_ring.dom.size, 2), dtype=T_out)
    for b in d_out.dom:
        for r in ring_mode_rev_idx.dom[0]:
            for k in jm_ring.dom:
                jl = jm_ring[k]
                mu = ring_mode_rev_idx[jl, r]
                xv = ring_valid[jl, r] * where(
                    jm_is_odd[k] != 0, v_im[b, mu], v_re[b, mu]
                )
                coeff = reinsch_coeff[k]
                sgn = reinsch_sgn[k]
                if r == 0:
                    st[b, r, k, 0] = xv
                    st[b, r, k, 1] = xv
                else:
                    st[b, r, k, 0] = (
                        xv + coeff * st[b, r - 1, k, 1] + sgn * st[b, r - 1, k, 0]
                    )
                    st[b, r, k, 1] = st[b, r, k, 0] + sgn * st[b, r - 1, k, 1]
                if r == n_rm - 1:
                    sv = st[b, r, k, 0]
                    uv = st[b, r, k, 1]
                    diff_u = where(sgn > 0.0, sv, 2.0 * uv - sv)
                    sum_u = where(sgn > 0.0, 2.0 * uv - sv, sv)
                    d_out[b, 0, k] = cos_out_scale[k] * diff_u
                    d_out[b, 1, k] = sin_out_scale[k] * sum_u


@kernel
def taylor_e2t_radial_horner_kernel(
    d_pos: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    d_neg: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    lam_pows: Arr[Fin[5], Fin[n_lam], T_mat],
    s_rho: Arr[Fin[n_lam], T_mat],
    m_bits_lsb: Arr[Fin[5], Fin[n_m], np.int32],
    r_valid_m: Arr[Fin[n_rad], Fin[n_m], T_mat],
    f_loc: Arr[Fin[n_boxes], Fin[2], Fin[n_rad], Fin[2], Fin[n_m], T_out],
):
    """Contract paired ``+d`` and ``-d`` radial rings into 2nd-order Taylor
    Fourier slots directly from 1D ``lam_pows`` via shared cos/sin powers.
    """
    nr = f_loc.dom[0, 0].size
    lp = Arr.zeros(
        (d_pos.dom.size, d_pos.dom[0, 0].size, nr, d_pos.dom[0, 0, 0].size),
        dtype=T_out,
    )
    for b in d_pos.dom:
        for j in d_pos.dom[b, 0]:
            for r in f_loc.dom[b, 0]:
                for mi in d_pos.dom[b, 0, j]:
                    if r == 0:
                        lp[b, j, r, mi] = (
                            where(m_bits_lsb[0, mi] != 0, lam_pows[0, j], 1.0)
                            * where(m_bits_lsb[1, mi] != 0, lam_pows[1, j], 1.0)
                            * where(m_bits_lsb[2, mi] != 0, lam_pows[2, j], 1.0)
                            * where(m_bits_lsb[3, mi] != 0, lam_pows[3, j], 1.0)
                            * where(m_bits_lsb[4, mi] != 0, lam_pows[4, j], 1.0)
                        )
                    else:
                        lp[b, j, r, mi] = (
                            lp[b, j, r - 1, mi] * lam_pows[1, j] * r_valid_m[r, mi]
                        )
                    lpv = lp[b, j, r, mi]
                    lps = lpv * s_rho[j]
                    r_rev = nr - 1 - r
                    t0c = lpv * (d_pos[b, 0, j, mi] + d_neg[b, 0, j, mi])
                    t1c = lps * (d_neg[b, 0, j, mi] - d_pos[b, 0, j, mi])
                    t0s = lpv * (d_pos[b, 1, j, mi] + d_neg[b, 1, j, mi])
                    t1s = lps * (d_neg[b, 1, j, mi] - d_pos[b, 1, j, mi])
                    if j == 0:
                        f_loc[b, 0, r_rev, 0, mi] = t0c
                        f_loc[b, 1, r_rev, 0, mi] = t1c
                        f_loc[b, 0, r_rev, 1, mi] = t0s
                        f_loc[b, 1, r_rev, 1, mi] = t1s
                    else:
                        f_loc[b, 0, r_rev, 0, mi] += t0c
                        f_loc[b, 1, r_rev, 0, mi] += t1c
                        f_loc[b, 0, r_rev, 1, mi] += t0s
                        f_loc[b, 1, r_rev, 1, mi] += t1s


@kernel
def taylor_e2t_biharmonic_radial_horner_kernel(
    d_pos0: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    d_neg0: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    d_pos1: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    d_neg1: Arr[Fin[n_boxes], Fin[2], Fin[n_lam], Fin[n_m], T_val],
    lam_pows: Arr[Fin[5], Fin[n_lam], T_mat],
    s_rho: Arr[Fin[n_lam], T_mat],
    m_bits_lsb: Arr[Fin[5], Fin[n_m], np.int32],
    r_valid_m: Arr[Fin[n_rad], Fin[n_m], T_mat],
    f_loc: Arr[Fin[n_boxes], Fin[4], Fin[n_rad], Fin[2], Fin[n_m], T_out],
):
    """Contract paired ``+d`` and ``-d`` 2-channel Biharmonic rings into 4th-order
    slots directly from 1D ``lam_pows`` via shared cos/sin powers.
    """
    nr = f_loc.dom[0, 0].size
    lp = Arr.zeros(
        (d_pos0.dom.size, d_pos0.dom[0, 0].size, nr, d_pos0.dom[0, 0, 0].size),
        dtype=T_out,
    )
    for b in d_pos0.dom:
        for j in d_pos0.dom[b, 0]:
            for r in f_loc.dom[b, 0]:
                for mi in d_pos0.dom[b, 0, j]:
                    if r == 0:
                        lp[b, j, r, mi] = (
                            where(m_bits_lsb[0, mi] != 0, lam_pows[0, j], 1.0)
                            * where(m_bits_lsb[1, mi] != 0, lam_pows[1, j], 1.0)
                            * where(m_bits_lsb[2, mi] != 0, lam_pows[2, j], 1.0)
                            * where(m_bits_lsb[3, mi] != 0, lam_pows[3, j], 1.0)
                            * where(m_bits_lsb[4, mi] != 0, lam_pows[4, j], 1.0)
                        )
                    else:
                        lp[b, j, r, mi] = (
                            lp[b, j, r - 1, mi] * lam_pows[1, j] * r_valid_m[r, mi]
                        )
                    lpv = lp[b, j, r, mi]
                    sr = s_rho[j]
                    sr2 = sr * sr
                    sr3 = sr2 * sr
                    r_rev = nr - 1 - r
                    dp0c = d_pos0[b, 0, j, mi]
                    dn0c = d_neg0[b, 0, j, mi]
                    dp1c = d_pos1[b, 0, j, mi]
                    dn1c = d_neg1[b, 0, j, mi]
                    dp0s = d_pos0[b, 1, j, mi]
                    dn0s = d_neg0[b, 1, j, mi]
                    dp1s = d_pos1[b, 1, j, mi]
                    dn1s = d_neg1[b, 1, j, mi]
                    t0c = lpv * (dp0c + dn0c)
                    t1c = (lpv * sr) * ((dn0c - dn1c) - (dp0c - dp1c))
                    t2c = (lpv * sr2) * ((dp0c - 2.0 * dp1c) + (dn0c - 2.0 * dn1c))
                    t3c = (lpv * sr3) * ((dn0c - 3.0 * dn1c) - (dp0c - 3.0 * dp1c))
                    t0s = lpv * (dp0s + dn0s)
                    t1s = (lpv * sr) * ((dn0s - dn1s) - (dp0s - dp1s))
                    t2s = (lpv * sr2) * ((dp0s - 2.0 * dp1s) + (dn0s - 2.0 * dn1s))
                    t3s = (lpv * sr3) * ((dn0s - 3.0 * dn1s) - (dp0s - 3.0 * dp1s))
                    if j == 0:
                        f_loc[b, 0, r_rev, 0, mi] = t0c
                        f_loc[b, 1, r_rev, 0, mi] = t1c
                        f_loc[b, 2, r_rev, 0, mi] = t2c
                        f_loc[b, 3, r_rev, 0, mi] = t3c
                        f_loc[b, 0, r_rev, 1, mi] = t0s
                        f_loc[b, 1, r_rev, 1, mi] = t1s
                        f_loc[b, 2, r_rev, 1, mi] = t2s
                        f_loc[b, 3, r_rev, 1, mi] = t3s
                    else:
                        f_loc[b, 0, r_rev, 0, mi] += t0c
                        f_loc[b, 1, r_rev, 0, mi] += t1c
                        f_loc[b, 2, r_rev, 0, mi] += t2c
                        f_loc[b, 3, r_rev, 0, mi] += t3c
                        f_loc[b, 0, r_rev, 1, mi] += t0s
                        f_loc[b, 1, r_rev, 1, mi] += t1s
                        f_loc[b, 2, r_rev, 1, mi] += t2s
                        f_loc[b, 3, r_rev, 1, mi] += t3s


# ---------------------------------------------------------------------------
# 4. Universal ``m2l_mode="svd"`` Kernels (Real & Split-Complex Helmholtz)
# ---------------------------------------------------------------------------


@kernel
def taylor_dense_matvec_kernel(
    inp: Arr[Fin[n_boxes], Fin[n_in_dim], T_val],
    mat_t: Arr[Fin[n_in_dim], Fin[n_out_dim], T_mat],
    scale: T_mat,
    out: Arr[Fin[n_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply coalesced ``(n_in_dim, n_out_dim)`` projection or lift matrix per
    box."""
    for b in out.dom:
        for r in out.dom[b]:
            val = scale * reduce_sum(mat_t[c, r] * inp[b, c] for c in mat_t.dom)
            if accumulate:
                out[b, r] += val
            else:
                out[b, r] = val


@kernel
def taylor_dense_matvec_complex_kernel(
    inp_re: Arr[Fin[n_boxes], Fin[n_in_dim], T_val],
    inp_im: Arr[Fin[n_boxes], Fin[n_in_dim], T_val],
    mat_re_t: Arr[Fin[n_in_dim], Fin[n_out_dim], T_mat],
    mat_im_t: Arr[Fin[n_in_dim], Fin[n_out_dim], T_mat],
    scale: T_mat,
    out_re: Arr[Fin[n_boxes], Fin[n_out_dim], T_out],
    out_im: Arr[Fin[n_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply coalesced split-complex projection or lift matrix per box
    (Helmholtz)."""
    for b in out_re.dom:
        for r in out_re.dom[b]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for c in mat_re_t.dom:
                xr = inp_re[b, c]
                xi = inp_im[b, c]
                mr = mat_re_t[c, r]
                mi = mat_im_t[c, r]
                acc[0] += mr * xr - mi * xi
                acc[1] += mr * xi + mi * xr
            if accumulate:
                out_re[b, r] += scale * acc[0]
                out_im[b, r] += scale * acc[1]
            else:
                out_re[b, r] = scale * acc[0]
                out_im[b, r] = scale * acc[1]


@kernel
def taylor_svd_m2l_csr_kernel(
    w_src: Arr[Fin[n_src_boxes], Fin[n_rank], T_val],
    c_quad_t: Arr[Fin[n_quad], Fin[n_rank], Fin[n_rank], T_mat],
    u_sx: Arr[Fin[n_rank], T_mat],
    u_sy: Arr[Fin[n_rank], T_mat],
    v_sx: Arr[Fin[n_rank], T_mat],
    v_sy: Arr[Fin[n_rank], T_mat],
    cid_qid: Arr[Fin[n_cids], Fin[n_quad]],
    cid_fx: Arr[Fin[n_cids], np.int32],
    cid_fy: Arr[Fin[n_cids], np.int32],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_out: Arr[Fin[n_tgt_boxes], Fin[n_rank], T_out],
):
    """Apply parity-compressed 32-quadrant SVD M2L cores across real CSR cousins."""
    for t in v_out.dom:
        for ro in v_out.dom[t]:
            usx = let(u_sx[ro])
            usy = let(u_sy[ro])
            acc = scratch(Fin[1], dtype=T_out)
            acc[0] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                q = cid_qid[c]
                fx = cid_fx[c] != 0
                fy = cid_fy[c] != 0
                u_sgn = where(fx, usx, 1.0) * where(fy, usy, 1.0)
                dot = reduce_sum(
                    c_quad_t[q, ri, ro]
                    * (where(fx, v_sx[ri], 1.0) * where(fy, v_sy[ri], 1.0))
                    * w_src[s, ri]
                    for ri in c_quad_t.dom[q]
                )
                acc[0] += u_sgn * dot
            v_out[t, ro] = acc[0]


@kernel
def taylor_svd_m2l_complex_csr_kernel(
    w_re: Arr[Fin[n_src_boxes], Fin[n_rank], T_val],
    w_im: Arr[Fin[n_src_boxes], Fin[n_rank], T_val],
    c_re_t: Arr[Fin[n_quad], Fin[n_rank], Fin[n_rank], T_mat],
    c_im_t: Arr[Fin[n_quad], Fin[n_rank], Fin[n_rank], T_mat],
    u_sx: Arr[Fin[n_rank], T_mat],
    u_sy: Arr[Fin[n_rank], T_mat],
    v_sx: Arr[Fin[n_rank], T_mat],
    v_sy: Arr[Fin[n_rank], T_mat],
    cid_qid: Arr[Fin[n_cids], Fin[n_quad]],
    cid_fx: Arr[Fin[n_cids], np.int32],
    cid_fy: Arr[Fin[n_cids], np.int32],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_rank], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_rank], T_out],
):
    """Apply parity-compressed 32-quadrant split-complex SVD M2L cores
    (Helmholtz)."""
    for t in v_re.dom:
        for ro in v_re.dom[t]:
            usx = let(u_sx[ro])
            usy = let(u_sy[ro])
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                q = cid_qid[c]
                fx = cid_fx[c] != 0
                fy = cid_fy[c] != 0
                u_sgn = where(fx, usx, 1.0) * where(fy, usy, 1.0)
                sub = scratch(Fin[2], dtype=T_out)
                sub[0] = 0.0
                sub[1] = 0.0
                for ri in c_re_t.dom[q]:
                    v_sgn = where(fx, v_sx[ri], 1.0) * where(fy, v_sy[ri], 1.0)
                    wr = v_sgn * w_re[s, ri]
                    wi = v_sgn * w_im[s, ri]
                    cr = c_re_t[q, ri, ro]
                    ci = c_im_t[q, ri, ro]
                    sub[0] += cr * wr - ci * wi
                    sub[1] += cr * wi + ci * wr
                acc[0] += u_sgn * sub[0]
                acc[1] += u_sgn * sub[1]
            v_re[t, ro] = acc[0]
            v_im[t, ro] = acc[1]


# ---------------------------------------------------------------------------
# 5. Adaptive 2:1 List-3 M2P & List-4 P2L CSR Kernels
# ---------------------------------------------------------------------------


@kernel
def taylor_list34_csr_kernel(
    x_src: Arr[Fin[n_src_boxes], Fin[n_in_dim], T_val],
    case_mats_t: Arr[Fin[n_cases], Fin[n_in_dim], Fin[n_out_dim], T_mat],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_case: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cases]],
    pair_scale: Arr[Fin[n_tgt_boxes], pairs, T_mat],
    dst_idx: Arr[Fin[n_tgt_boxes], Distinct[Fin[n_out_boxes]]],
    y_out: Arr[Fin[n_out_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply canonical 2:1 adaptive List-3 M2P or List-4 P2L CSR operators."""
    for t in pair_sbox.dom:
        for r in y_out.dom[0]:
            val = reduce_sum(
                pair_scale[t, j]
                * case_mats_t[pair_case[t, j], c, r]
                * x_src[pair_sbox[t, j], c]
                for j in pair_sbox.dom[t]
                for c in x_src.dom[0]
            )
            if accumulate:
                y_out[dst_idx[t], r] += val
            else:
                y_out[dst_idx[t], r] = val


@kernel
def taylor_list34_csr_cpu_kernel(
    x_src: Arr[Fin[n_src_boxes], Fin[n_in_dim], T_val],
    case_mats_t: Arr[Fin[n_cases], Fin[n_in_dim], Fin[n_out_dim], T_mat],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_case: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cases]],
    pair_scale: Arr[Fin[n_tgt_boxes], pairs, T_mat],
    dst_idx: Arr[Fin[n_tgt_boxes], Distinct[Fin[n_out_boxes]]],
    y_out: Arr[Fin[n_out_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Unit-stride AXPY CPU variant of List-3 M2P / List-4 P2L CSR."""
    for t in pair_sbox.dom:
        dt = dst_idx[t]
        if not accumulate:
            for r in y_out.dom[0]:
                y_out[dt, r] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            cid = pair_case[t, j]
            sc = pair_scale[t, j]
            for c in x_src.dom[0]:
                xv = let(sc * x_src[s, c])
                for r in y_out.dom[0]:
                    y_out[dt, r] += case_mats_t[cid, c, r] * xv


@kernel
def taylor_gather_box_weights_kernel(
    src_weights: Arr[Fin[n_pts], T_val],
    box_gidx: Arr[Fin[n_boxes], Fin[n_q], Fin[n_pts]],
    x_src: Arr[Fin[n_boxes], Fin[n_q], T_out],
):
    """Gather canonical quadrature weights for active List-4 source boxes."""
    for b in x_src.dom:
        for q in x_src.dom[b]:
            x_src[b, q] = src_weights[box_gidx[b, q]]


@kernel
def taylor_scatter_box_pot_kernel(
    y_box: Arr[Fin[n_boxes], Fin[n_q], T_val],
    box_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pot: Arr[Fin[n_pts], T_out],
):
    """Accumulate canonical List-3 per-box potentials into tree-ordered targets."""
    for b in y_box.dom:
        for q in y_box.dom[b]:
            pot[box_gidx[b, q]] += y_box[b, q]


# ---------------------------------------------------------------------------
# 6. Checked Loopty CPU / GPU Schedules (Zero Strided R/W, Zero WARP_TAIL_WASTE)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def taylor_p2m_volume_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_p2m_volume_kernel``."""
    return parallel_2d(
        taylor_p2m_volume_kernel,
        taylor_p2m_volume_kernel.loops.b,
        taylor_p2m_volume_kernel.loops.m,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_octant_wh_forward_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_octant_wh_forward_kernel``."""
    return parallel_2d(
        taylor_octant_wh_forward_kernel,
        taylor_octant_wh_forward_kernel.loops.p,
        taylor_octant_wh_forward_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_octant_wh_forward_kernel.loops.k
            if transform_kind == "gpu"
            else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_m2m_apply_wh_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_m2m_apply_wh_kernel``."""
    sched = parallel_2d(
        taylor_m2m_apply_wh_kernel,
        taylor_m2m_apply_wh_kernel.loops.p,
        taylor_m2m_apply_wh_kernel.loops.nu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_l2l_apply_wh_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_l2l_apply_wh_kernel``."""
    return parallel_2d(
        taylor_l2l_apply_wh_kernel,
        taylor_l2l_apply_wh_kernel.loops.p,
        taylor_l2l_apply_wh_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_l2l_apply_wh_kernel.loops.k if transform_kind == "gpu" else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_octant_wh_backward_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_octant_wh_backward_kernel``."""
    return parallel_2d(
        taylor_octant_wh_backward_kernel,
        taylor_octant_wh_backward_kernel.loops.i,
        taylor_octant_wh_backward_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_l2p_volume_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_l2p_volume_kernel``."""
    sched = parallel_2d(
        taylor_l2p_volume_kernel,
        taylor_l2p_volume_kernel.loops.b,
        taylor_l2p_volume_kernel.loops.q,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_sparse_apply_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_sparse_apply_kernel``."""
    sched = parallel_2d(
        taylor_sparse_apply_kernel,
        taylor_sparse_apply_kernel.loops.b,
        taylor_sparse_apply_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


def _parallel_2d_from_base(
    base: Schedule,
    outer_loop: Any,
    inner_loop: Any,
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    extra_group_loop: Any | None = None,
) -> Schedule:
    """Apply portable 2D CPU/GPU parallelization to an already-contracted
    ``Schedule``."""
    if transform_kind in ("auto", "cpu"):
        return base.parallel_for((outer_loop, inner_loop), device=transform_kind)
    if transform_kind != "gpu":
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; "
            "expected 'auto', 'cpu', or 'gpu'"
        )
    in_wg = int(wg_size)
    out_wg = int(outer_wg_size)
    if in_wg < 1 or out_wg < 1:
        raise ValueError(
            f"wg_size and outer_wg_size must be >= 1, got "
            f"{wg_size!r}, {outer_wg_size!r}"
        )
    if extra_group_loop is not None:
        base = base.on_groups(extra_group_loop, axis=1 if in_wg == 1 else 2)
    return base.parallel_for((outer_loop, inner_loop), local_size=(out_wg, in_wg))


@lru_cache(maxsize=64)
def taylor_t2e_bessel_radial_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_t2e_bessel_radial_kernel``."""
    k = taylor_t2e_bessel_radial_kernel
    return parallel_2d(
        k,
        k.loops.b,
        k.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.loops.j if transform_kind == "gpu" else None,
    )


@lru_cache(maxsize=64)
def taylor_e2t_bessel_radial_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2t_bessel_radial_kernel``."""
    k = taylor_e2t_bessel_radial_kernel
    sched = parallel_2d(
        k,
        k.loops.b,
        k.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_t2e_radial_horner_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_t2e_radial_horner_kernel``."""
    k = taylor_t2e_radial_horner_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_ch_p <= 64)
            .contract(
                k.acc,
                lambda b, j, r, c, g: (g, c),
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.c, k.loops.r)
        .contract(k.acc, lambda b, j, r, c, g: g, registers=False)
    )
    return _parallel_2d_from_base(
        base,
        k.loops.b,
        k.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.loops.j if transform_kind == "gpu" else None,
    )


@lru_cache(maxsize=64)
def taylor_t2e_biharmonic_radial_horner_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``taylor_t2e_biharmonic_radial_horner_kernel``.
    """
    k = taylor_t2e_biharmonic_radial_horner_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_ch_p <= 64)
            .contract(
                k.acc,
                lambda b, j, r, c, g: (g, c),
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.c, k.loops.r)
        .contract(k.acc, lambda b, j, r, c, g: g, registers=False)
    )
    return _parallel_2d_from_base(
        base,
        k.loops.b,
        k.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.loops.j if transform_kind == "gpu" else None,
    )


@lru_cache(maxsize=64)
def taylor_t2e_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_t2e_azimuthal_rec_kernel``."""
    base = (
        Schedule(taylor_t2e_azimuthal_rec_kernel, target="opencl")
        .contract(
            taylor_t2e_azimuthal_rec_kernel.se,
            lambda b, mu, e, q: q,
            registers=False,
        )
        .contract(
            taylor_t2e_azimuthal_rec_kernel.so,
            lambda b, mu, o, q: q,
            registers=False,
        )
    )
    return _parallel_2d_from_base(
        base,
        taylor_t2e_azimuthal_rec_kernel.loops.b,
        taylor_t2e_azimuthal_rec_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_sep_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_sep_csr_kernel``."""
    return parallel_2d(
        taylor_e2e_sep_csr_kernel,
        taylor_e2e_sep_csr_kernel.loops.t,
        taylor_e2e_sep_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_sep_fp16_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_sep_fp16_csr_kernel``."""
    return parallel_2d(
        taylor_e2e_sep_fp16_csr_kernel,
        taylor_e2e_sep_fp16_csr_kernel.loops.t,
        taylor_e2e_sep_fp16_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_biharmonic_sep_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``taylor_e2e_biharmonic_sep_csr_kernel``."""
    return parallel_2d(
        taylor_e2e_biharmonic_sep_csr_kernel,
        taylor_e2e_biharmonic_sep_csr_kernel.loops.t,
        taylor_e2e_biharmonic_sep_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_biharmonic_monopole_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Return checked 1D OpenCL schedule for
    ``taylor_biharmonic_monopole_csr_kernel``.
    """
    base = Schedule(taylor_biharmonic_monopole_csr_kernel, target="opencl")
    if transform_kind == "gpu":
        return base.parallel_for(
            taylor_biharmonic_monopole_csr_kernel.loops.t, local_size=int(wg_size)
        )
    return base.parallel_for(
        taylor_biharmonic_monopole_csr_kernel.loops.t, device=transform_kind
    )


@lru_cache(maxsize=64)
def taylor_e2e_merge_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_merge_kernel``."""
    return parallel_2d(
        taylor_e2e_merge_kernel,
        taylor_e2e_merge_kernel.loops.sl,
        taylor_e2e_merge_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_split_z_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_split_z_kernel``."""
    return parallel_2d(
        taylor_e2e_split_z_kernel,
        taylor_e2e_split_z_kernel.loops.t,
        taylor_e2e_split_z_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_split_y_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_split_y_kernel``."""
    return parallel_2d(
        taylor_e2e_split_y_kernel,
        taylor_e2e_split_y_kernel.loops.t,
        taylor_e2e_split_y_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2t_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2t_azimuthal_rec_kernel``."""
    k = taylor_e2t_azimuthal_rec_kernel
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.k, k.loops.r)
        .contract(k.st, lambda b, r, k_idx, q: q, registers=False)
    )
    if transform_kind == "cpu":
        return base.parallel_for((k.loops.b,), device="cpu")
    return _parallel_2d_from_base(
        base,
        k.loops.b,
        k.loops.k,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2t_radial_horner_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2t_radial_horner_kernel``."""
    k = taylor_e2t_radial_horner_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_m <= 64)
            .contract(
                k.lp,
                lambda b, j, r, mi: mi,
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.mi, k.loops.j, k.loops.r)
        .contract(k.lp, lambda b, j, r, mi: 0, registers=False)
    )
    return _parallel_2d_from_base(
        base,
        k.loops.b,
        k.loops.mi,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2t_biharmonic_radial_horner_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
) -> Schedule:
    """Return checked OpenCL schedule for
    ``taylor_e2t_biharmonic_radial_horner_kernel``.
    """
    k = taylor_e2t_biharmonic_radial_horner_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_m <= 64)
            .contract(
                k.lp,
                lambda b, j, r, mi: mi,
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.mi, k.loops.j, k.loops.r)
        .contract(k.lp, lambda b, j, r, mi: 0, registers=False)
    )
    return _parallel_2d_from_base(
        base,
        k.loops.b,
        k.loops.mi,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_dense_matvec_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_dense_matvec_kernel``."""
    sched = parallel_2d(
        taylor_dense_matvec_kernel,
        taylor_dense_matvec_kernel.loops.b,
        taylor_dense_matvec_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_dense_matvec_complex_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_dense_matvec_complex_kernel``."""
    sched = parallel_2d(
        taylor_dense_matvec_complex_kernel,
        taylor_dense_matvec_complex_kernel.loops.b,
        taylor_dense_matvec_complex_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_svd_m2l_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_svd_m2l_csr_kernel``."""
    return parallel_2d(
        taylor_svd_m2l_csr_kernel,
        taylor_svd_m2l_csr_kernel.loops.t,
        taylor_svd_m2l_csr_kernel.loops.ro,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_svd_m2l_complex_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_svd_m2l_complex_csr_kernel``."""
    return parallel_2d(
        taylor_svd_m2l_complex_csr_kernel,
        taylor_svd_m2l_complex_csr_kernel.loops.t,
        taylor_svd_m2l_complex_csr_kernel.loops.ro,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_list34_csr_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for List-3 M2P / List-4 P2L CSR."""
    if transform_kind == "cpu":
        return (
            Schedule(taylor_list34_csr_cpu_kernel, target="opencl")
            .parallel_for(taylor_list34_csr_cpu_kernel.loops.t, device="cpu")
            .specialize(accumulate=bool(accumulate))
        )
    sched = parallel_2d(
        taylor_list34_csr_kernel,
        taylor_list34_csr_kernel.loops.t,
        taylor_list34_csr_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_gather_box_weights_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_gather_box_weights_kernel``."""
    return parallel_2d(
        taylor_gather_box_weights_kernel,
        taylor_gather_box_weights_kernel.loops.b,
        taylor_gather_box_weights_kernel.loops.q,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_scatter_box_pot_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_scatter_box_pot_kernel``."""
    return parallel_2d(
        taylor_scatter_box_pot_kernel,
        taylor_scatter_box_pot_kernel.loops.b,
        taylor_scatter_box_pot_kernel.loops.q,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


# ---------------------------------------------------------------------------
# 7. Cached Context-Scoped Launch Helpers
# ---------------------------------------------------------------------------

_COMPILED_CACHE: weakref.WeakKeyDictionary[
    cl.Context, dict[tuple[Any, ...], Any]
] = weakref.WeakKeyDictionary()

# Integer/boolean parameter names that carry data flags rather than Fin indices
_NON_INDEX_INT_ARGS: frozenset[str] = frozenset(
    {
        "w_re_bits",
        "w_im_bits",
        "tgt_use_decay0",
        "ch_bits_lsb",
        "m_bits_lsb",
        "jm_is_odd",
        "cid_fx",
        "cid_fy",
    }
)


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for OpenCL kernel launches."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


def launch_2d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform: str,
    inner_extent: int,
    outer_extent: int,
    spec_items: Sequence[tuple[str, Any]],
    args: dict[str, Any],
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Select, specialize, cache-compile, and launch a 2D Loopty kernel on
    *queue*."""
    cla = _require_pyopencl_array()
    dev_arrays: list[Any] = []
    static_idx_names: list[str] = []
    for k, v in args.items():
        if isinstance(v, cla.Array):
            dev_arrays.append(v)
            if v.dtype.kind in ("i", "u") and k not in _NON_INDEX_INT_ARGS:
                static_idx_names.append(k)
        elif isinstance(v, Rows):
            static_idx_names.append(k)
            if isinstance(v.values, cla.Array):
                dev_arrays.append(v.values)
            if isinstance(v.offsets, cla.Array):
                dev_arrays.append(v.offsets)

    once_key = tuple(static_idx_names)
    sched = select_2d_schedule(
        sched_fn, queue, transform, int(inner_extent), int(outer_extent)
    )
    if spec_items:
        sched = specialize_schedule(sched, *spec_items)

    ctx = queue.context
    ctx_cache = _COMPILED_CACHE.get(ctx)
    if ctx_cache is None:
        ctx_cache = {}
        _COMPILED_CACHE[ctx] = ctx_cache
    comp_key = (sched, once_key)
    compiled = ctx_cache.get(comp_key)
    if compiled is None:
        base_comp = sched.compiled(inner_opencl_context(ctx))
        compiled = base_comp.checking_once(*once_key) if once_key else base_comp
        ctx_cache[comp_key] = compiled

    evts = collect_events(wait_for, *dev_arrays)
    return compiled.launch(queue, wait_for=evts or None, auto_events=True, **args)


def launch_1d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform: str,
    spec_items: Sequence[tuple[str, Any]],
    args: dict[str, Any],
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Select, specialize, cache-compile, and launch a 1D Loopty kernel on
    *queue*."""
    from volumential._runtime.schedule import select_1d_schedule

    cla = _require_pyopencl_array()
    dev_arrays: list[Any] = []
    static_idx_names: list[str] = []
    for k, v in args.items():
        if isinstance(v, cla.Array):
            dev_arrays.append(v)
            if v.dtype.kind in ("i", "u") and k not in _NON_INDEX_INT_ARGS:
                static_idx_names.append(k)
        elif isinstance(v, Rows):
            static_idx_names.append(k)
            if isinstance(v.values, cla.Array):
                dev_arrays.append(v.values)
            if isinstance(v.offsets, cla.Array):
                dev_arrays.append(v.offsets)

    once_key = tuple(static_idx_names)
    sched = select_1d_schedule(sched_fn, queue, transform)
    if spec_items:
        sched = specialize_schedule(sched, *spec_items)

    ctx = queue.context
    ctx_cache = _COMPILED_CACHE.get(ctx)
    if ctx_cache is None:
        ctx_cache = {}
        _COMPILED_CACHE[ctx] = ctx_cache
    comp_key = (sched, once_key)
    compiled = ctx_cache.get(comp_key)
    if compiled is None:
        base_comp = sched.compiled(inner_opencl_context(ctx))
        compiled = base_comp.checking_once(*once_key) if once_key else base_comp
        ctx_cache[comp_key] = compiled

    evts = collect_events(wait_for, *dev_arrays)
    return compiled.launch(queue, wait_for=evts or None, auto_events=True, **args)


def clear_compiled_cache() -> None:
    """Release all context-scoped compiled Loopty kernels and schedule caches."""
    _COMPILED_CACHE.clear()
    for obj in globals().values():
        cc = getattr(obj, "cache_clear", None)
        if callable(cc):
            cc()


__all__ = [
    "clear_compiled_cache",
    "launch_1d",
    "launch_2d",
    "taylor_biharmonic_monopole_csr_kernel",
    "taylor_biharmonic_monopole_csr_schedule",
    "taylor_dense_matvec_complex_kernel",
    "taylor_dense_matvec_complex_schedule",
    "taylor_dense_matvec_kernel",
    "taylor_dense_matvec_schedule",
    "taylor_e2e_biharmonic_sep_csr_kernel",
    "taylor_e2e_biharmonic_sep_csr_schedule",
    "taylor_e2e_merge_kernel",
    "taylor_e2e_merge_schedule",
    "taylor_e2e_sep_csr_kernel",
    "taylor_e2e_sep_csr_schedule",
    "taylor_e2e_sep_fp16_csr_kernel",
    "taylor_e2e_sep_fp16_csr_schedule",
    "taylor_e2e_split_y_kernel",
    "taylor_e2e_split_y_schedule",
    "taylor_e2e_split_z_kernel",
    "taylor_e2e_split_z_schedule",
    "taylor_e2t_azimuthal_rec_kernel",
    "taylor_e2t_azimuthal_rec_schedule",
    "taylor_e2t_bessel_radial_kernel",
    "taylor_e2t_bessel_radial_schedule",
    "taylor_e2t_biharmonic_radial_horner_kernel",
    "taylor_e2t_biharmonic_radial_horner_schedule",
    "taylor_e2t_radial_horner_kernel",
    "taylor_e2t_radial_horner_schedule",
    "taylor_gather_box_weights_kernel",
    "taylor_gather_box_weights_schedule",
    "taylor_l2l_apply_wh_kernel",
    "taylor_l2l_apply_wh_schedule",
    "taylor_l2p_volume_kernel",
    "taylor_l2p_volume_schedule",
    "taylor_list34_csr_cpu_kernel",
    "taylor_list34_csr_kernel",
    "taylor_list34_csr_schedule",
    "taylor_m2m_apply_wh_kernel",
    "taylor_m2m_apply_wh_schedule",
    "taylor_octant_wh_backward_kernel",
    "taylor_octant_wh_backward_schedule",
    "taylor_octant_wh_forward_kernel",
    "taylor_octant_wh_forward_schedule",
    "taylor_p2m_volume_kernel",
    "taylor_p2m_volume_schedule",
    "taylor_scatter_box_pot_kernel",
    "taylor_scatter_box_pot_schedule",
    "taylor_sparse_apply_kernel",
    "taylor_sparse_apply_schedule",
    "taylor_svd_m2l_complex_csr_kernel",
    "taylor_svd_m2l_complex_csr_schedule",
    "taylor_svd_m2l_csr_kernel",
    "taylor_svd_m2l_csr_schedule",
    "taylor_t2e_azimuthal_rec_kernel",
    "taylor_t2e_azimuthal_rec_schedule",
    "taylor_t2e_bessel_radial_kernel",
    "taylor_t2e_bessel_radial_schedule",
    "taylor_t2e_biharmonic_radial_horner_kernel",
    "taylor_t2e_biharmonic_radial_horner_schedule",
    "taylor_t2e_radial_horner_kernel",
    "taylor_t2e_radial_horner_schedule",
]
