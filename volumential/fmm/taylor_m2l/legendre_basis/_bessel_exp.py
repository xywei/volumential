# SPDX-License-Identifier: MIT
"""Spherical Bessel and 1D-FFT-Bessel plane-wave exponential M2L operators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import spherical_jn

from volumential.fmm.taylor_m2l.basis import (
    _check_taylor_dim,
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.legendre_basis._ops_1d import (
    LegendreBasisSpec,
    legendre_exp_moments_1d,
)
from volumential.fmm.taylor_m2l.legendre_basis._pde_basis import (
    build_legendre_basis,
)
from volumential.fmm.taylor_m2l.legendre_basis._transforms import (
    build_legendre_axis_swaps,
    build_legendre_lz_decoupling,
)
from volumential.fmm.taylor_m2l.operators import (
    TaylorQuadratureRule,
    build_taylor_quadrature,
)


# ---------------------------------------------------------------------------
# 5. Spherical Bessel / 1D-FFT-Bessel Plane-Wave Exponential M2L Operators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LegendreBesselExpOperators:
    """Compact well-conditioned Spherical Bessel / 1D-FFT-Bessel M2L operators
    for one tree level in 1D, 2D, or 3D.

    Feeds directly into the existing ``(n_boxes, n_lam, 2, n_m)`` azimuthal
    Goertzel--Clenshaw / Reinsch kernels and CGR99 merge-shift E2E kernels,
    with zero monomials and zero ``c2f``/``f2c`` conditioning blow-up.
    """

    basis: LegendreBasisSpec
    rule: TaylorQuadratureRule
    n_gamma: int
    n_m: int
    use_lz_decoupling: bool
    # Radial T2E Bessel tables:
    #   w_ev0, w_od0: (n_sec_ev, n_lam, 2 * n_m) and (n_sec_od, n_lam, 2 * n_m)
    #   idx_ev, idx_od: (n_sec_ev, 2 * n_m) and (n_sec_od, 2 * n_m) in Fin[n_modes]
    # For Biharmonic (n_gamma == 4), w_ev1, w_od1 hold the second channel.
    w_ev0: np.ndarray
    w_od0: np.ndarray
    w_ev1: np.ndarray | None
    w_od1: np.ndarray | None
    idx_ev: np.ndarray
    idx_od: np.ndarray
    # Radial E2T Bessel tables:
    #   e2t_w0 (and e2t_w1 for Biharmonic): (n_ch_per_mode, n_lam, n_modes)
    #   e2t_ch: (n_ch_per_mode, n_modes) in Fin[2 * n_m] (n_ch_per_mode == 1 for Lz!)
    #   e2t_pz_sgn: (n_modes,) in {+1.0, -1.0}
    e2t_w0: np.ndarray
    e2t_w1: np.ndarray | None
    e2t_ch: np.ndarray
    e2t_pz_sgn: np.ndarray
    # Packed sparse axis pre/post transforms (fused with L_z A^T / A when enabled)
    # Per axis ax in 0..dim-1: None if identity (no-op on ax=0 when not L_z)
    pre_val_by_axis: tuple[np.ndarray | None, ...]
    pre_col_by_axis: tuple[np.ndarray | None, ...]
    post_val_by_axis: tuple[np.ndarray | None, ...]
    post_col_by_axis: tuple[np.ndarray | None, ...]
    # Physical prefactor & monopole C_const
    global_scale: float
    monopole_b_norm: float
    monopole_const: float = 0.0
    dim: int = 3

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all Bessel operator tables stored in FP64."""
        total = (
            self.w_ev0.nbytes
            + self.w_od0.nbytes
            + self.idx_ev.nbytes
            + self.idx_od.nbytes
            + self.e2t_w0.nbytes
            + self.e2t_ch.nbytes
            + self.e2t_pz_sgn.nbytes
        )
        if self.w_ev1 is not None and self.w_od1 is not None:
            total += self.w_ev1.nbytes + self.w_od1.nbytes
        if self.e2t_w1 is not None:
            total += self.e2t_w1.nbytes
        for grp in (
            self.pre_val_by_axis,
            self.pre_col_by_axis,
            self.post_val_by_axis,
            self.post_col_by_axis,
        ):
            for arr in grp:
                if arr is not None:
                    total += arr.nbytes
        for ax in range(self.dim):
            total += (
                self.rule.phi_mode_by_axis[ax].nbytes
                + self.rule.d1_step_by_axis[ax].nbytes
                + self.rule.cu_step_by_axis[ax].nbytes
                + self.rule.su_step_by_axis[ax].nbytes
                + self.rule.cv_step_by_axis[ax].nbytes
                + self.rule.sv_step_by_axis[ax].nbytes
            )
        return int(total)


def _pack_bessel_t2e_e2t_tables(
    r0: np.ndarray,
    r1: np.ndarray | None,
    mode_pz: np.ndarray,
    mode_channels: list[list[int]],
    n_ch_p: int,
    n_modes: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
]:
    """Pack dense per-ring Bessel projections ``r0 (n_lam, n_ch_p, n_modes)``
    (and optional ``r1``) into compact parity-blocked T2E and E2T kernel tables.
    """
    n_lam = int(r0.shape[0])
    is_bih = r1 is not None

    # For T2E: for each channel c, collect even-z and odd-z contributing modes
    ch_ev_modes: list[list[int]] = [[] for _ in range(n_ch_p)]
    ch_od_modes: list[list[int]] = [[] for _ in range(n_ch_p)]
    for mu in range(n_modes):
        is_odd = int(mode_pz[mu]) != 0
        for c in mode_channels[mu]:
            if is_odd:
                ch_od_modes[c].append(mu)
            else:
                ch_ev_modes[c].append(mu)

    n_sec_ev = max((len(lst) for lst in ch_ev_modes), default=1)
    n_sec_od = max((len(lst) for lst in ch_od_modes), default=1)
    n_sec_ev = max(n_sec_ev, 1)
    n_sec_od = max(n_sec_od, 1)

    w_ev0 = np.zeros((n_sec_ev, n_lam, n_ch_p), dtype=np.float64)
    w_od0 = np.zeros((n_sec_od, n_lam, n_ch_p), dtype=np.float64)
    w_ev1 = np.zeros((n_sec_ev, n_lam, n_ch_p), dtype=np.float64) if is_bih else None
    w_od1 = np.zeros((n_sec_od, n_lam, n_ch_p), dtype=np.float64) if is_bih else None
    idx_ev = np.zeros((n_sec_ev, n_ch_p), dtype=np.int32)
    idx_od = np.zeros((n_sec_od, n_ch_p), dtype=np.int32)

    for c in range(n_ch_p):
        ev_list = ch_ev_modes[c]
        for k, mu in enumerate(ev_list):
            w_ev0[k, :, c] = r0[:, c, mu]
            if is_bih and w_ev1 is not None and r1 is not None:
                w_ev1[k, :, c] = r1[:, c, mu]
            idx_ev[k, c] = mu
        od_list = ch_od_modes[c]
        for k, mu in enumerate(od_list):
            w_od0[k, :, c] = r0[:, c, mu]
            if is_bih and w_od1 is not None and r1 is not None:
                w_od1[k, :, c] = r1[:, c, mu]
            idx_od[k, c] = mu

    # For E2T: for each mode mu, collect its contributing channels
    n_ch_pm = max((len(lst) for lst in mode_channels), default=1)
    n_ch_pm = max(n_ch_pm, 1)
    e2t_w0 = np.zeros((n_ch_pm, n_lam, n_modes), dtype=np.float64)
    e2t_w1 = (
        np.zeros((n_ch_pm, n_lam, n_modes), dtype=np.float64) if is_bih else None
    )
    e2t_ch = np.zeros((n_ch_pm, n_modes), dtype=np.int32)
    for mu in range(n_modes):
        for k, c in enumerate(mode_channels[mu]):
            e2t_w0[k, :, mu] = r0[:, c, mu]
            if is_bih and e2t_w1 is not None and r1 is not None:
                e2t_w1[k, :, mu] = r1[:, c, mu]
            e2t_ch[k, mu] = c
    e2t_pz_sgn = np.where(mode_pz != 0, -1.0, 1.0).astype(np.float64)

    return (
        np.ascontiguousarray(w_ev0),
        np.ascontiguousarray(w_od0),
        np.ascontiguousarray(w_ev1) if w_ev1 is not None else None,
        np.ascontiguousarray(w_od1) if w_od1 is not None else None,
        np.ascontiguousarray(idx_ev),
        np.ascontiguousarray(idx_od),
        np.ascontiguousarray(e2t_w0),
        np.ascontiguousarray(e2t_w1) if e2t_w1 is not None else None,
        np.ascontiguousarray(e2t_ch),
        np.ascontiguousarray(e2t_pz_sgn),
    )


@lru_cache(maxsize=64)
def _build_legendre_bessel_exp_ops_cached(
    order: int,
    kind: str,
    tol_key: float,
    box_extent_key: float,
    param_key: float,
    dim: int = 3,
) -> LegendreBesselExpOperators:
    """Build and cache :class:`LegendreBesselExpOperators` for 1D, 2D, or 3D."""
    d = _check_taylor_dim(dim)
    p = int(order)
    pde_order = 4 if kind == "biharmonic" else 2
    n_gamma = pde_order
    kb = param_key * box_extent_key if kind == "yukawa" else 0.0
    sigma_b = kb * kb if kind == "yukawa" else 0.0

    basis = build_legendre_basis(p, pde_order=pde_order, sigma_b=sigma_b, dim=d)
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=d)
    n_lam = rule.n_lam
    n_modes = basis.n_modes
    ids_arr = np.asarray(basis.full_ids, dtype=np.int32)
    n_vec = np.arange(p + 1, dtype=np.int32)
    s2 = np.sqrt(2.0 * n_vec.astype(np.float64) + 1.0)
    is_bih = kind == "biharmonic"

    use_lz = d == 3 and kind in ("laplace", "biharmonic")

    if d == 1:
        # 1D Yukawa: n_m = 3 (Goertzel-Clenshaw compatible), channel 0 active
        n_m = 3
        n_ch_p = 2 * n_m
        r0 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64)
        for j in range(n_lam):
            e0, _ = legendre_exp_moments_1d(p, float(rule.s_decay[j]))
            r0[j, 0, :] = e0 @ basis.q_mat
        mode_pz = (basis.parities & 1).astype(np.int32)
        mode_channels = [[0] for _ in range(n_modes)]
        r1 = None
        lz_a: np.ndarray | None = None
    elif d == 2:
        # 2D Laplace/Yukawa: exact closed-form j_a(lam/2) * i_g(s/2)
        # Channels: m=0 (cs=0, even x, real) and m=1 (cs=0, odd x, imag); m=2 pad
        n_m = 3
        n_ch_p = 2 * n_m
        r0 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64)
        # (-i)^a real/imag sign:
        #   a even -> (-1)^(a//2) in channel 0
        #   a odd  -> -(-1)^((a-1)//2) in channel 1
        a_sign = np.where(
            (n_vec & 1) == 0,
            np.where(((n_vec >> 1) & 1) == 0, 1.0, -1.0),
            np.where((((n_vec - 1) >> 1) & 1) == 0, -1.0, 1.0),
        )
        full_a = ids_arr[:, 0]
        full_g = ids_arr[:, 1]
        for j in range(n_lam):
            lj = float(rule.lam[j])
            sj = float(rule.s_decay[j])
            ja = (
                s2
                * np.asarray(spherical_jn(n_vec, 0.5 * lj), dtype=np.float64)
                * a_sign
            )
            ig, _ = legendre_exp_moments_1d(p, sj)
            vec_full = ja[full_a] * ig[full_g]
            proj_j = vec_full @ basis.q_mat  # (n_modes,)
            even_x = (basis.parities & 1) == 0
            r0[j, 0, even_x] = proj_j[even_x]
            r0[j, 1, ~even_x] = proj_j[~even_x]
        mode_pz = ((basis.parities >> 1) & 1).astype(np.int32)
        mode_channels = [
            [0 if (int(basis.parities[mu]) & 1) == 0 else 1] for mu in range(n_modes)
        ]
        r1 = None
        lz_a = None
    else:
        # 3D: 1D-FFT-Bessel projection (L_z-decoupled O(n_lam p^2) for
        # Laplace/Biharmonic, parity-blocked 4-sector for Yukawa)
        if use_lz:
            lz_dec = build_legendre_lz_decoupling(p, pde_order=pde_order)
            proj_basis = lz_dec.psi_mat
            lz_a = lz_dec.a_mat
            n_m = p + 1
            mode_pz = lz_dec.mode_pz
            mode_channels = [
                [int(lz_dec.mode_cs[mu]) * n_m + int(lz_dec.mode_m[mu])]
                for mu in range(n_modes)
            ]
        else:
            proj_basis = basis.q_mat
            lz_a = None
            m_max = max(p, math.ceil(1.2 * float(np.max(rule.lam)) + 10))
            n_m = m_max + 1
            mode_pz = ((basis.parities >> 2) & 1).astype(np.int32)
            # Map each (px, py) parity sector to its disjoint Fourier channels
            sec_chs: dict[tuple[int, int], list[int]] = {
                (0, 0): list(range(0, n_m, 2)),
                (1, 1): [n_m + m for m in range(2, n_m, 2)],
                (1, 0): list(range(1, n_m, 2)),
                (0, 1): [n_m + m for m in range(1, n_m, 2)],
            }
            mode_channels = [
                sec_chs[
                    (int(basis.parities[mu]) & 1, (int(basis.parities[mu]) >> 1) & 1)
                ]
                for mu in range(n_modes)
            ]

        n_ch_p = 2 * n_m
        n_phi = 1
        while n_phi < 2 * n_m + 32:
            n_phi *= 2
        phi = np.arange(n_phi, dtype=np.float64) * (2.0 * math.pi / float(n_phi))
        c_phi = np.cos(phi)
        s_phi = np.sin(phi)

        ab_pairs = [(a, n - a) for n in range(p + 1) for a in range(n + 1)]
        ab_idx = {ab: i for i, ab in enumerate(ab_pairs)}
        n_ab = len(ab_pairs)
        ab_arr = np.asarray(ab_pairs, dtype=np.int32)
        full_ab = np.asarray(
            [ab_idx[(int(a), int(b))] for a, b, _ in ids_arr], dtype=np.int32
        )
        full_g = ids_arr[:, 2]
        ab_sum = ab_arr[:, 0] + ab_arr[:, 1]
        ab_sign = np.where(
            (ab_sum & 1) == 0,
            np.where(((ab_sum >> 1) & 1) == 0, 1.0, -1.0),
            np.where((((ab_sum - 1) >> 1) & 1) == 0, -1.0, 1.0),
        )

        r0 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64)
        r1 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64) if is_bih else None

        for j in range(n_lam):
            lj = float(rule.lam[j])
            sj = float(rule.s_decay[j])
            e0_z, e1_z = legendre_exp_moments_1d(p, sj, with_weighted=is_bih)
            ja = (
                np.asarray(
                    spherical_jn(n_vec[None, :], (0.5 * lj) * c_phi[:, None]),
                    dtype=np.float64,
                )
                * s2[None, :]
            )
            jb = (
                np.asarray(
                    spherical_jn(n_vec[None, :], (0.5 * lj) * s_phi[:, None]),
                    dtype=np.float64,
                )
                * s2[None, :]
            )
            b_phi = ja[:, ab_arr[:, 0]] * jb[:, ab_arr[:, 1]] * ab_sign[None, :]

            def _project_ring(
                z_mom: np.ndarray,
                out_ring: np.ndarray,
                b_mat: np.ndarray = b_phi,
            ) -> None:
                g_ab = np.zeros((n_ab, n_modes), dtype=np.float64)
                np.add.at(g_ab, full_ab, proj_basis * z_mom[full_g, None])
                f_phi = b_mat @ g_ab
                fft_c = np.fft.rfft(f_phi, axis=0) / float(n_phi)
                if use_lz:
                    for mu in range(n_modes):
                        ch = mode_channels[mu][0]
                        cs_i = ch // n_m
                        m_i = ch % n_m
                        if m_i == 0:
                            out_ring[ch, mu] = float(fft_c[0, mu].real)
                        elif cs_i == 0:
                            out_ring[ch, mu] = 2.0 * float(fft_c[m_i, mu].real)
                        else:
                            out_ring[ch, mu] = -2.0 * float(fft_c[m_i, mu].imag)
                else:
                    out_ring[0, :] = fft_c[0, :].real
                    out_ring[1:n_m, :] = 2.0 * fft_c[1:n_m, :].real
                    out_ring[n_m + 1 : 2 * n_m, :] = -2.0 * fft_c[1:n_m, :].imag

            _project_ring(e0_z, r0[j])
            if is_bih and e1_z is not None and r1 is not None:
                _project_ring(e1_z, r1[j])

    (
        w_ev0,
        w_od0,
        w_ev1,
        w_od1,
        idx_ev,
        idx_od,
        e2t_w0,
        e2t_w1,
        e2t_ch,
        e2t_pz_sgn,
    ) = _pack_bessel_t2e_e2t_tables(r0, r1, mode_pz, mode_channels, n_ch_p, n_modes)

    # Build verified sparse pre/post axis-swap (+ L_z transform) matrices
    pre_vals: list[np.ndarray | None] = []
    pre_cols: list[np.ndarray | None] = []
    post_vals: list[np.ndarray | None] = []
    post_cols: list[np.ndarray | None] = []

    if d == 1:
        pre_mats: list[np.ndarray | None] = [None]
        post_mats: list[np.ndarray | None] = [None]
    elif d == 2:
        w_y2x, _ = build_legendre_axis_swaps(
            p, pde_order=pde_order, sigma_b=sigma_b, dim=2
        )
        pre_mats = [None, w_y2x]
        post_mats = [None, w_y2x.T]
    else:
        w_z2y, w_z2x, _, _ = build_legendre_axis_swaps(
            p, pde_order=pde_order, sigma_b=sigma_b, dim=3
        )
        if use_lz and lz_a is not None:
            pre_mats = [lz_a.T, lz_a.T @ w_z2y, lz_a.T @ w_z2x]
            post_mats = [lz_a, w_z2y.T @ lz_a, w_z2x.T @ lz_a]
        else:
            pre_mats = [None, w_z2y, w_z2x]
            post_mats = [None, w_z2y.T, w_z2x.T]

    for ax, (pm, qm) in enumerate(zip(pre_mats, post_mats, strict=True)):
        if pm is None:
            pre_vals.append(None)
            pre_cols.append(None)
        else:
            pv, pc = pack_sparse_block_verified(
                pm,
                tol=1e-14,
                mode="relative",
                allow_dropped_columns=False,
                name=f"legendre_pre_ax{ax}",
            )
            pv.setflags(write=False)
            pc.setflags(write=False)
            pre_vals.append(pv)
            pre_cols.append(pc)
        if qm is None:
            post_vals.append(None)
            post_cols.append(None)
        else:
            qv, qc = pack_sparse_block_verified(
                qm,
                tol=1e-14,
                mode="relative",
                allow_dropped_columns=False,
                name=f"legendre_post_ax{ax}",
            )
            qv.setflags(write=False)
            qc.setflags(write=False)
            post_vals.append(qv)
            post_cols.append(qc)

    if d == 1:
        global_scale = 0.5 / float(param_key)
        monopole_const = 0.0
    elif d == 2:
        global_scale = 1.0 / (2.0 * math.pi)
        monopole_const = (
            rule.bih_const_c - math.log(float(box_extent_key))
            if kind == "laplace"
            else 0.0
        )
    elif kind in ("laplace", "yukawa"):
        global_scale = 1.0 / (4.0 * math.pi * box_extent_key)
        monopole_const = 0.0
    else:
        global_scale = -box_extent_key / (8.0 * math.pi)
        monopole_const = rule.bih_const_c

    for arr in (w_ev0, w_od0, idx_ev, idx_od, e2t_w0, e2t_ch, e2t_pz_sgn):
        arr.setflags(write=False)
    for arr_opt in (w_ev1, w_od1, e2t_w1):
        if arr_opt is not None:
            arr_opt.setflags(write=False)

    return LegendreBesselExpOperators(
        basis=basis,
        rule=rule,
        n_gamma=n_gamma,
        n_m=n_m,
        use_lz_decoupling=use_lz,
        w_ev0=w_ev0,
        w_od0=w_od0,
        w_ev1=w_ev1,
        w_od1=w_od1,
        idx_ev=idx_ev,
        idx_od=idx_od,
        e2t_w0=e2t_w0,
        e2t_w1=e2t_w1,
        e2t_ch=e2t_ch,
        e2t_pz_sgn=e2t_pz_sgn,
        pre_val_by_axis=tuple(pre_vals),
        pre_col_by_axis=tuple(pre_cols),
        post_val_by_axis=tuple(post_vals),
        post_col_by_axis=tuple(post_cols),
        global_scale=global_scale,
        monopole_b_norm=1.0,
        monopole_const=float(monopole_const),
        dim=d,
    )


def build_legendre_bessel_exp_operators(
    order: int,
    *,
    kind: str = "laplace",
    tol: float = 1e-9,
    box_extent: float = 1.0,
    kappa: float = 0.0,
    dim: int = 3,
) -> LegendreBesselExpOperators:
    """Return cached :class:`LegendreBesselExpOperators` for ``(order, kind,
    tol, box_extent, kappa, dim)``.
    """
    return _build_legendre_bessel_exp_ops_cached(
        int(order),
        kind,
        float(f"{float(tol):.6g}"),
        float(f"{float(box_extent):.12g}"),
        0.0 if abs(float(kappa)) < 1e-14 else float(f"{float(kappa):.10g}"),
        int(dim),
    )
