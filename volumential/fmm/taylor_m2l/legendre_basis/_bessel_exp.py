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


@dataclass(frozen=True)
class LegendreBesselExpOperators:
    """Compact well-conditioned Spherical Bessel / 1D-FFT-Bessel M2L operators."""

    basis: LegendreBasisSpec
    rule: TaylorQuadratureRule
    n_gamma: int
    n_m: int
    use_lz_decoupling: bool
    w_ev0: np.ndarray
    w_od0: np.ndarray
    w_ev1: np.ndarray | None
    w_od1: np.ndarray | None
    idx_ev: np.ndarray
    idx_od: np.ndarray
    e2t_w0: np.ndarray
    e2t_w1: np.ndarray | None
    e2t_ch: np.ndarray
    e2t_pz_sgn: np.ndarray
    pre_val_by_axis: tuple[np.ndarray | None, ...]
    pre_col_by_axis: tuple[np.ndarray | None, ...]
    post_val_by_axis: tuple[np.ndarray | None, ...]
    post_col_by_axis: tuple[np.ndarray | None, ...]
    global_scale: float
    monopole_b_norm: float
    monopole_const: float = 0.0
    dim: int = 3

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all Bessel operator tables stored in FP64."""
        total = sum(
            a.nbytes
            for a in (
                self.w_ev0,
                self.w_od0,
                self.idx_ev,
                self.idx_od,
                self.e2t_w0,
                self.e2t_ch,
                self.e2t_pz_sgn,
                self.w_ev1,
                self.w_od1,
                self.e2t_w1,
                *self.pre_val_by_axis,
                *self.pre_col_by_axis,
                *self.post_val_by_axis,
                *self.post_col_by_axis,
            )
            if a is not None
        )
        for ax in range(self.dim):
            total += sum(
                g[ax].nbytes
                for g in (
                    self.rule.phi_mode_by_axis,
                    self.rule.d1_step_by_axis,
                    self.rule.cu_step_by_axis,
                    self.rule.su_step_by_axis,
                    self.rule.cv_step_by_axis,
                    self.rule.sv_step_by_axis,
                )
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
    """Pack dense per-ring Bessel projections into compact T2E/E2T tables."""
    n_lam, is_bih = int(r0.shape[0]), (r1 is not None)
    ch_ev: list[list[int]] = [[] for _ in range(n_ch_p)]
    ch_od: list[list[int]] = [[] for _ in range(n_ch_p)]
    for mu in range(n_modes):
        dst = ch_od if int(mode_pz[mu]) != 0 else ch_ev
        for c in mode_channels[mu]:
            dst[c].append(mu)

    n_ev = max((len(lst) for lst in ch_ev), default=1)
    n_od = max((len(lst) for lst in ch_od), default=1)
    n_ev, n_od = max(n_ev, 1), max(n_od, 1)
    w_ev0 = np.zeros((n_ev, n_lam, n_ch_p), dtype=np.float64)
    w_od0 = np.zeros((n_od, n_lam, n_ch_p), dtype=np.float64)
    w_ev1 = np.zeros((n_ev, n_lam, n_ch_p), np.float64) if is_bih else None
    w_od1 = np.zeros((n_od, n_lam, n_ch_p), np.float64) if is_bih else None
    idx_ev = np.zeros((n_ev, n_ch_p), dtype=np.int32)
    idx_od = np.zeros((n_od, n_ch_p), dtype=np.int32)
    for c in range(n_ch_p):
        for k, mu in enumerate(ch_ev[c]):
            w_ev0[k, :, c], idx_ev[k, c] = r0[:, c, mu], mu
            if w_ev1 is not None and r1 is not None:
                w_ev1[k, :, c] = r1[:, c, mu]
        for k, mu in enumerate(ch_od[c]):
            w_od0[k, :, c], idx_od[k, c] = r0[:, c, mu], mu
            if w_od1 is not None and r1 is not None:
                w_od1[k, :, c] = r1[:, c, mu]

    n_pm = max(1, max((len(lst) for lst in mode_channels), default=1))
    e2t_w0 = np.zeros((n_pm, n_lam, n_modes), dtype=np.float64)
    e2t_w1 = np.zeros((n_pm, n_lam, n_modes), np.float64) if is_bih else None
    e2t_ch = np.zeros((n_pm, n_modes), dtype=np.int32)
    for mu in range(n_modes):
        for k, c in enumerate(mode_channels[mu]):
            e2t_w0[k, :, mu], e2t_ch[k, mu] = r0[:, c, mu], c
            if e2t_w1 is not None and r1 is not None:
                e2t_w1[k, :, mu] = r1[:, c, mu]
    e2t_pz = np.where(mode_pz != 0, -1.0, 1.0).astype(np.float64)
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
        np.ascontiguousarray(e2t_pz),
    )


def _neg_i_sign(deg: np.ndarray) -> np.ndarray:
    """Return real/imag sign of ``(-i)^deg``."""
    return np.where(
        (deg & 1) == 0,
        np.where(((deg >> 1) & 1) == 0, 1.0, -1.0),
        np.where((((deg - 1) >> 1) & 1) == 0, -1.0, 1.0),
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
    d, p = _check_taylor_dim(dim), int(order)
    is_bih = kind == "biharmonic"
    pde_ord = 4 if is_bih else 2
    kb = param_key * box_extent_key if kind == "yukawa" else 0.0
    sigma_b = kb * kb if kind == "yukawa" else 0.0
    basis = build_legendre_basis(p, pde_order=pde_ord, sigma_b=sigma_b, dim=d)
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=d)
    n_lam, n_modes = rule.n_lam, basis.n_modes
    ids_arr = np.asarray(basis.full_ids, dtype=np.int32)
    n_vec = np.arange(p + 1, dtype=np.int32)
    s2 = np.sqrt(2.0 * n_vec.astype(np.float64) + 1.0)
    use_lz = d == 3 and kind in ("laplace", "biharmonic")
    r1: np.ndarray | None = None
    lz_a: np.ndarray | None = None

    if d == 1:
        n_m = 3
        r0 = np.zeros((n_lam, 6, n_modes), dtype=np.float64)
        for j in range(n_lam):
            r0[j, 0, :] = (
                legendre_exp_moments_1d(p, float(rule.s_decay[j]))[0] @ basis.q_mat
            )
        mode_pz = (basis.parities & 1).astype(np.int32)
        mode_ch = [[0] for _ in range(n_modes)]
    elif d == 2:
        n_m = 3
        r0 = np.zeros((n_lam, 6, n_modes), dtype=np.float64)
        a_sign, ev_x = _neg_i_sign(n_vec), ((basis.parities & 1) == 0)
        for j in range(n_lam):
            ja = (
                s2
                * np.asarray(
                    spherical_jn(n_vec, 0.5 * float(rule.lam[j])), np.float64
                )
                * a_sign
            )
            ig = legendre_exp_moments_1d(p, float(rule.s_decay[j]))[0]
            proj_j = (ja[ids_arr[:, 0]] * ig[ids_arr[:, 1]]) @ basis.q_mat
            r0[j, 0, ev_x], r0[j, 1, ~ev_x] = proj_j[ev_x], proj_j[~ev_x]
        mode_pz = ((basis.parities >> 1) & 1).astype(np.int32)
        mode_ch = [
            [int((int(basis.parities[mu]) & 1) != 0)] for mu in range(n_modes)
        ]
    else:
        if use_lz:
            lz_dec = build_legendre_lz_decoupling(p, pde_order=pde_ord)
            proj_b, lz_a, n_m, mode_pz = (
                lz_dec.psi_mat,
                lz_dec.a_mat,
                p + 1,
                lz_dec.mode_pz,
            )
            mode_ch = [
                [int(lz_dec.mode_cs[mu]) * n_m + int(lz_dec.mode_m[mu])]
                for mu in range(n_modes)
            ]
        else:
            proj_b = basis.q_mat
            n_m = max(p, math.ceil(1.2 * float(np.max(rule.lam)) + 10)) + 1
            mode_pz = ((basis.parities >> 2) & 1).astype(np.int32)
            sec_chs = {
                (0, 0): list(range(0, n_m, 2)),
                (1, 1): [n_m + m for m in range(2, n_m, 2)],
                (1, 0): list(range(1, n_m, 2)),
                (0, 1): [n_m + m for m in range(1, n_m, 2)],
            }
            mode_ch = [
                sec_chs[
                    (int(basis.parities[mu]) & 1, (int(basis.parities[mu]) >> 1) & 1)
                ]
                for mu in range(n_modes)
            ]
        n_phi = 1
        while n_phi < 2 * n_m + 32:
            n_phi *= 2
        phi = np.arange(n_phi, dtype=np.float64) * (2.0 * math.pi / n_phi)
        c_phi, s_phi = np.cos(phi), np.sin(phi)
        ab_pairs = [(a, n - a) for n in range(p + 1) for a in range(n + 1)]
        ab_idx = {ab: i for i, ab in enumerate(ab_pairs)}
        ab_arr = np.asarray(ab_pairs, dtype=np.int32)
        full_ab = np.asarray(
            [ab_idx[(int(a), int(b))] for a, b, _ in ids_arr], np.int32
        )
        full_g, ab_sign = ids_arr[:, 2], _neg_i_sign(ab_arr[:, 0] + ab_arr[:, 1])
        r0 = np.zeros((n_lam, 2 * n_m, n_modes), dtype=np.float64)
        r1 = (
            np.zeros((n_lam, 2 * n_m, n_modes), dtype=np.float64) if is_bih else None
        )
        for j in range(n_lam):
            hl = 0.5 * float(rule.lam[j])
            e0_z, e1_z = legendre_exp_moments_1d(
                p, float(rule.s_decay[j]), with_weighted=is_bih
            )
            ja = (
                np.asarray(
                    spherical_jn(n_vec[None, :], hl * c_phi[:, None]), np.float64
                )
                * s2[None, :]
            )
            jb = (
                np.asarray(
                    spherical_jn(n_vec[None, :], hl * s_phi[:, None]), np.float64
                )
                * s2[None, :]
            )
            b_phi = ja[:, ab_arr[:, 0]] * jb[:, ab_arr[:, 1]] * ab_sign[None, :]
            for z_mom, out_r in (
                (e0_z, r0[j]),
                (e1_z, r1[j] if r1 is not None else None),
            ):
                if z_mom is None or out_r is None:
                    continue
                g_ab = np.zeros((len(ab_pairs), n_modes), dtype=np.float64)
                np.add.at(g_ab, full_ab, proj_b * z_mom[full_g, None])
                fft_c = np.fft.rfft(b_phi @ g_ab, axis=0) / float(n_phi)
                if use_lz:
                    for mu in range(n_modes):
                        ch = mode_ch[mu][0]
                        cs_i, m_i = divmod(ch, n_m)
                        if m_i == 0:
                            out_r[ch, mu] = float(fft_c[0, mu].real)
                        elif cs_i == 0:
                            out_r[ch, mu] = 2.0 * float(fft_c[m_i, mu].real)
                        else:
                            out_r[ch, mu] = -2.0 * float(fft_c[m_i, mu].imag)
                else:
                    out_r[0, :] = fft_c[0, :].real
                    out_r[1:n_m, :] = 2.0 * fft_c[1:n_m, :].real
                    out_r[n_m + 1 : 2 * n_m, :] = -2.0 * fft_c[1:n_m, :].imag

    packed = _pack_bessel_t2e_e2t_tables(r0, r1, mode_pz, mode_ch, 2 * n_m, n_modes)
    if d == 1:
        pre_m: list[np.ndarray | None] = [None]
        post_m: list[np.ndarray | None] = [None]
    elif d == 2:
        w_y2x, _ = build_legendre_axis_swaps(
            p, pde_order=pde_ord, sigma_b=sigma_b, dim=2
        )
        pre_m, post_m = [None, w_y2x], [None, w_y2x.T]
    else:
        w_z2y, w_z2x, _, _ = build_legendre_axis_swaps(
            p, pde_order=pde_ord, sigma_b=sigma_b, dim=3
        )
        if use_lz and lz_a is not None:
            pre_m = [lz_a.T, lz_a.T @ w_z2y, lz_a.T @ w_z2x]
            post_m = [lz_a, w_z2y.T @ lz_a, w_z2x.T @ lz_a]
        else:
            pre_m, post_m = [None, w_z2y, w_z2x], [None, w_z2y.T, w_z2x.T]

    def _pk_opt(
        m: np.ndarray | None, nm: str
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if m is None:
            return None, None
        v, c = pack_sparse_block_verified(
            m, tol=1e-14, mode="relative", allow_dropped_columns=False, name=nm
        )
        v.setflags(write=False)
        c.setflags(write=False)
        return v, c

    pre_p = [_pk_opt(m, f"legendre_pre_ax{i}") for i, m in enumerate(pre_m)]
    post_p = [_pk_opt(m, f"legendre_post_ax{i}") for i, m in enumerate(post_m)]
    for arr in packed:
        if arr is not None:
            arr.setflags(write=False)

    if d == 1:
        g_scale, mono_c = 0.5 / float(param_key), 0.0
    elif d == 2:
        g_scale = 1.0 / (2.0 * math.pi)
        mono_c = (
            rule.bih_const_c - math.log(float(box_extent_key))
            if kind == "laplace"
            else 0.0
        )
    elif kind in ("laplace", "yukawa"):
        g_scale, mono_c = 1.0 / (4.0 * math.pi * box_extent_key), 0.0
    else:
        g_scale, mono_c = -box_extent_key / (8.0 * math.pi), rule.bih_const_c

    return LegendreBesselExpOperators(
        basis=basis,
        rule=rule,
        n_gamma=pde_ord,
        n_m=n_m,
        use_lz_decoupling=use_lz,
        w_ev0=packed[0],
        w_od0=packed[1],
        w_ev1=packed[2],
        w_od1=packed[3],
        idx_ev=packed[4],
        idx_od=packed[5],
        e2t_w0=packed[6],
        e2t_w1=packed[7],
        e2t_ch=packed[8],
        e2t_pz_sgn=packed[9],
        pre_val_by_axis=tuple(x[0] for x in pre_p),
        pre_col_by_axis=tuple(x[1] for x in pre_p),
        post_val_by_axis=tuple(x[0] for x in post_p),
        post_col_by_axis=tuple(x[1] for x in post_p),
        global_scale=g_scale,
        monopole_b_norm=1.0,
        monopole_const=float(mono_c),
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
    """Return cached :class:`LegendreBesselExpOperators`."""
    return _build_legendre_bessel_exp_ops_cached(
        int(order),
        kind,
        float(f"{float(tol):.6g}"),
        float(f"{float(box_extent):.12g}"),
        0.0 if abs(float(kappa)) < 1e-14 else float(f"{float(kappa):.10g}"),
        int(dim),
    )
