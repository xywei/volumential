# SPDX-License-Identifier: MIT
"""Symbolic degree-block monomial plane-wave exponential M2L operators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.fmm.taylor_m2l.basis import (
    TaylorBasisSpec,
    build_taylor_axis_swaps,
    build_taylor_basis,
    equilibrate_operator_pair_verified,
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.operators._quadrature import (
    TaylorQuadratureRule,
    build_taylor_quadrature,
)


@lru_cache(maxsize=64)
def _monomial_trig_fourier_coeffs(alpha: int, beta: int) -> dict[int, float]:
    """Expand ``(-i)^(alpha+beta) (cos phi)^alpha (sin phi)^beta`` into Fourier."""
    d = alpha + beta
    poly: dict[int, complex] = {0: 1.0 + 0.0j}
    for _ in range(alpha):
        nxt: dict[int, complex] = {}
        for m, v in poly.items():
            nxt[m + 1] = nxt.get(m + 1, 0.0j) + 0.5 * v
            nxt[m - 1] = nxt.get(m - 1, 0.0j) + 0.5 * v
        poly = nxt
    for _ in range(beta):
        nxt = {}
        for m, v in poly.items():
            nxt[m + 1] = nxt.get(m + 1, 0.0j) - 0.5j * v
            nxt[m - 1] = nxt.get(m - 1, 0.0j) + 0.5j * v
        poly = nxt
    prefac = ((-1j) ** d) * (-1j if (d & 1) else 1.0)
    out: dict[int, float] = {}
    for m in range(d + 1):
        c_p = poly.get(m, 0.0j) * prefac
        c_n = poly.get(-m, 0.0j) * prefac
        if m == 0:
            if abs(val := float(c_p.real)) > 1e-15:
                out[0] = val
        else:
            if abs(a_m := float((c_p + c_n).real)) > 1e-15:
                out[2 * m - 1] = a_m
            if abs(b_m := float((1j * (c_p - c_n)).real)) > 1e-15:
                out[2 * m] = b_m
    return out


@dataclass(frozen=True)
class MonomialExpOperators:
    """Compact register-resident ``monomial_exp`` operator tables for one level."""

    basis: TaylorBasisSpec
    rule: TaylorQuadratureRule
    n_gamma: int
    n_ch: int
    n_m: int
    n_rad_slots: int
    c2f_val: np.ndarray
    c2f_col: np.ndarray
    f2c_val: np.ndarray
    f2c_col: np.ndarray
    lam_rho: np.ndarray
    s_rho: np.ndarray
    rad_weights: np.ndarray
    ch_m: np.ndarray
    ch_is_imag: np.ndarray
    az_step_by_axis: tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...
    ]
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray
    global_scale: float
    monopole_b_norm: float
    monopole_const: float = 0.0
    dim: int = 3
    helmholtz_prop_rule: Any | None = None

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all operator tables stored in FP64."""
        total = sum(
            arr.nbytes
            for arr in (
                self.c2f_val,
                self.c2f_col,
                self.f2c_val,
                self.f2c_col,
                self.lam_rho,
                self.s_rho,
                self.rad_weights,
                self.ch_m,
                self.ch_is_imag,
                self.swap_z2y_val,
                self.swap_z2y_col,
                self.swap_z2x_val,
                self.swap_z2x_col,
                self.swap_y2z_t_val,
                self.swap_y2z_t_col,
                self.swap_x2z_t_val,
                self.swap_x2z_t_col,
            )
        )
        for ax in range(self.dim):
            total += sum(
                grp[ax].nbytes
                for grp in (
                    self.rule.phi_mode_by_axis,
                    self.rule.d1_step_by_axis,
                    self.rule.cu_step_by_axis,
                    self.rule.su_step_by_axis,
                    self.rule.cv_step_by_axis,
                    self.rule.sv_step_by_axis,
                )
            )
        if self.helmholtz_prop_rule is not None:
            total += int(self.helmholtz_prop_rule.table_bytes_f64)
        return int(total)


@lru_cache(maxsize=64)
def _build_monomial_exp_ops_cached(
    order: int,
    kind: str,
    tol_key: float,
    box_extent_key: float,
    param_key: float,
    dim: int = 3,
) -> MonomialExpOperators:
    """Build and cache dimension-generic :class:`MonomialExpOperators`."""
    d, p = int(dim), int(order)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    pde_ord = 4 if kind in ("biharmonic", "biharmonic_smooth", "laplace_2ch") else 2
    kb = param_key * box_extent_key if kind in ("yukawa", "helmholtz") else 0.0
    sigma_b = (
        kb * kb if kind == "yukawa" else (-(kb * kb) if kind == "helmholtz" else 0.0)
    )
    basis = build_taylor_basis(p, pde_order=pde_ord, sigma_b=sigma_b, dim=d)
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=d)
    prop_rule: Any | None = None
    if kind == "helmholtz":
        from volumential.fmm.taylor_m2l._helmholtz_exp import (
            build_helmholtz_prop_quadrature,
        )

        prop_rule = build_helmholtz_prop_quadrature(tol_key, kb, dim=d)

    if d == 3:
        n_ch, n_m, n_rad = 2 * p + 1, p + 1, (p // 2) + 1
        c2f_dense = np.zeros((pde_ord * n_rad * 2 * n_m, basis.n_modes), np.float64)
        for mu, (a, b, g) in enumerate(basis.comp_ids):
            bn = float(basis.b_norms[mu])
            for ch, val in _monomial_trig_fourier_coeffs(a, b).items():
                m, cs = (
                    (0, 0)
                    if ch == 0
                    else (((ch + 1) // 2, 0) if (ch & 1) else (ch // 2, 1))
                )
                r_rev = n_rad - 1 - ((a + b - m) // 2)
                c2f_dense[(((g * n_rad + r_rev) * 2) + cs) * n_m + m, mu] += bn * val
        ch_m = np.asarray([(c + 1) // 2 for c in range(n_ch)], dtype=np.int32)
    else:
        n_m, n_ch, n_rad = 3, 6, ((p // 2) + 1 if d == 2 else 1)
        c2f_dense = np.zeros((pde_ord * n_rad * 2 * n_m, basis.n_modes), np.float64)
        if d == 2:
            for mu, (a, g) in enumerate(basis.comp_ids):
                r, m = a // 2, a & 1
                val = (1.0 if (r & 1) == 0 else -1.0) * (-1.0 if m == 1 else 1.0)
                sl = (((g * n_rad + (n_rad - 1 - r)) * 2) * n_m) + m
                c2f_dense[sl, mu] = float(basis.b_norms[mu]) * val
        else:
            for mu, (g,) in enumerate(basis.comp_ids):
                c2f_dense[(g * n_rad * 2) * n_m, mu] = float(basis.b_norms[mu])
        ch_m = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int32)
    ch_is_imag = (ch_m & 1).astype(np.int32)

    lam_rho = np.ascontiguousarray(basis.rho * rule.lam, dtype=np.float64)
    s_rho = np.ascontiguousarray(basis.rho * rule.s_decay, dtype=np.float64)
    slot_degs = np.array(
        [
            g_i + m_i + 2 * (n_rad - 1 - r_rev)
            for g_i in range(pde_ord)
            for r_rev in range(n_rad)
            for _ in range(2)
            for m_i in range(n_m)
        ],
        dtype=np.int32,
    )
    active = np.flatnonzero(
        (np.linalg.norm(c2f_dense, axis=1) > 0.0) & (slot_degs > 0)
    )
    rad_exp = 0
    if active.size > 0 and p >= 6 and kind != "helmholtz":
        b_proxy = np.empty((rule.n_lam, active.size), dtype=np.float64)
        for ia, sl in enumerate(active):
            rem = int(sl)
            m_i, rem = rem % n_m, rem // (2 * n_m)
            r_rev, g_i = rem % n_rad, rem // n_rad
            b_proxy[:, ia] = (lam_rho ** (m_i + 2 * (n_rad - 1 - r_rev))) * (
                s_rho**g_i
            )
        _, _, d_eq = equilibrate_operator_pair_verified(
            b_proxy, c2f_dense[active, :], radix2=True, name="monomial_exp_rad_c2f"
        )
        valid = d_eq > 0.0
        if np.any(valid):
            rad_exp = max(
                -8,
                min(
                    8,
                    int(
                        np.rint(
                            np.median(
                                np.log2(d_eq[valid]) / slot_degs[active[valid]]
                            )
                        )
                    ),
                ),
            )
    if rad_exp != 0:
        alpha_r = math.ldexp(1.0, rad_exp)
        inv_p = np.array(
            [math.ldexp(1.0, -rad_exp * k) for k in range(int(slot_degs.max()) + 1)],
            dtype=np.float64,
        )
        c2f_dense = c2f_dense * inv_p[slot_degs][:, None]
        lam_rho = np.ascontiguousarray(lam_rho * alpha_r, dtype=np.float64)
        s_rho = np.ascontiguousarray(s_rho * alpha_r, dtype=np.float64)

    c2f_val, c2f_col = pack_sparse_block_verified(
        c2f_dense,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="c2f",
    )
    f2c_val, f2c_col = pack_sparse_block_verified(
        c2f_dense.T,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="f2c",
    )

    az_steps: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    m_f = ch_m.astype(np.float64)
    for ax in range(d):
        h_arr, n_lam = rule.ring_counts_by_axis[ax], rule.n_lam
        if d < 3:
            c0 = np.ones((n_lam, n_ch), np.float64)
            s0 = np.zeros((n_lam, n_ch), np.float64)
            cd, sd = c0.copy(), s0.copy()
        else:
            dphi = (math.pi / h_arr.astype(np.float64))[:, None] * m_f[None, :]
            c0, s0 = np.cos(0.5 * dphi), np.sin(0.5 * dphi)
            cd, sd = np.cos(dphi), np.sin(dphi)
        for arr in (c0, s0, cd, sd):
            arr.setflags(write=False)
        az_steps.append((c0, s0, cd, sd))

    dv, dc = np.zeros((1, 1), np.float64), np.zeros((1, 1), np.int32)

    def _pk(m: np.ndarray, nm: str) -> tuple[np.ndarray, np.ndarray]:
        return pack_sparse_block_verified(
            m, tol=1e-14, mode="relative", allow_dropped_columns=False, name=nm
        )

    if d == 3:
        w_z2y, w_z2x, _, _ = build_taylor_axis_swaps(
            p, pde_order=pde_ord, sigma_b=sigma_b, dim=3
        )
        sw = (
            *_pk(w_z2y, "swap_z2y"),
            *_pk(w_z2x, "swap_z2x"),
            *_pk(w_z2y.T, "swap_y2z_t"),
            *_pk(w_z2x.T, "swap_x2z_t"),
        )
    elif d == 2:
        w_y2x, _ = build_taylor_axis_swaps(
            p, pde_order=pde_ord, sigma_b=sigma_b, dim=2
        )
        sw = (
            *_pk(w_y2x, "swap_y2x"),
            dv.copy(),
            dc.copy(),
            *_pk(w_y2x.T, "swap_x2y_t"),
            dv.copy(),
            dc.copy(),
        )
    else:
        sw = tuple(x.copy() for _ in range(4) for x in (dv, dc))

    if d == 1:
        g_scale, mono_c = 0.5 / float(param_key), 0.0
    elif d == 2:
        g_scale = 1.0 / (2.0 * math.pi)
        mono_c = (
            rule.bih_const_c - math.log(float(box_extent_key))
            if kind == "laplace"
            else 0.0
        )
    elif kind in ("laplace", "yukawa", "helmholtz"):
        g_scale, mono_c = 1.0 / (4.0 * math.pi * box_extent_key), 0.0
    else:
        g_scale, mono_c = -box_extent_key / (8.0 * math.pi), rule.bih_const_c

    for arr in (
        c2f_val,
        c2f_col,
        f2c_val,
        f2c_col,
        lam_rho,
        s_rho,
        ch_m,
        ch_is_imag,
        *sw,
    ):
        arr.setflags(write=False)

    return MonomialExpOperators(
        basis=basis,
        rule=rule,
        n_gamma=pde_ord,
        n_ch=n_ch,
        n_m=n_m,
        n_rad_slots=n_rad,
        c2f_val=c2f_val,
        c2f_col=c2f_col,
        f2c_val=f2c_val,
        f2c_col=f2c_col,
        lam_rho=lam_rho,
        s_rho=s_rho,
        rad_weights=rule.rad_weights,
        ch_m=ch_m,
        ch_is_imag=ch_is_imag,
        az_step_by_axis=tuple(az_steps),
        swap_z2y_val=sw[0],
        swap_z2y_col=sw[1],
        swap_z2x_val=sw[2],
        swap_z2x_col=sw[3],
        swap_y2z_t_val=sw[4],
        swap_y2z_t_col=sw[5],
        swap_x2z_t_val=sw[6],
        swap_x2z_t_col=sw[7],
        global_scale=g_scale,
        monopole_b_norm=float(basis.b_norms[0]),
        monopole_const=float(mono_c),
        dim=d,
        helmholtz_prop_rule=prop_rule,
    )


def build_monomial_exp_operators(
    order: int,
    *,
    kind: str = "laplace",
    tol: float = 1e-9,
    box_extent: float = 1.0,
    kappa: float = 0.0,
    dim: int = 3,
) -> MonomialExpOperators:
    """Return cached :class:`MonomialExpOperators`."""
    kf = float(kappa)
    k_key = (
        kf
        if kind == "helmholtz"
        else (0.0 if abs(kf) < 1e-14 else float(f"{kf:.10g}"))
    )
    return _build_monomial_exp_ops_cached(
        int(order),
        kind,
        float(f"{float(tol):.6g}"),
        float(f"{float(box_extent):.12g}"),
        k_key,
        int(dim),
    )
