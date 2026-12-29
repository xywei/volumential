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
    """Expand ``(-i)^(alpha+beta) (cos phi)^alpha (sin phi)^beta`` into real Fourier
    channels.

    Channel indexing:
    - ``0`` -> ``1``
    - ``2*m - 1`` -> ``cos(m*phi)`` (``m >= 1``)
    - ``2*m`` -> ``sin(m*phi)`` (``m >= 1``)

    For even ``d = alpha + beta`` the result is the real part; for odd ``d``
    the result is the imaginary part (i.e. divided by ``i``).
    Zero special functions: computed purely by 1D Laurent polynomial convolution.
    """
    d = alpha + beta
    # Polynomial in z = e^{i phi} represented as dict: exponent m -> complex coeff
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

    # Multiply by (-i)^d, and if d is odd divide by i to extract imaginary coeff
    prefac = ((-1j) ** d) * (-1j if (d & 1) else 1.0)
    out: dict[int, float] = {}
    for m in range(d + 1):
        c_pos = poly.get(m, 0.0j) * prefac
        c_neg = poly.get(-m, 0.0j) * prefac
        if m == 0:
            val = float(c_pos.real)
            if abs(val) > 1e-15:
                out[0] = val
        else:
            # c_pos e^{im phi} + c_neg e^{-im phi} = (c_pos + c_neg) cos(m phi) +
            # i*(c_pos - c_neg) sin(m phi)
            a_m = float((c_pos + c_neg).real)
            b_m = float((1j * (c_pos - c_neg)).real)
            if abs(a_m) > 1e-15:
                out[2 * m - 1] = a_m
            if abs(b_m) > 1e-15:
                out[2 * m] = b_m
    return out


@dataclass(frozen=True)
class MonomialExpOperators:
    """Compact register-resident ``monomial_exp`` operator tables for one level.

    Notice that NO dense ``(N_lam, k_rad, n_ch)`` radial tables, NO dense
    ``(n_ch, n_exp)`` azimuthal tables, and NO ``98 x n_exp`` shift tables are
    stored — all radial Horner powers, azimuthal angle-addition recurrences,
    and 3D separable E2E shifts are evaluated in registers!
    """

    basis: TaylorBasisSpec
    rule: TaylorQuadratureRule
    n_gamma: int
    n_ch: int
    n_m: int
    n_rad_slots: int
    # Packed sparse Cartesian-to-Fourier transform: (k_c2f, n_f_slots),
    # n_f_slots = n_gamma * n_rad_slots * 2 * n_m (planar cos/sin, descending r)
    c2f_val: np.ndarray
    c2f_col: np.ndarray
    # Packed sparse Fourier-to-Cartesian adjoint: (k_f2c, n_modes)
    f2c_val: np.ndarray
    f2c_col: np.ndarray
    # Tiny 1D radial arrays for register Horner evaluation: (N_lam,)
    lam_rho: np.ndarray
    s_rho: np.ndarray
    rad_weights: np.ndarray
    # Per-channel harmonic degree m = (c + 1) // 2 and odd/imag flag: (n_ch,)
    ch_m: np.ndarray
    ch_is_imag: np.ndarray
    # E2T azimuthal uniform-ring step scalars per axis: (N_lam, n_ch) each
    az_step_by_axis: tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...
    ]
    # Packed sparse Cartesian axis swaps (W_z2y/W_y2x, W_z2x, W_z2y.T/W_y2x.T,
    # W_z2x.T)
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray
    # Global physical prefactor (e.g. 1/(4*pi*b) in 3D, 1/(2*pi) in 2D)
    global_scale: float
    # Index-0 monopole b_norm (for 3D Biharmonic or 2D Laplace C_const)
    monopole_b_norm: float
    # Dimensionless constant C_const added to monopole (0,...,0) mode
    monopole_const: float = 0.0
    dim: int = 3
    # Optional Helmholtz propagating-band Weyl quadrature rule (2D/3D)
    helmholtz_prop_rule: Any | None = None

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all operator tables stored in FP64."""
        total = (
            self.c2f_val.nbytes
            + self.c2f_col.nbytes
            + self.f2c_val.nbytes
            + self.f2c_col.nbytes
            + self.lam_rho.nbytes
            + self.s_rho.nbytes
            + self.rad_weights.nbytes
            + self.ch_m.nbytes
            + self.ch_is_imag.nbytes
            + self.swap_z2y_val.nbytes
            + self.swap_z2y_col.nbytes
            + self.swap_z2x_val.nbytes
            + self.swap_z2x_col.nbytes
            + self.swap_y2z_t_val.nbytes
            + self.swap_y2z_t_col.nbytes
            + self.swap_x2z_t_val.nbytes
            + self.swap_x2z_t_col.nbytes
        )
        for ax in range(self.dim):
            total += (
                self.rule.phi_mode_by_axis[ax].nbytes
                + self.rule.d1_step_by_axis[ax].nbytes
                + self.rule.cu_step_by_axis[ax].nbytes
                + self.rule.su_step_by_axis[ax].nbytes
                + self.rule.cv_step_by_axis[ax].nbytes
                + self.rule.sv_step_by_axis[ax].nbytes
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
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    p = int(order)
    pde_order = (
        4 if kind in ("biharmonic", "biharmonic_smooth", "laplace_2ch") else 2
    )
    n_gamma = pde_order
    kb = param_key * box_extent_key if kind in ("yukawa", "helmholtz") else 0.0
    if kind == "yukawa":
        sigma_b = kb * kb
    elif kind == "helmholtz":
        sigma_b = -(kb * kb)
    else:
        sigma_b = 0.0

    basis = build_taylor_basis(p, pde_order=pde_order, sigma_b=sigma_b, dim=d)
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=d)
    prop_rule: Any | None = None
    if kind == "helmholtz":
        from volumential.fmm.taylor_m2l._helmholtz_exp import (
            build_helmholtz_prop_quadrature,
        )

        prop_rule = build_helmholtz_prop_quadrature(tol_key, kb, dim=d)

    if d == 3:
        n_ch = 2 * p + 1
        n_m = p + 1
        n_rad_slots = (p // 2) + 1
        n_f_slots = n_gamma * n_rad_slots * 2 * n_m

        c2f_dense = np.zeros((n_f_slots, basis.n_modes), dtype=np.float64)
        for mu, (a, b, g) in enumerate(basis.comp_ids):
            deg_xy = a + b
            trig = _monomial_trig_fourier_coeffs(a, b)
            bn = float(basis.b_norms[mu])
            for ch, val in trig.items():
                if ch == 0:
                    m = 0
                    cs = 0
                elif ch & 1:
                    m = (ch + 1) // 2
                    cs = 0
                else:
                    m = ch // 2
                    cs = 1
                r = (deg_xy - m) // 2
                r_rev = n_rad_slots - 1 - r
                slot = (((g * n_rad_slots + r_rev) * 2) + cs) * n_m + m
                c2f_dense[slot, mu] += bn * val
        ch_m = np.asarray([(c + 1) // 2 for c in range(n_ch)], dtype=np.int32)
        ch_is_imag = (ch_m & 1).astype(np.int32)
    elif d == 2:
        # Pure 1D radial Horner in 2D: m=0 (even a=2r, real), m=1 (odd a=2r+1,
        # imag), m=2 (zero padding slot for Goertzel-Clenshaw compatibility).
        n_m = 3
        n_ch = 2 * n_m
        n_rad_slots = (p // 2) + 1
        n_f_slots = n_gamma * n_rad_slots * 2 * n_m

        c2f_dense = np.zeros((n_f_slots, basis.n_modes), dtype=np.float64)
        for mu, (a, g) in enumerate(basis.comp_ids):
            r = a // 2
            m = a & 1
            val = (1.0 if (r & 1) == 0 else -1.0) * (-1.0 if m == 1 else 1.0)
            r_rev = n_rad_slots - 1 - r
            slot = (((g * n_rad_slots + r_rev) * 2) + 0) * n_m + m
            c2f_dense[slot, mu] = float(basis.b_norms[mu]) * val
        ch_m = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int32)
        ch_is_imag = (ch_m & 1).astype(np.int32)
    else:
        # 1D exact 1-node exponential M2L for Yukawa (lam=0, s=kb).
        n_m = 3
        n_ch = 2 * n_m
        n_rad_slots = 1
        n_f_slots = n_gamma * n_rad_slots * 2 * n_m

        c2f_dense = np.zeros((n_f_slots, basis.n_modes), dtype=np.float64)
        for mu, (g,) in enumerate(basis.comp_ids):
            slot = (((g * n_rad_slots + 0) * 2) + 0) * n_m + 0
            c2f_dense[slot, mu] = float(basis.b_norms[mu])
        ch_m = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int32)
        ch_is_imag = (ch_m & 1).astype(np.int32)

    # Exact radix-2 diagonal equilibration between radial monomial powers
    # (lam_rho^deg) and c2f_dense (b_norms ~ 1/p!). Choosing a uniform power-of-2
    # scale alpha = 2^(-k) scales lam_rho -> alpha * lam_rho, s_rho -> alpha * s_rho,
    # and c2f_dense[slot] -> alpha^(-deg_slot) * c2f_dense[slot] bitwise exactly
    # with zero extra runtime FLOPs while slashing c2f dynamic range by >10^15
    # at high p (e.g. p=24: 1.5e22 -> ~1e6).
    lam_rho_raw = np.ascontiguousarray(basis.rho * rule.lam, dtype=np.float64)
    s_rho_raw = np.ascontiguousarray(basis.rho * rule.s_decay, dtype=np.float64)
    slot_degs = np.zeros(n_f_slots, dtype=np.int32)
    for g_i in range(n_gamma):
        for r_rev_i in range(n_rad_slots):
            r_i = n_rad_slots - 1 - r_rev_i
            for cs_i in range(2):
                for m_i in range(n_m):
                    sl = (((g_i * n_rad_slots + r_rev_i) * 2) + cs_i) * n_m + m_i
                    slot_degs[sl] = g_i + m_i + 2 * r_i

    # Build compact radial norm proxy (1 per slot) for equilibrate_operator_pair
    active_slots = np.flatnonzero(
        (np.linalg.norm(c2f_dense, axis=1) > 0.0) & (slot_degs > 0)
    )
    rad_scale_exp = 0
    # Propagating Helmholtz Weyl quadrature shares c2f_val directly with unscaled
    # (rho * k_x, rho * k_y, rho * k_z), so keep rad_scale_exp == 0 for Helmholtz.
    if active_slots.size > 0 and p >= 6 and kind != "helmholtz":
        b_rad_proxy = np.zeros((rule.n_lam, active_slots.size), dtype=np.float64)
        for idx_a, sl in enumerate(active_slots):
            rem = int(sl)
            m_i = rem % n_m
            rem //= n_m
            rem //= 2
            r_rev_i = rem % n_rad_slots
            g_i = rem // n_rad_slots
            r_i = n_rad_slots - 1 - r_rev_i
            xy_deg = m_i + 2 * r_i
            b_rad_proxy[:, idx_a] = (lam_rho_raw**xy_deg) * (s_rho_raw**g_i)
        _, _, d_eq = equilibrate_operator_pair_verified(
            b_rad_proxy,
            c2f_dense[active_slots, :],
            radix2=True,
            name="monomial_exp_rad_c2f",
        )
        valid_eq = d_eq > 0.0
        if np.any(valid_eq):
            per_deg_exp = np.log2(d_eq[valid_eq]) / slot_degs[active_slots[valid_eq]]
            rad_scale_exp = int(np.rint(np.median(per_deg_exp)))
            # Keep scaling within a conservative radix-2 band
            rad_scale_exp = max(-8, min(8, rad_scale_exp))

    if rad_scale_exp != 0:
        alpha_rad = math.ldexp(1.0, rad_scale_exp)
        max_slot_deg = int(np.max(slot_degs)) if slot_degs.size > 0 else 0
        inv_alpha_pows = np.array(
            [
                math.ldexp(1.0, -rad_scale_exp * deg)
                for deg in range(max_slot_deg + 1)
            ],
            dtype=np.float64,
        )
        c2f_dense = c2f_dense * inv_alpha_pows[slot_degs][:, None]
        lam_rho = np.ascontiguousarray(lam_rho_raw * alpha_rad, dtype=np.float64)
        s_rho = np.ascontiguousarray(s_rho_raw * alpha_rad, dtype=np.float64)
    else:
        lam_rho = lam_rho_raw
        s_rho = s_rho_raw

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
    for ax in range(d):
        h_arr = rule.ring_counts_by_axis[ax]
        n_lam = rule.n_lam
        c0 = np.empty((n_lam, n_ch), dtype=np.float64)
        s0 = np.empty((n_lam, n_ch), dtype=np.float64)
        cd = np.empty((n_lam, n_ch), dtype=np.float64)
        sd = np.empty((n_lam, n_ch), dtype=np.float64)
        if d < 3:
            c0.fill(1.0)
            s0.fill(0.0)
            cd.fill(1.0)
            sd.fill(0.0)
        else:
            m_f = ch_m.astype(np.float64)
            for k in range(n_lam):
                dphi = math.pi / float(h_arr[k])
                phi0 = 0.5 * dphi
                c0[k] = np.cos(m_f * phi0)
                s0[k] = np.sin(m_f * phi0)
                cd[k] = np.cos(m_f * dphi)
                sd[k] = np.sin(m_f * dphi)
        for arr in (c0, s0, cd, sd):
            arr.setflags(write=False)
        az_steps.append((c0, s0, cd, sd))

    dummy_v = np.zeros((1, 1), dtype=np.float64)
    dummy_c = np.zeros((1, 1), dtype=np.int32)
    if d == 3:
        w_z2y, w_z2x, _, _ = build_taylor_axis_swaps(
            p, pde_order=pde_order, sigma_b=sigma_b, dim=3
        )
        sw_z2y_v, sw_z2y_c = pack_sparse_block_verified(
            w_z2y,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="swap_z2y",
        )
        sw_z2x_v, sw_z2x_c = pack_sparse_block_verified(
            w_z2x,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="swap_z2x",
        )
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_verified(
            w_z2y.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="swap_y2z_t",
        )
        sw_x2z_tv, sw_x2z_tc = pack_sparse_block_verified(
            w_z2x.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="swap_x2z_t",
        )
    elif d == 2:
        w_y2x, _ = build_taylor_axis_swaps(
            p, pde_order=pde_order, sigma_b=sigma_b, dim=2
        )
        sw_z2y_v, sw_z2y_c = pack_sparse_block_verified(
            w_y2x,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="swap_y2x",
        )
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_verified(
            w_y2x.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="swap_x2y_t",
        )
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()
    else:
        sw_z2y_v, sw_z2y_c = dummy_v.copy(), dummy_c.copy()
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_y2z_tv, sw_y2z_tc = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()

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
    elif kind in ("laplace", "yukawa", "helmholtz"):
        global_scale = 1.0 / (4.0 * math.pi * box_extent_key)
        monopole_const = 0.0
    else:
        global_scale = -box_extent_key / (8.0 * math.pi)
        monopole_const = rule.bih_const_c

    for arr in (
        c2f_val,
        c2f_col,
        f2c_val,
        f2c_col,
        lam_rho,
        s_rho,
        ch_m,
        ch_is_imag,
        sw_z2y_v,
        sw_z2y_c,
        sw_z2x_v,
        sw_z2x_c,
        sw_y2z_tv,
        sw_y2z_tc,
        sw_x2z_tv,
        sw_x2z_tc,
    ):
        arr.setflags(write=False)

    return MonomialExpOperators(
        basis=basis,
        rule=rule,
        n_gamma=n_gamma,
        n_ch=n_ch,
        n_m=n_m,
        n_rad_slots=n_rad_slots,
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
        swap_z2y_val=sw_z2y_v,
        swap_z2y_col=sw_z2y_c,
        swap_z2x_val=sw_z2x_v,
        swap_z2x_col=sw_z2x_c,
        swap_y2z_t_val=sw_y2z_tv,
        swap_y2z_t_col=sw_y2z_tc,
        swap_x2z_t_val=sw_x2z_tv,
        swap_x2z_t_col=sw_x2z_tc,
        global_scale=global_scale,
        monopole_b_norm=float(basis.b_norms[0]),
        monopole_const=float(monopole_const),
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
    """Return cached :class:`MonomialExpOperators` for ``(order, kind, tol,
    box_extent, kappa, dim)``.
    """
    kappa_f = float(kappa)
    kappa_key = (
        kappa_f
        if kind == "helmholtz"
        else (0.0 if abs(kappa_f) < 1e-14 else float(f"{kappa_f:.10g}"))
    )
    return _build_monomial_exp_ops_cached(
        int(order),
        kind,
        float(f"{float(tol):.6g}"),
        float(f"{float(box_extent):.12g}"),
        kappa_key,
        int(dim),
    )
