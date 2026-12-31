# SPDX-License-Identifier: MIT
"""Intrinsic-chart and general-parametric homogeneous Dirichlet BIE operators."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import sph_harm_y, spherical_in, spherical_jn

from volumential.fmm._cutcell_core.basis import _cached_leggauss, _composite_gl
from volumential.fmm._cutcell_core.greens import (
    eval_sl_dl_kernels,
    normalize_kernel_spec,
)
from volumential.fmm._cutcell_core.sinh_duffy import (
    _build_periodic_duffy_rule,
)
from volumential.fmm.cutcell_high_order_bvp._bie_symmetry import (
    _build_toroidal_symmetry_solver,
    _estimate_toroidal_bie_peak_gb,
    _torus_spectral_tail_ratio,
)
from volumential.fmm.cutcell_high_order_bvp.closest_point import (
    _project_torus_closest_point,
    validate_closest_points,
)
from volumential.fmm.cutcell_high_order_bvp.domains import (
    SmoothDomain3D,
    _eval_torus_surface,
    _validate_bie_boundary_points,
    _verify_analytic_geometry,
)


if TYPE_CHECKING:
    from collections.abc import Callable


def _periodic_interp_weights(deltas: np.ndarray, n_grid: int) -> np.ndarray:
    """Return ``(Q, n_grid)`` exact periodic trigonometric interpolation weights."""
    ks = np.fft.fftfreq(n_grid, d=1.0 / float(n_grid))
    e_mat = np.exp(1j * deltas[:, None] * ks[None, :])
    if n_grid % 2 == 0:
        e_mat[:, n_grid // 2] = np.cos(0.5 * n_grid * deltas)
    return np.real(np.fft.fft(e_mat, axis=1)) / float(n_grid)


def _toroidal_duffy_config(
    duffy_order: int | str,
    r_maj: float,
    r_min: float,
    amp: float,
    m_mode: int = 0,
    n_mode: int = 0,
) -> tuple[int, list[float], list[float], list[float], float]:
    """Resolve toroidal Duffy Gauss order and angular/radial panel breaks."""
    aspect = r_min / max(r_maj, 1e-30)
    max_wave = max(abs(int(m_mode)), abs(int(n_mode))) if amp != 0.0 else 0
    curv_mod = (
        max(
            (abs(int(m_mode)) ** 2) * abs(amp) / max(r_maj, 1e-30),
            (abs(int(n_mode)) ** 2) * abs(amp) / max(r_min, 1e-30),
        )
        if amp != 0.0
        else 0.0
    )
    is_auto = isinstance(duffy_order, str)
    high_wave = is_auto and amp != 0.0 and (max_wave >= 7 or curv_mod > 2.0)

    if is_auto:
        if duffy_order != "auto":
            raise ValueError(
                f"duffy_order must be a positive int "
                f"or 'auto'; got {duffy_order!r}"
            )
        q_ord = 32 if aspect <= 0.10 else 24
        if high_wave:
            q_ord = max(q_ord, 44)
        elif amp != 0.0 and (max_wave > 4 or curv_mod > 0.8):
            q_ord = max(
                q_ord,
                min(
                    48,
                    4 * math.ceil((16.0 + 1.5 * max_wave + 11.0 * curv_mod) / 4.0)
                )
            )
    elif isinstance(duffy_order, int) and not isinstance(duffy_order, bool):
        if duffy_order < 4:
            raise ValueError(f"duffy_order must be >= 4; got {duffy_order}")
        q_ord = int(duffy_order)
    else:
        raise ValueError(
            f"duffy_order must be an int or 'auto'; "
            f"got {duffy_order!r}"
        )

    b_in = max(min(0.6 * aspect, 0.20), 0.02) if aspect < 0.22 else None
    if high_wave:
        a_phi_b, r_b, s_step = [
            -1.0, -0.5, 0.0, 0.5, 1.0
        ], [0.0, 0.25, 0.6, 1.0], 1.35
        a_th_b = [
            -1.0, -0.5, -0.25, -b_in, b_in, 0.25, 0.5, 1.0
        ] if b_in else [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]
    else:
        a_phi_b, r_b, s_step = [-1.0, 0.0, 1.0], [0.0, 0.35, 1.0], 1.8
        a_th_b = [
            -1.0, -0.25, -b_in, b_in, 0.25, 1.0
        ] if b_in else [-1.0, -0.25, 0.25, 1.0]
    return q_ord, a_th_b, a_phi_b, r_b, s_step


@dataclass(frozen=True)
class IntrinsicBIEOperator:
    """Precomputed homogeneous Dirichlet BIE solver for ball, torus, or parametric
    surfaces."""

    domain_name: str
    kernel: str
    k_or_kappa: float
    boundary_points: np.ndarray
    n_dof: int
    gauss_identity_error: float
    _solve_fn: Callable[
        [np.ndarray, np.ndarray, float | None], tuple[np.ndarray, float]
    ]
    offnode_boundary_points: np.ndarray = field(default_factory=lambda: np.empty(
        (0, 3), dtype=np.float64
    ))
    _offnode_fn: Callable[[np.ndarray, np.ndarray | None], float] | None = None

    def solve_and_evaluate(
        self,
        boundary_data: np.ndarray,
        targets: np.ndarray,
        *,
        warn_tol: float | None = 1e-8,
    ) -> tuple[np.ndarray, float]:
        """Solve ``L u_bie = 0``, ``u_bie|_{dOmega} = boundary_data`` at ``targets``.
        """
        return self._solve_fn(
            boundary_data, np.atleast_2d(np.asarray(targets, dtype=np.float64)),
            warn_tol
        )

    def evaluate_offnode_residual(
        self,
        boundary_data: np.ndarray,
        offnode_data: np.ndarray | None = None,
        *,
        warn_tol: float | None = 1e-8,
    ) -> float:
        """Evaluate relative Dirichlet residual at off-node boundary midpoints."""
        if self._offnode_fn is None:
            return 0.0
        res = float(self._offnode_fn(boundary_data, offnode_data))
        if warn_tol is not None and res > warn_tol:
            warnings.warn(
                f"BIE off-node boundary residual bie_offnode_residual={res:.2e} "
                f"exceeds {warn_tol:.1e}; increase bie_order or duffy_order.",
                UserWarning, stacklevel=2,
            )
        return res


def _build_ball_bie_operator(
    domain: SmoothDomain3D,
    kernel: str,
    k_or_kappa: float,
    *,
    n_theta: int = 24,
    n_phi: int = 48,
) -> IntrinsicBIEOperator:
    """Build exact spectral spherical-harmonic Dirichlet BIE operator on a ball."""
    kern, param, _ = normalize_kernel_spec(kernel, k_or_kappa)
    params = domain.geometry_params
    rad_raw = params.get("radius")
    radius = float(rad_raw) if isinstance(
        rad_raw, int | float
    ) else float(0.5 * (domain.bbox_max[0] - domain.bbox_min[0]))
    center = np.asarray(
        params["center"], dtype=np.float64
    ) if "center" in params else 0.5 * (domain.bbox_min + domain.bbox_max)

    t_mu, w_mu = _cached_leggauss(n_theta)
    theta = np.arccos(t_mu)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    w_phi = 2.0 * math.pi / float(n_phi)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    surf_nrm = np.stack(
        [np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp), np.cos(tt)], axis=-1
    )
    surf_pts = center[None, :] + radius * surf_nrm.reshape(-1, 3)
    w_2d = np.broadcast_to(w_mu[:, None] * w_phi, (n_theta, n_phi)).ravel()

    th_mids = 0.5 * (
        theta[:-1] + theta[1:]
    ) if n_theta > 1 else np.array([0.5 * math.pi])
    th_off = th_mids[np.linspace(
        0, len(th_mids) - 1, min(4, len(th_mids)), dtype=int
    )]
    ph_off = (np.linspace(
        0, n_phi - 1, min(4, n_phi), dtype=int
    ).astype(np.float64) + 0.5) * w_phi
    t_om, p_om = np.meshgrid(th_off, ph_off, indexing="ij")
    t_om_f, p_om_f = t_om.ravel(), p_om.ravel()
    off_pts = center[None, :] + radius * np.stack(
        [
            np.sin(t_om_f) * np.cos(p_om_f), np.sin(t_om_f) * np.sin(p_om_f),
            np.cos(t_om_f)
        ], axis=-1
    )
    _validate_bie_boundary_points(domain, np.vstack([surf_pts, off_pts]))

    l_max = min(n_theta - 1, n_phi // 2 - 1)
    tt_f, pp_f = tt.ravel(), pp.ravel()
    lm_list = [(ell, m) for ell in range(l_max + 1) for m in range(-ell, ell + 1)]
    y_surf = np.empty((len(lm_list), len(tt_f)), dtype=np.complex128)
    y_off = np.empty((len(lm_list), len(t_om_f)), dtype=np.complex128)
    for idx, (ell, m_ord) in enumerate(lm_list):
        y_surf[idx] = sph_harm_y(ell, m_ord, tt_f, pp_f)
        y_off[idx] = sph_harm_y(ell, m_ord, t_om_f, p_om_f)
    y_conj_w = np.conj(y_surf) * w_2d[None, :]
    l_tail_min = max(1, l_max - (l_max // 12)) if l_max >= 12 else l_max
    last_shell = np.array([ell >= l_tail_min for ell, _ in lm_list], dtype=bool)
    y_surf_tail = y_surf[last_shell]

    def _ball_tail_ratio(coeffs: np.ndarray, g_vals: np.ndarray) -> float:
        return float(np.max(np.abs(coeffs[last_shell] @ y_surf_tail)) / max(
            float(np.max(np.abs(g_vals))), 1e-30
        ))

    def _solve_fn(
        g_vals: np.ndarray, targets: np.ndarray, warn_tol: float | None = 1e-8
    ) -> tuple[np.ndarray, float]:
        coeffs = y_conj_w @ g_vals
        b_res = float(np.max(np.abs(coeffs @ y_surf - g_vals)) / max(
            float(np.max(np.abs(g_vals))), 1e-30
        ))
        if warn_tol is not None:
            tail_res = _ball_tail_ratio(coeffs, g_vals)
            if tail_res > warn_tol:
                warnings.warn(
                    f"BIE spectral tail resolution indicator "
                    f"bie_spectral_tail={tail_res:.2e} "
                    f"exceeds {warn_tol:.1e}; increase bie_order.",
                    UserWarning, stacklevel=3,
                )
        rel = targets - center[None, :]
        r_t = np.linalg.norm(rel, axis=1)
        th_t = np.arccos(np.clip(rel[:, 2] / np.maximum(r_t, 1e-30), -1.0, 1.0))
        ph_t = np.arctan2(rel[:, 1], rel[:, 0])
        u_t = np.zeros(len(rel), dtype=np.complex128)
        mode_idx = 0
        for ell in range(l_max + 1):
            if kern == "laplace" or param == 0.0:
                rad_ratio = (r_t / radius) ** ell
            elif kern == "yukawa":
                rad_ratio = spherical_in(ell, param * r_t) / spherical_in(
                    ell, param * radius
                )
            else:
                rad_ratio = spherical_jn(ell, param * r_t) / spherical_jn(
                    ell, param * radius
                )
            for m_ord in range(-ell, ell + 1):
                u_t += coeffs[mode_idx] * rad_ratio * sph_harm_y(
                    ell, m_ord, th_t, ph_t
                )
                mode_idx += 1
        return (u_t if kern == "helmholtz" else np.real(u_t)), b_res

    def _offnode_fn(g_vals: np.ndarray, offnode_data: np.ndarray | None) -> float:
        coeffs = y_conj_w @ g_vals
        tail_res = _ball_tail_ratio(coeffs, g_vals)
        u_off = coeffs @ y_off if kern == "helmholtz" else np.real(coeffs @ y_off)
        if offnode_data is not None:
            ref = np.asarray(offnode_data)
            denom = max(
                float(np.max(np.abs(g_vals))), float(np.max(np.abs(ref))), 1e-30
            )
            return max(float(np.max(np.abs(u_off - ref)) / denom), tail_res)
        return tail_res

    return IntrinsicBIEOperator(
        domain_name="ball", kernel=kern, k_or_kappa=param, boundary_points=surf_pts,
        n_dof=len(surf_pts), gauss_identity_error=0.0, _solve_fn=_solve_fn,
        offnode_boundary_points=off_pts, _offnode_fn=_offnode_fn,
    )


def _eval_dl_sub_sum(
    xt: np.ndarray,
    qp: np.ndarray,
    qn: np.ndarray,
    w_jac: np.ndarray,
    sig_q: np.ndarray,
    sig_star: complex,
    kern: str,
    param: float,
) -> complex | float:
    """Evaluate constant-subtracted DL sum
    ``sum(w_jac * [dG_lap*(sig-sig*) + dG_reg*sig])``."""
    _, _, dg_lap, dg_reg = eval_sl_dl_kernels(
        xt[None, :] - qp, qn, kern, param, sign=-1.0
    )
    assert dg_lap is not None and dg_reg is not None
    if kern == "laplace":
        return float(np.sum(w_jac * dg_lap * (sig_q - sig_star)))
    val = np.sum(w_jac * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q))
    return complex(val) if kern == "helmholtz" else float(val)


def _build_toroidal_bie_operator(
    domain: SmoothDomain3D,
    kernel: str,
    k_or_kappa: float,
    *,
    n_phi: int | None = None,
    n_theta: int | None = None,
    duffy_order: int | str = "auto",
    validate_foot_points: bool = True,
) -> IntrinsicBIEOperator:
    """Build symmetry-accelerated periodic Duffy BIE on torus or wavy torus."""
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    pd = domain.geometry_params
    r_maj = float(pd.get("major_radius", 1.0))
    r_min = float(pd.get("minor_radius", 0.35))
    amp = float(pd.get("wave_amp", 0.0))
    m_mode, n_mode = int(pd.get("m", 0)), int(pd.get("n", 0))
    center = np.asarray(pd.get("center", (0.0, 0.0, 0.0)), dtype=np.float64)

    d_ord, a_th_breaks, a_phi_breaks, r_breaks, s_step = _toroidal_duffy_config(
        duffy_order, r_maj, r_min, amp, m_mode, n_mode
    )
    hole_ratio = r_min / max(r_maj - r_min - abs(amp), 1e-6 * r_maj)
    hole_scale = min(2.0, 0.85 * math.sqrt(hole_ratio)) if hole_ratio > 1.5 else 1.0
    rel_amp, m_abs = abs(amp) / max(r_min, 1e-30), abs(m_mode)
    n_phi_auto = n_phi is None
    if n_phi is None:
        base_phi = 48 if amp == 0.0 else 60
        if amp != 0.0 and m_abs > 0:
            base_phi = max(base_phi, math.ceil(m_abs * (13.5 + 52.0 * rel_amp)))
        n_phi = max(base_phi, 2 * round(0.5 * base_phi * hole_scale))
    if n_theta is None:
        base_th = 32 if amp == 0.0 else 40
        if amp != 0.0 and abs(n_mode) > 0:
            base_th = max(
                base_th, 2 * math.ceil(0.5 * abs(n_mode) * (13.5 + 52.0 * rel_amp))
            )
        n_theta = max(base_th, 2 * round(0.5 * base_th * hole_scale))
    if amp != 0.0 and m_abs > 1 and (n_phi % m_abs) != 0:
        n_phi = math.ceil(n_phi / m_abs) * m_abs
    if n_phi_auto and n_phi % 2 != 0 and (amp == 0.0 or m_abs <= 1):
        n_phi += 1

    n_sym = n_phi if (amp == 0.0 or m_abs == 0) else (
        m_abs if (n_phi % m_abs == 0) else 1
    )
    n_phi_u = n_phi // n_sym
    use_th_mirror = (n_theta % 2 == 0) and (n_theta >= 4)
    use_phi_mirror = (
        (n_sym == 1) and use_th_mirror and (n_phi % 2 == 0) and (n_phi >= 4)
    )
    is_real_kern = kern != "helmholtz"

    h_phi, h_th = 2.0 * math.pi / float(n_phi), 2.0 * math.pi / float(n_theta)
    pp, tt = np.meshgrid(
        np.arange(n_phi) * h_phi, np.arange(n_theta) * h_th, indexing="ij"
    )
    phi_f, th_f, n_dof = pp.ravel(), tt.ravel(), n_phi * n_theta
    pts, _, _, _, _ = _eval_torus_surface(
        phi_f, th_f, r_maj, r_min, amp, m_mode, n_mode, center
    )

    ip_off = np.linspace(0, n_phi - 1, min(4, n_phi), dtype=int)
    it_off = np.linspace(0, n_theta - 1, min(4, n_theta), dtype=int)
    po_m, to_m = np.meshgrid(
        (ip_off + 0.5) * h_phi, (it_off + 0.5) * h_th, indexing="ij"
    )
    off_phi, off_th = po_m.ravel(), to_m.ravel()
    off_pts, _, _, _, _ = _eval_torus_surface(
        off_phi, off_th, r_maj, r_min, amp, m_mode, n_mode, center
    )
    _validate_bie_boundary_points(domain, np.vstack([pts, off_pts]))

    n_phi_src = (n_phi // 2 + 1) if use_phi_mirror else n_phi_u
    n_th_src = (n_theta // 2 + 1) if use_th_mirror else n_theta
    n_src = n_phi_src * n_th_src
    est_gb = _estimate_toroidal_bie_peak_gb(
        n_phi, n_theta, n_sym, is_real_kern=is_real_kern,
        use_th_mirror=use_th_mirror, use_phi_mirror=use_phi_mirror,
    )
    if est_gb > 2.0:
        warnings.warn(
            f"Toroidal BIE operator (n_dof={n_dof}) estimated peak memory "
            f"{est_gb:.2f} GB exceeds 2.0 GB.",
            UserWarning, stacklevel=2,
        )

    r_q, wr_q = _composite_gl(r_breaks, d_ord)
    a_phi_q, wa_phi_q = _composite_gl(a_phi_breaks, d_ord)
    a_th_q, wa_th_q = _composite_gl(a_th_breaks, d_ord)
    dphi_q, dth_q, w_q = _build_periodic_duffy_rule(
        d_ord, d_ord, a_th_breaks=a_th_breaks, a_phi_breaks=a_phi_breaks,
        r_breaks=r_breaks
    )

    def _eval_dl_block(
        src_pts: np.ndarray, p_c: np.ndarray, t_c: np.ndarray, w_row: np.ndarray
    ) -> np.ndarray:
        qp, qn, qj, _, _ = _eval_torus_surface(
            p_c, t_c, r_maj, r_min, amp, m_mode, n_mode, center
        )
        _, dg, _, _ = eval_sl_dl_kernels(
            src_pts[:, None, :] - qp, qn, kern, param, sign=-1.0
        )
        assert dg is not None
        return dg * qj * w_row[None, :]

    n_r_tot = len(r_q)
    w_phi_rp_t = np.ascontiguousarray(_periodic_interp_weights(
        math.pi * r_q, n_phi
    ).T)
    w_phi_rm_t = np.ascontiguousarray(_periodic_interp_weights(
        -math.pi * r_q, n_phi
    ).T)
    w_th_rp_t = np.ascontiguousarray(_periodic_interp_weights(
        math.pi * r_q, n_theta
    ).T)
    w_th_rm_t = np.ascontiguousarray(_periodic_interp_weights(
        -math.pi * r_q, n_theta
    ).T)
    wr_r = (math.pi * math.pi) * wr_q * r_q
    w_th_1_list = [_periodic_interp_weights(
        math.pi * float(r_q[ir]) * a_phi_q, n_theta
    ) for ir in range(n_r_tot)]
    w_phi_2_list = [_periodic_interp_weights(
        math.pi * float(r_q[ir]) * a_th_q, n_phi
    ) for ir in range(n_r_tot)]

    src_pp, src_tt = np.meshgrid(
        np.arange(n_phi_src) * h_phi, np.arange(n_th_src) * h_th, indexing="ij"
    )
    src_phi_f, src_th_f = src_pp.ravel(), src_tt.ravel()
    src_pts_all = pts.reshape(n_phi, n_theta, 3)[
        :n_phi_src, :n_th_src, :
    ].reshape(n_src, 3)

    a_rel_src = np.empty((n_src, n_phi, n_theta), dtype=dtype)
    for s0 in range(0, n_src, 64):
        s1 = min(n_src, s0 + 64)
        m_s = s1 - s0
        p_s, t_s, pts_s = src_phi_f[
            s0:s1, None
        ], src_th_f[s0:s1, None], src_pts_all[s0:s1]
        buf_1p = np.empty((n_r_tot, m_s * n_theta), dtype=dtype)
        buf_1m = np.empty((n_r_tot, m_s * n_theta), dtype=dtype)
        buf_2p = np.empty((n_r_tot, m_s * n_phi), dtype=dtype)
        buf_2m = np.empty((n_r_tot, m_s * n_phi), dtype=dtype)
        for ir in range(n_r_tot):
            dp_1 = math.pi * float(r_q[ir])
            dt_1, w1, wt1 = (
                dp_1 * a_phi_q, float(wr_r[ir]) * wa_phi_q, w_th_1_list[ir]
            )
            buf_1p[ir] = (_eval_dl_block(
                pts_s, p_s + dp_1, t_s + dt_1[None, :], w1
            ) @ wt1).ravel()
            buf_1m[ir] = (_eval_dl_block(
                pts_s, p_s - dp_1, t_s + dt_1[None, :], w1
            ) @ wt1).ravel()
            dt_2 = dp_1
            dp_2, w2, wp2 = (
                dt_2 * a_th_q, float(wr_r[ir]) * wa_th_q, w_phi_2_list[ir]
            )
            buf_2p[ir] = (_eval_dl_block(
                pts_s, p_s + dp_2[None, :], t_s + dt_2, w2
            ) @ wp2).ravel()
            buf_2m[ir] = (_eval_dl_block(
                pts_s, p_s + dp_2[None, :], t_s - dt_2, w2
            ) @ wp2).ravel()
        c12 = (w_phi_rp_t @ buf_1p + w_phi_rm_t @ buf_1m).reshape(
            n_phi, m_s, n_theta
        )
        c34 = (w_th_rp_t @ buf_2p + w_th_rm_t @ buf_2m).reshape(n_theta, m_s, n_phi)
        a_rel_src[s0:s1] = c12.transpose(1, 0, 2) + c34.transpose(1, 2, 0)

    a_rel_4d = a_rel_src.reshape(n_phi_src, n_th_src, n_phi, n_theta)
    gauss_err = float(np.max(np.abs(np.sum(
        a_rel_4d, axis=(2, 3)
    ) - 0.5))) if kern == "laplace" else 0.0
    a_rel_4d[:, :, 0, 0] += 0.5
    _solve_circulant = _build_toroidal_symmetry_solver(
        a_rel_4d, n_phi, n_theta, n_sym, is_real_kern=is_real_kern,
        use_th_mirror=use_th_mirror, use_phi_mirror=use_phi_mirror,
    )
    del a_rel_src, a_rel_4d

    def _trig_1d(angles: np.ndarray, n_g: int) -> np.ndarray:
        out = np.empty((len(angles), n_g), dtype=np.complex128)
        out[:, 0] = 1.0
        if n_g == 1:
            return out
        z = np.exp(1j * angles)
        cur, half = z, n_g // 2
        lim = half if n_g % 2 == 0 else half + 1
        for k in range(1, lim):
            out[:, k] = cur
            out[:, n_g - k] = np.conj(cur)
            if k < lim - 1 or n_g % 2 == 0:
                cur = cur * z
        if n_g % 2 == 0:
            out[:, half] = np.real(cur)
        return out

    def _eval_trig(c_hat: np.ndarray, pq: np.ndarray, tq: np.ndarray) -> np.ndarray:
        out_v = np.empty(len(pq), dtype=np.complex128)
        ct = c_hat.T
        for q0 in range(0, len(pq), 8192):
            q1 = min(len(pq), q0 + 8192)
            out_v[q0:q1] = np.sum(
                _trig_1d(pq[q0:q1], n_phi) * (_trig_1d(tq[q0:q1], n_theta) @ ct),
                axis=1
            )
        return out_v if kern == "helmholtz" else np.real(out_v)

    def _eval_sinh_duffy(
        sig_hat: np.ndarray, xt: np.ndarray, ps: float, ts_: float,
        dist_w: float, sp_m: float, st_m: float, sig_star: complex, q_d: int,
    ) -> complex | float:
        a1_l, wa1_l = _composite_gl(a_phi_breaks, q_d)
        a2_l, wa2_l = _composite_gl(a_th_breaks, q_d)
        delta_r = max(dist_w / max(math.pi * min(sp_m, st_m), 1e-12), 1e-10)
        s_max = math.asinh(1.0 / delta_r)
        sq, wsq = _composite_gl(
            np.linspace(0.0, s_max, max(2, math.ceil(s_max / s_step)) + 1), q_d
        )
        rq = np.clip(delta_r * np.sinh(sq), 0.0, 1.0)
        wrq = wsq * delta_r * np.cosh(sq) * rq
        rr1, aa1 = np.meshgrid(rq, a1_l, indexing="ij")
        rr2, aa2 = np.meshgrid(rq, a2_l, indexing="ij")
        w1 = (math.pi * math.pi) * np.outer(wrq, wa1_l).ravel()
        w2 = (math.pi * math.pi) * np.outer(wrq, wa2_l).ravel()
        dp_e = np.concatenate([
            math.pi * rr1.ravel(), -math.pi * rr1.ravel(),
            math.pi * rr2.ravel() * aa2.ravel(), math.pi * rr2.ravel() * aa2.ravel()
        ])
        dt_e = np.concatenate([
            math.pi * rr1.ravel() * aa1.ravel(), math.pi * rr1.ravel() * aa1.ravel(),
            math.pi * rr2.ravel(), -math.pi * rr2.ravel()
        ])
        pq, tq = ps + dp_e, ts_ + dt_e
        qp, qn, qj, _, _ = _eval_torus_surface(
            pq, tq, r_maj, r_min, amp, m_mode, n_mode, center
        )
        return sig_star + _eval_dl_sub_sum(
            xt, qp, qn, np.concatenate([w1, w1, w2, w2]) * qj,
            _eval_trig(sig_hat, pq, tq), sig_star, kern, param
        )

    s_phi_arc = math.hypot(r_maj + r_min + abs(amp), abs(m_mode) * abs(amp))
    s_th_arc = r_min + (1.0 + abs(n_mode)) * abs(amp)

    def _solve_fn(
        g_vals: np.ndarray, targets: np.ndarray, warn_tol: float | None = 1e-8
    ) -> tuple[np.ndarray, float]:
        g_arr = np.asarray(g_vals, dtype=dtype)
        sigma, b_res = _solve_circulant(g_arr)
        sig_2d = sigma.reshape(n_phi, n_theta)
        if warn_tol is not None:
            tail = max(
                _torus_spectral_tail_ratio(g_arr.reshape(n_phi, n_theta)),
                _torus_spectral_tail_ratio(sig_2d)
            )
            if tail > warn_tol:
                warnings.warn(
                    f"BIE spectral tail resolution indicator "
                    f"bie_spectral_tail={tail:.2e} exceeds {warn_tol:.1e}; "
                    f"increase bie_order.",
                    UserWarning, stacklevel=3
                )
        sig_hat = np.fft.fft2(sig_2d) / float(n_dof)
        n_tgt = len(targets)
        foot_pts, foot_nrms = np.empty((n_tgt, 3)), np.empty((n_tgt, 3))
        ps_arr, ts_arr = np.empty(n_tgt), np.empty(n_tgt)
        for ti, xt in enumerate(targets):
            fp_i, fn_i, ps_i, ts_i = _project_torus_closest_point(
                xt, r_maj, r_min, amp, m_mode, n_mode, center,
                seed_pts=pts, seed_phi=phi_f, seed_theta=th_f,
            )
            foot_pts[ti], foot_nrms[ti], ps_arr[ti], ts_arr[ti] = (
                fp_i, fn_i, ps_i, ts_i
            )
        if validate_foot_points and n_tgt > 0:
            uv_f = np.column_stack([
                ps_arr / (2.0 * math.pi), ts_arr / (2.0 * math.pi)
            ]) if domain.surface_parametrization is not None else None
            validate_closest_points(
                targets, foot_pts, domain, normals=foot_nrms, surface_nodes=pts,
                parametric_uv=uv_f, raise_on_failure=True
            )

        out = np.zeros(n_tgt, dtype=dtype)
        for ti, xt in enumerate(targets):
            ps, ts_ = float(ps_arr[ti]), float(ts_arr[ti])
            p0, _, _, tp0, tt0 = _eval_torus_surface(
                np.array([ps]), np.array([ts_]), r_maj, r_min, amp, m_mode, n_mode,
                center
            )
            dist_w = float(np.linalg.norm(p0[0] - xt))
            sig_star = _eval_trig(sig_hat, np.array([ps]), np.array([ts_]))[0]
            if dist_w >= 0.15 * r_min:
                np_e = max(2 * n_phi, math.ceil(34.0 * s_phi_arc / dist_w))
                nt_e = max(2 * n_theta, math.ceil(34.0 * s_th_arc / dist_w))
                pg_e = np.linspace(0.0, 2.0 * math.pi, np_e, endpoint=False)
                tg_e = np.linspace(0.0, 2.0 * math.pi, nt_e, endpoint=False)
                w_cell = (2.0 * math.pi / np_e) * (2.0 * math.pi / nt_e)
                s_grid = (_trig_1d(pg_e, n_phi) @ sig_hat) @ _trig_1d(
                    tg_e, n_theta
                ).T
                if kern != "helmholtz":
                    s_grid = np.real(s_grid)
                acc: complex | float = 0.0j if kern == "helmholtz" else 0.0
                for p0_i in range(0, np_e, 128):
                    p1_i = min(np_e, p0_i + 128)
                    ppc, ttc = np.meshgrid(pg_e[p0_i:p1_i], tg_e, indexing="ij")
                    qp, qn, qj, _, _ = _eval_torus_surface(
                        ppc.ravel(), ttc.ravel(), r_maj, r_min, amp, m_mode, n_mode,
                        center
                    )
                    acc += _eval_dl_sub_sum(
                        xt, qp, qn, qj, s_grid[p0_i:p1_i, :].ravel(), sig_star, kern,
                        param
                    )
                out[ti] = sig_star + w_cell * acc
            else:
                out[ti] = _eval_sinh_duffy(
                    sig_hat, xt, ps, ts_, dist_w, float(
                        np.linalg.norm(tp0[0])
                    ), float(np.linalg.norm(tt0[0])), sig_star, d_ord
                )
        return out, b_res

    def _offnode_fn(g_vals: np.ndarray, offnode_data: np.ndarray | None) -> float:
        g_arr = np.asarray(g_vals, dtype=dtype)
        sigma, _ = _solve_circulant(g_arr)
        sig_hat = np.fft.fft2(sigma.reshape(n_phi, n_theta)) / float(n_dof)
        u_mid = np.empty(len(off_phi), dtype=dtype)
        for ki in range(len(off_phi)):
            pm, tm = float(off_phi[ki]), float(off_th[ki])
            sig_m = _eval_trig(sig_hat, np.array([pm]), np.array([tm]))[0]
            pq, tq = pm + dphi_q, tm + dth_q
            qp, qn, qj, _, _ = _eval_torus_surface(
                pq, tq, r_maj, r_min, amp, m_mode, n_mode, center
            )
            u_mid[ki] = sig_m + _eval_dl_sub_sum(
                off_pts[ki], qp, qn, w_q * qj, _eval_trig(sig_hat, pq, tq), sig_m,
                kern, param
            )
        ref_mid = (
            np.asarray(offnode_data, dtype=dtype)
            if offnode_data is not None
            else _eval_trig(
                np.fft.fft2(g_arr.reshape(n_phi, n_theta)) / float(n_dof), off_phi,
                off_th
            )
        )
        denom = max(
            float(np.max(np.abs(g_arr))), float(np.max(np.abs(ref_mid))), 1e-30
        )
        bdy_res = float(np.max(np.abs(u_mid - ref_mid)) / denom)
        d_probe = 1e-3 * max(r_min - abs(amp), 0.1 * r_min)
        d_ref = min(max(d_ord + 16, round(1.5 * d_ord)), 72)
        near_res = 0.0
        for ki in np.linspace(0, len(off_phi) - 1, min(6, len(off_phi)), dtype=int):
            pm, tm = float(off_phi[ki]), float(off_th[ki])
            p0, n0, _, tp0, tt0 = _eval_torus_surface(
                np.array([pm]), np.array([tm]), r_maj, r_min, amp, m_mode, n_mode,
                center
            )
            x_p = p0[0] - d_probe * n0[0]
            sig_m = _eval_trig(sig_hat, np.array([pm]), np.array([tm]))[0]
            sp_m, st_m = float(np.linalg.norm(tp0[0])), float(np.linalg.norm(tt0[0]))
            u_u = _eval_sinh_duffy(
                sig_hat, x_p, pm, tm, d_probe, sp_m, st_m, sig_m, d_ord
            )
            u_r = _eval_sinh_duffy(
                sig_hat, x_p, pm, tm, d_probe, sp_m, st_m, sig_m, d_ref
            )
            near_res = max(near_res, float(abs(u_u - u_r) / denom))
        tail_res = max(
            _torus_spectral_tail_ratio(g_arr.reshape(n_phi, n_theta)),
            _torus_spectral_tail_ratio(sigma.reshape(n_phi, n_theta))
        )
        return max(bdy_res, near_res, tail_res)

    return IntrinsicBIEOperator(
        domain_name=domain.geometry_kind, kernel=kern, k_or_kappa=param,
        boundary_points=pts,
        n_dof=n_dof, gauss_identity_error=gauss_err, _solve_fn=_solve_fn,
        offnode_boundary_points=off_pts, _offnode_fn=_offnode_fn,
    )


def _build_parametric_panel_bie_operator(
    domain: SmoothDomain3D,
    kernel: str,
    k_or_kappa: float,
    *,
    bie_order: int | None = None,
    duffy_order: int | str = "auto",
) -> IntrinsicBIEOperator:
    """Build general panel-Duffy homogeneous Dirichlet BIE via shared
    ``cutcell_local_fit``."""
    from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D
    from volumential.fmm.cutcell_local_fit.surface_bie import (
        _eval_double_layer_interior,
        _solve_surface_double_layer_bie,
    )

    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    surf = domain.parametric_surface
    if surf is None:
        if domain.surface_parametrization is None:
            raise ValueError(
                "general parametric BIE requires parametric_surface "
                "or surface_parametrization"
            )
        sp = domain.surface_parametrization
        eps = 1.0e-5
        t_chk = np.array([0.17, 0.41, 0.63, 0.89], dtype=np.float64)
        z_chk, o_chk = np.zeros_like(t_chk), np.ones_like(t_chk)
        span_d = max(float(np.max(domain.bbox_max - domain.bbox_min)), 1.0)
        p_u0, p_u1 = sp(z_chk, t_chk)[0], sp(o_chk, t_chk)[0]
        p_v0, p_v1 = sp(t_chk, z_chk)[0], sp(t_chk, o_chk)[0]
        per_u = 1.0 if float(np.max(np.abs(p_u0 - p_u1))) <= 1e-8 * span_d else None
        per_v = 1.0 if float(np.max(np.abs(p_v0 - p_v1))) <= 1e-8 * span_d else None
        periods = domain.geometry_params.get("param_periods", (per_u, per_v))

        def _eval_jet_cb(
            _ch: np.ndarray, u: np.ndarray, v: np.ndarray
        ) -> np.ndarray:
            p0 = sp(u, v)[0]
            pu_p, pu_m = sp(u + eps, v)[0], sp(u - eps, v)[0]
            pv_p, pv_m = sp(u, v + eps)[0], sp(u, v - eps)[0]
            puv_pp = sp(u + eps, v + eps)[0]
            puv_pm = sp(u + eps, v - eps)[0]
            puv_mp = sp(u - eps, v + eps)[0]
            puv_mm = sp(u - eps, v - eps)[0]
            jet = np.empty((len(u), 6, 3), dtype=np.float64)
            jet[:, 0, :] = p0
            jet[:, 1, :] = (pu_p - pu_m) / (2.0 * eps)
            jet[:, 2, :] = (pv_p - pv_m) / (2.0 * eps)
            jet[:, 3, :] = (pu_p - 2.0 * p0 + pu_m) / (eps * eps)
            jet[:, 4, :] = (puv_pp - puv_pm - puv_mp + puv_mm) / (4.0 * eps * eps)
            jet[:, 5, :] = (pv_p - 2.0 * p0 + pv_m) / (eps * eps)
            return jet

        surf = ParametricSurface3D.from_callable(
            _eval_jet_cb,
            n_charts=1,
            param_domain=(0.0, 1.0),
            param_periods=periods,  # type: ignore[arg-type]
            name=domain.name,
        )

    p_ord = int(bie_order) if bie_order is not None else 8
    d_ord = max(10, p_ord) if duffy_order == "auto" else int(duffy_order)
    span = float(np.max(domain.bbox_max - domain.bbox_min))
    panel_side = max(0.08 * span, 0.45 * span / max(p_ord / 4.0, 1.0))
    mesh = surf.build_base_panels(
        panel_side=panel_side, order=min(max(p_ord, 6), 12)
    )
    surf_pts = mesh.nodes.reshape(-1, 3)
    _validate_bie_boundary_points(domain, surf_pts)

    # Measure raw Gauss identity error D[-1](x) == 1 at interior near-wall probes
    n_tot = mesh.n_nodes
    nrms = mesh.normals.reshape(n_tot, 3)
    stride = max(1, n_tot // 32)
    probes = surf_pts[::stride] - (1.0e-2 * panel_side) * nrms[::stride]
    d_one = _eval_double_layer_interior(
        mesh, -np.ones(n_tot, dtype=np.float64), probes, kernel="laplace",
        duffy_order=max(16, d_ord),
    )
    assert isinstance(d_one, np.ndarray)
    gauss_err = float(np.max(np.abs(d_one - 1.0)))

    def _solve_fn(
        g_vals: np.ndarray, targets: np.ndarray, warn_tol: float | None = 1e-8
    ) -> tuple[np.ndarray, float]:
        g_arr = np.asarray(g_vals, dtype=dtype)
        mu, _, b_res = _solve_surface_double_layer_bie(
            mesh, g_arr, kernel=kern, k_or_kappa=param, duffy_order=d_ord,
            return_residual=True,
        )
        if warn_tol is not None and b_res > warn_tol:
            warnings.warn(
                f"Parametric BIE discrete boundary residual {b_res:.2e} "
                f"exceeds {warn_tol:.1e}; increase bie_order or duffy_order.",
                UserWarning, stacklevel=3,
            )
        u_tgt = _eval_double_layer_interior(
            mesh, mu, targets, kernel=kern, k_or_kappa=param,
            duffy_order=max(16, d_ord),
        )
        assert isinstance(u_tgt, np.ndarray)
        return u_tgt, float(b_res)

    return IntrinsicBIEOperator(
        domain_name=domain.geometry_kind,
        kernel=kern,
        k_or_kappa=param,
        boundary_points=surf_pts.copy(),
        n_dof=len(surf_pts),
        gauss_identity_error=gauss_err,
        _solve_fn=_solve_fn,
    )


def build_intrinsic_bie_operator(
    domain: SmoothDomain3D,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    bie_order: int | None = None,
    duffy_order: int | str = "auto",
    validate_foot_points: bool = True,
) -> IntrinsicBIEOperator:
    """Build and factor a homogeneous Dirichlet BIE operator for *domain*."""
    verified_kind = _verify_analytic_geometry(domain)
    if verified_kind == "ball":
        n_th = int(bie_order) if bie_order is not None else 24
        return _build_ball_bie_operator(
            domain, kernel, k_or_kappa, n_theta=n_th, n_phi=2 * n_th
        )
    if verified_kind in {"torus", "wavy_torus"}:
        n_phi = int(bie_order) if bie_order is not None else None
        n_th = max(24, round(0.67 * n_phi)) if n_phi is not None else None
        return _build_toroidal_bie_operator(
            domain, kernel, k_or_kappa, n_phi=n_phi, n_theta=n_th,
            duffy_order=duffy_order, validate_foot_points=validate_foot_points,
        )
    if domain.geometry_kind in {"parametric", "general"} and (
        domain.parametric_surface is not None
        or domain.surface_parametrization is not None
    ):
        return _build_parametric_panel_bie_operator(
            domain, kernel, k_or_kappa, bie_order=bie_order,
            duffy_order=duffy_order,
        )
    raise ValueError(
        "intrinsic BIE requires a verified analytic domain with geometry_kind "
        "in {'ball', 'torus', 'wavy_torus'} matching phi/grad_phi, or a smooth "
        "parametric domain (got geometry_kind="
        f"{domain.geometry_kind!r}, name={domain.name!r}; note that domain.name "
        "is an informational label and not a geometry switch)"
    )
