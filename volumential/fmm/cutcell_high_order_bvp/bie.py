# SPDX-License-Identifier: MIT
"""Intrinsic-chart homogeneous Dirichlet BIE operators on balls and tori."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import sph_harm_y, spherical_in, spherical_jn

from volumential.fmm.cutcell_high_order_bvp._basis import (
    _cached_leggauss,
    _composite_gl,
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


def _build_periodic_duffy_rule(
    n_r: int = 16,
    n_a: int = 16,
    *,
    a_th_breaks: list[float] | None = None,
    a_phi_breaks: list[float] | None = None,
    r_breaks: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Global 4-triangle anisotropic Duffy rule on ``[-pi, pi]^2`` at ``(0, 0)``."""
    r_edges = [0.0, 0.35, 1.0] if r_breaks is None else r_breaks
    phi_edges = [-1.0, 0.0, 1.0] if a_phi_breaks is None else a_phi_breaks
    th_edges = [-1.0, -0.25, 0.25, 1.0] if a_th_breaks is None else a_th_breaks
    r_q, wr_q = _composite_gl(r_edges, n_r)
    a_phi, wa_phi = _composite_gl(phi_edges, n_a)
    a_th, wa_th = _composite_gl(th_edges, n_a)

    rr1, aa1 = np.meshgrid(r_q, a_phi, indexing="ij")
    rr1f, aa1f = rr1.ravel(), aa1.ravel()
    w1 = (math.pi * math.pi) * np.outer(wr_q * r_q, wa_phi).ravel()

    rr2, aa2 = np.meshgrid(r_q, a_th, indexing="ij")
    rr2f, aa2f = rr2.ravel(), aa2.ravel()
    w2 = (math.pi * math.pi) * np.outer(wr_q * r_q, wa_th).ravel()

    dphi = np.concatenate(
        [
            math.pi * rr1f,
            -math.pi * rr1f,
            math.pi * rr2f * aa2f,
            math.pi * rr2f * aa2f,
        ]
    )
    dth = np.concatenate(
        [
            math.pi * rr1f * aa1f,
            math.pi * rr1f * aa1f,
            math.pi * rr2f,
            -math.pi * rr2f,
        ]
    )
    w_all = np.concatenate([w1, w1, w2, w2])
    return dphi, dth, w_all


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
    high_wave_panels = is_auto and amp != 0.0 and (max_wave >= 7 or curv_mod > 2.0)

    if is_auto:
        if duffy_order != "auto":
            raise ValueError(
                f"duffy_order must be a positive int or 'auto'; got {duffy_order!r}"
            )
        q_ord = 32 if aspect <= 0.10 else 24
        if high_wave_panels:
            q_ord = max(q_ord, 44)
        elif amp != 0.0 and (max_wave > 4 or curv_mod > 0.8):
            wave_ord = 4 * math.ceil(
                (16.0 + 1.5 * max_wave + 11.0 * curv_mod) / 4.0
            )
            q_ord = max(q_ord, min(48, wave_ord))
    elif isinstance(duffy_order, int) and not isinstance(duffy_order, bool):
        if duffy_order < 4:
            raise ValueError(f"duffy_order must be >= 4; got {duffy_order}")
        q_ord = int(duffy_order)
    else:
        raise ValueError(
            f"duffy_order must be an int or 'auto'; got {duffy_order!r}"
        )

    if high_wave_panels:
        a_phi_breaks = [-1.0, -0.5, 0.0, 0.5, 1.0]
        r_breaks = [0.0, 0.25, 0.6, 1.0]
        s_step = 1.35
        if aspect < 0.22:
            b_in = max(min(0.6 * aspect, 0.20), 0.02)
            a_th_breaks = [-1.0, -0.5, -0.25, -b_in, b_in, 0.25, 0.5, 1.0]
        else:
            a_th_breaks = [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]
    else:
        a_phi_breaks = [-1.0, 0.0, 1.0]
        r_breaks = [0.0, 0.35, 1.0]
        s_step = 1.8
        if aspect < 0.22:
            b_in = max(min(0.6 * aspect, 0.20), 0.02)
            a_th_breaks = [-1.0, -0.25, -b_in, b_in, 0.25, 1.0]
        else:
            a_th_breaks = [-1.0, -0.25, 0.25, 1.0]
    return q_ord, a_th_breaks, a_phi_breaks, r_breaks, s_step


@dataclass(frozen=True)
class IntrinsicBIEOperator:
    """Precomputed intrinsic-chart homogeneous Dirichlet BIE solver.

    Supports ``"ball"`` (spectral spherical harmonics), ``"torus"`` and
    ``"wavy_torus"`` (symmetry-accelerated 4-triangle periodic Duffy Nystrom
    double-layer BIE with sinh-Duffy + constant-subtraction target evaluation)
    for Laplace, Yukawa, and Helmholtz kernels.

    Args:
        domain_name: Domain type (``"ball"``, ``"torus"``, or ``"wavy_torus"``).
        kernel: PDE kernel (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
        k_or_kappa: Screening or wave-number parameter.
        boundary_points: Surface collocation nodes ``(n_dof, 3)``.
        n_dof: Total boundary unknowns.
        gauss_identity_error: Max Laplace double-layer row-sum residual
            ``|sum_j D_ij - 1/2|`` (0.0 for spectral ball).
        _solve_fn: Internal solver callable ``(g_vals, targets) -> (u_bie, res)``.
        offnode_boundary_points: Representative off-node midpoint points on
            ``partial Omega`` strictly between collocation nodes.
        _offnode_fn: Internal callable ``(g_vals, offnode_data) -> float``
            computing the off-node midpoint Dirichlet boundary residual.
    """

    domain_name: str
    kernel: str
    k_or_kappa: float
    boundary_points: np.ndarray
    n_dof: int
    gauss_identity_error: float
    _solve_fn: Callable[
        [np.ndarray, np.ndarray, float | None], tuple[np.ndarray, float]
    ]
    offnode_boundary_points: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=np.float64)
    )
    _offnode_fn: (
        Callable[[np.ndarray, np.ndarray | None], float] | None
    ) = None

    def solve_and_evaluate(
        self,
        boundary_data: np.ndarray,
        targets: np.ndarray,
        *,
        warn_tol: float | None = 1e-8,
    ) -> tuple[np.ndarray, float]:
        """Solve ``L u_bie = 0``, ``u_bie|_{dOmega} = boundary_data`` at ``targets``.

        Args:
            boundary_data: Dirichlet values of shape ``(n_dof,)`` on
                :attr:`boundary_points`.
            targets: Interior evaluation points ``(m, 3)``.
            warn_tol: Relative high-frequency spectral tail threshold above
                which a :class:`UserWarning` is emitted to flag unresolved
                local boundary data or density features (``None`` disables).

        Returns:
            Tuple ``(u_bie, boundary_residual)``, where ``boundary_residual``
            is the discrete collocation-node linear-solve / projection residual
            at :attr:`boundary_points` (use :meth:`evaluate_offnode_residual`
            to measure inter-node and quadrature boundary error).
        """
        return self._solve_fn(
            boundary_data,
            np.atleast_2d(np.asarray(targets, dtype=np.float64)),
            warn_tol,
        )

    def evaluate_offnode_residual(
        self,
        boundary_data: np.ndarray,
        offnode_data: np.ndarray | None = None,
        *,
        warn_tol: float | None = 1e-8,
    ) -> float:
        """Evaluate relative Dirichlet residual at off-node boundary midpoints.

        Unlike the discrete nodal linear-solve residual returned by
        :meth:`solve_and_evaluate`, this evaluates the reconstructed BIE
        solution strictly between collocation nodes using the operator's own
        quadrature rule and checks near-wall evaluation accuracy against
        ``offnode_data`` (or against the trigonometric/spectral interpolant
        when ``offnode_data`` is omitted). Emits a :class:`UserWarning` when
        the relative residual exceeds ``warn_tol``.
        """
        if self._offnode_fn is None:
            return 0.0
        res = float(self._offnode_fn(boundary_data, offnode_data))
        if warn_tol is not None and res > warn_tol:
            warnings.warn(
                f"BIE off-node boundary residual bie_offnode_residual={res:.2e} "
                f"exceeds {warn_tol:.1e}; increase bie_order or duffy_order to "
                "resolve boundary data and near-wall quadrature.",
                UserWarning,
                stacklevel=2,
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
    kern = kernel.lower()
    param = float(k_or_kappa)
    params = domain.geometry_params
    rad_raw = params.get("radius")
    radius = (
        float(rad_raw)
        if isinstance(rad_raw, int | float)
        else float(0.5 * (domain.bbox_max[0] - domain.bbox_min[0]))
    )
    center = (
        np.asarray(params["center"], dtype=np.float64)
        if "center" in params
        else 0.5 * (domain.bbox_min + domain.bbox_max)
    )

    t_mu, w_mu = _cached_leggauss(n_theta)
    theta = np.arccos(t_mu)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    w_phi = 2.0 * math.pi / float(n_phi)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    st, ct = np.sin(tt), np.cos(tt)
    surf_nrm = np.stack([st * np.cos(pp), st * np.sin(pp), ct], axis=-1)
    surf_pts = center[None, :] + radius * surf_nrm.reshape(-1, 3)
    w_2d = np.broadcast_to(w_mu[:, None] * w_phi, (n_theta, n_phi)).ravel()

    # 16 off-node midpoint sample points strictly between (theta, phi) nodes
    th_mids_all = (
        0.5 * (theta[:-1] + theta[1:])
        if n_theta > 1
        else np.array([0.5 * math.pi])
    )
    th_idx = np.linspace(
        0, len(th_mids_all) - 1, min(4, len(th_mids_all)), dtype=int
    )
    ph_idx = np.linspace(0, n_phi - 1, min(4, n_phi), dtype=int)
    th_off_1d = th_mids_all[th_idx]
    ph_off_1d = (ph_idx.astype(np.float64) + 0.5) * w_phi
    t_om, p_om = np.meshgrid(th_off_1d, ph_off_1d, indexing="ij")
    t_om_f = t_om.ravel()
    p_om_f = p_om.ravel()
    off_nrm = np.stack(
        [
            np.sin(t_om_f) * np.cos(p_om_f),
            np.sin(t_om_f) * np.sin(p_om_f),
            np.cos(t_om_f),
        ],
        axis=-1,
    )
    off_pts = center[None, :] + radius * off_nrm
    _validate_bie_boundary_points(domain, np.vstack([surf_pts, off_pts]))

    l_max = min(n_theta - 1, n_phi // 2 - 1)
    # Precompute spherical harmonic basis matrix Y_surf (n_modes, n_dof)
    tt_f = tt.ravel()
    pp_f = pp.ravel()
    lm_list = [(ell, m) for ell in range(l_max + 1) for m in range(-ell, ell + 1)]
    y_surf = np.empty((len(lm_list), len(tt_f)), dtype=np.complex128)
    y_off = np.empty((len(lm_list), len(t_om_f)), dtype=np.complex128)
    for idx, (ell, m_ord) in enumerate(lm_list):
        y_surf[idx] = sph_harm_y(ell, m_ord, tt_f, pp_f)
        y_off[idx] = sph_harm_y(ell, m_ord, t_om_f, p_om_f)
    y_conj_w = np.conj(y_surf) * w_2d[None, :]
    l_tail_min = max(1, l_max - (l_max // 12)) if l_max >= 12 else l_max
    last_shell_mask = np.array(
        [ell >= l_tail_min for ell, _ in lm_list], dtype=bool
    )
    y_surf_tail = y_surf[last_shell_mask]

    def _ball_tail_ratio(coeffs: np.ndarray, g_vals: np.ndarray) -> float:
        denom_t = max(float(np.max(np.abs(g_vals))), 1e-30)
        u_tail = coeffs[last_shell_mask] @ y_surf_tail
        return float(np.max(np.abs(u_tail)) / denom_t)

    def _solve_fn(
        g_vals: np.ndarray,
        targets: np.ndarray,
        warn_tol: float | None = 1e-8,
    ) -> tuple[np.ndarray, float]:
        coeffs = y_conj_w @ g_vals
        u_surf_recon = coeffs @ y_surf
        denom = max(float(np.max(np.abs(g_vals))), 1e-30)
        b_res = float(np.max(np.abs(u_surf_recon - g_vals)) / denom)
        if warn_tol is not None:
            tail_res = _ball_tail_ratio(coeffs, g_vals)
            if tail_res > warn_tol:
                warnings.warn(
                    f"BIE spectral tail resolution indicator "
                    f"bie_spectral_tail={tail_res:.2e} exceeds {warn_tol:.1e}; "
                    "boundary data has unresolved local features — increase "
                    "bie_order.",
                    UserWarning,
                    stacklevel=3,
                )

        rel = targets - center[None, :]
        r_tgt = np.linalg.norm(rel, axis=1)
        th_tgt = np.arccos(np.clip(rel[:, 2] / np.maximum(r_tgt, 1e-30), -1.0, 1.0))
        ph_tgt = np.arctan2(rel[:, 1], rel[:, 0])

        u_tgt = np.zeros(len(rel), dtype=np.complex128)
        mode_idx = 0
        for ell in range(l_max + 1):
            if kern == "laplace" or param == 0.0:
                rad_ratio = (r_tgt / radius) ** ell
            elif kern == "yukawa":
                rad_ratio = spherical_in(ell, param * r_tgt) / spherical_in(
                    ell, param * radius
                )
            else:
                rad_ratio = spherical_jn(ell, param * r_tgt) / spherical_jn(
                    ell, param * radius
                )
            for m_ord in range(-ell, ell + 1):
                y_t = sph_harm_y(ell, m_ord, th_tgt, ph_tgt)
                u_tgt += coeffs[mode_idx] * rad_ratio * y_t
                mode_idx += 1

        if kern == "helmholtz":
            return u_tgt, b_res
        return np.real(u_tgt), b_res

    def _offnode_fn(
        g_vals: np.ndarray, offnode_data: np.ndarray | None
    ) -> float:
        coeffs = y_conj_w @ g_vals
        tail_res = _ball_tail_ratio(coeffs, g_vals)
        u_off = coeffs @ y_off
        if kern != "helmholtz":
            u_off = np.real(u_off)
        if offnode_data is not None:
            ref = np.asarray(offnode_data)
            denom = max(
                float(np.max(np.abs(g_vals))),
                float(np.max(np.abs(ref))),
                1e-30,
            )
            bdy_res = float(np.max(np.abs(u_off - ref)) / denom)
            return max(bdy_res, tail_res)
        return tail_res

    return IntrinsicBIEOperator(
        domain_name="ball",
        kernel=kern,
        k_or_kappa=param,
        boundary_points=surf_pts,
        n_dof=len(surf_pts),
        gauss_identity_error=0.0,
        _solve_fn=_solve_fn,
        offnode_boundary_points=off_pts,
        _offnode_fn=_offnode_fn,
    )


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
    kern = kernel.lower()
    param = float(k_or_kappa)
    p_dict = domain.geometry_params
    rmaj_raw = p_dict.get("major_radius", 1.0)
    rmin_raw = p_dict.get("minor_radius", 0.35)
    amp_raw = p_dict.get("wave_amp", 0.0)
    m_raw = p_dict.get("m", 0)
    n_raw = p_dict.get("n", 0)
    r_maj = float(rmaj_raw) if isinstance(rmaj_raw, int | float) else 1.0
    r_min = float(rmin_raw) if isinstance(rmin_raw, int | float) else 0.35
    amp = float(amp_raw) if isinstance(amp_raw, int | float) else 0.0
    m_mode = int(m_raw) if isinstance(m_raw, int | float) else 0
    n_mode = int(n_raw) if isinstance(n_raw, int | float) else 0
    center = np.asarray(p_dict.get("center", (0.0, 0.0, 0.0)), dtype=np.float64)

    d_ord, a_th_breaks, a_phi_breaks, r_breaks, s_step = _toroidal_duffy_config(
        duffy_order, r_maj, r_min, amp, m_mode, n_mode
    )

    hole_gap = max(r_maj - r_min - abs(amp), 1e-6 * r_maj)
    hole_ratio = r_min / hole_gap
    hole_scale = min(2.0, 0.85 * math.sqrt(hole_ratio)) if hole_ratio > 1.5 else 1.0
    rel_amp = abs(amp) / max(r_min, 1e-30)

    m_abs = abs(m_mode)
    n_phi_auto = n_phi is None
    if n_phi is None:
        base_phi = 48 if amp == 0.0 else 60
        if amp != 0.0 and m_abs > 0:
            wave_phi = math.ceil(m_abs * (13.5 + 52.0 * rel_amp))
            base_phi = max(base_phi, wave_phi)
        n_phi = max(base_phi, 2 * round(0.5 * base_phi * hole_scale))
    if n_theta is None:
        base_th = 32 if amp == 0.0 else 40
        if amp != 0.0 and abs(n_mode) > 0:
            wave_th = 2 * math.ceil(
                0.5 * abs(n_mode) * (13.5 + 52.0 * rel_amp)
            )
            base_th = max(base_th, wave_th)
        n_theta = max(base_th, 2 * round(0.5 * base_th * hole_scale))
    # Ensure n_phi is divisible by m_abs for rotational symmetry acceleration
    if amp != 0.0 and m_abs > 1 and (n_phi % m_abs) != 0:
        n_phi = math.ceil(n_phi / m_abs) * m_abs
    if n_phi_auto and n_phi % 2 != 0 and (amp == 0.0 or m_abs <= 1):
        n_phi += 1

    # Axisymmetric whenever amp == 0 or m_mode == 0; otherwise m_abs-fold.
    n_sym = (
        n_phi
        if (amp == 0.0 or m_abs == 0)
        else (m_abs if (n_phi % m_abs == 0) else 1)
    )
    n_phi_u = n_phi // n_sym

    # Exact z -> -z (theta -> -theta) reflection symmetry for all even n_theta,
    # plus y -> -y (phi -> -phi) mirror symmetry when n_sym == 1 and n_phi even.
    use_th_mirror = (n_theta % 2 == 0) and (n_theta >= 4)
    use_phi_mirror = (
        (n_sym == 1) and use_th_mirror and (n_phi % 2 == 0) and (n_phi >= 4)
    )
    is_real_kern = kern != "helmholtz"

    h_phi = 2.0 * math.pi / float(n_phi)
    h_th = 2.0 * math.pi / float(n_theta)
    pp, tt = np.meshgrid(
        np.arange(n_phi, dtype=np.float64) * h_phi,
        np.arange(n_theta, dtype=np.float64) * h_th,
        indexing="ij",
    )
    phi_f = pp.ravel()
    th_f = tt.ravel()
    n_dof = n_phi * n_theta
    pts, _, _, _, _ = _eval_torus_surface(
        phi_f, th_f, r_maj, r_min, amp, m_mode, n_mode, center
    )

    # 16 off-node midpoint surface samples strictly between collocation nodes
    ip_off = np.linspace(0, n_phi - 1, min(4, n_phi), dtype=int)
    it_off = np.linspace(0, n_theta - 1, min(4, n_theta), dtype=int)
    po_m, to_m = np.meshgrid(
        (ip_off.astype(np.float64) + 0.5) * h_phi,
        (it_off.astype(np.float64) + 0.5) * h_th,
        indexing="ij",
    )
    off_phi = po_m.ravel()
    off_th = to_m.ravel()
    off_pts, _, _, _, _ = _eval_torus_surface(
        off_phi, off_th, r_maj, r_min, amp, m_mode, n_mode, center
    )
    _validate_bie_boundary_points(domain, np.vstack([pts, off_pts]))

    # Pre-allocation peak-memory check (warn if dense operator exceeds 2 GB)
    n_phi_src = (n_phi // 2 + 1) if use_phi_mirror else n_phi_u
    n_th_src = (n_theta // 2 + 1) if use_th_mirror else n_theta
    n_src = n_phi_src * n_th_src
    est_peak_gb = _estimate_toroidal_bie_peak_gb(
        n_phi,
        n_theta,
        n_sym,
        is_real_kern=is_real_kern,
        use_th_mirror=use_th_mirror,
        use_phi_mirror=use_phi_mirror,
    )
    if est_peak_gb > 2.0:
        warnings.warn(
            f"Toroidal BIE operator (n_phi={n_phi}, n_theta={n_theta}, "
            f"n_dof={n_dof}, n_sym={n_sym}) estimated peak memory "
            f"{est_peak_gb:.2f} GB exceeds 2.0 GB; pass a smaller bie_order "
            "if memory is constrained.",
            UserWarning,
            stacklevel=2,
        )

    r_q, wr_q = _composite_gl(r_breaks, d_ord)
    a_phi_q, wa_phi_q = _composite_gl(a_phi_breaks, d_ord)
    a_th_q, wa_th_q = _composite_gl(a_th_breaks, d_ord)
    dphi_q, dth_q, w_q = _build_periodic_duffy_rule(
        d_ord,
        d_ord,
        a_th_breaks=a_th_breaks,
        a_phi_breaks=a_phi_breaks,
        r_breaks=r_breaks,
    )

    inv_4pi = 1.0 / (4.0 * math.pi)
    dtype = np.complex128 if kern == "helmholtz" else np.float64

    def _eval_dl_kernel_block(
        src_pts: np.ndarray,
        p_c: np.ndarray,
        t_c: np.ndarray,
        w_row: np.ndarray,
    ) -> np.ndarray:
        q_pts, q_nrm, q_jac, _, _ = _eval_torus_surface(
            p_c, t_c, r_maj, r_min, amp, m_mode, n_mode, center
        )
        d = src_pts[:, None, :] - q_pts
        rq2 = np.sum(d * d, axis=-1)
        z_q = rq2 <= 1e-290
        rq2_s = np.where(z_q, 1.0, rq2)
        rq = np.sqrt(rq2_s)
        inv_rq3 = np.where(z_q, 0.0, 1.0 / (rq2_s * rq))
        dn = np.sum(d * q_nrm, axis=-1)
        if kern == "laplace":
            dg_q = -inv_4pi * dn * inv_rq3
        elif kern == "yukawa":
            dg_q = (
                -inv_4pi
                * np.exp(-param * rq)
                * (1.0 + param * rq)
                * dn
                * inv_rq3
            )
        else:
            dg_q = (
                -inv_4pi
                * np.exp(1j * param * rq)
                * (1.0 - 1j * param * rq)
                * dn
                * inv_rq3
            )
        return dg_q * q_jac * w_row[None, :]

    # Separable BLAS-contracted Duffy assembly on the fundamental symmetry
    # slice (n_phi_src x n_th_src): accumulate per-chunk (n_r, m_s*n_theta)
    # and (n_r, m_s*n_phi) buffers and contract over r via BLAS GEMM instead
    # of streaming a_rel_src n_r times through 3D NumPy broadcasts.
    n_r_tot = len(r_q)
    w_phi_rp_t = np.ascontiguousarray(
        _periodic_interp_weights(math.pi * r_q, n_phi).T
    )
    w_phi_rm_t = np.ascontiguousarray(
        _periodic_interp_weights(-math.pi * r_q, n_phi).T
    )
    w_th_rp_t = np.ascontiguousarray(
        _periodic_interp_weights(math.pi * r_q, n_theta).T
    )
    w_th_rm_t = np.ascontiguousarray(
        _periodic_interp_weights(-math.pi * r_q, n_theta).T
    )
    wr_r = (math.pi * math.pi) * wr_q * r_q
    w_th_1_list = [
        _periodic_interp_weights(math.pi * float(r_q[ir]) * a_phi_q, n_theta)
        for ir in range(n_r_tot)
    ]
    w_phi_2_list = [
        _periodic_interp_weights(math.pi * float(r_q[ir]) * a_th_q, n_phi)
        for ir in range(n_r_tot)
    ]

    src_pp, src_tt = np.meshgrid(
        np.arange(n_phi_src, dtype=np.float64) * h_phi,
        np.arange(n_th_src, dtype=np.float64) * h_th,
        indexing="ij",
    )
    src_phi_f = src_pp.ravel()
    src_th_f = src_tt.ravel()
    pts_grid = pts.reshape(n_phi, n_theta, 3)
    src_pts_all = pts_grid[:n_phi_src, :n_th_src, :].reshape(n_src, 3)

    a_rel_src = np.empty((n_src, n_phi, n_theta), dtype=dtype)
    s_chunk = 64

    for s0 in range(0, n_src, s_chunk):
        s1 = min(n_src, s0 + s_chunk)
        m_s = s1 - s0
        p_s = src_phi_f[s0:s1, None]
        t_s = src_th_f[s0:s1, None]
        pts_s = src_pts_all[s0:s1]

        buf_1p = np.empty((n_r_tot, m_s * n_theta), dtype=dtype)
        buf_1m = np.empty((n_r_tot, m_s * n_theta), dtype=dtype)
        buf_2p = np.empty((n_r_tot, m_s * n_phi), dtype=dtype)
        buf_2m = np.empty((n_r_tot, m_s * n_phi), dtype=dtype)

        for ir in range(n_r_tot):
            r_val = float(r_q[ir])
            w_r_val = float(wr_r[ir])
            dp_1 = math.pi * r_val
            dt_1 = dp_1 * a_phi_q
            w_row_1 = w_r_val * wa_phi_q
            w_th_1 = w_th_1_list[ir]

            kw_1p = _eval_dl_kernel_block(
                pts_s, p_s + dp_1, t_s + dt_1[None, :], w_row_1
            )
            kw_1m = _eval_dl_kernel_block(
                pts_s, p_s - dp_1, t_s + dt_1[None, :], w_row_1
            )
            buf_1p[ir] = (kw_1p @ w_th_1).ravel()
            buf_1m[ir] = (kw_1m @ w_th_1).ravel()

            dt_2 = math.pi * r_val
            dp_2 = dt_2 * a_th_q
            w_row_2 = w_r_val * wa_th_q
            w_phi_2 = w_phi_2_list[ir]

            kw_2p = _eval_dl_kernel_block(
                pts_s, p_s + dp_2[None, :], t_s + dt_2, w_row_2
            )
            kw_2m = _eval_dl_kernel_block(
                pts_s, p_s + dp_2[None, :], t_s - dt_2, w_row_2
            )
            buf_2p[ir] = (kw_2p @ w_phi_2).ravel()
            buf_2m[ir] = (kw_2m @ w_phi_2).ravel()

        c12 = (w_phi_rp_t @ buf_1p + w_phi_rm_t @ buf_1m).reshape(
            n_phi, m_s, n_theta
        )
        c34 = (w_th_rp_t @ buf_2p + w_th_rm_t @ buf_2m).reshape(
            n_theta, m_s, n_phi
        )
        a_rel_src[s0:s1] = c12.transpose(1, 0, 2) + c34.transpose(1, 2, 0)

    a_rel_4d = a_rel_src.reshape(n_phi_src, n_th_src, n_phi, n_theta)
    gauss_err = (
        float(np.max(np.abs(np.sum(a_rel_4d, axis=(2, 3)) - 0.5)))
        if kern == "laplace"
        else 0.0
    )
    a_rel_4d[:, :, 0, 0] += 0.5

    _solve_circulant = _build_toroidal_symmetry_solver(
        a_rel_4d,
        n_phi,
        n_theta,
        n_sym,
        is_real_kern=is_real_kern,
        use_th_mirror=use_th_mirror,
        use_phi_mirror=use_phi_mirror,
    )
    del a_rel_src, a_rel_4d

    def _trig_basis_1d(angles: np.ndarray, n_grid: int) -> np.ndarray:
        """Build ``(len(angles), n_grid)`` Fourier basis via unit recurrence."""
        n_a = len(angles)
        out = np.empty((n_a, n_grid), dtype=np.complex128)
        out[:, 0] = 1.0
        if n_grid == 1:
            return out
        z = np.exp(1j * angles)
        half = n_grid // 2
        if n_grid % 2 == 0:
            cur = z
            for k in range(1, half):
                out[:, k] = cur
                out[:, n_grid - k] = np.conj(cur)
                cur = cur * z
            out[:, half] = np.real(cur)
        else:
            cur = z
            for k in range(1, half + 1):
                out[:, k] = cur
                out[:, n_grid - k] = np.conj(cur)
                if k < half:
                    cur = cur * z
        return out

    def _eval_trig_from_hat(
        coeff_hat: np.ndarray, phi_q: np.ndarray, th_q: np.ndarray
    ) -> np.ndarray:
        n_q = len(phi_q)
        out_v = np.empty(n_q, dtype=np.complex128)
        c_t = coeff_hat.T
        chunk_q = 8192
        for q0 in range(0, n_q, chunk_q):
            q1 = min(n_q, q0 + chunk_q)
            ep = _trig_basis_1d(phi_q[q0:q1], n_phi)
            et = _trig_basis_1d(th_q[q0:q1], n_theta)
            out_v[q0:q1] = np.sum(ep * (et @ c_t), axis=1)
        return out_v if kern == "helmholtz" else np.real(out_v)

    def _eval_trig_grid(
        coeff_hat: np.ndarray, phi_1d: np.ndarray, th_1d: np.ndarray
    ) -> np.ndarray:
        ep = _trig_basis_1d(phi_1d, n_phi)
        et = _trig_basis_1d(th_1d, n_theta)
        val = (ep @ coeff_hat) @ et.T
        return val if kern == "helmholtz" else np.real(val)

    # Arc-length bounds per radian for distance-scaled periodic trapezoidal rule
    s_phi_arc = math.hypot(r_maj + r_min + abs(amp), abs(m_mode) * abs(amp))
    s_th_arc = r_min + (1.0 + abs(n_mode)) * abs(amp)

    def _solve_fn(
        g_vals: np.ndarray,
        targets: np.ndarray,
        warn_tol: float | None = 1e-8,
    ) -> tuple[np.ndarray, float]:
        g_arr = np.asarray(g_vals, dtype=dtype)
        sigma, b_res = _solve_circulant(g_arr)
        sig_2d = sigma.reshape(n_phi, n_theta)
        if warn_tol is not None:
            tail_res = max(
                _torus_spectral_tail_ratio(g_arr.reshape(n_phi, n_theta)),
                _torus_spectral_tail_ratio(sig_2d),
            )
            if tail_res > warn_tol:
                warnings.warn(
                    f"BIE spectral tail resolution indicator "
                    f"bie_spectral_tail={tail_res:.2e} exceeds {warn_tol:.1e}; "
                    "boundary data or solved density has unresolved local "
                    "features — increase bie_order.",
                    UserWarning,
                    stacklevel=3,
                )

        sig_hat = np.fft.fft2(sig_2d) / float(n_dof)

        # Precompute angular panels for sinh-Duffy target evaluation
        a1, wa1 = _composite_gl(a_phi_breaks, d_ord)
        a2, wa2 = _composite_gl(a_th_breaks, d_ord)

        n_tgt = len(targets)
        foot_pts = np.empty((n_tgt, 3), dtype=np.float64)
        foot_nrms = np.empty((n_tgt, 3), dtype=np.float64)
        ps_arr = np.empty(n_tgt, dtype=np.float64)
        ts_arr = np.empty(n_tgt, dtype=np.float64)
        for ti, xt in enumerate(targets):
            fp_i, fn_i, ps_i, ts_i = _project_torus_closest_point(
                xt,
                r_maj,
                r_min,
                amp,
                m_mode,
                n_mode,
                center,
                seed_pts=pts,
                seed_phi=phi_f,
                seed_theta=th_f,
            )
            foot_pts[ti] = fp_i
            foot_nrms[ti] = fn_i
            ps_arr[ti] = ps_i
            ts_arr[ti] = ts_i

        if validate_foot_points and n_tgt > 0:
            foot_uv = (
                np.column_stack(
                    [ps_arr / (2.0 * math.pi), ts_arr / (2.0 * math.pi)]
                )
                if domain.surface_parametrization is not None
                else None
            )
            validate_closest_points(
                targets,
                foot_pts,
                domain,
                normals=foot_nrms,
                surface_nodes=pts,
                parametric_uv=foot_uv,
                raise_on_failure=True,
            )

        out = np.zeros(n_tgt, dtype=dtype)
        for ti, xt in enumerate(targets):
            ps = float(ps_arr[ti])
            ts_ = float(ts_arr[ti])
            p0, _, _, tp0, tt0 = _eval_torus_surface(
                np.array([ps]),
                np.array([ts_]),
                r_maj,
                r_min,
                amp,
                m_mode,
                n_mode,
                center,
            )
            dist_w = float(np.linalg.norm(p0[0] - xt))
            sig_star = _eval_trig_from_hat(
                sig_hat, np.array([ps]), np.array([ts_])
            )[0]
            if dist_w >= 0.15 * r_min:
                # Deep interior target (dist_w >= 0.15 * r_min): periodic
                # trapezoidal rule with ceil(34 * s / d) nodes per direction
                # maintains spacing h <= d / 5.4 so the smooth kernel pole
                # stays well outside the trapezoidal strip without Duffy stretch.
                np_e = max(2 * n_phi, math.ceil(34.0 * s_phi_arc / dist_w))
                nt_e = max(2 * n_theta, math.ceil(34.0 * s_th_arc / dist_w))
                pg_e = np.linspace(0.0, 2.0 * math.pi, np_e, endpoint=False)
                tg_e = np.linspace(0.0, 2.0 * math.pi, nt_e, endpoint=False)
                w_cell = (2.0 * math.pi / float(np_e)) * (
                    2.0 * math.pi / float(nt_e)
                )
                sig_2d = _eval_trig_grid(sig_hat, pg_e, tg_e)
                acc_val: complex | float = 0.0j if kern == "helmholtz" else 0.0
                phi_chunk = 128
                for p0_i in range(0, np_e, phi_chunk):
                    p1_i = min(np_e, p0_i + phi_chunk)
                    pp_c, tt_c = np.meshgrid(
                        pg_e[p0_i:p1_i], tg_e, indexing="ij"
                    )
                    qp, qn, qj, _, _ = _eval_torus_surface(
                        pp_c.ravel(),
                        tt_c.ravel(),
                        r_maj,
                        r_min,
                        amp,
                        m_mode,
                        n_mode,
                        center,
                    )
                    sig_q = sig_2d[p0_i:p1_i, :].ravel()
                    dq = xt[None, :] - qp
                    rq2 = np.sum(dq * dq, axis=1)
                    z_m = rq2 <= 1e-290
                    rq2_s = np.where(z_m, 1.0, rq2)
                    rq_ = np.sqrt(rq2_s)
                    inv_r3 = np.where(z_m, 0.0, 1.0 / (rq2_s * rq_))
                    dn = np.sum(dq * qn, axis=1)
                    dg_lap = -inv_4pi * dn * inv_r3
                    if kern == "laplace":
                        acc_val += np.sum(qj * dg_lap * (sig_q - sig_star))
                    elif kern == "yukawa":
                        kr = param * rq_
                        ek = np.exp(-kr)
                        reg_f = np.where(
                            kr < 1e-3,
                            -0.5 * kr * kr + (kr**3) / 3.0,
                            ek * (1.0 + kr) - 1.0,
                        )
                        dg_reg = -inv_4pi * reg_f * dn * inv_r3
                        acc_val += np.sum(
                            qj
                            * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
                        )
                    else:
                        kr = param * rq_
                        eik = np.exp(1j * kr)
                        reg_f = np.where(
                            kr < 1e-3,
                            0.5 * kr * kr + (1j / 3.0) * (kr**3),
                            eik * (1.0 - 1j * kr) - 1.0,
                        )
                        dg_reg = -inv_4pi * reg_f * dn * inv_r3
                        acc_val += np.sum(
                            qj
                            * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
                        )
                out[ti] = sig_star + w_cell * acc_val
            else:
                sp_mag = float(np.linalg.norm(tp0[0]))
                st_mag = float(np.linalg.norm(tt0[0]))
                # Sinh-stretched radial Duffy on [0, 1] for near-wall targets.
                denom_r = max(math.pi * min(sp_mag, st_mag), 1e-30)
                delta_r = max(dist_w / denom_r, 1e-10)
                s_max = math.asinh(1.0 / delta_r)
                n_seg = max(2, math.ceil(s_max / s_step))
                sq, wsq = _composite_gl(
                    np.linspace(0.0, s_max, n_seg + 1), d_ord
                )
                rq = np.clip(delta_r * np.sinh(sq), 0.0, 1.0)
                wrq = wsq * delta_r * np.cosh(sq) * rq

                rr1, aa1 = np.meshgrid(rq, a1, indexing="ij")
                rr2, aa2 = np.meshgrid(rq, a2, indexing="ij")
                w1 = (math.pi * math.pi) * np.outer(wrq, wa1).ravel()
                w2 = (math.pi * math.pi) * np.outer(wrq, wa2).ravel()
                dp_e = np.concatenate(
                    [
                        math.pi * rr1.ravel(),
                        -math.pi * rr1.ravel(),
                        math.pi * rr2.ravel() * aa2.ravel(),
                        math.pi * rr2.ravel() * aa2.ravel(),
                    ]
                )
                dt_e = np.concatenate(
                    [
                        math.pi * rr1.ravel() * aa1.ravel(),
                        math.pi * rr1.ravel() * aa1.ravel(),
                        math.pi * rr2.ravel(),
                        -math.pi * rr2.ravel(),
                    ]
                )
                we = np.concatenate([w1, w1, w2, w2])
                pq, tq = ps + dp_e, ts_ + dt_e
                qp, qn, qj, _, _ = _eval_torus_surface(
                    pq, tq, r_maj, r_min, amp, m_mode, n_mode, center
                )
                sig_q = _eval_trig_from_hat(sig_hat, pq, tq)
                dq = xt[None, :] - qp
                rq2 = np.sum(dq * dq, axis=1)
                z_m = rq2 <= 1e-290
                rq2_s = np.where(z_m, 1.0, rq2)
                rq_ = np.sqrt(rq2_s)
                inv_r3 = np.where(z_m, 0.0, 1.0 / (rq2_s * rq_))
                dn = np.sum(dq * qn, axis=1)
                dg_lap = -inv_4pi * dn * inv_r3
                if kern == "laplace":
                    out[ti] = sig_star + np.sum(
                        we * qj * dg_lap * (sig_q - sig_star)
                    )
                elif kern == "yukawa":
                    kr = param * rq_
                    ek = np.exp(-kr)
                    reg_f = np.where(
                        kr < 1e-3,
                        -0.5 * kr * kr + (kr**3) / 3.0,
                        ek * (1.0 + kr) - 1.0,
                    )
                    dg_reg = -inv_4pi * reg_f * dn * inv_r3
                    out[ti] = sig_star + np.sum(
                        we * qj * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
                    )
                else:
                    kr = param * rq_
                    eik = np.exp(1j * kr)
                    reg_f = np.where(
                        kr < 1e-3,
                        0.5 * kr * kr + (1j / 3.0) * (kr**3),
                        eik * (1.0 - 1j * kr) - 1.0,
                    )
                    dg_reg = -inv_4pi * reg_f * dn * inv_r3
                    out[ti] = sig_star + np.sum(
                        we * qj * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
                    )

        return out, b_res

    def _eval_sinh_duffy_point(
        sig_hat: np.ndarray,
        xt: np.ndarray,
        ps: float,
        ts_: float,
        dist_w: float,
        sp_mag: float,
        st_mag: float,
        sig_star: complex | float,
        q_duffy: int,
    ) -> complex | float:
        """Evaluate near-wall double-layer potential with sinh-Duffy order."""
        a1_l, wa1_l = _composite_gl(a_phi_breaks, q_duffy)
        a2_l, wa2_l = _composite_gl(a_th_breaks, q_duffy)
        denom_r = max(math.pi * min(sp_mag, st_mag), 1e-12)
        delta_r = max(dist_w / denom_r, 1e-10)
        s_max = math.asinh(1.0 / delta_r)
        n_seg = max(2, math.ceil(s_max / s_step))
        sq, wsq = _composite_gl(np.linspace(0.0, s_max, n_seg + 1), q_duffy)
        rq = np.clip(delta_r * np.sinh(sq), 0.0, 1.0)
        wrq = wsq * delta_r * np.cosh(sq) * rq

        rr1, aa1 = np.meshgrid(rq, a1_l, indexing="ij")
        rr2, aa2 = np.meshgrid(rq, a2_l, indexing="ij")
        w1 = (math.pi * math.pi) * np.outer(wrq, wa1_l).ravel()
        w2 = (math.pi * math.pi) * np.outer(wrq, wa2_l).ravel()
        dp_e = np.concatenate(
            [
                math.pi * rr1.ravel(),
                -math.pi * rr1.ravel(),
                math.pi * rr2.ravel() * aa2.ravel(),
                math.pi * rr2.ravel() * aa2.ravel(),
            ]
        )
        dt_e = np.concatenate(
            [
                math.pi * rr1.ravel() * aa1.ravel(),
                math.pi * rr1.ravel() * aa1.ravel(),
                math.pi * rr2.ravel(),
                -math.pi * rr2.ravel(),
            ]
        )
        we = np.concatenate([w1, w1, w2, w2])
        pq, tq = ps + dp_e, ts_ + dt_e
        qp, qn, qj, _, _ = _eval_torus_surface(
            pq, tq, r_maj, r_min, amp, m_mode, n_mode, center
        )
        sig_q = _eval_trig_from_hat(sig_hat, pq, tq)
        dq = xt[None, :] - qp
        rq2 = np.sum(dq * dq, axis=1)
        z_m = rq2 <= 1e-290
        rq2_s = np.where(z_m, 1.0, rq2)
        rq_ = np.sqrt(rq2_s)
        inv_r3 = np.where(z_m, 0.0, 1.0 / (rq2_s * rq_))
        dn = np.sum(dq * qn, axis=1)
        dg_lap = -inv_4pi * dn * inv_r3
        if kern == "laplace":
            return sig_star + np.sum(we * qj * dg_lap * (sig_q - sig_star))
        if kern == "yukawa":
            kr = param * rq_
            ek = np.exp(-kr)
            reg_f = np.where(
                kr < 1e-3,
                -0.5 * kr * kr + (kr**3) / 3.0,
                ek * (1.0 + kr) - 1.0,
            )
            dg_reg = -inv_4pi * reg_f * dn * inv_r3
            return sig_star + np.sum(
                we * qj * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
            )
        kr = param * rq_
        eik = np.exp(1j * kr)
        reg_f = np.where(
            kr < 1e-3,
            0.5 * kr * kr + (1j / 3.0) * (kr**3),
            eik * (1.0 - 1j * kr) - 1.0,
        )
        dg_reg = -inv_4pi * reg_f * dn * inv_r3
        return sig_star + np.sum(
            we * qj * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
        )

    def _offnode_fn(
        g_vals: np.ndarray, offnode_data: np.ndarray | None
    ) -> float:
        g_arr = np.asarray(g_vals, dtype=dtype)
        sigma, _ = _solve_circulant(g_arr)
        sig_hat = np.fft.fft2(sigma.reshape(n_phi, n_theta)) / float(n_dof)
        # 1. On-surface off-node boundary residual evaluated using the operator's
        # own Duffy order d_ord (not an artificially inflated rule).
        dp_r, dt_r, w_r = dphi_q, dth_q, w_q
        u_mid = np.empty(len(off_phi), dtype=dtype)
        for ki in range(len(off_phi)):
            pm = float(off_phi[ki])
            tm = float(off_th[ki])
            sig_m = _eval_trig_from_hat(
                sig_hat, np.array([pm]), np.array([tm])
            )[0]
            pq = pm + dp_r
            tq = tm + dt_r
            qp, qn, qj, _, _ = _eval_torus_surface(
                pq, tq, r_maj, r_min, amp, m_mode, n_mode, center
            )
            sig_q = _eval_trig_from_hat(sig_hat, pq, tq)
            dq = off_pts[ki][None, :] - qp
            rq2 = np.sum(dq * dq, axis=1)
            z_m = rq2 <= 1e-290
            rq2_s = np.where(z_m, 1.0, rq2)
            rq_ = np.sqrt(rq2_s)
            inv_r3 = np.where(z_m, 0.0, 1.0 / (rq2_s * rq_))
            dn = np.sum(dq * qn, axis=1)
            dg_lap = -inv_4pi * dn * inv_r3
            if kern == "laplace":
                u_mid[ki] = sig_m + np.sum(w_r * qj * dg_lap * (sig_q - sig_m))
            elif kern == "yukawa":
                kr = param * rq_
                ek = np.exp(-kr)
                reg_f = np.where(
                    kr < 1e-3,
                    -0.5 * kr * kr + (kr**3) / 3.0,
                    ek * (1.0 + kr) - 1.0,
                )
                dg_reg = -inv_4pi * reg_f * dn * inv_r3
                u_mid[ki] = sig_m + np.sum(
                    w_r * qj * (dg_lap * (sig_q - sig_m) + dg_reg * sig_q)
                )
            else:
                kr = param * rq_
                eik = np.exp(1j * kr)
                reg_f = np.where(
                    kr < 1e-3,
                    0.5 * kr * kr + (1j / 3.0) * (kr**3),
                    eik * (1.0 - 1j * kr) - 1.0,
                )
                dg_reg = -inv_4pi * reg_f * dn * inv_r3
                u_mid[ki] = sig_m + np.sum(
                    w_r * qj * (dg_lap * (sig_q - sig_m) + dg_reg * sig_q)
                )
        if offnode_data is not None:
            ref_mid = np.asarray(offnode_data, dtype=dtype)
        else:
            g_hat = np.fft.fft2(g_arr.reshape(n_phi, n_theta)) / float(n_dof)
            ref_mid = _eval_trig_from_hat(g_hat, off_phi, off_th)
        denom = max(
            float(np.max(np.abs(g_arr))),
            float(np.max(np.abs(ref_mid))),
            1e-30,
        )
        bdy_res = float(np.max(np.abs(u_mid - ref_mid)) / denom)

        # 2. Near-wall sinh-Duffy quadrature error probe at interior points
        # slightly inside the boundary (d ~ 1e-3 * r_eff), comparing the user's
        # duffy_order against a refined rule so near-wall quadrature errors are
        # never hidden behind a separate boundary-only rule.
        r_eff = max(r_min - abs(amp), 0.1 * r_min)
        d_probe = 1e-3 * r_eff
        d_ref = min(max(d_ord + 16, round(1.5 * d_ord)), 72)
        probe_idx = np.linspace(0, len(off_phi) - 1, min(6, len(off_phi)), dtype=int)
        near_res = 0.0
        for ki in probe_idx:
            pm = float(off_phi[ki])
            tm = float(off_th[ki])
            p0, n0, _, tp0, tt0 = _eval_torus_surface(
                np.array([pm]),
                np.array([tm]),
                r_maj,
                r_min,
                amp,
                m_mode,
                n_mode,
                center,
            )
            x_probe = p0[0] - d_probe * n0[0]
            sig_m = _eval_trig_from_hat(
                sig_hat, np.array([pm]), np.array([tm])
            )[0]
            sp_m = float(np.linalg.norm(tp0[0]))
            st_m = float(np.linalg.norm(tt0[0]))
            u_user = _eval_sinh_duffy_point(
                sig_hat, x_probe, pm, tm, d_probe, sp_m, st_m, sig_m, d_ord
            )
            u_ref = _eval_sinh_duffy_point(
                sig_hat, x_probe, pm, tm, d_probe, sp_m, st_m, sig_m, d_ref
            )
            near_res = max(near_res, float(abs(u_user - u_ref) / denom))

        tail_res = max(
            _torus_spectral_tail_ratio(g_arr.reshape(n_phi, n_theta)),
            _torus_spectral_tail_ratio(sigma.reshape(n_phi, n_theta)),
        )
        return max(bdy_res, near_res, tail_res)

    return IntrinsicBIEOperator(
        domain_name=domain.geometry_kind,
        kernel=kern,
        k_or_kappa=param,
        boundary_points=pts,
        n_dof=n_dof,
        gauss_identity_error=gauss_err,
        _solve_fn=_solve_fn,
        offnode_boundary_points=off_pts,
        _offnode_fn=_offnode_fn,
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
    """Build and factor an intrinsic-chart homogeneous Dirichlet BIE operator.

    Dispatches strictly on :attr:`SmoothDomain3D.geometry_kind` (never on the
    informational ``name`` label) and verifies that ``domain.phi`` and
    ``domain.grad_phi`` agree with the analytic surface geometry.

    Args:
        domain: Smooth 3D domain constructed with ``geometry_kind`` in
            ``{"ball", "torus", "wavy_torus"}`` and matching ``phi``/``grad_phi``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening ``kappa`` or wave number ``k``.
        bie_order: Resolution control (polar order ``n_theta`` on ball;
            toroidal ``n_phi`` on torus/wavy torus with ``n_theta`` scaled
            proportionally).
        duffy_order: Gauss-Legendre order per Duffy panel on toroidal surfaces,
            or ``"auto"`` (default) to scale automatically with ``r/R`` and
            inner-hole proximity.
        validate_foot_points: When ``True`` (default), validate closest-point
            projections during toroidal near-wall evaluation via
            :func:`validate_closest_points`.

    Returns:
        A reusable factored :class:`IntrinsicBIEOperator`.
    """
    verified_kind = _verify_analytic_geometry(domain)
    if verified_kind == "ball":
        n_th = int(bie_order) if bie_order is not None else 24
        return _build_ball_bie_operator(
            domain, kernel, k_or_kappa, n_theta=n_th, n_phi=2 * n_th
        )
    if verified_kind in {"torus", "wavy_torus"}:
        if bie_order is not None:
            n_phi = int(bie_order)
            n_th = max(24, round(0.67 * n_phi))
        else:
            n_phi = None
            n_th = None
        return _build_toroidal_bie_operator(
            domain,
            kernel,
            k_or_kappa,
            n_phi=n_phi,
            n_theta=n_th,
            duffy_order=duffy_order,
            validate_foot_points=validate_foot_points,
        )
    raise ValueError(
        "intrinsic BIE requires a verified analytic domain with geometry_kind "
        "in {'ball', 'torus', 'wavy_torus'} matching phi/grad_phi "
        f"(got geometry_kind={domain.geometry_kind!r}, name={domain.name!r}; "
        "note that domain.name is an informational label and not a geometry switch)"
    )
