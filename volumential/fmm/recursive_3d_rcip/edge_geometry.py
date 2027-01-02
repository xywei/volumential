# SPDX-License-Identifier: MIT
"""3D curved-edge geometries, result containers, and cost accounting."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class SphericalLens3D:
    """Axisymmetric 3D curved lens formed by two spherical caps."""

    def __init__(self, radius: float = 0.5, half_angle_deg: float = 30.0) -> None:
        self.radius, self.alpha = float(radius), math.radians(half_angle_deg)
        self.sphere_r = self.radius / math.sin(self.alpha)
        self.z_off = self.sphere_r * math.cos(self.alpha)
        self.arc_scale = self.sphere_r * self.alpha
        self.name = f"3d_curved_lens_{round(2.0 * half_angle_deg)}deg"

    def eval_meridian(
        self, cap: int, u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate meridian ``(r, z, nr, nz, jac)`` at ``u in [0, 1]``."""
        psi = self.alpha * (1.0 - np.asarray(u, dtype=float))
        r = self.sphere_r * np.sin(psi)
        z = cap * (self.sphere_r * np.cos(psi) - self.z_off)
        return r, z, np.sin(psi), cap * np.cos(psi), r * self.arc_scale

    def eval_surface(
        self, cap: int, phi: np.ndarray, u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate 3D positions, outward unit normals, and surface Jacobians."""
        pb, ub = np.broadcast_arrays(np.asarray(phi, float), np.asarray(u, float))
        r, z, nr, nz, jac = self.eval_meridian(cap, ub)
        cp, sp = np.cos(pb), np.sin(pb)
        return (
            np.stack([r * cp, r * sp, z], axis=-1),
            np.stack([nr * cp, nr * sp, nz], axis=-1), jac,
        )

class VariableDihedralRidge3D:
    """Non-planar 3D curved ridge with spatially varying dihedral angle."""

    def __init__(
        self, radius: float = 0.5, saddle_amp: float = 0.10,
        slope_mean: float = 0.70, slope_var: float = 0.22,
    ) -> None:
        self.radius, self.saddle_amp = float(radius), float(saddle_amp)
        self.slope_mean, self.slope_var = float(slope_mean), float(slope_var)
        self.name = "3d_variable_dihedral_curved_ridge"

    def dihedral_angle_deg(self, phi: np.ndarray) -> np.ndarray:
        """Return exact interior dihedral angle in degrees along the ridge."""
        pa = np.asarray(phi, dtype=float)
        u0 = np.zeros_like(pa)
        n_p, n_m = self.eval_surface(+1, pa, u0)[1], self.eval_surface(-1, pa, u0)[1]
        return np.rad2deg(
            np.pi - np.arccos(np.clip(np.sum(n_p * n_m, axis=-1), -1.0, 1.0)),
        )

    def eval_surface(
        self, cap: int, phi: np.ndarray, u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate 3D positions, outward unit normals, and surface Jacobians."""
        pb, ub = np.broadcast_arrays(np.asarray(phi, float), np.asarray(u, float))
        a, cz, t0, t1 = self.radius, self.saddle_amp, self.slope_mean, self.slope_var
        cp, sp, c2p, s2p = np.cos(pb), np.sin(pb), np.cos(2 * pb), np.sin(2 * pb)
        r = a * (1.0 - ub)
        fr, g_fn = 0.5 * (a * a - r * r) / a, t0 + t1 * (r / a) * cp
        z = cz * r * r * c2p + cap * fr * g_fn
        dz_dr = 2.0 * cz * r * c2p + cap * ((-r / a) * g_fn + fr * (t1 * cp / a))
        dz_dp = -2.0 * cz * r * r * s2p + cap * fr * (-t1 * (r / a) * sp)
        px_p, py_p, pz_p = -r * sp, r * cp, dz_dp
        px_u, py_u, pz_u = -a * cp, -a * sp, -a * dz_dr
        sgn = -1.0 if cap < 0 else 1.0
        nx = sgn * (py_p * pz_u - pz_p * py_u)
        ny = sgn * (pz_p * px_u - px_p * pz_u)
        nz = sgn * (px_p * py_u - py_p * px_u)
        jac = np.sqrt(nx * nx + ny * ny + nz * nz)
        with np.errstate(divide="ignore", invalid="ignore"):
            ij = np.where(jac > 0.0, 1.0 / jac, 0.0)
        return (
            np.stack([r * cp, r * sp, z], axis=-1),
            np.stack([nx * ij, ny * ij, nz * ij], axis=-1), jac,
        )

@dataclass(frozen=True)
class RecursiveRCIP3DEdgeResult:
    """Result summary for a 3D curved-edge recursive RCIP solve."""

    geometry: str
    pde: str
    param: float
    n_coarse: int
    n_fine: int
    compression_ratio: float
    flops_reduction: float
    gmres_iters: int
    setup_time_s: float
    solve_time_s: float
    err_interior: float
    err_near_edge: float
    near_edge_distance: float
    extra_target_errors: tuple[float, ...] = ()
    l_top: int = 0
    chebyshev_nodes: tuple[int, int] = (0, 0)
    setup_equiv_fine_matvecs: float = 0.0
    solve_equiv_fine_matvecs: float = 0.0
    total_cost_in_equiv_fine_matvecs: float = 0.0

def ridge_local_cross_section_params(
    surf: VariableDihedralRidge3D, phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact normal-plane dihedral angle and arm-length ratio on a ridge."""
    pa = np.asarray(phi, dtype=float)
    a, cz = surf.radius, surf.saddle_amp
    cp, sp, c2p, s2p = np.cos(pa), np.sin(pa), np.cos(2 * pa), np.sin(2 * pa)
    t_phi = np.stack([-a * sp, a * cp, -2.0 * cz * a * a * s2p], axis=-1)
    th = t_phi / np.linalg.norm(t_phi, axis=-1, keepdims=True)
    g0 = surf.slope_mean + surf.slope_var * cp
    wp = np.stack([-a * cp, -a * sp, a * (g0 - 2.0 * cz * a * c2p)], axis=-1)
    wn = np.stack([-a * cp, -a * sp, a * (-g0 - 2.0 * cz * a * c2p)], axis=-1)
    vp = wp - np.sum(wp * th, axis=-1, keepdims=True) * th
    vn = wn - np.sum(wn * th, axis=-1, keepdims=True) * th
    lp, ln = np.linalg.norm(vp, axis=-1), np.linalg.norm(vn, axis=-1)
    ang = np.arccos(np.clip(np.sum(vp * vn, axis=-1) / (lp * ln), -1.0, 1.0))
    return ang, ln / lp

def compute_ridge_equivalent_fine_matvecs(
    *, mode: str, n_phi: int, p_u: int, n_sub: int, gmres_iters: int,
    pde: str = "laplace", n_cap: int = 2, l_top: int = 6, m_theta: int = 12,
    m_gamma: int = 7, use_doubling: bool = True, include_unwind_setup: bool = False,
    uncompressed_gmres_iters: int | None = None,
) -> dict[str, float]:
    """Compute exact counted FLOPs in equivalent uncompressed fine-mesh matvecs."""
    if mode not in {"chebyshev_hybrid", "exact_coupled"}:
        raise ValueError(f"Unsupported mode: {mode!r}")
    c_ar, c_rc = (4.0, 2.0) if pde == "helmholtz" else (1.0, 1.0)
    n_sh = 2 * n_phi * p_u
    n_fine = (n_sub + 1 + n_cap) * n_sh
    fine_mv = 2.0 * c_ar * float(n_fine) ** 2
    if mode == "exact_coupled":
        n_coarse = (2 + n_cap) * n_sh
        tbl_f = (
            (8.0 / 3.0) * c_ar * float(2 * n_sh) ** 3
            + max(n_sub - 1, 0) * (28.0 + 2.0 / 3.0) * c_ar * float(n_sh) ** 3
        )
        cheb_f, setup_f = 0.0, tbl_f
        solve_f = float(gmres_iters) * 2.0 * c_ar * float(n_coarse) ** 2
    else:
        n_coarse, n_lvl = (2 + l_top + n_cap) * n_sh, max(n_sub - l_top, 2) - 1
        no1, ncb1, nq = 2 * p_u, 4 * p_u, max(36, 3 * p_u + 12)
        q1 = 18.0 * (2.0 * p_u * nq * p_u + 15.0 * p_u * nq)
        b1 = (8.0 / 3.0) * float(ncb1) ** 3
        if include_unwind_setup or not use_doubling:
            rec1 = float(n_lvl) * (
                (2.0 / 3.0) * no1**3 + 10.0 * ncb1**2 * no1 + 4.0 * no1**2 * ncb1
            )
        else:
            ns = int(n_lvl.bit_length() - 1 + n_lvl.bit_count() - 1)
            sb1 = (2.0 / 3.0) * no1**3 + 2.0 * no1 * (no1 + ncb1) ** 2
            rec1 = sb1 + (ns * 56.0 + 26.0) / 3.0 * float(ncb1) ** 3
        tbl_f = float(m_theta * m_gamma) * (q1 + b1 + rec1)
        cheb_f = 4.0 * float(n_phi * m_theta * (1 if m_gamma == 1 else m_gamma + 1))
        cheb_f *= float(ncb1**2)
        setup_f = tbl_f + cheb_f
        solve_f = float(gmres_iters) * (
            2.0 * c_ar * float(n_coarse) ** 2 + 2.0 * c_rc * float(n_phi * ncb1**2)
        )
    tot_f = setup_f + solve_f
    uncomp = (
        float(uncompressed_gmres_iters) if uncompressed_gmres_iters is not None
        else (28.0 if pde == "helmholtz" else 22.0)
    )
    return {
        "n_coarse": float(n_coarse), "n_fine": float(n_fine),
        "compression_ratio": float(n_fine) / float(n_coarse),
        "arithmetic_factor": c_ar, "fine_graded_matvec_flops": fine_mv,
        "table_setup_flops": tbl_f, "cheb_interp_flops": cheb_f,
        "setup_flops_total": setup_f, "solve_flops_dense": solve_f,
        "total_flops_including_setup": tot_f,
        "setup_equiv_fine_matvecs": setup_f / fine_mv,
        "solve_equiv_fine_matvecs": solve_f / fine_mv,
        "total_cost_in_equiv_fine_matvecs": tot_f / fine_mv,
        "uncompressed_fine_solve_equiv_matvecs": uncomp,
    }
