# SPDX-License-Identifier: MIT
"""3D curved-edge geometries, result containers, and cost accounting."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Geometry 2: 3D Curved Edges (60-deg Lens & Variable-Dihedral Curved Ridge)
# ---------------------------------------------------------------------------


class SphericalLens3D:
    """Axisymmetric 3D curved lens formed by two spherical caps.

    Diameter is ``2 * radius`` (default ``1.0``) with interior dihedral angle
    ``2 * half_angle_deg`` (default ``60`` degrees) along the equator
    ``r = radius, z = 0``.
    """

    def __init__(self, radius: float = 0.5, half_angle_deg: float = 30.0) -> None:
        self.radius = float(radius)
        self.alpha = math.radians(half_angle_deg)
        self.sphere_r = self.radius / math.sin(self.alpha)
        self.z_off = self.sphere_r * math.cos(self.alpha)
        self.arc_scale = self.sphere_r * self.alpha
        self.name = f"3d_curved_lens_{round(2.0 * half_angle_deg)}deg"

    def eval_meridian(
        self,
        cap: int,
        u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate meridian coordinates ``(r, z, nr, nz, jac)`` at ``u in [0, 1]``.

        Parameters:
            cap: ``+1`` for upper cap, ``-1`` for lower cap.
            u: Across-edge coordinate (``u = 0`` on the edge, ``u = 1`` at pole).

        Returns:
            Tuple ``(r, z, nr, nz, jac)``.
        """
        u_arr = np.asarray(u, dtype=float)
        psi = self.alpha * (1.0 - u_arr)
        r = self.sphere_r * np.sin(psi)
        z = cap * (self.sphere_r * np.cos(psi) - self.z_off)
        nr = np.sin(psi)
        nz = cap * np.cos(psi)
        jac = r * self.arc_scale
        return r, z, nr, nz, jac

    def eval_surface(
        self,
        cap: int,
        phi: np.ndarray,
        u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate 3D positions, outward unit normals, and surface Jacobians.

        Parameters:
            cap: ``+1`` for upper cap, ``-1`` for lower cap.
            phi: Azimuthal angles in radians.
            u: Across-edge coordinate in ``[0, 1]``.

        Returns:
            Tuple ``(pos, normal, jac)``.
        """
        phi_b, u_b = np.broadcast_arrays(
            np.asarray(phi, dtype=float), np.asarray(u, dtype=float)
        )
        r, z, nr, nz, jac = self.eval_meridian(cap, u_b)
        cp = np.cos(phi_b)
        sp = np.sin(phi_b)
        pos = np.stack([r * cp, r * sp, z], axis=-1)
        nrm = np.stack([nr * cp, nr * sp, nz], axis=-1)
        return pos, nrm, jac


class VariableDihedralRidge3D:
    """Non-planar 3D curved ridge with spatially varying dihedral angle.

    Both upper and lower caps are smooth polynomials on the disk
    :math:`x^2 + y^2 \\le a^2` meeting along a non-planar 3D saddle curve with
    dihedral angle varying over roughly :math:`[51^\\circ, 85^\\circ]`.
    """

    def __init__(
        self,
        radius: float = 0.5,
        saddle_amp: float = 0.10,
        slope_mean: float = 0.70,
        slope_var: float = 0.22,
    ) -> None:
        self.radius = float(radius)
        self.saddle_amp = float(saddle_amp)
        self.slope_mean = float(slope_mean)
        self.slope_var = float(slope_var)
        self.name = "3d_variable_dihedral_curved_ridge"

    def dihedral_angle_deg(self, phi: np.ndarray) -> np.ndarray:
        """Return exact interior dihedral angle in degrees along the ridge.

        Parameters:
            phi: Azimuthal angle(s) in radians.

        Returns:
            Interior dihedral angle(s) in degrees.
        """
        phi_arr = np.asarray(phi, dtype=float)
        u_zero = np.zeros_like(phi_arr)
        _, n_pos, _ = self.eval_surface(+1, phi_arr, u_zero)
        _, n_neg, _ = self.eval_surface(-1, phi_arr, u_zero)
        cos_ext = np.clip(np.sum(n_pos * n_neg, axis=-1), -1.0, 1.0)
        return np.rad2deg(np.pi - np.arccos(cos_ext))

    def eval_surface(
        self,
        cap: int,
        phi: np.ndarray,
        u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate 3D positions, outward unit normals, and surface Jacobians.

        Parameters:
            cap: ``+1`` for upper cap, ``-1`` for lower cap.
            phi: Azimuthal angle(s) in radians.
            u: Across-edge coordinate in ``[0, 1]`` (``u = 0`` on the ridge).

        Returns:
            Tuple ``(pos, normal, jac)``.
        """
        phi_b, u_b = np.broadcast_arrays(
            np.asarray(phi, dtype=float), np.asarray(u, dtype=float)
        )
        a = self.radius
        cz = self.saddle_amp
        t0 = self.slope_mean
        t1 = self.slope_var
        cp = np.cos(phi_b)
        sp = np.sin(phi_b)
        r = a * (1.0 - u_b)
        dr_du = -a
        x = r * cp
        y = r * sp

        f_r = 0.5 * (a * a - r * r) / a
        df_dr = -r / a
        g_fn = t0 + t1 * (r / a) * cp
        dg_dr = t1 * cp / a
        dg_dp = -t1 * (r / a) * sp

        c2p = np.cos(2.0 * phi_b)
        s2p = np.sin(2.0 * phi_b)
        z_base = cz * r * r * c2p
        dzb_dr = 2.0 * cz * r * c2p
        dzb_dp = -2.0 * cz * r * r * s2p

        z = z_base + cap * f_r * g_fn
        dz_dr = dzb_dr + cap * (df_dr * g_fn + f_r * dg_dr)
        dz_dp = dzb_dp + cap * (f_r * dg_dp)

        px_p = -r * sp
        py_p = r * cp
        pz_p = dz_dp
        px_u = dr_du * cp
        py_u = dr_du * sp
        pz_u = dz_dr * dr_du

        nx = py_p * pz_u - pz_p * py_u
        ny = pz_p * px_u - px_p * pz_u
        nz = px_p * py_u - py_p * px_u
        if cap < 0:
            nx, ny, nz = -nx, -ny, -nz
        jac = np.sqrt(nx * nx + ny * ny + nz * nz)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_j = np.where(jac > 0.0, 1.0 / jac, 0.0)
        pos = np.stack([x, y, z], axis=-1)
        nrm = np.stack([nx * inv_j, ny * inv_j, nz * inv_j], axis=-1)
        return pos, nrm, jac


@dataclass(frozen=True)
class RecursiveRCIP3DEdgeResult:
    """Result summary for a 3D curved-edge recursive RCIP solve.

    Parameters:
        geometry: Geometry name.
        pde: PDE name.
        param: PDE parameter.
        n_coarse: Coarse compressed DOF count solved in GMRES.
        n_fine: Equivalent fine graded DOF count.
        compression_ratio: ``n_fine / n_coarse``.
        flops_reduction: Dense matvec FLOP ratio ``(n_fine / n_coarse)**2``.
        gmres_iters: GMRES iteration count on the compressed system.
        setup_time_s: Wall-clock seconds for recursive RCIP setup.
        solve_time_s: Wall-clock seconds for compressed GMRES solve.
        err_interior: Relative potential error at an interior point.
        err_near_edge: Relative potential error at the near-edge target.
        near_edge_distance: Physical distance from the curved edge.
        extra_target_errors: Optional tuple of relative potential errors at
            user-supplied ``extra_targets``.
        l_top: Number of outer true-3D graded levels kept explicitly in the
            coarse system (``0`` for exact coupled mode or full-depth
            interpolation).
        chebyshev_nodes: Tuple ``(m_theta, m_gamma)`` of Chebyshev sample
            counts used for deep RCIP setup compression (``(0, 0)`` for exact
            coupled mode).
        setup_equiv_fine_matvecs: Local RCIP setup FLOPs expressed in
            equivalent uncompressed fine-mesh matvecs.
        solve_equiv_fine_matvecs: Compressed GMRES solve FLOPs expressed in
            equivalent uncompressed fine-mesh matvecs.
        total_cost_in_equiv_fine_matvecs: Total setup plus GMRES solve FLOPs
            expressed in equivalent uncompressed fine-mesh matvecs.
    """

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
    surf: VariableDihedralRidge3D,
    phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact normal-plane dihedral angle and arm-length ratio on a ridge.

    Projects the upper and lower cap across-edge tangent vectors
    :math:`\\partial_u \\mathbf{x}_{\\pm}(\\phi, 0)` onto the plane orthogonal to
    the ridge tangent :math:`\\partial_\\phi \\mathbf{x}(\\phi, 0)` to obtain the
    exact interior dihedral angle :math:`\\theta(\\phi)` (in radians) and the
    cross-sectional arm-length ratio
    :math:`\\gamma(\\phi) = L_-(\\phi) / L_+(\\phi)`.

    Parameters:
        surf: :class:`VariableDihedralRidge3D` geometry specification.
        phi: 1D (or arbitrary-shape) array of azimuthal angles in radians.

    Returns:
        Tuple ``(theta_rad, gamma)`` of arrays matching ``np.asarray(phi)``.
    """
    phi_arr = np.asarray(phi, dtype=float)
    a = surf.radius
    cz = surf.saddle_amp
    t0 = surf.slope_mean
    t1 = surf.slope_var
    cp = np.cos(phi_arr)
    sp = np.sin(phi_arr)
    c2p = np.cos(2.0 * phi_arr)
    s2p = np.sin(2.0 * phi_arr)

    t_phi = np.stack([-a * sp, a * cp, -2.0 * cz * a * a * s2p], axis=-1)
    t_hat = t_phi / np.linalg.norm(t_phi, axis=-1, keepdims=True)
    g0 = t0 + t1 * cp
    w_pos = np.stack([-a * cp, -a * sp, a * (g0 - 2.0 * cz * a * c2p)], axis=-1)
    w_neg = np.stack([-a * cp, -a * sp, a * (-g0 - 2.0 * cz * a * c2p)], axis=-1)

    v_pos = w_pos - np.sum(w_pos * t_hat, axis=-1, keepdims=True) * t_hat
    v_neg = w_neg - np.sum(w_neg * t_hat, axis=-1, keepdims=True) * t_hat
    l_pos = np.linalg.norm(v_pos, axis=-1)
    l_neg = np.linalg.norm(v_neg, axis=-1)
    gamma = l_neg / l_pos
    cos_th = np.clip(
        np.sum(v_pos * v_neg, axis=-1) / (l_pos * l_neg), -1.0, 1.0
    )
    theta_rad = np.arccos(cos_th)
    return theta_rad, gamma


def compute_ridge_equivalent_fine_matvecs(
    *,
    mode: str,
    n_phi: int,
    p_u: int,
    n_sub: int,
    gmres_iters: int,
    pde: str = "laplace",
    n_cap: int = 2,
    l_top: int = 6,
    m_theta: int = 12,
    m_gamma: int = 7,
    use_doubling: bool = True,
    include_unwind_setup: bool = False,
    uncompressed_gmres_iters: int | None = None,
) -> dict[str, float]:
    """Compute exact counted FLOPs in equivalent uncompressed fine-mesh matvecs.

    Defines the cost unit explicitly as **one dense matrix-vector product on
    the equivalent dyadically graded fine mesh** covering the entire curved
    ridge:

    .. math::

        N_{\\mathrm{fine}} = (n_{\\mathrm{sub}} + 1 + n_{\\mathrm{cap}})
        \\cdot 2 n_\\phi p_u, \\qquad
        \\mathrm{FLOPs}_{1\\,\\mathrm{fine\\,matvec}} = 2 c_{\\mathrm{arith}}
        N_{\\mathrm{fine}}^2,

    where :math:`c_{\\mathrm{arith}} = 1` for real-valued Laplace/Yukawa and
    :math:`c_{\\mathrm{arith}} = 4` for complex-valued Helmholtz.

    For ``mode="chebyshev_hybrid"``, explicitly counts:

    1. **Table setup FLOPs** (always real-valued 2D Laplace wedge arithmetic,
       even for Helmholtz!): opposite-arm ``sinh`` quadrature contractions,
       base ``(4 p_u) x (4 p_u)`` inversion, and either Redheffer binary
       doubling (``O(log n_deep)`` star products when
       ``use_doubling=True, include_unwind_setup=False``) or ``n_deep - 1``
       level-by-level Schur steps (when building the full unwinding stack)
       across all ``m_theta * m_gamma`` Chebyshev sample nodes.
    2. **Separable barycentric interpolation FLOPs** mapping the Chebyshev
       table onto all ``n_phi`` azimuthal stations (both ``R_deep`` and
       ``K_2d_coarse``).
    3. **Compressed GMRES matvec FLOPs** using a matrix-free block-diagonal
       right preconditioner ``LinearOperator`` on
       ``N_coarse = (2 + l_top + n_cap) * 2 * n_phi * p_u`` DOFs (each
       iteration applies ``n_phi`` block-diagonal ``(4 p_u) x (4 p_u)``
       real-valued ``R_deep`` blocks plus one ``N_coarse x N_coarse`` coarse
       matvec).

    For ``mode="exact_coupled"``, counts the exact coupled
    ``N_sh = 2 * n_phi * p_u`` Schur RCIP setup steps (matching the baseline
    coupled ridge solver) plus ``gmres_iters`` coarse matvecs on
    ``N_coarse = (2 + n_cap) * N_sh`` DOFs.

    Parameters:
        mode: ``"chebyshev_hybrid"`` or ``"exact_coupled"``.
        n_phi: Azimuthal station count along the ridge.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Total across-edge dyadic refinement depth.
        gmres_iters: Measured GMRES iteration count on the compressed system.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        n_cap: Number of smooth outer cap panels (default ``2``).
        l_top: Number of outer true-3D graded panels kept in the coarse system
            for ``mode="chebyshev_hybrid"``.
        m_theta: Chebyshev nodes in ``theta`` (for ``"chebyshev_hybrid"``).
        m_gamma: Chebyshev nodes in ``log(gamma)`` (for ``"chebyshev_hybrid"``).
        use_doubling: Whether Redheffer binary doubling is used in setup.
        include_unwind_setup: If ``True``, count the full ``n_deep - 1``
            Schur unwinding stack build inside setup FLOPs.
        uncompressed_gmres_iters: Optional reference iteration count for
            uncompressed fine GMRES (defaults to ``28`` for Helmholtz, ``22``
            otherwise).

    Returns:
        Dictionary of exact DOF counts, FLOP breakdowns, and equivalent fine
        matvec ratios.
    """
    if mode not in {"chebyshev_hybrid", "exact_coupled"}:
        raise ValueError(f"Unsupported mode: {mode!r}")

    c_arith = 4.0 if pde == "helmholtz" else 1.0
    c_rc = 2.0 if pde == "helmholtz" else 1.0
    n_sh = 2 * n_phi * p_u
    n_fine = (n_sub + 1 + n_cap) * n_sh
    fine_matvec_flops = 2.0 * c_arith * float(n_fine) * float(n_fine)

    if mode == "exact_coupled":
        n_coarse = (2 + n_cap) * n_sh
        # Base (2*n_sh) inversion + (n_sub - 1) coupled schur_rcip_step calls
        # Each coupled schur_rcip_step (n_o=n_sh, n_cb=2*n_sh) does:
        # ra (8 n^3) + s (4 n^3) + lu (2/3 n^3) + rp (8 n^3) + rhs (4 n^3)
        # + lu_solve (4 n^3) + ra@x2 (8 n^3) + pw@... (4 n^3) ~ 40.67 n^3,
        # and base (2n) inv is (8/3)*(2n)^3 = 21.33 n^3.
        # Keep the same conservative Schur LU+apply baseline formula for exact
        # comparability while explicitly counting full dense matmuls.
        base_inv_flops = (8.0 / 3.0) * c_arith * float(2 * n_sh) ** 3
        step_flops = (28.0 + 2.0 / 3.0) * c_arith * float(n_sh) ** 3
        table_setup_flops = base_inv_flops + max(n_sub - 1, 0) * step_flops
        cheb_interp_flops = 0.0
        setup_flops_total = table_setup_flops
        solve_flops_dense = (
            float(gmres_iters) * 2.0 * c_arith * float(n_coarse) ** 2
        )
    else:
        n_coarse = (2 + l_top + n_cap) * n_sh
        n_deep = max(n_sub - l_top, 2)
        n_levels = n_deep - 1
        n_o1 = 2 * p_u
        n_cb1 = 4 * p_u
        nq = max(36, 3 * p_u + 12)
        m_tot = m_theta * m_gamma

        # Per sample node (all real-valued float64):
        # 1) 18 opposite-arm sinh blocks (kernel + barycentric contraction)
        quad_flops_1 = 18.0 * (2.0 * p_u * nq * p_u + 15.0 * p_u * nq)
        # 2) Base (4*p_u) matrix inversion
        base_inv_1 = (8.0 / 3.0) * float(n_cb1) ** 3
        if include_unwind_setup or not use_doubling:
            # n_levels Schur RCIP steps with n_o = 2*p_u, n_cb = 4*p_u
            schur_1 = (
                (2.0 / 3.0) * float(n_o1) ** 3
                + 2.0 * float(n_cb1) ** 2 * float(n_o1) * 3.0
                + 2.0 * float(n_o1) ** 2 * float(n_cb1) * 2.0
                + 2.0 * float(n_cb1) * float(n_o1) * float(n_cb1) * 2.0
            )
            rec_flops_1 = float(n_levels) * schur_1
        else:
            # Redheffer step build + O(log n_levels) binary-doubling stars + apply
            n_stars = int(n_levels.bit_length() - 1 + n_levels.bit_count() - 1)
            step_build_1 = (
                (2.0 / 3.0) * float(n_o1) ** 3
                + 2.0 * float(n_o1) ** 2 * float(n_o1 + n_cb1)
                + 2.0 * float(n_cb1) * float(n_o1) * float(n_o1 + n_cb1)
            )
            star_1 = (56.0 / 3.0) * float(n_cb1) ** 3
            apply_1 = (26.0 / 3.0) * float(n_cb1) ** 3
            rec_flops_1 = step_build_1 + float(n_stars) * star_1 + apply_1

        table_setup_flops = float(m_tot) * (quad_flops_1 + base_inv_1 + rec_flops_1)
        # Separable barycentric interpolation of R_deep and K_2d_coarse to n_phi
        if m_gamma == 1:
            interp_one = 2.0 * float(n_phi * m_theta * n_cb1 * n_cb1)
        else:
            interp_one = 2.0 * float(
                n_phi * m_theta * m_gamma * n_cb1 * n_cb1
                + n_phi * m_theta * n_cb1 * n_cb1
            )
        cheb_interp_flops = 2.0 * interp_one
        setup_flops_total = table_setup_flops + cheb_interp_flops

        # Matrix-free GMRES: block-diagonal R_deep (real) apply + dense coarse matvec
        r_apply_per_iter = 2.0 * c_rc * float(n_phi * n_cb1 * n_cb1)
        coarse_mv_per_iter = 2.0 * c_arith * float(n_coarse) ** 2
        solve_flops_dense = float(gmres_iters) * (
            coarse_mv_per_iter + r_apply_per_iter
        )

    total_flops = setup_flops_total + solve_flops_dense
    uncomp_ref = (
        float(uncompressed_gmres_iters)
        if uncompressed_gmres_iters is not None
        else (28.0 if pde == "helmholtz" else 22.0)
    )
    return {
        "n_coarse": float(n_coarse),
        "n_fine": float(n_fine),
        "compression_ratio": float(n_fine) / float(n_coarse),
        "arithmetic_factor": c_arith,
        "fine_graded_matvec_flops": fine_matvec_flops,
        "table_setup_flops": table_setup_flops,
        "cheb_interp_flops": cheb_interp_flops,
        "setup_flops_total": setup_flops_total,
        "solve_flops_dense": solve_flops_dense,
        "total_flops_including_setup": total_flops,
        "setup_equiv_fine_matvecs": setup_flops_total / fine_matvec_flops,
        "solve_equiv_fine_matvecs": solve_flops_dense / fine_matvec_flops,
        "total_cost_in_equiv_fine_matvecs": total_flops / fine_matvec_flops,
        "uncompressed_fine_solve_equiv_matvecs": uncomp_ref,
    }
