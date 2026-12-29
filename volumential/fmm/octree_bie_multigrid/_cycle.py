# SPDX-License-Identifier: MIT
"""V/W/BPX/symmetric multigrid cycles and algebraic verification routines."""

from __future__ import annotations

from typing import Any

import numpy as np


def apply_energy_parent_detail(
    self: Any, lev: int, r_lev: np.ndarray
) -> np.ndarray:
    """Apply exact parent-block energy-orthogonal detail smoother
    :math:`A_{\\mathrm{ch}(P)}^{-1} - P_P P_P^T` plus optional cross-parent
    close-gap SPD patches.
    """
    out = np.zeros_like(r_lev)
    for b_idx, m_idx, a_ch_inv, p_mat in self._energy_parent_detail[lev]:
        rp = r_lev[b_idx, m_idx]
        out[b_idx, m_idx] = (a_ch_inv @ rp) - (p_mat @ (p_mat.T @ rp))
    if lev < len(self._energy_cross_detail):
        for b_idx, m_idx, a_cross_inv in self._energy_cross_detail[lev]:
            rp = r_lev[b_idx, m_idx]
            out[b_idx, m_idx] += a_cross_inv @ rp
    return out


def apply_coarse_sym_unit(
    self: Any, lev: int, r_lev: np.ndarray
) -> np.ndarray:
    """Apply unit-scaled symmetric coarse smoother for SPD V/W-cycles."""
    if self._energy_orthonormal and lev < len(self._energy_parent_detail):
        return self._apply_energy_parent_detail(lev, r_lev)
    if self._detail_project_coarse_sym:
        r_in = r_lev - self._prolongate_coarse(
            lev, self._restrict_coarse(lev, r_lev)
        )
        z = self._apply_coarse_smoother(
            lev, r_in, direction="sym", omega=1.0
        )
        return z - self._prolongate_coarse(
            lev, self._restrict_coarse(lev, z)
        )
    return self._apply_coarse_smoother(
        lev, r_lev, direction="sym", omega=1.0
    )


def vcycle_coarse(
    self: Any, lev: int, f_lev: np.ndarray, *, n_coarse_calls: int = 1
) -> np.ndarray:
    """Recursive V-cycle (``gamma=1``) or W-cycle (``gamma=2``) coarse solve."""
    if lev == len(self.levels) - 1:
        return self._solve_bottom(f_lev)

    w_use: float | None = (
        self._coarse_sym_omegas[lev] if self.is_complex else None
    )
    # Pre-smooth starting from u = 0 (first step needs zero matvec)
    u = self._apply_coarse_smoother(
        lev, f_lev, direction="forward", omega=w_use
    )
    for _ in range(self.config.n_pre_smooth - 1):
        r = f_lev - self.apply_level_operator(lev, u)
        u = u + self._apply_coarse_smoother(
            lev, r, direction="forward", omega=w_use
        )

    # Residual & restrict
    r = f_lev - self.apply_level_operator(lev, u)
    f_next = self._restrict_coarse(lev, r)

    # Coarse-grid solve (gamma=1 for V-cycle, gamma=2 for W-cycle)
    e_next = self._vcycle_coarse(
        lev + 1, f_next, n_coarse_calls=n_coarse_calls
    )
    if n_coarse_calls >= 2 and lev + 1 < len(self.levels) - 1:
        r_next = f_next - self.apply_level_operator(lev + 1, e_next)
        e_next = e_next + self._vcycle_coarse(
            lev + 1, r_next, n_coarse_calls=n_coarse_calls
        )

    # Prolongate & update
    u = u + self._prolongate_coarse(lev, e_next)

    # Post-smooth
    for _ in range(self.config.n_post_smooth):
        r = f_lev - self.apply_level_operator(lev, u)
        u = u + self._apply_coarse_smoother(
            lev, r, direction="backward", omega=w_use
        )
    return u


def symmetric_vcycle_coarse(
    self: Any, lev: int, f_lev: np.ndarray, *, n_coarse_calls: int = 1
) -> np.ndarray:
    """Strictly SPD multiplicative V-cycle (``gamma=1``) or W-cycle."""
    if lev == len(self.levels) - 1:
        return self._solve_bottom(f_lev)

    n_sm = max(1, int(self.config.n_pre_smooth))
    w_lev = self._coarse_sym_omegas[lev]
    # Pre-smooth with strictly SPD Lanczos-damped smoother w_lev * S_unit
    u = w_lev * self._apply_coarse_sym_unit(lev, f_lev)
    for _ in range(n_sm - 1):
        r = f_lev - self.apply_level_operator(lev, u)
        u = u + w_lev * self._apply_coarse_sym_unit(lev, r)

    # Coarse-grid correction (1 call for SymV, 2 calls for SymW)
    r = f_lev - self.apply_level_operator(lev, u)
    f_next = self._restrict_coarse(lev, r)
    e_next = self._symmetric_vcycle_coarse(
        lev + 1, f_next, n_coarse_calls=n_coarse_calls
    )
    if n_coarse_calls >= 2 and lev + 1 < len(self.levels) - 1:
        r_next = f_next - self.apply_level_operator(lev + 1, e_next)
        e_next = e_next + self._symmetric_vcycle_coarse(
            lev + 1, r_next, n_coarse_calls=n_coarse_calls
        )
    u = u + self._prolongate_coarse(lev, e_next)

    # Adjoint post-smooth (identical symmetric smoother, matching count)
    for _ in range(n_sm):
        r = f_lev - self.apply_level_operator(lev, u)
        u = u + w_lev * self._apply_coarse_sym_unit(lev, r)
    return u


def apply_bpx_scaled_perm(self: Any, r_tilde_perm: np.ndarray) -> np.ndarray:
    """Apply strictly SPD additive BPX in permuted space.

    Supports both :math:`L^2`-orthonormal detail-projected BPX and
    :math:`S_{BB}`-energy-orthonormal BPX (zero overlapping Schwarz).
    """
    n_levs = len(self.levels)
    r_levs: list[np.ndarray] = [self._restrict_fine_to_level0(r_tilde_perm)]

    if self._energy_orthonormal:
        for lev in range(n_levs - 1):
            r_levs.append(self._restrict_coarse(lev, r_levs[lev]))
        u = self._solve_bottom(r_levs[-1])
        for lev in range(n_levs - 2, -1, -1):
            s_det = self._apply_energy_parent_detail(lev, r_levs[lev])
            u = self._prolongate_coarse(lev, u) + s_det
        # Exact S_{BB}-orthogonal leaf high-frequency correction:
        # z_hi = (S_{BB}^{-1} - Q_B^{(E)} Q_B^{(E)T}) r_B
        starts = self._dof_leaf_starts
        ends = self._dof_leaf_ends
        z_hi = np.empty_like(r_tilde_perm)
        r0 = r_levs[0]
        for b, inv_b in enumerate(self._leaf_d0_inv):
            s0, s1 = int(starts[b]), int(ends[b])
            q_b = self._leaf_q_list[b]
            rb = q_b.shape[1]
            z_hi[s0:s1] = (inv_b @ r_tilde_perm[s0:s1]) - (
                q_b @ r0[b, :rb]
            )
        return self._prolongate_level0_to_fine(u) + z_hi

    r_hi_fine = r_tilde_perm - self._prolongate_level0_to_fine(r_levs[0])

    r_details: list[np.ndarray] = []
    for lev in range(n_levs - 1):
        r_next = self._restrict_coarse(lev, r_levs[lev])
        r_levs.append(r_next)
        r_details.append(r_levs[lev] - self._prolongate_coarse(lev, r_next))

    u = self._solve_bottom(r_levs[-1])
    for lev in range(n_levs - 2, -1, -1):
        s_det = self._apply_coarse_smoother(
            lev, r_details[lev], direction="sym"
        )
        # Symmetric two-sided projection Pi_lev S_lev Pi_lev
        s_det = s_det - self._prolongate_coarse(
            lev, self._restrict_coarse(lev, s_det)
        )
        u = self._prolongate_coarse(lev, u) + s_det

    z_hi = self._apply_leaf_smoother(r_hi_fine, direction="sym")
    z_hi = z_hi - self._prolongate_level0_to_fine(
        self._restrict_fine_to_level0(z_hi)
    )
    return self._prolongate_level0_to_fine(u) + z_hi


def hat_vcycle_coarse(
    self: Any, lev: int, f_v: np.ndarray, *, n_coarse_calls: int = 1
) -> np.ndarray:
    """Recursive V/W-cycle on conforming trilinear-hat vertex levels."""
    if lev == len(self.hat_levels) - 1:
        return self._solve_hat_bottom(f_v)
    hl = self.hat_levels[lev]
    assert hl.restrict_v is not None and hl.prolong_v is not None
    w_use: float | None = (
        self._coarse_sym_omegas[lev] if self.is_complex else None
    )
    u = self._apply_hat_smoother(
        lev, f_v, direction="forward", omega=w_use
    )
    for _ in range(self.config.n_pre_smooth - 1):
        r = f_v - self.apply_hat_level_operator(lev, u)
        u = u + self._apply_hat_smoother(
            lev, r, direction="forward", omega=w_use
        )
    r = f_v - self.apply_hat_level_operator(lev, u)
    f_next = np.asarray(hl.restrict_v @ r, dtype=r.dtype)
    e_next = self._hat_vcycle_coarse(
        lev + 1, f_next, n_coarse_calls=n_coarse_calls
    )
    if n_coarse_calls >= 2 and lev + 1 < len(self.hat_levels) - 1:
        r_next = f_next - self.apply_hat_level_operator(lev + 1, e_next)
        e_next = e_next + self._hat_vcycle_coarse(
            lev + 1, r_next, n_coarse_calls=n_coarse_calls
        )
    u = u + np.asarray(hl.prolong_v @ e_next, dtype=u.dtype)
    for _ in range(self.config.n_post_smooth):
        r = f_v - self.apply_hat_level_operator(lev, u)
        u = u + self._apply_hat_smoother(
            lev, r, direction="backward", omega=w_use
        )
    return u


def hat_symmetric_cycle_coarse(
    self: Any, lev: int, f_v: np.ndarray, *, n_coarse_calls: int = 1
) -> np.ndarray:
    """Strictly SPD Lanczos-damped SymV (``gamma=1``) or SymW (``gamma=2``)
    on conforming :math:`H^{+1/2}` trilinear-hat vertex levels.
    """
    if lev == len(self.hat_levels) - 1:
        return self._solve_hat_bottom(f_v)
    hl = self.hat_levels[lev]
    assert hl.restrict_v is not None and hl.prolong_v is not None
    n_sm = max(1, int(self.config.n_pre_smooth))
    w_lev = self._coarse_sym_omegas[lev]
    u = self._apply_hat_smoother(lev, f_v, direction="sym", omega=w_lev)
    for _ in range(n_sm - 1):
        r = f_v - self.apply_hat_level_operator(lev, u)
        u = u + self._apply_hat_smoother(
            lev, r, direction="sym", omega=w_lev
        )
    r = f_v - self.apply_hat_level_operator(lev, u)
    f_next = np.asarray(hl.restrict_v @ r, dtype=r.dtype)
    e_next = self._hat_symmetric_cycle_coarse(
        lev + 1, f_next, n_coarse_calls=n_coarse_calls
    )
    if n_coarse_calls >= 2 and lev + 1 < len(self.hat_levels) - 1:
        r_next = f_next - self.apply_hat_level_operator(lev + 1, e_next)
        e_next = e_next + self._hat_symmetric_cycle_coarse(
            lev + 1, r_next, n_coarse_calls=n_coarse_calls
        )
    u = u + np.asarray(hl.prolong_v @ e_next, dtype=u.dtype)
    for _ in range(n_sm):
        r = f_v - self.apply_hat_level_operator(lev, u)
        u = u + self._apply_hat_smoother(
            lev, r, direction="sym", omega=w_lev
        )
    return u


def apply_hat_scaled_perm(self: Any, r_tilde_perm: np.ndarray) -> np.ndarray:
    """Apply :math:`H^{+1/2}`-conforming trilinear-hat preconditioner."""
    assert self._hat_p_fine_0 is not None and self._hat_r_0_fine is not None
    cyc = self.config.cycle
    n_levs = len(self.hat_levels)

    if cyc == "bpx":
        # Classic Tran-Stephan / BPX additive multilevel preconditioner on
        # nested C^0 trilinear-hat spaces (zero overlapping Schwarz!)
        r_vs: list[np.ndarray] = [
            np.asarray(
                self._hat_r_0_fine @ r_tilde_perm, dtype=r_tilde_perm.dtype
            )
        ]
        for lev in range(n_levs - 1):
            r_mat = self.hat_levels[lev].restrict_v
            assert r_mat is not None
            r_vs.append(np.asarray(r_mat @ r_vs[lev], dtype=r_tilde_perm.dtype))
        u = self._solve_hat_bottom(r_vs[-1])
        for lev in range(n_levs - 2, -1, -1):
            p_mat = self.hat_levels[lev].prolong_v
            assert p_mat is not None
            s_lev = self._apply_hat_smoother(
                lev,
                r_vs[lev],
                direction="sym",
                omega=self._coarse_sym_omegas[lev],
            )
            u = np.asarray(p_mat @ u, dtype=r_tilde_perm.dtype) + s_lev
        z_f = self._apply_hat_fine_smoother(
            r_tilde_perm, direction="sym", omega=self._leaf_sym_omega
        )
        return np.asarray(self._hat_p_fine_0 @ u, dtype=r_tilde_perm.dtype) + z_f

    if cyc in ("symmetric_vcycle", "symmetric_wcycle"):
        n_calls = 2 if cyc == "symmetric_wcycle" else 1
        n_rep = int(self.config.n_cycles)
        if self.config.top_level_mode == "additive" or self._fine_matvec is None:
            r0 = np.asarray(
                self._hat_r_0_fine @ r_tilde_perm, dtype=r_tilde_perm.dtype
            )
            z0 = self._hat_symmetric_cycle_coarse(
                0, r0, n_coarse_calls=n_calls
            )
            for _ in range(n_rep - 1):
                r0_res = r0 - self.apply_hat_level_operator(0, z0)
                z0 = z0 + self._hat_symmetric_cycle_coarse(
                    0, r0_res, n_coarse_calls=n_calls
                )
            z_f = self._apply_hat_fine_smoother(
                r_tilde_perm, direction="sym", omega=self._leaf_sym_omega
            )
            return (
                np.asarray(self._hat_p_fine_0 @ z0, dtype=r_tilde_perm.dtype)
                + z_f
            )

        n_sm = max(1, int(self.config.n_pre_smooth))
        w_f = self._leaf_sym_omega
        u_p = self._apply_hat_fine_smoother(
            r_tilde_perm, direction="sym", omega=w_f
        )
        for _ in range(n_sm - 1):
            u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
            r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
                self._dof_perm
            ]
            u_p = u_p + self._apply_hat_fine_smoother(
                r_p, direction="sym", omega=w_f
            )
        u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
        r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
            self._dof_perm
        ]
        r0_p = np.asarray(self._hat_r_0_fine @ r_p, dtype=r_p.dtype)
        e0 = self._hat_symmetric_cycle_coarse(
            0, r0_p, n_coarse_calls=n_calls
        )
        for _ in range(n_rep - 1):
            r0_res = r0_p - self.apply_hat_level_operator(0, e0)
            e0 = e0 + self._hat_symmetric_cycle_coarse(
                0, r0_res, n_coarse_calls=n_calls
            )
        u_p = u_p + np.asarray(self._hat_p_fine_0 @ e0, dtype=u_p.dtype)
        for _ in range(n_sm):
            u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
            r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
                self._dof_perm
            ]
            u_p = u_p + self._apply_hat_fine_smoother(
                r_p, direction="sym", omega=w_f
            )
        return u_p

    # Standard V/W-cycle on hat hierarchy
    n_calls = 2 if (cyc == "wcycle" or self.config.cycle_type == "W") else 1
    n_rep = int(self.config.n_cycles)
    r0 = np.asarray(self._hat_r_0_fine @ r_tilde_perm, dtype=r_tilde_perm.dtype)
    z0 = self._hat_vcycle_coarse(0, r0, n_coarse_calls=n_calls)
    for _ in range(n_rep - 1):
        r0_res = r0 - self.apply_hat_level_operator(0, z0)
        z0 = z0 + self._hat_vcycle_coarse(0, r0_res, n_coarse_calls=n_calls)
    z_f = self._apply_hat_fine_smoother(r_tilde_perm, direction="sym")
    return np.asarray(self._hat_p_fine_0 @ z0, dtype=r_tilde_perm.dtype) + z_f


def apply_scaled_perm(self: Any, r_tilde_perm: np.ndarray) -> np.ndarray:
    """Apply preconditioner in scaled leaf-permuted coordinates."""
    if self.config.basis == "trilinear_hat":
        return self._apply_hat_scaled_perm(r_tilde_perm)

    cyc = self.config.cycle
    if cyc == "bpx":
        return self._apply_bpx_scaled_perm(r_tilde_perm)

    if cyc in ("symmetric_vcycle", "symmetric_wcycle"):
        n_calls = 2 if cyc == "symmetric_wcycle" else 1
        n_rep = int(self.config.n_cycles)
        if self.config.top_level_mode == "additive" or self._fine_matvec is None:
            r_c = self._restrict_fine_to_level0(r_tilde_perm)
            z_c = self._symmetric_vcycle_coarse(
                0, r_c, n_coarse_calls=n_calls
            )
            for _ in range(n_rep - 1):
                r_c_res = r_c - self.apply_level_operator(0, z_c)
                z_c = z_c + self._symmetric_vcycle_coarse(
                    0, r_c_res, n_coarse_calls=n_calls
                )
            z_coarse_perm = self._prolongate_level0_to_fine(z_c)
            if self._energy_orthonormal:
                starts = self._dof_leaf_starts
                ends = self._dof_leaf_ends
                if (
                    self._energy_leaf_coupled
                    and self._leaf_coupled_mask is not None
                    and self._leaf_schwarz_ov_scale is not None
                ):
                    ov = self._leaf_schwarz_ov_scale
                    r_s = r_tilde_perm * ov
                    z_hi_perm = np.zeros_like(r_tilde_perm)
                    mask_c = self._leaf_coupled_mask
                    for b, inv_b in enumerate(self._leaf_d0_inv):
                        if bool(mask_c[b]):
                            p_idx = self._leaf_schwarz_patches[b]
                            inv_p = self._leaf_schwarz_inv_blocks[b]
                            if p_idx.size > 0:
                                z_hi_perm[p_idx] += inv_p @ r_s[p_idx]
                        else:
                            s0, s1 = int(starts[b]), int(ends[b])
                            q_b = self._leaf_q_list[b]
                            rs_b = r_s[s0:s1]
                            z_hi_perm[s0:s1] += (inv_b @ rs_b) - (
                                q_b @ (q_b.T @ rs_b)
                            )
                    return z_coarse_perm + (z_hi_perm * ov)
                z_hi_perm = np.empty_like(r_tilde_perm)
                for b, inv_b in enumerate(self._leaf_d0_inv):
                    s0, s1 = int(starts[b]), int(ends[b])
                    q_b = self._leaf_q_list[b]
                    rb = q_b.shape[1]
                    z_hi_perm[s0:s1] = (
                        inv_b @ r_tilde_perm[s0:s1]
                    ) - (q_b @ r_c[b, :rb])
                return z_coarse_perm + z_hi_perm
            r_hi_perm = r_tilde_perm - self._prolongate_level0_to_fine(r_c)
            z_hi_raw = self._apply_leaf_smoother(r_hi_perm, direction="sym")
            z_hi_perm = z_hi_raw - self._prolongate_level0_to_fine(
                self._restrict_fine_to_level0(z_hi_raw)
            )
            return z_coarse_perm + z_hi_perm

        # Full multiplicative symmetric V/W-cycle including fine level
        n_sm = max(1, int(self.config.n_pre_smooth))
        w_f = self._leaf_sym_omega
        u_p = self._apply_leaf_smoother(
            r_tilde_perm, direction="sym", omega=w_f
        )
        for _ in range(n_sm - 1):
            u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
            r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
                self._dof_perm
            ]
            u_p = u_p + self._apply_leaf_smoother(
                r_p, direction="sym", omega=w_f
            )

        u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
        r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
            self._dof_perm
        ]
        r0_c = self._restrict_fine_to_level0(r_p)
        e_c = self._symmetric_vcycle_coarse(
            0, r0_c, n_coarse_calls=n_calls
        )
        for _ in range(n_rep - 1):
            r0_res = r0_c - self.apply_level_operator(0, e_c)
            e_c = e_c + self._symmetric_vcycle_coarse(
                0, r0_res, n_coarse_calls=n_calls
            )
        u_p = u_p + self._prolongate_level0_to_fine(e_c)

        for _ in range(n_sm):
            u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
            r_p = r_tilde_perm - (self._sqrt_w * self._fine_matvec(u_orig))[
                self._dof_perm
            ]
            u_p = u_p + self._apply_leaf_smoother(
                r_p, direction="sym", omega=w_f
            )
        return u_p

    # Standard V/W-cycle (cycle in ("vcycle", "wcycle"))
    n_calls = 2 if (cyc == "wcycle" or self.config.cycle_type == "W") else 1
    n_rep = int(self.config.n_cycles)
    if self.config.top_level_mode == "additive" or self._fine_matvec is None:
        r_c = self._restrict_fine_to_level0(r_tilde_perm)
        z_c = self._vcycle_coarse(0, r_c, n_coarse_calls=n_calls)
        for _ in range(n_rep - 1):
            r_c_res = r_c - self.apply_level_operator(0, z_c)
            z_c = z_c + self._vcycle_coarse(
                0, r_c_res, n_coarse_calls=n_calls
            )
        z_coarse_perm = self._prolongate_level0_to_fine(z_c)
        r_hi_perm = r_tilde_perm - self._prolongate_level0_to_fine(r_c)
        z_hi_perm = self._apply_leaf_smoother(r_hi_perm, direction="sym")
        return z_coarse_perm + z_hi_perm

    u_tilde_perm = self._apply_leaf_smoother(r_tilde_perm, direction="forward")
    u_orig = self._inv_sqrt_w * u_tilde_perm[self._dof_inv_perm]
    r_orig = (self._inv_sqrt_w * r_tilde_perm[self._dof_inv_perm]) - (
        self._fine_matvec(u_orig)
    )
    res_tilde_perm = (self._sqrt_w * r_orig)[self._dof_perm]
    r0_c = self._restrict_fine_to_level0(res_tilde_perm)
    e_c = self._vcycle_coarse(0, r0_c, n_coarse_calls=n_calls)
    for _ in range(n_rep - 1):
        r0_res = r0_c - self.apply_level_operator(0, e_c)
        e_c = e_c + self._vcycle_coarse(0, r0_res, n_coarse_calls=n_calls)
    u_tilde_perm = u_tilde_perm + self._prolongate_level0_to_fine(e_c)
    if self.config.n_post_smooth > 0:
        u_orig = self._inv_sqrt_w * u_tilde_perm[self._dof_inv_perm]
        r_orig = (self._inv_sqrt_w * r_tilde_perm[self._dof_inv_perm]) - (
            self._fine_matvec(u_orig)
        )
        res_tilde_perm = (self._sqrt_w * r_orig)[self._dof_perm]
        u_tilde_perm = u_tilde_perm + self._apply_leaf_smoother(
            res_tilde_perm, direction="backward"
        )
    return u_tilde_perm


def verify_symmetry(self: Any, n_probes: int = 8, seed: int = 0) -> float:
    """Estimate relative symmetry error of :math:`\\tilde{M}^{-1}`.

    Evaluates exact Frobenius norm when ``n_fine_dofs <= 256`` and
    randomized bilinear form checks ``|x^T M^{-1} y - y^T M^{-1} x|``
    otherwise.
    """
    n = self.n_fine_dofs
    if n <= 256 and not self.is_complex:
        eye = np.eye(n, dtype=np.float64)
        cols = np.column_stack([self.apply_scaled(eye[:, j]) for j in range(n)])
        denom = max(float(np.linalg.norm(cols, ord="fro")), 1e-30)
        return float(np.linalg.norm(cols - cols.T, ord="fro") / denom)
    rng = np.random.default_rng(seed)
    max_err = 0.0
    for _ in range(int(n_probes)):
        x = rng.standard_normal(n)
        y = rng.standard_normal(n)
        mx = self.apply_scaled(x)
        my = self.apply_scaled(y)
        lhs = float(np.dot(x, my))
        rhs = float(np.dot(y, mx))
        scale = max(
            float(np.linalg.norm(x) * np.linalg.norm(my)),
            float(np.linalg.norm(y) * np.linalg.norm(mx)),
            1e-30,
        )
        max_err = max(max_err, abs(lhs - rhs) / scale)
    return max_err


def verify_energy_orthonormality(self: Any) -> float:
    """Return max ``||Q_B^T S_{BB} Q_B - I||_inf`` across all leaf boxes."""
    if not self._energy_orthonormal or self._leaf_d0_blocks is None:
        return 0.0
    max_err = 0.0
    for q_b, s_bb in zip(
        self._leaf_q_list, self._leaf_d0_blocks, strict=True
    ):
        r_b = int(q_b.shape[1])
        if r_b > 0:
            gram = q_b.T @ s_bb @ q_b
            err = float(np.max(np.abs(gram - np.eye(r_b))))
            max_err = max(max_err, err)
    return max_err


def verify_orthonormality(self: Any) -> float:
    """Return basis-condition error across all transfer levels.

    Checks ``||R_l P_l - I||_inf`` for :math:`L^2`-orthonormal box bases,
    ``||Q_B^T S_{BB} Q_B - I||_inf`` for ``energy_orthonormal=True``, and
    exact two-scale partition of unity ``||P_l 1 - 1||_inf`` for
    ``basis="trilinear_hat"``.
    """
    if self.config.basis == "trilinear_hat":
        max_err = 0.0
        if self._hat_p_fine_0 is not None:
            p0_shape = self._hat_p_fine_0.shape
            assert p0_shape is not None
            ones0 = np.ones(int(p0_shape[1]), dtype=np.float64)
            err0 = float(
                np.max(np.abs(np.asarray(self._hat_p_fine_0 @ ones0) - 1.0))
            )
            max_err = max(max_err, err0)
        for hl in self.hat_levels[:-1]:
            assert hl.prolong_v is not None
            pv_shape = hl.prolong_v.shape
            assert pv_shape is not None
            ones_p = np.ones(int(pv_shape[1]), dtype=np.float64)
            err_l = float(
                np.max(np.abs(np.asarray(hl.prolong_v @ ones_p) - 1.0))
            )
            max_err = max(max_err, err_l)
        return max_err

    if self._energy_orthonormal:
        return self.verify_energy_orthonormality()

    max_err = 0.0
    for q_b in self._leaf_q_list:
        r_b = q_b.shape[1]
        if r_b > 0:
            err = float(np.max(np.abs(q_b.T @ q_b - np.eye(r_b))))
            max_err = max(max_err, err)
    for lev in range(len(self.levels) - 1):
        p_lev = self.levels[lev + 1]
        t_mat = p_lev.transfer_to_parent
        assert t_mat is not None
        c_ptr = self.tree.levels[lev + 1].children_ptr
        c_ids = self.tree.levels[lev + 1].children_ids
        assert c_ptr is not None and c_ids is not None
        for p in range(p_lev.n_boxes):
            rp = int(p_lev.ranks[p])
            if rp == 0:
                continue
            gram = np.zeros((rp, rp), dtype=np.float64)
            for idx in range(int(c_ptr[p]), int(c_ptr[p + 1])):
                c = int(c_ids[idx])
                rc = int(self.levels[lev].ranks[c])
                tc = t_mat[c, :rp, :rc]
                gram += tc @ tc.T
            err = float(np.max(np.abs(gram - np.eye(rp))))
            max_err = max(max_err, err)
    return max_err


def verify_galerkin_nesting(self: Any, seed: int = 0) -> float:
    """Verify ``A_{l+1} u == R_l A_l P_l u`` across all coarse levels."""
    if self.config.basis == "trilinear_hat":
        if len(self.hat_levels) < 2:
            return 0.0
        rng = np.random.default_rng(seed)
        max_rel = 0.0
        for lev in range(len(self.hat_levels) - 1):
            hl_c = self.hat_levels[lev]
            hl_p = self.hat_levels[lev + 1]
            assert hl_c.prolong_v is not None and hl_c.restrict_v is not None
            u_p = rng.standard_normal(hl_p.n_verts)
            if self.is_complex:
                u_p = u_p + 1j * rng.standard_normal(hl_p.n_verts)
            lhs = self.apply_hat_level_operator(lev + 1, u_p)
            rhs = np.asarray(
                hl_c.restrict_v
                @ self.apply_hat_level_operator(
                    lev, np.asarray(hl_c.prolong_v @ u_p)
                )
            )
            rel = float(
                np.linalg.norm(lhs - rhs)
                / max(float(np.linalg.norm(lhs)), 1e-30)
            )
            max_rel = max(max_rel, rel)
        return max_rel

    if len(self.levels) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    max_rel = 0.0
    for lev in range(len(self.levels) - 1):
        p_lev = self.levels[lev + 1]
        u_p = np.zeros((p_lev.n_boxes, p_lev.r_pad), dtype=self.dtype)
        for b in range(p_lev.n_boxes):
            rb = int(p_lev.ranks[b])
            if rb > 0:
                v = rng.standard_normal(rb)
                if self.is_complex:
                    v = v + 1j * rng.standard_normal(rb)
                u_p[b, :rb] = v
        lhs = self.apply_level_operator(lev + 1, u_p)
        rhs = self._restrict_coarse(
            lev,
            self.apply_level_operator(lev, self._prolongate_coarse(lev, u_p)),
        )
        rel = float(
            np.linalg.norm(lhs - rhs) / max(float(np.linalg.norm(lhs)), 1e-30)
        )
        max_rel = max(max_rel, rel)
    return max_rel
