# SPDX-License-Identifier: MIT
"""V/W/BPX/symmetric multigrid cycles and algebraic verification routines."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def apply_energy_parent_detail(self: Any, lev: int, r_lev: np.ndarray) -> np.ndarray:
    """Apply exact parent-block energy-orthogonal detail smoother."""
    out = np.zeros_like(r_lev)
    for b_idx, m_idx, a_ch_inv, p_mat in self._energy_parent_detail[lev]:
        rp = r_lev[b_idx, m_idx]
        out[b_idx, m_idx] = (a_ch_inv @ rp) - (p_mat @ (p_mat.T @ rp))
    if lev < len(self._energy_cross_detail):
        for b_idx, m_idx, a_cross_inv in self._energy_cross_detail[lev]:
            out[b_idx, m_idx] += a_cross_inv @ r_lev[b_idx, m_idx]
    return out


def apply_coarse_sym_unit(self: Any, lev: int, r_lev: np.ndarray) -> np.ndarray:
    """Apply unit-scaled symmetric coarse smoother for SPD V/W-cycles."""
    if self._energy_orthonormal and lev < len(self._energy_parent_detail):
        return self._apply_energy_parent_detail(lev, r_lev)
    if self._detail_project_coarse_sym:
        r_in = r_lev - self._prolongate_coarse(lev,
            self._restrict_coarse(lev, r_lev))
        z = self._apply_coarse_smoother(lev, r_in, direction="sym", omega=1.0)
        return z - self._prolongate_coarse(lev, self._restrict_coarse(lev, z))
    return self._apply_coarse_smoother(lev, r_lev, direction="sym", omega=1.0)


def _recursive_cycle(
    lev: int,
    n_levs: int,
    f_cur: np.ndarray,
    *,
    n_coarse_calls: int,
    n_pre: int,
    n_post: int,
    solve_bot: Callable[[np.ndarray], np.ndarray],
    apply_op: Callable[[int, np.ndarray], np.ndarray],
    pre_smooth: Callable[[int, np.ndarray], np.ndarray],
    post_smooth: Callable[[int, np.ndarray], np.ndarray],
    restrict: Callable[[int, np.ndarray], np.ndarray],
    prolong: Callable[[int, np.ndarray], np.ndarray],
) -> np.ndarray:
    """Shared recursive V/W-cycle driver for box and hat hierarchies."""
    if lev == n_levs - 1:
        return solve_bot(f_cur)
    u = pre_smooth(lev, f_cur)
    for _ in range(n_pre - 1):
        u = u + pre_smooth(lev, f_cur - apply_op(lev, u))
    f_next = restrict(lev, f_cur - apply_op(lev, u))
    kw: dict[str, Any] = {
        "n_coarse_calls": n_coarse_calls, "n_pre": n_pre, "n_post": n_post,
        "solve_bot": solve_bot, "apply_op": apply_op,
        "pre_smooth": pre_smooth, "post_smooth": post_smooth,
        "restrict": restrict, "prolong": prolong,
    }
    e_next = _recursive_cycle(lev + 1, n_levs, f_next, **kw)
    if n_coarse_calls >= 2 and lev + 1 < n_levs - 1:
        e_next = e_next + _recursive_cycle(lev + 1, n_levs,
            f_next - apply_op(lev + 1, e_next), **kw)
    u = u + prolong(lev, e_next)
    for _ in range(n_post):
        u = u + post_smooth(lev, f_cur - apply_op(lev, u))
    return u


def _repeat_coarse_cycle(
    r0: np.ndarray,
    n_rep: int,
    apply_0: Callable[[np.ndarray], np.ndarray],
    cycle_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply ``n_rep`` consecutive top-level coarse cycles."""
    z = cycle_fn(r0)
    for _ in range(n_rep - 1):
        z = z + cycle_fn(r0 - apply_0(z))
    return z


def _cycle_flags(self: Any) -> tuple[bool, int, int]:
    """Return ``(is_sym, n_coarse_calls, n_cycles)`` for the configured cycle."""
    cyc = self.config.cycle
    is_sym = cyc in ("symmetric_vcycle", "symmetric_wcycle")
    n_calls = (
        2
        if (cyc in ("wcycle",
        "symmetric_wcycle") or (not is_sym and self.config.cycle_type == "W"))
        else 1
    )
    return is_sym, n_calls, int(self.config.n_cycles)


def vcycle_coarse(self: Any, lev: int, f_lev: np.ndarray, *,
    n_coarse_calls: int = 1) -> np.ndarray:
    """Recursive V-cycle (``gamma=1``) or W-cycle (``gamma=2``) coarse solve."""
    return _recursive_cycle(
        lev, len(self.levels), f_lev,
        n_coarse_calls=n_coarse_calls, n_pre=max(1, int(self.config.n_pre_smooth)),
        n_post=int(self.config.n_post_smooth), solve_bot=self._solve_bottom,
        apply_op=self.apply_level_operator,
        pre_smooth=lambda lv, r: self._apply_coarse_smoother(
            lv, r, direction="forward",
            omega=(self._coarse_sym_omegas[lv] if self.is_complex else None)
        ),
        post_smooth=lambda lv, r: self._apply_coarse_smoother(
            lv, r, direction="backward",
            omega=(self._coarse_sym_omegas[lv] if self.is_complex else None)
        ),
        restrict=self._restrict_coarse, prolong=self._prolongate_coarse,
    )


def symmetric_vcycle_coarse(
    self: Any, lev: int, f_lev: np.ndarray, *, n_coarse_calls: int = 1
) -> np.ndarray:
    """Strictly SPD multiplicative V-cycle (``gamma=1``) or W-cycle."""
    n_sm = max(1, int(self.config.n_pre_smooth))
    def _sym_sm(lv: int, r: np.ndarray) -> np.ndarray:
        return self._coarse_sym_omegas[lv] * self._apply_coarse_sym_unit(lv, r)

    return _recursive_cycle(
        lev, len(self.levels), f_lev, n_coarse_calls=n_coarse_calls,
        n_pre=n_sm, n_post=n_sm, solve_bot=self._solve_bottom,
        apply_op=self.apply_level_operator, pre_smooth=_sym_sm, post_smooth=_sym_sm,
        restrict=self._restrict_coarse, prolong=self._prolongate_coarse,
    )


def hat_vcycle_coarse(self: Any, lev: int, f_v: np.ndarray, *,
    n_coarse_calls: int = 1) -> np.ndarray:
    """Recursive V/W-cycle on conforming trilinear-hat vertex levels."""
    return _recursive_cycle(
        lev, len(self.hat_levels), f_v, n_coarse_calls=n_coarse_calls,
        n_pre=max(1, int(self.config.n_pre_smooth)),
        n_post=int(self.config.n_post_smooth),
        solve_bot=self._solve_hat_bottom, apply_op=self.apply_hat_level_operator,
        pre_smooth=lambda lv, r: self._apply_hat_smoother(
            lv, r, direction="forward",
            omega=(self._coarse_sym_omegas[lv] if self.is_complex else None)
        ),
        post_smooth=lambda lv, r: self._apply_hat_smoother(
            lv, r, direction="backward",
            omega=(self._coarse_sym_omegas[lv] if self.is_complex else None)
        ),
        restrict=lambda lv,
        r: np.asarray(self.hat_levels[lv].restrict_v @ r, dtype=r.dtype),
        prolong=lambda lv,
        e: np.asarray(self.hat_levels[lv].prolong_v @ e, dtype=e.dtype),
    )


def hat_symmetric_cycle_coarse(
    self: Any, lev: int, f_v: np.ndarray, *, n_coarse_calls: int = 1
) -> np.ndarray:
    """Strictly SPD Lanczos-damped SymV or SymW on trilinear-hat levels."""
    n_sm = max(1, int(self.config.n_pre_smooth))
    def _sym_sm(lv: int, r: np.ndarray) -> np.ndarray:
        return self._apply_hat_smoother(
            lv, r, direction="sym", omega=self._coarse_sym_omegas[lv]
        )

    return _recursive_cycle(
        lev, len(self.hat_levels), f_v, n_coarse_calls=n_coarse_calls,
        n_pre=n_sm, n_post=n_sm, solve_bot=self._solve_hat_bottom,
        apply_op=self.apply_hat_level_operator, pre_smooth=_sym_sm,
        post_smooth=_sym_sm,
        restrict=lambda lv,
        r: np.asarray(self.hat_levels[lv].restrict_v @ r, dtype=r.dtype),
        prolong=lambda lv,
        e: np.asarray(self.hat_levels[lv].prolong_v @ e, dtype=e.dtype),
    )


def _run_multiplicative_fine(
    self: Any,
    r_tilde_perm: np.ndarray,
    *,
    n_pre: int,
    n_post: int,
    n_rep: int,
    pre_fn: Callable[[np.ndarray], np.ndarray],
    post_fn: Callable[[np.ndarray], np.ndarray],
    restrict_0: Callable[[np.ndarray], np.ndarray],
    prolong_0: Callable[[np.ndarray], np.ndarray],
    apply_0: Callable[[np.ndarray], np.ndarray],
    coarse_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Shared multiplicative fine-level pre-smooth -> coarse solve -> post-smooth."""
    def _res(u_p: np.ndarray) -> np.ndarray:
        u_orig = self._inv_sqrt_w * u_p[self._dof_inv_perm]
        return r_tilde_perm - (self._sqrt_w
            * self._fine_matvec(u_orig))[self._dof_perm]

    u_p = pre_fn(r_tilde_perm)
    for _ in range(n_pre - 1):
        u_p = u_p + pre_fn(_res(u_p))
    e0 = _repeat_coarse_cycle(restrict_0(_res(u_p)), n_rep, apply_0, coarse_fn)
    u_p = u_p + prolong_0(e0)
    for _ in range(n_post):
        u_p = u_p + post_fn(_res(u_p))
    return u_p


def apply_bpx_scaled_perm(self: Any, r_tilde_perm: np.ndarray) -> np.ndarray:
    """Apply strictly SPD additive BPX in permuted space."""
    n_levs = len(self.levels)
    r_levs = [self._restrict_fine_to_level0(r_tilde_perm)]
    if self._energy_orthonormal:
        for lev in range(n_levs - 1):
            r_levs.append(self._restrict_coarse(lev, r_levs[lev]))
        u = self._solve_bottom(r_levs[-1])
        for lev in range(n_levs - 2, -1, -1):
            u = self._prolongate_coarse(lev,
                u) + self._apply_energy_parent_detail(lev, r_levs[lev])
        starts, ends, r0 = self._dof_leaf_starts, self._dof_leaf_ends, r_levs[0]
        z_hi = np.empty_like(r_tilde_perm)
        for b, inv_b in enumerate(self._leaf_d0_inv):
            s0, s1, q_b = int(starts[b]), int(ends[b]), self._leaf_q_list[b]
            z_hi[s0:s1] = (inv_b @ r_tilde_perm[s0:s1]) - (q_b @ r0[b,
                : q_b.shape[1]])
        return self._prolongate_level0_to_fine(u) + z_hi

    r_hi_fine = r_tilde_perm - self._prolongate_level0_to_fine(r_levs[0])
    r_details = []
    for lev in range(n_levs - 1):
        r_next = self._restrict_coarse(lev, r_levs[lev])
        r_levs.append(r_next)
        r_details.append(r_levs[lev] - self._prolongate_coarse(lev, r_next))
    u = self._solve_bottom(r_levs[-1])
    for lev in range(n_levs - 2, -1, -1):
        s_det = self._apply_coarse_smoother(lev, r_details[lev], direction="sym")
        s_det = s_det - self._prolongate_coarse(lev,
            self._restrict_coarse(lev, s_det))
        u = self._prolongate_coarse(lev, u) + s_det
    z_hi = self._apply_leaf_smoother(r_hi_fine, direction="sym")
    z_hi = z_hi - self._prolongate_level0_to_fine(
        self._restrict_fine_to_level0(z_hi))
    return self._prolongate_level0_to_fine(u) + z_hi


def apply_hat_scaled_perm(self: Any, r_tilde_perm: np.ndarray) -> np.ndarray:
    """Apply :math:`H^{+1/2}`-conforming trilinear-hat preconditioner."""
    assert self._hat_p_fine_0 is not None and self._hat_r_0_fine is not None
    dt_r = r_tilde_perm.dtype
    if self.config.cycle == "bpx":
        n_levs = len(self.hat_levels)
        r_vs = [np.asarray(self._hat_r_0_fine @ r_tilde_perm, dtype=dt_r)]
        for lev in range(n_levs - 1):
            r_vs.append(np.asarray(self.hat_levels[lev].restrict_v @ r_vs[lev],
                dtype=dt_r))
        u = self._solve_hat_bottom(r_vs[-1])
        for lev in range(n_levs - 2, -1, -1):
            u = np.asarray(self.hat_levels[lev].prolong_v @ u,
                dtype=dt_r) + self._apply_hat_smoother(
                lev, r_vs[lev], direction="sym", omega=self._coarse_sym_omegas[lev]
            )
        return np.asarray(self._hat_p_fine_0 @ u,
            dtype=dt_r) + self._apply_hat_fine_smoother(
            r_tilde_perm, direction="sym", omega=self._leaf_sym_omega
        )

    is_sym, n_calls, n_rep = _cycle_flags(self)
    coarse_fn = (
        (lambda r: self._hat_symmetric_cycle_coarse(0, r, n_coarse_calls=n_calls))
        if is_sym
        else (lambda r: self._hat_vcycle_coarse(0, r, n_coarse_calls=n_calls))
    )
    if (
        (not is_sym) or self.config.top_level_mode == "additive"
        or self._fine_matvec is None
    ):
        r0 = np.asarray(self._hat_r_0_fine @ r_tilde_perm, dtype=dt_r)
        z0 = _repeat_coarse_cycle(r0, n_rep,
            lambda x: self.apply_hat_level_operator(0, x), coarse_fn)
        w_f = self._leaf_sym_omega if (is_sym or self.is_complex) else None
        return np.asarray(self._hat_p_fine_0 @ z0,
            dtype=dt_r) + self._apply_hat_fine_smoother(
            r_tilde_perm, direction="sym", omega=w_f
        )

    n_sm = max(1, int(self.config.n_pre_smooth))
    def _sm_fn(r: np.ndarray) -> np.ndarray:
        return self._apply_hat_fine_smoother(
            r, direction="sym", omega=self._leaf_sym_omega
        )

    return _run_multiplicative_fine(
        self, r_tilde_perm, n_pre=n_sm, n_post=n_sm, n_rep=n_rep,
        pre_fn=_sm_fn, post_fn=_sm_fn,
        restrict_0=lambda r: np.asarray(self._hat_r_0_fine @ r, dtype=dt_r),
        prolong_0=lambda e: np.asarray(self._hat_p_fine_0 @ e, dtype=dt_r),
        apply_0=lambda x: self.apply_hat_level_operator(0, x), coarse_fn=coarse_fn,
    )


def apply_scaled_perm(self: Any, r_tilde_perm: np.ndarray) -> np.ndarray:
    """Apply preconditioner in scaled leaf-permuted coordinates."""
    if self.config.basis == "trilinear_hat":
        return self._apply_hat_scaled_perm(r_tilde_perm)
    if self.config.cycle == "bpx":
        return self._apply_bpx_scaled_perm(r_tilde_perm)

    is_sym, n_calls, n_rep = _cycle_flags(self)
    coarse_fn = (
        (lambda r: self._symmetric_vcycle_coarse(0, r, n_coarse_calls=n_calls))
        if is_sym
        else (lambda r: self._vcycle_coarse(0, r, n_coarse_calls=n_calls))
    )
    if self.config.top_level_mode == "additive" or self._fine_matvec is None:
        r_c = self._restrict_fine_to_level0(r_tilde_perm)
        z_c = _repeat_coarse_cycle(r_c, n_rep,
            lambda x: self.apply_level_operator(0, x), coarse_fn)
        z_coarse = self._prolongate_level0_to_fine(z_c)
        if is_sym and self._energy_orthonormal:
            starts, ends = self._dof_leaf_starts, self._dof_leaf_ends
            if (
                self._energy_leaf_coupled
                and self._leaf_coupled_mask is not None
                and self._leaf_schwarz_ov_scale is not None
            ):
                ov, r_s, z_hi = (
                    self._leaf_schwarz_ov_scale,
                    r_tilde_perm * self._leaf_schwarz_ov_scale,
                    np.zeros_like(r_tilde_perm)
                )
                for b, inv_b in enumerate(self._leaf_d0_inv):
                    if bool(self._leaf_coupled_mask[b]):
                        p_idx = self._leaf_schwarz_patches[b]
                        if p_idx.size > 0:
                            z_hi[p_idx] += self._leaf_schwarz_inv_blocks[b] @ r_s[
                                p_idx]
                    else:
                        s0, s1, q_b = int(starts[b]), int(
                            ends[b]), self._leaf_q_list[b]
                        rs_b = r_s[s0:s1]
                        z_hi[s0:s1] += (inv_b @ rs_b) - (q_b @ (q_b.T @ rs_b))
                return z_coarse + (z_hi * ov)
            z_hi = np.empty_like(r_tilde_perm)
            for b, inv_b in enumerate(self._leaf_d0_inv):
                s0, s1, q_b = int(starts[b]), int(ends[b]), self._leaf_q_list[b]
                z_hi[s0:s1] = (inv_b @ r_tilde_perm[s0:s1]) - (q_b @ r_c[b,
                    : q_b.shape[1]])
            return z_coarse + z_hi
        r_hi = r_tilde_perm - self._prolongate_level0_to_fine(r_c)
        z_hi_raw = self._apply_leaf_smoother(r_hi, direction="sym")
        if is_sym:
            z_hi_raw = z_hi_raw - self._prolongate_level0_to_fine(
                self._restrict_fine_to_level0(z_hi_raw))
        return z_coarse + z_hi_raw

    w_f: float | None = self._leaf_sym_omega if (is_sym or self.is_complex) else None
    pre_dir: Any = "sym" if is_sym else "forward"
    post_dir: Any = "sym" if is_sym else "backward"
    n_pre = max(1, int(self.config.n_pre_smooth)) if is_sym else 1
    n_post = n_pre if is_sym else (1 if self.config.n_post_smooth > 0 else 0)
    return _run_multiplicative_fine(
        self, r_tilde_perm, n_pre=n_pre, n_post=n_post, n_rep=n_rep,
        pre_fn=lambda r: self._apply_leaf_smoother(r, direction=pre_dir, omega=w_f),
        post_fn=lambda r: self._apply_leaf_smoother(r, direction=post_dir,
        omega=w_f),
        restrict_0=self._restrict_fine_to_level0,
        prolong_0=self._prolongate_level0_to_fine,
        apply_0=lambda x: self.apply_level_operator(0, x), coarse_fn=coarse_fn,
    )


def verify_symmetry(self: Any, n_probes: int = 8, seed: int = 0) -> float:
    """Estimate relative symmetry error of :math:`\\tilde{M}^{-1}`."""
    n = self.n_fine_dofs
    if n <= 256 and not self.is_complex:
        eye = np.eye(n, dtype=np.float64)
        cols = np.column_stack([self.apply_scaled(eye[:, j]) for j in range(n)])
        return float(np.linalg.norm(cols - cols.T,
            ord="fro") / max(float(np.linalg.norm(cols, ord="fro")), 1e-30))
    rng, max_err = np.random.default_rng(seed), 0.0
    for _ in range(int(n_probes)):
        x, y = rng.standard_normal(n), rng.standard_normal(n)
        mx, my = self.apply_scaled(x), self.apply_scaled(y)
        sc = max(float(np.linalg.norm(x) * np.linalg.norm(my)),
            float(np.linalg.norm(y) * np.linalg.norm(mx)), 1e-30)
        max_err = max(max_err, abs(float(np.dot(x, my)) - float(np.dot(y, mx))) / sc)
    return max_err


def verify_energy_orthonormality(self: Any) -> float:
    """Return max ``||Q_B^T S_{BB} Q_B - I||_inf`` across all leaf boxes."""
    if not self._energy_orthonormal or self._leaf_d0_blocks is None:
        return 0.0
    return max(
        (
            float(np.max(np.abs(q_b.T @ s_bb @ q_b - np.eye(q_b.shape[1]))))
            for q_b,
            s_bb in zip(self._leaf_q_list, self._leaf_d0_blocks, strict=True)
            if q_b.shape[1] > 0
        ),
        default=0.0,
    )


def verify_orthonormality(self: Any) -> float:
    """Return basis-condition error across all transfer levels."""
    if self.config.basis == "trilinear_hat":
        mats = [m for m in (self._hat_p_fine_0,
            *(hl.prolong_v for hl in self.hat_levels[:-1])) if m is not None]
        return max((float(np.max(np.abs(np.asarray(m @ np.ones(int(m.shape[1])))
            - 1.0))) for m in mats), default=0.0)
    if self._energy_orthonormal:
        return self.verify_energy_orthonormality()
    max_err = max(
        (float(np.max(np.abs(q_b.T @ q_b
        - np.eye(q_b.shape[1])))) for q_b in self._leaf_q_list if q_b.shape[1] > 0),
        default=0.0,
    )
    for lev in range(len(self.levels) - 1):
        p_lev = self.levels[lev + 1]
        t_mat, c_ptr, c_ids = p_lev.transfer_to_parent, self.tree.levels[lev
            + 1].children_ptr, self.tree.levels[lev + 1].children_ids
        assert t_mat is not None and c_ptr is not None and c_ids is not None
        for p in range(p_lev.n_boxes):
            rp = int(p_lev.ranks[p])
            if rp == 0:
                continue
            gram = sum(
                (t_mat[int(c_ids[i]), :rp,
                : int(self.levels[lev].ranks[int(c_ids[i])])] @ t_mat[int(c_ids[i]),
                :rp, : int(self.levels[lev].ranks[int(c_ids[i])])].T for i in range(
                    int(c_ptr[p]), int(c_ptr[p + 1]))),
                np.zeros((rp, rp), dtype=np.float64),
            )
            max_err = max(max_err, float(np.max(np.abs(gram - np.eye(rp)))))
    return max_err


def verify_galerkin_nesting(self: Any, seed: int = 0) -> float:
    """Verify ``A_{l+1} u == R_l A_l P_l u`` across all coarse levels."""
    rng, max_rel = np.random.default_rng(seed), 0.0
    if self.config.basis == "trilinear_hat":
        for lev in range(len(self.hat_levels) - 1):
            hl_c, hl_p = self.hat_levels[lev], self.hat_levels[lev + 1]
            assert hl_c.prolong_v is not None and hl_c.restrict_v is not None
            u_p = rng.standard_normal(hl_p.n_verts) + (1j
                * rng.standard_normal(hl_p.n_verts) if self.is_complex else 0.0)
            lhs = self.apply_hat_level_operator(lev + 1, u_p)
            rhs = np.asarray(hl_c.restrict_v @ self.apply_hat_level_operator(lev,
                np.asarray(hl_c.prolong_v @ u_p)))
            max_rel = max(max_rel,
                float(np.linalg.norm(lhs - rhs) / max(float(np.linalg.norm(lhs)),
                1e-30)))
        return max_rel
    for lev in range(len(self.levels) - 1):
        p_lev = self.levels[lev + 1]
        u_p = np.zeros((p_lev.n_boxes, p_lev.r_pad), dtype=self.dtype)
        for b in range(p_lev.n_boxes):
            rb = int(p_lev.ranks[b])
            if rb > 0:
                u_p[b,
                    :rb] = rng.standard_normal(rb) + (1j * rng.standard_normal(rb)
                    if self.is_complex else 0.0)
        lhs = self.apply_level_operator(lev + 1, u_p)
        rhs = self._restrict_coarse(lev,
            self.apply_level_operator(lev, self._prolongate_coarse(lev, u_p)))
        max_rel = max(max_rel,
            float(np.linalg.norm(lhs - rhs) / max(float(np.linalg.norm(lhs)),
            1e-30)))
    return max_rel
