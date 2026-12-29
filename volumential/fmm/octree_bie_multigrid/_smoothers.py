# SPDX-License-Identifier: MIT
"""Leaf, coarse, hat, and bottom-level smoother/solver routines."""

from __future__ import annotations

from typing import (
    Any,
    Literal,
)

import numpy as np
from scipy import linalg as sla

from volumential.fmm.octree_bie_multigrid.linalg import _apply_csr_gs_sweep
from volumential.fmm.octree_bie_multigrid.types import (
    _mg_arr_f64,
    _mg_arr_i32,
    _mg_arr_i64,
)


def solve_hat_bottom(self: Any, f_bot: np.ndarray) -> np.ndarray:
    """Solve the coarsest trilinear-hat system via SPD pseudoinverse."""
    assert self._hat_bottom_pinv is not None
    return np.asarray(self._hat_bottom_pinv @ f_bot, dtype=f_bot.dtype)


def apply_hat_smoother(
    self: Any,
    lev: int,
    r_vert: np.ndarray,
    *,
    direction: Literal["forward", "backward", "sym"] = "sym",
    omega: float | None = None,
) -> np.ndarray:
    """Apply Jacobi, coupled vertex-sheet-block, or point SymGS smoother."""
    hl = self.hat_levels[lev]
    w = self.config.omega if omega is None else float(omega)
    if self.config.smoother == "vertex_sheet_block":
        if not hl.vertex_sheet_groups:
            return w * (hl.diag_inv * r_vert)
        if (
            self._c_lib is not None
            and not np.iscomplexobj(r_vert)
            and hl.vs_unsplit_idx_i32 is not None
            and hl.unsplit_diag_inv is not None
            and hl.vs_split_grp_offsets is not None
            and hl.vs_split_grp_vids is not None
            and hl.vs_split_inv_offsets is not None
            and hl.vs_split_inv_data is not None
        ):
            r_c = np.ascontiguousarray(r_vert, dtype=np.float64)
            out_c = np.empty(hl.n_verts, dtype=np.float64)
            self._c_lib.mg_apply_vertex_sheet_block_f64(
                int(hl.n_verts),
                int(hl.vs_unsplit_idx_i32.size),
                _mg_arr_i32(hl.vs_unsplit_idx_i32),
                _mg_arr_f64(hl.unsplit_diag_inv),
                int(hl.n_split_verts),
                _mg_arr_i32(hl.vs_split_grp_offsets),
                _mg_arr_i32(hl.vs_split_grp_vids),
                _mg_arr_i64(hl.vs_split_inv_offsets),
                _mg_arr_f64(hl.vs_split_inv_data),
                float(w),
                _mg_arr_f64(r_c),
                _mg_arr_f64(out_c),
            )
            return out_c
        out = np.zeros_like(r_vert)
        if (
            hl.unsplit_vert_idx is not None
            and hl.unsplit_diag_inv is not None
            and hl.unsplit_vert_idx.size > 0
        ):
            out[hl.unsplit_vert_idx] = (
                hl.unsplit_diag_inv * r_vert[hl.unsplit_vert_idx]
            )
        for grp, inv_b in zip(
            hl.vertex_sheet_groups, hl.vertex_sheet_inv_blocks, strict=True
        ):
            out[grp] = inv_b @ r_vert[grp]
        return w * out
    if self.config.smoother == "sym_gauss_seidel":
        use_c = self.config.use_compiled_c
        if direction == "forward":
            w_gs = min(max(w, 1e-4), 1.95)
            return _apply_csr_gs_sweep(
                hl.near_indptr,
                hl.near_indices,
                hl.near_data,
                hl.diag_inv,
                r_vert,
                w_gs,
                +1,
                use_compiled_c=use_c,
            )
        if direction == "backward":
            w_gs = min(max(w, 1e-4), 1.95)
            return _apply_csr_gs_sweep(
                hl.near_indptr,
                hl.near_indices,
                hl.near_data,
                hl.diag_inv,
                r_vert,
                w_gs,
                -1,
                use_compiled_c=use_c,
            )
        # Strictly SPD symmetric point Gauss-Seidel scaled by outer omega:
        # omega * (D + U)^{-1} D (D + L)^{-1}
        z1 = _apply_csr_gs_sweep(
            hl.near_indptr,
            hl.near_indices,
            hl.near_data,
            hl.diag_inv,
            r_vert,
            1.0,
            +1,
            use_compiled_c=use_c,
        )
        mid = hl.diag_vals * z1
        z2 = _apply_csr_gs_sweep(
            hl.near_indptr,
            hl.near_indices,
            hl.near_data,
            hl.diag_inv,
            mid,
            1.0,
            -1,
            use_compiled_c=use_c,
        )
        return w * z2
    # Cheap diagonal Jacobi (NO overlapping Schwarz)
    return w * (hl.diag_inv * r_vert)


def apply_hat_fine_smoother(
    self: Any,
    r_tilde_perm: np.ndarray,
    *,
    direction: Literal["forward", "backward", "sym"] = "sym",
    omega: float | None = None,
) -> np.ndarray:
    """Apply cheap fine-level Jacobi or sparse point SymGS (zero Schwarz)."""
    w = self.config.omega if omega is None else float(omega)
    sm = self.config.smoother
    if (
        sm == "sym_gauss_seidel"
        and self._hat_fine_near_indptr is not None
        and self._hat_fine_near_indices is not None
        and self._hat_fine_near_data is not None
        and self._hat_fine_diag_vals is not None
        and self._hat_fine_diag_inv is not None
    ):
        use_c = self.config.use_compiled_c
        if direction == "forward":
            w_gs = min(max(w, 1e-4), 1.95)
            return _apply_csr_gs_sweep(
                self._hat_fine_near_indptr,
                self._hat_fine_near_indices,
                self._hat_fine_near_data,
                self._hat_fine_diag_inv,
                r_tilde_perm,
                w_gs,
                +1,
                use_compiled_c=use_c,
            )
        if direction == "backward":
            w_gs = min(max(w, 1e-4), 1.95)
            return _apply_csr_gs_sweep(
                self._hat_fine_near_indptr,
                self._hat_fine_near_indices,
                self._hat_fine_near_data,
                self._hat_fine_diag_inv,
                r_tilde_perm,
                w_gs,
                -1,
                use_compiled_c=use_c,
            )
        z1 = _apply_csr_gs_sweep(
            self._hat_fine_near_indptr,
            self._hat_fine_near_indices,
            self._hat_fine_near_data,
            self._hat_fine_diag_inv,
            r_tilde_perm,
            1.0,
            +1,
            use_compiled_c=use_c,
        )
        mid = self._hat_fine_diag_vals * z1
        z2 = _apply_csr_gs_sweep(
            self._hat_fine_near_indptr,
            self._hat_fine_near_indices,
            self._hat_fine_near_data,
            self._hat_fine_diag_inv,
            mid,
            1.0,
            -1,
            use_compiled_c=use_c,
        )
        return w * z2
    if sm in ("block_jacobi", "vertex_sheet_block") and self._leaf_d0_inv:
        if (
            self._c_lib is not None
            and not np.iscomplexobj(r_tilde_perm)
            and self._leaf_d0_inv_offsets is not None
            and self._leaf_d0_inv_flat is not None
        ):
            r_c = np.ascontiguousarray(r_tilde_perm, dtype=np.float64)
            out_c = np.empty_like(r_c)
            self._c_lib.mg_apply_leaf_block_jacobi_f64(
                len(self._leaf_d0_inv),
                _mg_arr_i64(self._dof_leaf_starts),
                _mg_arr_i64(self._dof_leaf_ends),
                _mg_arr_i64(self._leaf_d0_inv_offsets),
                _mg_arr_f64(self._leaf_d0_inv_flat),
                float(w),
                _mg_arr_f64(r_c),
                _mg_arr_f64(out_c),
                int(self.config.n_threads),
            )
            return out_c
        out = np.empty_like(r_tilde_perm)
        starts = self._dof_leaf_starts
        ends = self._dof_leaf_ends
        for b, inv_b in enumerate(self._leaf_d0_inv):
            s0, s1 = int(starts[b]), int(ends[b])
            out[s0:s1] = inv_b @ r_tilde_perm[s0:s1]
        return w * out
    # Point diagonal Jacobi
    if self._hat_fine_diag_inv is not None:
        return w * (self._hat_fine_diag_inv * r_tilde_perm)
    if self._leaf_diag_scalar_inv is not None:
        return w * (self._leaf_diag_scalar_inv * r_tilde_perm)
    return w * r_tilde_perm


def solve_bottom(self: Any, f_bot: np.ndarray) -> np.ndarray:
    """Solve the coarsest bottom-level system via LU or rank-pruned pinv."""
    rhs_active = f_bot[self._bottom_box_idx, self._bottom_mode_idx]
    if self._bottom_pinv is not None:
        sol_active = self._bottom_pinv @ rhs_active
    else:
        is_cplx_vec = bool(np.iscomplexobj(rhs_active))
        if is_cplx_vec and not self.is_complex:
            sol_active = sla.lu_solve(
                self._bottom_lu, np.real(rhs_active), check_finite=False
            ) + 1j * sla.lu_solve(
                self._bottom_lu, np.imag(rhs_active), check_finite=False
            )
        else:
            sol_active = sla.lu_solve(
                self._bottom_lu,
                rhs_active.astype(self.dtype, copy=False),
                check_finite=False,
            )
    out = np.zeros_like(f_bot, dtype=sol_active.dtype)
    out[self._bottom_box_idx, self._bottom_mode_idx] = sol_active
    return out


def apply_coarse_gs_forward(
    self: Any, lev: int, r_lev: np.ndarray, omega: float
) -> np.ndarray:
    """Apply forward block Gauss--Seidel ``(D/omega + L)^{-1} r``."""
    lv = self.levels[lev]
    u = np.zeros_like(r_lev)
    d_inv = lv.diag_box_inv
    ranks = lv.ranks
    for b in range(lv.n_boxes):
        rb = int(ranks[b])
        if rb == 0:
            continue
        rhs_b = r_lev[b, :rb].copy()
        for bs, blk in lv.gs_lower[b]:
            rs = int(ranks[bs])
            if rs > 0:
                rhs_b = rhs_b - blk @ u[bs, :rs]
        u[b, :rb] = omega * (d_inv[b, :rb, :rb] @ rhs_b)
    return u


def apply_coarse_gs_backward(
    self: Any, lev: int, r_lev: np.ndarray, omega: float
) -> np.ndarray:
    """Apply backward block Gauss--Seidel ``(D/omega + U)^{-1} r``."""
    lv = self.levels[lev]
    u = np.zeros_like(r_lev)
    d_inv = lv.diag_box_inv
    ranks = lv.ranks
    for b in range(lv.n_boxes - 1, -1, -1):
        rb = int(ranks[b])
        if rb == 0:
            continue
        rhs_b = r_lev[b, :rb].copy()
        for bs, blk in lv.gs_upper[b]:
            rs = int(ranks[bs])
            if rs > 0:
                rhs_b = rhs_b - blk @ u[bs, :rs]
        u[b, :rb] = omega * (d_inv[b, :rb, :rb] @ rhs_b)
    return u


def apply_coarse_smoother(
    self: Any,
    lev: int,
    r_lev: np.ndarray,
    *,
    direction: Literal["forward", "backward", "sym"] = "sym",
    omega: float | None = None,
) -> np.ndarray:
    """Apply configured smoother at coarse level ``lev``."""
    lv = self.levels[lev]
    sm = self.config.smoother
    w = self.config.omega if omega is None else float(omega)

    if sm == "block_jacobi":
        return w * np.einsum("bij,bj->bi", lv.diag_box_inv, r_lev, optimize=True)
    if sm == "damped_jacobi":
        return w * (lv.diag_scalar_inv * r_lev)
    if sm == "list1_strong_coupling":
        mask = lv.coupled_box_mask
        if lv.schwarz_mode == "as":
            ov = lv.schwarz_ov_scale
            assert ov is not None
            r_s = r_lev * ov
            out = np.zeros_like(r_lev)
            if mask is None:
                out = np.einsum(
                    "bij,bj->bi", lv.diag_box_inv, r_s, optimize=True
                )
            else:
                sm_idx = np.nonzero(~mask)[0]
                if sm_idx.size > 0:
                    out[sm_idx] = np.einsum(
                        "bij,bj->bi",
                        lv.diag_box_inv[sm_idx],
                        r_s[sm_idx],
                        optimize=True,
                    )
                for b in np.nonzero(mask)[0]:
                    bi = int(b)
                    b_idx, m_idx = lv.schwarz_patches[bi]
                    inv_p = lv.schwarz_inv_blocks[bi]
                    if inv_p.size > 0:
                        out[b_idx, m_idx] += inv_p @ r_s[b_idx, m_idx]
            return w * (out * ov)
        # Selective RAS: cheap single-box Jacobi on smooth boxes,
        # tiny coupled patch only on strongly coupled boxes
        out = np.zeros_like(r_lev)
        if mask is None:
            out = np.einsum(
                "bij,bj->bi", lv.diag_box_inv, r_lev, optimize=True
            )
        else:
            sm_idx = np.nonzero(~mask)[0]
            if sm_idx.size > 0:
                out[sm_idx] = np.einsum(
                    "bij,bj->bi",
                    lv.diag_box_inv[sm_idx],
                    r_lev[sm_idx],
                    optimize=True,
                )
            ranks = lv.ranks
            for b in np.nonzero(mask)[0]:
                bi = int(b)
                rb = int(ranks[bi])
                b_idx, m_idx = lv.schwarz_patches[bi]
                inv_own = lv.schwarz_inv_blocks[bi]
                if rb > 0 and inv_own.size > 0:
                    out[bi, :rb] = inv_own @ r_lev[b_idx, m_idx]
        return w * out

    if sm == "overlapping_schwarz":
        if not lv.schwarz_inv_blocks:
            return w * np.einsum(
                "bij,bj->bi", lv.diag_box_inv, r_lev, optimize=True
            )
        if lv.schwarz_mode == "as":
            ov = lv.schwarz_ov_scale
            assert ov is not None
            r_s = r_lev * ov
            out = np.zeros_like(r_lev)
            for (b_idx, m_idx), inv_p in zip(
                lv.schwarz_patches, lv.schwarz_inv_blocks, strict=True
            ):
                if inv_p.size > 0:
                    out[b_idx, m_idx] += inv_p @ r_s[b_idx, m_idx]
            return w * (out * ov)
        # Restricted additive Schwarz (RAS)
        out = np.zeros_like(r_lev)
        ranks = lv.ranks
        for b, ((b_idx, m_idx), inv_own) in enumerate(
            zip(lv.schwarz_patches, lv.schwarz_inv_blocks, strict=True)
        ):
            rb = int(ranks[b])
            if rb > 0 and inv_own.size > 0:
                out[b, :rb] = inv_own @ r_lev[b_idx, m_idx]
        return w * out

    # sym_gauss_seidel
    w_gs = min(max(w, 1e-4), 1.95)
    if direction == "forward":
        return self._apply_coarse_gs_forward(lev, r_lev, w_gs)
    if direction == "backward":
        return self._apply_coarse_gs_backward(lev, r_lev, w_gs)
    # Strictly SPD symmetric Gauss-Seidel:
    # omega * (D + U)^{-1} D (D + L)^{-1} when used with Lanczos damping,
    # or SSOR (D/w + U)^{-1} ((2-w)/w D) (D/w + L)^{-1} when w != 1
    if self.config.cycle in ("symmetric_vcycle", "symmetric_wcycle"):
        z1 = self._apply_coarse_gs_forward(lev, r_lev, 1.0)
        mid = np.einsum("bij,bj->bi", lv.diag_blocks, z1, optimize=True)
        return w * self._apply_coarse_gs_backward(lev, mid, 1.0)
    z1 = self._apply_coarse_gs_forward(lev, r_lev, w_gs)
    mid = ((2.0 - w_gs) / w_gs) * np.einsum(
        "bij,bj->bi", lv.diag_blocks, z1, optimize=True
    )
    return self._apply_coarse_gs_backward(lev, mid, w_gs)


def apply_leaf_gs_forward(
    self: Any, r_tilde_perm: np.ndarray, omega: float
) -> np.ndarray:
    """Apply forward leaf-box block Gauss--Seidel in permuted variables."""
    out = np.zeros_like(r_tilde_perm)
    starts = self._dof_leaf_starts
    ends = self._dof_leaf_ends
    for b, inv_b in enumerate(self._leaf_d0_inv):
        s0, s1 = int(starts[b]), int(ends[b])
        rhs_b = r_tilde_perm[s0:s1].copy()
        if b < len(self._leaf_gs_lower):
            for bs, blk in self._leaf_gs_lower[b]:
                j0, j1 = int(starts[bs]), int(ends[bs])
                rhs_b = rhs_b - blk @ out[j0:j1]
        out[s0:s1] = omega * (inv_b @ rhs_b)
    return out


def apply_leaf_gs_backward(
    self: Any, r_tilde_perm: np.ndarray, omega: float
) -> np.ndarray:
    """Apply backward leaf-box block Gauss--Seidel in permuted variables."""
    out = np.zeros_like(r_tilde_perm)
    starts = self._dof_leaf_starts
    ends = self._dof_leaf_ends
    n_leaves = len(self._leaf_d0_inv)
    for b in range(n_leaves - 1, -1, -1):
        s0, s1 = int(starts[b]), int(ends[b])
        rhs_b = r_tilde_perm[s0:s1].copy()
        if b < len(self._leaf_gs_upper):
            for bs, blk in self._leaf_gs_upper[b]:
                j0, j1 = int(starts[bs]), int(ends[bs])
                rhs_b = rhs_b - blk @ out[j0:j1]
        out[s0:s1] = omega * (self._leaf_d0_inv[b] @ rhs_b)
    return out


def apply_leaf_smoother(
    self: Any,
    r_tilde_perm: np.ndarray,
    *,
    direction: Literal["forward", "backward", "sym"] = "sym",
    omega: float | None = None,
) -> np.ndarray:
    """Apply configured fine-level leaf smoother in scaled permuted variables."""
    sm = self.config.smoother
    w = self.config.omega if omega is None else float(omega)
    starts = self._dof_leaf_starts
    ends = self._dof_leaf_ends

    if sm == "damped_jacobi" and self._leaf_diag_scalar_inv is not None:
        return w * (self._leaf_diag_scalar_inv * r_tilde_perm)

    if sm == "list1_strong_coupling":
        mask_f = self._leaf_coupled_mask
        if self._leaf_schwarz_mode == "as":
            ov = self._leaf_schwarz_ov_scale
            assert ov is not None
            r_s = r_tilde_perm * ov
            out = np.zeros_like(r_tilde_perm)
            for b, inv_b in enumerate(self._leaf_d0_inv):
                if mask_f is not None and bool(mask_f[b]):
                    p_idx = self._leaf_schwarz_patches[b]
                    inv_p = self._leaf_schwarz_inv_blocks[b]
                    if p_idx.size > 0:
                        out[p_idx] += inv_p @ r_s[p_idx]
                else:
                    s0, s1 = int(starts[b]), int(ends[b])
                    out[s0:s1] += inv_b @ r_s[s0:s1]
            return w * (out * ov)
        if (
            self._c_lib is not None
            and not np.iscomplexobj(r_tilde_perm)
            and self._leaf_d0_inv_offsets is not None
            and self._leaf_d0_inv_flat is not None
            and self._leaf_ras_coupled_i32 is not None
            and self._leaf_ras_idx_offsets is not None
            and self._leaf_ras_idx_flat is not None
            and self._leaf_ras_inv_offsets is not None
            and self._leaf_ras_inv_flat is not None
        ):
            r_c = np.ascontiguousarray(r_tilde_perm, dtype=np.float64)
            out_c = np.empty_like(r_c)
            self._c_lib.mg_apply_leaf_ras_f64(
                len(self._leaf_d0_inv),
                _mg_arr_i64(self._dof_leaf_starts),
                _mg_arr_i64(self._dof_leaf_ends),
                _mg_arr_i32(self._leaf_ras_coupled_i32),
                _mg_arr_i64(self._leaf_d0_inv_offsets),
                _mg_arr_f64(self._leaf_d0_inv_flat),
                _mg_arr_i64(self._leaf_ras_idx_offsets),
                _mg_arr_i64(self._leaf_ras_idx_flat),
                _mg_arr_i64(self._leaf_ras_inv_offsets),
                _mg_arr_f64(self._leaf_ras_inv_flat),
                float(w),
                _mg_arr_f64(r_c),
                _mg_arr_f64(out_c),
                int(self.config.n_threads),
            )
            return out_c
        out = np.empty_like(r_tilde_perm)
        for b, inv_b in enumerate(self._leaf_d0_inv):
            s0, s1 = int(starts[b]), int(ends[b])
            if mask_f is not None and bool(mask_f[b]):
                p_idx = self._leaf_schwarz_patches[b]
                inv_own = self._leaf_schwarz_inv_blocks[b]
                out[s0:s1] = inv_own @ r_tilde_perm[p_idx]
            else:
                out[s0:s1] = inv_b @ r_tilde_perm[s0:s1]
        return (w * out) if w != 1.0 else out

    if sm == "overlapping_schwarz" and self._leaf_schwarz_inv_blocks:
        if self._leaf_schwarz_mode == "as":
            ov = self._leaf_schwarz_ov_scale
            assert ov is not None
            r_s = r_tilde_perm * ov
            out = np.zeros_like(r_tilde_perm)
            for p_idx, inv_p in zip(
                self._leaf_schwarz_patches,
                self._leaf_schwarz_inv_blocks,
                strict=True,
            ):
                if p_idx.size > 0:
                    out[p_idx] += inv_p @ r_s[p_idx]
            return w * (out * ov)
        out = np.zeros_like(r_tilde_perm)
        for b, (p_idx, inv_own) in enumerate(
            zip(
                self._leaf_schwarz_patches,
                self._leaf_schwarz_inv_blocks,
                strict=True,
            )
        ):
            s0, s1 = int(starts[b]), int(ends[b])
            if p_idx.size > 0:
                out[s0:s1] = inv_own @ r_tilde_perm[p_idx]
        return w * out

    if sm == "sym_gauss_seidel" and self._leaf_d0_blocks is not None:
        w_gs = min(max(w, 1e-4), 1.95)
        if direction == "forward":
            return self._apply_leaf_gs_forward(r_tilde_perm, w_gs)
        if direction == "backward":
            return self._apply_leaf_gs_backward(r_tilde_perm, w_gs)
        z1 = self._apply_leaf_gs_forward(r_tilde_perm, w_gs)
        mid = np.empty_like(z1)
        fac = (2.0 - w_gs) / w_gs
        for b, d_blk in enumerate(self._leaf_d0_blocks):
            s0, s1 = int(starts[b]), int(ends[b])
            mid[s0:s1] = fac * (d_blk @ z1[s0:s1])
        return self._apply_leaf_gs_backward(mid, w_gs)

    # Default block_jacobi
    if (
        self._c_lib is not None
        and not np.iscomplexobj(r_tilde_perm)
        and self._leaf_d0_inv_offsets is not None
        and self._leaf_d0_inv_flat is not None
    ):
        r_c = np.ascontiguousarray(r_tilde_perm, dtype=np.float64)
        out_c = np.empty_like(r_c)
        self._c_lib.mg_apply_leaf_block_jacobi_f64(
            len(self._leaf_d0_inv),
            _mg_arr_i64(self._dof_leaf_starts),
            _mg_arr_i64(self._dof_leaf_ends),
            _mg_arr_i64(self._leaf_d0_inv_offsets),
            _mg_arr_f64(self._leaf_d0_inv_flat),
            float(w),
            _mg_arr_f64(r_c),
            _mg_arr_f64(out_c),
            int(self.config.n_threads),
        )
        return out_c
    out = np.empty_like(r_tilde_perm)
    for b, inv_b in enumerate(self._leaf_d0_inv):
        s0, s1 = int(starts[b]), int(ends[b])
        out[s0:s1] = inv_b @ r_tilde_perm[s0:s1]
    return (w * out) if w != 1.0 else out
