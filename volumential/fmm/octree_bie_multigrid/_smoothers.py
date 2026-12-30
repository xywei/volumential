# SPDX-License-Identifier: MIT
"""Leaf, coarse, hat, and bottom-level smoother/solver routines (real & complex)."""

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


def _apply_csr_sym_gs(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    diag_vals: np.ndarray,
    diag_inv: np.ndarray,
    rhs: np.ndarray,
    direction: Literal["forward", "backward", "sym"],
    w: float,
    *,
    use_c: bool,
) -> np.ndarray:
    """Apply forward, backward, or symmetric CSR Gauss--Seidel (real/complex)."""
    if direction in ("forward", "backward"):
        return _apply_csr_gs_sweep(
            indptr, indices, data, diag_inv, rhs, min(max(w, 1e-4), 1.95),
            +1 if direction == "forward" else -1, use_compiled_c=use_c,
        )
    z1 = _apply_csr_gs_sweep(indptr, indices, data, diag_inv, rhs, 1.0, +1,
        use_compiled_c=use_c)
    return w * _apply_csr_gs_sweep(
        indptr, indices, data, diag_inv, diag_vals * z1, 1.0, -1,
        use_compiled_c=use_c
    )


def _apply_leaf_block_jacobi_impl(self: Any, r_tilde_perm: np.ndarray,
    w: float) -> np.ndarray:
    """Apply real or complex leaf diagonal block-Jacobi via Loopty LIR or NumPy."""
    if (
        self._c_lib is not None
        and r_tilde_perm.dtype == self.dtype
        and self._leaf_d0_inv_offsets is not None
        and self._leaf_d0_inv_flat is not None
    ):
        r_c = np.ascontiguousarray(r_tilde_perm, dtype=self.dtype)
        out_c = np.empty_like(r_c)
        self._c_lib.mg_apply_leaf_block_jacobi_f64(
            len(self._leaf_d0_inv), _mg_arr_i64(self._dof_leaf_starts),
            _mg_arr_i64(self._dof_leaf_ends), _mg_arr_i64(self._leaf_d0_inv_offsets),
            self._leaf_d0_inv_flat, float(w), r_c, out_c, int(self.config.n_threads),
        )
        return out_c
    out = np.empty_like(r_tilde_perm)
    for b, inv_b in enumerate(self._leaf_d0_inv):
        s0, s1 = int(self._dof_leaf_starts[b]), int(self._dof_leaf_ends[b])
        out[s0:s1] = inv_b @ r_tilde_perm[s0:s1]
    return (w * out) if w != 1.0 else out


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
            and not self.is_complex
            and hl.vs_unsplit_idx_i32 is not None
            and hl.unsplit_diag_inv is not None
            and hl.vs_split_grp_offsets is not None
            and hl.vs_split_grp_vids is not None
            and hl.vs_split_inv_offsets is not None
            and hl.vs_split_inv_data is not None
        ):
            out_c = np.empty(hl.n_verts, dtype=np.float64)
            self._c_lib.mg_apply_vertex_sheet_block_f64(
                int(hl.n_verts), int(hl.vs_unsplit_idx_i32.size),
                _mg_arr_i32(hl.vs_unsplit_idx_i32), _mg_arr_f64(hl.unsplit_diag_inv),
                int(hl.n_split_verts), _mg_arr_i32(hl.vs_split_grp_offsets),
                _mg_arr_i32(hl.vs_split_grp_vids),
                _mg_arr_i64(hl.vs_split_inv_offsets),
                _mg_arr_f64(hl.vs_split_inv_data), float(w),
                _mg_arr_f64(np.ascontiguousarray(r_vert, dtype=np.float64)),
                _mg_arr_f64(out_c),
            )
            return out_c
        out = np.zeros_like(r_vert)
        if (
            hl.unsplit_vert_idx is not None and hl.unsplit_diag_inv is not None
            and hl.unsplit_vert_idx.size > 0
        ):
            out[hl.unsplit_vert_idx] = hl.unsplit_diag_inv * r_vert[
                hl.unsplit_vert_idx]
        for grp, inv_b in zip(hl.vertex_sheet_groups, hl.vertex_sheet_inv_blocks,
            strict=True):
            out[grp] = inv_b @ r_vert[grp]
        return w * out
    if self.config.smoother == "sym_gauss_seidel":
        return _apply_csr_sym_gs(
            hl.near_indptr, hl.near_indices, hl.near_data, hl.diag_vals, hl.diag_inv,
            r_vert, direction, w, use_c=self.config.use_compiled_c,
        )
    return w * (hl.diag_inv * r_vert)


def apply_hat_fine_smoother(
    self: Any,
    r_tilde_perm: np.ndarray,
    *,
    direction: Literal["forward", "backward", "sym"] = "sym",
    omega: float | None = None,
) -> np.ndarray:
    """Apply cheap fine-level Jacobi, block-Jacobi, or sparse point SymGS."""
    w, sm = (self.config.omega if omega is None
        else float(omega)), self.config.smoother
    if (
        sm == "sym_gauss_seidel"
        and self._hat_fine_near_indptr is not None
        and self._hat_fine_near_indices is not None
        and self._hat_fine_near_data is not None
        and self._hat_fine_diag_vals is not None
        and self._hat_fine_diag_inv is not None
    ):
        return _apply_csr_sym_gs(
            self._hat_fine_near_indptr, self._hat_fine_near_indices,
            self._hat_fine_near_data,
            self._hat_fine_diag_vals, self._hat_fine_diag_inv, r_tilde_perm,
            direction, w,
            use_c=self.config.use_compiled_c,
        )
    if sm in ("block_jacobi", "vertex_sheet_block") and self._leaf_d0_inv:
        return _apply_leaf_block_jacobi_impl(self, r_tilde_perm, w)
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
    elif np.iscomplexobj(rhs_active) and not self.is_complex:
        sol_active = sla.lu_solve(self._bottom_lu, np.real(rhs_active),
            check_finite=False) + (
            1j * sla.lu_solve(self._bottom_lu, np.imag(rhs_active),
            check_finite=False)
        )
    else:
        sol_active = sla.lu_solve(
            self._bottom_lu, rhs_active.astype(self.dtype, copy=False),
            check_finite=False
        )
    out = np.zeros_like(f_bot, dtype=sol_active.dtype)
    out[self._bottom_box_idx, self._bottom_mode_idx] = sol_active
    return out


def _apply_coarse_gs_sweep(
    self: Any, lev: int, r_lev: np.ndarray, omega: float, *, forward: bool
) -> np.ndarray:
    """Apply forward or backward coarse block Gauss--Seidel sweep."""
    lv = self.levels[lev]
    u = np.zeros_like(r_lev)
    off_list = lv.gs_lower if forward else lv.gs_upper
    for b in range(lv.n_boxes) if forward else range(lv.n_boxes - 1, -1, -1):
        rb = int(lv.ranks[b])
        if rb == 0:
            continue
        rhs_b = r_lev[b, :rb].copy()
        for bs, blk in off_list[b]:
            rs = int(lv.ranks[bs])
            if rs > 0:
                rhs_b = rhs_b - blk @ u[bs, :rs]
        u[b, :rb] = omega * (lv.diag_box_inv[b, :rb, :rb] @ rhs_b)
    return u


def apply_coarse_gs_forward(self: Any, lev: int, r_lev: np.ndarray,
    omega: float) -> np.ndarray:
    """Apply forward block Gauss--Seidel ``(D/omega + L)^{-1} r``."""
    return _apply_coarse_gs_sweep(self, lev, r_lev, omega, forward=True)


def apply_coarse_gs_backward(self: Any, lev: int, r_lev: np.ndarray,
    omega: float) -> np.ndarray:
    """Apply backward block Gauss--Seidel ``(D/omega + U)^{-1} r``."""
    return _apply_coarse_gs_sweep(self, lev, r_lev, omega, forward=False)


def apply_coarse_smoother(
    self: Any,
    lev: int,
    r_lev: np.ndarray,
    *,
    direction: Literal["forward", "backward", "sym"] = "sym",
    omega: float | None = None,
) -> np.ndarray:
    """Apply configured smoother at coarse level ``lev``."""
    lv, sm = self.levels[lev], self.config.smoother
    w = self.config.omega if omega is None else float(omega)

    if sm == "block_jacobi":
        return w * np.einsum("bij,bj->bi", lv.diag_box_inv, r_lev, optimize=True)
    if sm == "damped_jacobi":
        return w * (lv.diag_scalar_inv * r_lev)
    if sm in ("list1_strong_coupling", "overlapping_schwarz"):
        if sm == "overlapping_schwarz" and not lv.schwarz_inv_blocks:
            return w * np.einsum("bij,bj->bi", lv.diag_box_inv, r_lev, optimize=True)
        mask = lv.coupled_box_mask if sm == "list1_strong_coupling" else None
        is_as = lv.schwarz_mode == "as"
        ov = lv.schwarz_ov_scale if is_as else None
        r_in = (r_lev * ov) if ov is not None else r_lev
        out = np.zeros_like(r_lev)
        if sm == "list1_strong_coupling" and mask is None:
            out = np.einsum("bij,bj->bi", lv.diag_box_inv, r_in, optimize=True)
        else:
            if sm == "list1_strong_coupling" and mask is not None:
                sm_idx = np.nonzero(~mask)[0]
                if sm_idx.size > 0:
                    out[sm_idx] = np.einsum("bij,bj->bi", lv.diag_box_inv[sm_idx],
                        r_in[sm_idx], optimize=True)
                c_iter = (int(b) for b in np.nonzero(mask)[0])
            else:
                c_iter = range(len(lv.schwarz_inv_blocks))
            for bi in c_iter:
                b_idx, m_idx = lv.schwarz_patches[bi]
                inv_p = lv.schwarz_inv_blocks[bi]
                if inv_p.size == 0:
                    continue
                if is_as:
                    out[b_idx, m_idx] += inv_p @ r_in[b_idx, m_idx]
                elif int(lv.ranks[bi]) > 0:
                    out[bi, : int(lv.ranks[bi])] = inv_p @ r_in[b_idx, m_idx]
        return w * (out * ov) if ov is not None else w * out

    w_gs = min(max(w, 1e-4), 1.95)
    if direction == "forward":
        return self._apply_coarse_gs_forward(lev, r_lev, w_gs)
    if direction == "backward":
        return self._apply_coarse_gs_backward(lev, r_lev, w_gs)
    if self.config.cycle in ("symmetric_vcycle", "symmetric_wcycle"):
        z1 = self._apply_coarse_gs_forward(lev, r_lev, 1.0)
        return w * self._apply_coarse_gs_backward(
            lev, np.einsum("bij,bj->bi", lv.diag_blocks, z1, optimize=True), 1.0
        )
    z1 = self._apply_coarse_gs_forward(lev, r_lev, w_gs)
    mid = ((2.0 - w_gs) / w_gs) * np.einsum("bij,bj->bi", lv.diag_blocks, z1,
        optimize=True)
    return self._apply_coarse_gs_backward(lev, mid, w_gs)


def _apply_leaf_gs_sweep(
    self: Any, r_tilde_perm: np.ndarray, omega: float, *, forward: bool
) -> np.ndarray:
    """Apply forward or backward leaf-box block Gauss--Seidel sweep."""
    out = np.zeros_like(r_tilde_perm)
    starts, ends = self._dof_leaf_starts, self._dof_leaf_ends
    off_list = self._leaf_gs_lower if forward else self._leaf_gs_upper
    for b in range(len(self._leaf_d0_inv)) if forward else range(
        len(self._leaf_d0_inv) - 1, -1, -1):
        s0, s1 = int(starts[b]), int(ends[b])
        rhs_b = r_tilde_perm[s0:s1].copy()
        if b < len(off_list):
            for bs, blk in off_list[b]:
                rhs_b = rhs_b - blk @ out[int(starts[bs]) : int(ends[bs])]
        out[s0:s1] = omega * (self._leaf_d0_inv[b] @ rhs_b)
    return out


def apply_leaf_gs_forward(self: Any, r_tilde_perm: np.ndarray,
    omega: float) -> np.ndarray:
    """Apply forward leaf-box block Gauss--Seidel in permuted variables."""
    return _apply_leaf_gs_sweep(self, r_tilde_perm, omega, forward=True)


def apply_leaf_gs_backward(self: Any, r_tilde_perm: np.ndarray,
    omega: float) -> np.ndarray:
    """Apply backward leaf-box block Gauss--Seidel in permuted variables."""
    return _apply_leaf_gs_sweep(self, r_tilde_perm, omega, forward=False)


def apply_leaf_smoother(
    self: Any,
    r_tilde_perm: np.ndarray,
    *,
    direction: Literal["forward", "backward", "sym"] = "sym",
    omega: float | None = None,
) -> np.ndarray:
    """Apply configured fine-level leaf smoother in scaled permuted variables."""
    sm, w = self.config.smoother, (self.config.omega if omega is None
        else float(omega))
    starts, ends = self._dof_leaf_starts, self._dof_leaf_ends

    if sm == "damped_jacobi" and self._leaf_diag_scalar_inv is not None:
        return w * (self._leaf_diag_scalar_inv * r_tilde_perm)

    if sm == "list1_strong_coupling":
        mask_f = self._leaf_coupled_mask
        if self._leaf_schwarz_mode == "as":
            ov = self._leaf_schwarz_ov_scale
            assert ov is not None
            r_s, out = r_tilde_perm * ov, np.zeros_like(r_tilde_perm)
            for b, inv_b in enumerate(self._leaf_d0_inv):
                if mask_f is not None and bool(mask_f[b]):
                    p_idx = self._leaf_schwarz_patches[b]
                    if p_idx.size > 0:
                        out[p_idx] += self._leaf_schwarz_inv_blocks[b] @ r_s[p_idx]
                else:
                    s0, s1 = int(starts[b]), int(ends[b])
                    out[s0:s1] += inv_b @ r_s[s0:s1]
            return w * (out * ov)
        if (
            self._c_lib is not None
            and r_tilde_perm.dtype == self.dtype
            and self._leaf_d0_inv_offsets is not None
            and self._leaf_d0_inv_flat is not None
            and self._leaf_ras_coupled_i32 is not None
            and self._leaf_ras_idx_offsets is not None
            and self._leaf_ras_idx_flat is not None
            and self._leaf_ras_inv_offsets is not None
            and self._leaf_ras_inv_flat is not None
        ):
            r_c = np.ascontiguousarray(r_tilde_perm, dtype=self.dtype)
            out_c = np.empty_like(r_c)
            self._c_lib.mg_apply_leaf_ras_f64(
                len(self._leaf_d0_inv), _mg_arr_i64(starts), _mg_arr_i64(ends),
                _mg_arr_i32(self._leaf_ras_coupled_i32),
                _mg_arr_i64(self._leaf_d0_inv_offsets),
                self._leaf_d0_inv_flat, _mg_arr_i64(self._leaf_ras_idx_offsets),
                _mg_arr_i64(self._leaf_ras_idx_flat),
                _mg_arr_i64(self._leaf_ras_inv_offsets),
                self._leaf_ras_inv_flat, float(w), r_c, out_c,
                int(self.config.n_threads),
            )
            return out_c
        out = np.empty_like(r_tilde_perm)
        for b, inv_b in enumerate(self._leaf_d0_inv):
            s0, s1 = int(starts[b]), int(ends[b])
            out[s0:s1] = (
                self._leaf_schwarz_inv_blocks[b] @ r_tilde_perm[
                    self._leaf_schwarz_patches[b]]
                if (mask_f is not None and bool(mask_f[b]))
                else inv_b @ r_tilde_perm[s0:s1]
            )
        return (w * out) if w != 1.0 else out

    if sm == "overlapping_schwarz" and self._leaf_schwarz_inv_blocks:
        is_as = self._leaf_schwarz_mode == "as"
        ov = self._leaf_schwarz_ov_scale if is_as else None
        r_in, out = (r_tilde_perm
            * ov) if ov is not None else r_tilde_perm, np.zeros_like(r_tilde_perm)
        for b, (p_idx,
            inv_p) in enumerate(zip(self._leaf_schwarz_patches,
            self._leaf_schwarz_inv_blocks, strict=True)):
            if p_idx.size > 0:
                if is_as:
                    out[p_idx] += inv_p @ r_in[p_idx]
                else:
                    out[int(starts[b]) : int(ends[b])] = inv_p @ r_in[p_idx]
        return w * (out * ov) if ov is not None else w * out

    if sm == "sym_gauss_seidel" and self._leaf_d0_blocks is not None:
        w_gs = min(max(w, 1e-4), 1.95)
        if direction == "forward":
            return self._apply_leaf_gs_forward(r_tilde_perm, w_gs)
        if direction == "backward":
            return self._apply_leaf_gs_backward(r_tilde_perm, w_gs)
        z1, fac = self._apply_leaf_gs_forward(r_tilde_perm,
            w_gs), (2.0 - w_gs) / w_gs
        mid = np.empty_like(z1)
        for b, d_blk in enumerate(self._leaf_d0_blocks):
            s0, s1 = int(starts[b]), int(ends[b])
            mid[s0:s1] = fac * (d_blk @ z1[s0:s1])
        return self._apply_leaf_gs_backward(mid, w_gs)

    return _apply_leaf_block_jacobi_impl(self, r_tilde_perm, w)
