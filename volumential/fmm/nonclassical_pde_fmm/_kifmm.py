# SPDX-License-Identifier: MIT
"""Proxy-surface kernel-independent FMM baseline for 3D PDEs."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from volumential.fmm.nonclassical_pde_fmm._octree import (
    NonClassicalFMMResult,
    UniformOctree3D,
    _evaluate_list1_near_field,
)
from volumential.fmm.nonclassical_pde_fmm._specs import NonClassicalPDESpec


def kifmm_cube_surface_points(p_ki: int, half_side: float) -> np.ndarray:
    """Return Ying--Biros--Zorin cube proxy-surface nodes of half-side *half_side*.

    Places an equispaced :math:`p_{\\text{ki}} \\times p_{\\text{ki}}` grid on
    each of the 6 cube faces without duplicating edges or vertices, yielding
    exactly :math:`6(p_{\\text{ki}} - 1)^2 + 2` nodes.
    """
    p = int(p_ki)
    if p < 2:
        raise ValueError(f"p_ki must be >= 2, got {p_ki!r}")
    t = np.linspace(-1.0, 1.0, p)
    pts: list[tuple[float, float, float]] = []
    seen: set[tuple[int, int, int]] = set()
    for ax in range(3):
        for s_idx in (0, p - 1):
            for i in range(p):
                for j in range(p):
                    ijk = [0, 0, 0]
                    ijk[ax] = s_idx
                    other = [a for a in range(3) if a != ax]
                    ijk[other[0]] = i
                    ijk[other[1]] = j
                    key = (ijk[0], ijk[1], ijk[2])
                    if key not in seen:
                        seen.add(key)
                        pts.append(
                            (
                                float(t[key[0]]),
                                float(t[key[1]]),
                                float(t[key[2]]),
                            )
                        )
    arr = np.asarray(pts, dtype=np.float64) * float(half_side)
    return np.ascontiguousarray(arr, dtype=np.float64)

def _kifmm_shell_nodes(
    p_ki: int,
    pde_order: int,
    *,
    two_shell_for_order4: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-box ``(equiv_nodes, check_nodes)`` for KIFMM."""
    if pde_order == 4 and two_shell_for_order4:
        p2 = max(3, int(p_ki) - 2)
        y_eq = np.vstack(
            [
                kifmm_cube_surface_points(p_ki, 0.5 * 1.05),
                kifmm_cube_surface_points(p2, 0.5 * 1.25),
            ]
        )
        y_chk = np.vstack(
            [
                kifmm_cube_surface_points(p_ki, 0.5 * 2.95),
                kifmm_cube_surface_points(p2, 0.5 * 2.70),
            ]
        )
        return np.ascontiguousarray(y_eq), np.ascontiguousarray(y_chk)
    return (
        kifmm_cube_surface_points(p_ki, 0.5 * 1.05),
        kifmm_cube_surface_points(p_ki, 0.5 * 2.95),
    )

def _eval_kernel_block_matrix(
    pde: NonClassicalPDESpec,
    tgt_pts: np.ndarray,
    src_pts: np.ndarray,
) -> np.ndarray:
    """Evaluate kernel matrix ``(n_tgt * dc, n_src * dc)`` between point sets."""
    disp = tgt_pts[:, None, :] - src_pts[None, :, :]
    g_raw = pde.kernel_eval(disp)
    dc = pde.n_components
    if dc == 1:
        return np.ascontiguousarray(g_raw, dtype=np.float64)
    nt = tgt_pts.shape[0]
    ns = src_pts.shape[0]
    return np.ascontiguousarray(
        g_raw.transpose(0, 2, 1, 3).reshape(nt * dc, ns * dc), dtype=np.float64
    )

def _factor_tikhonov_svd(
    mat: np.ndarray,
    reg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return factored SVD Tikhonov pseudoinverse ``(U, s_filt, Vh)``."""
    u_m, s_m, vh_m = np.linalg.svd(mat, full_matrices=False)
    s0 = float(s_m[0]) if s_m.size else 1.0
    lam = float(reg) * max(s0, 1e-300)
    s_filt = s_m / (s_m * s_m + lam * lam)
    return (
        np.ascontiguousarray(u_m, dtype=np.float64),
        np.ascontiguousarray(s_filt, dtype=np.float64),
        np.ascontiguousarray(vh_m, dtype=np.float64),
    )

def _apply_factored_svd_rows(
    u_m: np.ndarray,
    s_filt: np.ndarray,
    vh_m: np.ndarray,
    rhs_rows: np.ndarray,
) -> np.ndarray:
    """Apply ``K^+`` to each row of ``rhs_rows (B, n_chk) -> (B, n_eq)`` stably."""
    # (K^+ @ x)^T = ((x^T @ U) * s_filt) @ Vh
    return ((rhs_rows @ u_m) * s_filt[None, :]) @ vh_m

def select_kifmm_order(pde: NonClassicalPDESpec, tol: float) -> int:
    """Return calibrated KIFMM surface order :math:`p_{\\text{ki}}` for *tol*."""
    t = float(tol)
    if pde.name == "advection_diffusion_3d":
        if t >= 1e-6:
            return 7
        if t >= 1e-9:
            return 10
        return 13
    if pde.name == "anisotropic_diffusion_3d":
        if t >= 1e-6:
            return 7
        if t >= 1e-9:
            return 10
        return 13
    if pde.pde_order == 4:
        if t >= 1e-6:
            return 6
        if t >= 1e-9:
            return 10
        return 13
    if pde.n_components == 3:
        if t >= 1e-6:
            return 8
        if t >= 1e-9:
            return 10
        return 13
    if t >= 1e-6:
        return 6
    if t >= 1e-9:
        return 9
    return 12

@dataclass
class _KIFMMLevelOps:
    """Precomputed factored KIFMM operators for one tree level."""

    box_extent: float
    uc_u: np.ndarray
    uc_filt: np.ndarray
    uc_vh: np.ndarray
    dc_u: np.ndarray
    dc_filt: np.ndarray
    dc_vh: np.ndarray
    m2m_check_mats: tuple[np.ndarray, ...] | None
    l2l_check_mats: tuple[np.ndarray, ...] | None
    m2l_mats: dict[tuple[int, int, int], np.ndarray]

class ProxySurfaceKIFMM3D:
    """Proxy-surface Kernel-Independent FMM (Ying--Biros--Zorin) on a 3D octree.

    Uses factored-SVD Tikhonov regularization for machine-stable convergence up
    to ``1e-12``, two concentric shells automatically for 4th-order PDEs,
    offset-batched BLAS GEMM M2L translations, and the exact same
    :class:`UniformOctree3D` and near-field List-1 evaluator as
    :class:`OrthonormalPDEFMM3D`.
    """

    def __init__(
        self,
        tree: UniformOctree3D,
        pde: NonClassicalPDESpec,
        *,
        p_ki: int | None = None,
        tol: float = 1e-9,
        reg: float = 1e-14,
        two_shell_for_order4: bool = True,
    ) -> None:
        """Precompute KIFMM proxy-surface operators for *tree* and *pde*."""
        t0 = time.perf_counter()
        self.tree = tree
        self.pde = pde
        self.tol = float(tol)
        self.p_ki = select_kifmm_order(pde, self.tol) if p_ki is None else int(p_ki)
        self.reg = float(reg)
        self.two_shell_for_order4 = bool(two_shell_for_order4)

        self.y_eq_unit, self.y_chk_unit = _kifmm_shell_nodes(
            self.p_ki,
            pde.pde_order,
            two_shell_for_order4=self.two_shell_for_order4,
        )
        self.n_surf_pts = int(self.y_eq_unit.shape[0])
        self.n_basis = self.n_surf_pts * pde.n_components

        # Precompute unit-box (or per-level) operators
        self._unit_uc: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._unit_dc: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._unit_m2m_chk: tuple[np.ndarray, ...] | None = None
        self._unit_l2l_chk: tuple[np.ndarray, ...] | None = None
        self._unit_m2l: dict[tuple[int, int, int], np.ndarray] = {}
        self._level_ops: dict[int, _KIFMMLevelOps] = {}

        if pde.is_homogeneous:
            self._build_homogeneous_ops()
        else:
            self._build_inhomogeneous_ops()

        self.setup_s = time.perf_counter() - t0

    def _child_shift_vec(self, oct_id: int) -> np.ndarray:
        """Return dimensionless center offset of child *oct_id* inside its parent."""
        return np.array(
            [
                0.25 if ((oct_id >> 2) & 1) else -0.25,
                0.25 if ((oct_id >> 1) & 1) else -0.25,
                0.25 if (oct_id & 1) else -0.25,
            ],
            dtype=np.float64,
        )

    def _build_homogeneous_ops(self) -> None:
        """Build unit-box KIFMM operators once and reuse across all levels."""
        pde = self.pde
        ye = self.y_eq_unit
        yc = self.y_chk_unit
        k_uc = _eval_kernel_block_matrix(pde, yc, ye)
        k_dc = _eval_kernel_block_matrix(pde, ye, yc)
        self._unit_uc = _factor_tikhonov_svd(k_uc, self.reg)
        self._unit_dc = _factor_tikhonov_svd(k_dc, self.reg)

        m2m_list: list[np.ndarray] = []
        l2l_list: list[np.ndarray] = []
        for oct_id in range(8):
            c_sh = self._child_shift_vec(oct_id)
            child_ye = c_sh[None, :] + 0.5 * ye
            child_xchk = c_sh[None, :] + 0.5 * ye
            m2m_list.append(_eval_kernel_block_matrix(pde, yc, child_ye))
            l2l_list.append(_eval_kernel_block_matrix(pde, child_xchk, yc))
        self._unit_m2m_chk = tuple(m2m_list)
        self._unit_l2l_chk = tuple(l2l_list)

        # Collect every unique List-2 offset across all levels
        all_offs: set[tuple[int, int, int]] = set()
        for l2 in self.tree.level_list2:
            for row in l2.offsets:
                all_offs.add((int(row[0]), int(row[1]), int(row[2])))
        for off in sorted(all_offs):
            neg = (-off[0], -off[1], -off[2])
            if pde.is_self_adjoint and neg in self._unit_m2l:
                self._unit_m2l[off] = np.ascontiguousarray(
                    self._unit_m2l[neg].T, dtype=np.float64
                )
                continue
            off_v = np.asarray(off, dtype=np.float64)
            self._unit_m2l[off] = _eval_kernel_block_matrix(
                pde, off_v[None, :] + ye, ye
            )

    def _build_inhomogeneous_ops(self) -> None:
        """Build level-specific KIFMM operators for inhomogeneous PDEs."""
        pde = self.pde
        ye = self.y_eq_unit
        yc = self.y_chk_unit
        for lev in range(1, self.tree.nlevels + 1):
            h_l = self.tree.level_extents[lev]
            ye_l = h_l * ye
            yc_l = h_l * yc
            uc = _factor_tikhonov_svd(
                _eval_kernel_block_matrix(pde, yc_l, ye_l), self.reg
            )
            dc = _factor_tikhonov_svd(
                _eval_kernel_block_matrix(pde, ye_l, yc_l), self.reg
            )
            m2m_c: tuple[np.ndarray, ...] | None = None
            l2l_c: tuple[np.ndarray, ...] | None = None
            if lev < self.tree.nlevels:
                m2m_list: list[np.ndarray] = []
                l2l_list: list[np.ndarray] = []
                for oct_id in range(8):
                    c_sh = h_l * self._child_shift_vec(oct_id)
                    child_ye = c_sh[None, :] + (0.5 * h_l) * ye
                    m2m_list.append(_eval_kernel_block_matrix(pde, yc_l, child_ye))
                    l2l_list.append(_eval_kernel_block_matrix(pde, child_ye, yc_l))
                m2m_c = tuple(m2m_list)
                l2l_c = tuple(l2l_list)

            m2l_d: dict[tuple[int, int, int], np.ndarray] = {}
            l2 = self.tree.level_list2[lev]
            for row in l2.offsets:
                off = (int(row[0]), int(row[1]), int(row[2]))
                neg = (-off[0], -off[1], -off[2])
                if pde.is_self_adjoint and neg in m2l_d:
                    m2l_d[off] = np.ascontiguousarray(
                        m2l_d[neg].T, dtype=np.float64
                    )
                    continue
                off_v = h_l * np.asarray(off, dtype=np.float64)
                m2l_d[off] = _eval_kernel_block_matrix(
                    pde, off_v[None, :] + ye_l, ye_l
                )
            self._level_ops[lev] = _KIFMMLevelOps(
                box_extent=h_l,
                uc_u=uc[0],
                uc_filt=uc[1],
                uc_vh=uc[2],
                dc_u=dc[0],
                dc_filt=dc[1],
                dc_vh=dc[2],
                m2m_check_mats=m2m_c,
                l2l_check_mats=l2l_c,
                m2l_mats=m2l_d,
            )

    def _get_svd_uc(
        self, lev: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return ``(U, s_filt, Vh, inv_scale)`` for upward solve at *lev*."""
        if self.pde.is_homogeneous:
            assert self._unit_uc is not None
            h_l = self.tree.level_extents[lev]
            inv_scale = h_l ** (-self.pde.homogeneity_power)
            return self._unit_uc[0], self._unit_uc[1], self._unit_uc[2], inv_scale
        op = self._level_ops[lev]
        return op.uc_u, op.uc_filt, op.uc_vh, 1.0

    def _get_svd_dc(
        self, lev: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return ``(U, s_filt, Vh, inv_scale)`` for downward solve at *lev*."""
        if self.pde.is_homogeneous:
            assert self._unit_dc is not None
            h_l = self.tree.level_extents[lev]
            inv_scale = h_l ** (-self.pde.homogeneity_power)
            return self._unit_dc[0], self._unit_dc[1], self._unit_dc[2], inv_scale
        op = self._level_ops[lev]
        return op.dc_u, op.dc_filt, op.dc_vh, 1.0

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        exclude_self: bool = True,
        include_near_field: bool = True,
    ) -> NonClassicalFMMResult:
        """Evaluate the 3D potential via Proxy-Surface KIFMM with exact breakdown."""
        tree = self.tree
        pde = self.pde
        dc = pde.n_components
        chg = np.ascontiguousarray(charges, dtype=np.float64)
        chg_sorted = chg[tree.perm]
        n_b = self.n_basis
        nlev = tree.nlevels

        # 1. Near-field List-1
        t_near0 = time.perf_counter()
        if include_near_field:
            pot_sorted = _evaluate_list1_near_field(
                tree, pde, chg_sorted, exclude_self=exclude_self
            )
        else:
            pot_sorted = (
                np.zeros((tree.n_points, dc), dtype=np.float64)
                if dc > 1
                else np.zeros(tree.n_points, dtype=np.float64)
            )
        near_s = time.perf_counter() - t_near0

        # 2. Far-field KIFMM: P2M -> M2M -> M2L -> L2L -> L2P
        t_far0 = time.perf_counter()
        mults: dict[int, np.ndarray] = {}

        # P2M at leaf level
        n_leaves = tree.n_leaves
        h_leaf = tree.leaf_extent
        leaf_centers = tree.level_centers[nlev]
        chk_rhs = np.zeros((n_leaves, n_b), dtype=np.float64)
        yc_leaf = h_leaf * self.y_chk_unit
        starts = tree.leaf_starts
        ends = tree.leaf_ends
        pts_s = tree.points_sorted
        for b in range(n_leaves):
            s0 = int(starts[b])
            s1 = int(ends[b])
            if s0 == s1:
                continue
            rel_pts = pts_s[s0:s1] - leaf_centers[b][None, :]
            g_p2c = _eval_kernel_block_matrix(pde, yc_leaf, rel_pts)
            chk_rhs[b] = g_p2c @ chg_sorted[s0:s1].reshape(-1)
        uu, fu, vhu, inv_sc = self._get_svd_uc(nlev)
        mults[nlev] = _apply_factored_svd_rows(uu, fu, vhu, chk_rhs * inv_sc)

        # Upward M2M pass (lev = nlev-1 down to 2)
        for lev in range(nlev - 1, 1, -1):
            ns_p = 1 << lev
            ns_c = 1 << (lev + 1)
            n_par = ns_p**3
            par_chk = np.zeros((n_par, n_b), dtype=np.float64)
            m_child = mults[lev + 1].reshape(ns_c, ns_c, ns_c, n_b)
            if pde.is_homogeneous:
                assert self._unit_m2m_chk is not None
                # Ratio of parent box_extent to unit box cancels inv_sc!
                h_scale = 1.0
                m2m_mats = self._unit_m2m_chk
            else:
                op_p = self._level_ops[lev]
                assert op_p.m2m_check_mats is not None
                h_scale = 1.0
                m2m_mats = op_p.m2m_check_mats
            for oct_id in range(8):
                ox = (oct_id >> 2) & 1
                oy = (oct_id >> 1) & 1
                oz = oct_id & 1
                sub_m = m_child[ox::2, oy::2, oz::2, :].reshape(n_par, n_b)
                par_chk += (sub_m @ m2m_mats[oct_id].T) * h_scale
            uu_p, fu_p, vhu_p, inv_sc_p = self._get_svd_uc(lev)
            # For homogeneous kernels, G(h_p*yc, h_p*child_ye) = h_p^a * G_unit
            # and K_uc(h_p)^+ = h_p^{-a} * K_uc_unit^+, so h_p^a cancels.
            mult_scale = 1.0 if pde.is_homogeneous else inv_sc_p
            mults[lev] = _apply_factored_svd_rows(
                uu_p, fu_p, vhu_p, par_chk * mult_scale
            )

        # M2L pass across levels 2..nlev (accumulate on check surface, solve once)
        locals_eq: dict[int, np.ndarray] = {}
        m2l_flops = 0
        for lev in range(2, nlev + 1):
            n_box = 1 << (3 * lev)
            l2 = tree.level_list2[lev]
            chk_loc = np.zeros((n_box, n_b), dtype=np.float64)
            m_lev = mults[lev]
            if pde.is_homogeneous:
                m2l_dict = self._unit_m2l
                h_l = tree.level_extents[lev]
                # G(h*d + h*ye, h*ye) = h^a * G_unit and K_dc(h)^+ = h^{-a} K_dc^+,
                # so the h^a factors cancel identically in M2L.
                m2l_scale = 1.0
                _ = h_l
            else:
                m2l_dict = self._level_ops[lev].m2l_mats
                m2l_scale = 1.0
            for idx_o in range(l2.n_offsets):
                off_t = (
                    int(l2.offsets[idx_o, 0]),
                    int(l2.offsets[idx_o, 1]),
                    int(l2.offsets[idx_o, 2]),
                )
                tgts = l2.pair_tgts[idx_o]
                srcs = l2.pair_srcs[idx_o]
                g_off = m2l_dict[off_t]
                # Batched BLAS DGEMM for all pairs sharing this List-2 offset
                contrib = (m_lev[srcs] @ g_off.T) * m2l_scale
                np.add.at(chk_loc, tgts, contrib)
                m2l_flops += 2 * int(tgts.size) * n_b * n_b
            ud, fd, vhd, _ = self._get_svd_dc(lev)
            locals_eq[lev] = _apply_factored_svd_rows(ud, fd, vhd, chk_loc)
            # Include the per-box factored-SVD check-to-equivalent cost in M2L FLOPs
            m2l_flops += 4 * n_box * n_b * n_b

        # Downward L2L pass (lev = 2 up to nlev-1)
        for lev in range(2, nlev):
            ns_p = 1 << lev
            ns_c = 1 << (lev + 1)
            n_par = ns_p**3
            loc_p = locals_eq[lev]
            loc_c_view = locals_eq[lev + 1].reshape(ns_c, ns_c, ns_c, n_b)
            ud_c, fd_c, vhd_c, _ = self._get_svd_dc(lev + 1)
            if pde.is_homogeneous:
                assert self._unit_l2l_chk is not None
                l2l_mats = self._unit_l2l_chk
                # G(h_p*child_xchk, h_p*yc) = h_p^a * G_unit and
                # K_dc(h_p/2)^+ = (h_p/2)^{-a} * K_dc_unit^+ => net 2^a.
                l2l_scale = 2.0 ** pde.homogeneity_power
            else:
                op_p = self._level_ops[lev]
                assert op_p.l2l_check_mats is not None
                l2l_mats = op_p.l2l_check_mats
                l2l_scale = 1.0
            for oct_id in range(8):
                ox = (oct_id >> 2) & 1
                oy = (oct_id >> 1) & 1
                oz = oct_id & 1
                chk_c = (loc_p @ l2l_mats[oct_id].T) * l2l_scale
                add_eq = _apply_factored_svd_rows(ud_c, fd_c, vhd_c, chk_c)
                loc_c_view[ox::2, oy::2, oz::2, :] += add_eq.reshape(
                    ns_p, ns_p, ns_p, n_b
                )

        # L2P at leaf level
        loc_leaf = locals_eq[nlev]
        x_eq_leaf = h_leaf * self.y_chk_unit
        for b in range(n_leaves):
            s0 = int(starts[b])
            s1 = int(ends[b])
            if s0 == s1:
                continue
            rel_pts = pts_s[s0:s1] - leaf_centers[b][None, :]
            g_l2p = _eval_kernel_block_matrix(pde, rel_pts, x_eq_leaf)
            val = g_l2p @ loc_leaf[b]
            if dc == 1:
                pot_sorted[s0:s1] += val
            else:
                pot_sorted[s0:s1] += val.reshape(s1 - s0, dc)

        far_s = time.perf_counter() - t_far0
        pot_orig = np.ascontiguousarray(pot_sorted[tree.inv_perm], dtype=np.float64)
        return NonClassicalFMMResult(
            method="kifmm",
            pde_name=pde.name,
            potential=pot_orig,
            setup_s=self.setup_s,
            near_s=near_s,
            far_s=far_s,
            total_s=self.setup_s + near_s + far_s,
            n_basis=self.n_basis,
            m2l_flops=m2l_flops,
            order=self.p_ki,
            n_points=tree.n_points,
            nlevels=tree.nlevels,
            extra={
                "baseline_kind": "internal_ybz_kifmm",
                "p_ki": self.p_ki,
                "n_surf_pts": self.n_surf_pts,
                "two_shell": bool(pde.pde_order == 4 and self.two_shell_for_order4),
                "reg": self.reg,
            },
        )
