# SPDX-License-Identifier: MIT
"""Stages 5-6 (bottom solve, damping) and top-level assembly orchestrator."""

from __future__ import annotations

import time
from collections.abc import (
    Callable,
    Sequence,
)
from typing import Any

import numpy as np
from scipy import (
    linalg as sla,
    sparse as sps,
)

from volumential.fmm.octree_bie_multigrid._assembly_coarse_basis import (
    run_stage1b_coarse_basis,
)
from volumential.fmm.octree_bie_multigrid._assembly_coarse_smoothers import (
    run_stage4b_coarse_smoothers,
)
from volumential.fmm.octree_bie_multigrid._assembly_galerkin import (
    run_stage2_and_3_galerkin,
)
from volumential.fmm.octree_bie_multigrid._assembly_leaf_basis import (
    _AssemblyState,
    run_stage0_and_leaf_basis,
)
from volumential.fmm.octree_bie_multigrid._assembly_leaf_smoothers import (
    run_stage4a_leaf_smoothers,
)
from volumential.fmm.octree_bie_multigrid.linalg import (
    _estimate_complex_smoother_omega,
    _estimate_spd_smoother_omega,
    _safe_invert_spd_pinv_block,
)
from volumential.fmm.octree_bie_multigrid.types import (
    MultigridKernelSpec,
    OctreeMultigridConfig,
    OctreeMultigridStats,
)
from volumential.tree.occupied import OccupiedBoxTree


def _run_stage5_and_6_bottom(st: _AssemblyState) -> Any:
    """Run Stage 5 (bottom LU/pinv) and Stage 6 (damping & object assembly)."""
    alpha = st.alpha
    basis_ms = st.basis_ms
    beta = st.beta
    cls = st.cls
    compiled_c_used = st.compiled_c_used
    config = st.config
    dt = st.dt
    energy_cross_detail_levels = st.energy_cross_detail_levels
    energy_leaf_coupled = st.energy_leaf_coupled
    energy_parent_detail_levels = st.energy_parent_detail_levels
    fine_matvec = st.fine_matvec
    fine_near_csr = st.fine_near_csr
    gamma = st.gamma
    hat_levels_out = st.hat_levels_out
    hat_p_fine_0 = st.hat_p_fine_0
    hat_r_0_fine = st.hat_r_0_fine
    is_complex = st.is_complex
    leaf_coupled_frac = st.leaf_coupled_frac
    leaf_coupled_mask = st.leaf_coupled_mask
    leaf_d0_blocks = st.leaf_d0_blocks
    leaf_d0_inv = st.leaf_d0_inv
    leaf_diag_scalar_inv = st.leaf_diag_scalar_inv
    leaf_gs_lower_list = st.leaf_gs_lower_list
    leaf_gs_upper_list = st.leaf_gs_upper_list
    leaf_q_list = st.leaf_q_list
    leaf_schwarz_invs = st.leaf_schwarz_invs
    leaf_schwarz_ov_scale = st.leaf_schwarz_ov_scale
    leaf_schwarz_patches = st.leaf_schwarz_patches
    level_coupled_fracs = st.level_coupled_fracs
    list2_ms = st.list2_ms
    max_sheets_per_level = st.max_sheets_per_level
    max_skel_interp_entry = st.max_skel_interp_entry
    n_comp = st.n_comp
    n_eff_levels = st.n_eff_levels
    n_fine_dofs_tot = st.n_fine_dofs_tot
    n_pruned_hat_modes = st.n_pruned_hat_modes
    n_split_per_level = st.n_split_per_level
    near_ms = st.near_ms
    nrms = st.nrms
    ortho_levels = st.ortho_levels
    pts = st.pts
    rank1_stab_alpha = st.rank1_stab_alpha
    schwarz_mode = st.schwarz_mode
    sheet_counts_per_level = st.sheet_counts_per_level
    sheet_mode_used = st.sheet_mode_used
    smoother_ms = st.smoother_ms
    spec = st.spec
    sym_enforce = st.sym_enforce
    t_all0 = st.t_all0
    t_lu0 = st.t_lu0
    t_tree_ms = st.t_tree_ms
    tree = st.tree
    use_energy_ortho = st.use_energy_ortho
    use_hat = st.use_hat
    want_sgs = st.want_sgs
    wts = st.wts
    bot = ortho_levels[-1]
    n_bot_box = bot.total_dofs
    a_bot = np.zeros((n_bot_box, n_bot_box), dtype=dt)
    box_idx_list: list[int] = []
    mode_idx_list: list[int] = []
    for b in range(bot.n_boxes):
        for m in range(int(bot.ranks[b])):
            box_idx_list.append(b)
            mode_idx_list.append(m)
    bot_box_idx = np.asarray(box_idx_list, dtype=np.int64)
    bot_mode_idx = np.asarray(mode_idx_list, dtype=np.int64)

    for tgts, srcs, blks in (
        (bot.list1_tgt, bot.list1_src, bot.list1_blocks),
        (bot.list2_tgt, bot.list2_src, bot.list2_blocks),
    ):
        for k_p in range(tgts.size):
            bt = int(tgts[k_p])
            bs = int(srcs[k_p])
            rt = int(bot.ranks[bt])
            rs = int(bot.ranks[bs])
            i0, i1 = int(bot.dof_starts[bt]), int(bot.dof_ends[bt])
            j0, j1 = int(bot.dof_starts[bs]), int(bot.dof_ends[bs])
            a_bot[i0:i1, j0:j1] += blks[k_p, :rt, :rs]
    if sym_enforce:
        a_bot = 0.5 * (a_bot + a_bot.T)

    hat_bottom_pinv: np.ndarray | None = None
    box_bottom_pinv: np.ndarray | None = None
    bottom_rank_def = 0
    if use_hat:
        hl_bot = hat_levels_out[-1]
        active_bot_rows = bot_box_idx * bot.r_pad + bot_mode_idx
        e_bot_d = hl_bot.e_mat[active_bot_rows, :].toarray()
        a_bot_hat = e_bot_d.T @ a_bot @ e_bot_d
        if sym_enforce:
            a_bot_hat = 0.5 * (a_bot_hat + a_bot_hat.T)
            hat_bottom_pinv = _safe_invert_spd_pinv_block(a_bot_hat)
        else:
            hat_bottom_pinv = np.asarray(
                sla.pinv(a_bot_hat, rtol=1e-11, check_finite=False),
                dtype=dt,
            )
        n_bot = hl_bot.n_verts
        bot_lu = (
            np.eye(1, dtype=dt),
            np.zeros(1, dtype=np.int32),
        )
    else:
        n_bot = n_bot_box
        bot_lu = sla.lu_factor(a_bot, overwrite_a=False, check_finite=False)
        # Cheap rank check on cut coarse basis: fall back to SVD/eigh pinv
        # if diagonal LU pivots indicate near-linear dependence.
        diag_u = np.abs(np.diag(bot_lu[0]))
        if diag_u.size > 0:
            max_u = max(float(np.max(diag_u)), 1e-30)
            if float(np.min(diag_u)) < 1e-10 * max_u:
                if sym_enforce and not is_complex:
                    evals_b = sla.eigvalsh(a_bot, check_finite=False)
                    max_eb = max(float(np.max(np.abs(evals_b))), 1e-30)
                    bottom_rank_def = int(
                        np.sum(np.abs(evals_b) <= 1e-10 * max_eb)
                    )
                    box_bottom_pinv = _safe_invert_spd_pinv_block(
                        a_bot, rtol=1e-10
                    )
                else:
                    svals_b = np.asarray(
                        sla.svdvals(a_bot, check_finite=False),
                        dtype=np.float64,
                    )
                    max_sb = max(float(svals_b[0]), 1e-30)
                    bottom_rank_def = int(
                        np.sum(svals_b <= 1e-10 * max_sb)
                    )
                    box_bottom_pinv = np.asarray(
                        sla.pinv(a_bot, rtol=1e-10, check_finite=False),
                        dtype=dt,
                    )
    bottom_lu_ms = (time.perf_counter() - t_lu0) * 1e3

    total_setup_ms = t_tree_ms + (time.perf_counter() - t_all0) * 1e3

    storage_bytes = (
        sum(
            lv.list1_blocks.nbytes
            + lv.list2_blocks.nbytes
            + lv.diag_box_inv.nbytes
            + sum(blk.nbytes for blk in lv.schwarz_inv_blocks)
            + (
                0
                if lv.transfer_to_parent is None
                else lv.transfer_to_parent.nbytes
            )
            for lv in ortho_levels
        )
        + sum(blk.nbytes for blk in leaf_d0_inv)
        + sum(blk.nbytes for blk in leaf_schwarz_invs)
        + (
            hat_bottom_pinv.nbytes
            if hat_bottom_pinv is not None
            else a_bot.nbytes
        )
    )

    # Auto-enable detail-space coarse smoothing for order -1 single-layer S
    # in box_legendre symmetric V/W-cycles so lambda_max stays O(1)
    detail_proj_sym = bool(
        (not use_hat)
        and (not use_energy_ortho)
        and config.cycle in ("symmetric_vcycle", "symmetric_wcycle")
        and abs(complex(alpha)) == 0.0
        and abs(complex(beta)) == 0.0
        and abs(complex(gamma)) > 0.0
    )

    # Fallback fine sparse CSR from leaf_d0_blocks only if hat + SGS/Jacobi
    fine_near_perm_csr: sps.csr_matrix | None = fine_near_csr
    if (
        use_hat
        and config.smoother in ("sym_gauss_seidel", "damped_jacobi")
        and fine_near_perm_csr is None
        and leaf_d0_blocks
    ):
        blk_mats = [
            sps.csr_matrix(blk)
            for blk in leaf_d0_blocks
            if blk.size > 0
        ]
        if blk_mats:
            fine_near_perm_csr = sps.csr_matrix(
                sps.block_diag(blk_mats, format="csr")
            )

    level_dofs_tuple = (
        tuple(hl.n_verts for hl in hat_levels_out)
        if use_hat
        else tuple(lv.total_dofs for lv in ortho_levels)
    )

    dummy_stats = OctreeMultigridStats(
        n_fine_dofs=n_fine_dofs_tot,
        n_coarse_levels=len(ortho_levels),
        level_n_boxes=tuple(lv.n_boxes for lv in ortho_levels),
        level_n_dofs=level_dofs_tuple,
        level_n_list1_pairs=tuple(int(lv.list1_tgt.size) for lv in ortho_levels),
        level_n_list2_pairs=tuple(int(lv.list2_tgt.size) for lv in ortho_levels),
        bottom_dofs=n_bot,
        dof_reduction_ratio=float(n_fine_dofs_tot) / max(float(n_bot), 1.0),
        tree_setup_ms=float(t_tree_ms),
        basis_setup_ms=float(basis_ms),
        near_project_ms=float(near_ms),
        list2_setup_ms=float(list2_ms),
        bottom_lu_ms=float(bottom_lu_ms),
        smoother_setup_ms=float(smoother_ms),
        total_setup_ms=float(total_setup_ms),
        orthonormality_max_err=0.0,
        galerkin_nesting_err=0.0,
        coarse_storage_mb=float(storage_bytes) / (1024.0 * 1024.0),
        n_sheet_split_boxes=tuple(n_split_per_level[:n_eff_levels]),
        max_sheets_per_box=tuple(max_sheets_per_level[:n_eff_levels]),
        sheet_split_counts_by_level=tuple(
            sheet_counts_per_level[:n_eff_levels]
        ),
        sheet_split_mode_used=sheet_mode_used,
        compiled_c_used=bool(compiled_c_used),
        basis_kind=str(config.basis),
        leaf_coupled_box_fraction=float(leaf_coupled_frac),
        level_coupled_box_fractions=tuple(level_coupled_fracs),
        energy_orthonormal_max_err=0.0,
        max_skel_interp_entry=float(max_skel_interp_entry),
    )

    obj = cls(
        nodes=pts,
        normals=nrms,
        weights=wts,
        spec=spec,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        config=config,
        tree=tree,
        leaf_q_list=leaf_q_list,
        leaf_d0_inv=leaf_d0_inv,
        levels=ortho_levels,
        bottom_lu=bot_lu,
        bottom_active_map=(bot_box_idx, bot_mode_idx),
        stats=dummy_stats,
        is_complex=is_complex,
        fine_matvec=fine_matvec,
        leaf_d0_blocks=(
            leaf_d0_blocks if (want_sgs or use_energy_ortho) else None
        ),
        leaf_diag_scalar_inv=leaf_diag_scalar_inv,
        leaf_gs_lower=tuple(leaf_gs_lower_list),
        leaf_gs_upper=tuple(leaf_gs_upper_list),
        leaf_schwarz_mode=schwarz_mode,
        leaf_schwarz_patches=tuple(leaf_schwarz_patches),
        leaf_schwarz_inv_blocks=tuple(leaf_schwarz_invs),
        leaf_schwarz_ov_scale=leaf_schwarz_ov_scale,
        leaf_coupled_mask=leaf_coupled_mask,
        hat_levels=tuple(hat_levels_out),
        hat_p_fine_0=hat_p_fine_0,
        hat_r_0_fine=hat_r_0_fine,
        hat_bottom_pinv=hat_bottom_pinv,
        hat_fine_near_csr=fine_near_perm_csr,
        bottom_pinv=box_bottom_pinv,
        n_pruned_coarse_modes=n_pruned_hat_modes + bottom_rank_def,
        bottom_rank_deficiency=bottom_rank_def,
        energy_orthonormal=use_energy_ortho,
        energy_leaf_coupled=energy_leaf_coupled,
        energy_parent_detail=tuple(energy_parent_detail_levels),
        energy_cross_detail=tuple(energy_cross_detail_levels),
        detail_project_coarse_sym=detail_proj_sym,
        rank1_stab_alpha=rank1_stab_alpha,
        use_skel_far=(use_hat or use_energy_ortho),
        n_components=n_comp,
    )

    # Stage 6: Automatic smoother damping (Lanczos for real SPD V/W-cycles,
    # complex Arnoldi spectral-radius bound for complex-valued cycles)
    want_auto_omega = (
        config.cycle in ("symmetric_vcycle", "symmetric_wcycle")
        or (
            is_complex
            and config.cycle in ("vcycle", "wcycle")
            and config.smoother
            in (
                "block_jacobi",
                "damped_jacobi",
                "list1_strong_coupling",
                "overlapping_schwarz",
                "vertex_sheet_block",
            )
        )
    )
    if want_auto_omega:
        _omega_estimator = (
            _estimate_complex_smoother_omega
            if is_complex
            else _estimate_spd_smoother_omega
        )
        if use_hat:
            for lev_c in range(len(obj.hat_levels) - 1):
                hl_c = obj.hat_levels[lev_c]
                n_act_v = hl_c.n_verts
                if n_act_v <= 0:
                    continue

                def _apply_ah(
                    x_vec: np.ndarray, _lev: int = lev_c
                ) -> np.ndarray:
                    return obj.apply_hat_level_operator(_lev, x_vec)

                def _apply_sh(
                    x_vec: np.ndarray, _lev: int = lev_c
                ) -> np.ndarray:
                    return obj._apply_hat_smoother(
                        _lev, x_vec, direction="sym", omega=1.0
                    )

                obj._coarse_sym_omegas[lev_c] = _omega_estimator(
                    n_act_v,
                    _apply_ah,
                    _apply_sh,
                    float(config.omega),
                    seed=1729 + lev_c,
                )
            if (
                config.top_level_mode == "multiplicative"
                and obj._fine_matvec is not None
            ):
                fmv_h = obj._fine_matvec

                def _apply_af_h(x_p: np.ndarray) -> np.ndarray:
                    u_orig = obj._inv_sqrt_w * x_p[obj._dof_inv_perm]
                    return (obj._sqrt_w * fmv_h(u_orig))[obj._dof_perm]

                def _apply_sf_h(x_p: np.ndarray) -> np.ndarray:
                    return obj._apply_hat_fine_smoother(
                        x_p, direction="sym", omega=1.0
                    )

                obj._leaf_sym_omega = _omega_estimator(
                    obj.n_fine_dofs,
                    _apply_af_h,
                    _apply_sf_h,
                    float(config.omega),
                    max_steps=12,
                    seed=1728,
                )
        else:
            use_sym_unit = config.cycle in (
                "symmetric_vcycle",
                "symmetric_wcycle",
            )
            for lev_c in range(len(obj.levels) - 1):
                lv_c = obj.levels[lev_c]
                n_act = lv_c.total_dofs
                if n_act <= 0:
                    continue
                b_idx_l: list[int] = []
                m_idx_l: list[int] = []
                for bi in range(lv_c.n_boxes):
                    for mi in range(int(lv_c.ranks[bi])):
                        b_idx_l.append(bi)
                        m_idx_l.append(mi)
                b_act = np.asarray(b_idx_l, dtype=np.int64)
                m_act = np.asarray(m_idx_l, dtype=np.int64)

                def _apply_ac(
                    x_vec: np.ndarray,
                    _lev: int = lev_c,
                    _nb: int = lv_c.n_boxes,
                    _rp: int = lv_c.r_pad,
                    _box_act: np.ndarray = b_act,
                    _ma: np.ndarray = m_act,
                ) -> np.ndarray:
                    arr = np.zeros((_nb, _rp), dtype=obj.dtype)
                    arr[_box_act, _ma] = x_vec
                    y_arr = obj.apply_level_operator(_lev, arr)
                    return y_arr[_box_act, _ma]

                def _apply_sc(
                    x_vec: np.ndarray,
                    _lev: int = lev_c,
                    _nb: int = lv_c.n_boxes,
                    _rp: int = lv_c.r_pad,
                    _box_act: np.ndarray = b_act,
                    _ma: np.ndarray = m_act,
                    _use_sym: bool = use_sym_unit,
                ) -> np.ndarray:
                    arr = np.zeros((_nb, _rp), dtype=obj.dtype)
                    arr[_box_act, _ma] = x_vec
                    if _use_sym:
                        y_arr = obj._apply_coarse_sym_unit(_lev, arr)
                    else:
                        y_arr = obj._apply_coarse_smoother(
                            _lev, arr, direction="forward", omega=1.0
                        )
                    return y_arr[_box_act, _ma]

                obj._coarse_sym_omegas[lev_c] = _omega_estimator(
                    n_act,
                    _apply_ac,
                    _apply_sc,
                    float(config.omega),
                    seed=1729 + lev_c,
                )

            if (
                config.top_level_mode == "multiplicative"
                and obj._fine_matvec is not None
            ):
                fmv = obj._fine_matvec

                def _apply_af(x_p: np.ndarray) -> np.ndarray:
                    u_orig = obj._inv_sqrt_w * x_p[obj._dof_inv_perm]
                    return (obj._sqrt_w * fmv(u_orig))[obj._dof_perm]

                def _apply_sf(x_p: np.ndarray) -> np.ndarray:
                    return obj._apply_leaf_smoother(
                        x_p, direction="sym", omega=1.0
                    )

                obj._leaf_sym_omega = _omega_estimator(
                    obj.n_fine_dofs,
                    _apply_af,
                    _apply_sf,
                    float(config.omega),
                    max_steps=12,
                    seed=1728,
                )

    ortho_err = obj.verify_orthonormality()
    nest_err = obj.verify_galerkin_nesting()
    energy_err = obj.verify_energy_orthonormality()
    obj.stats = OctreeMultigridStats(
        **{
            **dummy_stats.__dict__,
            "orthonormality_max_err": float(ortho_err),
            "galerkin_nesting_err": float(nest_err),
            "energy_orthonormal_max_err": float(energy_err),
        }
    )
    return obj


def assemble_from_leaf_near_blocks(
    cls: Any,
    *,
    nodes: np.ndarray,
    normals: np.ndarray | None,
    weights: np.ndarray,
    spec: MultigridKernelSpec,
    alpha: complex | float,
    beta: complex | float,
    gamma: complex | float,
    config: OctreeMultigridConfig,
    tree: OccupiedBoxTree,
    t_tree_ms: float,
    leaf_near_builder: Callable[
        [
            OccupiedBoxTree,
            list[np.ndarray],
            np.ndarray,
            np.ndarray,
            int,
            np.dtype[Any],
        ],
        tuple[
            np.ndarray,
            list[np.ndarray],
            dict[tuple[int, int], np.ndarray] | None,
            bool,
        ],
    ],
    is_complex: bool,
    r_rcip_leaf_blocks: list[np.ndarray] | None = None,
    exact_galerkin_matrix: np.ndarray | None = None,
    fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
    leaf_hypersingular_curl_builder: Callable[
        [
            OccupiedBoxTree,
            list[np.ndarray],
            tuple[tuple[int, ...], ...],
            int,
            float,
        ],
        tuple[np.ndarray, list[np.ndarray], float],
    ]
    | None = None,
    rank1_stab_vec: np.ndarray | None = None,
    rank1_stab_alpha: float = 0.0,
    leaf_far_pair_eval: Callable[[int, int], np.ndarray] | None = None,
    leaf_pair_norms_getter: Callable[[], np.ndarray | None] | None = None,
    eff_max_bottom_dofs: int | None = None,
    fine_near_csr: sps.csr_matrix | None = None,
    node_elem: np.ndarray | None = None,
    element_neighbors: Sequence[Sequence[int]] | None = None,
    node_neighbors: Sequence[Sequence[int]] | None = None,
    surface_component_ids: np.ndarray | None = None,
) -> Any:
    """Build the complete multilevel orthonormal or trilinear-hat hierarchy."""
    st = _AssemblyState(
        cls=cls,
        nodes=nodes,
        normals=normals,
        weights=weights,
        spec=spec,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        config=config,
        tree=tree,
        t_tree_ms=t_tree_ms,
        leaf_near_builder=leaf_near_builder,
        is_complex=is_complex,
        r_rcip_leaf_blocks=r_rcip_leaf_blocks,
        exact_galerkin_matrix=exact_galerkin_matrix,
        fine_matvec=fine_matvec,
        leaf_hypersingular_curl_builder=leaf_hypersingular_curl_builder,
        rank1_stab_vec=rank1_stab_vec,
        rank1_stab_alpha=rank1_stab_alpha,
        leaf_far_pair_eval=leaf_far_pair_eval,
        leaf_pair_norms_getter=leaf_pair_norms_getter,
        eff_max_bottom_dofs=eff_max_bottom_dofs,
        fine_near_csr=fine_near_csr,
        node_elem=node_elem,
        element_neighbors=element_neighbors,
        node_neighbors=node_neighbors,
        surface_component_ids=surface_component_ids,
        box_node_idx=[],
    )
    run_stage0_and_leaf_basis(st)
    run_stage1b_coarse_basis(st)
    run_stage2_and_3_galerkin(st)
    run_stage4a_leaf_smoothers(st)
    run_stage4b_coarse_smoothers(st)
    return _run_stage5_and_6_bottom(st)
