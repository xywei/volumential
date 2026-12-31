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


_AUTO_COMPLEX_OMEGA_SMOOTHERS: frozenset[str] = frozenset({
    "block_jacobi",
    "damped_jacobi",
    "list1_strong_coupling",
    "overlapping_schwarz",
    "vertex_sheet_block",
    "sym_gauss_seidel",
})


def _active_box_mode_map(n_boxes: int, ranks: np.ndarray) -> tuple[np.ndarray,
    np.ndarray]:
    """Return flattened ``(box_idx, mode_idx)`` arrays for active modal DOFs."""
    box_l = [b for b in range(n_boxes) for _ in range(int(ranks[b]))]
    mode_l = [m for b in range(n_boxes) for m in range(int(ranks[b]))]
    return np.asarray(box_l, dtype=np.int64), np.asarray(mode_l, dtype=np.int64)


def _run_stage5_and_6_bottom(st: _AssemblyState) -> Any:
    """Run Stage 5 (bottom LU/pinv) and Stage 6 (damping & object assembly)."""
    cfg, dt, ortho_levels = st.config, st.dt, st.ortho_levels
    bot = ortho_levels[-1]
    n_bot_box = bot.total_dofs
    a_bot = np.zeros((n_bot_box, n_bot_box), dtype=dt)
    bot_box_idx, bot_mode_idx = _active_box_mode_map(bot.n_boxes, bot.ranks)

    for tgts, srcs, blks in (
        (bot.list1_tgt, bot.list1_src, bot.list1_blocks),
        (bot.list2_tgt, bot.list2_src, bot.list2_blocks),
    ):
        for k_p in range(tgts.size):
            bt, bs = int(tgts[k_p]), int(srcs[k_p])
            rt, rs = int(bot.ranks[bt]), int(bot.ranks[bs])
            a_bot[
                int(bot.dof_starts[bt]) : int(bot.dof_ends[bt]),
                int(bot.dof_starts[bs]) : int(bot.dof_ends[bs]),
            ] += blks[k_p, :rt, :rs]
    if st.sym_enforce:
        a_bot = 0.5 * (a_bot + a_bot.T)

    hat_bottom_pinv: np.ndarray | None = None
    box_bottom_pinv: np.ndarray | None = None
    bottom_rank_def = 0
    if st.use_hat:
        hl_bot = st.hat_levels_out[-1]
        e_bot_d = hl_bot.e_mat[bot_box_idx * bot.r_pad + bot_mode_idx, :].toarray()
        a_bot_hat = e_bot_d.T @ a_bot @ e_bot_d
        if st.sym_enforce:
            hat_bottom_pinv = _safe_invert_spd_pinv_block(0.5
                * (a_bot_hat + a_bot_hat.T))
        else:
            pinv_hat: Any = sla.pinv(a_bot_hat, rtol=1e-11, check_finite=False)
            hat_bottom_pinv = np.asarray(pinv_hat, dtype=dt)
        n_bot = hl_bot.n_verts
        bot_lu = (np.eye(1, dtype=dt), np.zeros(1, dtype=np.int32))
    else:
        n_bot = n_bot_box
        bot_lu = sla.lu_factor(a_bot, overwrite_a=False, check_finite=False)
        diag_u = np.abs(np.diag(bot_lu[0]))
        if diag_u.size > 0 and float(np.min(diag_u)) < 1e-10 * max(
            float(np.max(diag_u)), 1e-30):
            if st.sym_enforce and not st.is_complex:
                evals_b = sla.eigvalsh(a_bot, check_finite=False)
                bottom_rank_def = int(np.sum(np.abs(evals_b) <= 1e-10
                    * max(float(np.max(np.abs(evals_b))), 1e-30)))
                box_bottom_pinv = _safe_invert_spd_pinv_block(a_bot, rtol=1e-10)
            else:
                svals_b = np.asarray(sla.svdvals(a_bot, check_finite=False),
                    dtype=np.float64)
                bottom_rank_def = int(np.sum(svals_b <= 1e-10
                    * max(float(svals_b[0]), 1e-30)))
                box_bottom_pinv = np.asarray(sla.pinv(a_bot, rtol=1e-10,
                    check_finite=False), dtype=dt)
    bottom_lu_ms = (time.perf_counter() - st.t_lu0) * 1e3
    total_setup_ms = st.t_tree_ms + (time.perf_counter() - st.t_all0) * 1e3

    storage_bytes = (
        sum(
            lv.list1_blocks.nbytes + lv.list2_blocks.nbytes + lv.diag_box_inv.nbytes
            + sum(blk.nbytes for blk in lv.schwarz_inv_blocks)
            + (0 if lv.transfer_to_parent is None else lv.transfer_to_parent.nbytes)
            for lv in ortho_levels
        )
        + sum(blk.nbytes for blk in st.leaf_d0_inv)
        + sum(blk.nbytes for blk in st.leaf_schwarz_invs)
        + (hat_bottom_pinv.nbytes if hat_bottom_pinv is not None else a_bot.nbytes)
    )
    detail_proj_sym = bool(
        (not st.use_hat) and (not st.use_energy_ortho)
        and cfg.cycle in ("symmetric_vcycle", "symmetric_wcycle")
        and abs(complex(st.alpha)) == 0.0 and abs(complex(st.beta)) == 0.0
        and abs(complex(st.gamma)) > 0.0
    )
    fine_near_perm_csr: sps.csr_matrix | None = st.fine_near_csr
    if st.use_hat and cfg.smoother in ("sym_gauss_seidel",
        "damped_jacobi") and fine_near_perm_csr is None and st.leaf_d0_blocks:
        blk_mats = [sps.csr_matrix(b) for b in st.leaf_d0_blocks if b.size > 0]
        if blk_mats:
            fine_near_perm_csr = sps.csr_matrix(sps.block_diag(blk_mats,
                format="csr"))

    n_eff = st.n_eff_levels
    dummy_stats = OctreeMultigridStats(
        n_fine_dofs=st.n_fine_dofs_tot, n_coarse_levels=len(ortho_levels),
        level_n_boxes=tuple(lv.n_boxes for lv in ortho_levels),
        level_n_dofs=(
            tuple(hl.n_verts for hl in st.hat_levels_out) if st.use_hat
            else tuple(lv.total_dofs for lv in ortho_levels)
        ),
        level_n_list1_pairs=tuple(int(lv.list1_tgt.size) for lv in ortho_levels),
        level_n_list2_pairs=tuple(int(lv.list2_tgt.size) for lv in ortho_levels),
        bottom_dofs=n_bot,
        dof_reduction_ratio=float(st.n_fine_dofs_tot) / max(float(n_bot), 1.0),
        tree_setup_ms=float(st.t_tree_ms), basis_setup_ms=float(st.basis_ms),
        near_project_ms=float(st.near_ms), list2_setup_ms=float(st.list2_ms),
        bottom_lu_ms=float(bottom_lu_ms), smoother_setup_ms=float(st.smoother_ms),
        total_setup_ms=float(total_setup_ms),
        orthonormality_max_err=0.0, galerkin_nesting_err=0.0,
        coarse_storage_mb=float(storage_bytes) / (1024.0 * 1024.0),
        n_sheet_split_boxes=tuple(st.n_split_per_level[:n_eff]),
        max_sheets_per_box=tuple(st.max_sheets_per_level[:n_eff]),
        sheet_split_counts_by_level=tuple(st.sheet_counts_per_level[:n_eff]),
        sheet_split_mode_used=st.sheet_mode_used,
        compiled_c_used=bool(st.compiled_c_used),
        basis_kind=str(cfg.basis),
        leaf_coupled_box_fraction=float(st.leaf_coupled_frac),
        level_coupled_box_fractions=tuple(st.level_coupled_fracs),
        energy_orthonormal_max_err=0.0,
        max_skel_interp_entry=float(st.max_skel_interp_entry),
    )

    obj = st.cls(
        nodes=st.pts, normals=st.nrms, weights=st.wts, spec=st.spec,
        alpha=st.alpha, beta=st.beta, gamma=st.gamma, config=cfg, tree=st.tree,
        leaf_q_list=st.leaf_q_list, leaf_d0_inv=st.leaf_d0_inv, levels=ortho_levels,
        bottom_lu=bot_lu, bottom_active_map=(bot_box_idx, bot_mode_idx),
        stats=dummy_stats, is_complex=st.is_complex, fine_matvec=st.fine_matvec,
        leaf_d0_blocks=st.leaf_d0_blocks if (st.want_sgs or st.use_energy_ortho)
        else None,
        leaf_diag_scalar_inv=st.leaf_diag_scalar_inv,
        leaf_gs_lower=tuple(st.leaf_gs_lower_list),
        leaf_gs_upper=tuple(st.leaf_gs_upper_list),
        leaf_schwarz_mode=st.schwarz_mode,
        leaf_schwarz_patches=tuple(st.leaf_schwarz_patches),
        leaf_schwarz_inv_blocks=tuple(st.leaf_schwarz_invs),
        leaf_schwarz_ov_scale=st.leaf_schwarz_ov_scale,
        leaf_coupled_mask=st.leaf_coupled_mask,
        hat_levels=tuple(st.hat_levels_out), hat_p_fine_0=st.hat_p_fine_0,
        hat_r_0_fine=st.hat_r_0_fine, hat_bottom_pinv=hat_bottom_pinv,
        hat_fine_near_csr=fine_near_perm_csr, bottom_pinv=box_bottom_pinv,
        n_pruned_coarse_modes=st.n_pruned_hat_modes + bottom_rank_def,
        bottom_rank_deficiency=bottom_rank_def,
        energy_orthonormal=st.use_energy_ortho,
        energy_leaf_coupled=st.energy_leaf_coupled,
        energy_parent_detail=tuple(st.energy_parent_detail_levels),
        energy_cross_detail=tuple(st.energy_cross_detail_levels),
        detail_project_coarse_sym=detail_proj_sym,
        rank1_stab_alpha=st.rank1_stab_alpha,
        use_skel_far=(st.use_hat or st.use_energy_ortho), n_components=st.n_comp,
    )

    # Stage 6: Automatic smoother damping (Lanczos for real SPD V/W-cycles,
    # complex Arnoldi spectral-radius bound for ALL complex smoothers incl. SGS)
    use_sym_unit = cfg.cycle in ("symmetric_vcycle", "symmetric_wcycle")
    if use_sym_unit or (
        st.is_complex and cfg.cycle in ("vcycle",
        "wcycle") and cfg.smoother in _AUTO_COMPLEX_OMEGA_SMOOTHERS
    ):
        est_fn = (
            _estimate_complex_smoother_omega if st.is_complex
            else _estimate_spd_smoother_omega
        )
        s_dir: Any = "sym" if use_sym_unit else "forward"
        if st.use_hat:
            for lev_c in range(len(obj.hat_levels) - 1):
                if obj.hat_levels[lev_c].n_verts > 0:
                    obj._coarse_sym_omegas[lev_c] = est_fn(
                        obj.hat_levels[lev_c].n_verts,
                        lambda x, _l=lev_c: obj.apply_hat_level_operator(_l, x),
                        lambda x, _l=lev_c,
                        _d=s_dir: obj._apply_hat_smoother(_l, x, direction=_d,
                        omega=1.0),
                        float(cfg.omega), seed=1729 + lev_c,
                    )
        else:
            for lev_c in range(len(obj.levels) - 1):
                lv_c = obj.levels[lev_c]
                if lv_c.total_dofs <= 0:
                    continue
                b_act, m_act = _active_box_mode_map(lv_c.n_boxes, lv_c.ranks)

                def _wrap_box(
                    x_vec: np.ndarray, fn: Callable[[np.ndarray], np.ndarray],
                    _nb: int = lv_c.n_boxes, _rp: int = lv_c.r_pad,
                    _bx: np.ndarray = b_act, _ma: np.ndarray = m_act,
                ) -> np.ndarray:
                    arr = np.zeros((_nb, _rp), dtype=obj.dtype)
                    arr[_bx, _ma] = x_vec
                    return fn(arr)[_bx, _ma]

                obj._coarse_sym_omegas[lev_c] = est_fn(
                    lv_c.total_dofs,
                    lambda x, _l=lev_c,
                    _w=_wrap_box: _w(x, lambda a: obj.apply_level_operator(_l, a)),
                    lambda x, _l=lev_c, _w=_wrap_box, _u=use_sym_unit: _w(
                        x,
                        (lambda a: obj._apply_coarse_sym_unit(_l, a))
                        if _u
                        else (lambda a: obj._apply_coarse_smoother(_l, a,
                        direction="forward", omega=1.0)),
                    ),
                    float(cfg.omega), seed=1729 + lev_c,
                )

        if cfg.top_level_mode == "multiplicative" and obj._fine_matvec is not None:
            fmv = obj._fine_matvec
            sf_fn = (
                obj._apply_hat_fine_smoother if st.use_hat
                else obj._apply_leaf_smoother
            )
            leaf_dir: Any = "sym" if st.use_hat else s_dir
            obj._leaf_sym_omega = est_fn(
                obj.n_fine_dofs,
                lambda x_p: (obj._sqrt_w
                * fmv(obj._inv_sqrt_w * x_p[obj._dof_inv_perm]))[obj._dof_perm],
                lambda x_p, _f=sf_fn, _d=leaf_dir: _f(x_p, direction=_d, omega=1.0),
                float(cfg.omega), max_steps=12, seed=1728,
            )

    obj.stats = OctreeMultigridStats(
        **{
            **dummy_stats.__dict__,
            "orthonormality_max_err": float(obj.verify_orthonormality()),
            "galerkin_nesting_err": float(obj.verify_galerkin_nesting()),
            "energy_orthonormal_max_err": float(obj.verify_energy_orthonormality()),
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
    leaf_near_builder: Callable[...,
    tuple[np.ndarray, list[np.ndarray], dict[tuple[int, int], np.ndarray] | None,
    bool]],
    is_complex: bool,
    r_rcip_leaf_blocks: list[np.ndarray] | None = None,
    exact_galerkin_matrix: np.ndarray | None = None,
    fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
    leaf_hypersingular_curl_builder: Callable[...,
    tuple[np.ndarray, list[np.ndarray], float]] | None = None,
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
        cls=cls, nodes=nodes, normals=normals, weights=weights, spec=spec,
        alpha=alpha, beta=beta, gamma=gamma, config=config, tree=tree,
        t_tree_ms=t_tree_ms,
        leaf_near_builder=leaf_near_builder, is_complex=is_complex,
        r_rcip_leaf_blocks=r_rcip_leaf_blocks,
        exact_galerkin_matrix=exact_galerkin_matrix,
        fine_matvec=fine_matvec,
        leaf_hypersingular_curl_builder=leaf_hypersingular_curl_builder,
        rank1_stab_vec=rank1_stab_vec, rank1_stab_alpha=rank1_stab_alpha,
        leaf_far_pair_eval=leaf_far_pair_eval,
        leaf_pair_norms_getter=leaf_pair_norms_getter,
        eff_max_bottom_dofs=eff_max_bottom_dofs, fine_near_csr=fine_near_csr,
        node_elem=node_elem, element_neighbors=element_neighbors,
        node_neighbors=node_neighbors, surface_component_ids=surface_component_ids,
        box_node_idx=[],
    )
    run_stage0_and_leaf_basis(st)
    run_stage1b_coarse_basis(st)
    run_stage2_and_3_galerkin(st)
    run_stage4a_leaf_smoothers(st)
    run_stage4b_coarse_smoothers(st)
    return _run_stage5_and_6_bottom(st)
