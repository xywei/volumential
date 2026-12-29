# SPDX-License-Identifier: MIT
"""Stage 4A of octree multigrid assembly: leaf-level local smoothers."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.octree_bie_multigrid._assembly_leaf_basis import _AssemblyState
from volumential.fmm.octree_bie_multigrid.kernels import (
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
    eval_multigrid_vec_dl_kernel,
    eval_multigrid_vec_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.linalg import (
    _batch_invert_blocks,
    _batch_ras_own_rows,
    _compute_block_norm,
    _safe_invert_small_block,
    _safe_invert_spd_block,
    _safe_ras_own_rows,
)
from volumential.fmm.octree_bie_multigrid.types import (
    OrthonormalBoxLevel,
    TrilinearHatLevel,
    _mg_arr_f64,
    _mg_arr_i64,
)


def run_stage4a_leaf_smoothers(st: _AssemblyState) -> None:
    """Run Stage 4A: leaf Jacobi, RAS Schwarz, strong-coupling, and SGS."""
    a_tilde_perm = st.a_tilde_perm
    alpha = st.alpha
    beta = st.beta
    config = st.config
    dim = st.dim
    dof_leaf_ends = st.dof_leaf_ends
    dof_leaf_starts = st.dof_leaf_starts
    dof_sqrt_w_p = st.dof_sqrt_w_p
    dt = st.dt
    gamma = st.gamma
    inv_sqrt_w_p = st.inv_sqrt_w_p
    is_complex = st.is_complex
    is_vec = st.is_vec
    leaf_d0_blocks = st.leaf_d0_blocks
    leaf_far_pair_eval = st.leaf_far_pair_eval
    leaf_l1_fine = st.leaf_l1_fine
    leaf_pair_norms_getter = st.leaf_pair_norms_getter
    list1_blocks_0 = st.list1_blocks_0
    n_comp = st.n_comp
    n_fine_dofs_tot = st.n_fine_dofs_tot
    n_leaves = st.n_leaves
    nrms_p = st.nrms_p
    pts_p = st.pts_p
    r1_n_comp = st.r1_n_comp
    r1_vecs_p = st.r1_vecs_p
    rank1_stab_alpha = st.rank1_stab_alpha
    ranks_list = st.ranks_list
    spec = st.spec
    sqrt_w_p = st.sqrt_w_p
    sym_enforce = st.sym_enforce
    tree = st.tree
    use_energy_ortho = st.use_energy_ortho
    use_hat = st.use_hat
    wts_p = st.wts_p
    schwarz_mode = config.resolved_schwarz_variant
    want_schwarz = (not use_hat) and config.smoother == "overlapping_schwarz"
    want_strong_l1 = (
        (not use_hat) and config.smoother == "list1_strong_coupling"
    )
    want_sgs = config.smoother == "sym_gauss_seidel"
    strong_tol = float(config.strong_coupling_tol)
    strong_norm = config.strong_coupling_norm

    # For second-kind BIEs (|alpha| > 0) with a global rank-1 nullspace
    # completion (e.g., Stokes DLP -1/2 I + K + alpha_1 n n^T), exclude
    # the global rank-1 term from local diagonal/patch smoothers so it
    # cannot cancel alpha*I locally (-0.5 + alpha_1 * area_b ~ 0) while
    # keeping the Galerkin hierarchy A_l and bottom solve exact.
    exclude_r1_in_smoother = (
        abs(alpha) > 0.0
        and abs(rank1_stab_alpha) > 0.0
        and r1_vecs_p is not None
        and not use_energy_ortho
    )
    if use_hat and config.smoother in ("damped_jacobi", "sym_gauss_seidel"):
        leaf_d0_inv: list[np.ndarray] = []
    else:
        if exclude_r1_in_smoother and r1_vecs_p is not None:
            leaf_d0_smooth_blocks: list[np.ndarray] = []
            for b_r1, blk_r1 in enumerate(leaf_d0_blocks):
                ds0_r, ds1_r = (
                    int(dof_leaf_starts[b_r1]),
                    int(dof_leaf_ends[b_r1]),
                )
                vb_r1 = r1_vecs_p[:, ds0_r:ds1_r]
                if config.use_weight_scaling:
                    vb_r1 = vb_r1 * dof_sqrt_w_p[None, ds0_r:ds1_r]
                leaf_d0_smooth_blocks.append(
                    blk_r1 - rank1_stab_alpha * (vb_r1.T @ vb_r1)
                )
        else:
            leaf_d0_smooth_blocks = leaf_d0_blocks
        leaf_d0_inv = _batch_invert_blocks(
            leaf_d0_smooth_blocks,
            symmetrize=sym_enforce,
            use_compiled_c=config.use_compiled_c,
            n_threads=config.n_threads,
        )
    leaf_diag_scalar_inv = np.ones(n_fine_dofs_tot, dtype=dt)
    for b, blk in enumerate(leaf_d0_blocks):
        ds0, ds1 = int(dof_leaf_starts[b]), int(dof_leaf_ends[b])
        if blk.shape[0] == (ds1 - ds0):
            diag_b = np.diag(blk)
            safe_d = np.where(np.abs(diag_b) > 1e-14, diag_b, 1.0)
            leaf_diag_scalar_inv[ds0:ds1] = 1.0 / safe_d

    # Leaf-level GS lower/upper lists (if fine List-1 blocks available)
    leaf_gs_lower_list: list[tuple[tuple[int, np.ndarray], ...]] = []
    leaf_gs_upper_list: list[tuple[tuple[int, np.ndarray], ...]] = []
    if want_sgs and (not use_hat) and leaf_l1_fine is not None:
        l_lo: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_leaves)]
        l_hi: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n_leaves)]
        for (bt, bs), blk in leaf_l1_fine.items():
            if bs < bt:
                l_lo[bt].append((bs, blk))
            elif bs > bt:
                l_hi[bt].append((bs, blk))
        leaf_gs_lower_list = [tuple(row) for row in l_lo]
        leaf_gs_upper_list = [tuple(row) for row in l_hi]

    # Leaf overlapping 1-ring Schwarz OR selective List-1 strong-coupling patches
    leaf_schwarz_patches: list[np.ndarray] = []
    leaf_schwarz_invs: list[np.ndarray] = []
    leaf_schwarz_ov_scale: np.ndarray | None = None
    leaf_coupled_mask: np.ndarray | None = None
    leaf_coupled_frac: float = 0.0
    energy_leaf_coupled: bool = False

    def _assemble_leaf_patch_matrix(
        cands: list[int],
        center_b: int,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
        """Assemble dense fine patch matrix over leaf box list ``cands``."""
        idx_parts: list[np.ndarray] = []
        box_slices: list[tuple[int, int, int]] = []
        p_off = 0
        own_slice = (0, 0)
        for nb in cands:
            ds0_n, ds1_n = int(dof_leaf_starts[nb]), int(dof_leaf_ends[nb])
            n_n = ds1_n - ds0_n
            idx_parts.append(np.arange(ds0_n, ds1_n, dtype=np.int64))
            box_slices.append((nb, p_off, p_off + n_n))
            if nb == center_b:
                own_slice = (p_off, p_off + n_n)
            p_off += n_n
        p_idx = np.concatenate(idx_parts)
        a_patch = np.zeros((p_off, p_off), dtype=dt)
        for bt_n, r0_n, r1_n in box_slices:
            s0_t = int(tree.leaf_starts[bt_n])
            s1_t = int(tree.leaf_ends[bt_n])
            ds0_t = int(dof_leaf_starts[bt_n])
            ds1_t = int(dof_leaf_ends[bt_n])
            for bs_n, c0_n, c1_n in box_slices:
                blk_pair = (
                    None
                    if leaf_l1_fine is None
                    else leaf_l1_fine.get((bt_n, bs_n))
                )
                if blk_pair is not None:
                    a_patch[r0_n:r1_n, c0_n:c1_n] = blk_pair
                elif bt_n == bs_n:
                    a_patch[r0_n:r1_n, c0_n:c1_n] = leaf_d0_blocks[bt_n]
                elif a_tilde_perm is not None:
                    ds0_s = int(dof_leaf_starts[bs_n])
                    ds1_s = int(dof_leaf_ends[bs_n])
                    a_patch[r0_n:r1_n, c0_n:c1_n] = a_tilde_perm[
                        ds0_t:ds1_t, ds0_s:ds1_s
                    ]
                elif leaf_far_pair_eval is not None:
                    a_patch[r0_n:r1_n, c0_n:c1_n] = leaf_far_pair_eval(
                        bt_n, bs_n
                    )
                elif is_vec:
                    s0_s = int(tree.leaf_starts[bs_n])
                    s1_s = int(tree.leaf_ends[bs_n])
                    ds0_s = int(dof_leaf_starts[bs_n])
                    ds1_s = int(dof_leaf_ends[bs_n])
                    nt_p = s1_t - s0_t
                    ns_p = s1_s - s0_s
                    sub_t = np.zeros((nt_p, ns_p, 3, 3), dtype=np.float64)
                    if abs(gamma) > 0.0:
                        sub_t += float(complex(gamma).real) * (
                            eval_multigrid_vec_sl_kernel(
                                pts_p[s0_t:s1_t], pts_p[s0_s:s1_s], spec
                            )
                            * wts_p[None, s0_s:s1_s, None, None]
                        )
                    if abs(beta) > 0.0 and nrms_p is not None:
                        sub_t += float(complex(beta).real) * (
                            eval_multigrid_vec_dl_kernel(
                                pts_p[s0_t:s1_t],
                                pts_p[s0_s:s1_s],
                                nrms_p[s0_s:s1_s],
                                spec,
                            )
                            * wts_p[None, s0_s:s1_s, None, None]
                        )
                    sub_b = sub_t.transpose(0, 2, 1, 3).reshape(
                        3 * nt_p, 3 * ns_p
                    )
                    if config.use_weight_scaling:
                        sw_t_v = np.repeat(sqrt_w_p[s0_t:s1_t], 3)
                        isw_s_v = np.repeat(inv_sqrt_w_p[s0_s:s1_s], 3)
                        sub_b = sw_t_v[:, None] * sub_b * isw_s_v[None, :]
                    if (
                        r1_vecs_p is not None
                        and abs(rank1_stab_alpha) > 0.0
                    ):
                        vt_f = r1_vecs_p[:, ds0_t:ds1_t]
                        vs_f = r1_vecs_p[:, ds0_s:ds1_s]
                        if config.use_weight_scaling:
                            vt_f = vt_f * dof_sqrt_w_p[None, ds0_t:ds1_t]
                            vs_f = vs_f * dof_sqrt_w_p[None, ds0_s:ds1_s]
                        sub_b += rank1_stab_alpha * (vt_f.T @ vs_f)
                    a_patch[r0_n:r1_n, c0_n:c1_n] = sub_b
                else:
                    s0_s = int(tree.leaf_starts[bs_n])
                    s1_s = int(tree.leaf_ends[bs_n])
                    sub_b = np.zeros((s1_t - s0_t, s1_s - s0_s), dtype=dt)
                    if abs(gamma) > 0.0:
                        g_mat = eval_multigrid_sl_kernel(
                            pts_p[s0_t:s1_t], pts_p[s0_s:s1_s], spec
                        )
                        g_val: Any = (
                            gamma
                            if is_complex
                            else float(complex(gamma).real)
                        )
                        sub_b += g_val * (g_mat * wts_p[None, s0_s:s1_s])
                    if abs(beta) > 0.0 and nrms_p is not None:
                        d_mat = eval_multigrid_dl_kernel(
                            pts_p[s0_t:s1_t],
                            pts_p[s0_s:s1_s],
                            nrms_p[s0_s:s1_s],
                            spec,
                        )
                        b_val: Any = (
                            beta
                            if is_complex
                            else float(complex(beta).real)
                        )
                        sub_b += b_val * (d_mat * wts_p[None, s0_s:s1_s])
                    if config.use_weight_scaling:
                        sub_b = (
                            sqrt_w_p[s0_t:s1_t, None]
                            * sub_b
                            * inv_sqrt_w_p[None, s0_s:s1_s]
                        )
                    if (
                        r1_vecs_p is not None
                        and abs(rank1_stab_alpha) > 0.0
                    ):
                        vt_f = r1_vecs_p[:, s0_t:s1_t]
                        vs_f = r1_vecs_p[:, s0_s:s1_s]
                        if config.use_weight_scaling:
                            vt_f = vt_f * sqrt_w_p[None, s0_t:s1_t]
                            vs_f = vs_f * sqrt_w_p[None, s0_s:s1_s]
                        sub_b += rank1_stab_alpha * (vt_f.T @ vs_f)
                    a_patch[r0_n:r1_n, c0_n:c1_n] = sub_b
        if exclude_r1_in_smoother and r1_vecs_p is not None:
            vp_r1 = r1_vecs_p[:, p_idx]
            if config.use_weight_scaling:
                vp_r1 = vp_r1 * dof_sqrt_w_p[None, p_idx]
            a_patch = a_patch - rank1_stab_alpha * (vp_r1.T @ vp_r1)
        return p_idx, a_patch, own_slice

    leaf_pair_norms_override = (
        None if leaf_pair_norms_getter is None else leaf_pair_norms_getter()
    )
    if want_strong_l1 and (
        leaf_l1_fine is not None or leaf_pair_norms_override is not None
    ):
        lev0_t = tree.levels[0]
        # Purely algebraic FMM List-1 strong-coupling scan:
        # ||A_{BB'}|| / ||A_{BB}|| > strong_coupling_tol
        n_l1_0 = lev0_t.n_list1_pairs
        if leaf_pair_norms_override is not None:
            pair_norms = np.asarray(
                leaf_pair_norms_override, dtype=np.float64
            )
        else:
            assert leaf_l1_fine is not None
            pair_norms = np.zeros(n_l1_0, dtype=np.float64)
            has_r1_sub = (
                r1_vecs_p is not None and abs(rank1_stab_alpha) > 0.0
            )
            r1_f_t: list[np.ndarray] = []
            r1_f_s: list[np.ndarray] = []
            if has_r1_sub and r1_vecs_p is not None:
                for b_r1 in range(n_leaves):
                    ds0_r = int(dof_leaf_starts[b_r1])
                    ds1_r = int(dof_leaf_ends[b_r1])
                    vt_r = r1_vecs_p[:, ds0_r:ds1_r]
                    if config.use_weight_scaling:
                        vt_r = vt_r * dof_sqrt_w_p[None, ds0_r:ds1_r]
                        vs_r = vt_r
                    else:
                        vs_r = vt_r * (
                            dof_sqrt_w_p[None, ds0_r:ds1_r] ** 2
                        )
                    r1_f_t.append(vt_r)
                    r1_f_s.append(vs_r)

            lib_c_n = (
                _get_mg_compiled_lib()
                if (config.use_compiled_c and not is_complex)
                else None
            )
            if lib_c_n is not None and n_l1_0 > 0:
                # Chunk block-norm staging to <= 32 MiB to avoid peak RSS spikes
                norm_chunk_limit = 32 * 1024 * 1024
                kp_start = 0
                while kp_start < n_l1_0:
                    blks_flat_l: list[np.ndarray] = []
                    nr_l: list[int] = []
                    nc_l: list[int] = []
                    off_l: list[int] = []
                    cur_o = 0
                    kp_end = kp_start
                    while kp_end < n_l1_0:
                        bt_n = int(lev0_t.list1_tgt[kp_end])
                        bs_n = int(lev0_t.list1_src[kp_end])
                        blk_n = leaf_l1_fine[(bt_n, bs_n)]
                        if (
                            cur_o > 0
                            and (cur_o + int(blk_n.size)) * 8
                            > norm_chunk_limit
                        ):
                            break
                        if has_r1_sub:
                            blk_c = np.ascontiguousarray(
                                blk_n
                                - rank1_stab_alpha
                                * (r1_f_t[bt_n].T @ r1_f_s[bs_n]),
                                dtype=np.float64,
                            )
                        else:
                            blk_c = np.ascontiguousarray(
                                blk_n, dtype=np.float64
                            )
                        nr_l.append(int(blk_c.shape[0]))
                        nc_l.append(int(blk_c.shape[1]))
                        off_l.append(cur_o)
                        blks_flat_l.append(blk_c.ravel())
                        cur_o += int(blk_c.size)
                        kp_end += 1
                    n_ch = kp_end - kp_start
                    nrows_a = np.asarray(nr_l, dtype=np.int64)
                    ncols_a = np.asarray(nc_l, dtype=np.int64)
                    offs_a = np.asarray(off_l, dtype=np.int64)
                    data_flat = (
                        np.concatenate(blks_flat_l)
                        if blks_flat_l
                        else np.zeros(1, dtype=np.float64)
                    )
                    chunk_norms = np.zeros(n_ch, dtype=np.float64)
                    lib_c_n.mg_compute_block_norms_f64(
                        int(n_ch),
                        _mg_arr_i64(nrows_a),
                        _mg_arr_i64(ncols_a),
                        _mg_arr_i64(offs_a),
                        _mg_arr_f64(data_flat),
                        0 if strong_norm == "frobenius" else 1,
                        _mg_arr_f64(chunk_norms),
                        int(config.n_threads),
                    )
                    pair_norms[kp_start:kp_end] = chunk_norms
                    kp_start = kp_end
            else:
                for kp_n in range(n_l1_0):
                    bt_n = int(lev0_t.list1_tgt[kp_n])
                    bs_n = int(lev0_t.list1_src[kp_n])
                    blk_n = leaf_l1_fine[(bt_n, bs_n)]
                    if has_r1_sub:
                        blk_n = blk_n - rank1_stab_alpha * (
                            r1_f_t[bt_n].T @ r1_f_s[bs_n]
                        )
                    pair_norms[kp_n] = _compute_block_norm(
                        blk_n, strong_norm
                    )

        diag_norms_f = np.zeros(n_leaves, dtype=np.float64)
        for kp_n in range(n_l1_0):
            bt_n = int(lev0_t.list1_tgt[kp_n])
            bs_n = int(lev0_t.list1_src[kp_n])
            if bt_n == bs_n:
                diag_norms_f[bt_n] = pair_norms[kp_n]

        strong_neigh_f: list[list[tuple[float, int]]] = [
            [] for _ in range(n_leaves)
        ]
        pair_nrm_map_f: dict[tuple[int, int], float] = {
            (int(lev0_t.list1_tgt[k]), int(lev0_t.list1_src[k])): float(
                pair_norms[k]
            )
            for k in range(n_l1_0)
        }
        for kp_n in range(n_l1_0):
            bt_n = int(lev0_t.list1_tgt[kp_n])
            bs_n = int(lev0_t.list1_src[kp_n])
            if bt_n == bs_n:
                continue
            r_fwd = pair_norms[kp_n] / max(diag_norms_f[bt_n], 1e-30)
            r_rev = pair_nrm_map_f.get((bs_n, bt_n), 0.0) / max(
                diag_norms_f[bs_n], 1e-30
            )
            ratio = max(r_fwd, r_rev)
            if ratio > strong_tol:
                strong_neigh_f[bt_n].append((ratio, bs_n))

        mask_f = np.zeros(n_leaves, dtype=bool)
        ov_counts_f = np.zeros(n_fine_dofs_tot, dtype=np.float64)
        cap_f = int(config.leaf_schwarz_max_dofs) * n_comp
        chosen_per_b: list[list[int] | None] = [None] * n_leaves
        for b in range(n_leaves):
            ds0, ds1 = int(dof_leaf_starts[b]), int(dof_leaf_ends[b])
            sn = strong_neigh_f[b]
            if not sn:
                continue
            mask_f[b] = True
            sn.sort(key=lambda item: (-item[0], item[1]))
            chosen = [b]
            cur_sz = ds1 - ds0
            for _, nb in sn:
                nsz = int(dof_leaf_ends[nb] - dof_leaf_starts[nb])
                if cur_sz + nsz <= cap_f or len(chosen) == 1:
                    chosen.append(nb)
                    cur_sz += nsz
            chosen_per_b[b] = chosen

        # Batch-evaluate missing off-List-1 3D vector leaf pairs in C99 only
        # when fine L1 dict is materialized and total missing buffer <= 32 MiB
        if (
            leaf_l1_fine is not None
            and is_vec
            and config.use_compiled_c
            and not is_complex
            and a_tilde_perm is None
            and leaf_far_pair_eval is None
            and nrms_p is not None
        ):
            missing_pairs_set: set[tuple[int, int]] = set()
            for chosen in chosen_per_b:
                if chosen is None:
                    continue
                for bt_n in chosen:
                    for bs_n in chosen:
                        if bt_n != bs_n and (bt_n, bs_n) not in leaf_l1_fine:
                            missing_pairs_set.add((bt_n, bs_n))
            lib_c_vp = _get_mg_compiled_lib() if missing_pairs_set else None
            if lib_c_vp is not None and missing_pairs_set:
                mp_list = sorted(missing_pairs_set)
                n_mp = len(mp_list)
                mp_t = np.array([p[0] for p in mp_list], dtype=np.int64)
                mp_s = np.array([p[1] for p in mp_list], dtype=np.int64)
                lf_ns3 = 3 * (tree.leaf_ends - tree.leaf_starts)
                mp_sz = lf_ns3[mp_t] * lf_ns3[mp_s]
                if int(np.sum(mp_sz)) * 8 <= 32 * 1024 * 1024:
                    mp_offs = np.zeros(n_mp, dtype=np.int64)
                    if n_mp > 1:
                        np.cumsum(mp_sz[:-1], out=mp_offs[1:])
                    mp_flat = np.empty(
                        max(1, int(np.sum(mp_sz))), dtype=np.float64
                    )
                    pts_p_c = np.ascontiguousarray(pts_p, dtype=np.float64)
                    nrms_p_c = np.ascontiguousarray(nrms_p, dtype=np.float64)
                    wts_p_c = np.ascontiguousarray(wts_p, dtype=np.float64)
                    sw_p_c = np.ascontiguousarray(sqrt_w_p, dtype=np.float64)
                    isw_p_c = np.ascontiguousarray(
                        inv_sqrt_w_p, dtype=np.float64
                    )
                    r1_p_c = (
                        np.ascontiguousarray(r1_vecs_p, dtype=np.float64)
                        if (
                            r1_vecs_p is not None
                            and abs(rank1_stab_alpha) > 0.0
                        )
                        else None
                    )
                    vec_fam = 0 if spec.family == "stokes" else 1
                    mu_v = (
                        float(spec.viscosity)
                        if spec.family == "stokes"
                        else float(spec.shear_modulus)
                    )
                    lib_c_vp.mg_eval_vec_leaf_pairs_f64(
                        int(vec_fam),
                        float(mu_v),
                        float(spec.poisson_ratio),
                        float(complex(beta).real),
                        float(complex(gamma).real),
                        1 if config.use_weight_scaling else 0,
                        int(r1_n_comp) if r1_p_c is not None else 0,
                        float(rank1_stab_alpha),
                        int(n_mp),
                        _mg_arr_i64(mp_t),
                        _mg_arr_i64(mp_s),
                        _mg_arr_i64(tree.leaf_starts),
                        _mg_arr_i64(tree.leaf_ends),
                        _mg_arr_f64(pts_p_c),
                        _mg_arr_f64(nrms_p_c),
                        _mg_arr_f64(wts_p_c),
                        _mg_arr_f64(sw_p_c),
                        _mg_arr_f64(isw_p_c),
                        _mg_arr_f64(r1_p_c),
                        int(n_fine_dofs_tot),
                        _mg_arr_i64(mp_offs),
                        _mg_arr_f64(mp_flat),
                        int(config.n_threads),
                    )
                    for idx_mp, (bt_n, bs_n) in enumerate(mp_list):
                        o0 = int(mp_offs[idx_mp])
                        nt3 = int(lf_ns3[bt_n])
                        ns3 = int(lf_ns3[bs_n])
                        leaf_l1_fine[(bt_n, bs_n)] = mp_flat[
                            o0 : o0 + nt3 * ns3
                        ].reshape(nt3, ns3)

        # Chunked RAS inversion (<= 32 MiB dense patch matrices in flight)
        ras_chunk_limit = 32 * 1024 * 1024
        ras_b_ids: list[int] = []
        ras_mats: list[np.ndarray] = []
        ras_owns: list[tuple[int, int]] = []
        ras_bytes = 0

        def _flush_leaf_ras_chunk() -> None:
            nonlocal ras_bytes
            if not ras_mats:
                return
            ras_sols = _batch_ras_own_rows(
                ras_mats,
                ras_owns,
                use_compiled_c=config.use_compiled_c,
                n_threads=config.n_threads,
            )
            for b_id, sol_r in zip(ras_b_ids, ras_sols, strict=True):
                leaf_schwarz_invs[b_id] = sol_r
            ras_b_ids.clear()
            ras_mats.clear()
            ras_owns.clear()
            ras_bytes = 0

        for b in range(n_leaves):
            ds0, ds1 = int(dof_leaf_starts[b]), int(dof_leaf_ends[b])
            chosen = chosen_per_b[b]
            if chosen is None:
                # Smooth box: ZERO patch assembly, reuse single-box A_{BB}^{-1}!
                leaf_schwarz_patches.append(np.empty(0, dtype=np.int64))
                leaf_schwarz_invs.append(np.empty((0, 0), dtype=dt))
                if schwarz_mode == "as":
                    ov_counts_f[ds0:ds1] += 1.0
                continue
            p_idx, a_patch, own_slice = _assemble_leaf_patch_matrix(
                chosen, b
            )
            leaf_schwarz_patches.append(p_idx)
            if schwarz_mode == "as":
                inv_p = (
                    _safe_invert_spd_block(a_patch)
                    if not is_complex
                    else _safe_invert_small_block(a_patch, symmetrize=False)
                )
                leaf_schwarz_invs.append(inv_p)
                ov_counts_f[p_idx] += 1.0
            else:
                leaf_schwarz_invs.append(np.empty((0, 0), dtype=dt))
                ras_b_ids.append(b)
                ras_mats.append(a_patch)
                ras_owns.append(own_slice)
                ras_bytes += int(a_patch.nbytes)
                if ras_bytes >= ras_chunk_limit:
                    _flush_leaf_ras_chunk()
        _flush_leaf_ras_chunk()
        if schwarz_mode == "as":
            leaf_schwarz_ov_scale = 1.0 / np.sqrt(np.maximum(ov_counts_f, 1.0))
        leaf_coupled_mask = mask_f
        leaf_coupled_frac = float(np.mean(mask_f)) if n_leaves > 0 else 0.0

    elif want_schwarz and leaf_l1_fine is not None:
        lev0_t = tree.levels[0]
        neigh_0: list[list[int]] = [[] for _ in range(n_leaves)]
        for ti, si in zip(lev0_t.list1_tgt, lev0_t.list1_src, strict=True):
            neigh_0[int(ti)].append(int(si))
        # Precompute leaf bounding boxes for O(1) closest-neighbor prioritization
        leaf_lo = np.empty((n_leaves, dim), dtype=np.float64)
        leaf_hi = np.empty((n_leaves, dim), dtype=np.float64)
        for b in range(n_leaves):
            s0, s1 = int(tree.leaf_starts[b]), int(tree.leaf_ends[b])
            leaf_lo[b] = np.min(pts_p[s0:s1], axis=0)
            leaf_hi[b] = np.max(pts_p[s0:s1], axis=0)

        ov_counts_f = np.zeros(n_fine_dofs_tot, dtype=np.float64)
        cap_f = int(config.leaf_schwarz_max_dofs) * n_comp
        for b in range(n_leaves):
            cands = sorted(set(neigh_0[b]))
            if b not in cands:
                cands.insert(0, b)
            else:
                cands.remove(b)
                cands.insert(0, b)
            tot_n = sum(
                int(dof_leaf_ends[nb] - dof_leaf_starts[nb])
                for nb in cands
            )
            if tot_n > cap_f and len(cands) > 1:
                # Sort non-self neighbors by bounding-box minimum distance
                def _box_gap(nb: int, _b: int = b) -> float:
                    d_gap = np.maximum(
                        0.0,
                        np.maximum(
                            leaf_lo[_b] - leaf_hi[nb],
                            leaf_lo[nb] - leaf_hi[_b],
                        ),
                    )
                    return float(np.dot(d_gap, d_gap))

                rest = sorted(cands[1:], key=_box_gap)
                chosen = [b]
                cur_sz = int(dof_leaf_ends[b] - dof_leaf_starts[b])
                for nb in rest:
                    nsz = int(dof_leaf_ends[nb] - dof_leaf_starts[nb])
                    if cur_sz + nsz <= cap_f or len(chosen) == 1:
                        chosen.append(nb)
                        cur_sz += nsz
                cands = chosen

            p_idx, a_patch, own_slice = _assemble_leaf_patch_matrix(cands, b)
            leaf_schwarz_patches.append(p_idx)
            if schwarz_mode == "as":
                inv_p = (
                    _safe_invert_spd_block(a_patch)
                    if not is_complex
                    else _safe_invert_small_block(a_patch, symmetrize=False)
                )
                leaf_schwarz_invs.append(inv_p)
                ov_counts_f[p_idx] += 1.0
            else:
                leaf_schwarz_invs.append(
                    _safe_ras_own_rows(a_patch, own_slice[0], own_slice[1])
                )
        if schwarz_mode == "as":
            leaf_schwarz_ov_scale = 1.0 / np.sqrt(np.maximum(ov_counts_f, 1.0))
        leaf_coupled_frac = 1.0 if n_leaves > 0 else 0.0
    elif (
        use_energy_ortho
        and not is_complex
        and config.smoother == "block_jacobi"
        and n_leaves > 1
    ):
        # Energy-whitened close-gap scan on level-0 List-1 blocks (since
        # Q_B^T S_{BB} Q_B = I, ||A_{0, bt bs}||_2 <= gamma_{bt, bs} < 0.65
        # on smooth/well-separated surfaces and jumps to 0.78..1.0 across
        # thin gaps <= 1e-2). Only boxes exceeding 0.68 get coupled SPD
        # leaf AS patches; smooth surfaces incur zero extra memory or work.
        lev0_t_eo = tree.levels[0]
        rk0_eo = ranks_list[0]
        eo_gap_tol = 0.68
        eo_strong: list[list[tuple[float, int]]] = [
            [] for _ in range(n_leaves)
        ]
        for kp_e in range(lev0_t_eo.n_list1_pairs):
            bt_e = int(lev0_t_eo.list1_tgt[kp_e])
            bs_e = int(lev0_t_eo.list1_src[kp_e])
            if bt_e >= bs_e:
                continue
            rt_e = int(rk0_eo[bt_e])
            rs_e = int(rk0_eo[bs_e])
            if rt_e <= 0 or rs_e <= 0:
                continue
            blk_e = list1_blocks_0[kp_e, :rt_e, :rs_e]
            g_e = float(np.linalg.norm(blk_e, ord=2))
            if g_e > eo_gap_tol:
                eo_strong[bt_e].append((g_e, bs_e))
                eo_strong[bs_e].append((g_e, bt_e))
        if any(eo_strong):
            energy_leaf_coupled = True
            schwarz_mode = "as"
            mask_eo = np.zeros(n_leaves, dtype=bool)
            ov_counts_eo = np.zeros(n_fine_dofs_tot, dtype=np.float64)
            cap_eo = int(config.leaf_schwarz_max_dofs) * n_comp
            for b in range(n_leaves):
                ds0, ds1 = int(dof_leaf_starts[b]), int(dof_leaf_ends[b])
                sn = eo_strong[b]
                if not sn:
                    leaf_schwarz_patches.append(np.empty(0, dtype=np.int64))
                    leaf_schwarz_invs.append(np.empty((0, 0), dtype=dt))
                    ov_counts_eo[ds0:ds1] += 1.0
                    continue
                mask_eo[b] = True
                sn.sort(key=lambda item: (-item[0], item[1]))
                chosen = [b]
                cur_sz = ds1 - ds0
                for _, nb in sn:
                    nsz = int(dof_leaf_ends[nb] - dof_leaf_starts[nb])
                    if cur_sz + nsz <= cap_eo or len(chosen) == 1:
                        chosen.append(nb)
                        cur_sz += nsz
                p_idx, a_patch, _ = _assemble_leaf_patch_matrix(chosen, b)
                if sym_enforce:
                    a_patch = 0.5 * (a_patch + a_patch.T)
                inv_p = _safe_invert_spd_block(a_patch)
                leaf_schwarz_patches.append(p_idx)
                leaf_schwarz_invs.append(inv_p)
                ov_counts_eo[p_idx] += 1.0
            leaf_schwarz_ov_scale = 1.0 / np.sqrt(
                np.maximum(ov_counts_eo, 1.0)
            )
            leaf_coupled_mask = mask_eo
            leaf_coupled_frac = float(np.mean(mask_eo))

    # Coarse-level smoothers (+ TrilinearHatLevel & energy parent detail)
    ortho_levels: list[OrthonormalBoxLevel] = []
    hat_levels_out: list[TrilinearHatLevel] = []
    st.energy_leaf_coupled = energy_leaf_coupled
    st.exclude_r1_in_smoother = exclude_r1_in_smoother
    st.hat_levels_out = hat_levels_out
    st.leaf_coupled_frac = leaf_coupled_frac
    st.leaf_coupled_mask = leaf_coupled_mask
    st.leaf_d0_inv = leaf_d0_inv
    st.leaf_diag_scalar_inv = leaf_diag_scalar_inv
    st.leaf_gs_lower_list = leaf_gs_lower_list
    st.leaf_gs_upper_list = leaf_gs_upper_list
    st.leaf_schwarz_invs = leaf_schwarz_invs
    st.leaf_schwarz_ov_scale = leaf_schwarz_ov_scale
    st.leaf_schwarz_patches = leaf_schwarz_patches
    st.ortho_levels = ortho_levels
    st.schwarz_mode = schwarz_mode
    st.strong_norm = strong_norm
    st.strong_tol = strong_tol
    st.want_schwarz = want_schwarz
    st.want_sgs = want_sgs
    st.want_strong_l1 = want_strong_l1
