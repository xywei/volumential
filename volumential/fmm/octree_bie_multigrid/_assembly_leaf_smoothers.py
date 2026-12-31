# SPDX-License-Identifier: MIT
"""Stage 4A of octree multigrid assembly: leaf-level local smoothers."""

from __future__ import annotations

from collections.abc import Callable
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
    StrongCouplingNorm,
    _mg_arr_f64,
    _mg_arr_i64,
)


def _compute_list1_pair_norms_chunked(
    n_pairs: int,
    get_block: Callable[[int], np.ndarray],
    strong_norm: StrongCouplingNorm,
    dt: np.dtype[Any],
    *,
    use_compiled_c: bool,
    n_threads: int,
    chunk_bytes_limit: int = 32 * 1024 * 1024,
) -> np.ndarray:
    """Compute real or complex List-1 block norms via chunked Loopty LIR or NumPy."""
    norms = np.zeros(n_pairs, dtype=np.float64)
    if n_pairs <= 0:
        return norms
    lib_c = _get_mg_compiled_lib() if use_compiled_c else None
    if lib_c is None:
        for kp in range(n_pairs):
            norms[kp] = _compute_block_norm(get_block(kp), strong_norm)
        return norms
    elem_bytes = int(np.dtype(dt).itemsize)
    norm_mode = 0 if strong_norm == "frobenius" else 1
    k0 = 0
    while k0 < n_pairs:
        parts: list[np.ndarray] = []
        nr_l, nc_l, off_l = [], [], []
        cur_o, k1 = 0, k0
        while k1 < n_pairs:
            blk = np.ascontiguousarray(get_block(k1), dtype=dt)
            if cur_o > 0 and (cur_o
                + int(blk.size)) * elem_bytes > chunk_bytes_limit:
                break
            nr_l.append(int(blk.shape[0]))
            nc_l.append(int(blk.shape[1]))
            off_l.append(cur_o)
            parts.append(blk.ravel())
            cur_o += int(blk.size)
            k1 += 1
        n_ch = k1 - k0
        ch_norms = np.zeros(n_ch, dtype=np.float64)
        lib_c.mg_compute_block_norms_f64(
            n_ch,
            np.asarray(nr_l, dtype=np.int64),
            np.asarray(nc_l, dtype=np.int64),
            np.asarray(off_l, dtype=np.int64),
            np.concatenate(parts) if parts else np.zeros(1, dtype=dt),
            norm_mode,
            ch_norms,
            int(n_threads),
        )
        norms[k0:k1] = ch_norms
        k0 = k1
    return norms


def _strong_coupling_neighbors(
    n_boxes: int,
    tgt: np.ndarray,
    src: np.ndarray,
    pair_norms: np.ndarray,
    strong_tol: float,
) -> list[list[tuple[float, int]]]:
    """Build per-box strong-coupling neighbor lists ``[(ratio, src_box), ...]``."""
    diag_nrms = np.zeros(n_boxes, dtype=np.float64)
    nrm_map: dict[tuple[int, int], float] = {}
    for k in range(int(tgt.size)):
        bt, bs = int(tgt[k]), int(src[k])
        if bt == bs:
            diag_nrms[bt] = float(pair_norms[k])
        else:
            nrm_map[(bt, bs)] = float(pair_norms[k])
    strong: list[list[tuple[float, int]]] = [[] for _ in range(n_boxes)]
    for (bt, bs), n_off in nrm_map.items():
        ratio = max(
            n_off / max(diag_nrms[bt], 1e-30),
            nrm_map.get((bs, bt), 0.0) / max(diag_nrms[bs], 1e-30),
        )
        if ratio > strong_tol:
            strong[bt].append((ratio, bs))
    return strong


def _cap_patch_neighbors(
    center: int, ordered_nbrs: list[int], box_sizes: np.ndarray, cap: int
) -> list[int]:
    """Greedily pick *center* plus ordered neighbors up to DOF budget *cap*."""
    chosen = [center]
    cur_sz = int(box_sizes[center])
    for nb in ordered_nbrs:
        nsz = int(box_sizes[nb])
        if cur_sz + nsz <= cap or len(chosen) == 1:
            chosen.append(nb)
            cur_sz += nsz
    return chosen


def _invert_as_patch(mat: np.ndarray, is_complex: bool) -> np.ndarray:
    """Invert an additive-Schwarz patch block (SPD for real, LU/pinv for complex)."""
    return (
        _safe_invert_small_block(mat, symmetrize=False)
        if is_complex
        else _safe_invert_spd_block(mat)
    )


class _ChunkedRasInverter:
    """Batch RAS patch inversions under a fixed memory ceiling."""

    def __init__(
        self,
        out_invs: list[np.ndarray],
        *,
        use_compiled_c: bool,
        n_threads: int,
        chunk_limit: int = 32 * 1024 * 1024,
    ) -> None:
        """Initialize chunked RAS inverter targeting *out_invs*."""
        self._out = out_invs
        self._use_c, self._n_threads, self._limit = (
            use_compiled_c, n_threads, chunk_limit
        )
        self._b_ids: list[int] = []
        self._mats: list[np.ndarray] = []
        self._owns: list[tuple[int, int]] = []
        self._bytes = 0

    def push(self, b_id: int, mat: np.ndarray, own_slice: tuple[int, int]) -> None:
        """Queue one RAS patch matrix and flush if byte budget is reached."""
        self._b_ids.append(b_id)
        self._mats.append(mat)
        self._owns.append(own_slice)
        self._bytes += int(mat.nbytes)
        if self._bytes >= self._limit:
            self.flush()

    def flush(self) -> None:
        """Invert all queued RAS patches and store into *out_invs*."""
        if not self._mats:
            return
        sols = _batch_ras_own_rows(
            self._mats, self._owns, use_compiled_c=self._use_c,
            n_threads=self._n_threads
        )
        for b_id, sol_r in zip(self._b_ids, sols, strict=True):
            self._out[b_id] = sol_r
        self._b_ids.clear()
        self._mats.clear()
        self._owns.clear()
        self._bytes = 0


def _eval_smooth_leaf_pair(
    st: _AssemblyState, bt_n: int, bs_n: int
) -> np.ndarray:
    """Evaluate smooth off-List-1 scalar or vector leaf pair block."""
    cfg, tree, nc = st.config, st.tree, st.n_comp
    s0_t, s1_t = int(tree.leaf_starts[bt_n]), int(tree.leaf_ends[bt_n])
    s0_s, s1_s = int(tree.leaf_starts[bs_n]), int(tree.leaf_ends[bs_n])
    ds0_t, ds1_t = int(st.dof_leaf_starts[bt_n]), int(st.dof_leaf_ends[bt_n])
    ds0_s, ds1_s = int(st.dof_leaf_starts[bs_n]), int(st.dof_leaf_ends[bs_n])
    if st.is_vec:
        sub_t = np.zeros((s1_t - s0_t, s1_s - s0_s, nc, nc), dtype=np.float64)
        if abs(st.gamma) > 0.0:
            sub_t += float(complex(st.gamma).real) * (
                eval_multigrid_vec_sl_kernel(st.pts_p[s0_t:s1_t],
                st.pts_p[s0_s:s1_s], st.spec)
                * st.wts_p[None, s0_s:s1_s, None, None]
            )
        if abs(st.beta) > 0.0 and st.nrms_p is not None:
            sub_t += float(complex(st.beta).real) * (
                eval_multigrid_vec_dl_kernel(
                    st.pts_p[s0_t:s1_t], st.pts_p[s0_s:s1_s], st.nrms_p[s0_s:s1_s],
                    st.spec
                )
                * st.wts_p[None, s0_s:s1_s, None, None]
            )
        sub_b = sub_t.transpose(0, 2, 1, 3).reshape(nc * (s1_t - s0_t),
            nc * (s1_s - s0_s))
    else:
        sub_b = np.zeros((s1_t - s0_t, s1_s - s0_s), dtype=st.dt)
        if abs(st.gamma) > 0.0:
            gv: Any = st.gamma if st.is_complex else float(complex(st.gamma).real)
            sub_b += gv * (
                eval_multigrid_sl_kernel(st.pts_p[s0_t:s1_t], st.pts_p[s0_s:s1_s],
                st.spec)
                * st.wts_p[None, s0_s:s1_s]
            )
        if abs(st.beta) > 0.0 and st.nrms_p is not None:
            bv: Any = st.beta if st.is_complex else float(complex(st.beta).real)
            sub_b += bv * (
                eval_multigrid_dl_kernel(
                    st.pts_p[s0_t:s1_t], st.pts_p[s0_s:s1_s], st.nrms_p[s0_s:s1_s],
                    st.spec
                )
                * st.wts_p[None, s0_s:s1_s]
            )
    if cfg.use_weight_scaling:
        sw_t = np.repeat(st.sqrt_w_p[s0_t:s1_t],
            nc) if st.is_vec else st.sqrt_w_p[s0_t:s1_t]
        isw_s = (
            np.repeat(st.inv_sqrt_w_p[s0_s:s1_s], nc)
            if st.is_vec
            else st.inv_sqrt_w_p[s0_s:s1_s]
        )
        sub_b = sw_t[:, None] * sub_b * isw_s[None, :]
    if st.r1_vecs_p is not None and abs(st.rank1_stab_alpha) > 0.0:
        vt_f, vs_f = st.r1_vecs_p[:, ds0_t:ds1_t], st.r1_vecs_p[:, ds0_s:ds1_s]
        if cfg.use_weight_scaling:
            vt_f = vt_f * st.dof_sqrt_w_p[None, ds0_t:ds1_t]
            vs_f = vs_f * st.dof_sqrt_w_p[None, ds0_s:ds1_s]
        sub_b = sub_b + st.rank1_stab_alpha * (vt_f.T @ vs_f)
    return sub_b


def _prefill_missing_vec_patch_pairs(
    st: _AssemblyState, chosen_per_b: list[list[int] | None]
) -> None:
    """Batch-evaluate missing off-List-1 vector pairs into ``st.leaf_l1_fine``."""
    cfg, tree, nc = st.config, st.tree, st.n_comp
    if not (
        st.leaf_l1_fine is not None
        and st.is_vec
        and cfg.use_compiled_c
        and not st.is_complex
        and st.a_tilde_perm is None
        and st.leaf_far_pair_eval is None
        and st.nrms_p is not None
    ):
        return
    missing = {
        (bt_n, bs_n)
        for ch in chosen_per_b
        if ch is not None
        for bt_n in ch
        for bs_n in ch
        if bt_n != bs_n and (bt_n, bs_n) not in st.leaf_l1_fine
    }
    lib_vp = _get_mg_compiled_lib() if missing else None
    if lib_vp is None or not missing:
        return
    mp_list = sorted(missing)
    n_mp = len(mp_list)
    mp_t = np.array([p[0] for p in mp_list], dtype=np.int64)
    mp_s = np.array([p[1] for p in mp_list], dtype=np.int64)
    lf_nsd = nc * (tree.leaf_ends - tree.leaf_starts)
    mp_sz = lf_nsd[mp_t] * lf_nsd[mp_s]
    if int(np.sum(mp_sz)) * 8 > 32 * 1024 * 1024:
        return
    mp_offs = np.zeros(n_mp, dtype=np.int64)
    if n_mp > 1:
        np.cumsum(mp_sz[:-1], out=mp_offs[1:])
    mp_flat = np.empty(max(1, int(np.sum(mp_sz))), dtype=np.float64)
    r1_c = (
        np.ascontiguousarray(st.r1_vecs_p, dtype=np.float64)
        if (st.r1_vecs_p is not None and abs(st.rank1_stab_alpha) > 0.0)
        else None
    )
    mu_v = float(st.spec.viscosity if st.spec.family == "stokes"
        else st.spec.shear_modulus)
    lib_vp.mg_eval_vec_leaf_pairs_f64(
        0 if st.spec.family == "stokes" else 1, mu_v, float(st.spec.poisson_ratio),
        float(complex(st.beta).real), float(complex(st.gamma).real),
        1 if cfg.use_weight_scaling else 0,
        int(st.r1_n_comp) if r1_c is not None else 0, float(st.rank1_stab_alpha),
        n_mp, mp_t, mp_s,
        _mg_arr_i64(tree.leaf_starts), _mg_arr_i64(tree.leaf_ends),
        _mg_arr_f64(st.pts_p), _mg_arr_f64(st.nrms_p), _mg_arr_f64(st.wts_p),
        _mg_arr_f64(st.sqrt_w_p), _mg_arr_f64(st.inv_sqrt_w_p), _mg_arr_f64(r1_c),
        st.n_fine_dofs_tot, mp_offs, mp_flat, int(cfg.n_threads), dim=st.dim,
    )
    for idx_mp, (bt_n, bs_n) in enumerate(mp_list):
        o0 = int(mp_offs[idx_mp])
        nt_d, ns_d = int(lf_nsd[bt_n]), int(lf_nsd[bs_n])
        st.leaf_l1_fine[(bt_n, bs_n)] = mp_flat[o0 : o0 + nt_d * ns_d].reshape(nt_d,
            ns_d)


def run_stage4a_leaf_smoothers(st: _AssemblyState) -> None:
    """Run Stage 4A: leaf Jacobi, RAS Schwarz, strong-coupling, and SGS."""
    cfg, tree, dt, nc = st.config, st.tree, st.dt, st.n_comp
    schwarz_mode = cfg.resolved_schwarz_variant
    want_schwarz = (not st.use_hat) and cfg.smoother == "overlapping_schwarz"
    want_strong_l1 = (not st.use_hat) and cfg.smoother == "list1_strong_coupling"
    want_sgs = cfg.smoother == "sym_gauss_seidel"
    strong_tol, strong_norm = float(
        cfg.strong_coupling_tol), cfg.strong_coupling_norm
    dof_sizes = st.dof_leaf_ends - st.dof_leaf_starts

    exclude_r1 = (
        abs(st.alpha) > 0.0
        and abs(st.rank1_stab_alpha) > 0.0
        and st.r1_vecs_p is not None
        and not st.use_energy_ortho
    )
    if st.use_hat and cfg.smoother in ("damped_jacobi", "sym_gauss_seidel"):
        leaf_d0_inv: list[np.ndarray] = []
    else:
        if exclude_r1 and st.r1_vecs_p is not None:
            d0_smooth = []
            for b, blk in enumerate(st.leaf_d0_blocks):
                ds0, ds1 = int(st.dof_leaf_starts[b]), int(st.dof_leaf_ends[b])
                vb = st.r1_vecs_p[:, ds0:ds1]
                if cfg.use_weight_scaling:
                    vb = vb * st.dof_sqrt_w_p[None, ds0:ds1]
                d0_smooth.append(blk - st.rank1_stab_alpha * (vb.T @ vb))
        else:
            d0_smooth = st.leaf_d0_blocks
        leaf_d0_inv = _batch_invert_blocks(
            d0_smooth, symmetrize=st.sym_enforce,
            use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
        )

    leaf_diag_scalar_inv = np.ones(st.n_fine_dofs_tot, dtype=dt)
    for b, blk in enumerate(st.leaf_d0_blocks):
        ds0, ds1 = int(st.dof_leaf_starts[b]), int(st.dof_leaf_ends[b])
        if blk.shape[0] == (ds1 - ds0):
            dg = np.diag(blk)
            leaf_diag_scalar_inv[ds0:ds1] = 1.0 / np.where(np.abs(dg) > 1e-14, dg,
                1.0)

    leaf_gs_lower: list[tuple[tuple[int, np.ndarray], ...]] = []
    leaf_gs_upper: list[tuple[tuple[int, np.ndarray], ...]] = []
    if want_sgs and (not st.use_hat) and st.leaf_l1_fine is not None:
        l_lo: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(st.n_leaves)]
        l_hi: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(st.n_leaves)]
        for (bt, bs), blk in st.leaf_l1_fine.items():
            if bs != bt:
                (l_lo if bs < bt else l_hi)[bt].append((bs, blk))
        leaf_gs_lower, leaf_gs_upper = [tuple(r) for r in l_lo], [
            tuple(r) for r in l_hi]

    leaf_sw_patches: list[np.ndarray] = []
    leaf_sw_invs: list[np.ndarray] = []
    leaf_sw_ov: np.ndarray | None = None
    leaf_coupled_mask: np.ndarray | None = None
    leaf_coupled_frac, energy_leaf_coupled = 0.0, False

    def _assemble_leaf_patch(
        cands: list[int], center_b: int
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
        idx_parts, box_slices = [], []
        p_off, own_sl = 0, (0, 0)
        for nb in cands:
            ds0, ds1 = int(st.dof_leaf_starts[nb]), int(st.dof_leaf_ends[nb])
            idx_parts.append(np.arange(ds0, ds1, dtype=np.int64))
            box_slices.append((nb, p_off, p_off + (ds1 - ds0)))
            if nb == center_b:
                own_sl = (p_off, p_off + (ds1 - ds0))
            p_off += ds1 - ds0
        p_idx = np.concatenate(idx_parts)
        a_patch = np.zeros((p_off, p_off), dtype=dt)
        for bt_n, r0_n, r1_n in box_slices:
            ds0_t, ds1_t = int(st.dof_leaf_starts[bt_n]), int(st.dof_leaf_ends[bt_n])
            for bs_n, c0_n, c1_n in box_slices:
                blk_pair = None if st.leaf_l1_fine is None else st.leaf_l1_fine.get(
                    (bt_n, bs_n))
                if blk_pair is not None:
                    a_patch[r0_n:r1_n, c0_n:c1_n] = blk_pair
                elif bt_n == bs_n:
                    a_patch[r0_n:r1_n, c0_n:c1_n] = st.leaf_d0_blocks[bt_n]
                elif st.a_tilde_perm is not None:
                    ds0_s, ds1_s = int(st.dof_leaf_starts[bs_n]), int(
                        st.dof_leaf_ends[bs_n])
                    a_patch[r0_n:r1_n, c0_n:c1_n] = st.a_tilde_perm[ds0_t:ds1_t,
                        ds0_s:ds1_s]
                elif st.leaf_far_pair_eval is not None:
                    a_patch[r0_n:r1_n, c0_n:c1_n] = st.leaf_far_pair_eval(bt_n, bs_n)
                else:
                    a_patch[r0_n:r1_n, c0_n:c1_n] = _eval_smooth_leaf_pair(st, bt_n,
                        bs_n)
        if exclude_r1 and st.r1_vecs_p is not None:
            vp = st.r1_vecs_p[:, p_idx]
            if cfg.use_weight_scaling:
                vp = vp * st.dof_sqrt_w_p[None, p_idx]
            a_patch = a_patch - st.rank1_stab_alpha * (vp.T @ vp)
        return p_idx, a_patch, own_sl

    cap_f = int(cfg.leaf_schwarz_max_dofs) * nc
    norms_ov = (
        None if st.leaf_pair_norms_getter is None else st.leaf_pair_norms_getter()
    )
    if want_strong_l1 and (st.leaf_l1_fine is not None or norms_ov is not None):
        lev0_t = tree.levels[0]
        if norms_ov is not None:
            pair_norms = np.asarray(norms_ov, dtype=np.float64)
        else:
            assert st.leaf_l1_fine is not None
            has_r1_sub = st.r1_vecs_p is not None and abs(st.rank1_stab_alpha) > 0.0
            r1_t, r1_s = [], []
            if has_r1_sub and st.r1_vecs_p is not None:
                for b_r in range(st.n_leaves):
                    ds0, ds1 = int(st.dof_leaf_starts[b_r]), int(
                        st.dof_leaf_ends[b_r])
                    vt = st.r1_vecs_p[:, ds0:ds1]
                    if cfg.use_weight_scaling:
                        vt = vt * st.dof_sqrt_w_p[None, ds0:ds1]
                        vs = vt
                    else:
                        vs = vt * (st.dof_sqrt_w_p[None, ds0:ds1] ** 2)
                    r1_t.append(vt)
                    r1_s.append(vs)

            def _get_l1_blk(kp: int) -> np.ndarray:
                assert st.leaf_l1_fine is not None
                bt_n, bs_n = int(lev0_t.list1_tgt[kp]), int(lev0_t.list1_src[kp])
                blk_n = st.leaf_l1_fine[(bt_n, bs_n)]
                return (
                    blk_n - st.rank1_stab_alpha * (r1_t[bt_n].T @ r1_s[bs_n])
                    if has_r1_sub
                    else blk_n
                )

            pair_norms = _compute_list1_pair_norms_chunked(
                lev0_t.n_list1_pairs, _get_l1_blk, strong_norm, dt,
                use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
            )

        strong_f = _strong_coupling_neighbors(
            st.n_leaves, lev0_t.list1_tgt, lev0_t.list1_src, pair_norms, strong_tol
        )
        mask_f = np.zeros(st.n_leaves, dtype=bool)
        ov_f = np.zeros(st.n_fine_dofs_tot, dtype=np.float64)
        chosen_per_b: list[list[int] | None] = [None] * st.n_leaves
        for b in range(st.n_leaves):
            if strong_f[b]:
                mask_f[b] = True
                strong_f[b].sort(key=lambda item: (-item[0], item[1]))
                chosen_per_b[b] = _cap_patch_neighbors(
                    b, [nb for _, nb in strong_f[b]], dof_sizes, cap_f
                )
        _prefill_missing_vec_patch_pairs(st, chosen_per_b)

        ras_inv = _ChunkedRasInverter(
            leaf_sw_invs, use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads
        )
        for b in range(st.n_leaves):
            ds0, ds1 = int(st.dof_leaf_starts[b]), int(st.dof_leaf_ends[b])
            chosen = chosen_per_b[b]
            if chosen is None:
                leaf_sw_patches.append(np.empty(0, dtype=np.int64))
                leaf_sw_invs.append(np.empty((0, 0), dtype=dt))
                if schwarz_mode == "as":
                    ov_f[ds0:ds1] += 1.0
                continue
            p_idx, a_patch, own_sl = _assemble_leaf_patch(chosen, b)
            leaf_sw_patches.append(p_idx)
            if schwarz_mode == "as":
                leaf_sw_invs.append(_invert_as_patch(a_patch, st.is_complex))
                ov_f[p_idx] += 1.0
            else:
                leaf_sw_invs.append(np.empty((0, 0), dtype=dt))
                ras_inv.push(b, a_patch, own_sl)
        ras_inv.flush()
        if schwarz_mode == "as":
            leaf_sw_ov = 1.0 / np.sqrt(np.maximum(ov_f, 1.0))
        leaf_coupled_mask = mask_f
        leaf_coupled_frac = float(np.mean(mask_f)) if st.n_leaves > 0 else 0.0

    elif want_schwarz and st.leaf_l1_fine is not None:
        lev0_t = tree.levels[0]
        neigh_0: list[list[int]] = [[] for _ in range(st.n_leaves)]
        for ti, si in zip(lev0_t.list1_tgt, lev0_t.list1_src, strict=True):
            neigh_0[int(ti)].append(int(si))
        leaf_lo = np.array(
            [np.min(st.pts_p[int(tree.leaf_starts[b]) : int(tree.leaf_ends[b])],
            axis=0) for b in range(st.n_leaves)],
            dtype=np.float64,
        )
        leaf_hi = np.array(
            [np.max(st.pts_p[int(tree.leaf_starts[b]) : int(tree.leaf_ends[b])],
            axis=0) for b in range(st.n_leaves)],
            dtype=np.float64,
        )
        ov_f = np.zeros(st.n_fine_dofs_tot, dtype=np.float64)
        for b in range(st.n_leaves):
            nbrs = sorted(set(neigh_0[b]) - {b})
            if int(dof_sizes[b]) + sum(
                int(dof_sizes[nb]) for nb in nbrs) > cap_f and nbrs:
                nbrs.sort(
                    key=lambda nb, _b=b: float(
                        np.sum(np.maximum(0.0,
                        np.maximum(leaf_lo[_b] - leaf_hi[nb],
                        leaf_lo[nb] - leaf_hi[_b])) ** 2)
                    )
                )
                cands = _cap_patch_neighbors(b, nbrs, dof_sizes, cap_f)
            else:
                cands = [b, *nbrs]
            p_idx, a_patch, own_sl = _assemble_leaf_patch(cands, b)
            leaf_sw_patches.append(p_idx)
            if schwarz_mode == "as":
                leaf_sw_invs.append(_invert_as_patch(a_patch, st.is_complex))
                ov_f[p_idx] += 1.0
            else:
                leaf_sw_invs.append(_safe_ras_own_rows(a_patch, own_sl[0],
                    own_sl[1]))
        if schwarz_mode == "as":
            leaf_sw_ov = 1.0 / np.sqrt(np.maximum(ov_f, 1.0))
        leaf_coupled_frac = 1.0 if st.n_leaves > 0 else 0.0

    elif (
        st.use_energy_ortho and not st.is_complex and cfg.smoother == "block_jacobi"
        and st.n_leaves > 1
    ):
        lev0_t, rk0 = tree.levels[0], st.ranks_list[0]
        eo_strong: list[list[tuple[float, int]]] = [[] for _ in range(st.n_leaves)]
        for kp in range(lev0_t.n_list1_pairs):
            bt_e, bs_e = int(lev0_t.list1_tgt[kp]), int(lev0_t.list1_src[kp])
            if bt_e >= bs_e:
                continue
            rt_e, rs_e = int(rk0[bt_e]), int(rk0[bs_e])
            if rt_e > 0 and rs_e > 0:
                g_e = float(np.linalg.norm(st.list1_blocks_0[kp, :rt_e, :rs_e],
                    ord=2))
                if g_e > 0.68:
                    eo_strong[bt_e].append((g_e, bs_e))
                    eo_strong[bs_e].append((g_e, bt_e))
        if any(eo_strong):
            energy_leaf_coupled, schwarz_mode = True, "as"
            mask_eo = np.zeros(st.n_leaves, dtype=bool)
            ov_eo = np.zeros(st.n_fine_dofs_tot, dtype=np.float64)
            for b in range(st.n_leaves):
                ds0, ds1 = int(st.dof_leaf_starts[b]), int(st.dof_leaf_ends[b])
                if not eo_strong[b]:
                    leaf_sw_patches.append(np.empty(0, dtype=np.int64))
                    leaf_sw_invs.append(np.empty((0, 0), dtype=dt))
                    ov_eo[ds0:ds1] += 1.0
                    continue
                mask_eo[b] = True
                eo_strong[b].sort(key=lambda item: (-item[0], item[1]))
                chosen = _cap_patch_neighbors(b, [nb for _, nb in eo_strong[b]],
                    dof_sizes, cap_f)
                p_idx, a_patch, _ = _assemble_leaf_patch(chosen, b)
                if st.sym_enforce:
                    a_patch = 0.5 * (a_patch + a_patch.T)
                leaf_sw_patches.append(p_idx)
                leaf_sw_invs.append(_safe_invert_spd_block(a_patch))
                ov_eo[p_idx] += 1.0
            leaf_sw_ov = 1.0 / np.sqrt(np.maximum(ov_eo, 1.0))
            leaf_coupled_mask = mask_eo
            leaf_coupled_frac = float(np.mean(mask_eo))

    st.energy_leaf_coupled = energy_leaf_coupled
    st.exclude_r1_in_smoother = exclude_r1
    st.hat_levels_out = []
    st.leaf_coupled_frac = leaf_coupled_frac
    st.leaf_coupled_mask = leaf_coupled_mask
    st.leaf_d0_inv = leaf_d0_inv
    st.leaf_diag_scalar_inv = leaf_diag_scalar_inv
    st.leaf_gs_lower_list = leaf_gs_lower
    st.leaf_gs_upper_list = leaf_gs_upper
    st.leaf_schwarz_invs = leaf_sw_invs
    st.leaf_schwarz_ov_scale = leaf_sw_ov
    st.leaf_schwarz_patches = leaf_sw_patches
    st.ortho_levels = []
    st.schwarz_mode = schwarz_mode
    st.strong_norm = strong_norm
    st.strong_tol = strong_tol
    st.want_schwarz = want_schwarz
    st.want_sgs = want_sgs
    st.want_strong_l1 = want_strong_l1
