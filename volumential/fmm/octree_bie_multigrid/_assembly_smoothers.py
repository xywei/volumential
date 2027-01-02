# SPDX-License-Identifier: MIT
"""Stages 4-6 of octree multigrid assembly: smoothers, hat, bottom, damping."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy import linalg as sla, sparse as sps

from volumential.fmm._bie_common.dispatch import as_f64, as_i32
from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.octree_bie_multigrid._assembly_basis import (
    _eval_vec_l2_at_level,
    _stage0_and_1a,
    _stage1b,
    _stage2_and_3,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    _batch_invert_blocks,
    _batch_ras_own_rows,
    _build_bsr_from_box_pairs,
    _compute_block_norm,
    _estimate_complex_smoother_omega,
    _estimate_spd_smoother_omega,
    _eval_list2_blocks_batched,
    _eval_list2_skel_kernels,
    _eval_vec_list2_skel_kernels,
    _safe_invert_small_block,
    _safe_invert_spd_block,
    _safe_invert_spd_pinv_block,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
    eval_multigrid_vec_dl_kernel,
    eval_multigrid_vec_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.topology import _unique_grid_vertex_keys
from volumential.fmm.octree_bie_multigrid.types import (
    MultigridKernelSpec,
    OctreeMultigridConfig,
    OctreeMultigridStats,
    OrthonormalBoxLevel,
    StrongCouplingNorm,
    TrilinearHatLevel,
    _mg_arr_f64,
    _mg_arr_i64,
)
from volumential.tree.occupied import OccupiedBoxTree


_AUTO_COMPLEX_OMEGA_SMOOTHERS: frozenset[str] = frozenset({
    "block_jacobi", "damped_jacobi", "list1_strong_coupling",
    "overlapping_schwarz", "vertex_sheet_block", "sym_gauss_seidel",
})


def _compute_list1_pair_norms_chunked(
    n_pairs: int, get_block: Callable[[int], np.ndarray],
    strong_norm: StrongCouplingNorm, dt: np.dtype[Any], *,
    use_compiled_c: bool, n_threads: int, chunk_bytes_limit: int = 32 * 1024 * 1024,
) -> np.ndarray:
    norms = np.zeros(n_pairs, dtype=np.float64)
    if n_pairs <= 0:
        return norms
    lib_c = _get_mg_compiled_lib() if use_compiled_c else None
    if lib_c is None:
        for kp in range(n_pairs):
            norms[kp] = _compute_block_norm(get_block(kp), strong_norm)
        return norms
    eb = int(np.dtype(dt).itemsize)
    nm, k0 = (0 if strong_norm == "frobenius" else 1), 0
    while k0 < n_pairs:
        parts, nr, nc, off, co, k1 = [], [], [], [], 0, k0
        while k1 < n_pairs:
            blk = np.ascontiguousarray(get_block(k1), dtype=dt)
            if co > 0 and (co + int(blk.size)) * eb > chunk_bytes_limit:
                break
            nr.append(int(blk.shape[0]))
            nc.append(int(blk.shape[1]))
            off.append(co)
            parts.append(blk.ravel())
            co, k1 = co + int(blk.size), k1 + 1
        cn = np.zeros(k1 - k0, dtype=np.float64)
        lib_c.mg_compute_block_norms_f64(
            k1 - k0, np.asarray(nr, np.int64), np.asarray(nc, np.int64),
            np.asarray(off, np.int64),
            np.concatenate(parts) if parts else np.zeros(1, dtype=dt),
            nm, cn, int(n_threads),
        )
        norms[k0:k1], k0 = cn, k1
    return norms


def _strong_coupling_neighbors(
    n_boxes: int, tgt: np.ndarray, src: np.ndarray, pair_norms: np.ndarray,
    strong_tol: float,
) -> list[list[tuple[float, int]]]:
    dn = np.zeros(n_boxes, dtype=np.float64)
    nm: dict[tuple[int, int], float] = {}
    for k in range(int(tgt.size)):
        bt, bs = int(tgt[k]), int(src[k])
        if bt == bs:
            dn[bt] = float(pair_norms[k])
        else:
            nm[(bt, bs)] = float(pair_norms[k])
    out: list[list[tuple[float, int]]] = [[] for _ in range(n_boxes)]
    for (bt, bs), no in nm.items():
        r = max(no / max(dn[bt], 1e-30), nm.get((bs, bt), 0.0) / max(dn[bs], 1e-30))
        if r > strong_tol:
            out[bt].append((r, bs))
    return out


def _cap_patch_neighbors(
    center: int, nbrs: list[int], box_sizes: np.ndarray, cap: int,
) -> list[int]:
    ch, csz = [center], int(box_sizes[center])
    for nb in nbrs:
        nsz = int(box_sizes[nb])
        if csz + nsz <= cap or len(ch) == 1:
            ch.append(nb)
            csz += nsz
    return ch


def _solve_schwarz_patches(
    n_boxes: int, smode: str, is_complex: bool, dt: np.dtype[Any],
    use_c: bool, n_threads: int, ov_shape: int | tuple[int, int],
    build_patch: Callable[[int], tuple[Any, np.ndarray, tuple[int, int]] | None],
    mark_unsplit_ov: Callable[[int, np.ndarray], None],
    mark_patch_ov: Callable[[Any, np.ndarray], None],
    empty_patch: Any,
) -> tuple[list[Any], list[np.ndarray], np.ndarray | None, np.ndarray]:
    patches, invs, mask = [], [], np.zeros(n_boxes, dtype=bool)
    ov = np.zeros(ov_shape) if smode == "as" else None
    r_bs: list[int] = []
    r_ms: list[np.ndarray] = []
    r_os: list[tuple[int, int]] = []
    r_bytes = 0

    def _flush() -> None:
        nonlocal r_bytes
        if not r_ms:
            return
        for bi, sr in zip(
            r_bs, _batch_ras_own_rows(
                r_ms, r_os, use_compiled_c=use_c, n_threads=n_threads,
            ), strict=True,
        ):
            invs[bi] = sr
        r_bs.clear()
        r_ms.clear()
        r_os.clear()
        r_bytes = 0

    for b in range(n_boxes):
        res = build_patch(b)
        if res is None:
            patches.append(empty_patch)
            invs.append(np.empty((0, 0), dt))
            if ov is not None:
                mark_unsplit_ov(b, ov)
            continue
        pidx, ap, osl = res
        mask[b] = True
        patches.append(pidx)
        if ov is not None:
            invs.append(
                _safe_invert_small_block(ap, symmetrize=False)
                if is_complex else _safe_invert_spd_block(ap)
            )
            mark_patch_ov(pidx, ov)
        else:
            invs.append(np.empty((0, 0), dt))
            r_bs.append(b)
            r_ms.append(ap)
            r_os.append(osl)
            r_bytes += int(ap.nbytes)
            if r_bytes >= 32 * 1024 * 1024:
                _flush()
    _flush()
    ov_sc = (1.0 / np.sqrt(np.maximum(ov, 1.0))) if ov is not None else None
    return patches, invs, ov_sc, mask


def _eval_smooth_leaf_pair(st: SimpleNamespace, bt: int, bs: int) -> np.ndarray:
    cfg, tree, nc = st.config, st.tree, st.n_comp
    a0, a1 = int(tree.leaf_starts[bt]), int(tree.leaf_ends[bt])
    b0, b1 = int(tree.leaf_starts[bs]), int(tree.leaf_ends[bs])
    da0, da1 = int(st.dof_leaf_starts[bt]), int(st.dof_leaf_ends[bt])
    db0, db1 = int(st.dof_leaf_starts[bs]), int(st.dof_leaf_ends[bs])
    if st.is_vec:
        s_t = np.zeros((a1 - a0, b1 - b0, nc, nc))
        if abs(st.gamma) > 0.0:
            s_t += float(complex(st.gamma).real) * (
                eval_multigrid_vec_sl_kernel(
                    st.pts_p[a0:a1], st.pts_p[b0:b1], st.spec,
                ) * st.wts_p[None, b0:b1, None, None]
            )
        if abs(st.beta) > 0.0 and st.nrms_p is not None:
            s_t += float(complex(st.beta).real) * (
                eval_multigrid_vec_dl_kernel(
                    st.pts_p[a0:a1], st.pts_p[b0:b1], st.nrms_p[b0:b1], st.spec,
                ) * st.wts_p[None, b0:b1, None, None]
            )
        sub = s_t.transpose(0, 2, 1, 3).reshape(nc * (a1 - a0), nc * (b1 - b0))
    else:
        sub = np.zeros((a1 - a0, b1 - b0), dtype=st.dt)
        if abs(st.gamma) > 0.0:
            gv: Any = st.gamma if st.is_complex else float(complex(st.gamma).real)
            sub += gv * (
                eval_multigrid_sl_kernel(
                    st.pts_p[a0:a1], st.pts_p[b0:b1], st.spec,
                ) * st.wts_p[None, b0:b1]
            )
        if abs(st.beta) > 0.0 and st.nrms_p is not None:
            bv: Any = st.beta if st.is_complex else float(complex(st.beta).real)
            sub += bv * (
                eval_multigrid_dl_kernel(
                    st.pts_p[a0:a1], st.pts_p[b0:b1], st.nrms_p[b0:b1], st.spec,
                ) * st.wts_p[None, b0:b1]
            )
    if cfg.use_weight_scaling:
        swt = np.repeat(st.sqrt_w_p[a0:a1], nc) if st.is_vec else st.sqrt_w_p[a0:a1]
        isws = (
            np.repeat(st.inv_sqrt_w_p[b0:b1], nc)
            if st.is_vec else st.inv_sqrt_w_p[b0:b1]
        )
        sub = swt[:, None] * sub * isws[None, :]
    if st.r1_vecs_p is not None and abs(st.rank1_stab_alpha) > 0.0:
        vt, vs = st.r1_vecs_p[:, da0:da1], st.r1_vecs_p[:, db0:db1]
        if cfg.use_weight_scaling:
            vt = vt * st.dof_sqrt_w_p[None, da0:da1]
            vs = vs * st.dof_sqrt_w_p[None, db0:db1]
        sub = sub + st.rank1_stab_alpha * (vt.T @ vs)
    return sub


def _prefill_missing_vec_patch_pairs(
    st: SimpleNamespace, chosen_per_b: list[list[int] | None],
) -> None:
    cfg, tree, nc = st.config, st.tree, st.n_comp
    if not (st.leaf_l1_fine is not None and st.is_vec and cfg.use_compiled_c
            and not st.is_complex and st.a_tilde_perm is None
            and st.leaf_far_pair_eval is None and st.nrms_p is not None):
        return
    miss = sorted({
        (bt, bs) for ch in chosen_per_b if ch is not None
        for bt in ch for bs in ch if bt != bs and (bt, bs) not in st.leaf_l1_fine
    })
    lib = _get_mg_compiled_lib() if miss else None
    if lib is None or not miss:
        return
    mpt, mps = np.array([p[0] for p in miss], np.int64), np.array(
        [p[1] for p in miss], np.int64,
    )
    lnsd = nc * (tree.leaf_ends - tree.leaf_starts)
    msz = lnsd[mpt] * lnsd[mps]
    if int(np.sum(msz)) * 8 > 32 * 1024 * 1024:
        return
    mo = np.zeros(len(miss), np.int64)
    if len(miss) > 1:
        np.cumsum(msz[:-1], out=mo[1:])
    mf = np.empty(max(1, int(np.sum(msz))))
    r1c = (
        as_f64(st.r1_vecs_p)
        if (st.r1_vecs_p is not None and abs(st.rank1_stab_alpha) > 0.0) else None
    )
    mu = float(
        st.spec.viscosity if st.spec.family == "stokes" else st.spec.shear_modulus
    )
    lib.mg_eval_vec_leaf_pairs_f64(
        0 if st.spec.family == "stokes" else 1, mu, float(st.spec.poisson_ratio),
        float(complex(st.beta).real), float(complex(st.gamma).real),
        int(cfg.use_weight_scaling), int(st.r1_n_comp) if r1c is not None else 0,
        float(st.rank1_stab_alpha), len(miss), mpt, mps,
        _mg_arr_i64(tree.leaf_starts), _mg_arr_i64(tree.leaf_ends),
        _mg_arr_f64(st.pts_p), _mg_arr_f64(st.nrms_p), _mg_arr_f64(st.wts_p),
        _mg_arr_f64(st.sqrt_w_p), _mg_arr_f64(st.inv_sqrt_w_p), _mg_arr_f64(r1c),
        st.n_fine_dofs_tot, mo, mf, int(cfg.n_threads), dim=st.dim,
    )
    for i, (bt, bs) in enumerate(miss):
        o0, nt, ns = int(mo[i]), int(lnsd[bt]), int(lnsd[bs])
        st.leaf_l1_fine[(bt, bs)] = mf[o0 : o0 + nt * ns].reshape(nt, ns)


def _stage4a(st: SimpleNamespace) -> None:
    cfg, tree, dt, nc = st.config, st.tree, st.dt, st.n_comp
    smode = cfg.resolved_schwarz_variant
    w_sw = (not st.use_hat) and cfg.smoother == "overlapping_schwarz"
    w_sl1 = (not st.use_hat) and cfg.smoother == "list1_strong_coupling"
    w_sgs = cfg.smoother == "sym_gauss_seidel"
    stol, snorm = float(cfg.strong_coupling_tol), cfg.strong_coupling_norm
    dsz = st.dof_leaf_ends - st.dof_leaf_starts
    ex_r1 = (
        abs(st.alpha) > 0.0 and abs(st.rank1_stab_alpha) > 0.0
        and st.r1_vecs_p is not None and not st.use_energy_ortho
    )
    if st.use_hat and cfg.smoother in ("damped_jacobi", "sym_gauss_seidel"):
        ld0_inv: list[np.ndarray] = []
    else:
        if ex_r1 and st.r1_vecs_p is not None:
            d0s = []
            for b, blk in enumerate(st.leaf_d0_blocks):
                a0, a1 = int(st.dof_leaf_starts[b]), int(st.dof_leaf_ends[b])
                vb = (
                    st.r1_vecs_p[:, a0:a1] * st.dof_sqrt_w_p[None, a0:a1]
                    if cfg.use_weight_scaling else st.r1_vecs_p[:, a0:a1]
                )
                d0s.append(blk - st.rank1_stab_alpha * (vb.T @ vb))
        else:
            d0s = st.leaf_d0_blocks
        ld0_inv = _batch_invert_blocks(
            d0s, symmetrize=st.sym_enforce, use_compiled_c=cfg.use_compiled_c,
            n_threads=cfg.n_threads,
        )
    ld_sinv = np.ones(st.n_fine_dofs_tot, dtype=dt)
    for b, blk in enumerate(st.leaf_d0_blocks):
        a0, a1 = int(st.dof_leaf_starts[b]), int(st.dof_leaf_ends[b])
        if blk.shape[0] == (a1 - a0):
            dg = np.diag(blk)
            ld_sinv[a0:a1] = 1.0 / np.where(np.abs(dg) > 1e-14, dg, 1.0)
    lgs_lo: list[tuple[tuple[int, np.ndarray], ...]] = []
    lgs_hi: list[tuple[tuple[int, np.ndarray], ...]] = []
    if w_sgs and (not st.use_hat) and st.leaf_l1_fine is not None:
        llo: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(st.n_leaves)]
        lhi: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(st.n_leaves)]
        for (bt, bs), blk in st.leaf_l1_fine.items():
            if bs != bt:
                (llo if bs < bt else lhi)[bt].append((bs, blk))
        lgs_lo, lgs_hi = [tuple(r) for r in llo], [tuple(r) for r in lhi]

    lsw_p: list[np.ndarray] = []
    lsw_i: list[np.ndarray] = []
    lsw_ov: np.ndarray | None = None
    lcm: np.ndarray | None = None
    lcf, elc, cap_f = 0.0, False, int(cfg.leaf_schwarz_max_dofs) * nc
    cpb: list[list[int] | None] | None = None
    set_mask, sym_patch = False, False
    nov = None if st.leaf_pair_norms_getter is None else st.leaf_pair_norms_getter()
    l0t = tree.levels[0]
    if w_sl1 and (st.leaf_l1_fine is not None or nov is not None):
        if nov is not None:
            pn = np.asarray(nov, np.float64)
        else:
            hr1 = st.r1_vecs_p is not None and abs(st.rank1_stab_alpha) > 0.0
            r1t, r1s = [], []
            if hr1:
                assert st.r1_vecs_p is not None
                for br in range(st.n_leaves):
                    a0, a1 = int(st.dof_leaf_starts[br]), int(st.dof_leaf_ends[br])
                    vt = st.r1_vecs_p[:, a0:a1]
                    if cfg.use_weight_scaling:
                        vt = vt * st.dof_sqrt_w_p[None, a0:a1]
                        vs = vt
                    else:
                        vs = vt * (st.dof_sqrt_w_p[None, a0:a1] ** 2)
                    r1t.append(vt)
                    r1s.append(vs)

            def _glb(kp: int) -> np.ndarray:
                bt, bs = int(l0t.list1_tgt[kp]), int(l0t.list1_src[kp])
                bn = st.leaf_l1_fine[(bt, bs)]
                return (
                    bn - st.rank1_stab_alpha * (r1t[bt].T @ r1s[bs])
                    if hr1 else bn
                )

            pn = _compute_list1_pair_norms_chunked(
                l0t.n_list1_pairs, _glb, snorm, dt,
                use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
            )
        sf = _strong_coupling_neighbors(
            st.n_leaves, l0t.list1_tgt, l0t.list1_src, pn, stol,
        )
        cpb = [
            _cap_patch_neighbors(
                b, [nb for _, nb in sorted(sf[b], key=lambda it: (-it[0], it[1]))],
                dsz, cap_f,
            )
            if sf[b] else None
            for b in range(st.n_leaves)
        ]
        _prefill_missing_vec_patch_pairs(st, cpb)
        set_mask = True
    elif w_sw and st.leaf_l1_fine is not None:
        n0: list[list[int]] = [[] for _ in range(st.n_leaves)]
        for ti, si in zip(l0t.list1_tgt, l0t.list1_src, strict=True):
            n0[int(ti)].append(int(si))
        llo_b = np.array([
            np.min(st.pts_p[int(tree.leaf_starts[b]) : int(tree.leaf_ends[b])], 0)
            for b in range(st.n_leaves)
        ])
        lhi_b = np.array([
            np.max(st.pts_p[int(tree.leaf_starts[b]) : int(tree.leaf_ends[b])], 0)
            for b in range(st.n_leaves)
        ])
        cpb = []
        for b in range(st.n_leaves):
            nbs = sorted(set(n0[b]) - {b})
            if int(dsz[b]) + sum(int(dsz[nb]) for nb in nbs) > cap_f and nbs:
                nbs.sort(key=lambda nb, _b=b: float(np.sum(np.maximum(
                    0.0, np.maximum(llo_b[_b] - lhi_b[nb], llo_b[nb] - lhi_b[_b]),
                ) ** 2)))
                cpb.append(_cap_patch_neighbors(b, nbs, dsz, cap_f))
            else:
                cpb.append([b, *nbs])
    elif (st.use_energy_ortho and not st.is_complex
          and cfg.smoother == "block_jacobi" and st.n_leaves > 1):
        rk0 = st.ranks_list[0]
        eos: list[list[tuple[float, int]]] = [[] for _ in range(st.n_leaves)]
        for kp in range(l0t.n_list1_pairs):
            bt, bs = int(l0t.list1_tgt[kp]), int(l0t.list1_src[kp])
            if bt >= bs:
                continue
            rt, rs = int(rk0[bt]), int(rk0[bs])
            if rt > 0 and rs > 0:
                ge = float(np.linalg.norm(st.list1_blocks_0[kp, :rt, :rs], ord=2))
                if ge > 0.68:
                    eos[bt].append((ge, bs))
                    eos[bs].append((ge, bt))
        if any(eos):
            elc, smode, set_mask, sym_patch = True, "as", True, st.sym_enforce
            cpb = [
                _cap_patch_neighbors(
                    b, [nb for _, nb in sorted(eos[b], key=lambda x: (-x[0], x[1]))],
                    dsz, cap_f,
                )
                if eos[b] else None
                for b in range(st.n_leaves)
            ]

    if cpb is not None:
        cpb_r = cpb

        def _bld_l(b: int) -> tuple[np.ndarray, np.ndarray, tuple[int, int]] | None:
            ch = cpb_r[b]
            if ch is None:
                return None
            ip, bsl, po, osl = [], [], 0, (0, 0)
            for nb in ch:
                a0, a1 = int(st.dof_leaf_starts[nb]), int(st.dof_leaf_ends[nb])
                ip.append(np.arange(a0, a1, dtype=np.int64))
                bsl.append((nb, po, po + (a1 - a0)))
                if nb == b:
                    osl = (po, po + (a1 - a0))
                po += a1 - a0
            pidx, ap = np.concatenate(ip), np.zeros((po, po), dtype=dt)
            for bt, r0, r1 in bsl:
                da0, da1 = int(st.dof_leaf_starts[bt]), int(st.dof_leaf_ends[bt])
                for bs, c0, c1 in bsl:
                    bp = (
                        None if st.leaf_l1_fine is None
                        else st.leaf_l1_fine.get((bt, bs))
                    )
                    if bp is not None:
                        ap[r0:r1, c0:c1] = bp
                    elif bt == bs:
                        ap[r0:r1, c0:c1] = st.leaf_d0_blocks[bt]
                    elif st.a_tilde_perm is not None:
                        db0 = int(st.dof_leaf_starts[bs])
                        db1 = int(st.dof_leaf_ends[bs])
                        ap[r0:r1, c0:c1] = st.a_tilde_perm[da0:da1, db0:db1]
                    elif st.leaf_far_pair_eval is not None:
                        ap[r0:r1, c0:c1] = st.leaf_far_pair_eval(bt, bs)
                    else:
                        ap[r0:r1, c0:c1] = _eval_smooth_leaf_pair(st, bt, bs)
            if ex_r1 and st.r1_vecs_p is not None:
                vp = (
                    st.r1_vecs_p[:, pidx] * st.dof_sqrt_w_p[None, pidx]
                    if cfg.use_weight_scaling else st.r1_vecs_p[:, pidx]
                )
                ap = ap - st.rank1_stab_alpha * (vp.T @ vp)
            return pidx, (0.5 * (ap + ap.T) if sym_patch else ap), osl

        def _u_ov(b: int, ov: np.ndarray) -> None:
            ov[int(st.dof_leaf_starts[b]) : int(st.dof_leaf_ends[b])] += 1.0

        def _p_ov(pidx: np.ndarray, ov: np.ndarray) -> None:
            ov[pidx] += 1.0

        lsw_p, lsw_i, lsw_ov, mf = _solve_schwarz_patches(
            st.n_leaves, smode, st.is_complex, dt, cfg.use_compiled_c,
            cfg.n_threads, st.n_fine_dofs_tot, _bld_l, _u_ov, _p_ov,
            np.empty(0, np.int64),
        )
        if set_mask:
            lcm, lcf = mf, (float(np.mean(mf)) if st.n_leaves > 0 else 0.0)
        else:
            lcf = 1.0 if st.n_leaves > 0 else 0.0

    st.__dict__.update(
        energy_leaf_coupled=elc, exclude_r1_in_smoother=ex_r1, hat_levels_out=[],
        leaf_coupled_frac=lcf, leaf_coupled_mask=lcm, leaf_d0_inv=ld0_inv,
        leaf_diag_scalar_inv=ld_sinv, leaf_gs_lower_list=lgs_lo,
        leaf_gs_upper_list=lgs_hi, leaf_schwarz_invs=lsw_i,
        leaf_schwarz_ov_scale=lsw_ov, leaf_schwarz_patches=lsw_p, ortho_levels=[],
        schwarz_mode=smode, strong_norm=snorm, strong_tol=stol,
        want_schwarz=w_sw, want_sgs=w_sgs, want_strong_l1=w_sl1,
    )


def _build_hat_level(
    st: SimpleNamespace, lev: int, nb: int, rp: int, l1_bsr: sps.bsr_matrix,
) -> tuple[TrilinearHatLevel, int]:
    el, etl = st.hat_e_mats[lev], st.hat_e_mats_t[lev]
    nh = (etl @ l1_bsr.tocsr() @ el).tocsr()
    if st.sym_enforce:
        nh = (0.5 * (nh + nh.T)).tocsr()
    nh.sort_indices()
    dg = np.asarray(nh.diagonal(), dtype=st.dt)
    mdg = float(np.max(np.abs(dg))) if dg.size > 0 else 1.0
    ecn = np.sqrt(np.asarray(el.power(2).sum(axis=0), dtype=np.float64).ravel())
    mcn = float(np.max(ecn)) if ecn.size > 0 else 1.0
    sm = (np.abs(dg) > 1e-9 * max(mdg, 1.0)) & (ecn > 1e-8 * max(mcn, 1.0))
    dgi = np.where(sm, 1.0 / np.where(sm, dg, 1.0), 0.0)
    vc = st.hat_vert_coords[lev]
    nv = int(vc.shape[0])
    nip, nix = as_i32(nh.indptr), as_i32(nh.indices)
    ndt = np.ascontiguousarray(nh.data, st.dt)
    vsg, vsi, mkv = [], [], 1
    if nv > 0:
        vcs = vc - np.min(vc, axis=0)[None, :]
        vk = _unique_grid_vertex_keys(vcs, int(np.max(vcs)) + 2)
        ov = np.argsort(vk, kind="mergesort")
        sp = np.nonzero(np.diff(vk[ov]) != 0)[0] + 1
        stg, eng = np.concatenate(([0], sp)), np.concatenate((sp, [nv]))
        szg = eng - stg
        sng = np.nonzero(szg == 1)[0]
        ua = (
            np.sort(ov[stg[sng]].astype(np.int64))
            if sng.size > 0 else np.zeros(0, np.int64)
        )
        for mi in np.nonzero(szg > 1)[0]:
            grp = np.sort(ov[int(stg[mi]) : int(eng[mi])].astype(np.int64))
            kv = int(grp.size)
            mkv, bv = max(mkv, kv), np.zeros((kv, kv), dtype=st.dt)
            for ri, rid in enumerate(grp):
                p0, p1 = int(nip[int(rid)]), int(nip[int(rid) + 1])
                if p1 > p0:
                    rc = nix[p0:p1]
                    pv = np.searchsorted(rc, grp)
                    ok = (pv < (p1 - p0)) & (rc[np.minimum(pv, p1 - p0 - 1)] == grp)
                    bv[ri, ok] = ndt[p0 + pv[ok]]
            vsg.append(grp)
            vsi.append(
                _safe_invert_small_block(bv, symmetrize=False)
                if st.is_complex
                else _safe_invert_spd_pinv_block(0.5 * (bv + bv.T), rtol=1e-8)
            )
    else:
        ua = np.zeros(0, np.int64)
    uinv = (
        np.ascontiguousarray(dgi[ua], st.dt) if ua.size > 0 else np.zeros(0, st.dt)
    )
    nsp = len(vsg)
    if nsp > 0:
        spl = np.array([int(g.size) for g in vsg], np.int32)
        sgo = np.zeros(nsp + 1, np.int32)
        np.cumsum(spl, out=sgo[1:])
        sgv, sio = as_i32(np.concatenate(vsg)), np.zeros(nsp, np.int64)
        if nsp > 1:
            np.cumsum(spl[:-1].astype(np.int64) ** 2, out=sio[1:])
        sid = np.ascontiguousarray(np.concatenate([x.ravel() for x in vsi]), st.dt)
    else:
        sgo, sgv, sio, sid = (
            np.zeros(1, np.int32), np.zeros(0, np.int32),
            np.zeros(0, np.int64), np.zeros(0, st.dt),
        )
    return (
        TrilinearHatLevel(
            level=lev, n_boxes=nb, n_verts=nv, n_corners=st.n_corners,
            vert_coords=vc, box_vert_ids=st.hat_box_vids[lev], e_mat=el,
            e_mat_t=etl, prolong_v=st.hat_prolong_v[lev],
            restrict_v=st.hat_restrict_v[lev], near_csr=nh, diag_vals=dg,
            diag_inv=dgi, near_indptr=nip, near_indices=nix, near_data=ndt,
            r_pad=rp, vertex_sheet_groups=tuple(vsg),
            vertex_sheet_inv_blocks=tuple(vsi), unsplit_vert_idx=ua,
            unsplit_diag_inv=uinv, n_split_verts=nsp, max_sheets_per_vert=mkv,
            vs_unsplit_idx_i32=as_i32(ua), vs_split_grp_offsets=sgo,
            vs_split_grp_vids=sgv, vs_split_inv_offsets=sio, vs_split_inv_data=sid,
        ),
        int(np.sum(~sm)),
    )


def _eval_coarse_pair_fallback(
    st: SimpleNamespace, lev: int, bt: int, bs: int, rt: int, rs: int,
) -> np.ndarray:
    if st.a_tilde_perm is not None and st.fine_to_lev_q is not None:
        sub = st.a_tilde_perm[
            np.ix_(st.box_node_idx[lev][bt], st.box_node_idx[lev][bs])
        ]
        return st.fine_to_lev_q[lev][bt].T @ sub @ st.fine_to_lev_q[lev][bs]
    ta, sa = np.array([bt], np.int64), np.array([bs], np.int64)
    r1 = None if st.r1_levels is None else st.r1_levels[lev]
    if st.is_vec:
        bf = _eval_vec_l2_at_level(st, lev, ta, sa)
    else:
        bf = _eval_list2_blocks_batched(
            st.skel_coords_levels[lev], st.mono_levels[lev],
            st.mono_src_levels[lev], st.dip_levels[lev], ta, sa, st.spec,
            complex(st.beta), complex(st.gamma), st.dt,
            hypersingular_curl_m=(
                None if st.curl_levels is None else st.curl_levels[lev]
            ),
            rank1_vec_levels=r1, rank1_alpha=st.rank1_stab_alpha,
        )
    return bf[0, :rt, :rs]


def _build_energy_detail(
    st: SimpleNamespace, lev: int, l1_map: dict[tuple[int, int], np.ndarray],
) -> tuple[
    tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...],
    tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...],
]:
    tl, pt, rks = st.tree.levels[lev], st.tree.levels[lev + 1], st.ranks_list[lev]
    cp, ci, tn = pt.children_ptr, pt.children_ids, st.transfer_levels[lev + 1]
    pdet = []
    for p in range(pt.n_boxes):
        kids, rp = ci[int(cp[p]) : int(cp[p + 1])], int(st.ranks_list[lev + 1][p])
        bl, ml, csl, op = [], [], [], 0
        for cid in kids:
            c, rc = int(cid), int(rks[int(cid)])
            if rc > 0:
                bl.extend([c] * rc)
                ml.extend(range(rc))
                csl.append((c, op, op + rc))
                op += rc
        if op == 0:
            continue
        ach, pm = np.zeros((op, op)), np.zeros((op, rp))
        for ct, r0, r1 in csl:
            pm[r0:r1, :] = tn[ct, :rp, : (r1 - r0)].T
            for cs, c0, c1 in csl:
                ach[r0:r1, c0:c1] = l1_map[(ct, cs)]
        pdet.append((
            np.asarray(bl, np.int64), np.asarray(ml, np.int64),
            _safe_invert_spd_block(0.5 * (ach + ach.T)), pm,
        ))
    cl = []
    pof = tl.parent_of
    if pof is not None:
        for kp in range(tl.n_list1_pairs):
            bt, bs = int(tl.list1_tgt[kp]), int(tl.list1_src[kp])
            if bt >= bs or int(pof[bt]) == int(pof[bs]):
                continue
            rt, rs = int(rks[bt]), int(rks[bs])
            if rt <= 0 or rs <= 0:
                continue
            bo = l1_map[(bt, bs)]
            if float(np.linalg.norm(bo, ord=2)) <= 0.68:
                continue
            acr = np.block([[l1_map[(bt, bt)], bo], [bo.T, l1_map[(bs, bs)]]])
            cl.append((
                np.concatenate([
                    np.full(rt, bt, np.int64), np.full(rs, bs, np.int64),
                ]),
                np.concatenate([
                    np.arange(rt, dtype=np.int64), np.arange(rs, dtype=np.int64),
                ]),
                _safe_invert_spd_block(0.5 * (acr + acr.T)),
            ))
    return tuple(pdet), tuple(cl)


def _stage4b(st: SimpleNamespace) -> None:
    cfg, tree, dt, neff = st.config, st.tree, st.dt, st.n_eff_levels
    npr, lcf_l, epd, ecd = 0, [], [], []
    for lev in range(neff):
        tl = tree.levels[lev]
        nb, rp, rks = tl.n_boxes, st.r_pad_list[lev], st.ranks_list[lev]
        ends = np.cumsum(rks, dtype=np.int64)
        starts, l1b = ends - rks, st.list1_blocks_levels[lev]
        dinv, dblks = np.zeros((nb, rp, rp), dt), np.zeros((nb, rp, rp), dt)
        dsinv = np.zeros((nb, rp), dt)
        l1m: dict[tuple[int, int], np.ndarray] = {}
        glo: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(nb)]
        ghi: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(nb)]
        nc_: list[list[int]] = [[] for _ in range(nb)]
        for kp in range(tl.n_list1_pairs):
            bt, bs = int(tl.list1_tgt[kp]), int(tl.list1_src[kp])
            rt, rs = int(rks[bt]), int(rks[bs])
            ba = l1b[kp, :rt, :rs]
            l1m[(bt, bs)] = ba
            nc_[bt].append(bs)
            if bt == bs and rt > 0:
                dblks[bt, :rt, :rt] = ba
                if not st.use_hat:
                    bsm = ba
                    if (st.exclude_r1_in_smoother and st.r1_levels is not None
                            and lev < neff - 1):
                        r1b = st.r1_levels[lev][bt, :, :rt]
                        bsm = ba - st.rank1_stab_alpha * (r1b.T @ r1b)
                    dinv[bt, :rt, :rt] = _safe_invert_small_block(
                        bsm, symmetrize=st.sym_enforce,
                    )
                dg = np.diag(ba)
                dsinv[bt, :rt] = 1.0 / np.where(np.abs(dg) > 1e-14, dg, 1.0)
            elif bt != bs and st.want_sgs and not st.use_hat:
                (glo if bs < bt else ghi)[bt].append((bs, ba))

        cswp: list[tuple[np.ndarray, np.ndarray]] = []
        cswi: list[np.ndarray] = []
        cswov: np.ndarray | None = None
        ccm: np.ndarray | None = None
        if (st.want_schwarz or st.want_strong_l1) and lev < neff - 1:
            l2bl = st.list2_blocks_levels[lev]
            l2m = {
                (int(tl.list2_tgt[k]), int(tl.list2_src[k])): l2bl[
                    k, : int(rks[int(tl.list2_tgt[k])]),
                    : int(rks[int(tl.list2_src[k])]),
                ]
                for k in range(int(l2bl.shape[0]))
            }
            sc: list[list[int]] = [[] for _ in range(nb)]
            if st.want_strong_l1:
                r1c = (
                    st.r1_levels[lev]
                    if (st.r1_levels is not None and abs(st.rank1_stab_alpha) > 0.0)
                    else None
                )

                def _gcb(
                    kp: int, _l1m: dict[tuple[int, int], np.ndarray] = l1m,
                    _r1c: np.ndarray | None = r1c,
                    _tt: np.ndarray = tl.list1_tgt, _ts: np.ndarray = tl.list1_src,
                ) -> np.ndarray:
                    bt, bs = int(_tt[kp]), int(_ts[kp])
                    br = _l1m[(bt, bs)]
                    if _r1c is not None:
                        rt, rs = br.shape
                        return br - st.rank1_stab_alpha * (
                            _r1c[bt, :, :rt].T @ _r1c[bs, :, :rs]
                        )
                    return br

                cn = _compute_list1_pair_norms_chunked(
                    int(tl.n_list1_pairs), _gcb, st.strong_norm, dt,
                    use_compiled_c=cfg.use_compiled_c, n_threads=cfg.n_threads,
                )
                sc = [
                    [bs for _, bs in row]
                    for row in _strong_coupling_neighbors(
                        nb, tl.list1_tgt, tl.list1_src, cn, st.strong_tol,
                    )
                ]

            def _bld_c(
                b: int, _lev: int = lev, _sc: list[list[int]] = sc,
                _nc: list[list[int]] = nc_, _rks: np.ndarray = rks,
                _l1m: dict[tuple[int, int], np.ndarray] = l1m,
                _l2m: dict[tuple[int, int], np.ndarray] = l2m,
            ) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray,
                       tuple[int, int]] | None:
                if st.want_strong_l1:
                    if not _sc[b]:
                        return None
                    cands = [b, *sorted(set(_sc[b]))]
                else:
                    cands = [b, *sorted(set(_nc[b]) - {b})]
                bl_, ml_, bsl, po, osl = [], [], [], 0, (0, 0)
                for nbi in cands:
                    rn = int(_rks[nbi])
                    if rn == 0:
                        continue
                    bl_.extend([nbi] * rn)
                    ml_.extend(range(rn))
                    bsl.append((nbi, po, po + rn))
                    if nbi == b:
                        osl = (po, po + rn)
                    po += rn
                ap = np.zeros((po, po), dtype=dt)
                for bt, r0, r1 in bsl:
                    for bs, c0, c1 in bsl:
                        bp = _l1m.get((bt, bs), _l2m.get((bt, bs)))
                        ap[r0:r1, c0:c1] = (
                            bp if bp is not None
                            else _eval_coarse_pair_fallback(
                                st, _lev, bt, bs, r1 - r0, c1 - c0,
                            )
                        )
                if st.exclude_r1_in_smoother and st.r1_levels is not None and bsl:
                    r1cat = np.concatenate(
                        [st.r1_levels[_lev][nbp, :, : (r1e - r0e)]
                         for nbp, r0e, r1e in bsl], axis=1,
                    )
                    ap = ap - st.rank1_stab_alpha * (r1cat.T @ r1cat)
                return (
                    (np.asarray(bl_, np.int64), np.asarray(ml_, np.int64)), ap, osl,
                )

            def _cu_ov(b: int, ov: np.ndarray, _rks: np.ndarray = rks) -> None:
                ov[b, : int(_rks[b])] += 1.0

            def _cp_ov(pidx: tuple[np.ndarray, np.ndarray], ov: np.ndarray) -> None:
                ov[pidx[0], pidx[1]] += 1.0

            cswp, cswi, cswov, cmask = _solve_schwarz_patches(
                nb, st.schwarz_mode, st.is_complex, dt, cfg.use_compiled_c,
                cfg.n_threads, (nb, rp), _bld_c, _cu_ov, _cp_ov,
                (np.empty(0, np.int64), np.empty(0, np.int64)),
            )
            if st.want_strong_l1:
                ccm = cmask
            lcf_l.append(
                (float(np.mean(ccm)) if nb > 0 else 0.0)
                if (st.want_strong_l1 and ccm is not None)
                else (1.0 if (st.want_schwarz and nb > 0) else 0.0)
            )
        elif lev < neff - 1:
            lcf_l.append(0.0)

        if st.use_energy_ortho and lev < neff - 1:
            pdl, crl = _build_energy_detail(st, lev, l1m)
            epd.append(pdl)
            ecd.append(crl)
        l1_bsr = _build_bsr_from_box_pairs(
            l1b, tl.list1_tgt, tl.list1_src, nb, nb, rp, rp,
        )
        imfv = bool(st.mf_vec_l2_flags[lev])
        l2_bsr = _build_bsr_from_box_pairs(
            st.list2_blocks_levels[lev],
            np.zeros(0, np.int64) if imfv else tl.list2_tgt,
            np.zeros(0, np.int64) if imfv else tl.list2_src, nb, nb, rp, rp,
        )
        r_bsr = p_bsr = None
        if lev > 0:
            tm, clt = st.transfer_levels[lev], tree.levels[lev - 1]
            pofc = clt.parent_of
            nc_t, rc_t = clt.n_boxes, st.r_pad_list[lev - 1]
            cix = np.arange(nc_t, dtype=np.int64)
            r_bsr = _build_bsr_from_box_pairs(tm, pofc, cix, nb, nc_t, rp, rc_t)
            p_bsr = _build_bsr_from_box_pairs(
                np.swapaxes(tm, -1, -2), cix, pofc, nc_t, nb, rc_t, rp,
            )
        if st.use_hat:
            hl, np_ = _build_hat_level(st, lev, nb, rp, l1_bsr)
            npr += np_
            st.hat_levels_out.append(hl)
        usf = st.use_hat or st.use_energy_ortho
        sr_bsr = sp_bsr = l2sk_sl = l2sk_dl = l2sk_vsl = l2adj = exop = None
        if (imfv or (usf and lev > 0 and st.a_tilde_perm is None)) and (
            st.r1_levels is not None and abs(st.rank1_stab_alpha) > 0.0
            and tl.n_list2_pairs > 0
        ):
            l2adj = sps.csr_matrix(
                (np.ones(tl.n_list2_pairs),
                 (tl.list2_tgt.astype(np.int32), tl.list2_src.astype(np.int32))),
                shape=(nb, nb),
            )
        if usf:
            if st.a_tilde_perm is not None and st.fine_to_lev_q is not None:
                nd = int(ends[-1]) if nb > 0 else 0
                em = np.zeros((nd, nd), dtype=dt)
                for bte in range(nb):
                    r0, r1 = int(starts[bte]), int(ends[bte])
                    for bse in range(nb):
                        c0, c1 = int(starts[bse]), int(ends[bse])
                        sub = st.a_tilde_perm[
                            np.ix_(
                                st.box_node_idx[lev][bte],
                                st.box_node_idx[lev][bse],
                            )
                        ]
                        em[r0:r1, c0:c1] = (
                            st.fine_to_lev_q[lev][bte].T
                            @ sub @ st.fine_to_lev_q[lev][bse]
                        )
                exop = 0.5 * (em + em.T) if st.sym_enforce else em
            elif lev > 0:
                jm, clt2 = st.skel_j_levels[lev], tree.levels[lev - 1]
                pof2 = clt2.parent_of
                nc2, sc2, sp2 = (
                    clt2.n_boxes, st.s_pad_list[lev - 1], st.s_pad_list[lev],
                )
                cix2 = np.arange(nc2, dtype=np.int64)
                sr_bsr = _build_bsr_from_box_pairs(
                    jm, pof2, cix2, nb, nc2, sp2, sc2,
                )
                sp_bsr = _build_bsr_from_box_pairs(
                    np.swapaxes(jm, -1, -2), cix2, pof2, nc2, nb, sc2, sp2,
                )
                nsl = (abs(st.gamma) > 0.0) or (st.curl_levels is not None)
                ndl = abs(st.beta) > 0.0
                if st.is_vec and nsl:
                    l2sk_vsl = _eval_vec_list2_skel_kernels(
                        st.skel_coords_levels[lev], tl.list2_tgt, tl.list2_src,
                        nb, st.spec,
                    )
                elif nsl or ndl:
                    l2sk_sl, l2sk_dl = _eval_list2_skel_kernels(
                        st.skel_coords_levels[lev], tl.list2_tgt, tl.list2_src,
                        nb, st.spec, need_sl=nsl, need_dl=ndl, dt=dt,
                    )
        st.ortho_levels.append(OrthonormalBoxLevel(
            level=lev, n_boxes=nb, r_pad=rp, ranks=rks, dof_starts=starts,
            dof_ends=ends, total_dofs=int(ends[-1]) if nb > 0 else 0,
            transfer_to_parent=st.transfer_levels[lev], s_pad=st.s_pad_list[lev],
            skel_counts=st.skel_counts_list[lev],
            skel_coords=st.skel_coords_levels[lev], monopole_m=st.mono_levels[lev],
            dipole_m=st.dip_levels[lev], list1_tgt=tl.list1_tgt,
            list1_src=tl.list1_src, list1_blocks=l1b, list2_tgt=tl.list2_tgt,
            list2_src=tl.list2_src, list2_blocks=st.list2_blocks_levels[lev],
            list1_bsr=l1_bsr, list2_bsr=l2_bsr, restrict_bsr=r_bsr,
            prolong_bsr=p_bsr, diag_box_inv=dinv, diag_scalar_inv=dsinv,
            diag_blocks=dblks, gs_lower=tuple(tuple(r) for r in glo),
            gs_upper=tuple(tuple(r) for r in ghi), schwarz_mode=st.schwarz_mode,
            schwarz_patches=tuple(cswp), schwarz_inv_blocks=tuple(cswi),
            schwarz_ov_scale=cswov, coupled_box_mask=ccm,
            monopole_src_m=st.mono_src_levels[lev],
            curl_m=None if st.curl_levels is None else st.curl_levels[lev],
            rank1_v=None if st.r1_levels is None else st.r1_levels[lev],
            skel_restrict_bsr=sr_bsr, skel_prolong_bsr=sp_bsr,
            list2_skel_sl_bsr=l2sk_sl, list2_skel_dl_bsr=l2sk_dl,
            vec_mono_m=(
                None if st.vec_mono_levels is None else st.vec_mono_levels[lev]
            ),
            vec_mono_src_m=(
                None if st.vec_mono_src_levels is None
                else st.vec_mono_src_levels[lev]
            ),
            list2_skel_vec_sl_bsr=l2sk_vsl, list2_adj_csr=l2adj,
            exact_dense_op=exop, matrix_free_vec_l2=imfv,
        ))
    st.__dict__.update(
        energy_cross_detail_levels=ecd, energy_parent_detail_levels=epd,
        level_coupled_fracs=lcf_l, n_pruned_hat_modes=npr,
        smoother_ms=(time.perf_counter() - st.t_sm0) * 1e3,
        t_lu0=time.perf_counter(),
    )


def _active_box_mode_map(nb: int, rks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([b for b in range(nb) for _ in range(int(rks[b]))], np.int64),
        np.asarray([m for b in range(nb) for m in range(int(rks[b]))], np.int64),
    )


def _stage5_and_6(st: SimpleNamespace) -> Any:
    cfg, dt, ol = st.config, st.dt, st.ortho_levels
    bot = ol[-1]
    nbb = bot.total_dofs
    ab = np.zeros((nbb, nbb), dtype=dt)
    bbi, bmi = _active_box_mode_map(bot.n_boxes, bot.ranks)
    for tg, sr, bl in (
        (bot.list1_tgt, bot.list1_src, bot.list1_blocks),
        (bot.list2_tgt, bot.list2_src, bot.list2_blocks),
    ):
        for kp in range(tg.size):
            bt, bs = int(tg[kp]), int(sr[kp])
            ab[
                int(bot.dof_starts[bt]) : int(bot.dof_ends[bt]),
                int(bot.dof_starts[bs]) : int(bot.dof_ends[bs]),
            ] += bl[kp, : int(bot.ranks[bt]), : int(bot.ranks[bs])]
    if st.sym_enforce:
        ab = 0.5 * (ab + ab.T)
    hb_pinv = bb_pinv = None
    brd = 0
    if st.use_hat:
        hlb = st.hat_levels_out[-1]
        ebd = hlb.e_mat[bbi * bot.r_pad + bmi, :].toarray()
        abh = ebd.T @ ab @ ebd
        if st.sym_enforce:
            hb_pinv = _safe_invert_spd_pinv_block(0.5 * (abh + abh.T))
        else:
            pinv_raw: Any = sla.pinv(abh, rtol=1e-11, check_finite=False)
            hb_pinv = np.asarray(pinv_raw, dtype=dt)
        nbot, blu = hlb.n_verts, (np.eye(1, dtype=dt), np.zeros(1, dtype=np.int32))
    else:
        nbot, blu = nbb, sla.lu_factor(ab, overwrite_a=False, check_finite=False)
        du = np.abs(np.diag(blu[0]))
        if du.size > 0 and float(np.min(du)) < 1e-10 * max(float(np.max(du)), 1e-30):
            if st.sym_enforce and not st.is_complex:
                ev = sla.eigvalsh(ab, check_finite=False)
                brd = int(np.sum(
                    np.abs(ev) <= 1e-10 * max(float(np.max(np.abs(ev))), 1e-30)
                ))
                bb_pinv = _safe_invert_spd_pinv_block(ab, rtol=1e-10)
            else:
                sv = np.asarray(sla.svdvals(ab, check_finite=False), np.float64)
                brd = int(np.sum(sv <= 1e-10 * max(float(sv[0]), 1e-30)))
                bb_pinv = np.asarray(
                    sla.pinv(ab, rtol=1e-10, check_finite=False), dt,
                )
    blu_ms = (time.perf_counter() - st.t_lu0) * 1e3
    tot_ms = st.t_tree_ms + (time.perf_counter() - st.t_all0) * 1e3
    sbytes = (
        sum(
            lv.list1_blocks.nbytes + lv.list2_blocks.nbytes + lv.diag_box_inv.nbytes
            + sum(b.nbytes for b in lv.schwarz_inv_blocks)
            + (0 if lv.transfer_to_parent is None else lv.transfer_to_parent.nbytes)
            for lv in ol
        )
        + sum(b.nbytes for b in st.leaf_d0_inv)
        + sum(b.nbytes for b in st.leaf_schwarz_invs)
        + (hb_pinv.nbytes if hb_pinv is not None else ab.nbytes)
    )
    dps = bool(
        (not st.use_hat) and (not st.use_energy_ortho)
        and cfg.cycle in ("symmetric_vcycle", "symmetric_wcycle")
        and abs(complex(st.alpha)) == 0.0 and abs(complex(st.beta)) == 0.0
        and abs(complex(st.gamma)) > 0.0
    )
    fnpc: sps.csr_matrix | None = st.fine_near_csr
    if (st.use_hat and cfg.smoother in ("sym_gauss_seidel", "damped_jacobi")
            and fnpc is None and st.leaf_d0_blocks):
        bm = [sps.csr_matrix(b) for b in st.leaf_d0_blocks if b.size > 0]
        if bm:
            fnpc = sps.csr_matrix(sps.block_diag(bm, format="csr"))
    neff = st.n_eff_levels
    ds = OctreeMultigridStats(
        n_fine_dofs=st.n_fine_dofs_tot, n_coarse_levels=len(ol),
        level_n_boxes=tuple(lv.n_boxes for lv in ol),
        level_n_dofs=(
            tuple(hl.n_verts for hl in st.hat_levels_out) if st.use_hat
            else tuple(lv.total_dofs for lv in ol)
        ),
        level_n_list1_pairs=tuple(int(lv.list1_tgt.size) for lv in ol),
        level_n_list2_pairs=tuple(int(lv.list2_tgt.size) for lv in ol),
        bottom_dofs=nbot,
        dof_reduction_ratio=float(st.n_fine_dofs_tot) / max(float(nbot), 1.0),
        tree_setup_ms=float(st.t_tree_ms), basis_setup_ms=float(st.basis_ms),
        near_project_ms=float(st.near_ms), list2_setup_ms=float(st.list2_ms),
        bottom_lu_ms=float(blu_ms), smoother_setup_ms=float(st.smoother_ms),
        total_setup_ms=float(tot_ms), orthonormality_max_err=0.0,
        galerkin_nesting_err=0.0, coarse_storage_mb=float(sbytes) / (1024.0**2),
        n_sheet_split_boxes=tuple(st.n_split_per_level[:neff]),
        max_sheets_per_box=tuple(st.max_sheets_per_level[:neff]),
        sheet_split_counts_by_level=tuple(st.sheet_counts_per_level[:neff]),
        sheet_split_mode_used=st.sheet_mode_used,
        compiled_c_used=bool(st.compiled_c_used), basis_kind=str(cfg.basis),
        leaf_coupled_box_fraction=float(st.leaf_coupled_frac),
        level_coupled_box_fractions=tuple(st.level_coupled_fracs),
        energy_orthonormal_max_err=0.0,
        max_skel_interp_entry=float(st.max_skel_interp_entry),
    )
    obj = st.cls({
        "nodes": st.pts, "normals": st.nrms, "weights": st.wts, "spec": st.spec,
        "alpha": st.alpha, "beta": st.beta, "gamma": st.gamma, "config": cfg,
        "tree": st.tree, "leaf_q_list": st.leaf_q_list,
        "leaf_d0_inv": st.leaf_d0_inv,
        "levels": ol, "bottom_lu": blu, "bottom_active_map": (bbi, bmi), "stats": ds,
        "is_complex": st.is_complex, "fine_matvec": st.fine_matvec,
        "leaf_d0_blocks": (
            st.leaf_d0_blocks if (st.want_sgs or st.use_energy_ortho) else None
        ),
        "leaf_diag_scalar_inv": st.leaf_diag_scalar_inv,
        "leaf_gs_lower": tuple(st.leaf_gs_lower_list),
        "leaf_gs_upper": tuple(st.leaf_gs_upper_list),
        "leaf_schwarz_mode": st.schwarz_mode,
        "leaf_schwarz_patches": tuple(st.leaf_schwarz_patches),
        "leaf_schwarz_inv_blocks": tuple(st.leaf_schwarz_invs),
        "leaf_schwarz_ov_scale": st.leaf_schwarz_ov_scale,
        "leaf_coupled_mask": st.leaf_coupled_mask,
        "hat_levels": tuple(st.hat_levels_out), "hat_p_fine_0": st.hat_p_fine_0,
        "hat_r_0_fine": st.hat_r_0_fine, "hat_bottom_pinv": hb_pinv,
        "hat_fine_near_csr": fnpc, "bottom_pinv": bb_pinv,
        "n_pruned_coarse_modes": st.n_pruned_hat_modes + brd,
        "bottom_rank_deficiency": brd, "energy_orthonormal": st.use_energy_ortho,
        "energy_leaf_coupled": st.energy_leaf_coupled,
        "energy_parent_detail": tuple(st.energy_parent_detail_levels),
        "energy_cross_detail": tuple(st.energy_cross_detail_levels),
        "detail_project_coarse_sym": dps, "rank1_stab_alpha": st.rank1_stab_alpha,
        "use_skel_far": (st.use_hat or st.use_energy_ortho),
        "n_components": st.n_comp,
    })
    usu = cfg.cycle in ("symmetric_vcycle", "symmetric_wcycle")
    if usu or (st.is_complex and cfg.cycle in ("vcycle", "wcycle")
               and cfg.smoother in _AUTO_COMPLEX_OMEGA_SMOOTHERS):
        efn = (
            _estimate_complex_smoother_omega if st.is_complex
            else _estimate_spd_smoother_omega
        )
        sdir: Any = "sym" if usu else "forward"
        if st.use_hat:
            for lc in range(len(obj.hat_levels) - 1):
                if obj.hat_levels[lc].n_verts > 0:
                    obj._coarse_sym_omegas[lc] = efn(
                        obj.hat_levels[lc].n_verts,
                        lambda x, _l=lc: obj.apply_hat_level_operator(_l, x),
                        lambda x, _l=lc, _d=sdir: obj._apply_hat_smoother(
                            _l, x, direction=_d, omega=1.0,
                        ),
                        float(cfg.omega), seed=1729 + lc,
                    )
        else:
            for lc in range(len(obj.levels) - 1):
                lvc = obj.levels[lc]
                if lvc.total_dofs <= 0:
                    continue
                ba, ma = _active_box_mode_map(lvc.n_boxes, lvc.ranks)

                def _wb(
                    xv: np.ndarray, fn: Callable[[np.ndarray], np.ndarray],
                    _nb: int = lvc.n_boxes, _rp: int = lvc.r_pad,
                    _bx: np.ndarray = ba, _ma: np.ndarray = ma,
                ) -> np.ndarray:
                    a = np.zeros((_nb, _rp), dtype=obj.dtype)
                    a[_bx, _ma] = xv
                    return fn(a)[_bx, _ma]

                obj._coarse_sym_omegas[lc] = efn(
                    lvc.total_dofs,
                    lambda x, _l=lc, _w=_wb: _w(
                        x, lambda a: obj.apply_level_operator(_l, a),
                    ),
                    lambda x, _l=lc, _w=_wb, _u=usu: _w(
                        x,
                        (lambda a: obj._apply_coarse_sym_unit(_l, a))
                        if _u else (lambda a: obj._apply_coarse_smoother(
                            _l, a, direction="forward", omega=1.0,
                        )),
                    ),
                    float(cfg.omega), seed=1729 + lc,
                )
        if cfg.top_level_mode == "multiplicative" and obj._fine_matvec is not None:
            fmv = obj._fine_matvec
            sf_ = (
                obj._apply_hat_fine_smoother if st.use_hat
                else obj._apply_leaf_smoother
            )
            ld_: Any = "sym" if st.use_hat else sdir
            obj._leaf_sym_omega = efn(
                obj.n_fine_dofs,
                lambda xp: (
                    obj._sqrt_w * fmv(obj._inv_sqrt_w * xp[obj._dof_inv_perm])
                )[obj._dof_perm],
                lambda xp, _f=sf_, _d=ld_: _f(xp, direction=_d, omega=1.0),
                float(cfg.omega), max_steps=12, seed=1728,
            )
    obj.stats = OctreeMultigridStats(**{
        **ds.__dict__,
        "orthonormality_max_err": float(obj.verify_orthonormality()),
        "galerkin_nesting_err": float(obj.verify_galerkin_nesting()),
        "energy_orthonormal_max_err": float(obj.verify_energy_orthonormality()),
    })
    return obj


def assemble_from_leaf_near_blocks(
    cls: Any, *, nodes: np.ndarray, normals: np.ndarray | None,
    weights: np.ndarray, spec: MultigridKernelSpec, alpha: complex | float,
    beta: complex | float, gamma: complex | float, config: OctreeMultigridConfig,
    tree: OccupiedBoxTree, t_tree_ms: float,
    leaf_near_builder: Callable[
        ..., tuple[np.ndarray, list[np.ndarray],
                   dict[tuple[int, int], np.ndarray] | None, bool]
    ],
    is_complex: bool, r_rcip_leaf_blocks: list[np.ndarray] | None = None,
    exact_galerkin_matrix: np.ndarray | None = None,
    fine_matvec: Callable[[np.ndarray], np.ndarray] | None = None,
    leaf_hypersingular_curl_builder: Callable[
        ..., tuple[np.ndarray, list[np.ndarray], float]
    ] | None = None,
    rank1_stab_vec: np.ndarray | None = None, rank1_stab_alpha: float = 0.0,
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
    st = SimpleNamespace(
        cls=cls, nodes=nodes, normals=normals, weights=weights, spec=spec,
        alpha=alpha, beta=beta, gamma=gamma, config=config, tree=tree,
        t_tree_ms=t_tree_ms, leaf_near_builder=leaf_near_builder,
        is_complex=is_complex, r_rcip_leaf_blocks=r_rcip_leaf_blocks,
        exact_galerkin_matrix=exact_galerkin_matrix, fine_matvec=fine_matvec,
        leaf_hypersingular_curl_builder=leaf_hypersingular_curl_builder,
        rank1_stab_vec=rank1_stab_vec, rank1_stab_alpha=rank1_stab_alpha,
        leaf_far_pair_eval=leaf_far_pair_eval,
        leaf_pair_norms_getter=leaf_pair_norms_getter,
        eff_max_bottom_dofs=eff_max_bottom_dofs, fine_near_csr=fine_near_csr,
        node_elem=node_elem, element_neighbors=element_neighbors,
        node_neighbors=node_neighbors, surface_component_ids=surface_component_ids,
        box_node_idx=[],
    )
    _stage0_and_1a(st)
    _stage1b(st)
    _stage2_and_3(st)
    _stage4a(st)
    _stage4b(st)
    return _stage5_and_6(st)
