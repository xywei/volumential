# SPDX-License-Identifier: MIT
"""Batched far-field M2L & solve executors backed by :class:`~loopty.StageBundle`."""

from __future__ import annotations

import sys
import time
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    packed,
    per_box_rescale_native_c,
    temporary_for,
    zero_array_native_c,
)
from volumential.fmm.taylor_m2l._batch_native_c._bundle import (
    _b_e2e_fp16_knl,
    _b_far_bundle,
    _b_far_list34_bundle,
    _b_far_svd_bundle,
    _b_pack_bundle,
    _tile_k_for,
)
from volumential.fmm.taylor_m2l._batch_native_c._executors_pde import (
    _run_parity_matvec_batch_native_c,
    decode_pde_u_h_batch_native_c,
    encode_pde_src_modes_batch_native_c,
    eval_pde_direct_batch_native_c,
)
from volumential.fmm.taylor_m2l._batch_native_c._kernels_far import _M2L_BOX_CHUNK
from volumential.fmm.taylor_m2l._native_c import (
    _mirror_hierarchy_plan,
    _mirror_level_m2l_plan,
    _mirror_list4_plan,
    _mirror_list34_level_plan,
)
from volumential.fmm.taylor_m2l.engine._far_downward import (
    _solve_one_batch_col,
    _validate_batch_inputs,
)
from volumential.fmm.taylor_m2l.engine._far_unequal import (
    _get_l3_plan,
    _get_l4_plan,
    _unwrap_sep_list,
)
from volumential.fmm.taylor_m2l.engine._schedules import _iter_nonempty_levels


def _swap_mats(ops: Any, ax: int, *, back: bool = False) -> tuple[Any, Any]:
    """Return axis-swap ``(val, col)`` sparse tables for *ax* in ``{1, 2}``."""
    if back:
        return (
            (ops.swap_y2z_t_val, ops.swap_y2z_t_col) if ax == 1
            else (ops.swap_x2z_t_val, ops.swap_x2z_t_col)
        )
    return (
        (ops.swap_z2y_val, ops.swap_z2y_col) if ax == 1
        else (ops.swap_z2x_val, ops.swap_z2x_col)
    )


def _call_l34(knl: Any, x: np.ndarray, plv: Any, y: np.ndarray) -> None:
    """Invoke batched List-3/4 CSR stage on *plv*."""
    knl(
        x_src=x, case_mats_t=plv.case_mats_t_re, pair_sbox=plv.pair_sbox_rows,
        pair_case=plv.pair_case_rows, pair_scale=plv.pair_scale_rows,
        dst_idx=plv.dst_idx, y_out=y,
    )


def _run_batch_e2e_precomp_native_c(
    w_re: np.ndarray, w_im: np.ndarray, phi_re: np.ndarray, phi_im: np.ndarray,
    pair_sbox_rows: Rows, pair_cid_rows: Rows, v_re: np.ndarray, v_im: np.ndarray,
    *, use_fp16_storage: bool,
) -> None:
    """Execute peeled register-tiled precomputed-shift E2E across ``K`` RHSs."""
    if v_re.size == 0:
        return
    n_s, n_e, n_k = w_re.shape
    tk = _tile_k_for(n_k)
    cmn = {
        "phi_re": phi_re, "phi_im": phi_im, "pair_sbox": pair_sbox_rows,
        "pair_cid": pair_cid_rows, "v_re": v_re, "v_im": v_im,
    }
    if use_fp16_storage:

        def _q(nm: str, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            wb = temporary_for(f"{nm} by rhs", w, (n_s, n_k, n_e), np.float32)
            np.copyto(wb, np.swapaxes(w, 1, 2), casting="same_kind")
            b, s = per_box_rescale_native_c(
                wb.reshape(n_s * n_k, n_e), temporary=True
            )
            return packed(np.swapaxes(b.reshape(n_s, n_k, n_e), 1, 2)), s.reshape(
                n_s, n_k
            )

        rb, rs = _q("re", w_re)
        ib, is_ = _q("im", w_im)
        _b_e2e_fp16_knl(tk)(
            w_re_bits=rb, w_im_bits=ib, w_re_scales=rs, w_im_scales=is_, **cmn
        )
        return
    _b_far_bundle(np.dtype(v_re.dtype).str, tk)["e2e_precomp"](
        w_re=w_re, w_im=w_im, **cmn
    )


def run_taylor_level_monomial_exp_m2l_batch_native_c(
    queue: Any, plan_lv_dev: Any, mp_lev: np.ndarray, loc_lev: np.ndarray, *,
    dim: int, n_modes: int, use_fp16_e2e: bool, scratch_pool: HostScratchPool,
) -> None:
    """Execute L3-resident box-chunked batched ``monomial_exp`` M2L."""
    plv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plv.has_work or plv.n_src_lev == 0:
        return
    mh = plv.monomial_ops
    assert mh is not None
    ops, dt = mh.ops, np.dtype(mh.work_dtype)
    nb_all, nr = int(plv.n_src_lev), int(mp_lev.shape[2])
    ng, nm, nrad, nlam = (
        int(ops.n_gamma), int(ops.n_m), int(ops.n_rad_slots), int(ops.rule.n_lam)
    )
    nch, nf = 2 * nm, ng * nrad * (2 * nm)
    if ng != 2:
        from volumential.fmm.taylor_m2l._native_c import (
            run_taylor_level_monomial_exp_m2l_native_c,
        )

        for k in range(nr):
            lk = packed(loc_lev[:, :, k])
            run_taylor_level_monomial_exp_m2l_native_c(
                queue, plan_lv_dev, packed(mp_lev[:, :, k]), lk, dim=dim,
                n_modes=n_modes, use_fp16_e2e=use_fp16_e2e,
                scratch_pool=scratch_pool,
            )
            loc_lev[:, :, k] = lk
        return

    gsc, fb = float(ops.global_scale), _b_far_bundle(dt.str, _tile_k_for(nr))
    sp_ow, sp_acc = fb["sparse_ow"], fb["sparse_acc"]
    bc, get = min(nb_all, _M2L_BOX_CHUNK), scratch_pool.get
    rot_c = get("b_rot_ch", (bc, n_modes, nr), dt)
    lrot_c = get("b_loc_rot_ch", (bc, n_modes, nr), dt)
    f_c, fl_c = get("b_f_ch", (bc, nf, nr), dt), get("b_f_loc_ch", (bc, nf, nr), dt)
    c_c = get("b_c_ch", (bc, nlam, nch, nr), dt)
    d_c = get("b_d_ch", (bc, 2, nlam, nm, nr), dt)

    for ax in range(dim):
        cp, cn = 2 * ax, 2 * ax + 1
        hp, hn = plv.direct_cones[cp].n_pairs > 0, plv.direct_cones[cn].n_pairs > 0
        if not hp and not hn:
            continue
        nex = int(ops.rule.mode_counts_by_axis[ax])
        wr, wi, vr, vi = (
            get(f"b_{s}", (nb_all, nex, nr), dt)
            for s in ("w0_re", "w0_im", "v0_re", "v0_im")
        )
        for cid, osgn, wsgn, act in ((cp, 1.0, -1.0, hp), (cn, -1.0, 1.0, hn)):
            if not act:
                continue
            for b0 in range(0, nb_all, bc):
                b1 = min(nb_all, b0 + bc)
                nb = b1 - b0
                if ax == 0:
                    mfr = mp_lev[b0:b1]
                else:
                    sv, sc = _swap_mats(mh, ax)
                    mfr = rot_c[:nb]
                    sp_ow(
                        inp=mp_lev[b0:b1], w_val=sv, w_col=sc, scale=1.0, out=mfr
                    )
                fv, cv = f_c[:nb], c_c[:nb]
                sp_ow(inp=mfr, w_val=mh.c2f_val, w_col=mh.c2f_col, scale=1.0, out=fv)
                fb["t2e_rad"](
                    f_buf=fv.reshape(nb, ng, nrad, nch, nr), lam2=mh.lam2,
                    t2e_lm=mh.t2e_lm, t2e_lm_srho=mh.t2e_lm_srho,
                    odd_sgn=osgn, c_out=cv,
                )
                fb["t2e_az"](
                    c_flat=cv, ring_mode_idx=mh.ring_mode_rows[ax],
                    even_ch_idx=mh.even_ch_idx, odd_ch_idx=mh.odd_ch_idx,
                    az_ev_t=mh.az_t2e_ev_t[ax], az_od_t=mh.az_t2e_od_t[ax],
                    w_re=wr[b0:b1], w_im=wi[b0:b1],
                )

            mz = plv.merge_z[cid] if cid < 2 else None
            my = plv.merge_y[cid - 2] if 2 <= cid < 4 else None
            ms = mz if mz is not None else my
            if ms is not None:
                ur = get("b_ms_u_re", (ms.n_src_slabs, nex, nr), dt)
                ui = get("b_ms_u_im", (ms.n_src_slabs, nex, nr), dt)
                qr = get("b_ms_q_re", (ms.n_tgt_slabs, nex, nr), dt)
                qi = get("b_ms_q_im", (ms.n_tgt_slabs, nex, nr), dt)
                fb["e2e_merge"](
                    w_re=wr, w_im=wi, slab_children=ms.src_children,
                    slab_valid=ms.src_valid, sh_re=ms.merge_re, sh_im=ms.merge_im,
                    u_re=ur, u_im=ui,
                )
                _run_batch_e2e_precomp_native_c(
                    ur, ui, ms.slab_phi_re, ms.slab_phi_im, ms.slab_sbox_rows,
                    ms.slab_cid_rows, qr, qi, use_fp16_storage=use_fp16_e2e,
                )
                if mz is not None:
                    fb["e2e_split_z"](
                        q_re=qr, q_im=qi, tgt_slab0=mz.tgt_slab0,
                        tgt_slab1=mz.tgt_slab1, tgt_has1=mz.tgt_has1,
                        tgt_use_decay0=mz.tgt_use_decay0, tgt_xy_id=mz.tgt_xy_id,
                        decay_one=mz.decay_one, xy_re=mz.split_xy_re,
                        xy_im=mz.split_xy_im, v_re=vr, v_im=vi,
                    )
                else:
                    assert my is not None
                    fb["e2e_split_y"](
                        q_re=qr, q_im=qi, tgt_slab=my.tgt_slab,
                        tgt_x_id=my.tgt_x_id, x_re=my.split_x_re,
                        x_im=my.split_x_im, v_re=vr, v_im=vi,
                    )
            else:
                csr = plv.direct_cones[cid]
                assert csr.pair_sbox_rows is not None
                assert csr.pair_cid_rows is not None
                _run_batch_e2e_precomp_native_c(
                    wr, wi, mh.cone_phi_re[cid], mh.cone_phi_im[cid],
                    csr.pair_sbox_rows, csr.pair_cid_rows, vr, vi,
                    use_fp16_storage=use_fp16_e2e,
                )

            for b0 in range(0, nb_all, bc):
                b1 = min(nb_all, b0 + bc)
                nb = b1 - b0
                dv, flv = d_c[:nb], fl_c[:nb]
                fb["e2t_az"](
                    v_re=vr[b0:b1], v_im=vi[b0:b1],
                    ring_mode_idx=mh.ring_mode_rows[ax], even_m_idx=mh.even_m_idx,
                    odd_m_idx=mh.odd_m_idx, az_c_ev_t=mh.az_e2t_c_ev_t[ax],
                    az_s_ev_t=mh.az_e2t_s_ev_t[ax], az_c_od_t=mh.az_e2t_c_od_t[ax],
                    az_s_od_t=mh.az_e2t_s_od_t[ax], d_out=dv,
                )
                fb["e2t_rad"](
                    d_cone=dv, e2t_w0=mh.e2t_w0, e2t_w1=mh.e2t_w1, w1_sgn=wsgn,
                    f_loc=flv.reshape(nb, ng, nrad, 2, nm, nr),
                )
                if ax == 0:
                    sp_acc(
                        inp=flv, w_val=mh.f2c_val, w_col=mh.f2c_col,
                        scale=gsc, out=loc_lev[b0:b1],
                    )
                else:
                    sv, sc = _swap_mats(mh, ax, back=True)
                    lr = lrot_c[:nb]
                    sp_ow(
                        inp=flv, w_val=mh.f2c_val, w_col=mh.f2c_col,
                        scale=gsc, out=lr,
                    )
                    sp_acc(
                        inp=lr, w_val=sv, w_col=sc, scale=1.0, out=loc_lev[b0:b1]
                    )

    if abs(ops.monopole_const) > 0.0 and plv.all_cousins_sbox_rows is not None:
        csc = float(
            ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
        )
        fb["monopole"](
            mpole=mp_lev, pair_sbox=plv.all_cousins_sbox_rows,
            zero_mode=mh.zero_mode, const_scale=csc, loc=loc_lev,
        )


def run_taylor_level_svd_m2l_batch_native_c(
    queue: Any, plan_lv_dev: Any, mp_lev: np.ndarray, loc_lev: np.ndarray, *,
    dim: int, n_modes: int, scratch_pool: HostScratchPool,
) -> None:
    """Execute batched real :math:`2d`-cone SVD M2L across ``K`` RHSs."""
    plv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plv.has_work or plv.n_src_lev == 0:
        return
    sh = plv.svd_ops
    assert sh is not None
    dt, nb, nr = np.dtype(sh.work_dtype), int(plv.n_src_lev), int(mp_lev.shape[2])
    tk, esc = _tile_k_for(nr), float(sh.extent_scale)
    fb, sb = _b_far_bundle(dt.str, tk), _b_far_svd_bundle(dt.str, tk)
    rot = scratch_pool.get("b_svd_rot", (nb, n_modes, nr), dt)
    lrot = scratch_pool.get("b_svd_loc_rot", (nb, n_modes, nr), dt)

    for ax in range(dim):
        cp, cn = 2 * ax, 2 * ax + 1
        hp, hn = plv.direct_cones[cp].n_pairs > 0, plv.direct_cones[cn].n_pairs > 0
        if not hp and not hn:
            continue
        if ax == 0:
            mf, dst = mp_lev, loc_lev
        else:
            sv, sc = _swap_mats(sh, ax)
            fb["sparse_ow"](inp=mp_lev, w_val=sv, w_col=sc, scale=1.0, out=rot)
            zero_array_native_c(lrot)
            mf, dst = rot, lrot
        cph = sh.cone_pair[ax]
        rk = int(cph.rank)
        wr = scratch_pool.get("b_svd_w", (nb, rk, nr), dt)
        vr = scratch_pool.get("b_svd_v", (nb, rk, nr), dt)
        for cid, pos, act in ((cp, True, hp), (cn, False, hn)):
            if not act:
                continue
            csr = plv.direct_cones[cid]
            sb["dense_ow"](
                inp=mf, mat_t=cph.v_h_pos_re if pos else cph.v_h_neg_re,
                scale=1.0, out=wr,
            )
            sb["svd_m2l"](
                w_src=wr, c_quad_t=cph.c_quad_t_re, u_sgn_lut=cph.u_sgn_lut,
                v_sgn_lut=cph.v_sgn_lut, cid_qid=sh.cid_qid[cid],
                cid_fxy=sh.cid_fxy[cid], pair_sbox=csr.pair_sbox_rows,
                pair_cid=csr.pair_cid_rows, v_out=vr,
            )
            sb["dense_acc"](
                inp=vr, mat_t=cph.u_t_pos_re if pos else cph.u_t_neg_re,
                scale=esc, out=dst,
            )
        if ax > 0:
            sv, sc = _swap_mats(sh, ax, back=True)
            fb["sparse_acc"](inp=lrot, w_val=sv, w_col=sc, scale=1.0, out=loc_lev)


def _unwrap_single_pot(queue: Any, res: Any, dtype: np.dtype[Any]) -> np.ndarray:
    """Extract a 1D host potential array from a single-RHS ``solve`` result."""
    arr = res[0] if isinstance(res, np.ndarray) and res.dtype == object else res
    return np.asarray(to_host(queue, arr), dtype=dtype)


def _decompose_k_chunks(n_rhs: int, max_chunk: int) -> list[int]:
    """Decompose *n_rhs* into AVX-512 tile-aligned chunk sizes ``<= max_chunk``."""
    allowed = [c for c in (16, 8, 4) if c <= max_chunk]
    chunks, rem = [], int(n_rhs)
    while rem > 0:
        picked = next((c for c in allowed if rem >= c), min(rem, max_chunk))
        chunks.append(picked)
        rem -= picked
    return chunks


def _alloc_zero_levels(
    eng: Any, prefix: str, nr: int, fdt: np.dtype[Any]
) -> list[np.ndarray]:
    """Allocate zeroed per-level ``(n_b_lv, n_modes, nr)`` scratch arrays."""
    out: list[np.ndarray] = []
    for lv in range(eng.nlevels):
        nb = int(eng._level_start_box_nrs[lv + 1] - eng._level_start_box_nrs[lv])
        arr = eng._nc_scratch.get(f"{prefix}_{lv}", (nb, eng.n_modes, nr), fdt)
        zero_array_native_c(arr)
        out.append(arr)
    return out


def _far_pot_buf(
    pot: np.ndarray, dt: np.dtype[Any], fdt: np.dtype[Any], scratch: Any, key: str
) -> np.ndarray:
    """Return *pot* if dtypes match, else zeroed *fdt* scratch buffer."""
    if fdt == dt:
        return pot
    buf = scratch.get(key, pot.shape, fdt)
    zero_array_native_c(buf)
    return buf


def _solve_l1_seq(
    eng: Any, sw: np.ndarray, sf: np.ndarray, pot: np.ndarray, dt: np.dtype[Any], *,
    add: bool,
) -> None:
    """Evaluate non-PDE List-1 sequentially across ``K`` columns."""
    for k in range(int(sw.shape[1])):
        r = eng.solve(
            sw[:, k], sf[:, k], reorder_sources=False,
            reorder_potentials=False, list1_only=True,
        )
        pk = _unwrap_single_pot(eng.queue, r, dt)
        if add:
            pot[:, k] += pk
        else:
            pot[:, k] = pk


def _run_chunk_solve_batch_native_c(
    engine: Any, sw_tree: np.ndarray, sf_tree: np.ndarray, *,
    list1_only: bool, exclude_list1: bool, stage_totals: dict[str, float] | None,
) -> np.ndarray:
    """Execute one tree-ordered chunk ``(n_pts, k_chunk)`` through batched FMM."""
    eng = engine
    n_pts, nr = int(sw_tree.shape[0]), int(sw_tree.shape[1])
    dt, fdt = np.dtype(eng.dtype), np.dtype(eng.work_dtype)
    ad, sc, tk = eng.traversal, eng._nc_scratch, _tile_k_for(nr)

    def _rec(st: str, t0: float) -> None:
        if stage_totals is not None:
            stage_totals[st] = stage_totals.get(st, 0.0) + (time.perf_counter() - t0)

    pe = (
        eng._pde_conforming_engine
        if eng._pde_conforming_active() and eng._pde_conforming_engine is not None
        else None
    )
    if pe is not None:
        pe._ensure_setup()
        pe._ensure_native_c_host_state()

    pot = sc.get("b_pot_tree", (n_pts, nr), dt)
    zero_array_native_c(pot)
    if list1_only:
        t0 = time.perf_counter()
        if pe is not None:
            sr, sa = encode_pde_src_modes_batch_native_c(
                pe, sf_tree, is_weighted=False
            )
            eval_pde_direct_batch_native_c(pe, sr, sa, pot, defer_decode=False)
        else:
            _solve_l1_seq(eng, sw_tree, sf_tree, pot, dt, add=False)
        _rec("eval_direct", t0)
        return pot

    fb, pk = _b_far_bundle(fdt.str, tk), _b_pack_bundle(fdt.str)
    struct = ad._structural_host

    # 1. P2M
    t0 = time.perf_counter()
    mps = _alloc_zero_levels(eng, "b_mp", nr, fdt)
    c_raw = c_act = None
    ls_s, sbx = struct["level_start_source_box_nrs"], struct["source_boxes"]
    if pe is not None:
        srb, sab = encode_pde_src_modes_batch_native_c(pe, sw_tree, is_weighted=True)
        if pe.config.reuse_encoded_src:
            c_raw, c_act = srb, sab
        saf = sab if np.dtype(sab.dtype) == fdt else packed(sab, fdt)
        for lv, s0, s1 in _iter_nonempty_levels(ls_s, eng.nlevels):
            ah, dh, bh = pe._p2m_level_box_host(lv, sbx[s0:s1], fdt)
            _run_parity_matvec_batch_native_c(
                saf, pe._p2m_by_lev[lv][0], mps[lv], src_idx=ah, dst_idx=dh,
                box_scale=bh, accumulate=False, queue=eng.queue,
            )
    else:
        swf = sw_tree if np.dtype(sw_tree.dtype) == fdt else packed(sw_tree, fdt)
        for lv, s0, s1 in _iter_nonempty_levels(ls_s, eng.nlevels):
            gh, di, pm, _ = eng._get_leaf_box_gather_and_mats_host(lv, sbx[s0:s1])
            fb["p2m"](
                src_weights=swf, box_gidx=gh,
                p2m_mat_t=eng._leaf_mat_transposed("p2m", lv, pm),
                dst_idx=di, mpole=mps[lv],
            )
    _rec("form_multipoles", t0)

    # 2. M2M
    t0 = time.perf_counter()
    whs, px = eng._wh_signs_host, eng._par_xor_host
    north = int(whs.shape[0])
    for pl in range(eng.nlevels - 2, 1, -1):
        if (hd := eng._get_hierarchy_plan(pl)) is None:
            continue
        hp = _mirror_hierarchy_plan(eng.queue, hd)
        if hp.n_parents == 0:
            continue
        wb = sc.get("b_wh_buf", (hp.n_parents, north, eng.n_modes, nr), fdt)
        fb["wh_fwd"](
            mpole_child=mps[pl + 1], child_ids=hp.child_ids,
            child_valid=hp.child_valid, wh_signs=whs, wh_buf=wb,
        )
        fb["m2m_acc"](
            wh_buf=wb, t_m2m=hp.t_m2m,
            par_xor=hp.par_xor if hp.par_xor is not None else px,
            dst_parent=hp.parent_local_ids, mpole_parent=mps[pl],
        )
    _rec("coarsen_multipoles", t0)

    # 3. Direct List 1
    pend_u: np.ndarray | None = None
    if not exclude_list1:
        t0 = time.perf_counter()
        if pe is not None:
            reuse = c_raw is not None and c_act is not None
            if reuse and pe.config.verify_reuse_encoded_src:
                from volumential.fmm.pde_conforming._native_c import (
                    run_verify_canonical_weights_native_c,
                )
                from volumential.fmm.taylor_m2l.engine._pde_engine import (
                    _within_reuse_tol,
                )

                for k in range(nr):
                    dm, rm = run_verify_canonical_weights_native_c(
                        packed(sw_tree[:, k]), packed(sf_tree[:, k]),
                        pe._box_gidx_c_host, pe._nc_inv_w_unit_f64_host,
                        pe._act_inv_vol_host,
                    )
                    if not _within_reuse_tol(dm, rm, pe.dtype):
                        reuse = False
                        break
            srb, sab = (
                (c_raw, c_act) if reuse
                else encode_pde_src_modes_batch_native_c(
                    pe, sf_tree, is_weighted=False
                )
            )
            assert srb is not None and sab is not None
            pend_u = eval_pde_direct_batch_native_c(
                pe, srb, sab, pot, defer_decode=bool(pe.config.fuse_l2p)
            )
        elif eng._has_near_field:
            _solve_l1_seq(eng, sw_tree, sf_tree, pot, dt, add=True)
        else:
            from volumential.fmm._base import warn_missing_near_field

            warn_missing_near_field(type(eng).__name__)
        _rec("eval_direct", t0)

    # 4. M2L
    t0 = time.perf_counter()
    locs = _alloc_zero_levels(eng, "b_loc", nr, fdt)
    ls_t = struct["level_start_target_or_target_parent_box_nrs"]
    for lv in range(2, eng.nlevels):
        if int(ls_t[lv + 1]) <= int(ls_t[lv]):
            continue
        plv = eng._get_m2l_level_plan(lv)
        if not plv.has_work:
            continue
        kw = {"dim": eng.dim, "n_modes": eng.n_modes, "scratch_pool": sc}
        if eng.m2l_mode == "monomial_exp":
            run_taylor_level_monomial_exp_m2l_batch_native_c(
                eng.queue, plv, mps[lv], locs[lv],
                use_fp16_e2e=eng._use_fp16_e2e, **kw,
            )
        else:
            run_taylor_level_svd_m2l_batch_native_c(
                eng.queue, plv, mps[lv], locs[lv], **kw
            )
    _rec("multipole_to_local", t0)

    # 5. List 3 (M2P)
    t0 = time.perf_counter()
    if (l3_in := eng._ensure_nc_l3_inputs()) is not None:
        tb_h, inf_h = l3_in
        nq = int(eng.quad_order**eng.dim)
        pf = _far_pot_buf(pot, dt, fdt, sc, "b_pot_far_l3")
        sep = _unwrap_sep_list(inf_h)
        if eng._unequal_lists.active:
            eng._unequal_lists.list3(tb_h, sep, [mps], [pf], n_rhs=nr)
            sep = []
        for slv, ilv in enumerate(sep):
            if ilv is None or int(getattr(ilv, "count", 0)) == 0:
                continue
            if (p3d := _get_l3_plan(eng, slv, tb_h, ilv)) is None:
                continue
            p3 = _mirror_list34_level_plan(eng.queue, p3d)
            yb = sc.get("b_l3_y", (p3.n_tgt_boxes, nq, nr), fdt)
            l3k = _b_far_list34_bundle(fdt.str, tk)["list34_ow"]
            _call_l34(l3k, mps[slv], p3, yb)
            pk["scatter_pot"](y_box=yb, box_gidx=p3.box_gidx, pot=pf)
        if pf is not pot:
            pot += pf.astype(dt, copy=False)
    _rec("eval_multipoles", t0)

    # 6. List 4 (P2L)
    t0 = time.perf_counter()
    if (l4_in := eng._ensure_nc_l4_inputs()) is not None:
        sth, lsh = l4_in
        totp = ad.target_or_target_parent_boxes
        if eng._unequal_lists.active:
            eng._unequal_lists.list4(
                totp, sth, lsh, [packed(sw_tree, fdt)], [locs], n_rhs=nr
            )
        elif (
            p4d := _get_l4_plan(
                eng, ad.level_start_target_or_target_parent_box_nrs, totp, sth, lsh
            )
        ) is not None:
            p4 = _mirror_list4_plan(eng.queue, p4d)
            nq = int(eng.quad_order**eng.dim)
            xb = sc.get("b_l4_x", (p4.n_src_boxes, nq, nr), fdt)
            pk["gather_leaf"](
                src_weights=packed(sw_tree, fdt), box_gidx=p4.src_gidx, x_src=xb
            )
            l4a = _b_far_list34_bundle(fdt.str, tk)["list34_acc"]
            for lv, plv in p4.level_plans:
                _call_l34(l4a, xb, plv, locs[lv])
    _rec("form_locals", t0)

    # 7. L2L
    t0 = time.perf_counter()
    for pl in range(2, eng.nlevels - 1):
        if (hd := eng._get_hierarchy_plan(pl)) is None:
            continue
        hp = _mirror_hierarchy_plan(eng.queue, hd)
        if hp.n_parents == 0 or hp.n_active_children == 0:
            continue
        wl = sc.get("b_wh_loc", (hp.n_parents, north, eng.n_modes, nr), fdt)
        fb["l2l"](
            loc_parent=locs[pl], src_parent=hp.parent_local_ids,
            t_l2l_val=hp.t_l2l_val, t_l2l_row=hp.t_l2l_row, wh_loc=wl,
        )
        fb["wh_bwd"](
            wh_loc=wl, wh_signs=whs, child_parent_idx=hp.active_child_parent,
            child_oct=hp.active_child_oct, child_dst=hp.active_child_dst,
            loc_child=locs[pl + 1],
        )
    _rec("refine_locals", t0)

    # 8. L2P
    t0 = time.perf_counter()
    ls_tb, tbx = struct["level_start_target_box_nrs"], struct["target_boxes"]
    if pe is not None:
        st0, pdt = pe._target_states[0], np.dtype(pe.dtype)
        uh = (
            pend_u if pend_u is not None
            else pe._nc_scratch.get(
                "b_u_h_l2p", (pe.plan.n_tboxes, pe.n_tgt_H, nr), pdt
            )
        )
        if pend_u is None:
            zero_array_native_c(uh)
        xt: dict[int, tuple[np.ndarray, Any, np.ndarray, np.ndarray | None]] = {}
        for lv, s0, s1 in _iter_nonempty_levels(ls_tb, eng.nlevels):
            tp, li, tg = pe._l2p_level_box_host(lv, tbx[s0:s1])
            if int(tp.size) == 0:
                continue
            lv_a = locs[lv]
            lin = lv_a if np.dtype(lv_a.dtype) == pdt else packed(lv_a, pdt)
            info = st0.l2p_by_lev[lv]
            _run_parity_matvec_batch_native_c(
                lin, info["D_pmat"], uh, src_idx=li, dst_idx=tp,
                accumulate=True, queue=eng.queue,
            )
            if info["tail_oct_pmat"] is not None:
                held = eng._solver_calls.hold(f"b leaf tail {lv}", lin[li])
                xt[lv] = (held, info["tail_oct_pmat"], tp, tg)
        decode_pde_u_h_batch_native_c(
            pe, uh, pot, accumulate=True, extra_tail_by_lev=xt or None
        )
    else:
        pf = _far_pot_buf(pot, dt, fdt, sc, "b_pot_far_l2p")
        for lv, s0, s1 in _iter_nonempty_levels(ls_tb, eng.nlevels):
            gh, si, _, lm = eng._get_leaf_box_gather_and_mats_host(lv, tbx[s0:s1])
            fb["l2p_acc"](
                loc=locs[lv], src_idx=si,
                l2p_mat_t=eng._leaf_mat_transposed("l2p", lv, lm),
                box_gidx=gh, pot=pf,
            )
        if pf is not pot:
            pot += pf.astype(dt, copy=False)
    _rec("eval_locals", t0)
    return pot


def run_taylor_solve_batch_native_c(
    engine: Any, src_weights_batch: np.ndarray, src_func_batch: np.ndarray, *,
    rhs_axis: int = 0, timing_data: dict[str, Any] | None = None,
    reorder_sources: bool = True, reorder_potentials: bool = True,
    list1_only: bool = False, exclude_list1: bool = False,
    max_k_chunk: int | None = None,
) -> np.ndarray:
    """Solve ``K`` simultaneous RHS densities on :class:`TaylorM2LFarFieldEngine`."""
    eng = engine
    sw_in, sf_in, tr, n_pts, n_rhs = _validate_batch_inputs(
        eng, src_weights_batch, src_func_batch, rhs_axis
    )
    dt = np.dtype(eng.dtype)
    if n_rhs == 0:
        return np.zeros((n_pts, 0) if tr else (0, n_pts), dtype=dt)

    totals: dict[str, float] | None = {} if timing_data is not None else None
    out = np.empty((n_pts, n_rhs) if tr else (n_rhs, n_pts), dtype=dt)
    skw = {
        "reorder_sources": reorder_sources,
        "reorder_potentials": reorder_potentials,
        "list1_only": list1_only, "exclude_list1": exclude_list1,
    }
    fb_cond = (
        n_rhs == 1 or eng.is_complex or eng.m2m_mode == "rotate_shift_rotate"
        or (
            eng.m2l_mode == "monomial_exp"
            and eng.basis_kind in ("legendre", "recurrence")
        )
    )
    if fb_cond:
        for k in range(n_rhs):
            _solve_one_batch_col(
                eng, k, sw_in, sf_in, out, tr=tr, totals=totals, solve_kw=skw
            )
        if timing_data is not None and totals is not None:
            timing_data.update(totals)
        return out

    pk, sc = _b_pack_bundle(dt.str), eng._nc_scratch

    def _perm(ha: str, i32a: str, ta: str) -> np.ndarray:
        if getattr(eng, ha) is None:
            val = np.ascontiguousarray(to_host(eng.queue, getattr(eng.tree, ta)))
            setattr(eng, ha, val)
        if (p32 := getattr(eng, i32a, None)) is None:
            p32 = np.ascontiguousarray(getattr(eng, ha), dtype=np.int32)
            setattr(eng, i32a, p32)
        return p32

    u2t = (
        _perm(
            "_user_source_ids_host", "_user_source_ids_i32_host", "user_source_ids"
        )
        if reorder_sources else None
    )
    s2u = (
        _perm(
            "_sorted_target_ids_host", "_sorted_target_ids_i32_host",
            "sorted_target_ids",
        )
        if reorder_potentials else None
    )
    swc = np.ascontiguousarray(sw_in, dtype=dt)
    sfc = np.ascontiguousarray(sf_in, dtype=dt)
    dc = 16 if np.dtype(eng.work_dtype) == np.dtype(np.float32) else 8
    max_c = dc if max_k_chunk is None else max(1, int(max_k_chunk))
    pkg = sys.modules["volumential.fmm.taylor_m2l._batch_native_c"]

    def _pack(src: np.ndarray, k0: int, k1: int, key: str, lbl: str) -> np.ndarray:
        cs = k1 - k0
        if not tr:
            dst = sc.get(key, (n_pts, cs), dt)
            if u2t is not None:
                pk["pack_lead_perm"].call_once(
                    src_k_n=src[k0:k1], perm=u2t, dst_n_k=dst
                )
            else:
                pk["transpose"].call_once(src=src[k0:k1], dst=dst)
            return dst
        sl = np.ascontiguousarray(src[:, k0:k1], dtype=dt)
        if u2t is not None:
            dst = sc.get(key, (n_pts, cs), dt)
            pk["pack_trail_perm"].call_once(src_n_k=sl, perm=u2t, dst_n_k=dst)
            return dst
        return eng._solver_calls.hold(lbl, sl)

    k0 = 0
    for cs in _decompose_k_chunks(n_rhs, max_c):
        k1 = k0 + cs
        if cs == 1:
            _solve_one_batch_col(
                eng, k0, swc, sfc, out, tr=tr, totals=totals, solve_kw=skw
            )
            k0 = k1
            continue
        pot_t = pkg._run_chunk_solve_batch_native_c(
            eng, _pack(swc, k0, k1, "b_sw_tree", "b weights"),
            _pack(sfc, k0, k1, "b_sf_tree", "b values"),
            list1_only=list1_only, exclude_list1=exclude_list1, stage_totals=totals,
        )
        if not tr:
            if s2u is not None:
                pk["unpack_lead_perm"](src_n_k=pot_t, perm=s2u, dst_k_n=out[k0:k1])
            else:
                pk["transpose"](src=pot_t, dst=out[k0:k1])
        elif s2u is not None:
            pc = sc.get("b_pot_user", (n_pts, cs), dt)
            pk["pack_trail_perm"](src_n_k=pot_t, perm=s2u, dst_n_k=pc)
            out[:, k0:k1] = pc
        else:
            out[:, k0:k1] = pot_t
        k0 = k1

    if timing_data is not None and totals is not None:
        timing_data.update(totals)
    return out
